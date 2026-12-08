"""CUDA graphs of the batched decode step (teacher/batch_decode.py): one graph per kv bucket, captured
once before any request and replayed afterwards. A graph replays BatchDecoder.device_step; the host
side is the same as the eager step(): check the cache is still the decoder's, commit the host
positions, and copy the outputs to the CPU.

Capture follows fish's Drama3DecodeGraphs: warm-up runs on a side stream, then the capture, with all
buckets sharing one memory pool. The warm-up runs under the sync debug mode "error", so a step that
would pull data to the host fails here, before any request is in flight. The previous mode is put back
whatever happens. The warm-up writes into the decoder's buffers, so the decoder is reset afterwards.
"""

from __future__ import annotations

import torch
from torch import Tensor

from teacher.batch_decode import BatchDecoder

WARM_UP_RUNS = 2

_WARM_UP_STREAMS: dict[int, torch.cuda.Stream] = {}
_GRAPH_POOL = None
_POOL_ANCHOR = None


def warm_up_stream() -> torch.cuda.Stream:
    """The process's warm-up stream on the current device. A stream keeps the cuBLAS workspace it ran
    with, and that memory is not given back, so every capture in the process shares one stream."""
    device = torch.cuda.current_device()
    if device not in _WARM_UP_STREAMS:
        _WARM_UP_STREAMS[device] = torch.cuda.Stream()
    return _WARM_UP_STREAMS[device]


def graph_pool():
    """The process's graph memory pool, shared by every batch capture. The allocator drops a pool once its last
    graph is freed, and a capture that names a dropped pool fails (an internal assert that also leaves the CUDA
    generator unusable), so the first use captures an anchor graph into the pool and keeps it for the process."""
    global _GRAPH_POOL, _POOL_ANCHOR
    if _GRAPH_POOL is None:
        pool = torch.cuda.graph_pool_handle()
        anchor = torch.cuda.CUDAGraph()
        # Outside inference mode: this is the process's first capture, which allocates the CUDA
        # generator's graph state. As an inference tensor it would break every later capture made
        # outside inference mode.
        with torch.inference_mode(False), torch.cuda.graph(anchor, pool=pool):
            torch.zeros(1, device="cuda")  # one kernel, so the anchor is not an empty graph
        _GRAPH_POOL, _POOL_ANCHOR = pool, anchor
    return _GRAPH_POOL


class BatchDecodeGraphs:
    def __init__(self, decoder: BatchDecoder, *, debug: bool = False) -> None:
        if debug and decoder.taps is None:
            raise ValueError("debug graphs read the step taps; build the decoder with taps=True")
        self.decoder = decoder
        self.debug = debug
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def capture_all(self) -> None:
        """Warm up every bucket under the sync guard, capture them all into one pool, then reset.

        Each configuration is captured once: a second capture opens another warm-up stream and another
        pool, and the memory those hold (cuBLAS workspaces among it) is not given back. Every bucket of
        this configuration shares the process's warm-up stream.

        All or nothing. The warm-up writes every slot's caches and step buffers, so a decoder with an
        active slot is refused before any CUDA call. If any bucket's warm-up or capture raises, the graphs
        captured so far are dropped and the decoder is reset: the state is the one before this call.
        """
        if self.graphs:
            raise RuntimeError("these graphs are captured already; build a new BatchDecodeGraphs for a new configuration")
        decoder = self.decoder
        if any(decoder._active_host):  # the host mirror: no device sync
            raise RuntimeError("capture_all needs a decoder with no active slot: the warm-up writes every slot")
        try:
            with torch.inference_mode(), torch.cuda.device(decoder.hidden.device):
                # One eager step outside the guard: the tower builds its candidate ids on first use, a
                # host-to-device copy that the guard refuses, and Triton compiles its kernels then too.
                decoder.device_step(decoder.buckets[0])
                warm_stream = warm_up_stream()
                prior_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    for kv_len in decoder.buckets:
                        self._warm_up(kv_len, warm_stream)
                finally:
                    torch.cuda.set_sync_debug_mode(prior_mode)
                for kv_len in decoder.buckets:
                    self._capture(kv_len, graph_pool())
        except BaseException:
            self.graphs.clear()
            decoder.reset()
            raise
        decoder.reset()

    @torch.inference_mode()  # the captured step updates the caches in place, as the eager step does
    def step(self) -> tuple[Tensor, Tensor]:
        """One frame for every slot, replayed: (sampled [slots, 1 + N] long, finite [slots] bool), on the CPU."""
        decoder = self.decoder
        kv_len = decoder.kv_bucket()
        decoder.cache.check_owned()  # a graph writes the caches it was captured on, nothing else
        self.graphs[kv_len].replay()
        decoder.commit_step()
        return decoder.out_sampled.to("cpu", copy=True), decoder.out_finite.to("cpu", copy=True)

    def _warm_up(self, kv_len: int, stream: torch.cuda.Stream) -> None:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(WARM_UP_RUNS):
                self.decoder.device_step(kv_len)
        torch.cuda.current_stream().wait_stream(stream)

    def _capture(self, kv_len: int, pool) -> None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            self.decoder.device_step(kv_len)
        self.graphs[kv_len] = graph

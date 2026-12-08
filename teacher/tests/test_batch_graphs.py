"""CUDA graphs of the batched decode step (teacher/batch_graphs.py), checked against the same step run
eagerly. Both runs are teacher-forced: the eager decoder samples its own frames, and the graph decoder
is forced to emit them, so the sampler's random draws stay out of the comparison.

GPU only. The model is small, but it has the shape that matters: bf16, and routed experts in the int4
layer with 8 experts per token, so 16 slots give N = 128 pairs, past the 64 where the fp32 expert path
calls .tolist() and cannot be captured. Run under the A100 lock:

    D3_TEST_GPU=1 CUDA_VISIBLE_DEVICES=GPU-00000000-0000-0000-0000-000000000100 pytest teacher/tests/test_batch_graphs.py
"""

import contextlib
import copy
import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder

from teacher.batch_decode import BatchDecoder, row_sampling
from teacher.batch_graphs import WARM_UP_RUNS, BatchDecodeGraphs, graph_pool, warm_up_stream
from teacher.engine import SynthesisRequest
from teacher.int4 import Int4MoEExperts
from teacher.int4_kernel import TRITON_AVAILABLE
from teacher.tests.test_batch_decode import build_models, build_prompt, scenario_requests
from teacher.tests.test_engine import CharTokenizer, randomized, tiny_config
from teacher.tests.test_int4_kernel import make_experts

GPU_OK = torch.cuda.is_available() and TRITON_AVAILABLE
needs_gpu = pytest.mark.skipif(
    not GPU_OK, reason="needs a CUDA device and triton (D3_TEST_GPU=1, CUDA_VISIBLE_DEVICES=<A100 UUID>)"
)

# The int4 kernel tests' tolerance: |got - want| <= REL * max|want| (one bf16 rounding, widened 4x).
REL = 2**-6
KV_BUCKETS = (256, 512)
CAPACITY = 512
STEPS = 6


def gpu_config():
    """The tiny config widened to the int4 layout: hidden and expert width are multiples of 128, 16
    routed experts with 8 per token. The tower's dim must equal the backbone's hidden size."""
    config = tiny_config()
    text = dataclasses.replace(
        config.text,
        hidden_size=256,
        num_experts=16,
        num_experts_per_tok=8,
        moe_intermediate_size=256,
    )
    audio_decoder = dataclasses.replace(config.audio_decoder, dim=256)
    return dataclasses.replace(config, text=text, audio_decoder=audio_decoder)


def gpu_model():
    """A bf16 model on the GPU; the routed experts are teacher.int4's layer, as load.py installs them."""
    config = gpu_config()
    torch.manual_seed(0)
    backbone = randomized(FishOmniBackbone(config.text, dtype=torch.bfloat16, device="cuda"))
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.bfloat16, device="cuda"))
    model = FishOmniModel(config, backbone, tower, CharTokenizer()).eval()
    for index, layer in enumerate(backbone.model.layers):
        experts = Int4MoEExperts(16, 256, 256, device="cuda")
        w13_q, w13_s, w2_q, w2_s = make_experts(16, 256, 256, seed=index + 1, device="cuda")
        assert experts.w13_qweight.shape == w13_q.shape and experts.w2_scales.shape == w2_s.shape
        experts.w13_qweight.copy_(w13_q)
        experts.w13_scales.copy_(w13_s)
        experts.w2_qweight.copy_(w2_q)
        experts.w2_scales.copy_(w2_s)
        layer.mlp.experts = experts
    return model


def test_graphs_need_a_decoder_built_with_taps():
    """Runs on CPU: the check is before any capture."""
    _, batch, _ = build_models()
    decoder = BatchDecoder(batch, slots=1, capacity=64, kv_buckets=(64,))
    with pytest.raises(ValueError):
        BatchDecodeGraphs(decoder, debug=True)


def test_each_configuration_is_captured_once():
    """Runs on CPU: a second capture would open another warm-up stream and pool, whose memory (cuBLAS
    workspaces among it) is not given back, so the refusal comes before any CUDA call."""
    _, batch, _ = build_models()
    decoder = BatchDecoder(batch, slots=1, capacity=64, kv_buckets=(64,), taps=True)
    graphs = BatchDecodeGraphs(decoder, debug=True)
    graphs.graphs[64] = object()  # stands for a capture already made
    with pytest.raises(RuntimeError, match="captured already"):
        graphs.capture_all()


class _FakeStream:
    def wait_stream(self, other) -> None:
        pass


class _FakeGraph:
    pass


@pytest.fixture
def fake_cuda(monkeypatch):
    """The CUDA calls capture_all makes, replaced so their bookkeeping runs on CPU: the streams and the pool
    are placeholders, the sync debug mode is a plain value, and nothing is recorded in a graph. The dict
    holds the current mode and every value the mode was set to."""
    state = {"mode": 0, "set": []}

    def set_mode(mode):
        state["mode"] = mode
        state["set"].append(mode)

    monkeypatch.setattr("teacher.batch_graphs.warm_up_stream", lambda: _FakeStream())
    monkeypatch.setattr("teacher.batch_graphs.graph_pool", lambda: "pool")
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: state["mode"])
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", set_mode)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, pool=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    return state


def test_capture_refuses_a_decoder_with_an_active_slot():
    """Runs on CPU: the check comes before any CUDA call. The warm-up writes every slot, and the reset after
    it would park the active one."""
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=256, kv_buckets=(256,), taps=True)
    request = SynthesisRequest(text="b" * 5)
    decoder.admit(0, build_prompt(request, tokenizer, batch.config), row_sampling(request, None))
    graphs = BatchDecodeGraphs(decoder)
    with pytest.raises(RuntimeError, match="no active slot"):
        graphs.capture_all()
    assert bool(decoder.active[0])
    assert graphs.graphs == {}


def test_a_capture_with_fake_cuda_builds_every_bucket_and_restores_the_mode(fake_cuda):
    _, batch, _ = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=128, kv_buckets=(64, 128), taps=True)
    graphs = BatchDecodeGraphs(decoder)
    graphs.capture_all()
    assert sorted(graphs.graphs) == [64, 128]
    assert fake_cuda["set"] == ["error", 0]
    assert fake_cuda["mode"] == 0


@pytest.mark.parametrize("failing", ["warm_up", "capture"])
def test_a_failing_bucket_drops_the_graphs_and_resets_the_decoder(fake_cuda, monkeypatch, failing):
    """All or nothing: when a bucket's warm-up or capture raises, no graph is kept, the decoder is reset (the
    garbage left in its step buffers is cleared), the sync mode is put back, and a retry without the failure
    captures every bucket."""
    _, batch, _ = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=128, kv_buckets=(64, 128), taps=True)
    decoder.frame.fill_(7)
    decoder.out_sampled.fill_(7)
    graphs = BatchDecodeGraphs(decoder)
    real_warm_up, real_capture = BatchDecodeGraphs._warm_up, BatchDecodeGraphs._capture
    second = decoder.buckets[1]

    def broken_warm_up(self, kv_len, stream):
        if kv_len == second:
            raise RuntimeError("warm-up failed")
        return real_warm_up(self, kv_len, stream)

    def broken_capture(self, kv_len, pool):
        if kv_len == second:
            raise RuntimeError("capture failed")
        return real_capture(self, kv_len, pool)

    if failing == "warm_up":
        monkeypatch.setattr(BatchDecodeGraphs, "_warm_up", broken_warm_up)
    else:
        monkeypatch.setattr(BatchDecodeGraphs, "_capture", broken_capture)
    with pytest.raises(RuntimeError, match="failed"):
        graphs.capture_all()
    assert graphs.graphs == {}
    assert fake_cuda["mode"] == 0
    assert not any(decoder._active_host)
    assert int(decoder.frame.abs().sum()) == 0
    assert int(decoder.out_sampled.abs().sum()) == 0

    monkeypatch.setattr(BatchDecodeGraphs, "_warm_up", real_warm_up)
    monkeypatch.setattr(BatchDecodeGraphs, "_capture", real_capture)
    graphs.capture_all()
    assert sorted(graphs.graphs) == [64, 128]


@needs_gpu
def test_capture_warms_up_under_the_sync_guard_and_puts_the_mode_back():
    decoder = BatchDecoder(gpu_model(), slots=2, capacity=CAPACITY, kv_buckets=KV_BUCKETS, taps=True)
    modes = []
    real_device_step = decoder.device_step

    def spy(kv_len):
        modes.append(torch.cuda.get_sync_debug_mode())
        return real_device_step(kv_len)

    decoder.device_step = spy
    graphs = BatchDecodeGraphs(decoder, debug=True)
    graphs.capture_all()
    warm_up_calls = WARM_UP_RUNS * len(decoder.buckets)
    # One eager step outside the guard (it builds the tower's candidate ids), then the warm-up runs under
    # "error" (2): a step that pulls data to the host fails there. The captures (one call each) run with
    # the mode put back.
    assert modes == [0] + [2] * warm_up_calls + [0] * len(decoder.buckets)
    assert torch.cuda.get_sync_debug_mode() == 0
    assert sorted(graphs.graphs) == list(decoder.buckets)


@needs_gpu
def test_captures_in_one_process_share_the_warm_up_stream_and_the_graph_pool():
    first = BatchDecoder(gpu_model(), slots=1, capacity=CAPACITY, kv_buckets=KV_BUCKETS)
    BatchDecodeGraphs(first).capture_all()
    stream, pool = warm_up_stream(), graph_pool()
    second = BatchDecoder(gpu_model(), slots=2, capacity=CAPACITY, kv_buckets=KV_BUCKETS)
    BatchDecodeGraphs(second).capture_all()
    assert warm_up_stream() is stream
    assert graph_pool() == pool


@needs_gpu
def test_a_failing_warm_up_still_puts_the_sync_mode_back():
    decoder = BatchDecoder(gpu_model(), slots=2, capacity=CAPACITY, kv_buckets=KV_BUCKETS, taps=True)

    def broken(kv_len):
        if torch.cuda.get_sync_debug_mode() == 2:  # fails only inside the guarded warm-up
            raise RuntimeError("warm-up failed")
        return real_device_step(kv_len)

    real_device_step = decoder.device_step
    decoder.device_step = broken
    with pytest.raises(RuntimeError, match="warm-up failed"):
        BatchDecodeGraphs(decoder, debug=True).capture_all()
    assert torch.cuda.get_sync_debug_mode() == 0


@needs_gpu
@pytest.mark.parametrize("slots", [1, 16], ids=["1-slot", "16-slots"])
def test_graph_steps_match_eager_steps_under_teacher_forcing(slots):
    template = gpu_model()
    eager = BatchDecoder(copy.deepcopy(template), slots=slots, capacity=CAPACITY, kv_buckets=KV_BUCKETS, taps=True)
    decoder = BatchDecoder(copy.deepcopy(template), slots=slots, capacity=CAPACITY, kv_buckets=KV_BUCKETS, taps=True)
    graphs = BatchDecodeGraphs(decoder, debug=True)
    graphs.capture_all()  # before any request, as in production: the warm-up resets the buffers
    assert sorted(graphs.graphs) == list(KV_BUCKETS)

    tokenizer = CharTokenizer()
    requests = (scenario_requests(False) * 3)[:slots]
    prompts = [build_prompt(request, tokenizer, template.config) for request in requests]
    for slot, (request, prompt) in enumerate(zip(requests, prompts)):
        eager.admit(slot, prompt, row_sampling(request, None))
        decoder.admit(slot, prompt, row_sampling(request, None))

    def compare_steps(count):
        for _ in range(count):
            eager_sampled, _ = eager.step()
            decoder.taps.force_mask.fill_(True)
            decoder.taps.force_frame.copy_(eager_sampled)
            graph_sampled, graph_finite = graphs.step()
            assert graph_sampled.device.type == "cpu"
            assert torch.equal(graph_sampled, eager_sampled)
            want, got = eager.taps.cand_logits, decoder.taps.cand_logits
            bound = REL * float(want.abs().max())
            assert float((got - want).abs().max()) <= bound, "candidate logits differ"
            assert torch.equal(decoder.position, eager.position)

    compare_steps(STEPS)

    # Park one slot and admit a different request into it; the other slots keep decoding.
    eager.park(0)
    decoder.park(0)
    replacement = requests[-1]
    replacement_prompt = build_prompt(replacement, tokenizer, template.config)
    eager.admit(0, replacement_prompt, row_sampling(replacement, None))
    decoder.admit(0, replacement_prompt, row_sampling(replacement, None))
    compare_steps(3)
    assert torch.equal(decoder.history, eager.history)


@needs_gpu
def test_captures_outside_inference_mode_still_work_after_the_batch_graphs():
    # The process's first capture allocates the CUDA generator's graph state, and every later capture
    # updates it in place. Allocated as an inference tensor, it breaks each capture made outside
    # inference mode. Only a fresh process can show this.
    code = (
        "from teacher.tests.test_batch_graphs import *\n"
        "BatchDecodeGraphs(BatchDecoder(gpu_model(), slots=1, capacity=CAPACITY, kv_buckets=KV_BUCKETS)).capture_all()\n"
        "x = torch.zeros(1, device='cuda')\n"
        "with torch.cuda.graph(torch.cuda.CUDAGraph()):\n"
        "    x.add_(1)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert done.returncode == 0, done.stderr[-2000:]

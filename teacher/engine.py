"""Drama 3 teacher inference: one request in, one take out.

Types and the Engine follow .tmp/d3-teacher/engine-interface.md (the HTTP server is
written against the same file).
"""

from __future__ import annotations

import functools
import gc
import importlib
import os
import re
import subprocess
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import fish_speech
import numpy as np
import torch
import torchaudio
import yaml
from loguru import logger
from torch import Tensor
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

from fish_speech.models.text2semantic.errors import InvalidInputError
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni import tower as fish_tower

from teacher.identity import read_revision

# Default sampler: the codebook heads' top_k is min(top_k, 30); fish uses one top_k for
# the main token and the heads, so the cap is applied to the heads only.
CODEBOOK_TOP_K = 30
# top_k for "no cap" on the main token under the default sampler (it must be >= 1).
NO_CAP = 1 << 30
# The codec's causal masks: one shared positions x positions block. Fish builds a 32768 one
# in every Transformer (1 GiB each as bool, 3 GiB for the codec). The codec's three blocks are
# WindowLimitedTransformers, which pass their own mask and never read this one, so the shared
# block costs residency and nothing else. The decoder uses 4 positions per frame, so the frame
# cap below fits in the shared block with room to spare.
CODEC_MASK_POSITIONS = 16384
CODEC_POSITIONS_PER_FRAME = 4
# Longest decode a request can ask for. A whole-codec decode of 2048 frames peaked 7.5 GiB above
# the resident codec on the A100 (measured with the codec alone); decoded in segments the
# temporaries stay near 0.5 GiB at 500, 1000 and 2048 frames alike.
MAX_CODEC_FRAMES = 2048
# Decodes longer than this hand the allocator's cached blocks back once they finish.
DECODE_CACHE_RELEASE_FRAMES = 1000
# Segmented decode. Fish's codec decoder is causal: every conv pads on the left only, and each
# transposed conv upsamples by its rate, so an output sample depends only on the latent steps
# at or before it, and only on those within its left reach. The reach, in latent steps (one step
# is 512 samples; a codec frame is 4 steps, 2048 samples), with rates [8, 8, 4, 2]:
#   first conv, k=7:                                          6
#   block 1, rate 8: transposed conv 1 step, units 78 / 8     = 10.75
#   block 2, rate 8: transposed conv 1 / 8, units 78 / 64     = 1.34
#   block 3, rate 4: transposed conv 1 / 64, units 78 / 256   = 0.32
#   block 4, rate 2: transposed conv 1 / 256, units 78 / 512  = 0.16
#   final conv, k=7 (512 samples per step):                   6 / 512 = 0.01
# The units are the three residual units of each block: their k=7 convs at dilations 1, 3, 9
# reach 6, 18 and 54 samples, 78 in all, at that block's output rate. Total: 18.6 steps, or
# 9514 samples. Perturbing each input step of fish's Decoder at width 32 (the reach does not
# depend on the width) confirmed it: the first sample of step s depends on steps s-19 through s.
# The context is at least twice the reach, in whole frames: 10 frames = 40 steps = 20480 samples.
DECODE_SEGMENT_FRAMES = 128
DECODE_CONTEXT_FRAMES = 10


@contextmanager
def _codebook_top_k_cap(head_width: int):
    """Clamp top_k to CODEBOOK_TOP_K on the codebook heads' draws, leaving the main token's.

    Fish's sampler is replaced for the span of one generate call. The original is read
    when the span opens, so a spy installed before the call sits beneath the cap. The
    head draws are told apart by logits width. top_k can be a 0-dim tensor under CUDA
    graphs, so the clamp stays a tensor op.
    """
    original = fish_tower.sample_top_k_top_p

    def capped(logits, temperature, top_k, top_p, *, check_finite=True):
        if logits.shape[-1] == head_width:
            if isinstance(top_k, Tensor):
                top_k = torch.clamp(top_k, max=CODEBOOK_TOP_K)
            else:
                top_k = min(top_k, CODEBOOK_TOP_K)
        return original(logits, temperature, top_k, top_p, check_finite=check_finite)

    fish_tower.sample_top_k_top_p = capped
    try:
        yield
    finally:
        fish_tower.sample_top_k_top_p = original


class InvalidRequestError(ValueError):
    """The request itself is wrong: prompt too long, codes malformed, parameter out of range."""


# fish_speech is a namespace package at this commit (no __init__.py), so __file__ is None.
FISH_ROOT = Path(next(iter(fish_speech.__path__))).resolve().parent
CODEC_CONFIG = FISH_ROOT / "fish_speech" / "configs" / "modded_dac_vq.yaml"
# YAML 1.1 (PyYAML) reads 1e-5 as a string; the config means a float.
_EXPONENT_FLOAT = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _with_float_exponents(node):
    if isinstance(node, dict):
        return {key: _with_float_exponents(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_with_float_exponents(value) for value in node]
    if isinstance(node, str) and _EXPONENT_FLOAT.fullmatch(node):
        return float(node)
    return node


def _instantiate(node):
    """What hydra's instantiate does for this config: `_target_` builds an object from the
    other keys (recursively); `_partial_` gives functools.partial instead."""
    if isinstance(node, list):
        return [_instantiate(item) for item in node]
    if not isinstance(node, dict):
        return node
    kwargs = {key: _instantiate(value) for key, value in node.items() if not key.startswith("_")}
    target = node.get("_target_")
    if target is None:
        return kwargs
    module_name, _, attribute = target.rpartition(".")
    cls = getattr(importlib.import_module(module_name), attribute)
    if node.get("_partial_"):
        return functools.partial(cls, **kwargs)
    return cls(**kwargs)


def build_codec_module(config_path: Path = CODEC_CONFIG):
    """The codec module from its YAML config (hydra is not installed in the teacher env)."""
    with open(config_path, encoding="utf-8") as config_file:
        node = yaml.safe_load(config_file)
    return _instantiate(_with_float_exponents(node))


def share_causal_masks(codec: torch.nn.Module, positions: int, device) -> int:
    """Give every causal_mask buffer in codec one shared positions x positions block on device.

    Fish's Transformer indexes its mask by position, so the top-left block of a larger mask
    answers the same way for every position below `positions`. Returns the buffer count.
    """
    shared = torch.tril(torch.ones(positions, positions, dtype=torch.bool, device=device))
    holders = [module for module in codec.modules() if "causal_mask" in module._buffers]
    for module in holders:
        module.causal_mask = shared
    return len(holders)


def place_codec(
    codec: torch.nn.Module, device, dtype: torch.dtype, positions: int = CODEC_MASK_POSITIONS
) -> torch.nn.Module:
    """Cast and move the codec. Its 32768 masks are dropped before the move so they never
    reach the device; one shared block replaces them after it (a move would copy each one)."""
    for module in codec.modules():
        if "causal_mask" in module._buffers:
            module.causal_mask = None
    codec.to(device=device, dtype=dtype)
    share_causal_masks(codec, positions, device)
    return codec


@torch.inference_mode()
def load_codec(checkpoint_path: Path, device, dtype: torch.dtype):
    """The Drama 3 codec the way the fish server loads it (fish's load_codec_model): the
    weight norm is folded, the state dict loads strictly, and the module is cast to dtype."""
    codec = build_codec_module()
    state = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    if any("generator" in key for key in state):
        state = {key.replace("generator.", ""): value for key, value in state.items() if "generator." in key}
    rebuilt_buffers = {
        f"{name}.{buffer}" if name else buffer
        for name, module in codec.named_modules()
        for buffer in module._non_persistent_buffers_set
    }
    state = {key: value for key, value in state.items() if key not in rebuilt_buffers}
    codec.load_state_dict(state, strict=True)
    codec.eval()
    for module in list(codec.modules()):
        if is_parametrized(module, "weight"):
            remove_parametrizations(module, "weight", leave_parametrized=True)
        elif hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    return place_codec(codec, device, dtype, positions=CODEC_MASK_POSITIONS)


def decode_in_segments(
    decoder: torch.nn.Module, latents: Tensor, *, segment_steps: int, context_steps: int
) -> Tensor:
    """Decode latents [B, C, steps] piece by piece; returns [B, out, steps * samples_per_step].

    Each piece is decoded with up to context_steps of the latents before it, and the samples
    those context steps produced are dropped. The decoder is causal and its reach fits in the
    context (see DECODE_CONTEXT_FRAMES), so the kept samples equal the whole decode's. The
    samples per step come from the output, so any decoder with a fixed ratio works.
    """
    steps = latents.shape[-1]
    if steps < 1:
        raise ValueError("no latent steps to decode")
    pieces = []
    for start in range(0, steps, segment_steps):
        end = min(start + segment_steps, steps)
        begin = max(0, start - context_steps)
        window = decoder(latents[..., begin:end])
        samples_per_step, remainder = divmod(window.shape[-1], end - begin)
        if remainder:
            raise ValueError(f"decoder made {window.shape[-1]} samples from {end - begin} latent steps")
        pieces.append(window[..., (start - begin) * samples_per_step :])
    return torch.cat(pieces, dim=-1)


def decode_codes(codec, indices: Tensor) -> Tensor:
    """Codes [B, num_codebooks, frames] -> audio [B, out, frames * 2048]. The quantizer's latents
    are computed for the whole sequence, as fish's from_indices does; only the decoder is segmented."""
    latents = codec.quantizer.decode(indices)
    return decode_in_segments(
        codec.decoder,
        latents,
        segment_steps=DECODE_SEGMENT_FRAMES * CODEC_POSITIONS_PER_FRAME,
        context_steps=DECODE_CONTEXT_FRAMES * CODEC_POSITIONS_PER_FRAME,
    )


GIB = 2**30
GPU_HEADROOM_ENV = "D3_GPU_HEADROOM_GIB"
# The rule is 2 GiB free on the card at all times. What the allocator's cap does not reach (the
# CUDA context and other allocations outside PyTorch's caching allocator, about 0.5 GiB with only
# the codec loaded) comes on top, so the override cannot go below MIN_GPU_HEADROOM_GIB.
MIN_GPU_HEADROOM_GIB = 2.5
DEFAULT_GPU_HEADROOM_GIB = 3.0


def gpu_headroom_gib() -> float | None:
    """GiB of the card that stays free of PyTorch's allocator (D3_GPU_HEADROOM_GIB overrides).

    None (no cap) off this machine (D3_GPU_LOCAL=0, Colab) unless the variable is set: the cap guards a
    card shared with other sessions under Windows, which has no expandable_segments; a Colab card is
    the run's alone, and on an L4 (22.5 GiB) 3 GiB of it is too much to hold back."""
    from teacher.gpu_lock import gpu_local

    raw = os.environ.get(GPU_HEADROOM_ENV)
    if raw is None:
        return DEFAULT_GPU_HEADROOM_GIB if gpu_local() else None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{GPU_HEADROOM_ENV} must be a number of GiB; got {raw!r}") from None
    floor = MIN_GPU_HEADROOM_GIB if gpu_local() else 0.0
    if not value >= floor:
        raise ValueError(f"{GPU_HEADROOM_ENV} must be >= {floor}; got {raw!r}")
    return value


def cap_device_memory(device: torch.device, headroom_gib: float | None) -> float | None:
    """Cap PyTorch's allocator on device so that headroom_gib of the card is never allocated by it.
    Returns the fraction of the card the allocator may use. Windows' PyTorch does not support
    expandable_segments, so this cap is the guard. headroom_gib None (gpu_headroom_gib off this
    machine) sets no cap and returns None."""
    if headroom_gib is None:
        return None
    if device.index is None:  # set_per_process_memory_fraction refuses a bare "cuda"
        device = torch.device("cuda", torch.cuda.current_device())
    total_gib = torch.cuda.get_device_properties(device).total_memory / GIB
    if not 0 <= headroom_gib < total_gib:
        raise ValueError(
            f"headroom of {headroom_gib} GiB leaves nothing of the {total_gib:.2f} GiB card to allocate"
        )
    fraction = 1 - headroom_gib / total_gib
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return fraction


def _fish_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(FISH_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _check_parameters(request: "SynthesisRequest") -> None:
    if not request.temperature > 0:
        raise InvalidRequestError(f"temperature must be > 0; got {request.temperature}")
    if not 0 < request.top_p <= 1:
        raise InvalidRequestError(f"top_p must be in (0, 1]; got {request.top_p}")
    if request.top_k is not None and request.top_k < 1:
        raise InvalidRequestError(f"top_k must be >= 1 or None; got {request.top_k}")
    if request.epsilon_cutoff is not None and not 0 <= request.epsilon_cutoff < 1:
        raise InvalidRequestError(
            f"epsilon_cutoff must be in [0, 1) or None; got {request.epsilon_cutoff}"
        )
    if request.max_new_tokens < 1:
        raise InvalidRequestError(f"max_new_tokens must be >= 1; got {request.max_new_tokens}")


@dataclass
class Take:
    text: str  # may carry <|speaker:N|>
    codes: Tensor  # [num_codebooks, T] long, CPU


@dataclass
class SynthesisRequest:
    text: str
    references: list[Take] = field(default_factory=list)
    previous_takes: list[Take] = field(default_factory=list)  # completed turns, oldest first
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int | None = None  # main token only; None = no cap
    epsilon_cutoff: float | None = None  # None = fish default sampler; a value = reference sampling
    max_new_tokens: int = 2048


@dataclass
class SynthesisResult:
    audio: np.ndarray  # float32 mono
    sample_rate: int
    codes: Tensor  # [num_codebooks, frames] long, CPU
    finish_reason: str  # "eos" | "length"
    completion_tokens: int  # generated frames
    timings: dict


def codec_samples(codec, wav: np.ndarray, sample_rate: int) -> Tensor:
    """wav (float samples, [samples] or [samples, channels]) -> [samples] float32 on CPU at the codec's rate:
    channels averaged, resampled when the rate differs. What encode_with_codec feeds the codec."""
    samples = torch.as_tensor(np.asarray(wav, dtype=np.float32))
    if samples.ndim == 2:
        samples = samples.mean(dim=1)
    elif samples.ndim != 1:
        raise InvalidRequestError(
            f"wav must be [samples] or [samples, channels]; got {tuple(samples.shape)}"
        )
    if samples.numel() == 0:
        raise InvalidRequestError("reference audio is empty")
    if sample_rate != codec.sample_rate:
        resample = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=codec.sample_rate)
        samples = resample(samples)
    return samples


def encode_batch_with_codec(codec, batch: list[Tensor]) -> list[Tensor]:
    """Several codec_samples outputs -> their codes [num_codebooks, T_i] long on CPU, in one codec call.

    The clips are right-padded with zeros to the longest and each one's codes are cut to its own frame count
    (the codec's lengths output, ceil(samples / frame length), the frame count a single call gives). The codec's
    encoder and quantizer are causal, so padding on the right does not change a clip's frames: fp32 on CPU,
    three clips of 1.1 to 3 s, batched codes equal the one-at-a-time codes exactly (2026-12-02 probe). In bf16
    on a GPU, other kernels for another batch shape could round differently; not measured."""
    parameter = next(codec.parameters())
    lengths = [int(x.shape[0]) for x in batch]
    audios = torch.zeros(len(batch), 1, max(lengths), dtype=parameter.dtype, device=parameter.device)
    for row, x in enumerate(batch):
        audios[row, 0, : lengths[row]] = x.to(device=parameter.device, dtype=parameter.dtype)
    with torch.inference_mode():
        indices, frames = codec.encode(audios, torch.tensor(lengths, device=parameter.device, dtype=torch.long))
    indices = indices.long().cpu()
    return [indices[row, :, : int(frames[row])].clone() for row in range(len(batch))]


def encode_with_codec(codec, wav: np.ndarray, sample_rate: int) -> Tensor:
    """Reference audio -> codes [num_codebooks, T] long on CPU, with a loaded codec.

    wav is float samples, [samples] or [samples, channels]; channels are averaged and
    the audio is resampled to the codec's rate before encoding (codec_samples). Engine.encode_audio
    comes through here; datagen.real_speech encode batches with encode_batch_with_codec.
    """
    samples = codec_samples(codec, wav, sample_rate)
    parameter = next(codec.parameters())
    audios = samples.to(device=parameter.device, dtype=parameter.dtype)[None, None]
    lengths = torch.tensor([audios.shape[-1]], device=parameter.device, dtype=torch.long)
    with torch.inference_mode():
        indices, _ = codec.encode(audios, lengths)
    return indices[0].long().cpu()


class Engine:
    def __init__(self, model, tokenizer, codec, info: dict) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.codec = codec
        self._info = dict(info)
        self._cache_release_due = False  # set by a failed request; see synthesize
        self._graph_sets: dict = {}  # sampler -> graphs
        self._graph_cache = None  # weakref to a cache tensor the kept graphs captured
        self._graph_pool = None  # one memory pool for every set; only one runs at a time
        tower = model.audio_decoder
        # The main token is drawn over eos + the semantic band; each codebook head over
        # vocab_size. The codebook cap tells the two apart by width, so they must differ.
        self._main_width = 1 + (tower.semantic_end - tower.semantic_begin + 1)
        self._head_width = model.config.audio_decoder.vocab_size
        if self._main_width == self._head_width:
            raise ValueError(
                f"main-token width {self._main_width} equals codebook-head width; "
                "the codebook cap cannot tell them apart"
            )

    @classmethod
    def from_parts(cls, model, tokenizer, codec, info: dict) -> "Engine":
        return cls(model, tokenizer, codec, info)

    @classmethod
    def load(cls, checkpoint_dir, device: str = "cuda:0", *, offload: bool = False) -> "Engine":
        """offload: see teacher.load.load_teacher; such an engine serves teacher-forced extraction only."""
        # The int4 loader lives on branch d3-teacher/01-int4-loader; imported here until merged.
        from teacher.load import load_teacher

        checkpoint_dir = Path(checkpoint_dir)
        # The revision is read first: a broken identity file stops the load before any weight is read.
        checkpoint_revision = read_revision(checkpoint_dir)
        # The cap comes before any weight, so the loads are under it.
        headroom_gib = memory_fraction = None
        if torch.device(device).type == "cuda":
            headroom_gib = gpu_headroom_gib()
            memory_fraction = cap_device_memory(torch.device(device), headroom_gib)
        model = load_teacher(checkpoint_dir, device, dtype=torch.bfloat16, offload=offload)
        codec = load_codec(checkpoint_dir / "codec.pth", device, model.dtype)
        info = {
            "checkpoint": str(checkpoint_dir),
            "checkpoint_revision": checkpoint_revision,
            "fish_speech_commit": _fish_commit(),
            "torch": torch.__version__,
            "device": device,
            "gpu_headroom_gib": headroom_gib,
            "memory_fraction": memory_fraction,
            "offload": offload,
        }
        return cls.from_parts(model, model.tokenizer, codec, info)

    def info(self) -> dict:
        return dict(self._info)

    def encode_audio(self, wav: np.ndarray, sample_rate: int) -> Tensor:
        """Reference audio -> codes [num_codebooks, T] long on CPU（见 encode_with_codec）。"""
        return encode_with_codec(self.codec, wav, sample_rate)

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if self._cache_release_due:
            # The failed request's frames held its tensors until its traceback was dropped; they
            # are free now. This runs before the clock starts, so it is in no timing.
            gc.collect()
            torch.cuda.empty_cache()
            self._cache_release_due = False
        if self._info.get("offload"):
            raise RuntimeError("this engine was loaded with offload=True (extraction only): its tower is on the CPU")
        started = time.perf_counter()
        _check_parameters(request)
        try:
            prompt = fish_generate.build_drama3_prompt(
                request.text,
                self.tokenizer,
                self.model.config,
                [take.text for take in request.references],
                [take.codes for take in request.references],
                [(take.text, take.codes) for take in request.previous_takes],
            )
        except InvalidInputError as error:
            raise InvalidRequestError(str(error)) from error
        transform = getattr(self.model, "prompt_transform", None)  # 拆字版学生（student/char_split.py）
        if transform is not None:
            prompt = transform(prompt)
        rows = len(prompt)
        # Caches grow past this capacity and drop the CUDA graphs, so a request stays inside it.
        limit = fish_generate.Drama3DecodeGraphs.graph_capacity(self.model)
        room = limit - rows
        if room < 1:
            raise InvalidRequestError(
                f"prompt has {rows} rows and the decoder holds {limit} positions; no room to generate"
            )
        budget = min(request.max_new_tokens, room, MAX_CODEC_FRAMES)
        if budget < request.max_new_tokens:
            cause = (
                f"the prompt has {rows} rows and the decoder holds {limit} positions"
                if budget == room
                else f"the codec decodes at most {MAX_CODEC_FRAMES} frames"
            )
            logger.warning(f"max_new_tokens={request.max_new_tokens} clamped to {budget}: {cause}")
        if request.epsilon_cutoff is None:
            top_k = NO_CAP if request.top_k is None else request.top_k
        else:
            # Reference sampling reads top_k < 1 as no cap.
            top_k = 0 if request.top_k is None else request.top_k
        # Set per request: each sampler has its own CUDA graphs (see _decode_graphs).
        self.model.audio_decoder.reference_sampling = (
            None if request.epsilon_cutoff is None else "argmax"
        )
        try:
            with _codebook_top_k_cap(self._head_width):
                # Graph capture (or cache allocation) happens here, before generate_drama3 would
                # do it, so its time can be left out of the prefill and generate timings.
                setup_started = time.perf_counter()
                graphs = self._decode_graphs(rows + budget)
                if graphs is None:
                    fish_generate.ensure_drama3_caches(self.model, rows + budget)
                self._synchronize()  # queued capture work counts as setup, not prefill
                setup_s = time.perf_counter() - setup_started
                with self._decode_clock(graphs) as clock:
                    frames, finish_reason = fish_generate.generate_drama3(
                        self.model,
                        prompt,
                        max_new_tokens=budget,
                        temperature=request.temperature,
                        top_k=top_k,
                        top_p=request.top_p,
                        epsilon_cutoff=request.epsilon_cutoff,
                    )
                generate_end = time.perf_counter()
            codes = frames[:, 1:].T.contiguous()
            audio = np.zeros(0, dtype=np.float32)
            decode_audio_s = 0.0
            if codes.shape[1]:
                # fish's server decodes under autocast in the codec's dtype; CPU runs stay plain.
                parameter = next(self.codec.parameters())
                device = parameter.device
                decode_begin = time.perf_counter()
                with torch.inference_mode(), torch.autocast(
                    device.type, dtype=parameter.dtype, enabled=device.type == "cuda"
                ):
                    decoded = decode_codes(self.codec, codes[None].to(device))[0, 0]
                audio = decoded.float().cpu().numpy()
                decode_audio_s = time.perf_counter() - decode_begin
        except BaseException:
            # A failed capture, generate or decode can leave the graphs half built and the decoder's
            # temporaries alive. The error goes up unchanged. The cache is released again at the start
            # of the next request, once this traceback (and the frames it keeps alive) is dropped.
            self.model.decode_graphs = None
            self._drop_graph_sets()
            # The KV caches go too: a non-finite step leaves NaN rows in them, and those reach later
            # requests even where the attention mask hides them. The next request builds new ones.
            self.model.cache_capacity = 0
            self._cache_release_due = True
            try:
                torch.cuda.empty_cache()
            except Exception as release_error:
                # The request's own error is the one that goes up; the next request tries again.
                # Only the type is logged: a traceback here would carry the request's text.
                logger.error(f"releasing the CUDA cache after a failed request failed: {type(release_error).__name__}")
            raise
        decode_started = clock.get("decode_started", generate_end)
        prefill_s = decode_started - started - setup_s
        generate_s = generate_end - decode_started
        if codes.shape[1] > DECODE_CACHE_RELEASE_FRAMES:
            # A long take leaves cached blocks behind; hand them back.
            torch.cuda.empty_cache()
        return SynthesisResult(
            audio=audio,
            sample_rate=self.codec.sample_rate,
            codes=codes,
            finish_reason=finish_reason,
            completion_tokens=codes.shape[1],
            timings={
                "prefill_s": prefill_s,
                "generate_s": generate_s,
                "decode_audio_s": decode_audio_s,
                "prompt_rows": rows,
                "graph": graphs is not None,
                "setup_s": setup_s,
            },
        )

    @contextmanager
    def _decode_clock(self, graphs):
        """Stamp the first decode step: graph replays start in graphs.start, eager decode
        in tower.decode_step. The stamp waits for queued prefill work on CUDA."""
        clock: dict[str, float] = {}
        if graphs is not None:
            owner, name = graphs, "start"
        else:
            owner, name = self.model.audio_decoder, "decode_step"
        original = getattr(owner, name)

        def stamped(*args, **kwargs):
            if "decode_started" not in clock:
                self._synchronize()  # the prefill's queued work ends before the stamp
                clock["decode_started"] = time.perf_counter()
            return original(*args, **kwargs)

        setattr(owner, name, stamped)
        try:
            yield clock
        finally:
            delattr(owner, name)

    def _decode_graphs(self, capacity: int):
        """The CUDA graphs for the sampler now set on the tower, captured once per sampler.

        fish holds one graph set and recaptures it whenever the sampler changes. Each capture
        warms up on a new CUDA stream and what was used there is not given back, so requests
        that alternate samplers run the card out of memory. Keeping a set per sampler, all in
        one graph pool, captures each exactly once.
        """
        # A graph holds the addresses of the cache buffers it captured. Whoever replaces the
        # caches (a growth, or another decoder taking the model over) makes every set stale.
        if self._graph_sets and self._graph_cache() is not self._tower_cache():
            self._drop_graph_sets()
        sampler = self.model.audio_decoder.reference_sampling
        self.model.decode_graphs = self._graph_sets.get(sampler)
        with self._shared_graph_pool():
            graphs = fish_generate.Drama3DecodeGraphs.for_model(self.model, capacity)
        if graphs is not None:
            self._graph_sets[sampler] = graphs
            cache = self._tower_cache()  # None only when nothing allocated caches (fakes)
            # Weak, so that replaced buffers are free to go.
            self._graph_cache = weakref.ref(cache) if cache is not None else lambda: None
        return graphs

    def _tower_cache(self):
        return self.model.audio_decoder.shared_layers[0].transformer_layer.attention.k_cache

    def _drop_graph_sets(self) -> None:
        self._graph_sets.clear()
        self._graph_pool = None
        self.model.decode_graphs = None

    @contextmanager
    def _shared_graph_pool(self):
        """Graph sets built inside take their memory from the engine's one pool."""
        original = torch.cuda.graph_pool_handle

        def handle():
            if self._graph_pool is None:
                self._graph_pool = original()
            return self._graph_pool

        torch.cuda.graph_pool_handle = handle
        try:
            yield
        finally:
            torch.cuda.graph_pool_handle = original

    def _synchronize(self) -> None:
        device = self.model.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)

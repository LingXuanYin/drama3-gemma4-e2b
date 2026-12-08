import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import functools
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni import tower as fish_tower
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.config import (
    AudioDecoderConfig,
    FishOmniConfig,
    FishOmniTextConfig,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
import torchaudio
from fish_speech.models.dac.modded_dac import ModelArgs, Transformer
from loguru import logger

import teacher.engine as engine_module
import teacher.load as load_module
from teacher.engine import (
    CODEC_MASK_POSITIONS,
    CODEC_POSITIONS_PER_FRAME,
    DECODE_CACHE_RELEASE_FRAMES,
    MAX_CODEC_FRAMES,
    Engine,
    InvalidRequestError,
    SynthesisRequest,
    Take,
    build_codec_module,
    load_codec,
    place_codec,
    share_causal_masks,
)
from teacher.identity import IdentityError


class ConfigProbe:
    """A `_target_` for the codec-config test: keeps whatever keywords it is built with."""

    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)

NUM_CODEBOOKS = 3
SEMANTIC_START = 32
SEMANTIC_END = 39
EOS = 2
MAIN_WIDTH = 1 + (SEMANTIC_END - SEMANTIC_START + 1)  # eos + the semantic band
HEAD_WIDTH = 8  # the audio decoder's vocab_size: width of every codebook head
CODEC_RATE = 16000
HOP = 160


def tiny_config() -> FishOmniConfig:
    text = FishOmniTextConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        rms_norm_eps=1e-6,
        # The fixed TTS instruction alone is ~140 rows under the per-character tokenizer.
        max_position_embeddings=1024,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
    )
    audio_decoder = AudioDecoderConfig(
        dim=16,
        intermediate_size=32,
        n_head=2,
        n_local_heads=1,
        head_dim=8,
        norm_eps=1e-6,
        rope_base=10000.0,
        rotary_percent=0.5,
        vocab_size=HEAD_WIDTH,
        num_codebooks=NUM_CODEBOOKS,
        shared_enrichment_layers=2,
        vq_backbone_codebooks=1,
    )
    return FishOmniConfig(
        text=text,
        audio_decoder=audio_decoder,
        semantic_start_token_id=SEMANTIC_START,
        semantic_end_token_id=SEMANTIC_END,
        eos_token_id=EOS,
    )


def randomized(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0, 0.1)
    return module.eval()


class CharTokenizer:
    """One token per character; records each literal the prompt builder encodes."""

    SPECIAL = {
        "<|semantic:0|>": SEMANTIC_START,
        "<|semantic:7|>": SEMANTIC_END,
        "<|im_end|>": EOS,
    }

    def __init__(self) -> None:
        self.literals: list[str] = []

    def token_to_id(self, token: str) -> int | None:
        return self.SPECIAL.get(token)

    def encode(self, text: str) -> SimpleNamespace:
        self.literals.append(text)
        # Ids 3..29: never the eos or a semantic id.
        return SimpleNamespace(ids=[3 + ord(char) % 27 for char in text])


class FakeQuantizer:
    """decode() gives each frame CODEC_POSITIONS_PER_FRAME latent steps, as the real 2x2
    downsampling does, each carrying the frame's first code."""

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return indices[:, :1].float().repeat_interleave(CODEC_POSITIONS_PER_FRAME, dim=-1)


class FakeDecoder(nn.Module):
    """Each latent step decodes to HOP // CODEC_POSITIONS_PER_FRAME samples, so a frame gives HOP.
    It records the latent-step count of every call, and raises `error` on calls while it is set."""

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))
        self.calls: list[int] = []
        self.error: BaseException | None = None

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if self.error is not None:
            raise self.error
        self.calls.append(latents.shape[-1])
        return self.gain * latents.repeat_interleave(HOP // CODEC_POSITIONS_PER_FRAME, dim=-1)


class FakeCodec(nn.Module):
    """Stands in for the DAC codec: T frames decode to T * HOP samples."""

    sample_rate = CODEC_RATE

    def __init__(self) -> None:
        super().__init__()
        self.encoded_inputs: list[torch.Tensor] = []
        self.quantizer = FakeQuantizer()
        self.decoder = FakeDecoder()

    def encode(self, audio: torch.Tensor, lengths: torch.Tensor):
        self.encoded_inputs.append(audio.detach().clone())
        frames = -(-audio.shape[-1] // HOP)
        return torch.zeros(1, NUM_CODEBOOKS, frames, dtype=torch.long), lengths


def make_engine(codec: nn.Module | None = None, tokenizer=None) -> Engine:
    config = tiny_config()
    backbone = randomized(FishOmniBackbone(config.text, dtype=torch.float32))
    audio_decoder = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    tokenizer = tokenizer or CharTokenizer()
    model = FishOmniModel(config, backbone, audio_decoder, tokenizer).eval()
    info = {"checkpoint": "tiny", "device": "cpu", "torch": torch.__version__}
    return Engine.from_parts(model, tokenizer, codec or FakeCodec(), info)


def main_token_sampler(index: int):
    """Stands in for fish's sampler: the main token draws candidate `index`, heads draw 0."""

    def sampler(logits, temperature, top_k, top_p, *, check_finite=True):
        pick = index if logits.shape[-1] == MAIN_WIDTH else 0
        return torch.full(logits.shape[:-1], pick, dtype=torch.long)

    return sampler


def test_stops_at_the_length_limit_with_one_frame_per_budget_step():
    engine = make_engine()
    sampler = main_token_sampler(index=1)  # never eos

    with patch.object(fish_tower, "sample_top_k_top_p", sampler):
        result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=4))

    assert result.finish_reason == "length"
    assert result.completion_tokens == 4
    assert result.codes.shape == (NUM_CODEBOOKS, 4)
    assert result.codes.dtype == torch.long and result.codes.device.type == "cpu"
    assert result.audio.dtype == np.float32 and result.audio.shape == (4 * HOP,)
    assert result.sample_rate == CODEC_RATE


def test_eos_on_the_first_step_gives_no_frames_and_no_audio():
    codec = FakeCodec()
    engine = make_engine(codec=codec)
    sampler = main_token_sampler(index=0)  # candidate 0 is the eos token

    with patch.object(fish_tower, "sample_top_k_top_p", sampler):
        result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=4))

    assert result.finish_reason == "eos"
    assert result.completion_tokens == 0
    assert result.codes.shape == (NUM_CODEBOOKS, 0)
    assert result.audio.shape == (0,) and result.audio.dtype == np.float32
    assert codec.decoder.calls == []


def test_references_then_previous_takes_then_the_text_go_into_the_prompt():
    tokenizer = CharTokenizer()
    engine = make_engine(tokenizer=tokenizer)
    prompts = []
    generate = fish_generate.generate_drama3

    def recording_generate(model, prompt, **kwargs):
        prompts.append(prompt)
        return generate(model, prompt, **kwargs)

    request = SynthesisRequest(
        text="final line",
        references=[Take("ref line", torch.full((NUM_CODEBOOKS, 3), 1))],
        previous_takes=[Take("earlier line", torch.full((NUM_CODEBOOKS, 2), 2))],
        max_new_tokens=2,
    )
    with patch.object(fish_generate, "generate_drama3", recording_generate), patch.object(
        fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)
    ):
        engine.synthesize(request)

    prompt = prompts[0]
    audio_rows = prompt[prompt[:, 0] >= SEMANTIC_START]
    # Column 1 of an audio row is its codebook-0 code: the reference's frames, then the take's.
    assert audio_rows[:, 1].tolist() == [1, 1, 1, 2, 2]

    def first_literal(fragment: str) -> int:
        return next(i for i, literal in enumerate(tokenizer.literals) if fragment in literal)

    assert first_literal("ref line") < first_literal("earlier line") < first_literal("final line")


def recording_sampler(calls: list):
    """Like main_token_sampler, but records (logits width, top_k, top_p) of every call."""

    def sampler(logits, temperature, top_k, top_p, *, check_finite=True):
        calls.append((logits.shape[-1], int(top_k), float(top_p)))
        pick = 1 if logits.shape[-1] == MAIN_WIDTH else 0
        return torch.full(logits.shape[:-1], pick, dtype=torch.long)

    return sampler


@pytest.mark.parametrize("epsilon", [0.0, 0.01])
def test_a_given_epsilon_cutoff_uses_reference_sampling_and_the_next_default_request_does_not(
    epsilon,
):
    engine = make_engine()
    modes = []
    generate = fish_generate.generate_drama3

    def watching(model, prompt, **kwargs):
        modes.append(model.audio_decoder.reference_sampling)
        return generate(model, prompt, **kwargs)

    default_calls, reference_calls = [], []

    def reference_spy(
        logits, temperature, top_k, top_p, epsilon_cutoff, *, legal_column_count=None, check_finite=True
    ):
        reference_calls.append((logits.shape[-1], float(epsilon_cutoff)))
        pick = 1 if logits.shape[-1] == MAIN_WIDTH else 0
        return torch.full(logits.shape[:-1], pick, dtype=torch.long)

    with patch.object(fish_generate, "generate_drama3", watching), patch.object(
        fish_tower, "sample_top_k_top_p", recording_sampler(default_calls)
    ), patch.object(fish_tower, "reference_sample", reference_spy):
        engine.synthesize(SynthesisRequest(text="hi", epsilon_cutoff=epsilon, max_new_tokens=1))
        assert modes == ["argmax"]
        assert default_calls == []
        assert reference_calls[0] == (MAIN_WIDTH, pytest.approx(epsilon))

        reference_calls.clear()
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=1))
        assert modes == ["argmax", None]
        assert reference_calls == []
        assert default_calls


@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": 0.0},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"top_k": 0},
        {"epsilon_cutoff": 1.0},
        {"epsilon_cutoff": -0.1},
        {"max_new_tokens": 0},
    ],
)
def test_out_of_range_parameters_are_invalid_requests(bad):
    engine = make_engine()
    with pytest.raises(InvalidRequestError):
        engine.synthesize(SynthesisRequest(text="hi", **bad))


@pytest.mark.parametrize("text", ["", "   ", "<|speaker:16|> hi"])
def test_fish_text_errors_are_invalid_requests(text):
    engine = make_engine()
    with pytest.raises(InvalidRequestError):
        engine.synthesize(SynthesisRequest(text=text))


def test_malformed_reference_codes_are_an_invalid_request():
    engine = make_engine()
    bad_reference = Take("ref", torch.zeros(NUM_CODEBOOKS - 1, 3, dtype=torch.long))
    with pytest.raises(InvalidRequestError, match="codes"):
        engine.synthesize(SynthesisRequest(text="hi", references=[bad_reference]))


def test_a_prompt_over_8192_rows_is_an_invalid_request():
    engine = make_engine()
    with pytest.raises(InvalidRequestError, match="rows"):
        engine.synthesize(SynthesisRequest(text="x" * 8200, max_new_tokens=1))


def test_a_prompt_that_leaves_no_room_to_generate_is_an_invalid_request():
    engine = make_engine()
    with pytest.raises(InvalidRequestError):
        engine.synthesize(SynthesisRequest(text="x" * 1000, max_new_tokens=1))


def test_max_new_tokens_is_clamped_to_the_room_the_prompt_leaves():
    engine = make_engine()
    capacity = tiny_config().text.max_position_embeddings
    prompt_rows = len(fish_generate.build_drama3_prompt("hi", CharTokenizer(), engine.model.config))

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=5000))

    assert result.finish_reason == "length"
    assert result.completion_tokens == capacity - prompt_rows


def test_a_tokenizer_config_mismatch_is_not_reported_as_a_request_error():
    class MismatchedTokenizer(CharTokenizer):
        def token_to_id(self, token):
            return 5 if token == "<|im_end|>" else super().token_to_id(token)

    engine = make_engine(tokenizer=MismatchedTokenizer())
    with pytest.raises(ValueError) as error:
        engine.synthesize(SynthesisRequest(text="hi"))
    assert type(error.value) is ValueError


def test_tensor_parameters_as_in_a_cuda_graph_are_capped_the_same_way(monkeypatch):
    """Drama3DecodeGraphs.run calls decode_step with 0-dim tensors; the cap must keep them tensors."""
    engine = make_engine()
    config = engine.model.config
    calls = []

    def one_step_generate(model, prompt, *, max_new_tokens, temperature, top_k, top_p, **_):
        tower = model.audio_decoder
        tower.decode_step(
            torch.randn(1, config.text.vocab_size),
            torch.randn(1, config.audio_decoder.dim),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, 1 + NUM_CODEBOOKS, dtype=torch.long),
            torch.full((fish_tower.RAS_WINDOW_FRAMES,), -1, dtype=torch.long),
            temperature=torch.tensor(temperature),
            top_k=torch.tensor(top_k),
            top_p=torch.tensor(top_p),
            check_finite=False,
        )
        return torch.zeros(1, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"

    def recording(logits, temperature, top_k, top_p, *, check_finite=True):
        calls.append((logits.shape[-1], isinstance(top_k, torch.Tensor), int(top_k), float(top_p)))
        pick = 1 if logits.shape[-1] == MAIN_WIDTH else 0
        return torch.full(logits.shape[:-1], pick, dtype=torch.long)

    monkeypatch.setattr(fish_generate, "generate_drama3", one_step_generate)
    with patch.object(fish_tower, "sample_top_k_top_p", recording):
        engine.synthesize(SynthesisRequest(text="hi", top_k=50, top_p=0.9, max_new_tokens=1))

    # The tensor holds float32: 0.9 reads back as 0.8999999761581421.
    main_first_draws = [(t, k) for w, t, k, p in calls if w == MAIN_WIDTH and p == pytest.approx(0.9)]
    head_draws = [(t, k) for w, t, k, p in calls if w == HEAD_WIDTH]
    assert main_first_draws == [(True, 50)]
    assert head_draws == [(True, 30)] * (NUM_CODEBOOKS - 1)


@pytest.mark.parametrize(
    "top_k, main_limit, head_limit",
    [
        (None, None, 30),  # main unlimited; heads default to 30
        (5, 5, 5),
        (30, 30, 30),
        (50, 50, 30),  # heads capped at 30, main keeps 50
    ],
)
def test_top_k_is_the_main_token_limit_and_heads_stop_at_30(top_k, main_limit, head_limit):
    engine = make_engine()
    calls = []
    request = SynthesisRequest(text="hi", top_k=top_k, top_p=0.9, max_new_tokens=1)

    with patch.object(fish_tower, "sample_top_k_top_p", recording_sampler(calls)):
        engine.synthesize(request)

    # The first main draw uses the request's top_p; fish's repetition retry uses its own 0.95.
    main_first_draws = [k for width, k, p in calls if width == MAIN_WIDTH and p == 0.9]
    head_draws = [k for width, k, p in calls if width == HEAD_WIDTH]
    assert len(main_first_draws) == 1 and len(head_draws) == NUM_CODEBOOKS - 1
    if main_limit is None:
        assert main_first_draws[0] == 1 << 30  # the default main token is uncapped (2**30)
    else:
        assert main_first_draws == [main_limit]
    assert set(head_draws) == {head_limit}


def test_encode_audio_resamples_to_the_codec_rate_and_returns_cpu_codes():
    codec = FakeCodec()
    engine = make_engine(codec=codec)

    codes = engine.encode_audio(np.zeros(8000, dtype=np.float32), 8000)

    assert codec.encoded_inputs[0].shape[-1] == CODEC_RATE  # one second, now at 16 kHz
    assert codes.shape == (NUM_CODEBOOKS, CODEC_RATE // HOP)
    assert codes.dtype == torch.long and codes.device.type == "cpu"


def test_stereo_reference_is_mixed_to_mono_before_encoding():
    codec = FakeCodec()
    engine = make_engine(codec=codec)
    stereo = np.stack([np.ones(CODEC_RATE), 3 * np.ones(CODEC_RATE)], axis=1).astype(np.float32)

    engine.encode_audio(stereo, CODEC_RATE)

    mixed = codec.encoded_inputs[0]
    assert mixed.shape == (1, 1, CODEC_RATE)
    assert torch.allclose(mixed, torch.full_like(mixed, 2.0))


def test_timings_name_the_phases_the_prompt_rows_and_whether_a_cuda_graph_ran():
    engine = make_engine()

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=3))

    timings = result.timings
    rows = len(fish_generate.build_drama3_prompt("hi", CharTokenizer(), engine.model.config))
    assert timings["prompt_rows"] == rows
    assert timings["graph"] is False  # the CPU path never captures a CUDA graph
    for phase in ("prefill_s", "generate_s", "decode_audio_s", "setup_s"):
        assert timings[phase] >= 0.0
    assert timings["generate_s"] > 0.0


def test_codec_config_builds_targets_partials_and_anchors_with_float_exponents(tmp_path):
    config = tmp_path / "codec.yaml"
    config.write_text(
        "_target_: teacher.tests.test_engine.ConfigProbe\n"
        "norm_eps: 1e-5\n"
        "inner: &inner\n"
        "  _target_: teacher.tests.test_engine.ConfigProbe\n"
        "  name: inner\n"
        "reused: *inner\n"
        "make_partial:\n"
        "  _target_: teacher.tests.test_engine.ConfigProbe\n"
        "  _partial_: true\n"
        "  name: partial\n",
        encoding="utf-8",
    )

    root = build_codec_module(config)

    assert isinstance(root, ConfigProbe)
    assert root.norm_eps == 1e-5 and isinstance(root.norm_eps, float)
    assert root.inner.name == "inner" and root.reused.name == "inner"
    assert isinstance(root.make_partial, functools.partial)
    assert root.make_partial().name == "partial"


def test_a_cuda_graph_run_is_reported_as_graph_and_its_first_start_stamps_decode(monkeypatch):
    engine = make_engine()

    class StubGraphs:
        def __init__(self) -> None:
            self.starts: list[tuple] = []

        def start(self, *args) -> None:
            self.starts.append(args)

    stub = StubGraphs()
    monkeypatch.setattr(
        fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(lambda model, capacity: stub)
    )

    def graph_generate(model, prompt, *, max_new_tokens, **_):
        # generate_drama3 calls graphs.start once, after prefill and before the first step.
        stub.start(torch.zeros(1), 0, prompt, 1.0, 1, 0.9, 0.0)
        return torch.zeros(max_new_tokens, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"

    monkeypatch.setattr(fish_generate, "generate_drama3", graph_generate)

    result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert result.timings["graph"] is True
    assert len(stub.starts) == 1
    assert "start" not in vars(stub)  # the timing hook is taken away after the call
    assert result.completion_tokens == 2


class MaskHolder(nn.Module):
    """A module with a causal_mask buffer of its own, as fish's Transformer has."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer(
            "causal_mask", torch.tril(torch.ones(size, size, dtype=torch.bool)), persistent=False
        )


def test_share_causal_masks_gives_every_mask_one_storage_of_the_given_size():
    codec = nn.Sequential(MaskHolder(8), nn.Linear(2, 2), MaskHolder(8), MaskHolder(8))

    assert share_causal_masks(codec, positions=4, device="cpu") == 3

    masks = [module.causal_mask for module in codec if isinstance(module, MaskHolder)]
    assert all(mask.shape == (4, 4) for mask in masks)
    assert len({mask.data_ptr() for mask in masks}) == 1
    assert torch.equal(masks[0], torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_place_codec_keeps_the_masks_shared_after_the_move_and_the_cast():
    codec = nn.Sequential(MaskHolder(8), nn.Linear(2, 2), MaskHolder(8))

    placed = place_codec(codec, "cpu", torch.float32, positions=4)

    masks = [module.causal_mask for module in placed if isinstance(module, MaskHolder)]
    assert placed is codec
    assert all(mask.shape == (4, 4) for mask in masks)
    assert len({mask.data_ptr() for mask in masks}) == 1


class MovingCodec(nn.Module):
    """A codec double whose .to() copies every causal mask, as a device move does, so masks that
    still share one block come out as separate copies. It records which masks were already
    dropped when each move happened."""

    def __init__(self) -> None:
        super().__init__()
        self.first = MaskHolder(8)
        self.middle = nn.Linear(2, 2)
        self.last = MaskHolder(8)
        self.dropped_at_move: list[list[bool]] = []

    def to(self, *args, **kwargs):
        holders = [module for module in self.modules() if "causal_mask" in module._buffers]
        self.dropped_at_move.append([module.causal_mask is None for module in holders])
        for module in holders:
            if module.causal_mask is not None:
                module.causal_mask = module.causal_mask.clone()
        return self


def test_place_codec_drops_the_masks_before_the_move_and_shares_one_block_after_it():
    codec = MovingCodec()

    placed = place_codec(codec, "cpu", torch.float32, positions=4)

    assert placed is codec
    assert codec.dropped_at_move == [[True, True]]  # the 8 x 8 masks never reach the move
    masks = [codec.first.causal_mask, codec.last.causal_mask]
    assert all(mask.shape == (4, 4) for mask in masks)
    assert len({mask.data_ptr() for mask in masks}) == 1


class ThreeMaskCodec(nn.Module):
    """The codec's shape for this test: three causal masks and one weight that is in the checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.first = MaskHolder(8)
        self.linear = nn.Linear(2, 2)
        self.second = MaskHolder(8)
        self.third = MaskHolder(8)


def test_load_codec_places_the_codec_so_its_three_masks_share_one_block(monkeypatch, tmp_path):
    torch.save(ThreeMaskCodec().state_dict(), tmp_path / "codec.pth")
    monkeypatch.setattr(engine_module, "build_codec_module", ThreeMaskCodec)
    monkeypatch.setattr(engine_module, "CODEC_MASK_POSITIONS", 4)

    codec = load_codec(tmp_path / "codec.pth", "cpu", torch.float32)

    masks = [codec.first.causal_mask, codec.second.causal_mask, codec.third.causal_mask]
    assert all(mask.shape == (4, 4) for mask in masks)
    assert len({mask.data_ptr() for mask in masks}) == 1


def test_the_shared_mask_decodes_exactly_like_the_full_mask_up_to_the_cap():
    """Fish's Transformer builds a 32768 x 32768 mask. A block of 4 positions per frame must
    give the same outputs for every position a decode of the cap reaches."""
    config = ModelArgs(n_layer=1, n_head=2, n_local_heads=2, dim=8, head_dim=4, intermediate_size=16)
    transformer = Transformer(config).eval()
    positions = 4 * 6  # six frames: the cap of this test
    hidden = torch.randn(1, positions, config.dim, generator=torch.Generator().manual_seed(0))
    input_pos = torch.arange(positions)

    with torch.no_grad():
        full = transformer(hidden, input_pos)
    share_causal_masks(transformer, positions=positions, device="cpu")
    with torch.no_grad():
        shared = transformer(hidden, input_pos)

    assert transformer.causal_mask.shape == (positions, positions)
    assert torch.equal(full, shared)


def test_the_codec_frame_cap_fits_the_shared_mask_and_the_cache_release_threshold():
    assert CODEC_MASK_POSITIONS == 16384
    assert MAX_CODEC_FRAMES == 2048
    assert DECODE_CACHE_RELEASE_FRAMES == 1000
    assert CODEC_POSITIONS_PER_FRAME == 4
    assert MAX_CODEC_FRAMES * CODEC_POSITIONS_PER_FRAME <= CODEC_MASK_POSITIONS


def test_max_new_tokens_is_clamped_to_the_codec_frame_cap_and_warned_about(monkeypatch):
    monkeypatch.setattr(engine_module, "MAX_CODEC_FRAMES", 3)
    engine = make_engine()
    warnings = []
    sink = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
            result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=50))
    finally:
        logger.remove(sink)

    assert result.completion_tokens == 3
    assert result.audio.shape == (3 * HOP,)
    assert any("clamped to 3" in warning for warning in warnings)


@pytest.mark.parametrize("frames, released", [(2, False), (3, True)])
def test_a_decode_longer_than_the_release_threshold_hands_the_cache_back(
    monkeypatch, frames, released
):
    monkeypatch.setattr(engine_module, "DECODE_CACHE_RELEASE_FRAMES", 2)
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    engine = make_engine()

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=frames))

    assert bool(calls) is released


class StubGraphs:
    """Stands in for Drama3DecodeGraphs: records the calls the engine makes."""

    def __init__(self) -> None:
        self.starts: list[tuple] = []

    def start(self, *args) -> None:
        self.starts.append(args)


def test_a_failed_generation_drops_the_graphs_and_rethrows_the_same_error(monkeypatch):
    engine = make_engine()
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(1))
    error = torch.cuda.OutOfMemoryError("CUDA out of memory (test)")

    def capture(model, capacity):
        model.decode_graphs = StubGraphs()
        return model.decode_graphs

    def failing_generate(*args, **kwargs):
        raise error

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(capture))
    monkeypatch.setattr(fish_generate, "generate_drama3", failing_generate)

    with pytest.raises(torch.cuda.OutOfMemoryError) as caught:
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert caught.value is error
    assert engine.model.decode_graphs is None
    assert released == [1]

    # The next request recaptures and runs.
    monkeypatch.setattr(
        fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(lambda model, capacity: None)
    )
    monkeypatch.setattr(
        fish_generate,
        "generate_drama3",
        lambda model, prompt, **kwargs: (torch.zeros(2, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"),
    )
    assert engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2)).completion_tokens == 2


def test_a_failed_graph_capture_is_handled_the_same_way(monkeypatch):
    engine = make_engine()
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(1))
    error = RuntimeError("operation not permitted when stream is capturing")

    def failing_capture(model, capacity):
        model.decode_graphs = StubGraphs()  # half built when the capture fails
        raise error

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(failing_capture))

    with pytest.raises(RuntimeError) as caught:
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert caught.value is error
    assert engine.model.decode_graphs is None
    assert released == [1]


def test_a_failed_decode_drops_the_graphs_and_the_next_request_releases_the_cache(monkeypatch):
    codec = FakeCodec()
    engine = make_engine(codec=codec)
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(1))
    error = torch.cuda.OutOfMemoryError("CUDA out of memory (decode test)")

    def capture(model, capacity):
        model.decode_graphs = StubGraphs()
        return model.decode_graphs

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(capture))
    monkeypatch.setattr(
        fish_generate,
        "generate_drama3",
        lambda model, prompt, **kwargs: (torch.zeros(2, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"),
    )
    codec.decoder.error = error

    with pytest.raises(torch.cuda.OutOfMemoryError) as caught:
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert caught.value is error
    assert engine.model.decode_graphs is None
    assert released == [1]  # the failed request's frames still hold their tensors here

    codec.decoder.error = None
    assert engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2)).completion_tokens == 2
    assert released == [1, 1]  # the deferred release, at the start of the next request


def test_a_long_request_is_decoded_in_segments_and_the_audio_is_the_whole_decode(monkeypatch):
    monkeypatch.setattr(engine_module, "DECODE_SEGMENT_FRAMES", 2)
    monkeypatch.setattr(engine_module, "DECODE_CONTEXT_FRAMES", 1)
    codec = FakeCodec()
    engine = make_engine(codec=codec)
    frames = 5
    rows = torch.arange(frames * (1 + NUM_CODEBOOKS)).reshape(frames, 1 + NUM_CODEBOOKS) % 7
    monkeypatch.setattr(fish_generate, "generate_drama3", lambda model, prompt, **kwargs: (rows, "length"))

    result = engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=frames))

    # Segments of 2 frames with 1 frame of context: the decoder never sees more than 3 frames.
    assert len(codec.decoder.calls) == 3
    assert max(codec.decoder.calls) == (2 + 1) * CODEC_POSITIONS_PER_FRAME
    whole = result.codes[0].float().repeat_interleave(HOP)  # the first codebook, one frame = HOP samples
    assert result.audio.tolist() == whole.tolist()


def test_a_cache_release_that_fails_in_the_failure_branch_keeps_the_request_error_and_the_next_request_retries(
    monkeypatch,
):
    engine = make_engine()
    releases = []

    def release(*, fail: bool):
        releases.append(1)
        if fail:
            raise RuntimeError("CUDA error while releasing the cache (test)")

    error = torch.cuda.OutOfMemoryError("CUDA out of memory (generation test)")

    def failing_generate(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: release(fail=len(releases) == 0))
    monkeypatch.setattr(fish_generate, "generate_drama3", failing_generate)

    with pytest.raises(torch.cuda.OutOfMemoryError) as caught:
        engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert caught.value is error
    assert len(releases) == 1

    monkeypatch.setattr(
        fish_generate,
        "generate_drama3",
        lambda model, prompt, **kwargs: (torch.zeros(2, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"),
    )
    assert engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2)).completion_tokens == 2
    assert len(releases) == 2  # the next request releases the cache again


def test_encode_audio_resamples_with_the_torchaudio_transform(monkeypatch):
    made = []
    real_resample = torchaudio.transforms.Resample

    class Recording(real_resample):
        def __init__(self, *args, **kwargs):
            made.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(torchaudio.transforms, "Resample", Recording)
    codes = make_engine().encode_audio(np.zeros(4800, dtype=np.float32), 48000)

    assert made == [dict(orig_freq=48000, new_freq=CODEC_RATE)]
    assert codes.shape[0] == NUM_CODEBOOKS


def test_head_draws_during_graph_capture_are_capped_too(monkeypatch):
    engine = make_engine()
    calls = []

    def capturing(model, capacity):
        # Fish samples the codebook heads while it captures the decode graphs.
        fish_tower.sample_top_k_top_p(torch.zeros(1, HEAD_WIDTH), 1.0, 1 << 30, 0.9)
        return None

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(capturing))
    monkeypatch.setattr(
        fish_generate,
        "generate_drama3",
        lambda model, prompt, **kwargs: (torch.zeros(1, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"),
    )
    with patch.object(fish_tower, "sample_top_k_top_p", recording_sampler(calls)):
        engine.synthesize(SynthesisRequest(text="hi", top_k=None, max_new_tokens=1))

    assert (HEAD_WIDTH, 30, 0.9) in calls


def test_reference_sampling_is_set_before_the_graphs_are_captured(monkeypatch):
    engine = make_engine()
    seen_at_capture = []

    def capturing(model, capacity):
        seen_at_capture.append(model.audio_decoder.reference_sampling)
        return None

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(capturing))
    monkeypatch.setattr(
        fish_generate,
        "generate_drama3",
        lambda model, prompt, **kwargs: (torch.zeros(1, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"),
    )
    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        engine.synthesize(SynthesisRequest(text="hi", epsilon_cutoff=0.01, max_new_tokens=1))

    assert seen_at_capture == ["argmax"]


def test_the_sampler_is_put_back_when_generation_fails(monkeypatch):
    engine = make_engine()
    sampler = main_token_sampler(index=1)

    def failing_generate(*args, **kwargs):
        raise RuntimeError("generation failed")

    monkeypatch.setattr(fish_generate, "generate_drama3", failing_generate)
    with patch.object(fish_tower, "sample_top_k_top_p", sampler):
        with pytest.raises(RuntimeError, match="generation failed"):
            engine.synthesize(SynthesisRequest(text="hi", top_k=5, max_new_tokens=1))
        assert fish_tower.sample_top_k_top_p is sampler


def test_codes_are_the_codebook_columns_of_the_frames(monkeypatch):
    frames = torch.tensor([[9, 1, 2, 3], [9, 4, 5, 6]])  # column 0 is the main token
    monkeypatch.setattr(fish_generate, "generate_drama3", lambda model, prompt, **kwargs: (frames, "length"))

    result = make_engine().synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert result.codes.tolist() == [[1, 4], [2, 5], [3, 6]]


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def perf_counter(self) -> float:
        return self.now


def test_prefill_excludes_setup_and_the_decode_clock_starts_at_the_first_step(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(engine_module, "time", clock)

    def capture(model, capacity):
        clock.now += 3.0  # the capture takes 3 s
        model.decode_graphs = StubGraphs()
        return model.decode_graphs

    def generate(model, prompt, *, max_new_tokens, **kwargs):
        clock.now += 2.0  # prefill
        model.decode_graphs.start()  # the first decode step stamps the clock
        clock.now += 5.0  # decode
        return torch.zeros(max_new_tokens, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(capture))
    monkeypatch.setattr(fish_generate, "generate_drama3", generate)

    timings = make_engine().synthesize(SynthesisRequest(text="hi", max_new_tokens=2)).timings

    assert timings["setup_s"] == pytest.approx(3.0)
    assert timings["prefill_s"] == pytest.approx(2.0)
    assert timings["generate_s"] == pytest.approx(5.0)


def test_codec_decode_runs_under_autocast_in_the_codec_dtype(monkeypatch):
    entered = []

    class RecordingAutocast:
        def __init__(self, device_type, dtype=None, enabled=True, **kwargs):
            entered.append((device_type, dtype, enabled))

        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch, "autocast", RecordingAutocast)
    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        make_engine().synthesize(SynthesisRequest(text="hi", max_new_tokens=2))

    assert entered == [("cpu", torch.float32, False)]


GIB = 2**30


def stub_card(monkeypatch, events: list, total_gib: float = 32.0) -> None:
    """A CUDA card of total_gib; the allocator caps set on it are recorded in events."""
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=int(total_gib * GIB))
    )

    def set_fraction(fraction, device):
        events.append(("cap", fraction, torch.device(device)))

    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)


def stub_loaders(monkeypatch, events: list) -> None:
    """The weight loaders record their calls in events and return fake parts."""

    def load_teacher(checkpoint_dir, device, dtype, offload=False):
        events.append(("teacher", device) if not offload else ("teacher", device, "offload"))
        return make_engine().model

    def load_codec(checkpoint_path, device, dtype):
        events.append(("codec", device))
        return FakeCodec()

    monkeypatch.setattr(load_module, "load_teacher", load_teacher)
    monkeypatch.setattr(engine_module, "load_codec", load_codec)


def test_load_caps_the_allocator_on_the_card_before_any_weight_is_loaded(monkeypatch, tmp_path):
    events = []
    monkeypatch.delenv("D3_GPU_HEADROOM_GIB", raising=False)
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)

    engine = Engine.load(tmp_path, device="cuda:0")

    assert [event[0] for event in events] == ["cap", "teacher", "codec"]
    _, fraction, device = events[0]
    assert device == torch.device("cuda:0")
    assert fraction == pytest.approx(1 - 3.0 * GIB / (32 * GIB))  # 3 GiB stays free by default
    assert engine.info()["gpu_headroom_gib"] == 3.0
    assert engine.info()["memory_fraction"] == pytest.approx(fraction)


def test_the_environment_can_change_the_headroom(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)
    monkeypatch.setenv("D3_GPU_HEADROOM_GIB", "4")

    engine = Engine.load(tmp_path, device="cuda:0")

    assert events[0][1] == pytest.approx(1 - 4 / 32)
    assert engine.info()["gpu_headroom_gib"] == 4


def test_a_cpu_load_sets_no_cap_and_reports_none(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events)
    stub_loaders(monkeypatch, events)

    engine = Engine.load(tmp_path, device="cpu")

    assert [event[0] for event in events] == ["teacher", "codec"]
    assert engine.info()["memory_fraction"] is None
    assert engine.info()["gpu_headroom_gib"] is None


def test_a_headroom_that_leaves_nothing_of_the_card_to_allocate_is_refused_before_loading(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)
    monkeypatch.setenv("D3_GPU_HEADROOM_GIB", "32")

    with pytest.raises(ValueError, match="headroom"):
        Engine.load(tmp_path, device="cuda:0")
    assert events == []


def test_off_this_machine_there_is_no_cap_unless_the_environment_asks(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=22.49)
    stub_loaders(monkeypatch, events)
    monkeypatch.setenv("D3_GPU_LOCAL", "0")
    monkeypatch.delenv("D3_GPU_HEADROOM_GIB", raising=False)

    engine = Engine.load(tmp_path, device="cuda:0")

    assert [event[0] for event in events] == ["teacher", "codec"]
    assert engine.info()["gpu_headroom_gib"] is None and engine.info()["memory_fraction"] is None

    events.clear()
    monkeypatch.setenv("D3_GPU_HEADROOM_GIB", "0.5")  # under the local 2.5 floor, allowed off this machine
    engine = Engine.load(tmp_path, device="cuda:0")
    assert events[0][1] == pytest.approx(1 - 0.5 / 22.49)


def test_an_offloaded_engine_is_recorded_and_refuses_to_synthesize(monkeypatch, tmp_path):
    events = []
    stub_loaders(monkeypatch, events)

    engine = Engine.load(tmp_path, device="cpu", offload=True)

    assert events[0] == ("teacher", "cpu", "offload")
    assert engine.info()["offload"] is True
    with pytest.raises(RuntimeError, match="offload"):
        engine.synthesize(SynthesisRequest(text="hi"))


IDENTITY_REVISION = "78e5ab79e49a-int4-5ab19166a85e"


def test_info_reports_the_identity_files_revision_over_the_download_manifest(monkeypatch, tmp_path):
    events = []
    stub_loaders(monkeypatch, events)
    (tmp_path / "teacher_identity.json").write_text(
        json.dumps({"format_version": 1, "revision": IDENTITY_REVISION}), encoding="utf-8")
    (tmp_path / "download_manifest.json").write_text(json.dumps({"hf_revision": "0" * 40}), encoding="utf-8")

    engine = Engine.load(tmp_path, device="cpu")

    assert engine.info()["checkpoint_revision"] == IDENTITY_REVISION


def test_info_reports_the_download_manifests_revision_when_there_is_no_identity_file(monkeypatch, tmp_path):
    events = []
    stub_loaders(monkeypatch, events)
    (tmp_path / "download_manifest.json").write_text(
        json.dumps({"hf_revision": "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"}), encoding="utf-8")

    engine = Engine.load(tmp_path, device="cpu")

    assert engine.info()["checkpoint_revision"] == "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"


def test_a_broken_identity_file_stops_the_load_before_any_weight_is_read(monkeypatch, tmp_path):
    events = []
    stub_loaders(monkeypatch, events)
    (tmp_path / "teacher_identity.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(IdentityError):
        Engine.load(tmp_path, device="cpu")
    assert events == []


def test_a_headroom_that_is_not_a_number_is_refused(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)
    monkeypatch.setenv("D3_GPU_HEADROOM_GIB", "two")

    with pytest.raises(ValueError, match="D3_GPU_HEADROOM_GIB"):
        Engine.load(tmp_path, device="cuda:0")
    assert events == []


def test_the_headroom_cannot_be_lowered_under_the_card_rule(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)
    monkeypatch.setenv("D3_GPU_HEADROOM_GIB", "2")

    with pytest.raises(ValueError, match="D3_GPU_HEADROOM_GIB"):
        Engine.load(tmp_path, device="cuda:0")
    assert events == []


def test_a_bare_cuda_device_is_capped_on_the_current_card(monkeypatch, tmp_path):
    events = []
    stub_card(monkeypatch, events, total_gib=32)
    stub_loaders(monkeypatch, events)
    monkeypatch.delenv("D3_GPU_HEADROOM_GIB", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    Engine.load(tmp_path, device="cuda")

    assert events[0][2] == torch.device("cuda:0")


def stub_fish_graphs(monkeypatch):
    """fish's for_model: one slot on the model, recaptured when empty or from the other sampler.
    Returns the captured sets and the set each generate call ran with."""
    captured, used, pools = [], [], iter(range(1000))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(pools))

    def for_model(model, capacity):
        fish_generate.ensure_drama3_caches(model, capacity)  # as fish does before a capture
        sampler = model.audio_decoder.reference_sampling
        if model.decode_graphs is None or model.decode_graphs.reference_sampling != sampler:
            graphs = StubGraphs()
            graphs.reference_sampling = sampler
            graphs.pool = torch.cuda.graph_pool_handle()
            model.decode_graphs = graphs
            captured.append(graphs)
        return model.decode_graphs

    def generate(model, prompt, **kwargs):
        used.append(model.decode_graphs)
        return torch.zeros(2, 1 + NUM_CODEBOOKS, dtype=torch.long), "length"

    monkeypatch.setattr(fish_generate.Drama3DecodeGraphs, "for_model", staticmethod(for_model))
    monkeypatch.setattr(fish_generate, "generate_drama3", generate)
    return captured, used


def ask(engine, epsilon=None):
    return engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=2, epsilon_cutoff=epsilon))


def test_alternating_samplers_captures_each_samplers_graphs_once_in_one_pool(monkeypatch):
    engine = make_engine()
    captured, used = stub_fish_graphs(monkeypatch)

    for epsilon in (None, 1e-3, None, 1e-3, None):
        ask(engine, epsilon)

    assert [graphs.reference_sampling for graphs in captured] == [None, "argmax"]
    assert used == [captured[0], captured[1], captured[0], captured[1], captured[0]]
    assert captured[0].pool == captured[1].pool


@pytest.mark.parametrize("first_after", [None, 1e-3])
def test_graphs_are_captured_again_when_the_caches_they_hold_were_replaced(monkeypatch, first_after):
    engine = make_engine()
    captured, used = stub_fish_graphs(monkeypatch)
    ask(engine)
    ask(engine, 1e-3)

    # What another decoder taking the model over does: new cache buffers of the same capacity.
    capacity = engine.model.cache_capacity
    engine.model.cache_capacity = 0
    fish_generate.ensure_drama3_caches(engine.model, capacity)

    ask(engine, first_after)
    ask(engine, None if first_after else 1e-3)
    assert len(captured) == 4
    assert used[2:] == captured[2:]


def test_graphs_of_one_sampler_do_not_survive_a_cache_replacement_seen_by_the_other(monkeypatch):
    engine = make_engine()
    captured, used = stub_fish_graphs(monkeypatch)
    ask(engine)  # only the default sampler has graphs

    capacity = engine.model.cache_capacity
    engine.model.cache_capacity = 0
    fish_generate.ensure_drama3_caches(engine.model, capacity)

    ask(engine, 1e-3)  # captures on the new caches
    ask(engine)  # the old default set holds the replaced buffers
    assert len(captured) == 3
    assert used[-1] is captured[-1]


def test_a_failed_request_drops_every_samplers_graphs(monkeypatch):
    engine = make_engine()
    captured, used = stub_fish_graphs(monkeypatch)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ask(engine)
    ask(engine, 1e-3)

    working = fish_generate.generate_drama3

    def failing(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(fish_generate, "generate_drama3", failing)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ask(engine)
    monkeypatch.setattr(fish_generate, "generate_drama3", working)

    ask(engine)
    ask(engine, 1e-3)
    assert len(captured) == 4
    assert captured[2].pool == captured[3].pool != captured[0].pool


def poison_caches(engine):
    """What a non-finite step leaves behind: NaN rows in every KV cache. Masked rows still
    reach later requests, since attention multiplies them by a zero weight."""
    poisoned = 0
    for tree in (engine.model.backbone, engine.model.audio_decoder):
        for module in tree.modules():
            for name in ("k_cache", "v_cache"):
                cache = getattr(module, name, None)
                if torch.is_tensor(cache) and cache.is_floating_point():
                    with torch.inference_mode():
                        cache.fill_(float("nan"))
                    poisoned += 1
    assert poisoned, "found no KV cache to poison"


def test_a_failed_request_leaves_no_cache_rows_to_the_next_one(monkeypatch):
    # The CUDA graph path reads the caches up to a fixed bucket, past what the request wrote, and a
    # NaN row there reaches the output through its zero attention weight. Eager CPU runs read only
    # written rows, so what is checked here is that no such row is left in the caches.
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    engine = make_engine()
    engine.synthesize(SynthesisRequest(text="a long enough first request", max_new_tokens=4))
    working = fish_generate.generate_drama3

    def failing(*args, **kwargs):
        poison_caches(engine)
        raise RuntimeError("non-finite logits (test)")

    monkeypatch.setattr(fish_generate, "generate_drama3", failing)
    with pytest.raises(RuntimeError, match="test"):
        engine.synthesize(SynthesisRequest(text="a long enough first request", max_new_tokens=4))
    monkeypatch.setattr(fish_generate, "generate_drama3", working)

    engine.synthesize(SynthesisRequest(text="hi", max_new_tokens=4))  # shorter: overwrites less

    stale = [
        name
        for tree in (engine.model.backbone, engine.model.audio_decoder)
        for name, module in tree.named_modules()
        for cache in (getattr(module, "k_cache", None), getattr(module, "v_cache", None))
        if torch.is_tensor(cache) and not torch.isfinite(cache.float()).all()
    ]
    assert stale == []

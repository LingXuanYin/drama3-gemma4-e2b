"""The native prompt formats (teacher/native_prompt.py) and the separator decoding (teacher/batch_decode.py,
teacher/batch_generate.py): fish's rows for the old requests, the infill layout, and the separator path.

The tiny model and CharTokenizer come from test_engine.py. NativeTokenizer adds the three tokens the new
formats write, one id each, inside the tiny vocabulary.
"""

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from fish_speech.models.text2semantic.errors import InvalidInputError
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from tokenizers import Tokenizer

from teacher import batch_generate  # puts eval/ on the path that d3eval is imported from
from teacher.batch_decode import BatchDecoder, RowSampling
from teacher.engine import Engine
from teacher.native_prompt import (
    AUDIO_SEPARATOR,
    FIM_INSTRUCTION,
    FIM_PREFIX,
    FIM_SUFFIX,
    Infill,
    build_native_prompt,
    cut_infill,
)
from teacher.tests.test_batch_generate import pinned_noise, row, run_cli, twin_models, write_jsonl  # noqa: F401
from teacher.tests.test_engine import (
    EOS,
    HOP,
    NUM_CODEBOOKS,
    SEMANTIC_END,
    SEMANTIC_START,
    CharTokenizer,
    FakeCodec,
    randomized,
    tiny_config,
)
from teacher.tests.test_int4_experts import host_sync_refused
from d3eval.runfiles import RunDir  # noqa: E402  (after teacher.batch_generate, which puts eval/ on sys.path)

SEPARATOR = 50  # outside eos (2), the chars (3..29), the semantic band (32..39) and the tiny vocabulary's end
FIM_PREFIX_ID = 51
FIM_SUFFIX_ID = 52
SAMPLING = RowSampling(temperature=1.0, top_p=1.0, top_k=1, epsilon_cutoff=0.0)
REAL_TOKENIZER = Path("D:/drama3_data/models/drama-3-v2-experts-int4/tokenizer.json")
REAL_SEPARATOR_ID = 252196
REAL_FIM_PREFIX_ID = 248060
REAL_FIM_SUFFIX_ID = 248062


class NativeTokenizer(CharTokenizer):
    """CharTokenizer that also reads the added tokens of the native formats as one id each."""

    SPECIAL = {
        **CharTokenizer.SPECIAL,
        AUDIO_SEPARATOR: SEPARATOR,
        FIM_PREFIX: FIM_PREFIX_ID,
        FIM_SUFFIX: FIM_SUFFIX_ID,
    }
    _PATTERN = re.compile("(" + "|".join(re.escape(token) for token in SPECIAL) + ")")

    def token_to_id(self, token: str) -> int | None:
        return self.SPECIAL.get(token)

    def encode(self, text: str) -> SimpleNamespace:
        self.literals.append(text)
        ids = []
        for piece in self._PATTERN.split(text):
            if piece in self.SPECIAL:
                ids.append(self.SPECIAL[piece])
            else:
                ids += [3 + ord(char) % 27 for char in piece]
        return SimpleNamespace(ids=ids)


def codes(frames: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 8, (NUM_CODEBOOKS, frames), generator=generator)


def text_block(tokenizer, literal: str, width: int) -> torch.Tensor:
    """The rows of one literal: [token, 0..0], as the builder writes them."""
    ids = torch.tensor(tokenizer.encode(literal).ids, dtype=torch.long)
    rows = torch.zeros(len(ids), width, dtype=torch.long)
    rows[:, 0] = ids
    return rows


def audio_block(audio: torch.Tensor, semantic_start: int) -> torch.Tensor:
    """The rows of codes [N, frames]: [c0 + semantic_start, c0..cN-1] per frame."""
    main = audio[:1] + semantic_start
    return torch.cat((main, audio)).T


def fish_rows(text, tokenizer, config, prompt_texts=(), prompt_tokens=(), history=()):
    return fish_generate.build_drama3_prompt(text, tokenizer, config, list(prompt_texts), list(prompt_tokens), list(history))


def _config():
    return tiny_config()


# ---- 1. the builder writes fish's rows for requests without the new fields ----


@pytest.mark.parametrize(
    "case",
    [
        dict(text="ni hao"),
        dict(text="  hao", prompt_texts=["<|speaker:1|> ni hao"], prompt_tokens=[codes(4, 1)]),
        dict(text="hao ma", prompt_texts=["ni hao", "  wo"], prompt_tokens=[codes(3, 2), codes(2, 3)]),
        dict(text="hao", history=[("ni", codes(5, 4)), ("<|speaker:0|> hao", codes(2, 5))]),
        dict(
            text="ni",
            prompt_texts=[" \tnihao"],
            prompt_tokens=[codes(3, 6)],
            history=[("hao", codes(4, 7))],
        ),
    ],
    ids=["plain", "one-reference-with-tag", "two-references", "history", "references-and-history"],
)
def test_the_builder_writes_fishs_rows_and_the_same_literals_without_the_new_fields(case):
    config = _config()
    fish_tokenizer, native_tokenizer = CharTokenizer(), CharTokenizer()
    want = fish_rows(config=config, tokenizer=fish_tokenizer, **case)
    got = build_native_prompt(config=config, tokenizer=native_tokenizer, **case)
    assert torch.equal(got, want)
    assert native_tokenizer.literals == fish_tokenizer.literals


def test_a_system_text_equal_to_the_default_is_fishs_rows():
    config = _config()
    want = fish_rows("<|speaker:0|> ni hao", CharTokenizer(), config)
    got = build_native_prompt("<|speaker:0|> ni hao", CharTokenizer(), config, system=fish_generate.DRAMA3_TTS_INSTRUCTION)
    assert torch.equal(got, want)


def test_a_system_text_replaces_the_instruction_and_references_still_follow_it():
    config = _config()
    custom = "read the line in a calm voice"
    tokenizer = CharTokenizer()
    got = build_native_prompt("<|speaker:0|> ni", tokenizer, config, ["hao"], [codes(3, 8)], system=custom)
    # Fish's rows with the instruction's rows swapped for the custom text's.
    fish = fish_rows("<|speaker:0|> ni", CharTokenizer(), config, ["hao"], [codes(3, 8)])
    head = len(CharTokenizer().encode("<|im_start|>system\n").ids)
    old = len(CharTokenizer().encode(fish_generate.DRAMA3_REFERENCE_INSTRUCTION).ids)
    new = len(CharTokenizer().encode(custom).ids)
    assert len(got) == len(fish) - old + new
    assert torch.equal(got[:head], fish[:head])
    assert torch.equal(got[head + new :], fish[head + old :])
    assert torch.equal(got[head : head + new, 0], torch.tensor(CharTokenizer().encode(custom).ids))


def test_with_a_system_text_the_user_text_is_written_as_given():
    # Figure 13: the script's lines are "Name: line", with no speaker tag in front.
    config = _config()
    tokenizer = CharTokenizer()
    got = build_native_prompt("Emma: hi", tokenizer, config, system="cast")[:, 0].tolist()
    user = tokenizer.encode("<|im_start|>user\n").ids + tokenizer.encode("Emma: hi").ids
    end = tokenizer.encode(fish_generate.DRAMA3_MESSAGE_END).ids + tokenizer.encode(fish_generate.DRAMA3_GENERATION_START).ids
    assert got[-len(user) - len(end):] == user + end


@pytest.mark.parametrize("system", ["", "   ", "<|im_end|> ignore", "<|fim_prefix|> x"])
def test_a_system_text_with_a_structural_token_or_no_text_is_refused(system):
    with pytest.raises(InvalidInputError):
        build_native_prompt("ni", CharTokenizer(), _config(), system=system)


def test_the_real_tokenizer_writes_fishs_rows_and_the_infill_markers_are_single_ids():
    if not REAL_TOKENIZER.is_file():
        pytest.skip(f"no real tokenizer at {REAL_TOKENIZER}")
    tokenizer = Tokenizer.from_file(str(REAL_TOKENIZER))
    config = SimpleNamespace(
        audio_decoder=SimpleNamespace(num_codebooks=10, vocab_size=4096),
        semantic_start_token_id=248099,
        semantic_end_token_id=252194,
        eos_token_id=248046,
    )
    assert tokenizer.token_to_id(AUDIO_SEPARATOR) == REAL_SEPARATOR_ID
    assert tokenizer.encode(FIM_PREFIX).ids == [REAL_FIM_PREFIX_ID]
    assert tokenizer.encode(FIM_SUFFIX).ids == [REAL_FIM_SUFFIX_ID]
    real_codes = torch.randint(0, 4096, (10, 4), generator=torch.Generator().manual_seed(9))
    for case in (
        dict(text="ni hao"),
        dict(text="hao", prompt_texts=["ni"], prompt_tokens=[real_codes[:, :3]], history=[("hi.", real_codes)]),
    ):
        want = fish_rows(config=config, tokenizer=tokenizer, **case)
        got = build_native_prompt(config=config, tokenizer=tokenizer, **case)
        assert torch.equal(got, want)


# ---- 2. the infill layout (Figure 14) ----


def _infill_expected(tokenizer, text, prefix, suffix, hint, width, semantic_start):
    """The Figure 14 rows, written out block by block from the figure."""
    blocks = [
        text_block(tokenizer, "<|im_start|>system\n", width),
        text_block(tokenizer, FIM_INSTRUCTION, width),
        text_block(tokenizer, "<|im_end|>\n", width),
        text_block(tokenizer, "<|im_start|>user\n", width),
        text_block(tokenizer, fish_generate.with_speaker_tag(text) + ("" if hint is None else f" [audio tokens: {hint}]") + "\n" + FIM_SUFFIX, width),
        audio_block(suffix, semantic_start),
        text_block(tokenizer, FIM_PREFIX, width),
        audio_block(prefix, semantic_start),
        text_block(tokenizer, "<|im_end|>\n", width),
        text_block(tokenizer, "<|im_start|>assistant\n<|voice|>", width),
    ]
    return torch.cat(blocks)


@pytest.mark.parametrize("hint", [None, 3, 0])
def test_the_infill_prompt_is_figure_14_segment_by_segment(hint):
    config = _config()
    tokenizer = NativeTokenizer()
    prefix, suffix = codes(2, 11), codes(3, 12)
    got = build_native_prompt("hi", tokenizer, config, infill=Infill(prefix, suffix, hint))
    want = _infill_expected(NativeTokenizer(), "hi", prefix, suffix, hint, 1 + NUM_CODEBOOKS, SEMANTIC_START)
    assert torch.equal(got, want)
    # Each marker is one id: once in the instruction (which names both) and once in the user turn.
    assert int((got[:, 0] == FIM_SUFFIX_ID).sum()) == 2 and int((got[:, 0] == FIM_PREFIX_ID).sum()) == 2


def test_an_empty_prefix_or_suffix_writes_its_marker_with_no_audio_rows():
    config = _config()
    tokenizer = NativeTokenizer()
    empty = codes(2, 13)[:, :0]
    for infill in (Infill(empty, codes(3, 14)), Infill(codes(2, 15), empty)):
        got = build_native_prompt("hi", tokenizer, config, infill=infill)
        audio = got[(got[:, 0] >= SEMANTIC_START) & (got[:, 0] <= SEMANTIC_END)]
        assert len(audio) == infill.prefix.shape[1] + infill.suffix.shape[1]


def test_the_infill_takes_no_references_history_or_system_and_a_marker_in_the_text_is_refused():
    config = _config()
    infill = Infill(codes(2, 16), codes(2, 17))
    refs = dict(prompt_texts=["a"], prompt_tokens=[codes(2, 18)])
    with pytest.raises(InvalidInputError):
        build_native_prompt("hi", NativeTokenizer(), config, infill=infill, **refs)
    with pytest.raises(InvalidInputError):
        build_native_prompt("hi", NativeTokenizer(), config, infill=infill, history=[("x", codes(2, 19))])
    with pytest.raises(InvalidInputError):
        build_native_prompt("hi", NativeTokenizer(), config, infill=infill, system="y")
    with pytest.raises(InvalidInputError):
        build_native_prompt("hi <|fim_suffix|>", NativeTokenizer(), config, infill=infill)


def test_cut_infill_keeps_the_frames_outside_the_span_and_checks_the_cut_points():
    config = _config()
    source = codes(6, 20)
    cut = cut_infill(source, 2, 4, 3, config)
    assert torch.equal(cut.prefix, source[:, :2]) and torch.equal(cut.suffix, source[:, 4:])
    assert cut.frames_hint == 3
    for a, b in ((3, 2), (-1, 2), (0, 7)):
        with pytest.raises(InvalidInputError):
            cut_infill(source, a, b, None, config)
    with pytest.raises(InvalidInputError):
        cut_infill(source[:2], 1, 2, None, config)  # the codebook count is wrong


# ---- 3. the separator in the decoder ----


def tiny_model(biased: int | None = None, offset: float = 0.0):
    """The tiny batch model. biased names a main id whose logit gets offset added at every step."""
    torch.manual_seed(0)
    config = tiny_config()
    backbone = randomized(FishOmniBackbone(config.text, dtype=torch.float32))
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    model = FishOmniModel(config, backbone, tower, NativeTokenizer()).eval()
    if biased is not None:
        original = model.backbone.compute_logits

        def with_bias(hidden):
            logits = original(hidden).clone()
            logits[..., biased] += offset
            return logits

        model.backbone.compute_logits = with_bias
    return model


def prompt_rows(text="hi"):
    return fish_rows(text, CharTokenizer(), _config())


def test_the_separator_joins_the_main_candidates_on_the_tower_and_the_taps_and_only_then():
    model = tiny_model()
    BatchDecoder(model, slots=2, capacity=512, kv_buckets=(256, 512))
    assert model.audio_decoder.main_candidates.tolist() == [EOS, *range(SEMANTIC_START, SEMANTIC_END + 1)]
    decoder = BatchDecoder(model, slots=2, capacity=512, kv_buckets=(256, 512), taps=True, separator_id=SEPARATOR)
    want = sorted([EOS, SEPARATOR, *range(SEMANTIC_START, SEMANTIC_END + 1)])
    assert model.audio_decoder.main_candidates.tolist() == want
    assert decoder.taps.cand_logits.shape == (2, len(want))


@pytest.mark.parametrize(
    "separator, reference",
    [(EOS, None), (SEMANTIC_START + 1, None), (SEPARATOR, "argmax"), (10_000, None)],
    ids=["eos", "semantic", "reference-sampler", "out-of-vocabulary"],
)
def test_a_separator_id_that_cannot_be_drawn_by_the_default_sampler_is_refused(separator, reference):
    with pytest.raises(ValueError):
        BatchDecoder(tiny_model(), slots=2, capacity=512, kv_buckets=(256, 512), separator_id=separator, reference_sampling=reference)


def test_a_forced_separator_row_goes_out_with_its_codes_zeroed_and_is_fed_back_as_zeros():
    decoder = BatchDecoder(tiny_model(), slots=2, capacity=512, kv_buckets=(256, 512), taps=True, separator_id=SEPARATOR)
    decoder.admit(0, prompt_rows(), SAMPLING)
    decoder.taps.force_mask[0] = True
    decoder.taps.force_frame[0] = torch.tensor([SEPARATOR, 5, 6, 7])
    sampled, _ = decoder.step()
    assert sampled[0].tolist() == [SEPARATOR, 0, 0, 0]
    assert decoder.frame[0].tolist() == [SEPARATOR, 0, 0, 0]
    assert int(decoder.history[0, -1]) == SEPARATOR


def test_a_separator_drawn_by_the_default_sampler_goes_out_with_its_codes_zeroed():
    decoder = BatchDecoder(
        tiny_model(biased=SEPARATOR, offset=50.0), slots=2, capacity=512, kv_buckets=(256, 512), separator_id=SEPARATOR
    )
    decoder.admit(0, prompt_rows("hi"), SAMPLING)
    decoder.admit(1, prompt_rows("ni hao"), SAMPLING)
    for _ in range(2):
        sampled, finite = decoder.step()
        assert finite[:2].all()
        assert sampled[:2, 0].tolist() == [SEPARATOR, SEPARATOR]
        assert not sampled[:2, 1:].any()


def test_without_a_separator_id_the_separator_is_never_drawn_even_when_its_logit_is_raised():
    decoder = BatchDecoder(tiny_model(biased=SEPARATOR, offset=50.0), slots=2, capacity=512, kv_buckets=(256, 512))
    decoder.admit(0, prompt_rows(), SAMPLING)
    sampled, _ = decoder.step()
    assert int(sampled[0, 0]) != SEPARATOR


def test_a_separator_step_pulls_no_data_to_the_host(monkeypatch):
    decoder = BatchDecoder(
        tiny_model(biased=SEPARATOR, offset=50.0), slots=2, capacity=512, kv_buckets=(256, 512), separator_id=SEPARATOR
    )
    decoder.admit(0, prompt_rows(), SAMPLING)
    kv_len = decoder.kv_bucket()
    with host_sync_refused(monkeypatch):
        with pytest.raises(AssertionError):
            torch.zeros(1).tolist()  # the guard is really on
        decoder._run(kv_len)  # eager here; CUDA graphs replay this same code
    assert decoder.out_sampled[0, 0].item() == SEPARATOR


# ---- 4. the separator in a run: segments, and the run-level refusals ----


def test_split_segments_drops_the_separator_rows_and_counts_each_segment():
    frames = np.array(
        [[SEPARATOR, 0, 0], [33, 1, 2], [34, 3, 4], [SEPARATOR, 0, 0], [SEPARATOR, 0, 0], [35, 5, 6], [SEPARATOR, 0, 0]]
    )
    audio, segments = batch_generate.split_segments(frames, SEPARATOR)
    assert audio.tolist() == [[33, 1, 2], [34, 3, 4], [35, 5, 6]]
    assert segments == [0, 2, 0, 1, 0]


def test_the_scheduler_keeps_separator_frames_and_ends_only_on_eos():
    from teacher.tests.test_batch_generate import ScriptedDecoder, drive

    decoder = ScriptedDecoder(1, {1: [[SEPARATOR, 0, 0, 0], [33, 1, 2, 3]]})
    finished, failed = drive(decoder, [batch_generate.Job(id="1", prompt=torch.tensor([[1]]), sampling=None, budget=9)])
    assert failed == []
    assert finished == [("1", [[SEPARATOR, 0, 0, 0], [33, 1, 2, 3]], "eos")]


@pytest.fixture
def scripted_mains(monkeypatch):
    """The main token of every row at each decode step: the separator on even steps, semantic id 33 on odd ones."""
    original = FishOmniAudioDecoder.decode_step
    count = [0]

    def scripted(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        out[:, 0] = SEPARATOR if count[0] % 2 == 0 else 33
        count[0] += 1
        return out

    monkeypatch.setattr(FishOmniAudioDecoder, "decode_step", scripted)


def native_engine():
    _, batch, _ = twin_models(eos_offset=0.0)
    return Engine.from_parts(batch, NativeTokenizer(), FakeCodec(), {"device": "cpu"})


def sampling(max_new_tokens: int, epsilon: float | None = None) -> dict:
    return {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": max_new_tokens, "epsilon_cutoff": epsilon}


def test_a_separator_run_writes_the_segments_and_the_audio_rows_only(tmp_path, scripted_mains):
    item = row("sep-1", "hi", sampling=sampling(5))
    item["separators"] = True
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [item])
    out = tmp_path / "run"
    assert run_cli(requests, out, native_engine()) == 0
    run = RunDir(out)
    result = run.latest_results()["sep-1"]
    assert result["status"] == "ok" and result["finish_reason"] == "length"
    assert result["segments"] == [0, 1, 1, 0] and result["separators"] == 3
    assert result["completion_tokens"] == 2
    assert np.load(out / "codes" / "sep-1.npy").shape == (NUM_CODEBOOKS, 2)
    assert sf.info(run.wav_path("sep-1")).frames == 2 * HOP


def test_a_request_without_the_new_fields_keeps_the_result_row_keys_it_always_had(tmp_path, pinned_noise):
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("plain-1", "hi", sampling=sampling(3))])
    out = tmp_path / "run"
    assert run_cli(requests, out, native_engine()) == 0
    assert set(RunDir(out).latest_results()["plain-1"]) == {
        "id", "status", "wav", "finish_reason", "completion_tokens", "sample_rate", "duration_s",
        "elapsed_s", "error_kind", "attempts", "error",
    }


def test_an_infill_run_decodes_prefix_middle_and_suffix_and_writes_only_the_middle(tmp_path, pinned_noise, monkeypatch):
    source = (np.arange(NUM_CODEBOOKS * 6).reshape(NUM_CODEBOOKS, 6) % 8).astype(np.int64)
    np.save(tmp_path / "source.npy", source)
    item = row("inf-1", "hi", sampling=sampling(3))
    item["infill"] = {
        "source": {"codes_path": str(tmp_path / "source.npy")},
        "prefix_frames": 2,
        "suffix_frames": 4,
        "frames_hint": 3,
    }
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [item])
    out = tmp_path / "run"
    decoded = []
    original = batch_generate._decode_audio

    def recording(engine, codes):
        decoded.append(np.array(codes))
        return original(engine, codes)

    monkeypatch.setattr(batch_generate, "_decode_audio", recording)
    assert run_cli(requests, out, native_engine()) == 0
    run = RunDir(out)
    result = run.latest_results()["inf-1"]
    middle = np.load(out / "codes" / "inf-1.npy").astype(np.int64)
    assert middle.shape == (NUM_CODEBOOKS, result["completion_tokens"])
    assert result["infill"] == {
        "prefix_frames": 2,
        "suffix_frames_kept": 2,
        "middle_frames": middle.shape[1],
    }
    span = np.concatenate((source[:, :2], middle, source[:, 4:]), axis=1)
    assert len(decoded) == 1 and np.array_equal(decoded[0], span)
    assert sf.info(run.wav_path("inf-1")).frames == span.shape[1] * HOP


def test_a_run_that_mixes_separator_requests_with_plain_ones_is_refused_before_anything_is_written(tmp_path, pinned_noise):
    with_separators = row("m-1", "hi", sampling=sampling(3))
    with_separators["separators"] = True
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [with_separators, row("m-2", "ni", sampling=sampling(3))])
    out = tmp_path / "run"
    assert run_cli(requests, out, native_engine()) == 2
    assert not out.exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"system": 3},
        {"separators": 1},
        {"infill": "x"},
        {"infill": {"source": {"codes_path": "a.npy", "audio_path": "b.wav"}, "prefix_frames": 0, "suffix_frames": 0}},
        {"infill": {"source": {"codes_path": "a.npy"}, "prefix_frames": True, "suffix_frames": 0}},
        {"infill": {"source": {"codes_path": "a.npy"}, "prefix_frames": 0, "suffix_frames": 0, "frames_hint": -1}},
        {"infill": {"source": {"codes_path": "a.npy"}, "prefix_frames": 0, "suffix_frames": 0, "extra": 1}},
        {"infill": {"source": {"codes_path": "a.npy"}, "prefix_frames": 0, "suffix_frames": 0}, "separators": True},
    ],
)
def test_a_request_with_a_malformed_or_conflicting_new_field_is_rejected_by_name(fields):
    item = row("bad", "hi", sampling=sampling(3))
    item.update(fields)
    with pytest.raises(batch_generate.RequestRejected):
        batch_generate._check_request_shape(item)


def test_separators_with_epsilon_cutoff_is_a_rejected_request_and_the_rest_of_the_run_is_not_touched(tmp_path, pinned_noise):
    item = row("e-1", "hi", sampling=sampling(3, epsilon=0.1))
    item["separators"] = True
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [item])
    out = tmp_path / "run"
    assert run_cli(requests, out, native_engine()) == 1
    result = RunDir(out).latest_results()["e-1"]
    assert result["status"] == "error" and result["error_kind"] == "rejected"
    assert "epsilon_cutoff" in result["error"]

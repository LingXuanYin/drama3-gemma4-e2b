"""Batch generation (teacher/batch_generate.py), tested at two seams.

run_continuous is the scheduling loop: a scripted fake decoder plays frames, eos and non-finite
steps, so the frame keeping, the budget, the refills and the parking are checked without a model.

main is the command line: on CPU with the tiny model from test_engine.py, a batch over more
requests than slots must give the same codes as Engine.synthesize for every request. Resume,
mid-run failure and the refusals are checked through the run directory that main writes.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from teacher.batch_decode import BatchDecoder
from teacher.batch_generate import Job, main, run_continuous
from teacher.tests.test_engine import EOS

WIDTH = 4  # main token plus three codebooks, as in the tiny model


def frame(main_token: int, *codes: int) -> list:
    return [main_token, *codes]


class ScriptedDecoder:
    """Stands in for BatchDecoder. Slot s replays the script of the request admitted into it:
    each item is a frame, "eos" or "nonfinite". A script that runs out ends in eos. Admitting into
    an occupied slot raises, as BatchDecoder.admit does."""

    def __init__(self, slots: int, scripts: dict) -> None:
        self.slots = slots
        self._scripts = scripts
        self._occupied = [None] * slots
        self._cursor = [0] * slots
        self.admitted: list[tuple[int, int]] = []  # (slot, key) in admission order

    def admit(self, slot, prompt, sampling):
        if self._occupied[slot] is not None:
            raise ValueError(f"slot {slot} is still decoding a request")
        key = int(prompt[0, 0])
        self._occupied[slot] = key
        self._cursor[slot] = 0
        self.admitted.append((slot, key))

    def park(self, slot):
        self._occupied[slot] = None

    def step(self):
        sampled = np.zeros((self.slots, WIDTH), dtype=np.int64)
        finite = np.ones(self.slots, dtype=bool)
        for slot, key in enumerate(self._occupied):
            if key is None:
                continue
            script = self._scripts[key]
            cursor = self._cursor[slot]
            item = script[cursor] if cursor < len(script) else "eos"
            self._cursor[slot] = cursor + 1
            if item == "eos":
                sampled[slot, 0] = EOS
            elif item == "nonfinite":
                finite[slot] = False
            else:
                sampled[slot] = item
        return sampled, finite


def job(key: int, budget: int) -> Job:
    return Job(id=str(key), prompt=torch.tensor([[key]]), sampling=None, budget=budget)


def drive(decoder, jobs, *, sync=None):
    finished, failed = [], []
    run_continuous(
        decoder,
        decoder.step,
        jobs,
        eos_id=EOS,
        on_finish=lambda j, frames, reason, elapsed: finished.append((j.id, frames.tolist(), reason)),
        on_error=lambda j, message, elapsed: failed.append((j.id, message)),
        sync=sync,
    )
    return finished, failed


def test_eos_ends_a_request_and_the_eos_step_is_not_kept():
    decoder = ScriptedDecoder(1, {0: [frame(5, 1, 2, 3), frame(6, 4, 5, 6), "eos"]})
    finished, failed = drive(decoder, [job(0, budget=10)])
    assert failed == []
    assert finished == [("0", [frame(5, 1, 2, 3), frame(6, 4, 5, 6)], "eos")]


def test_the_budget_keeps_exactly_that_many_frames_and_ends_with_length():
    decoder = ScriptedDecoder(1, {0: [frame(5, 1, 2, 3), frame(6, 4, 5, 6), frame(7, 7, 7, 7), frame(8, 8, 8, 8)]})
    finished, failed = drive(decoder, [job(0, budget=3)])
    assert failed == []
    assert finished == [("0", [frame(5, 1, 2, 3), frame(6, 4, 5, 6), frame(7, 7, 7, 7)], "length")]


def test_a_budget_reached_before_the_eos_step_ends_with_length_and_never_reads_the_eos():
    # The third step would be eos, but a budget of two has already ended the request, as in fish.
    decoder = ScriptedDecoder(1, {0: [frame(5, 1, 2, 3), frame(6, 4, 5, 6), "eos"]})
    finished, _ = drive(decoder, [job(0, budget=2)])
    assert finished == [("0", [frame(5, 1, 2, 3), frame(6, 4, 5, 6)], "length")]


def test_eos_on_the_first_step_finishes_with_no_frames():
    decoder = ScriptedDecoder(2, {0: ["eos"], 1: [frame(5, 1, 2, 3), "eos"]})
    finished, failed = drive(decoder, [job(0, budget=10), job(1, budget=10)])
    assert failed == []
    assert ("0", [], "eos") in finished
    assert ("1", [frame(5, 1, 2, 3)], "eos") in finished


def test_a_non_finite_step_fails_only_its_request_and_the_slot_serves_the_next_one():
    decoder = ScriptedDecoder(
        2,
        {
            0: [frame(5, 1, 2, 3), "nonfinite"],
            1: [frame(6, 4, 5, 6), frame(7, 7, 7, 7), "eos"],
            2: [frame(8, 8, 8, 8), "eos"],
        },
    )
    finished, failed = drive(decoder, [job(0, budget=9), job(1, budget=9), job(2, budget=9)])
    assert [key for key, _ in failed] == ["0"]
    assert "non-finite" in failed[0][1]
    assert sorted(finished) == [
        ("1", [frame(6, 4, 5, 6), frame(7, 7, 7, 7)], "eos"),
        ("2", [frame(8, 8, 8, 8)], "eos"),
    ]


def test_requests_take_free_slots_in_input_order_and_a_slot_is_refilled_only_after_it_is_parked():
    scripts = {
        0: [frame(1, 1, 1, 1), "eos"],
        1: [frame(2, 2, 2, 2), frame(2, 2, 2, 2), frame(2, 2, 2, 2), "eos"],
        2: ["eos"],
        3: [frame(4, 4, 4, 4), frame(4, 4, 4, 4), "eos"],
        4: [frame(5, 5, 5, 5), "eos"],
    }
    decoder = ScriptedDecoder(2, scripts)
    syncs = []
    finished, failed = drive(decoder, [job(key, budget=10) for key in range(5)], sync=lambda: syncs.append(1))
    assert failed == []
    assert [key for _, key in decoder.admitted] == [0, 1, 2, 3, 4]
    assert sorted(key for key, _, _ in finished) == ["0", "1", "2", "3", "4"]
    assert len(syncs) == 5  # one synchronize after each admission, for the timing on CUDA


# ---------------------------------------------------------------- command line, tiny model on CPU

import copy
import json
import sys
from pathlib import Path

import soundfile as sf

from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from teacher.engine import Engine, SynthesisRequest, Take
from teacher.tests.test_engine import CODEC_RATE, HOP, NUM_CODEBOOKS, CharTokenizer, FakeCodec, randomized, tiny_config

EOS_SCALE = 4.0  # the eos logit follows the hidden feature 0: scale * h0 + offset


def _bias_eos(model, offset: float) -> None:
    original = model.backbone.compute_logits
    eos = model.config.eos_token_id

    def biased(hidden):
        logits = original(hidden).clone()
        logits[..., eos] += EOS_SCALE * hidden[..., 0].to(logits.dtype) + offset
        return logits

    model.backbone.compute_logits = biased


def twin_models(eos_offset: float):
    """Two identical tiny models: one for the Engine reference, one for the batch decoder. With offset
    0 every prompt ends by eos after six frames; with +10 every prompt ends by eos on its first step."""
    torch.manual_seed(0)
    config = tiny_config()
    backbone = randomized(FishOmniBackbone(config.text, dtype=torch.float32))
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    tokenizer = CharTokenizer()
    reference = FishOmniModel(config, backbone, tower, tokenizer).eval()
    batch = copy.deepcopy(reference)
    for model in (reference, batch):
        _bias_eos(model, eos_offset)
    return reference, batch, tokenizer


def engines(eos_offset: float):
    """The reference Engine, the batch Engine, and the codec the batch Engine decodes with."""
    reference, batch, tokenizer = twin_models(eos_offset)
    batch_codec = FakeCodec()
    return (
        Engine.from_parts(reference, tokenizer, FakeCodec(), {"device": "cpu"}),
        Engine.from_parts(batch, tokenizer, batch_codec, {"device": "cpu"}),
        batch_codec,
    )


@pytest.fixture
def pinned_noise(monkeypatch):
    """The sampler's exponential noise is 1 everywhere, so a draw is the most probable candidate. Greedy
    decoding is then deterministic even where the repetition-aware retry draws (fish's decode_step
    redraws at top_k 30 whenever a semantic main token repeats within 16 frames)."""
    monkeypatch.setattr(torch.Tensor, "exponential_", lambda self, *args, **kwargs: self.fill_(1.0))


@pytest.fixture
def row_invariant_noise(monkeypatch):
    """Every row draws the same noise: a fixed pattern over the columns, which are the ranks of the sorted
    candidates. A request's draws then do not depend on which other requests share its batch, so only
    the sampler's own settings (temperature, top_p, top_k) decide the outcome, and the batch and the
    single request must agree. The pattern 1 / (rank + 1) favours lower ranks, so the outcome can leave
    the top-ranked candidate."""
    pattern = 1.0 / torch.arange(1, 4097, dtype=torch.float32)

    def fill_with_the_pattern(self, *args, **kwargs):
        assert not args and not kwargs
        self.copy_(pattern[: self.shape[-1]].expand_as(self))
        return self

    monkeypatch.setattr(torch.Tensor, "exponential_", fill_with_the_pattern)


def row(request_id: str, text: str, *, references=(), previous_takes=(), sampling=None, dataset="unit"):
    if sampling is None:
        sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": None, "epsilon_cutoff": None}
    return {
        "id": request_id,
        "text": text,
        "references": list(references),
        "previous_takes": list(previous_takes),
        "sampling": sampling,
        "meta": {"dataset": dataset, "ability": "unit"},
    }


def write_jsonl(path: Path, rows: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8")
    return path


def write_clip(path: Path, seconds: float, rate: int = CODEC_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full(int(seconds * rate), 0.1, dtype=np.float32), rate, subtype="PCM_16")
    return path


def run_cli(requests: Path, out: Path, batch_engine, *extra: str, load=None) -> int:
    argv = [
        "--requests", str(requests), "--out", str(out), "--checkpoint", "tiny", "--device", "cpu",
        "--slots", "3", "--capacity", "512", "--seed", "0", *extra,
    ]
    return main(argv, load_engine=load or (lambda checkpoint, device: batch_engine))


def test_one_request_writes_its_result_row_wav_and_codes(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("smoke-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 6, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    from d3eval.runfiles import RunDir

    result = RunDir(out).latest_results()["smoke-1"]
    assert result["status"] == "ok"
    assert result["finish_reason"] == "length"
    assert result["completion_tokens"] == 6
    codes = np.load(out / "codes" / "smoke-1.npy")
    assert codes.dtype == np.int16 and codes.shape == (NUM_CODEBOOKS, 6)
    info = sf.info(out / "wavs" / "smoke-1.wav")
    assert info.frames == 6 * HOP and info.samplerate == CODEC_RATE


def test_a_batch_over_more_requests_than_slots_matches_the_single_request_engine_for_every_request(tmp_path, pinned_noise):
    reference_engine, batch_engine, batch_codec = engines(eos_offset=0.0)
    clip = write_clip(tmp_path / "voices" / "r1.wav", seconds=0.5)
    voice, rate = sf.read(clip, dtype="float32")
    reference_codes = reference_engine.encode_audio(voice, rate)
    previous_dir = tmp_path / "previous"
    previous_codes = np.random.default_rng(7).integers(0, 8, size=(NUM_CODEBOOKS, 25)).astype(np.int16)
    (previous_dir / "codes").mkdir(parents=True)
    np.save(previous_dir / "codes" / "p1.npy", previous_codes)
    # The wav next to the codes is never written: the codes file alone is used, with no encode.
    previous_audio = (previous_dir / "wavs" / "p1.wav").as_posix()

    reference = {"audio_path": clip.as_posix(), "text": "ref one"}
    previous = {"text": "before", "audio_path": previous_audio}
    plan = [  # (id, text, budget, uses the reference, uses the previous take)
        ("a1", "ni hao", 3, False, False),
        ("a2", "third line here", 4, True, False),
        ("a3", "four", 30, False, True),
        ("a4", "seven seven", 6, False, False),
        ("a5", "five five five", 30, False, False),
        ("a6", "six", 10, True, True),
    ]
    rows, expected = [], {}
    for request_id, text, budget, with_reference, with_previous in plan:
        rows.append(row(
            request_id, text,
            references=[reference] if with_reference else [],
            previous_takes=[previous] if with_previous else [],
            sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": budget, "epsilon_cutoff": None},
        ))
        request = SynthesisRequest(
            text=text,
            references=[Take("ref one", reference_codes)] if with_reference else [],
            previous_takes=[Take("before", torch.as_tensor(previous_codes.astype(np.int64)))] if with_previous else [],
            top_k=1,
            max_new_tokens=budget,
        )
        expected[request_id] = reference_engine.synthesize(request)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    results = run.latest_results()
    reasons = set()
    for request_id, want in expected.items():
        got = results[request_id]
        assert got["status"] == "ok", request_id
        assert got["finish_reason"] == want.finish_reason, request_id
        assert got["completion_tokens"] == want.completion_tokens, request_id
        codes = np.load(out / "codes" / f"{request_id}.npy")
        assert np.array_equal(codes.astype(np.int64), want.codes.numpy()), request_id
        assert sf.info(run.wav_path(request_id)).frames == want.completion_tokens * HOP, request_id
        reasons.add(want.finish_reason)
    # The comparison has to bite: both ways of ending happen, and the takes differ in length.
    assert reasons == {"eos", "length"}
    assert len({want.completion_tokens for want in expected.values()}) >= 3
    # The reference is encoded once; the previous take comes from its codes file.
    assert len(batch_codec.encoded_inputs) == 1
    assert run.read_requests() == rows


def test_each_run_appends_one_stats_entry_with_its_counts_and_timings(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("s1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 6, "epsilon_cutoff": None}),
        row("s2", "hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    stats = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))
    assert len(stats) == 1
    entry = stats[0]
    assert entry["n_ok"] == 2 and entry["n_error"] == 0
    assert entry["frames"] == 9
    assert entry["audio_seconds"] == pytest.approx(9 * HOP / CODEC_RATE)
    assert entry["finish_reasons"] == {"length": 2}
    assert entry["slots"] == 3 and entry["capacity"] == 512
    assert entry["peak_reserved_gib"] is None and entry["device_free_gib_min"] is None  # CPU run
    for key in ("prepare_s", "capture_s", "loop_wall_s", "prefill_s", "step_s", "codec_s"):
        assert isinstance(entry[key], float) and entry[key] >= 0.0, key
    assert entry["frames_per_s_end_to_end"] == pytest.approx(entry["frames"] / entry["loop_wall_s"])

    assert run_cli(requests, out, batch_engine) == 0  # a second invocation appends its own entry
    assert len(json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))) == 2


def test_a_rerun_of_a_finished_run_loads_nothing_generates_nothing_and_changes_no_row(tmp_path, pinned_noise, monkeypatch):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("r1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 6, "epsilon_cutoff": None}),
        row("r2", "hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0
    results_before = (out / "results.jsonl").read_bytes()
    wav_before = (out / "wavs" / "r1.wav").read_bytes()

    steps, loads = [], []
    original_step = BatchDecoder.step
    monkeypatch.setattr(BatchDecoder, "step", lambda self: (steps.append(1), original_step(self))[1])
    assert run_cli(requests, out, batch_engine, load=lambda checkpoint, device: loads.append(checkpoint) or batch_engine) == 0
    assert steps == [] and loads == []
    assert (out / "results.jsonl").read_bytes() == results_before
    assert (out / "wavs" / "r1.wav").read_bytes() == wav_before


def test_a_failure_in_the_middle_stops_the_run_and_a_resume_generates_each_request_exactly_once(tmp_path, pinned_noise, monkeypatch):
    reference_engine, batch_engine, _ = engines(eos_offset=0.0)
    plan = [("m1", "ni hao", 3), ("m2", "hao hao", 6), ("m3", "four", 6), ("m4", "seven", 3), ("m5", "five", 6)]
    rows = [
        row(request_id, text, sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": budget, "epsilon_cutoff": None})
        for request_id, text, budget in plan
    ]
    expected = {
        request_id: reference_engine.synthesize(SynthesisRequest(text=text, top_k=1, max_new_tokens=budget))
        for request_id, text, budget in plan
    }
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"

    calls = []
    original_step = BatchDecoder.step

    def out_of_memory_on_the_fifth_step(self):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("CUDA error: out of memory")
        return original_step(self)

    monkeypatch.setattr(BatchDecoder, "step", out_of_memory_on_the_fifth_step)
    assert run_cli(requests, out, batch_engine) != 0  # the run stops, with a non-zero exit

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    finished = {request_id for request_id, result in run.latest_results().items() if result["status"] == "ok"}
    assert finished and finished != set(expected)  # some requests finished before the failure, not all
    wav_before = {request_id: run.wav_path(request_id).read_bytes() for request_id in finished}

    monkeypatch.setattr(BatchDecoder, "step", original_step)
    assert run_cli(requests, out, batch_engine) == 0
    ok_rows = [result["id"] for result in run.read_results() if result["status"] == "ok"]
    assert sorted(ok_rows) == sorted(expected)  # one ok row per request: none generated twice
    for request_id in finished:
        assert run.wav_path(request_id).read_bytes() == wav_before[request_id]  # finished ones were not redone
    for request_id, want in expected.items():
        codes = np.load(out / "codes" / f"{request_id}.npy")
        assert np.array_equal(codes.astype(np.int64), want.codes.numpy()), request_id

    stats = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))
    assert len(stats) == 2
    assert "out of memory" in stats[0]["stopped"]
    assert stats[1]["stopped"] is None


def test_the_sampling_settings_of_each_row_reach_the_sampler(tmp_path, row_invariant_noise):
    reference_engine, batch_engine, _ = engines(eos_offset=0.0)
    datagen = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 12, "epsilon_cutoff": None}
    plan = [("t1", "ni hao"), ("t2", "four seven"), ("t3", "five five five"), ("t4", "six")]
    rows = [row(request_id, text, sampling=dict(datagen)) for request_id, text in plan]
    expected = {
        request_id: reference_engine.synthesize(SynthesisRequest(text=text, temperature=0.7, top_p=0.7, top_k=30, max_new_tokens=12))
        for request_id, text in plan
    }
    greedy = {
        request_id: reference_engine.synthesize(SynthesisRequest(text=text, top_k=1, max_new_tokens=12))
        for request_id, text in plan
    }
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    for request_id, want in expected.items():
        assert run.latest_results()[request_id]["status"] == "ok", request_id
        codes = np.load(out / "codes" / f"{request_id}.npy")
        assert np.array_equal(codes.astype(np.int64), want.codes.numpy()), request_id
    # The settings have to change the outcome for the comparison to mean anything.
    assert any(not torch.equal(expected[request_id].codes, greedy[request_id].codes) for request_id, _ in plan)


def test_a_request_that_cannot_be_built_is_rejected_and_the_rest_still_run_and_a_rerun_does_not_retry_it(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    missing_audio = (tmp_path / "gone" / "missing.wav").as_posix()
    rows = [
        row("ok-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
        row("no-audio", "hao", references=[{"audio_path": missing_audio, "text": "ref"}],
            sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
        row("too-long", "a" * 600, sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ]
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 1  # two requests did not finish

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    latest = run.latest_results()
    assert latest["ok-1"]["status"] == "ok"
    for request_id in ("no-audio", "too-long"):
        assert latest[request_id]["status"] == "error", request_id
        assert latest[request_id]["error_kind"] == "rejected", request_id
        assert latest[request_id]["error"], request_id
        assert latest[request_id]["attempts"] == 1, request_id

    before = (out / "results.jsonl").read_bytes()
    assert run_cli(requests, out, batch_engine) == 1
    assert (out / "results.jsonl").read_bytes() == before  # rejected requests are not retried


def test_epsilon_cutoff_must_be_set_on_every_request_of_a_run_or_on_none_and_a_mix_is_refused_before_loading(tmp_path, pinned_noise):
    rows = [
        row("e-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": None, "max_new_tokens": 3, "epsilon_cutoff": 0.1}),
        row("e-2", "hao", sampling={"temperature": None, "top_p": None, "top_k": None, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ]
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    loads = []
    assert run_cli(requests, out, None, load=lambda checkpoint, device: loads.append(checkpoint)) == 2
    assert loads == []  # refused before the model is loaded
    assert not (out / "run.json").exists()  # and nothing is written


def test_a_run_whose_requests_all_set_epsilon_cutoff_uses_reference_sampling_as_the_engine_does(tmp_path, row_invariant_noise):
    reference_engine, batch_engine, _ = engines(eos_offset=0.0)
    plan = [("e-1", "ni hao", 0.1), ("e-2", "four seven", 0.2), ("e-3", "five", 0.05)]
    rows = [
        row(request_id, text, sampling={"temperature": 0.9, "top_p": 0.9, "top_k": None, "max_new_tokens": 12, "epsilon_cutoff": epsilon})
        for request_id, text, epsilon in plan
    ]
    expected = {
        request_id: reference_engine.synthesize(
            SynthesisRequest(text=text, temperature=0.9, top_p=0.9, epsilon_cutoff=epsilon, max_new_tokens=12)
        )
        for request_id, text, epsilon in plan
    }
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    for request_id, want in expected.items():
        codes = np.load(out / "codes" / f"{request_id}.npy")
        assert np.array_equal(codes.astype(np.int64), want.codes.numpy()), request_id


def test_a_resume_with_other_settings_or_another_request_under_a_stored_id_is_refused_and_writes_nothing(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("f-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0
    kept = {name: (out / name).read_bytes() for name in ("run.json", "requests.jsonl", "results.jsonl")}

    assert run_cli(requests, out, batch_engine, "--max-new-tokens", "20") == 2
    assert run_cli(requests, out, batch_engine, "--model-tag", "another-model") == 2
    changed = write_jsonl(tmp_path / "other" / "requests.jsonl", [
        row("f-1", "hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    assert run_cli(changed, out, batch_engine) == 2
    assert {name: (out / name).read_bytes() for name in kept} == kept


def test_limit_and_ids_file_pick_the_requests_to_run_and_an_unknown_or_repeated_id_is_refused(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row(f"g-{number}", "ni hao", sampling=dict(sampling)) for number in range(1, 5)])

    from d3eval.runfiles import RunDir

    first = tmp_path / "limited"
    assert run_cli(requests, first, batch_engine, "--limit", "2") == 0
    assert [item["id"] for item in RunDir(first).read_requests()] == ["g-1", "g-2"]
    assert sorted(RunDir(first).latest_results()) == ["g-1", "g-2"]

    ids = tmp_path / "ids.txt"
    ids.write_text("g-3\n", encoding="utf-8")
    picked = tmp_path / "picked"
    assert run_cli(requests, picked, batch_engine, "--ids-file", str(ids)) == 0
    assert [item["id"] for item in RunDir(picked).read_requests()] == ["g-3"]

    ids.write_text("g-3\nno-such-id\n", encoding="utf-8")
    refused = tmp_path / "refused"
    assert run_cli(requests, refused, batch_engine, "--ids-file", str(ids)) == 2
    assert not refused.exists()

    repeated = write_jsonl(tmp_path / "dup" / "requests.jsonl", [row("d-1", "a", sampling=dict(sampling)), row("d-1", "b", sampling=dict(sampling))])
    assert run_cli(repeated, tmp_path / "dup-run", batch_engine) == 2
    assert not (tmp_path / "dup-run").exists()


def test_eos_on_the_first_step_gives_an_ok_row_with_an_empty_wav_and_codes_of_no_frames(tmp_path, pinned_noise):
    reference_engine, batch_engine, _ = engines(eos_offset=10.0)  # eos wins on the first step for every prompt
    plan = [("z-1", "ni hao"), ("z-2", "four seven")]
    rows = [row(request_id, text, sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 5, "epsilon_cutoff": None})
            for request_id, text in plan]
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", rows)
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    for request_id, text in plan:
        want = reference_engine.synthesize(SynthesisRequest(text=text, top_k=1, max_new_tokens=5))
        assert want.finish_reason == "eos" and want.completion_tokens == 0
        result = run.latest_results()[request_id]
        assert result["status"] == "ok" and result["finish_reason"] == "eos" and result["completion_tokens"] == 0
        codes = np.load(out / "codes" / f"{request_id}.npy")
        assert codes.dtype == np.int16 and codes.shape == (NUM_CODEBOOKS, 0)
        info = sf.info(run.wav_path(request_id))
        assert info.frames == 0 and info.samplerate == CODEC_RATE


def test_a_busy_gpu_lock_refuses_before_any_write_and_the_run_is_pinned_to_the_a100(tmp_path, monkeypatch):
    from teacher import batch_generate
    from teacher.gpu_lock import A100_UUID, GpuBusyError

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # restored after the test; the command line sets it

    def busy(purpose, eta_minutes, **kwargs):
        raise GpuBusyError("GPU lock is held: someone else / 01 / teacher / 2026-11-27 18:00")

    monkeypatch.setattr(batch_generate, "gpu_lock", busy)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("b-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    loads = []
    code = main(
        ["--requests", str(requests), "--out", str(out), "--checkpoint", "tiny", "--device", "cuda:0"],
        load_engine=lambda checkpoint, device: loads.append(checkpoint),
    )
    assert code == 2 and loads == []
    assert not (out / "run.json").exists() and not (out / "requests.jsonl").exists()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == A100_UUID


def test_on_cuda_the_gpu_lock_spans_the_load_and_the_run_and_the_graphs_are_captured_before_the_loop(tmp_path, pinned_noise, monkeypatch):
    from contextlib import contextmanager

    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    events = []

    @contextmanager
    def recording_lock(purpose, eta_minutes, **kwargs):
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    class RecordingGraphs:
        def __init__(self, decoder):
            self.decoder = decoder

        def capture_all(self):
            events.append("capture")

        def step(self):
            return self.decoder.step()

    monkeypatch.setattr(batch_generate, "gpu_lock", recording_lock)
    monkeypatch.setattr(batch_generate, "BatchDecodeGraphs", RecordingGraphs)
    monkeypatch.setattr(batch_generate, "_cuda_synchronize", lambda device: None)
    monkeypatch.setattr(batch_generate, "_device_free_gib", lambda device: 10.0)
    monkeypatch.setattr(batch_generate, "_peak_reserved_gib", lambda device: 1.5)
    monkeypatch.setattr(batch_generate, "_assert_one_card_visible", lambda device: None)
    monkeypatch.setattr(batch_generate, "_seed_run", lambda injected, cuda: 4321)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("c-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    code = main(
        ["--requests", str(requests), "--out", str(out), "--checkpoint", "tiny", "--device", "cuda:0"],
        load_engine=lambda checkpoint, device: (events.append("load"), batch_engine)[1],
    )
    assert code == 0
    assert events == ["lock", "load", "capture", "unlock"]
    entry = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[0]
    assert entry["device_free_gib_min"] == 10.0 and entry["peak_reserved_gib"] == 1.5
    assert entry["seed"] == 4321


def test_a_non_finite_step_makes_that_request_an_error_and_a_rerun_regenerates_it_with_attempts_2(tmp_path, pinned_noise, monkeypatch):
    from d3eval.runfiles import RunDir
    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    armed = {"on": True}

    class NonFiniteOnceForSlotOne(batch_generate.BatchDecoder):
        def step(self):
            sampled, finite = super().step()
            if armed["on"]:  # the first step: slot 1 holds the second request, n-bad
                armed["on"] = False
                finite = finite.clone()
                finite[1] = False
            return sampled, finite

    monkeypatch.setattr(batch_generate, "BatchDecoder", NonFiniteOnceForSlotOne)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("n-a", "ni hao", sampling=dict(sampling)),
        row("n-bad", "four seven", sampling=dict(sampling)),
        row("n-b", "five", sampling=dict(sampling)),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 1

    run = RunDir(out)
    first = run.latest_results()
    assert first["n-a"]["status"] == "ok" and first["n-b"]["status"] == "ok"
    assert first["n-bad"]["status"] == "error"
    assert first["n-bad"]["error_kind"] == "server_or_unknown"
    assert first["n-bad"]["attempts"] == 1
    assert first["n-bad"]["error"] == "non-finite logits at frame 0"
    assert not run.wav_path("n-bad").exists()

    assert run_cli(requests, out, batch_engine) == 0
    latest = run.latest_results()
    assert latest["n-bad"]["status"] == "ok" and latest["n-bad"]["attempts"] == 2
    assert latest["n-a"] == first["n-a"] and latest["n-b"] == first["n-b"]  # the finished ones are not regenerated
    assert len(run.read_results()) == 4


def test_a_run_directory_held_by_another_run_is_refused_with_exit_2_and_changes_nothing(tmp_path, pinned_noise):
    from d3eval.runfiles import RunLock

    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("l-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    with RunLock(out):
        assert run_cli(requests, out, batch_engine) == 2
    for name in ("run.json", "requests.jsonl", "results.jsonl", "gen_stats.json"):
        assert not (out / name).exists(), name
    assert run_cli(requests, out, batch_engine) == 0  # the lock went with its holder; a normal run goes through


def test_a_codec_failure_stops_the_run_with_its_error_in_the_stats_and_a_rerun_generates_the_rest(tmp_path, pinned_noise, monkeypatch):
    from d3eval.runfiles import RunDir
    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("c-1", "ni hao", sampling=dict(sampling)),
        row("c-2", "hao", sampling=dict(sampling)),
    ])
    out = tmp_path / "run"
    real_decode = batch_generate._decode_audio

    def codec_out_of_memory(engine, codes):
        raise RuntimeError("codec: out of memory")

    monkeypatch.setattr(batch_generate, "_decode_audio", codec_out_of_memory)
    assert run_cli(requests, out, batch_engine) == 1
    entry = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[-1]
    assert entry["stopped"] == "RuntimeError: codec: out of memory"
    assert entry["n_ok"] == 0

    monkeypatch.setattr(batch_generate, "_decode_audio", real_decode)
    assert run_cli(requests, out, batch_engine) == 0
    run = RunDir(out)
    assert sorted(item["id"] for item in run.read_results() if item["status"] == "ok") == ["c-1", "c-2"]
    assert all(row["attempts"] == 1 for row in run.latest_results().values())


def test_out_of_range_arguments_are_refused_before_anything_is_written(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("v-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    refused = [
        ["--slots", "129"],
        ["--slots", "0"],
        ["--capacity", "0"],
        ["--prefill-chunk", "0"],
        ["--max-new-tokens", "0"],
        ["--eta-minutes", "0"],
        ["--device", "cuda:1"],
        ["--device", "not-a-device"],
        ["--seed", "-1"],
    ]
    for index, extra in enumerate(refused):
        out = tmp_path / f"run-{index}"
        assert run_cli(requests, out, batch_engine, *extra) == 2, extra
        assert not out.exists(), extra


def test_python_m_runs_the_cli_and_a_refusal_exits_2_with_its_message(tmp_path):
    import subprocess

    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("m-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": 0.1}),
        row("m-2", "hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    repo_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "-m", "teacher.batch_generate", "--requests", str(requests), "--out", str(out),
         "--checkpoint", "tiny", "--device", "cpu"],
        cwd=repo_root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 2, completed.stderr
    assert "epsilon_cutoff must be set on every request" in completed.stderr
    assert not out.exists()


def test_a_field_of_the_wrong_type_is_rejected_by_name_and_the_rest_still_run(tmp_path, pinned_noise):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("t-ok", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
        row("t-type", "hao", sampling={"temperature": "hot", "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 1
    latest = RunDir(out).latest_results()
    assert latest["t-ok"]["status"] == "ok"
    assert latest["t-type"]["error_kind"] == "rejected"
    assert latest["t-type"]["error"] == "RequestRejected: temperature must be a number or null"
    assert run_cli(requests, out, batch_engine) == 1  # a rejected request is not retried
    assert len(RunDir(out).read_results()) == 2


def test_a_bug_while_building_a_request_stops_the_run_and_records_nothing_for_it(tmp_path, pinned_noise, monkeypatch):
    from d3eval.runfiles import RunDir
    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("b-1", "ni hao", sampling=dict(sampling)),
        row("b-bug", "hao", sampling=dict(sampling)),
    ])
    out = tmp_path / "run"
    real_prompt_for = batch_generate.prompt_for

    def prompt_with_a_bug(item, engine, clips):
        if item["id"] == "b-bug":
            raise TypeError("builder bug")
        return real_prompt_for(item, engine, clips)

    monkeypatch.setattr(batch_generate, "prompt_for", prompt_with_a_bug)
    assert run_cli(requests, out, batch_engine) == 1
    assert "b-bug" not in RunDir(out).latest_results()  # a bug is not a rejection, so no row
    entry = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[-1]
    assert entry["stopped"] == "RuntimeError: building request 'b-bug' failed: TypeError: builder bug"  # names it for --ids-file

    monkeypatch.setattr(batch_generate, "prompt_for", real_prompt_for)
    assert run_cli(requests, out, batch_engine) == 0  # after the fix, a resume builds it
    latest = RunDir(out).latest_results()
    assert latest["b-1"]["attempts"] == 1 and latest["b-bug"]["attempts"] == 1


def test_the_cuda_run_needs_exactly_one_card_visible_after_the_uuid_pin(monkeypatch):
    import torch

    from teacher import batch_generate

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)  # the pin came too late: both cards visible
    with pytest.raises(RuntimeError, match="2 CUDA devices are visible"):
        batch_generate._assert_one_card_visible(torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    batch_generate._assert_one_card_visible(torch.device("cuda:0"))


def test_a_previous_take_with_a_null_codes_path_is_built_from_its_audio(tmp_path, pinned_noise):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=0.0)
    clip = write_clip(tmp_path / "takes" / "prev.wav", 1.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("p-1", "ni hao",
            previous_takes=[{"text": "hao", "audio_path": str(clip), "codes_path": None}],
            sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0
    assert RunDir(out).latest_results()["p-1"]["status"] == "ok"


def test_a_bad_codes_file_or_codes_path_is_rejected_by_name_and_the_rest_still_run(tmp_path, pinned_noise):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=0.0)
    flat = tmp_path / "takes" / "flat.npy"
    flat.parent.mkdir(parents=True, exist_ok=True)
    np.save(flat, np.zeros(5, dtype=np.int16))  # one-dimensional: not [num_codebooks, frames]
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("c-ok", "ni hao", sampling=dict(sampling)),
        row("c-flat", "hao", previous_takes=[{"text": "hao", "codes_path": str(flat)}], sampling=dict(sampling)),
        row("c-shape", "hao", previous_takes=[{"text": "hao", "codes_path": 123, "audio_path": None}], sampling=dict(sampling)),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 1
    latest = RunDir(out).latest_results()
    assert latest["c-ok"]["status"] == "ok"
    assert latest["c-flat"]["error_kind"] == "rejected" and "codes must be integer" in latest["c-flat"]["error"]  # fish's own check
    assert latest["c-shape"]["error_kind"] == "rejected" and "codes_path must be a string or null" in latest["c-shape"]["error"]


def test_a_budget_clamped_by_capacity_is_logged_and_counted_and_its_length_ends_are_listed_up_to_50(tmp_path, pinned_noise, capsys):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=-100.0)  # eos never wins, so every request runs to its budget
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 1000, "epsilon_cutoff": None}
    ids = [f"k-{number:02d}" for number in range(52)]
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row(request_id, "ni hao", sampling=dict(sampling)) for request_id in ids])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--capacity", "256", "--slots", "16") == 0  # the prompt is 144 rows

    entry = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[-1]
    assert entry["n_clamped"] == 52 and entry["n_clamped_length"] == 52
    assert len(entry["clamped_length_ids"]) == 50  # the list is capped; the count is not
    assert set(entry["clamped_length_ids"]) <= set(ids)
    results = RunDir(out).latest_results()
    assert {results[request_id]["finish_reason"] for request_id in ids} == {"length"}
    assert len({results[request_id]["completion_tokens"] for request_id in ids}) == 1  # one clamped budget for all
    assert sum(line.startswith("clamped ") for line in capsys.readouterr().err.splitlines()) == 52


def test_a_clamped_request_is_counted_as_length_only_when_it_ends_by_length(tmp_path, pinned_noise, capsys):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("e-1", "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 1000, "epsilon_cutoff": None}),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--capacity", "256") == 0
    entry = json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[-1]
    reason = RunDir(out).latest_results()["e-1"]["finish_reason"]
    assert entry["n_clamped"] == 1
    assert entry["n_clamped_length"] == (1 if reason == "length" else 0)
    assert entry["clamped_length_ids"] == (["e-1"] if reason == "length" else [])
    assert any(line.startswith("clamped e-1") for line in capsys.readouterr().err.splitlines())


def test_progress_lines_come_every_50_completions_and_every_60_seconds_and_say_n_a_for_the_device_on_cpu(tmp_path, pinned_noise, monkeypatch, capsys):
    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row(f"g-{number:02d}", "ni hao", sampling=dict(sampling)) for number in range(52)])
    assert run_cli(requests, tmp_path / "many", batch_engine, "--slots", "16") == 0
    progress = [line for line in capsys.readouterr().err.splitlines() if line.startswith("progress: ")]
    assert any(line.startswith("progress: 50/52 done") for line in progress), progress
    assert all("frames/s" in line and "device free n/a (cpu)" in line for line in progress)

    ticks = iter(range(0, 10**9, 30))  # the clock moves 30 s per reading, so a minute passes every two steps
    monkeypatch.setattr(batch_generate, "CLOCK", lambda: float(next(ticks)))
    small = write_jsonl(tmp_path / "in2" / "requests.jsonl", [row(f"s-{number}", "ni hao", sampling=dict(sampling)) for number in range(3)])
    assert run_cli(small, tmp_path / "slow", batch_engine, "--slots", "3") == 0
    by_time = [line for line in capsys.readouterr().err.splitlines() if line.startswith("progress: ") and "/3 done" in line]
    assert by_time, "no progress line for the 60-second interval"


def test_the_seed_is_recorded_in_gen_stats_and_an_injected_seed_is_the_one_used(tmp_path, pinned_noise):
    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("sd-1", "ni hao", sampling=dict(sampling))])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--seed", "1234") == 0
    assert json.loads((out / "gen_stats.json").read_text(encoding="utf-8"))[-1]["seed"] == 1234

    drawn = tmp_path / "drawn"
    argv = ["--requests", str(requests), "--out", str(drawn), "--checkpoint", "tiny", "--device", "cpu", "--slots", "3", "--capacity", "512"]
    assert main(argv, load_engine=lambda checkpoint, device: batch_engine) == 0
    seed = json.loads((drawn / "gen_stats.json").read_text(encoding="utf-8"))[-1]["seed"]
    assert isinstance(seed, int) and 0 <= seed < 2**63


def test_a_resume_with_another_checkpoint_or_capacity_is_refused_with_exit_2_and_names_the_setting(tmp_path, pinned_noise, capsys):
    _, batch_engine, _ = engines(eos_offset=0.0)
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("r-1", "ni hao", sampling=dict(sampling))])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 0
    before = (out / "run.json").read_bytes()
    stored = json.loads(before)
    assert stored["capacity"] == 512 and stored["checkpoint"].endswith("tiny")
    capsys.readouterr()

    assert run_cli(requests, out, batch_engine, "--capacity", "256") == 2
    assert "capacity" in capsys.readouterr().err
    assert run_cli(requests, out, batch_engine, "--checkpoint", "other-checkpoint") == 2
    assert "checkpoint" in capsys.readouterr().err
    assert (out / "run.json").read_bytes() == before


REV_A = "78e5ab79e49a-int4-5ab19166a85e"
REV_B = "0123456789ab-int4-fedcba987654"
UNIT_SAMPLING = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}


@pytest.fixture
def fish_commit(monkeypatch):
    from teacher import batch_generate

    monkeypatch.setattr(batch_generate, "_fish_commit", lambda: "f00d")


def write_identity_file(directory: Path, revision: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "teacher_identity.json").write_text(json.dumps({"format_version": 1, "revision": revision}), encoding="utf-8")
    return directory


def edit_run_json(out: Path, change) -> None:
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    change(run)
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_a_new_run_records_the_identity_of_the_checkpoint_it_was_made_from(tmp_path, pinned_noise, fish_commit):
    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = write_identity_file(tmp_path / "ckpt", REV_A)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("i-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"

    assert run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt)) == 0

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["backend_identity"] == {
        "checkpoint": str(ckpt.resolve()), "checkpoint_revision": REV_A, "fish_speech_commit": "f00d",
    }


def test_a_checkpoint_with_only_a_download_manifest_records_its_hf_revision_and_one_with_nothing_records_null(
    tmp_path, pinned_noise, fish_commit
):
    _, batch_engine, _ = engines(eos_offset=0.0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("m-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    source = tmp_path / "source"
    source.mkdir()
    (source / "download_manifest.json").write_text(json.dumps({"hf_revision": "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"}), encoding="utf-8")
    bare = tmp_path / "bare"
    bare.mkdir()

    assert run_cli(requests, tmp_path / "run-source", batch_engine, "--checkpoint", str(source)) == 0
    assert run_cli(requests, tmp_path / "run-bare", batch_engine, "--checkpoint", str(bare)) == 0

    source_run = json.loads((tmp_path / "run-source" / "run.json").read_text(encoding="utf-8"))
    bare_run = json.loads((tmp_path / "run-bare" / "run.json").read_text(encoding="utf-8"))
    assert source_run["backend_identity"]["checkpoint_revision"] == "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"
    assert bare_run["backend_identity"]["checkpoint_revision"] is None


def test_a_resume_under_another_revision_is_refused_before_the_gpu_lock_or_any_load_and_changes_nothing(
    tmp_path, pinned_noise, fish_commit, monkeypatch, capsys
):
    from teacher import batch_generate

    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = write_identity_file(tmp_path / "ckpt", REV_A)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("r-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt)) == 0
    kept = {name: (out / name).read_bytes() for name in ("run.json", "requests.jsonl", "results.jsonl")}
    write_identity_file(ckpt, REV_B)
    capsys.readouterr()
    monkeypatch.setattr(batch_generate, "_device_lock", lambda args: pytest.fail("the GPU lock was taken"))
    loads = []

    code = run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt),
                   load=lambda checkpoint, device: (loads.append(checkpoint), batch_engine)[1])

    assert code == 2
    assert "backend_identity.checkpoint_revision" in capsys.readouterr().err
    assert loads == []
    assert {name: (out / name).read_bytes() for name in kept} == kept


def test_a_recorded_revision_is_refused_when_the_directory_has_no_identity_any_more(tmp_path, pinned_noise, fish_commit, capsys):
    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = write_identity_file(tmp_path / "ckpt", REV_A)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("n-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt)) == 0
    before = (out / "run.json").read_bytes()
    (ckpt / "teacher_identity.json").unlink()
    capsys.readouterr()

    assert run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt)) == 2
    assert (out / "run.json").read_bytes() == before


def test_a_run_dir_from_before_the_identity_was_recorded_resumes_under_any_revision_and_keeps_its_run_json(
    tmp_path, pinned_noise, fish_commit
):
    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = write_identity_file(tmp_path / "ckpt", REV_A)
    first = write_jsonl(tmp_path / "in" / "first.jsonl", [row("o-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"
    assert run_cli(first, out, batch_engine, "--checkpoint", str(ckpt)) == 0
    edit_run_json(out, lambda run: run.pop("backend_identity"))
    before = (out / "run.json").read_bytes()
    write_identity_file(ckpt, REV_B)
    more = write_jsonl(tmp_path / "in" / "more.jsonl", [
        row("o-1", "ni hao", sampling=dict(UNIT_SAMPLING)), row("o-2", "hao", sampling=dict(UNIT_SAMPLING)),
    ])

    assert run_cli(more, out, batch_engine, "--checkpoint", str(ckpt)) == 0

    from d3eval.runfiles import RunDir

    assert RunDir(out).latest_results()["o-2"]["status"] == "ok"
    assert (out / "run.json").read_bytes() == before


def test_a_run_whose_recorded_revision_is_null_resumes_under_a_revision(tmp_path, pinned_noise, fish_commit):
    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = write_identity_file(tmp_path / "ckpt", REV_A)
    first = write_jsonl(tmp_path / "in" / "first.jsonl", [row("p-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"
    assert run_cli(first, out, batch_engine, "--checkpoint", str(ckpt)) == 0
    edit_run_json(out, lambda run: run["backend_identity"].update(checkpoint_revision=None))
    write_identity_file(ckpt, REV_B)

    assert run_cli(first, out, batch_engine, "--checkpoint", str(ckpt)) == 0


def test_a_broken_identity_file_is_refused_with_exit_2_and_nothing_is_written(tmp_path, pinned_noise, capsys):
    _, batch_engine, _ = engines(eos_offset=0.0)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "teacher_identity.json").write_text("{not json", encoding="utf-8")
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("b-1", "ni hao", sampling=dict(UNIT_SAMPLING))])
    out = tmp_path / "run"

    assert run_cli(requests, out, batch_engine, "--checkpoint", str(ckpt)) == 2
    assert "teacher_identity.json" in capsys.readouterr().err
    assert not (out / "run.json").exists()


def test_a_zero_byte_codes_file_is_rejected_by_name_and_the_rest_still_run(tmp_path, pinned_noise):
    from d3eval.runfiles import RunDir

    _, batch_engine, _ = engines(eos_offset=0.0)
    empty = tmp_path / "takes" / "empty.npy"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_bytes(b"")  # np.load raises EOFError on an empty file
    sampling = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None}
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("e-ok", "ni hao", sampling=dict(sampling)),
        row("e-empty", "hao", previous_takes=[{"text": "hao", "codes_path": str(empty)}], sampling=dict(sampling)),
    ])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine) == 1
    latest = RunDir(out).latest_results()
    assert latest["e-ok"]["status"] == "ok"
    assert latest["e-empty"]["error_kind"] == "rejected" and "cannot be read" in latest["e-empty"]["error"]


def test_shard_runs_only_its_requests(tmp_path, pinned_noise):
    from d3eval.runfiles import in_shard

    _, batch_engine, _ = engines(eos_offset=0.0)
    ids = [f"v-{k}" for k in range(6)]
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row(i, "ni hao", sampling={"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 3, "epsilon_cutoff": None})
        for i in ids])
    out = tmp_path / "run"
    assert run_cli(requests, out, batch_engine, "--shard", "1/2") == 0
    done = {json.loads(line)["id"] for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()}
    assert done == {i for i in ids if in_shard(i, (1, 2))}

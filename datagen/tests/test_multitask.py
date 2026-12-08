"""datagen/multitask.py: multi_ref, long_form and infill requests made from real runs, in tmp_path.

The source runs are tiny: speakers with a few clips each, codes [10, T] of random values below the fake teacher's
codebook size, and wavs of T * samples_per_frame samples. Nothing needs a GPU. The end-to-end test runs
teacher.extract_targets on the fake teacher of teacher/check_teacher_forced.py.
"""

import json
import os
import random
import re
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from datagen import multitask as mt
from d3eval.ming_window import FPS
from d3eval.runfiles import RunDir, append_jsonl_many
from teacher.batch_generate import _check_request_shape
from teacher.check_teacher_forced import CharTokenizer, tiny_config
from teacher.native_prompt import cut_infill

NUM_CODEBOOKS = 10
HEAD_WIDTH = 64  # the fake teacher's codebook size: codes must stay below it
CHARS = "今天天气很好我们去公园散步吧听说明日有雨记得带伞"
SAMPLING = {"temperature": None, "top_p": None, "top_k": None, "max_new_tokens": None, "epsilon_cutoff": None}
CHECKPOINT = "teacher-a"


def make_text(rng, n: int) -> str:
    """n random characters, a comma after the second one half the time, and a full stop at the end."""
    chars = [CHARS[i] for i in rng.integers(0, len(CHARS), size=n)]
    if n >= 4 and rng.random() < 0.5:
        chars.insert(2, "，")
    return "".join(chars) + "。"


def make_run(root: Path, clips, *, dataset="aishell3", checkpoint=CHECKPOINT, rate=44100, samples_per_frame=2048,
             seed=0, rejected=(), unencoded=(), error_only=()) -> Path:
    """A source run as real_speech leaves it. clips: (id, speaker, frames) or (id, speaker, frames, rate).
    rejected ids get their ok row and then an error row, as reject appends; unencoded ids get no codes file;
    error_only ids have only an error row, with a codes file that must still not be used."""
    rng = np.random.default_rng(seed)
    run = RunDir(root)
    (root / "wavs").mkdir(parents=True)
    (root / "codes").mkdir()
    run.write_run({"backend": "teacher-batch", "backend_url": None, "model_tag": "unit", "checkpoint": checkpoint,
                   "dataset": dataset, "capacity": 2048})
    requests, results = [], []
    for spec in clips:
        cid, speaker, frames = spec[0], spec[1], spec[2]
        clip_rate = spec[3] if len(spec) > 3 else rate
        text = make_text(rng, int(rng.integers(6, 12)))
        requests.append({"id": cid, "text": text, "references": [], "previous_takes": [], "sampling": dict(SAMPLING),
                         "meta": {"ability": "voice_cloning", "dataset": dataset, "speaker": speaker,
                                  "cer_text": text, "ref_source": dataset}})
        wav = f"wavs/{cid}.wav"
        sf.write(str(root / wav), (0.05 * rng.standard_normal(frames * samples_per_frame)).astype(np.float32), clip_rate)
        codes = rng.integers(0, HEAD_WIDTH, size=(NUM_CODEBOOKS, frames)).astype(np.int16)
        if cid not in unencoded:
            np.save(root / "codes" / f"{cid}.npy", codes)
        ok_row = {"id": cid, "status": "ok", "wav": wav, "finish_reason": "eos", "completion_tokens": frames,
                  "sample_rate": clip_rate, "error_kind": None, "attempts": 1, "error": None}
        error_row = {"id": cid, "status": "error", "wav": None, "finish_reason": None, "error_kind": "qc",
                     "error": "qc: cer 0.2 fails", "attempts": 1}
        if cid in error_only:
            results.append(error_row)
        elif cid in rejected:
            results += [ok_row, error_row]
        else:
            results.append(ok_row)
    run.append_requests(requests)
    append_jsonl_many(run.results_path, results)
    return root


def transcripts(run: Path) -> dict:
    return {row["id"]: row["text"] for row in RunDir(run).read_requests()}


def align_rows(run: Path, items) -> list:
    """ming_align-style rows for (id, text, frames): one unit per kept character, evenly spread over the codes'
    duration (frames / FPS), and one unit per punctuation mark, which carries no character."""
    rows = []
    for cid, text, frames in items:
        duration = frames / FPS
        kept = [c for c in text if c.isalnum()]
        step, t, units = duration / len(kept), 0.0, []
        for ch in text:
            if ch.isalnum():
                units.append({"text": ch, "start_s": round(t, 6), "end_s": round(t + step, 6)})
                t += step
            else:
                units.append({"text": ch, "start_s": round(t, 6), "end_s": round(t, 6)})
        rows.append({"id": cid, "wav": str(run / f"wavs/{cid}.wav"), "text": text, "duration_s": duration,
                     "units": units, "aligner": "unit", "language": "Chinese"})
    return rows


def align_all(run: Path) -> dict:
    """Alignment rows by id for every clip of a run made by make_run; the duration is the codes' frames over FPS."""
    texts = transcripts(run)
    items = [(cid, text, np.load(run / "codes" / f"{cid}.npy", mmap_mode="r").shape[1]) for cid, text in texts.items()]
    return {row["id"]: row for row in align_rows(run, items)}


def build(tmp_path, sources, counts, *, name="out", seed=0, aligns=None, ref_weights=None):
    out = tmp_path / name
    made = mt.build([Path(s) for s in sources], out, counts, seed=seed, ref_weights=ref_weights, aligns=aligns or {})
    return out, made


def pool_by_id(*runs) -> dict:
    return {clip.id: clip for clip in mt.load_pool([Path(r) for r in runs])[0]}


def codes_of(run: Path, name: str) -> np.ndarray:
    """codes/<name>.npy of a run directory (name is a request id there)."""
    return np.load(run / "codes" / f"{name}.npy")


@pytest.fixture
def sources(tmp_path):
    """Three speakers of five clips at 44.1 kHz (one clip of s2 at 16 kHz, so a long sample mixes rates), and a
    fourth speaker of four clips in a second run at 16 kHz."""
    clips = [(f"{s}{k}", s, 30 + 7 * k + 3 * j, 16000 if (s, k) == ("s2", 0) else 44100)
             for j, s in enumerate(["s1", "s2", "s3"]) for k in range(5)]
    run1 = make_run(tmp_path / "run1", clips, seed=1)
    run2 = make_run(tmp_path / "run2", [(f"d{k}", "s4", 40 + 5 * k, 16000) for k in range(4)], seed=2, rate=16000)
    return run1, run2


def test_only_latest_ok_rows_with_codes_are_used(tmp_path):
    good = [(f"g{k}", "s1", 25 + k) for k in range(5)] + [(f"h{k}", "s2", 26 + k) for k in range(5)]
    bad = [("rej", "s1", 30), ("nocodes", "s1", 31), ("errlast", "s2", 32)]
    run = make_run(tmp_path / "run", good + bad, rejected=("rej",), unencoded=("nocodes",), error_only=("errlast",),
                   seed=3)
    texts = transcripts(run)
    aligns = {r["id"]: r for r in align_rows(run, [(c, texts[c], f) for c, _, f in good + bad])}
    # g0 is rejected in a second run: it is out of the pool although the first run has it ok
    later = make_run(tmp_path / "later", [("g0", "s1", 25)], rejected=("g0",), seed=4)
    assert set(pool_by_id(run, later)) == {c for c, _, _ in good} - {"g0"}
    out, made = build(tmp_path, [run, later], {"multi_ref": 6, "long_form": 2, "infill": 6}, aligns=aligns)

    assert made == {"multi_ref": 6, "long_form": 2, "infill": 6}
    rejected_ids = {"rej", "nocodes", "errlast", "g0"}
    for row in RunDir(out).read_requests():
        assert not set(row["meta"]["source_ids"]) & rejected_ids, row["id"]
        for ref in row["references"]:
            assert Path(ref["audio_path"]).stem not in rejected_ids, row["id"]
        if "infill" in row:
            assert Path(row["infill"]["source"]["codes_path"]).stem not in rejected_ids
    stored = {p.stem.split("-", 1)[1] for p in (out / "codes").glob("*.npy")}
    assert not stored & rejected_ids


def test_multi_ref_references_are_same_speaker_distinct_and_exclude_the_target(tmp_path, sources):
    run1, run2 = sources
    out, made = build(tmp_path, [run1, run2], {"multi_ref": 15}, seed=4)
    assert made["multi_ref"] == 15
    pool = pool_by_id(run1, run2)
    counts = set()
    for row in RunDir(out).read_requests():
        target = row["meta"]["source_ids"][0]
        refs = [Path(r["audio_path"]).stem for r in row["references"]]
        counts.add(len(refs))
        assert 1 <= len(refs) <= 3
        assert len(set(refs)) == len(refs) and target not in refs
        assert {pool[r].speaker for r in refs} == {pool[target].speaker}
        assert [r["text"] for r in row["references"]] == [pool[r].text for r in refs]
        assert all(Path(r["audio_path"]).is_file() for r in row["references"])
        assert np.array_equal(codes_of(out, row["id"]), np.load(pool[target].codes))
    assert len(counts) > 1  # the reference count is drawn per request, not fixed


def test_multi_ref_weights_choose_the_reference_count(tmp_path, sources):
    run1, run2 = sources
    out, _ = build(tmp_path, [run1, run2], {"multi_ref": 6}, seed=5, ref_weights={1: 0.0, 2: 0.0, 3: 1.0})
    assert {len(row["references"]) for row in RunDir(out).read_requests()} == {3}


def test_long_form_codes_are_the_concatenation_and_text_the_join(tmp_path, sources):
    run1, run2 = sources
    out, made = build(tmp_path, [run1, run2], {"long_form": 8}, seed=6)
    assert made["long_form"] == 8
    pool = pool_by_id(run1, run2)
    mixed = 0  # samples whose clips have different rates, so the wav is resampled
    for row in RunDir(out).read_requests():
        segments, ref = row["meta"]["source_ids"][:-1], row["meta"]["source_ids"][-1]
        mixed += len({pool[i].rate for i in segments}) > 1
        assert 2 <= len(segments) <= 4 and ref not in segments
        assert len({pool[i].speaker for i in segments + [ref]}) == 1
        assert row["text"] == "".join(pool[i].text for i in segments)
        assert [Path(r["audio_path"]).stem for r in row["references"]] == [ref]
        expected = np.concatenate([np.load(pool[i].codes) for i in segments], axis=1)
        assert np.array_equal(codes_of(out, row["id"]), expected)
        wav, rate = sf.read(str(out / f"wavs/{row['id']}.wav"), dtype="float32")
        assert rate == pool[segments[0]].rate  # the first clip's rate; the 16 kHz clips are resampled to it
        seconds = sum(pool[i].duration_s for i in segments)
        assert abs(len(wav) / rate - seconds) < 0.01 * len(segments) + 0.01
    assert mixed >= 1


def test_infill_frames_reconstruct_the_source_and_cut_on_aligned_boundaries(tmp_path):
    items = [(f"e{k}", "s1", 30 + 3 * k) for k in range(6)]
    extra = [("noalign", "s1", 40), ("errrow", "s1", 41), ("mismatch", "s1", 42)]
    run = make_run(tmp_path / "run", items + extra, seed=7)
    texts = transcripts(run)
    rows = align_rows(run, [(c, texts[c], f) for c, _, f in items])
    rows.append({"id": "errrow", "wav": "", "text": texts["errrow"], "error": "aligner failed"})
    rows.append({"id": "mismatch", "wav": "", "text": "别的话", "duration_s": 1.0, "units": []})
    out, made = build(tmp_path, [run], {"infill": 6}, seed=8, aligns={r["id"]: r for r in rows})
    assert made["infill"] == 6

    results = {r["id"]: r for r in RunDir(out).read_results()}
    for row in RunDir(out).read_requests():
        cid = row["meta"]["source_ids"][0]
        assert cid.startswith("e")  # no alignment row, or an unusable one, is never used
        assert row["id"] == f"continuation_edit-{cid}" and row["text"] == texts[cid]
        assert row["references"] == [] and row["previous_takes"] == []
        src = codes_of(run, cid)
        spec = row["infill"]
        p, s = spec["prefix_frames"], spec["suffix_frames"]
        target = codes_of(out, row["id"])
        assert 0 <= p < s <= src.shape[1]
        assert np.array_equal(np.concatenate([src[:, :p], target, src[:, s:]], axis=1), src)
        assert target.shape[1] == s - p == spec["frames_hint"] >= 1
        assert (p, src.shape[1] - s, target.shape[1]) == tuple(
            results[row["id"]]["infill"][k] for k in ("prefix_frames", "suffix_frames_kept", "middle_frames"))
        window = row["meta"]["window"]
        # floor of the window start and ceiling of its end, to codec frames: no more than a frame outside the window
        # window times are stored rounded to 4 decimals (about 0.002 frames), hence the small tolerance
        assert -0.01 <= window["start_s"] * FPS - p < 1 + 0.01
        assert -0.01 <= s - window["end_s"] * FPS < 1 + 0.01
        assert row["meta"]["cer_text"] == texts[cid]  # the whole text, as ming_requests puts it
        assert window["text"] and window["text"] in texts[cid].replace("，", "").replace("。", "")
        assert (out / "wavs" / f"{row['id']}.wav").read_bytes() == (run / "wavs" / f"{cid}.wav").read_bytes()
        # the request shape and the infill cut that extract_targets runs (prompt_for itself needs the real tokenizer)
        _check_request_shape(row)
        infill = cut_infill(torch.as_tensor(src.astype(np.int64)), p, s, spec["frames_hint"], tiny_config(HEAD_WIDTH))
        assert infill.prefix.shape[1] == p and infill.suffix.shape[1] == src.shape[1] - s


def test_the_same_seed_gives_the_same_run_and_another_seed_a_different_one(tmp_path, sources):
    run1, run2 = sources
    counts = {"multi_ref": 5, "long_form": 3, "infill": 4}
    aligns = {**align_all(run1), **align_all(run2)}
    first, _ = build(tmp_path, [run1, run2], counts, name="a", seed=9, aligns=aligns)
    again, _ = build(tmp_path, [run1, run2], counts, name="b", seed=9, aligns=aligns)
    other, _ = build(tmp_path, [run1, run2], counts, name="c", seed=10, aligns=aligns)
    assert {row["meta"]["ability"] for row in RunDir(first).read_requests()} == {"multi_ref", "long_form", "continuation_edit"}
    for name in ("requests.jsonl", "results.jsonl", "run.json"):
        assert (first / name).read_bytes() == (again / name).read_bytes()
    for path in sorted((first / "codes").glob("*.npy")):
        assert path.read_bytes() == (again / "codes" / path.name).read_bytes()
    assert (first / "requests.jsonl").read_bytes() != (other / "requests.jsonl").read_bytes()


def test_the_run_fits_the_capacity_and_a_sample_that_cannot_fit_is_not_built(tmp_path):
    clips = [(f"L{k}", "s1", 700) for k in range(4)] + [(f"M{k}", "s2", 700) for k in range(4)]
    run = make_run(tmp_path / "run", clips, seed=11)
    texts = transcripts(run)
    aligns = {r["id"]: r for r in align_rows(run, [(c, texts[c], f) for c, _, f in clips])}
    out, made = build(tmp_path, [run], {"multi_ref": 4, "infill": 4}, seed=12, aligns=aligns)
    assert made == {"multi_ref": 4, "infill": 4}
    pool = pool_by_id(run)
    for row in RunDir(out).read_requests():
        if row["meta"]["ability"] == "multi_ref":
            refs = [pool[r] for r in row["meta"]["source_ids"][1:]]
            assert len(refs) == 1  # two references of 700 frames do not fit beside the 700-frame target in 2048 rows
            rows = mt.prompt_rows_estimate(row["text"], refs)
            assert rows + pool[row["meta"]["source_ids"][0]].frames <= mt.CAPACITY
        else:
            spec = row["infill"]
            kept_suffix = spec["suffix_frames"]  # the suffix audio is codes[:, suffix:], the prefix codes[:, :prefix]
            extra = spec["prefix_frames"] + pool[row["meta"]["source_ids"][0]].frames - kept_suffix
            rows = mt.prompt_rows_estimate(row["text"], [], extra_rows=extra)
            assert rows + spec["frames_hint"] <= mt.CAPACITY
    with pytest.raises(mt.UsageError, match="long_form: 1 asked for, 0 clips qualify"):
        build(tmp_path, [run], {"long_form": 1}, name="nofit", seed=13)


class FimTokenizer(CharTokenizer):
    """The fake tokenizer with the two infill markers as single tokens, ids 30 and 31: clear of the text ids 3..29,
    of eos (2) and of the semantic band (from 32). build_native_prompt needs each marker to be one token."""

    MARKERS = {"<|fim_prefix|>": 30, "<|fim_suffix|>": 31}

    def __init__(self, config) -> None:
        super().__init__(config)
        self.special.update(self.MARKERS)

    def encode(self, text: str) -> SimpleNamespace:
        ids = []
        for piece in re.split(r"(<\|fim_prefix\|>|<\|fim_suffix\|>)", text):
            if piece in self.MARKERS:
                ids.append(self.MARKERS[piece])
            elif piece:
                ids += super().encode(piece).ids
        return SimpleNamespace(ids=ids)


def test_end_to_end_extract_targets_stores_every_built_request(tmp_path):
    """Every ability through prompt_for and extract_targets, on the fake teacher with FimTokenizer for infill."""
    from teacher.batch_generate import Clips, prompt_for
    from teacher.check_teacher_forced import fake_engine
    from teacher.extract_targets import main as extract_main

    engine = fake_engine(2, HEAD_WIDTH)
    engine.tokenizer = FimTokenizer(engine.model.config)
    engine.model.tokenizer = engine.tokenizer
    # 160 samples per frame at 16 kHz is the fake codec's own frame, so a reference's codes have the frames the pool says
    clips = [(f"s{k}", "s1", 6 + k) for k in range(4)] + [(f"t{k}", "s2", 7 + k) for k in range(3)]
    run = make_run(tmp_path / "run", clips, rate=16000, samples_per_frame=160, seed=14)
    out, made = build(tmp_path, [run], {"multi_ref": 2, "long_form": 2, "infill": 2}, seed=15, aligns=align_all(run))
    assert made == {"multi_ref": 2, "long_form": 2, "infill": 2}
    target_out = tmp_path / "targets"
    assert extract_main(["--run", str(out), "--out", str(target_out), "--checkpoint", CHECKPOINT, "--device", "cpu"],
                        load_engine=lambda name, device: engine) == 0

    manifest = {row["id"]: row for row in map(json.loads, (target_out / "manifest.jsonl").read_text().splitlines())}
    requests = {r["id"]: r for r in RunDir(out).read_requests()}
    assert set(manifest) == set(requests) and len(requests) == sum(made.values())
    pool = pool_by_id(run)
    for cid, row in requests.items():
        measured = int(prompt_for(row, engine, Clips(engine)).shape[0])
        assert manifest[cid]["rows_prompt"] == measured
        ability = row["meta"]["ability"]
        if ability == "multi_ref":
            estimate = mt.prompt_rows_estimate(row["text"], [pool[r] for r in row["meta"]["source_ids"][1:]])
        elif ability == "long_form":
            estimate = mt.prompt_rows_estimate(row["text"], [pool[row["meta"]["source_ids"][-1]]])
        else:
            spec = row["infill"]
            extra = spec["prefix_frames"] + pool[row["meta"]["source_ids"][0]].frames - spec["suffix_frames"]
            estimate = mt.prompt_rows_estimate(row["text"], [], extra_rows=extra)
        assert estimate >= measured, cid


def test_the_command_line_builds_a_run_and_refuses_bad_counts(tmp_path, sources, capsys):
    run1, run2 = sources
    out = tmp_path / "cli"
    assert mt.main(["build", "--from", str(run1), "--from", str(run2), "--out", str(out),
                    "--counts", "multi_ref=2,long_form=1", "--seed", "0"]) == 0
    assert len(RunDir(out).read_requests()) == 3
    assert mt.main(["build", "--from", str(run1), "--out", str(tmp_path / "bad"), "--counts", "dialogue=1"]) == 2
    assert "dialogue" in capsys.readouterr().err
    assert mt.main(["build", "--from", str(run1), "--out", str(out), "--counts", "multi_ref=1"]) == 2  # not empty


def test_a_resumed_alignment_file_keeps_the_last_row_per_id(tmp_path):
    from datagen.multitask import load_aligns

    path = tmp_path / "align.jsonl"
    rows = [{"id": "x", "wav": "x.wav", "text": "你好", "error": "RuntimeError: oom"},
            {"id": "x", "wav": "x.wav", "text": "你好", "duration_s": 1.0, "units": []}]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert "error" not in load_aligns([path])["x"]


# ---- fim: deletion windows and zero-text event windows (teacher-generation requests) ----

LONG_CHARS = "今天天气很好我们去公园散步吧听说明日有雨记得带伞路上小心别忘了喝水早点回家休息"


def long_text(rng, n: int) -> str:
    """16 to 27 characters, a comma after the sixth, a full stop at the end."""
    chars = [LONG_CHARS[i] for i in rng.integers(0, len(LONG_CHARS), size=n + 16)]
    chars.insert(6, "，")
    return "".join(chars) + "。"


@pytest.fixture
def long_run(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "make_text", long_text)
    clips = [(f"c{k}", "s1" if k % 2 else "s2", 90 + 4 * k) for k in range(40)]
    run = make_run(tmp_path / "long", clips, seed=21)
    return run, align_all(run), mt.load_pool([run])[0]


def kept(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


def test_delete_span_keeps_the_text_clean():
    assert mt.delete_span("你好，我今天很累，对吧。", 2, 5) == "你好，对吧。"  # the comma left of the cut stays, the one after goes
    assert mt.delete_span("你好我今天很累，对吧。", 2, 5) == "你好，对吧。"
    assert mt.delete_span("我今天很累，对吧好的。", 0, 5) == "对吧好的。"  # nothing leads the text
    assert mt.delete_span("你好我今天很累", 2, 5) == "你好"  # to the end


def test_deletion_windows_cover_one_kept_character(long_run):
    run, aligns, pool = long_run
    texts = transcripts(run)
    rows = mt.build_infill_delete(pool, aligns, 30, random.Random(3))
    assert len(rows) == 30
    starts = 0
    for row in rows:
        cid = row["meta"]["source_ids"][0]
        src, tgt, meta = texts[cid], row["text"], row["meta"]
        _check_request_shape(row)  # the real teacher.batch_generate check
        assert row["references"] == [] and row["previous_takes"] == []
        assert row["id"] == f"infill_delete-{cid}" and meta["generate_middle"] is True and meta["fim_kind"] == "infill_delete"
        span = meta["deleted_chars"]
        assert 4 <= span <= 10 and len(kept(src)) - len(kept(tgt)) == span
        assert meta["cer_text"] == tgt and meta["source_text"] == src and not tgt[0] in "，。"
        # the target is the source with one run of `span` consecutive kept characters removed
        s, t = kept(src), kept(tgt)
        assert any(s[:a] + s[a + span:] == t for a in range(len(s) - span + 1))
        window = meta["window"]
        assert len(window["new_text"]) == 1  # exactly one kept character is regenerated
        assert window["end"] - window["start"] == span + 1 and len(window["source_text"]) == span + 1
        assert s[window["start"]:window["end"]] == window["source_text"]
        if meta["at_clip_start"]:  # after the removed span at the start of the clip
            starts += 1
            assert window["start"] == 0 and window["source_text"] == meta["deleted_text"] + window["new_text"]
            assert row["infill"]["prefix_frames"] == 0
        else:  # the unchanged character before it
            assert window["source_text"] == window["new_text"] + meta["deleted_text"]
        spec = row["infill"]
        assert spec["source"] == {"codes_path": (run / "codes" / f"{cid}.npy").resolve().as_posix()}
        p, e = spec["prefix_frames"], spec["suffix_frames"]
        frames = codes_of(run, cid).shape[1]
        assert 0 <= p < e <= frames and 4 <= spec["frames_hint"] <= 8
        assert -0.01 <= window["start_s"] * FPS - p < 1.01 and -0.01 <= e - window["end_s"] * FPS < 1.01
        assert meta["frames"] == {"prefix": p, "suffix": e, "hint": spec["frames_hint"], "source": frames}
    assert starts >= 1  # the clip-start rule is exercised (seed 3)


def test_event_windows_are_only_the_event(long_run):
    run, aligns, pool = long_run
    texts = transcripts(run)
    rows = mt.build_infill_event(pool, aligns, 40, random.Random(4))
    assert len(rows) == 40
    seen = set()
    for row in rows:
        cid = row["meta"]["source_ids"][0]
        src, text, meta = texts[cid], row["text"], row["meta"]
        _check_request_shape(row)
        assert row["references"] == [] and row["previous_takes"] == []
        event = meta["event"]
        seen.add(event)
        assert event in mt.EVENTS and text.count("[") == 1 and text.count(event) == 1
        assert text.replace(event, "") == src == meta["cer_text"]  # the event is not spoken: only it was added
        assert kept(text.replace(event, "")) == kept(src)
        window = meta["window"]
        assert window["new_text"] == event and window["source_text"] == "" and window["start"] == window["end"]
        before, after = text.split(event)
        assert 2 <= len(kept(before)) == window["start"] and len(kept(after)) >= 1  # between two characters
        if event == "[pause]":
            assert before.endswith("，")  # models_scene3.md: `，[pause]`
        spec = row["infill"]
        frames = codes_of(run, cid).shape[1]
        p, e = spec["prefix_frames"], spec["suffix_frames"]
        assert p >= mt.EVENT_MIN_SIDE_FRAMES and frames - e >= mt.EVENT_MIN_SIDE_FRAMES and p <= e <= frames
        assert mt.EVENT_HINT[event][0] <= spec["frames_hint"] <= mt.EVENT_HINT[event][1]
        assert -0.01 <= window["start_s"] * FPS - p < 1.01 and -0.01 <= e - window["end_s"] * FPS < 1.01
    assert seen == set(mt.EVENTS)


def test_event_window_is_the_gap_between_two_characters():
    times = [(0.0, 0.5), (0.5, 1.0), (1.2, 1.7), (1.7, 2.2)]
    start, end, prefix, suffix = mt.event_window(times, 2, int(2.2 * FPS))
    assert (start, end) == (1.0, 1.2)
    assert prefix == int(1.0 * FPS) and suffix == int(-(-1.2 * FPS // 1)) and prefix <= suffix  # floor of the start, ceil of the end
    # touching characters (no gap): an empty window at that time, never a negative one
    start, end, prefix, suffix = mt.event_window(times, 1, int(2.2 * FPS))
    assert start == end == 0.5 and prefix <= suffix <= prefix + 1


def test_fim_command_writes_real_and_generation_rows(tmp_path, long_run, capsys):
    run, aligns, _ = long_run
    align_file = tmp_path / "align.jsonl"
    align_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in aligns.values()), encoding="utf-8")
    assert sum(mt.FIM_COUNTS.values()) == 5000
    out, gen = tmp_path / "real", tmp_path / "gen"
    argv = ["fim", "--from", str(run), "--align", str(align_file), "--out", str(out), "--gen-out", str(gen),
            "--counts", "infill=3,delete=5,event=4", "--seed", "1"]
    assert mt.main(argv) == 0
    assert len(RunDir(out).read_requests()) == 3
    assert all(r["meta"]["ability"] == mt.INFILL_ABILITY and "window_op" in r["meta"] for r in RunDir(out).read_requests())
    gen_rows = [json.loads(line) for line in (gen / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["meta"]["fim_kind"] for r in gen_rows] == ["infill_delete"] * 5 + ["infill_event"] * 4
    assert len({r["id"] for r in gen_rows}) == 9 and not (gen / "codes").exists() and not (gen / "wavs").exists()
    assert json.loads((gen / "fim.json").read_text(encoding="utf-8"))["counts"] == {"delete": 5, "event": 4}
    # the same seed gives the same rows
    again = tmp_path / "gen2"
    assert mt.main(["fim", "--from", str(run), "--align", str(align_file), "--gen-out", str(again),
                    "--counts", "delete=5,event=4", "--seed", "1"]) == 0
    assert (again / "requests.jsonl").read_text(encoding="utf-8") == (gen / "requests.jsonl").read_text(encoding="utf-8")
    # refusals: unknown kind, no --gen-out, more rows than windows, an existing output
    assert mt.main(["fim", "--from", str(run), "--align", str(align_file), "--counts", "multi_ref=1", "--gen-out", str(tmp_path / "x")]) == 2
    assert mt.main(["fim", "--from", str(run), "--align", str(align_file), "--counts", "delete=1"]) == 2
    assert mt.main(["fim", "--from", str(run), "--align", str(align_file), "--gen-out", str(tmp_path / "y"), "--counts", "delete=999"]) == 2
    assert "windows qualify" in capsys.readouterr().err
    assert mt.main(argv) == 2  # the generation file exists

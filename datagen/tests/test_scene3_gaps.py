"""datagen/scene3_gaps.py: the Stage-2 gap requests, built from scene3_synth's tiny fixtures. No model, no GPU."""

import json
import os
import re
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest

from datagen import gap_banks as banks
from datagen import scene3_gaps as gaps  # puts eval/ on sys.path (through scene3_synth) before d3eval is imported
from d3eval import scene3_requests as s3  # noqa: E402
from d3eval.runfiles import RunDir, append_jsonl_many  # noqa: E402
from datagen.scene3_synth import CAPACITY
from datagen.tests.test_scene3_synth import shape_check, sources  # noqa: F401  (sources is a fixture)

COUNTS = {"lang_inline": 40, "lang_whole": 30, "dialect": 30, "emotion": 40, "nonverbal": 24, "scene_hist": 30}
EVAL_REQUESTS = Path("D:/drama3_data/stage2/scene3-merged/requests.jsonl")


def make(sources, counts=COUNTS, seed=0):
    return gaps.build([sources["run"]], sources["dialogues"], sources["bank"], counts, seed=seed, dialogue_sample=150)


@pytest.fixture(scope="module")
def built(sources):
    return make(sources)


def of_kind(rows, kind):
    return [r for r in rows if r["meta"]["kind"] == kind]


def test_counts_ids_determinism_shape_and_clean_cer_text(sources, built):
    first, pending, manifest = built
    rows = first + pending
    for kind, n in COUNTS.items():
        assert len(of_kind(rows, kind)) == n
    parts = of_kind(first, "scene_hist_part")
    assert len(parts) == sum(r["meta"]["history_takes"] for r in pending)
    assert len({r["id"] for r in rows}) == len(rows)
    assert manifest["first_round"] == len(first) and manifest["pending_scene_hist"] == len(pending)
    again = make(sources)
    assert json.dumps(again[:2], ensure_ascii=False) == json.dumps((first, pending), ensure_ascii=False)
    for r in rows:
        shape_check(r)
        meta = r["meta"]
        assert meta["dataset"] == gaps.DATASET and meta["ability"] == f"scene3_gap_{meta['kind']}"
        assert meta["qc"] in ("cer", "cer_relaxed", "signal")
        assert meta["cer_text"].strip() and not re.search(r"[\[\]<>|\n]", meta["cer_text"])
        assert r["sampling"] == s3.sampling_for(meta["expressiveness"])


def test_inline_language_rows_wrap_bank_words_in_a_known_tag(built):
    rows = of_kind(built[0], "lang_inline")
    langs = {r["meta"]["lang"] for r in rows}
    assert {"english", "japanese"} <= langs
    for r in rows:
        lang = r["meta"]["lang"]
        assert lang in s3.LANG_TAGS
        found = re.findall(rf"<{lang}>(.*?)</{lang}>", r["text"])
        assert found == r["meta"]["words"] and all(w in banks.INLINE_WORDS[lang] for w in found)
        assert r["text"].count("<") == r["text"].count(">")
        for word in found:
            assert s3.spoken_text(word) in r["meta"]["cer_text"]


def test_whole_language_rows_carry_the_name_pair_on_the_line_and_the_reference(built):
    rows = of_kind(built[0], "lang_whole")
    assert {r["meta"]["lang"] for r in rows} == {"english", "japanese", "korean"}
    for r in rows:
        pair = re.match(r"\[([^\[\]|]+)\|([^\[\]|]+)\]", r["text"])
        assert pair and pair.group(2) in banks.LANG_NAMES[r["meta"]["lang"]]
        assert r["references"][0]["text"].startswith(f"[{pair.group(1)}|{pair.group(2)}][calm]")
        spoken = r["text"][pair.end():]
        assert any(line in spoken for line in banks.lines(banks.WHOLE_LINES[r["meta"]["lang"]]))


def test_dialect_rows_are_bank_lines_without_a_dialect_name(built):
    rows = of_kind(built[0], "dialect")
    assert {r["meta"]["dialect"] for r in rows} == {"sichuan", "cantonese", "dongbei"}
    for r in rows:
        assert not re.search(r"四川|粤语|广东|东北|口音|dialect|accent", r["text"])
        body = re.sub(r"\[[^\[\]]*\]", "", r["text"])
        pool = banks.lines(banks.DIALECT_LINES[r["meta"]["dialect"]])
        rest = body
        for line in pool:
            rest = rest.replace(line, "")
        assert rest == "", rest
        assert r["meta"]["qc"] == ("signal" if r["meta"]["dialect"] == "cantonese" else "cer_relaxed")


def test_emotion_rows_cue_each_feeling_on_its_own_lines(built):
    rows = of_kind(built[0], "emotion")
    assert any(len(r["meta"]["states"]) == 2 for r in rows)
    for r in rows:
        body = r["text"][r["text"].index("]") + 1 :]
        segments = re.split(r"(?=\[(?:%s)\])" % "|".join(re.escape(c) for cs in banks.EMOTION_CUES.values() for c in cs), body)
        segments = [s for s in segments if s]
        assert len(segments) == len(r["meta"]["states"])
        for family, segment in zip(r["meta"]["states"], segments):
            cue = re.match(r"\[([^\]]*)\]", segment).group(1)
            assert cue in banks.EMOTION_CUES[family]
            plain = re.sub(r"\[[^\[\]]*\]|</?[a-z]+>", "", segment[len(cue) + 2 :])
            for line in banks.lines(banks.EMOTION_LINES[family]):
                plain = plain.replace(line, "")
            assert plain == "", (family, segment)
        assert r["meta"]["expressiveness"] in gaps.V_STRONG


def test_nonverbal_rows_hold_events(built):
    rows = of_kind(built[0], "nonverbal")
    assert {r["meta"]["breathy"] for r in rows} == {True, False}
    for r in rows:
        assert r["meta"]["events"]
        assert all(e in r["text"] for e in r["meta"]["events"])


def test_scene_hist_rows_have_every_speaker_referenced_and_fit_with_their_history(built):
    first, pending, _ = built
    parts = {r["id"]: r for r in of_kind(first, "scene_hist_part")}
    assert {r["meta"]["speakers_n"] for r in pending} >= {2, 3}
    assert {r["meta"]["history_takes"] for r in pending} >= {1, 2}
    for r in pending:
        k = r["meta"]["speakers_n"]
        assert [ref["text"][: len(f"<|speaker:{i}|>")] for i, ref in enumerate(r["references"])] == [f"<|speaker:{i}|>" for i in range(k)]
        history = r["meta"]["history"]
        assert [h["id"] for h in history] == [f"{r['id']}-h{j}" for j in range(r["meta"]["history_takes"])]
        speakers = set()
        for h in history:
            part = parts[h["id"]]
            assert part["text"] == h["text"] and part["references"] == r["references"] and part["previous_takes"] == []
            speakers |= set(re.findall(r"<\|speaker:(\d)\|>", part["text"]))
        current = set(re.findall(r"<\|speaker:(\d)\|>", r["text"]))
        assert len(current) >= 2 and speakers | current == {str(i) for i in range(k)}
        assert r["meta"]["history_text"] == "\n".join(h["text"] for h in history)
        assert r["previous_takes"] == []


def _fake_run(root: Path, rows: list[dict], ok) -> Path:
    run = RunDir(root)
    (root / "wavs").mkdir(parents=True)
    run.write_run({"backend": "teacher-batch", "checkpoint": "T"})
    run.append_requests(rows)
    results = []
    for r in rows:
        status = "ok" if ok(r["id"]) else "error"
        (root / "wavs" / f"{r['id']}.wav").write_bytes(b"RIFF")
        results.append({"id": r["id"], "status": status, "wav": f"wavs/{r['id']}.wav" if status == "ok" else None})
    append_jsonl_many(run.results_path, results)
    return root


def test_chain_puts_the_ok_history_takes_in_order_and_drops_a_row_with_a_failed_part(tmp_path, built):
    first, pending, _ = built
    parts = of_kind(first, "scene_hist_part")
    failed = parts[0]["id"]
    half = len(parts) // 2
    runs = [_fake_run(tmp_path / "s0", parts[:half], lambda uid: uid != failed), _fake_run(tmp_path / "s1", parts[half:], lambda uid: True)]
    rows, info = gaps.chain(pending, runs)
    assert info["dropped"] == 1 and len(rows) == len(pending) - 1
    for row in rows:
        history = row["meta"]["history"]
        assert [t["text"] for t in row["previous_takes"]] == [h["text"] for h in history]
        assert [Path(t["audio_path"]).stem for t in row["previous_takes"]] == [h["id"] for h in history]
        assert all(Path(t["audio_path"]).is_file() for t in row["previous_takes"])
        shape_check(row)


def test_subset_keeps_n_ok_samples_with_their_codes(tmp_path, sources):
    info = gaps.subset(sources["run"], 7, tmp_path / "sub", seed=1, copy_codes=True)
    assert info["kept"] == 7
    sub = RunDir(tmp_path / "sub")
    ids = [r["id"] for r in sub.read_requests()]
    assert len(ids) == 7 and sorted(sub.latest_results()) == sorted(ids)
    assert sorted(p.stem for p in (tmp_path / "sub" / "codes").iterdir()) == sorted(ids)
    assert sub.read_run()["checkpoint"] == RunDir(sources["run"]).read_run()["checkpoint"]
    assert gaps.subset(sources["run"], 7, tmp_path / "sub2", seed=1, copy_codes=True)["kept"] == 7
    assert [r["id"] for r in RunDir(tmp_path / "sub2").read_requests()] == ids
    with pytest.raises(gaps.UsageError, match="fewer than"):
        gaps.subset(sources["run"], 10_000, tmp_path / "sub3", copy_codes=True)


@pytest.mark.skipif(not EVAL_REQUESTS.is_file(), reason="the merged scene3 eval requests are on this machine only")
def test_no_eval_line_is_in_the_banks():
    def plain(text):
        return re.sub(r"[\W_]", "", text)

    eval_lines = set()
    for line in EVAL_REQUESTS.read_text(encoding="utf-8").splitlines():
        meta = json.loads(line)["meta"]
        for piece in re.split(r"[。！？!?.]", meta["cer_text"]):
            if len(plain(piece)) >= 6:
                eval_lines.add(plain(piece))
    bank_text = [plain(x) for group in (banks.EMOTION_LINES, banks.DIALECT_LINES, banks.WHOLE_LINES) for v in group.values() for x in banks.lines(v)]
    hits = [e for e in eval_lines for b in bank_text if e in b]
    assert not hits, hits[:5]


def test_command_line_build_then_chain(tmp_path, sources, capsys):
    counts = ",".join(f"{k}={v // 5}" for k, v in COUNTS.items())
    out = tmp_path / "gaps"
    assert gaps.main(["build", "--from", str(sources["run"]), "--out", str(out), "--counts", counts, "--dialogues", str(sources["dialogues"]),
                      "--director-bank", str(sources["bank"]), "--dialogue-sample", "150"]) == 0
    first = [json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    pending = json.loads((out / gaps.PENDING).read_text(encoding="utf-8"))
    assert len(pending) == COUNTS["scene_hist"] // 5
    run = _fake_run(tmp_path / "run", first, lambda uid: True)
    assert gaps.main(["chain", "--out", str(out), "--hist-run", str(run), "--into", str(tmp_path / "round2")]) == 0
    chained = (tmp_path / "round2" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(chained) == len(pending)
    assert gaps.main(["build", "--from", str(sources["run"]), "--out", str(out)]) == 2  # never overwrites
    assert "exists" in capsys.readouterr().err


def test_every_row_fits_the_capacity_estimate(built):
    from datagen.scene3_synth import FIT_MARGIN_ROWS

    first, pending, _ = built
    for r in first + pending:
        assert r["meta"]["est_seconds"] * gaps.FPS * 1.15 + FIT_MARGIN_ROWS < CAPACITY

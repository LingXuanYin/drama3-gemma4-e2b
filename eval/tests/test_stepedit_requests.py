"""Step-Audio-Edit request builders on tiny fake data: iteration 0, the next-iteration chain, the paralinguistic infill.

Fake benchmark trees are built under tmp_path; nothing reads D:. No model, no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval.runfiles import RunDir
from d3eval.stepedit import SAMPLING, point_text, split_event
from d3eval.stepedit_requests import (
    build_align_in,
    build_iter0,
    build_iterk,
    build_ptinfill,
    main,
    read_align_jsonl,
    write_align_in,
    write_requests,
)

EMO_LABELS = ["natural", "happy", "sad", "angry", "fear", "surprised"]
STY_LABELS = ["child", "exaggerated", "recite", "generous", "act_coy", "older", "whisper"]


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def make_bench(root: Path) -> Path:
    """Two zh rows and one en row per task, one reference wav, and the official prompt json (shortened)."""
    ref = "prompt_audios/S1.wav"
    (root / "prompt_audios").mkdir(parents=True)
    (root / ref).write_bytes(b"RIFF-fake-reference")
    base = {"speaker": "S1", "prompt_audio": ref, "prompt_text": "参考文字"}
    _jsonl(root / "data/emotion.jsonl", [
        {**base, "id": "happy-S1-0", "task": "emotion", "task_sub": "happy", "gen_text": "我们赢了！", "lang": "zh"},
        {**base, "id": "sad-S1-1", "task": "emotion", "task_sub": "sad", "gen_text": "没有赢。", "lang": "zh"},
        {**base, "id": "happy-S1-en", "task": "emotion", "task_sub": "happy", "gen_text": "We won!", "lang": "en"},
    ])
    _jsonl(root / "data/style.jsonl", [
        {**base, "id": "child-S1-idx", "task": "style", "task_sub": "child", "gen_text": "妈妈，好苦啊。", "lang": "zh"},
        {**base, "id": "child-S1-idx", "task": "style", "task_sub": "child", "gen_text": "我不吃。", "lang": "zh"},
    ])
    _jsonl(root / "data/paralingustic.jsonl", [
        {**base, "id": "[Breathing]-S1-000", "task": "paralingustic", "task_sub": "[Breathing]",
         "gen_text": "刚跑完步，累得不行，[Breathing]，需要休息一下。", "lang": "zh"},
        {**base, "id": "[Sigh]-S1-001", "task": "paralingustic", "task_sub": "[Sigh]",
         "gen_text": "ab [Sigh]cd", "lang": "zh"},
    ])
    (root / "script").mkdir()
    (root / "script/gemini_prompt.json").write_text(json.dumps({
        "emotion": {"labels": EMO_LABELS, "prompt": "EMOTION PROMPT"},
        "style": {"labels": STY_LABELS, "prompt": "STYLE PROMPT"},
        "paralinguistic": {"tag_map": {"[Breathing]": "[呼吸声]", "[Sigh]": "[叹气声]"},
                           "prompt_template": "T:{translated_generated_text}|{checklist_for_prompt}"},
    }, ensure_ascii=False), encoding="utf-8")
    return root


def make_run(run_dir: Path, rows: list[dict], status: dict[str, str] | None = None,
             system: str = "fake-model", frames: int = 100, duration: float = 2.0) -> RunDir:
    """A run dir: requests, results (status per id, default ok) and a distinct wav per id."""
    run = RunDir(run_dir)
    write_requests(run_dir, rows, force=True)
    run.write_run({"backend": "teacher-batch", "model_tag": system})
    for row in rows:
        st = (status or {}).get(row["id"], "ok")
        run.append_result({"id": row["id"], "status": st, "wav": run.wav_relpath(row["id"]),
                           "completion_tokens": frames, "duration_s": duration})
        if st == "ok":
            run.wavs_dir.mkdir(parents=True, exist_ok=True)
            run.wav_path(row["id"]).write_bytes(f"WAV-{row['id']}".encode())
            (run.path / "codes").mkdir(exist_ok=True)
            (run.path / "codes" / f"{row['id']}.npy").write_bytes(b"npy-fake")
    return run


def test_iter0_builds_cloning_and_source_rows(tmp_path):
    bench = make_bench(tmp_path / "bench")
    rows = build_iter0(bench, expected=None)
    assert len(rows) == 2 + 2 + 2  # zh rows only: en rows are dropped
    assert len({r["id"] for r in rows}) == len(rows)  # minted ids, though style benchmark ids repeat
    emo = [r for r in rows if r["meta"]["task"] == "emotion"]
    assert [r["text"] for r in emo] == ["我们赢了！", "没有赢。"]
    assert all(r["meta"]["ability"] == "voice_cloning" and r["previous_takes"] == [] for r in emo)
    assert emo[0]["references"][0]["text"] == "参考文字"
    assert emo[0]["references"][0]["audio_path"].endswith("prompt_audios/S1.wav")
    assert emo[0]["sampling"] == SAMPLING
    # paralinguistic source take: the text without the event tag, with the split recorded
    para = [r for r in rows if r["meta"]["task"] == "paralinguistic"]
    assert para[0]["text"] == "刚跑完步，累得不行，需要休息一下。"
    assert para[0]["meta"]["ability"] == "point_tag"
    assert para[0]["meta"]["role"] == "source"
    assert para[0]["meta"]["split_before"] == len("刚跑完步累得不行")
    assert para[1]["text"] == "abcd" and para[1]["meta"]["split_before"] == 2


def test_iter0_refuses_missing_reference_and_wrong_counts(tmp_path):
    bench = make_bench(tmp_path / "bench")
    with pytest.raises(ValueError, match="zh rows"):
        build_iter0(bench, expected={"emotion": 1, "style": 2, "paralinguistic": 2})
    (bench / "prompt_audios/S1.wav").unlink()
    with pytest.raises(FileNotFoundError):
        build_iter0(bench, expected=None)


def test_split_and_point_text_cases():
    # a doubled comma left by removing the tag is collapsed; spoken characters are unchanged
    assert split_event("累得不行，[Breathing]，需要", "[Breathing]") == ("累得不行，需要", 4)
    assert split_event("stairs [Breathing], give", "[Breathing]") == ("stairs, give", 6)
    assert split_event("[Sigh]tail", "[Sigh]") == ("tail", 0)
    # punctuation touching the tag: keep one mark, the sentence-final one when there is one
    assert split_event("你确定你明天能来吗？[Confirmation-en]，我好提前安排。", "[Confirmation-en]") == (
        "你确定你明天能来吗？我好提前安排。", 9)
    assert split_event("今天的咖啡怎么又凉了，[Dissatisfaction-hnn]。", "[Dissatisfaction-hnn]") == (
        "今天的咖啡怎么又凉了。", 10)
    assert point_text("累得不行，[Breathing]，需要", "[Breathing]") == "累得不行，[breath]，需要"
    with pytest.raises(ValueError):
        split_event("no tag here", "[Breathing]")
    with pytest.raises(KeyError):
        point_text("x [Cough] y", "[Cough]")  # not in EVENT_TAG


def test_iterk_chains_previous_take_and_keeps_original_reference(tmp_path):
    bench = make_bench(tmp_path / "bench")
    iter0 = make_run(tmp_path / "run0", build_iter0(bench, expected=None), status={"emo-0001-i0": "error"})
    rows, skipped = build_iterk(iter0, 1)
    assert skipped == 1  # the failed take is not revised
    assert [r["id"] for r in rows if r["meta"]["task"] == "emotion"] == ["emo-0000-i1"]
    row = next(r for r in rows if r["meta"]["task"] == "emotion")
    assert row["text"] == "[happier versus previous] 我们赢了！"
    assert row["meta"]["cer_text"] == "我们赢了！"
    assert row["references"] == iter0.read_requests()[0]["references"]  # original reference kept
    (take,) = row["previous_takes"]
    assert take["audio_path"] == iter0.wav_path("emo-0000-i0").resolve().as_posix()
    assert take["text"] == "我们赢了！"  # previous request's text, as direct_s2 does
    assert row["meta"]["iteration"] == 1 and row["meta"]["prev_id"] == "emo-0000-i0"
    assert row["meta"]["ability"] == "directing"  # the blind page groups rounds 1..3 apart from plain cloning
    # style rows are chained too; the paralinguistic source is not revised
    assert all(r["meta"]["task"] in ("emotion", "style") for r in rows)


def test_iterk_second_round_carries_the_note_in_the_previous_text(tmp_path):
    bench = make_bench(tmp_path / "bench")
    iter0 = make_run(tmp_path / "run0", build_iter0(bench, expected=None))
    rows1, _ = build_iterk(iter0, 1)
    iter1 = make_run(tmp_path / "run1", rows1)
    rows2, skipped = build_iterk(iter1, 2)
    assert skipped == 0
    row = next(r for r in rows2 if r["meta"]["item"] == "emo-0000")
    assert row["id"] == "emo-0000-i2"
    assert row["text"] == "[happier versus previous] 我们赢了！"
    assert row["previous_takes"][0]["text"] == "[happier versus previous] 我们赢了！"
    assert row["meta"]["iteration"] == 2
    with pytest.raises(ValueError, match="expected 1"):
        build_iterk(iter0, 2)  # iteration 0 is not the previous iteration of round 2


def test_ptinfill_window_and_uniform_fallback(tmp_path):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    # frames 100 over 1.0 s: fps 100. "ab [Sigh]cd": window char is 'b' (index 1), tag after it
    run = make_run(tmp_path / "src", src_rows, frames=100, duration=1.0)
    # the "abcd" source: uniform 250 ms per character -> char 1 spans 250..500 ms -> frames 25..50
    rows, skipped = build_ptinfill(run, None, insert_context_chars=1)
    assert skipped == []
    assert len(rows) == 2
    row = next(r for r in rows if r["meta"]["source_id"] == "pt-0001-i0")
    assert row["text"] == "ab [sighs]cd"
    assert row["references"] == [] and row["previous_takes"] == []
    assert row["infill"]["frames_hint"] is None
    assert row["infill"]["prefix_frames"] == 25 and row["infill"]["suffix_frames"] == 50
    assert row["infill"]["source"]["codes_path"].endswith("codes/pt-0001-i0.npy")
    assert row["meta"]["timing"] == "UNIFORM_FALLBACK"
    assert row["meta"]["window_char"] == "b"
    assert row["meta"]["cer_text"] == "abcd"
    assert row["meta"]["iteration"] == 1 and row["meta"]["role"] == "infill"


def _stamps_for(rows: list[dict]) -> dict[str, list[list[int]]]:
    """A 100 ms per spoken character timing for every source row (the length each one needs)."""
    out = {}
    for r in rows:
        n = sum(ch.isalnum() for ch in r["text"])
        out[r["id"]] = [[i * 100, i * 100 + 100] for i in range(n)]
    return out


def test_ptinfill_aligned_timing(tmp_path):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    run = make_run(tmp_path / "src", src_rows, frames=100, duration=1.0)
    stamps = _stamps_for([r for r in src_rows if r["meta"]["task"] == "paralinguistic"])
    rows, _ = build_ptinfill(run, stamps, insert_context_chars=1)
    row = next(r for r in rows if r["meta"]["source_id"] == "pt-0001-i0")
    assert row["meta"]["timing"] == "aligned"
    # "ab [Sigh]cd": the tag is after 'b', so the window is 'b' = [100, 200] ms -> frames [10, 20) at 100 fps
    assert row["meta"]["window_char_index"] == 1
    assert (row["infill"]["prefix_frames"], row["infill"]["suffix_frames"]) == (10, 20)
    # a timing list of the wrong length is refused, not truncated
    bad = dict(stamps, **{"pt-0001-i0": [[0, 100]]})
    with pytest.raises(ValueError, match="timings for 4"):
        build_ptinfill(run, bad)


def test_ptinfill_refuses_missing_timing_and_skips_failed_sources(tmp_path):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    run = make_run(tmp_path / "src", src_rows, status={"pt-0000-i0": "error"})
    rows, skipped = build_ptinfill(run, {"pt-0001-i0": [[0, 100], [100, 200], [200, 300], [300, 400]]})
    assert skipped == ["pt-0000-i0"]
    assert [r["meta"]["source_id"] for r in rows] == ["pt-0001-i0"]
    with pytest.raises(KeyError, match="no timing"):
        build_ptinfill(run, {})


def test_write_requests_refuses_overwrite(tmp_path):
    out = tmp_path / "set"
    write_requests(out, [{"id": "a"}], force=False)
    with pytest.raises(FileExistsError):
        write_requests(out, [{"id": "b"}], force=False)
    write_requests(out, [{"id": "b"}], force=True)
    assert json.loads((out / "requests.jsonl").read_text(encoding="utf-8")) == {"id": "b"}


def test_ptinfill_default_window_is_empty_at_the_tag(tmp_path):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    run = make_run(tmp_path / "src", src_rows, frames=100, duration=1.0)
    stamps = _stamps_for([r for r in src_rows if r["meta"]["task"] == "paralinguistic"])
    rows, _ = build_ptinfill(run, stamps)
    row = next(r for r in rows if r["meta"]["source_id"] == "pt-0001-i0")
    # "ab [Sigh]cd": the tag sits after 'b', which ends at 200 ms -> an empty window at frame 20
    assert (row["infill"]["prefix_frames"], row["infill"]["suffix_frames"]) == (20, 20)
    assert row["meta"]["window_char_index"] is None and row["meta"]["insert_context_chars"] == 0


def test_micro_takes_per_event_and_per_target_rows(tmp_path):
    from d3eval.stepedit_requests import micro_rows

    rows = build_iter0(make_bench(tmp_path / "bench"), expected=None)
    picked = micro_rows(rows, per_event=1, per_target=1)
    keys = [(r["meta"]["task"], r["meta"].get("event") or r["meta"]["target"]) for r in picked]
    assert len(keys) == len(set(keys)) and set(keys) == {
        (r["meta"]["task"], r["meta"].get("event") or r["meta"]["target"]) for r in rows}


def test_align_in_filters_paralinguistic_ok_takes_and_refuses_overwrite(tmp_path):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    run = make_run(tmp_path / "src", src_rows, status={"pt-0000-i0": "error"})
    out_file = tmp_path / "align" / "align_in.jsonl"

    assert main(["align-in", "--source-run", str(run.path), "--out", str(out_file)]) == 0
    written = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(written) == 1
    assert written[0] == {
        "id": "pt-0001-i0",
        "wav": run.wav_path("pt-0001-i0").resolve().as_posix(),
        "wav_path": run.wav_path("pt-0001-i0").resolve().as_posix(),
        "text": "abcd",
        "language": "Chinese",
    }
    with pytest.raises(FileExistsError):
        main(["align-in", "--source-run", str(run.path), "--out", str(out_file)])
    assert main(["align-in", "--source-run", str(run.path), "--out", str(out_file), "--force"]) == 0


def test_ptinfill_align_converts_qwen_units_and_skips_bad_alignments(tmp_path, capsys):
    bench = make_bench(tmp_path / "bench")
    src_rows = build_iter0(bench, expected=None)
    # frames=100 over duration=1.0 s -> 100 fps.
    # pt-0000-i0: "刚跑完步，累得不行，需要休息一下。" (split_before=8); give it an error record, then a mismatch retry.
    # pt-0001-i0: "abcd" (split_before=2, after 'b'); units group "ab" in [0.0, 0.30] s -> 'b' ends at 0.30 s -> frame 30.
    run = make_run(tmp_path / "src", src_rows, frames=100, duration=1.0)
    align_path = tmp_path / "aligned.jsonl"
    _jsonl(align_path, [
        {"id": "pt-0000-i0", "text": "刚跑完步，累得不行，需要休息一下。", "error": "aligner timeout"},
        {"id": "pt-0001-i0", "text": "abcd", "duration_s": 1.0,
         "units": [{"text": "ab", "start_s": 0.0, "end_s": 0.30},
                   {"text": "cd", "start_s": 0.30, "end_s": 0.80}]},
    ])

    out_dir = tmp_path / "pt-out"
    assert main(["ptinfill", "--source-run", str(run.path), "--align", str(align_path), "--out", str(out_dir)]) == 0
    stdout = capsys.readouterr().out
    assert "skipped 1" in stdout and "pt-0000-i0" in stdout
    assert "UNIFORM FALLBACK" not in stdout

    built = [json.loads(line) for line in (out_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert [r["id"] for r in built] == ["pt-0001-i1"]
    assert built[0]["meta"]["timing"] == "aligned"
    assert (built[0]["infill"]["prefix_frames"], built[0]["infill"]["suffix_frames"]) == (30, 30)

    # Mismatched transcript units and missing alignment ids are also skipped without crashing the build.
    records = {
        "pt-0000-i0": {"id": "pt-0000-i0", "text": "别的字", "duration_s": 1.0,
                       "units": [{"text": "别的字", "start_s": 0.0, "end_s": 0.5}]},
    }
    rows, skipped = build_ptinfill(run, None, align=records)
    assert rows == [] and skipped == ["pt-0000-i0", "pt-0001-i0"]

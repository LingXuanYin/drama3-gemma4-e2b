"""Step-Audio-Edit blind export and scoring on tiny fake data: no leakage, the key round-trips, fixed-answer metrics.

Run dirs and the benchmark tree are built under tmp_path. Nothing reads D:, no judge is called.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval.stepedit import judge_spec
from d3eval.stepedit_export import export, main, read_answers, score
from d3eval.stepedit_requests import build_iter0, build_iterk
from tests.test_stepedit_requests import make_bench, make_run


def _export_fixture(tmp_path: Path):
    bench = make_bench(tmp_path / "bench")
    run0 = make_run(tmp_path / "runs/secret-system-a", build_iter0(bench, expected=None), system="secret-model-a")
    rows1, _ = build_iterk(run0, 1)
    run1 = make_run(tmp_path / "runs/secret-system-a-iter1", rows1, system="secret-model-a")
    out = tmp_path / "export" / "neon-batch"
    key = tmp_path / "private" / "neon-batch.key.jsonl"
    export([("system-alpha", run0.path), ("system-alpha", run1.path)], out, key, seed=7, bench_dir=bench)
    return bench, run0, run1, out, key


def _manifest(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]


def _key(key: Path) -> list[dict]:
    return [json.loads(line) for line in key.read_text(encoding="utf-8").splitlines() if line]


def test_export_has_no_system_iteration_or_target_in_the_judge_files(tmp_path):
    _, _, _, out, key = _export_fixture(tmp_path)
    rows = _manifest(out)
    # run0: emotion 2, style 2, paralinguistic source 2; run1: the revised emotion 2 and style 2
    assert len(rows) == 10
    text_of_export = "\n".join(
        p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file() and p.suffix == ".jsonl")
    for banned in ("system-alpha", "secret-model", "secret-system", "iteration", "happier", "run0", "run1"):
        assert banned not in text_of_export, banned
    names = [p.relative_to(out).as_posix() for p in out.rglob("*")]
    assert not any("system" in n or "run" in n or "-i0" in n or "-i1" in n for n in names)
    # the key is private: outside the export dir, and the export dir holds no key
    assert not any("key" in n for n in names)
    assert key.exists() and out.resolve() not in key.resolve().parents


def test_export_refuses_a_key_inside_the_export_dir(tmp_path):
    bench = make_bench(tmp_path / "bench")
    run0 = make_run(tmp_path / "run0", build_iter0(bench, expected=None))
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="outside the export dir"):
        export([("s", run0.path)], out, out / "key.jsonl", seed=1, bench_dir=bench)


def test_key_round_trips_to_system_iteration_item_and_target(tmp_path):
    _, _, _, out, key = _export_fixture(tmp_path)
    keys = {r["opaque_id"]: r for r in _key(key)}
    manifest = _manifest(out)
    assert len(manifest) == len(keys)
    for row in manifest:
        k = keys[row["opaque_id"]]
        assert row["wav"] == f"wavs/{row['opaque_id']}.wav"
        assert (out / row["wav"]).is_file()
        # the copied wav is the take of the run and row the key names (each fake wav holds its row id)
        assert (out / row["wav"]).read_bytes() == f"WAV-{k['row_id']}".encode()
        assert k["system"] == "system-alpha"
        assert k["iteration"] in (0, 1)
        assert k["run_dir"].endswith(("secret-system-a", "secret-system-a-iter1"))
    emo_targets = {(k["iteration"], k["target"]) for k in keys.values() if k["task"] == "emotion"}
    assert emo_targets == {(0, "happy"), (0, "sad"), (1, "happy"), (1, "sad")}
    # the paralinguistic source take is exported as iteration 0 with its own opaque id
    para = [keys[r["opaque_id"]] for r in manifest if r["task"] == "paralinguistic"]
    assert sorted((p["iteration"], p["target"]) for p in para) == [(0, "[Breathing]"), (0, "[Sigh]")]


def test_manifest_prompts_labels_and_text_roles(tmp_path):
    bench, _, _, out, _ = _export_fixture(tmp_path)
    prompts = json.loads((bench / "script/gemini_prompt.json").read_text(encoding="utf-8"))
    rows = _manifest(out)
    for row in rows:
        if row["task"] == "emotion":
            assert row["prompt"] == prompts["emotion"]["prompt"]
            assert row["filter_labels"] == prompts["emotion"]["labels"]
            assert row["text_in_judge_prompt"] is False
            assert row["text"] is None  # emotion and style texts each belong to one target: not exported
        if row["task"] == "style":
            assert row["prompt"] == prompts["style"]["prompt"]
            assert row["filter_labels"] == prompts["style"]["labels"]
            assert row["text_in_judge_prompt"] is False
            assert "filter_labels" in row and "answer_policy" in row  # the prompt decides, the filter counts
        if row["task"] == "paralinguistic":
            assert row["filter_labels"] is None
            assert row["text_in_judge_prompt"] is True
            assert "**考点 1:**" in row["prompt"]
            assert ("[呼吸声]" in row["prompt"]) or ("[叹气声]" in row["prompt"])
            assert ("[Breathing]" in row["text"]) or ("[Sigh]" in row["text"])  # benchmark label, as the checklist needs


def test_paralinguistic_judge_prompt_is_the_port_of_the_official_checklist(tmp_path):
    bench = make_bench(tmp_path / "bench")
    prompts = json.loads((bench / "script/gemini_prompt.json").read_text(encoding="utf-8"))
    gen_text = "刚跑完步，累得不行，[Breathing]，需要休息一下。"
    prompt = judge_spec("paralinguistic", gen_text, prompts)["prompt"]
    assert prompt.startswith("T:刚跑完步，累得不行，[呼吸声]，需要休息一下。|")
    assert "在 “...累得不行，” 这句话之后，请立刻、主动地搜索 **[呼吸声]**。" in prompt


def _key_row(opaque, speaker, target, iteration, task="emotion", system="s1"):
    return {"opaque_id": opaque, "system": system, "speaker": speaker, "target": target,
            "iteration": iteration, "task": task}


def test_emotion_accuracy_fixed_answers():
    key_rows = [
        _key_row("a", "S1", "happy", 0), _key_row("b", "S1", "happy", 0), _key_row("c", "S1", "sad", 0),
        _key_row("d", "S2", "happy", 0), _key_row("e", "S2", "sad", 0),
    ]
    answers = {"a": {"label": "happy"}, "b": {"label": "sad"}, "c": {"label": "sad"},
               "d": {"label": "natural"}, "e": {"label": "None"}}
    m = score(key_rows, answers)["systems"]["s1"]["emotion"][0]
    # S1: happy 1/2 and sad 1/1 -> speaker mean 0.75. S2: happy 0/1 ("natural" is valid, a miss), and "None"
    # is dropped, so S2 has one pair -> 0. Mean over speakers 0.375.
    assert m["accuracy"] == pytest.approx(0.375)
    assert m["micro"] == pytest.approx(2 / 4)
    assert (m["valid"], m["dropped"], m["missing"], m["total"]) == (4, 1, 0, 5)


def test_style_literal_rule_alias_and_official_variants_are_separate():
    key_rows = [
        _key_row("1", "S1", "child", 0, "style"), _key_row("2", "S1", "child", 0, "style"),
        _key_row("3", "S1", "child", 0, "style"), _key_row("4", "S1", "act_coy", 0, "style"),
        _key_row("5", "S2", "older", 0, "style"),
    ]
    answers = {
        "1": {"label": "child"},
        "2": {"label": "None"},      # not one of the seven: not counted by the task's rule; a miss officially
        "3": {"label": "serious"},   # not one of the seven: not counted by any variant
        "4": {"label": "act_cute"},  # not exactly act_coy: not counted by the task's rule; counted by the alias variant
        "5": {"label": "serious"},
    }
    s = score(key_rows, answers)["systems"]["s1"]
    # literal: S1 child 1/1; S1 act_coy has no valid take and is left out; S2 has none -> 1.0
    assert s["style_literal"][0]["accuracy"] == pytest.approx(1.0)
    assert (s["style_literal"][0]["valid"], s["style_literal"][0]["dropped"], s["style_literal"][0]["pairs"]) == (1, 4, 1)
    # alias: S1 child 1/1 and act_coy 1/1 -> 1.0 over two pairs
    assert s["style"][0]["accuracy"] == pytest.approx(1.0)  # primary: with the aliases
    assert (s["style"][0]["valid"], s["style"][0]["pairs"]) == (2, 2)
    # official: "None" is kept and is a miss: S1 child 1/2; act_coy has no valid take -> 0.5
    assert s["style_official"][0]["accuracy"] == pytest.approx(0.5)
    assert (s["style_official"][0]["valid"], s["style_official"][0]["pairs"]) == (2, 1)


def test_systems_are_scored_separately_not_pooled():
    key_rows = [_key_row("a", "S1", "happy", 0, system="alpha"), _key_row("b", "S1", "happy", 0, system="beta")]
    answers = {"a": {"label": "happy"}, "b": {"label": "sad"}}
    result = score(key_rows, answers)["systems"]
    assert result["alpha"]["emotion"][0]["accuracy"] == pytest.approx(1.0)
    assert result["beta"]["emotion"][0]["accuracy"] == pytest.approx(0.0)


def test_paralinguistic_speaker_mean_and_drops():
    key_rows = [
        _key_row(f"p{i}", "S1", "[Sigh]", 0, "paralinguistic") for i in range(4)
    ] + [
        _key_row("q", "S2", "[Sigh]", 0, "paralinguistic"),
        _key_row("r", "S2", "[Sigh]", 1, "paralinguistic"),
    ]
    answers = {"p0": {"score": 1}, "p1": {"score": 1}, "p2": {"score": 1}, "p3": {"score": 1},
               "q": {"score": 3}, "r": {"score": 9}}  # 9 is out of range: dropped
    para = score(key_rows, answers)["systems"]["s1"]["paralinguistic"]
    # iteration 0: S1 mean 1.0, S2 mean 3.0 -> speaker mean 2.0 (the take-level mean would be 1.4)
    assert para[0]["mean"] == pytest.approx(2.0)
    assert para[0]["micro"] == pytest.approx(1.4)
    assert (para[0]["valid"], para[0]["missing"]) == (5, 0)
    # iteration 1: its one take is out of range and so dropped
    assert para[1]["mean"] is None and para[1]["dropped"] == 1


def test_unknown_opaque_ids_and_unlabelled_answers():
    key_rows = [_key_row("a", "S1", "happy", 0)]
    with pytest.raises(ValueError, match="not in the key"):
        score(key_rows, {"zzz": {"label": "happy"}})
    m = score(key_rows, {"a": {"score": 2}})["systems"]["s1"]["emotion"][0]  # an answer without a label
    assert m["dropped"] == 1 and m["valid"] == 0


def test_answers_file_round_trip_and_duplicate_refusal(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"opaque_id": "a", "label": "happy"}\n{"opaque_id": "b", "score": 2}\n', encoding="utf-8")
    assert read_answers(path) == {"a": {"opaque_id": "a", "label": "happy"}, "b": {"opaque_id": "b", "score": 2}}
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"opaque_id": "a", "label": "happy"}\n{"opaque_id": "a", "label": "sad"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="two answers"):
        read_answers(dup)


def test_cli_export_then_score_through_main(tmp_path, capsys):
    bench = make_bench(tmp_path / "bench")
    run0 = make_run(tmp_path / "run0", build_iter0(bench, expected=None), system="model-x")
    out = tmp_path / "export"
    key = tmp_path / "private" / "key.jsonl"
    assert main(["export", "--run", str(run0.path), "--out", str(out), "--key", str(key),
                 "--seed", "3", "--bench", str(bench)]) == 0
    keys = _key(key)
    assert {k["system"] for k in keys} == {"model-x"}  # default system: run.json model_tag
    # answer every take: the emotion and style rows name their target, the paralinguistic rows get 2
    answers = tmp_path / "answers.jsonl"
    lines = []
    for k in keys:
        if k["task"] == "paralinguistic":
            lines.append({"opaque_id": k["opaque_id"], "score": 2})
        else:
            lines.append({"opaque_id": k["opaque_id"], "label": k["target"]})
    answers.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    scores = tmp_path / "scores.json"
    assert main(["score", "--key", str(key), "--answers", str(answers), "--out", str(scores)]) == 0
    result = json.loads(scores.read_text(encoding="utf-8"))
    assert result["systems"]["model-x"]["emotion"]["0"]["accuracy"] == pytest.approx(1.0)
    assert result["systems"]["model-x"]["paralinguistic"]["0"]["mean"] == pytest.approx(2.0)
    printed = capsys.readouterr().out
    assert "== system model-x" in printed and "paralinguistic" in printed

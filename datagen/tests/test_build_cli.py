"""End-to-end tests for datagen/build_requests.py on a small synthetic pool and fixture voices.

The CLI runs in a subprocess (so the byte-identical check can use two hash seeds). Nothing reads
the D: drive: every input is written under tmp_path.
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLI = HERE.parent / "build_requests.py"

from build_fixtures import _cn, dialogue_for, make_genshin_pool, synthetic_pool, wav  # noqa: E402

import corpus  # noqa: E402
from d3eval.runfiles import RunDir  # noqa: E402  (eval/ is on sys.path via build_fixtures)
from d3eval.tts import wav_info  # noqa: E402

ALL_TEXTS_OF_EVAL = ["这是测试集里的一句话。", "这是困难集里的一句话。", "这是非并行集里的一句话。"]


def cli(*args, hash_seed="0", timeout=300):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONHASHSEED=hash_seed)
    return subprocess.run([sys.executable, str(CLI), *map(str, args)], env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=timeout)


def make_seed_tts(root: Path, prompts: int = 6) -> Path:
    zh = root / "zh"
    (zh / "prompt-wavs").mkdir(parents=True)
    rows = []
    for i in range(prompts):
        rel = f"prompt-wavs/100{i:04d}-000001.wav"
        (zh / rel).write_bytes(wav(2.0))
        rows.append(f"u{i}|中文提示{i}。|{rel}|这是测试集里的一句话{i}。")
    (zh / "meta.lst").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (zh / "hardcase.lst").write_text("h0|提示。|prompt-wavs/100000-000001.wav|这是困难集里的一句话。\n", encoding="utf-8")
    (zh / "non_para_reconstruct_meta.lst").write_text(
        "n0|提示。|prompt-wavs/100000-000001.wav|这是非并行集里的一句话。|wavs/n0.wav\n", encoding="utf-8")
    return root


@pytest.fixture
def setup(tmp_path):
    """A sentence pool file, a Genshin reference pool folder, and a seed-TTS root."""
    pool_path = tmp_path / "pool.jsonl"
    corpus.write_pool(pool_path, corpus.Pool(records=synthetic_pool()))
    ref_pool = make_genshin_pool(tmp_path)
    seed = make_seed_tts(tmp_path / "seed-tts-eval")
    return {"pool": pool_path, "ref_pool": ref_pool, "seed": seed, "root": tmp_path}


def plan_args(setup, out, *extra, config="stats", total=40):
    return ["plan", "--config", config, "--total", total, "--seed", 1, "--out", out,
            "--pool", setup["pool"], "--ref-pool", setup["ref_pool"],
            "--seed-tts-root", setup["seed"], *extra]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_plan_writes_the_files_with_the_expected_counts(setup):
    out = setup["root"] / "stats"
    proc = cli(*plan_args(setup, out))
    assert proc.returncode == 0, proc.stderr
    assert len(jsonl(out / "plan.jsonl")) == 40
    requests = jsonl(out / "requests.jsonl")
    assert sum(1 for r in requests if r["meta"]["ability"] == "voice_cloning") == 16
    assert sum(1 for r in requests if r["meta"].get("stage") == 1) == 8
    tasks = jsonl(out / "rewrite_tasks.jsonl")
    assert sorted(t["type"] for t in tasks).count("point_tag") == 8
    assert sum(1 for t in tasks if t["type"] == "multi_speaker") == 8
    assert sum(1 for t in tasks if t["type"] == "continuation_edit") == 8
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "stats" and manifest["total"] == 40
    # 2 long voice-cloning items and 2 multi-speaker items at total 40; the file lists exactly the marked ids
    paired = (out / "paired-ids.txt").read_text(encoding="utf-8").splitlines()
    marked = sorted(i["id"] for i in jsonl(out / "plan.jsonl") if i["paired"])
    assert paired == marked and len(paired) == 4
    assert sum(1 for i in paired if "-ms-" in i) == 2


def test_plan_refuses_without_the_reference_pool(setup):
    out = setup["root"] / "stats"
    setup["ref_pool"].unlink()
    proc = cli(*plan_args(setup, out))
    assert proc.returncode == 2
    assert "pool.jsonl" in proc.stderr
    assert not (out / "plan.jsonl").exists()


@pytest.mark.parametrize("flags", [["--no-ref-qc"], ["--legacy-manifest", "x.json"], ["--reference-qc", "x.json"]])
def test_the_legacy_and_qc_flags_are_gone(setup, flags):
    out = setup["root"] / "stats"
    proc = cli(*plan_args(setup, out), *flags)
    assert proc.returncode == 2
    assert "unrecognized arguments" in proc.stderr
    assert not (out / "plan.jsonl").exists()


def test_manifest_pins_the_ref_pool_and_lists_no_other_reference_input(setup):
    out = setup["root"] / "stats"
    assert cli(*plan_args(setup, out)).returncode == 0
    inputs = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["inputs"]
    assert set(inputs) == {"pool", "ref_pool", "seed_tts_root"}
    assert inputs["ref_pool"] == {"path": setup["ref_pool"].as_posix(),
                                  "sha256": corpus.file_sha256(setup["ref_pool"])}


def test_refs_report_and_manifest_say_which_clips_were_dropped_and_why(setup):
    out = setup["root"] / "stats"
    proc = cli(*plan_args(setup, out))
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "refs_report.json").read_text(encoding="utf-8"))
    assert set(report) == {"genshin", "zh"}
    genshin = report["genshin"]
    assert genshin["usable"] == 10 and genshin["speakers"] == 4 and genshin["pool_lines"] == 13
    dropped = {row["id"]: row for row in genshin["excluded"]}
    assert set(dropped) == {"genshin-Carol_0001", "genshin-Dan_0001", "genshin-Eve_0001"}
    assert dropped["genshin-Carol_0001"]["speaker"] == "Carol"
    assert "{" in dropped["genshin-Carol_0001"]["reason"]
    assert "60" in dropped["genshin-Eve_0001"]["reason"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {row["id"] for row in manifest["references_excluded"]} == set(dropped)
    assert "genshin 10 clips from 4 characters" in proc.stdout


def train_args(setup):
    """Inputs the train plan needs, all under tmp_path: the synthetic pool plus train lines of 51 to 58 characters
    (a four-speaker rewrite in the middle bucket needs 40 characters of source, and the synthetic pool has none
    that long), and a small dialogues.jsonl. Nothing here reads the D: drive."""
    rng = random.Random(7)
    alphabet = "的是了我你他们好吗呢吧啊说来去看想要会能很都也就天气真好公园散步一起"
    long_lines = ["第" + _cn(i) + "句，" + "".join(rng.choice(alphabet) for _ in range(40)) + "，" + _cn(i)
                  for i in range(160)]
    records = synthetic_pool() + corpus.build_pool(
        cv_lines=long_lines, wiki_paragraphs=[], excluded=set(), shares=corpus.DEFAULT_SHARES).records
    corpus.write_pool(setup["pool"], corpus.Pool(records=records))
    dialogues = setup["root"] / "dialogues.jsonl"
    rows = [{"unit": f"{'lccc' if d % 2 else 'kdconv'}:{d:03d}",
             "source": "lccc" if d % 2 else "kdconv",
             "turns": [f"第{_cn(d)}组第{_cn(t)}句，我们一起去公园散步吧，天气真好呀。" for t in range(4)]}
            for d in range(60)]
    dialogues.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                         encoding="utf-8")
    return ["--dialogues", str(dialogues)]


def test_train_plan_has_no_chinese_references_and_no_evaluation_audio(setup):
    out = setup["root"] / "train"
    proc = cli(*plan_args(setup, out, *train_args(setup), config="train", total=40))
    assert proc.returncode == 0, proc.stderr
    seed = setup["seed"].resolve().as_posix().lower()
    for row in jsonl(out / "requests.jsonl"):
        assert all(rid.startswith("genshin-") for rid in row["meta"]["ref_ids"])
        assert all(not ref["audio_path"].lower().startswith(seed) for ref in row["references"])
    assert all(item["ref_source"] in ("genshin", "none") for item in jsonl(out / "plan.jsonl"))
    assert json.loads((out / "refs_report.json").read_text(encoding="utf-8"))["zh"] is None


def test_train_requests_contain_no_evaluation_text(setup):
    out = setup["root"] / "train"
    assert cli(*plan_args(setup, out, *train_args(setup), config="train", total=40)).returncode == 0
    texts = {r["text"] for r in jsonl(out / "requests.jsonl")}
    assert not (texts & set(ALL_TEXTS_OF_EVAL))


def test_plan_is_byte_identical_across_processes(setup):
    first, second = setup["root"] / "a", setup["root"] / "b"
    assert cli(*plan_args(setup, first), hash_seed="1").returncode == 0
    assert cli(*plan_args(setup, second), hash_seed="2").returncode == 0
    names = ["plan.jsonl", "requests.jsonl", "rewrite_tasks.jsonl", "manifest.json", "refs_report.json",
             "paired-ids.txt"]
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def _valid_rewrite(task):
    src = task["source_text"]
    if task["type"] == "point_tag":
        return src[:1] + "[laughs]" + src[1:]
    if task["type"] == "multi_speaker":
        return dialogue_for(src, task["constraints"]["speakers"])
    return ("好" if src[0] != "好" else "对") + src[1:]


def _plan_and_apply(setup, out, *, leave_out=(), reject=None):
    """Plan the stats set, then apply valid rewrites. Tasks in leave_out get no row; the task
    reject gets its source text back (no tag, so it is rejected)."""
    assert cli(*plan_args(setup, out)).returncode == 0
    rewrites = []
    for task in jsonl(out / "rewrite_tasks.jsonl"):
        if task["task_id"] in leave_out:
            continue
        text = task["source_text"] if task["task_id"] == reject else _valid_rewrite(task)
        rewrites.append({"task_id": task["task_id"], "text": text})
    (out / "rewrites.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites), encoding="utf-8")
    proc = cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl")
    assert proc.returncode == 0, proc.stderr


def test_retry_asks_again_for_rejected_tasks_and_for_tasks_with_no_rewrite(setup):
    out = setup["root"] / "stats"
    assert cli(*plan_args(setup, out)).returncode == 0
    tasks = jsonl(out / "rewrite_tasks.jsonl")
    missing = {tasks[0]["task_id"], tasks[1]["task_id"]}
    bad = next(t["task_id"] for t in tasks if t["type"] == "point_tag" and t["task_id"] not in missing)
    rewrites = []
    for task in tasks:
        if task["task_id"] in missing:
            continue
        text = task["source_text"] if task["task_id"] == bad else _valid_rewrite(task)
        rewrites.append({"task_id": task["task_id"], "text": text})
    (out / "rewrites.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites), encoding="utf-8")
    assert cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl").returncode == 0
    assert cli("retry", "--out", out).returncode == 0
    retry = {t["task_id"] for t in jsonl(out / "rewrite_tasks_retry.jsonl")}
    assert retry == missing | {bad}


def test_stage_two_leaves_out_stage_one_audio_that_hit_the_length_limit(setup):
    out = setup["root"] / "stats"
    _plan_and_apply(setup, out)
    run = setup["root"] / "run-length"
    stage1 = [r for r in jsonl(out / "requests.jsonl") if r["meta"].get("stage") == 1]
    rd = RunDir(run)
    rd.append_requests(stage1)
    rd.wavs_dir.mkdir(parents=True, exist_ok=True)
    cut, finished = stage1[0]["id"], stage1[1]["id"]
    for rid, reason in ((cut, "length"), (finished, "stop")):
        rd.wav_path(rid).write_bytes(wav(1.5))
        rd.append_result({"id": rid, "status": "ok", "wav": rd.wav_relpath(rid), "attempts": 1,
                          "error_kind": None, "error": None, "finish_reason": reason})
    proc = cli("edit-stage2", "--out", out, "--run-dir", run)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["skipped"]["stage1_finish_length"] == 1
    assert summary["written"] == 1
    assert [r["id"] for r in jsonl(summary["output"])] == [finished.replace("-s1", "-s2")]
    proc = cli("edit-stage2", "--out", out, "--run-dir", run, "--allow-length")
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["written"] == 2 and "stage1_finish_length" not in summary["skipped"]


def test_apply_lists_only_the_paired_items_that_are_in_the_requests(setup):
    out = setup["root"] / "stats"
    assert cli(*plan_args(setup, out)).returncode == 0
    paired = (out / "paired-ids.txt").read_text(encoding="utf-8").split()
    dropped = next(i for i in paired if "-ms-" in i)
    rewrites = []
    for task in jsonl(out / "rewrite_tasks.jsonl"):
        text = "没有标签的一段话，不符合多角色格式。" if task["task_id"] == dropped else _valid_rewrite(task)
        rewrites.append({"task_id": task["task_id"], "text": text})
    (out / "rewrites.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites), encoding="utf-8")

    proc = cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl")
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "apply_report.json").read_text(encoding="utf-8"))
    assert report["paired"] == {"listed": 4, "applied": 3, "missing": [dropped]}
    applied = (out / "paired-ids-applied.txt").read_text(encoding="utf-8").split()
    assert applied == [i for i in paired if i != dropped]
    ids = {r["id"] for r in jsonl(out / "requests.jsonl")}
    assert set(applied) <= ids and dropped not in ids


def test_apply_retry_and_stage_two_round_trip(setup):
    out = setup["root"] / "stats"
    assert cli(*plan_args(setup, out)).returncode == 0
    tasks = jsonl(out / "rewrite_tasks.jsonl")
    rewrites = [{"task_id": t["task_id"], "text": _valid_rewrite(t)} for t in tasks]
    bad_task = next(t for t in tasks if t["type"] == "point_tag")
    rewrites = [r if r["task_id"] != bad_task["task_id"] else {"task_id": bad_task["task_id"],
                                                               "text": bad_task["source_text"]}
                for r in rewrites]
    (out / "rewrites.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites), encoding="utf-8")

    proc = cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl")
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "apply_report.json").read_text(encoding="utf-8"))
    assert report["rejected"] == {"point_tag": 1}
    rejected = jsonl(out / "rejected.jsonl")
    assert [r["task_id"] for r in rejected] == [bad_task["task_id"]]
    final = jsonl(out / "requests.jsonl")
    assert bad_task["task_id"] not in {r["id"] for r in final}
    assert sum(1 for r in final if r["meta"]["ability"] == "multi_speaker") == 8
    # the paired speaker items keep their marker after the rewrites are applied
    paired_ms = {r["id"] for r in final if r["meta"].get("paired") == "multi-speaker"}
    listed_ms = {i for i in (out / "paired-ids.txt").read_text(encoding="utf-8").split() if "-ms-" in i}
    assert paired_ms == listed_ms and len(paired_ms) == 2

    assert cli("retry", "--out", out).returncode == 0
    retry = jsonl(out / "rewrite_tasks_retry.jsonl")
    assert [t["task_id"] for t in retry] == [bad_task["task_id"]]

    # a finished stage-1 run: the stage-1 rows are the plan's continuation requests
    run = setup["root"] / "run-stage1"
    stage1 = [r for r in jsonl(out / "requests.jsonl") if r["meta"].get("stage") == 1]
    rd = RunDir(run)
    rd.append_requests(stage1)
    ok_id, failed_id, missing_id = stage1[0]["id"], stage1[1]["id"], stage1[2]["id"]
    for rid in (ok_id, failed_id):
        rd.wavs_dir.mkdir(parents=True, exist_ok=True)
    rd.wav_path(ok_id).write_bytes(wav(1.5))
    rd.append_result({"id": ok_id, "status": "ok", "wav": rd.wav_relpath(ok_id), "attempts": 1,
                      "error_kind": None, "error": None})
    rd.append_result({"id": failed_id, "status": "error", "wav": None, "attempts": 1,
                      "error_kind": "server_or_unknown", "error": "boom"})
    ids_file = setup["root"] / "ids.txt"
    ids_file.write_text(f"{ok_id}\n{failed_id}\n{missing_id}\n", encoding="utf-8")

    proc = cli("edit-stage2", "--out", out, "--run-dir", run, "--ids-file", ids_file)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    stage2_path = Path(summary["output"])
    rows = jsonl(stage2_path)
    assert [r["id"] for r in rows] == [ok_id.replace("-s1", "-s2")]
    row = rows[0]
    assert row["meta"]["stage"] == 2 and row["meta"]["stage1_id"] == ok_id
    assert row["meta"]["original_text"] == stage1[0]["text"]
    assert row["text"] == row["meta"]["edited_text"] != row["meta"]["original_text"]
    (prev,) = row["previous_takes"]
    assert prev["text"] == stage1[0]["text"]
    assert Path(prev["audio_path"]).is_absolute() and prev["audio_path"].endswith(f"{ok_id}.wav")
    assert row["sampling"]["top_k"] == 30  # the report preset; the command line overrides it at generate time
    # 8 stage-1 rows in all: 1 used, 1 failed, 1 without a result, 5 outside the ids file
    assert summary["skipped"] == {"stage1_failed": 1, "not_run": 1, "not_selected": 5}
    assert summary["written"] == 1
    assert wav_info(Path(prev["audio_path"]).read_bytes())[0] == 16000


def test_ref_speakers_line_up_with_ref_ids_through_apply_and_stage_two(setup):
    out = setup["root"] / "stats"
    _plan_and_apply(setup, out)
    rows = jsonl(out / "requests.jsonl")
    for row in rows:
        meta = row["meta"]
        assert len(meta["ref_speakers"]) == len(meta["ref_ids"]), row["id"]
        for rid, speaker in zip(meta["ref_ids"], meta["ref_speakers"]):
            if rid.startswith("genshin-"):
                assert isinstance(speaker, str) and speaker, row["id"]
            else:
                assert rid.startswith("zh-") and speaker is None, row["id"]
    # the rewritten dialogue rows (apply) carry the names of their characters
    assert any(r["meta"]["ref_speakers"] for r in rows if r["meta"]["ability"] == "multi_speaker")
    # stage two copies the stage-1 meta, so the names come along
    chosen = next(r for r in rows if r["meta"].get("stage") == 1
                  and any(rid.startswith("genshin-") for rid in r["meta"]["ref_ids"]))
    run = setup["root"] / "run-speakers"
    rd = RunDir(run)
    rd.append_requests([chosen])
    rd.wavs_dir.mkdir(parents=True, exist_ok=True)
    rd.wav_path(chosen["id"]).write_bytes(wav(1.5))
    rd.append_result({"id": chosen["id"], "status": "ok", "wav": rd.wav_relpath(chosen["id"]), "attempts": 1,
                      "error_kind": None, "error": None})
    proc = cli("edit-stage2", "--out", out, "--run-dir", run)
    assert proc.returncode == 0, proc.stderr
    (stage2,) = jsonl(json.loads(proc.stdout)["output"])
    assert stage2["meta"]["stage"] == 2
    assert stage2["meta"]["ref_ids"] == chosen["meta"]["ref_ids"]
    assert stage2["meta"]["ref_speakers"] == chosen["meta"]["ref_speakers"]
    assert all(isinstance(s, str) and s for s in stage2["meta"]["ref_speakers"])

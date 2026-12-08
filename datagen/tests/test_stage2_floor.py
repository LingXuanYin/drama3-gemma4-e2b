"""edit-stage2 --floor: the control request set, the same stage-2 requests without previous_takes (meta.control
'floor'), and the default run, which writes no control file and leaves the stage-2 file as it was.

The stage-1 run is a fake: every stage-1 request has an ok result and a wav. Nothing reads the D: drive.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLI = HERE.parent / "build_requests.py"

from build_fixtures import make_genshin_pool, synthetic_pool, wav  # noqa: E402  (also puts eval/ on sys.path)

import corpus  # noqa: E402
from d3eval.runfiles import RunDir  # noqa: E402
import pytest  # noqa: E402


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
    pool_path = tmp_path / "pool.jsonl"
    corpus.write_pool(pool_path, corpus.Pool(records=synthetic_pool()))
    return {"pool": pool_path, "ref_pool": make_genshin_pool(tmp_path),
            "seed": make_seed_tts(tmp_path / "seed-tts-eval"), "root": tmp_path}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def plan_stats(setup, out):
    args = ["plan", "--config", "stats", "--total", 40, "--seed", 1, "--out", out,
            "--pool", setup["pool"], "--ref-pool", setup["ref_pool"], "--seed-tts-root", setup["seed"]]
    assert cli(*args).returncode == 0


def apply_edits(setup, out):
    plan_stats(setup, out)
    rewrites = []
    for task in jsonl(out / "rewrite_tasks.jsonl"):
        if task["type"] == "continuation_edit":
            src = task["source_text"]
            rewrites.append({"task_id": task["task_id"], "text": ("好" if src[0] != "好" else "对") + src[1:]})
    (out / "rewrites.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites),
                                        encoding="utf-8")
    assert cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl").returncode == 0


def finished_stage_one_run(setup, out):
    run = setup["root"] / "run-stage1"
    stage1 = [r for r in jsonl(out / "requests.jsonl") if r["meta"].get("stage") == 1]
    rd = RunDir(run)
    rd.append_requests(stage1)
    rd.wavs_dir.mkdir(parents=True, exist_ok=True)
    for row in stage1:
        rd.wav_path(row["id"]).write_bytes(wav(1.5))
        rd.append_result({"id": row["id"], "status": "ok", "wav": rd.wav_relpath(row["id"]), "attempts": 1,
                          "error_kind": None, "error": None, "finish_reason": "stop"})
    return run


def test_without_the_flag_no_control_file_is_written(setup):
    out = setup["root"] / "stats"
    apply_edits(setup, out)
    run = finished_stage_one_run(setup, out)
    proc = cli("edit-stage2", "--out", out, "--run-dir", run)
    assert proc.returncode == 0, proc.stderr
    assert not (out / "requests_stage2_floor.jsonl").exists()
    assert set(json.loads(proc.stdout)) == {"written", "output", "skipped"}


def test_the_floor_has_the_same_requests_without_previous_takes(setup):
    out = setup["root"] / "stats"
    apply_edits(setup, out)
    run = finished_stage_one_run(setup, out)
    assert cli("edit-stage2", "--out", out, "--run-dir", run).returncode == 0
    plain_bytes = (out / "requests_stage2.jsonl").read_bytes()

    proc = cli("edit-stage2", "--out", out, "--run-dir", run, "--floor")
    assert proc.returncode == 0, proc.stderr
    assert (out / "requests_stage2.jsonl").read_bytes() == plain_bytes  # the stage-2 file is the same
    stage2 = jsonl(out / "requests_stage2.jsonl")
    floor = jsonl(out / "requests_stage2_floor.jsonl")
    assert len(stage2) == 8 and all(row["previous_takes"] for row in stage2)
    assert [row["id"] for row in floor] == [row["id"] for row in stage2]
    for control, normal in zip(floor, stage2):
        assert control["previous_takes"] == []
        assert control["text"] == normal["text"] and control["references"] == normal["references"]
        assert control["sampling"] == normal["sampling"]
        assert control["meta"] == {**normal["meta"], "control": "floor"}
    assert json.loads(proc.stdout)["floor"]["written"] == len(floor)


def test_the_floor_file_follows_the_stage_two_output_name(setup):
    out = setup["root"] / "stats"
    apply_edits(setup, out)
    run = finished_stage_one_run(setup, out)
    proc = cli("edit-stage2", "--out", out, "--run-dir", run, "--output", out / "batch1.jsonl", "--floor")
    assert proc.returncode == 0, proc.stderr
    assert [row["id"] for row in jsonl(out / "batch1_floor.jsonl")] == [row["id"] for row in jsonl(out / "batch1.jsonl")]
    assert not (out / "requests_stage2_floor.jsonl").exists()

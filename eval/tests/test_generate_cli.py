"""CLI：python -m d3eval.generate。只看退出码、标准输出和运行目录里的文件。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.support import FakeTeacher, Reply, dead_port, free_port, make_wav_bytes

EVAL_DIR = Path(__file__).resolve().parents[1]
MODEL_TAG = "v2-experts-int4"


def cli(*args, timeout: float = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("D3EVAL_SEEDTTS_ROOT", None)
    return subprocess.run(
        [sys.executable, "-m", "d3eval.generate", *map(str, args)],
        cwd=EVAL_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def make_root(root: Path, lines: list[str], gt_names: list[str] = ()) -> Path:
    """造一个小的 Seed-TTS-eval 目录：zh/meta.lst + prompt-wavs/ + wavs/。"""
    (root / "zh" / "prompt-wavs").mkdir(parents=True)
    (root / "zh" / "wavs").mkdir(parents=True)
    for name in gt_names:
        (root / "zh" / "wavs" / name).write_bytes(make_wav_bytes(tag=len(name)))
    for line in lines:
        prompt_rel = line.split("|")[2]
        (root / "zh" / prompt_rel).write_bytes(make_wav_bytes(tag=3))
    (root / "zh" / "meta.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def result_rows(run_dir: Path) -> list[dict]:
    text = (run_dir / "results.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def wait_until(predicate, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except ValueError:  # 文件正在被写，读到半行
            pass
        time.sleep(0.1)
    raise AssertionError("timed out waiting for condition")


def test_ground_truth_run_end_to_end(tmp_path):
    gt1, gt2 = make_wav_bytes(tag=11), make_wav_bytes(tag=12)
    root = make_root(
        tmp_path / "seed",
        [
            "u1|提示一|prompt-wavs/p1.wav|要合成一|wavs/u1.wav",
            "u2|提示二|prompt-wavs/p2.wav|要合成二|wavs/u2.wav",
        ],
    )
    (root / "zh" / "wavs" / "u1.wav").write_bytes(gt1)
    (root / "zh" / "wavs" / "u2.wav").write_bytes(gt2)
    out = tmp_path / "run"

    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", out)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "n_total=2 n_ok=2 n_failed=0" in proc.stdout
    assert (out / "wavs" / "u1.wav").read_bytes() == gt1
    assert [r["status"] for r in result_rows(out)] == ["ok", "ok"]
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["backend"] == "ground-truth"


def test_missing_recording_exits_nonzero_and_is_counted(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [
            "u1|提示|prompt-wavs/p1.wav|要合成一|wavs/u1.wav",
            "u2|提示|prompt-wavs/p1.wav|要合成二|",
        ],
        gt_names=["u1.wav"],
    )
    out = tmp_path / "run"
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", out)
    assert proc.returncode == 1
    assert "n_total=2 n_ok=1 n_failed=1" in proc.stdout
    (bad,) = [r for r in result_rows(out) if r["id"] == "u2"]
    assert bad["status"] == "error" and "ground-truth" in bad["error"]
    assert bad["error_kind"] == "rejected"


def test_ids_file_selects_in_dataset_order_and_unknown_ids_exit_2(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [f"u{i}|提示|prompt-wavs/p.wav|句子{i}|wavs/u{i}.wav" for i in (1, 2, 3)],
        gt_names=["u1.wav", "u2.wav", "u3.wav"],
    )
    ids = tmp_path / "ids.txt"
    ids.write_text("u3\nu1\n", encoding="utf-8")
    out = tmp_path / "run"
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", out, "--ids-file", ids)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    requests = [json.loads(line)["id"]
                for line in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert requests == ["u1", "u3"]

    bad_ids = tmp_path / "bad.txt"
    bad_ids.write_text("zz\n", encoding="utf-8")
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", tmp_path / "run2", "--ids-file", bad_ids)
    assert proc.returncode == 2
    assert "zz" in proc.stderr


def test_missing_ids_file_is_an_argument_error_and_writes_nothing(tmp_path):
    root = make_root(
        tmp_path / "seed",
        ["u1|提示|prompt-wavs/p.wav|句子|wavs/u1.wav"],
        gt_names=["u1.wav"],
    )
    out = tmp_path / "run"
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", out, "--ids-file", tmp_path / "missing.txt")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "missing.txt" in proc.stderr
    assert not out.exists()


def test_limit_takes_the_first_n_items(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [f"u{i}|提示|prompt-wavs/p.wav|句子{i}|wavs/u{i}.wav" for i in (1, 2, 3)],
        gt_names=["u1.wav", "u2.wav", "u3.wav"],
    )
    out = tmp_path / "run"
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", out, "--limit", "1")
    assert proc.returncode == 0
    assert "n_total=1 n_ok=1 n_failed=0" in proc.stdout


@pytest.mark.parametrize("value", ["0", "-1"])
def test_limit_must_be_a_positive_integer(tmp_path, value):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|wavs/u1.wav"],
                     gt_names=["u1.wav"])
    proc = cli("--dataset", "test-zh", "--backend", "ground-truth",
               "--data-root", root, "--out", tmp_path / "run", "--limit", value)
    assert proc.returncode == 2
    assert "positive" in proc.stderr
    assert not (tmp_path / "run").exists()


def test_resume_with_different_sampling_is_refused_with_exit_2(tmp_path):
    root = make_root(
        tmp_path / "seed",
        ["u1|提示|prompt-wavs/p.wav|句子|wavs/u1.wav"],
        gt_names=["u1.wav"],
    )
    out = tmp_path / "run"
    first = cli("--dataset", "test-zh", "--backend", "ground-truth",
                "--data-root", root, "--out", out)
    assert first.returncode == 0
    second = cli("--dataset", "test-zh", "--backend", "ground-truth",
                 "--data-root", root, "--out", out, "--top-k", "none")
    assert second.returncode == 2
    assert "sampling" in second.stderr


def test_subset_resume_keeps_the_whole_plan_in_the_counts(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [
            "u1|提示|prompt-wavs/p.wav|句子一|wavs/u1.wav",
            "u2|提示|prompt-wavs/p.wav|句子二|",
            "u3|提示|prompt-wavs/p.wav|句子三|wavs/u3.wav",
        ],
        gt_names=["u1.wav", "u3.wav"],
    )
    out = tmp_path / "run"
    first = cli("--dataset", "test-zh", "--backend", "ground-truth",
                "--data-root", root, "--out", out)
    assert first.returncode == 1
    assert "n_total=3 n_ok=2 n_failed=1" in first.stdout

    ids = tmp_path / "ids.txt"
    ids.write_text("u1\n", encoding="utf-8")
    second = cli("--dataset", "test-zh", "--backend", "ground-truth",
                 "--data-root", root, "--out", out, "--ids-file", ids)
    assert second.returncode == 1
    assert "n_total=3 n_ok=2 n_failed=1" in second.stdout


def test_retry_errors_flag_reruns_rejected_items(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [
            "u1|提示|prompt-wavs/p.wav|句子一|wavs/u1.wav",
            "u2|提示|prompt-wavs/p.wav|句子二|",
        ],
        gt_names=["u1.wav"],
    )
    out = tmp_path / "run"
    args = ["--dataset", "test-zh", "--backend", "ground-truth", "--data-root", root, "--out", out]
    assert cli(*args).returncode == 1
    assert [r["attempts"] for r in result_rows(out) if r["id"] == "u2"] == [1]

    proc = cli(*args, "--retry-errors")
    assert proc.returncode == 1
    assert [r["attempts"] for r in result_rows(out) if r["id"] == "u2"] == [1, 2]


def test_help_shows_the_teacher_service_port_as_the_default_url():
    proc = cli("--help")
    assert proc.returncode == 0
    assert "http://127.0.0.1:8300" in proc.stdout


def test_teacher_backend_requires_a_model_tag(tmp_path):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|"])
    proc = cli("--dataset", "test-zh", "--backend", "teacher",
               "--data-root", root, "--out", tmp_path / "run")
    assert proc.returncode == 2
    assert "--model-tag" in proc.stderr


def test_unready_teacher_exits_3_and_writes_nothing(tmp_path):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|"])
    out = tmp_path / "run"
    with FakeTeacher(health=503) as teacher:
        proc = cli("--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
                   "--out", out, "--url", teacher.url, "--model-tag", MODEL_TAG)
        assert teacher.bodies == []
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "not ready" in proc.stderr
    assert not (out / "requests.jsonl").exists()
    assert not (out / "run.json").exists()
    assert not (out / "run.lock").exists()


def test_unreachable_teacher_exits_3(tmp_path):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|"])
    proc = cli("--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
               "--out", tmp_path / "run", "--url", f"http://127.0.0.1:{dead_port()}",
               "--model-tag", MODEL_TAG)
    assert proc.returncode == 3


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ([], {"input": "句子", "temperature": 0.7, "top_p": 0.7, "top_k": 30}),
        (["--sampling", "nocap"], {"input": "句子", "temperature": 1.0, "top_p": 0.9}),
        (["--sampling", "reference"],
         {"input": "句子", "temperature": 1.0, "top_p": 1.0, "epsilon_cutoff": 0.001}),
        (["--sampling", "nocap", "--top-k", "30"],
         {"input": "句子", "temperature": 1.0, "top_p": 0.9, "top_k": 30}),
        (["--sampling", "reference", "--epsilon-cutoff", "none"],
         {"input": "句子", "temperature": 1.0, "top_p": 1.0}),
    ],
)
def test_sampling_presets_and_overrides_reach_the_request_body(tmp_path, extra, expected):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|"])
    with FakeTeacher() as teacher:
        proc = cli("--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
                   "--out", tmp_path / "run", "--url", teacher.url,
                   "--model-tag", MODEL_TAG, *extra)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    body = dict(teacher.bodies[0])
    assert "references" in body
    body.pop("references")
    assert body == expected


def test_killed_teacher_run_resumes_with_only_the_missing_items(tmp_path):
    texts = ["第一句", "第二句", "第三句", "第四句"]
    root = make_root(
        tmp_path / "seed",
        [f"u{i}|提示|prompt-wavs/p.wav|{t}|" for i, t in enumerate(texts, start=1)],
    )
    out = tmp_path / "run"
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    release = threading.Event()

    def blocking_policy(index, body):
        if body["input"] == "第三句":
            release.wait(60)  # 模拟第三条卡住，等 CLI 被杀
        return Reply(200, {"X-Sample-Rate": "16000"}, make_wav_bytes(tag=index + 1))

    args = ["--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
            "--out", out, "--url", url, "--model-tag", MODEL_TAG]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def two_rows_written() -> bool:
        return (out / "results.jsonl").exists() and len(result_rows(out)) >= 2

    with FakeTeacher(blocking_policy, port=port) as first:
        proc = subprocess.Popen(
            [sys.executable, "-m", "d3eval.generate", *map(str, args)],
            cwd=EVAL_DIR,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_until(lambda: "第三句" in first.inputs(), timeout=60)
            wait_until(two_rows_written, timeout=60)
        finally:
            proc.kill()
            proc.wait(timeout=30)
            release.set()

    rows = result_rows(out)
    assert [(r["id"], r["status"]) for r in rows] == [("u1", "ok"), ("u2", "ok")]
    assert (out / "run.lock").exists(), "a killed run leaves its lock behind"

    with FakeTeacher(port=port) as second:
        refused = cli(*args)
        assert refused.returncode == 2
        assert "run.lock" in refused.stderr
        assert second.inputs() == []  # 锁挡住了，什么都没发出去

        (out / "run.lock").unlink()  # 确认没有别的进程在跑后手动删
        resumed = cli(*args)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert second.inputs() == ["第三句", "第四句"]
    assert "n_total=4 n_ok=4 n_failed=0" in resumed.stdout


def test_help_says_the_service_default_for_max_new_tokens():
    proc = cli("--help")
    assert proc.returncode == 0
    assert "2048" in proc.stdout


def test_five_server_errors_in_a_row_stop_the_teacher_run_with_exit_1(tmp_path):
    root = make_root(
        tmp_path / "seed",
        [f"u{i}|提示|prompt-wavs/p.wav|句子{i}|" for i in range(1, 9)],
    )
    out = tmp_path / "run"
    with FakeTeacher(lambda i, b: Reply(500, {}, b"boom")) as teacher:
        proc = cli("--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
                   "--out", out, "--url", teacher.url, "--model-tag", MODEL_TAG,
                   "--concurrency", "1")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert len(teacher.bodies) == 5  # 第 5 条连续 server_or_unknown 之后不再发请求
    assert "n_total=8 n_ok=0 n_failed=8" in proc.stdout
    assert "stopped early" in proc.stdout
    assert len(result_rows(out)) == 5


def test_a_stopping_teacher_exits_3_and_writes_nothing(tmp_path):
    root = make_root(tmp_path / "seed", ["u1|提示|prompt-wavs/p.wav|句子|"])
    out = tmp_path / "run"
    stopping = {"status": "stopping", "engine": {"checkpoint": "ckpt-v2"}}
    with FakeTeacher(health_body=stopping) as teacher:
        proc = cli("--dataset", "test-zh", "--backend", "teacher", "--data-root", root,
                   "--out", out, "--url", teacher.url, "--model-tag", MODEL_TAG)
        assert teacher.bodies == []
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "stopping" in proc.stderr
    assert not (out / "run.json").exists()
    assert not (out / "requests.jsonl").exists()
    assert not (out / "run.lock").exists()

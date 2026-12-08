"""CLI: python -m d3eval.generate --requests <requests.jsonl>. The teacher is FakeTeacher (tests/support.py)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from tests.support import FakeTeacher, make_wav_bytes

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


def make_row(tmp: Path, rid: str, text: str, *, dataset: str = "datagen-stats", meta_extra=None,
             previous=None, sampling=None, refs: bool = True) -> dict:
    audio_dir = tmp / "audio"
    audio_dir.mkdir(exist_ok=True)
    ref = audio_dir / f"{rid.replace('/', '_')}-ref.wav"
    ref.write_bytes(make_wav_bytes(tag=5))
    return {
        "id": rid,
        "text": text,
        "references": [{"audio_path": ref.as_posix(), "text": "参考转写"}] if refs else [],
        "previous_takes": previous or [],
        "sampling": sampling or {"temperature": 0.1, "top_p": 0.2, "top_k": 3, "max_new_tokens": 7},
        "meta": {"dataset": dataset, "ability": "voice_cloning", "cer_text": text, **(meta_extra or {})},
    }


def write_requests(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def run_teacher(teacher: FakeTeacher, *extra, out: Path, requests: Path | None = None,
                dataset: str | None = None):
    args = ["--backend", "teacher", "--url", teacher.url, "--model-tag", MODEL_TAG, "--out", out, *extra]
    if requests is not None:
        args = ["--requests", requests, *args]
    if dataset is not None:
        args = ["--dataset", dataset, *args]
    return cli(*args)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_requests_run_end_to_end_and_meta_is_carried_as_is(tmp_path):
    rows = [
        make_row(tmp_path, "stats-vc-0001", "第一句话。", meta_extra={"item_id": "stats-vc-0001",
                                                                   "length_bucket": "le20"}),
        make_row(tmp_path, "stats-vc-0002", "第二句话。", meta_extra={"item_id": "stats-vc-0002"}),
    ]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    out = tmp_path / "run"
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, out=out, requests=requests)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "n_total=2 n_ok=2 n_failed=0" in proc.stdout
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["dataset"] == "datagen-stats"
    stored = read_jsonl(out / "requests.jsonl")
    assert [r["meta"] for r in stored] == [r["meta"] for r in rows]
    assert [b["input"] for b in teacher.bodies] == ["第一句话。", "第二句话。"]


def test_sampling_comes_from_the_command_line_not_the_request_file(tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [make_row(tmp_path, "stats-vc-0001", "句子。")])
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, out=tmp_path / "run", requests=requests)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    body = teacher.bodies[0]
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.7, 30)  # report preset
    assert "max_new_tokens" not in body  # the file's 7 was not used
    run = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert run["sampling"]["temperature"] == 0.7


def test_command_line_preset_overrides_the_file_too(tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [make_row(tmp_path, "stats-vc-0001", "句子。")])
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, "--sampling", "nocap", out=tmp_path / "run", requests=requests)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    body = teacher.bodies[0]
    assert body["temperature"] == 1.0 and body["top_p"] == 0.9
    assert "top_k" not in body


def test_previous_takes_are_sent_with_their_audio(tmp_path):
    take = tmp_path / "stage1.wav"
    take.write_bytes(make_wav_bytes(tag=9))
    row = make_row(tmp_path, "stats-ce-0001-s2", "改过的句子。", meta_extra={"stage": 2},
                   previous=[{"audio_path": take.as_posix(), "text": "原文句子。"}])
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, out=tmp_path / "run", requests=requests)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (take_body,) = teacher.bodies[0]["previous_takes"]
    assert take_body["text"] == "原文句子。"
    assert base64.b64decode(take_body["data"]) == make_wav_bytes(tag=9)


def test_dataset_and_requests_are_mutually_exclusive(tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [make_row(tmp_path, "stats-vc-0001", "句子。")])
    proc = cli("--dataset", "test-zh", "--requests", requests, "--backend", "teacher",
               "--model-tag", MODEL_TAG, "--out", tmp_path / "run")
    assert proc.returncode == 2
    assert "exactly one" in proc.stderr


def test_one_of_dataset_or_requests_is_required(tmp_path):
    proc = cli("--backend", "teacher", "--model-tag", MODEL_TAG, "--out", tmp_path / "run")
    assert proc.returncode == 2
    assert "exactly one" in proc.stderr


def test_requests_need_the_teacher_backend(tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [make_row(tmp_path, "stats-vc-0001", "句子。")])
    proc = cli("--requests", requests, "--backend", "ground-truth", "--out", tmp_path / "run")
    assert proc.returncode == 2
    assert "teacher backend" in proc.stderr


def test_mixed_dataset_labels_are_refused_with_exit_2(tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [
        make_row(tmp_path, "a-1", "一句。", dataset="datagen-stats"),
        make_row(tmp_path, "a-2", "两句。", dataset="datagen-train"),
    ])
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, out=tmp_path / "run", requests=requests)
    assert proc.returncode == 2
    assert "mixes meta.dataset" in proc.stderr
    assert not (tmp_path / "run").exists() or not (tmp_path / "run" / "requests.jsonl").exists()


def test_a_missing_reference_audio_is_refused_and_named(tmp_path):
    row = make_row(tmp_path, "stats-vc-0001", "句子。")
    gone = tmp_path / "audio" / "gone.wav"
    row["references"][0]["audio_path"] = gone.as_posix()
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, out=tmp_path / "run", requests=requests)
    assert proc.returncode == 2
    assert "gone.wav" in proc.stderr
    assert teacher.bodies == []


def test_duplicate_and_unsafe_ids_are_refused(tmp_path):
    requests = write_requests(tmp_path / "dup.jsonl", [
        make_row(tmp_path, "same", "一句。"), make_row(tmp_path, "same", "两句。"),
    ])
    assert cli("--requests", requests, "--backend", "teacher", "--model-tag", MODEL_TAG,
               "--out", tmp_path / "run1").returncode == 2
    bad = write_requests(tmp_path / "bad.jsonl", [make_row(tmp_path, "a/b", "一句。")])
    proc = cli("--requests", bad, "--backend", "teacher", "--model-tag", MODEL_TAG, "--out", tmp_path / "run2")
    assert proc.returncode == 2
    assert "a/b" in proc.stderr


def test_limit_and_ids_file_apply_to_request_files(tmp_path):
    rows = [make_row(tmp_path, f"stats-vc-{i:04d}", f"第{i}句。") for i in range(1, 4)]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    ids = tmp_path / "ids.txt"
    ids.write_text("stats-vc-0002\n", encoding="utf-8")
    with FakeTeacher() as teacher:
        proc = run_teacher(teacher, "--ids-file", ids, out=tmp_path / "run", requests=requests)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [b["input"] for b in teacher.bodies] == ["第2句。"]


def test_missing_or_empty_request_file_is_exit_2(tmp_path):
    missing = cli("--requests", tmp_path / "nope.jsonl", "--backend", "teacher", "--model-tag", MODEL_TAG,
                  "--out", tmp_path / "run1")
    assert missing.returncode == 2 and "not found" in missing.stderr
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    proc = cli("--requests", empty, "--backend", "teacher", "--model-tag", MODEL_TAG, "--out", tmp_path / "run2")
    assert proc.returncode == 2 and "no requests" in proc.stderr


def test_help_mentions_the_requests_option():
    proc = cli("--help")
    assert proc.returncode == 0
    assert "--requests" in proc.stdout

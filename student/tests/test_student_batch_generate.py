"""学生目录进批量生成命令（teacher/batch_generate.py）：CPU 上跑完几条请求；运行目录记的是学生的 revision 和
model_tag；换了学生权重后，同一运行目录续跑被拒；真卡上的 GPU 锁署名 D3_SESSION、工单号 09。
请求行和写文件用教师测试里的 row、write_jsonl；假 codec 用 test_runtime 的 fake_codec fixture。
"""

import json
import shutil
from types import SimpleNamespace

import pytest

from student.runtime import META, WEIGHTS, checkpoint_revision, init_student
from student.tests.runtime_fixtures import write_gemma, write_teacher
from student.tests.test_runtime import fake_codec  # noqa: F401  (fixture：假 codec，真 codec 要几 GB 的 codec.pth)
from teacher import batch_generate
from teacher.batch_generate import main
from teacher.gpu_lock import GpuBusyError
from teacher.tests.test_batch_generate import row, write_jsonl

SAMPLING = {"temperature": None, "top_p": None, "top_k": 1, "max_new_tokens": 6, "epsilon_cutoff": None}


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("student_batch")
    return SimpleNamespace(root=root, teacher=write_teacher(root / "teacher"), gemma=write_gemma(root / "gemma"))


def make_student(roots, name: str, seed: int):
    return init_student(
        roots.root / name, teacher_checkpoint=roots.teacher, gemma_checkpoint=roots.gemma, seed=seed
    )


def cli(requests, out, checkpoint, *extra):
    return ["--requests", str(requests), "--out", str(out), "--checkpoint", str(checkpoint), *extra]


CPU = ("--device", "cpu", "--slots", "2", "--capacity", "512", "--seed", "0")


def test_a_student_directory_runs_the_batch_on_cpu_and_writes_a_result_for_each_request(roots, fake_codec, tmp_path):
    from d3eval.runfiles import RunDir

    student = make_student(roots, "student", seed=0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [
        row("s-1", "ni hao", sampling=SAMPLING),
        row("s-2", "a second line", sampling=SAMPLING),
        row("s-3", "third", sampling=SAMPLING),
    ])
    out = tmp_path / "run"
    assert main(cli(requests, out, student, *CPU)) == 0

    results = RunDir(out).latest_results()
    assert set(results) == {"s-1", "s-2", "s-3"}
    for request_id, result in results.items():
        assert result["status"] == "ok", request_id
        assert (out / "codes" / f"{request_id}.npy").exists()
        assert (out / "wavs" / f"{request_id}.wav").exists()
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["backend"] == "teacher-batch"
    assert run["model_tag"] == "gemma-student-l0"  # 没给 --model-tag：学生按 level 取名
    assert run["backend_identity"]["checkpoint_revision"] == checkpoint_revision(student)


def test_a_changed_student_weights_refuse_a_resume_of_the_run_dir_and_write_nothing(roots, fake_codec, tmp_path, capsys):
    student = make_student(roots, "student_b", seed=0)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("w-1", "ni hao", sampling=SAMPLING)])
    out = tmp_path / "run"
    assert main(cli(requests, out, student, *CPU)) == 0
    before = (out / "run.json").read_text(encoding="utf-8")

    other = make_student(roots, "student_b_other", seed=1)
    for name in (META, WEIGHTS):
        shutil.copy(other / name, student / name)  # 同一个目录，换了权重
    assert main(cli(requests, out, student, *CPU)) == 2
    assert "checkpoint_revision" in capsys.readouterr().err
    assert (out / "run.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(("session", "owner"), [("d3-student", "d3-student"), (None, "session-unset")],
                         ids=["session-set", "session-unset"])
def test_a_student_run_takes_the_gpu_lock_under_its_session_on_ticket_09(roots, tmp_path, monkeypatch, session, owner):
    student = make_student(roots, "student_c", seed=0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # 恢复由 monkeypatch 负责；命令本身会把它钉到 A100
    if session is None:
        monkeypatch.delenv("D3_SESSION", raising=False)
    else:
        monkeypatch.setenv("D3_SESSION", session)
    asked = []

    def busy(purpose, eta_minutes, **kwargs):
        asked.append(kwargs)
        raise GpuBusyError("GPU lock is held: someone else")  # 只看署名：拿不到锁，什么都不加载

    monkeypatch.setattr(batch_generate, "gpu_lock", busy)
    requests = write_jsonl(tmp_path / "in" / "requests.jsonl", [row("c-1", "ni hao", sampling=SAMPLING)])
    code = main(
        cli(requests, tmp_path / "run", student, "--device", "cuda:0"),
        load_engine=lambda checkpoint, device: pytest.fail("a refused lock must load nothing"),
    )
    assert code == 2
    assert len(asked) == 1
    assert asked[0]["owner"] == owner and asked[0]["ticket"] == "09"

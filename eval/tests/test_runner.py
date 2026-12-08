"""生成 runner 与运行目录：只测外部行为（运行目录里的文件、返回的计数、抛出的异常）。

Synthesizer 用内存里的假实现；只有「攒到 attempts」那一条用了假教师（真的 HTTP 适配器）。
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import wait as futures_wait
from dataclasses import asdict
from pathlib import Path

import pytest

from d3eval.runfiles import RunDir, RunLockedError
from d3eval.runner import RunMismatchError, run_generation
from d3eval.teacher import TeacherHTTPSynthesizer
from d3eval.tts import (
    BackendNotReadyError,
    Clip,
    EvalItem,
    NotStartedError,
    RejectedRequestError,
    SamplingParams,
    SynthesisError,
    TTSRequest,
    TTSResult,
)
from tests.support import FakeTeacher, Reply, free_port, make_wav_bytes


def wav_for(item_id: str) -> bytes:
    return make_wav_bytes(tag=sum(map(ord, item_id)) % 256)


class FakeSynth:
    """按 id 给出预设行为，记录被调用的 id。

    ok 成功；reject 4xx；not_started 没开始生成；server 服务端或未知故障；boom 普通异常。
    """

    def __init__(
        self,
        outcomes: dict[str, list[str]] | None = None,
        name: str = "fake",
        ready_error: Exception | None = None,
        identity: dict | None = None,
    ) -> None:
        self.name = name
        self.outcomes = {k: list(v) for k, v in (outcomes or {}).items()}
        self.calls: list[str] = []
        self.ready_error = ready_error
        self.identity = identity

    def check_ready(self) -> dict:
        if self.ready_error is not None:
            raise self.ready_error
        return dict(self.identity or {})

    def synthesize(self, request: TTSRequest) -> TTSResult:
        self.calls.append(request.id)
        queue = self.outcomes.get(request.id)
        behaviour = queue.pop(0) if queue else "ok"
        if behaviour == "reject":
            raise RejectedRequestError("nope: request refused")
        if behaviour == "not_started":
            raise NotStartedError("connection refused (test)", attempts=2)
        if behaviour == "server":
            raise SynthesisError("HTTP 500: boom (test)")
        if behaviour == "boom":
            raise RuntimeError("kaboom")
        return TTSResult(
            wav_bytes=wav_for(request.id),
            sample_rate=16000,
            finish_reason="stop",
            completion_tokens=10,
        )


def item(
    item_id: str,
    *,
    dataset: str = "test-zh",
    sampling: SamplingParams | None = None,
    text: str | None = None,
) -> EvalItem:
    text = text or f"text of {item_id}"
    return EvalItem(
        request=TTSRequest(
            id=item_id,
            text=text,
            references=(Clip(audio_path=Path("prompt") / f"{item_id}.wav", text="提示"),),
            sampling=sampling or SamplingParams(),
        ),
        meta={"dataset": dataset, "ability": "voice_cloning", "gt_wav": None, "cer_text": text},
    )


def teacher_item(item_id: str, wav_path: Path) -> EvalItem:
    return EvalItem(
        request=TTSRequest(
            id=item_id,
            text=f"text of {item_id}",
            references=(Clip(audio_path=wav_path, text="提示"),),
        ),
        meta={"dataset": "test-zh", "ability": "voice_cloning", "gt_wav": None,
              "cer_text": f"text of {item_id}"},
    )


def run(
    run_dir,
    items,
    synth,
    *,
    dataset="test-zh",
    sampling=None,
    concurrency=1,
    url=None,
    model_tag=None,
    retry_errors=False,
):
    return run_generation(
        items,
        synth,
        run_dir,
        dataset=dataset,
        sampling=sampling or SamplingParams(),
        url=url,
        model_tag=model_tag,
        concurrency=concurrency,
        retry_errors=retry_errors,
    )


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def latest(run_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in read_rows(run_dir / "results.jsonl"):
        out[row["id"]] = row
    return out


def test_full_run_writes_wavs_run_json_and_ok_rows(tmp_path):
    run_dir = tmp_path / "run"
    counts = run(run_dir, [item("A"), item("B")], FakeSynth(), url="http://127.0.0.1:8300",
                 model_tag="v2-experts-int4")
    assert (counts.n_total, counts.n_ok, counts.n_failed) == (2, 2, 0)
    assert counts.failures == ()

    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json["backend"] == "fake"
    assert run_json["backend_url"] == "http://127.0.0.1:8300"
    assert run_json["model_tag"] == "v2-experts-int4"
    assert run_json["dataset"] == "test-zh"
    assert run_json["sampling"] == asdict(SamplingParams())

    rows = read_rows(run_dir / "results.jsonl")
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert rows[0]["wav"] == "wavs/A.wav"
    assert rows[0]["error_kind"] is None
    assert rows[0]["attempts"] == 1
    assert rows[0]["sample_rate"] == 16000
    assert rows[0]["finish_reason"] == "stop"
    assert rows[0]["duration_s"] == pytest.approx(0.1)
    assert (run_dir / "wavs" / "A.wav").read_bytes() == wav_for("A")
    assert not (run_dir / "run.lock").exists()


def test_rejected_item_is_recorded_counted_and_not_dropped(tmp_path):
    run_dir = tmp_path / "run"
    counts = run(run_dir, [item("A"), item("B")], FakeSynth({"B": ["reject"]}))
    assert (counts.n_total, counts.n_ok, counts.n_failed) == (2, 1, 1)
    assert counts.failures[0][0] == "B" and "nope" in counts.failures[0][1]

    (b_row,) = [r for r in read_rows(run_dir / "results.jsonl") if r["id"] == "B"]
    assert b_row["status"] == "error" and b_row["wav"] is None
    assert b_row["error_kind"] == "rejected"
    assert b_row["attempts"] == 1
    assert "nope" in b_row["error"]
    assert not (run_dir / "wavs" / "B.wav").exists()


def test_error_rows_record_their_kind_and_the_attempts_they_used(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A"), item("B")], FakeSynth({"A": ["not_started"], "B": ["server"]}))
    rows = latest(run_dir)
    assert rows["A"]["error_kind"] == "not_started" and rows["A"]["attempts"] == 2
    assert rows["B"]["error_kind"] == "server_or_unknown" and rows["B"]["attempts"] == 1


def test_worker_exception_becomes_an_error_row(tmp_path):
    run_dir = tmp_path / "run"
    counts = run(run_dir, [item("A")], FakeSynth({"A": ["boom"]}))
    assert (counts.n_ok, counts.n_failed) == (0, 1)
    (row,) = read_rows(run_dir / "results.jsonl")
    assert row["status"] == "error" and row["error"] == "RuntimeError: kaboom"
    assert row["error_kind"] == "server_or_unknown"


def test_default_resume_reruns_only_unattempted_and_not_started(tmp_path):
    run_dir = tmp_path / "run"
    items = [item("A"), item("B"), item("C"), item("D")]
    run(run_dir, items, FakeSynth({"B": ["reject"], "C": ["server"], "D": ["not_started"]}))

    synth = FakeSynth()
    counts = run(run_dir, items, synth)
    assert synth.calls == ["D"]
    assert (counts.n_total, counts.n_ok, counts.n_failed) == (4, 2, 2)
    assert sorted(f[0] for f in counts.failures) == ["B", "C"]
    assert latest(run_dir)["D"]["status"] == "ok"


def test_retry_errors_reruns_every_failure_and_attempts_accumulate(tmp_path):
    run_dir = tmp_path / "run"
    items = [item("A"), item("B"), item("C")]
    run(run_dir, items, FakeSynth({"B": ["reject"], "C": ["server"]}))
    run(run_dir, items, FakeSynth())  # 默认续跑：B、C 都不重跑
    assert latest(run_dir)["B"]["attempts"] == 1

    synth = FakeSynth()
    counts = run(run_dir, items, synth, retry_errors=True)
    assert synth.calls == ["B", "C"]
    assert (counts.n_ok, counts.n_failed) == (3, 0)
    rows = latest(run_dir)
    assert rows["B"]["status"] == "ok" and rows["B"]["attempts"] == 2
    assert rows["C"]["status"] == "ok" and rows["C"]["attempts"] == 2


def test_resume_refuses_when_backend_dataset_or_sampling_differ(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth())
    files = [run_dir / "run.json", run_dir / "requests.jsonl", run_dir / "results.jsonl"]
    before = {p: p.read_bytes() for p in files}

    with pytest.raises(RunMismatchError, match="sampling"):
        run(run_dir, [item("A", sampling=SamplingParams(top_k=None))], FakeSynth(),
            sampling=SamplingParams(top_k=None))
    with pytest.raises(RunMismatchError, match="dataset"):
        run(run_dir, [item("A", dataset="test-hard")], FakeSynth(), dataset="test-hard")
    with pytest.raises(RunMismatchError, match="backend"):
        run(run_dir, [item("A")], FakeSynth(name="other"))

    assert {p: p.read_bytes() for p in files} == before


def test_resume_refuses_a_different_url_or_model_tag(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth(), url="http://v1:8300", model_tag="v2")
    before = (run_dir / "run.json").read_bytes()
    with pytest.raises(RunMismatchError, match="backend_url"):
        run(run_dir, [item("A")], FakeSynth(), url="http://other:9000", model_tag="v2")
    with pytest.raises(RunMismatchError, match="model_tag"):
        run(run_dir, [item("A")], FakeSynth(), url="http://v1:8300", model_tag="v3")
    assert (run_dir / "run.json").read_bytes() == before


def test_a_stored_request_that_differs_is_refused_and_nothing_is_written(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth({"A": ["reject"]}))
    before = (run_dir / "requests.jsonl").read_bytes(), (run_dir / "results.jsonl").read_bytes()

    changed = item("A", text="CHANGED")
    with pytest.raises(RunMismatchError, match="'A'"):
        run(run_dir, [changed], FakeSynth())
    assert ((run_dir / "requests.jsonl").read_bytes(),
            (run_dir / "results.jsonl").read_bytes()) == before


def test_items_that_disagree_with_the_run_settings_are_rejected_before_any_write(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="sampling"):
        run(run_dir, [item("A", sampling=SamplingParams(top_k=None))], FakeSynth())
    with pytest.raises(ValueError, match="dataset"):
        run(run_dir, [item("A", dataset="test-hard")], FakeSynth())
    assert not run_dir.exists()


def test_resume_appends_only_new_request_ids(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A"), item("B")], FakeSynth())
    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert [r["id"] for r in read_rows(run_dir / "requests.jsonl")] == ["A", "B", "C"]
    assert synth.calls == ["C"]
    assert (counts.n_total, counts.n_ok) == (3, 3)


def test_run_json_is_written_before_the_requests(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.append_requests

    def broken(self, rows):
        raise OSError("disk full (test)")

    monkeypatch.setattr(RunDir, "append_requests", broken)
    with pytest.raises(OSError):
        run(run_dir, [item("A")], FakeSynth(), url="http://127.0.0.1:8300", model_tag="m1")
    assert (run_dir / "run.json").exists()

    monkeypatch.setattr(RunDir, "append_requests", original)
    counts = run(run_dir, [item("A")], FakeSynth(), url="http://127.0.0.1:8300", model_tag="m1")
    assert counts.n_ok == 1


def test_subset_resume_keeps_the_whole_plan_in_the_counts(tmp_path):
    run_dir = tmp_path / "run"
    items = [item("A"), item("B"), item("C")]
    first = run(run_dir, items, FakeSynth({"B": ["reject"]}))
    assert (first.n_total, first.n_ok, first.n_failed) == (3, 2, 1)

    second = run(run_dir, [item("A")], FakeSynth())
    assert (second.n_total, second.n_ok, second.n_failed) == (3, 2, 1)
    assert [f[0] for f in second.failures] == ["B"]


def test_torn_tail_of_results_is_cut_back_before_appending(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A"), item("B")], FakeSynth())
    results = run_dir / "results.jsonl"
    with open(results, "ab") as f:
        f.write('{"id": "C", "status": "ok", "wav": "wav'.encode("utf-8"))  # 写到一半被打断

    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert synth.calls == ["C"]
    assert counts.n_ok == 3
    text = results.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert [json.loads(line)["id"] for line in text.splitlines()] == ["A", "B", "C"]


def test_complete_record_without_newline_is_kept(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth())
    (run_dir / "wavs" / "C.wav").write_bytes(wav_for("C"))
    row = {
        "id": "C",
        "status": "ok",
        "wav": "wavs/C.wav",
        "finish_reason": "stop",
        "completion_tokens": 10,
        "sample_rate": 16000,
        "duration_s": 0.1,
        "elapsed_s": 0.0,
        "error_kind": None,
        "attempts": 1,
        "error": None,
    }
    with open(run_dir / "results.jsonl", "ab") as f:
        f.write(json.dumps(row, ensure_ascii=False).encode("utf-8"))

    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("C")], synth)
    assert synth.calls == []
    assert counts.n_ok == 2
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["A", "C"]


def test_request_rows_have_the_documented_schema(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth())
    (row,) = read_rows(run_dir / "requests.jsonl")
    assert set(row) == {"id", "text", "references", "previous_takes", "sampling", "meta"}
    assert set(row["references"][0]) == {"audio_path", "text"}
    assert row["sampling"] == asdict(SamplingParams())
    assert set(row["meta"]) == {"dataset", "ability", "gt_wav", "cer_text"}
    (result,) = read_rows(run_dir / "results.jsonl")
    assert {"error_kind", "attempts"} <= set(result)


def test_concurrent_run_writes_every_row_exactly_once(tmp_path):
    run_dir = tmp_path / "run"
    items = [item(f"U{i}") for i in range(8)]
    counts = run(run_dir, items, FakeSynth(), concurrency=4)
    assert (counts.n_total, counts.n_ok) == (8, 8)
    rows = read_rows(run_dir / "results.jsonl")
    assert sorted(r["id"] for r in rows) == sorted(f"U{i}" for i in range(8))


def test_duplicate_ids_are_rejected_before_anything_is_written(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="duplicate"):
        run(run_dir, [item("A"), item("A")], FakeSynth())
    assert not run_dir.exists()


def test_transient_write_failure_is_retried_and_nothing_is_lost(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.append_result
    state = {"failed": False}

    def flaky(self, row):
        if row["id"] == "B" and not state["failed"]:
            state["failed"] = True
            raise PermissionError("locked (test)")
        return original(self, row)

    monkeypatch.setattr(RunDir, "append_result", flaky)
    counts = run(run_dir, [item("A"), item("B"), item("C")], FakeSynth())
    assert (counts.n_ok, counts.n_failed) == (3, 0)
    rows = read_rows(run_dir / "results.jsonl")
    assert sorted(r["id"] for r in rows) == ["A", "B", "C"]


def test_persistent_write_failure_keeps_the_other_finished_results(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.append_result

    def broken_for_b(self, row):
        if row["id"] == "B":
            raise OSError("disk full (test)")
        return original(self, row)

    monkeypatch.setattr(RunDir, "append_result", broken_for_b)
    with pytest.raises(OSError, match="disk full"):
        run(run_dir, [item("A"), item("B"), item("C")], FakeSynth())
    assert not (run_dir / "run.lock").exists()
    assert latest(run_dir)["A"]["status"] == "ok"

    monkeypatch.setattr(RunDir, "append_result", original)
    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert "A" not in synth.calls and "B" in synth.calls
    assert (counts.n_ok, counts.n_failed) == (3, 0)


def test_keyboard_interrupt_keeps_the_results_already_finished(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.append_result
    state = {"interrupted": False}

    def interrupt_on_b(self, row):
        if row["id"] == "B" and not state["interrupted"]:
            state["interrupted"] = True
            raise KeyboardInterrupt
        return original(self, row)

    monkeypatch.setattr(RunDir, "append_result", interrupt_on_b)
    with pytest.raises(KeyboardInterrupt):
        run(run_dir, [item("A"), item("B"), item("C")], FakeSynth())
    monkeypatch.setattr(RunDir, "append_result", original)

    ok_ids = {r["id"] for r in read_rows(run_dir / "results.jsonl") if r["status"] == "ok"}
    assert {"A", "B"} <= ok_ids
    assert not (run_dir / "run.lock").exists()

    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert "A" not in synth.calls and "B" not in synth.calls
    assert (counts.n_ok, counts.n_failed) == (3, 0)


def test_keyboard_interrupt_inside_a_request_is_not_recorded_as_an_error(tmp_path):
    run_dir = tmp_path / "run"

    class InterruptedRequest(FakeSynth):
        def synthesize(self, request):
            if request.id == "B":
                raise KeyboardInterrupt
            return super().synthesize(request)

    with pytest.raises(KeyboardInterrupt):
        run(run_dir, [item("A"), item("B"), item("C")], InterruptedRequest())
    rows = latest(run_dir)
    assert rows["A"]["status"] == "ok"
    assert "B" not in rows  # 没有记成错误：默认续跑会跳过 server_or_unknown，所以 B 必须没有行
    assert not (run_dir / "run.lock").exists()

    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert "B" in synth.calls and "A" not in synth.calls
    assert (counts.n_ok, counts.n_failed) == (3, 0)


def test_a_run_dir_locked_by_another_writer_is_refused_and_untouched(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.lock").write_text("pid=4242\n", encoding="utf-8")
    with pytest.raises(RunLockedError, match="run.lock"):
        run(run_dir, [item("A")], FakeSynth())
    assert [p.name for p in run_dir.iterdir()] == ["run.lock"]

    (run_dir / "run.lock").unlink()  # 确认没有别的进程在跑后手动删
    counts = run(run_dir, [item("A")], FakeSynth())
    assert counts.n_ok == 1
    assert not (run_dir / "run.lock").exists()


def test_a_second_writer_is_refused_while_the_first_is_running(tmp_path):
    run_dir = tmp_path / "run"
    started, release = threading.Event(), threading.Event()

    class SlowSynth(FakeSynth):
        def synthesize(self, request):
            started.set()
            release.wait(30)
            return super().synthesize(request)

    thread = threading.Thread(target=run, args=(run_dir, [item("A")], SlowSynth()))
    thread.start()
    try:
        assert started.wait(30)
        with pytest.raises(RunLockedError):
            run(run_dir, [item("A")], FakeSynth())
    finally:
        release.set()
        thread.join(60)
    assert [r["id"] for r in read_rows(run_dir / "results.jsonl")] == ["A"]
    assert not (run_dir / "run.lock").exists()


def test_an_unready_backend_is_refused_before_anything_is_written(tmp_path):
    run_dir = tmp_path / "run"
    synth = FakeSynth(ready_error=BackendNotReadyError("teacher is not ready (test)"))
    with pytest.raises(BackendNotReadyError):
        run(run_dir, [item("A")], synth)
    assert not (run_dir / "run.json").exists()
    assert not (run_dir / "requests.jsonl").exists()
    assert not (run_dir / "run.lock").exists()


def test_readiness_is_not_checked_when_there_is_nothing_to_run(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth())
    counts = run(run_dir, [item("A")], FakeSynth(ready_error=BackendNotReadyError("down")))
    assert counts.n_ok == 1


def test_not_started_attempts_accumulate_across_resumes(tmp_path):
    wav_path = tmp_path / "prompt.wav"
    wav_path.write_bytes(make_wav_bytes(tag=2))
    run_dir = tmp_path / "run"
    items = [
        EvalItem(
            request=TTSRequest(id="A", text="text of A",
                               references=(Clip(audio_path=wav_path, text="提示"),)),
            meta={"dataset": "test-zh", "ability": "voice_cloning", "gt_wav": None,
                  "cer_text": "text of A"},
        )
    ]
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    no_sleep = lambda seconds: None  # noqa: E731

    with FakeTeacher(lambda i, b: Reply(503, {}, b"busy"), port=port) as busy:
        synth = TeacherHTTPSynthesizer(busy.url, timeout=5, retries=1, backoff_s=0.0, sleep=no_sleep)
        first = run_generation(items, synth, run_dir, dataset="test-zh",
                               sampling=SamplingParams(), url=url, model_tag="m1")
    assert first.n_failed == 1
    row = latest(run_dir)["A"]
    assert row["error_kind"] == "not_started" and row["attempts"] == 2

    with FakeTeacher(port=port) as healthy:
        synth = TeacherHTTPSynthesizer(healthy.url, timeout=5, retries=1, backoff_s=0.0, sleep=no_sleep)
        second = run_generation(items, synth, run_dir, dataset="test-zh",
                                sampling=SamplingParams(), url=url, model_tag="m1")
    assert second.n_ok == 1
    row = latest(run_dir)["A"]
    assert row["status"] == "ok" and row["attempts"] == 3


class GatedSynth(FakeSynth):
    """gates 里的 id 要等对应的 Event 放行才返回，用来模拟在途的请求。"""

    def __init__(self, gates: dict[str, threading.Event], **kwargs) -> None:
        super().__init__(**kwargs)
        self.gates = gates
        self.entered = {gid: threading.Event() for gid in gates}  # 请求已经真的发出去、在途了

    def synthesize(self, request: TTSRequest) -> TTSResult:
        gate = self.gates.get(request.id)
        if gate is not None:
            self.entered[request.id].set()
            gate.wait(30)
        return super().synthesize(request)


def release_later(gate: threading.Event, seconds: float = 0.3) -> threading.Timer:
    timer = threading.Timer(seconds, gate.set)
    timer.start()
    return timer


@pytest.mark.parametrize("behaviour", ["server", "not_started", "reject"])
def test_five_consecutive_errors_of_any_kind_stop_the_run(tmp_path, behaviour):
    run_dir = tmp_path / "run"
    ids = list("ABCDEFGH")
    synth = FakeSynth({x: [behaviour] for x in "ABCDE"})
    counts = run(run_dir, [item(x) for x in ids], synth, concurrency=1)
    assert synth.calls == list("ABCDE")  # 第 5 条之后不再发请求
    assert counts.stopped is not None and "5 consecutive errors" in counts.stopped
    assert set(latest(run_dir)) == set("ABCDE")  # F、G、H 没有结果行，续跑时会跑
    assert (counts.n_total, counts.n_ok, counts.n_failed) == (8, 0, 8)


def test_a_success_resets_the_error_streak(tmp_path):
    run_dir = tmp_path / "run"
    ids = list("ABCDEFGHI")
    synth = FakeSynth({x: ["server"] for x in "ABCDFGHI"})  # E 是成功
    counts = run(run_dir, [item(x) for x in ids], synth, concurrency=1)
    assert synth.calls == ids
    assert counts.stopped is None
    assert (counts.n_ok, counts.n_failed) == (1, 8)


def test_with_concurrency_the_breaker_sends_only_what_was_already_in_flight(tmp_path):
    run_dir = tmp_path / "run"
    ids = [f"U{i:02d}" for i in range(20)]
    synth = FakeSynth({x: ["server"] for x in ids})
    counts = run(run_dir, [item(x) for x in ids], synth, concurrency=3)
    assert counts.stopped is not None
    assert 5 <= len(synth.calls) <= 7  # 5 条连续失败，加上并发窗口里已经在途的
    assert set(latest(run_dir)) == set(synth.calls)  # 没发出去的没有结果行


def test_interrupt_while_a_request_is_in_flight_sends_nothing_more(tmp_path, monkeypatch):
    import d3eval.runner as runner_module

    run_dir = tmp_path / "run"
    gate = threading.Event()
    synth = GatedSynth({"B": gate})
    waits = {"n": 0}

    def interrupting_wait(*args, **kwargs):
        waits["n"] += 1
        if waits["n"] == 2:  # 第二次等待时 B 已经在跑了：这时按了 Ctrl+C
            assert synth.entered["B"].wait(10)
            raise KeyboardInterrupt
        return futures_wait(*args, **kwargs)

    monkeypatch.setattr(runner_module, "wait", interrupting_wait, raising=False)
    timer = release_later(gate)
    try:
        with pytest.raises(KeyboardInterrupt):
            run(run_dir, [item("A"), item("B"), item("C"), item("D")], synth, concurrency=1)
    finally:
        timer.cancel()
    assert synth.calls == ["A", "B"]  # C、D 从没被发出去
    rows = latest(run_dir)
    assert rows["A"]["status"] == "ok" and rows["B"]["status"] == "ok"  # 在途的那条等它返回并写下
    assert "C" not in rows and "D" not in rows
    assert not (run_dir / "run.lock").exists()


def test_a_persistent_write_failure_sends_nothing_more(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    gate = threading.Event()
    synth = GatedSynth({"B": gate})
    original = RunDir.append_result

    def broken_for_a(self, row):
        if row["id"] == "A":
            assert synth.entered["B"].wait(10)  # B 已经在跑，写 A 的结果时失败
            raise OSError("disk full (test)")
        return original(self, row)

    monkeypatch.setattr(RunDir, "append_result", broken_for_a)
    timer = release_later(gate)
    try:
        with pytest.raises(OSError, match="disk full"):
            run(run_dir, [item("A"), item("B"), item("C"), item("D")], synth, concurrency=2)
    finally:
        timer.cancel()
    assert set(synth.calls) == {"A", "B"}  # C、D 从没被发出去
    rows = latest(run_dir)
    assert rows["B"]["status"] == "ok" and "A" not in rows
    assert not (run_dir / "run.lock").exists()


def test_a_lock_whose_content_cannot_be_written_is_removed_before_the_error(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"

    def broken_fdopen(*args, **kwargs):
        raise OSError("disk full (test)")

    monkeypatch.setattr(os, "fdopen", broken_fdopen)
    with pytest.raises(OSError, match="disk full"):
        run(run_dir, [item("A")], FakeSynth())
    monkeypatch.undo()
    assert not (run_dir / "run.lock").exists()  # 不用手动删，下一次直接能跑
    counts = run(run_dir, [item("A")], FakeSynth())
    assert counts.n_ok == 1


def test_a_wav_that_cannot_be_written_is_local_io_and_resume_regenerates_it(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.write_wav

    def broken_for_b(self, item_id, data):
        if item_id == "B":
            raise OSError("disk full (test)")
        return original(self, item_id, data)

    monkeypatch.setattr(RunDir, "write_wav", broken_for_b)
    counts = run(run_dir, [item("A"), item("B"), item("C")], FakeSynth())
    assert (counts.n_ok, counts.n_failed) == (2, 1)
    row = latest(run_dir)["B"]
    assert row["status"] == "error" and row["error_kind"] == "local_io"
    assert row["attempts"] == 1  # 生成成功了一次，写文件失败
    assert "disk full" in row["error"]

    monkeypatch.setattr(RunDir, "write_wav", original)
    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B"), item("C")], synth)
    assert synth.calls == ["B"]  # 默认续跑会重跑 local_io
    assert (counts.n_ok, counts.n_failed) == (3, 0)
    assert latest(run_dir)["B"]["attempts"] == 2


def test_a_transient_wav_write_failure_is_retried_without_regenerating(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = RunDir.write_wav
    state = {"failed": False}

    def flaky(self, item_id, data):
        if item_id == "B" and not state["failed"]:
            state["failed"] = True
            raise OSError("locked (test)")
        return original(self, item_id, data)

    monkeypatch.setattr(RunDir, "write_wav", flaky)
    synth = FakeSynth()
    counts = run(run_dir, [item("A"), item("B")], synth)
    assert (counts.n_ok, counts.n_failed) == (2, 0)
    assert synth.calls == ["A", "B"]  # 写文件重试，不重新生成
    assert latest(run_dir)["B"]["attempts"] == 1


def test_the_backend_identity_from_health_is_recorded_in_run_json(tmp_path):
    run_dir = tmp_path / "run"
    identity = {"checkpoint": "ckpt-v2", "checkpoint_revision": "abc123"}
    run(run_dir, [item("A")], FakeSynth(identity=identity))
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["backend_identity"] == identity


def test_resume_refuses_a_different_backend_identity_before_writing(tmp_path):
    run_dir = tmp_path / "run"
    run(run_dir, [item("A")], FakeSynth(identity={"checkpoint": "ckpt-v2"}))
    names = ("run.json", "requests.jsonl", "results.jsonl")
    before = [(run_dir / name).read_bytes() for name in names]
    with pytest.raises(RunMismatchError, match="backend_identity"):
        run(run_dir, [item("A"), item("B")], FakeSynth(identity={"checkpoint": "ckpt-v3"}))
    assert [(run_dir / name).read_bytes() for name in names] == before


def test_a_lock_whose_write_fails_after_the_file_is_open_is_removed_too(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"

    class FailingHandle:
        def __init__(self, fd, *args, **kwargs):
            os.close(fd)

        def write(self, text):
            raise OSError("disk full (test)")

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr(os, "fdopen", FailingHandle)
    with pytest.raises(OSError, match="disk full"):
        run(run_dir, [item("A")], FakeSynth())
    monkeypatch.undo()
    assert not (run_dir / "run.lock").exists()
    assert run(run_dir, [item("A")], FakeSynth()).n_ok == 1


def test_a_second_interrupt_while_draining_writes_nothing_for_the_in_flight_request(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    gate = threading.Event()
    synth = GatedSynth({"B": gate})
    original = RunDir.append_result

    def interrupted_for_a(self, row):
        if row["id"] == "A":
            raise KeyboardInterrupt  # 写 A 时按了 Ctrl+C；收尾时写 A 又来一次：第二次
        return original(self, row)

    monkeypatch.setattr(RunDir, "append_result", interrupted_for_a)
    timer = release_later(gate, seconds=0.5)
    try:
        with pytest.raises(KeyboardInterrupt):
            run(run_dir, [item("A"), item("B"), item("C")], synth, concurrency=2)
    finally:
        timer.cancel()
    assert set(synth.calls) == {"A", "B"}  # C 没有被发出去
    results = run_dir / "results.jsonl"
    rows = read_rows(results) if results.exists() else []
    assert rows == []  # 第二次中断后，在途的 B 的结果不写入（没有结果行，续跑会重跑它）
    assert not (run_dir / "run.lock").exists()

"""打分端（score_run / CLI）的外部行为：运行目录 → scores/*.jsonl、summary.json、打印的计数。

模型用假的 loader 替代，不 import torch，也不加载任何权重。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from d3eval import gpu, score
from d3eval.gpu import A100_UUID, V100_UUID
from d3eval.runfiles import RunDir, append_jsonl
from tests.support import make_empty_wav_bytes, make_wav_bytes

SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}


def ok_row(uid: str) -> dict:
    return {
        "id": uid,
        "status": "ok",
        "wav": f"wavs/{uid}.wav",
        "finish_reason": None,
        "completion_tokens": None,
        "sample_rate": 16000,
        "duration_s": 0.1,
        "elapsed_s": 0.01,
        "error_kind": None,
        "attempts": 1,
        "error": None,
    }


def error_row(uid: str) -> dict:
    return {
        "id": uid,
        "status": "error",
        "wav": None,
        "finish_reason": None,
        "completion_tokens": None,
        "sample_rate": None,
        "duration_s": None,
        "elapsed_s": 0.01,
        "error_kind": "server_or_unknown",
        "attempts": 1,
        "error": "read timeout",
    }


def write_prompt(root: Path, uid: str, kind: str) -> Path:
    prompt = root / "prompts" / f"{uid}.wav"
    prompt.parent.mkdir(parents=True, exist_ok=True)
    if kind == "ok":
        prompt.write_bytes(make_wav_bytes(tag=7))
    elif kind == "empty":
        prompt.write_bytes(make_empty_wav_bytes())
    elif kind == "garbage":
        prompt.write_bytes(b"not audio at all")
    # "missing": the reference is listed in requests.jsonl but no file is written
    return prompt


def make_run(root: Path, specs: list[dict]) -> Path:
    """spec 字段：
    id；cer_text（默认「你好」）；
    prompt：ok | empty | garbage | missing | none（默认 ok；none = 没有参考音频）；
    status：ok | error | none（没有结果行，默认 ok）；
    wav：status 为 ok 时 wav 是否在盘上（默认 True）；
    audio：wav 的内容，ok | empty（0 帧）| short（50 ms，低于下限）| garbage（读不出）（默认 ok）。
    """
    run = root / "run"
    rd = RunDir(run)
    rd.write_run(
        {
            "backend": "ground-truth",
            "backend_url": None,
            "model_tag": None,
            "dataset": "test-zh",
            "sampling": SAMPLING,
            "created_at": "2026-11-27T00:00:00+00:00",
            "git_commit": None,
        }
    )
    request_rows = []
    for spec in specs:
        uid = spec["id"]
        references = []
        prompt_kind = spec.get("prompt", "ok")
        if prompt_kind != "none":
            prompt = write_prompt(root, uid, prompt_kind)
            references.append({"audio_path": prompt.as_posix(), "text": "提示"})
        request_rows.append(
            {
                "id": uid,
                "text": spec.get("cer_text", "你好"),
                "references": references,
                "previous_takes": [],
                "sampling": SAMPLING,
                "meta": {
                    "dataset": "test-zh",
                    "ability": "voice_cloning",
                    "gt_wav": None,
                    "cer_text": spec.get("cer_text", "你好"),
                },
            }
        )
    rd.append_requests(request_rows)
    for spec in specs:
        uid = spec["id"]
        status = spec.get("status", "ok")
        if status == "ok":
            rd.append_result(ok_row(uid))
            if spec.get("wav", True):
                audio = {
                    "ok": make_wav_bytes(tag=3),
                    "empty": make_empty_wav_bytes(),
                    "short": make_wav_bytes(tag=3, n_samples=1200, sample_rate=24000),  # 50 ms, below the minimum
                    "garbage": b"not audio at all",
                }[spec.get("audio", "ok")]
                rd.write_wav(uid, audio)
        elif status == "error":
            rd.append_result(error_row(uid))
    return run


class Recorder:
    """假模型：记录调用顺序，分数由测试给的函数决定。"""

    def __init__(self, cer=lambda uid: 0.1, sim=lambda uid: 0.8, utmos=lambda uid: 3.0):
        self.calls: list[tuple] = []
        self.cer_value, self.sim_value, self.utmos_value = cer, sim, utmos

    def loaders(self) -> dict:
        def make(name, build):
            def load():
                self.calls.append(("load", name))
                return build()

            return load

        return {
            "cer": make("cer", lambda: FakeCer(self)),
            "sim": make("sim", lambda: FakeSim(self)),
            "utmos": make("utmos", lambda: FakeUtmos(self)),
        }

    def ids_called(self, name: str) -> list[str]:
        return [c[1] for c in self.calls if c[0] == name]


class FakeCer:
    def __init__(self, rec: Recorder):
        self.rec = rec

    def score(self, wav: Path, cer_text: str) -> dict:
        self.rec.calls.append(("cer", wav.stem, cer_text))
        return {
            "cer": self.rec.cer_value(wav.stem),
            "ref_norm": "x",
            "hyp_text": "x",
            "hyp_norm": "x",
            "ins": 0,
            "del": 0,
            "sub": 0,
            "ref_len": 2,
            "timestamps": None,
            "empty_audio": False,
        }

    def close(self) -> None:
        self.rec.calls.append(("close", "cer"))


class FakeSim:
    def __init__(self, rec: Recorder):
        self.rec = rec

    def score(self, gen: Path, prompt: Path) -> float:
        self.rec.calls.append(("sim", gen.stem))
        return self.rec.sim_value(gen.stem)

    def close(self) -> None:
        self.rec.calls.append(("close", "sim"))


class FakeUtmos:
    def __init__(self, rec: Recorder):
        self.rec = rec

    def score(self, wav: Path) -> float:
        self.rec.calls.append(("utmos", wav.stem))
        return self.rec.utmos_value(wav.stem)

    def close(self) -> None:
        self.rec.calls.append(("close", "utmos"))


def read_summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


def read_scores(run: Path, metric: str) -> list[dict]:
    path = run / "scores" / f"{metric}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_counts_generation_failures_and_prints_scored_fraction(tmp_path):
    run = make_run(
        tmp_path,
        [
            {"id": "a"},
            {"id": "b"},
            {"id": "c", "status": "error"},
            {"id": "d", "wav": False},  # ok row, but the wav is not on disk
            {"id": "e", "status": "none"},  # no result line at all
        ],
    )
    lines: list[str] = []
    rec = Recorder()
    summary = score.score_run(run, ["utmos"], loaders=rec.loaders(), out=lines.append)

    assert (summary["n_total"], summary["n_ok"], summary["n_failed"]) == (5, 2, 3)
    assert summary["n_items_scored"] == 2
    assert summary["n_scored"]["utmos"] == 2
    assert any("scored 2 / total 5" in line for line in lines)
    failure_text = "\n".join(lines)
    for uid in ["c", "d", "e"]:
        assert uid in failure_text
    assert rec.ids_called("utmos") == ["a", "b"]


def test_latest_result_row_per_id_decides_ok(tmp_path):
    run = make_run(tmp_path, [{"id": "a", "status": "none"}])
    rd = RunDir(run)
    rd.append_result(error_row("a"))
    rd.append_result(ok_row("a"))
    rd.write_wav("a", make_wav_bytes(tag=3))

    summary = score.score_run(run, ["utmos"], loaders=Recorder().loaders(), out=lambda _: None)
    assert (summary["n_ok"], summary["n_failed"]) == (1, 0)


def test_resume_skips_scored_ids_and_loads_nothing_when_done(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    first = Recorder()
    score.score_run(run, ["cer", "sim", "utmos"], loaders=first.loaders(), out=lambda _: None)
    before = read_summary(run)

    second = Recorder()
    after = score.score_run(run, ["cer", "sim", "utmos"], loaders=second.loaders(), out=lambda _: None)

    assert second.calls == []  # nothing pending: no model is loaded at all
    assert after == before
    assert len(read_scores(run, "cer")) == 2


def test_each_model_is_loaded_scored_and_closed_before_the_next(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    rec = Recorder()
    score.score_run(run, ["cer", "sim", "utmos"], loaders=rec.loaders(), out=lambda _: None)

    assert [c for c in rec.calls if c[0] in ("load", "close")] == [
        ("load", "cer"), ("close", "cer"),
        ("load", "sim"), ("close", "sim"),
        ("load", "utmos"), ("close", "utmos"),
    ]
    cer_block = rec.calls[rec.calls.index(("load", "cer")) : rec.calls.index(("close", "cer"))]
    assert {c[0] for c in cer_block} == {"load", "cer"}


def test_sim_skips_items_without_reference_and_counts_missing_prompt(tmp_path):
    run = make_run(
        tmp_path,
        [{"id": "a"}, {"id": "b", "prompt": "none"}, {"id": "c", "prompt": "missing"}],
    )
    lines: list[str] = []
    rec = Recorder()
    summary = score.score_run(run, ["sim"], loaders=rec.loaders(), out=lines.append)

    assert rec.ids_called("sim") == ["a"]
    assert summary["skipped"]["sim_no_reference"] == 1
    assert summary["skipped"]["sim_reference_missing"] == 1
    assert summary["n_scored"]["sim"] == 1
    assert summary["n_items_scored"] == 1
    assert any("scored 1 / total 3" in line for line in lines)


def test_prompt_states_are_counted_separately(tmp_path):
    run = make_run(
        tmp_path,
        [
            {"id": "a"},
            {"id": "b", "prompt": "garbage"},
            {"id": "c", "prompt": "empty"},
            {"id": "d", "prompt": "missing"},
        ],
    )
    rec = Recorder()
    summary = score.score_run(run, ["sim"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("sim") == ["a"]
    assert summary["skipped"]["sim_reference_unreadable"] == 1
    assert summary["skipped"]["sim_reference_empty"] == 1
    assert summary["skipped"]["sim_reference_missing"] == 1
    assert summary["skipped"]["sim_no_reference"] == 0
    assert summary["n_items_scored"] == 1


def test_limit_restricts_work_and_leaves_n_total_alone(tmp_path):
    run = make_run(tmp_path, [{"id": uid} for uid in "abcde"])
    rec = Recorder()
    lines: list[str] = []
    summary = score.score_run(run, ["utmos"], loaders=rec.loaders(), limit=2, out=lines.append)

    assert rec.ids_called("utmos") == ["a", "b"]
    assert (summary["n_total"], summary["n_ok"], summary["n_scored"]["utmos"]) == (5, 5, 2)
    assert any("scored 2 / total 5" in line for line in lines)

    later = Recorder()
    score.score_run(run, ["utmos"], loaders=later.loaders(), out=lambda _: None)
    assert later.ids_called("utmos") == ["c", "d", "e"]  # the first two are not scored again


def test_cer_summary_is_percent_mean_and_counts_over_half(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    rec = Recorder(cer=lambda uid: {"a": 0.1, "b": 0.6}[uid])
    summary = score.score_run(run, ["cer"], loaders=rec.loaders(), out=lambda _: None)

    assert summary["cer_mean"] == 35.0
    assert summary["cer_n_over_50pct"] == 1  # strictly greater than 0.5, as average_wer.py does


def test_empty_cer_reference_is_counted_not_scored(tmp_path):
    run = make_run(tmp_path, [{"id": "a", "cer_text": "。"}, {"id": "b"}])
    rec = Recorder()
    summary = score.score_run(run, ["cer"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("cer") == ["b"]
    assert summary["skipped"]["cer_empty_reference"] == 1
    assert summary["n_items_scored"] == 1


def test_tag_only_reference_is_an_empty_reference(tmp_path):
    run = make_run(tmp_path, [{"id": "a", "cer_text": "[laughs]"}, {"id": "b"}])
    rec = Recorder()
    summary = score.score_run(run, ["cer"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("cer") == ["b"]
    assert summary["skipped"]["cer_empty_reference"] == 1


@pytest.mark.parametrize("audio", ["empty", "short"])
def test_empty_or_too_short_audio_gets_a_cer_row_but_no_sim_or_utmos(tmp_path, audio):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b", "audio": audio}])
    rec = Recorder()
    lines: list[str] = []
    summary = score.score_run(run, ["cer", "sim", "utmos"], loaders=rec.loaders(), out=lines.append)

    assert rec.ids_called("cer") == ["a", "b"]  # the recognizer's contract decides what an empty clip scores
    assert rec.ids_called("sim") == ["a"]
    assert rec.ids_called("utmos") == ["a"]
    assert summary["n_empty_audio"] == 1
    assert summary["skipped"]["sim_empty_audio"] == 1
    assert summary["skipped"]["utmos_empty_audio"] == 1
    assert summary["n_items_scored"] == 1
    assert summary["n_failed"] == 0
    assert any("scored 1 / total 2" in line for line in lines)


def test_unreadable_audio_is_counted_apart_from_generation_failures(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b", "audio": "garbage"}])
    rec = Recorder()
    lines: list[str] = []
    summary = score.score_run(run, ["cer", "sim", "utmos"], loaders=rec.loaders(), out=lines.append)

    for name in ("cer", "sim", "utmos"):
        assert "b" not in rec.ids_called(name)
    assert (summary["n_total"], summary["n_ok"], summary["n_failed"]) == (2, 2, 0)
    assert summary["n_unreadable_audio"] == 1
    assert "unreadable_audio" not in summary["skipped"]  # per item, not per metric
    assert summary["n_items_scored"] == 1
    assert any(line.strip().startswith("unreadable audio b") for line in lines)
    assert any("scored 1 / total 2" in line for line in lines)


def test_sim_and_utmos_means_and_rows_carry_elapsed_time(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    rec = Recorder(sim=lambda uid: {"a": 0.8, "b": 0.6}[uid], utmos=lambda uid: {"a": 3.0, "b": 4.0}[uid])
    summary = score.score_run(run, ["sim", "utmos"], loaders=rec.loaders(), out=lambda _: None)

    assert summary["sim_mean"] == 0.7
    assert summary["utmos_mean"] == 3.5
    for row in read_scores(run, "utmos"):
        assert set(row) >= {"id", "utmos", "elapsed_s"}
        assert row["elapsed_s"] >= 0


def test_run_without_run_json_is_refused(tmp_path):
    empty = tmp_path / "not-a-run"
    empty.mkdir()
    lines: list[str] = []
    assert score.main([str(empty), "--metrics", "utmos"], loaders=Recorder().loaders(), out=lines.append) == 2


def test_cpu_mode_hides_gpus_with_a_value_windows_keeps(monkeypatch):
    # On Windows, assigning "" to an environment variable deletes it, so CUDA would still see every card.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"  # the shell's default proxy
    score._prepare_process("cpu", 8)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert "HTTPS_PROXY" not in os.environ and "https_proxy" not in os.environ
    # NO_PROXY=* too: without it, libraries that read the environment fall back to the registry proxy
    assert os.environ["NO_PROXY"] == "*" and os.environ["no_proxy"] == "*"


def test_threads_above_eight_are_refused():
    with pytest.raises(SystemExit) as exc:
        score.main(["run", "--threads", "9"], loaders=Recorder().loaders(), out=lambda _: None)
    assert exc.value.code == 2


def test_cuda_pins_the_default_a100_when_the_caller_set_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(gpu.GPU_UUID_ENV, raising=False)
    run = make_run(tmp_path, [{"id": "a"}])
    probed = []
    code = score.main(
        [str(run), "--device", "cuda"],
        loaders=Recorder().loaders(),
        out=lambda _: None,
        gpu_probe=lambda dev, need: probed.append((dev.name, need)),
    )
    assert code == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == A100_UUID  # 默认 A100；monkeypatch 会还原
    assert probed == [("A100", 8 * 2**30)]  # 默认三个指标，含 sim：所需 8 GiB（不含 2 GiB 余量）
    assert not Path(os.environ["D3_A100_LOCK"]).exists()  # 用完放掉自己写的那一行


def test_cuda_refuses_a_caller_card_that_is_not_the_chosen_one(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", V100_UUID)
    run = make_run(tmp_path, [{"id": "a"}])
    msgs = []
    code = score.main([str(run), "--device", "cuda"], loaders=Recorder().loaders(), out=msgs.append, gpu_probe=lambda d, n: None)
    assert code == 5
    assert any("must be exactly" in m for m in msgs)
    assert not (run / "summary.json").exists()


def test_a_card_that_fails_the_probe_exits_5_and_leaves_the_old_summary_alone(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}])
    (run / "summary.json").write_text('{"keep": true}', encoding="utf-8")

    def lost(dev, need):
        raise gpu.GpuError("device cuda: GPU is lost")

    msgs = []
    assert score.main([str(run), "--device", "cuda"], loaders=Recorder().loaders(), out=msgs.append, gpu_probe=lost) == 5
    assert json.loads((run / "summary.json").read_text(encoding="utf-8")) == {"keep": True}
    assert any("GPU is lost" in m for m in msgs)


def test_an_unknown_gpu_uuid_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}])
    with pytest.raises(SystemExit) as exc:
        score.main(
            [str(run), "--device", "cuda", "--gpu-uuid", "GPU-deadbeef"],
            loaders=Recorder().loaders(),
            out=lambda _: None,
            gpu_probe=lambda d, n: None,
        )
    assert exc.value.code == 2


def test_cuda_waits_on_the_chosen_cards_lock_and_exits_4_when_it_is_held(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    lock = Path(os.environ["D3_A100_LOCK"])
    lock.write_text("d3-eval / 03 / teacher service (CER)\n", encoding="utf-8")
    run = make_run(tmp_path, [{"id": "a"}])
    msgs = []
    code = score.main(
        [str(run), "--device", "cuda", "--lock-timeout", "0.2"],
        loaders=Recorder().loaders(),
        out=msgs.append,
        gpu_probe=lambda d, n: None,
    )
    assert code == 4
    assert lock.read_text(encoding="utf-8") == "d3-eval / 03 / teacher service (CER)\n"  # 不抢，也不动别人的
    assert any("teacher service" in m for m in msgs)
    assert not (run / "summary.json").exists()


def test_lock_held_on_score_needs_the_whole_line(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    lock = Path(os.environ["D3_A100_LOCK"])
    held = "d3-eval / 03 / caller scoring (CER SIM UTMOS)"
    lock.write_text(held + "\n", encoding="utf-8")
    run = make_run(tmp_path, [{"id": "a"}])
    kwargs = dict(loaders=Recorder().loaders(), out=lambda _: None, gpu_probe=lambda d, n: None)
    assert score.main([str(run), "--device", "cuda", "--lock-held", "d3-eval / 03"], **kwargs) == 4  # 只有整行相同才算，前缀不算
    assert lock.read_text(encoding="utf-8") == held + "\n"
    assert score.main([str(run), "--device", "cuda", "--lock-held", held], **kwargs) == 0  # 整行一样：过了锁，不取不删
    assert lock.read_text(encoding="utf-8") == held + "\n"


def test_the_gpu_options_are_refused_on_the_cpu_path(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}])
    with pytest.raises(SystemExit) as exc:
        score.main([str(run), "--gpu-uuid", A100_UUID], loaders=Recorder().loaders(), out=lambda _: None)
    assert exc.value.code == 2


class DyingCer(FakeCer):
    """第二条起 CUDA 出错，错误信息是多行的：中途设备失败的样子。"""

    def score(self, wav: Path, cer_text: str) -> dict:
        if wav.stem != "a":
            raise RuntimeError("CUDA error: an illegal memory access was encountered\nsecond line of the message")
        return super().score(wav, cer_text)


def test_a_device_error_partway_through_exits_6_with_one_line_and_no_summary(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    rec = Recorder()
    loaders = rec.loaders()
    loaders["cer"] = lambda: DyingCer(rec)
    msgs: list[str] = []
    code = score.main(
        [str(run), "--device", "cuda", "--metrics", "cer"], loaders=loaders, out=msgs.append, gpu_probe=lambda d, n: None
    )
    assert code == 6  # 不是和「没打全」同码的 1
    assert not (run / "summary.json").exists()
    lines = [m for m in msgs if "device failed" in m]
    assert len(lines) == 1 and "\n" not in lines[0] and "illegal memory access" in lines[0]
    assert not Path(os.environ["D3_A100_LOCK"]).exists()  # 锁照常放掉


def test_an_error_that_is_not_a_device_error_still_propagates(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}])

    class Broken(FakeCer):
        def score(self, wav, cer_text):
            raise ValueError("odd")

    rec = Recorder()
    loaders = rec.loaders()
    loaders["cer"] = lambda: Broken(rec)
    with pytest.raises(ValueError, match="odd"):
        score.main(
            [str(run), "--device", "cuda", "--metrics", "cer"],
            loaders=loaders,
            out=lambda _: None,
            gpu_probe=lambda d, n: None,
        )


def test_an_empty_or_blank_lock_held_is_a_usage_error_and_the_lock_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}])
    lock = Path(os.environ["D3_A100_LOCK"])
    lock.write_text("", encoding="utf-8")  # 空锁文件不许和空的 --lock-held 相等
    for value in ("", "   "):
        with pytest.raises(SystemExit) as exc:
            score.main(
                [str(run), "--device", "cuda", "--lock-held", value],
                loaders=Recorder().loaders(),
                out=lambda _: None,
                gpu_probe=lambda d, n: None,
            )
        assert exc.value.code == 2
    assert lock.read_text(encoding="utf-8") == ""
    assert not (run / "summary.json").exists()


def test_an_empty_gpu_uuid_from_the_flag_or_the_env_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = make_run(tmp_path, [{"id": "a"}])
    kwargs = dict(loaders=Recorder().loaders(), out=lambda _: None, gpu_probe=lambda d, n: None)
    with pytest.raises(SystemExit) as exc:
        score.main([str(run), "--device", "cuda", "--gpu-uuid", ""], **kwargs)
    assert exc.value.code == 2
    monkeypatch.setenv(gpu.GPU_UUID_ENV, "")
    with pytest.raises(SystemExit) as exc:
        score.main([str(run), "--device", "cuda"], **kwargs)
    assert exc.value.code == 2


def test_cli_exit_code_zero_only_when_everything_requested_is_scored(tmp_path):
    complete = make_run(tmp_path / "complete", [{"id": "a"}, {"id": "b"}])
    assert score.main([str(complete), "--metrics", "cer,sim,utmos"], loaders=Recorder().loaders(), out=lambda _: None) == 0
    assert read_summary(complete)["n_items_scored"] == 2

    partial = make_run(tmp_path / "partial", [{"id": "a"}, {"id": "b", "status": "error"}])
    assert score.main([str(partial), "--metrics", "utmos"], loaders=Recorder().loaders(), out=lambda _: None) == 1


def rewrite_cer_text(run: Path, uid: str, text: str) -> None:
    """改 requests.jsonl 里一条的 meta.cer_text（整个文件写回）。"""
    path = run / "requests.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if row["id"] == uid:
            row["meta"]["cer_text"] = text
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


# 续跑按指纹：换了 wav、参考、cer_text 或打分版本，旧分都不再沿用


def test_replaced_wav_is_rescored_and_its_old_score_is_not_used(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    first = Recorder(utmos=lambda uid: {"a": 3.0, "b": 4.0}[uid])
    score.score_run(run, ["utmos"], loaders=first.loaders(), out=lambda _: None)

    RunDir(run).write_wav("a", make_wav_bytes(tag=9))  # same id, different audio
    second = Recorder(utmos=lambda uid: {"a": 1.0, "b": 4.0}[uid])
    summary = score.score_run(run, ["utmos"], loaders=second.loaders(), out=lambda _: None)

    assert second.ids_called("utmos") == ["a"]
    assert summary["utmos_mean"] == 2.5
    assert summary["utmos_n"] == 2


def test_wav_that_became_unreadable_loses_its_old_score_and_the_run_exits_1(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    first = Recorder(utmos=lambda uid: {"a": 3.0, "b": 5.0}[uid])
    score.score_run(run, ["utmos"], loaders=first.loaders(), out=lambda _: None)

    RunDir(run).write_wav("a", b"not audio any more")
    second = Recorder(utmos=lambda uid: 9.0)
    code = score.main([str(run), "--metrics", "utmos"], loaders=second.loaders(), out=lambda _: None)

    assert second.ids_called("utmos") == []  # a is unreadable now; b still has a current score
    summary = read_summary(run)
    assert summary["n_unreadable_audio"] == 1
    assert summary["utmos_n"] == 1
    assert summary["utmos_mean"] == 5.0  # a's old 3.0 is not in the mean
    assert code == 1


@pytest.mark.parametrize("change", ["prompt", "cer_text"])
def test_changed_reference_or_cer_text_triggers_a_rescore(tmp_path, change):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    score.score_run(run, ["cer", "sim"], loaders=Recorder().loaders(), out=lambda _: None)

    if change == "prompt":
        (tmp_path / "prompts" / "a.wav").write_bytes(make_wav_bytes(tag=11))
    else:
        rewrite_cer_text(run, "a", "另一句话")
    rec = Recorder()
    score.score_run(run, ["cer", "sim"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("cer") == ["a"]
    assert rec.ids_called("sim") == ["a"]


def test_a_new_scoring_version_rescores_everything(tmp_path, monkeypatch):
    run = make_run(tmp_path, [{"id": "a"}])
    score.score_run(run, ["utmos"], loaders=Recorder().loaders(), out=lambda _: None)

    monkeypatch.setattr(score, "SCORING_VERSION", "a-later-version")
    rec = Recorder()
    score.score_run(run, ["utmos"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("utmos") == ["a"]


def test_rows_written_without_fingerprints_are_not_trusted(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}])
    append_jsonl(run / "scores" / "utmos.jsonl", {"id": "a", "utmos": 9.9, "elapsed_s": 0.1})
    rec = Recorder(utmos=lambda uid: 2.0)
    summary = score.score_run(run, ["utmos"], loaders=rec.loaders(), out=lambda _: None)

    assert rec.ids_called("utmos") == ["a"]
    assert summary["utmos_mean"] == 2.0


def test_a_run_that_dies_midway_leaves_no_summary_behind(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    score.score_run(run, ["utmos"], loaders=Recorder().loaders(), out=lambda _: None)
    assert (run / "summary.json").exists()
    (run / "scores" / "utmos.jsonl").unlink()  # both items pending again

    calls = {"n": 0}

    def dies_on_second(uid):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("GPU fell over (test)")
        return 1.0

    with pytest.raises(RuntimeError, match="GPU fell over"):
        score.score_run(run, ["utmos"], loaders=Recorder(utmos=dies_on_second).loaders(), out=lambda _: None)
    assert not (run / "summary.json").exists()


# 分母：均值只除以已打分条数（并写明条数）；cer_mean_failed_as_100 只把生成失败、缺 wav、读不出按 100% 计，
# 参考为空和 --limit 没轮到的不进分母，各自计数


def test_cer_mean_states_its_denominator_and_failed_as_100_counts_failures(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}, {"id": "c", "status": "error"}])
    rec = Recorder(cer=lambda uid: {"a": 0.1, "b": 0.6}[uid])
    summary = score.score_run(run, ["cer"], loaders=rec.loaders(), out=lambda _: None)

    assert summary["cer_mean"] == 35.0
    assert summary["cer_n"] == 2
    assert summary["cer_missing"] == 1
    assert summary["cer_mean_failed_as_100"] == 56.667  # (0.1 + 0.6 + 1.0) / 3
    assert summary["cer_mean_failed_as_100_n"] == 3


def test_failed_as_100_counts_an_unreadable_item_as_a_full_error(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}])
    score.score_run(run, ["cer"], loaders=Recorder(cer=lambda uid: 0.0).loaders(), out=lambda _: None)

    RunDir(run).write_wav("b", b"junk")
    summary = score.score_run(run, ["cer"], loaders=Recorder().loaders(), out=lambda _: None)

    assert summary["cer_n"] == 1
    assert summary["cer_mean"] == 0.0
    assert summary["cer_mean_failed_as_100"] == 50.0  # (0.0 + 1.0) / 2
    assert summary["cer_mean_failed_as_100_n"] == 2


def test_sim_and_utmos_state_their_denominators_and_missing_counts(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b", "prompt": "none"}, {"id": "c", "status": "error"}])
    summary = score.score_run(run, ["sim", "utmos"], loaders=Recorder().loaders(), out=lambda _: None)

    assert (summary["sim_n"], summary["sim_missing"]) == (1, 2)
    assert (summary["utmos_n"], summary["utmos_missing"]) == (2, 1)


def test_failed_as_100_leaves_out_an_empty_reference_and_counts_it_on_its_own(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}, {"id": "c", "status": "error"}, {"id": "d", "status": "error"}])
    rewrite_cer_text(run, "b", "")  # normalizes to nothing: there is no reference to score against
    rewrite_cer_text(run, "d", "")  # empty reference beats failed generation: it is left out, not counted as 100%
    summary = score.score_run(run, ["cer"], loaders=Recorder(cer=lambda uid: 0.0).loaders(), out=lambda _: None)

    assert summary["cer_mean_failed_as_100"] == 50.0  # (a 0.0 + c failed 1.0) / 2
    assert summary["cer_mean_failed_as_100_n"] == 2
    assert summary["cer_failed_as_100_failures"] == 1
    assert summary["cer_failed_as_100_excluded_empty_reference"] == 2
    assert summary["cer_failed_as_100_excluded_not_reached"] == 0


def test_failed_as_100_leaves_out_what_the_limit_did_not_reach(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d", "status": "error"}])
    summary = score.score_run(
        run, ["cer"], loaders=Recorder(cer=lambda uid: 0.25).loaders(), limit=1, out=lambda _: None
    )

    # a is scored; b and c are readable with a reference but beyond the limit, so they leave the denominator;
    # d is a failed generation, which is not a matter of the limit and still counts as 100%
    assert summary["cer_mean_failed_as_100"] == 62.5  # (0.25 + 1.0) / 2
    assert summary["cer_mean_failed_as_100_n"] == 2
    assert summary["cer_failed_as_100_failures"] == 1
    assert summary["cer_failed_as_100_excluded_empty_reference"] == 0
    assert summary["cer_failed_as_100_excluded_not_reached"] == 2


def test_failed_as_100_is_none_when_cer_was_not_asked_for(tmp_path):
    run = make_run(tmp_path, [{"id": "a"}, {"id": "b", "status": "error"}])
    summary = score.score_run(run, ["utmos"], loaders=Recorder().loaders(), out=lambda _: None)

    assert summary["cer_mean_failed_as_100"] is None  # not 100.0: nothing was scored, so there is nothing to average
    assert summary["cer_mean_failed_as_100_n"] is None
    assert (summary["sim_mean"], summary["sim_n"], summary["sim_missing"]) == (None, None, None)

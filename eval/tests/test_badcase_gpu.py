"""--device cuda 和 GPU 锁（默认 A100，--gpu-uuid 换卡），以及检测器不可用时的 fail closed。全部不需要 GPU。
卡的选择和显存核对在 test_gpu_device.py。真模型的对比在 refqc-gpu 里，见 eval/README.md。

锁的规则（见 d3eval/gpu.py、d3eval/badcase/gpulock.py）：--device cuda 自己排队拿所选卡的锁；调用方已经持锁时用
--lock-held <锁文件里的整行>（整行相等，不按前缀放行），只核对不取不删。检测器起不来（不可用）时非 0 退出（5），一个字都不写，已有的分数原样保留。"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from d3eval.badcase import acoustic
from d3eval.badcase import cli as cli_module
from d3eval.badcase import gpulock
from d3eval.badcase.acoustic import UnavailableScorer, open_scorer
from d3eval.badcase.cli import main
from d3eval.gpu import A100_UUID, V100_UUID
from d3eval.speaker.embedder import UnavailableEmbedder
from tests.badcase_support import pyannote_style_oom
from tests.gpu_support import GIB, fake_torch
from tests.test_badcase_cli import build_run, load_records
from tests.test_badcase_speaker import _cli_run
from tests.test_speaker_analysis import Voices

CLEAN_VALUES = {
    "c50_mean_db": 50.0, "c50_min_db": 49.0, "snr_db": 40.0,
    "dnsmos_bak": 4.2, "dnsmos_sig": 3.5, "dnsmos_ovrl": 3.1, "speech_s": 1.0,
}


class FakeDetector:
    """一个能用的检测器：每条返回干净的分数。指纹和 Brouhaha 的不同，续跑时就会重算。"""

    fingerprint = "fake-detector-1"

    def score(self, wav_path) -> dict:
        return dict(CLEAN_VALUES)


def dead_pid() -> int:
    """一个已经结束的进程的 pid（这个 pid 此刻不在运行）。"""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


@pytest.fixture
def lock_file(tmp_path, monkeypatch):
    """默认卡（A100）的锁文件。"""
    path = tmp_path / "locks" / "a100.lock"
    monkeypatch.setenv("D3_A100_LOCK", str(path))
    return path


@pytest.fixture
def v100_lock_file(tmp_path, monkeypatch):
    path = tmp_path / "locks" / "v100.lock"
    monkeypatch.setenv("D3_V100_LOCK", str(path))
    return path


@pytest.fixture
def fake_detector(monkeypatch):
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())


@pytest.fixture
def no_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("D3_BROUHAHA_CKPT", str(tmp_path / "missing.ckpt"))


REAL_PROBE = cli_module._probe_card  # 开跑前的卡核对（真的）：要测它的时候换回来


@pytest.fixture(autouse=True)
def events(monkeypatch):
    """这个文件的测试换掉了检测器、不碰真卡：开跑前的核对默认放行，只记下要的显存。
    同一个列表也记下检测器被打开的顺序（核对、声学、说话人）。"""
    log = []
    monkeypatch.setattr(cli_module, "_probe_card", lambda card, need_bytes: log.append(("probe", need_bytes)))
    return log


@pytest.fixture
def real_probe(monkeypatch):
    """换回真的核对。先清掉 CUDA_VISIBLE_DEVICES（conftest 设成了 -1）；假 torch 由测试自己装进 sys.modules。"""
    monkeypatch.setattr(cli_module, "_probe_card", REAL_PROBE)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


class Tagged(Voices):
    """Voices，指纹换成 open_embedder 在卡上给的那样（带卡的标识）。"""

    def __init__(self, fingerprint):
        self.fingerprint = fingerprint


def speaker_on(events, fingerprint="test-voices"):
    """替身的 open_embedder：记下它被要的参数（有卡时是 device、gpu_uuid），返回一个能用的说话人模型。"""

    def opener(**kwargs):
        events.append(("speaker", kwargs))
        return Tagged(fingerprint)

    return opener


def outputs(run) -> tuple:
    """scores/badcase.jsonl 和 badcase_summary.json 的字节内容（没有就是 None）。"""
    records = run.scores_dir / "badcase.jsonl"
    summary = run.path / "badcase_summary.json"
    return (
        records.read_bytes() if records.exists() else None,
        summary.read_bytes() if summary.exists() else None,
    )


def test_an_unknown_device_is_a_programming_error_not_a_silent_cpu(tmp_path):
    with pytest.raises(ValueError, match="device"):
        open_scorer(ckpt=tmp_path / "missing.ckpt", device="mps")


def test_cuda_without_a_usable_detector_is_unavailable_not_cpu(tmp_path):
    scorer = open_scorer(ckpt=tmp_path / "missing.ckpt", device="cuda")
    assert isinstance(scorer, UnavailableScorer)


def stand_in_checkpoint(tmp_path, monkeypatch):
    """权重校验只看 sha1：放一个替身文件，把期望的 sha1 改成它的，这样流程能走到选卡（不 import torch）。"""
    ckpt = tmp_path / "best.ckpt"
    ckpt.write_bytes(b"stand-in: only the sha1 is checked before the card is picked")
    monkeypatch.setattr(acoustic, "CKPT_BLOB_SHA1", acoustic._blob_sha1(ckpt))
    return ckpt


def test_cuda_refuses_a_visible_card_that_is_not_the_chosen_one_before_loading_anything(tmp_path, monkeypatch):
    ckpt = stand_in_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", V100_UUID)  # 默认卡是 A100，这里钉的是 V100
    scorer = open_scorer(ckpt=ckpt, device="cuda")
    assert isinstance(scorer, UnavailableScorer)
    assert "must be exactly" in scorer.reason


def test_cuda_refuses_an_unknown_gpu_uuid_before_loading_anything(tmp_path, monkeypatch):
    ckpt = stand_in_checkpoint(tmp_path, monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    scorer = open_scorer(ckpt=ckpt, device="cuda", gpu_uuid="GPU-deadbeef")
    assert isinstance(scorer, UnavailableScorer)
    assert "not one of the known cards" in scorer.reason
    assert "CUDA_VISIBLE_DEVICES" not in os.environ  # 表外的 UUID 在动环境变量之前就被拒了


CUDA_ERROR = RuntimeError("CUDA error: an illegal memory access was encountered")


class OrtFail(Exception):
    """onnxruntime_pybind11_state.Fail 的替身：直接继承 Exception，不是 RuntimeError（1.20.1 实测）。"""


ORT_FAIL = OrtFail(
    "[ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. "
    "Name:'Conv_0' Status Message: CUDA failure 700: an illegal memory access was encountered ; GPU=0"
)


class DyingDetector:
    """前 healthy 条正常，之后像掉卡那样抛设备错误。换 fingerprint 让旧记录失效，强制重算。"""

    def __init__(self, healthy: int, error: Exception, fingerprint: str = "fake-detector-1"):
        self.left = healthy
        self.error = error
        self.fingerprint = fingerprint

    def score(self, wav_path) -> dict:
        if self.left == 0:
            raise self.error
        self.left -= 1
        return dict(CLEAN_VALUES)


class FailsOnceWithAnOrdinaryError(FakeDetector):
    """第一条的检测器出错，但不是设备的错：只这一条记为不完整。"""

    def __init__(self):
        self.calls = 0

    def score(self, wav_path) -> dict:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("odd clip")
        return dict(CLEAN_VALUES)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (CUDA_ERROR, "illegal memory access"),
        (ORT_FAIL, "illegal memory access"),
        (pyannote_style_oom(), "CUDA out of memory"),
    ],
    ids=["torch-style", "onnxruntime-style", "pyannote-style"],
)
def test_a_device_error_partway_through_writes_nothing_and_exits_6(
    tmp_path, lock_file, monkeypatch, capsys, error, reason
):
    run = build_run(tmp_path)
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: DyingDetector(healthy=1, error=error))
    before = outputs(run)
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 6
    assert outputs(run) == before  # 没有落盘：没有记录，没有汇总
    assert not lock_file.exists()  # 锁照常放掉
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "nothing was written" in err[0] and reason in err[0]


def test_a_device_error_rolls_the_round_back_to_the_bytes_it_started_from(tmp_path, lock_file, monkeypatch):
    run = build_run(tmp_path)
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 0
    before = outputs(run)
    assert None not in before  # 上一轮完整地在盘上了
    # 换了 fingerprint，旧记录全部失效：这一轮会重算并逐条追加，然后在第二条出错
    monkeypatch.setattr(
        cli_module,
        "open_scorer",
        lambda **kwargs: DyingDetector(healthy=1, error=CUDA_ERROR, fingerprint="fake-detector-2"),
    )
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 6
    assert outputs(run) == before  # 追加的行去掉了，汇总没动


def test_an_ordinary_error_on_one_clip_stays_on_that_clip_under_cuda(tmp_path, lock_file, monkeypatch):
    run = build_run(tmp_path)
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FailsOnceWithAnOrdinaryError())
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 0
    assert "detector error: ValueError" in (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8")
    assert (run.path / "badcase_summary.json").exists()


def test_an_empty_lock_held_or_gpu_uuid_is_a_usage_error_before_any_lock(tmp_path, lock_file, monkeypatch):
    run = build_run(tmp_path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.write_text("", encoding="utf-8")  # 空锁文件不许和空的 --lock-held 相等
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())
    base = [str(run.path), "--acoustic", "--device", "cuda"]
    assert main(base + ["--lock-held", ""]) == 2
    assert main(base + ["--lock-held", "   "]) == 2
    assert main(base + ["--gpu-uuid", ""]) == 2
    assert lock_file.read_text(encoding="utf-8") == ""
    assert outputs(run) == (None, None)


def test_device_cuda_needs_a_detector_switch(tmp_path, lock_file):
    run = build_run(tmp_path)
    assert main([str(run.path), "--device", "cuda"]) == 2  # 声学和说话人都没开：cuda 没有可以用的地方
    assert not lock_file.exists()


# ---- --speaker 上卡：和声学共用同一把锁、同一道开跑前的显存门槛；说话人模型装到所选卡上 ----


def test_speaker_alone_on_cuda_takes_the_lock_and_opens_the_model_on_the_card(tmp_path, lock_file, monkeypatch, events):
    taken = []

    def recorder(line, *, timeout_s=None, log=print, path=None, **_):
        taken.append(line)
        return path

    monkeypatch.setattr(gpulock, "acquire", recorder)
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events, "official-ecapa-wavlm-large+cuda-a100"))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 0
    assert len(taken) == 1 and "A100" in taken[0] and "--speaker --device cuda" in taken[0]
    assert events == [("probe", 8 * GIB), ("speaker", {"device": "cuda", "gpu_uuid": A100_UUID})]


def test_acoustic_and_speaker_on_cuda_check_the_summed_need_before_either_model_opens(
    tmp_path, lock_file, monkeypatch, events
):
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: events.append(("acoustic", kwargs)) or FakeDetector())
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events, "official-ecapa-wavlm-large+cuda-a100"))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--speaker", "--device", "cuda"]) == 0
    assert [event[0] for event in events] == ["probe", "acoustic", "speaker"]  # 核对先于两个模型的加载
    assert events[0] == ("probe", 8 * GIB + int(1.5 * GIB))  # 两个都整轮驻留：需求相加


def test_the_real_card_check_refuses_a_speaker_run_below_sim_plus_headroom(
    tmp_path, lock_file, monkeypatch, capsys, events, real_probe
):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(free=9 * GIB))
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 5
    assert outputs(run) == (None, None)  # 什么都没写
    assert not lock_file.exists()  # 锁照常放掉
    assert "need 10.0 GiB = 8.0 GiB" in capsys.readouterr().err
    assert events == []  # 没有模型被打开


def test_the_real_card_check_sums_acoustic_and_speaker_and_adds_the_headroom_once(
    tmp_path, lock_file, monkeypatch, capsys, events, real_probe
):
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events))
    run = _cli_run(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", fake_torch(free=11 * GIB))
    assert main([str(run.path), "--acoustic", "--speaker", "--device", "cuda"]) == 5  # 9.5 + 2 = 11.5 GiB 不够
    assert "need 11.5 GiB = 9.5 GiB" in capsys.readouterr().err
    assert outputs(run) == (None, None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch(free=int(11.5 * GIB)))
    assert main([str(run.path), "--acoustic", "--speaker", "--device", "cuda"]) == 0  # 恰好够


def test_a_speaker_model_that_will_not_load_on_the_card_exits_5_and_writes_nothing(
    tmp_path, lock_file, monkeypatch, capsys, events
):
    monkeypatch.setattr(cli_module, "open_embedder", lambda **kwargs: UnavailableEmbedder("placement refused"))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 5
    assert outputs(run) == (None, None)
    assert not lock_file.exists()
    assert "placement refused" in capsys.readouterr().err


def test_a_device_error_in_the_speaker_model_is_exit_6_and_writes_nothing(tmp_path, lock_file, monkeypatch, capsys, events):
    class Dying(Voices):
        fingerprint = "dying"

        def embed(self, x, sr):
            raise CUDA_ERROR

    monkeypatch.setattr(cli_module, "open_embedder", lambda **kwargs: Dying())
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 6
    assert outputs(run) == (None, None)
    assert not lock_file.exists()
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "nothing was written" in err[0] and "illegal memory access" in err[0]


def test_an_ordinary_error_in_the_speaker_model_stays_on_its_item_under_cuda(tmp_path, lock_file, monkeypatch, events):
    class Odd(Voices):
        def embed(self, x, sr):
            raise ValueError("odd clip")

    monkeypatch.setattr(cli_module, "open_embedder", lambda **kwargs: Odd())
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 0
    assert "detector error: ValueError" in (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8")
    assert (run.path / "badcase_summary.json").exists()


def test_the_speaker_record_names_the_card_and_a_card_change_recomputes_it(tmp_path, lock_file, monkeypatch, events):
    run = _cli_run(tmp_path)
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events, "official-ecapa-wavlm-large+cuda-a100"))
    assert main([str(run.path), "--speaker", "--device", "cuda"]) == 0
    assert load_records(run)["d"]["input"]["speaker"] == "official-ecapa-wavlm-large+cuda-a100"
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events, "official-ecapa-wavlm-large+cuda-v100"))
    assert main([str(run.path), "--speaker", "--device", "cuda", "--gpu-uuid", V100_UUID]) == 0
    assert load_records(run)["d"]["input"]["speaker"] == "official-ecapa-wavlm-large+cuda-v100"  # 换了卡：重算


def test_on_cpu_the_speaker_is_opened_without_a_card_and_keeps_its_plain_fingerprint(tmp_path, monkeypatch, events):
    monkeypatch.setattr(cli_module, "open_embedder", speaker_on(events))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker"]) == 0
    assert events == [("speaker", {})]  # 不带卡的参数，也不过开跑前的核对
    assert load_records(run)["d"]["input"]["speaker"] == "test-voices"


def test_lock_held_with_speaker_on_cuda_leaves_the_callers_lock_alone(tmp_path, lock_file, monkeypatch, events):
    held = f"d3-eval / 03 / caller scoring (pid {os.getpid()}) / 2026-11-27 12:00"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(held + "\n", encoding="utf-8")
    monkeypatch.setattr(cli_module, "open_embedder", lambda **kwargs: UnavailableEmbedder("no model in this test"))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker", "--device", "cuda", "--lock-held", held]) == 5  # 过了锁，模型没有
    assert lock_file.read_text(encoding="utf-8") == held + "\n"


# ---- 选卡：默认 A100；--gpu-uuid 换卡；表外的 UUID 是用法错误，在拿锁之前 ----


def test_the_cli_takes_the_default_a100_lock_and_names_the_card_in_the_line(tmp_path, lock_file, no_detector, monkeypatch):
    taken = []

    def recorder(line, *, timeout_s=None, log=print, path=None, **_):
        taken.append((line, path))
        return path

    monkeypatch.setattr(gpulock, "acquire", recorder)
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 5  # 拿到了锁，检测器没有
    (line, path), = taken
    assert path == lock_file and "A100" in line and "--device cuda" in line


def test_gpu_uuid_v100_waits_on_the_v100_lock_and_leaves_the_a100_lock_alone(tmp_path, lock_file, v100_lock_file, no_detector, capsys):
    v100_lock_file.parent.mkdir(parents=True)
    v100_lock_file.write_text("d3-eval / 03 / teacher baseline scoring / 2026-11-27 09:07\n", encoding="utf-8")
    run = build_run(tmp_path)
    args = [str(run.path), "--acoustic", "--device", "cuda", "--gpu-uuid", V100_UUID, "--lock-timeout", "0.2"]
    assert main(args) == 4
    assert outputs(run) == (None, None)
    assert not lock_file.exists()  # 没有碰 A100 的锁
    assert "teacher baseline scoring" in capsys.readouterr().err


def test_an_unknown_gpu_uuid_is_a_usage_error_before_any_lock(tmp_path, lock_file, no_detector, capsys):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--gpu-uuid", "GPU-deadbeef"]) == 2
    assert outputs(run) == (None, None)
    assert not lock_file.exists()
    assert "not one of the known cards" in capsys.readouterr().err


def test_gpu_uuid_is_refused_without_device_cuda(tmp_path, lock_file):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--gpu-uuid", A100_UUID]) == 2
    assert outputs(run) == (None, None)


# ---- 等锁：默认 60 分钟，--lock-timeout 可改 ----


def test_the_default_wait_for_the_lock_is_60_minutes():
    assert gpulock.DEFAULT_TIMEOUT_S == 3600.0
    assert inspect.signature(gpulock.acquire).parameters["timeout_s"].default == 3600.0


def test_the_cli_waits_60_minutes_unless_told_otherwise(tmp_path, lock_file, no_detector, monkeypatch):
    seen = []

    def recorder(line, *, timeout_s=None, log=print, path=None, **_):
        seen.append(timeout_s)
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(line + "\n", encoding="utf-8")
        return lock_file

    monkeypatch.setattr(gpulock, "acquire", recorder)
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 5
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-timeout", "7"]) == 5
    assert seen == [3600.0, 7.0]


def test_cuda_waits_for_a_held_lock_and_writes_nothing_when_it_times_out(tmp_path, lock_file, no_detector, capsys):
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text("d3-eval / 03 / teacher baseline scoring / 2026-11-27 09:07\n", encoding="utf-8")
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-timeout", "0.2"]) == 4
    assert outputs(run) == (None, None)
    assert lock_file.read_text(encoding="utf-8").startswith("d3-eval / 03 / teacher baseline")  # 不抢，也不动别人的
    assert "teacher baseline scoring" in capsys.readouterr().err  # 说清谁持锁


def test_acquire_is_exclusive_and_release_only_removes_our_own_line(tmp_path):
    path = tmp_path / "a100.lock"
    line = "d3-eval / qcspeed / test / 2026-11-27 10:00"
    assert gpulock.acquire(line, path=path, timeout_s=0) == path
    with pytest.raises(gpulock.LockTimeout):
        gpulock.acquire("someone else", path=path, timeout_s=0, poll_s=0.01)
    assert path.read_text(encoding="utf-8") == line + "\n"  # 超时没有覆盖别人的行
    path.write_text("someone else\n", encoding="utf-8")  # 别人接手了
    messages = []
    gpulock.release(path, line, log=messages.append)
    assert path.read_text(encoding="utf-8") == "someone else\n"
    assert messages and "leaving it alone" in messages[0]


# ---- --lock-held：调用方已持锁，只核对整行 ----


def test_lock_held_proceeds_when_the_caller_holds_the_lock_and_leaves_it_alone(tmp_path, lock_file, no_detector):
    held = f"d3-eval / 03 / caller scoring (pid {os.getpid()}) / 2026-11-27 12:00"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(held + "\n", encoding="utf-8")
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-held", held]) == 5  # 过了锁，检测器没有
    assert lock_file.read_text(encoding="utf-8") == held + "\n"  # 不取、不删、不改


def test_lock_held_refuses_a_lock_that_is_not_the_callers(tmp_path, lock_file, no_detector, capsys):
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(f"someone else (pid {os.getpid()})\n", encoding="utf-8")
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-held", "d3-eval / 03"]) == 4
    assert outputs(run) == (None, None)
    assert lock_file.read_text(encoding="utf-8") == f"someone else (pid {os.getpid()})\n"
    assert "someone else" in capsys.readouterr().err


@pytest.mark.parametrize("claimed", ["d", "d3-eval", "d3-eval / ", "d3-eval / 03"])
def test_lock_held_refuses_a_prefix_of_another_holders_line(tmp_path, lock_file, no_detector, claimed):
    # 同一个会话名、同一张工单开头的别的任务持着锁：只有整行一样才算调用方自己的
    other = f"d3-eval / 03 / another job (pid {os.getpid()}) / 2026-11-27 12:00"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(other + "\n", encoding="utf-8")
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-held", claimed]) == 4
    assert outputs(run) == (None, None)
    assert lock_file.read_text(encoding="utf-8") == other + "\n"


def test_lock_held_refuses_when_there_is_no_lock_file(tmp_path, lock_file, no_detector):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-held", "d3-eval / 03"]) == 4
    assert outputs(run) == (None, None)
    assert not lock_file.exists()


def test_lock_held_needs_device_cuda_and_a_detector(tmp_path, lock_file):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--lock-held", "d3-eval / 03"]) == 2
    assert main([str(run.path), "--speaker", "--lock-held", "d3-eval / 03"]) == 2
    assert main([str(run.path), "--device", "cuda", "--lock-held", "d3-eval / 03"]) == 2
    assert outputs(run) == (None, None)


# ---- 持锁进程已经不在 ----


def test_pid_alive_tells_a_running_process_from_one_that_has_finished():
    assert gpulock.pid_alive(os.getpid()) is True
    assert gpulock.pid_alive(dead_pid()) is False


def test_a_lock_whose_holder_is_gone_stops_the_wait_at_once_and_is_not_deleted(tmp_path, lock_file, no_detector, capsys):
    stale = f"d3-eval / 03 / caller (pid {dead_pid()}) / 2026-11-27 12:00"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(stale + "\n", encoding="utf-8")
    run = build_run(tmp_path)
    started = time.monotonic()
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-timeout", "300"]) == 4
    assert time.monotonic() - started < 20  # 不等满 300 秒
    assert lock_file.read_text(encoding="utf-8") == stale + "\n"  # 不自动删
    err = capsys.readouterr().err
    assert "not running" in err and "by hand" in err


def test_lock_held_with_a_dead_holder_refuses_and_leaves_the_lock_alone(tmp_path, lock_file, no_detector, capsys):
    stale = f"d3-eval / 03 / caller (pid {dead_pid()}) / 2026-11-27 12:00"
    lock_file.parent.mkdir(parents=True)
    lock_file.write_text(stale + "\n", encoding="utf-8")
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda", "--lock-held", stale]) == 4
    assert lock_file.read_text(encoding="utf-8") == stale + "\n"
    assert "not running" in capsys.readouterr().err


# ---- 读锁文件时它刚好被删 ----


def test_acquire_retries_when_the_holder_releases_the_lock_during_the_read(tmp_path, monkeypatch):
    path = tmp_path / "a100.lock"
    path.write_text("someone (no pid)\n", encoding="utf-8")
    line = "d3-eval / qcspeed / race / 2026-11-27 10:00"
    original = gpulock._holder_text

    def release_then_read(p):
        Path(p).unlink()  # 持锁的一方刚好在这时放了锁
        return original(p)

    monkeypatch.setattr(gpulock, "_holder_text", release_then_read)
    assert gpulock.acquire(line, path=path, timeout_s=0) == path
    assert path.read_text(encoding="utf-8") == line + "\n"


def test_check_held_reports_a_lock_that_vanished_instead_of_crashing(tmp_path, monkeypatch):
    path = tmp_path / "a100.lock"
    path.write_text("d3-eval / 03 / caller\n", encoding="utf-8")
    monkeypatch.setattr(gpulock, "_holder_text", lambda p: None)  # 读的时候已经没有了
    with pytest.raises(gpulock.LockMismatch):
        gpulock.check_held("d3-eval / 03", path=path)


def test_release_never_raises_even_when_the_unlink_fails(tmp_path, monkeypatch):
    path = tmp_path / "a100.lock"
    line = "d3-eval / qcspeed / release / 2026-11-27 10:00"
    path.write_text(line + "\n", encoding="utf-8")

    def refuse(self, *a, **k):
        raise PermissionError("held open by another process")

    monkeypatch.setattr(Path, "unlink", refuse)
    messages = []
    gpulock.release(path, line, log=messages.append)  # 不抛
    assert messages and "could not remove" in messages[0]


# ---- 放锁放在 finally 里 ----


def test_the_lock_is_released_even_when_the_run_raises(tmp_path, lock_file, monkeypatch):
    seen_during = []

    def boom(**kwargs):
        seen_during.append(lock_file.exists())  # 锁在检测器打开之前已经拿到了
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_module, "open_scorer", boom)
    run = build_run(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        main([str(run.path), "--acoustic", "--device", "cuda"])
    assert seen_during == [True]
    assert not lock_file.exists()


def test_the_lock_is_released_even_when_writing_the_results_raises(tmp_path, lock_file, monkeypatch):
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())

    def disk_full(path, rows):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(cli_module, "_write_jsonl_atomic", disk_full)  # 收尾的一步抛错
    run = build_run(tmp_path)
    with pytest.raises(OSError, match="disk full"):
        main([str(run.path), "--acoustic", "--device", "cuda"])
    assert not lock_file.exists()


# ---- 检测器起不来：非 0 退出，一个字都不写，已有的分数保留 ----


def test_no_detector_on_cuda_writes_nothing_and_gives_the_lock_back(tmp_path, lock_file, no_detector, capsys):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic", "--device", "cuda"]) == 5
    assert outputs(run) == (None, None)
    assert not lock_file.exists()  # 用完删掉自己写的那一行
    assert "detector unavailable" in capsys.readouterr().err


def test_no_detector_on_cpu_writes_nothing(tmp_path, no_detector, capsys):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic"]) == 5
    assert outputs(run) == (None, None)
    assert "detector unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_run_without_a_detector_keeps_the_good_scores_already_on_disk(tmp_path, lock_file, monkeypatch, device):
    run = build_run(tmp_path)
    monkeypatch.setattr(cli_module, "open_scorer", lambda **kwargs: FakeDetector())
    assert main([str(run.path), "--acoustic", "--device", device]) == 0  # 先有一次好的打分
    before = outputs(run)
    assert before[0] is not None
    monkeypatch.setenv("D3_BROUHAHA_CKPT", str(tmp_path / "missing.ckpt"))
    monkeypatch.setattr(cli_module, "open_scorer", open_scorer)  # 真的 open_scorer：权重不在，检测器起不来
    assert main([str(run.path), "--acoustic", "--device", device]) == 5
    assert outputs(run) == before  # 好的分数原样保留，没有被 unavailable 覆盖


# ---- 续跑：旧的 detector unavailable 行要能重算 ----


def test_old_detector_unavailable_rows_are_recomputed_when_the_detector_is_back(tmp_path, fake_detector):
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic"]) == 0
    rows = load_records(run)
    for row in rows.values():  # 改写成旧版本写下的样子：检测器不可用时的记录
        if row["status"] in ("analyzed", "incomplete") and isinstance(row.get("input"), dict):
            row["input"]["acoustic"] = UnavailableScorer.fingerprint
            row["status"] = "incomplete"
            row["scores"] = {}
            row["incomplete"] = [
                {"check": check, "reason": "detector unavailable: Brouhaha checkpoint not found"}
                for check in ("reverb", "noise")
            ]
    (run.scores_dir / "badcase.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows.values()), encoding="utf-8"
    )
    assert main([str(run.path), "--acoustic"]) == 0  # 检测器回来了
    fresh = load_records(run)
    assert fresh["clean"]["status"] == "analyzed"
    assert fresh["clean"]["scores"]["snr_db"] == CLEAN_VALUES["snr_db"]
    assert not any("detector unavailable" in str(i["reason"]) for row in fresh.values() for i in row.get("incomplete", []))

"""d3eval/gpu.py：默认 A100；--gpu-uuid 和 D3_GPU_UUID 换卡；表外的 UUID 直接报错；每张卡自己的锁文件；
CUDA_VISIBLE_DEVICES 在 import torch 之前核对；所选卡不可用时大声失败（GpuError），不静默回退。全部不需要 GPU。"""

from __future__ import annotations

import os

import pytest

from d3eval import gpu
from d3eval.gpu import A100_UUID, V100_UUID, GpuError
from tests.gpu_support import GIB, fake_torch

UNKNOWN_UUID = "GPU-deadbeef-0000-0000-0000-000000000000"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(gpu.GPU_UUID_ENV, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return monkeypatch


def test_an_empty_gpu_uuid_is_refused_instead_of_quietly_using_the_default(env):
    with pytest.raises(GpuError, match="is empty"):
        gpu.resolve("")
    with pytest.raises(GpuError, match="is empty"):
        gpu.resolve("   ")
    env.setenv(gpu.GPU_UUID_ENV, "")
    with pytest.raises(GpuError, match="is empty"):
        gpu.resolve()


def test_an_empty_lock_held_is_refused_even_when_the_lock_file_is_empty(env, tmp_path):
    lock = tmp_path / "a100.lock"
    lock.write_text("", encoding="utf-8")  # 空锁文件和空行都是「空」，不许凑成相等
    env.setenv("D3_A100_LOCK", str(lock))
    with pytest.raises(gpu.LockMismatch, match="empty"):
        with gpu.device_lock(gpu.resolve(), "unused", lock_held="   "):
            pass


def test_only_device_class_errors_are_device_errors():
    from d3eval.gpu_errors import DeviceFailure, is_device_error

    class OutOfMemoryError(RuntimeError):  # 同名于 torch.cuda.OutOfMemoryError，按类型名认
        pass

    class EPFail(Exception):  # 同名于 onnxruntime 的 EPFail
        pass

    assert is_device_error(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert is_device_error(OutOfMemoryError("out of memory"))
    assert is_device_error(EPFail("failed to run"))
    assert is_device_error(RuntimeError("[ONNXRuntimeError] : 11 : EP_FAIL : failed"))
    assert is_device_error(DeviceFailure("already classified"))
    assert is_device_error(GpuError("the card is gone"))
    assert not is_device_error(ValueError("bad sample rate"))
    assert not is_device_error(RuntimeError("could not decode the wav header"))


def test_onnxruntime_device_failures_are_recognized_though_they_are_not_runtime_errors():
    from d3eval.gpu_errors import is_device_error

    # onnxruntime 1.20.1 实测：Fail、RuntimeException、EPFail、InvalidArgument 都直接继承 Exception，不是 RuntimeError
    class Fail(Exception):
        pass

    class RuntimeException(Exception):
        pass

    class InvalidArgument(Exception):
        pass

    cuda_in_a_node = (
        "[ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. "
        "Name:'Conv_0' Status Message: CUDA failure 700: an illegal memory access was encountered ; GPU=0"
    )
    assert is_device_error(Fail(cuda_in_a_node))
    assert is_device_error(Fail("[ONNXRuntimeError] : 1 : FAIL : CUDNN failure 3: CUDNN_STATUS_EXECUTION_FAILED"))
    assert is_device_error(
        RuntimeException("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Failed to allocate memory for requested buffer of size 2684354560")
    )
    assert not is_device_error(InvalidArgument("[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input"))


def test_a_device_error_is_still_one_when_a_wrapper_rewrites_it_as_a_memory_error():
    from d3eval.gpu_errors import describe_error, is_device_error
    from tests.badcase_support import pyannote_style_oom

    wrapped = pyannote_style_oom()  # pyannote 的 infer 改写出来的：MemoryError，底下是 CUDA OOM
    assert type(wrapped) is MemoryError and wrapped.__context__ is not None
    assert is_device_error(wrapped)
    reason = describe_error(wrapped)
    assert "\n" not in reason and "caused by RuntimeError: CUDA out of memory" in reason
    assert not is_device_error(MemoryError("a host allocation failed; nothing device-side underneath"))


def test_the_memory_gate_follows_the_selected_metrics():
    assert gpu.metric_need_bytes(["cer"]) == 4 * GIB
    assert gpu.metric_need_bytes(["utmos"]) == 4 * GIB
    assert gpu.metric_need_bytes(["cer", "utmos"]) == 4 * GIB
    assert gpu.metric_need_bytes(["sim"]) == 8 * GIB
    assert gpu.metric_need_bytes(["cer", "sim", "utmos"]) == 8 * GIB
    assert gpu.metric_need_bytes([]) == 0


def test_sim_needs_eight_gib_plus_two_gib_of_headroom(env):
    dev = gpu.resolve(A100_UUID)
    gpu.check_card(fake_torch(free=10 * GIB), dev, gpu.metric_need_bytes(["sim"]))  # 8 + 2 GiB：刚好够
    with pytest.raises(GpuError, match="need 10.0 GiB = 8.0 GiB"):
        gpu.check_card(fake_torch(free=9 * GIB), dev, gpu.metric_need_bytes(["sim"]))
    gpu.check_card(fake_torch(free=6 * GIB), dev, gpu.metric_need_bytes(["cer"]))  # cer：4 + 2 GiB


def test_the_default_card_is_the_a100(env):
    assert A100_UUID == "GPU-00000000-0000-0000-0000-000000000100"
    assert gpu.DEFAULT_GPU_UUID == A100_UUID
    dev = gpu.resolve()
    assert dev.uuid == A100_UUID and dev.name == "A100"


def test_the_gpu_uuid_argument_beats_the_env_which_beats_the_default(env):
    env.setenv(gpu.GPU_UUID_ENV, V100_UUID)
    assert gpu.resolve().uuid == V100_UUID
    assert gpu.resolve(A100_UUID).uuid == A100_UUID


def test_an_unknown_uuid_is_refused_from_the_argument_or_the_env(env):
    with pytest.raises(GpuError, match="not one of the known cards"):
        gpu.resolve(UNKNOWN_UUID)
    env.setenv(gpu.GPU_UUID_ENV, UNKNOWN_UUID)
    with pytest.raises(GpuError, match="not one of the known cards"):
        gpu.resolve()


def test_each_card_has_its_own_default_lock_file(env):
    env.delenv("D3_A100_LOCK", raising=False)
    env.delenv("D3_V100_LOCK", raising=False)
    assert gpu.lock_path(gpu.resolve(A100_UUID)).as_posix() == "D:/drama3_data/locks/a100.lock"
    assert gpu.lock_path(gpu.resolve(V100_UUID)).as_posix() == "D:/drama3_data/locks/v100.lock"


def test_the_tests_can_point_each_card_at_a_scratch_lock(env, tmp_path):
    env.setenv("D3_A100_LOCK", str(tmp_path / "a.lock"))
    assert gpu.lock_path(gpu.resolve(A100_UUID)) == tmp_path / "a.lock"


def test_pin_sets_the_chosen_card_when_nothing_is_visible(env):
    gpu.pin_visible(gpu.resolve(A100_UUID))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == A100_UUID


def test_pin_refuses_a_caller_value_that_is_not_exactly_the_chosen_card(env):
    for visible in (V100_UUID, f"{V100_UUID},{A100_UUID}", "0", "1"):
        env.setenv("CUDA_VISIBLE_DEVICES", visible)
        with pytest.raises(GpuError, match="must be exactly"):
            gpu.pin_visible(gpu.resolve(A100_UUID))


def test_pin_accepts_the_chosen_card_already_set(env):
    env.setenv("CUDA_VISIBLE_DEVICES", A100_UUID)
    gpu.pin_visible(gpu.resolve(A100_UUID))  # 不抛


def test_a_card_whose_name_does_not_match_the_choice_is_refused(env):
    with pytest.raises(GpuError, match="not the A100"):
        gpu.check_card(fake_torch(name="Tesla V100-SXM2-16GB"), gpu.resolve(A100_UUID), need_bytes=GIB)


def test_the_a100_is_also_accepted_under_its_board_name(env):
    # CLAUDE.md 和 ADR 0003 写这张卡是 NVIDIA DRIVE-PG199-PROD，两种写法都得认
    gpu.check_card(fake_torch(name="NVIDIA DRIVE-PG199-PROD"), gpu.resolve(A100_UUID), need_bytes=GIB)  # 不抛


def test_free_memory_must_be_the_need_plus_2_gib(env):
    dev = gpu.resolve(A100_UUID)
    with pytest.raises(GpuError, match="need 3.5 GiB"):
        gpu.check_card(fake_torch(free=3 * GIB), dev, need_bytes=int(1.5 * GIB))
    gpu.check_card(fake_torch(free=int(3.5 * GIB)), dev, need_bytes=int(1.5 * GIB))  # 恰好够，不抛


def test_torch_seeing_no_cuda_is_refused(env):
    with pytest.raises(GpuError, match="is_available"):
        gpu.check_card(fake_torch(available=False), gpu.resolve(A100_UUID), need_bytes=GIB)


def test_a_lost_card_is_a_loud_error_not_a_raw_crash(env):
    with pytest.raises(GpuError, match="GPU is lost"):
        gpu.check_card(fake_torch(lost=True), gpu.resolve(A100_UUID), need_bytes=GIB)


def test_the_device_lock_writes_one_line_and_gives_it_back(env, tmp_path):
    lock = tmp_path / "a100.lock"
    env.setenv("D3_A100_LOCK", str(lock))
    line = "d3-eval / badcase / acoustic A100 run / 预计结束 2026-11-27 12:00"
    with gpu.device_lock(gpu.resolve(A100_UUID), line, timeout_s=0):
        assert lock.read_text(encoding="utf-8") == line + "\n"
    assert not lock.exists()


def test_lock_held_checks_the_whole_line_and_takes_nothing(env, tmp_path):
    lock = tmp_path / "a100.lock"
    env.setenv("D3_A100_LOCK", str(lock))
    held = "d3-eval / 03 / caller scoring"
    lock.write_text(held + "\n", encoding="utf-8")
    dev = gpu.resolve(A100_UUID)
    with gpu.device_lock(dev, "unused", lock_held=held):
        pass
    assert lock.read_text(encoding="utf-8") == held + "\n"  # 不取、不删
    with pytest.raises(gpu.LockMismatch):
        with gpu.device_lock(dev, "unused", lock_held="d3-eval / 03"):  # 只有整行相同才算，前缀不算
            pass
    assert lock.read_text(encoding="utf-8") == held + "\n"

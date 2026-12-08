"""GPU 选卡、显存核对和排队锁：score、badcase、冒烟工具共用这一份（工单约定，brief-gpudevice）。

- 默认 A100。UUID 写在下面的表里，代码里不再写死 V100。--gpu-uuid 或环境变量 D3_GPU_UUID 换卡；表外的 UUID 直接报错。
- 锁按卡：A100 → D:/drama3_data/locks/a100.lock，V100 → v100.lock。独占创建，别人拿着就等（超时退出），
  绝不抢、绝不删别人的行。调用方已经持锁时用 lock_held：只核对锁文件里的整行，不取、不删、不改。
- 大声失败：要求 cuda 而所选卡不可用（看不到、名字对不上、掉卡、显存不够「所需＋2GiB」）就抛 GpuError，
  调用方非 0 退出、说清原因、什么都不写。任何路径都不静默退回 CPU。
- CUDA_VISIBLE_DEVICES 在 import torch 之前设成所选 UUID；调用方设了别的值就拒绝。

测试用环境变量 D3_A100_LOCK、D3_V100_LOCK 换锁文件路径。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from d3eval.badcase import gpulock
from d3eval.badcase.gpulock import DEFAULT_TIMEOUT_S, LockMismatch, LockStale, LockTimeout
from d3eval.gpu_errors import GpuError, UnknownGpu

A100_UUID = "GPU-00000000-0000-0000-0000-000000000100"  # 32GB，sm80。教师服务和批量生成也用它，分时
V100_UUID = "GPU-00000000-0000-0000-0000-000000000200"  # 16GB，sm70。掉卡（GPU is lost），要重启才恢复
DEFAULT_GPU_UUID = A100_UUID
GPU_UUID_ENV = "D3_GPU_UUID"
HEADROOM_BYTES = 2 * 2**30  # 跑完还要剩的空闲显存：所需＋2GiB
GIB = 2**30
# 显存所需（GiB，不含 2 GiB 余量：check_card 里再加）。依据是 D:\drama3_data\eval\runs\teacher-baseline\test-hard\summary.json
# 的 peak_cuda_mb（单进程 cuda 打分，分配峰值，MiB）：cer 1199.5、sim 7397.9（上取整为 8 GiB）、utmos 2505.9。
# 三个模型逐个加载、打完即释放，所以所选指标取最大值。cer、utmos 维持 4 GiB 的小门槛（都高于各自的实测峰值）。
METRIC_GPU_NEED_GIB = {"cer": 4, "utmos": 4, "sim": 8}

__all__ = [
    "A100_UUID",
    "DEFAULT_GPU_UUID",
    "DEFAULT_TIMEOUT_S",
    "DEVICES",
    "GPU_UUID_ENV",
    "GpuDevice",
    "GpuError",
    "HEADROOM_BYTES",
    "LockMismatch",
    "LockStale",
    "LockTimeout",
    "UnknownGpu",
    "V100_UUID",
    "check_card",
    "cuda_tag",
    "device_lock",
    "eta_text",
    "lock_line",
    "lock_path",
    "pin_visible",
    "resolve",
]


@dataclass(frozen=True)
class GpuDevice:
    uuid: str
    name: str  # 标签：锁行、指纹、报错里用
    names: tuple[str, ...]  # torch 设备名里要含的任一字样
    arch: str  # 编译进 torch 的架构，冒烟要它在 arch list 里
    lock_file: str  # 默认锁文件
    lock_env: str  # 测试用换锁文件的环境变量

    def matches(self, device_name: str) -> bool:
        return any(fragment in device_name for fragment in self.names)


# A100 的设备名项目里两种写法都有：CLAUDE.md 和 ADR 0003 写 NVIDIA DRIVE-PG199-PROD，会话横幅报的是 NVIDIA A100-SXM2-32GB。两种都认。
DEVICES: dict[str, GpuDevice] = {
    A100_UUID: GpuDevice(
        A100_UUID, "A100", ("A100", "PG199"), "sm_80", "D:/drama3_data/locks/a100.lock", "D3_A100_LOCK"
    ),
    V100_UUID: GpuDevice(
        V100_UUID, "V100", ("V100",), "sm_70", "D:/drama3_data/locks/v100.lock", "D3_V100_LOCK"
    ),
}


# D3_GPU_LOCAL=0（Colab 这类租来的机器）：只有一张卡、整机归这次运行。认当前的 cuda:0，不钉 UUID、不拿本机的锁文件。
REMOTE = GpuDevice("remote", "remote", ("",), "", "", "D3_REMOTE_LOCK")


def gpu_local(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get("D3_GPU_LOCAL", "1") != "0"


def metric_need_bytes(metrics) -> int:
    """所选指标要的显存（字节，不含 2 GiB 余量）。没有指标时为 0。"""
    return max((METRIC_GPU_NEED_GIB[metric] for metric in metrics), default=0) * GIB


def cuda_tag(card: GpuDevice) -> str:
    """指纹后缀：GPU 上的分数和 CPU 的不逐位相同（见 README），每张卡分开记。声学和说话人共用这一条规则；V100 仍是 +cuda-v100。"""
    return f"+cuda-{card.name.lower()}"


def resolve(gpu_uuid: str | None = None, environ=None) -> GpuDevice:
    """--gpu-uuid 优先，其次 D3_GPU_UUID，最后默认 A100。表外的 UUID 抛 UnknownGpu。
    给了却是空的（--gpu-uuid "" 或 D3_GPU_UUID=""）也抛 UnknownGpu：空值不许悄悄退回默认卡。"""
    env = os.environ if environ is None else environ
    if not gpu_local(env):
        return REMOTE
    if gpu_uuid is not None:
        source, raw = "--gpu-uuid", gpu_uuid
    elif GPU_UUID_ENV in env:
        source, raw = GPU_UUID_ENV, env[GPU_UUID_ENV]
    else:
        source, raw = "default", DEFAULT_GPU_UUID
    uuid = raw.strip()
    if not uuid:
        raise UnknownGpu(f"{source} is empty; give a card UUID or leave it out")
    if uuid not in DEVICES:
        known = ", ".join(f"{dev.name} {dev.uuid}" for dev in DEVICES.values())
        raise UnknownGpu(f"GPU UUID {uuid!r} is not one of the known cards ({known}); refusing")
    return DEVICES[uuid]


def lock_path(device: GpuDevice, environ=None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(device.lock_env) or device.lock_file)


def pin_visible(device: GpuDevice, environ=None) -> None:
    """import torch 之前调用。CUDA_VISIBLE_DEVICES 没设就设成所选 UUID；设了却不是它恰好这一张，就抛 GpuError。"""
    env = os.environ if environ is None else environ
    if device is REMOTE:
        return
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = device.uuid
    elif visible.strip() != device.uuid:  # 只认恰好这一张：列表里第一张才是 cuda:0，别的卡不碰
        raise GpuError(
            f"device cuda: CUDA_VISIBLE_DEVICES={visible!r} must be exactly the {device.name} ({device.uuid}) or unset"
        )


def check_card(torch_module, device: GpuDevice, need_bytes: int) -> None:
    """import torch 之后调用：CUDA 看得见、名字对得上、空闲显存 ≥ need_bytes + 2 GiB。任何一条不符都抛 GpuError。"""
    try:
        if not torch_module.cuda.is_available():
            raise GpuError("device cuda: torch.cuda.is_available() is False")
        name = torch_module.cuda.get_device_name(0)
        if not device.matches(name):
            raise GpuError(f"device cuda: the visible GPU is {name!r}, not the {device.name}")
        free, _total = torch_module.cuda.mem_get_info(0)
    except GpuError:
        raise
    except RuntimeError as exc:  # 掉卡、驱动报错：说清楚，不当作普通崩溃，也不回退到 CPU
        raise GpuError(f"device cuda: the {device.name} is unusable: {exc}") from exc
    need = need_bytes + HEADROOM_BYTES
    if free < need:
        raise GpuError(
            f"device cuda: only {free / 2**30:.1f} GiB free on the {device.name} "
            f"(need {need / 2**30:.1f} GiB = {need_bytes / 2**30:.1f} GiB + 2 GiB headroom)"
        )


@contextmanager
def device_lock(device: GpuDevice, line: str, *, timeout_s=DEFAULT_TIMEOUT_S, lock_held=None, log=print):
    """拿所选卡的锁；退出时只删自己写的那一行。

    lock_held 不为 None：调用方已经持锁，这里只核对锁文件里的整行（不取、不删、不改）。
    等不到、持有者已不在、对不上时抛 LockTimeout / LockStale / LockMismatch，调用方映射成退出码 4。"""
    if device is REMOTE:
        yield None
        return
    path = lock_path(device)
    if lock_held is not None:
        if not lock_held.strip():  # 空行不许通过：锁文件是空的时候它会和空行「相等」
            raise LockMismatch("--lock-held is empty: pass the whole line the caller wrote; nothing was checked")
        gpulock.check_held(lock_held, path=path)
        yield path
        return
    gpulock.acquire(line, timeout_s=timeout_s, log=log, path=path)
    try:
        yield path
    finally:
        gpulock.release(path, line, log=log)


def eta_text(n_items: int, seconds_per_item: float, base_s: float = 600.0) -> str:
    """锁行里的「预计结束时间」。写给别人看的，不参与任何判断。"""
    end = datetime.now() + timedelta(seconds=n_items * seconds_per_item + base_s)
    return end.strftime("%Y-%m-%d %H:%M")


def lock_line(ticket: str, purpose: str, device: GpuDevice, eta: str) -> str:
    """锁文件里的一行：「会话名 / 工单 / 用途 / 卡 / (pid N) / 预计结束 eta」。--lock-held 要的就是这一整行。
    会话名取环境变量 D3_SESSION：工具是几个会话共用的，没设就写 session-unset，不冒充某一个会话。"""
    owner = os.environ.get("D3_SESSION") or "session-unset"
    return f"{owner} / {ticket} / {purpose} / {device.name} / (pid {os.getpid()}) / 预计结束 {eta}"

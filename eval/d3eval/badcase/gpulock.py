"""GPU 的排队锁（工单约定）。锁文件的路径由 d3eval/gpu.py 按卡给出：A100 → a100.lock，V100 → v100.lock。

协议：不存在才写一行「d3-eval / 工单 / 用途 / 卡 / (pid N) / 预计结束时间」（独占创建，和 set -C 同一个语义），用完删掉。
已存在且不是我们写的就等，不抢，等到了才返回。默认最多等 DEFAULT_TIMEOUT_S（60 分钟），超时抛 LockTimeout，什么都不写。
持锁行里写了 (pid N)，而 N 已经不在运行：抛 LockStale，不等、不删，交给人处理。
release 只删我们自己写的那一行：内容对不上就不删并报告。它在 finally 里跑，从不抛异常。
check_held 给 --lock-held 用：调用方说它已经持锁，这里只核对（锁在、内容和调用方给的整行相同、持有者还在），不取、不删、不改。
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

DEFAULT_TIMEOUT_S = 3600.0  # 等锁默认 60 分钟

_PID = re.compile(r"\(pid (\d+)\)")
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5


class LockTimeout(RuntimeError):
    """等 GPU 锁超时。没有写任何东西。"""


class LockStale(RuntimeError):
    """锁里写的持有者 pid 已经不在运行。没有等，也没有删：交给人处理。"""


class LockMismatch(RuntimeError):
    """--lock-held：锁文件不存在，或者持锁行不是调用方说的那一行。"""


def holder_pid(holder: str) -> int | None:
    found = _PID.search(holder)
    return int(found.group(1)) if found else None


def pid_alive(pid: int) -> bool:
    """这个 pid 现在是否还在运行。拿不准时返回 True：宁可多等，也不误报为 stale。
    Windows 上不能用 os.kill(pid, 0)（它会结束进程），改用 OpenProcess / GetExitCodeProcess。"""
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # 进程在，只是不归我们管
        return True
    return True


def _pid_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # 打不开：进程不存在（参数错误），或者存在但没有权限查（也算还在）
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _holder_text(path) -> str | None:
    """持锁行的内容。锁文件不存在（刚被放掉）返回 None；读不了返回说明，不抛。"""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"(unreadable: {exc})"


def _stale_message(path, holder: str, pid: int) -> str:
    return (
        f"GPU lock {path} is held by {holder!r}, but pid {pid} is not running. "
        "Nothing was written and the lock was not removed; a person has to check it and remove the line by hand."
    )


def acquire(line: str, *, timeout_s: float | None = DEFAULT_TIMEOUT_S, poll_s: float = 30.0, log=print, path) -> Path:
    """独占创建锁文件并写入 line。锁已存在就每 poll_s 秒看一次，直到它消失（timeout_s 为 None 时一直等）。
    持有者的 pid 已经不在：立刻抛 LockStale。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    announced = False
    while True:
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
            return path
        except FileExistsError:
            holder = _holder_text(path)
            if holder is None:  # 读的时候刚好被放掉了：马上再试，不算超时
                time.sleep(0.01)
                continue
            pid = holder_pid(holder)
            if pid is not None and not pid_alive(pid):
                raise LockStale(_stale_message(path, holder, pid)) from None
            if not announced:
                log(f"GPU lock {path} is held by: {holder}; waiting for it to be released (not taking it)")
                announced = True
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise LockTimeout(
                    f"GPU lock {path} still held by {holder!r} after {timeout_s:g} s; nothing was written"
                ) from None
            time.sleep(poll_s if deadline is None else min(poll_s, deadline - now))


def check_held(line: str, *, path) -> Path:
    """--lock-held：调用方说它已经持有锁。只核对：锁文件在，内容和 line 整行相同（去掉首尾空白），持有者还在。
    不取、不删、不改。不按前缀放行：同一会话、同一工单的别的任务持着锁时，前缀是一样的。"""
    path = Path(path)
    if not line.strip():
        raise LockMismatch(f"GPU lock {path}: the caller's line is empty, so nothing can be matched; nothing was written")
    holder = _holder_text(path)
    if holder is None:
        raise LockMismatch(
            f"GPU lock {path} does not exist, but the caller said it holds it ({line!r}); nothing was written"
        )
    if holder != line.strip():
        raise LockMismatch(f"GPU lock {path} is held by {holder!r}, not by the caller's {line!r}; nothing was written")
    pid = holder_pid(holder)
    if pid is not None and not pid_alive(pid):
        raise LockStale(_stale_message(path, holder, pid))
    return path


def release(path, line: str, log=print) -> None:
    """删掉我们写的那一行。内容对不上（别人动过）就不删，报告。从不抛异常：它在 finally 里跑，不能盖住真正的错误。"""
    try:
        current = _holder_text(path)
        if current is None:
            return
        if current != line.strip():
            log(f"GPU lock {path} no longer holds our line; leaving it alone (now: {current})")
            return
        Path(path).unlink()
    except OSError as exc:
        log(f"GPU lock {path}: could not remove our line ({exc}); remove it by hand")

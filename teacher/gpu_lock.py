"""One job at a time on the A100: an exclusive lock file shared by bench and server.

The file holds one line, "会话名 / 工单 / 用途 / 预计结束时间". It is created with
exclusive open, so a second holder is refused whoever wrote the first file. On exit
only a file whose text is still the one written here is removed. Windows refuses to
delete a file a reader has open, so removal is retried for a while.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

A100_UUID = "GPU-00000000-0000-0000-0000-000000000100"
A100_LOCK = Path("D:/drama3_data/locks/a100.lock")
TIME_FORMAT = "%Y-%m-%d %H:%M"
RELEASE_ATTEMPTS = 20
RELEASE_PAUSE_S = 0.5


def gpu_local() -> bool:
    """False with D3_GPU_LOCAL=0 (a rented machine such as Colab): no A100 pin and no lock file, as its one card is ours."""
    return os.environ.get("D3_GPU_LOCAL", "1") != "0"


def pin_card() -> None:
    """Points CUDA at this box's A100 by UUID (nvidia-smi and CUDA order cards differently); a no-op off this box."""
    if gpu_local():
        os.environ["CUDA_VISIBLE_DEVICES"] = A100_UUID
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


class GpuBusyError(RuntimeError):
    """The lock file already exists; its text is in the message."""


@contextmanager
def gpu_lock(
    purpose: str,
    eta_minutes: int,
    *,
    owner: str = "d3-teacher",
    ticket: str = "01",
    path: Path = A100_LOCK,
):
    if not gpu_local():
        yield
        return
    path = Path(path)
    eta =(datetime.now() + timedelta(minutes=eta_minutes)).strftime(TIME_FORMAT)
    line = f"{owner} / {ticket} / {purpose} / {eta}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_file = open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise GpuBusyError(f"GPU lock {path} is held: {_held_by(path)}") from None
    # Only an open that created the file reaches this point, so the file is ours from now on.
    try:
        with lock_file:
            lock_file.write(line)
    except BaseException:
        _retry(lambda: _unlink_if_present(path))  # the text may be partial; no check
        raise
    try:
        yield
    except BaseException:
        # The body's error is the one to report; a lock that stays is said on stderr.
        try:
            _release(path, line)
        except OSError as error:
            print(f"warning: GPU lock {path} was not removed: {error}", file=sys.stderr)
        raise
    _release(path, line)


def _held_by(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "released while it was being read; run again"
    except OSError as error:
        return f"unreadable ({error})"
    if raw[:2] in UTF16_BOMS:
        return raw.decode("utf-16", errors="replace").strip()
    for encoding in ("utf-8-sig", "gbk"):
        try:
            return raw.decode(encoding).strip()
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace").strip()


def _release(path: Path, line: str) -> None:
    def remove_if_ours() -> None:
        try:
            if path.read_text(encoding="utf-8") != line:
                return
        except FileNotFoundError:
            return
        except UnicodeDecodeError:
            return  # someone else wrote this file
        _unlink_if_present(path)

    _retry(remove_if_ours)


def _unlink_if_present(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _retry(action):
    """Run action again while Windows refuses it with PermissionError, then give up."""
    for attempt in range(1, RELEASE_ATTEMPTS + 1):
        try:
            return action()
        except PermissionError:
            if attempt == RELEASE_ATTEMPTS:
                raise
            time.sleep(RELEASE_PAUSE_S)

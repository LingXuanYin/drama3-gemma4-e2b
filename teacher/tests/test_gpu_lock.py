import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from datetime import datetime, timedelta
from pathlib import Path

import pytest

import teacher.gpu_lock as gpu_lock_module
from teacher.gpu_lock import A100_LOCK, A100_UUID, GpuBusyError, gpu_lock


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_holds_the_lock_for_the_body_and_writes_one_line(tmp_path):
    lock = tmp_path / "a100.lock"
    earliest = datetime.now() + timedelta(minutes=29)
    latest = datetime.now() + timedelta(minutes=31)

    with gpu_lock("bench run", 30, owner="sess", ticket="07", path=lock):
        text = read(lock)
        assert text.endswith("\n") and text.count("\n") == 1
        owner, ticket, purpose, eta = [part.strip() for part in text.split(" / ")]
        assert (owner, ticket, purpose) == ("sess", "07", "bench run")
        eta_time = datetime.strptime(eta.strip(), "%Y-%m-%d %H:%M")
        assert earliest - timedelta(minutes=1) <= eta_time <= latest

    assert not lock.exists()


def test_refuses_when_the_lock_exists_and_leaves_that_file_alone(tmp_path):
    lock = tmp_path / "a100.lock"
    other = "someone / 02 / training / 2026-11-26 23:00\n"
    lock.write_text(other, encoding="utf-8")

    with pytest.raises(GpuBusyError, match="someone / 02 / training"):
        with gpu_lock("bench", 30, path=lock):
            pytest.fail("the body must not run while the lock is held")

    assert read(lock) == other


def test_second_holder_is_refused_while_the_first_holds(tmp_path):
    lock = tmp_path / "a100.lock"

    with gpu_lock("first", 30, owner="A", path=lock):
        with pytest.raises(GpuBusyError, match="A / 01 / first"):
            with gpu_lock("second", 30, owner="B", path=lock):
                pytest.fail("the second holder must not enter")
        assert read(lock).startswith("A / 01 / first")

    assert not lock.exists()


def test_release_keeps_a_lock_file_someone_else_wrote(tmp_path):
    lock = tmp_path / "a100.lock"
    taken_over = "other / 02 / x / 2026-11-27 01:00\n"

    with gpu_lock("bench", 30, path=lock):
        lock.unlink()
        lock.write_text(taken_over, encoding="utf-8")

    assert read(lock) == taken_over


def test_releases_when_the_body_raises(tmp_path):
    lock = tmp_path / "a100.lock"

    with pytest.raises(RuntimeError, match="boom"):
        with gpu_lock("bench", 30, path=lock):
            raise RuntimeError("boom")

    assert not lock.exists()


def test_constants_name_the_a100_and_its_lock_file():
    assert A100_UUID == "GPU-00000000-0000-0000-0000-000000000100"
    assert A100_LOCK == Path("D:/drama3_data/locks/a100.lock")


def refusing_unlink(lock: Path, refusals: int):
    """Path.unlink that fails with PermissionError for the first `refusals` calls on `lock`,
    as Windows does while a reader has the file open."""
    real_unlink = Path.unlink
    left = {"count": refusals}

    def unlink(self, missing_ok=False):
        if self == lock and left["count"] > 0:
            left["count"] -= 1
            raise PermissionError(32, "The process cannot access the file", str(self))
        return real_unlink(self, missing_ok=missing_ok)

    return unlink


def test_a_failed_open_that_is_not_a_clash_leaves_the_other_lock_alone(tmp_path, monkeypatch):
    lock = tmp_path / "a100.lock"
    other = "someone / 02 / training / 2026-11-27 01:00\n"
    lock.write_text(other, encoding="utf-8")

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied", str(lock))

    monkeypatch.setattr(gpu_lock_module, "open", denied, raising=False)
    with pytest.raises(PermissionError):
        with gpu_lock("bench", 30, path=lock):
            pytest.fail("the body must not run")

    monkeypatch.undo()
    assert read(lock) == other


def test_release_waits_out_a_reader_that_holds_the_lock_file(tmp_path, monkeypatch):
    lock = tmp_path / "a100.lock"
    monkeypatch.setattr(gpu_lock_module, "RELEASE_PAUSE_S", 0, raising=False)
    monkeypatch.setattr(Path, "unlink", refusing_unlink(lock, refusals=2))

    with gpu_lock("bench", 30, path=lock):
        pass

    assert not lock.exists()


def test_a_lock_that_cannot_be_removed_is_reported_as_an_error(tmp_path, monkeypatch):
    lock = tmp_path / "a100.lock"
    monkeypatch.setattr(gpu_lock_module, "RELEASE_ATTEMPTS", 3, raising=False)
    monkeypatch.setattr(gpu_lock_module, "RELEASE_PAUSE_S", 0, raising=False)
    monkeypatch.setattr(Path, "unlink", refusing_unlink(lock, refusals=10))

    with pytest.raises(PermissionError):
        with gpu_lock("bench", 30, path=lock):
            pass

    assert lock.exists()


def test_a_refused_release_does_not_hide_the_body_error(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "a100.lock"
    monkeypatch.setattr(gpu_lock_module, "RELEASE_ATTEMPTS", 2, raising=False)
    monkeypatch.setattr(gpu_lock_module, "RELEASE_PAUSE_S", 0, raising=False)
    monkeypatch.setattr(Path, "unlink", refusing_unlink(lock, refusals=10))

    with pytest.raises(RuntimeError, match="boom"):
        with gpu_lock("bench", 30, path=lock):
            raise RuntimeError("boom")

    assert "not removed" in capsys.readouterr().err


@pytest.mark.parametrize("encoding", ["utf-16", "gbk"])
def test_a_foreign_lock_in_another_encoding_is_reported_as_busy(tmp_path, encoding):
    lock = tmp_path / "a100.lock"
    other = "someone / 02 / 训练 / 2026-11-27 01:00\n"
    lock.write_bytes(other.encode(encoding))

    with pytest.raises(GpuBusyError, match="someone / 02"):
        with gpu_lock("bench", 30, path=lock):
            pytest.fail("the body must not run while the lock is held")

    assert lock.read_bytes() == other.encode(encoding)

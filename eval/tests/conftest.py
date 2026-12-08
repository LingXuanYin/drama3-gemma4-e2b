"""测试环境：不碰 GPU，也不碰真锁（D:/drama3_data/locks/ 下的 a100.lock、v100.lock）。

CUDA_VISIBLE_DEVICES 固定成 -1，任何卡都不可见；D3_TEST_GPU=1 才保留调用方设定的值（那是以后在 GPU 上测的时候用，
设 UUID，不要用编号）。两张卡的锁文件每个测试都指到临时目录；要测真实的默认锁路径的测试自己 delenv。
"""

from __future__ import annotations

import os

import pytest

if os.environ.get("D3_TEST_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


@pytest.fixture(autouse=True)
def _restore_visible_devices():
    """pin_visible 直接写 os.environ，monkeypatch 撤不掉它：每个测试结束时恢复成进来时的值。"""
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    yield
    if before is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = before


@pytest.fixture(autouse=True)
def _scratch_gpu_locks(tmp_path_factory, monkeypatch):
    scratch = tmp_path_factory.mktemp("gpu-locks")
    monkeypatch.setenv("D3_A100_LOCK", str(scratch / "a100.lock"))
    monkeypatch.setenv("D3_V100_LOCK", str(scratch / "v100.lock"))

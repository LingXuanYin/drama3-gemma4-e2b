"""GPU 测试的替身：假的 torch.cuda，只够 gpu.check_card 用。不碰真卡。"""

from __future__ import annotations

from types import SimpleNamespace

GIB = 2**30


def fake_torch(name="NVIDIA A100-SXM2-32GB", free=10 * GIB, available=True, lost=False):
    """sys.modules["torch"] 的替身。free 是空闲显存（字节）；lost 模拟掉卡（mem_get_info 抛 RuntimeError）。"""

    def mem_get_info(index):
        if lost:
            raise RuntimeError("CUDA error: GPU is lost")
        return (free, 32 * GIB)

    cuda = SimpleNamespace(
        is_available=lambda: available,
        get_device_name=lambda index: name,
        mem_get_info=mem_get_info,
    )
    return SimpleNamespace(cuda=cuda)

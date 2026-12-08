"""GPU 相关的错误类型，和「这是不是设备类错误」的判断。

单独成模块：badcase.core 要用它，而 d3eval.gpu 会 import badcase 包，放进 gpu.py 会循环。
"""

from __future__ import annotations


class GpuError(RuntimeError):
    """所选卡开跑前就不可用：看不到、名字对不上、掉卡、显存不够，或者调用方设的 CUDA_VISIBLE_DEVICES 对不上。什么都不写。"""


class UnknownGpu(GpuError):
    """--gpu-uuid 或 D3_GPU_UUID 给的不是表里的卡（或者是空的）。这是用法错误，拿锁之前就报。"""


class DeviceFailure(RuntimeError):
    """运行中设备出错（CUDA 错误、显存不够、掉卡、ORT 执行提供者失败）。不是这条音频的问题：整轮停下，不记成某一条的错误。"""


# 消息里有这些字样就是设备类错误，不看异常的基类：onnxruntime 的 Fail、RuntimeException、EPFail 直接继承 Exception，不是 RuntimeError（1.20.1 实测）。
# CUDA、CUDNN、CUBLAS 是 CUDA 库报的错，ORT 和 torch 都原样带着（"CUDA failure 700"、"CUDA out of memory"）；
# NVIDIA driver、GPU is lost 是驱动和掉卡；EP_FAIL 是 ORT 执行提供者失败的码（"[ONNXRuntimeError] : 11 : EP_FAIL : ..."）；
# Failed to allocate memory 是 ORT 内存 arena 分配失败（显存或内存不够，按 OOM 算）。
_DEVICE_MARKERS = (
    "CUDA", "CUDNN", "cuDNN", "CUBLAS", "cuBLAS", "NVIDIA driver", "GPU is lost", "EP_FAIL", "Failed to allocate memory",
)
# 类型名：torch.cuda.OutOfMemoryError、onnxruntime 的 EPFail（这两个消息里未必带标记）。
_DEVICE_CLASS_NAMES = frozenset({"OutOfMemoryError", "EPFail"})


_CHAIN_DEPTH = 4


def _chain(exc: BaseException) -> list[BaseException]:
    """exc，以及它底下的 __cause__ / __context__（最多 _CHAIN_DEPTH 层，不循环）。
    包装器会把底层的设备错误改写成别的异常：pyannote 3.2 的 Inference.infer 把 CUDA OOM 改成 MemoryError（"batch_size … too large"），
    原来的 RuntimeError 挂在 __context__ 上。只看最外层就漏了它。"""
    links: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and len(links) < _CHAIN_DEPTH and not any(cur is seen for seen in links):
        links.append(cur)
        cur = cur.__cause__ or cur.__context__
    return links


def describe_error(exc: BaseException) -> str:
    """一行的说明：类型名加消息；底下还有链就接着写「| caused by 类型名: 消息」。换行和连续空白压成一个空格。报错只占一行。"""
    text = " | caused by ".join(f"{type(link).__name__}: {link}" for link in _chain(exc))
    return " ".join(text.split())


def _is_device_link(exc: BaseException) -> bool:
    if isinstance(exc, (GpuError, DeviceFailure)):
        return True
    if type(exc).__name__ in _DEVICE_CLASS_NAMES:
        return True
    text = str(exc)
    return any(marker in text for marker in _DEVICE_MARKERS)


def is_device_error(exc: BaseException) -> bool:
    """设备类错误？exc 和它底下的链（见 _chain）里任何一层的类型名或消息标记对上，就是。不看基类。
    拿不准的算非设备：它只记到那一条音频上（单条音频的错误照旧）。"""
    return any(_is_device_link(link) for link in _chain(exc))

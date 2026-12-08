"""说话人 embedding 的入口：官方 ECAPA-WavLM，和 SIM 打分用同一个模型（d3eval.sim.OfficialSim）。

SpeakerUnavailable：模型或依赖不可用。调用方把它记为不完整（fail closed），不能当作通过。
open_embedder：加载失败时不抛出，返回 UnavailableEmbedder（它的 embed 每次都抛 SpeakerUnavailable），和 acoustic 一样。
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from d3eval import gpu
from d3eval.paths import Layout, layout
from d3eval.sim import OfficialSim, load_official_model


class SpeakerUnavailable(RuntimeError):
    """说话人模型不可用：权重、官方仓库或依赖缺，或加载失败。"""


class UnavailableEmbedder:
    fingerprint = "unavailable"

    def __init__(self, reason: str):
        self.reason = reason

    def embed(self, x, sr: int):
        raise SpeakerUnavailable(self.reason)


def cosine(a, b) -> float:
    return OfficialSim.cosine(a, b)


def open_embedder(
    device: str = "cpu",
    threads: int = 8,
    lay: Layout | None = None,
    log: Callable[[str], None] | None = None,
    gpu_uuid: str | None = None,
):
    """OfficialSim，或者（任何一步不成时）UnavailableEmbedder。不会抛 SpeakerUnavailable 之外的异常。
    device="cuda"：先选卡（gpu_uuid，否则 A100）、钉住 CUDA_VISIBLE_DEVICES、核对卡在、名字对、有 2 GiB 余量，
    再把模型装到所选卡上（在这里装，装不上就是 UnavailableEmbedder，调用方退出码 5）。不回退到 CPU。
    显存的门槛由调用方在开跑前核对（badcase 的 cli 把声学和说话人的需求相加），这里不重复。
    指纹带卡的名字，和声学一样：GPU 的分数和 CPU 不逐位相同，两边的记录分开。"""
    log = log or (lambda _msg: None)
    card = None
    try:
        if device == "cuda":
            card = gpu.resolve(gpu_uuid)
            gpu.pin_visible(card)  # import torch 之前
            import torch

            gpu.check_card(torch, card, need_bytes=0)
        target = "cuda:0" if card is not None else device  # 钉住以后，所选卡就是 cuda:0
        model = load_official_model(lay or layout(), target, threads, log)
        if card is not None:
            model.model.to(target)
            model.fingerprint = model.fingerprint + gpu.cuda_tag(card)
        return model
    except gpu.GpuError as exc:
        return UnavailableEmbedder(str(exc))
    except Exception as exc:  # 权重缺、官方仓库缺、依赖缺、装不上：照实记为不可用，不当通过
        return UnavailableEmbedder(f"{type(exc).__name__}: {exc}")


FIXED_SECONDS = 4.0
FIXED_SAMPLES = int(FIXED_SECONDS * 16000)


def fixed_length(x, n: int = FIXED_SAMPLES):
    """16 kHz 单声道一维数组 -> 恰好 n 个采样：比 n 长就取中间 n 个，比 n 短就重复拼接后取前 n 个。"""
    if len(x) >= n:
        start = (len(x) - n) // 2
        return x[start:start + n]
    return np.tile(x, -(-n // len(x)))[:n]


def embed_fixed(forward, items, load, batch: int = 64, workers: int = 16):
    """批量嵌入，给 dedup 和评测 prompt 用。

    load(item) -> 16 kHz 单声道 float32，在线程池里读；每条 fixed_length 到 FIXED_SECONDS（4 s）。长度全相同，
    每 batch 条只调用一次 forward(np.ndarray [B, FIXED_SAMPLES]) -> [B, D]，不需要 padding mask。返回 [len(items), D]。
    注意：0.75 的 dedup 阈值是在完整长度的 embedding 上标定的，这条路径用 4 s 的中心截取（或重复补齐），和标定时的
    条件不同；阈值没有重新标定。旧的逐条路径（OfficialSim.embed）原样保留，给其他调用方用。
    """
    from concurrent.futures import ThreadPoolExecutor

    chunks = [items[start:start + batch] for start in range(0, len(items), batch)]
    out = []
    with ThreadPoolExecutor(workers) as pool:
        def submit(chunk):
            return [pool.submit(lambda item: fixed_length(load(item)), item) for item in chunk]

        pending = submit(chunks[0]) if chunks else []
        for k in range(len(chunks)):
            clips = np.stack([f.result() for f in pending])
            pending = submit(chunks[k + 1]) if k + 1 < len(chunks) else []  # 下一块的读盘和这一块的前向重叠
            out.append(np.asarray(forward(clips)))
    return np.concatenate(out)

"""UTMOS 打分：balacoon/utmos 的 utmos.jit。预处理照 sglang-omni benchmarks/metrics/utmos.py：
单声道、16 kHz、乘 32767 截到 int16、形状 (1, T)，分数取模型输出的均值。

只用 lay.utmos_jit 这个已经在盘上的文件，不下载。
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable

from d3eval.audio import require_audio

SAMPLE_RATE = 16000
CUDA_DEVICE_LITERAL = b'torch.device("cuda:0")'  # 归档的 code/ 里写死的设备（明文 TorchScript）
CPU_DEVICE_LITERAL = b'torch.device("cpu")'


class UtmosScorer:
    """predictor 是 TorchScript 模型（输入 int16 (1, T)）。模型构造一次，单条调用。"""

    def __init__(self, predictor: Any, device: str):
        self.predictor = predictor
        self.device = device

    def score(self, wav: str | Path) -> float:
        require_audio(wav)  # empty or unreadable audio never reaches the model
        import torch
        import torchaudio

        wave, sr = torchaudio.load(str(wav))
        if wave.shape[0] > 1:
            wave = wave.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
        wave_int16 = (wave * 32767).clamp(-32768, 32767).to(torch.int16).to(self.device)
        with torch.no_grad():
            score = self.predictor(wave_int16)
        return float(score.mean().item())

    def close(self) -> None:
        self.predictor = None


def retarget_jit_to_cpu(src: str | Path, dst: str | Path) -> int:
    """把 TorchScript 归档 code/ 里写死的 torch.device("cuda:0") 换成 torch.device("cpu")，写到 dst。返回替换处数。

    balacoon/utmos 的 utmos.jit 把输入和 zeros_like 的设备写死成 cuda:0，CPU 上第一步就会报错。
    只改 code/ 下 .py 的文本；权重、常量等其余成员原样拷贝，压缩方式逐成员保留。原文件不动。
    """
    src, dst = Path(src), Path(dst)
    tmp = dst.with_name(dst.name + ".part")
    replaced = 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w") as zout:
        for info in zin.infolist():
            out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            out_info.compress_type = info.compress_type
            out_info.external_attr = info.external_attr
            if info.filename.endswith(".py") and "/code/" in info.filename:
                data = zin.read(info)
                replaced += data.count(CUDA_DEVICE_LITERAL)
                zout.writestr(out_info, data.replace(CUDA_DEVICE_LITERAL, CPU_DEVICE_LITERAL))
            else:
                with zin.open(info) as fin, zout.open(out_info, "w", force_zip64=True) as fout:
                    shutil.copyfileobj(fin, fout, 1 << 20)
    with zipfile.ZipFile(tmp) as check:
        for info in check.infolist():
            if info.filename.endswith(".py") and "/code/" in info.filename and b"cuda" in check.read(info):
                tmp.unlink()
                raise RuntimeError(f"{info.filename} still mentions cuda after retargeting {src}")
    os.replace(tmp, dst)
    return replaced


def cpu_copy_path(jit_path: str | Path) -> Path:
    jit_path = Path(jit_path)
    return jit_path.with_name(jit_path.stem + ".cpu.jit")


def ensure_cpu_copy(jit_path: str | Path) -> Path:
    """CPU 用的设备替换副本，和原文件放在同一目录。原文件更新以后自动重做。"""
    jit_path = Path(jit_path)
    dst = cpu_copy_path(jit_path)
    if not dst.is_file() or dst.stat().st_mtime < jit_path.stat().st_mtime:
        retarget_jit_to_cpu(jit_path, dst)
    return dst


def load_utmos(
    jit_path: str | Path, device: str = "cpu", threads: int = 8, log: Callable[[str], None] = print
) -> UtmosScorer:
    import torch

    torch.set_num_threads(threads)
    path = Path(jit_path)
    if device == "cpu":
        path = ensure_cpu_copy(path)
    predictor = torch.jit.load(str(path), map_location=device)
    predictor.eval()
    log(
        f"[utmos] {path.name} loaded: device={device} torch_threads={torch.get_num_threads()} "
        f"cuda_available={torch.cuda.is_available()}"
    )
    return UtmosScorer(predictor=predictor, device=device)

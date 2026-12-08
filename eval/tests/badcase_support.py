"""badcase 测试的合成素材：像语音的信号、低频嗡声、静音、wav 写入、cer.jsonl 形状的 ASR 行。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def speech_like(seconds: float, sr: int = 16000, rms_dbfs: float = -20.0) -> np.ndarray:
    """像语音的信号：基频 130–150 Hz 缓慢滑动，1/k² 谐波，3 Hz 音节包络（低谷约 -14 dB，不产生静音帧）。
    整段 RMS 归一到 rms_dbfs。"""
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    f0 = 140.0 + 10.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = np.zeros(n)
    for k in range(1, 9):
        if k * 150 < sr / 2:
            x += np.sin(k * phase) / (k * k)
    x *= 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t)
    rms = np.sqrt(np.mean(x * x))
    return x * (10 ** (rms_dbfs / 20) / rms)


def hum(seconds: float, sr: int = 16000, freq: float = 30.0, rms_dbfs: float = -36.0) -> np.ndarray:
    """低频嗡声（默认 30 Hz，低于 60 Hz 高通），RMS 为 rms_dbfs。"""
    t = np.arange(int(round(seconds * sr))) / sr
    amp = 10 ** (rms_dbfs / 20) * np.sqrt(2)
    return amp * np.sin(2 * np.pi * freq * t)


def silence(seconds: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(round(seconds * sr)))


def _scaled_to_rms(x: np.ndarray, rms_dbfs: float) -> np.ndarray:
    return x * (10 ** (rms_dbfs / 20) / np.sqrt(np.mean(x * x)))


def tone(seconds: float, sr: int = 16000, freq: float = 300.0, rms_dbfs: float = -35.0) -> np.ndarray:
    """稳定的单频音（嗡声、风扇这类）。"""
    t = np.arange(int(round(seconds * sr))) / sr
    return np.sin(2 * np.pi * freq * t) * 10 ** (rms_dbfs / 20) * np.sqrt(2)


def white_noise(seconds: float, sr: int = 16000, rms_dbfs: float = -35.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _scaled_to_rms(rng.standard_normal(int(round(seconds * sr))), rms_dbfs)


def lowpass_noise(
    seconds: float, sr: int = 16000, cutoff_hz: float = 1000.0, rms_dbfs: float = -35.0, seed: int = 0
) -> np.ndarray:
    """低通噪声：白噪声过 4 阶 Butterworth 低通，首尾各丢 0.2 s 的滤波瞬态。"""
    from scipy.signal import butter, sosfiltfilt

    n = int(round(seconds * sr))
    pad = int(0.2 * sr)
    sos = butter(4, cutoff_hz, btype="lowpass", fs=sr, output="sos")
    rng = np.random.default_rng(seed)
    y = sosfiltfilt(sos, rng.standard_normal(n + 2 * pad))[pad : pad + n]
    return _scaled_to_rms(y, rms_dbfs)


def write_wav(path: Path, x: np.ndarray, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
    return path


def asr_row(
    hyp_text: str,
    ref_text: str,
    *,
    rid: str = "x",
    cer: float | None = None,
    timestamps: list | None = None,
) -> dict:
    """cer.jsonl 的一行。hyp_norm / ref_norm 是按字用空格隔开的串（测试里直接按字切）。"""
    return {
        "id": rid,
        "cer": cer,
        "hyp_text": hyp_text,
        "hyp_norm": " ".join(hyp_text),
        "ref_norm": " ".join(ref_text),
        "timestamps": timestamps,
    }


def pyannote_style_oom() -> BaseException:
    """pyannote 3.2 的 Inference.infer（refqc-gpu）：CUDA OOM 的 RuntimeError 被改写成 MemoryError，原来的挂在 __context__ 上。"""
    try:
        try:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        except RuntimeError:
            raise MemoryError(
                "batch_size (32) is probably too large. Try with a smaller value until memory error disappears."
            )
    except MemoryError as exc:
        return exc

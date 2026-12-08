"""人工加混响、加噪声：检测器的对照样本（自检、阈值标定、试听页）。只用 numpy / scipy，不依赖模型。

混响：指数衰减噪声的房间脉冲响应（RIR）。直达声幅度为 1，之后的尾部总能量 = 10^(-DRR/10)，
幅度包络每 RT60 秒下降 60 dB。rir_c50_db() 直接从 RIR 算出真 C50（前 50 ms 能量 / 之后能量，dB），
用来和 Brouhaha 测到的 C50 对照。
噪声：白噪声或粉红噪声，按整条信号的 RMS 定 SNR。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

C50_WINDOW_S = 0.05
_LN1000 = float(np.log(1000.0))


def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def rir_exponential(rt60_s: float, *, drr_db: float = 10.0, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """指数衰减噪声 RIR。第 0 点是直达声（1.0），尾部能量 = 10^(-drr_db/10)。长度 1.5 × RT60。"""
    if rt60_s <= 0:
        raise ValueError(f"rt60_s must be positive, got {rt60_s}")
    rng = np.random.default_rng(seed)
    n = int(round(1.5 * rt60_s * sr)) + 1
    t = np.arange(n) / sr
    env = np.exp(-_LN1000 * t / rt60_s)  # 幅度：每 RT60 下降 60 dB
    tail_energy = 10.0 ** (-drr_db / 10.0)
    # sum(env^2) ≈ sr * RT60 / (2 ln 1000)，据此定噪声方差，使尾部能量 = tail_energy
    sigma2 = tail_energy / (sr * rt60_s / (2.0 * _LN1000))
    h = rng.standard_normal(n) * np.sqrt(sigma2) * env
    h[0] = 1.0
    return h


def rir_c50_db(h: np.ndarray, sr: int = 16000) -> float:
    """RIR 本身的 C50：前 50 ms 能量 / 之后能量，dB。"""
    n50 = int(round(C50_WINDOW_S * sr))
    early = float(np.sum(h[:n50] ** 2))
    late = float(np.sum(h[n50:] ** 2))
    return float(10.0 * np.log10(early / late))


def add_reverb(x: np.ndarray, *, rt60_s: float, drr_db: float = 10.0, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """卷积 RIR，输出电平匹配输入的 RMS（只改混响，不改整体响度）。"""
    h = rir_exponential(rt60_s, drr_db=drr_db, sr=sr, seed=seed)
    y = fftconvolve(np.asarray(x, dtype=np.float64), h)[: len(x)]
    ry = rms(y)
    return y * (rms(x) / ry) if ry > 0 else y


def add_noise(x: np.ndarray, *, snr_db: float, color: str = "white", sr: int = 16000, seed: int = 0) -> np.ndarray:
    """加白噪声或粉红噪声，按整条信号的 RMS 比定 SNR。"""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x))
    if color == "pink":
        spec = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(len(noise), d=1.0 / sr)
        freqs[0] = freqs[1] if len(freqs) > 1 else 1.0
        noise = np.fft.irfft(spec / np.sqrt(freqs), n=len(noise))
    elif color != "white":
        raise ValueError(f"unknown noise colour: {color}")
    target = rms(x) / (10.0 ** (snr_db / 20.0))
    noise = noise * (target / rms(noise))
    return x + noise


def safe_scale(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """峰值超过 0.99 时整体缩小到 peak，避免写成 PCM 时削波（只缩放，不改相对电平）。"""
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return y * (peak / m) if m > 0.99 else y

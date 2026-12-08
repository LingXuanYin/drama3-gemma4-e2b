"""说话人分析用的音频读取和切片。读取沿用 badcase.waveform.read_wav（单声道、有限值，读不了抛 BadWav）。"""

from __future__ import annotations

import numpy as np


def read_mono(path) -> tuple[np.ndarray, int]:
    """float32 单声道和采样率。与官方 verification() 读到的样本相同（librosa.load 也是 float32）。"""
    from d3eval.badcase.waveform import read_wav

    x, sr = read_wav(path)
    return x.astype(np.float32), sr


def sample_range(start_s: float, end_s: float, sr: int, n: int) -> tuple[int, int]:
    a = min(max(0, int(round(start_s * sr))), n)
    b = min(max(a, int(round(end_s * sr))), n)
    return a, b

"""音频探测：帧数、时长，以及读不出来的文件和没有内容的音频。只读文件头，不解码。

教师一开头就 EOS 时，返回的是 0 采样的合法 wav（engine 里 codes 为空 → np.zeros(0) → _encode_wav 写出 44 字节的头）。
EOS 在第一个 codec 帧之后时，是很短的一段（codec 的帧长仓库里没有，没查）。探测（CPU，真实模型）：
SIM 在 960 个采样（24 kHz，40 ms）以下报错，UTMOS 在 480 个采样（20 ms）以下报错，CER 只在 1 个采样时报错。
所以不到 MIN_SCORABLE_SECONDS 的音频和 0 帧一样按空音频处理：CER 全删，SIM 和 UTMOS 不打分。
读不出来的文件（损坏、截断、不是音频）单独计数。
"""

from __future__ import annotations

from pathlib import Path

# 模型能打分的最短时长（秒）。高于探测中 SIM、UTMOS 报错的边界，100 ms 本身探测时已经正常。
MIN_SCORABLE_SECONDS = 0.1


class UnreadableAudio(ValueError):
    """文件读不出来：损坏、截断、不是音频。"""


class EmptyAudio(ValueError):
    """没有可以打分的内容：0 帧，或者时长短于 MIN_SCORABLE_SECONDS。"""


def _info(path: str | Path) -> tuple[int, int]:
    """(帧数, 采样率)。读不出来就抛 UnreadableAudio。"""
    import soundfile as sf

    path = Path(path)
    try:
        info = sf.info(str(path))
    except Exception as exc:  # libsndfile raises LibsndfileError (a RuntimeError) for anything it cannot open
        raise UnreadableAudio(f"cannot read audio {path}: {exc}") from exc
    return int(info.frames), int(info.samplerate)


def frame_count(path: str | Path) -> int:
    """音频的帧数（0 = 空音频）。读不出来就抛 UnreadableAudio。"""
    return _info(path)[0]


def is_empty_audio(path: str | Path) -> bool:
    """0 帧，或者时长短于 MIN_SCORABLE_SECONDS：没有可以打分的内容。读不出来就抛 UnreadableAudio。"""
    frames, rate = _info(path)
    return frames == 0 or frames / rate < MIN_SCORABLE_SECONDS


def require_audio(path: str | Path) -> None:
    """SIM 和 UTMOS 的输入要求：不能是空音频（含太短的），也不能读不出来。"""
    if is_empty_audio(path):
        raise EmptyAudio(f"empty or shorter than {MIN_SCORABLE_SECONDS} s, nothing to score: {path}")

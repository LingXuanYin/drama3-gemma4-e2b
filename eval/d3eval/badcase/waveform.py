"""波形类分数：只看音频本身。分数在这里算并落盘；标签在 core.label() 里按 Thresholds 判。

下面的常数是分数的定义（改了要重算分数，所以记录里带 ANALYZER_VERSION），不是标签阈值：
- 50 ms 帧 RMS。静音先过 60 Hz 高通（4 阶 Butterworth，零相位），<60 Hz 的嗡声不会被当成语音（§6 m PR#1082）。
- 静音两套判据分开存分数：绝对 RMS < 0.003（§6，约 -50 dBFS）；相对：<= 本条 95 分位减 35 dB（§6 v#9157）。
- 平稳段：高通后的 50 ms 帧电平，1 s 窗（20 帧）内标准差 < 1 dB，且窗内没有静音帧；记连续覆盖的最长时长。
  真人录音（2020 条）上 1 dB 截止下没有平稳段；放宽到 1.5 dB 最长 1.45 s，2.5 dB 最长 2.10 s（≥4 s 仍为 0）。
  单频和白噪声、1 kHz 和 500 Hz 的低通噪声都能抓到；
  窄带低通（300 Hz 以下）的帧电平本身起伏超过 1 dB，抓不到（这一类要靠别的判据或改窗长）。
- 开头过冲：开头 100 ms 的 RMS 相对非静音帧的 RMS（dB）。
- 结尾 click：结尾 50 ms 里最大的一阶差分，相对语音段（不含结尾）差分的 p99.9，取 dB。
- 削波：|x| ≥ 0.999。
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

FRAME_S = 0.050
HIGHPASS_HZ = 60.0
ABS_SILENCE_RMS = 0.003
REL_SILENCE_DB = 35.0
STATIONARY_WINDOW_S = 1.0
STATIONARY_STD_DB = 1.0
ONSET_WINDOW_S = 0.100
TAIL_WINDOW_S = 0.050
CLIP_LEVEL = 0.999
DB_FLOOR = -200.0


class BadWav(ValueError):
    """读不了的音频：读不开、多声道、含非有限值。（0 帧的音频不算读不了，见 empty_audio。）"""


def read_wav(path) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    except (RuntimeError, ValueError, OSError) as exc:
        raise BadWav(f"cannot read {path}: {exc}") from exc
    if data.shape[1] != 1:
        raise BadWav(f"expected mono audio, got {data.shape[1]} channels: {path}")
    x = data[:, 0]
    if not np.all(np.isfinite(x)):
        raise BadWav(f"non-finite samples: {path}")
    return x, int(sr)


def _db(amplitude: float) -> float:
    if amplitude <= 0:
        return DB_FLOOR
    return max(20.0 * float(np.log10(amplitude)), DB_FLOOR)


def _longest_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int((ends - starts).max())


def _highpass(x: np.ndarray, sr: int) -> np.ndarray:
    if x.size <= 64 or sr <= 2 * HIGHPASS_HZ:
        return x
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def _frame_rms(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    """每帧 RMS、每帧样本数（末尾不足一帧按实际样本数算）、帧长（样本）。"""
    hop = max(1, int(round(FRAME_S * sr)))
    starts = np.arange(0, x.size, hop)
    counts = np.minimum(hop, x.size - starts)
    sumsq = np.add.reduceat(x * x, starts)
    return np.sqrt(sumsq / counts), counts, hop


def _silence_span(silent: np.ndarray, counts: np.ndarray, hop: int, n: int, sr: int) -> dict:
    """一套判据下的静音：开头、结尾、最长内部（秒），以及静音样本占比。"""
    speech = np.flatnonzero(~silent)
    ratio = float(counts[silent].sum()) / n
    if speech.size == 0:
        total = n / sr
        return {"lead": total, "tail": total, "internal": 0.0, "ratio": 1.0}
    first, last = int(speech[0]), int(speech[-1])
    lead = first * hop / sr
    tail = (n - min((last + 1) * hop, n)) / sr
    internal = _longest_run(silent[first : last + 1]) * hop / sr
    return {"lead": lead, "tail": tail, "internal": internal, "ratio": ratio}


def _steady_run_s(rms: np.ndarray, hop: int, sr: int) -> float:
    """连续平稳段的最长覆盖时长（秒）。窗内有任一静音帧（含数字零）的窗不算平稳。"""
    width = max(1, int(round(STATIONARY_WINDOW_S / FRAME_S)))
    if rms.size < width:
        return 0.0
    db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    levels = np.lib.stride_tricks.sliding_window_view(db, width)
    quiet = np.lib.stride_tricks.sliding_window_view(rms, width).min(axis=1) < ABS_SILENCE_RMS
    steady = (levels.std(axis=1) < STATIONARY_STD_DB) & ~quiet
    run = _longest_run(steady)
    if run == 0:
        return 0.0
    return (run + width - 1) * hop / sr


def measure(x: np.ndarray, sr: int) -> tuple[dict, list[dict]]:
    """单声道 float64 信号 → (波形分数, 没跑的检查)。"""
    n = x.size
    scores: dict = {"duration_s": n / sr}
    if n == 0:
        scores["empty_audio"] = 1.0
        skipped = "empty audio"
        return scores, [{"check": check, "reason": skipped} for check in
                        ("silence", "stationary", "clipping", "loudness", "onset", "click")]
    not_evaluated: list[dict] = []
    scores["empty_audio"] = 0.0
    scores["rms_dbfs"] = _db(float(np.sqrt(np.mean(x * x))))

    rms, counts, hop = _frame_rms(_highpass(x, sr), sr)
    abs_silent = rms < ABS_SILENCE_RMS
    p95 = float(np.percentile(rms, 95))
    rel_silent = rms <= p95 * 10 ** (-REL_SILENCE_DB / 20)
    for tag, silent in (("abs", abs_silent), ("rel", rel_silent)):
        span = _silence_span(silent, counts, hop, n, sr)
        scores[f"lead_silence_{tag}_s"] = span["lead"]
        scores[f"tail_silence_{tag}_s"] = span["tail"]
        scores[f"max_internal_silence_{tag}_s"] = span["internal"]
        scores[f"silence_ratio_{tag}"] = span["ratio"]

    scores["stationary_run_s"] = _steady_run_s(rms, hop, sr)  # 与静音判据同一套（高通后）：<60 Hz 的嗡声归静音

    clipped = np.abs(x) >= CLIP_LEVEL
    scores["clip_ratio"] = float(clipped.mean())
    scores["clip_max_run"] = float(_longest_run(clipped))

    speech_samples = np.repeat(~abs_silent, hop)[:n]
    if speech_samples.any():
        speech_rms = float(np.sqrt(np.mean(x[speech_samples] ** 2)))
        head = x[: max(1, int(round(ONSET_WINDOW_S * sr)))]
        scores["onset_overshoot_db"] = _db(float(np.sqrt(np.mean(head * head)))) - _db(speech_rms)
    else:
        not_evaluated.append({"check": "onset", "reason": "no non-silent frames"})

    tail_n = int(round(TAIL_WINDOW_S * sr))
    click = None
    if n > tail_n + 2 and speech_samples.any():
        diffs = np.abs(np.diff(x))  # diffs[i] 是 x[i+1] 与 x[i] 的差
        tail_diffs = diffs[n - tail_n - 1 :]
        ref_diffs = diffs[: n - tail_n - 1][speech_samples[1 : n - tail_n]]
        if ref_diffs.size:
            p999 = float(np.percentile(ref_diffs, 99.9))
            if p999 > 0:
                click = _db(float(tail_diffs.max())) - _db(p999)
    if click is None:
        not_evaluated.append({"check": "click", "reason": "no speech before the last 50 ms"})
    else:
        scores["tail_click_db"] = click
    return scores, not_evaluated

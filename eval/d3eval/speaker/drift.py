"""单角色音色漂移（drift）和整条的音色比对（voice）。

切窗：音频按停顿切成约 3–5 秒的窗（窗数 n = round(总长 / DRIFT_TARGET_S)，理想切点是等分点，±PAUSE_SNAP_S 内有停顿就切在停顿中心）。
静音窗跳过：语音帧（非静音，判据与 waveform 一致）占比低于 SPEECH_FRAC_MIN 的窗不进任何分数（如实计在 drift_n_skipped_silent）。
保留下来的窗不足两个的，drift 记为未评。

drift 的分数（窗 = 保留下来的窗；ê 为 L2 归一化的窗 embedding）：
  drift_window_gap  不依赖参考：1 − min_i cos(ê_i, 其余窗的中心)。两窗时即 1 − cos(ê_1, ê_2)。高 = 某一窗和其余窗不像。
  有参考时另有：
  drift_whole_sim   保留部分（无跳过即整条）对参考的 SIM；
  drift_min_sim     各窗对参考的 SIM 最低值；
  drift_gap         drift_whole_sim − drift_min_sim（参考为 zh 时才判，见 Thresholds）。
voice 的分数（只要有参考、单角色就算，与切窗无关）：
  voice_sim         语音帧拼起来的整条（去掉静音帧，不切窗）对参考的 SIM。语音不足 VOICE_MIN_SPEECH_S 的不算（未评）。
语种标记（drift 和 voice 的开关都读它）：lang_target_zh / lang_target_en（目标文字）、lang_ref_zh / lang_ref_en（参考文字，有参考时才有）。
语种按占多数的脚本判（language_of）：判不了（两边一样多、或都没有）时 drift 和 voice 都记未评，写明原因，不静默。

PAUSE_*、窗长、SPEECH_FRAC_MIN 是分数的定义（改了要 SPEAKER_VERSION 加一）；阈值在 Thresholds，标定见 eval/tools/calibrate_speaker.py。
"""

from __future__ import annotations

import re

import numpy as np

from d3eval.gpu_errors import DeviceFailure, describe_error, is_device_error
from d3eval.speaker.audio import read_mono, sample_range
from d3eval.speaker.embedder import SpeakerUnavailable, cosine

CHECK = "drift"
CHECK_VOICE = "voice"
DRIFT_TARGET_S = 4.0
DRIFT_WINDOW_MIN_S = 3.0  # 约：停顿对齐时窗可能略短或略长
DRIFT_WINDOW_MAX_S = 5.0
PAUSE_MIN_S = 0.15
PAUSE_SNAP_S = 0.75
SPEECH_FRAC_MIN = 0.5  # 窗里语音帧占比低于它即为静音窗，跳过
VOICE_MIN_SPEECH_S = 1.0  # 语音帧拼起来不足它，整条的音色比对不跑（太短的 embedding 不稳）
NO_REFERENCE_VOICE = "no reference audio: voice check not run"
NO_REFERENCE_DRIFT = (
    "no reference audio: drift not judged (drift_gap needs a reference, drift_window_gap needs the reference language)"
)
NO_REFERENCE_LANGUAGE = (
    "reference transcript language undetermined (Chinese and Latin units tie or are absent): zh and en gates not applied"
)
_LATIN_RUN = re.compile(r"[A-Za-z]+")  # 一段拉丁字母（一个词）是一个单位


def _note(check: str, reason: str) -> dict:
    """not_evaluated 和 incomplete 的条目长一样：区别只在放进哪个列表。"""
    return {"check": check, "reason": reason}


def _silent_frames(x: np.ndarray, sr: int) -> tuple[int, np.ndarray]:
    """每帧是否静音。判据与 waveform 的相对、绝对两条里较松的那条一致。返回 (帧长（样本）, 静音掩码)。"""
    from d3eval.badcase.waveform import ABS_SILENCE_RMS, FRAME_S, REL_SILENCE_DB

    hop = max(1, int(round(FRAME_S * sr)))
    if x.size == 0:
        return hop, np.zeros(0, dtype=bool)
    starts = np.arange(0, x.size, hop)
    counts = np.minimum(hop, x.size - starts)
    rms = np.sqrt(np.add.reduceat(x.astype(np.float64) ** 2, starts) / counts)
    threshold = max(ABS_SILENCE_RMS, float(np.percentile(rms, 95)) * 10 ** (-REL_SILENCE_DB / 20))
    return hop, rms < threshold


def pause_centers(x: np.ndarray, sr: int) -> list[float]:
    """内部停顿（前后都有声音、长度 ≥ PAUSE_MIN_S）的中心（秒）。"""
    hop, silent = _silent_frames(x, sr)
    centers: list[float] = []
    index, n = 0, len(silent)
    while index < n:
        if not silent[index]:
            index += 1
            continue
        end = index
        while end < n and silent[end]:
            end += 1
        if index > 0 and end < n and (end - index) * hop / sr >= PAUSE_MIN_S:
            centers.append((index + end) / 2 * hop / sr)
        index = end
    return centers


def window_bounds(x: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """窗的起止（秒）。总长不够两个窗时返回空列表。"""
    total = x.size / sr
    n = max(1, int(round(total / DRIFT_TARGET_S)))
    if n < 2:
        return []
    pauses = pause_centers(x, sr)
    cuts: list[float] = []
    for k in range(1, n):
        ideal = total * k / n
        near = [p for p in pauses if abs(p - ideal) <= PAUSE_SNAP_S]
        cut = min(near, key=lambda p: abs(p - ideal)) if near else ideal
        if not cuts or cut > cuts[-1]:
            cuts.append(cut)
    points = [0.0, *cuts, total]
    return list(zip(points[:-1], points[1:]))


def speech_only(x: np.ndarray, sr: int) -> np.ndarray:
    """语音帧拼起来（去掉静音帧）。voice_sim 用它，与切窗无关；标定工具也用它，保证和线上是同一个定义。"""
    hop, silent = _silent_frames(x, sr)
    return x[np.repeat(~silent, hop)[: x.size]]


def _speech_fraction(silent: np.ndarray, hop: int, sr: int, start: float, end: float) -> float:
    first = int(start * sr // hop)
    last = max(first + 1, int(np.ceil(end * sr / hop)))
    frames = silent[first:last]
    return 0.0 if frames.size == 0 else float(1.0 - np.mean(frames))


def language_of(text: str | None) -> str | None:
    """文字的语种：按占多数的脚本。一个汉字是一个单位，一段拉丁字母（一个词）是一个单位，哪边多判哪边；
    一样多（含都没有）判不了，返回 None。一段英文词只算一个，所以中文里夹的英文品牌名不会把整句判成英文。
    标注不算文字：说话人标签 <|speaker:N|> 和方括号标注（[laugh]、[long pause]）都去掉，与 _is_pure_chinese 同一判据。"""
    from d3eval.badcase.transcript import _CJK, _POINT_TAG, _nfkc

    body = _POINT_TAG.sub("", _nfkc(text or ""))
    zh = len(_CJK.findall(body))
    en = len(_LATIN_RUN.findall(body))
    if zh == en:
        return None
    return "zh" if zh > en else "en"


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def window_gap(units: list[np.ndarray]) -> float:
    """1 − min_i cos(ê_i, 其余窗的中心)。输入须已 L2 归一化；其余窗的中心取和（方向与均值相同）。"""
    total = np.sum(units, axis=0)
    sims = [float(np.dot(e, _unit(total - e))) for e in units]
    return 1.0 - min(sims)


def _fail(out: dict, reason: str, *, with_voice: bool) -> dict:
    out["scores"] = {}
    out["windows"] = []
    out["incomplete"].append(_note(CHECK, reason))
    if with_voice:
        out["incomplete"].append(_note(CHECK_VOICE, reason))
    return out


def analyze_drift(
    wav_path, *, references, embedder, n_roles: int | None = 1, text: str | None = None, fatal_device_errors: bool = False
) -> dict:
    from d3eval.badcase.waveform import BadWav

    out: dict = {"applicable": n_roles == 1, "scores": {}, "windows": [], "not_evaluated": [], "incomplete": []}
    if n_roles is None:
        reason = "target text has no parsable speaker structure"
        out["incomplete"] += [_note(CHECK, reason), _note(CHECK_VOICE, reason)]
        return out
    if n_roles != 1:
        out["not_evaluated"] += [
            _note(CHECK, "multi-role request: drift is checked on single-role requests only"),
            _note(CHECK_VOICE, "multi-role request: voice check is for single-role requests only"),
        ]
        return out
    try:
        x, sr = read_mono(wav_path)
    except BadWav as exc:
        reason = f"unreadable audio: {exc}"
        out["incomplete"] += [_note(CHECK, reason), _note(CHECK_VOICE, reason)]
        return out
    scores = out["scores"]
    target_lang = language_of(text)
    scores["lang_target_zh"] = float(target_lang == "zh")
    scores["lang_target_en"] = float(target_lang == "en")

    ref = None
    if references:
        first = references[0]
        try:
            ref = read_mono(first.get("audio_path") or "")
        except BadWav as exc:
            return _fail(out, f"reference is missing or unreadable: {exc}", with_voice=True)
        if ref[0].size == 0:
            return _fail(out, "reference has no samples", with_voice=True)
        ref_lang = language_of(first.get("text"))
        scores["lang_ref_zh"] = float(ref_lang == "zh")
        scores["lang_ref_en"] = float(ref_lang == "en")
        if ref_lang is None:  # 判不了语种：zh、en 的门槛都不开，要写明原因，不静默
            out["not_evaluated"] += [_note(CHECK, NO_REFERENCE_LANGUAGE), _note(CHECK_VOICE, NO_REFERENCE_LANGUAGE)]
    else:
        out["not_evaluated"] += [_note(CHECK, NO_REFERENCE_DRIFT), _note(CHECK_VOICE, NO_REFERENCE_VOICE)]

    bounds = window_bounds(x, sr)
    if not bounds:
        out["not_evaluated"].append(_note(CHECK, "audio too short for two windows"))
    hop, silent = _silent_frames(x, sr)
    speech = x[np.repeat(~silent, hop)[: x.size]]  # 语音帧拼起来（去掉静音帧）：voice_sim 用它，与切窗无关
    windows = [
        {"start_s": start, "end_s": end, "speech_frac": _speech_fraction(silent, hop, sr, start, end)}
        for start, end in bounds
    ]
    for row in windows:
        row["kept"] = row["speech_frac"] >= SPEECH_FRAC_MIN
    kept = [row for row in windows if row["kept"]]
    if windows:
        scores["drift_n_windows"] = float(len(windows))
        scores["drift_n_skipped_silent"] = float(len(windows) - len(kept))
    if bounds and len(kept) < 2:
        out["not_evaluated"].append(_note(CHECK, "fewer than two non-silent windows"))

    try:
        emb_ref = embedder.embed(ref[0], ref[1]) if ref is not None else None
        if ref is not None:
            if speech.size >= VOICE_MIN_SPEECH_S * sr:
                scores["voice_sim"] = cosine(embedder.embed(speech, sr), emb_ref)
            else:
                out["not_evaluated"].append(
                    _note(CHECK_VOICE, f"less than {VOICE_MIN_SPEECH_S:g} s of speech: voice check not run")
                )
        if len(kept) >= 2:
            emb_kept = [embedder.embed(x[a:b], sr) for a, b in (sample_range(r["start_s"], r["end_s"], sr, x.size) for r in kept)]
            scores["drift_window_gap"] = window_gap([_unit(e) for e in emb_kept])
            if ref is not None:
                if len(kept) == len(windows):
                    whole_kept = embedder.embed(x, sr)  # 无跳过：保留部分就是整条
                else:
                    pieces = [x[a:b] for a, b in (sample_range(r["start_s"], r["end_s"], sr, x.size) for r in kept)]
                    whole_kept = embedder.embed(np.concatenate(pieces), sr)
                sims = [cosine(e, emb_ref) for e in emb_kept]
                scores["drift_whole_sim"] = cosine(whole_kept, emb_ref)
                scores["drift_min_sim"] = min(sims)
                scores["drift_gap"] = scores["drift_whole_sim"] - scores["drift_min_sim"]
                kept_sims = iter(sims)
                for row in windows:
                    if row["kept"]:
                        row["sim"] = next(kept_sims)
    except SpeakerUnavailable as exc:
        return _fail(out, f"model unavailable: {exc}", with_voice=ref is not None)
    except Exception as exc:  # 推理出错：只这一条记为不完整（fail closed），下次续跑重试
        if fatal_device_errors and is_device_error(exc):  # 设备出错（cuda）：整轮停下，不记成 detector error
            raise DeviceFailure(describe_error(exc)) from exc
        return _fail(out, f"detector error: {type(exc).__name__}: {exc}", with_voice=ref is not None)

    out["windows"] = windows
    return out

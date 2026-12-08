"""Signal checks on one take. Waveform and finish_reason only: never ASR, CER or speaker SIM.

Drama 3 report §5.1: outputs that fail simple signal checks (silent output, too little speech, runaway length,
long stretches of noise or silence) are regenerated. The regeneration decision must not look at what the
words are or who the voice is, or it would be cherry-picking. Nothing here calls cer, sim or badcase.core
(badcase/__init__ loads core, but no check in this module uses it).

"Voice activity" is energy, not a VAD model: badcase/waveform.measure() classifies 50 ms frames by RMS (absolute
< 0.003, and relative to the take's 95th percentile). Speech seconds = duration minus the absolute-silent frames.

Every threshold is in SignalThresholds below. Its defaults are read from badcase/thresholds.py (the hard tier
of each rule) where that tier fits, so the two modules cannot drift apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from d3eval.badcase.thresholds import Thresholds
from d3eval.badcase.waveform import BadWav, measure, read_wav
from d3eval.runfiles import RunDir, read_jsonl
from d3eval.seedtts.requests import write_jsonl

_T = Thresholds()

# Flag reasons. A take with any of them is flagged and regenerated.
REASONS = (
    "missing_wav",       # fail closed: an ok row without audio on disk
    "unreadable_wav",    # fail closed: not a readable mono wav
    "silent_output",     # empty (0 frames) or silent: share of absolute-silent frames >= silent_ratio
    "too_little_speech", # speech seconds per text character below speech_s_per_char
    "runaway_length",    # finish_reason == "length" (the decoder hit its token budget)
    "long_silence",      # lead, tail or internal silence at or above its limit (abs or rel rule)
    "long_noise",        # a steady run (1 dB over 1 s windows) at or above stationary_s
    "no_take",           # the generation failed (status not ok, or no result line): retried like a flagged take
)
# Clipping is measured (clip_ratio, clip_max_run) but is not a reason: §5.1 lists silent output, too little speech,
# runaway length and long noise or silence, and Flagged % is compared with Table 4.


@dataclass(frozen=True)
class SignalThresholds:
    """Every signal-check threshold. Change them here only.

    Values from badcase/thresholds.py (Thresholds) are the hard tier of each rule; the comment on each line
    says which one. A take that reaches a hard limit is flagged; the soft tier is not used for regeneration.
    """

    # Silent output: share of the take's 50 ms frames below the absolute RMS floor (0.003, about -50 dBFS).
    # 0.9 = nearly all silent (silence_ratio_hard).
    silent_ratio: float = _T.silence_ratio_hard
    # Long silence: leading, trailing or internal silence in seconds. 4 s is the hard tier of each rule
    # (silence_lead_hard_s, silence_tail_hard_s, silence_internal_hard_s); a take with a 4 s stall is not usable.
    silence_lead_s: float = _T.silence_lead_hard_s
    silence_tail_s: float = _T.silence_tail_hard_s
    silence_internal_s: float = _T.silence_internal_hard_s
    # A [long pause] in the text is a deliberate pause: the lead and internal limits gain this many seconds
    # (the same rule badcase uses; the tail limit is not relaxed there either).
    long_pause_relax_s: float = _T.long_pause_relax_s
    # Long noise: a continuous steady run (50 ms frame level std < 1 dB over 1 s windows), in seconds.
    # 4 s = stationary_hard_s; 2020 real zh recordings have no such run at 4 s (badcase/thresholds.py).
    stationary_s: float = _T.stationary_hard_s
    # Too little speech: speech seconds per text character. Baseline 0.26 s/char for Chinese (badcase
    # sec_per_char_baseline) times duration_ratio_low 0.35 gives 0.091. Lower than the duration check because
    # speech seconds leave out the pauses; it catches output that is much too short for its text, not slow speech.
    speech_s_per_char: float = _T.sec_per_char_baseline * _T.duration_ratio_low
    # Runaway length: finish_reason "length" counts as 1.0 (the token budget ran out, batch_generate.py writes
    # the literal "length"); the hard tier (finish_length_hard) is 0.5, so any "length" is flagged.
    finish_length: float = _T.finish_length_hard
    # Clipping (not in §5.1's list; included because waveform.measure reports it): |x| >= 0.999 sample share
    # at clip_ratio_hard, or a run of clip_run_hard clipped samples.
    clip_ratio: float = _T.clip_ratio_hard
    clip_run: float = _T.clip_run_hard


DEFAULT_THRESHOLDS = SignalThresholds()

_TAG = re.compile(r"<\|[^|]*\|>|\[[^\]]*\]")  # speaker and point tags are not spoken
_LEAD_PAUSE = re.compile(r"\s*(?:<\|[^|]*\|>\s*)*\[long pause\]")  # as badcase/core.py: may follow a speaker tag


def spoken_chars(text: str) -> int:
    """Characters that get spoken: word characters after removing tags. Punctuation and spaces do not count."""
    return len(re.findall(r"\w", _TAG.sub("", text or "")))


def check_wav(
    wav_path: str | Path,
    *,
    text: str,
    finish_reason: str | None,
    thresholds: SignalThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Run the signal checks on one take. Returns {flagged, reasons, measures}. Never raises for bad audio."""
    path = Path(wav_path)
    if not path.is_file():
        return _result(["missing_wav"], {})
    try:
        x, sr = read_wav(path)
    except BadWav as exc:
        return _result(["unreadable_wav"], {"error": str(exc)})

    scores, _ = measure(x, sr)
    reasons: list[str] = []
    n_chars = spoken_chars(text)
    if scores["empty_audio"]:
        reasons.append("silent_output")
        return _result(reasons, {"duration_s": 0.0, "n_chars": n_chars, "finish_reason": finish_reason})

    duration = float(scores["duration_s"])
    silence_abs = float(scores["silence_ratio_abs"])
    speech_s = duration * (1.0 - silence_abs)
    measures: dict[str, Any] = {
        "duration_s": round(duration, 3),
        "speech_s": round(speech_s, 3),
        "n_chars": n_chars,
        "silence_ratio_abs": round(silence_abs, 4),
        "stationary_run_s": round(float(scores["stationary_run_s"]), 3),
        "clip_ratio": scores["clip_ratio"],
        "clip_max_run": scores["clip_max_run"],
        "finish_reason": finish_reason,
    }

    if silence_abs >= thresholds.silent_ratio:
        reasons.append("silent_output")
    if n_chars and speech_s / n_chars < thresholds.speech_s_per_char:
        reasons.append("too_little_speech")
    runaway = 1.0 if finish_reason == "length" else 0.0  # the boolean that finish_length compares against
    if runaway >= thresholds.finish_length:
        reasons.append("runaway_length")

    text = text or ""
    lead_limit = thresholds.silence_lead_s + (thresholds.long_pause_relax_s if _LEAD_PAUSE.match(text) else 0.0)
    internal_limit = thresholds.silence_internal_s + (
        thresholds.long_pause_relax_s if "[long pause]" in text else 0.0
    )
    silences = {
        "lead_silence_abs_s": lead_limit,
        "lead_silence_rel_s": lead_limit,
        "tail_silence_abs_s": thresholds.silence_tail_s,
        "tail_silence_rel_s": thresholds.silence_tail_s,
        "max_internal_silence_abs_s": internal_limit,
        "max_internal_silence_rel_s": internal_limit,
    }
    longest = {key: float(scores[key]) for key in silences}
    measures["max_silence_s"] = round(max(longest.values()), 3)
    if any(longest[key] >= limit for key, limit in silences.items()):
        reasons.append("long_silence")

    if scores["stationary_run_s"] >= thresholds.stationary_s:
        reasons.append("long_noise")
    return _result(reasons, measures)


def _result(reasons: list[str], measures: dict[str, Any]) -> dict[str, Any]:
    ordered = [r for r in REASONS if r in reasons]
    return {"flagged": bool(ordered), "reasons": ordered, "measures": measures}


def flag_run(run_dir: str | Path, out: str | Path, thresholds: SignalThresholds = DEFAULT_THRESHOLDS) -> dict[str, Any]:
    """Flag every request of a run dir and write one row per request id to `out` (not into the run dir).

    Row: {id, status, flagged, reasons, measures, wav}. status is the latest results.jsonl status, or
    "no_result" when the id has no result line. Only ok rows are checked; the others are flagged with reason
    no_take, so the regeneration round retries them, and Flagged % counts them as failed first takes.
    """
    rd = RunDir(run_dir)
    latest = rd.latest_results()
    rows: list[dict[str, Any]] = []
    for req in rd.read_requests():
        uid = req["id"]
        res = latest.get(uid)
        if res is None:
            rows.append({"id": uid, "status": "no_result", "flagged": True, "reasons": ["no_take"], "measures": {}, "wav": None})
            continue
        if res.get("status") != "ok":
            rows.append({"id": uid, "status": res.get("status"), "flagged": True, "reasons": ["no_take"], "measures": {}, "wav": None})
            continue
        wav_rel = res.get("wav")
        wav = rd.path / wav_rel if wav_rel else rd.wav_path(uid)  # no wav field: look where the generator puts it
        verdict = check_wav(wav, text=req.get("text", ""), finish_reason=res.get("finish_reason"), thresholds=thresholds)
        rows.append({"id": uid, "status": "ok", **verdict, "wav": wav_rel})
    write_jsonl(out, rows)
    return summarize_flags(rows)


def summarize_flags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts for the printed summary: requests, ok takes, flagged takes, and flagged takes per reason."""
    by_reason = {r: 0 for r in REASONS}
    for row in rows:
        for reason in row.get("reasons", []):
            by_reason[reason] += 1
    return {
        "n_requests": len(rows),
        "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "n_flagged": sum(1 for r in rows if r.get("flagged")),
        "by_reason": by_reason,
    }


def read_flags(path: str | Path) -> dict[str, dict[str, Any]]:
    """flag_run's output: id -> the row (the last row wins)."""
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        out[row["id"]] = row
    return out

"""Edit window of a Ming-Freeform item for the Figure 14 infill request (report section 5.5).

The window runs from the first to the last differing word of source and target, with characters as words
in Chinese. Words are the kept characters of a text (isalnum, as native_sets.py counts them), so punctuation
and spaces are not words. The window is found from the common prefix and suffix of the two kept-character
sequences: the differing middle is the window, and it is the same span as "first to last difference".

A window with no new target text in it (a deletion) also covers the unchanged character before it, or the
one after it when the edit is at the start of the clip. An insertion has no source character that differs,
so its window is empty at the insertion point (INSERTION_BOUNDARY, the default: the brief's rule). The
INSERTION_PREVIOUS switch instead covers the unchanged character before the insertion, as native_sets.py
does (open question in the report: which one Drama 3 used).

Frames: prefix_frames = floor(window_start * FPS), suffix_frames = ceil(window_end * FPS), with
FPS = 44100 / 2048 (sample rate 44100 in teacher-stage1 results.jsonl, 2048 samples per codec frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SAMPLE_RATE = 44100
SAMPLES_PER_FRAME = 2048
FPS = SAMPLE_RATE / SAMPLES_PER_FRAME  # codec frames per second, about 21.53

INSERTION_BOUNDARY = "boundary"  # default: empty window at the insertion point
INSERTION_PREVIOUS = "previous-char"  # native_sets.py: also the unchanged character before the insertion
INSERTION_MODES = (INSERTION_BOUNDARY, INSERTION_PREVIOUS)

OP_INSERTION = "insertion"
OP_DELETION = "deletion"
OP_SUBSTITUTION = "substitution"


class WindowError(ValueError):
    """The source and target cannot form an edit window (no change, or the whole clip removed)."""


class AlignmentMismatch(ValueError):
    """The aligner's units do not match the transcript's kept characters, or do not fit the clip."""


def kept_chars(text: str) -> list[str]:
    """The words of a text: its isalnum characters, in order."""
    return [ch for ch in text if ch.isalnum()]


def char_times(units: list[dict], transcript: str, duration_s: float, tolerance_s: float = 0.05) -> list[tuple[float, float]]:
    """Per-kept-character (start_s, end_s) from aligner units [{"text", "start_s", "end_s"}].

    A unit may cover several kept characters (a word); its time is then split evenly over them. The kept
    characters of the units must be exactly the kept characters of the transcript. Times must lie inside the
    clip, which also catches a unit list in milliseconds.
    """
    expected = kept_chars(transcript)
    if not expected:
        raise AlignmentMismatch("the transcript has no kept characters")
    chars: list[str] = []
    times: list[tuple[float, float]] = []
    for unit in units:
        letters = kept_chars(unit["text"])
        if not letters:
            continue
        start, end = float(unit["start_s"]), float(unit["end_s"])
        if end < start:
            raise AlignmentMismatch(f"unit {unit['text']!r} ends before it starts")
        step = (end - start) / len(letters)
        for i, ch in enumerate(letters):
            chars.append(ch)
            times.append((start + i * step, start + (i + 1) * step))
    if chars != expected:
        raise AlignmentMismatch(f"aligned characters differ from the transcript: {len(chars)} vs {len(expected)}")
    if times and times[-1][1] > duration_s + tolerance_s:
        raise AlignmentMismatch(f"times run to {times[-1][1]:.2f}s, past the clip end {duration_s:.2f}s (seconds?)")
    return times


def uniform_char_times(transcript: str, duration_s: float) -> list[tuple[float, float]]:
    """NOT THE PROTOCOL: the clip duration split evenly over the kept characters. For tests and dry runs only."""
    n = len(kept_chars(transcript))
    if n == 0:
        raise AlignmentMismatch("the transcript has no kept characters")
    return [(i * duration_s / n, (i + 1) * duration_s / n) for i in range(n)]


@dataclass(frozen=True)
class WindowPlan:
    op: str  # derived from the diff: insertion | deletion | substitution
    start: int  # kept-character index into the source, inclusive
    end: int  # exclusive; start == end for an empty insertion window
    target_start: int  # the window's new text is target_kept[target_start:target_end]
    target_end: int
    source_window: str  # source kept characters in [start, end)
    new_text: str  # target kept characters the regenerated middle carries
    window_start_s: float
    window_end_s: float
    prefix_frames: int
    suffix_frames: int
    frames_hint: int | None


def frame_span(window_start_s: float, window_end_s: float, duration_s: float, fps: float = FPS) -> tuple[int, int]:
    """(prefix_frames, suffix_frames) for a window in seconds: floor of the start, ceil of the end, the end
    capped at the clip's whole frames, and the start never past the end."""
    whole = int(math.floor(duration_s * fps))
    suffix = min(int(math.ceil(window_end_s * fps)), whole)
    prefix = min(int(math.floor(window_start_s * fps)), suffix)
    return max(0, prefix), max(0, suffix)


def plan_window(
    source_text: str,
    target_text: str,
    times: list[tuple[float, float]],
    duration_s: float,
    *,
    insertion: str = INSERTION_BOUNDARY,
    fps: float = FPS,
) -> WindowPlan:
    """The edit window, its frames and frames_hint, from the source and target text and the source's per-character times."""
    if insertion not in INSERTION_MODES:
        raise ValueError(f"insertion must be one of {INSERTION_MODES}; got {insertion!r}")
    src = kept_chars(source_text)
    tgt = kept_chars(target_text)
    if len(times) != len(src):
        raise AlignmentMismatch(f"{len(times)} times for {len(src)} kept characters")

    # Common prefix and suffix over kept characters; they may not overlap.
    p = 0
    while p < min(len(src), len(tgt)) and src[p] == tgt[p]:
        p += 1
    q = 0
    while q < min(len(src), len(tgt)) - p and src[len(src) - 1 - q] == tgt[len(tgt) - 1 - q]:
        q += 1
    src_span = len(src) - q - p  # source characters that differ
    tgt_span = len(tgt) - q - p  # target characters that differ
    if src_span == 0 and tgt_span == 0:
        raise WindowError("no kept character differs between source and target")

    if src_span > 0 and tgt_span == 0:
        op = OP_DELETION
        # No new text: the window also takes the unchanged character before, or after at the start of the clip.
        if p > 0:
            start, end = p - 1, len(src) - q
        elif len(src) - q < len(src):
            start, end = 0, len(src) - q + 1
        else:
            raise WindowError("the whole clip is deleted: no neighbour character to take")
    elif src_span == 0:
        op = OP_INSERTION
        if insertion == INSERTION_PREVIOUS:
            start, end = (p - 1, p) if p > 0 else (0, 1)
        else:
            start, end = p, p
    else:
        op = OP_SUBSTITUTION
        start, end = p, len(src) - q

    target_start = start
    target_end = len(tgt) - (len(src) - end)  # the target keeps src[end:] as its suffix
    if not (0 <= start <= end <= len(src) and start <= target_end <= len(tgt)):
        raise WindowError(f"window {start}:{end} does not fit source and target")

    if start < end:
        window_start_s = times[start][0]
        window_end_s = times[end - 1][1]
    else:  # empty window at the insertion point p
        window_start_s = times[p - 1][1] if p > 0 else 0.0
        window_end_s = times[p][0] if p < len(src) else duration_s
    prefix, suffix = frame_span(window_start_s, window_end_s, duration_s, fps)

    new_chars = target_end - target_start
    if start < end:
        hint = max(1, round((suffix - prefix) * new_chars / (end - start))) if new_chars > 0 else None
    else:
        # Insertion with an empty window: frames per character of the speech, times the inserted characters.
        speech_s = times[-1][1] - times[0][0] if times else 0.0
        frames_per_char = speech_s * fps / len(src) if src else 0.0
        hint = max(1, round(new_chars * frames_per_char)) if new_chars > 0 else None

    return WindowPlan(
        op=op,
        start=start,
        end=end,
        target_start=target_start,
        target_end=target_end,
        source_window="".join(src[start:end]),
        new_text="".join(tgt[target_start:target_end]),
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        prefix_frames=prefix,
        suffix_frames=suffix,
        frames_hint=hint,
    )

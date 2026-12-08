"""Requests from real runs that exercise Drama 3's own abilities, with real audio as the target (no synthesis).

Input: one or more run directories made by datagen.real_speech (build-run, reject, encode). Only each request's latest
result when it is ok and codes/<id>.npy exists is a clip; a rejected or unencoded row is never a target, a reference
or a piece of a long sample. The source run's own requests (and their references) are not reused.

Output: one new run directory in the layout batch_generate writes (run.json, requests.jsonl, results.jsonl, wavs/,
codes/<id>.npy), so teacher.extract_targets takes it like any other run.

    python -m datagen.multitask build --from RUN [--from RUN2 ...] --out NEW_RUN [--align ALIGN.jsonl ...]
        --counts multi_ref=N,long_form=N,infill=N [--seed 0] [--ref-weights 1=1,2=1,3=1]

Abilities:
- multi_ref (name new in this repo): one clip is the target; 1 to 3 other clips of its speaker are references. A
  reference is passed as audio_path: batch_generate's references take no codes (only previous takes do), so
  prompt_for re-encodes each reference on the teacher codec.
- long_form (name new in this repo; report Fig. 8/9): 2 to 4 clips of one speaker in a row. text is the clips' texts
  joined with nothing between, codes are the clips' codes concatenated along time, wav is the clips' wavs concatenated
  (resampled to the first clip's rate). One more clip of the speaker is the reference.
- infill (name continuation_edit, as eval/d3eval/ming_requests.py uses it for Fig. 14): the clip is the source. A span of
  its own characters is the edit window: prefix_frames and suffix_frames cut the source codes around it, and the target
  codes are the real codes of the window. Needs an alignment row (eval/d3eval/ming_align.py output, same id) for the
  clip; a clip without one is not used. The wav is the whole source clip and cer_text the whole text, as
  ming_requests puts them and as the teacher's infill wav is the whole clip; the window's text is in meta.window.

Infill windows with no real middle (command `fim`; the default is about 5000 windows: infill=1500, delete=2000, event=1500):
    python -m datagen.multitask fim --from RUN [...] --align ALIGN.jsonl [...] --out REAL_RUN --gen-out GEN_DIR
        [--counts infill=N,delete=N,event=N] [--seed 0]
- infill is the real-middle window above (REAL_RUN, a run directory with real codes as targets).
- delete (teacher-generation request): the target text is the source text with 4 to 10 consecutive characters removed. The
  window is ming_window.plan_window's deletion window (report 5.5): the removed span and the unchanged character before it
  (after it at the clip start), so the regenerated middle carries one kept character, frames_hint 4..8. The middle audio
  does not exist yet: GEN_DIR/requests.jsonl holds infill requests with source.codes_path, prefix_frames, suffix_frames,
  no references and no previous_takes (infill cannot be combined with them), and teacher.batch_generate makes the middle.
- event (teacher-generation request): zero-text insertion: one of [breath] [laughs] [pause] [sighs] is written between two
  characters (after a comma for [pause]); the middle is only that event (meta.window.new_text), the window is the gap
  between the two characters, cer_text the source text.
Both kinds need alignment rows (--align) and keep meta.generate_middle = true.

Not here: dialogue and <|audio_separator|> samples, and teacher-synthesized request lists. ABILITIES is the list a new
ability goes into; a builder is added to BUILDERS.

Capacity: prompt rows + target frames must fit CAPACITY (the run's row budget, as teacher.batch_generate's default).
Target and reference frames are exact (the codes' length); the text rows are estimated from the character count
(prompt_rows_estimate, an upper bound by design). extract_targets checks the real count and records an error row for
any sample over the budget, so an estimate that is too low shows up there, not as a silent overrun.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import sys
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"  # d3eval lives here, not in a package of this project
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import soundfile as sf  # noqa: E402

from d3eval.ming_window import FPS, AlignmentMismatch, char_times, frame_span, kept_chars  # noqa: E402
from d3eval.runfiles import RunDir, append_jsonl_many, write_bytes_atomic  # noqa: E402

ABILITIES = ("multi_ref", "long_form", "infill")  # dialogue and separator samples: not in this module (see the docstring)
INFILL_ABILITY = "continuation_edit"  # eval/d3eval/ming_requests.py ABILITY, the Figure 14 name in this repo
CAPACITY = 2048  # teacher.batch_generate.DEFAULT_CAPACITY (a test checks it)
REF_COUNTS = (1, 2, 3)
SEGMENT_COUNTS = (2, 3, 4)
MAX_SPAN_CHARS = 6  # infill: the edit window is 2 to this many characters
FRAME_SLACK = 2.0  # infill: the codes' length and the alignment's duration may differ by this many frames
TEXT_ROWS_PER_CHAR = 2  # upper bound: the fish tokenizer writes about one row per character
PROMPT_BASE_ROWS = 256  # instruction, turn markers, speaker tags, the "[audio tokens: N]" hint; generous
REFERENCE_BASE_ROWS = 32  # the "[Reference N]" label and the speech marker of one reference
SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}  # real_speech's


class UsageError(ValueError):
    """The arguments or the source runs cannot make the requested set (exit 2, nothing written)."""


@dataclass(frozen=True)
class Clip:
    """One usable sample of a source run: its latest result is ok and its codes file is there."""

    id: str
    dataset: str
    speaker: str
    text: str  # the spoken text (meta.cer_text, else text)
    wav: Path  # absolute, in the source run
    rate: int
    duration_s: float
    codes: Path  # absolute, in the source run
    frames: int

    @property
    def group(self) -> tuple[str, str]:
        return (self.dataset, self.speaker)


@dataclass
class Built:
    """One output request with what its run-directory rows and files hold."""

    id: str
    request: dict
    codes: np.ndarray
    write_wav: Callable[[Path], None]
    rate: int
    seconds: float
    extra: dict = field(default_factory=dict)  # result-row fields beyond the common ones (infill)


def prompt_rows_estimate(text: str, references: list[Clip], extra_rows: int = 0) -> int:
    """Estimated prompt rows: a base, two rows per character of the text and of each reference transcript, the
    reference frames (exact: one row per codec frame), and extra_rows (the infill prefix and suffix frames)."""
    rows = PROMPT_BASE_ROWS + TEXT_ROWS_PER_CHAR * len(text) + extra_rows
    for ref in references:
        rows += REFERENCE_BASE_ROWS + TEXT_ROWS_PER_CHAR * len(ref.text) + ref.frames
    return rows


def _fits(rows: int, frames: int) -> bool:
    return rows + frames <= CAPACITY


def _group_clips(pool: list[Clip]) -> dict[tuple[str, str], list[Clip]]:
    groups: dict[tuple[str, str], list[Clip]] = {}
    for clip in pool:
        groups.setdefault(clip.group, []).append(clip)
    return groups


def _mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x
    from scipy.signal import resample_poly

    g = gcd(src, dst)
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def _npy_bytes(codes: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, codes, allow_pickle=False)  # the source's dtype (int16 from encode) is kept
    return buffer.getvalue()


def load_pool(run_dirs: list[Path]) -> tuple[list[Clip], list[dict]]:
    """The usable clips of the source runs, one per (dataset, request id) (the first run wins), sorted by
    (dataset, speaker, id), and the source runs' run.json records in order. A request whose latest result is
    not ok in any source run (rejected by QC, say) is left out of every run, even where another run has it ok."""
    infos: list[dict] = []
    pool: list[Clip] = []
    seen: set[tuple[str, str]] = set()
    refused: set[tuple[str, str]] = set()
    for path in run_dirs:
        run = RunDir(path)
        info = run.read_run()
        if info is None:
            raise UsageError(f"{path} has no run.json")
        infos.append(info)
        latest = run.latest_results()
        for item in run.read_requests():
            meta = item.get("meta") or {}
            dataset = meta.get("dataset") or info.get("dataset")
            row = latest.get(item["id"])
            if row is not None and row.get("status") != "ok":
                refused.add((dataset, item["id"]))
                continue
            if row is None or row.get("completion_tokens") is None or not row.get("wav"):
                continue
            codes = run.path / "codes" / f"{item['id']}.npy"
            if not codes.is_file():
                continue
            speaker = meta.get("speaker")
            if not dataset or not speaker or (dataset, item["id"]) in seen:
                continue
            seen.add((dataset, item["id"]))
            wav = (run.path / row["wav"]).resolve()
            probe = sf.info(str(wav))
            text = meta.get("cer_text") or item["text"]
            pool.append(Clip(
                id=item["id"], dataset=dataset, speaker=str(speaker), text=text, wav=wav, rate=int(probe.samplerate),
                duration_s=probe.frames / probe.samplerate, codes=codes.resolve(),
                frames=int(np.load(codes, mmap_mode="r").shape[1]),
            ))
    pool = [clip for clip in pool if (clip.dataset, clip.id) not in refused]
    pool.sort(key=lambda c: (c.dataset, c.speaker, c.id))
    return pool, infos


def _check_sources(pool: list[Clip], infos: list[dict]) -> tuple[str, dict]:
    """One dataset (batch_generate's rule for a run) and one teacher (extract_targets refuses a mixed run).
    Returns the dataset and the run.json fields the new run takes from the sources."""
    datasets = {clip.dataset for clip in pool}
    if len(datasets) != 1:
        raise UsageError(f"a run has one dataset; the usable clips come from {sorted(datasets)}")
    teachers = {
        (info.get("checkpoint"), (info.get("backend_identity") or {}).get("checkpoint_revision")) for info in infos
    }
    if len(teachers) != 1:
        raise UsageError(f"the source runs were made by different teachers: {sorted(map(str, teachers))}")
    first = infos[0]
    return datasets.pop(), {
        "model_tag": first.get("model_tag"),
        "checkpoint": first.get("checkpoint"),
        "backend_identity": first.get("backend_identity"),
    }


# ---- multi_ref ----

def _multi_ref(target: Clip, refs: list[Clip], codes: np.ndarray) -> Built:
    request = {
        "id": f"multi_ref-{target.id}",
        "text": target.text,
        "references": [{"audio_path": ref.wav.as_posix(), "text": ref.text} for ref in refs],
        "previous_takes": [],
        "sampling": dict(SAMPLING),
        "meta": {"ability": "multi_ref", "dataset": target.dataset, "ref_source": target.dataset,
                 "speaker": target.speaker, "cer_text": target.text,
                 "source_ids": [target.id, *(ref.id for ref in refs)], "reference_count": len(refs)},
    }
    return Built(request["id"], request, codes, lambda dst: shutil.copyfile(target.wav, dst), target.rate, target.duration_s)


def build_multi_ref(pool: list[Clip], n: int, rng: random.Random, weights: dict[int, float],
                    codes_of: Callable[[Clip], np.ndarray]) -> list[Built]:
    groups = _group_clips(pool)
    out: list[Built] = []
    anchors = list(pool)
    rng.shuffle(anchors)
    for target in anchors:
        if len(out) == n:
            break
        peers = [clip for clip in groups[target.group] if clip.id != target.id]
        options = [k for k in REF_COUNTS if k <= len(peers) and weights.get(k, 0) > 0]
        if not options:
            continue
        first = rng.choices(options, weights=[weights[k] for k in options])[0]
        # the drawn count first; if its prompt would not fit, fewer references (drawn from the same peers)
        for count in [first, *sorted(k for k in options if k < first)[::-1]]:
            refs = rng.sample(peers, count)
            if _fits(prompt_rows_estimate(target.text, refs), target.frames):
                out.append(_multi_ref(target, refs, codes_of(target)))
                break
    return out


# ---- long_form ----

def _concat_wav(segments: list[Clip], rate: int) -> Callable[[Path], None]:
    def write(dst: Path) -> None:
        parts = []
        for clip in segments:
            x, sr = sf.read(str(clip.wav), dtype="float32", always_2d=False)
            parts.append(_resample(_mono(x), sr, rate))
        sf.write(str(dst), np.concatenate(parts), rate, subtype="PCM_16")

    return write


def _long_form(segments: list[Clip], ref: Clip, codes_of: Callable[[Clip], np.ndarray]) -> Built:
    text = "".join(clip.text for clip in segments)
    codes = np.concatenate([codes_of(clip) for clip in segments], axis=1)
    rate = segments[0].rate
    seconds = sum(clip.duration_s for clip in segments)
    request = {
        "id": f"long_form-{segments[0].id}",
        "text": text,
        "references": [{"audio_path": ref.wav.as_posix(), "text": ref.text}],
        "previous_takes": [],
        "sampling": dict(SAMPLING),
        "meta": {"ability": "long_form", "dataset": segments[0].dataset, "ref_source": segments[0].dataset,
                 "speaker": segments[0].speaker, "cer_text": text,
                 "source_ids": [clip.id for clip in segments] + [ref.id], "segments": len(segments)},
    }
    return Built(request["id"], request, codes, _concat_wav(segments, rate), rate, seconds)


def build_long_form(pool: list[Clip], n: int, rng: random.Random,
                    codes_of: Callable[[Clip], np.ndarray]) -> list[Built]:
    groups = _group_clips(pool)
    out: list[Built] = []
    anchors = list(pool)
    rng.shuffle(anchors)
    for anchor in anchors:
        if len(out) == n:
            break
        peers = [clip for clip in groups[anchor.group] if clip.id != anchor.id]
        options = [s for s in SEGMENT_COUNTS if s <= len(peers)]  # s - 1 more segments and one reference
        if not options:
            continue
        first = rng.choice(options)
        for count in [first, *sorted(s for s in options if s < first)[::-1]]:  # then fewer segments
            picks = rng.sample(peers, count)
            segments, ref = [anchor, *picks[: count - 1]], picks[count - 1]
            text = "".join(clip.text for clip in segments)
            frames = sum(clip.frames for clip in segments)
            if _fits(prompt_rows_estimate(text, [ref]), frames):
                out.append(_long_form(segments, ref, codes_of))
                break
    return out


# ---- infill ----

def _aligned_times(clip: Clip, record: dict) -> tuple[list[tuple[float, float]], float] | None:
    """(per-kept-character times, duration) of a clip from its alignment row, or None when the alignment is an error, is
    for another text, does not fit the clip, or the codes' length does not agree with the wav's duration (more than
    FRAME_SLACK frames)."""
    if "error" in record or record.get("text") != clip.text:
        return None
    duration = float(record["duration_s"])
    if abs(clip.frames - duration * FPS) > FRAME_SLACK:
        return None
    try:
        return char_times(record["units"], clip.text, duration), duration
    except AlignmentMismatch:
        return None


def _infill_plan(clip: Clip, record: dict, rng: random.Random) -> tuple[int, int, float, float, int, int] | None:
    """(start, span, window start s, window end s, prefix_frames, suffix_frames) for a clip with an alignment row,
    or None. The window is span kept characters from start, cut to codec frames. Nothing is cut when the
    alignment is unusable (_aligned_times)."""
    aligned = _aligned_times(clip, record)
    if aligned is None:
        return None
    times, duration = aligned
    n = len(kept_chars(clip.text))
    if n < 3:
        return None
    span = rng.randint(2, min(MAX_SPAN_CHARS, n - 1))  # at least one character outside the window
    start = rng.randint(0, n - span)
    window_start, window_end = times[start][0], times[start + span - 1][1]
    # the codes' own length is the clip's whole frames: a prefix/suffix never runs past the codes
    prefix, suffix = frame_span(window_start, window_end, clip.frames / FPS + 1e-6)
    if suffix <= prefix or (prefix == 0 and suffix == clip.frames):
        return None  # empty middle, or no side audio at all
    return start, span, window_start, window_end, prefix, suffix


def build_infill(pool: list[Clip], aligns: dict[str, dict], n: int, rng: random.Random,
                 codes_of: Callable[[Clip], np.ndarray]) -> list[Built]:
    out: list[Built] = []
    anchors = list(pool)
    rng.shuffle(anchors)
    for clip in anchors:
        if len(out) == n:
            break
        record = aligns.get(clip.id)
        if record is None:
            continue
        plan = _infill_plan(clip, record, rng)
        if plan is None:
            continue
        start, span, window_start, window_end, prefix, suffix = plan
        middle = suffix - prefix
        if not _fits(prompt_rows_estimate(clip.text, [], extra_rows=prefix + (clip.frames - suffix)), middle):
            continue
        chars = kept_chars(clip.text)
        request = {
            "id": f"{INFILL_ABILITY}-{clip.id}",
            "text": clip.text,
            "references": [],
            "previous_takes": [],
            "infill": {"source": {"codes_path": clip.codes.as_posix()}, "prefix_frames": prefix,
                       "suffix_frames": suffix, "frames_hint": middle},
            "sampling": dict(SAMPLING),
            "meta": {"ability": INFILL_ABILITY, "dataset": clip.dataset, "ref_source": clip.dataset,
                     "speaker": clip.speaker, "cer_text": clip.text, "source_ids": [clip.id],
                     "source_text": clip.text,
                     "window": {"start": start, "end": start + span, "text": "".join(chars[start:start + span]),
                                "start_s": round(window_start, 4), "end_s": round(window_end, 4)},
                     "window_op": "regenerate",
                     "frames": {"prefix": prefix, "suffix": suffix, "middle": middle, "source": clip.frames},
                     "timing": record.get("aligner")},
        }
        codes = codes_of(clip)[:, prefix:suffix]
        extra = {"infill": {"prefix_frames": prefix, "suffix_frames_kept": clip.frames - suffix, "middle_frames": middle}}
        out.append(Built(request["id"], request, codes, lambda dst, src=clip: shutil.copyfile(src.wav, dst),
                         clip.rate, clip.duration_s, extra))
    return out


# ---- infill windows whose middle audio does not exist yet: teacher-generation requests (no codes, no wav) ----

DELETE_ABILITY = "infill_delete"  # kinds of the `fim` command; meta.ability stays INFILL_ABILITY, meta.fim_kind says which
EVENT_ABILITY = "infill_event"
DELETE_SPAN = (4, 10)  # (a) the target text is the source text with this many consecutive characters removed
DELETE_HINT = (4, 8)  # (a) frames_hint: one kept character
DELETE_MIN_KEPT = 3  # (a) characters the target keeps at least
EVENTS = ("[breath]", "[laughs]", "[pause]", "[sighs]")  # (b) the point events
EVENT_HINT = {"[breath]": (8, 14), "[laughs]": (10, 18), "[pause]": (7, 12), "[sighs]": (12, 22)}  # (b) frames_hint ranges
EVENT_MIN_SIDE_FRAMES = 3  # (b) audio kept on each side of the insertion point
EVENT_AT_COMMA = 0.6  # (b) share of insertions put at a comma when the clip has one (always for [pause]: it is written after a comma)
COMMAS = "，,"
FIM_COUNTS = {"infill": 1500, "delete": 2000, "event": 1500}  # `fim` default: about 5000 rows
_LEADING_NON_WORD = re.compile(r"^\W+")


def _kept_positions(text: str) -> list[int]:
    """The string index of each kept character (isalnum), as ming_window.kept_chars counts them."""
    return [i for i, ch in enumerate(text) if ch.isalnum()]


def delete_span(text: str, start: int, span: int) -> str:
    """The text with the span kept characters from kept index `start` removed, and the punctuation between them. Where
    the cut leaves two marks next to each other the first one stays; at the clip start no mark leads the text."""
    kept = _kept_positions(text)
    head, tail = text[:kept[start]], text[kept[start + span - 1] + 1:]
    if not head or (not head[-1].isalnum() and tail and not tail[0].isalnum()):
        tail = _LEADING_NON_WORD.sub("", tail)  # the head's own mark stays; at the clip start nothing leads
    return head + tail


def _gen_request(kind: str, clip: Clip, text: str, cer_text: str, infill: dict, window: dict, extra: dict) -> dict:
    return {
        "id": f"{kind}-{clip.id}",
        "text": text,
        "references": [],
        "previous_takes": [],
        "infill": infill,
        "sampling": dict(SAMPLING),
        "meta": {"ability": INFILL_ABILITY, "fim_kind": kind, "generate_middle": True, "dataset": clip.dataset,
                 "ref_source": clip.dataset, "speaker": clip.speaker, "cer_text": cer_text, "source_ids": [clip.id],
                 "source_text": clip.text, "target_text": text, "window": window,
                 "frames": {"prefix": infill["prefix_frames"], "suffix": infill["suffix_frames"],
                            "hint": infill["frames_hint"], "source": clip.frames}, **extra},
    }


def build_infill_delete(pool: list[Clip], aligns: dict[str, dict], n: int, rng: random.Random) -> list[dict]:
    """(a) Deletion windows, as teacher-generation requests. The target text is the clip's text with 4 to 10 consecutive
    characters removed; the window (ming_window.plan_window, report 5.5) covers the removed span and the unchanged
    character before it (after it at the clip start), so the regenerated middle carries that one kept character:
    frames_hint is clamped to 4..8. prefix_frames and suffix_frames cut the real codes (infill.source.codes_path)
    around the window; the middle does not exist until the teacher generates it, so there are no codes or wav here."""
    from d3eval.ming_window import OP_DELETION, WindowError, plan_window

    out: list[dict] = []
    anchors = list(pool)
    rng.shuffle(anchors)
    for clip in anchors:
        if len(out) == n:
            break
        record = aligns.get(clip.id)
        aligned = None if record is None else _aligned_times(clip, record)
        kept = len(kept_chars(clip.text))
        if aligned is None or kept < DELETE_SPAN[0] + DELETE_MIN_KEPT:
            continue
        times, _ = aligned
        span = rng.randint(DELETE_SPAN[0], min(DELETE_SPAN[1], kept - DELETE_MIN_KEPT))
        start = rng.randint(0, kept - span)
        target = delete_span(clip.text, start, span)
        try:
            plan = plan_window(clip.text, target, times, clip.frames / FPS + 1e-6)
        except WindowError:
            continue
        # plan_window reads the window off the diff, so a repeated character may shift it: only one kept character may be new
        if plan.op != OP_DELETION or plan.target_end - plan.target_start != 1 or plan.end - plan.start != span + 1:
            continue
        if plan.suffix_frames <= plan.prefix_frames:
            continue
        # at the clip start (nothing before the removed span) the window's kept character is the one after the span
        s_kept, t_kept = kept_chars(clip.text), kept_chars(target)
        at_start = s_kept[0] != t_kept[0]  # no common prefix: the window is [0, span + 1)
        deleted = plan.source_window[:-1] if at_start else plan.source_window[1:]
        hint = min(max(plan.frames_hint or DELETE_HINT[0], DELETE_HINT[0]), DELETE_HINT[1])
        kept_frames = plan.prefix_frames + (clip.frames - plan.suffix_frames)
        if not _fits(prompt_rows_estimate(target, [], extra_rows=kept_frames), plan.suffix_frames - plan.prefix_frames + hint):
            continue
        out.append(_gen_request(
            DELETE_ABILITY, clip, target, target,
            {"source": {"codes_path": clip.codes.as_posix()}, "prefix_frames": plan.prefix_frames,
             "suffix_frames": plan.suffix_frames, "frames_hint": hint},
            {"start": plan.start, "end": plan.end, "source_text": plan.source_window, "new_text": plan.new_text,
             "start_s": round(plan.window_start_s, 4), "end_s": round(plan.window_end_s, 4)},
            {"window_op": "deletion", "deleted_chars": span, "at_clip_start": at_start, "deleted_text": deleted},
        ))
    return out


def event_window(times: list[tuple[float, float]], k: int, frames: int) -> tuple[float, float, int, int]:
    """The empty window between kept characters k-1 and k (ming_window's INSERTION_BOUNDARY): from the end of the one to
    the start of the other, in seconds and in codec frames (prefix_frames <= suffix_frames)."""
    window_start, window_end = times[k - 1][1], times[k][0]
    prefix, suffix = frame_span(window_start, max(window_start, window_end), frames / FPS + 1e-6)
    return window_start, max(window_start, window_end), prefix, suffix


def build_infill_event(pool: list[Clip], aligns: dict[str, dict], n: int, rng: random.Random) -> list[dict]:
    """(b) Zero-text point-event insertions, as teacher-generation requests. One of EVENTS is written between two
    characters of the clip's text; the middle is only that event (meta.window.new_text), no characters. The window is
    the gap between the two characters (a boundary window, so prefix_frames and suffix_frames are next to each other),
    at least EVENT_MIN_SIDE_FRAMES of real audio on each side, frames_hint from EVENT_HINT. `[pause]` goes after a comma
    (`，[pause]`, models_scene3.md). cer_text is the clip's text: an event is not spoken."""
    out: list[dict] = []
    anchors = list(pool)
    rng.shuffle(anchors)
    for clip in anchors:
        if len(out) == n:
            break
        record = aligns.get(clip.id)
        aligned = None if record is None else _aligned_times(clip, record)
        kept = len(kept_chars(clip.text))
        if aligned is None or kept < 6:
            continue
        times, _ = aligned
        positions = _kept_positions(clip.text)
        inner = list(range(2, kept - 1))  # k: the event goes between kept characters k-1 and k
        commas = [k for k in inner if any(ch in COMMAS for ch in clip.text[positions[k - 1] + 1:positions[k]])]
        event = rng.choice(EVENTS)
        if event == "[pause]" and not commas:
            event = rng.choice([e for e in EVENTS if e != "[pause]"])
        pool_k = commas if commas and (event == "[pause]" or rng.random() < EVENT_AT_COMMA) else inner
        k = rng.choice(pool_k)
        window_start, window_end, prefix, suffix = event_window(times, k, clip.frames)
        if prefix < EVENT_MIN_SIDE_FRAMES or clip.frames - suffix < EVENT_MIN_SIDE_FRAMES:
            continue
        hint = rng.randint(*EVENT_HINT[event])
        text = clip.text[:positions[k]] + event + clip.text[positions[k]:]
        if not _fits(prompt_rows_estimate(text, [], extra_rows=prefix + (clip.frames - suffix)), suffix - prefix + 4 * hint):
            continue
        out.append(_gen_request(
            EVENT_ABILITY, clip, text, clip.text,
            {"source": {"codes_path": clip.codes.as_posix()}, "prefix_frames": prefix, "suffix_frames": suffix,
             "frames_hint": hint},
            {"start": k, "end": k, "source_text": "", "new_text": event,
             "start_s": round(window_start, 4), "end_s": round(window_end, 4)},
            {"window_op": "event_insertion", "event": event, "after_comma": any(ch in COMMAS for ch in clip.text[positions[k - 1] + 1:positions[k]])},
        ))
    return out


BUILDERS = {"multi_ref": build_multi_ref, "long_form": build_long_form, "infill": build_infill}


def parse_counts(text: str) -> dict[str, int]:
    counts = {name: 0 for name in ABILITIES}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, value = part.partition("=")
        if not sep or name not in ABILITIES or not value.isdigit():
            raise UsageError(f"--counts takes name=N for {', '.join(ABILITIES)}; got {part!r}")
        counts[name] = int(value)
    return counts


def parse_weights(text: str) -> dict[int, float]:
    weights: dict[int, float] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        key, sep, value = part.partition("=")
        try:
            number = float(value)
        except ValueError:
            number = -1.0
        if not sep or not key.isdigit() or int(key) not in REF_COUNTS or number < 0:
            raise UsageError(f"--ref-weights takes count=weight for counts 1, 2, 3 (weight >= 0); got {part!r}")
        weights[int(key)] = number
    return {k: weights.get(k, 0.0) for k in REF_COUNTS}


def load_aligns(paths: list[Path]) -> dict[str, dict]:
    aligns: dict[str, dict] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            aligns[row["id"]] = row  # last row wins, as ming_requests.read_alignment: ming_align --resume appends retries
    return aligns


def build(run_dirs: list[Path], out: Path, counts: dict[str, int], *, seed: int = 0,
          ref_weights: dict[int, float] | None = None, aligns: dict[str, dict] | None = None) -> dict[str, int]:
    """Writes the new run directory out and returns how many requests each ability made."""
    weights = ref_weights or {k: 1.0 for k in REF_COUNTS}
    aligns = aligns or {}
    if counts.get("infill") and not aligns:
        raise UsageError("infill needs alignment rows (--align)")
    if out.exists() and any(out.iterdir()):
        raise UsageError(f"{out} is not empty")
    pool, infos = load_pool(run_dirs)
    if not pool:
        raise UsageError("no usable clips: every source row is rejected, unencoded or without a speaker")
    dataset, teacher = _check_sources(pool, infos)

    loaded: dict[Path, np.ndarray] = {}

    def codes_of(clip: Clip) -> np.ndarray:
        if clip.codes not in loaded:
            loaded[clip.codes] = np.load(clip.codes, allow_pickle=False)
        return loaded[clip.codes]

    built: list[Built] = []
    made: dict[str, int] = {}
    for ability in ABILITIES:
        n = counts.get(ability, 0)
        if not n:
            continue
        rng = random.Random(f"{seed}:{ability}")
        if ability == "infill":
            items = build_infill(pool, aligns, n, rng, codes_of)
        elif ability == "multi_ref":
            items = build_multi_ref(pool, n, rng, weights, codes_of)
        else:
            items = build_long_form(pool, n, rng, codes_of)
        if len(items) < n:
            raise UsageError(f"{ability}: {n} asked for, {len(items)} clips qualify")
        made[ability] = len(items)
        built += items
    ids = [item.id for item in built]
    if len(set(ids)) != len(ids):
        raise UsageError("request ids collide")

    run = RunDir(out)
    (run.path / "wavs").mkdir(parents=True, exist_ok=True)
    (run.path / "codes").mkdir(exist_ok=True)
    run.write_run({
        "backend": "teacher-batch", "backend_url": None, "model_tag": teacher["model_tag"],
        "checkpoint": teacher["checkpoint"], "backend_identity": teacher["backend_identity"],
        "dataset": dataset, "capacity": CAPACITY, "seed": seed, "counts": made,
        "sources": [str(Path(p).resolve()) for p in run_dirs],
        "note": "multitask: real recordings as targets (datagen.multitask); codes are the teacher codec's encoding",
    })
    run.append_requests([item.request for item in built])
    rows = []
    for item in built:
        write_bytes_atomic(run.path / "codes" / f"{item.id}.npy", _npy_bytes(item.codes))
        item.write_wav(run.wav_path(item.id))
        rows.append({"id": item.id, "status": "ok", "wav": run.wav_relpath(item.id), "finish_reason": "eos",
                     "completion_tokens": int(item.codes.shape[1]), "sample_rate": item.rate,
                     "duration_s": round(item.seconds, 3), "elapsed_s": None, "error_kind": None,
                     "attempts": 1, "error": None, **item.extra})
    append_jsonl_many(run.results_path, rows)
    return made


def parse_fim_counts(text: str) -> dict[str, int]:
    counts = {name: 0 for name in FIM_COUNTS}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, value = part.partition("=")
        if not sep or name not in counts or not value.isdigit():
            raise UsageError(f"--counts takes name=N for {', '.join(counts)}; got {part!r}")
        counts[name] = int(value)
    return counts


def build_fim(run_dirs: list[Path], gen_out: Path, counts: dict[str, int], *, seed: int = 0,
              aligns: dict[str, dict] | None = None, real_out: Path | None = None) -> dict[str, int]:
    """The infill windows of the `fim` command: infill = real-middle windows (build(): a run directory with the real codes
    as targets, written to real_out), delete and event = teacher-generation requests (build_infill_delete,
    build_infill_event: gen_out/requests.jsonl only; teacher.batch_generate makes the middles, a QC and extract_targets
    follow). Returns how many rows each kind made."""
    aligns = aligns or {}
    if not aligns:
        raise UsageError("infill windows need alignment rows (--align)")
    if counts.get("infill") and real_out is None:
        raise UsageError("infill (real middles) needs --out, the run directory it is written to")
    gen_kinds = [k for k in ("delete", "event") if counts.get(k)]
    made: dict[str, int] = {}
    rows: list[dict] = []
    if gen_kinds:
        if (Path(gen_out) / "requests.jsonl").exists():
            raise UsageError(f"{Path(gen_out) / 'requests.jsonl'} exists")
        pool, infos = load_pool(run_dirs)
        if not pool:
            raise UsageError("no usable clips: every source row is rejected, unencoded or without a speaker")
        _check_sources(pool, infos)
        for kind, builder in (("delete", build_infill_delete), ("event", build_infill_event)):
            n = counts.get(kind, 0)
            if not n:
                continue
            items = builder(pool, aligns, n, random.Random(f"{seed}:{kind}"))
            if len(items) < n:
                raise UsageError(f"{kind}: {n} asked for, {len(items)} windows qualify")
            made[kind] = len(items)
            rows += items
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise UsageError("request ids collide")
    if counts.get("infill"):
        made["infill"] = build(run_dirs, Path(real_out), {"infill": counts["infill"]}, seed=seed, aligns=aligns)["infill"]
    if rows:
        out = Path(gen_out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "requests.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        (out / "fim.json").write_text(json.dumps(
            {"seed": seed, "counts": {k: made[k] for k in gen_kinds}, "sources": [str(Path(p).resolve()) for p in run_dirs],
             "note": "teacher-generation infill requests: middle audio is generated later (teacher.batch_generate); "
                     "references and previous_takes are empty (infill cannot be combined with them)"},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.multitask", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    fim = sub.add_parser("fim", help="infill windows: real middles (run dir) + deletion and zero-text event windows (requests.jsonl)")
    fim.add_argument("--from", dest="from_runs", action="append", required=True, type=Path, help="a QC'd and encoded run (repeat)")
    fim.add_argument("--align", action="append", required=True, type=Path, help="ming_align output (JSONL) (repeat)")
    fim.add_argument("--counts", default=",".join(f"{k}={v}" for k, v in FIM_COUNTS.items()),
                     help="infill=N (real middles), delete=N, event=N (teacher-generation requests); default %(default)s")
    fim.add_argument("--out", type=Path, default=None, help="run directory for the real-middle infill rows")
    fim.add_argument("--gen-out", type=Path, default=None, help="directory that gets requests.jsonl for delete and event")
    fim.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("build", help="write a run directory of multi_ref, long_form and infill requests from real runs")
    b.add_argument("--from", dest="from_runs", action="append", required=True, type=Path, help="a QC'd and encoded run (repeat)")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--align", action="append", default=[], type=Path, help="ming_align output (JSONL), for infill (repeat)")
    b.add_argument("--counts", required=True, help="multi_ref=N,long_form=N,infill=N")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--ref-weights", default="1=1,2=1,3=1", help="weights of 1, 2 and 3 references in multi_ref")
    args = parser.parse_args(argv)
    if args.cmd == "fim":
        try:
            counts = parse_fim_counts(args.counts)
            if (counts["delete"] or counts["event"]) and args.gen_out is None:
                raise UsageError("delete and event need --gen-out")
            made = build_fim(args.from_runs, args.gen_out, counts, seed=args.seed, aligns=load_aligns(args.align),
                             real_out=args.out)
        except UsageError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"{sum(made.values())} windows {made}" + (f" -> real {args.out}" if "infill" in made else "")
              + (f", generation requests -> {args.gen_out}" if args.gen_out and set(made) & {"delete", "event"} else ""))
        return 0
    try:
        made = build(
            args.from_runs, args.out, parse_counts(args.counts), seed=args.seed,
            ref_weights=parse_weights(args.ref_weights), aligns=load_aligns(args.align),
        )
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{sum(made.values())} requests {made} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

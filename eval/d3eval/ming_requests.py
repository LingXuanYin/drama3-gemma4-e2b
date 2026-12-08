"""Request sets for the Chinese Ming-Freeform edits: one Figure 14 infill request per item (ability continuation_edit).

Per item: the edit window (ming_window.plan_window) over the source's per-character times, the window in codec frames
(prefix_frames, suffix_frames), and frames_hint. The request carries the source wav (the generator encodes it),
the full target text as text, and meta with op, split, source wav, source text, target text, cer_text = target.

Two timing modes:
- forced (the protocol): times from the aligner's output (ming_align); written to A:/.../eval/sets/ming-zh-<split>/.
- uniform (NOT THE PROTOCOL, for tests and dry runs): the clip duration split evenly over the characters; written to
  ming-zh-<split>-uniform/ and marked in meta.timing. Never write it to the protocol directory.

Items that cannot form a window (no change, the whole clip deleted, or an alignment that does not match the
transcript) are skipped with a reason in skipped.jsonl; they are not sent with a made-up window.

CLI:
    python -m d3eval.ming_requests --align <align.jsonl> [--split basic|open|both] [--insertion boundary|previous-char]
    python -m d3eval.ming_requests --uniform [--split ...]        (reads durations from the wavs; dry run)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from d3eval.ming_items import BENCH_ROOT, OP_NAME, OPS, SPLITS, Item, load_items
from d3eval.ming_window import (
    INSERTION_BOUNDARY,
    INSERTION_MODES,
    INSERTION_PREVIOUS,
    AlignmentMismatch,
    WindowError,
    char_times,
    plan_window,
    uniform_char_times,
)

SETS_ROOT = Path("D:/drama3_data/eval/sets")
ABILITY = "continuation_edit"
DATASET = "ming-freeform-audio-edit"
SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}
TIMING_FORCED = "forced-alignment (Qwen3-ForcedAligner-0.6B)"
TIMING_UNIFORM = "uniform (NOT THE PROTOCOL)"


def set_dir(split: str, uniform: bool, sets_root: Path = SETS_ROOT) -> Path:
    return sets_root / f"ming-zh-{split}{'-uniform' if uniform else ''}"


def request_row(item: Item, times: list[tuple[float, float]], duration_s: float, *, timing: str, insertion: str) -> dict:
    """The request row for one item. Raises WindowError when the item has no edit window."""
    plan = plan_window(item.source_text, item.target_text, times, duration_s, insertion=insertion)
    meta = item.meta()
    meta.update({
        "ability": ABILITY,
        "dataset": DATASET,
        "source_wav": item.wav.as_posix(),
        "source_text": item.source_text,
        "target_text": item.target_text,
        "cer_text": item.target_text,
        "window": {
            "start": plan.start,
            "end": plan.end,
            "source_text": plan.source_window,
            "new_text": plan.new_text,
            "start_s": round(plan.window_start_s, 4),
            "end_s": round(plan.window_end_s, 4),
        },
        "window_op": plan.op,  # from the diff; should equal the op of the directory
        "frames": {"prefix": plan.prefix_frames, "suffix": plan.suffix_frames, "hint": plan.frames_hint},
        "timing": timing,
        "insertion_window": insertion,
    })
    return {
        "id": item.id,
        "text": item.target_text,
        "references": [],
        "previous_takes": [],
        "infill": {
            "source": {"audio_path": item.wav.as_posix()},
            "prefix_frames": plan.prefix_frames,
            "suffix_frames": plan.suffix_frames,
            "frames_hint": plan.frames_hint,
        },
        "sampling": dict(SAMPLING),
        "meta": meta,
    }


@dataclass
class BuildResult:
    rows: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    op_mismatch: list[str] = field(default_factory=list)


def build(items: list[Item], timing_of, *, timing: str, insertion: str) -> BuildResult:
    """Rows for items in order. timing_of(item) -> (per-character times, duration_s), or raises AlignmentMismatch."""
    if insertion not in INSERTION_MODES:
        raise ValueError(f"insertion must be one of {INSERTION_MODES}")
    result = BuildResult()
    for item in items:
        try:
            times, duration_s = timing_of(item)
            row = request_row(item, times, duration_s, timing=timing, insertion=insertion)
        except (WindowError, AlignmentMismatch) as exc:
            result.skipped.append({"id": item.id, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if row["meta"]["window_op"] != OP_NAME[item.op]:
            result.op_mismatch.append(item.id)
        result.rows.append(row)
    return result


def _record_file_name(key: str) -> str:
    parts = key.split("-", 3)
    if len(parts) == 4 and parts[0] == "ming" and parts[1] in SPLITS and parts[2] in OPS:
        return parts[3]
    return key


def forced_timing(records: dict[str, dict]):
    """timing_of for the protocol: the aligner's records keyed by file_name or item.id (ming_align output)."""
    by_file: dict[str, list[dict]] = {}
    for key, rec in records.items():
        by_file.setdefault(_record_file_name(key), []).append(rec)

    def timing_of(item: Item):
        direct = records.get(item.id)
        if direct is not None and direct.get("text") == item.source_text:
            record = direct
        else:
            candidates = by_file.get(item.file_name, ())
            record = next((r for r in candidates if r.get("text") == item.source_text), None)
            if record is None and len(candidates) == 1 and "error" in candidates[0] and "text" not in candidates[0]:
                record = candidates[0]
            if record is None:
                if direct is None and not candidates:
                    raise AlignmentMismatch("no alignment record for this wav")
                raise AlignmentMismatch("alignment was made for another transcript")
        if "error" in record:
            raise AlignmentMismatch(f"aligner error: {record['error']}")
        duration_s = float(record["duration_s"])
        return char_times(record["units"], item.source_text, duration_s), duration_s

    return timing_of


def uniform_timing(item: Item):
    """NOT THE PROTOCOL: the wav's duration split evenly over the kept characters of the source transcript."""
    import soundfile as sf

    duration_s = float(sf.info(str(item.wav)).duration)
    return uniform_char_times(item.source_text, duration_s), duration_s


def read_alignment(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[row["id"]] = row
    return records


def write_set(split: str, result: BuildResult, *, uniform: bool, insertion: str, sets_root: Path = SETS_ROOT) -> Path:
    out = set_dir(split, uniform, sets_root)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "requests.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in result.rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "skipped.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in result.skipped:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    info = {
        "split": split,
        "timing": TIMING_UNIFORM if uniform else TIMING_FORCED,
        "insertion_window": insertion,
        "requests": len(result.rows),
        "skipped": len(result.skipped),
        "op_mismatch": result.op_mismatch,
        "sampling": SAMPLING,
    }
    (out / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.ming_requests", description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--align", type=Path, help="ming_align output (JSONL); the protocol")
    mode.add_argument("--uniform", action="store_true", help="NOT THE PROTOCOL: even split of each clip's duration")
    parser.add_argument("--root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--sets-root", type=Path, default=SETS_ROOT)
    parser.add_argument("--split", choices=("basic", "open", "both"), default="both")
    parser.add_argument("--insertion", choices=INSERTION_MODES, default=INSERTION_BOUNDARY)
    parser.add_argument("--insert-context-chars", type=int, choices=(0, 1), default=None,
                        help="0 = --insertion boundary (default), 1 = --insertion previous-char")
    args = parser.parse_args(argv)
    if args.insert_context_chars is not None:
        args.insertion = INSERTION_BOUNDARY if args.insert_context_chars == 0 else INSERTION_PREVIOUS
    splits = SPLITS if args.split == "both" else (args.split,)
    records = read_alignment(args.align) if args.align else {}
    for split in splits:
        items = load_items(args.root, splits=(split,))
        timing_of = uniform_timing if args.uniform else forced_timing(records)
        timing = TIMING_UNIFORM if args.uniform else TIMING_FORCED
        result = build(items, timing_of, timing=timing, insertion=args.insertion)
        out = write_set(split, result, uniform=args.uniform, insertion=args.insertion, sets_root=args.sets_root)
        print(f"{out}: {len(result.rows)} requests, {len(result.skipped)} skipped, "
              f"{len(result.op_mismatch)} op mismatches", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

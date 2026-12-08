"""Step-Audio-Edit (Chinese) request builders: iteration 0, iteration k, and the paralinguistic infill.

python -m d3eval.stepedit_requests iter0 --out <dir>
    emotion and style: plain cloning of gen_text (ability voice_cloning); paralinguistic: plain cloning of the
    text without its event tag (the source take, ability point_tag). Writes <dir>/requests.jsonl.
python -m d3eval.stepedit_requests iterk --prev-run <run dir> --k 1..3 --out <dir>
    emotion and style only. Each row takes the previous run's row and follows teacher/native_sets.py direct_s2:
    text "[<note> versus previous] <line>", the original references, and the most recent take as previous_takes;
    meta.ability is "directing" (the blind A/B page groups these rounds apart from plain cloning).
python -m d3eval.stepedit_requests align-in --source-run <iter0 run dir> --out <align_in.jsonl> [--force]
    writes Qwen3-ForcedAligner-0.6B / d3eval.ming_align JSONL input over ok paralinguistic source takes.
python -m d3eval.stepedit_requests ptinfill --source-run <iter0 run dir> (--timing <json> | --align <aligned.jsonl> | --uniform-fallback) --out <dir>
    the Figure 14 infill over the window around the event (native_sets.py fim() rule for an insertion).
    --timing: {"<source row id>": [[start_ms, end_ms], ...]}, one pair per spoken character of the source text.
    --align: ming_align JSONL output ({id, duration_s, text, units}); bad/missing alignment rows are skipped.
    --uniform-fallback: spreads the source take evenly over its characters. For dry runs only; rows say so.

Each command refuses to overwrite an existing requests.jsonl unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from d3eval.runfiles import RunDir
from d3eval.stepedit import (
    BENCH_DIR,
    DATASET,
    EVENT_TAG,
    EXPECTED_ZH,
    LANG,
    PREFIX,
    SAMPLING,
    SETS_DIR,
    TASKS,
    note_text,
    point_text,
    split_event,
    zh_rows,
)

REVISION_TASKS = ("emotion", "style")


def _reference(bench_dir: Path, row: dict[str, Any]) -> dict[str, str]:
    path = Path(bench_dir) / row["prompt_audio"]
    if not path.is_file():
        raise FileNotFoundError(f"reference audio missing: {path} (run d3eval.stepedit_fetch)")
    return {"audio_path": path.as_posix(), "text": row["prompt_text"]}


def build_iter0(bench_dir: Path = BENCH_DIR, expected: dict[str, int] | None = EXPECTED_ZH) -> list[dict[str, Any]]:
    """Iteration-0 rows. expected: the zh row counts to insist on (None for tiny test fixtures)."""
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        source = zh_rows(bench_dir, task)
        if expected is not None and len(source) != expected[task]:
            raise ValueError(f"{task}: {len(source)} zh rows, expected {expected[task]}")
        for index, src in enumerate(source):
            item = f"{PREFIX[task]}-{index:04d}"
            meta: dict[str, Any] = {
                "dataset": DATASET, "benchmark": "Step-Audio-Edit", "task": task, "item": item,
                "bench_id": src["id"], "speaker": src["speaker"], "target": src["task_sub"],
                "lang": LANG, "gen_text": src["gen_text"], "iteration": 0,
            }
            if task == "paralinguistic":
                text, split_before = split_event(src["gen_text"], src["task_sub"])
                meta.update(ability="point_tag", role="source", event=src["task_sub"], split_before=split_before)
            else:
                text = src["gen_text"]
                meta.update(ability="voice_cloning")
            meta["cer_text"] = text
            rows.append({"id": f"{item}-i0", "text": text, "references": [_reference(bench_dir, src)],
                         "previous_takes": [], "sampling": SAMPLING, "meta": meta})
    return rows


def micro_rows(rows: list[dict[str, Any]], per_event: int = 2, per_target: int = 1) -> list[dict[str, Any]]:
    """A probe subset of iteration 0: the first per_event rows of each paralinguistic label and the first
    per_target rows of each emotion and style target, in iteration-0 order (2 x 10 + 12 = 32 by default)."""
    taken: dict[tuple[str, str], int] = {}
    out = []
    for row in rows:
        meta = row["meta"]
        key = (meta["task"], meta["event"] if meta["task"] == "paralinguistic" else meta["target"])
        limit = per_event if meta["task"] == "paralinguistic" else per_target
        if taken.get(key, 0) < limit:
            taken[key] = taken.get(key, 0) + 1
            out.append(row)
    return out


def build_iterk(prev_run: RunDir, k: int) -> tuple[list[dict[str, Any]], int]:
    """Iteration k from the rows of the previous run. Returns (rows, number of rows skipped because the
    previous take is missing or not ok). Raises if the previous run is not iteration k-1."""
    if k not in (1, 2, 3):
        raise ValueError(f"k must be 1, 2 or 3; got {k}")
    results = prev_run.latest_results()
    rows: list[dict[str, Any]] = []
    skipped = 0
    for prev in prev_run.read_requests():
        meta = prev["meta"]
        if meta["task"] not in REVISION_TASKS:
            continue
        if meta["iteration"] != k - 1:
            raise ValueError(f"{prev['id']} is iteration {meta['iteration']}; expected {k - 1} from {prev_run.path}")
        res = results.get(prev["id"])
        wav = prev_run.wav_path(prev["id"])
        if res is None or res.get("status") != "ok" or not wav.is_file():
            skipped += 1
            continue
        line = meta["gen_text"]
        note = note_text(meta["target"])
        rows.append({
            "id": f"{meta['item']}-i{k}",
            "text": f"{note} {line}",
            "references": prev["references"],
            "previous_takes": [{"audio_path": wav.resolve().as_posix(), "text": prev["text"]}],
            "sampling": SAMPLING,
            "meta": {**meta, "ability": "directing", "iteration": k, "note": note, "prev_id": prev["id"], "cer_text": line},
        })
    return rows, skipped


def _window_timing(stamps: Any, kept: int, duration_s: float, uniform: bool, row_id: str) -> list[list[float]]:
    """[start_ms, end_ms] per spoken character: aligned stamps, or the uniform fallback over the take."""
    if uniform:
        step = duration_s * 1000 / kept
        return [[i * step, (i + 1) * step] for i in range(kept)]
    if stamps is None:
        raise KeyError(f"no timing for {row_id} in the timing file")
    if len(stamps) != kept:
        raise ValueError(f"{row_id}: {len(stamps)} timings for {kept} spoken characters")
    for pair in stamps:
        if len(pair) != 2 or not pair[0] <= pair[1]:
            raise ValueError(f"{row_id}: bad timing pair {pair}")
    return stamps


def build_align_in(source_run: RunDir) -> tuple[list[dict[str, Any]], list[str]]:
    """JSONL input rows for Qwen3-ForcedAligner-0.6B / d3eval.ming_align over ok paralinguistic source takes."""
    results = source_run.latest_results()
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for src in source_run.read_requests():
        meta = src["meta"]
        if meta["task"] != "paralinguistic":
            continue
        res = results.get(src["id"])
        wav = (source_run.path / res["wav"]) if res and res.get("wav") else source_run.wav_path(src["id"])
        if res is None or res.get("status") != "ok" or not wav.is_file():
            skipped.append(src["id"])
            continue
        wav_posix = wav.resolve().as_posix()
        rows.append({
            "id": src["id"],
            "wav": wav_posix,
            "wav_path": wav_posix,
            "text": src["text"],
            "language": "Chinese",
        })
    return rows, skipped


def write_align_in(out_path: Path, rows: list[dict[str, Any]], force: bool) -> Path:
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} exists; pass --force to replace it")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out_path}: {len(rows)} align-in rows")
    return out_path


def read_align_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[row["id"]] = row
    return records


def build_ptinfill(
    source_run: RunDir,
    timing: dict[str, Any] | None,
    insert_context_chars: int = 0,
    *,
    align: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """One infill request per paralinguistic source take. timing None (without align) means the uniform fallback.
    insert_context_chars 0 (default): an empty window at the tag's position (§5.5 widens only a deletion's window);
    1: the window covers the spoken character before the tag (native_sets.py fim()), for a small comparison.
    Returns (rows, ids skipped because the source take is missing/not ok or its alignment failed)."""
    if insert_context_chars not in (0, 1):
        raise ValueError(f"insert_context_chars must be 0 or 1; got {insert_context_chars}")
    results = source_run.latest_results()
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for src in source_run.read_requests():
        meta = src["meta"]
        if meta["task"] != "paralinguistic":
            continue
        res = results.get(src["id"])
        codes = source_run.path / "codes" / f"{src['id']}.npy"
        if res is None or res.get("status") != "ok" or not codes.is_file():
            skipped.append(src["id"])
            continue
        frames = int(res["completion_tokens"])
        duration = float(res["duration_s"])
        fps = frames / duration
        base = src["text"]
        kept = sum(ch.isalnum() for ch in base)
        if align is not None:
            from d3eval.ming_window import AlignmentMismatch, char_times

            rec = align.get(src["id"])
            if rec is None or "error" in rec:
                skipped.append(src["id"])
                continue
            try:
                char_pairs = char_times(rec["units"], base, float(rec["duration_s"]))
            except AlignmentMismatch:
                skipped.append(src["id"])
                continue
            pairs = [[s * 1000.0, e * 1000.0] for s, e in char_pairs]
        else:
            stamps = None if timing is None else timing.get(src["id"])
            pairs = _window_timing(stamps, kept, duration, timing is None, src["id"])
        if insert_context_chars == 0:
            # empty window at the tag: the end of the character before it, or the start of the first one
            n = meta["split_before"]
            k = None
            at_ms = pairs[n - 1][1] if n > 0 else pairs[0][0]
            prefix = suffix = min(frames, max(0, round(at_ms / 1000 * fps)))
        else:
            # native_sets.py fim(), insertion rule: window = the spoken character before the tag, or the first
            # one when the tag is at the start.
            k = max(meta["split_before"] - 1, 0)
            prefix = max(0, math.floor(pairs[k][0] / 1000 * fps))
            suffix = min(frames, math.ceil(pairs[k][1] / 1000 * fps))
        if not prefix <= suffix:
            raise ValueError(f"{src['id']}: empty window {prefix}..{suffix}")
        spoken = [ch for ch in base if ch.isalnum()]
        new_meta = {
            **meta, "role": "infill", "iteration": 1, "source_id": src["id"], "cer_text": base,
            "timing": "UNIFORM_FALLBACK" if (timing is None and align is None) else "aligned",
            "window_char_index": k, "window_char": None if k is None else spoken[k], "source_frames": frames, "fps": fps,
            "insert_context_chars": insert_context_chars,
            "event_tag": EVENT_TAG[meta["event"]][0],
        }
        rows.append({
            "id": f"{meta['item']}-i1",
            "text": point_text(meta["gen_text"], meta["event"]),
            "references": [],
            "previous_takes": [],
            "infill": {
                "source": {"codes_path": codes.resolve().as_posix()},
                "prefix_frames": prefix,
                "suffix_frames": suffix,
                # The tag's letters are not spoken: no length hint, unlike native_sets fim() (flagged).
                "frames_hint": None,
            },
            "sampling": SAMPLING,
            "meta": new_meta,
        })
    return rows, skipped


def write_requests(out_dir: Path, rows: list[dict[str, Any]], force: bool) -> Path:
    out_dir = Path(out_dir)
    path = out_dir / "requests.jsonl"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for row in rows:
        meta = row.get("meta", {})
        key = f"{meta.get('task', '?')}/i{meta.get('iteration', '?')}"
        counts[key] = counts.get(key, 0) + 1
    print(f"{path}: {len(rows)} rows {counts}")
    return path


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("iter0")
    p0.add_argument("--bench", type=Path, default=BENCH_DIR)
    p0.add_argument("--out", type=Path, default=SETS_DIR / "iter0")
    p0.add_argument("--force", action="store_true")
    pk = sub.add_parser("iterk")
    pk.add_argument("--prev-run", type=Path, required=True)
    pk.add_argument("--k", type=int, required=True, choices=(1, 2, 3))
    pk.add_argument("--out", type=Path, required=True)
    pk.add_argument("--force", action="store_true")
    pa = sub.add_parser("align-in")
    pa.add_argument("--source-run", type=Path, required=True)
    pa.add_argument("--out", type=Path, required=True)
    pa.add_argument("--force", action="store_true")
    pp = sub.add_parser("ptinfill")
    pp.add_argument("--source-run", type=Path, required=True)
    group = pp.add_mutually_exclusive_group(required=True)
    group.add_argument("--timing", type=Path)
    group.add_argument("--align", type=Path, help="ming_align output (JSONL)")
    group.add_argument("--uniform-fallback", action="store_true")
    pp.add_argument("--out", type=Path, default=SETS_DIR / "pt-infill")
    pp.add_argument("--insert-context-chars", type=int, choices=(0, 1), default=0,
                    help="0: empty window at the tag (default); 1: also the spoken character before it")
    pm = sub.add_parser("micro", help="a small iteration-0 probe set: per paralinguistic label and per emotion/style target")
    pm.add_argument("--bench", type=Path, default=BENCH_DIR)
    pm.add_argument("--per-event", type=int, default=2)
    pm.add_argument("--per-target", type=int, default=1)
    pm.add_argument("--out", type=Path, default=SETS_DIR.parent / "step-edit-micro" / "iter0")
    pm.add_argument("--force", action="store_true")
    pp.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    if args.cmd == "iter0":
        write_requests(args.out, build_iter0(args.bench), args.force)
    elif args.cmd == "micro":
        write_requests(args.out, micro_rows(build_iter0(args.bench), args.per_event, args.per_target), args.force)
    elif args.cmd == "iterk":
        rows, skipped = build_iterk(RunDir(args.prev_run.resolve()), args.k)
        if skipped:
            print(f"skipped {skipped} rows whose previous take is not ok")
        write_requests(args.out, rows, args.force)
    elif args.cmd == "align-in":
        rows, skipped = build_align_in(RunDir(args.source_run.resolve()))
        if skipped:
            print(f"skipped {len(skipped)} paralinguistic source takes that are not ok: {skipped[:5]}")
        write_align_in(args.out, rows, args.force)
    else:
        timing = json.loads(args.timing.read_text(encoding="utf-8")) if args.timing is not None else None
        align = read_align_jsonl(args.align) if args.align is not None else None
        rows, skipped = build_ptinfill(
            RunDir(args.source_run.resolve()), timing, args.insert_context_chars, align=align
        )
        if skipped:
            print(f"skipped {len(skipped)} source takes that are not ok or failed alignment: {skipped[:5]}")
        if timing is None and align is None:
            print("UNIFORM FALLBACK timing: windows are not aligned; use only for dry runs")
        write_requests(args.out, rows, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

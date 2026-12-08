"""Forced alignment of Ming-Freeform source wavs to their transcripts, with Qwen3-ForcedAligner-0.6B (the aligner of Drama 3's protocol, report 5.5).

Input: JSONL rows {"id", "wav", "text"}, from `python -m d3eval.ming_items --align-in <file>` (one row per source wav).
Output: JSONL, one row per input id, in input order:
    {"id", "wav", "text", "duration_s", "units": [{"text", "start_s", "end_s"}], "aligner", "language"}
    or {"id", "wav", "text", "error": "..."} when the wav or the alignment fails.
units are the aligner's items for the transcript (the card's result[0]), with times in seconds (the card's example
prints start_time/end_time; the unit is confirmed by the duration check in ming_window.char_times at build time).
duration_s is the wav's length from soundfile. ming_requests reads this file (forced timing).

Model usage, from the Qwen3-ForcedAligner-0.6B model card (read; no weights were downloaded here):
    from qwen_asr import Qwen3ForcedAligner
    model = Qwen3ForcedAligner.from_pretrained("Qwen/Qwen3-ForcedAligner-0.6B", dtype=torch.bfloat16, device_map="cuda:0")
    results = model.align(audio=<wav path>, text=<transcript>, language="Chinese")
    results[0] is the list of items; each has .text, .start_time, .end_time.
The package is qwen-asr (pip install -U qwen-asr). qwen_asr is imported only inside run(), so importing this module
and the rest of d3eval.ming_* needs neither torch nor the aligner.

GPU: the eval card (V100, GPU-00000000-0000-0000-0000-000000000200) by default, through the repo's device lock
(d3eval.gpu), as the other eval runs take it. Run it there; not on this machine.

    CUDA_VISIBLE_DEVICES unset (the CLI pins it to the chosen card's UUID)
    python -m d3eval.ming_align --in <align_in.jsonl> --out <align.jsonl> [--batch 32] [--ticket <id>] [--resume]

Batching: align() takes lists (qwen-asr 0.0.6, Qwen3ForcedAligner.align: audio, text and language lists, one padded
forward). Rows are sorted by wav length and sent `--batch` at a time, so a batch pads little; when a batch raises,
its rows are aligned one by one, so the bad wav gets its own error row and the others still align. Rows are written
in input order. Batched and single-row timings can differ in the last bit of bf16; not compared on a GPU here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
LANGUAGE = "Chinese"
DEFAULT_GPU_UUID = "GPU-00000000-0000-0000-0000-000000000200"  # V100, the eval card (CLAUDE.md, 本机约定)
NEED_BYTES = 3 * 2**30  # a 0.6B model in bf16 with activations for clips of a few seconds
PURPOSE = "ming-freeform forced alignment"
DEFAULT_BATCH = 32


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def wav_duration_s(wav: str) -> float:
    import soundfile as sf

    return float(sf.info(wav).duration)


def unit_rows(items) -> list[dict]:
    return [{"text": str(item.text), "start_s": float(item.start_time), "end_s": float(item.end_time)} for item in items]


def _load_model():
    import torch
    from qwen_asr import Qwen3ForcedAligner

    return Qwen3ForcedAligner.from_pretrained(ALIGNER_REPO, dtype=torch.bfloat16, device_map="cuda:0")


def _record(row: dict, duration_s: float, items) -> dict:
    return {"id": row["id"], "wav": row["wav"], "text": row["text"], "duration_s": duration_s,
            "units": unit_rows(items), "aligner": ALIGNER_REPO, "language": LANGUAGE}


def _error(row: dict, exc: Exception) -> dict:
    return {"id": row["id"], "wav": row["wav"], "text": row["text"], "error": f"{type(exc).__name__}: {exc}"}


def align_rows(model, rows: list[dict], batch: int) -> list[dict]:
    """One record per row, in the order of rows: aligned in batches of rows of similar length; a batch that raises is
    retried row by row, so one bad wav costs only its own row."""
    records: dict[int, dict] = {}
    durations: dict[int, float] = {}
    for k, row in enumerate(rows):
        try:
            durations[k] = wav_duration_s(row["wav"])
        except Exception as exc:  # unreadable wav: its own error row, not sent to the aligner
            records[k] = _error(row, exc)
    order = sorted(durations, key=durations.get)
    for start in range(0, len(order), batch):
        group = order[start:start + batch]
        try:
            results = model.align(audio=[rows[k]["wav"] for k in group], text=[rows[k]["text"] for k in group],
                                  language=[LANGUAGE] * len(group))
            if len(results) != len(group):
                raise RuntimeError(f"aligner returned {len(results)} results for {len(group)} rows")
            for k, items in zip(group, results):
                records[k] = _record(rows[k], durations[k], items)
        except Exception:
            for k in group:
                try:
                    records[k] = _record(rows[k], durations[k], model.align(audio=rows[k]["wav"], text=rows[k]["text"], language=LANGUAGE)[0])
                except Exception as exc:  # one bad wav does not stop the run; it is recorded and the builder skips it
                    records[k] = _error(rows[k], exc)
    return [records[k] for k in range(len(rows))]


def run(rows: list[dict], out_path: Path, *, resume: bool, batch: int = DEFAULT_BATCH, model=None) -> dict:
    """Align every row on the GPU that is already pinned and checked. Returns counts. Records are written after each
    chunk of `batch * 8` rows, so --resume loses at most one chunk."""
    done: set[str] = set()
    if resume and out_path.exists():
        # only aligned rows count as done: an error row is retried, and read_alignment keeps the last row per id
        done = {r["id"] for r in (json.loads(line) for line in open(out_path, encoding="utf-8") if line.strip())
                if "error" not in r}
    if model is None:
        model = _load_model()
    todo = [row for row in rows if row["id"] not in done]
    counts = {"aligned": 0, "error": 0, "resumed": len(done)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk = max(1, batch) * 8
    with open(out_path, "a", encoding="utf-8", newline="\n") as handle:
        for start in range(0, len(todo), chunk):
            for record in align_rows(model, todo[start:start + chunk], max(1, batch)):
                counts["error" if "error" in record else "aligned"] += 1
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    return counts


def main(argv: list[str] | None = None) -> int:
    from d3eval import gpu

    parser = argparse.ArgumentParser(prog="python -m d3eval.ming_align", description=__doc__.split("\n")[0])
    parser.add_argument("--in", dest="src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuid", default=DEFAULT_GPU_UUID)
    parser.add_argument("--ticket", default="ming-freeform")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="rows per align() call (sorted by length)")
    args = parser.parse_args(argv)

    rows = read_rows(args.src)
    device = gpu.resolve(args.gpu_uuid)
    gpu.pin_visible(device)
    import torch

    gpu.check_card(torch, device, NEED_BYTES)
    line = gpu.lock_line(args.ticket, PURPOSE, device, gpu.eta_text(len(rows), 1.0))
    with gpu.device_lock(device, line):
        counts = run(rows, args.out, resume=args.resume, batch=args.batch)
    print(json.dumps({"rows": len(rows), **counts, "out": str(args.out)}, ensure_ascii=False), flush=True)
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

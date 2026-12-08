"""Chinese items of Ming-Freeform-Audio-Edit (inclusionAI/Ming-Freeform-Audio-Edit-Benchmark).

The metadata is six pipe-separated CSVs under meta/{del,ins,sub}/: the "basic" split and the full split, which the
benchmark's eval script calls "open" (our split name). Columns: file_name|path|instruction|original_text|edited_text.
path is the source wav relative to the benchmark root. original_text is the source recording's transcript and
edited_text the target text. The op comes from the directory: del = deletion, ins = insertion, sub = substitution.

CLI (lists the items and writes the alignment input for ming_align):
    python -m d3eval.ming_items [--root <benchmark dir>] [--align-in <out.jsonl>]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BENCH_ROOT = Path("D:/drama3_data/eval/benchmarks/ming-freeform")
HEADER = ["file_name", "path", "instruction", "original_text", "edited_text"]
SPLIT_CSV = {
    "basic": {"del": "meta/del/meta_zh_deletion_basic.csv", "ins": "meta/ins/meta_zh_insertion_basic.csv",
              "sub": "meta/sub/meta_zh_substitution_basic.csv"},
    "open": {"del": "meta/del/meta_zh_deletion.csv", "ins": "meta/ins/meta_zh_insertion.csv",
             "sub": "meta/sub/meta_zh_substitution.csv"},
}
SPLITS = tuple(SPLIT_CSV)
OPS = ("del", "ins", "sub")
# The op names as the window module and the request meta use them.
OP_NAME = {"del": "deletion", "ins": "insertion", "sub": "substitution"}


class ItemError(ValueError):
    """The metadata does not have the shape this module expects."""


@dataclass(frozen=True)
class Item:
    id: str  # ming-<split>-<op>-<file_name>: unique within a split and op
    split: str  # basic | open
    op: str  # del | ins | sub
    file_name: str  # the wav's stem, also its key in the alignment file
    wav: Path  # absolute source wav
    instruction: str
    source_text: str  # original_text, stripped
    target_text: str  # edited_text, stripped

    def meta(self) -> dict:
        return {"split": self.split, "op": OP_NAME[self.op], "item_id": self.file_name,
                "instruction": self.instruction}


def read_split_csv(path: Path) -> list[dict]:
    """Rows of one metadata CSV as dicts. Refuses a wrong header or a row that does not have five fields."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="|"))
    if not rows or rows[0] != HEADER:
        raise ItemError(f"{path}: header is {rows[0] if rows else None}, expected {HEADER}")
    out = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(HEADER):
            raise ItemError(f"{path}:{number}: {len(row)} fields, expected {len(HEADER)}")
        out.append(dict(zip(HEADER, row)))
    return out


def load_items(root: Path = BENCH_ROOT, splits: tuple[str, ...] = SPLITS, ops: tuple[str, ...] = OPS) -> list[Item]:
    """Every Chinese item in the chosen splits and ops, in CSV order. Raises ItemError on a duplicate id."""
    items: list[Item] = []
    seen: set[str] = set()
    for split in splits:
        for op in ops:
            for row in read_split_csv(root / SPLIT_CSV[split][op]):
                file_name = row["file_name"].strip()
                wav_rel = row["path"].strip()
                if not file_name or not wav_rel.endswith(".wav"):
                    raise ItemError(f"{split}/{op}: bad row {row}")
                item = Item(
                    id=f"ming-{split}-{op}-{file_name}",
                    split=split,
                    op=op,
                    file_name=file_name,
                    wav=(root / wav_rel).resolve(),
                    instruction=row["instruction"].strip(),
                    source_text=row["original_text"].strip(),
                    target_text=row["edited_text"].strip(),
                )
                if item.id in seen:
                    raise ItemError(f"duplicate item id {item.id}")
                seen.add(item.id)
                items.append(item)
    return items


def align_inputs(items: list[Item]) -> list[dict]:
    """One (id, wav, text) per distinct (file_name, source_text) pair for ming_align.
    The first transcript seen for a wav uses id=file_name; any extra transcript for that wav uses id=item.id."""
    rows: list[dict] = []
    seen_files: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for item in items:
        pair = (item.file_name, item.source_text)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        row_id = item.id if item.file_name in seen_files else item.file_name
        seen_files.add(item.file_name)
        rows.append({"id": row_id, "wav": item.wav.as_posix(), "text": item.source_text})
    return rows


def summary(items: list[Item]) -> dict:
    counts = Counter((item.split, item.op) for item in items)
    return {
        "items": len(items),
        "by_split_op": {f"{split}/{op}": counts[(split, op)] for split in SPLITS for op in OPS},
        "source_wavs": len({item.file_name for item in items}),
        "no_change": sum(1 for item in items if item.source_text == item.target_text),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.ming_items", description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--align-in", type=Path, help="write the (id, wav, text) list for ming_align here")
    args = parser.parse_args(argv)
    items = load_items(args.root)
    print(json.dumps(summary(items), ensure_ascii=False, indent=2))
    if args.align_in:
        rows = align_inputs(items)
        args.align_in.parent.mkdir(parents=True, exist_ok=True)
        with open(args.align_in, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"align input: {len(rows)} wavs -> {args.align_in}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

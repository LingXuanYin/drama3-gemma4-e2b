"""Check a V4 bank file: one item per line (UTF-8, no blank lines, no "|"), no duplicates, no overlap with the scene3 eval lines.

    python datagen/banks_v4/check.py FILE [FILE ...]

A .tsv file is checked on its first column. Exit 1 if anything is wrong; prints counts and length stats either way.
The eval lines are the sentence pieces (6+ letters once punctuation and spaces are dropped) of meta.cer_text in the merged scene3
eval requests; a bank item that contains one of them is a leak.
"""

import json
import re
import statistics
import sys
from pathlib import Path

EVAL_REQUESTS = Path("D:/drama3_data/stage2/scene3-merged/requests.jsonl")


def plain(text: str) -> str:
    return re.sub(r"[\W_]", "", text).lower()


def eval_pieces() -> set[str]:
    pieces = set()
    if EVAL_REQUESTS.is_file():
        for line in EVAL_REQUESTS.read_text(encoding="utf-8").splitlines():
            meta = json.loads(line)["meta"]
            for piece in re.split(r"[。！？!?.，,；;]", meta["cer_text"]):
                if len(plain(piece)) >= 6:
                    pieces.add(plain(piece))
    return pieces


def read_items(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t")[0] for line in raw] if path.suffix == ".tsv" else raw


def check(path: Path, pieces: set[str]) -> list[str]:
    problems = []
    items = read_items(path)
    for number, item in enumerate(items, 1):
        if not item.strip():
            problems.append(f"line {number} is blank")
        if "|" in item:
            problems.append(f"line {number} has '|'")
    seen = {}
    for number, item in enumerate(items, 1):
        key = plain(item)
        if key in seen:
            problems.append(f"line {number} repeats line {seen[key]}: {item}")
        seen.setdefault(key, number)
    for number, item in enumerate(items, 1):
        hits = [p for p in pieces if p in plain(item)]
        if hits:
            problems.append(f"line {number} contains an eval line {hits[0]!r}: {item}")
    lengths = [len(item) for item in items] or [0]
    print(f"{path.name}: {len(items)} items, length min {min(lengths)} median {statistics.median(lengths)} max {max(lengths)}; "
          f"{len(problems)} problems")
    return problems


def main(argv) -> int:
    pieces = eval_pieces()
    if not pieces:
        print(f"warning: {EVAL_REQUESTS} not found, the eval-leak check is skipped", file=sys.stderr)
    bad = 0
    for name in argv:
        for problem in check(Path(name), pieces):
            print("  " + problem)
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

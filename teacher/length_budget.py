"""Give each request a max_new_tokens that fits its text, before data generation.

    python -m teacher.length_budget --requests R.jsonl --out OUT.jsonl

A generation that loops then stops early instead of running to 2048 frames. On the test-set baseline
a good take needed 6.0 frames per character at the median and 12.4 at most, so 15 frames per spoken
character (plus 50 per point tag) cuts none of them. A take that still hits the budget ends with
finish_reason "length", which QC rejects as before. An explicit max_new_tokens is kept; retries copy
the request row, so they keep the budget too.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

FRAMES_PER_CHAR = 15
FRAMES_PER_POINT_TAG = 50
FLOOR = 200
CAP = 2048
_SPEAKER_TAG = re.compile(r"<\|speaker:\d+\|>")
_POINT_TAG = re.compile(r"\[[^\[\]]*\]")


def max_new_tokens(text: str) -> int:
    """The frame budget of one text. Speaker tags, point tags, spaces and punctuation are not read."""
    text = _SPEAKER_TAG.sub("", text)
    text, tags = _POINT_TAG.subn("", text)
    chars = sum(1 for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))
    return min(CAP, max(FLOOR, FRAMES_PER_CHAR * chars + FRAMES_PER_POINT_TAG * tags))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m teacher.length_budget", description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.requests.resolve():
        parser.error("--out must not be the input file")
    rows = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").split("\n") if line.strip()]
    for row in rows:
        sampling = dict(row.get("sampling") or {})
        if sampling.get("max_new_tokens") is None:
            sampling["max_new_tokens"] = max_new_tokens(row["text"])
        row["sampling"] = sampling
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} requests written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

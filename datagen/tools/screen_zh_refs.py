#!/usr/bin/env python3
"""Acoustic screen of the zh reference prompts (Seed-TTS-eval zh), for the eval04 test set.

Reads the scan's scores.jsonl (one row per reference: ref_id, snr_db, dnsmos_bak, c50_mean_db, ...; a row that
failed to score carries error) and writes the verdict:
  passed    the references that reach no line and whose three values can all be judged
  excluded  each other reference, with its reasons (the measure, its value, the line it reached)

The lines are the noise and reverb thresholds of eval/d3eval/badcase/thresholds.py (its defaults, written into
the output), compared with <= as badcase's label() does: a value on a line has reached it.

    python datagen/tools/screen_zh_refs.py --scores D:/drama3_data/eval/zh-ref-acoustic/scores.jsonl --out datagen/zh_refs_excluded.json

Exit codes: 0 written; 2 refused (missing or malformed scores, a duplicate ref_id). Nothing is written then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "eval"))

from d3eval.badcase.thresholds import Thresholds  # noqa: E402

EXIT_OK, EXIT_REFUSED = 0, 2
# (score key, Thresholds field of the soft line, Thresholds field of the hard line, the name in a reason)
MEASURES = (
    ("c50_mean_db", "reverb_c50_soft_db", "reverb_c50_hard_db", "reverb C50"),
    ("snr_db", "noise_snr_soft_db", "noise_snr_hard_db", "noise SNR"),
    ("dnsmos_bak", "noise_bak_soft", "noise_bak_hard", "noise DNSMOS BAK"),
)
THRESHOLD_FIELDS = ("reverb_c50_soft_db", "reverb_c50_hard_db", "noise_snr_soft_db", "noise_snr_hard_db",
                    "noise_bak_soft", "noise_bak_hard")


class Refused(ValueError):
    """The scores cannot be screened: the message says why."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_scores(path: Path) -> list[dict]:
    if not path.is_file():
        raise Refused(f"scores not found: {path}")
    rows: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Refused(f"{path}, line {number}: not JSON ({exc})") from exc
        if not isinstance(row, dict) or not isinstance(row.get("ref_id"), str) or not row["ref_id"]:
            raise Refused(f"{path}, line {number}: not a scored reference (no ref_id)")
        if row["ref_id"] in seen:
            raise Refused(f"{path}, line {number}: duplicate ref_id {row['ref_id']}")
        seen.add(row["ref_id"])
        rows.append(row)
    return rows


def reasons_for(row: dict, thr: Thresholds) -> list[str]:
    """Why the row is excluded; empty when it reaches no line and all three values can be judged."""
    if row.get("error"):
        return [f"scoring error: {row['error']}"]
    reasons = []
    for key, soft_field, hard_field, name in MEASURES:
        value = row.get(key)
        if not _is_number(value):
            reasons.append(f"{key} cannot be judged ({value!r})")
            continue
        soft, hard = getattr(thr, soft_field), getattr(thr, hard_field)
        if value <= hard:
            reasons.append(f"{name} {value:.3f} <= hard {hard:.3f}")
        elif value <= soft:
            reasons.append(f"{name} {value:.3f} <= soft {soft:.3f}")
    return reasons


def build_report(scores: Path, rows: list[dict]) -> dict:
    thr = Thresholds()
    passed: list[str] = []
    excluded: list[dict] = []
    for row in sorted(rows, key=lambda r: r["ref_id"]):
        reasons = reasons_for(row, thr)
        if reasons:
            excluded.append({"ref_id": row["ref_id"], "reasons": reasons})
        else:
            passed.append(row["ref_id"])
    return {
        "scores": scores.as_posix(),
        "scores_sha256": hashlib.sha256(scores.read_bytes()).hexdigest(),
        "thresholds": {field: getattr(thr, field) for field in THRESHOLD_FIELDS},
        "rows": len(rows),
        "passed": passed,
        "excluded": excluded,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, required=True,
                        help="scores.jsonl from the acoustic scan (one row per reference)")
    parser.add_argument("--out", type=Path, required=True,
                        help="where to write the screen, e.g. datagen/zh_refs_excluded.json")
    args = parser.parse_args(argv)
    try:
        rows = read_scores(args.scores)
    except (OSError, Refused) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    report = build_report(args.scores, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(f"screened {report['rows']}: passed {len(report['passed'])}, excluded {len(report['excluded'])}"
          f" -> {args.out.as_posix()}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

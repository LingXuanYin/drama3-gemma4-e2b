"""Count and verify the Seed-TTS-eval zh meta lists, and check the downloaded files against the tree.

Prints one JSON document:
  lists   per list: line count, field-count distribution, prompt wavs that are missing (required),
          ground-truth wavs present and absent (optional), and the SHA-256 of the list file
  tree    the zh/ files of the saved tree listing (download_assets.py) checked against their digests
          (LFS sha256, or git blob sha1); mismatches and missing files listed
  pin_problems  the row counts (2020, 400, 2018), the list digests and the zh/ file count of the tree,
          compared with d3eval/pins.py; every difference is listed here

Line format (official README and get_wav_res_ref_text.py): utt|prompt_text|prompt_wav|infer_text
with an optional fifth field, the ground-truth wav (README: "if exists"). Prompt wav paths are relative
to the list's directory. Ground truth:
- the fifth field, when the line has one;
- otherwise zh/wavs/<utt>.wav for zh/meta.lst (test-zh). The official README does not state this; it is
  inferred. zh/non_para_reconstruct_meta.lst has an explicit fifth field on every line, and each one points
  at zh/wavs/<X>.wav for a meta.lst utt X with the same text, which supports the rule;
- zh/hardcase.lst (test-hard) has no ground truth. Its lines reuse meta.lst utts with altered text, so
  zh/wavs/<utt>.wav there is not their reference; those lines are counted as "not referenced".
A missing wav named by a fifth field is an error. A missing inferred wav is only counted.

Usage: python -X utf8 eval/tools/check_testset.py [--root DIR] [--tree JSON]
Exit status is 1 if a prompt wav is missing, an explicit ground-truth wav is missing, a tree entry fails,
or pin_problems is not empty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d3eval.fetch import verify_entry  # noqa: E402
from d3eval.paths import layout  # noqa: E402
from d3eval.pins import testset_problems  # noqa: E402

LISTS = ["zh/meta.lst", "zh/hardcase.lst", "zh/non_para_reconstruct_meta.lst"]
REQUIRED_LISTS = {"zh/meta.lst", "zh/hardcase.lst"}  # test-zh and test-hard; the third list is checked when present


def prompt_wav_ref(fields: list[str]) -> str | None:
    """Field 3 (index 2) in every format get_wav_res_ref_text.py reads (3, 4 or 5 fields)."""
    return fields[2] if len(fields) in (3, 4, 5) else None


HARDCASE = "zh/hardcase.lst"


def gt_wav_ref(utt: str, fields: list[str], inferred: bool) -> tuple[str | None, bool]:
    """(path, explicit). The fifth field when the line has one. Otherwise wavs/<utt>.wav when the list uses
    that convention (inferred=True, test-zh), else None: hardcase lines have no ground truth."""
    if len(fields) == 5:
        return fields[4], True
    if inferred:
        return f"wavs/{utt}.wav", False
    return None, False


def _resolve(list_dir: Path, ref: str) -> Path:
    return Path(ref) if os.path.isabs(ref) else list_dir / ref


def check_list(root: Path, rel: str) -> dict:
    list_path = root / rel
    raw_lines = list_path.read_text(encoding="utf-8").splitlines()
    rows = [(number, line.strip().split("|")) for number, line in enumerate(raw_lines, start=1) if line.strip()]
    fields_seen: Counter = Counter()
    prompt_missing: list[dict] = []
    gt_missing_explicit: list[dict] = []
    gt_present = gt_absent = gt_not_referenced = 0
    inferred = rel != HARDCASE
    for number, fields in rows:
        fields_seen[len(fields)] += 1
        utt = fields[0]
        prompt = prompt_wav_ref(fields)
        if prompt is None:
            prompt_missing.append({"line": number, "utt": utt, "reason": "no prompt field"})
        elif not _resolve(list_path.parent, prompt).is_file():
            prompt_missing.append({"line": number, "utt": utt, "path": prompt})
        gt, explicit = gt_wav_ref(utt, fields, inferred)
        if gt is None:
            gt_not_referenced += 1
        elif _resolve(list_path.parent, gt).is_file():
            gt_present += 1
        else:
            gt_absent += 1
            if explicit:
                gt_missing_explicit.append({"line": number, "utt": utt, "path": gt})
    return {
        "file": str(list_path),
        "lines": len(rows),
        "field_counts": {str(k): v for k, v in sorted(fields_seen.items())},
        "prompt_wavs_missing": len(prompt_missing),
        "prompt_missing_first": prompt_missing[:20],
        "gt_wavs_present": gt_present,
        "gt_wavs_absent": gt_absent,
        "gt_not_referenced": gt_not_referenced,
        "gt_explicit_missing": len(gt_missing_explicit),
        "gt_explicit_missing_first": gt_missing_explicit[:20],
        "sha256": hashlib.sha256(list_path.read_bytes()).hexdigest(),
    }


def check_tree(root: Path, tree_path: Path, prefix: str = "zh/") -> dict:
    """Verify every downloaded file under prefix against the saved tree listing (en/ is out of scope)."""
    entries = json.loads(tree_path.read_text(encoding="utf-8"))
    files = [e for e in entries if e["type"] == "file" and e["path"].startswith(prefix)]
    bad = [e["path"] for e in files if not verify_entry(root / e["path"], e)]
    return {"tree_file": str(tree_path), "prefix": prefix, "files": len(files),
            "failed_count": len(bad), "failed_first": bad[:20]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=layout().testset_dir)
    parser.add_argument("--tree", type=Path, default=None,
                        help="tree listing JSON (default: downloads/testset-tree.json under the eval root, if present)")
    args = parser.parse_args(argv)

    root: Path = args.root
    if not (root / LISTS[0]).is_file():
        print(json.dumps({"error": f"{root / LISTS[0]} not found",
                          "top_level": sorted(p.name for p in root.iterdir()) if root.exists() else None},
                         ensure_ascii=False, indent=2))
        return 2

    report: dict = {"root": str(root), "lists": {}}
    for rel in LISTS:
        if (root / rel).is_file():
            report["lists"][rel] = check_list(root, rel)
        else:
            report["lists"][rel] = {"file": str(root / rel), "missing": True}
    tree = args.tree or (layout().root / "downloads" / "testset-tree.json")
    if tree.is_file():
        report["tree"] = check_tree(root, tree)
    report["pin_problems"] = testset_problems(report["lists"], report.get("tree", {}).get("files"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = any(entry.get("missing") and rel in REQUIRED_LISTS for rel, entry in report["lists"].items())
    failed = failed or any(entry.get("prompt_wavs_missing") or entry.get("gt_explicit_missing")
                           for entry in report["lists"].values())
    failed = failed or bool(report.get("tree", {}).get("failed_count"))
    failed = failed or bool(report["pin_problems"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

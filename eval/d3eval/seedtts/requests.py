"""Request builder: a Seed-TTS-eval zh set -> requests.jsonl in the run-dir format.

The rows come from d3eval.datasets.load_dataset and d3eval.runfiles.request_row, the same code generate.py
uses, so they have the shape of the teacher's existing requests.jsonl (checked against test-zh-100 in
eval/tests/test_seedtts_requests.py). The output feeds batch_generate.py --requests.

  python -m d3eval.seedtts requests --dataset test-zh            # -> D:/drama3_data/eval/sets/seedtts-zh-full/test-zh/requests.jsonl
  python -m d3eval.seedtts requests --dataset test-hard
"""

from __future__ import annotations

import json
from pathlib import Path

from d3eval.datasets import DATASET_META, load_dataset
from d3eval.runfiles import request_row, write_bytes_atomic
from d3eval.tts import SAMPLING_PRESETS

DEFAULT_OUT_ROOT = Path("D:/drama3_data/eval/sets/seedtts-zh-full")
ZH_SETS = tuple(DATASET_META)  # ("test-zh", "test-hard")


def default_out(name: str) -> Path:
    return DEFAULT_OUT_ROOT / name / "requests.jsonl"


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Whole-file write, atomically (write_bytes_atomic): UTF-8, one JSON object per line, Chinese unescaped."""
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    write_bytes_atomic(path, data)


def build_requests(name: str, out: str | Path | None = None, data_root: str | Path | None = None) -> int:
    """Write the requests of one zh set (sampling = the report preset). Returns the number of rows."""
    items = load_dataset(name, root=data_root, sampling=SAMPLING_PRESETS["report"])
    rows = [request_row(item) for item in items]
    write_jsonl(out or default_out(name), rows)
    return len(rows)

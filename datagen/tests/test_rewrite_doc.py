"""The examples in datagen/REWRITE_INSTRUCTIONS.md are checked against the validators they describe:
every 'accept' example is accepted, every 'reject' example is rejected, and each type has at least
three accepted examples."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_fixtures import *  # noqa: E402,F401  (puts datagen/ and eval/ on sys.path)

import rewrite as rw  # noqa: E402
from plan import BUCKET_BOUNDS, EDIT_MAX_CHARS, POINT_TAGS  # noqa: E402

DOC = HERE.parent / "REWRITE_INSTRUCTIONS.md"
BLOCK = re.compile(r"```jsonl\n(.*?)```", re.DOTALL)


def examples():
    rows = []
    for block in BLOCK.findall(DOC.read_text(encoding="utf-8")):
        for line in block.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def task_for(row):
    kind = row["type"]
    if kind == "point_tag":
        constraints = {"tags_min": 1, "tags_max": 3, "allowed_tags": [f"[{t}]" for t in POINT_TAGS]}
    elif kind == "multi_speaker":
        lo, hi = BUCKET_BOUNDS[row["length_bucket"]]
        k = row["speakers"]
        constraints = {"speakers": k, "speaker_ids": list(range(k)), "min_chars": lo, "max_chars": hi}
    else:
        constraints = {"edits": 1, "max_edit_chars": EDIT_MAX_CHARS, "ops": ["replace", "insert", "delete"]}
    return {"task_id": "doc", "type": kind, "source_text": row["source_text"],
            "length_bucket": row["length_bucket"], "constraints": constraints}


def test_the_document_has_three_accepted_examples_per_type():
    counts = Counter(r["type"] for r in examples() if r["expect"] == "accept")
    assert counts == {"point_tag": 3, "multi_speaker": 3, "continuation_edit": 3}


@pytest.mark.parametrize("row", examples(), ids=lambda r: f"{r['type']}:{r['expect']}:{r['text'][:12]}")
def test_each_example_behaves_as_the_document_says(row):
    outcome = rw.validate(task_for(row), row["text"])
    if row["expect"] == "accept":
        assert outcome.accepted, outcome.reason
    else:
        assert not outcome.accepted


def test_the_document_states_the_rules_the_validators_enforce():
    text = DOC.read_text(encoding="utf-8")
    for phrase in ("标点原样照抄", "改动要读得出来", "constraints.speakers", "句末标点", "新增", "换行",
                   "角色名", "舞台说明", "Markdown", "一半", "繁简"):
        assert phrase in text, phrase

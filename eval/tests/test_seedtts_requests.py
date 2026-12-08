"""Request builder (d3eval/seedtts/requests.py): row shape, GT lookup, and agreement with the teacher's existing file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval.seedtts.requests import build_requests
from tests.seedtts_support import speech_like, write_wav

EXISTING = Path("D:/drama3_data/eval/sets/test-zh-100/teacher/requests.jsonl")
FULL_ZH = Path("D:/drama3_data/eval/sets/seedtts-zh-full/test-zh/requests.jsonl")


def _fake_seedtts(root: Path) -> Path:
    (root / "zh" / "prompt-wavs").mkdir(parents=True)
    (root / "zh" / "wavs").mkdir(parents=True)
    write_wav(root / "zh" / "prompt-wavs" / "p1.wav", speech_like(2.0))
    write_wav(root / "zh" / "prompt-wavs" / "p2.wav", speech_like(2.0))
    write_wav(root / "zh" / "wavs" / "u1.wav", speech_like(2.0))  # GT exists for u1 only
    (root / "zh" / "meta.lst").write_text(
        "u1|参考一句话|prompt-wavs/p1.wav|要合成的第一句。\n"
        "u2|参考二句话|prompt-wavs/p2.wav|要合成的第二句。\n",
        encoding="utf-8",
    )
    (root / "zh" / "hardcase.lst").write_text("u1|参考一句话|prompt-wavs/p1.wav|困难的句子。\n", encoding="utf-8")
    return root


def test_rows_have_the_run_dir_shape_and_gt_only_where_a_recording_exists(tmp_path):
    root = _fake_seedtts(tmp_path / "seed")
    out = tmp_path / "out" / "requests.jsonl"
    assert build_requests("test-zh", out, data_root=root) == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert set(rows[0]) == {"id", "text", "references", "previous_takes", "sampling", "meta"}
    assert rows[0]["sampling"] == {"temperature": 0.7, "top_p": 0.7, "top_k": 30,
                                   "max_new_tokens": None, "epsilon_cutoff": None}
    assert rows[0]["meta"]["dataset"] == "test-zh" and rows[0]["meta"]["ability"] == "voice_cloning"
    assert rows[0]["meta"]["gt_wav"].endswith("u1.wav") and rows[1]["meta"]["gt_wav"] is None
    assert rows[1]["meta"]["cer_text"] == rows[1]["text"] == "要合成的第二句。"


def test_hardcase_set_uses_its_own_file(tmp_path):
    root = _fake_seedtts(tmp_path / "seed")
    out = tmp_path / "hard.jsonl"
    assert build_requests("test-hard", out, data_root=root) == 1
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["text"] == "困难的句子。" and row["meta"]["dataset"] == "test-hard"


@pytest.mark.skipif(not (EXISTING.is_file() and FULL_ZH.is_file()), reason="needs the teacher's test-zh-100 requests")
def test_rows_match_the_teachers_test_zh_100_exactly(tmp_path):
    """The builder's rows for the 100 ids the teacher already ran are identical to that file."""
    built = {json.loads(line)["id"]: json.loads(line) for line in FULL_ZH.read_text(encoding="utf-8").splitlines()}
    existing = [json.loads(line) for line in EXISTING.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(existing) == 100
    differing = [row["id"] for row in existing if built.get(row["id"]) != row]
    assert differing == []

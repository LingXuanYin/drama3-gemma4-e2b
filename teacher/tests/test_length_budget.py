"""max_new_tokens per request from the length of the text to be read."""

from __future__ import annotations

import json

import pytest

from teacher.length_budget import main, max_new_tokens


def test_the_budget_is_15_frames_per_spoken_character_between_200_and_2048():
    assert max_new_tokens("今天天气很好。") == 200  # 6 characters: 90, raised to the floor
    assert max_new_tokens("字" * 40) == 600
    assert max_new_tokens("字" * 160) == 2048


def test_punctuation_spaces_and_speaker_tags_are_not_read():
    plain = "字" * 40
    marked = "<|speaker:0|> " + "字" * 20 + "，“……！ <|speaker:1|> " + "字" * 20 + "？"
    assert max_new_tokens(marked) == max_new_tokens(plain) == 600


def test_each_point_tag_adds_50_frames_and_its_words_are_not_counted():
    assert max_new_tokens("[clears throat]" + "字" * 40 + "[laughs]") == 700


def test_the_command_writes_the_budget_into_each_request_and_keeps_an_explicit_one(tmp_path, capsys):
    source = tmp_path / "requests.jsonl"
    rows = [
        {"id": "a", "text": "字" * 40, "sampling": {"temperature": 0.7, "max_new_tokens": None}},
        {"id": "b", "text": "字" * 40, "sampling": {"temperature": 0.7, "max_new_tokens": 123}},
        {"id": "c", "text": "字 " * 40},
    ]
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "budgeted.jsonl"
    assert main(["--requests", str(source), "--out", str(out)]) == 0
    got = [json.loads(line) for line in out.read_text(encoding="utf-8").split("\n") if line]
    assert [r["sampling"]["max_new_tokens"] for r in got] == [600, 123, 600]
    assert got[0]["sampling"]["temperature"] == 0.7
    assert [r["text"] for r in got] == [r["text"] for r in rows]


def test_the_input_file_is_never_overwritten(tmp_path):
    source = tmp_path / "requests.jsonl"
    source.write_text(json.dumps({"id": "a", "text": "字"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--requests", str(source), "--out", str(source)])
    assert "max_new_tokens" not in source.read_text(encoding="utf-8")

"""d3eval.minimax_requests：MiniMax 中文集 -> requests.jsonl。用一个小的假数据集目录，不碰 数据盘上的真数据（真数据那条有就测，没有就跳过）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from d3eval import minimax_requests as mr
from d3eval.runfiles import read_jsonl

FEMALE_CLIP = "common_voice_zh-CN_1001.mp3"
MALE_CLIP = "common_voice_zh-CN_2002.mp3"
REAL_BENCH = Path("D:/drama3_data/eval/benchmarks/minimax")
REAL_SET = Path("D:/drama3_data/eval/sets/minimax-zh/requests.jsonl")
ROW_KEYS = {"id", "text", "references", "previous_takes", "sampling", "meta"}


def make_dataset(
    root: Path,
    lines: tuple[str, ...] = (
        "chinese_female|我只想和你一起，看遍这世界的美好。",
        "chinese_male|你好，世界",
        "chinese_female|第三句 | 句子里有竖线",
    ),
    prompt: tuple[str, ...] = (
        f"{FEMALE_CLIP}|女声参考文字稿",
        f"{MALE_CLIP}|男声参考文字稿",
    ),
) -> Path:
    (root / "text").mkdir(parents=True)
    (root / "text" / "chinese.txt").write_text("\n".join(lines), encoding="utf-8")
    for speaker, name in (("chinese_female", FEMALE_CLIP), ("chinese_male", MALE_CLIP)):
        folder = root / "speaker" / "chinese" / speaker
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"ID3 fake mp3, the builder only checks that it exists")
    (root / "speaker").mkdir(exist_ok=True)
    (root / "speaker" / "prompt_text.zh.txt").write_text("\n".join(prompt) + "\n", encoding="utf-8")
    return root


def test_rows_have_the_batch_generator_shape(tmp_path):
    root = make_dataset(tmp_path / "bench")
    out = tmp_path / "set" / "requests.jsonl"
    rows = mr.write_requests(mr.build_items(root, expected=3), out)

    first = rows[0]
    assert set(first) == ROW_KEYS
    assert first["id"] == "minimax-zh-001"
    assert first["text"] == "我只想和你一起，看遍这世界的美好。"
    assert first["previous_takes"] == []
    assert first["sampling"] == {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}
    assert first["references"] == [
        {
            "audio_path": (root / "speaker" / "chinese" / "chinese_female" / FEMALE_CLIP).resolve().as_posix(),
            "text": "女声参考文字稿",
        }
    ]
    assert first["meta"] == {
        "dataset": "minimax-zh",
        "ability": "voice_cloning",
        "cer_text": "我只想和你一起，看遍这世界的美好。",
        "ref_source": "minimax",
        "speaker": "chinese_female",
        "ref_clip": FEMALE_CLIP,
        "line": 1,
    }


def test_the_file_reads_back_as_written_and_keeps_chinese_unescaped(tmp_path):
    root = make_dataset(tmp_path / "bench")
    out = tmp_path / "requests.jsonl"
    rows = mr.write_requests(mr.build_items(root, expected=3), out)
    assert read_jsonl(out) == rows
    raw = out.read_text(encoding="utf-8")
    assert "我只想和你一起" in raw and "\\u" not in raw


def test_each_line_gets_the_reference_of_its_speaker(tmp_path):
    root = make_dataset(tmp_path / "bench")
    items = mr.build_items(root, expected=3)
    second = items[1].request
    assert second.text == "你好，世界"
    assert second.references[0].audio_path.name == MALE_CLIP
    assert second.references[0].text == "男声参考文字稿"
    assert items[1].meta["speaker"] == "chinese_male"


def test_a_sentence_may_contain_the_separator_and_only_the_first_bar_splits(tmp_path):
    root = make_dataset(tmp_path / "bench")
    items = mr.build_items(root, expected=3)
    assert items[2].request.text == "第三句 | 句子里有竖线"
    assert items[2].meta["cer_text"] == "第三句 | 句子里有竖线"


def test_dataset_is_one_value_and_ids_are_unique(tmp_path):
    rows = mr.write_requests(mr.build_items(make_dataset(tmp_path / "bench"), expected=3), tmp_path / "r.jsonl")
    assert {row["meta"]["dataset"] for row in rows} == {"minimax-zh"}
    assert len({row["id"] for row in rows}) == len(rows)


def test_missing_reference_transcript_is_an_error(tmp_path):
    root = make_dataset(tmp_path / "bench", prompt=(f"{MALE_CLIP}|男声参考文字稿",))
    with pytest.raises(ValueError, match=f"no reference transcript for {FEMALE_CLIP}"):
        mr.build_items(root, expected=3)


def test_duplicate_transcript_name_is_an_error(tmp_path):
    root = make_dataset(tmp_path / "bench", prompt=(f"{FEMALE_CLIP}|a", f"{FEMALE_CLIP}|b", f"{MALE_CLIP}|c"))
    with pytest.raises(ValueError, match="appears twice"):
        mr.build_items(root, expected=3)


def test_two_reference_clips_in_one_speaker_dir_is_an_error(tmp_path):
    root = make_dataset(tmp_path / "bench")
    (root / "speaker" / "chinese" / "chinese_female" / "common_voice_zh-CN_9999.mp3").write_bytes(b"x")
    with pytest.raises(ValueError, match="expected one mp3 reference, found 2"):
        mr.build_items(root, expected=3)


def test_wrong_sentence_count_is_an_error_by_default(tmp_path):
    root = make_dataset(tmp_path / "bench")
    with pytest.raises(ValueError, match="3 sentences, expected 100"):
        mr.build_items(root)


@pytest.mark.parametrize(
    "text, match",
    [
        ("bogus|句子", "expected '<speaker>\\|<sentence>'"),
        ("chinese_female 没有竖线", "expected '<speaker>\\|<sentence>'"),
        ("chinese_female|", "expected '<speaker>\\|<sentence>'"),
        ("chinese_female|句子\n\n chinese_male|句子", "line 2 is blank"),
    ],
)
def test_bad_sentence_lines_are_refused_with_the_line_number(text, match):
    with pytest.raises(ValueError, match=match):
        mr.parse_sentence_lines(text)


def test_real_dataset_gives_the_hundred_chinese_requests_on_disk():
    if not (REAL_BENCH / "text" / "chinese.txt").is_file():
        pytest.skip("MiniMax zh benchmark is not on this machine")
    items = mr.build_items(REAL_BENCH)
    assert len(items) == 100
    assert {item.meta["speaker"] for item in items} == {"chinese_female", "chinese_male"}
    assert all(item.request.references[0].text for item in items)
    if REAL_SET.is_file():
        on_disk = read_jsonl(REAL_SET)
        assert [row["id"] for row in on_disk] == [item.request.id for item in items]
        assert [row["text"] for row in on_disk] == [item.request.text for item in items]
        assert all(set(row) == ROW_KEYS for row in on_disk)

"""Tests for datagen/refs.py: which Genshin clips are usable and why the rest are not, and the zh prompts.

Fixtures are small files written under tmp_path; nothing here reads the D: drive.
"""

import io
import json
import sys
import wave
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "eval"))

from refs import load_genshin_refs, load_zh_refs  # noqa: E402


def wav(seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x01\x00" * int(seconds * sample_rate))
    return buf.getvalue()


# (file, character, transcript, seconds as the pool records them)
CLIPS = [
    ("Alice_0001.wav", "Alice", "你好，旅行者。", 3.0),
    ("Alice_0002.wav", "Alice", "今天的风很舒服。", 4.0),
    ("Bob_0001.wav", "Bob", "我们走吧。", 2.0),
    ("Carol_0001.wav", "Carol", "欢迎回来，{NICKNAME}。", 7.0),  # template slot
    ("Carol_0002.wav", "Carol", "这是<color>的话。", 5.5),  # markup
    ("Dan_0001.wav", "Dan", "甲说话\\乙说话。", 6.0),  # two characters' lines in one clip
    ("Dan_0002.wav", "Dan", "#标签的台词。", 6.0),  # hash
    ("Eve_0001.wav", "Eve", "超过一分钟的录音。", 61.0),  # longer than 60 s
]


def make_pool(root: Path, clips=CLIPS) -> Path:
    pool_dir = root / "genshin" / "pool-v1"
    (pool_dir / "audio").mkdir(parents=True)
    lines = []
    for file, speaker, text, seconds in clips:
        (pool_dir / "audio" / file).write_bytes(wav(1.0))
        lines.append(json.dumps({"file": file, "speaker": speaker, "text": text, "dur": seconds},
                                ensure_ascii=False))
    pool = pool_dir / "pool.jsonl"
    pool.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pool


def excluded_by_id(report):
    return {row["id"]: row for row in report["excluded"]}


def test_only_clips_passing_every_rule_are_usable(tmp_path):
    refs, report = load_genshin_refs(make_pool(tmp_path))
    assert [r.ref_id for r in refs] == ["genshin-Alice_0001", "genshin-Alice_0002", "genshin-Bob_0001"]
    assert set(excluded_by_id(report)) == {
        "genshin-Carol_0001", "genshin-Carol_0002", "genshin-Dan_0001", "genshin-Dan_0002", "genshin-Eve_0001",
    }
    assert report["usable"] == 3 and report["speakers"] == 2 and report["pool_lines"] == len(CLIPS)


def test_each_exclusion_says_which_rule_it_broke(tmp_path):
    _, report = load_genshin_refs(make_pool(tmp_path))
    rows = excluded_by_id(report)
    assert rows["genshin-Carol_0001"]["speaker"] == "Carol" and "{" in rows["genshin-Carol_0001"]["reason"]
    assert "<" in rows["genshin-Carol_0002"]["reason"]
    assert "\\" in rows["genshin-Dan_0001"]["reason"]
    assert "#" in rows["genshin-Dan_0002"]["reason"]
    assert rows["genshin-Eve_0001"]["speaker"] == "Eve" and "60" in rows["genshin-Eve_0001"]["reason"]


@pytest.mark.parametrize("ch", ["{", "}", "<", ">", "#", "\\"])
def test_each_template_character_drops_the_clip(tmp_path, ch):
    clips = [("Alice_0001.wav", "Alice", "你好" + ch + "世界。", 2.0), ("Bob_0001.wav", "Bob", "我们走吧。", 2.0)]
    refs, report = load_genshin_refs(make_pool(tmp_path, clips))
    assert [r.ref_id for r in refs] == ["genshin-Bob_0001"]
    assert "genshin-Alice_0001" in excluded_by_id(report)


def test_a_clip_with_hardly_any_speech_is_dropped(tmp_path):
    clips = [("Alice_0001.wav", "Alice", "呼…呼…", 6.0), ("Bob_0001.wav", "Bob", "我们走吧。", 2.0)]
    refs, report = load_genshin_refs(make_pool(tmp_path, clips))
    assert [r.ref_id for r in refs] == ["genshin-Bob_0001"]
    assert "speech" in excluded_by_id(report)["genshin-Alice_0001"]["reason"]


def test_two_pool_names_for_one_character_count_as_one(tmp_path):
    clips = [("A_0001.wav", "The Knave", "我们走吧。", 2.0), ("B_0001.wav", "Arlecchino", "欢迎回来。", 2.0)]
    refs, report = load_genshin_refs(make_pool(tmp_path, clips))
    assert {r.speaker for r in refs} == {"Arlecchino"} and report["speakers"] == 1


def test_refs_carry_the_pool_text_the_character_and_a_genshin_source(tmp_path):
    refs, _ = load_genshin_refs(make_pool(tmp_path))
    alice = refs[0]
    assert alice.source == "genshin" and alice.speaker == "Alice"
    assert alice.text == "你好，旅行者。" and alice.duration_s == 3.0
    assert Path(alice.audio_path).is_absolute() and "\\" not in alice.audio_path
    assert alice.audio_path.endswith("/genshin/pool-v1/audio/Alice_0001.wav")


def test_order_is_by_character_then_file_whatever_the_pool_order(tmp_path):
    refs, _ = load_genshin_refs(make_pool(tmp_path, list(reversed(CLIPS))))
    assert [r.ref_id for r in refs] == ["genshin-Alice_0001", "genshin-Alice_0002", "genshin-Bob_0001"]


def test_a_usable_clip_without_its_audio_file_is_an_error(tmp_path):
    pool = make_pool(tmp_path)
    (pool.parent / "audio" / "Bob_0001.wav").unlink()
    with pytest.raises(FileNotFoundError, match="Bob_0001"):
        load_genshin_refs(pool)


def test_a_missing_pool_file_is_an_error(tmp_path):
    with pytest.raises(OSError):
        load_genshin_refs(tmp_path / "nowhere" / "pool.jsonl")


def test_report_round_trips_through_json(tmp_path):
    _, report = load_genshin_refs(make_pool(tmp_path))
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report


def _seed_root(tmp_path, rows):
    zh = tmp_path / "seed" / "zh"
    (zh / "prompt-wavs").mkdir(parents=True)
    for prompt in {r[2] for r in rows}:
        (zh / prompt).write_bytes(wav(2.0))
    (zh / "meta.lst").write_text("\n".join("|".join(r) for r in rows) + "\n", encoding="utf-8")
    return tmp_path / "seed"


def test_zh_refs_are_one_per_distinct_prompt(tmp_path):
    root = _seed_root(tmp_path, [
        ("10002287-00000095", "在此奉劝大家。", "prompt-wavs/10002287-00000094.wav", "要合成一。"),
        ("10002287-00000099", "在此奉劝大家。", "prompt-wavs/10002287-00000094.wav", "要合成二。"),
        ("10002290-00000102", "对此乔宝云认为。", "prompt-wavs/10002290-00000094.wav", "要合成三。"),
    ])
    zh = load_zh_refs(root)
    assert [r.ref_id for r in zh] == ["zh-10002287-00000094", "zh-10002290-00000094"]
    assert zh[0].text == "在此奉劝大家。"
    assert all(r.source == "zh" for r in zh)
    assert all(r.speaker is None for r in zh)
    assert all(Path(r.audio_path).is_absolute() for r in zh)


def test_zh_loader_stops_on_a_missing_prompt_wav(tmp_path):
    root = _seed_root(tmp_path, [
        ("u1", "提示。", "prompt-wavs/p1.wav", "要合成。"),
    ])
    (root / "zh" / "prompt-wavs" / "p1.wav").unlink()
    with pytest.raises(FileNotFoundError, match="p1.wav"):
        load_zh_refs(root)


def test_zh_loader_refuses_a_prompt_with_two_transcripts(tmp_path):
    root = _seed_root(tmp_path, [
        ("u1", "提示一。", "prompt-wavs/p1.wav", "要合成。"),
        ("u2", "提示二。", "prompt-wavs/p1.wav", "要合成。"),
    ])
    with pytest.raises(ValueError, match="two transcripts"):
        load_zh_refs(root)


def test_clips_measured_as_noisy_are_left_out_by_file_name(tmp_path):
    # 教师会把参考音的噪声带进生成结果：声学扫描里到了剔除线的参考按文件名列出，读取端不用
    clips = [("Alice_0001.wav", "Alice", "你好，旅行者。", 3.0),
             ("Qiqi_1f814e2195868aca.wav", "Qiqi", "拉手拉手，要被吹跑了。", 3.0)]
    refs, report = load_genshin_refs(make_pool(tmp_path, clips))
    assert [r.ref_id for r in refs] == ["genshin-Alice_0001"]
    row = excluded_by_id(report)["genshin-Qiqi_1f814e2195868aca"]
    assert row["speaker"] == "Qiqi" and "acoustic scan" in row["reason"] and "SNR 6.5" in row["reason"]

"""Shared fixtures for the request-builder tests: a synthetic sentence pool made by corpus.build_pool,
and small reference pools. Nothing here reads the D: drive.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "eval"))

import corpus  # noqa: E402
from refs import Ref  # noqa: E402


_CN_DIGITS = "零一二三四五六七八九"


def _cn(i: int) -> str:
    """Chinese-only numbering: digits as characters, so the CJK-ratio rule keeps the sentence."""
    return "".join(_CN_DIGITS[int(d)] for d in str(i))


def synthetic_pool(n_short: int = 800, n_mid: int = 400, n_paragraphs: int = 300,
                   n_long_short: int = 400) -> list[dict]:
    """Records in the shape corpus.build_pool writes: short and medium CV lines, Wikipedia paragraphs.

    The short-bucket lines of exactly 18 characters (one comma) are the supply for multi-speaker and
    edit sources: two speakers keep them whole, three need a two-character reply to fit the bucket."""
    cv = [f"第{_cn(i)}句很短。" for i in range(n_short)]
    cv += [f"第{chr(0x4e00 + i)}句稍微长一点的短句子呢，编号{chr(0x4e00 + i)}。" for i in range(n_long_short)]
    cv += [f"第{_cn(i)}句中等长度的测试句子，编号为{_cn(i)}，用于构造请求样例。" for i in range(n_mid)]
    wiki = [
        f"这是第{_cn(i)}段维基百科风格的段落，内容编号{_cn(i)}。中国是东亚的一个国家，拥有悠久的历史和灿烂的文化。"
        "中国是东亚的一个国家，拥有悠久的历史和灿烂的文化。"
        for i in range(n_paragraphs)
    ]
    return corpus.build_pool(
        cv_lines=cv, wiki_paragraphs=wiki, excluded=set(), shares=corpus.DEFAULT_SHARES
    ).records


def synthetic_refs(n_speakers: int = 6, clips_per_speaker: int = 2, n_zh: int = 6) -> dict[str, list[Ref]]:
    genshin = [
        Ref(
            ref_id=f"genshin-spk{s}_{k}",
            source="genshin",
            audio_path=f"/fake/genshin/audio/spk{s}_{k}.wav",
            text=f"角色{s}的台词{k}。",
            duration_s=6.0,
            speaker=f"角色{s}",
        )
        for s in range(n_speakers)
        for k in range(clips_per_speaker)
    ]
    zh = [
        Ref(
            ref_id=f"zh-1000{i:04d}-0000{i:02d}",
            source="zh",
            audio_path=f"/fake/seed/zh/prompt-wavs/1000{i:04d}-0000{i:02d}.wav",
            text=f"中文参考转写{i}。",
            duration_s=3.0,
        )
        for i in range(n_zh)
    ]
    return {"genshin": genshin, "zh": zh, "none": []}


def wav(seconds: float = 2.0, sample_rate: int = 16000) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x01\x00" * int(seconds * sample_rate))
    return buf.getvalue()


GENSHIN_CLIPS = [  # file, character, transcript, seconds as the pool records them
    ("Alice_0001.wav", "Alice", "你好，旅行者。", 3.0),
    ("Alice_0002.wav", "Alice", "今天的风很舒服。", 3.5),
    ("Alice_0003.wav", "Alice", "我们去看看那片海吧。", 4.0),
    ("Bob_0001.wav", "Bob", "这里真安静。", 2.5),
    ("Bob_0002.wav", "Bob", "谢谢你的帮忙。", 3.0),
    ("Bob_0003.wav", "Bob", "明天再来吧。", 2.5),
    ("Carol_0001.wav", "Carol", "欢迎回来，{NICKNAME}。", 6.0),  # template slot: dropped
    ("Carol_0002.wav", "Carol", "一起出发吧。", 2.5),
    ("Carol_0003.wav", "Carol", "小心脚下的石头。", 3.5),
    ("Dan_0001.wav", "Dan", "甲说话\\乙说话。", 8.0),  # two characters in one clip: dropped
    ("Dan_0002.wav", "Dan", "夜色很美。", 2.0),
    ("Dan_0003.wav", "Dan", "我先走一步。", 2.5),
    ("Eve_0001.wav", "Eve", "这段录音太长了。", 61.0),  # longer than 60 s: dropped
]


def make_genshin_pool(root: Path) -> Path:
    """A pool-v1 folder under root (pool.jsonl and audio/) with the GENSHIN_CLIPS. Returns pool.jsonl."""
    import json

    pool_dir = root / "genshin" / "pool-v1"
    (pool_dir / "audio").mkdir(parents=True)
    lines = []
    for file, speaker, text, seconds in GENSHIN_CLIPS:
        (pool_dir / "audio" / file).write_bytes(wav(1.0))
        lines.append(json.dumps({"file": file, "speaker": speaker, "text": text, "dur": seconds},
                                ensure_ascii=False))
    pool = pool_dir / "pool.jsonl"
    pool.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pool


def dialogue_for(src: str, k: int) -> str:
    """A k-speaker rewrite that keeps every character of src: cut at its commas into k lines, each line
    ending with a stop; a short reply fills the lines when the source has too few clauses."""
    import re

    clauses = re.findall(r"[^，]+，?", src)
    if len(clauses) < k:
        lines = clauses + ["好。"] * (k - len(clauses))
    else:
        bounds = [round(i * len(clauses) / k) for i in range(k + 1)]
        lines = ["".join(clauses[bounds[i]:bounds[i + 1]]) for i in range(k)]
    lines = [ln[:-1] + "。" if ln.endswith("，") else ln for ln in lines]
    return " ".join(f"<|speaker:{i}|> {ln}" for i, ln in enumerate(lines))

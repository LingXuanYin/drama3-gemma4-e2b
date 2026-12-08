"""MiniMax Multilingual Testset（中文 100 句）-> requests.jsonl，行形状和 teacher/batch_generate.py 的输入一致。

数据（HF MiniMaxAI/TTS-Multilingual-Test-Set，cc-by-sa-4.0，见 benchmarks/minimax/manifest.json）：
- text/chinese.txt：100 行，每行 '<speaker>|<要合成的句子>'，speaker 是 chinese_female 或 chinese_male。
  句子按第一个 '|' 切开，句子里允许有 '|'。
- speaker/chinese/<speaker>/*.mp3：每人一条参考音频（Common Voice zh-CN）。
- speaker/prompt_text.txt（上游）：每行 '<mp3 文件名>|<文字稿>'，共 24 种语言各 2 条；这里只保留 zh-CN 两行，
  存成 speaker/prompt_text.zh.txt（字节不改写）。参考文字稿只用于生成（克隆提示），打分不用它。
  配对方式：句子的 speaker 前缀 -> speaker/chinese/<speaker>/ 下唯一的 mp3 -> 用 mp3 文件名查文字稿。

行：id = minimax-zh-NNN（句子顺序），text = 句子，references = [{audio_path（绝对路径，正斜杠）, text（参考文字稿）}]，
previous_takes = []，sampling = SamplingParams() 默认值（T 0.7，top_p 0.7，top_k 30，其余 null），
meta = {dataset: minimax-zh, ability: voice_cloning, cer_text: 句子（目标句，OmniVoice 打分用它）, ref_source: minimax,
speaker, ref_clip, line}。整个文件的 dataset 必须唯一（batch_generate 的要求）。

参考 mp3 能不能被 batch_generate 读：它用 soundfile（teacher 环境和 eval 环境的 libsndfile 都是 1.2.2，mp3 可读），
所以直接指向 mp3，不转 wav。

用法：
  python -m d3eval.minimax_requests --benchmark-dir D:/drama3_data/eval/benchmarks/minimax \\
      --out D:/drama3_data/eval/sets/minimax-zh/requests.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from d3eval.runfiles import request_row, write_bytes_atomic
from d3eval.tts import Clip, EvalItem, SamplingParams, TTSRequest

DATASET = "minimax-zh"
ABILITY = "voice_cloning"
LANGUAGE_DIR = "chinese"
SPEAKERS = ("chinese_female", "chinese_male")
EXPECTED_SENTENCES = 100
TEXT_FILE = Path("text") / "chinese.txt"
PROMPT_TEXT_FILE = Path("speaker") / "prompt_text.zh.txt"


def parse_sentence_lines(text: str) -> list[tuple[str, str]]:
    """text/chinese.txt -> [(speaker, 句子)]。空行、缺 '|'、speaker 不认识、句子为空都报错（行号写在消息里）。"""
    rows: list[tuple[str, str]] = []
    for number, raw in enumerate(text.split("\n"), 1):
        line = raw.rstrip("\r")
        if not line.strip():
            raise ValueError(f"{TEXT_FILE} line {number} is blank")
        speaker, sep, sentence = line.partition("|")
        if not sep or speaker not in SPEAKERS or not sentence.strip():
            raise ValueError(f"{TEXT_FILE} line {number}: expected '<speaker>|<sentence>' with speaker in {SPEAKERS}")
        rows.append((speaker, sentence))
    return rows


def parse_prompt_text(text: str) -> dict[str, str]:
    """speaker/prompt_text*.txt -> {mp3 文件名: 文字稿}。同一个文件名出现两次报错。"""
    out: dict[str, str] = {}
    for number, raw in enumerate(text.split("\n"), 1):
        line = raw.rstrip("\r")
        if not line:
            continue
        name, sep, transcript = line.partition("|")
        if not sep or not name:
            raise ValueError(f"{PROMPT_TEXT_FILE} line {number}: expected '<mp3 file name>|<transcript>'")
        if name in out:
            raise ValueError(f"{PROMPT_TEXT_FILE} line {number}: {name} appears twice")
        out[name] = transcript
    return out


def speaker_clip(benchmark_dir: Path, speaker: str) -> Path:
    """speaker/chinese/<speaker>/ 下必须恰好一个 mp3。"""
    folder = benchmark_dir / "speaker" / LANGUAGE_DIR / speaker
    clips = sorted(folder.glob("*.mp3"))
    if len(clips) != 1:
        raise ValueError(f"{folder}: expected one mp3 reference, found {len(clips)}")
    return clips[0]


def build_items(benchmark_dir: str | Path, *, expected: int = EXPECTED_SENTENCES) -> list[EvalItem]:
    """读取数据集目录，返回 EvalItem 列表（句子顺序）。任何配对失败都直接报错，不跳过。"""
    root = Path(benchmark_dir)
    sentences = parse_sentence_lines((root / TEXT_FILE).read_text(encoding="utf-8"))
    if len(sentences) != expected:
        raise ValueError(f"{TEXT_FILE} has {len(sentences)} sentences, expected {expected}")
    transcript_path = root / PROMPT_TEXT_FILE
    transcripts = parse_prompt_text(transcript_path.read_text(encoding="utf-8"))
    references: dict[str, tuple[Path, str]] = {}
    for speaker in SPEAKERS:
        clip = speaker_clip(root, speaker)
        if clip.name not in transcripts:
            raise ValueError(f"no reference transcript for {clip.name} in {transcript_path}")
        references[speaker] = (clip.resolve(), transcripts[clip.name])

    items: list[EvalItem] = []
    for number, (speaker, sentence) in enumerate(sentences, 1):
        clip, ref_text = references[speaker]
        request = TTSRequest(
            id=f"{DATASET}-{number:03d}",
            text=sentence,
            references=(Clip(audio_path=clip, text=ref_text),),
            previous_takes=(),
            sampling=SamplingParams(),
        )
        meta = {
            "dataset": DATASET,
            "ability": ABILITY,
            "cer_text": sentence,
            "ref_source": "minimax",
            "speaker": speaker,
            "ref_clip": clip.name,
            "line": number,
        }
        items.append(EvalItem(request=request, meta=meta))
    return items


def write_requests(items: list[EvalItem], out: str | Path) -> list[dict]:
    """写 requests.jsonl（原子替换，ensure_ascii=False）。返回写入的行。"""
    rows = [request_row(item) for item in items]
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    write_bytes_atomic(out, body)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.minimax_requests", description=__doc__.split("\n")[0])
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    items = build_items(args.benchmark_dir)
    rows = write_requests(items, args.out)
    print(f"wrote {len(rows)} requests to {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

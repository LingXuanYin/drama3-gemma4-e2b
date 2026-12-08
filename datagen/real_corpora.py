"""多语料的统一索引。每个语料的 adapter 把本地目录布局读成 utterance 行，build_index 补上时长，写成 JSONL（一行一条）。

    python -m datagen.real_speech index --corpus aishell3|aishell1|commonvoice|wenetspeech4tts --root ROOT --out INDEX.jsonl [--workers 16]

行：{"utt", "corpus", "license", "speaker", "split", "wav", "text", "duration_s", "accent"}。
utt 和 speaker 带语料代号前缀（a3- / a1- / cv- / ws4-），跨语料唯一。AISHELL-3 的 utt 就是 build-run 现在的 id（a3-<wav 文件名>）。
commonvoice 的行另有 cer_text：text 转成简体（zhconv zh-cn），和 QC 的 paraformer-zh 输出同一套字形。
speaker 为 null 的（WenetSpeech4TTS，没有说话人 id）：build-run 跳过，不用来克隆。
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

LICENSES = {"aishell3": "Apache-2.0", "aishell1": "Apache-2.0", "commonvoice": "CC0-1.0", "wenetspeech4tts": "CC-BY-NC-4.0"}
AISHELL1_TRANSCRIPT = Path("transcript") / "aishell_transcript_v0.8.txt"


def _aishell3(root: Path) -> list[dict]:
    """AISHELL-3 的原布局（real_speech._index / _accents）：ROOT/<split>/content.txt、ROOT/<split>/wav/<spk>/<utt>.wav。"""
    from datagen.real_speech import _accents, _index

    texts = _index(root)
    accents = _accents(root)
    rows = []
    for wav in sorted(root.glob("*/wav/*/*.wav")):
        if not texts.get(wav.stem, (None, ""))[1]:  # 没有汉字文本的行不要（和 --aishell3 的 _utterances 一样）
            continue
        split, text = texts[wav.stem]
        speaker = wav.parent.name
        rows.append({"utt": f"a3-{wav.stem}", "speaker": f"a3-{speaker}", "split": split, "wav": wav, "text": text,
                     "accent": accents.get(speaker)})
    return rows


def _aishell1(root: Path) -> list[dict]:
    """AISHELL-1（OpenSLR 33）：ROOT 可以是 data_aishell 或它的上一级。transcript/aishell_transcript_v0.8.txt 每行
    「BAC009S0002W0122 而 对 楼市 …」（词之间有空格，连起来）；wav/{train,dev,test}/S0002/BAC009S0002W0122.wav。"""
    base = root / "data_aishell" if (root / "data_aishell").is_dir() else root
    texts = {}
    for line in (base / AISHELL1_TRANSCRIPT).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            texts[parts[0]] = "".join(parts[1:])
    rows = []
    for wav in sorted(base.glob("wav/*/*/*.wav")):
        if wav.stem not in texts:
            continue
        rows.append({"utt": f"a1-{wav.stem}", "speaker": f"a1-{wav.parent.name}", "split": wav.parent.parent.name,
                     "wav": wav, "text": texts[wav.stem], "accent": None})
    return rows


def _commonvoice(root: Path) -> list[dict]:
    """Common Voice（每个语种一个目录：ROOT/<locale>/validated.tsv 和 clips/，或 ROOT 本身就是一个语种目录）。
    validated.tsv 是制表符分隔、带表头的；只读 client_id、path、sentence、down_votes、accents（旧版叫 accent），其余列忽略。
    down_votes > 0 的不要。speaker 是 client_id 的 sha256 前 12 位。"""
    from zhconv import convert

    tsvs = [root / "validated.tsv"] if (root / "validated.tsv").is_file() else sorted(root.glob("*/validated.tsv"))
    rows = []
    for tsv in tsvs:
        with tsv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                text = r["sentence"].strip()
                if not text or int(r["down_votes"] or 0) > 0:
                    continue
                stem = Path(r["path"]).stem
                speaker = "cv-" + hashlib.sha256(r["client_id"].encode("utf-8")).hexdigest()[:12]
                rows.append({"utt": f"cv-{stem}", "speaker": speaker, "split": "validated", "wav": tsv.parent / "clips" / r["path"],
                             "text": text, "accent": (r.get("accents") or r.get("accent") or "").strip() or None,
                             "cer_text": convert(text, "zh-cn")})
    return rows


def _wenetspeech4tts(root: Path) -> list[dict]:
    """WenetSpeech4TTS（hf 卡片：Wenetspeech4TTS/WenetSpeech4TTS）：解开后是 <包>/wavs/<id>.wav 和 <包>/txts/<id>.txt，
    包名 WenetSpeech4TTS_<Premium|Standard|Basic|Rest>_<n>。txt 第一行「<Utt_id>\\t<文本>」，第二行是字时间戳（不读）。
    卡片没有说话人 id：speaker 记 null，不编造。"""
    rows = []
    for wav in sorted(root.rglob("*.wav")):
        package = wav.parent.parent
        if wav.parent.name != "wavs" or not (package / "txts" / f"{wav.stem}.txt").is_file():
            continue
        first = (package / "txts" / f"{wav.stem}.txt").read_text(encoding="utf-8").split("\n", 1)[0]
        text = "".join(first.partition("\t")[2].split())
        if not text:
            continue
        match = re.match(r"WenetSpeech4TTS_([A-Za-z]+)_\d+$", package.name)
        rows.append({"utt": f"ws4-{wav.stem}", "speaker": None, "split": match.group(1) if match else package.name,
                     "wav": wav, "text": text, "accent": None})
    return rows


ADAPTERS = {"aishell3": _aishell3, "aishell1": _aishell1, "commonvoice": _commonvoice, "wenetspeech4tts": _wenetspeech4tts}


def build_index(corpus: str, root: Path, workers: int = 16) -> list[dict]:
    """adapter 的行 + 时长（soundfile.info，线程池）。wav 不在磁盘上的行不要（部分解压的情况）。"""
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf

    found = [row for row in ADAPTERS[corpus](root) if row["wav"].is_file()]

    def seconds(row: dict) -> float:
        info = sf.info(str(row["wav"]))
        return round(info.frames / info.samplerate, 3)

    with ThreadPoolExecutor(workers) as pool:
        durations = list(pool.map(seconds, found))
    rows = []
    for row, duration in zip(found, durations):
        out = {"utt": row["utt"], "corpus": corpus, "license": LICENSES[corpus], "speaker": row["speaker"],
               "split": row["split"], "wav": row["wav"].as_posix(), "text": row["text"], "duration_s": duration,
               "accent": row["accent"]}
        if "cer_text" in row:
            out["cer_text"] = row["cer_text"]
        rows.append(out)
    return rows


def read_index(paths) -> list[dict]:
    """一个或多个 INDEX.jsonl 的行，按给的次序连起来。"""
    rows = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_index(rows: list[dict], out) -> None:
    Path(out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

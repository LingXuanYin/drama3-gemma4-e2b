"""真人语料（先是 AISHELL-3）做成 teacher-forced 抽取的输入：一个和 batch_generate 同格式的运行目录。

本机（CPU）：
    python -m datagen.real_speech fetch --index IDX --out ROOT [--per-speaker 40 --refs 5 --seed 0]
    python -m datagen.real_speech index --corpus aishell3|aishell1|commonvoice|wenetspeech4tts --root ROOT --out INDEX.jsonl
    python -m datagen.real_speech dedup (--aishell3 ROOT | --index INDEX.jsonl ...) --testzh-meta META_LST ... [--refs-list FILE] --out EXCLUDE.json [--threshold 0.75]
    python -m datagen.real_speech build-run (--aishell3 ROOT | --index INDEX.jsonl ...) --out RUN_DIR [--exclude EXCLUDE.json] [--per-speaker 40]
    python -m d3eval.score RUN_DIR --metrics cer          （eval 环境，逐条；qc-cer 是它的分批版，二选一）
    python -m datagen.real_speech qc-cer --run RUN_DIR [--device cuda] [--batch 64] [--shard i/N]     （eval 环境，分批转写，写 scores/cer.jsonl）
    python -m datagen.real_speech signal-check --run RUN_DIR [--workers 16]          （CPU，能量法，写 scores/signal.jsonl）
    python -m datagen.real_speech reject --run RUN_DIR [--max-cer 0.05] [--max-errors 1] [--tolerance none|homophone|fuzzy] [--signal]
    python -m datagen.real_speech cer-report --run RUN_DIR [--out REPORT.json]          （按口音、说话人看剔除率，只读）
    python -m datagen.real_speech merge-shards --into RUN_DIR --from RUN_SHARD [--from ...]     （把分片副本的新结果合回）
Colab（GPU）：
    python -m datagen.real_speech encode --run RUN_DIR --checkpoint TEACHER [--shard i/N]
    python -m teacher.extract_targets --run RUN_DIR --out TARGETS --checkpoint TEACHER [--shard i/N]

fetch：IDX 放 content.txt（train/、test/ 各一份）和 spk-info.txt。每个说话人按文本长度挑候选（目标 ≥ 8 字，参考 ≥ 14 字，
中位句长 11 字约 3 s），从 hf-mirror 只下这些 wav，保持 ROOT/<split>/wav/<spk>/<utt>.wav 的布局。

index：把一个语料的本地目录读成统一索引 JSONL（一行一条，见 datagen.real_corpora）。--index 可以给几个索引，
dedup 和 build-run 同时用它们，替代 --aishell3。WenetSpeech4TTS 没有说话人 id，speaker 为 null，build-run 跳过它。

dedup：Seed-TTS test-zh 取自 DiDiSpeech-2，没有说话人 id，按声纹去重。每个说话人最长 5 条的平均 embedding 和参考集里每条
prompt 音频的 embedding 比 cosine（官方 ECAPA-WavLM，d3eval.sim），最高值超过阈值的说话人整个剔掉。参考集 =
--testzh-meta（可重复：Seed-TTS test-zh、test-hard）+ --refs-list（每行一个音频路径，给 MiniMax 中文 prompt 用）。
批量路径（d3eval.speaker.embedder.embed_fixed）：每条统一成 4 s（16 kHz，中心截取或重复补齐），每 64 条一次前向。
0.75 是在完整长度的 embedding 上标定的；这里用的是 4 s 截取，阈值没有重新标定。

build-run：每个说话人至多 per_speaker 条 2–12 s 的目标句，各配同一说话人另一条 3–10 s 的句子做参考（Fig. 7 的单轮克隆）。
写 requests.jsonl、wavs/<id>.wav（原录音）、results.jsonl（ok、eos），还没有 codes。之后用 d3eval.score 打 CER，reject 把
不合格的条目追加一行非 ok 结果（每个 id 取最新一行）。encode 在卡上把剩下的 ok 条目用教师 codec 编码成 codes/<id>.npy（只装 codec，不装 LLM），
并把 run.json 的 checkpoint 写成这次用的教师，extract_targets 据此放行。

build-run --split-no-speaker（默认关）：没有说话人 id 的行（WenetSpeech4TTS）不再被跳过，≥ 8 s 的整句在 30%–70% 之间最安静的点切开：
前半段（写进 refs/<utt>-ref.wav）当参考，后半段（wavs/<utt>-tgt.wav）当目标，两段文本各取自 --align 的强制对齐；没有可用对齐的行跳过并计数。
meta.speaker 记 nospk-<utt>（每条源录音一个伪说话人：两段同声，别的条目不会和它同组），meta.no_speaker_split 记来源和切点。

qc-cer：和 d3eval.score 的 cer 同口径（paraformer-zh、zhconv、归一化、逐条 jiwer），但一批一批转写；结果按文件名对回。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

TARGET_SECONDS = (2.0, 12.0)
REF_SECONDS = (3.0, 10.0)
TARGET_MIN_CHARS = 8
REF_MIN_CHARS = 14
MIRROR = "https://hf-mirror.com/datasets/AISHELL/AISHELL-3/resolve/main"


def _index(root: Path) -> dict[str, tuple[str, str]]:
    """utt -> (split, 汉字文本)。content.txt 每行：「SSB00050001.wav<TAB>广 guang3 州 zhou1 ...」，汉字和拼音交替。"""
    out = {}
    for split in ("train", "test"):
        path = root / split / "content.txt"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            wav, _, rest = line.partition("\t")
            out[Path(wav).stem] = (split, "".join(rest.split()[0::2]))
    return out


def _transcripts(root: Path) -> dict[str, str]:
    return {utt: text for utt, (_, text) in _index(root).items()}


def _utterances(root: Path) -> dict[str, list[tuple[Path, str, float]]]:
    """speaker -> [(wav, 文本, 秒)]，按文件名排序。只列本地已有的 wav。"""
    import soundfile as sf

    texts = _transcripts(root)
    by_speaker: dict[str, list] = {}
    for wav in sorted(root.glob("*/wav/*/*.wav")):
        text = texts.get(wav.stem)
        if not text:
            continue
        info = sf.info(str(wav))
        by_speaker.setdefault(wav.parent.name, []).append((wav, text, info.frames / info.samplerate))
    return by_speaker


def _accents(root: Path) -> dict[str, str]:
    """spk-info.txt：「SSB0005<TAB>A<TAB>female<TAB>north」，取最后一列作口音。"""
    path = root / "spk-info.txt"
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and not line.startswith("#"):
                out[parts[0]] = parts[-1]
    return out


def fetch(args) -> int:
    index_dir, root = Path(args.index), Path(args.out)
    rng = random.Random(args.seed)
    by_speaker: dict[str, list] = {}
    for utt, (split, text) in sorted(_index(index_dir).items()):
        by_speaker.setdefault(utt[:7], []).append((utt, split, text))
    wanted = []
    for speaker, utts in sorted(by_speaker.items()):
        refs = [u for u in utts if len(u[2]) >= REF_MIN_CHARS]
        rng.shuffle(refs)
        refs = refs[: args.refs]
        targets = [u for u in utts if len(u[2]) >= TARGET_MIN_CHARS and u not in refs]
        rng.shuffle(targets)
        wanted += refs + targets[: args.per_speaker + 5]  # a few spare: some fall outside 2-12 s
    for split in ("train", "test"):
        src = index_dir / split / "content.txt"
        if src.is_file():
            (root / split).mkdir(parents=True, exist_ok=True)
            shutil.copy(src, root / split / "content.txt")
    shutil.copy(index_dir / "spk-info.txt", root / "spk-info.txt")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the mirror is reached directly
    def one(item) -> str:
        utt, split, _ = item
        dst = root / split / "wav" / utt[:7] / f"{utt}.wav"
        if dst.is_file():
            return "had"
        dst.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):  # the mirror answers a burst with spurious 404s now and then; the same URL works later
            try:
                with opener.open(f"{MIRROR}/{split}/wav/{utt[:7]}/{utt}.wav", timeout=60) as response:
                    data = response.read()
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2 ** attempt)
        else:
            return "missing"
        tmp = dst.with_suffix(f".part{threading.get_ident()}")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        return "done"

    # each file waits about 3 s on the mirror's redirect to the CDN, so the waits overlap
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    counts = Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for k, status in enumerate(pool.map(one, wanted), 1):
            counts[status] += 1
            if k % 500 == 0:
                print(f"{k}/{len(wanted)} {dict(counts)}", flush=True)
    done, missing = counts["done"], counts["missing"]
    print(f"{len(wanted)} wavs wanted from {len(by_speaker)} speakers, {done} downloaded now, {missing} missing on the mirror -> {root}")
    return 0


def _speakers(args) -> dict[str, list[dict]]:
    """--index（可多个）或 --aishell3 ROOT：speaker -> 条目 {utt, corpus, wav, text, seconds, accent, cer_text}。
    speaker 为 null 的（没有说话人 id）不进。--aishell3 的 utt 是 a3-<文件名>，和索引里的一样。"""
    if args.index:
        from datagen.real_corpora import read_index

        out: dict[str, list[dict]] = {}
        for row in read_index(args.index):
            if row["speaker"] is None:
                continue
            out.setdefault(row["speaker"], []).append({
                "utt": row["utt"], "corpus": row["corpus"], "wav": Path(row["wav"]), "text": row["text"],
                "seconds": row["duration_s"], "accent": row["accent"], "cer_text": row.get("cer_text", row["text"]),
            })
        return out
    root = Path(args.aishell3)
    accents = _accents(root)
    return {
        speaker: [{"utt": f"a3-{wav.stem}", "corpus": "aishell3", "wav": wav, "text": text, "seconds": seconds,
                   "accent": accents.get(speaker), "cer_text": text} for wav, text, seconds in utts]
        for speaker, utts in _utterances(root).items()
    }


def _prompt_paths(args) -> list[Path]:
    """参考集的音频路径（去重、排序）：--testzh-meta 的第三列（相对 meta 所在目录），以及 --refs-list 每行一个。"""
    paths = []
    for name in args.testzh_meta or []:
        meta = Path(name)
        for line in meta.read_text(encoding="utf-8").splitlines():
            parts = line.split("|")
            if len(parts) >= 3:
                paths.append(meta.parent / parts[2])
    if args.refs_list:
        paths += [Path(line.strip()) for line in Path(args.refs_list).read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(set(paths))


def _load16k(path) -> np.ndarray:
    """音频 -> 16 kHz 单声道 float32（读盘和重采样在线程里做）。"""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        import torch
        from torchaudio.functional import resample

        x = resample(torch.from_numpy(x), sr, 16000).numpy()
    return x


def dedup(args) -> int:
    """批量嵌入（d3eval.speaker.embedder.embed_fixed）：prompt 和每个说话人最长 5 条都统一成 4 s，每 --batch 条一次前向。
    注意：0.75 的阈值是按完整长度的 embedding 标定的，这里是 4 s 截取，阈值未重新标定（见 embedder.embed_fixed）。"""
    from d3eval.speaker.embedder import embed_fixed, open_embedder

    sim = open_embedder(device=args.device)  # cuda: picks the card (D3_GPU_LOCAL=0: the rented one) and puts the model on it
    if getattr(sim, "fingerprint", "") == "unavailable":
        raise SystemExit(f"speaker model unavailable: {sim.reason}")
    prompts = _prompt_paths(args)
    if not prompts:
        raise SystemExit("no reference prompts: give --testzh-meta and/or --refs-list")
    speakers = _speakers(args)
    order = sorted(speakers)
    longest = {s: sorted(speakers[s], key=lambda u: -u["seconds"])[:5] for s in order}
    clips = prompts + [u["wav"] for s in order for u in longest[s]]
    emb = embed_fixed(sim.embed_fixed_batch, clips, _load16k, batch=args.batch, workers=args.workers)
    test = emb[: len(prompts)]
    test = test / np.linalg.norm(test, axis=1, keepdims=True)
    report = {}
    k = len(prompts)
    for speaker in order:
        mean = emb[k: k + len(longest[speaker])].mean(axis=0)
        k += len(longest[speaker])
        mean /= np.linalg.norm(mean)
        report[speaker] = float((test @ mean).max())
    excluded = sorted(s for s, v in report.items() if v > args.threshold)
    Path(args.out).write_text(json.dumps({"threshold": args.threshold, "test_prompts": len(test), "excluded": excluded,
                                          "max_cosine": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(report)} speakers, {len(excluded)} excluded at > {args.threshold}; max over all {max(report.values()):.3f}")
    return 0


NO_SPEAKER_MIN_SECONDS = 8.0  # --split-no-speaker: only utterances at least this long are split
NO_SPEAKER_RANGE = (0.3, 0.7)  # the cut is the quietest point between these fractions of the utterance
NO_SPEAKER_PART_SECONDS = (2.0, 12.0)  # each part (reference, target): shorter or longer ones are skipped and counted
NO_SPEAKER_MIN_CHARS = 3  # kept characters in each part's text
NO_SPEAKER_MAX = 5000  # --no-speaker-max default
_LEADING_NON_WORD = re.compile(r"^\W+")


def quietest_point(x: np.ndarray, sr: int, lo: float = NO_SPEAKER_RANGE[0], hi: float = NO_SPEAKER_RANGE[1]) -> int:
    """The sample index of the quietest point of mono audio x between lo and hi of its length: the minimum of the
    energy over 50 ms windows (hop 10 ms), the window's centre is the cut. An exact tie (digital silence) goes to the
    point closest to the middle of the range."""
    frame, hop = max(1, int(0.05 * sr)), max(1, int(0.01 * sr))
    n = len(x)
    centres = np.arange(int(lo * n), int(hi * n) + 1, hop)
    csum = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
    start = np.clip(centres - frame // 2, 0, n - frame)
    energy = (csum[start + frame] - csum[start]) / frame
    middle = (lo + hi) / 2 * n
    order = np.lexsort((np.abs(centres - middle), energy))  # energy first, closeness to the middle second
    return int(centres[order[0]])


def split_no_speaker(x: np.ndarray, sr: int, text: str, record: dict | None) -> tuple | str:
    """Split one utterance at its quietest point. Returns (reference wav, target wav, reference text, target text, split
    second), or the reason string it was skipped for: no_alignment (no usable record for this text), mismatch (the
    aligner's units do not fit the text or the clip), text_split (a part has fewer than NO_SPEAKER_MIN_CHARS characters),
    part_length (a part is outside NO_SPEAKER_PART_SECONDS)."""
    from d3eval.ming_window import AlignmentMismatch, char_times, kept_chars

    if record is None or "error" in record or record.get("text") != text or "units" not in record:
        return "no_alignment"
    duration = len(x) / sr
    if abs(float(record["duration_s"]) - duration) > 0.25:
        return "mismatch"
    try:
        times = char_times(record["units"], text, duration)
    except AlignmentMismatch:
        return "mismatch"
    cut = quietest_point(x, sr)
    split_s = cut / sr
    first_chars = sum(1 for start, end in times if (start + end) / 2 <= split_s)
    kept = [i for i, ch in enumerate(text) if ch.isalnum()]
    if first_chars < NO_SPEAKER_MIN_CHARS or len(kept) - first_chars < NO_SPEAKER_MIN_CHARS or len(kept) != len(kept_chars(text)):
        return "text_split"
    at = kept[first_chars]
    ref_text, tgt_text = text[:at].strip(), _LEADING_NON_WORD.sub("", text[at:]).strip()
    low, high = NO_SPEAKER_PART_SECONDS
    if not (low <= split_s <= high and low <= duration - split_s <= high):
        return "part_length"
    return x[:cut], x[cut:], ref_text, tgt_text, split_s


def _read_aligns(paths) -> dict[str, dict]:
    """ming_align-style rows by id (the last row of an id wins)."""
    rows: dict[str, dict] = {}
    for path in paths or []:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def _no_speaker_items(args, run, rng) -> tuple[list[dict], dict]:
    """--split-no-speaker: for each index row without a speaker id and at least NO_SPEAKER_MIN_SECONDS long, a pair made
    from that one recording: reference = the first part (refs/<utt>-ref.wav in the run dir, with its own text), target =
    the second part (wavs/<utt>-tgt.wav, written here: the run's wavs/ has to exist). Returns the request rows, their
    ok result rows and the counts (eligible, split, skipped by reason).
    meta.speaker is nospk-<utt>: one pseudo speaker per source utterance (the two parts are one voice by construction;
    the loaders that group by speaker need a value, and no other clip shares it)."""
    import soundfile as sf

    from collections import Counter

    from datagen.real_corpora import read_index

    counts: Counter = Counter()
    if not args.index:
        return [], [], {"eligible": 0, "split": 0}
    rows = [r for r in read_index(args.index) if r["speaker"] is None and r["duration_s"] >= args.no_speaker_min_seconds]
    rows.sort(key=lambda r: r["utt"])
    rng.shuffle(rows)
    aligns = _read_aligns(args.align)
    items: list[dict] = []
    results: list[dict] = []
    for row in rows:
        if len(items) >= args.no_speaker_max:
            break
        counts["eligible"] += 1
        if row.get("cer_text", row["text"]) != row["text"]:
            counts["skipped_cer_text_differs"] += 1
            continue
        record = aligns.get(row["utt"])
        if record is None or "error" in record or "units" not in record or record.get("text") != row["text"]:
            counts["skipped_no_alignment"] += 1  # looked up before the audio is read: a corpus with few alignments costs no reads
            continue
        x, sr = sf.read(str(row["wav"]), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        parts = split_no_speaker(x, sr, row["text"], record)
        if isinstance(parts, str):
            counts[f"skipped_{parts}"] += 1
            continue
        ref_wav, tgt_wav, ref_text, tgt_text, split_s = parts
        uid = f"{row['utt']}-tgt"
        ref_path = run.path / "refs" / f"{row['utt']}-ref.wav"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ref_path), ref_wav, sr)
        sf.write(str(run.path / "wavs" / f"{uid}.wav"), tgt_wav, sr)
        items.append({
            "id": uid,
            "text": tgt_text,
            "references": [{"audio_path": ref_path.resolve().as_posix(), "text": ref_text}],
            "previous_takes": [],
            "sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None},
            "meta": {"ability": "voice_cloning", "ref_source": row["corpus"], "dataset": row["corpus"],
                     "speaker": f"nospk-{row['utt']}", "accent": row["accent"], "cer_text": tgt_text,
                     "no_speaker_split": {"source": row["utt"], "split_s": round(split_s, 3),
                                          "reference_s": round(len(ref_wav) / sr, 3), "target_s": round(len(tgt_wav) / sr, 3)}},
        })
        results.append({"id": uid, "status": "ok", "wav": f"wavs/{uid}.wav", "finish_reason": "eos",
                        "completion_tokens": None, "sample_rate": sr, "duration_s": round(len(tgt_wav) / sr, 3),
                        "elapsed_s": None, "error_kind": None, "attempts": 1, "error": None})
    counts["split"] = len(items)
    return items, results, dict(counts)


def build_run(args) -> int:
    import soundfile as sf

    from d3eval.runfiles import RunDir

    excluded = set(json.loads(Path(args.exclude).read_text(encoding="utf-8"))["excluded"]) if args.exclude else set()
    rng = random.Random(args.seed)
    speakers = _speakers(args)
    if excluded and not excluded & set(speakers):
        # --aishell3 记的是 SSB0005，--index 记的是 a3-SSB0005：dedup 和 build-run 用了不同的入口时一个都对不上，
        # 和评测参考音相近的说话人会混进训练数据
        raise SystemExit(f"none of the {len(excluded)} excluded speakers in {args.exclude} is a speaker of this source "
                         "(dedup and build-run must read the same source: both --aishell3 or both --index)")
    items = []
    for speaker, utts in sorted(speakers.items()):
        if speaker in excluded:
            continue
        targets = [u for u in utts if TARGET_SECONDS[0] <= u["seconds"] <= TARGET_SECONDS[1]]
        refs = [u for u in utts if REF_SECONDS[0] <= u["seconds"] <= REF_SECONDS[1]]
        rng.shuffle(targets)
        for t in targets[: args.per_speaker]:
            choices = [r for r in refs if r["wav"] != t["wav"]]
            if not choices:
                continue
            ref = rng.choice(choices)
            items.append({
                "id": t["utt"],
                "text": t["text"],
                "references": [{"audio_path": ref["wav"].as_posix(), "text": ref["text"]}],
                "previous_takes": [],
                "sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None},
                "meta": {"ability": "voice_cloning", "ref_source": t["corpus"], "dataset": t["corpus"], "speaker": speaker,
                         "accent": t["accent"], "cer_text": t["cer_text"]},
            })
    run = RunDir(args.out)
    if run.path.exists() and any(run.path.iterdir()):
        raise SystemExit(f"{run.path} is not empty")
    (run.path / "wavs").mkdir(parents=True)
    split_items, split_results, split_counts = [], [], None
    if getattr(args, "split_no_speaker", False):  # off by default: the run is exactly what it was without the option
        split_items, split_results, split_counts = _no_speaker_items(args, run, rng)
    dataset = "+".join(sorted({i["meta"]["dataset"] for i in items + split_items}))
    run.write_run({"backend": "teacher-batch", "backend_url": None, "model_tag": f"{dataset}-real", "checkpoint": None,
                   "dataset": dataset, "note": "real recordings; codes are the teacher codec's encoding (datagen.real_speech encode)"})
    run.append_requests(items + split_items)
    sources = {u["utt"]: u["wav"] for utts in speakers.values() for u in utts}
    for result in split_results:
        run.append_result(result)
    for item in items:
        src = sources[item["id"]]
        info = sf.info(str(src))
        dst = run.path / "wavs" / f"{item['id']}.wav"
        if src.suffix.lower() == ".wav":
            shutil.copy(src, dst)
        else:  # Common Voice 的 mp3：解码成 PCM wav，运行目录里的 wavs/ 都是真正的 wav（读 wav 的检查和 CER 都要求这个）
            x, sr = sf.read(str(src), dtype="float32")
            sf.write(str(dst), x, sr)
        run.append_result({"id": item["id"], "status": "ok", "wav": f"wavs/{item['id']}.wav", "finish_reason": "eos",
                           "completion_tokens": None, "sample_rate": info.samplerate,
                           "duration_s": round(info.frames / info.samplerate, 3), "elapsed_s": None, "error_kind": None,
                           "attempts": 1, "error": None})
    print(f"{len(items)} items from {len({i['meta']['speaker'] for i in items})} speakers -> {run.path}")
    if split_counts is not None:
        print(f"no-speaker split: {split_counts}")
    return 0


TOLERANCES = ("none", "homophone", "fuzzy")
# 模糊音（输入法里的常用设定，南方口音常见的混读）：声母 zh/ch/sh 与 z/c/s、n 与 l、f 与 h、r 与 l；韵母 -ng 与 -n
# （ang/an、eng/en、ing/in、iang/ian、uang/uan；ong 不动）
_FUZZY_INITIALS = (("zh", "z"), ("ch", "c"), ("sh", "s"), ("n", "l"), ("f", "h"), ("r", "l"))


def _fuzzy(syllable: str) -> str:
    for a, b in _FUZZY_INITIALS:
        if syllable.startswith(a):
            syllable = b + syllable[len(a):]
            break
    if syllable.endswith(("ang", "eng", "ing")):
        syllable = syllable[:-1]
    return syllable


def _toneless(ch: str, tolerance: str) -> frozenset[str]:
    from d3eval.badcase.transcript import _readings  # 读音表和 badcase 的 cer_pinyin 同一套（主读音 + 词组表里常用的读音）

    plain = {reading.rstrip("12345") for reading in _readings(ch)}
    return frozenset(_fuzzy(r) for r in plain) if tolerance == "fuzzy" else frozenset(plain)


def qc_errors(row: dict, tolerance: str = "none") -> int:
    """一条 cer.jsonl 行的错字数（漏 + 多 + 替换）。tolerance：
    none       和 cer 同一个数（ins + del + sub）；
    homophone  不计声调的同音替换不算错（识别器把对的音写成了别的字）；
    fuzzy      再加上模糊音（_FUZZY_INITIALS、-ng/-n）的替换也不算错：口音读法，转写本身是对的。
    对齐用 badcase 的 _align：先让漏、多、替换的次数最少，平局时多配同音。"""
    if tolerance == "none":
        return int(row["ins"]) + int(row["del"]) + int(row["sub"])
    if tolerance not in TOLERANCES:
        raise ValueError(f"tolerance must be one of {TOLERANCES}; got {tolerance!r}")
    from d3eval.badcase.transcript import _align

    def same(a: str, b: str) -> bool:
        return a == b or not _toneless(a, tolerance).isdisjoint(_toneless(b, tolerance))

    ref_ops, hyp_ops = _align(row["ref_norm"].split(), row["hyp_norm"].split(), same)
    return sum(op in "SD" for op in ref_ops) + hyp_ops.count("I")


def qc_passes(row: dict | None, *, max_cer: float, max_errors: int | None = None, tolerance: str = "none") -> bool:
    """错字数 / 参考字数 <= max_cer，或者（给了 max_errors 时）错字数 <= max_errors，就算合格。没有分数不合格。
    tolerance 是 none 且没给 max_errors 时，就是原来的 cer <= max_cer。"""
    if row is None or row.get("cer") is None:
        return False
    if tolerance == "none" and max_errors is None:
        return row["cer"] <= max_cer
    errors = qc_errors(row, tolerance)
    ref_len = int(row["ref_len"])
    if ref_len > 0 and errors / ref_len <= max_cer:
        return True
    return max_errors is not None and errors <= max_errors


def _last_ok_rows(run) -> dict[str, dict]:
    last: dict[str, dict] = {}
    for row in run.read_results():
        if row.get("status") == "ok":
            last[row["id"]] = row
    return last


def reject(args) -> int:
    """不合格（qc_passes 为假）的条目追加一行非 ok 结果，encode 和 extract_targets 都只看每个 id 最新的 ok 行。

    被以前的 reject 剔掉的条目（最新一行是 error_kind qc）也重新判：这次合格就把它最后那行 ok 结果原样追加回去
    （放宽阈值后重跑 reject 即可补回，之后 encode 只编还没有 codes 的，extract_targets 只抽还没存的）。"""
    from d3eval.runfiles import RunDir, read_jsonl

    run = RunDir(args.run)
    cer = {r["id"]: r for r in read_jsonl(run.path / "scores" / "cer.jsonl")}
    signal = None
    if args.signal:
        if not (run.path / "scores" / "signal.jsonl").is_file():
            raise SystemExit("--signal needs scores/signal.jsonl: run signal-check first (nothing was written)")
        signal = {r["id"]: r for r in read_jsonl(run.path / "scores" / "signal.jsonl")}
    latest = run.latest_results()
    last_ok = _last_ok_rows(run)
    n = total = restored = 0
    rule = f"max_cer {args.max_cer}" + (f", max_errors {args.max_errors}" if args.max_errors is not None else "") + f", tolerance {args.tolerance}"
    rule += ", signal" if signal is not None else ""
    for item in run.read_requests():
        row = latest.get(item["id"], {})
        was_rejected = row.get("error_kind") == "qc" and item["id"] in last_ok
        if row.get("status") != "ok" and not was_rejected:
            continue
        total += 1
        why = []  # 没通过的理由；没有 signal 行的条目按不合格算（fail closed）
        c = (cer.get(item["id"]) or {}).get("cer")
        if not qc_passes(cer.get(item["id"]), max_cer=args.max_cer, max_errors=args.max_errors, tolerance=args.tolerance):
            why.append(f"cer {c} fails ({rule})")
        if signal is not None:
            flag = signal.get(item["id"])
            if flag is None:
                why.append("signal: no signal-check row")
            elif flag["flagged"]:
                why.append(f"signal: {', '.join(flag['reasons'])}")
        elif was_rejected and "signal:" in (row.get("error") or ""):
            why.append("signal: rejected earlier, kept (reject --signal re-checks it)")  # 不带 --signal 不把它补回
        if not why and was_rejected:
            run.append_result(last_ok[item["id"]])
            restored += 1
        elif why and not was_rejected:
            run.append_result({"id": item["id"], "status": "error", "wav": None, "finish_reason": None, "error_kind": "qc",
                               "error": "qc: " + "; ".join(why), "attempts": 1})
            n += 1
    print(f"rejected {n} of {total}, restored {restored} ({rule})")
    return 0


def signal_check(args) -> int:
    """每个条目的最后一条 ok 结果过 d3eval.seedtts.flags.check_wav（能量法：静音、太短的语音、长停顿、长时间稳定噪声、削波），
    线程池，写 scores/signal.jsonl（每条一行：id、status、wav、flagged、reasons、measures）。只读音频，不碰模型。

    取的是「最后一条 ok」而不是「最新一行是 ok」：被 reject 剔掉的条目最新一行是 error，但放宽阈值后要能补回，所以它也要有 signal 行。
    在合并后的运行目录上跑（分片副本各自跑会互相覆盖 signal 行）。"""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    from d3eval.runfiles import RunDir
    from d3eval.seedtts.flags import check_wav
    from d3eval.seedtts.requests import write_jsonl

    run = RunDir(args.run)
    texts = {item["id"]: (item.get("meta") or {}).get("cer_text") or item.get("text", "") for item in run.read_requests()}
    last = _last_ok_rows(run)

    def judge(uid: str) -> dict:
        row = last[uid]
        wav = row.get("wav") or run.wav_relpath(uid)
        return {"id": uid, "status": "ok", "wav": wav,
                **check_wav(run.path / wav, text=texts[uid], finish_reason=row.get("finish_reason"))}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(judge, [uid for uid in texts if uid in last]))
    out = run.scores_dir / "signal.jsonl"
    write_jsonl(out, rows)
    reasons = Counter(reason for row in rows for reason in row["reasons"])
    print(f"signal-check: {sum(r['flagged'] for r in rows)} flagged of {len(rows)} takes; by reason {dict(reasons)} -> {out}")
    return 0


def _canon(row: dict) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def merge_shards(args) -> int:
    """把分片副本的新结果合回 --into：每个分片的 results.jsonl 里不在 --into 里的行，以及 scores/*.jsonl 里不在 --into 里的行，
    追加到 --into；这些 id 的 codes/<id>.npy 也复制过来。「新」= 和 --into 里同一文件的任何一行都不完全相同。
    两个分片都改了同一个 id（results 或 scores 有新行）：拒绝，什么都不写。合并两次没有副作用（第二次没有新行）。
    分片副本必须在 --into 之外的目录，且合并时 --into 上没有别的生成/打分进程在跑。"""
    from d3eval.runfiles import RunDir, append_jsonl_many, read_jsonl, write_bytes_atomic

    into = RunDir(args.into)
    seen_results = {_canon(r) for r in into.read_results()}
    seen_scores = {name: {_canon(r) for r in read_jsonl(into.scores_dir / name)} for name in _score_files(into)}
    plans = []  # (分片, 新结果行, {scores 文件名: 新行}, 改动的 id)
    claimed: set[str] = set()
    conflicts: set[str] = set()
    into_rows: dict[str, set] = {}
    for row in into.read_results():
        into_rows.setdefault(row["id"], set()).add(_canon(row))
    for source in map(RunDir, args.sources):
        shard_rows: dict[str, set] = {}
        for row in source.read_results():
            shard_rows.setdefault(row["id"], set()).add(_canon(row))
        new_results = [r for r in source.read_results() if _canon(r) not in seen_results]
        for uid in {r["id"] for r in new_results}:
            # --into 在复制分片之后又记了这个 id（比如 reject 追加的非 ok 行）：分片的新行会排在它后面、把它盖掉
            if not into_rows.get(uid, set()) <= shard_rows[uid]:
                conflicts.add(uid)
        new_scores = {}
        for name in _score_files(source):
            have = seen_scores.get(name, set())
            new_scores[name] = [r for r in read_jsonl(source.scores_dir / name) if _canon(r) not in have]
        changed = {r["id"] for r in new_results} | {r["id"] for rows in new_scores.values() for r in rows}
        for uid in changed:
            if uid in claimed:  # 另一个分片（或同一个分片又给了一次）也改了它
                conflicts.add(uid)
            claimed.add(uid)
        plans.append((source, new_results, new_scores, changed))
    if conflicts:
        raise SystemExit(f"{len(conflicts)} ids changed in two shards, or changed in --into since the shard was copied (e.g. {sorted(conflicts)[:5]}); nothing was written")
    # encode 在分片的 run.json 里记下了教师 checkpoint（extract_targets 据此放行）：合回来的 run.json 要带上；几个 checkpoint 不同就拒绝
    into_info = into.read_run() or {}
    found = {info.get("checkpoint") for info in [into_info] + [s.read_run() or {} for s, *_ in plans]} - {None}
    if len(found) > 1:
        raise SystemExit(f"the run dirs were encoded with different checkpoints {sorted(found)}; nothing was written")
    merged = {"results": 0, "scores": 0, "codes": 0}
    # codes 先写、行后写（encode 的次序）：合并中途断了，重跑时行还是「新」的，codes 会再复制一次
    for source, _, _, changed in plans:
        for uid in sorted(changed):
            src = source.path / "codes" / f"{uid}.npy"
            if src.is_file():
                write_bytes_atomic(into.path / "codes" / f"{uid}.npy", src.read_bytes())
                merged["codes"] += 1
    for _, new_results, new_scores, _ in plans:
        append_jsonl_many(into.results_path, new_results)
        merged["results"] += len(new_results)
        for name, rows in new_scores.items():
            append_jsonl_many(into.scores_dir / name, rows)
            merged["scores"] += len(rows)
    if found and into_info.get("checkpoint") is None:
        into.write_run({**into_info, "checkpoint": next(iter(found))})
    print(f"merge-shards: {merged['results']} result rows, {merged['scores']} score rows, {merged['codes']} codes "
          f"from {len(plans)} shards -> {into.path}")
    return 0


def _score_files(run) -> list[str]:
    return sorted(p.name for p in run.scores_dir.glob("*.jsonl")) if run.scores_dir.is_dir() else []


def cer_report(args) -> int:
    """按口音、按说话人看 qc 的剔除率：每种容忍度（none / homophone / fuzzy）在给定阈值下各剔多少，错字数分布，
    剔除率最高的说话人，以及每个口音几条被剔的样本（参考 / 识别）。只读，不改运行目录；--out 另存 JSON。"""
    from collections import Counter, defaultdict

    from d3eval.runfiles import RunDir, read_jsonl

    run = RunDir(args.run)
    cer = {r["id"]: r for r in read_jsonl(run.path / "scores" / "cer.jsonl")}
    items = [i for i in run.read_requests() if i["id"] in cer]
    accent = {i["id"]: (i.get("meta") or {}).get("accent") or "unknown" for i in items}
    speaker = {i["id"]: (i.get("meta") or {}).get("speaker") or "unknown" for i in items}
    groups = sorted(set(accent.values()))
    report: dict = {"run": str(run.path), "scored": len(items), "max_cer": args.max_cer, "max_errors": args.max_errors,
                    "by_rule": {}, "errors_histogram": {}, "speakers": {}, "examples": {}}
    rules = [(t, None) for t in TOLERANCES] + ([(t, args.max_errors) for t in TOLERANCES] if args.max_errors is not None else [])
    for tolerance, max_errors in rules:
        key = tolerance + (f"+max_errors{max_errors}" if max_errors is not None else "")
        failed = {i["id"] for i in items
                  if not qc_passes(cer[i["id"]], max_cer=args.max_cer, max_errors=max_errors, tolerance=tolerance)}
        row = {g: {"n": sum(accent[i["id"]] == g for i in items),
                   "rejected": sum(accent[i["id"]] == g and i["id"] in failed for i in items)} for g in groups}
        row["all"] = {"n": len(items), "rejected": len(failed)}
        report["by_rule"][key] = row
        if tolerance == "none" and max_errors is None:
            per = defaultdict(lambda: [0, 0])
            for i in items:
                per[speaker[i["id"]]][0] += 1
                per[speaker[i["id"]]][1] += i["id"] in failed
            worst = sorted(per.items(), key=lambda kv: -kv[1][1] / kv[1][0])[: args.top]
            speaker_accent = {speaker[i["id"]]: accent[i["id"]] for i in items}
            report["speakers"] = {s: {"accent": speaker_accent[s], "n": n, "rejected": r} for s, (n, r) in worst}
            for g in groups:
                picked = [i["id"] for i in items if accent[i["id"]] == g and i["id"] in failed][: args.examples]
                report["examples"][g] = [{"id": x, "ref": cer[x]["ref_norm"], "hyp": cer[x]["hyp_norm"],
                                          "errors": qc_errors(cer[x]), "homophone": qc_errors(cer[x], "homophone"),
                                          "fuzzy": qc_errors(cer[x], "fuzzy")} for x in picked]
    for tolerance in TOLERANCES:
        hist: dict[str, Counter] = {g: Counter() for g in groups}
        for i in items:
            hist[accent[i["id"]]][min(qc_errors(cer[i["id"]], tolerance), 3)] += 1
        report["errors_histogram"][tolerance] = {g: {("3+" if k == 3 else str(k)): v for k, v in sorted(h.items())}
                                                 for g, h in hist.items()}
    print(f"{len(items)} scored; rejected / n by accent (max_cer {args.max_cer}):")
    for key, row in report["by_rule"].items():
        cells = "  ".join(f"{g} {v['rejected']}/{v['n']} ({v['rejected'] / max(v['n'], 1):.1%})" for g, v in row.items())
        print(f"  {key:<24} {cells}")
    print("worst speakers (tolerance none):",
          ", ".join(f"{s}[{v['accent']}] {v['rejected']}/{v['n']}" for s, v in report["speakers"].items()))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {args.out}")
    return 0


ENCODE_CHUNK = 256  # 每这么多条写一次结果行（append_jsonl_many）；下一块的 wav 在线程池里预读
ENCODE_BATCH_SECONDS = 240.0  # 一次 codec 调用里（按最长一条补齐后）的总秒数上限
ENCODE_BATCH_MAX = 32  # 一次 codec 调用至多这么多条


def _load_codec(checkpoint: str, device: str):
    """只装教师的 codec：和 teacher.engine.Engine.load 同一个 load_codec、bf16（Engine.load 把 bf16 传给 load_teacher，
    codec 跟着模型的 dtype）。不装 LLM。学生目录的 codec 取它 meta 里的教师目录，和 student.runtime.load_engine 一样。"""
    import torch

    from teacher.batch_generate import _is_student, read_student_meta
    from teacher.engine import load_codec

    directory = Path(checkpoint)
    if _is_student(checkpoint):
        directory = Path(read_student_meta(checkpoint)["teacher_checkpoint"])
    return load_codec(directory / "codec.pth", device, torch.bfloat16)


def _read_wav(path: Path):
    import soundfile as sf

    return sf.read(str(path), dtype="float32", always_2d=False)


def _encode_groups(lengths: list[int], sample_rate: int) -> list[list[int]]:
    """一块里的条目按长度排序后凑成 codec 批：每批至多 ENCODE_BATCH_MAX 条，补齐后的总长（条数 x 最长）不超过
    ENCODE_BATCH_SECONDS。长度相近的在一批，补零少。返回各批在块里的下标。"""
    budget = ENCODE_BATCH_SECONDS * sample_rate
    groups: list[list[int]] = []
    for k in sorted(range(len(lengths)), key=lengths.__getitem__):
        if not groups or len(groups[-1]) >= ENCODE_BATCH_MAX or (len(groups[-1]) + 1) * lengths[k] > budget:
            groups.append([k])
        else:
            groups[-1].append(k)
    return groups


def encode(args) -> int:
    from concurrent.futures import ThreadPoolExecutor

    from d3eval.runfiles import RunDir, append_jsonl_many, write_bytes_atomic
    from teacher.batch_generate import _npy_bytes
    from teacher.engine import codec_samples, encode_batch_with_codec

    run = RunDir(args.run)
    latest = run.latest_results()
    # 没有 codes 文件，或者结果行还没有 completion_tokens（上次在行写下之前断了）：都要编码。
    todo = [
        r for r in latest.values()
        if r["status"] == "ok"
        and (r.get("completion_tokens") is None or not (run.path / "codes" / f"{r['id']}.npy").is_file())
    ]
    from d3eval.runfiles import shard_rows

    todo = shard_rows(todo, args.shard)  # --shard i/N：只编这一片的 id（分片副本各自写 codes，merge-shards 合回）
    codec = _load_codec(args.checkpoint, args.device)
    info = json.loads(run.run_json.read_text(encoding="utf-8"))
    info["checkpoint"] = args.checkpoint
    run.write_run(info)
    rows: list[dict] = []
    done = 0
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            def prepared(r):  # 读盘、混单声道、重采样都在线程里
                x, sr = _read_wav(run.path / r["wav"])
                return codec_samples(codec, x, sr)

            def save(row, codes):
                write_bytes_atomic(run.path / "codes" / f"{row['id']}.npy", _npy_bytes(codes))

            chunks = [todo[start:start + ENCODE_CHUNK] for start in range(0, len(todo), ENCODE_CHUNK)]
            ahead = [pool.submit(prepared, r) for r in chunks[0]] if chunks else []
            for number, chunk in enumerate(chunks):
                samples = [f.result() for f in ahead]
                # 下一块马上开始在后台读，和这一块的编码重叠
                ahead = [pool.submit(prepared, r) for r in chunks[number + 1]] if number + 1 < len(chunks) else []
                for group in _encode_groups([int(x.shape[0]) for x in samples], codec.sample_rate):
                    codes = [c.numpy() for c in encode_batch_with_codec(codec, [samples[k] for k in group])]
                    for w in [pool.submit(save, chunk[k], c) for k, c in zip(group, codes)]:
                        w.result()  # codes 都写好了，才记结果行
                    rows += [{**chunk[k], "completion_tokens": int(c.shape[1])} for k, c in zip(group, codes)]
                    done += len(group)
                append_jsonl_many(run.results_path, rows)
                rows = []
                print(f"{done}/{len(todo)}", flush=True)
    finally:
        append_jsonl_many(run.results_path, rows)  # 已经写了 codes 的条目，行也要写下（出错时同样）
    print(f"encoded {done} -> {run.path / 'codes'}")
    return 0


def qc_cer(args) -> int:
    """分批转写每条 ok 的 wav，按 d3eval.cer 的口径打分，追加到 scores/cer.jsonl（reject 读的就是它）。

    和 d3eval.score 的 cer 一致：空音频不交给识别器（识别结果记空，整条全删）；参考为空的条目、读不出来的音频不写行，
    reject 把没有分数的记为不合格。转写的结果按 funasr 给的 key（= 文件名去扩展名 = 条目 id）对回。
    """
    from collections import Counter

    from d3eval.audio import UnreadableAudio, is_empty_audio
    from d3eval.cer import normalize_reference, open_paraformer, score_hypothesis, transcribe_batch
    from d3eval.runfiles import RunDir, append_jsonl_many

    from d3eval.runfiles import in_shard

    run = RunDir(args.run)
    latest = run.latest_results()
    skipped: Counter = Counter()
    todo = []  # (id, wav, 参考文本, 空音频?)
    for item in run.read_requests():
        if args.shard is not None and not in_shard(item["id"], args.shard):
            continue
        row = latest.get(item["id"])
        if not row or row.get("status") != "ok" or not row.get("wav"):
            continue
        ref = (item.get("meta") or {}).get("cer_text")
        if not ref or not normalize_reference(ref).strip():
            skipped["empty_reference"] += 1
            continue
        wav = run.path / row["wav"]
        try:
            empty = is_empty_audio(wav)
        except UnreadableAudio:
            skipped["unreadable_audio"] += 1
            continue
        todo.append((item["id"], wav, ref, empty))
    if not todo:
        print("qc-cer: nothing to score")
        return 0
    model = None
    if any(not empty for *_, empty in todo):
        device = "cuda:0" if args.device == "cuda" else "cpu"
        model = open_paraformer(device, args.threads)
    out = run.scores_dir / "cer.jsonl"
    cers, no_result = [], 0
    for start in range(0, len(todo), args.batch):
        chunk = todo[start:start + args.batch]
        asr = transcribe_batch(model, [wav for _, wav, _, empty in chunk if not empty], args.batch) if model else {}
        rows = []
        for uid, wav, ref, empty in chunk:
            hit = None if empty else asr.get(wav.stem)
            if not empty and hit is None:
                no_result += 1  # funasr 没给这条结果：按空文本，同逐条调用时 results 为空
            hit = hit or {}
            score = score_hypothesis(hit.get("text"), ref, empty=empty, timestamps=hit.get("timestamp"))
            cers.append(score["cer"])
            rows.append({"id": uid, **score})
        append_jsonl_many(out, rows)
        print(f"{start + len(chunk)}/{len(todo)}", flush=True)
    mean = sum(cers) / len(cers)
    print(f"qc-cer: scored {len(cers)} (empty audio {sum(1 for *_, e in todo if e)}, no result {no_result}), "
          f"skipped {dict(skipped)}, mean cer {mean:.4f} -> {out}")
    return 0


def index(args) -> int:
    from datagen.real_corpora import build_index, write_index

    rows = build_index(args.corpus, Path(args.root), args.workers)
    write_index(rows, args.out)
    speakers = len({r["speaker"] for r in rows if r["speaker"]})
    hours = sum(r["duration_s"] for r in rows) / 3600
    print(f"{args.corpus}: {len(rows)} utterances, {speakers} speakers, {hours:.1f} h -> {args.out}")
    return 0


def _speaker_source(parser) -> None:
    """dedup 和 build-run 的说话人来源：--aishell3 ROOT（原来的），或 --index INDEX.jsonl（可重复，多个语料）。"""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--aishell3", help="AISHELL-3 根目录（原来的入口）")
    group.add_argument("--index", action="append", help="datagen.real_speech index 的输出；可重复")


def _shard_arg(text: str) -> tuple[int, int]:
    from argparse import ArgumentTypeError

    from d3eval.runfiles import parse_shard

    try:
        return parse_shard(text)
    except ValueError as exc:
        raise ArgumentTypeError(str(exc)) from None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m datagen.real_speech")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--index", required=True, help="content.txt（train/、test/）和 spk-info.txt 所在目录")
    f.add_argument("--out", required=True)
    f.add_argument("--per-speaker", type=int, default=40)
    f.add_argument("--refs", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--workers", type=int, default=16)
    ix = sub.add_parser("index", help="一个语料的本地目录 -> 统一索引 JSONL")
    ix.add_argument("--corpus", required=True, choices=["aishell3", "aishell1", "commonvoice", "wenetspeech4tts"])
    ix.add_argument("--root", required=True)
    ix.add_argument("--out", required=True)
    ix.add_argument("--workers", type=int, default=16, help="读 wav 时长的线程数")
    d = sub.add_parser("dedup")
    _speaker_source(d)
    d.add_argument("--testzh-meta", action="append", default=[],
                   help="seed-tts-eval 的 meta.lst（test-zh、test-hard 各一份；可重复）")
    d.add_argument("--refs-list", help="参考音频路径，每行一个（MiniMax 中文 prompt 等）")
    d.add_argument("--out", required=True)
    d.add_argument("--threshold", type=float, default=0.75)
    d.add_argument("--device", default="cpu")
    d.add_argument("--batch", type=int, default=64, help="每次前向几条（统一成 4 s 后长度相同，不需要 padding）")
    d.add_argument("--workers", type=int, default=16, help="读音频的线程数")
    b = sub.add_parser("build-run")
    _speaker_source(b)
    b.add_argument("--out", required=True)
    b.add_argument("--exclude")
    b.add_argument("--per-speaker", type=int, default=40)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--split-no-speaker", action="store_true",
                   help="also use --index rows without a speaker id that are >= --no-speaker-min-seconds long: each is cut at its "
                        "quietest point between 30%% and 70%% into a reference (first part) and a target (second part) of the same "
                        "recording, with texts from --align (a row without a usable alignment is skipped and counted)")
    b.add_argument("--align", action="append", default=[], help="ming_align output (JSONL, id = the index utt) for --split-no-speaker; repeat")
    b.add_argument("--no-speaker-min-seconds", type=float, default=NO_SPEAKER_MIN_SECONDS)
    b.add_argument("--no-speaker-max", type=int, default=NO_SPEAKER_MAX, help="at most this many split pairs")
    r = sub.add_parser("reject")
    r.add_argument("--run", required=True)
    r.add_argument("--max-cer", type=float, default=0.05, help="比例（cer.jsonl 存的是比例，0.05 = 5%%）")
    r.add_argument("--max-errors", type=int, default=None, help="错字数不超过这么多也算合格（短句错 1 字 CER 就到 9%%）；缺省不用")
    r.add_argument("--tolerance", choices=TOLERANCES, default="none",
                   help="none：按字；homophone：不计声调的同音替换不算错；fuzzy：再加模糊音（zh/z、n/l、-ng/-n 等，见 qc_errors）")
    r.add_argument("--signal", action="store_true",
                   help="signal-check 标记的条目也剔掉（需要先跑 signal-check；没有 signal 行的按不合格）")
    c = sub.add_parser("cer-report")
    c.add_argument("--run", required=True)
    c.add_argument("--max-cer", type=float, default=0.05)
    c.add_argument("--max-errors", type=int, default=1, help="另外报一组「或者错字数不超过它」的剔除数")
    c.add_argument("--top", type=int, default=15, help="列出剔除率最高的这么多个说话人")
    c.add_argument("--examples", type=int, default=8, help="每个口音列几条被剔的样本")
    c.add_argument("--out", help="完整报告另存为 JSON")
    q = sub.add_parser("qc-cer")
    q.add_argument("--run", required=True)
    q.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    q.add_argument("--batch", type=int, default=64, help="每批几条（funasr 的 batch_size）")
    q.add_argument("--threads", type=int, default=8, help="CPU 时的 torch 线程数")
    q.add_argument("--shard", type=_shard_arg, default=None, help="i/N：只转写 sha256(id) %% N == i 的条目")
    e = sub.add_parser("encode")
    e.add_argument("--run", required=True)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--device", default="cuda")
    e.add_argument("--workers", type=int, default=8, help="预读 wav 的线程数")
    e.add_argument("--shard", type=_shard_arg, default=None, help="i/N：只编码这一片的 id")
    s = sub.add_parser("signal-check")
    s.add_argument("--run", required=True)
    s.add_argument("--workers", type=int, default=16, help="读 wav 的线程数")
    m = sub.add_parser("merge-shards", help="把分片副本的新结果、打分和 codes 合回 --into")
    m.add_argument("--into", required=True)
    m.add_argument("--from", dest="sources", action="append", required=True, metavar="RUN_SHARD")
    args = p.parse_args(argv)
    commands = {"fetch": fetch, "index": index, "dedup": dedup, "build-run": build_run, "reject": reject,
                "qc-cer": qc_cer, "encode": encode, "cer-report": cer_report, "signal-check": signal_check,
                "merge-shards": merge_shards}
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

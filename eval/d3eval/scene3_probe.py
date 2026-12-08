"""scene3 两个轻量探针（M1，2026-12-06）：多人场景逐轮的说话人混淆，和韵律起伏对教师的比值。

    python -m d3eval.scene3_probe turns --run RUN [--device cpu|cuda:N]
    python -m d3eval.scene3_probe prosody --run RUN --teacher-run RUN

turns：读 RUN/requests.jsonl 里带 <|speaker:N|> 的多人请求和 RUN/scores/cer.jsonl 的逐字时间戳（Paraformer）。每一行台词
（一轮）在参考文本里的字和识别结果对齐（difflib 匹配块），取匹配到的识别字的时间戳首尾，切出这一轮的音频，用官方 SIM 模型
（d3eval.sim，WavLM-large + ECAPA）和每个人的参考音算 cosine。一轮的分数最高的不是它自己的说话人，记为混淆。
匹配到的字少于 2 个的轮记为没听到（unheard），不进混淆率。写 RUN/scores/speaker_turns.jsonl 和 speaker_turns.json（--out 改目录）。

prosody：两边同一个 id 的成品音频，16 kHz，librosa.yin 的 F0（60-500 Hz）和逐帧 RMS 能量。有声帧（能量在本条最大值
-35 dB 以内、F0 在范围内）上的 log2 F0 标准差（半音）和能量 dB 标准差，学生除以教师。比值小于 1 是起伏不如教师。
写 RUN/scores/prosody.jsonl 和 prosody.json（按 meta.category 平均）。

两个都是现成成品上的 CPU / 单卡小活：SIM 每轮一次前向；F0 用 yin，不用 pyin。
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from d3eval import scene3_requests as s3
from d3eval.cer import normalize_reference

_SPEAKER = re.compile(r"<\|speaker:(\d+)\|>")
SR = 16000
HOP = 160
MIN_MATCHED = 2
VOICED_DB = -35.0


def turns_of(text: str) -> list[tuple[int, str]]:
    """多人请求的 (说话人号, 这一行的台词)，每行一轮；没有说话人标记的行跟上一个说话人。"""
    out, who = [], None
    for line in text.split("\n"):
        found = _SPEAKER.findall(line)
        if found:
            who = int(found[0])
        if who is None:
            continue
        spoken = s3.spoken_text(line)
        if spoken.strip():
            out.append((who, spoken))
    return out


def turn_spans(turns: list[tuple[int, str]], ref_norm: str, hyp_norm: str, timestamps) -> list[tuple[int, int] | None] | None:
    """每一轮的 (起, 止) 毫秒；对不上的轮是 None。参考字数和各轮之和不等、或时间戳和识别字数不等时整条 None。"""
    ref = ref_norm.split()
    hyp = hyp_norm.split()
    sizes = [len(normalize_reference(text).split()) for _, text in turns]
    if sum(sizes) != len(ref) or not timestamps or len(timestamps) != len(hyp):
        return None
    to_hyp: dict[int, int] = {}
    for block in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            to_hyp[block.a + k] = block.b + k
    spans, start = [], 0
    for size in sizes:
        hits = [to_hyp[i] for i in range(start, start + size) if i in to_hyp]
        start += size
        if len(hits) < MIN_MATCHED:
            spans.append(None)
            continue
        spans.append((int(timestamps[min(hits)][0]), int(timestamps[max(hits)][1])))
    return spans


def _cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _load(path, sr: int = SR) -> np.ndarray:
    import librosa

    wave, _ = librosa.load(str(path), sr=sr, mono=True)
    return wave.astype(np.float32)


def _jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row
    return out


def _latest_ok_wavs(run: Path) -> dict[str, Path]:
    wavs = {}
    for row in _jsonl(run / "results.jsonl").values():  # _jsonl 留每个 id 最后一行
        if row.get("status") == "ok" and row.get("wav"):
            wavs[row["id"]] = run / row["wav"]
    return wavs


def speaker_turns(run, embed: Callable[[np.ndarray], object], cosine: Callable = _cosine) -> tuple[list[dict], dict]:
    """embed(16 kHz 单声道 float32) -> embedding。返回 (逐轮的行, 汇总)。"""
    run = Path(run)
    requests = [json.loads(l) for l in (run / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cer = _jsonl(run / "scores" / "cer.jsonl")
    wavs = _latest_ok_wavs(run)
    rows, refs_cache = [], {}
    skipped = {"no_score": 0, "no_alignment": 0}
    for item in requests:
        refs = item.get("references") or []
        turns = turns_of(item["text"])
        if len(refs) < 2 or len({who for who, _ in turns}) < 2:
            continue
        score, wav = cer.get(item["id"]), wavs.get(item["id"])
        if score is None or wav is None:
            skipped["no_score"] += 1
            continue
        spans = turn_spans(turns, score["ref_norm"], score["hyp_norm"], score.get("timestamps"))
        if spans is None:
            skipped["no_alignment"] += 1
            continue
        ref_emb = []
        for ref in refs:
            key = ref["audio_path"]
            if key not in refs_cache:
                refs_cache[key] = embed(_load(key))
            ref_emb.append(refs_cache[key])
        wave = _load(wav)
        for k, ((who, text), span) in enumerate(zip(turns, spans)):
            row = {"id": item["id"], "turn": k, "speaker": who, "text": text, "has_history": bool(item.get("previous_takes")),
                   "category": (item.get("meta") or {}).get("category")}
            if span is None or span[1] - span[0] < 300:
                rows.append({**row, "unheard": True})
                continue
            seg = wave[int(span[0] * SR / 1000) : int(span[1] * SR / 1000)]
            sims = [cosine(embed(seg), e) for e in ref_emb]
            others = [s for j, s in enumerate(sims) if j != who]
            rows.append({**row, "unheard": False, "start_ms": span[0], "end_ms": span[1], "sims": [round(s, 4) for s in sims],
                         "own": round(sims[who], 4) if who < len(sims) else None, "best_other": round(max(others), 4),
                         "confused": who >= len(sims) or int(np.argmax(sims)) != who})
    heard = [r for r in rows if not r["unheard"]]

    def summary_of(part):
        part_heard = [r for r in part if not r["unheard"]]
        return {
            "turns": len(part), "heard": len(part_heard), "unheard": len(part) - len(part_heard),
            "confused": sum(r["confused"] for r in part_heard),
            "confused_rate": round(sum(r["confused"] for r in part_heard) / len(part_heard), 4) if part_heard else None,
            "mean_margin": round(float(np.mean([r["own"] - r["best_other"] for r in part_heard if r["own"] is not None])), 4)
            if part_heard else None,
        }

    summary = {"all": summary_of(rows), "has_history": summary_of([r for r in rows if r["has_history"]]),
               "no_history": summary_of([r for r in rows if not r["has_history"]]), "skipped": skipped}
    del heard
    return rows, summary


def prosody_stats(wave: np.ndarray, sr: int = SR) -> dict:
    """有声帧上的 log2 F0 标准差（半音）和能量 dB 标准差。"""
    import librosa

    f0 = librosa.yin(wave, fmin=60, fmax=500, sr=sr, frame_length=1024, hop_length=HOP)
    rms = librosa.feature.rms(y=wave, frame_length=1024, hop_length=HOP)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    db = 20 * np.log10(np.maximum(rms, 1e-8))
    voiced = (db > db.max() + VOICED_DB) & (f0 > 61) & (f0 < 499)
    if voiced.sum() < 10:
        return {"voiced_frames": int(voiced.sum()), "f0_semitones_std": None, "energy_db_std": None}
    semis = 12 * np.log2(f0[voiced])
    return {"voiced_frames": int(voiced.sum()), "f0_semitones_std": round(float(semis.std()), 4),
            "energy_db_std": round(float(db[voiced].std()), 4)}


def prosody_compare(run, teacher_run) -> tuple[list[dict], dict]:
    run, teacher_run = Path(run), Path(teacher_run)
    meta = {json.loads(l)["id"]: (json.loads(l).get("meta") or {}) for l in (run / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    mine, theirs = _latest_ok_wavs(run), _latest_ok_wavs(teacher_run)
    rows = []
    for uid in sorted(set(mine) & set(theirs)):
        s, t = prosody_stats(_load(mine[uid])), prosody_stats(_load(theirs[uid]))
        row = {"id": uid, "category": meta.get(uid, {}).get("category"), "student": s, "teacher": t}
        for key in ("f0_semitones_std", "energy_db_std"):
            row[f"{key}_ratio"] = round(s[key] / t[key], 4) if s[key] and t[key] else None
        rows.append(row)
    by: dict[str, dict] = {}
    for cat in sorted({r["category"] or "-" for r in rows}) + ["all"]:
        part = [r for r in rows if cat == "all" or (r["category"] or "-") == cat]
        by[cat] = {"n": len(part)}
        for key in ("f0_semitones_std_ratio", "energy_db_std_ratio"):
            values = [r[key] for r in part if r[key] is not None]
            by[cat][key] = round(float(np.mean(values)), 4) if values else None
    return rows, by


def _official_embed(device: str):
    import torch
    from torchaudio.transforms import Resample  # noqa: F401  (the official preprocessing resamples; our audio is already 16 kHz)

    from d3eval.paths import layout
    from d3eval.sim import load_official_model

    official = load_official_model(layout(), device)
    if official.use_gpu:
        official.model.to(official.device)

    def embed(wave: np.ndarray):
        return official.embed_audio(torch.from_numpy(wave)[None]).detach().cpu().numpy()

    return embed


def _write(scores: Path, name: str, rows: list[dict], summary: dict) -> None:
    scores.mkdir(parents=True, exist_ok=True)
    (scores / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (scores / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.scene3_probe", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("turns")
    t.add_argument("--run", required=True, type=Path)
    t.add_argument("--device", default="cpu")
    t.add_argument("--out", type=Path, default=None, help="写到这个目录（缺省 RUN/scores）")
    p = sub.add_parser("prosody")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--teacher-run", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None, help="写到这个目录（缺省 RUN/scores）")
    args = parser.parse_args(argv)
    if args.command == "turns":
        rows, summary = speaker_turns(args.run, _official_embed(args.device))
        _write(args.out or args.run / "scores", "speaker_turns", rows, summary)
    else:
        rows, summary = prosody_compare(args.run, args.teacher_run)
        _write(args.out or args.run / "scores", "prosody", rows, summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

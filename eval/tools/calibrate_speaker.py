"""说话人检查的标定：speaker_mix、voice_drift、voice_mismatch 的软、硬阈值，和段长下限（CPU，线程 ≤ 8）。
真人录音只用 seed-tts zh（200 人）。教师输出（round-1，中、英）是第二组分布：不混进真人的 A、B，单独报。

  D:/drama3_data/envs/eval/Scripts/python.exe -X utf8 eval/tools/calibrate_speaker.py --stage embed     （段长，只跑一次）
  D:/drama3_data/envs/eval/Scripts/python.exe -X utf8 eval/tools/calibrate_speaker.py --stage all       （音色、教师、漂移、对话、汇总；不含 embed）
  每个阶段也可以单独跑：--stage voice | teacher | drift | dialogue | report。

说话人按随机种子打乱后分成两半：A 定阈值，B 留出（误报率和检出率都在 B 上报，阈值不看 B）。教师输出按参考的音色分半。
输出到 D:/drama3_data/eval/speaker-calibration/：
  embed.json      段长 1/2/3 s 的同说话人 / 异说话人 SIM（全部说话人，AUC 定段长下限）。
  voice.json      整条音色对参考的 SIM（只算语音帧拼起来的部分，静音不算）：自己的参考（同人）与随机别人的参考，A、B 各一份。
  teacher.json    教师输出的同样两项，按参考语种 zh / en 分：voice（自己的参考 / 别人的参考）与 drift（同音色两条拼接 = 干净，
                  异音色两条拼接 = 换人）。teacher-round1/ 是只读源的复制，teacher-drift/ 放拼接出来的 wav。
  drift.json      真人单角色漂移：干净（同一人两句拼接）与换人（一人一句 + 同半里另一人一句），A、B 各一份。
                  每窗记 drift_gap（参考版：整条与参考的 SIM 减窗的最低值）与 drift_window_gap（窗间落差，不依赖参考），无语音的窗跳过。
  dialogues.json  两角色对话，走真流程：写运行目录 → d3eval.score --metrics cer 出时间戳 → d3eval.speaker 分析。
                  五组：correct_A（干净，定阈值）、correct_B（干净，留出）、collapse_B（两角色是同一个人，留出）、
                  swapped_B（correct_B 的音频，参考对调，留出）、mixed_B（correct_B 的前 N 条，角色 0 的第二段换成另一人的
                  一句，留出，只用来测 gap 的检出）。--only 可以只跑其中几组并进已有的 dialogues.json。
  summary.json    候选阈值（只看 A）、在 B 上的误报率与检出率、段长下限、校准集的长度范围、margin 的分界（1 s、2 s 的短段）、
                  语种的启用判定（voice、drift 窗间落差），以及不带参考的一致性核对（候选 vs Thresholds()）。

定线规则（先定，后看数据）：
  speaker_cross：软 = A 的干净对话里 cross（不同角色段两两 SIM 均值）的 99% 分位，向上取到 0.01；硬 = 99.9% 分位。
  speaker_gap：软 = A 的干净对话里 gap 的 1% 分位，向下取到 0.01；硬 = 0.1% 分位。
  speaker_margin：软 0（某段「与其它参考的 SIM − 与自己参考的 SIM」≥ 0 即归错，定义如此）；硬 0.05（200 人的干净单段 2–3 s
                  margin 最大值 0.0497 取整，来自 embed 阶段，不是 B）。占位的 0.1 改成 0.05 时，看过 B 上归错的最小 margin
                  （0.094）：0.1 会让它只能靠 cross 检出。这一步是有意看了 B 的，所以 margin 的硬档要算进「看过留出集」的那一类。
  drift_gap：软 = A 的干净单角色 drift_gap 的 99% 分位，向上取到 0.001；硬 = 99.9% 分位。只对 zh 参考判（英文参考上它被压小）。
  drift_window_gap：软 = A 的干净单角色窗间落差的 99% 分位，向上取到 0.001；硬 = 99.9% 分位。按参考语种分阈值，启用须看 B。
  voice_sim：软 = A 的「别人的参考」voice_sim 的 95% 分位，向上取到 0.01；硬 = 50% 分位，向下取到 0.01。自己的参考那一列不用来定线。
             启用：B 上自己的参考落在软档以下的比例 ≤ 5%（误报），且别人的参考落在软档以下的比例 ≥ 90%（检出）。按参考语种分。
  段长下限：同说话人 / 异说话人 SIM 的 AUC 首次 ≥ 0.99 的段长，且那个段长上归错的比例 ≤ 2%。
同说话人的片段多半同场录制，SIM 偏乐观：阈值只能给一个起点，教师分布上要复核（README 的「说话人」一节）。
教师输出里几乎没有同音色的多条输出（round-1 每个音色多半只有一条），所以 zh 参考的干净对照只能靠真人数据。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 只用 CPU：在 import torch 之前设（同 d3eval.score）

from d3eval.badcase.thresholds import Thresholds  # noqa: E402
from d3eval.badcase.transcript import _is_pure_chinese  # noqa: E402
from d3eval.badcase.waveform import read_wav  # noqa: E402
from d3eval.paths import layout  # noqa: E402
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl  # noqa: E402
from d3eval.sim import OfficialSim, load_official_model  # noqa: E402
from d3eval.speaker.analysis import MIN_SEGMENT_S, analyze_speaker  # noqa: E402
from d3eval.speaker.cli import main as speaker_main  # noqa: E402
from d3eval.speaker.audio import read_mono  # noqa: E402
from d3eval.speaker.drift import VOICE_MIN_SPEECH_S, analyze_drift, language_of, speech_only  # noqa: E402

ZH = Path("D:/drama3_data/eval/seed-tts-eval/zh")
OUT = Path("D:/drama3_data/eval/speaker-calibration")
TEACHER_SRC = Path("D:/drama3_data/ticket06/pilot/round-1")  # 教师输出（只读源，先复制到 OUT/teacher-round1）
TEACHER = OUT / "teacher-round1"
VOICE_FP_MAX = 0.05  # 整条音色的启用条件：留出集上「自己的参考」落在 soft 档以下的比例（误报）不超过它
VOICE_TP_MIN = 0.90  # ……且「随机别的参考」落在 soft 档以下的比例（检出）不低于它；两条都满足才启用该语种
SEED = 20261127
GAP_S = 0.3  # 对话里段与段之间的静音
PCTS = (1.0, 5.0, 50.0, 95.0, 99.0, 99.9)
LENGTHS = (1.0, 2.0, 3.0)
N_CORRECT = 120  # A、B 各这么多条干净对话
N_OTHER = 60  # collapse_B、swapped_B 各这么多条
NOREF_CHECK = 20  # 不带参考的一致性核对：correct_B 的前这么多条


def _q(values, p):
    return float(np.percentile(values, p)) if len(values) else None


def _pcts(values) -> dict:
    values = [float(v) for v in values]
    if not values:
        return {"n": 0}
    out = {"n": len(values), "min": min(values), "max": max(values), "mean": float(np.mean(values))}
    for p in PCTS:
        out[f"p{p:g}"] = _q(values, p)
    return out


def _auc(pos, neg) -> float | None:
    """P(pos > neg)，平局算半个。"""
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def _ceil(x: float, step: float) -> float:
    return round(math.ceil(round(x / step, 9)) * step, 6)


def _floor(x: float, step: float) -> float:
    return round(math.floor(round(x / step, 9)) * step, 6)


def load_meta() -> dict[str, list[dict]]:
    """说话人 → 他的录音（utt、文字、wav、prompt wav 和它的文字）。每个说话人只有一条 prompt。"""
    by_spk: dict[str, list[dict]] = {}
    for line in (ZH / "meta.lst").read_text(encoding="utf-8").splitlines():
        utt, prompt_text, prompt_rel, infer_text = line.split("|")
        spk = utt.split("-")[0]
        by_spk.setdefault(spk, []).append(
            {"utt": utt, "text": infer_text, "wav": ZH / "wavs" / f"{utt}.wav",
             "prompt": ZH / prompt_rel, "prompt_text": prompt_text}
        )
    return by_spk


def _center_crop(x: np.ndarray, sr: int, seconds: float) -> np.ndarray | None:
    n = int(round(seconds * sr))
    if x.size < n:
        return None
    start = (x.size - n) // 2
    return x[start : start + n]


def _read(path) -> tuple[np.ndarray, int]:
    x, sr = read_wav(path)
    return x.astype(np.float32), sr


def stage_embed(model, speakers: list[str], by_spk: dict) -> dict:
    """段长 1/2/3 s：同说话人 / 异说话人的 SIM 分布和 AUC，干净段的 margin。只做 embedding，不用 ASR。"""
    prompt_emb, audio = {}, {}
    for spk in speakers:
        px, psr = _read(by_spk[spk][0]["prompt"])
        prompt_emb[spk] = model.embed(px, psr)
        audio[spk] = [_read(row["wav"]) for row in by_spk[spk]]
    result: dict = {"lengths": {}}
    for seconds in LENGTHS:
        same, diff, margins, within, cross = [], [], [], [], []
        for k, spk in enumerate(speakers):
            other = speakers[(k + 1) % len(speakers)]
            x0, sr = audio[spk][0]
            crop = _center_crop(x0, sr, seconds)
            if crop is None:
                continue
            emb = model.embed(crop, sr)
            s_same = OfficialSim.cosine(emb, prompt_emb[spk])
            s_diff = OfficialSim.cosine(emb, prompt_emb[other])
            same.append(s_same)
            diff.append(s_diff)
            margins.append(s_diff - s_same)
            if len(audio[spk]) > 1:
                x1, sr1 = audio[spk][1]
                crop1 = _center_crop(x1, sr1, seconds)
                if crop1 is not None:
                    within.append(OfficialSim.cosine(emb, model.embed(crop1, sr1)))
            xo, sro = audio[other][0]
            crop_o = _center_crop(xo, sro, seconds)
            if crop_o is not None:
                cross.append(OfficialSim.cosine(emb, model.embed(crop_o, sro)))
        key = f"{seconds:g}"
        result["lengths"][key] = {
            "same_sim": _pcts(same), "diff_sim": _pcts(diff), "auc": _auc(same, diff),
            "margin": _pcts(margins), "within_pair": _pcts(within), "cross_pair": _pcts(cross),
            "margin_positive_rate": float(np.mean(np.asarray(margins) > 0)) if margins else None,
        }
        print(f"[embed] {key} s: n={len(same)} auc={result['lengths'][key]['auc']}", flush=True)
    return result


def _item(scores: dict, **extra) -> dict:
    """一条漂移 / 整条音色的记录：分数里取出标定要用的几项（缺的为 None），再加上 extra（说话人、半、音色等）。"""
    keys = ("drift_gap", "drift_window_gap", "drift_n_windows", "drift_n_skipped_silent", "voice_sim")
    return {**{key: scores.get(key) for key in keys}, **extra}


def stage_drift(model, pool: list[str], by_spk: dict, out: Path) -> dict:
    """单角色漂移：干净（同一人两句，中间 GAP_S 静音）与换人（一人一句 + 同一半里另一人一句）。参考都是这个人的 prompt。
    clean_raw / switch_raw 是 drift_gap（参考版，顺序同 pool，供回归核对）；clean_items / switch_items 记每条的窗间落差等。"""
    audio = {spk: [_read(row["wav"]) for row in by_spk[spk][:2]] for spk in pool}
    clean, switch, clean_items, switch_items = [], [], [], []
    drift_dir = out / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)
    for k, spk in enumerate(pool):
        if len(audio[spk]) < 2:
            continue
        other = pool[(k + 1) % len(pool)]
        x0, sr = audio[spk][0]
        x1, _ = audio[spk][1]
        xo, _ = audio[other][0]
        gap = np.zeros(int(GAP_S * sr), np.float32)
        signals = {
            "clean": (np.concatenate([x0, gap, x1]), None, by_spk[spk][0]["text"] + by_spk[spk][1]["text"]),
            "switch": (np.concatenate([x0, gap, xo]), other, by_spk[spk][0]["text"] + by_spk[other][0]["text"]),
        }
        ref = [{"audio_path": str(by_spk[spk][0]["prompt"]), "text": "参考"}]
        for name, (signal, partner, text) in signals.items():
            path = drift_dir / f"{name}-{spk}.wav"
            sf.write(str(path), signal, sr, subtype="FLOAT")
            scores = analyze_drift(path, references=ref, embedder=model, n_roles=1, text=text)["scores"]
            item = _item(scores, spk=spk, other=partner)
            if name == "clean":
                clean_items.append(item)
                if "drift_gap" in scores:
                    clean.append(scores["drift_gap"])
            else:
                switch_items.append(item)
                if "drift_gap" in scores:
                    switch.append(scores["drift_gap"])
        if (k + 1) % 25 == 0:
            print(f"[drift] {k + 1}/{len(pool)}", flush=True)
    return {"pool": len(pool), "clean_raw": clean, "switch_raw": switch,
            "clean": _pcts(clean), "switch": _pcts(switch), "clean_items": clean_items, "switch_items": switch_items}


def stage_voice(model, pool: list[str], by_spk: dict) -> dict:
    """真人 zh 的整条音色（voice_sim 的定义：语音帧拼起来，见 drift.speech_only）：每人两条单句，
    对自己的参考（prompt）和对同一半里随机另一人的参考。"""
    rng = random.Random(SEED + 2)
    prompt_emb: dict[str, np.ndarray] = {}

    def prompt_of(spk: str) -> np.ndarray:
        if spk not in prompt_emb:
            px, psr = _read(by_spk[spk][0]["prompt"])
            prompt_emb[spk] = model.embed(px, psr)
        return prompt_emb[spk]

    items = []
    for spk in pool:
        partner = rng.choice([s for s in pool if s != spk])
        for row in by_spk[spk][:2]:
            x, sr = _read(row["wav"])
            speech = speech_only(x, sr)
            if speech.size < VOICE_MIN_SPEECH_S * sr:
                continue
            emb = model.embed(speech, sr)
            items.append({"spk": spk, "other": partner, "own": OfficialSim.cosine(emb, prompt_of(spk)),
                          "other_sim": OfficialSim.cosine(emb, prompt_of(partner))})
    return {"pool": len(pool), "items": items}


def copy_teacher() -> None:
    """教师输出只读：先复制到 OUT/teacher-round1 再用（requests、results、wavs）。"""
    TEACHER.mkdir(parents=True, exist_ok=True)
    for name in ("requests.jsonl", "results.jsonl"):
        shutil.copy2(TEACHER_SRC / name, TEACHER / name)
    shutil.copytree(TEACHER_SRC / "wavs", TEACHER / "wavs", dirs_exist_ok=True)


def load_teacher() -> list[dict]:
    """教师输出：单角色、参考只有一条且带文字、生成成功。语种按参考的文字（zh / en；混合或无字的不算）。"""
    requests = {r["id"]: r for r in read_jsonl(TEACHER / "requests.jsonl")}
    results = {r["id"]: r for r in read_jsonl(TEACHER / "results.jsonl")}
    items = []
    for rid, req in requests.items():
        res = results.get(rid)
        refs = req.get("references") or []
        if res is None or res.get("status") != "ok" or len(refs) != 1 or "<|speaker:" in (req.get("text") or ""):
            continue
        lang = language_of(refs[0].get("text"))
        if lang is None:
            continue
        items.append({"id": rid, "wav": TEACHER / res["wav"], "text": req["text"], "voice": refs[0]["audio_path"],
                      "ref_text": refs[0]["text"], "lang": lang})
    return items


def _pair_wav(first: dict, second: dict, dest: Path) -> Path:
    x0, sr = read_mono(first["wav"])
    x1, sr1 = read_mono(second["wav"])
    if sr != sr1:
        raise ValueError(f"sample rates differ: {first['id']} {sr} vs {second['id']} {sr1}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), np.concatenate([x0, np.zeros(int(GAP_S * sr), np.float32), x1]), sr, subtype="FLOAT")
    return dest


def stage_teacher(model, out: Path) -> dict:
    """教师输出（preset round-1，单角色），按参考语种分开。
    漂移：干净 = 同一参考音色的相邻两条（中间 GAP_S 静音）；换人 = 一条与一条别的参考音色的输出。
    整条音色：每条对自己的参考，与同语种随机别的参考。参考音色按种子分 A、B 两半（同一音色只在一半里）。"""
    items = load_teacher()
    rng = random.Random(SEED + 3)
    result: dict = {"n_items": len(items), "languages": {}}
    ref_emb: dict[str, np.ndarray] = {}

    def voice_of(path: str) -> np.ndarray:
        if path not in ref_emb:
            rx, rsr = read_mono(path)
            ref_emb[path] = model.embed(rx, rsr)
        return ref_emb[path]

    for lang in ("zh", "en"):
        group = [i for i in items if i["lang"] == lang]
        voices = sorted({i["voice"] for i in group})
        rng.shuffle(voices)
        half = {voice: ("A" if k < len(voices) // 2 else "B") for k, voice in enumerate(voices)}
        by_voice: dict[str, list] = {}
        for i in group:
            by_voice.setdefault(i["voice"], []).append(i)
        clips = []
        for voice, rows in sorted(by_voice.items()):
            for first, second in zip(rows, rows[1:]):
                clips.append(("clean", first, second))
        for i in group:
            others = [j for j in group if j["voice"] != i["voice"]]
            if others:
                clips.append(("switch", i, rng.choice(others)))
        drift_rows = []
        for kind, first, second in clips:
            path = _pair_wav(first, second, out / "teacher-drift" / lang / f"{kind}-{first['id']}-{second['id']}.wav")
            ref = [{"audio_path": first["voice"], "text": first["ref_text"]}]
            scores = analyze_drift(path, references=ref, embedder=model, n_roles=1,
                                   text=first["text"] + second["text"])["scores"]
            drift_rows.append(_item(scores, kind=kind, half=half[first["voice"]], voice=first["voice"]))
        voice_rows = []
        for i in group:
            x, sr = read_mono(i["wav"])
            speech = speech_only(x, sr)
            partners = [j["voice"] for j in group if j["voice"] != i["voice"]]
            if speech.size < VOICE_MIN_SPEECH_S * sr or not partners:
                continue
            emb = model.embed(speech, sr)
            partner = rng.choice(partners)
            voice_rows.append({"id": i["id"], "half": half[i["voice"]], "voice": i["voice"],
                               "own": OfficialSim.cosine(emb, voice_of(i["voice"])),
                               "other": OfficialSim.cosine(emb, voice_of(partner))})
        result["languages"][lang] = {"n_outputs": len(group), "n_voices": len(voices), "drift": drift_rows,
                                     "voice": voice_rows}
        print(f"[teacher] {lang}: {len(group)} outputs, {len(drift_rows)} drift clips, {len(voice_rows)} voice rows",
              flush=True)
    return result


def _eligible(speakers: list[str], by_spk: dict) -> list[str]:
    return [s for s in speakers if len(by_spk[s]) >= 2 and all(_is_pure_chinese(r["text"]) for r in by_spk[s][:2])]


def _build_groups(pool_a, pool_b, by_spk, n_correct, n_other) -> dict[str, list]:
    """四组对话的 (parts, refs)。parts：[(角色号, 录音行, 声音的说话人)]；refs：[(角色号, 参考的说话人)]。"""
    rng = random.Random(SEED + 1)
    elig_a, elig_b = _eligible(pool_a, by_spk), _eligible(pool_b, by_spk)
    groups: dict[str, list] = {"correct_A": [], "correct_B": [], "collapse_B": []}
    for name, elig in (("correct_A", elig_a), ("correct_B", elig_b)):
        for _ in range(n_correct):
            s, t = rng.sample(elig, 2)
            s0, s1 = by_spk[s][0], by_spk[s][1]
            # 角色 0 两段（同一人两句，给同角色的两两 SIM）+ 角色 1 一段；参考各对各的人
            groups[name].append(([(0, s0, s), (0, s1, s), (1, by_spk[t][0], t)], [(0, s), (1, t)]))
    for _ in range(n_other):
        s, t = rng.sample(elig_b, 2)
        s0, s1 = by_spk[s][0], by_spk[s][1]
        # 两个角色是同一个人，角色 1 的参考却是另一个人：应当判为归错 / 音色塌缩
        groups["collapse_B"].append(([(0, s0, s), (1, s1, s)], [(0, s), (1, t)]))
    groups["swapped_B"] = []
    groups["mixed_B"] = []
    for parts, refs in groups["correct_B"][:n_other]:
        (_, s), (_, t) = refs
        groups["swapped_B"].append((parts, [(0, t), (1, s)]))  # 同样的音频，参考对调
        # 部分混入：角色 0 的第二段换成 t 的第二句（角色 0 里混进了角色 1 的人）。只用来测 gap 的检出，不消耗随机数
        groups["mixed_B"].append(([parts[0], (0, by_spk[t][1], t), parts[2]], refs))
    return groups


def _dialogue(parts, refs, by_spk, run: RunDir, rid: str) -> dict:
    """写出这条对话的 wav，返回请求行（text 带角色标签，meta.cer_text 不带，参考的 text 带角色标签）。"""
    pieces, text_parts, sr = [], [], 24000
    for index, (role, row, _spk) in enumerate(parts):
        x, sr = _read(row["wav"])
        if index:
            pieces.append(np.zeros(int(GAP_S * sr), np.float32))
        pieces.append(x)
        text_parts.append(f"<|speaker:{role}|>{row['text']}")
    path = run.wav_path(rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.concatenate(pieces), sr, subtype="FLOAT")
    cer_text = "".join(row["text"] for _, row, _ in parts)
    text_refs = [{"audio_path": str(by_spk[spk][0]["prompt"]),
                  "text": f"<|speaker:{role}|> {by_spk[spk][0]['prompt_text']}"} for role, spk in refs]
    return {"id": rid, "text": "".join(text_parts), "references": text_refs, "previous_takes": [], "sampling": {},
            "meta": {"dataset": "calib-speaker", "ability": "multi_speaker", "ref_source": "zh",
                     "cer_text": cer_text, "segments": [{"speaker": r, "text": row["text"]} for r, row, _ in parts]}}


def _collect(records: list[dict]) -> dict:
    analysed = [r for r in records if r["status"] == "analyzed"]
    items = [{"id": r["id"], "margin": r["scores"].get("spk_seg_margin"), "cross": r["scores"].get("spk_cross_mean"),
              "gap": r["scores"].get("spk_gap"), "units_n": r["scores"].get("spk_units_n"),
              "units_correct": r["scores"].get("spk_units_correct")} for r in analysed]
    units_n = sum(int(i["units_n"] or 0) for i in items)
    units_ok = sum(int(i["units_correct"] or 0) for i in items)
    return {
        "n_records": len(records), "n_analyzed": len(analysed),
        "n_incomplete": sum(1 for r in records if r["status"] == "incomplete"),
        "n_not_generated": sum(1 for r in records if r["status"] == "not_generated"),
        "incomplete_reasons": sorted({i["reason"][:80] for r in records for i in r["incomplete"]})[:5],
        "unit_accuracy": units_ok / units_n if units_n else None,
        "items": items,
    }


def _noref_check(run: RunDir, records: list[dict], rows: list[dict], model) -> dict:
    """同一批音频去掉参考再跑：cross 和 gap 不依赖参考，应与带参考时逐条相同（核对无参考的代码路径）。"""
    cer = {row["id"]: row for row in read_jsonl(run.scores_dir / "cer.jsonl")}
    with_ref = {r["id"]: r["scores"] for r in records if r["status"] == "analyzed"}
    diff_cross, diff_gap = [], []
    for request in rows:
        out = analyze_speaker(run.wav_path(request["id"]), text=request["text"], references=[],
                              asr=cer.get(request["id"]), embedder=model)
        ref_scores = with_ref.get(request["id"])
        if ref_scores is None or "spk_cross_mean" not in out["scores"]:
            continue
        diff_cross.append(abs(out["scores"]["spk_cross_mean"] - ref_scores["spk_cross_mean"]))
        if "spk_gap" in out["scores"] and "spk_gap" in ref_scores:
            diff_gap.append(abs(out["scores"]["spk_gap"] - ref_scores["spk_gap"]))
    return {"n": len(diff_cross), "max_abs_diff_cross": max(diff_cross, default=None),
            "max_abs_diff_gap": max(diff_gap, default=None)}


def stage_dialogues(groups: dict[str, list], by_spk: dict, out: Path, model) -> dict:
    """每组两角色对话。走真流程：写运行目录 → score（cer，出时间戳）→ speaker 分析。"""
    result: dict = {}
    for name, items in groups.items():
        run = RunDir(out / "runs" / name)
        shutil.rmtree(run.path, ignore_errors=True)  # 旧的结果不留：ASR 行和请求都从头写
        rows = []
        for index, (parts, refs) in enumerate(items):
            rid = f"{name}-{index:03d}"
            rows.append(_dialogue(parts, refs, by_spk, run, rid))
            append_jsonl(run.results_path, {"id": rid, "status": "ok", "wav": run.wav_relpath(rid),
                                            "finish_reason": None, "error_kind": None, "attempts": 1, "error": None})
        run.requests_path.unlink(missing_ok=True)
        for row in rows:
            append_jsonl(run.requests_path, row)
        run.write_run({"backend": "GroundTruth", "dataset": "calib-speaker"})
        subprocess.run([sys.executable, "-X", "utf8", "-m", "d3eval.score", str(run.path), "--metrics", "cer",
                        "--device", "cpu", "--threads", "8"], check=True, cwd=str(Path(__file__).resolve().parents[1]))
        speaker_main([str(run.path), "--threads", "8"])
        records = read_jsonl(run.scores_dir / "speaker.jsonl")
        result[name] = _collect(records)
        if name == "correct_B":
            result[name]["noref_check"] = _noref_check(run, records, rows[:NOREF_CHECK], model)
        print(f"[dialogue] {name}: {result[name]['n_analyzed']} analysed of {len(items)}", flush=True)
    return result


def _candidates(a_items: list[dict], drift_a: dict, embed: dict) -> dict:
    """阈值只看 A 半：干净对话和干净单角色漂移的分位（定线规则见模块文档）。
    margin 的硬档来自 embed 阶段：干净单段（2–3 s）margin 的最大值，向上取到 0.01（与 Thresholds 里的值由测试核对）。"""
    cross = [i["cross"] for i in a_items if i["cross"] is not None]
    gap = [i["gap"] for i in a_items if i["gap"] is not None]
    drift = drift_a["clean_raw"]
    margin_max = max(embed["lengths"][k]["margin"]["max"] for k in ("2", "3"))
    return {
        "speaker_margin_soft": 0.0,
        "speaker_margin_hard": _ceil(margin_max, 0.01),
        "speaker_cross_soft": _ceil(_q(cross, 99), 0.01),
        "speaker_cross_hard": _ceil(_q(cross, 99.9), 0.01),
        "speaker_gap_soft": _floor(_q(gap, 1), 0.01),
        "speaker_gap_hard": _floor(_q(gap, 0.1), 0.01),
        "drift_soft": _ceil(_q(drift, 99), 0.001),
        "drift_hard": _ceil(_q(drift, 99.9), 0.001),
    }


def _flag(item: dict, tier: str, cand: dict, margin: bool = True) -> bool:
    """与 badcase 的 speaker_mix 同一判法：三项里任一项达到这一档即标（margin、cross 是 ≥，gap 是 ≤）。
    margin=False：无参考的情形，没有 margin 这一项。"""
    if margin and item["margin"] is not None and item["margin"] >= cand[f"speaker_margin_{tier}"]:
        return True
    if item["cross"] is not None and item["cross"] >= cand[f"speaker_cross_{tier}"]:
        return True
    return item["gap"] is not None and item["gap"] <= cand[f"speaker_gap_{tier}"]


def _rate(hit: int, den: int) -> dict:
    return {"hit": hit, "den": den, "rate": (hit / den) if den else None}


def _mix_tiers(items: list[dict], cand: dict) -> dict:
    out = {tier: _rate(sum(_flag(i, tier, cand) for i in items), len(items)) for tier in ("soft", "hard")}
    out["by_term_soft"] = {
        "margin": sum(1 for i in items if i["margin"] is not None and i["margin"] >= cand["speaker_margin_soft"]),
        "cross": sum(1 for i in items if i["cross"] is not None and i["cross"] >= cand["speaker_cross_soft"]),
        "gap": sum(1 for i in items if i["gap"] is not None and i["gap"] <= cand["speaker_gap_soft"]),
    }
    # 无参考时的检出：只有 cross 和 gap 两项（它们不依赖参考，核对见 noref_check）
    out["noref"] = {tier: _rate(sum(_flag(i, tier, cand, margin=False) for i in items), len(items))
                    for tier in ("soft", "hard")}
    return out


def _drift_tiers(values: list[float], cand: dict) -> dict:
    return {tier: _rate(sum(v >= cand[f"drift_{tier}"] for v in values), len(values)) for tier in ("soft", "hard")}


def _pools(by_spk: dict, n: int) -> tuple[list[str], list[str]]:
    """说话人打乱后取前 n 个，分成 A、B 两半（固定种子）。"""
    speakers = sorted(by_spk)
    random.Random(SEED).shuffle(speakers)
    speakers = speakers[:n]
    half = len(speakers) // 2
    return speakers[:half], speakers[half:]


def _margin_band(dialogues: dict, embed: dict) -> dict:
    """margin 的硬档落在干净样本与归错样本之间：干净的最大值（对话、单段）与归错的最小值。"""
    clean = [i["margin"] for name in ("correct_A", "correct_B") for i in dialogues[name]["items"] if i["margin"] is not None]
    wrong = [i["margin"] for name in ("collapse_B", "swapped_B") for i in dialogues[name]["items"] if i["margin"] is not None]
    return {
        "clean_dialogue_max": max(clean), "clean_dialogue_p99": _q(clean, 99),
        "clean_single_crop_max_2_3s": max(embed["lengths"][k]["margin"]["max"] for k in ("2", "3")),
        "misattributed_dialogue_min": min(wrong),
    }


def _scope(out: Path, by_spk: dict, pool_a: list[str], pool_b: list[str]) -> dict:
    """校准集的长度范围，读的是文件时长（含首尾静音，语音跨度略短）。段是整句，单角色的窗数同 drift.window_bounds。"""
    utt = [sf.info(str(row["wav"])).duration for spk in pool_a + pool_b for row in by_spk[spk][:2]]
    clips = [sf.info(str(p)).duration for p in sorted((out / "drift").glob("*.wav"))]
    windows = [max(1, round(t / 4.0)) for t in clips]  # n = max(1, round(总长 / DRIFT_TARGET_S))，DRIFT_TARGET_S = 4 s
    return {
        "segment_s": {"n": len(utt), "min": min(utt), "p5": _q(utt, 5), "p50": _q(utt, 50), "p95": _q(utt, 95),
                      "max": max(utt), "share_below_min_segment": sum(1 for d in utt if d < MIN_SEGMENT_S) / len(utt)},
        "drift_clip_s": {"n": len(clips), "min": min(clips), "max": max(clips)},
        "drift_windows": {"min": min(windows), "max": max(windows), "counts": dict(sorted(Counter(windows).items()))},
    }


def _ge_rate(values: list[float], thr: float) -> dict:
    """漂移类：值 ≥ 门槛即标（落差越大越可疑）。"""
    return _rate(sum(v >= thr for v in values), len(values))


def _le_rate(values: list[float], thr: float) -> dict:
    """音色类：值 ≤ 门槛即标（相似度越低越可疑）。"""
    return _rate(sum(v <= thr for v in values), len(values))


def _window_dists(drift: dict, teacher: dict) -> dict:
    """窗间落差的分布：真人 zh；教师按参考语种（zh、en）分开。每个分布都有 A、B 两半的干净与换人。"""
    dists = {"real_zh": {half: {"clean": drift[half]["clean_items"], "switch": drift[half]["switch_items"]}
                         for half in ("A", "B")}}
    for lang in ("zh", "en"):
        rows = teacher["languages"][lang]["drift"]
        dists[f"teacher_{lang}"] = {half: {kind: [r for r in rows if r["half"] == half and r["kind"] == kind]
                                           for kind in ("clean", "switch")} for half in ("A", "B")}
    return dists


def _window_section(drift: dict, teacher: dict) -> dict:
    """drift_window_gap：阈值只看 A 的干净（软 = p99，硬 = p99.9，向上取到 0.001）；B 上报检出（换人）、误报（干净），
    误报按窗数分列（窗越多，最低值越容易被压低）。另报一个共用的软门槛（三个分布里最大的软门槛）。"""
    out: dict = {"defined_by": "A clean p99 / p99.9", "dists": {}}
    cands = {}
    for name, halves in _window_dists(drift, teacher).items():
        a_clean = [r["drift_window_gap"] for r in halves["A"]["clean"] if r["drift_window_gap"] is not None]
        soft, hard = _ceil(_q(a_clean, 99), 0.001), _ceil(_q(a_clean, 99.9), 0.001)
        cands[name] = soft
        b_clean = [r for r in halves["B"]["clean"] if r["drift_window_gap"] is not None]
        b_switch = [r["drift_window_gap"] for r in halves["B"]["switch"] if r["drift_window_gap"] is not None]
        fpr_by_n = {}
        for n in sorted({r["drift_n_windows"] for r in b_clean}):
            vals = [r["drift_window_gap"] for r in b_clean if r["drift_n_windows"] == n]
            fpr_by_n[str(int(n))] = _ge_rate(vals, soft)
        out["dists"][name] = {
            "n": {"A_clean": len(a_clean), "B_clean": len(b_clean), "B_switch": len(b_switch)},
            "soft": soft, "hard": hard,
            "soft_B": {"fpr": _ge_rate([r["drift_window_gap"] for r in b_clean], soft), "tpr": _ge_rate(b_switch, soft)},
            "hard_B": {"fpr": _ge_rate([r["drift_window_gap"] for r in b_clean], hard), "tpr": _ge_rate(b_switch, hard)},
            "soft_B_fpr_by_n_windows": fpr_by_n,
        }
    shared = max(cands.values())
    out["shared_soft"] = shared
    out["shared_soft_B"] = {}
    for name, halves in _window_dists(drift, teacher).items():
        b_clean = [r["drift_window_gap"] for r in halves["B"]["clean"] if r["drift_window_gap"] is not None]
        b_switch = [r["drift_window_gap"] for r in halves["B"]["switch"] if r["drift_window_gap"] is not None]
        out["shared_soft_B"][name] = {"fpr": _ge_rate(b_clean, shared), "tpr": _ge_rate(b_switch, shared)}
    return out


def _voice_dists(voice: dict, teacher: dict) -> dict:
    """整条音色的分布：真人 zh（prompt）；教师按参考语种。每个分布的每一半：自己的参考、随机别的参考两列。"""
    dists = {"real_zh": {half: {"own": [i["own"] for i in voice[half]["items"]],
                                "other": [i["other_sim"] for i in voice[half]["items"]]} for half in ("A", "B")}}
    for lang in ("zh", "en"):
        rows = teacher["languages"][lang]["voice"]
        dists[f"teacher_{lang}"] = {half: {"own": [r["own"] for r in rows if r["half"] == half],
                                           "other": [r["other"] for r in rows if r["half"] == half]}
                                    for half in ("A", "B")}
    return dists


def _voice_section(voice: dict, teacher: dict) -> dict:
    """voice_mismatch：阈值由「随机别的参考」（mismatch 的分布）的 A 半定：软 = p95（向上取到 0.01），硬 = p50（向下取到 0.01）。
    自己的参考那一列里混着要抓的失败，不用它定线。B 上报：检出 = 别的参考 ≤ 软门槛，误报 = 自己的参考 ≤ 软门槛。
    启用：B 上误报 ≤ VOICE_FP_MAX 且检出 ≥ VOICE_TP_MIN。real_zh 定中文参考，teacher_en 定英文参考；teacher_zh 只作对照。"""
    out: dict = {"rule": {"soft": "p95 of other_A (ceil 0.01)", "hard": "p50 of other_A (floor 0.01)",
                          "enable": f"B: fpr <= {VOICE_FP_MAX} and tpr >= {VOICE_TP_MIN}"}, "dists": {}}
    for name, halves in _voice_dists(voice, teacher).items():
        other_a, own_a = halves["A"]["other"], halves["A"]["own"]
        other_b, own_b = halves["B"]["other"], halves["B"]["own"]
        soft, hard = _ceil(_q(other_a, 95), 0.01), _floor(_q(other_a, 50), 0.01)
        enable = bool(own_b) and _le_rate(own_b, soft)["rate"] <= VOICE_FP_MAX and _le_rate(other_b, soft)["rate"] >= VOICE_TP_MIN
        out["dists"][name] = {
            "n": {"A_own": len(own_a), "A_other": len(other_a), "B_own": len(own_b), "B_other": len(other_b)},
            "auc_own_vs_other_A": _auc(own_a, other_a), "auc_own_vs_other_B": _auc(own_b, other_b),
            "soft": soft, "hard": hard,
            "soft_B": {"fpr": _le_rate(own_b, soft), "tpr": _le_rate(other_b, soft)},
            "hard_B": {"fpr": _le_rate(own_b, hard), "tpr": _le_rate(other_b, hard)},
            "fpr_A_in_sample": _le_rate(own_a, soft),
            "enable": enable,
        }
    return out


def _margin_only_section(embed: dict) -> dict:
    """1–2 s 的探针（同角色短段合计，只按 margin 判）：干净单段的 margin 落在 ≥0 与 ≥0.05 的比例。它的阈值来自 ≥2 s 的标定，这里照实报。"""
    out = {}
    for key in ("1", "2"):
        raw = embed["margin_raw"][key]
        out[f"{key}s"] = {"n": len(raw), "margin_ge_0": _rate(sum(v >= 0 for v in raw), len(raw)),
                          "margin_ge_hard": _rate(sum(v >= 0.05 for v in raw), len(raw))}
    return out


def _shipped_consistency(cand: dict) -> dict:
    """候选阈值与代码里发布的值逐项核对：summary.json 不能和 Thresholds 脱节（margin 硬档的老问题就是这样来的）。"""
    shipped = Thresholds()
    return {key: {"candidate": value, "shipped": getattr(shipped, key), "match": value == getattr(shipped, key)}
            for key, value in cand.items()}


def _report(out: Path) -> dict:
    embed = json.loads((out / "embed.json").read_text(encoding="utf-8"))
    drift = json.loads((out / "drift.json").read_text(encoding="utf-8"))
    dialogues = json.loads((out / "dialogues.json").read_text(encoding="utf-8"))
    voice = json.loads((out / "voice.json").read_text(encoding="utf-8"))
    teacher = json.loads((out / "teacher.json").read_text(encoding="utf-8"))
    cand = _candidates(dialogues["correct_A"]["items"], drift["A"], embed)
    lengths, floor = {}, None
    for key in sorted(embed["lengths"], key=float):
        entry = embed["lengths"][key]
        lengths[key] = {"n": entry["same_sim"]["n"], "auc": entry["auc"],
                        "margin_positive_rate": entry["margin_positive_rate"],
                        "same_sim_p1": entry["same_sim"].get("p1"), "diff_sim_p99": entry["diff_sim"].get("p99")}
        if floor is None and entry["auc"] is not None and entry["auc"] >= 0.99 and (entry["margin_positive_rate"] or 0.0) <= 0.02:
            floor = float(key)
    by_spk = load_meta()
    pool_a, pool_b = _pools(by_spk, drift["A"]["pool"] + drift["B"]["pool"])
    return {
        "seed": SEED,
        "scope": _scope(out, by_spk, pool_a, pool_b),
        "margin_band": _margin_band(dialogues, embed),
        "segment_floor_s": floor,
        "lengths": lengths,
        "candidates_from_A": cand,
        "held_out_B": {
            "speaker_mix": {name: _mix_tiers(dialogues[name]["items"], cand)
                            for name in ("correct_B", "collapse_B", "swapped_B", "mixed_B")},
            "voice_drift": {
                "clean_B": _drift_tiers(drift["B"]["clean_raw"], cand),
                "switch_B": _drift_tiers(drift["B"]["switch_raw"], cand),
            },
        },
        "in_sample_A": {
            "speaker_mix_correct_A": _mix_tiers(dialogues["correct_A"]["items"], cand),
            "voice_drift_clean_A": _drift_tiers(drift["A"]["clean_raw"], cand),
            "voice_drift_switch_A": _drift_tiers(drift["A"]["switch_raw"], cand),
        },
        "n": {"pool_A": drift["A"]["pool"], "pool_B": drift["B"]["pool"],
              "correct_A": dialogues["correct_A"]["n_analyzed"], "correct_B": dialogues["correct_B"]["n_analyzed"],
              "collapse_B": dialogues["collapse_B"]["n_analyzed"], "swapped_B": dialogues["swapped_B"]["n_analyzed"],
              "drift_clean_B": len(drift["B"]["clean_raw"]), "drift_switch_B": len(drift["B"]["switch_raw"])},
        "unit_accuracy": {name: dialogues[name]["unit_accuracy"]
                          for name in ("correct_A", "correct_B", "collapse_B", "swapped_B", "mixed_B")},
        "noref_check": dialogues["correct_B"].get("noref_check"),
        "drift_window": _window_section(drift, teacher),
        "voice": _voice_section(voice, teacher),
        "margin_only_probes": _margin_only_section(embed),
        "shipped_consistency": _shipped_consistency(cand),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("embed", "drift", "voice", "teacher", "dialogue", "report", "all"), default="all")
    parser.add_argument("--speakers", type=int, default=200)
    parser.add_argument("--correct", type=int, default=N_CORRECT)
    parser.add_argument("--other", type=int, default=N_OTHER)
    parser.add_argument("--only", default="", help="逗号分隔的对话组名：只跑这些，结果并进已有的 dialogues.json")
    args = parser.parse_args(argv)

    lay = layout()
    os.environ.update(lay.cache_env())  # 缓存和临时目录都在 O 盘
    OUT.mkdir(parents=True, exist_ok=True)
    by_spk = load_meta()
    pool_a, pool_b = _pools(by_spk, args.speakers)
    speakers = pool_a + pool_b

    model = None
    if args.stage in ("embed", "drift", "voice", "teacher", "dialogue", "all"):
        model = load_official_model(lay, device="cpu", threads=8, log=print)
    if args.stage == "embed":
        (OUT / "embed.json").write_text(json.dumps(stage_embed(model, speakers, by_spk), ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    if args.stage in ("drift", "all"):
        drift = {"A": stage_drift(model, pool_a, by_spk, OUT), "B": stage_drift(model, pool_b, by_spk, OUT)}
        (OUT / "drift.json").write_text(json.dumps(drift, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.stage in ("voice", "all"):
        voice = {"A": stage_voice(model, pool_a, by_spk), "B": stage_voice(model, pool_b, by_spk)}
        (OUT / "voice.json").write_text(json.dumps(voice, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.stage in ("teacher", "all"):
        copy_teacher()
        (OUT / "teacher.json").write_text(json.dumps(stage_teacher(model, OUT), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    if args.stage in ("dialogue", "all"):
        groups = _build_groups(pool_a, pool_b, by_spk, args.correct, args.other)
        path = OUT / "dialogues.json"
        if args.only:
            wanted = [name for name in args.only.split(",") if name]
            unknown = sorted(set(wanted) - set(groups))
            if unknown:
                parser.error(f"unknown groups {unknown}; known: {sorted(groups)}")
            dialogues = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            dialogues.update(stage_dialogues({name: groups[name] for name in wanted}, by_spk, OUT, model))
        else:
            dialogues = stage_dialogues(groups, by_spk, OUT, model)
        path.write_text(json.dumps(dialogues, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.stage in ("report", "all"):
        report = _report(OUT)
        (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"segment_floor_s": report["segment_floor_s"], "candidates_from_A": report["candidates_from_A"],
                          "held_out_B": report["held_out_B"], "n": report["n"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

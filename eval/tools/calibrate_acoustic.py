"""声学检测器的阈值标定（工单 13c）。只在 refqc 环境跑（CPU，线程 ≤ 8）。

  D:/drama3_data/envs/refqc/Scripts/python.exe -X utf8 eval/tools/calibrate_acoustic.py

输出到 D:/drama3_data/eval/acoustic-calibration/：
  clean_zh.jsonl   真人中文录音（seed-tts-eval zh，固定种子抽 300 条）的分数
  en_prompt.jsonl  英文 prompt-wavs（众包录音，只作语种对照，不进干净分位）
  synth.jsonl      base 条真人录音加人工混响 / 噪声后的分数，含参数和 RIR 的真 C50
  summary.json     各分数在干净录音上的分位、合成样本的单调性和检出率、候选阈值

定线规则（先定，后看数据）：软档 = 干净录音上的 1% 分位（约 1% 的真人录音会被标）；
硬档 = 0.1% 分位。Myrtle 不参与定线，它的分数在 qc_references.py 里才看。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d3eval.badcase.acoustic import AcousticScorer  # noqa: E402
from d3eval.badcase.synthetic import add_noise, add_reverb, rir_c50_db, rir_exponential, safe_scale  # noqa: E402

ZH_DIR = Path("D:/drama3_data/eval/seed-tts-eval/zh/wavs")
EN_DIR = Path("D:/drama3_data/eval/seed-tts-eval/en/prompt-wavs")
OUT = Path("D:/drama3_data/eval/acoustic-calibration")
SR = 16000
N_CLEAN = 300
SEED_CLEAN = 20261127
N_BASE = 30
METRICS = ("c50_mean_db", "c50_min_db", "snr_db", "dnsmos_bak", "dnsmos_sig", "dnsmos_ovrl", "speech_s")
PCTS = (0.0, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 99.0, 100.0)
# 合成条件：(名字, 混响 RT60, DRR, 噪声颜色, SNR)。每个条件作用在 N_BASE 条真人录音上
CONDITIONS = (
    ("reverb_rt60_0.3", 0.3, 10.0, None, None),
    ("reverb_rt60_0.5", 0.5, 10.0, None, None),
    ("reverb_rt60_0.8", 0.8, 10.0, None, None),
    ("reverb_rt60_1.2", 1.2, 10.0, None, None),
    ("reverb_rt60_1.5", 1.5, 10.0, None, None),
    ("reverb_drr_20", 0.8, 20.0, None, None),
    ("reverb_drr_5", 0.8, 5.0, None, None),
    ("reverb_drr_0", 0.8, 0.0, None, None),
    ("noise_white_30", None, None, "white", 30.0),
    ("noise_white_20", None, None, "white", 20.0),
    ("noise_white_10", None, None, "white", 10.0),
    ("noise_white_5", None, None, "white", 5.0),
    ("noise_pink_20", None, None, "pink", 20.0),
    ("noise_pink_10", None, None, "pink", 10.0),
)


def quantiles(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return None
    qs = np.percentile(arr, PCTS)
    return {"n": int(arr.size), **{f"p{p:g}": float(q) for p, q in zip(PCTS, qs)}}


def load_clip(path: Path):
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x[:, 0], int(sr)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scorer = AcousticScorer()  # 不可用就直接失败：标定没有检测器就没有意义
    zh_files = sorted(os.listdir(ZH_DIR))
    rng = np.random.default_rng(SEED_CLEAN)
    picked = [zh_files[i] for i in sorted(rng.choice(len(zh_files), size=N_CLEAN, replace=False))]
    print(f"zh wavs: {len(zh_files)}, sampled {len(picked)}", flush=True)

    clean_rows = []
    clips = {}
    with open(OUT / "clean_zh.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, name in enumerate(picked):
            x, sr = load_clip(ZH_DIR / name)
            clips[name] = (x, sr)
            row = {"set": "clean_zh", "file": name, "duration_s": len(x) / sr, **scorer.score_signal(x, sr)}
            clean_rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"clean {i + 1}/{len(picked)}", flush=True)

    en_rows = []
    en_files = sorted(os.listdir(EN_DIR))
    with open(OUT / "en_prompt.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for name in en_files:
            x, sr = load_clip(EN_DIR / name)
            row = {"set": "en_prompt", "file": name, "duration_s": len(x) / sr, **scorer.score_signal(x, sr)}
            en_rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    bases = picked[:N_BASE]
    synth_rows = []
    with open(OUT / "synth.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for cond, rt60, drr, color, snr in CONDITIONS:
            for bi, name in enumerate(bases):
                x, sr = clips[name]
                if rt60 is not None:
                    y = add_reverb(x, rt60_s=rt60, drr_db=drr, sr=sr, seed=bi)
                    true_c50 = rir_c50_db(rir_exponential(rt60, drr_db=drr, sr=sr, seed=bi), sr)
                    params = {"rt60_s": rt60, "drr_db": drr}
                else:
                    y = add_noise(x, snr_db=snr, color=color, sr=sr, seed=bi)
                    true_c50 = None
                    params = {"color": color, "snr_db": snr}
                row = {
                    "set": "synth",
                    "cond": cond,
                    "base": name,
                    "params": params,
                    "true_c50_db": true_c50,
                    **scorer.score_signal(safe_scale(y), sr),
                }
                synth_rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"synth {cond} done", flush=True)

    summary = {
        "n_clean": len(clean_rows),
        "clean_quantiles": {m: quantiles([r[m] for r in clean_rows]) for m in METRICS},
        "en_prompt_quantiles": {m: quantiles([r[m] for r in en_rows]) for m in METRICS},
        "synth": {},
        "candidate_thresholds": {
            "reverb_c50_soft_db": quantiles([r["c50_mean_db"] for r in clean_rows])["p1"],
            "reverb_c50_hard_db": quantiles([r["c50_mean_db"] for r in clean_rows])["p0.1"],
            "noise_snr_soft_db": quantiles([r["snr_db"] for r in clean_rows])["p1"],
            "noise_snr_hard_db": quantiles([r["snr_db"] for r in clean_rows])["p0.1"],
            "noise_bak_soft": quantiles([r["dnsmos_bak"] for r in clean_rows])["p1"],
            "noise_bak_hard": quantiles([r["dnsmos_bak"] for r in clean_rows])["p0.1"],
        },
    }
    for cond, *_ in CONDITIONS:
        rows = [r for r in synth_rows if r["cond"] == cond]
        med = lambda key: float(np.median([r[key] for r in rows if r[key] is not None]))  # noqa: E731
        entry = {
            "n": len(rows),
            "median_c50_mean_db": med("c50_mean_db"),
            "median_c50_min_db": med("c50_min_db"),
            "median_snr_db": med("snr_db"),
            "median_dnsmos_bak": med("dnsmos_bak"),
        }
        if rows[0]["true_c50_db"] is not None:
            entry["median_true_c50_db"] = float(np.median([r["true_c50_db"] for r in rows]))
        summary["synth"][cond] = entry
    ct = summary["candidate_thresholds"]
    for cond, *_ in CONDITIONS:
        rows = [r for r in synth_rows if r["cond"] == cond]
        summary["synth"][cond]["rate_reverb_soft"] = float(np.mean([r["c50_mean_db"] <= ct["reverb_c50_soft_db"] for r in rows]))
        summary["synth"][cond]["rate_noise_soft"] = float(np.mean(
            [r["snr_db"] <= ct["noise_snr_soft_db"] or r["dnsmos_bak"] <= ct["noise_bak_soft"] for r in rows]
        ))
    clean_flag_reverb = float(np.mean([r["c50_mean_db"] <= ct["reverb_c50_soft_db"] for r in clean_rows]))
    clean_flag_noise = float(np.mean([
        r["snr_db"] <= ct["noise_snr_soft_db"] or r["dnsmos_bak"] <= ct["noise_bak_soft"] for r in clean_rows
    ]))
    summary["clean_flag_rate_soft"] = {"reverb": clean_flag_reverb, "noise": clean_flag_noise}
    rt = [summary["synth"][f"reverb_rt60_{v}"]["median_c50_mean_db"] for v in ("0.3", "0.5", "0.8", "1.2", "1.5")]
    summary["rt60_monotone_decreasing"] = bool(all(a > b for a, b in zip(rt, rt[1:])))
    true = [summary["synth"][f"reverb_rt60_{v}"]["median_true_c50_db"] for v in ("0.3", "0.5", "0.8", "1.2", "1.5")]
    summary["rt60_true_c50_medians"] = true
    summary["rt60_measured_c50_medians"] = rt
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"candidate_thresholds": ct, "clean_flag_rate_soft": summary["clean_flag_rate_soft"],
                      "rt60_monotone_decreasing": summary["rt60_monotone_decreasing"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

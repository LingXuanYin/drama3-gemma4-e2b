"""Tier-1 终审汇总：把各评测工具已经写好的产物读进来，和 Drama 3 技术报告的中文数字并排成 Markdown 表。

只读现成产物，不跑模型、不打分（纯 Python，不依赖 torch）。输入是一个清单 JSON，任何一项可以缺，缺的格子写「—」：

    {
      "system": "gemma 学生 step-3600",                        # 表头里本系统的名字
      "seedtts": {                                            # d3eval.seedtts 的 first / flags / final（和 seedtts report 同一套）
        "test-zh":   {"first": RUN, "flags": FLAGS, "final": RUN},
        "test-hard": {"first": RUN, "flags": FLAGS, "final": RUN}
      },
      "minimax_zh": RUN,          # 读 RUN/minimax_zh_cer_summary.json（minimax_cer）和 RUN/scores/sim.jsonl（d3eval.score）
      "ming": [RUN, ...],         # 每个读 RUN/scores/ming-summary.json（ming_score）；basic、open 可以分在两个运行目录
      "stepedit": {"scores": PATH, "system": NAME}   # stepedit_export score --out 的 JSON，和其中的系统名
    }

    python -m d3eval.tier1_report MANIFEST.json [--out report.md]

报告数字（REPORT，Fish Audio Drama 3 Technical Report，只取中文相关、Drama 3 自己的那一行）：
- Table 4（Seed-TTS-Eval test-zh）：CER First take 1.00、Final 0.83，Flagged 1.24%。报告没有给 SIM，也没有 test-hard。
- Table 5 是 LibriSpeech-PC 英文多参考克隆，不在中文首期范围，不列。
- Table 6（MiniMax Multilingual，Chinese）：CER 0.63%，报告没有给 SIM。
- Table 7（Ming-Freeform basic，Chinese，CosyEdit 协议，整段解码）：插入 2.15 / 0.909 / 0.113，删除 7.82 / 0.827 / 0.105，
  替换 1.87 / 0.898 / 0.100（CER% / SIM / MAED）。full（= 评测脚本里的 open）没有逐操作的数字。
- Table 8（Chinese，三种操作的平均 CER）：basic 3.69，full 2.35。注意报告这张表是把新音频贴回原录音（响度匹配、20 ms 交叉淡化）
  后打的分；ming_score 打的是整段解码的输出（Table 7 的做法），所以这一行只能粗比。
- Table 9（Step-Audio-Edit）：emotion 55.5 / 57.2 / 57.5 / 58.2，style 76.5 / 79.4 / 80.5 / 81.8（iter 0..3，%），
  paralinguistic 1.32 / 2.32（iter 0..1，1..3 分）。style 用 stepedit_export 的主数字 "style"。
Ming 的 CER 用 micro（ming_score 的主数字，Ming eval_wer.py 的做法），macro 另列一列作参考。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

DASH = "—"
OPS = (("insertion", "插入"), ("deletion", "删除"), ("substitution", "替换"))
REPORT = {
    "seedtts": {"test-zh": {"cer_first": 1.00, "cer_final": 0.83, "flagged": 1.24}},
    "minimax_zh": {"cer": 0.63},
    "ming_t7": {"insertion": (2.15, 0.909, 0.113), "deletion": (7.82, 0.827, 0.105), "substitution": (1.87, 0.898, 0.100)},
    "ming_t8": {"basic": 3.69, "open": 2.35},
    "stepedit": {"emotion": (55.5, 57.2, 57.5, 58.2), "style": (76.5, 79.4, 80.5, 81.8), "paralinguistic": (1.32, 2.32)},
}


class ManifestError(Exception):
    """清单或它指到的产物不对（退出码 2）。"""


def _fmt(value: float | None, digits: int) -> str:
    return DASH if value is None else f"{value:.{digits}f}"


def _row(name: str, ours: float | None, report: float | None, digits: int, note: str = "") -> str:
    diff = DASH if ours is None or report is None else f"{ours - report:+.{digits}f}"
    return f"| {name} | {_fmt(ours, digits)} | {_fmt(report, digits)} | {diff} | {note} |"


def _header(system: str) -> list[str]:
    return [f"| 指标 | {system} | Drama 3（报告） | 差（本系统 − 报告） | 备注 |", "|---|---|---|---|---|"]


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ManifestError(f"找不到 {path}") from None


def _latest_mean(path: Path, key: str) -> tuple[float | None, int]:
    """scores/<metric>.jsonl：每个 id 取最后一行，key 的均值和条数；文件不在返回 (None, 0)。"""
    if not path.is_file():
        return None, 0
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["id"]] = row
    values = [float(r[key]) for r in latest.values() if r.get(key) is not None]
    return (math.fsum(values) / len(values) if values else None), len(values)


def seedtts_section(system: str, sets: dict | None) -> list[str]:
    from d3eval.seedtts.report import set_row

    lines = ["## Seed-TTS-Eval（对照报告 Table 4）", ""] + _header(system)
    for name in ("test-zh", "test-hard"):
        spec = (sets or {}).get(name)
        report = REPORT["seedtts"].get(name, {})
        row = set_row(name, spec["first"], spec["flags"], spec["final"]) if spec else None
        get = (lambda attr: getattr(row, attr)) if row else (lambda attr: None)
        n = f"n={row.n_requests}，失败 {row.n_failed_first}" if row else "没有产物"
        lines += [
            _row(f"{name} CER First take (%)", get("cer_first_pct"), report.get("cer_first"), 2, n),
            _row(f"{name} CER Final (%)", get("cer_final_pct"), report.get("cer_final"), 2),
            _row(f"{name} Flagged (%)", get("flagged_pct"), report.get("flagged"), 2,
                 f"{row.n_flagged} 条" if row else ""),
            _row(f"{name} SIM First take", get("sim_first"), None, 3, "报告没给" if name == "test-zh" else "报告没有 test-hard"),
            _row(f"{name} SIM Final", get("sim_final"), None, 3),
        ]
    return lines + [""]


def minimax_section(system: str, run: str | None) -> list[str]:
    lines = ["## MiniMax Multilingual，中文（对照报告 Table 6）", ""] + _header(system)
    cer = sim = None
    note = "没有产物"
    if run:
        summary = _read_json(Path(run) / "minimax_zh_cer_summary.json")
        cer = summary.get("cer_pooled_pct")
        note = f"已打 {summary.get('n_scored')}/{summary.get('n_total')}"
        if not summary.get("comparable_to_table6"):
            note += "，有条目没打分，不能和 Table 6 直接比"
        sim, n_sim = _latest_mean(Path(run) / "scores" / "sim.jsonl", "sim")
    lines += [_row("CER (%)，OmniVoice 协议", cer, REPORT["minimax_zh"]["cer"], 2, note),
              _row("SIM", sim, None, 3, "报告没给" + (f"；n={n_sim}" if run and sim is not None else ""))]
    return lines + [""]


def _ming_splits(runs: list[str] | None) -> tuple[dict[str, dict], dict[str, dict]]:
    """各运行目录的 ming-summary.json 合起来：split -> 汇总，split/op -> 汇总。同一个 split 出现两次就拒绝。"""
    per_split: dict[str, dict] = {}
    per_split_op: dict[str, dict] = {}
    for run in runs or []:
        summary = _read_json(Path(run) / "scores" / "ming-summary.json")
        for split, value in summary.get("per_split", {}).items():
            if split in per_split:
                raise ManifestError(f"Ming 的 {split} 在两个运行目录里都有（{run}）")
            per_split[split] = value
        per_split_op.update(summary.get("per_split_op", {}))
    return per_split, per_split_op


def ming_section(system: str, runs: list[str] | None) -> list[str]:
    per_split, per_split_op = _ming_splits(runs)
    lines = ["## Ming-Freeform 中文，basic（对照报告 Table 7，CosyEdit 协议，整段解码）", ""] + _header(system)
    for op, label in OPS:
        s = per_split_op.get(f"basic/{op}", {})
        cer_r, sim_r, maed_r = REPORT["ming_t7"][op]
        n = f"n={s.get('cer_n')}" if s else "没有产物"
        lines += [_row(f"{label} CER micro (%)", s.get("cer_micro_pct"), cer_r, 2, n),
                  _row(f"{label} CER macro (%)", s.get("cer_macro_pct"), None, 2, "报告只有一个数，按 micro 比"),
                  _row(f"{label} SIM", s.get("sim_mean"), sim_r, 3),
                  _row(f"{label} MAED", s.get("maed_mean"), maed_r, 3)]
    lines += ["", "## Ming-Freeform 中文，三种操作的平均 CER（对照报告 Table 8）", ""] + _header(system)
    for split, label in (("basic", "basic"), ("open", "full（open）")):
        s = per_split.get(split, {})
        lines.append(_row(f"{label} 平均 CER micro (%)", s.get("cer_micro_pct_mean_of_ops"), REPORT["ming_t8"][split], 2,
                          "报告是贴回原录音后的分数，这里是整段解码，只能粗比" if s else "没有产物"))
        lines.append(_row(f"{label} 平均 CER macro (%)", s.get("cer_macro_pct_mean_of_ops"), None, 2))
        lines.append(_row(f"{label} SIM", s.get("sim_mean"), None, 3))
        lines.append(_row(f"{label} MAED", s.get("maed_mean"), None, 3))
    return lines + [""]


def stepedit_section(system: str, spec: dict | None) -> list[str]:
    lines = ["## Step-Audio-Edit（对照报告 Table 9）", ""] + _header(system)
    res: dict[str, Any] = {}
    if spec:
        systems = _read_json(Path(spec["scores"])).get("systems", {})
        if spec["system"] not in systems:
            raise ManifestError(f"{spec['scores']} 里没有系统 {spec['system']!r}（有：{sorted(systems)}）")
        res = systems[spec["system"]]
    for metric, label in (("emotion", "Emotion 准确率 (%)"), ("style", "Style 准确率 (%)")):
        for it, report in enumerate(REPORT["stepedit"][metric]):
            m = res.get(metric, {}).get(str(it)) or res.get(metric, {}).get(it)
            acc = None if not m or m.get("accuracy") is None else 100 * m["accuracy"]
            note = f"有效 {m['valid']}/{m['total']}" if m else ("没有产物" if not res else "")
            lines.append(_row(f"{label} iter {it}", acc, report, 1, note))
    for it, report in enumerate(REPORT["stepedit"]["paralinguistic"]):
        m = res.get("paralinguistic", {}).get(str(it)) or res.get("paralinguistic", {}).get(it)
        note = f"有效 {m['valid']}/{m['total']}" if m else ("没有产物" if not res else "")
        lines.append(_row(f"Paralinguistic 均分 iter {it}", m.get("mean") if m else None, report, 2, note))
    return lines + [""]


def render(manifest: dict) -> str:
    system = manifest.get("system") or "本系统"
    lines = [f"# Tier-1 终审：{system} 对照 Fish Audio Drama 3 技术报告（中文）", "",
             "「—」：没有产物，或报告没给这个数。报告数字的出处和口径见 d3eval/tier1_report.py 文件头。", ""]
    lines += seedtts_section(system, manifest.get("seedtts"))
    lines += minimax_section(system, manifest.get("minimax_zh"))
    lines += ming_section(system, manifest.get("ming"))
    lines += stepedit_section(system, manifest.get("stepedit"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.tier1_report", description=__doc__.split("\n")[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        text = render(_read_json(args.manifest))
    except (ManifestError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

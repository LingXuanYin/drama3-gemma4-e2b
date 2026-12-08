"""badcase 检测器：分数和判定分开。

- analyze(wav_path, *, cer_text, reference_texts, finish_reason, asr=None, finish_reason_reported=True) -> 分数（读音频）
- label(scores, thresholds) -> [{name, tier}]（纯函数，改阈值秒级重算）
- judge(analysis, labels, exclude_tier="soft") -> Judgement(excluded, incomplete, reasons)（06 的逐条 QC 用）
- load_thresholds(path 或 dict) -> Thresholds
- CLI：python -m d3eval.badcase <run_dir> [--thresholds f.json] [--relabel-only] [--exclude-tier soft|hard]
"""

from d3eval.badcase.core import ANALYZER_VERSION, RULES, Judgement, analyze, judge, label
from d3eval.badcase.thresholds import Thresholds, load_thresholds

__all__ = [
    "ANALYZER_VERSION",
    "RULES",
    "Judgement",
    "Thresholds",
    "analyze",
    "judge",
    "label",
    "load_thresholds",
]

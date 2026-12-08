"""标定工具与代码的一致性：summary.json 里的候选阈值和 Thresholds 里的已发布值对得上。"""

from __future__ import annotations

from d3eval.badcase.thresholds import Thresholds
from tools.calibrate_speaker import _candidates


def _embed(margin_max: float) -> dict:
    return {"lengths": {k: {"margin": {"max": margin_max}} for k in ("1", "2", "3")}}


def test_candidate_margin_hard_is_the_shipped_margin_hard():
    # 2–3 s 干净单段 margin 最大值 0.0497（embed.json）向上取到 0.01：0.05，与 Thresholds 一致（不再是占位的 0.1）
    cand = _candidates([{"cross": 0.4, "gap": 0.3, "margin": 0.0}], {"clean_raw": [0.1, 0.2]}, _embed(0.0497))
    assert cand["speaker_margin_hard"] == Thresholds().speaker_margin_hard == 0.05

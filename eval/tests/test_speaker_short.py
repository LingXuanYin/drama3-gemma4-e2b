"""短段、无参考的外部行为（speaker 分析器）。

规则：同一角色的段先拼起来再看下限。角色合计 ≥ 2 s 的全部判（margin、cross、gap）；合计 1–2 s 的只按 margin 判；
合计不到 1 s 的记为不完整（质检会剔）。太短而单独不判的段计入 spk_n_too_short，如实报。无参考时的「归属未跑」用
check 名 speaker_attribution，不能把 speaker 这一项也踢出分母。

用 tests/test_speaker_analysis.py 的合成音色和替身 embedding。
"""

from __future__ import annotations

from tests.test_speaker_analysis import A, B, TEXT1, refs_for, run

# 每个字 0.25 s，段的语音跨度 = (字数 − 1) × 0.25 + 0.2：4 字 0.95 s，6 字 1.45 s，9 字 2.2 s
SHORT_4 = "我们去吧"
SHORT_6 = "今天天气很好"


def test_a_role_under_one_second_makes_the_item_incomplete(tmp_path):
    out = run(tmp_path, [(A, SHORT_4), (B, TEXT1)], target=f"<|speaker:0|>{SHORT_4}<|speaker:1|>{TEXT1}")
    assert out["scores"] == {}  # 不完整的一条不出分数
    assert len(out["incomplete"]) == 1
    reason = out["incomplete"][0]["reason"]
    assert reason.startswith("speaker 0: ") and reason.endswith("s of speech in total (< 1 s), cannot attribute")


def test_a_role_of_one_to_two_seconds_is_judged_by_margin_only(tmp_path):
    out = run(tmp_path, [(A, SHORT_6), (B, TEXT1)], target=f"<|speaker:0|>{SHORT_6}<|speaker:1|>{TEXT1}",
              refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["incomplete"] == []
    scores = out["scores"]
    assert scores["spk_n_margin_only"] == 1.0
    assert "spk_seg_margin" in scores  # 按 margin 判了
    assert "spk_cross_mean" not in scores  # 1–2 s 的角色不进 cross、gap
    assert "spk_gap" not in scores
    assert scores["spk_units_n"] == 2.0  # 归属的分母如实：两个角色都在


def test_short_segments_of_one_role_are_grouped_before_the_limit(tmp_path):
    # 角色 0 两段短句：1.45 s + 0.95 s，合计 2.4 s，按合计算全部检查
    out = run(tmp_path, [(A, SHORT_6), (A, SHORT_4), (B, TEXT1)],
              target=f"<|speaker:0|>{SHORT_6}<|speaker:0|>{SHORT_4}<|speaker:1|>{TEXT1}",
              refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["incomplete"] == []
    scores = out["scores"]
    assert "spk_cross_mean" in scores  # 合计 ≥ 2 s：进 cross
    assert scores["spk_n_too_short"] == 2.0  # 两段单独都不够 2 s，如实计数
    assert scores["spk_n_grouped"] == 2.0  # 但都进了同角色的合计
    assert scores["spk_n_short_unjudged"] == 0.0


def test_without_references_and_without_a_full_pair_speaker_mix_is_not_evaluated_and_says_so(tmp_path):
    out = run(tmp_path, [(A, SHORT_6), (B, SHORT_6)], target=f"<|speaker:0|>{SHORT_6}<|speaker:1|>{SHORT_6}", refs=[])
    checks = [item["check"] for item in out["not_evaluated"]]
    assert "speaker" in checks  # speaker_mix 一项都判不了：写明，不悄悄放行
    assert "speaker_attribution" in checks
    assert "spk_cross_mean" not in out["scores"] and "spk_seg_margin" not in out["scores"]


def test_without_references_the_attribution_note_does_not_remove_the_speaker_check(tmp_path):
    out = run(tmp_path, [(A, "今天天气很好我们去公园散步"), (B, TEXT1)])
    names = [item["check"] for item in out["not_evaluated"]]
    assert "speaker" not in names  # speaker_mix 的分母保留
    assert "speaker_attribution" in names  # 归属未跑，记在它自己的 check 名下
    assert "spk_cross_mean" in out["scores"]
    assert "spk_seg_margin" not in out["scores"]

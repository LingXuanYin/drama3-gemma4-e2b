"""voice_mismatch（单角色整条和参考不像）与语种门槛的外部行为：分数 → 标签。

门槛按语种分开：gate 的值是语种标记（0 或 1）须 ≥ 门槛字段，门槛设为 2 即关闭该语种（不判、不记为已评）。
"""

from __future__ import annotations

from d3eval.badcase.core import ANALYZER_VERSION, RULE_BY_NAME, label
from d3eval.badcase.thresholds import Thresholds


def _names(labels):
    return [(item["name"], item["tier"]) for item in labels]


def test_analyzer_version_is_eight():
    assert ANALYZER_VERSION == 9  # v9：语种判法变了（lang_ref 门），版本历史见 core.py


def test_voice_mismatch_is_a_rule_on_the_voice_check():
    assert RULE_BY_NAME["voice_mismatch"].check == "voice"


def test_a_reference_with_near_zero_similarity_is_flagged_as_voice_mismatch():
    thr = Thresholds(voice_sim_soft_en=0.3, voice_sim_hard_en=0.1, voice_gate_en=1.0)
    labels = label({"voice_sim": 0.02, "lang_ref_en": 1.0, "lang_ref_zh": 0.0}, thr)
    assert ("voice_mismatch", "hard") in _names(labels)


def test_voice_mismatch_is_off_for_a_language_whose_gate_is_closed():
    thr = Thresholds(voice_sim_soft_en=0.3, voice_sim_hard_en=0.1, voice_gate_en=2.0)
    labels = label({"voice_sim": 0.02, "lang_ref_en": 1.0, "lang_ref_zh": 0.0}, thr)
    assert not any(item["name"] == "voice_mismatch" for item in labels)


def test_voice_mismatch_needs_a_reference_language_flag():
    thr = Thresholds(voice_sim_soft_en=0.3, voice_gate_en=1.0)
    labels = label({"voice_sim": 0.02}, thr)  # 没有参考（无语种标记）：不判
    assert not any(item["name"] == "voice_mismatch" for item in labels)


def test_voice_mismatch_does_not_apply_when_its_language_gate_is_closed():
    scores = {"voice_sim": 0.02, "lang_ref_en": 1.0}
    rule = RULE_BY_NAME["voice_mismatch"]
    assert not rule.applies(scores, Thresholds(voice_sim_soft_en=0.3, voice_gate_en=2.0))  # 关着：不判，不进分母
    assert rule.applies(scores, Thresholds(voice_sim_soft_en=0.3, voice_gate_en=1.0))


def test_drift_window_gap_uses_the_reference_language_thresholds():
    # 按参考语种分阈值（目标都是中文，目标语种分不开教师的英文参考）
    thr = Thresholds(drift_window_soft_zh=0.42, drift_window_hard_zh=0.437, drift_window_gate_zh=1.0)
    zh_ref = label({"drift_window_gap": 0.5, "lang_ref_zh": 1.0, "lang_ref_en": 0.0}, thr)
    assert ("voice_drift", "hard") in _names(zh_ref)
    en_ref = label({"drift_window_gap": 0.5, "lang_ref_zh": 0.0, "lang_ref_en": 1.0}, thr)
    assert not any(item["name"] == "voice_drift" for item in en_ref)  # en 门槛关着：不判
    assert not RULE_BY_NAME["voice_drift"].applies({"drift_window_gap": 0.5}, thr)  # 没有参考语种：不适用、不进分母


def test_drift_window_gap_for_en_refs_is_judged_only_when_its_gate_is_opened():
    thr = Thresholds(drift_window_soft_en=0.52, drift_window_hard_en=0.55, drift_window_gate_en=1.0)
    labels = label({"drift_window_gap": 0.6, "lang_ref_en": 1.0, "lang_ref_zh": 0.0}, thr)
    assert ("voice_drift", "hard") in _names(labels)


def test_drift_gap_is_only_judged_for_zh_references():
    thr = Thresholds(drift_soft=0.2, drift_hard=0.3, drift_gap_gate_zh=1.0)
    english_ref = label({"drift_gap": 0.5, "lang_ref_zh": 0.0, "lang_ref_en": 1.0}, thr)
    assert not any(item["name"] == "voice_drift" for item in english_ref)
    zh_ref = label({"drift_gap": 0.5, "lang_ref_zh": 1.0, "lang_ref_en": 0.0}, thr)
    assert ("voice_drift", "hard") in _names(zh_ref)

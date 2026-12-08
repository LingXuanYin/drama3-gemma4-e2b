"""label() 是 scores + thresholds 的纯函数；judge() 的剔除判定；阈值 JSON 的读取和拒绝。"""

from __future__ import annotations

import json

import pytest

from d3eval.badcase import Judgement, Thresholds, analyze, judge, label, load_thresholds
from tests.badcase_support import asr_row, silence, speech_like, write_wav


def tiers(scores, thresholds=None):
    return {item["name"]: item["tier"] for item in label(scores, thresholds or Thresholds())}


def test_same_scores_and_thresholds_give_the_same_labels_and_scores_are_untouched():
    scores = {"max_internal_silence_abs_s": 4.5, "max_internal_silence_rel_s": 0.2, "long_pause_tag": 0.0}
    before = dict(scores)
    assert label(scores, Thresholds()) == label(scores, Thresholds())
    assert scores == before


def test_changing_a_threshold_changes_the_labels_without_touching_scores():
    scores = {"max_internal_silence_abs_s": 4.5, "max_internal_silence_rel_s": 0.2}
    assert tiers(scores) == {"silence_internal_long": "hard"}
    assert tiers(scores, Thresholds(silence_internal_soft_s=10.0, silence_internal_hard_s=10.0)) == {}


def test_missing_or_none_scores_give_no_label():
    assert label({}, Thresholds()) == []
    assert label({"max_internal_silence_abs_s": None, "max_internal_silence_rel_s": None}, Thresholds()) == []


def test_each_rule_gives_one_label_at_its_highest_tier():
    scores = {"lead_silence_abs_s": 5.0, "lead_silence_rel_s": 2.5}
    assert label(scores, Thresholds()) == [{"name": "silence_lead_long", "tier": "hard"}]


def test_either_silence_criterion_trips_the_label():
    scores = {"tail_silence_abs_s": 0.1, "tail_silence_rel_s": 2.5}
    assert tiers(scores) == {"silence_tail_long": "soft"}


def test_long_pause_tag_relaxes_internal_pause_but_not_lead_silence():
    scores = {
        "max_internal_silence_abs_s": 4.5,
        "max_internal_silence_rel_s": 0.0,
        "long_pause_tag": 1.0,
        "lead_silence_abs_s": 4.5,
        "lead_silence_rel_s": 0.0,
    }
    assert tiers(scores) == {"silence_lead_long": "hard"}


def test_ratio_terms_wait_for_long_enough_targets():
    assert "early_stop" not in tiers({"early_stop_ratio": 0.9, "n_ref_chars": 5.0})
    assert tiers({"early_stop_ratio": 0.9, "n_ref_chars": 20.0}) == {"early_stop": "hard"}


def test_slow_speech_is_judged_against_the_baseline_plus_a_margin():
    # 期望时长 = baseline × 字数 + margin；超过 2.3 倍期望才是硬标签
    slow = {"duration_s": 10.0, "n_target_chars": 10.0, "sec_per_char": 1.0}
    assert tiers(slow, Thresholds(sec_per_char_baseline=0.25)) == {"rate_slow": "hard"}  # 期望 4.0 s，2.3 倍 9.2 s
    assert tiers(slow, Thresholds(sec_per_char_baseline=1.0)) == {}  # 期望 11.5 s


def test_short_utterances_get_the_margin_so_normal_pauses_are_not_slow():
    assert tiers({"duration_s": 2.0, "n_target_chars": 1.0, "sec_per_char": 2.0}) == {}  # 「好。」2 s
    assert tiers({"duration_s": 3.0, "n_target_chars": 2.0, "sec_per_char": 1.5}) == {}  # 「好的。」3 s
    assert tiers({"duration_s": 4.1, "n_target_chars": 1.0, "sec_per_char": 4.1}) == {"rate_slow": "hard"}
    assert tiers({"duration_s": 3.9, "n_target_chars": 1.0, "sec_per_char": 3.9}) == {}


def test_too_fast_speech_keeps_the_lower_bound_on_the_rate_ratio():
    fast = {"duration_s": 0.5, "n_target_chars": 10.0, "sec_per_char": 0.05}  # 比值 0.2 ≤ 0.35
    assert tiers(fast, Thresholds(sec_per_char_baseline=0.25)) == {"rate_fast": "hard"}


@pytest.mark.parametrize("seconds", [1.0, 20.0])  # 21 个字母：1 s 对中文基线是过快，20 s 是过慢
def test_the_rate_baseline_is_chinese_so_an_english_target_gets_no_rate_label(tmp_path, seconds):
    wav = write_wav(tmp_path / "en.wav", speech_like(seconds), 16000)
    scores = analyze(wav, cer_text="hello world, this is a test", reference_texts=[], finish_reason="stop", asr=None)
    assert {"rate_fast", "rate_slow"}.isdisjoint({item["name"] for item in label(scores, Thresholds())})
    assert "rate" in [item["check"] for item in scores["_not_evaluated"]]


def test_cer_hard_tier_is_strictly_above_half():
    # cer_high 判的是读音容忍的 cer_pinyin；按字的 cer 不再单独判（同音字会让它虚高）
    assert tiers({"cer_pinyin": 0.5}) == {"cer_high": "soft"}
    assert tiers({"cer_pinyin": 0.51}) == {"cer_high": "hard"}
    assert tiers({"cer_pinyin": 0.14}) == {}
    assert tiers({"cer": 0.9, "cer_pinyin": 0.0}) == {}


def test_load_thresholds_defaults_and_overrides(tmp_path):
    assert load_thresholds(None) == Thresholds()
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"silence_internal_hard_s": 6}), encoding="utf-8")
    loaded = load_thresholds(path)
    assert loaded.silence_internal_hard_s == 6.0
    assert loaded.silence_internal_soft_s == Thresholds().silence_internal_soft_s


def test_load_thresholds_rejects_unknown_keys_and_non_numbers(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"silence_internal_hardd_s": 6}), encoding="utf-8")
    with pytest.raises(ValueError, match="silence_internal_hardd_s"):
        load_thresholds(path)
    path.write_text(json.dumps({"silence_internal_hard_s": "6"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(path)


@pytest.mark.parametrize("text", ['{"duration_ratio_high": NaN}', '{"cer_hard": Infinity}', '{"cer_hard": -Infinity}', '{"cer_hard": 1e400}'])
def test_non_finite_thresholds_are_refused(tmp_path, text):
    path = tmp_path / "nonfinite.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(path)


@pytest.mark.parametrize("bad", [None, [1], "1", True])
def test_thresholds_of_the_wrong_type_are_refused(bad):
    with pytest.raises(ValueError):
        load_thresholds({"cer_hard": bad})


def test_non_finite_threshold_given_as_a_mapping_is_refused():
    with pytest.raises(ValueError):
        load_thresholds({"cer_hard": float("nan")})


def test_without_an_asr_row_the_text_checks_are_incomplete(tmp_path):
    wav = write_wav(tmp_path / "a.wav", speech_like(3.0))
    scores = analyze(wav, cer_text="今天天气很好", reference_texts=["提示"], finish_reason="stop", asr=None)
    incomplete = {item["check"] for item in scores["_incomplete"]}
    assert {"transcript", "ref_leak", "lang"} <= incomplete  # 目标是纯中文，参考文字稿存在
    assert "silence" not in incomplete and "clipping" not in incomplete
    assert "transcript" in {item["check"] for item in scores["_incomplete"]}


def test_checks_that_do_not_apply_are_not_incomplete(tmp_path):
    wav = write_wav(tmp_path / "a.wav", speech_like(3.0))
    scores = analyze(wav, cer_text="hello", reference_texts=[], finish_reason="stop", asr=asr_row("hello", "hello"))
    assert scores["_incomplete"] == []
    assert {"ref_leak", "lang"} <= {item["check"] for item in scores["_not_evaluated"]}


def test_all_silence_and_speech_inputs_stay_json_serialisable(tmp_path):
    wav = write_wav(tmp_path / "s.wav", silence(2.0))
    scores = analyze(wav, cer_text="好", reference_texts=[], finish_reason=None, asr=None, finish_reason_reported=False)
    json.dumps({k: v for k, v in scores.items() if not k.startswith("_")}, allow_nan=False)


def test_judge_excludes_on_any_label_by_default_and_on_hard_only_when_asked():
    soft = [{"name": "silence_lead_long", "tier": "soft"}]
    hard = [{"name": "silence_internal_long", "tier": "hard"}]
    assert judge({"_incomplete": []}, []) == Judgement(excluded=False, incomplete=False, reasons=())
    assert judge({"_incomplete": []}, soft).excluded  # 默认 soft：任一标签即剔除
    assert not judge({"_incomplete": []}, soft, exclude_tier="hard").excluded
    assert judge({"_incomplete": []}, hard, exclude_tier="hard").excluded


def test_judge_lists_every_cause_of_an_exclusion():
    verdict = judge({"_incomplete": []}, [{"name": "cer_high", "tier": "hard"}, {"name": "lang_crosstalk", "tier": "soft"}])
    assert verdict.reasons == ("cer_high:hard", "lang_crosstalk:soft")
    assert verdict.incomplete is False


def test_judge_refuses_an_input_without_the_incomplete_list_instead_of_releasing_it():
    with pytest.raises(ValueError):
        judge({}, [])
    with pytest.raises(ValueError):
        judge({"incomplete": [], "scores": {}}, [])  # 落盘记录的形状，不是 analyze() 的返回
    with pytest.raises(ValueError):
        judge(None, [])


def test_judge_treats_an_incomplete_evaluation_as_excluded_whatever_the_labels_say():
    analysis = {"_incomplete": [{"check": "transcript", "reason": "no ASR row (scores/cer.jsonl)"}]}
    verdict = judge(analysis, [])
    assert verdict.excluded is True
    assert verdict.incomplete is True
    assert verdict.reasons == ("incomplete:transcript:no ASR row (scores/cer.jsonl)",)

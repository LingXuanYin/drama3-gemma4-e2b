"""单角色音色漂移（voice_drift）的外部行为：音频 → 窗 → 分数。

用同一套合成音色和替身 embedding。模型的一致性见 test_sim_embedding.py；标定和真人误报见 eval/tools/calibrate_speaker.py。
"""

from __future__ import annotations

import numpy as np
import pytest

from d3eval.speaker.drift import DRIFT_WINDOW_MAX_S, DRIFT_WINDOW_MIN_S, analyze_drift
from d3eval.speaker.embedder import UnavailableEmbedder
from tests.test_speaker_analysis import A, B, SR, Voices, tone, write


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(round(seconds * SR)))


def _ref(tmp_path, voice: str):
    return [{"audio_path": write(tmp_path, f"ref-{voice}.wav", tone(voice, 2.0)), "text": "参考"}]


def _drift(tmp_path, audio, *, refs, embedder=None, roles=1):
    wav = write(tmp_path, "single.wav", audio)
    return analyze_drift(wav, references=refs, embedder=embedder or Voices(), n_roles=roles)


def test_a_steady_speaker_has_no_drift_gap(tmp_path):
    out = _drift(tmp_path, tone(A, 9.0), refs=_ref(tmp_path, A))
    assert out["incomplete"] == [] and out["not_evaluated"] == []
    assert out["scores"]["drift_n_windows"] >= 2
    assert abs(out["scores"]["drift_gap"]) < 1e-6


def test_a_speaker_change_midway_gives_a_large_drift_gap(tmp_path):
    audio = np.concatenate([tone(A, 5.0), tone(B, 5.0)])
    out = _drift(tmp_path, audio, refs=_ref(tmp_path, A))
    assert out["scores"]["drift_gap"] > 0.5
    assert out["scores"]["drift_min_sim"] < 0.2


def test_without_a_reference_the_windows_are_compared_with_each_other(tmp_path):
    audio = np.concatenate([tone(A, 5.0), tone(B, 5.0)])
    out = _drift(tmp_path, audio, refs=[])
    assert out["scores"]["drift_window_gap"] > 0.5
    assert "drift_gap" not in out["scores"]  # 参考绝对值的落差只在有参考时算
    assert [item["check"] for item in out["not_evaluated"]] == ["drift", "voice"]  # 没有参考：drift 不判，整条的音色比对没跑
    assert "no reference audio" in out["not_evaluated"][0]["reason"]  # 说明原因，不静默


def test_reference_language_is_the_majority_script_so_one_latin_word_does_not_hide_it():
    from d3eval.speaker.drift import language_of

    assert language_of("今天天气很好，我们去公园散步吧。") == "zh"
    assert language_of("今天我用 iPhone 和 MacBook 写代码") == "zh"  # 中文为主，英文品牌名不改判
    assert language_of("Hi 你好吗今天") == "zh"
    assert language_of("Hello there, this is a test.") == "en"
    assert language_of("1234 5678") is None  # 没有字母也没有汉字：判不了
    assert language_of("好 hi") is None  # 一样多：判不了
    assert language_of(None) is None and language_of("") is None


def test_point_tags_are_not_words_so_a_chinese_reference_with_a_tag_stays_zh():
    # 旧的判据（_is_pure_chinese）先去掉 [laugh] 这类标注；语种判断必须一样，否则 zh 会变成判不了
    from d3eval.speaker.drift import language_of

    assert language_of("好 [laugh]") == "zh"
    assert language_of("[long pause] 你好") == "zh"
    assert language_of("<|speaker:0|>好") == "zh"
    assert language_of("Hello [laugh]") == "en"


def test_a_chinese_reference_with_a_latin_word_still_gives_the_zh_flag(tmp_path):
    ref = [{"audio_path": write(tmp_path, "ref-mixed.wav", tone(A, 2.0)), "text": "这个 OK 的参考音频"}]
    out = _drift(tmp_path, tone(A, 9.0), refs=ref)
    assert out["scores"]["lang_ref_zh"] == 1.0
    assert out["not_evaluated"] == []


def test_an_undeterminable_reference_language_is_recorded_for_drift_and_voice_not_dropped(tmp_path):
    ref = [{"audio_path": write(tmp_path, "ref-digits.wav", tone(A, 2.0)), "text": "1234 5678"}]
    out = _drift(tmp_path, tone(A, 9.0), refs=ref)
    notes = {item["check"]: item["reason"] for item in out["not_evaluated"]}
    assert "language" in notes["drift"] and "language" in notes["voice"]
    assert out["scores"]["lang_ref_zh"] == 0.0 and out["scores"]["lang_ref_en"] == 0.0


def test_a_cut_lands_on_the_pause_that_is_near_the_even_split(tmp_path):
    audio = np.concatenate([tone(A, 4.0), _silence(0.6), tone(A, 3.4)])  # 8 s，停顿在 4.0 – 4.6 s，中心 4.3 s
    out = _drift(tmp_path, audio, refs=_ref(tmp_path, A))
    cuts = [window["end_s"] for window in out["windows"][:-1]]
    assert len(cuts) == 1 and abs(cuts[0] - 4.3) < 0.05
    for window in out["windows"]:
        assert DRIFT_WINDOW_MIN_S - 0.5 <= window["end_s"] - window["start_s"] <= DRIFT_WINDOW_MAX_S + 0.5


def test_audio_too_short_to_hold_two_windows_is_not_evaluated_but_the_voice_still_is(tmp_path):
    out = _drift(tmp_path, tone(A, 4.0), refs=_ref(tmp_path, A))
    assert [item["check"] for item in out["not_evaluated"]] == ["drift"]
    assert "drift_gap" not in out["scores"]
    assert out["scores"]["voice_sim"] > 0.9  # 整条的音色比对与切窗无关，4 s 也要算


def test_fewer_than_two_non_silent_windows_is_not_evaluated_for_drift_and_voice_still_runs(tmp_path):
    out = _drift(tmp_path, np.concatenate([tone(A, 2.0), _silence(8.0)]), refs=_ref(tmp_path, A))
    assert [item["check"] for item in out["not_evaluated"]] == ["drift"]
    assert "fewer than two non-silent windows" in out["not_evaluated"][0]["reason"]
    assert "drift_gap" not in out["scores"] and "drift_window_gap" not in out["scores"]
    assert out["scores"]["voice_sim"] > 0.5


def test_a_multi_role_request_is_not_applicable_to_drift_or_voice(tmp_path):
    out = _drift(tmp_path, tone(A, 9.0), refs=_ref(tmp_path, A), roles=2)
    assert out["applicable"] is False
    assert [item["check"] for item in out["not_evaluated"]] == ["drift", "voice"]


def test_an_unavailable_model_is_incomplete_for_drift_and_for_voice(tmp_path):
    out = _drift(tmp_path, tone(A, 9.0), refs=_ref(tmp_path, A), embedder=UnavailableEmbedder("no weights"))
    assert [item["check"] for item in out["incomplete"]] == ["drift", "voice"]
    assert "no weights" in out["incomplete"][0]["reason"]


def test_a_missing_reference_file_is_incomplete_for_drift_and_for_voice(tmp_path):
    refs = [{"audio_path": str(tmp_path / "missing.wav"), "text": "参考"}]
    out = _drift(tmp_path, tone(A, 9.0), refs=refs)
    assert [item["check"] for item in out["incomplete"]] == ["drift", "voice"]


def test_the_window_length_constants_are_the_documented_range():
    assert DRIFT_WINDOW_MIN_S == 3.0 and DRIFT_WINDOW_MAX_S == 5.0
    with pytest.raises(TypeError):
        analyze_drift()  # 必填的参数不能省

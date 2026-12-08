"""波形类检测的自检：合成信号上人为加缺陷，对应标签要报；干净语音不报。
只通过 analyze / label 看外部行为（wav 文件 → 分数 → 标签）。"""

from __future__ import annotations

import numpy as np
import pytest

from d3eval.badcase import Thresholds, analyze, label
from tests.badcase_support import asr_row, hum, lowpass_noise, silence, speech_like, tone, white_noise, write_wav

SR = 16000
TEXT = "今天天气很好我们一起去公园散步然后回家吃饭休息"
SECONDS = 0.25 * len(TEXT)  # 语速 0.25 s/字，时长比约为 1，不依赖 baseline 的取值
PERFECT = asr_row(TEXT, TEXT)  # 文本完全对：让转写类不干扰波形类的断言


def labels_for(
    tmp_path, x, *, name="a.wav", sr=SR, cer_text=TEXT, finish_reason="stop", asr=PERFECT, finish_reported=True
):
    wav = write_wav(tmp_path / name, x, sr)
    scores = analyze(
        wav,
        cer_text=cer_text,
        reference_texts=[],
        finish_reason=finish_reason,
        asr=asr,
        finish_reason_reported=finish_reported,
    )
    tiers = {item["name"]: item["tier"] for item in label(scores, Thresholds())}
    return tiers, scores


def speech_with_pause(seconds: float) -> np.ndarray:
    speech = speech_like(SECONDS)
    half = len(speech) // 2
    return np.concatenate([speech[:half], silence(seconds), speech[half:]])


def with_segment_at(where: str, speech: np.ndarray, segment: np.ndarray) -> np.ndarray:
    half = len(speech) // 2
    if where == "head":
        return np.concatenate([segment, speech])
    if where == "middle":
        return np.concatenate([speech[:half], segment, speech[half:]])
    return np.concatenate([speech, segment])


def test_clean_speech_raises_no_label(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_like(SECONDS))
    assert tiers == {}
    assert scores["lead_silence_abs_s"] < 0.1
    assert scores["tail_silence_abs_s"] < 0.1


def test_three_seconds_of_leading_silence_is_soft(tmp_path):
    tiers, _ = labels_for(tmp_path, np.concatenate([silence(3.0), speech_like(SECONDS)]))
    assert tiers == {"silence_lead_long": "soft"}


def test_internal_pause_of_4_5_seconds_is_hard(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_with_pause(4.5))
    assert tiers == {"silence_internal_long": "hard"}
    assert scores["max_internal_silence_abs_s"] == pytest.approx(4.5, abs=0.1)


def test_long_pause_tag_relaxes_the_internal_pause(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_with_pause(4.5), cer_text=TEXT + "[long pause]")
    assert "silence_internal_long" not in tiers
    assert scores["long_pause_tag"] == 1.0


def test_low_frequency_hum_tail_counts_as_silence(tmp_path):
    tiers, scores = labels_for(tmp_path, np.concatenate([speech_like(SECONDS), hum(5.0)]))
    assert tiers == {"silence_tail_long": "hard"}
    assert 4.3 <= scores["tail_silence_abs_s"] <= 5.1


KINDS = {
    "tone": lambda seconds, dbfs, seed: tone(seconds, SR, rms_dbfs=dbfs),
    "white": lambda seconds, dbfs, seed: white_noise(seconds, SR, rms_dbfs=dbfs, seed=seed),
    "lowpass": lambda seconds, dbfs, seed: lowpass_noise(seconds, SR, cutoff_hz=1000.0, rms_dbfs=dbfs, seed=seed),
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("where", ["head", "middle", "tail"])
@pytest.mark.parametrize("dbfs", [-45.0, -35.0, -25.0])
def test_five_seconds_of_steady_noise_or_tone_is_hard_wherever_it_sits(tmp_path, kind, where, dbfs):
    segment = KINDS[kind](5.0, dbfs, 7)
    x = with_segment_at(where, speech_like(SECONDS), segment)
    tiers, scores = labels_for(tmp_path, x, name=f"{kind}-{where}-{dbfs:g}.wav")
    assert tiers.get("stationary_noise") == "hard", scores["stationary_run_s"]
    assert scores["stationary_run_s"] >= 4.0


def test_two_and_a_half_seconds_of_steady_noise_is_soft(tmp_path):
    x = with_segment_at("tail", speech_like(SECONDS), white_noise(2.5, SR, rms_dbfs=-35.0, seed=3))
    tiers, scores = labels_for(tmp_path, x)
    assert tiers["stationary_noise"] == "soft"
    assert 2.0 <= scores["stationary_run_s"] < 4.0


def test_speech_has_no_steady_run(tmp_path):
    _, scores = labels_for(tmp_path, speech_like(SECONDS))
    assert scores["stationary_run_s"] < 2.0


def test_digital_silence_is_silence_and_not_steady_noise(tmp_path):
    tiers, _ = labels_for(tmp_path, np.concatenate([speech_like(SECONDS), silence(5.0)]))
    assert tiers["silence_tail_long"] == "hard"
    assert "stationary_noise" not in tiers


def test_steady_tone_at_minus_30_dbfs_is_judged_by_steadiness_not_by_a_level_floor(tmp_path):
    tiers, _ = labels_for(tmp_path, np.concatenate([speech_like(SECONDS), tone(5.0, SR, rms_dbfs=-30.0)]))
    assert tiers["stationary_noise"] == "hard"


def test_clipping_is_hard(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_like(SECONDS) * 20)
    assert tiers["clipping"] == "hard"
    assert scores["clip_max_run"] >= 10


def test_very_quiet_clip_is_hard_loudness_low(tmp_path):
    tiers, _ = labels_for(tmp_path, speech_like(SECONDS, rms_dbfs=-60.0))
    assert tiers["loudness_low"] == "hard"


def test_loud_clip_is_soft_loudness_high_without_clipping(tmp_path):
    tiers, _ = labels_for(tmp_path, speech_like(SECONDS, rms_dbfs=-9.5))
    assert tiers["loudness_high"] == "soft"
    assert "clipping" not in tiers


def test_onset_boosted_by_about_9_db_is_soft_overshoot(tmp_path):
    x = speech_like(SECONDS)
    x[: int(0.1 * SR)] *= 3.0
    tiers, scores = labels_for(tmp_path, x)
    assert tiers["onset_overshoot"] == "soft"  # 6 ≤ 过冲 < 12
    assert 8.0 < scores["onset_overshoot_db"] < 12.0


def test_click_in_the_last_50_ms_is_hard(tmp_path):
    x = np.concatenate([speech_like(SECONDS), silence(0.3)])
    x[-100] = 0.5  # 结尾 50 ms 里的一个尖峰
    tiers, scores = labels_for(tmp_path, x)
    assert tiers["tail_click"] == "hard"
    assert scores["tail_click_db"] > 12


def test_finish_length_is_hard(tmp_path):
    tiers, _ = labels_for(tmp_path, speech_like(SECONDS), finish_reason="length")
    assert tiers == {"run_on_cap": "hard"}


def test_missing_finish_reason_is_incomplete_when_the_backend_reports_it(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_like(SECONDS), finish_reason=None, finish_reported=True)
    assert [item["check"] for item in scores["_incomplete"]] == ["finish_reason"]
    assert "run_on_cap" not in tiers


def test_missing_finish_reason_is_not_applicable_when_the_backend_does_not_report_it(tmp_path):
    tiers, scores = labels_for(tmp_path, speech_like(SECONDS), finish_reason=None, finish_reported=False)
    assert scores["_incomplete"] == []
    assert "finish_reason" in [item["check"] for item in scores["_not_evaluated"]]
    assert "run_on_cap" not in tiers


def test_speech_far_too_slow_or_too_fast_for_its_text(tmp_path):
    x = speech_like(SECONDS)
    slow, _ = labels_for(tmp_path, x, cer_text="好", name="slow.wav")
    assert slow["rate_slow"] == "hard"
    fast, _ = labels_for(tmp_path, x, cer_text=TEXT * 10, name="fast.wav")
    assert fast["rate_fast"] == "hard"


def test_sample_rate_does_not_change_the_measurements(tmp_path):
    _, at_16k = labels_for(tmp_path, np.concatenate([silence(3.0), speech_like(SECONDS)]), name="16k.wav")
    _, at_44k = labels_for(
        tmp_path,
        np.concatenate([silence(3.0, sr=44100), speech_like(SECONDS, sr=44100)]),
        name="44k.wav",
        sr=44100,
    )
    assert at_16k["lead_silence_abs_s"] == pytest.approx(at_44k["lead_silence_abs_s"], abs=0.06)
    assert at_16k["rms_dbfs"] == pytest.approx(at_44k["rms_dbfs"], abs=0.5)


def test_all_silent_clip_is_flagged(tmp_path):
    tiers, _ = labels_for(tmp_path, silence(5.0))
    assert tiers["silence_ratio_high"] == "hard"


def test_empty_audio_is_hard_empty_audio_and_skips_the_checks_that_need_samples(tmp_path):
    tiers, scores = labels_for(tmp_path, np.zeros(0), asr=asr_row("", TEXT))
    assert scores["duration_s"] == 0.0
    assert tiers["empty_audio"] == "hard"
    assert "rate_fast" not in tiers and "rate_slow" not in tiers
    assert "silence_ratio_high" not in tiers
    assert "stationary_noise" not in tiers


SPACED = " ".join(TEXT)  # Paraformer 的 hyp_text 按字（或词）用空格隔开


def word_timestamps(first_ms: int, count: int = len(TEXT)) -> list:
    return [[first_ms + i * 200, first_ms + i * 200 + 180] for i in range(count)]


def test_timestamps_give_tail_after_last_char_and_largest_char_gap(tmp_path):
    x = np.concatenate([speech_like(SECONDS), silence(12.0 - SECONDS)])
    first = [[i * 200, i * 200 + 180] for i in range(12)]
    second = [[7400 + i * 200, 7400 + i * 200 + 180] for i in range(len(TEXT) - 12)]
    tiers, scores = labels_for(tmp_path, x, asr=asr_row(SPACED, TEXT, timestamps=first + second))
    assert tiers["char_gap_long"] == "hard"
    assert tiers["nonspeech_tail_long"] == "soft"
    assert scores["max_char_gap_s"] == pytest.approx(5.02, abs=0.01)


def test_timestamp_count_mismatch_is_incomplete(tmp_path):
    asr = asr_row(SPACED, TEXT, timestamps=[[0, 100], [100, 200]])
    tiers, scores = labels_for(tmp_path, speech_like(SECONDS), asr=asr)
    assert "nonspeech_tail_long" not in tiers
    assert "char_gap_long" not in tiers
    assert [item["check"] for item in scores["_incomplete"]] == ["timestamps"]


def test_timestamps_are_counted_in_hyp_text_words_so_a_mixed_language_row_stays_complete(tmp_path):
    # 「打开 app 看看」：app 是一个词（一个时间戳），按字数 7 去比会错判成不完整
    wav = write_wav(tmp_path / "mixed.wav", speech_like(1.5), SR)
    row = {
        "id": "mixed",
        "cer": None,
        "hyp_text": "打 开 app 看 看",
        "hyp_norm": " ".join("打开app看看"),
        "ref_norm": " ".join("打开app看看"),
        "timestamps": [[0, 200], [200, 400], [400, 700], [700, 900], [900, 1100]],
    }
    scores = analyze(wav, cer_text="打开app看看", reference_texts=[], finish_reason="stop", asr=row)
    assert scores["_incomplete"] == []
    assert scores["max_char_gap_s"] == pytest.approx(0.0, abs=1e-9)


def test_a_first_word_starting_after_two_seconds_is_soft(tmp_path):
    tiers, scores = labels_for(
        tmp_path, speech_like(SECONDS), asr=asr_row(SPACED, TEXT, timestamps=word_timestamps(2500))
    )
    assert tiers["first_char_late"] == "soft"
    assert scores["first_char_start_s"] == pytest.approx(2.5)


def test_a_first_word_starting_after_four_seconds_is_hard(tmp_path):
    tiers, _ = labels_for(tmp_path, speech_like(SECONDS), asr=asr_row(SPACED, TEXT, timestamps=word_timestamps(4500)))
    assert tiers["first_char_late"] == "hard"


def test_a_first_word_within_two_seconds_is_not_labelled(tmp_path):
    tiers, _ = labels_for(tmp_path, speech_like(SECONDS), asr=asr_row(SPACED, TEXT, timestamps=word_timestamps(1500)))
    assert "first_char_late" not in tiers


@pytest.mark.parametrize("lead_tag", ["[long pause]", "<|speaker:0|>[long pause]"])
def test_a_leading_long_pause_tag_relaxes_the_lead_silence_rule(tmp_path, lead_tag):
    # 文本以 [long pause] 开头：前导静音的两档阈值各加 long_pause_relax_s（3 s），4.5 s 不判
    x = np.concatenate([silence(4.5), speech_like(SECONDS)])
    tiers, scores = labels_for(tmp_path, x, cer_text=lead_tag + TEXT)
    assert scores["lead_pause_tag"] == 1.0
    assert "silence_lead_long" not in tiers


@pytest.mark.parametrize("lead_tag", ["[long pause]", "<|speaker:0|>[long pause]"])
def test_a_leading_long_pause_tag_relaxes_the_first_word_rule(tmp_path, lead_tag):
    tiers, _ = labels_for(
        tmp_path,
        speech_like(SECONDS),
        cer_text=lead_tag + TEXT,
        asr=asr_row(SPACED, TEXT, timestamps=word_timestamps(4500)),
    )
    assert "first_char_late" not in tiers


def test_a_long_pause_tag_inside_the_text_does_not_relax_the_lead_silence_rule(tmp_path):
    x = np.concatenate([silence(4.5), speech_like(SECONDS)])
    tiers, scores = labels_for(tmp_path, x, cer_text=TEXT + "[long pause]")
    assert scores["lead_pause_tag"] == 0.0
    assert tiers.get("silence_lead_long") == "hard"


def test_long_pause_tag_does_not_relax_the_first_word_rule_same_as_lead_silence(tmp_path):
    # [long pause] 标在句中，不改变首字晚的事实；和 silence_lead_long 一样不放宽
    tiers, _ = labels_for(
        tmp_path,
        speech_like(SECONDS),
        cer_text=TEXT + "[long pause]",
        asr=asr_row(SPACED, TEXT, timestamps=word_timestamps(4500)),
    )
    assert tiers["first_char_late"] == "hard"


def test_absent_timestamps_are_optional_not_incomplete(tmp_path):
    _, scores = labels_for(tmp_path, speech_like(SECONDS))
    assert scores["_incomplete"] == []
    assert "timestamps" in [item["check"] for item in scores["_not_evaluated"]]


def test_stereo_file_is_refused(tmp_path):
    stereo = write_wav(tmp_path / "stereo.wav", np.stack([speech_like(1.0), speech_like(1.0)], axis=1))
    with pytest.raises(ValueError):
        analyze(stereo, cer_text=TEXT, reference_texts=[], finish_reason="stop")

"""单角色漂移的外部行为：静音窗跳过、不依赖参考的窗间比较、语种标记、无参考时 voice 不跑。

用合成音色。SilenceAware 把静音拉进 embedding（真实的 ECAPA 也会被静音影响），这样「尾静音造成误报」能在替身上复现。
"""

from __future__ import annotations

import numpy as np

from d3eval.speaker.drift import analyze_drift
from tests.test_speaker_analysis import A, B, SR, Voices, tone, write
from tests.test_speaker_drift import _ref

TEXT_ZH = "今天天气很好我们去公园散步"
TEXT_EN = "Hello world, this is the target text."


class SilenceAware(Voices):
    """静音的比例作为第三个分量：全是静音的窗或整条带尾静音，embedding 都会偏。"""

    def embed(self, x, sr):
        base = super().embed(x, sr)
        silent = float(np.mean(np.abs(x) < 1e-6)) if len(x) else 1.0
        return np.append(base, 0.5 * silent) + 1e-9


def _drift(tmp_path, audio, *, refs, embedder=None, text=TEXT_ZH, name="single.wav"):
    return analyze_drift(write(tmp_path, name, audio), references=refs, embedder=embedder or Voices(),
                         n_roles=1, text=text)


def test_trailing_silence_does_not_make_a_steady_voice_drift(tmp_path):
    audio = np.concatenate([tone(A, 9.0), np.zeros(int(round(4.0 * SR)))])
    out = _drift(tmp_path, audio, refs=_ref(tmp_path, A), embedder=SilenceAware(), name="tail.wav")
    assert out["scores"]["drift_gap"] < 0.05
    assert out["scores"]["drift_n_skipped_silent"] >= 1.0  # 静音窗如实计数，没有参与分数


def test_inter_window_gap_is_small_for_a_steady_voice_without_references(tmp_path):
    out = _drift(tmp_path, tone(A, 9.0), refs=[])
    assert out["scores"]["drift_window_gap"] < 0.05


def test_inter_window_gap_is_large_for_a_speaker_change_without_references(tmp_path):
    audio = np.concatenate([tone(A, 5.0), tone(B, 5.0)])
    out = _drift(tmp_path, audio, refs=[])
    assert out["scores"]["drift_window_gap"] > 0.5


def test_language_flags_follow_the_target_text_and_the_reference_text(tmp_path):
    ref = [{"audio_path": write(tmp_path, "ref-en.wav", tone(A, 2.0)), "text": "<|speaker:0|> Hello there, a reference."}]
    out = _drift(tmp_path, tone(A, 9.0), refs=ref, text=TEXT_EN)
    scores = out["scores"]
    assert scores["lang_target_en"] == 1.0 and scores["lang_target_zh"] == 0.0
    assert scores["lang_ref_en"] == 1.0 and scores["lang_ref_zh"] == 0.0


def test_without_references_the_voice_check_is_not_run_and_says_so(tmp_path):
    out = _drift(tmp_path, tone(A, 9.0), refs=[])
    assert {"check": "voice", "reason": "no reference audio: voice check not run"} in out["not_evaluated"]
    assert "lang_ref_zh" not in out["scores"] and "lang_ref_en" not in out["scores"]


def test_voice_sim_of_a_clip_with_another_voices_reference_is_near_zero(tmp_path):
    out = _drift(tmp_path, tone(B, 9.0), refs=_ref(tmp_path, A))
    assert out["scores"]["voice_sim"] < 0.05


def test_a_silent_tail_is_skipped_by_the_windows_and_does_not_move_the_voice_sim(tmp_path):
    audio = np.concatenate([tone(A, 9.0), np.zeros(int(round(4.0 * SR)))])
    out = _drift(tmp_path, audio, refs=_ref(tmp_path, A), embedder=SilenceAware(), name="tail2.wav")
    skipped = [row for row in out["windows"] if not row["kept"]]
    assert skipped and all(row["speech_frac"] < 0.5 for row in skipped)
    assert "sim" not in skipped[0]  # 跳过的窗不算 SIM
    assert out["scores"]["voice_sim"] > 0.9  # voice_sim 只拼语音帧，尾部静音不拉低
    assert abs(out["scores"]["voice_sim"] - out["scores"]["drift_whole_sim"]) < 0.05

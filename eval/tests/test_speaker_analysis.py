"""多角色音色归属的外部行为：请求（带标签的文字、参考）+ 音频 + 识别结果 → 分段、归属、不完整和未评。

用两个合成的「音色」（200 Hz、300 Hz 的正弦）和一个替身 embedding，不需要模型。模型的一致性见 test_sim_embedding.py。
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from d3eval.speaker.analysis import MIN_SEGMENT_S, analyze_speaker
from d3eval.speaker.embedder import SpeakerUnavailable

SR = 24000
CHAR_S = 0.25
A = "voice-a"  # 200 Hz
B = "voice-b"  # 300 Hz
FREQ = {A: 200.0, B: 300.0}
TEXT0 = "今天天气很好我们去公园散步"
TEXT1 = "你好世界今天也不错"
TARGET = f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}"


def tone(voice: str, seconds: float) -> np.ndarray:
    t = np.arange(int(round(seconds * SR))) / SR
    return 0.3 * np.sin(2 * np.pi * FREQ[voice] * t)


def clip(voice: str, n_chars: int) -> np.ndarray:
    """一段朗读：每个字 CHAR_S 秒，首尾各 0.1 s 的静音。"""
    body = tone(voice, n_chars * CHAR_S)
    return np.concatenate([np.zeros(int(0.1 * SR)), body, np.zeros(int(0.1 * SR))])


def timeline(parts: list[tuple[str, str]], gap_s: float = 0.4):
    """[(声音, 文字)] → (音频, 与识别结果一致的 cer 行)。每段之间隔 gap_s 静音；字的时间按音频的位置排。"""
    pieces, words, stamps = [], [], []
    cursor = 0.0
    for index, (voice, text) in enumerate(parts):
        if index:
            pieces.append(np.zeros(int(gap_s * SR)))
            cursor += gap_s
        audio = clip(voice, len(text))
        pieces.append(audio)
        for k, ch in enumerate(text):
            start = cursor + 0.1 + k * CHAR_S
            words.append(ch)
            stamps.append([int(round(start * 1000)), int(round((start + 0.2) * 1000))])
        cursor += len(audio) / SR
    return np.concatenate(pieces), {"hyp_text": " ".join(words), "timestamps": stamps}


class Voices:
    """替身 embedding：两个频率的投影。同一个音色的音频给出同一方向，不同音色正交。fingerprint 和真模型一样有，CLI 要记它。"""

    fingerprint = "test-voices"

    def embed(self, x, sr):
        t = np.arange(len(x)) / sr
        return np.array([abs(np.mean(x * np.sin(2 * np.pi * FREQ[A] * t))),
                         abs(np.mean(x * np.sin(2 * np.pi * FREQ[B] * t)))]) + 1e-9


class Down:
    def embed(self, x, sr):
        raise SpeakerUnavailable("no model in this test")


def write(tmp_path, name, x) -> str:
    path = tmp_path / name
    sf.write(str(path), x, SR, subtype="FLOAT")
    return str(path)


def refs_for(tmp_path, *voices_by_tag) -> list[dict]:
    """voices_by_tag: (角色号, 声音) 的序列；参考的 text 带标签前缀，列表顺序任意。"""
    return [{"audio_path": write(tmp_path, f"ref-{tag}.wav", tone(voice, 2.0)), "text": f"<|speaker:{tag}|> 参考"}
            for tag, voice in voices_by_tag]


def run(tmp_path, parts, *, target=TARGET, refs=None, asr=None, embedder=None):
    audio, row = timeline(parts)
    wav = write(tmp_path, "dialogue.wav", audio)
    return analyze_speaker(
        wav,
        text=target,
        references=refs or [],
        asr=row if asr is None else asr,
        embedder=embedder or Voices(),
    )


def test_each_role_is_attributed_to_its_own_reference(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["incomplete"] == [] and out["not_evaluated"] == []
    assert out["scores"]["spk_seg_correct"] == out["scores"]["spk_seg_n"] == 2
    assert out["scores"]["spk_seg_margin"] < 0
    assert out["scores"]["spk_units_correct"] == out["scores"]["spk_units_n"] == 2


def test_references_are_matched_by_their_speaker_tag_not_by_list_order(tmp_path):
    reversed_order = refs_for(tmp_path, (1, B), (0, A))
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=reversed_order)
    assert out["scores"]["spk_seg_correct"] == 2


def test_a_collapsed_second_role_is_attributed_to_the_first_reference(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (A, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["scores"]["spk_seg_margin"] > 0
    assert out["scores"]["spk_units_correct"] == 1
    wrong = [row for row in out["segments"] if not row["correct"]]
    assert [row["role"] for row in wrong] == [1]


def test_swapped_references_are_reported_as_misattribution(tmp_path):
    out = run(tmp_path, [(B, TEXT0), (A, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["scores"]["spk_seg_margin"] > 0
    assert out["scores"]["spk_units_correct"] == 0


def test_segment_boundary_is_the_midpoint_of_the_gap_between_the_outer_characters(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    first, second = out["segments"]
    seg0_end_char = 0.1 + (len(TEXT0) - 1) * CHAR_S + 0.2  # 第 0 段末字结束
    seg0_clip = 0.1 + len(TEXT0) * CHAR_S + 0.1  # 第 0 段音频（前后各 0.1 s 静音）
    seg1_start_char = seg0_clip + 0.4 + 0.1  # 第 1 段首字开始：0.4 s 间隔之后，再过首字前的 0.1 s
    midpoint = (seg0_end_char + seg1_start_char) / 2
    assert abs(first["end_s"] - midpoint) < 0.02
    assert abs(second["start_s"] - midpoint) < 0.02


def test_a_segment_missing_from_the_asr_text_is_incomplete_not_cut(tmp_path):
    audio, row = timeline([(A, TEXT0)])
    row_missing_second = {"hyp_text": row["hyp_text"], "timestamps": row["timestamps"]}
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], asr=row_missing_second, refs=refs_for(tmp_path, (0, A), (1, B)))
    reasons = [item["reason"] for item in out["incomplete"] if item["check"] == "speaker"]
    assert any("segment 1" in reason and "not found" in reason for reason in reasons)
    assert out["scores"] == {}


def test_missing_timestamps_and_a_count_mismatch_are_incomplete(tmp_path):
    _, row = timeline([(A, TEXT0), (B, TEXT1)])
    refs = refs_for(tmp_path, (0, A), (1, B))
    no_times = run(tmp_path, [(A, TEXT0), (B, TEXT1)], asr={"hyp_text": row["hyp_text"]}, refs=refs)
    assert [item["reason"] for item in no_times["incomplete"]] == ["no timestamps"]
    short = run(tmp_path, [(A, TEXT0), (B, TEXT1)],
                asr={"hyp_text": row["hyp_text"], "timestamps": row["timestamps"][:-1]}, refs=refs)
    assert any("timestamps" in item["reason"] for item in short["incomplete"])


def test_a_segment_that_mostly_fails_to_align_is_incomplete_instead_of_being_cut(tmp_path):
    _, row = timeline([(A, TEXT0), (B, TEXT1)])
    words = row["hyp_text"].split()
    garbage = words[: len(TEXT0)] + ["啊"] * len(TEXT1)  # 第 1 段全错
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)],
              asr={"hyp_text": " ".join(garbage), "timestamps": row["timestamps"]},
              refs=refs_for(tmp_path, (0, A), (1, B)))
    assert any("alignment too poor" in item["reason"] for item in out["incomplete"])


def test_a_short_segment_beside_a_long_one_of_its_role_is_counted_as_unjudged(tmp_path):
    assert MIN_SEGMENT_S > 0.2
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1), (B, "好")],
              target=f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}<|speaker:1|>好",
              refs=refs_for(tmp_path, (0, A), (1, B)))
    assert out["incomplete"] == []  # 角色 1 合计够 1 s，「好」不够单独判，也没进合计：记为太短未评
    assert out["scores"]["spk_n_too_short"] == 1
    assert out["scores"]["spk_n_short_unjudged"] == 1
    assert out["scores"]["spk_n_evaluated"] == 2
    too_short = [row for row in out["segments"] if row["status"] == "too_short"]
    assert [row["role"] for row in too_short] == [1]
    assert out["scores"]["spk_units_n"] == 2  # 两个角色的段都在归属的分母里


def test_without_references_the_attribution_is_not_evaluated_but_cross_role_similarity_still_runs(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=[])
    assert [item["check"] for item in out["not_evaluated"]] == ["speaker_attribution"]
    assert "spk_seg_margin" not in out["scores"]
    assert out["scores"]["spk_cross_mean"] < 0.5


def test_one_role_is_not_applicable_to_the_speaker_check(tmp_path):
    out = run(tmp_path, [(A, TEXT0)], target=TEXT0, refs=refs_for(tmp_path, (0, A)))
    assert out["applicable"] is False
    assert [item["check"] for item in out["not_evaluated"]] == ["speaker"]
    assert out["incomplete"] == []


def test_an_unavailable_model_is_incomplete_so_the_item_is_not_passed(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)), embedder=Down())
    assert [item["check"] for item in out["incomplete"]] == ["speaker"]
    assert "no model in this test" in out["incomplete"][0]["reason"]


def test_a_non_chinese_target_is_not_evaluated_rather_than_misaligned(tmp_path):
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], target="<|speaker:0|>hello world<|speaker:1|>你好",
              refs=refs_for(tmp_path, (0, A), (1, B)))
    assert [item["check"] for item in out["not_evaluated"]] == ["speaker"]
    assert out["incomplete"] == []


def test_a_reference_without_a_file_is_incomplete(tmp_path):
    refs = [{"audio_path": str(tmp_path / "nope.wav"), "text": "<|speaker:0|> x"},
            {"audio_path": str(tmp_path / "nope2.wav"), "text": "<|speaker:1|> y"}]
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs)
    assert [item["check"] for item in out["incomplete"]] == ["speaker"]


def test_a_reference_must_carry_a_speaker_tag_when_the_target_has_several_roles(tmp_path):
    refs = [{"audio_path": write(tmp_path, "r.wav", tone(A, 2.0)), "text": "no tag here"},
            {"audio_path": write(tmp_path, "r2.wav", tone(B, 2.0)), "text": "<|speaker:1|> x"}]
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs)
    assert any("speaker tag" in item["reason"] for item in out["incomplete"])


def test_same_role_segments_are_scored_each_but_count_once_per_role_for_the_attribution(tmp_path):
    target = f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}<|speaker:0|>{TEXT1}"
    out = run(tmp_path, [(A, TEXT0), (B, TEXT1), (A, TEXT1)], target=target, refs=refs_for(tmp_path, (0, A), (1, B)))
    assert len(out["segments"]) == 3
    assert out["scores"]["spk_units_n"] == 2
    assert out["scores"]["spk_seg_n"] == 3

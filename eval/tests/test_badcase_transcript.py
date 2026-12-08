"""转写类检测：cer.jsonl 形状的 ASR 行（hyp_norm / ref_norm）和文字稿比对。
音频用一段干净语音，让波形类不干扰。只看 analyze / label 的外部输出。"""

from __future__ import annotations

import pytest

from d3eval.badcase import Thresholds, analyze, label
from d3eval.badcase.transcript import spoken_chars
from tests.badcase_support import asr_row, speech_like, write_wav

SR = 16000
REF = "今天天气很好我们去公园散步"  # 13 字


def check(tmp_path, *, hyp, ref=REF, hyp_text=None, cer=None, refs=(), cer_text=None):
    wav = write_wav(tmp_path / "t.wav", speech_like(0.25 * len(ref)), SR)
    row = asr_row(hyp if hyp_text is None else hyp_text, ref, cer=cer)
    row["hyp_norm"] = " ".join(hyp)
    scores = analyze(wav, cer_text=cer_text or ref, reference_texts=list(refs), finish_reason="stop", asr=row)
    return scores, {item["name"]: item["tier"] for item in label(scores, Thresholds())}


def test_perfect_transcript_has_no_label(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF)
    assert tiers == {}
    assert scores["cer"] == 0.0
    assert scores["_incomplete"] == []


def test_the_scorer_cer_is_ignored_and_recomputed_from_our_alignment(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF, cer=0.2)
    assert scores["cer"] == 0.0
    assert tiers == {}
    bad_scores, bad_tiers = check(tmp_path, hyp="甲乙丙", cer=0.0)  # 打分端说 0，对齐说错
    assert bad_scores["cer"] > 0.5
    assert bad_tiers["cer_high"] == "hard"


TWENTY = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"  # 20 个互不相同的字
WRONG = "一二三四五六七八九十零"


def test_cer_above_half_is_hard_and_exactly_half_is_soft(tmp_path):
    _, at_half = check(tmp_path, ref=TWENTY, hyp=WRONG[:10] + TWENTY[10:])  # 10/20
    assert at_half == {"cer_high": "soft"}
    _, above = check(tmp_path, ref=TWENTY, hyp=WRONG[:11] + TWENTY[11:])  # 11/20
    assert above == {"cer_high": "hard"}


def test_tags_and_speaker_marks_in_the_target_do_not_count_against_a_perfect_transcript(tmp_path):
    text = "<|speaker:0|>你好呀[laughs]今天天气很好[long pause]我们去公园散步。"
    spoken = spoken_chars(text)
    wav = write_wav(tmp_path / "tags.wav", speech_like(0.25 * len(spoken)), SR)
    row = {
        "id": "tags",
        "hyp_text": " ".join(spoken),
        "hyp_norm": " ".join(spoken),
        "ref_norm": " ".join(text),  # 打分端的参考可能带着标签字符，这里不该用它
        "timestamps": None,
    }
    scores = analyze(wav, cer_text=text, reference_texts=[], finish_reason="stop", asr=row)
    assert label(scores, Thresholds()) == []
    assert scores["cer"] == 0.0
    assert scores["_incomplete"] == []


def test_the_hypothesis_is_compared_in_lowercase_against_the_target(tmp_path):
    wav = write_wav(tmp_path / "case.wav", speech_like(0.25 * 8), SR)
    row = {"id": "case", "hyp_text": "这个app很好用", "hyp_norm": " ".join("这个app很好用"), "ref_norm": " ".join("这个APP很好用")}
    scores = analyze(wav, cer_text="这个APP很好用", reference_texts=[], finish_reason="stop", asr=row)
    assert scores["cer"] == 0.0
    assert label(scores, Thresholds()) == []


def test_full_width_latin_in_the_target_matches_half_width_output_and_makes_the_target_mixed(tmp_path):
    # 目标里的全角「Ｇ」：和识别出的半角 g 按同一个字对齐（NFKC），且目标算混语种，不做语种判定
    text = "建议您清除缓存更换四Ｇ网络"
    wav = write_wav(tmp_path / "fw.wav", speech_like(0.25 * len(text)), SR)
    row = {
        "id": "fw",
        "hyp_text": " ".join("建议您清除缓存更换四g网络"),
        "hyp_norm": " ".join("建议您清除缓存更换四g网络"),
        "ref_norm": " ".join(text),
        "timestamps": None,
    }
    scores = analyze(wav, cer_text=text, reference_texts=[], finish_reason="stop", asr=row)
    assert scores["cer"] == 0.0
    assert "latin_words" not in scores
    assert "lang" in [item["check"] for item in scores["_not_evaluated"]]
    assert label(scores, Thresholds()) == []


def test_a_two_char_word_said_once_more_is_a_soft_repetition(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF.replace("我们", "我们我们"))
    assert scores["repeat_excess_chars"] == 2
    assert tiers["repeat_ngram"] == "soft"


def test_a_short_target_with_no_two_char_anchor_is_measured_but_not_judged_for_early_stop(tmp_path):
    # 3 字目标错 1 字：没有 ≥2 字连续匹配，目标又短于 ratio_min_chars；测量照记，早停不判
    # （道和到同读 dào，这里换成不同音的错字，测的还是「没有锚点」）
    scores, tiers = check(tmp_path, ref="知道了", hyp="知吃了")
    assert scores["early_stop_chars"] == 3
    assert scores["early_stop_anchored"] == 0.0
    assert "early_stop" not in tiers


def test_a_long_target_with_no_anchor_is_still_judged_for_early_stop(tmp_path):
    # 目标够长（≥ ratio_min_chars）：没有锚点也判；空输出就是早停
    scores, tiers = check(tmp_path, hyp="")
    assert scores["early_stop_anchored"] == 0.0
    assert scores["early_stop_chars"] == len(REF)
    assert tiers["early_stop"] == "hard"


def test_early_stop_drops_the_tail(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF[:6])
    assert scores["early_stop_chars"] == 7
    assert tiers["early_stop"] == "hard"


def test_early_stop_counts_the_target_after_the_last_matched_run_so_one_wrong_char_does_not_hide_it(tmp_path):
    # 丢掉目标末尾 6 字，再多认出 1 个错字：末尾仍有 6 个目标字没有对上
    scores, tiers = check(tmp_path, hyp=REF[:-6] + "嗯")
    assert scores["early_stop_chars"] == 6
    assert tiers["early_stop"] == "hard"


def test_words_dropped_in_the_middle_are_soft(tmp_path):
    scores, tiers = check(tmp_path, hyp="今天天气很好我们散步")
    assert scores["missing_run_chars"] == 3
    assert tiers["missing_run"] == "soft"
    assert "early_stop" not in tiers


def test_run_of_six_extra_characters_is_hard(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF + "啊" * 6)
    assert scores["insert_run_chars"] == 6
    assert tiers["insert_run"] == "hard"


def test_repeated_unit_absent_from_target_is_flagged(tmp_path):
    # 目标里「很好」出现一次；识别结果里连出 6 次，多出 5 次 = 10 个字
    scores, tiers = check(tmp_path, hyp="今天天气" + "很好" * 6)
    assert scores["repeat_excess_chars"] == 10
    assert tiers["repeat_ngram"] == "hard"
    assert scores["_evidence"]["repeat_unit"] == "很好"


def test_a_whole_sentence_said_twice_counts_as_a_repetition(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF + REF)
    assert scores["repeat_excess_chars"] == len(REF)
    assert tiers["repeat_ngram"] == "hard"


def test_repetition_present_in_target_is_not_flagged(tmp_path):
    ref = "我们我们我们一起走"
    scores, tiers = check(tmp_path, ref=ref, hyp=ref)
    assert "repeat_ngram" not in tiers
    assert scores["repeat_excess_chars"] == 0


def test_prompt_text_leaking_into_the_output(tmp_path):
    scores, tiers = check(tmp_path, hyp="欢迎收听" + REF, refs=["欢迎收听今天的节目"])
    assert scores["ref_leak_chars"] == 6
    assert tiers["ref_leak"] == "soft"
    assert scores["_evidence"]["ref_leak_text"] == "欢迎收听今天"


def test_prompt_text_that_is_also_in_the_target_is_not_a_leak(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF, refs=[REF[:6]])
    assert scores["ref_leak_chars"] == 0
    assert "ref_leak" not in tiers


def test_latin_words_in_a_pure_chinese_target_are_a_soft_signal(tmp_path):
    scores, tiers = check(tmp_path, hyp=REF, hyp_text="今天 OK 天气很好我们去公园散步 bye")
    assert scores["latin_words"] == 2
    assert tiers["lang_crosstalk"] == "soft"


def test_mixed_language_target_does_not_score_latin_words(tmp_path):
    scores, _ = check(tmp_path, ref="hello世界", hyp="hello世界", hyp_text="hello world 世界", cer_text="hello世界")
    assert "latin_words" not in scores
    assert "lang" in [item["check"] for item in scores["_not_evaluated"]]
    assert scores["_incomplete"] == []


def test_no_reference_text_means_no_leak_check(tmp_path):
    scores, _ = check(tmp_path, hyp=REF, refs=())
    assert "ref_leak_chars" not in scores
    assert "ref_leak" in [item["check"] for item in scores["_not_evaluated"]]
    assert "ref_leak" not in [item["check"] for item in scores["_incomplete"]]


def test_ratio_rules_wait_for_a_target_of_ten_characters(tmp_path):
    scores, tiers = check(tmp_path, ref="今天很好", hyp="今天")
    assert scores["early_stop_chars"] == 2
    assert "early_stop" not in tiers


def test_a_row_without_hyp_norm_is_incomplete_and_does_not_crash(tmp_path):
    wav = write_wav(tmp_path / "t.wav", speech_like(0.25 * len(REF)), SR)
    row = {"id": "t", "cer": 0.0, "hyp_text": REF, "ref_norm": " ".join(REF)}
    scores = analyze(wav, cer_text=REF, reference_texts=[], finish_reason="stop", asr=row)
    assert [item["check"] for item in scores["_incomplete"]] == ["transcript"]
    assert "hyp_norm" in scores["_incomplete"][0]["reason"]


def test_a_broken_transcript_without_reference_text_marks_ref_leak_as_not_evaluated(tmp_path):
    # 转写缺输入、又没有参考文字稿：ref_leak 既没跑也不是缺输入，要记为没跑（不进分母），不能什么都不记
    wav = write_wav(tmp_path / "t.wav", speech_like(0.25 * len(REF)), SR)
    scores = analyze(wav, cer_text=REF, reference_texts=[], finish_reason="stop", asr=None)
    assert "ref_leak" in [item["check"] for item in scores["_not_evaluated"]]
    assert "ref_leak" not in [item["check"] for item in scores["_incomplete"]]


def test_uppercase_in_the_output_matches_lowercase_in_the_target(tmp_path):
    wav = write_wav(tmp_path / "up.wav", speech_like(0.25 * 8), SR)
    row = {"id": "up", "hyp_text": "这个APP很好用", "hyp_norm": " ".join("这个APP很好用"), "ref_norm": " ".join("这个app很好用")}
    scores = analyze(wav, cer_text="这个app很好用", reference_texts=[], finish_reason="stop", asr=row)
    assert scores["cer"] == 0.0


def test_wrong_types_in_the_row_are_incomplete_not_a_crash(tmp_path):
    wav = write_wav(tmp_path / "t.wav", speech_like(0.25 * len(REF)), SR)
    row = {"id": "t", "cer": "abc", "hyp_text": 123, "hyp_norm": ["今"], "ref_norm": " ".join(REF), "timestamps": "x"}
    scores = analyze(wav, cer_text=REF, reference_texts=[], finish_reason="stop", asr=row)
    checks = sorted(item["check"] for item in scores["_incomplete"])
    assert checks == ["lang", "timestamps", "transcript"]


def test_an_empty_target_text_is_incomplete(tmp_path):
    # 目标只剩标签（去标签后没有字）：没有可比的参考，转写不完整；行里的 ref_norm 不看
    wav = write_wav(tmp_path / "t.wav", speech_like(0.25 * len(REF)), SR)
    row = {"id": "t", "cer": None, "hyp_text": REF, "hyp_norm": " ".join(REF), "ref_norm": ""}
    scores = analyze(wav, cer_text="[long pause]", reference_texts=[], finish_reason="stop", asr=row)
    assert [item["check"] for item in scores["_incomplete"]] == ["transcript"]


# 读音容忍：同音、多音字算匹配；声调不同、读音不同的错误照旧算错；cer 按字照旧，cer_pinyin 按读音


def test_homophones_are_not_a_transcript_error_but_the_per_character_cer_still_counts_them(tmp_path):
    # 工寮→公辽、雀跃→却越、观→关、她默默的→他默默地（的、地共用 di4）：逐字算错，读音都对
    ref = "工寮旁边雀跃着观看她默默的走过"
    hyp = "公辽旁边却越着关看他默默地走过"
    scores, tiers = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer"] > 0.4  # 按字 7/15
    assert scores["cer_pinyin"] == 0.0
    assert tiers == {}


def test_a_polyphonic_character_matches_on_a_reading_it_shares_with_the_other(tmp_path):
    # 的/地：di4 共用（的读 di4，词组表里有 19 次）；长/常：chang2 共用；行/形：xing2 共用（主读音）。按字各错一处，按读音都对
    ref = "他慢慢的走在很长的路上，行走的时候很安静"
    hyp = "他慢慢地走在很常的路上，形走的时候很安静"
    scores, tiers = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer"] > 0
    assert scores["cer_pinyin"] == 0.0
    assert tiers == {}


@pytest.mark.parametrize(("ref", "hyp"), [("慢慢的走", "慢慢地走"), ("走得快", "走的快"), ("小树长大", "小树常大"), ("银行门口", "银航门口"), ("高兴地笑", "高兴得笑")])
def test_polyphonic_characters_match_on_a_reading_their_phrases_use(tmp_path, ref, hyp):
    # 的/地 di4、得/的 de5、长/常 chang2、行/航 hang2、地/得 de5：词组表里常用的读音（地的轻声例外保留），算共用
    scores, _ = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer_pinyin"] == 0.0


@pytest.mark.parametrize(("ref", "hyp"), [("我们去大厅", "我们去太厅"), ("他说明天来", "他月明天来"), ("这件事了结了", "这件事料结了")])
def test_two_characters_that_share_only_a_rare_reading_do_not_match(tmp_path, ref, hyp):
    # 大/太：大 读 tài 词组里只有 1 次；说/月：说 读 yuè 只有 2 次；了/料：了 读 liào 只有 1 次。这些冷僻读音不算共用
    scores, _ = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer_pinyin"] == pytest.approx(1 / len(ref))


def test_a_run_of_missing_characters_is_not_split_by_a_same_sound_character(tmp_path):
    # 工人和公司都 → 工都：工、公同读 gōng（主读音）。漏的是「人和公司」四个字，要算成一段 4，不能被「公」拆成 3
    scores, _ = check(tmp_path, ref="工人和公司都", hyp="工都")
    assert scores["missing_run_chars"] == 4
    assert scores["cer_pinyin"] == pytest.approx(4 / 6)


def test_a_missing_run_inside_a_long_sentence_stays_one_run(tmp_path):
    # 「图书仪器也遭到」识别成「图书仪到」：漏的是「器也遭」三个字，要算成一段 3。「也」只有 ye3（词组表里没有 yi2），不会和「仪」配对拆开这一段
    ref = "迁移中部分教学设施图书仪器也遭到严重的损坏"
    scores, _ = check(tmp_path, ref=ref, hyp="迁移中部分教学设施图书仪到严重的损坏")
    assert scores["missing_run_chars"] == 3
    assert scores["cer_pinyin"] == pytest.approx(3 / len(ref))


def test_the_sandhi_readings_of_yi_still_match(tmp_path):
    # 「一」在阳、鹤前变调（一阳读 yì yáng，一鹤读 yí hè）：识别成翼、宜是对的，收窄读音后也要算对
    scores, _ = check(tmp_path, ref="字一阳号一鹤", hyp="字翼阳号宜贺")
    assert scores["cer_pinyin"] == 0.0


def test_a_wrong_tone_on_the_same_syllable_is_an_error(tmp_path):
    # 今→近（jin1/jin4）、很→恨（hen3/hen4）、气→七（qi4/qi1）：音节相同、调不同，读音不同，算错
    ref = "今天天气很好我们去公园散步"  # 13 字
    hyp = "近天天七恨好我们去公园散步"
    scores, tiers = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer_pinyin"] == pytest.approx(3 / 13)
    assert tiers == {"cer_high": "soft"}


def test_a_run_of_characters_with_different_sounds_is_still_flagged(tmp_path):
    # 「今天天气」整段换成四个读音都不同的字：4/13 按读音也算错，软标
    ref = "今天天气很好我们去公园散步"
    hyp = "一二三四很好我们去公园散步"
    scores, tiers = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["cer_pinyin"] == pytest.approx(4 / 13)
    assert tiers == {"cer_high": "soft"}


def test_a_homophone_of_a_repeated_target_word_is_not_a_repetition(tmp_path):
    # 目标「默默」识别成「漠漠」（同读 mo4）：不是复读。复读的单元比目标里的连续次数，也要按读音比
    ref = "我们一起去公园里默默地散步"
    hyp = "我们一起去公园里漠漠地散步"
    scores, tiers = check(tmp_path, ref=ref, hyp=hyp)
    assert scores["repeat_excess_chars"] == 0
    assert tiers == {}


def test_prompt_text_leak_stays_per_character_when_a_homophone_of_it_is_said(tmp_path):
    # 参考文字「工寮旁边的人」被说成「公辽旁边的人」：ref_leak 按字，只有「旁边的人」4 字是泄漏
    scores, _ = check(tmp_path, hyp="公辽旁边的人" + REF, refs=["工寮旁边的人"])
    assert scores["ref_leak_chars"] == 4

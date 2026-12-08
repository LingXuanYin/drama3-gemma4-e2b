"""Tests for datagen/rewrite.py: the three rule sets on hand-written samples, and apply_rewrites."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_fixtures import dialogue_for, synthetic_pool, synthetic_refs  # noqa: E402

from plan import CONFIGS, POINT_TAGS, build_plan, rewrite_tasks  # noqa: E402
import rewrite as rw  # noqa: E402


def pt_task(source, *, lo=1, hi=20):
    return {"task_id": "stats-pt-0001", "type": "point_tag", "source_text": source, "length_bucket": "le20",
            "constraints": {"tags_min": 1, "tags_max": 3, "allowed_tags": [f"[{t}]" for t in POINT_TAGS]}}


def ms_task(source, k=2, lo=21, hi=60):
    return {"task_id": "stats-ms-0001", "type": "multi_speaker", "source_text": source,
            "length_bucket": "21-60",
            "constraints": {"speakers": k, "speaker_ids": list(range(k)), "min_chars": lo, "max_chars": hi}}


def ce_task(source):
    return {"task_id": "stats-ce-0001", "type": "continuation_edit", "source_text": source,
            "length_bucket": "21-60", "constraints": {"edits": 1, "max_edit_chars": 8,
                                                      "ops": ["replace", "insert", "delete"]}}


def reason_of(task, text):
    outcome = rw.validate(task, text)
    assert not outcome.accepted, f"expected rejection for {text!r}"
    return outcome.reason


# ---- point tags -------------------------------------------------------------------------

def test_digits_and_latin_letters_are_rejected_outside_the_tags():
    # the scorer compares digits as written and reads any Latin letter as not pure Chinese
    # point-tag texts are checked against the source word for word, so a digit there is already a
    # structural rejection; the checks that can let a digit or a Latin letter through are the edits and the dialogues
    assert "digits or Latin" in reason_of(ce_task("周三的会议改到周四下午。"), "周三的会议改到周4下午。")
    assert "digits or Latin" in reason_of(ce_task("请把文件发给我一下。"), "请把PDF发给我一下。")
    assert "digits or Latin" in reason_of(
        ms_task("明天早上七点出发，别迟到。", lo=1, hi=20), "<|speaker:0|> 明天早上七点出发。 <|speaker:1|> 好，别迟到2次。")
    # the letters and digits inside the markup are not speech
    assert rw.validate(pt_task("今天天气很好，我们去公园吧。"), "今天天气很好，[laughs]我们去公园吧。").accepted
    assert rw.validate(ms_task("明天早上七点出发，别迟到。", lo=1, hi=20),
                       "<|speaker:0|> 明天早上七点出发。 <|speaker:1|> 好，别迟到。").accepted


def test_point_tag_inserted_at_a_word_position_is_accepted():
    out = rw.validate(pt_task("今天天气很好，我们去公园吧。"), "今天天气很好，[laughs]我们去公园吧。")
    assert out.accepted and out.detail["tags"] == ["[laughs]"]


def test_point_tag_text_with_a_changed_character_is_rejected():
    assert "differs" in reason_of(pt_task("今天天气很好，我们去公园吧。"), "今天天气很好，[laughs]我们去公园玩吧。")


def test_point_tag_count_must_be_between_one_and_three():
    src = "我们去公园吧。"
    assert "0 point tags" in reason_of(pt_task(src), src)
    four = "[laughs]我[sighs]们[pause]去[gasps]公园吧。"
    assert "4 point tags" in reason_of(pt_task(src), four)


def test_point_tag_outside_the_allowed_list_is_rejected():
    assert "not in the allowed list" in reason_of(pt_task("我们去公园吧。"), "我们去[yawns]公园吧。")


def test_point_tag_with_speaker_markup_or_unbalanced_brackets_is_rejected():
    assert "markup" in reason_of(pt_task("我们去公园吧。"), "<|speaker:0|> 我们去[laughs]公园吧。")
    assert "unbalanced" in reason_of(pt_task("我们去公园吧。"), "我们去[laughs公园吧。")


def test_a_space_next_to_a_point_tag_is_ignored_in_the_comparison():
    assert rw.validate(pt_task("Well fine, you win."), "Well [sighs] fine, you win.").accepted
    assert rw.validate(pt_task("今天天气很好，我们去公园散步吧。"), "今天天气很好， [laughs] 我们去公园散步吧。").accepted


def test_a_space_inside_chinese_text_is_rejected_even_when_the_comparison_ignores_spaces():
    assert "outside Chinese" in reason_of(pt_task("今天天气很好，我们去公园散步吧。"), "今天天 气很好，[laughs]我们去公园散步吧。")


def test_every_allowed_point_tag_is_one_of_the_seven_in_the_brief():
    assert POINT_TAGS == ("laughs", "sighs", "pause", "gasps", "clears throat", "hesitates", "coughs")


# ---- multi-speaker ----------------------------------------------------------------------

SRC_MS = "我们明天早上七点出发去火车站，别迟到了。"


def test_two_speaker_dialogue_within_bucket_is_accepted_and_canonicalised():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:1|>好的，别迟到了。"
    out = rw.validate(ms_task(SRC_MS), text)
    assert out.accepted
    assert out.text == "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了。"
    assert [s["speaker"] for s in out.detail["segments"]] == [0, 1]


def test_speakers_must_be_contiguous_from_zero():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:2|> 好的，别迟到了。"
    assert "speakers used [0, 2]" in reason_of(ms_task(SRC_MS), text)


def test_a_single_speaker_is_not_a_dialogue_for_a_two_speaker_task():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站，别迟到了。"
    assert "speakers used [0]" in reason_of(ms_task(SRC_MS), text)


def test_three_speakers_must_all_be_used():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了。"
    assert "need exactly [0, 1, 2]" in reason_of(ms_task(SRC_MS, k=3), text)


def test_multi_speaker_rejects_bracket_tags_and_untagged_starts():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站[sighs]。 <|speaker:1|> 好的，别迟到了。"
    assert "bracket" in reason_of(ms_task(SRC_MS), text)
    assert "must start" in reason_of(ms_task(SRC_MS), "我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了。")


def test_speaker_number_above_fifteen_is_rejected():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:16|> 好的，别迟到了。"
    assert "not canonical 0-15" in reason_of(ms_task(SRC_MS), text)


def test_total_length_outside_the_bucket_is_rejected():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站，" + "很长很长" * 13 + " <|speaker:1|> 好的。"  # > 60 chars
    assert "outside 21-60" in reason_of(ms_task(SRC_MS), text)


def test_content_that_drifts_from_the_source_is_rejected():
    text = "<|speaker:0|> 天空中飘着白云和风筝。 <|speaker:1|> 海边的渔船正在返航。"
    assert "drifts" in reason_of(ms_task(SRC_MS), text)


def test_a_line_break_in_a_rewrite_is_rejected():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站。\n<|speaker:1|> 好的，别迟到了。"
    assert "line break" in reason_of(ms_task(SRC_MS), text)


def test_a_speaker_name_in_front_of_a_line_is_rejected():
    text = "<|speaker:0|> 甲：我们明天早上七点出发去火车站。 <|speaker:1|> 乙：好的，别迟到了。"
    assert "speaker name" in reason_of(ms_task(SRC_MS), text)


def test_stage_directions_and_markdown_are_not_speech():
    stage = "<|speaker:0|> （小声地）我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了。"
    assert "outside Chinese" in reason_of(ms_task(SRC_MS), stage)
    bold = "<|speaker:0|> **我们明天早上七点出发去火车站。** <|speaker:1|> 好的，别迟到了。"
    assert "outside Chinese" in reason_of(ms_task(SRC_MS), bold)


def test_each_speaker_needs_a_complete_sentence():
    text = "<|speaker:0|> 我们明天早上七点出发去火车站， <|speaker:1|> 别迟到了，火车可不等人。"
    assert "sentence-final" in reason_of(ms_task(SRC_MS), text)


def test_added_characters_are_capped_so_an_unrelated_topic_cannot_be_appended():
    text = ("<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了，火车可不等人。"
            " <|speaker:0|> 对了昨天的球赛你看了没有真是精彩极了我激动了一夜。")
    src = "我们明天早上七点出发去火车站，别迟到了，火车可不等人。"
    assert "new characters" in reason_of(ms_task(src), text)


def test_a_short_source_gets_a_lower_similarity_floor_and_a_long_one_does_not():
    assert rw.similarity_floor("我们明天早上七点出发去火车站。") == 0.5
    assert rw.similarity_floor("我们明天早上七点出发去火车站，别迟到了，火车可不等人。") == 0.6
    # similarity 0.59 between a 14-character source and a shortened dialogue: accepted for a short source
    src = "我们明天早上七点出发去火车站。"
    text = "<|speaker:0|> 明天早上七点出发。 <|speaker:1|> 好，别迟到了。"
    assert rw.validate(ms_task(src, lo=1, hi=20), text).accepted


def test_a_three_speaker_dialogue_may_drop_modifiers_to_fit_twenty_characters():
    # 20 characters, no comma to cut at: three lines with their marks would be 23 characters, so two
    # modifiers go; the content stays (similarity 0.89, above the 0.5 floor for a source of 20 characters)
    src = "明天早上七点我们在火车站门口集合别迟到了"
    text = "<|speaker:0|> 明天七点。 <|speaker:1|> 我们在火车站集合。 <|speaker:2|> 别迟到了。"
    assert rw.validate(ms_task(src, k=3, lo=1, hi=20), text).accepted


# ---- continuation edits -----------------------------------------------------------------

def test_one_word_replacement_is_accepted_and_recorded_with_its_position():
    out = rw.validate(ce_task("周三的会议改到周四下午。"), "周四的会议改到周四下午。")
    assert out.accepted
    assert out.detail["edit"] == {"op": "replace", "start": 1, "end": 2, "before": "三", "after": "四"}


def test_phrase_insertion_is_accepted():
    out = rw.validate(ce_task("今天下午三点开会。"), "今天下午三点准时开会。")
    assert out.accepted and out.detail["edit"]["op"] == "insert"


def test_phrase_deletion_is_accepted():
    out = rw.validate(ce_task("今天下午三点准时开会。"), "今天下午三点开会。")
    assert out.accepted and out.detail["edit"]["op"] == "delete"


def test_a_one_word_replacement_whose_words_share_a_character_is_accepted():
    # 高兴 -> 兴奋 and 上海 -> 海南 each change one word; the shared character is inside the span
    out = rw.validate(ce_task("他今天很高兴地回家了。"), "他今天很兴奋地回家了。")
    assert out.accepted and out.detail["edit"] == {"op": "replace", "start": 4, "end": 6, "before": "高兴", "after": "兴奋"}
    assert rw.validate(ce_task("我们明天去上海开会。"), "我们明天去海南开会。").accepted


def test_two_changes_with_two_kept_characters_between_them_are_two_places_and_rejected():
    # 明天早上七点 -> 今天早上八点: the span from the first change to the second keeps 天早上 in between
    src = "我们明天早上七点在公司门口集合出发"
    assert "two places" in reason_of(ce_task(src), "我们今天早上八点在公司门口集合出发")
    assert rw.validate(ce_task("他今天很高兴地回家了，还吃了晚饭。"), "他今天很兴奋地回家了，还吃了晚饭。").accepted


def test_two_separated_changes_make_one_span_too_long_to_accept():
    # the span runs from the first change to the second: 8 characters removed, over the half-of-source limit
    assert "too long" in reason_of(ce_task("周三的会议改到周四下午。"), "周四的会议改到周五下午。")


def test_no_change_and_overlong_change_are_rejected():
    assert "no change" in reason_of(ce_task("周三的会议改到周四下午。"), "周三的会议改到周四下午。")
    long_text = "周三的会议" + "非常非常重要的" * 2 + "改到周四下午。"
    assert "too long" in reason_of(ce_task("周三的会议改到周四下午。"), long_text)


def test_punctuation_only_change_is_rejected():
    assert "punctuation" in reason_of(ce_task("周三的会议改到周四下午。"), "周三的会议改到周四下午！")


def test_a_traditional_to_simplified_swap_is_not_an_edit():
    assert "traditional" in reason_of(ce_task("我们去公园散步吧。"), "我们去公園散步吧。")


def test_a_change_longer_than_half_the_source_is_rejected():
    src = "会议改到周四下午三点开始。"  # 13 characters: half is 6
    assert "too long" in reason_of(ce_task(src), "会议改到周四下午三点经过大家同意后开始。")  # 7 added
    assert rw.validate(ce_task(src), "会议改到周四下午三点经过大家同意开始。").accepted  # 6 added


def test_emoji_and_line_breaks_are_not_speech():
    src = "今天天气很好，我们去公园散步吧。"
    assert not rw.validate(ce_task(src), "今天天气很好，我们去公园散步吧。😀").accepted  # an emoji is not speech
    assert "line break" in reason_of(ce_task(src), "今天天气很好，\n我们去公园玩耍吧。")


# ---- apply_rewrites end to end on a small plan ---------------------------------------------

@pytest.fixture(scope="module")
def small_plan():
    pool = synthetic_pool()
    return build_plan(
        config=CONFIGS["stats"], total=20, seed=3, pool_records=pool,
        refs_by_source=synthetic_refs(), exclusions=set(),
    )


def _valid_rewrite(task):
    src = task["source_text"]
    if task["type"] == "point_tag":
        return src[:1] + "[laughs]" + src[1:]
    if task["type"] == "multi_speaker":
        return dialogue_for(src, task["constraints"]["speakers"])
    first = src[0]
    return ("好" if first != "好" else "对") + src[1:]


def test_apply_accepts_valid_rewrites_and_builds_the_complete_request_set(small_plan):
    tasks = rewrite_tasks(small_plan)
    rewrites = {t["task_id"]: _valid_rewrite(t) for t in tasks}
    result = rw.apply_rewrites(small_plan, rewrites)
    assert not result["rejected"], result["rejected"]
    assert result["missing"] == []
    kinds = {r["type"] for r in result["accepted"]}
    assert kinds == {"point_tag", "multi_speaker", "continuation_edit"}
    ids = [r["id"] for r in result["requests"]]
    assert ids == sorted(ids)
    vc_and_stage1 = [r for r in result["requests"] if r["meta"]["ability"] in ("voice_cloning",)
                     or r["meta"].get("stage") == 1]
    assert len(vc_and_stage1) == sum(1 for i in small_plan.items if i["ability"] in ("voice_cloning", "continuation_edit"))
    ms_rows = [r for r in result["requests"] if r["meta"]["ability"] == "multi_speaker"]
    for row in ms_rows:
        assert [s["speaker"] for s in row["meta"]["speakers"]] == list(range(len(row["meta"]["speakers"])))
        for i, ref in enumerate(row["references"]):
            assert ref["text"].startswith(f"<|speaker:{i}|> ")
    pt_rows = [r for r in result["requests"] if r["meta"]["ability"] == "point_tag"]
    assert all(r["meta"]["tags"] == ["[laughs]"] for r in pt_rows)


def test_apply_reports_rejections_with_reasons_and_leaves_them_out(small_plan):
    tasks = rewrite_tasks(small_plan)
    rewrites = {t["task_id"]: _valid_rewrite(t) for t in tasks}
    bad = next(t for t in tasks if t["type"] == "point_tag")
    rewrites[bad["task_id"]] = bad["source_text"]  # no tag at all
    result = rw.apply_rewrites(small_plan, rewrites)
    assert [r["task_id"] for r in result["rejected"]] == [bad["task_id"]]
    assert "0 point tags" in result["rejected"][0]["reason"]
    assert bad["task_id"] not in {r["id"] for r in result["requests"]}


def test_apply_lists_tasks_without_a_rewrite_as_missing(small_plan):
    tasks = rewrite_tasks(small_plan)
    some = tasks[0]["task_id"]
    result = rw.apply_rewrites(small_plan, {some: _valid_rewrite(tasks[0])})
    assert len(result["missing"]) == len(tasks) - 1


def test_rewrites_for_unknown_tasks_are_an_error(small_plan):
    with pytest.raises(ValueError, match="not in this plan"):
        rw.apply_rewrites(small_plan, {"stats-pt-9999": "x"})


def test_read_rewrites_later_files_override_earlier(tmp_path):
    first = tmp_path / "rewrites.jsonl"
    second = tmp_path / "rewrites_retry.jsonl"
    first.write_text('{"task_id": "a", "text": "old"}\n{"task_id": "b", "text": "keep"}\n', encoding="utf-8")
    second.write_text('{"task_id": "a", "text": "new"}\n', encoding="utf-8")
    assert rw.read_rewrites([first, second]) == {"a": "new", "b": "keep"}


def test_read_rewrites_accepts_a_byte_order_mark_at_the_start_of_the_file(tmp_path):
    path = tmp_path / "rewrites.jsonl"
    path.write_bytes('﻿{"task_id": "a", "text": "x"}\n'.encode("utf-8"))
    assert rw.read_rewrites([path]) == {"a": "x"}


def test_read_rewrites_reads_a_raw_line_separator_inside_a_text(tmp_path):
    path = tmp_path / "rewrites_retry_hand.jsonl"
    path.write_text('{"task_id": "a", "text": "今天 好"}\n', encoding="utf-8")  # a raw U+2028 is valid JSON
    assert rw.read_rewrites([path]) == {"a": "今天 好"}


# ---- the rules added for the local rewriter: the last tag needs words after it; an edit must change the sound ----

PT_SENTENCE = "今天天气很好，我们去公园散步吧。"
CE_SENTENCE = "他今天很高兴地回家了，还吃了晚饭。"


def test_a_point_tag_at_the_end_of_the_text_is_rejected():
    reason = reason_of(pt_task(PT_SENTENCE), PT_SENTENCE + "[pause]")
    assert "no words after the last point tag" in reason


def test_a_last_point_tag_followed_only_by_punctuation_is_rejected():
    reason = reason_of(pt_task(PT_SENTENCE), "今天天气很好，我们去公园散步吧[sighs]。")
    assert "no words after the last point tag" in reason


def test_point_tags_with_words_after_the_last_one_are_accepted():
    assert rw.validate(pt_task(PT_SENTENCE), "今天天气很好，[laughs]我们去公园[sighs]散步吧。").accepted
    assert rw.validate(pt_task(PT_SENTENCE), "[sighs]今天天气很好，我们去公园散步吧。").accepted


def test_only_the_last_point_tag_is_checked_for_words_after_it():
    reason = reason_of(pt_task(PT_SENTENCE), "今天[laughs]天气很好，我们去公园散步吧[sighs]。")
    assert "no words after the last point tag" in reason


def test_an_edit_that_keeps_the_sentence_sound_is_rejected():
    # 他 -> 她 (tā, the same); 好 -> 号 (hǎo -> hào: tone only); 份 -> 分 (fèn -> fēn); 结 -> 接 (jié -> jiē)
    pairs = [(CE_SENTENCE, "她今天很高兴地回家了，还吃了晚饭。"),
             ("好的，我知道了。", "号的，我知道了。"),
             ("这是我的份，你拿去吧。", "这是我的分，你拿去吧。"),
             ("我们结束了今天的会。", "我们接束了今天的会。")]
    for source, text in pairs:
        task = ce_task(source)
        assert "changes no sound" in reason_of(task, text), (source, text)


def test_a_change_between_de_di_and_de_is_rejected_though_the_sound_differs():
    # 地 (di) -> 的 (de): the sentence's toneless sequence changes, but only 的地得 changed
    reason = reason_of(ce_task(CE_SENTENCE), "他今天很高兴的回家了，还吃了晚饭。")
    assert "only 的地得 changed" in reason


def test_a_change_of_words_that_sounds_different_is_still_accepted():
    assert rw.validate(ce_task(CE_SENTENCE), "他今天很兴奋地回家了，还吃了晚饭。").accepted

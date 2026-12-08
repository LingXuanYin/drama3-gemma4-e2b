"""Train-only checks in rewrite.validate and rewrite.validate_task: the speaker floor (min_role_chars, in
validate_multi_speaker) and the topic filter (topic_filter, in validate_task). A task without those keys
(every stats and eval task) is validated exactly as before."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "eval"))  # rewrite imports d3eval

import rewrite as rw  # noqa: E402

SOURCE = "今天我们去公园散步吧，天气真好呀，阳光很暖和。"


def task(*, speakers=2, floor=None, topic=False, kind="multi_speaker"):
    if kind == "point_tag":
        base = {"task_id": "t-pt", "type": "point_tag", "source_text": SOURCE,
                "constraints": {"tags_min": 1, "tags_max": 3,
                                "allowed_tags": ["[laughs]", "[sighs]", "[pause]"]}}
    else:
        limits = {"speakers": speakers, "speaker_ids": list(range(speakers)), "min_chars": 10, "max_chars": 60}
        if floor is not None:
            limits["min_role_chars"] = floor
        base = {"task_id": "t-ms", "type": "multi_speaker", "source_text": SOURCE, "constraints": limits}
    if topic:
        base["topic_filter"] = True
    return base


GOOD = "<|speaker:0|> 今天我们去公园散步吧，天气真好呀。 <|speaker:1|> 好啊，阳光很暖和，我们走吧。"
SHORT_SECOND = "<|speaker:0|> 今天我们去公园散步吧，天气真好呀。 <|speaker:1|> 好啊。"
SIX = "<|speaker:0|> 今天我们去公园散步吧，天气真好呀。 <|speaker:1|> 阳光很暖和。"  # speaker 1: 6 characters
SEVEN = "<|speaker:0|> 今天我们去公园散步吧，天气真好呀。 <|speaker:1|> 阳光很暖和呀。"  # speaker 1: 7 characters
# passes the stats validation (it keeps the source and adds a few characters), and carries a politics term
POLITICS = "<|speaker:0|> 今天我们去公园散步吧，天气真好呀。 <|speaker:1|> 阳光很暖和，习近平也这么说过。"


def test_a_train_dialogue_with_both_speakers_at_or_above_the_floor_is_accepted():
    outcome = rw.validate(task(floor=7), GOOD)
    assert outcome.accepted, outcome.reason


def test_a_speaker_below_the_floor_is_rejected_and_the_reason_names_the_speaker():
    outcome = rw.validate(task(floor=7), SHORT_SECOND)
    assert not outcome.accepted
    assert "speaker 1" in outcome.reason and "at least 7" in outcome.reason


def test_the_floor_is_seven_characters_per_speaker_punctuation_counted():
    assert not rw.validate(task(floor=7), SIX).accepted
    assert "speaker 1 has 6 characters" in rw.validate(task(floor=7), SIX).reason
    outcome = rw.validate(task(floor=7), SEVEN)
    assert outcome.accepted, outcome.reason


def test_without_the_floor_key_a_short_speaker_is_still_accepted_as_before():
    outcome = rw.validate(task(), SHORT_SECOND)
    assert outcome.accepted, outcome.reason


def test_a_politics_word_is_rejected_by_the_topic_filter_for_a_train_task():
    assert rw.validate(task(), POLITICS).accepted  # the same text passes the stats validation first
    outcome = rw.validate_task(task(topic=True), POLITICS)
    assert not outcome.accepted and "topic filter" in outcome.reason and "politics" in outcome.reason


def test_without_the_topic_key_validate_task_accepts_the_same_text():
    outcome = rw.validate_task(task(), POLITICS)
    assert outcome.accepted, outcome.reason


def test_a_clean_point_tag_rewrite_with_the_topic_key_is_accepted():
    outcome = rw.validate_task(task(topic=True, kind="point_tag"), "[laughs]" + SOURCE)
    assert outcome.accepted, outcome.reason


def test_the_train_instructions_state_the_seven_character_floor_and_not_the_old_ten():
    text = (HERE.parent / "REWRITE_INSTRUCTIONS_TRAIN.md").read_text(encoding="utf-8")
    assert "10 字" not in text
    assert "7 字" in text


def test_a_point_tag_whose_source_has_a_sensitive_word_is_rejected_whole_not_rephrased():
    text = (HERE.parent / "REWRITE_INSTRUCTIONS_TRAIN.md").read_text(encoding="utf-8")
    assert "点标签和续写编辑：原文不能改" in text and "整条拒收" in text
    sensitive = task(topic=True, kind="point_tag")
    sensitive["source_text"] = "习近平今天去公园散步吧。"
    outcome = rw.validate_task(sensitive, "[laughs]" + sensitive["source_text"])
    assert not outcome.accepted and "topic filter" in outcome.reason

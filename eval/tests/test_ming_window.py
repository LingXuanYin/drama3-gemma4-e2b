"""Ming-Freeform edit window: the window rule, frame conversion, frames_hint, and the aligner unit mapping."""

from __future__ import annotations

import math

import pytest

from d3eval.ming_window import (
    FPS,
    INSERTION_BOUNDARY,
    INSERTION_PREVIOUS,
    OP_DELETION,
    OP_INSERTION,
    OP_SUBSTITUTION,
    AlignmentMismatch,
    WindowError,
    char_times,
    frame_span,
    kept_chars,
    plan_window,
    uniform_char_times,
)


def even_times(text: str, step: float = 0.2):
    """One kept character per `step` seconds, back to back, starting at 0."""
    n = len(kept_chars(text))
    return [(i * step, (i + 1) * step) for i in range(n)]


DURATION = 10.0


def test_fps_is_44100_over_2048():
    assert FPS == pytest.approx(44100 / 2048)
    assert FPS == pytest.approx(21.5332, abs=1e-4)


def test_kept_chars_ignore_punctuation_and_spaces():
    assert kept_chars("你好，世界！ ab-1") == list("你好世界ab1")


def test_insertion_in_the_middle_boundary_window_is_empty_at_the_point():
    src, tgt = "今天天气好", "今天的天气好"
    times = even_times(src)
    plan = plan_window(src, tgt, times, DURATION, insertion=INSERTION_BOUNDARY)
    assert plan.op == OP_INSERTION
    assert (plan.start, plan.end) == (2, 2)
    assert plan.new_text == "的"
    assert plan.source_window == ""
    # window sits between char 1 (ends at 0.4 s) and char 2 (starts at 0.4 s)
    assert plan.window_start_s == pytest.approx(0.4)
    assert plan.window_end_s == pytest.approx(0.4)
    assert plan.prefix_frames == math.floor(0.4 * FPS)
    assert plan.suffix_frames == math.ceil(0.4 * FPS)
    assert plan.frames_hint >= 1


def test_insertion_previous_switch_covers_the_char_before():
    src, tgt = "今天天气好", "今天的天气好"
    plan = plan_window(src, tgt, even_times(src), DURATION, insertion=INSERTION_PREVIOUS)
    assert (plan.start, plan.end) == (1, 2)
    assert plan.source_window == "天"
    assert plan.new_text == "天的"


def test_insertion_at_start_and_end_of_the_text():
    src = "今天好"
    times = even_times(src)
    at_start = plan_window("今天好", "明今天好", times, DURATION)
    assert (at_start.start, at_start.end) == (0, 0)
    assert at_start.new_text == "明"
    assert at_start.window_start_s == 0.0
    assert at_start.window_end_s == pytest.approx(0.0)  # first char starts at 0 s

    at_end = plan_window("今天好", "今天好真", times, DURATION)
    assert (at_end.start, at_end.end) == (3, 3)
    assert at_end.new_text == "真"
    assert at_end.window_start_s == pytest.approx(0.6)  # last char ends at 0.6 s
    assert at_end.window_end_s == DURATION  # no next char: clip end

    prev_end = plan_window("今天好", "今天好真", times, DURATION, insertion=INSERTION_PREVIOUS)
    assert (prev_end.start, prev_end.end) == (2, 3)
    assert prev_end.new_text == "好真"


def test_deletion_in_the_middle_takes_the_char_before():
    src, tgt = "在此奉劝大家别乱打美白针", "在此奉劝别乱打美白针"
    plan = plan_window(src, tgt, even_times(src), DURATION)
    assert plan.op == OP_DELETION
    assert plan.source_window == "劝大家"  # the unchanged 劝 before the two deleted characters
    assert plan.new_text == "劝"
    assert plan.start == 3 and plan.end == 6


def test_deletion_at_the_start_takes_the_char_after():
    src, tgt = "ABCD", "BCD"
    plan = plan_window(src, tgt, even_times(src), DURATION)
    assert plan.op == OP_DELETION
    assert (plan.start, plan.end) == (0, 2)
    assert plan.source_window == "AB"
    assert plan.new_text == "B"


def test_deletion_at_the_end_takes_the_char_before():
    src, tgt = "ABCD", "ABC"
    plan = plan_window(src, tgt, even_times(src), DURATION)
    assert plan.op == OP_DELETION
    assert (plan.start, plan.end) == (2, 4)
    assert plan.source_window == "CD"
    assert plan.new_text == "C"  # the unchanged character before the deleted D


def test_substitution_window_is_the_changed_span_only():
    src, tgt = "我喜欢猫", "我喜欢狗"
    plan = plan_window(src, tgt, even_times(src), DURATION)
    assert plan.op == OP_SUBSTITUTION
    assert (plan.start, plan.end) == (3, 4)
    assert plan.source_window == "猫"
    assert plan.new_text == "狗"
    assert plan.frames_hint == max(1, round((plan.suffix_frames - plan.prefix_frames) * 1 / 1))


def test_multi_character_change_spans_first_to_last_difference():
    src, tgt = "这是一个测试句子", "这是新的测试句子呢"
    plan = plan_window(src, tgt, even_times(src), DURATION)
    assert plan.op == OP_SUBSTITUTION
    # first difference is 一 (index 2), last is the appended 呢; the unchanged 测试句子 lies inside
    assert (plan.start, plan.end) == (2, 8)
    assert plan.new_text == "新的测试句子呢"


def test_punctuation_only_change_is_not_an_edit():
    with pytest.raises(WindowError):
        plan_window("你好，世界", "你好世界", even_times("你好世界"), DURATION)


def test_identical_text_is_not_an_edit():
    with pytest.raises(WindowError):
        plan_window("你好", "你好", even_times("你好"), DURATION)


def test_deleting_the_whole_clip_has_no_neighbour():
    with pytest.raises(WindowError):
        plan_window("你好", "", even_times("你好"), DURATION)


def test_times_must_match_the_kept_characters():
    with pytest.raises(AlignmentMismatch):
        plan_window("你好世界", "你世界", even_times("你好"), DURATION)


def test_frame_span_floor_ceil_and_cap():
    assert frame_span(0.0, 0.1, 10.0) == (0, math.ceil(0.1 * FPS))
    prefix, suffix = frame_span(1.0, 1.5, 10.0)
    assert prefix == math.floor(1.0 * FPS)
    assert suffix == math.ceil(1.5 * FPS)
    # end past the clip is capped at the whole frames of the clip
    _, capped = frame_span(0.5, 99.0, 2.0)
    assert capped == math.floor(2.0 * FPS)
    # a window starting after the cap never gives prefix > suffix
    prefix, suffix = frame_span(5.0, 5.0, 2.0)
    assert prefix <= suffix


def test_char_times_splits_a_word_unit_evenly():
    units = [{"text": "今天", "start_s": 0.0, "end_s": 0.4}, {"text": "好", "start_s": 0.4, "end_s": 0.6}]
    assert char_times(units, "今天好", DURATION) == [
        (pytest.approx(0.0), pytest.approx(0.2)),
        (pytest.approx(0.2), pytest.approx(0.4)),
        (pytest.approx(0.4), pytest.approx(0.6)),
    ]


def test_char_times_skips_punctuation_units_and_rejects_mismatch():
    units = [{"text": "你", "start_s": 0.0, "end_s": 0.2}, {"text": "，", "start_s": 0.2, "end_s": 0.2},
             {"text": "好", "start_s": 0.2, "end_s": 0.4}]
    assert len(char_times(units, "你好", DURATION)) == 2
    with pytest.raises(AlignmentMismatch):
        char_times(units, "你坏", DURATION)


def test_char_times_rejects_units_past_the_clip_end():
    units = [{"text": "你", "start_s": 0.0, "end_s": 3000.0}]  # milliseconds in a 2 s clip
    with pytest.raises(AlignmentMismatch):
        char_times(units, "你", 2.0)


def test_uniform_char_times_are_an_even_split():
    times = uniform_char_times("你好世界", 4.0)
    assert times == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]

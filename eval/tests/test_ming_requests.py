"""Ming-Freeform request rows: the infill fields, frames, meta, the timing modes, skips, and the set files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval.ming_items import Item, align_inputs
from d3eval.ming_requests import (
    ABILITY,
    SAMPLING,
    TIMING_FORCED,
    TIMING_UNIFORM,
    build,
    forced_timing,
    read_alignment,
    request_row,
    set_dir,
    write_set,
)
from d3eval.ming_window import FPS, INSERTION_BOUNDARY, INSERTION_PREVIOUS, kept_chars, uniform_char_times

WAV = Path("D:/bench/wavs/00000001-00000001.wav")


def make_item(source: str, target: str, op: str = "sub", split: str = "open", file_name: str = "00000001-00000001") -> Item:
    return Item(
        id=f"ming-{split}-{op}-{file_name}",
        split=split,
        op=op,
        file_name=file_name,
        wav=WAV,
        instruction="test instruction",
        source_text=source,
        target_text=target,
    )


def test_request_row_has_the_infill_fields_and_sampling():
    source, target = "我喜欢猫", "我喜欢狗"
    times = uniform_char_times(source, 4.0)  # one second per character
    row = request_row(make_item(source, target), times, 4.0, timing=TIMING_UNIFORM, insertion=INSERTION_BOUNDARY)
    assert row["id"] == "ming-open-sub-00000001-00000001"
    assert row["text"] == target
    assert row["references"] == [] and row["previous_takes"] == []
    assert row["infill"]["source"] == {"audio_path": WAV.as_posix()}
    # window is the char 猫 at [3, 4): 3.0 s to 4.0 s
    assert row["infill"]["prefix_frames"] == int(3.0 * FPS)
    # the end is capped at the clip's whole frames: floor(4.0 s * FPS)
    assert row["infill"]["suffix_frames"] == int(4.0 * FPS)
    assert isinstance(row["infill"]["prefix_frames"], int) and isinstance(row["infill"]["suffix_frames"], int)
    assert row["infill"]["frames_hint"] >= 1
    assert row["sampling"] == SAMPLING
    assert row["sampling"]["temperature"] == 0.7 and row["sampling"]["top_p"] == 0.7 and row["sampling"]["top_k"] == 30


def test_request_meta_carries_op_split_wav_texts_and_cer_text():
    source, target = "在此奉劝大家别乱打美白针", "在此奉劝别乱打美白针"
    item = make_item(source, target, op="del", split="basic")
    times = uniform_char_times(source, 11.0)
    row = request_row(item, times, 11.0, timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    meta = row["meta"]
    assert row["meta"]["ability"] == ABILITY == "continuation_edit"
    assert meta["split"] == "basic"
    assert meta["op"] == "deletion"
    assert meta["item_id"] == "00000001-00000001"
    assert meta["source_wav"] == WAV.as_posix()
    assert meta["source_text"] == source
    assert meta["target_text"] == target
    assert meta["cer_text"] == target
    assert meta["window_op"] == "deletion"
    assert meta["window"]["source_text"] == "劝大家"
    assert meta["window"]["new_text"] == "劝"
    assert meta["timing"] == TIMING_FORCED
    assert meta["insertion_window"] == INSERTION_BOUNDARY


def test_frames_hint_for_a_deletion_matches_native_sets_formula():
    source, target = "在此奉劝大家别乱打美白针", "在此奉劝别乱打美白针"
    times = uniform_char_times(source, 11.0)
    plan_row = request_row(make_item(source, target, op="del"), times, 11.0, timing=TIMING_UNIFORM, insertion=INSERTION_BOUNDARY)
    frames = plan_row["infill"]["suffix_frames"] - plan_row["infill"]["prefix_frames"]
    # window 劝大家 (3 chars) -> new span 劝 (1 char): hint = round(window frames * 1 / 3), min 1
    assert plan_row["infill"]["frames_hint"] == max(1, round(frames * 1 / 3))


def test_insertion_default_is_boundary_and_switch_is_recorded():
    source, target = "今天天气好", "今天的天气好"
    times = uniform_char_times(source, 5.0)
    boundary = request_row(make_item(source, target, op="ins"), times, 5.0, timing=TIMING_UNIFORM, insertion=INSERTION_BOUNDARY)
    previous = request_row(make_item(source, target, op="ins"), times, 5.0, timing=TIMING_UNIFORM, insertion=INSERTION_PREVIOUS)
    assert boundary["meta"]["window"]["source_text"] == ""
    assert previous["meta"]["window"]["source_text"] == "天"
    assert boundary["meta"]["insertion_window"] == INSERTION_BOUNDARY
    assert previous["meta"]["insertion_window"] == INSERTION_PREVIOUS
    assert boundary["infill"]["frames_hint"] >= 1
    assert previous["infill"]["frames_hint"] >= 1


def test_build_skips_items_without_a_window_and_counts_op_mismatches():
    good = make_item("我喜欢猫", "我喜欢狗", op="sub")
    no_change = make_item("我喜欢猫", "我喜欢猫", op="sub", file_name="00000002-00000002")
    wrong_op = make_item("我喜欢猫", "我喜欢狗", op="del", file_name="00000003-00000003")
    result = build([good, no_change, wrong_op], lambda item: (uniform_char_times(item.source_text, 4.0), 4.0),
                   timing=TIMING_UNIFORM, insertion=INSERTION_BOUNDARY)
    assert [row["id"] for row in result.rows] == [good.id, wrong_op.id]
    assert len(result.skipped) == 1
    assert result.skipped[0]["id"] == no_change.id
    assert "no kept character differs" in result.skipped[0]["reason"]
    assert result.op_mismatch == [wrong_op.id]


def test_forced_timing_uses_the_aligner_record_and_refuses_mismatches(tmp_path):
    item = make_item("我喜欢猫", "我喜欢狗")
    units = [{"text": "我", "start_s": 0.0, "end_s": 0.5}, {"text": "喜欢", "start_s": 0.5, "end_s": 1.5},
             {"text": "猫", "start_s": 1.5, "end_s": 2.0}]
    records = {"00000001-00000001": {"id": "00000001-00000001", "text": "我喜欢猫", "duration_s": 2.5, "units": units}}
    result = build([item], forced_timing(records), timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    assert len(result.rows) == 1
    assert result.rows[0]["meta"]["window"]["start_s"] == pytest.approx(1.5)
    assert result.rows[0]["meta"]["window"]["end_s"] == pytest.approx(2.0)

    wrong_text = {"00000001-00000001": {**records["00000001-00000001"], "text": "别的话"}}
    result = build([item], forced_timing(wrong_text), timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    assert result.rows == [] and "another transcript" in result.skipped[0]["reason"]

    missing = build([item], forced_timing({}), timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    assert "no alignment record" in missing.skipped[0]["reason"]


def test_alignment_error_records_are_skipped(tmp_path):
    item = make_item("我喜欢猫", "我喜欢狗")
    records = {"00000001-00000001": {"id": "00000001-00000001", "text": "我喜欢猫", "error": "CUDA out of memory"}}
    result = build([item], forced_timing(records), timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    assert result.rows == [] and "aligner error" in result.skipped[0]["reason"]


def test_read_alignment_and_write_set_layout(tmp_path):
    align = tmp_path / "align.jsonl"
    align.write_text(json.dumps({"id": "00000001-00000001", "text": "我喜欢猫", "duration_s": 4.0, "units": []}) + "\n",
                     encoding="utf-8")
    assert "00000001-00000001" in read_alignment(align)

    item = make_item("我喜欢猫", "我喜欢狗")
    result = build([item], lambda it: (uniform_char_times(it.source_text, 4.0), 4.0), timing=TIMING_UNIFORM,
                   insertion=INSERTION_BOUNDARY)
    protocol = write_set("open", result, uniform=False, insertion=INSERTION_BOUNDARY, sets_root=tmp_path)
    assert protocol == tmp_path / "ming-zh-open"
    uniform = write_set("open", result, uniform=True, insertion=INSERTION_BOUNDARY, sets_root=tmp_path)
    assert uniform == tmp_path / "ming-zh-open-uniform"
    rows = [json.loads(line) for line in (uniform / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["meta"]["timing"] == TIMING_UNIFORM
    info = json.loads((uniform / "build_info.json").read_text(encoding="utf-8"))
    assert info["timing"] == TIMING_UNIFORM and info["requests"] == 1 and info["skipped"] == 0


def test_default_sets_root_is_the_protocol_directory_name():
    assert set_dir("basic", False).name == "ming-zh-basic"
    assert set_dir("open", True).name == "ming-zh-open-uniform"
    assert set_dir("open", False).parent.name == "sets"


def test_kept_chars_are_the_units_the_rows_use():
    assert kept_chars("我喜欢猫，") == ["我", "喜", "欢", "猫"]


def test_align_inputs_and_forced_timing_support_wav_with_differing_split_transcripts():
    fname = "00004665-00000101"
    t1 = "四九一de座小庄园"
    t2 = "四九一座小庄园"
    basic_ins = make_item(t1, "四九一de座大庄园", op="sub", split="basic", file_name=fname)
    basic_del = make_item(t1, "四九一de小庄园", op="del", split="basic", file_name=fname)
    open_ins = make_item(t2, "四九一座美丽小庄园", op="ins", split="open", file_name=fname)
    open_sub = make_item(t2, "四九一座大庄园", op="sub", split="open", file_name=fname)
    other_txt = make_item("完全不同的原文", "完全不同的改文", op="sub", split="open", file_name=fname)

    in_rows = align_inputs([basic_ins, basic_del, open_ins, open_sub])
    assert in_rows == [
        {"id": fname, "wav": WAV.as_posix(), "text": t1},
        {"id": open_ins.id, "wav": WAV.as_posix(), "text": t2},
    ]

    def units_for(text: str, step: float = 0.2):
        chars = kept_chars(text)
        return [{"text": ch, "start_s": i * step, "end_s": (i + 1) * step} for i, ch in enumerate(chars)]

    records = {
        fname: {"id": fname, "wav": WAV.as_posix(), "text": t1, "duration_s": 4.0, "units": units_for(t1)},
        open_ins.id: {"id": open_ins.id, "wav": WAV.as_posix(), "text": t2, "duration_s": 4.0, "units": units_for(t2)},
    }
    result = build([basic_ins, basic_del, open_ins, open_sub, other_txt], forced_timing(records),
                   timing=TIMING_FORCED, insertion=INSERTION_BOUNDARY)
    assert [r["id"] for r in result.rows] == [basic_ins.id, basic_del.id, open_ins.id, open_sub.id]
    assert len(result.skipped) == 1 and result.skipped[0]["id"] == other_txt.id
    assert "another transcript" in result.skipped[0]["reason"]

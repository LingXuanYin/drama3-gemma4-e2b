"""能力表（d3eval.table）的外部行为：各目录的运行文件 → 教师｜学生｜差值｜门槛｜是否过（json 和 markdown）。

只用合成的运行目录（临时目录里，音频是合成的正弦），不读 O 盘，不加载模型。分数行用 score.py 自己的 _plan 和
_item_input 记指纹，badcase 行用 badcase 的 _input_fingerprint，所以表看到的都是当前的分数。
"""

from __future__ import annotations

import json
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from d3eval import score, table
from d3eval.badcase import cli as bcli
from d3eval.runfiles import RunDir

# 参考音频所有条目共用一个文件：同一批的核对要求参考的路径一致
REF = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "d3eval-table-test-ref.wav"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _latest(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                latest[row["id"]] = row
    return latest


def write_tone(path: Path, freq: float = 220.0, seconds: float = 1.5, sr: int = 16000) -> None:
    """16 bit 单声道正弦，前 0.3 s 线性渐入。seconds 很短（0.05）时就是空音频。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    env = np.minimum(1.0, t / 0.3)
    samples = (0.4 * env * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())


if not REF.is_file():
    write_tone(REF, freq=330.0)


def req(rid: str, ability: str = "voice_cloning", *, dataset: str | None = None, refs: bool = True) -> dict:
    meta = {"ability": ability, "cer_text": "x"}
    if dataset is not None:
        meta["dataset"] = dataset
    return {
        "id": rid,
        "text": "x",
        "meta": meta,
        "sampling": {"temperature": 0.7, "top_p": 0.7},
        "references": [{"audio_path": str(REF), "text": "ref"}] if refs else [],
    }


ORIGINAL, EDITED = "甲乙丙丁戊己庚", "甲乙丙丁戊己壬"


def edit_req(rid: str, prev_dir: Path, *, refs: bool = True) -> dict:
    prev = prev_dir / f"{rid}-prev.wav"
    if not prev.is_file():
        write_tone(prev, freq=440.0)
    return {
        "id": rid,
        "text": EDITED,
        "meta": {
            "ability": "continuation_edit",
            "cer_text": EDITED,
            "original_text": ORIGINAL,
            "edited_text": EDITED,
            "stage1_id": f"{rid}-s1",
        },
        "previous_takes": [{"audio_path": str(prev), "text": ORIGINAL}],
        "sampling": {"temperature": 0.7, "top_p": 0.7},
        "references": [{"audio_path": str(REF), "text": "ref"}] if refs else [],
    }


def bc(*, own=None, units=None, correct=None, cross=None, labels=(), status="analyzed", incomplete=(),
       not_evaluated=()) -> dict:
    """badcase 的一条分析结果（只放表用到的字段）。make_run 补上指纹和其余字段。"""
    scores: dict = {}
    if own is not None:
        scores["spk_unit_own_sim_mean"] = own
    if units is not None:
        scores["spk_units_n"] = units
        scores["spk_units_correct"] = correct
    if cross is not None:
        scores["spk_cross_mean"] = cross
    gaps = lambda reasons: [{"check": "speaker", "reason": reason} for reason in reasons]
    return {"status": status, "scores": scores, "labels": list(labels), "incomplete": gaps(incomplete),
            "not_evaluated": gaps(not_evaluated)}


def ed(rid: str, mfcc, window, prev: Path) -> dict:
    return {"id": rid, "mfcc": mfcc, "window": window, "prev": prev}


def results_for(requests: list[dict], *, length=(), error=()) -> list[dict]:
    """每条 ok（finish 为 length 的记 length），error 里的条目记生成失败。"""
    rows = []
    for r in requests:
        rid = r["id"]
        if rid in error:
            rows.append({"id": rid, "status": "error", "error_kind": "server_or_unknown", "error": "boom", "wav": None,
                         "finish_reason": None})
        else:
            rows.append({"id": rid, "status": "ok", "wav": f"wavs/{rid}.wav",
                         "finish_reason": "length" if rid in length else "eos"})
    return rows


def _fp(path: Path) -> dict | None:
    return score._fingerprint(path, {}) if path.is_file() else None


def make_run(root: Path, *, requests: list[dict], results: list[dict] | None = None, empty=(), cer=None, sim=None,
             utmos=None, badcase=None, edit=None, backend: str = "teacher", model_tag: str = "m1") -> str:
    """写一个带真实音频、当前指纹的运行目录，返回路径字符串。

    results 缺省：每条 ok，wav 为 wavs/<id>.wav。empty 里的 id 写 0.05 s 的音频（空音频）。
    cer/sim/utmos：{id: 值}（cer 是小数，同 score.py）；只给能打分的条目记当前指纹。
    badcase：{id: bc(...)}；edit：[ed(...)]，记上上一版和新版 wav 的指纹。
    """
    _write_jsonl(root / "requests.jsonl", requests)
    if results is None:
        results = results_for(requests)
    _write_jsonl(root / "results.jsonl", results)
    for result in results:
        if result.get("status") == "ok" and result.get("wav") and not (root / result["wav"]).is_file():
            write_tone(root / result["wav"], seconds=0.05 if result["id"] in empty else 1.5)
    (root / "run.json").write_text(json.dumps({"backend": backend, "model_tag": model_tag}), encoding="utf-8")
    _, items, _ = score._plan(RunDir(root))
    by_id = {item.id: item for item in items}
    for metric, values in (("cer", cer), ("sim", sim), ("utmos", utmos)):
        if values is not None:
            rows = [
                {"id": i, "scoring_version": score.SCORING_VERSION, "input": score._item_input(by_id[i]), metric: v}
                for i, v in values.items()
                if i in by_id
            ]
            _write_jsonl(root / "scores" / f"{metric}.jsonl", rows)
    if badcase is not None:
        cer_rows = _latest(root / "scores" / "cer.jsonl")
        finish_reported = backend not in bcli.NO_FINISH_REASON_BACKENDS
        by_result = {r["id"]: r for r in results}
        rows = []
        for rid, payload in badcase.items():
            result = by_result[rid]
            fingerprint = bcli._input_fingerprint(root / result["wav"], result.get("finish_reason"), finish_reported,
                                                  cer_rows.get(rid))
            rows.append({
                "id": rid,
                "status": payload["status"],
                "analyzer": bcli.ANALYZER_VERSION,
                "input": fingerprint,
                "wav": result["wav"],
                "scores": payload["scores"],
                "labels": [{"name": name, "tier": "soft"} for name in payload["labels"]],
                "not_evaluated": payload["not_evaluated"],
                "incomplete": payload["incomplete"],
            })
        _write_jsonl(root / "scores" / "badcase.jsonl", rows)
    if edit is not None:
        by_result = {r["id"]: r for r in results}
        rows = []
        for row in edit:
            wav = by_result[row["id"]].get("wav")
            rows.append({
                "id": row["id"],
                "mfcc_sim": row["mfcc"],
                "window_cer": row["window"],
                "prev_wav": _fp(row["prev"]),
                "new_wav": _fp(root / wav) if wav else None,
            })
        _write_jsonl(root / "scores" / "edit.jsonl", rows)
    return str(root)


def voice_run(root: Path, ids, *, cer=None, sim=None, utmos=None, dataset=None, results=None, backend="teacher",
              model_tag="m1", empty=()) -> str:
    requests = [req(i, dataset=dataset) for i in ids]
    return make_run(root, requests=requests, results=results, cer=cer, sim=sim, utmos=utmos, backend=backend,
                    model_tag=model_tag, empty=empty)


def edit_run(root: Path, prev_dir: Path, values: dict, *, takes: bool = True, unreferenced=(),
             model_tag: str = "m1") -> str:
    """values：{id: 一致性 mfcc_sim 或 None}。窗口 CER 固定 0.1。takes=False 是地板（请求里没有上一版）。"""
    reqs = []
    for rid in values:
        r = edit_req(rid, prev_dir, refs=rid not in unreferenced)
        if not takes:
            r["previous_takes"] = []
        reqs.append(r)
    edit = [ed(rid, values[rid], 0.1, prev_dir / f"{rid}-prev.wav") for rid in values]
    return make_run(root, requests=reqs, cer={rid: 0.02 for rid in values}, edit=edit, model_tag=model_tag)


def row_of(data: dict, section: str, metric: str) -> dict:
    (sec,) = [s for s in data["sections"] if s["name"] == section]
    (row,) = [r for r in sec["rows"] if r["metric"] == metric]
    return row


def metrics_of(data: dict, section: str) -> list[str]:
    (sec,) = [s for s in data["sections"] if s["name"] == section]
    return [r["metric"] for r in sec["rows"]]


# ---------------------------------------------------------------- 声音克隆：门槛（沿用原口径）


def test_clone_cer_passes_at_exactly_seven_tenths_of_a_point(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={i: 0.027 for i in ids})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["teacher"] == pytest.approx(2.0)
    assert row["student"] == pytest.approx(2.7)
    assert row["verdict"] == "过"


def test_clone_cer_fails_just_above_seven_tenths_of_a_point(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={i: 0.028 for i in ids})
    data = table.build(voices=[("test-zh", teacher, student)])
    assert row_of(data, "声音克隆 test-zh", "CER (%)")["verdict"] == "不过"


def test_clone_sim_and_utmos_margins(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, sim={i: 0.80 for i in ids}, utmos={i: 4.00 for i in ids})
    # SIM 低 0.03 正好过，UTMOS 低 0.1 正好过
    student = voice_run(tmp_path / "s", ids, sim={i: 0.77 for i in ids}, utmos={i: 3.90 for i in ids})
    data = table.build(voices=[("test-zh", teacher, student)])
    assert row_of(data, "声音克隆 test-zh", "SIM")["verdict"] == "过"
    assert row_of(data, "声音克隆 test-zh", "UTMOS")["verdict"] == "过"

    worse = voice_run(tmp_path / "w", ids, sim={i: 0.76 for i in ids}, utmos={i: 3.89 for i in ids})
    data = table.build(voices=[("test-zh", teacher, worse)])
    assert row_of(data, "声音克隆 test-zh", "SIM")["verdict"] == "不过"
    assert row_of(data, "声音克隆 test-zh", "UTMOS")["verdict"] == "不过"


def test_markdown_and_json_come_from_the_same_rows(tmp_path, capsys):
    teacher = voice_run(tmp_path / "t", ["a"], cer={"a": 0.02}, sim={"a": 0.8}, utmos={"a": 4.0})
    student = voice_run(tmp_path / "s", ["a"], cer={"a": 0.02}, sim={"a": 0.8}, utmos={"a": 4.0})
    out_json, out_md = tmp_path / "out" / "table.json", tmp_path / "out" / "table.md"
    code = table.main(["--voice", f"test-zh={teacher},{student}", "--json", str(out_json), "--md", str(out_md)])
    assert code == 0
    printed = capsys.readouterr().out
    assert printed == out_md.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert printed == table.render_markdown(data)
    assert "## 声音克隆 test-zh" in printed
    assert "待 05" in printed
    point_line = [line for line in printed.splitlines() if line.startswith("| point tag")][0]
    assert point_line.endswith("| — |")


# ---------------------------------------------------------------- 1：学生缺值不能帮它过线


def test_student_missing_value_that_fails_the_intersection_is_not_passed(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.05, "b": 0.05})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["verdict"] == "不过"
    assert row["pass"] is False


def test_intersection_passes_but_fill_fails_is_undecided_and_counts_the_missing(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.02, "b": 0.02})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["verdict"] == "判不了"
    assert row["pass"] is None
    assert row["missing"] == 1
    assert "学生缺 1 条" in row["reason"]
    assert row["student"] == pytest.approx(2.0)  # 交集
    assert row["filled"]["student"] == pytest.approx((2 + 2 + 100) / 3)  # 缺的按 100% 补


def test_intersection_and_fill_both_passing_is_a_pass(tmp_path):
    # 教师缺的那条 SIM 是 0，补 0 对教师的均值没有影响：补了也过
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, sim={"a": 0.8, "b": 0.8, "c": 0.0})
    student = voice_run(tmp_path / "s", ids, sim={"a": 0.8, "b": 0.8})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "SIM")
    assert row["verdict"] == "过"
    assert row["missing"] == 1


def test_fill_values_are_the_worst_for_each_metric(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, sim={i: 0.8 for i in ids}, utmos={i: 4.0 for i in ids})
    student = voice_run(tmp_path / "s", ids, sim={"a": 0.8}, utmos={"a": 4.0})
    data = table.build(voices=[("test-zh", teacher, student)])
    sim_row = row_of(data, "声音克隆 test-zh", "SIM")
    assert sim_row["filled"]["student"] == pytest.approx((0.8 + 0.0) / 2)
    assert sim_row["verdict"] == "判不了"
    utmos_row = row_of(data, "声音克隆 test-zh", "UTMOS")
    assert utmos_row["filled"]["student"] == pytest.approx((4.0 + 1.0) / 2)


def test_multi_own_sim_missing_is_filled_with_zero(tmp_path):
    reqs = [req("m1", "multi_speaker"), req("m2", "multi_speaker")]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={"m1": 0.02, "m2": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1), "m2": bc(own=0.8, units=1, correct=1)})
    student = make_run(tmp_path / "s", requests=reqs, cer={"m1": 0.02, "m2": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1)})
    data = table.build(multi=(teacher, student))
    row = row_of(data, "多角色", "各角色对自己参考的 SIM")
    assert row["verdict"] == "判不了"
    assert row["missing"] == 1
    assert row["filled"]["student"] == pytest.approx(0.4)


def test_floor_missing_drops_the_id_from_all_three_sides_and_states_the_count(tmp_path):
    prev = tmp_path / "prev"
    ids = [f"e{i}" for i in range(10)]
    teacher = edit_run(tmp_path / "t", prev, {i: 0.9 for i in ids})
    student = edit_run(tmp_path / "s", prev, {i: 0.95 for i in ids})
    floor = edit_run(tmp_path / "f", prev, {**{i: 0.5 for i in ids}, "e9": None}, takes=False)
    data = table.build(edits=[(teacher, student, floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["dropped"] == 1
    assert row["verdict"] == "过"
    assert row["ratio"] == pytest.approx(1.125)
    assert "地板缺 1 条" in table.render_markdown(data)


def test_floor_missing_above_ten_percent_of_teacher_valid_is_undecided(tmp_path):
    prev = tmp_path / "prev"
    ids = [f"e{i}" for i in range(10)]
    teacher = edit_run(tmp_path / "t", prev, {i: 0.9 for i in ids})
    student = edit_run(tmp_path / "s", prev, {i: 0.95 for i in ids})
    floor = edit_run(tmp_path / "f", prev, {**{i: 0.5 for i in ids}, "e8": None, "e9": None}, takes=False)
    data = table.build(edits=[(teacher, student, floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["dropped"] == 2
    assert row["verdict"] == "判不了"
    assert "10%" in row["reason"]


def test_student_missing_consistency_value_is_filled_with_the_floor(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9, "e2": 0.9, "e3": 0.9})
    student = edit_run(tmp_path / "s", prev, {"e1": 0.95, "e2": 0.95, "e3": None})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5, "e2": 0.5, "e3": 0.5}, takes=False)
    data = table.build(edits=[(teacher, student, floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["ratio"] == pytest.approx(1.125)  # 交集：e1、e2
    assert row["verdict"] == "判不了"
    assert row["missing"] == 1
    assert "学生缺 1 条" in row["reason"]
    assert row["filled"]["ratio"] == pytest.approx(0.75)  # 缺的 e3 补地板：(0.8 − 0.5) / (0.9 − 0.5)


def test_edit_consistency_is_the_gain_over_the_floor(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9, "e2": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5, "e2": 0.5}, takes=False)
    data = table.build(edits=[(teacher, edit_run(tmp_path / "s", prev, {"e1": 0.8, "e2": 0.8}), floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["ratio"] == pytest.approx(0.75)
    assert row["floor"] == pytest.approx(0.5)
    assert row["verdict"] == "不过"

    data = table.build(edits=[(teacher, edit_run(tmp_path / "s2", prev, {"e1": 0.88, "e2": 0.88}), floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["ratio"] == pytest.approx(0.95)
    assert row["verdict"] == "过"


def test_student_equal_to_teacher_passes_and_equal_to_floor_fails(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9, "e2": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5, "e2": 0.5}, takes=False)
    name = "一致性 mfcc_sim（三边，带参考）"
    same = table.build(edits=[(teacher, teacher, floor)])
    assert row_of(same, "续写编辑", name)["ratio"] == pytest.approx(1.0)
    assert row_of(same, "续写编辑", name)["verdict"] == "过"
    # 学生的数值和地板一样（上一版相同，所以同一批核对是过的）：增益为 0
    at_floor = table.build(edits=[(teacher, edit_run(tmp_path / "s", prev, {"e1": 0.5, "e2": 0.5}), floor)])
    assert row_of(at_floor, "续写编辑", name)["ratio"] == pytest.approx(0.0)
    assert row_of(at_floor, "续写编辑", name)["verdict"] == "不过"


def test_teacher_floor_gap_below_two_hundredths_is_undecided(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.51, "e2": 0.51})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5, "e2": 0.5}, takes=False)
    data = table.build(edits=[(teacher, edit_run(tmp_path / "s", prev, {"e1": 0.6, "e2": 0.6}), floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["verdict"] == "判不了"
    assert "< 0.02" in row["reason"]
    assert row["ratio"] is None
    line = [text for text in table.render_markdown(data).splitlines() if text.startswith("| 一致性")][0]
    assert "地板 0.500" in line


def test_student_missing_cer_is_counted_on_the_markdown_row(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.02})
    text = table.render_markdown(table.build(voices=[("test-zh", teacher, student)]))
    cer_line = [line for line in text.splitlines() if line.startswith("| CER (%)")][0]
    assert "学生 1/2" in cer_line
    assert "学生缺 1 条" in cer_line


# ---------------------------------------------------------------- 2：同一批核对


def test_mismatched_ids_exit_nonzero_and_write_no_table(tmp_path, capsys):
    teacher = voice_run(tmp_path / "t", ["a", "b"], cer={"a": 0.02, "b": 0.02})
    student = voice_run(tmp_path / "s", ["a"], cer={"a": 0.02})
    out_md = tmp_path / "out" / "table.md"
    code = table.main(["--voice", f"test-zh={teacher},{student}", "--md", str(out_md)])
    assert code == 1
    assert not out_md.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "b" in captured.err and "学生" in captured.err


def test_mismatched_text_reference_or_sampling_is_reported_per_id(tmp_path):
    t_reqs = [req("a"), req("b")]
    s_reqs = [req("a"), req("b")]
    s_reqs[0]["sampling"] = {"temperature": 0.9, "top_p": 0.7}
    s_reqs[1]["references"] = []
    s_reqs[1]["text"] = "y"
    teacher = make_run(tmp_path / "t", requests=t_reqs, cer={"a": 0.02, "b": 0.02})
    student = make_run(tmp_path / "s", requests=s_reqs, cer={"a": 0.02, "b": 0.02})
    with pytest.raises(table.BatchMismatch) as err:
        table.build(voices=[("test-zh", teacher, student)])
    problems = "\n".join(err.value.problems)
    assert "id a" in problems and "sampling" in problems
    assert "id b" in problems and "references" in problems and "text" in problems


def test_edit_student_previous_takes_must_equal_teacher_and_floor_must_have_none(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9})
    other_prev = tmp_path / "other"
    student = edit_run(tmp_path / "s", other_prev, {"e1": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5}, takes=False)
    with pytest.raises(table.BatchMismatch) as err:
        table.build(edits=[(teacher, student, floor)])
    assert any("学生" in p and "previous_takes" in p for p in err.value.problems)

    floor_with_take = edit_run(tmp_path / "f2", prev, {"e1": 0.5}, takes=True)
    with pytest.raises(table.BatchMismatch) as err:
        table.build(edits=[(teacher, teacher, floor_with_take)])
    assert any("地板" in p and "previous_takes" in p for p in err.value.problems)


def test_floor_model_tag_must_equal_the_teachers(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9}, model_tag="drama3-v2-int4")
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5}, takes=False, model_tag="other-tag")
    with pytest.raises(table.BatchMismatch) as err:
        table.build(edits=[(teacher, teacher, floor)])
    assert any("model_tag" in p for p in err.value.problems)


def test_each_side_dir_backend_and_model_tag_are_shown(tmp_path):
    teacher = voice_run(tmp_path / "t", ["a"], cer={"a": 0.02}, model_tag="drama-3-v2-experts-int4")
    student = voice_run(tmp_path / "s", ["a"], cer={"a": 0.02}, model_tag="drama-3-student")
    data = table.build(voices=[("test-zh", teacher, student)])
    sides = data["sections"][0]["sides"]
    assert sides["teacher"] == {"dir": teacher, "backend": "teacher", "model_tag": "drama-3-v2-experts-int4"}
    assert sides["student"]["dir"] == student
    assert sides["student"]["model_tag"] == "drama-3-student"
    text = table.render_markdown(data)
    assert teacher in text and "drama-3-v2-experts-int4" in text and "drama-3-student" in text


# ---------------------------------------------------------------- 3：只认当前的分数


def test_cer_row_whose_wav_changed_after_scoring_is_not_counted(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={i: 0.02 for i in ids})
    write_tone(tmp_path / "s" / "wavs" / "a.wav", freq=900.0)  # 分数是对旧音频打的
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["valid"]["student"] == [1, 2]
    assert row["missing"] == 1


def test_cer_row_scored_with_a_different_scoring_version_is_not_counted(tmp_path):
    ids = ["a"]
    teacher = voice_run(tmp_path / "t", ids, cer={"a": 0.02})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.02})
    path = tmp_path / "s" / "scores" / "cer.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["scoring_version"] = "0"
    _write_jsonl(path, [row])
    data = table.build(voices=[("test-zh", teacher, student)])
    assert row_of(data, "声音克隆 test-zh", "CER (%)")["valid"]["student"] == [0, 1]


def test_badcase_row_whose_wav_changed_is_not_counted(tmp_path):
    reqs = [req("m1", "multi_speaker")]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={"m1": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1)})
    student = make_run(tmp_path / "s", requests=reqs, cer={"m1": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1)})
    write_tone(tmp_path / "s" / "wavs" / "m1.wav", freq=900.0)
    data = table.build(multi=(teacher, student))
    row = row_of(data, "多角色", "各角色对自己参考的 SIM")
    assert row["verdict"] == "判不了"
    assert row["valid"]["student"] == [0, 1]


def test_badcase_row_whose_latest_result_failed_is_not_counted(tmp_path):
    reqs = [req("m1", "multi_speaker")]
    ok_result = [{"id": "m1", "status": "ok", "wav": "wavs/m1.wav", "finish_reason": None}]
    teacher = make_run(tmp_path / "t", requests=reqs, results=ok_result, cer={"m1": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1)})
    student = make_run(tmp_path / "s", requests=reqs, results=ok_result, cer={"m1": 0.02},
                       badcase={"m1": bc(own=0.8, units=1, correct=1)})
    # 学生之后又生成失败了：wav 还在盘上、badcase 行的指纹也对得上，但最新结果是 error，所以不算
    with open(tmp_path / "s" / "results.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "m1", "status": "error", "error_kind": "server_or_unknown", "error": "boom",
                                 "wav": None, "finish_reason": None}, ensure_ascii=False) + "\n")
    data = table.build(multi=(teacher, student))
    assert row_of(data, "多角色", "各角色对自己参考的 SIM")["valid"]["student"] == [0, 1]


def test_edit_row_is_not_counted_when_its_new_wav_changed(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9})
    student = edit_run(tmp_path / "s", prev, {"e1": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5}, takes=False)
    write_tone(tmp_path / "s" / "wavs" / "e1.wav", freq=900.0)
    data = table.build(edits=[(teacher, student, floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["valid"]["student"] == [0, 1]
    assert row["verdict"] == "判不了"


def test_edit_row_is_not_counted_when_the_previous_take_changed(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9})
    student = edit_run(tmp_path / "s", prev, {"e1": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5}, takes=False)
    write_tone(prev / "e1-prev.wav", freq=900.0)  # 上一版音频换了：这一行是对旧上一版打的
    data = table.build(edits=[(teacher, student, floor)])
    assert row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")["valid"]["student"] == [0, 1]


def test_edit_row_whose_latest_result_failed_is_not_counted(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5}, takes=False)
    reqs = [edit_req("e1", prev)]
    student = make_run(
        tmp_path / "s",
        requests=reqs,
        results=results_for(reqs, error={"e1"}),
        cer={},
        edit=[ed("e1", 0.9, 0.1, prev / "e1-prev.wav")],
    )
    data = table.build(edits=[(teacher, student, floor)])
    assert row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")["valid"]["student"] == [0, 1]


# ---------------------------------------------------------------- 4：test-hard


def test_test_hard_judges_failure_count_and_paired_cer_instead_of_cer(tmp_path):
    ids = ["a", "b", "c", "d", "e"]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, results=results_for(reqs, length={"a", "b"}),
                       cer={i: 0.2 for i in ids})
    # 学生：a b c 撞长度上限（比教师多 1 条）；没失败的 d e 的 CER 比教师高 0.5 pp
    student_cer = {"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.205, "e": 0.205}
    student = make_run(tmp_path / "s", requests=reqs, results=results_for(reqs, length={"a", "b", "c"}), cer=student_cer)
    data = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=1)
    assert "CER (%)" not in metrics_of(data, "声音克隆 test-hard")
    failures = row_of(data, "声音克隆 test-hard", "失败条数（撞长度上限或 CER > 50%）")
    assert failures["teacher"] == 2 and failures["student"] == 3
    assert failures["verdict"] == "过"
    paired = row_of(data, "声音克隆 test-hard", "配对 CER（两边都没失败的条目）")
    assert paired["diff"] == pytest.approx(0.5)
    assert paired["verdict"] == "过"


def test_test_hard_without_margin_is_undecided_with_the_numbers_printed(tmp_path):
    ids = ["a", "b"]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, results=results_for(reqs, length={"a"}), cer={i: 0.2 for i in ids})
    student = make_run(tmp_path / "s", requests=reqs, results=results_for(reqs, length={"a", "b"}),
                       cer={i: 0.2 for i in ids})
    data = table.build(voices=[("test-hard", teacher, student)])
    row = row_of(data, "声音克隆 test-hard", "失败条数（撞长度上限或 CER > 50%）")
    assert row["verdict"] == "判不了"
    assert "余量未定" in row["reason"]
    assert (row["teacher"], row["student"], row["diff"]) == (1, 2, 1)
    assert "余量未定" in table.render_markdown(data)


def test_failure_is_length_or_cer_over_half_and_empty_audio_counts(tmp_path):
    ids = ["ok", "half", "over", "empty"]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={"ok": 0.1, "half": 0.5, "over": 0.1, "empty": 0.1})
    # 学生：half 正好 50% 不算失败；over 51% 算失败；空音频（CER 记 1.0）算失败
    student = make_run(tmp_path / "s", requests=reqs, empty={"empty"},
                       cer={"ok": 0.1, "half": 0.5, "over": 0.51, "empty": 1.0})
    data = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=2)
    failures = row_of(data, "声音克隆 test-hard", "失败条数（撞长度上限或 CER > 50%）")
    assert (failures["teacher"], failures["student"]) == (0, 2)
    assert failures["verdict"] == "过"
    tighter = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=1)
    assert row_of(tighter, "声音克隆 test-hard", "失败条数（撞长度上限或 CER > 50%）")["verdict"] == "不过"


def test_paired_cer_excludes_items_where_either_side_failed(tmp_path):
    ids = ["a", "b"]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, results=results_for(reqs, length={"a"}), cer={"a": 0.1, "b": 0.1})
    # a 教师撞了上限：学生在 a 上差很多也不进配对；b 上只差 0.2 pp
    student = make_run(tmp_path / "s", requests=reqs, cer={"a": 0.4, "b": 0.102})
    data = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=5)
    paired = row_of(data, "声音克隆 test-hard", "配对 CER（两边都没失败的条目）")
    assert paired["diff"] == pytest.approx(0.2)
    assert paired["verdict"] == "过"


def test_test_hard_is_identified_by_the_dataset_not_the_voice_name(tmp_path):
    hard_reqs = [req("a", dataset="test-hard")]
    zh_reqs = [req("a", dataset="test-zh")]
    hard_t = make_run(tmp_path / "ht", requests=hard_reqs, cer={"a": 0.02})
    hard_s = make_run(tmp_path / "hs", requests=hard_reqs, cer={"a": 0.02})
    zh_t = make_run(tmp_path / "zt", requests=zh_reqs, cer={"a": 0.02})
    zh_s = make_run(tmp_path / "zs", requests=zh_reqs, cer={"a": 0.02})
    named_zh = table.build(voices=[("test-zh", hard_t, hard_s)], test_hard_margin=0)
    assert "失败条数（撞长度上限或 CER > 50%）" in metrics_of(named_zh, "声音克隆 test-zh")
    named_hard = table.build(voices=[("test-hard", zh_t, zh_s)], test_hard_margin=0)
    assert "CER (%)" in metrics_of(named_hard, "声音克隆 test-hard")


# ---------------------------------------------------------------- 5：一致性只判带参考的条目


def test_consistency_is_judged_on_referenced_items_only_and_unreferenced_are_shown_raw(tmp_path):
    prev = tmp_path / "prev"
    refs = {"e1": 0.9, "e2": 0.9, "e3": 0.9, "e4": 0.9}
    unref = {"u1": 0.9, "u2": 0.9}
    teacher = edit_run(tmp_path / "t", prev, {**refs, **unref}, unreferenced=("u1", "u2"))
    student = edit_run(tmp_path / "s", prev, {**{i: 0.95 for i in refs}, "u1": 0.5, "u2": 0.5},
                       unreferenced=("u1", "u2"))
    floor = edit_run(tmp_path / "f", prev, {**{i: 0.5 for i in refs}, "u1": 0.5, "u2": 0.5},
                     unreferenced=("u1", "u2"), takes=False)
    data = table.build(edits=[(teacher, student, floor)])
    judged = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert judged["ratio"] == pytest.approx(1.125)  # 只看 e1 到 e4；u1、u2 的 0.5 不进判定
    assert judged["verdict"] == "过"
    assert judged["valid"]["teacher"] == [4, 4]
    shown = row_of(data, "续写编辑", "一致性 mfcc_sim（无参考，只展示）")
    assert shown["verdict"] == "只展示"
    assert shown["teacher"] == pytest.approx(0.9)
    assert shown["student"] == pytest.approx(0.5)
    assert shown["floor"] == pytest.approx(0.5)


# ---------------------------------------------------------------- 缺值的数字和条数要写出来


def md_line(data: dict, metric: str) -> str:
    (line,) = [text for text in table.render_markdown(data).splitlines() if text.startswith(f"| {metric} |")]
    return line


def test_a_failed_intersection_still_shows_the_filled_number_and_the_missing_count(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.05})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["verdict"] == "不过"
    assert row["missing"] == 2
    assert row["filled"]["student"] == pytest.approx((5 + 100 + 100) / 3)
    assert "不过（学生缺 2 条）：" in md_line(data, "CER (%)")


def test_a_pass_with_missing_values_shows_the_count_and_the_filled_number(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, sim={"a": 0.8, "b": 0.8, "c": 0.0})
    student = voice_run(tmp_path / "s", ids, sim={"a": 0.8, "b": 0.8})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "SIM")
    assert row["verdict"] == "过"
    assert row["filled"] is not None
    assert "过（学生缺 1 条）：" in md_line(data, "SIM")


def test_undecided_bracket_is_the_literal_wording_with_the_numbers_after_it(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.02, "b": 0.02})
    data = table.build(voices=[("test-zh", teacher, student)])
    line = md_line(data, "CER (%)")
    assert "判不了（学生缺 1 条）：交集学生 2.00，补最差后学生 34.67" in line


def test_no_common_values_still_say_how_many_are_missing(tmp_path):
    ids = ["a", "b", "c"]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids})
    student = voice_run(tmp_path / "s", ids, cer={})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["verdict"] == "判不了"
    assert "学生缺 3 条" in row["reason"]


def test_failcount_without_margin_uses_the_literal_wording_and_prints_the_numbers(tmp_path):
    reqs = [req(i, dataset="test-hard") for i in ["a", "b"]]
    teacher = make_run(tmp_path / "t", requests=reqs, results=results_for(reqs, length={"a"}), cer={"a": 0.2, "b": 0.2})
    student = make_run(tmp_path / "s", requests=reqs, results=results_for(reqs, length={"a", "b"}),
                       cer={"a": 0.2, "b": 0.2})
    data = table.build(voices=[("test-hard", teacher, student)])
    assert "判不了（余量未定）：交集 学生 2 − 教师 1 = +1" in md_line(data, FAIL_LINE)


FAIL_LINE = "失败条数（撞长度上限或 CER > 50%）"


def test_when_the_teacher_has_no_value_the_reason_does_not_claim_zero_missing_students(tmp_path):
    ids = ["a", "b"]
    teacher = voice_run(tmp_path / "t", ids, cer={})
    student = voice_run(tmp_path / "s", ids, cer={"a": 0.02, "b": 0.02})
    data = table.build(voices=[("test-zh", teacher, student)])
    row = row_of(data, "声音克隆 test-zh", "CER (%)")
    assert row["verdict"] == "判不了"
    assert row["reason"] == "教师没有一条有值"
    assert "学生缺 0 条" not in md_line(data, "CER (%)")


def test_consistency_with_no_teacher_value_does_not_claim_zero_missing_students(tmp_path):
    prev = tmp_path / "prev"
    teacher = edit_run(tmp_path / "t", prev, {"e1": None, "e2": None})
    student = edit_run(tmp_path / "s", prev, {"e1": 0.9, "e2": 0.9})
    floor = edit_run(tmp_path / "f", prev, {"e1": 0.5, "e2": 0.5}, takes=False)
    data = table.build(edits=[(teacher, student, floor)])
    row = row_of(data, "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert row["verdict"] == "判不了"
    assert row["reason"] == "教师没有一条有值"


def test_paired_row_counts_the_students_missing_values_and_shows_its_own_basis(tmp_path):
    ids = ["a", "b", "c", "d"]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={i: 0.1 for i in ids})
    # 学生缺 c、d 两条：它们都不算失败，配对行要把缺的条数写出来，不能只看到 2/4 的配对
    student = make_run(tmp_path / "s", requests=reqs, cer={"a": 0.1, "b": 0.1})
    data = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=5)
    paired_metric = "配对 CER（两边都没失败的条目）"
    row = row_of(data, "声音克隆 test-hard", paired_metric)
    assert row["missing"] == 2
    assert row["valid"]["student"] == [2, 4]
    assert row["valid"]["teacher"] == [4, 4]
    assert "过（学生缺 2 条）：配对 2 条" in md_line(data, paired_metric)


# ---------------------------------------------------------------- 教师缺值也要有门


def test_teacher_scored_on_too_few_items_judges_nothing(tmp_path):
    ids = [f"v{i}" for i in range(20)]
    teacher = voice_run(tmp_path / "t", ids, cer={"v0": 0.02}, sim={"v0": 0.8}, utmos={"v0": 4.0})
    student = voice_run(tmp_path / "s", ids, cer={i: 0.9 for i in ids}, sim={i: 0.8 for i in ids},
                        utmos={i: 4.0 for i in ids})
    data = table.build(voices=[("test-zh", teacher, student)])
    for metric in ("CER (%)", "SIM", "UTMOS"):
        row = row_of(data, "声音克隆 test-zh", metric)
        assert (row["verdict"], row["pass"]) == ("判不了", None), metric
        assert "教师缺 19/20" in row["reason"], metric


def test_teacher_missing_exactly_one_tenth_is_still_judged(tmp_path):
    ids = [f"v{i}" for i in range(10)]
    teacher = voice_run(tmp_path / "t", ids, cer={i: 0.02 for i in ids[:9]})
    student = voice_run(tmp_path / "s", ids, cer={i: 0.02 for i in ids})
    data = table.build(voices=[("test-zh", teacher, student)])
    assert row_of(data, "声音克隆 test-zh", "CER (%)")["verdict"] == "过"


def test_consistency_with_the_teacher_scored_on_too_few_items_is_undecided(tmp_path):
    prev = tmp_path / "prev"
    ids = [f"e{i}" for i in range(10)]
    teacher = edit_run(tmp_path / "t", prev, {**{i: None for i in ids}, "e0": 0.9})
    student = edit_run(tmp_path / "s", prev, {i: 0.9 for i in ids})
    floor = edit_run(tmp_path / "f", prev, {i: 0.5 for i in ids}, takes=False)
    row = row_of(table.build(edits=[(teacher, student, floor)]), "续写编辑", "一致性 mfcc_sim（三边，带参考）")
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "教师缺 9/10" in row["reason"]


def test_failures_on_items_the_teacher_has_no_cer_for_still_count_against_the_student(tmp_path):
    ids = [f"h{i}" for i in range(20)]
    reqs = [req(i, dataset="test-hard") for i in ids]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={i: 0.2 for i in ids[2:]})
    student = make_run(tmp_path / "s", requests=reqs, cer={**{i: 0.2 for i in ids}, "h0": 1.0, "h1": 1.0})
    data = table.build(voices=[("test-hard", teacher, student)], test_hard_margin=0)
    row = row_of(data, "声音克隆 test-hard", "失败条数（撞长度上限或 CER > 50%）")
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "教师缺 2 条" in row["reason"]
    assert row["filled"]["diff"] == 2


def test_multi_own_sim_needs_a_current_badcase_row_for_every_teacher_take(tmp_path):
    reqs = [req(i, "multi_speaker") for i in ("m1", "m2", "m3")]
    cer = {r["id"]: 0.02 for r in reqs}
    full = {i: bc(own=0.8, units=1, correct=1) for i in cer}
    student = make_run(tmp_path / "s", requests=reqs, cer=cer, badcase=full)
    partial = make_run(tmp_path / "t", requests=reqs, cer=cer, badcase={"m1": full["m1"]})
    row = row_of(table.build(multi=(partial, student)), "多角色", "各角色对自己参考的 SIM")
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "badcase" in row["reason"] and "2 条" in row["reason"]
    # 跑过、但说话人检查没给出值的条目不算"没跑"：真实数据里常有
    unsplit = make_run(tmp_path / "u", requests=reqs, cer=cer, badcase={**full, "m3": bc()})
    row = row_of(table.build(multi=(unsplit, student)), "多角色", "各角色对自己参考的 SIM")
    assert row["verdict"] == "过"


def test_test_hard_mixed_with_another_dataset_is_refused(tmp_path):
    reqs = [req("a", dataset="test-hard"), req("b", dataset="test-zh")]
    teacher = make_run(tmp_path / "t", requests=reqs, cer={"a": 0.02, "b": 0.02})
    student = make_run(tmp_path / "s", requests=reqs, cer={"a": 0.02, "b": 0.02})
    with pytest.raises(table.BatchMismatch):
        table.build(voices=[("test-hard", teacher, student)], test_hard_margin=0)


def test_clone_sim_counts_only_the_items_that_have_a_reference(tmp_path):
    reqs = [req(f"v{i}", refs=i >= 3) for i in range(10)]
    cer = {r["id"]: 0.02 for r in reqs}
    sim = {r["id"]: 0.8 for r in reqs if r["references"]}
    teacher = make_run(tmp_path / "t", requests=reqs, cer=cer, sim=sim)
    student = make_run(tmp_path / "s", requests=reqs, cer=cer, sim=sim)
    row = row_of(table.build(voices=[("mixed", teacher, student)]), "声音克隆 mixed", "SIM")
    assert row["verdict"] == "过"
    assert row["valid"] == {"teacher": [7, 7], "student": [7, 7]}


def _multi_pair(tmp_path, name: str, second: dict, third: dict, *, failed=()):
    """学生三条都有值；教师第一条有值，另两条的 badcase 行由调用者给。"""
    reqs = [req(i, "multi_speaker") for i in ("m1", "m2", "m3")]
    cer = {r["id"]: 0.02 for r in reqs}
    good = bc(own=0.8, units=1, correct=1)
    student = make_run(tmp_path / f"{name}-s", requests=reqs, cer=cer, badcase={i: good for i in cer})
    rows = {i: row for i, row in {"m1": good, "m2": second, "m3": third}.items() if i not in failed}
    teacher = make_run(tmp_path / f"{name}-t", requests=reqs, cer=cer, badcase=rows,
                       results=results_for(reqs, error=failed))
    return row_of(table.build(multi=(teacher, student)), "多角色", "各角色对自己参考的 SIM")


@pytest.mark.parametrize("kind, reason", [
    ("incomplete", "detector error: RuntimeError: boom"),
    ("incomplete", "model unavailable: no weights"),
    ("incomplete", "no ASR row (scores/cer.jsonl)"),
    ("not_evaluated", "说话人检测器未开启（--speaker）"),
])
def test_a_speaker_check_that_did_not_run_leaves_multi_own_sim_undecided(tmp_path, kind, reason):
    broken = bc(status="incomplete", **{kind: [reason]})
    row = _multi_pair(tmp_path, "x", broken, broken)
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "2 条" in row["reason"] and "没跑成" in row["reason"]


@pytest.mark.parametrize("reason", [
    "speaker 1: 0.62 s of speech in total (< 1 s), cannot attribute",
    "alignment too poor in segment 1 (speaker 1): 2 of 9 characters matched",
    "segment 1 (speaker 1) not found in the ASR text",
    "boundary between segments 0 and 1 is not matched on both sides",
])
def test_a_take_the_speaker_check_cannot_judge_is_an_ordinary_missing_value(tmp_path, reason):
    unjudged = bc(status="incomplete", incomplete=[reason])
    assert _multi_pair(tmp_path, "x", unjudged, unjudged)["verdict"] == "过"


def test_multi_own_sim_is_undecided_when_the_teacher_failed_to_generate_over_a_tenth(tmp_path):
    good = bc(own=0.8, units=1, correct=1)
    row = _multi_pair(tmp_path, "x", good, good, failed=("m2", "m3"))
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "2/3" in row["reason"] and "没生成成功" in row["reason"]


# ---------------------------------------------------------------- 多角色主判据：角色归属率

ATTR = "角色归属正确率 (%)"


def _attr_runs(tmp_path, teacher_correct, student_correct, n: int = 20):
    """n 条两角色题；teacher_correct、student_correct 是每条归对的角色数（0/1/2）的列表。"""
    reqs = [req(f"m{i}", "multi_speaker") for i in range(n)]
    cer = {r["id"]: 0.02 for r in reqs}
    dirs = []
    for name, correct in (("t", teacher_correct), ("s", student_correct)):
        rows = {r["id"]: bc(own=0.6, units=2, correct=c) for r, c in zip(reqs, correct)}
        dirs.append(make_run(tmp_path / name, requests=reqs, cer=cer, badcase=rows))
    return dirs[0], dirs[1], [r["id"] for r in reqs]


@pytest.mark.parametrize("student_correct, verdict", [
    ([2] * 10 + [1] * 10, "过"),                       # 和教师一样：75%
    ([2] * 8 + [1] * 12, "过"),                        # 70%，低 5 点，在 6 点余量内
    ([2] * 7 + [1] * 13, "不过"),                      # 67.5%，低 7.5 点
    ([1] * 20, "不过"),                                # 两角色全塌成一个声音：50%
])
def test_attribution_is_judged_as_teacher_minus_the_margin(tmp_path, student_correct, verdict):
    teacher, student, _ = _attr_runs(tmp_path, [2] * 10 + [1] * 10, student_correct)
    row = row_of(table.build(multi=(teacher, student), attr_margin=6.0), "多角色", ATTR)
    assert row["verdict"] == verdict
    assert row["teacher"] == pytest.approx(75.0)


@pytest.mark.parametrize("student_correct, verdict", [
    ([2] * 9 + [1] * 11, "过"),                        # 低 2.5 点
    ([2] * 8 + [1] * 12, "不过"),                      # 低 5 点
])
def test_attribution_uses_the_written_margin_when_none_is_given(tmp_path, monkeypatch, student_correct, verdict):
    monkeypatch.setattr(table, "MARGIN_ITEMS", 20)
    teacher, student, _ = _attr_runs(tmp_path, [2] * 10 + [1] * 10, student_correct)
    row = row_of(table.build(multi=(teacher, student)), "多角色", ATTR)
    assert (row["verdict"], row["threshold"]) == (verdict, "≥ 教师−3.8 pp")


def test_attribution_without_a_margin_prints_the_numbers_and_does_not_judge(tmp_path, monkeypatch):
    monkeypatch.setattr(table, "ATTR_MARGIN_PP", None)
    teacher, student, _ = _attr_runs(tmp_path, [2] * 20, [1] * 20)
    data = table.build(multi=(teacher, student))
    row = row_of(data, "多角色", ATTR)
    assert (row["verdict"], row["pass"], row["reason"]) == ("判不了", None, "余量未定")
    assert (row["teacher"], row["student"]) == (pytest.approx(100.0), pytest.approx(50.0))
    assert metrics_of(data, "多角色")[:4] == [FAIL_LINE, PAIRED_LINE, ATTR, "各角色对自己参考的 SIM"]


def test_attribution_is_blocked_together_with_own_sim_when_the_check_did_not_run(tmp_path):
    reqs = [req(i, "multi_speaker") for i in ("m1", "m2")]
    cer = {r["id"]: 0.02 for r in reqs}
    good = bc(own=0.8, units=2, correct=2)
    student = make_run(tmp_path / "s", requests=reqs, cer=cer, badcase={"m1": good, "m2": good})
    teacher = make_run(tmp_path / "t", requests=reqs, cer=cer, badcase={"m1": good})
    row = row_of(table.build(multi=(teacher, student), attr_margin=6.0), "多角色", ATTR)
    assert (row["verdict"], row["pass"]) == ("判不了", None)
    assert "没跑成" in row["reason"]


def test_multi_groups_show_attribution_and_own_sim_per_group(tmp_path):
    teacher, student, ids = _attr_runs(tmp_path, [2, 2, 2, 2], [2, 2, 1, 1], n=4)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({ids[0]: "远", ids[1]: "远", ids[2]: "近", ids[3]: "近"}, ensure_ascii=False),
                      encoding="utf-8")
    out = tmp_path / "out.json"
    assert table.main(["--multi", f"{teacher},{student}", "--multi-groups", str(groups), "--json", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    near = row_of(data, "多角色", f"{ATTR}［近］")
    assert (near["teacher"], near["student"], near["verdict"]) == (100.0, 50.0, "只展示")
    assert row_of(data, "多角色", f"{ATTR}［远］")["student"] == 100.0
    assert row_of(data, "多角色", "各角色对自己参考的 SIM［近］")["teacher"] == pytest.approx(0.6)


def test_multi_groups_must_cover_every_multi_speaker_item(tmp_path, capsys):
    teacher, student, ids = _attr_runs(tmp_path, [2, 2], [2, 2], n=2)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({ids[0]: "远"}, ensure_ascii=False), encoding="utf-8")
    assert table.main(["--multi", f"{teacher},{student}", "--multi-groups", str(groups)]) != 0
    assert "m1" in capsys.readouterr().err


PAIRED_LINE = "配对 CER（两边都没失败的条目）"


def _multi_cer_runs(tmp_path, teacher_cer, student_cer):
    """20 条多角色题，只有 CER 不同（> 0.5 算失败）。"""
    reqs = [req(f"m{k}", "multi_speaker") for k in range(20)]
    good = {r["id"]: bc(own=0.6, units=2, correct=2) for r in reqs}
    return [make_run(tmp_path / name, requests=reqs, cer={r["id"]: v for r, v in zip(reqs, values)}, badcase=good)
            for name, values in (("t", teacher_cer), ("s", student_cer))]


@pytest.mark.parametrize("failures, verdict", [(6, "过"), (7, "不过")])
def test_multi_speaker_failures_are_counted_against_a_margin_of_six(tmp_path, monkeypatch, failures, verdict):
    monkeypatch.setattr(table, "MARGIN_ITEMS", 20)
    teacher, student = _multi_cer_runs(tmp_path, [0.02] * 20, [0.9] * failures + [0.02] * (20 - failures))
    data = table.build(multi=(teacher, student))
    row = row_of(data, "多角色", FAIL_LINE)
    assert (row["verdict"], row["teacher"], row["student"], row["threshold"]) == (verdict, 0, failures, "学生−教师 ≤ 6")
    assert "CER (%)" not in metrics_of(data, "多角色")
    # 失败的题不进配对均值：整段均值差了二三十个点，配对这一行照样过
    assert row_of(data, "多角色", PAIRED_LINE)["verdict"] == "过"


def test_multi_speaker_cer_is_compared_on_items_neither_side_failed(tmp_path):
    teacher, student = _multi_cer_runs(tmp_path, [0.02] * 20, [0.03] * 20)
    row = row_of(table.build(multi=(teacher, student)), "多角色", PAIRED_LINE)
    assert (row["verdict"], row["diff"]) == ("不过", pytest.approx(1.0))


def test_the_written_margins_do_not_judge_a_set_of_another_size(tmp_path):
    teacher, student = _multi_cer_runs(tmp_path, [0.02] * 20, [0.9] * 7 + [0.02] * 13)
    data = table.build(multi=(teacher, student))
    for metric in (FAIL_LINE, ATTR):
        row = row_of(data, "多角色", metric)
        assert (row["verdict"], row["pass"]) == ("判不了", None)
        assert "212" in row["reason"] and "20 条" in row["reason"]
    assert row_of(data, "多角色", FAIL_LINE)["student"] == 7  # 数字照样打出来
    whole = row_of(data, "多角色", "整段 CER 均值（只展示）")
    assert (whole["verdict"], whole["teacher"], whole["student"]) == (
        "只展示", pytest.approx(2.0), pytest.approx((7 * 90 + 13 * 2) / 20))


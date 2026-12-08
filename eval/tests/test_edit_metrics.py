"""续写编辑打分（d3eval.edit_metrics）的外部行为：edit requests + 运行目录 → <run>/scores/edit.jsonl。

只用合成的文字、ASR 行和音频（临时目录里），不读 O 盘，不加载模型。
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from d3eval import edit_metrics
from d3eval.fetch import sha256_file

# 每个字 150 ms
STAMPS = [[i * 150, i * 150 + 150] for i in range(7)]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_tone(path: Path, freq: float, seconds: float = 1.5, sr: int = 16000) -> None:
    """16 bit 单声道正弦，前 0.3 s 线性渐入（每帧都不一样，DTW 有唯一的对齐）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    env = np.minimum(1.0, t / 0.3)
    samples = (0.4 * env * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())


def fingerprint(path: Path) -> dict:
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def edit_request(rid: str, original: str, edited: str, prev_wav: Path | None = None) -> dict:
    prev = str(prev_wav) if prev_wav is not None else f"missing/{rid}-s1.wav"
    return {
        "id": rid,
        "text": edited,
        "meta": {
            "ability": "continuation_edit",
            "stage": 2,
            "original_text": original,
            "edited_text": edited,
            "stage1_id": f"{rid}-s1",
        },
        "previous_takes": [{"audio_path": prev, "text": original}],
    }


def asr(rid: str, hyp_text: str, timestamps=None) -> dict:
    row = {"id": rid, "hyp_text": hyp_text}
    if timestamps is not None:
        row["timestamps"] = timestamps
    return row


def _with_input(row: dict, wav: Path | None) -> dict:
    """ASR 行没写 input 时，记上这段音频的指纹（真实的 cer.jsonl 行都有）。"""
    if "input" in row or wav is None or not wav.is_file():
        return row
    return {**row, "input": {"wav": fingerprint(wav)}}


def score(tmp_path: Path, requests: list[dict], run_asr: list[dict], stage1_asr=(), results=None) -> dict[str, dict]:
    """写三个输入（requests.jsonl、阶段一运行目录、阶段二运行目录），跑 CLI，返回 scores/edit.jsonl 按 id 的行。

    结果里 ok 的条目没有音频就写一段；ASR 行没写 input 的，记上对应音频的指纹。
    """
    requests_path = tmp_path / "requests.jsonl"
    stage1 = tmp_path / "stage1"
    run = tmp_path / "run"
    if results is None:
        results = [{"id": r["id"], "status": "ok", "wav": f"wavs/{r['id']}.wav"} for r in requests]
    for result in results:
        wav = result.get("wav")
        if result.get("status") == "ok" and wav and not (run / wav).is_file():
            write_tone(run / wav, 220.0)
    wav_of = {r["id"]: run / r["wav"] for r in results if r.get("status") == "ok" and r.get("wav")}
    prev_of = {r["meta"]["stage1_id"]: Path(r["previous_takes"][0]["audio_path"]) for r in requests if r.get("previous_takes")}
    _write_jsonl(requests_path, requests)
    _write_jsonl(stage1 / "scores" / "cer.jsonl", [_with_input(row, prev_of.get(row["id"])) for row in stage1_asr])
    _write_jsonl(run / "results.jsonl", results)
    _write_jsonl(run / "scores" / "cer.jsonl", [_with_input(row, wav_of.get(row["id"])) for row in run_asr])
    code = edit_metrics.main(["--edit-requests", str(requests_path), "--stage1-run", str(stage1), "--run", str(run)])
    assert code == 0
    lines = (run / "scores" / "edit.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in (json.loads(line) for line in lines)}


def test_deleted_char_still_spoken_is_a_window_error(tmp_path):
    # 原文「甲乙丙丁」改成「甲丙丁」，删的是「乙」；生成结果仍念了「乙」：窗口里多出一个字，算错
    rows = score(tmp_path, [edit_request("e1", "甲乙丙丁", "甲丙丁")], [asr("e1", "甲 乙 丙 丁")])
    row = rows["e1"]
    assert row["window_errors"] == 1
    assert row["window_ref_chars"] == 3
    assert row["window_cer"] == pytest.approx(1 / 3)
    assert row["window_exact"] is False


def test_deleted_first_char_still_spoken_is_a_window_error(tmp_path):
    # 句首的「甲」被删，生成结果仍念了「甲」：接缝在文字的最前面，它也算在窗口里
    rows = score(tmp_path, [edit_request("e1", "甲乙丙", "乙丙")], [asr("e1", "甲 乙 丙")])
    row = rows["e1"]
    assert row["window_errors"] == 1
    assert row["window_ref_chars"] == 2
    assert row["window_cer"] == pytest.approx(0.5)


def test_correctly_deleted_char_is_an_exact_window(tmp_path):
    rows = score(tmp_path, [edit_request("e1", "甲乙丙丁", "甲丙丁")], [asr("e1", "甲 丙 丁")])
    row = rows["e1"]
    assert row["window_errors"] == 0
    assert row["window_cer"] == 0.0
    assert row["window_exact"] is True


def test_extra_char_outside_the_window_is_not_counted(tmp_path):
    # 改的是第 7 个字（庚→壬），窗口是戊己壬辛；识别结果在文字最前面多念了「X」，在窗口外，不算
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁戊己庚辛", "甲乙丙丁戊己壬辛")],
        [asr("e1", "X 甲 乙 丙 丁 戊 己 壬 辛")],
    )
    row = rows["e1"]
    assert row["window_ref_chars"] == 4
    assert row["window_errors"] == 0
    assert row["window_exact"] is True


def test_replaced_char_still_old_is_a_window_substitution(tmp_path):
    # 庚→壬，生成结果仍念「庚」：窗口（戊己壬）里有一个替换
    rows = score(tmp_path, [edit_request("e1", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬")], [asr("e1", "甲 乙 丙 丁 戊 己 庚")])
    row = rows["e1"]
    assert row["window_ref_chars"] == 3
    assert row["window_errors"] == 1
    assert row["window_cer"] == pytest.approx(1 / 3)


def test_identical_audio_gives_consistency_one(tmp_path):
    # 上一版和新版是同一段音频，未改动的 6 个字对齐成一段：DTW 的余弦相似度处处为 1
    tone = tmp_path / "previous.wav"
    write_tone(tone, 220.0)
    write_tone(tmp_path / "run" / "wavs" / "e1.wav", 220.0)
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬", prev_wav=tone)],
        [asr("e1", "甲 乙 丙 丁 戊 己 壬", STAMPS)],
        stage1_asr=[asr("e1-s1", "甲 乙 丙 丁 戊 己 庚", STAMPS)],
    )
    row = rows["e1"]
    assert row["n_unchanged"] == 6
    assert row["mfcc_sim"] == pytest.approx(1.0, abs=1e-6)
    assert row["mfcc_reason"] is None


def test_fewer_than_five_unchanged_characters_is_undecided(tmp_path):
    tone = tmp_path / "previous.wav"
    write_tone(tone, 220.0)
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁", "甲乙丙丁戊", prev_wav=tone)],
        [asr("e1", "甲 乙 丙 丁 戊", STAMPS[:5])],
        stage1_asr=[asr("e1-s1", "甲 乙 丙 丁", STAMPS[:4])],
    )
    row = rows["e1"]
    assert row["mfcc_sim"] is None
    assert row["n_unchanged"] == 4
    assert "only 4" in row["mfcc_reason"]


def test_failed_generation_keeps_its_row_and_leaves_both_measures_undecided(tmp_path):
    requests = [edit_request("e1", "甲乙丙丁", "甲丙丁"), edit_request("e2", "甲乙丙丁", "甲丙丁")]
    results = [
        {"id": "e1", "status": "ok", "wav": "wavs/e1.wav"},
        {"id": "e2", "status": "error", "error_kind": "server_or_unknown", "error": "boom", "wav": None},
    ]
    rows = score(tmp_path, requests, [asr("e1", "甲 丙 丁")], results=results)
    assert set(rows) == {"e1", "e2"}
    failed = rows["e2"]
    assert failed["mfcc_sim"] is None
    assert "generation failed" in failed["mfcc_reason"]
    assert failed["window_cer"] is None
    assert "generation failed" in failed["window_reason"]
    assert rows["e1"]["window_cer"] == 0.0


def test_missing_asr_and_audio_are_reasons_not_crashes(tmp_path):
    # e1：阶段一没有 ASR 行，窗口照算；e2：上一版音频不在盘上，一致性判不了，窗口照算
    requests = [edit_request("e1", "甲乙丙丁戊", "甲乙丙丁己"), edit_request("e2", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬")]
    rows = score(
        tmp_path,
        requests,
        [asr("e1", "甲 乙 丙 丁 戊"), asr("e2", "甲 乙 丙 丁 戊 己 壬", STAMPS)],
        stage1_asr=[asr("e2-s1", "甲 乙 丙 丁 戊 己 庚", STAMPS)],
    )
    assert rows["e1"]["mfcc_sim"] is None
    assert "stage1" in rows["e1"]["mfcc_reason"]
    assert rows["e1"]["window_cer"] == pytest.approx(1 / 3)
    assert rows["e2"]["mfcc_sim"] is None
    assert "previous take audio missing" in rows["e2"]["mfcc_reason"]
    assert rows["e2"]["window_exact"] is True


def test_run_asr_row_with_a_wrong_wav_fingerprint_is_undecided_in_both_measures(tmp_path):
    # 新版 ASR 行记的 wav 指纹和盘上的文件对不上：这行不是这段音频的转写，窗口和一致性都判不了
    prev = tmp_path / "previous.wav"
    write_tone(prev, 220.0)
    wrong = {"wav": {"size": 1, "sha256": "0" * 64}}
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬", prev_wav=prev)],
        [{"id": "e1", "hyp_text": "甲 乙 丙 丁 戊 己 壬", "timestamps": STAMPS, "input": wrong}],
        stage1_asr=[asr("e1-s1", "甲 乙 丙 丁 戊 己 庚", STAMPS)],
    )
    row = rows["e1"]
    assert row["window_cer"] is None
    assert "fingerprint" in row["window_reason"]
    assert row["mfcc_sim"] is None
    assert "run ASR row" in row["mfcc_reason"]


def test_stage1_asr_row_with_a_wrong_wav_fingerprint_only_undecides_consistency(tmp_path):
    prev = tmp_path / "previous.wav"
    write_tone(prev, 220.0)
    wrong = {"wav": {"size": 1, "sha256": "0" * 64}}
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬", prev_wav=prev)],
        [asr("e1", "甲 乙 丙 丁 戊 己 壬", STAMPS)],
        stage1_asr=[{**asr("e1-s1", "甲 乙 丙 丁 戊 己 庚", STAMPS), "input": wrong}],
    )
    row = rows["e1"]
    assert row["mfcc_sim"] is None
    assert "stage1 ASR row" in row["mfcc_reason"]
    assert row["window_cer"] == 0.0


def test_asr_row_without_any_wav_fingerprint_cannot_be_checked(tmp_path):
    rows = score(tmp_path, [edit_request("e1", "甲乙丙丁", "甲丙丁")], [{"id": "e1", "hyp_text": "甲 丙 丁", "input": {}}])
    assert rows["e1"]["window_cer"] is None
    assert "records no wav fingerprint" in rows["e1"]["window_reason"]


def test_edit_rows_record_the_fingerprints_of_both_takes(tmp_path):
    prev = tmp_path / "previous.wav"
    write_tone(prev, 220.0)
    write_tone(tmp_path / "run" / "wavs" / "e1.wav", 220.0)
    rows = score(
        tmp_path,
        [edit_request("e1", "甲乙丙丁戊己庚", "甲乙丙丁戊己壬", prev_wav=prev)],
        [asr("e1", "甲 乙 丙 丁 戊 己 壬", STAMPS)],
        stage1_asr=[asr("e1-s1", "甲 乙 丙 丁 戊 己 庚", STAMPS)],
    )
    row = rows["e1"]
    assert row["prev_wav"] == fingerprint(prev)
    assert row["new_wav"] == fingerprint(tmp_path / "run" / "wavs" / "e1.wav")

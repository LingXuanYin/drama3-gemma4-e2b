"""python -m d3eval.speaker <run_dir> 的外部行为：运行目录 → scores/speaker.jsonl 和 speaker_summary.json。

用替身 embedding（同一套合成音色）。阈值写在临时 JSON 里，不依赖内置的占位值。
"""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from d3eval.runfiles import RunDir, append_jsonl, read_jsonl
from d3eval.speaker.cli import main
from tests.badcase_support import asr_row
from tests.test_speaker_analysis import A, B, SR, TEXT0, TEXT1, Voices, refs_for, timeline, tone

TARGET = f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}"
SHORT_6 = "今天天气很好"  # 约 1.45 s：不够单独判，合计在 1–2 s 只按 margin
EXPLICIT = {
    "speaker_margin_soft": 0.0, "speaker_margin_hard": 0.1,
    "speaker_cross_soft": 0.5, "speaker_cross_hard": 0.7, "speaker_gap_soft": 0.1, "speaker_gap_hard": 0.0,
    "drift_soft": 0.1, "drift_hard": 0.2,
}


def _add(run: RunDir, rid: str, *, text: str, refs: list, meta: dict, audio: np.ndarray,
         asr=None, status: str = "ok"):
    append_jsonl(run.requests_path, {"id": rid, "text": text, "references": refs, "previous_takes": [],
                                     "sampling": {}, "meta": meta})
    append_jsonl(run.results_path, {"id": rid, "status": status, "wav": run.wav_relpath(rid) if status == "ok" else None,
                                    "finish_reason": "stop" if status == "ok" else None, "error_kind": None,
                                    "attempts": 1, "error": None if status == "ok" else "boom"})
    if status == "ok":
        run.wav_path(rid).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(run.wav_path(rid)), audio, SR, subtype="FLOAT")
    if asr is not None:
        append_jsonl(run.scores_dir / "cer.jsonl", asr)


def _build(tmp_path) -> RunDir:
    run = RunDir(tmp_path / "run")
    refs = refs_for(tmp_path, (0, A), (1, B))
    meta = {"dataset": "t", "ability": "multi_speaker", "ref_source": "zh", "cer_text": TARGET}

    correct, row = timeline([(A, TEXT0), (B, TEXT1)])
    _add(run, "correct", text=TARGET, refs=refs, meta=meta, audio=correct,
         asr=asr_row(row["hyp_text"], TARGET, rid="correct", timestamps=row["timestamps"]))

    collapsed, row = timeline([(A, TEXT0), (A, TEXT1)])
    _add(run, "collapsed", text=TARGET, refs=refs, meta=meta, audio=collapsed,
         asr=asr_row(row["hyp_text"], TARGET, rid="collapsed", timestamps=row["timestamps"]))

    _add(run, "no-asr", text=TARGET, refs=refs, meta=meta, audio=correct, asr=None)  # 没有 ASR 行：不完整

    _add(run, "failed", text=TARGET, refs=refs, meta=meta, audio=correct, status="error")  # 没生成成功

    steady = tone(A, 9.0)
    _add(run, "steady", text=TEXT0, refs=refs_for(tmp_path, (0, A)),
         meta={"dataset": "t", "ability": "voice_cloning", "ref_source": "preset", "cer_text": TEXT0},
         audio=steady)
    switch = np.concatenate([tone(A, 5.0), tone(B, 5.0)])
    _add(run, "switch", text=TEXT0, refs=refs_for(tmp_path, (0, A)),
         meta={"dataset": "t", "ability": "voice_cloning", "ref_source": "preset", "cer_text": TEXT0},
         audio=switch)
    return run


def _thresholds(tmp_path) -> str:
    path = tmp_path / "thr.json"
    path.write_text(json.dumps(EXPLICIT), encoding="utf-8")
    return str(path)


def _run(tmp_path, monkeypatch, *extra):
    monkeypatch.setattr("d3eval.speaker.cli.open_embedder", lambda *a, **k: Voices())
    run = _build(tmp_path)
    assert main([str(run.path), "--thresholds", _thresholds(tmp_path), *extra]) == 0
    return run


def test_every_request_gets_one_record_with_its_status(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch)
    records = {row["id"]: row for row in read_jsonl(run.scores_dir / "speaker.jsonl")}
    assert set(records) == {"correct", "collapsed", "no-asr", "failed", "steady", "switch"}
    assert records["failed"]["status"] == "not_generated"
    assert records["no-asr"]["status"] == "incomplete"
    assert records["correct"]["status"] == "analyzed"


def test_summary_gives_attribution_accuracy_and_flagged_rate_by_ability_and_reference_source(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch)
    summary = json.loads((run.path / "speaker_summary.json").read_text(encoding="utf-8"))
    multi = summary["by"]["ability"]["multi_speaker"]
    assert multi["n_analyzed"] == 2
    assert multi["attribution_accuracy"] == {"hit": 3, "den": 4, "rate": 0.75}  # collapsed 那条只有 1 个角色归对
    assert multi["speaker_mix_flagged"]["hit"] == 1 and multi["speaker_mix_flagged"]["den"] == 2
    assert multi["n_incomplete"] == 1 and multi["n_not_generated"] == 1
    assert summary["by"]["ref_source"]["zh"]["n_requests"] == 4


def test_drift_is_summarised_for_single_role_requests(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch)
    summary = json.loads((run.path / "speaker_summary.json").read_text(encoding="utf-8"))
    single = summary["by"]["ability"]["voice_cloning"]
    assert single["drift_flagged"]["hit"] == 1 and single["drift_flagged"]["den"] == 2
    records = {row["id"]: row for row in read_jsonl(run.scores_dir / "speaker.jsonl")}
    assert records["switch"]["scores"]["drift_gap"] > records["steady"]["scores"]["drift_gap"]


def test_a_second_run_reuses_the_stored_records(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch)
    first = (run.scores_dir / "speaker.jsonl").read_text(encoding="utf-8")
    def no_model(*a, **k):
        raise AssertionError("the model must not be loaded when every record is stored")

    monkeypatch.setattr("d3eval.speaker.cli.open_embedder", no_model)
    assert main([str(run.path), "--thresholds", _thresholds(tmp_path)]) == 0  # 不再加载模型
    assert (run.scores_dir / "speaker.jsonl").read_text(encoding="utf-8") == first


def test_bad_run_dir_or_threshold_file_is_refused_with_exit_2(tmp_path, monkeypatch):
    assert main([str(tmp_path / "nope")]) == 2
    run = _build(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text('{"speaker_margin_nope": 1}', encoding="utf-8")
    assert main([str(run.path), "--thresholds", str(bad)]) == 2


def test_summary_leaves_a_voice_check_out_of_the_denominator_while_its_language_gate_is_closed():
    from d3eval.badcase.thresholds import Thresholds
    from d3eval.speaker.cli import _summarize

    record = {"id": "r", "status": "analyzed", "scores": {"voice_sim": 0.02, "lang_ref_en": 1.0},
              "not_evaluated": [], "incomplete": [], "group": {"ability": "voice_cloning", "ref_source": "preset_en"}}
    closed = _summarize([record], Thresholds(voice_sim_soft_en=0.3, voice_gate_en=2.0))["overall"]
    assert closed["n_voice_ran"] == 0
    assert closed["voice_mismatch_flagged"] == {"hit": 0, "den": 0, "rate": None}  # 关着的语种不判，也不进分母
    opened = _summarize([record], Thresholds(voice_sim_soft_en=0.3, voice_gate_en=1.0))["overall"]
    assert opened["n_voice_ran"] == 1
    assert opened["voice_mismatch_flagged"]["hit"] == 1


def test_summary_counts_role_gaps_margin_only_probes_and_unjudged_short_segments(tmp_path, monkeypatch):
    monkeypatch.setattr("d3eval.speaker.cli.open_embedder", lambda *a, **k: Voices())
    run = RunDir(tmp_path / "counts")
    refs = refs_for(tmp_path, (0, A), (1, B))
    cases = {
        "role-short": (f"<|speaker:0|>好<|speaker:1|>{TEXT1}", [(A, "好"), (B, TEXT1)]),
        "margin-only": (f"<|speaker:0|>{SHORT_6}<|speaker:1|>{TEXT1}", [(A, SHORT_6), (B, TEXT1)]),
        "unjudged": (f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}<|speaker:1|>好", [(A, TEXT0), (B, TEXT1), (B, "好")]),
    }
    for rid, (target, parts) in cases.items():
        audio, row = timeline(parts)
        meta = {"dataset": "t", "ability": "multi_speaker", "ref_source": "zh", "cer_text": target}
        _add(run, rid, text=target, refs=refs, meta=meta, audio=audio,
             asr=asr_row(row["hyp_text"], target, rid=rid, timestamps=row["timestamps"]))
    assert main([str(run.path), "--thresholds", _thresholds(tmp_path)]) == 0
    overall = json.loads((run.path / "speaker_summary.json").read_text(encoding="utf-8"))["overall"]
    assert overall["n_role_too_short"] == 1  # 角色 0 合计 0.2 s：不完整
    assert overall["n_margin_only_probes"] == 1  # 「今天天气很好」合计 1.45 s：只按 margin 判
    assert overall["n_short_grouped_segments"] == 1
    assert overall["n_short_unjudged_segments"] == 1  # 「好」不够单独判，也没进合计：太短未评


def test_a_multi_role_request_without_references_stays_in_the_speaker_mix_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr("d3eval.speaker.cli.open_embedder", lambda *a, **k: Voices())
    run = RunDir(tmp_path / "noref")
    meta = {"dataset": "t", "ability": "multi_speaker", "ref_source": "zh", "cer_text": TARGET}
    audio, row = timeline([(A, TEXT0), (B, TEXT1)])
    _add(run, "noref", text=TARGET, refs=[], meta=meta, audio=audio,
         asr=asr_row(row["hyp_text"], TARGET, rid="noref", timestamps=row["timestamps"]))
    assert main([str(run.path), "--thresholds", _thresholds(tmp_path)]) == 0
    summary = json.loads((run.path / "speaker_summary.json").read_text(encoding="utf-8"))
    assert summary["by"]["ability"]["multi_speaker"]["speaker_mix_flagged"]["den"] == 1

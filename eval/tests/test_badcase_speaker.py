"""说话人检测（speaker_mix）接进 badcase 的外部行为：开关、未评与不完整、标签、relabel-only、指纹。

用替身 embedding（与 test_speaker_analysis.py 同一套合成音色），不需要模型。
"""

from __future__ import annotations

import json

import pytest
import soundfile as sf

from d3eval.badcase import Thresholds, analyze, judge, label
from d3eval.badcase.cli import main
from d3eval.badcase.core import ANALYZER_VERSION, RULE_BY_NAME
from d3eval.badcase.thresholds import load_thresholds
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl
from d3eval.speaker.embedder import UnavailableEmbedder
from d3eval.tts import GroundTruthSynthesizer
from tests.badcase_support import asr_row
from tests.test_speaker_analysis import A, B, SR, TEXT0, TEXT1, Voices, refs_for, timeline, write

TARGET = f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}"
SPEAKER_RULES = ("speaker_mix", "voice_drift", "voice_mismatch")


def _analyze(tmp_path, parts, *, refs, target=TARGET, embedder=None, speaker_on=True):
    audio, row = timeline(parts)
    wav = write(tmp_path, "d.wav", audio)
    request = {"id": "d", "text": target, "references": refs, "meta": {"ability": "multi_speaker"}}
    return analyze(
        wav,
        cer_text=target,
        reference_texts=[],
        finish_reason="stop",
        asr=asr_row(row["hyp_text"], target, rid="d", timestamps=row["timestamps"]),
        speaker=(embedder or Voices()) if speaker_on else None,
        speaker_request=request,
    )


def _tiers(scores):
    return {item["name"]: item["tier"] for item in label(scores, Thresholds()) if item["name"] in SPEAKER_RULES}


def test_analyzer_version_moved_for_the_speaker_fields():
    assert ANALYZER_VERSION >= 6


def test_without_the_switch_both_speaker_checks_are_not_evaluated_and_do_not_exclude(tmp_path):
    refs = refs_for(tmp_path, (0, A), (1, B))
    scores = _analyze(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs, speaker_on=False)
    assert {"speaker", "drift", "voice"} <= {item["check"] for item in scores["_not_evaluated"]}
    assert not [item for item in scores["_incomplete"] if item["check"] in ("speaker", "drift", "voice")]
    assert "spk_seg_margin" not in scores


def test_a_single_role_without_references_says_why_drift_was_not_judged(tmp_path):
    scores = _analyze(tmp_path, [(A, TEXT0)], refs=[], target=TEXT0)
    drift_notes = [item["reason"] for item in scores["_not_evaluated"] if item["check"] == "drift"]
    assert any("no reference audio" in reason for reason in drift_notes)  # 说明原因，不静默
    assert scores["_incomplete"] == []  # 不因此剔除
    assert "voice_drift" not in _tiers(scores)


def test_a_correct_two_role_dialogue_has_no_speaker_mix_label(tmp_path):
    scores = _analyze(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    assert _tiers(scores) == {}
    assert scores["_incomplete"] == []


def test_a_collapsed_dialogue_is_labelled_speaker_mix(tmp_path):
    scores = _analyze(tmp_path, [(A, TEXT0), (A, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)))
    assert _tiers(scores).get("speaker_mix") in ("soft", "hard")


def test_an_unavailable_model_is_incomplete_for_the_speaker_check_and_the_sample_is_excluded(tmp_path):
    scores = _analyze(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)),
                      embedder=UnavailableEmbedder("no weights"))
    gaps = [item for item in scores["_incomplete"] if item["check"] == "speaker"]
    assert gaps and "no weights" in gaps[0]["reason"]
    verdict = judge(scores, label(scores, Thresholds()))
    assert verdict.excluded and verdict.incomplete


def test_a_detector_error_is_recorded_for_that_item_only(tmp_path):
    class Broken:
        fingerprint = "broken"

        def embed(self, x, sr):
            raise RuntimeError("cuda out of memory")

    scores = _analyze(tmp_path, [(A, TEXT0), (B, TEXT1)], refs=refs_for(tmp_path, (0, A), (1, B)), embedder=Broken())
    assert any(item["reason"].startswith("detector error") for item in scores["_incomplete"])


def test_a_single_role_request_is_not_applicable_to_speaker_mix(tmp_path):
    scores = _analyze(tmp_path, [(A, TEXT0)], refs=refs_for(tmp_path, (0, A)), target=TEXT0)
    assert any(item["check"] == "speaker" for item in scores["_not_evaluated"])
    assert _tiers(scores) == {}


def test_thresholds_have_soft_and_hard_for_both_new_rules():
    fields = set(Thresholds.__dataclass_fields__)
    for name in ("speaker_margin", "speaker_cross", "speaker_gap", "drift"):
        assert f"{name}_soft" in fields and f"{name}_hard" in fields
    assert RULE_BY_NAME["speaker_mix"].check == "speaker"
    assert RULE_BY_NAME["voice_drift"].check == "drift"
    load_thresholds({"speaker_margin_soft": 0.05})  # 只写要改的键
    with pytest.raises(ValueError):
        load_thresholds({"speaker_margin_nope": 1})


def _cli_run(tmp_path):
    """一条两角色的运行目录（带 ASR 行和参考），返回 run。"""
    run = RunDir(tmp_path / "run")
    audio, row = timeline([(A, TEXT0), (B, TEXT1)])
    run.wav_path("d").parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(run.wav_path("d")), audio, SR, subtype="FLOAT")
    refs = refs_for(tmp_path, (0, A), (1, B))
    append_jsonl(run.requests_path, {
        "id": "d", "text": TARGET, "references": refs, "previous_takes": [], "sampling": {},
        "meta": {"dataset": "t", "ability": "multi_speaker", "ref_source": "zh", "cer_text": TARGET},
    })
    append_jsonl(run.results_path, {"id": "d", "status": "ok", "wav": run.wav_relpath("d"),
                                    "finish_reason": "stop", "error_kind": None, "attempts": 1, "error": None})
    append_jsonl(run.scores_dir / "cer.jsonl", asr_row(row["hyp_text"], TARGET, rid="d", timestamps=row["timestamps"]))
    run.write_run({"backend": GroundTruthSynthesizer.name})
    return run


def test_cli_speaker_model_that_cannot_load_exits_5_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("d3eval.badcase.cli.open_embedder", lambda *a, **k: UnavailableEmbedder("cli test: no model"))
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker"]) == 5  # 和声学一样：模型起不来，什么都不写
    assert not (run.scores_dir / "badcase.jsonl").exists()
    assert not (run.path / "badcase_summary.json").exists()
    assert "cli test: no model" in capsys.readouterr().err


def test_relabel_only_with_speaker_refuses_records_that_were_scored_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr("d3eval.badcase.cli.open_embedder", lambda *a, **k: Voices())
    run = _cli_run(tmp_path)
    assert main([str(run.path)]) == 0  # 不开 --speaker 分析一遍：记录的说话人指纹是 off
    before = (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8")
    assert main([str(run.path), "--speaker", "--relabel-only"]) == 2
    assert (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8") == before  # 什么都没写


def test_a_stale_refusal_names_the_speaker_switch_in_its_rerun_hint(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("d3eval.badcase.cli.open_embedder", lambda *a, **k: Voices())
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker"]) == 0
    changed, _ = timeline([(B, TEXT1)])
    sf.write(str(run.wav_path("d")), changed, SR, subtype="FLOAT")  # wav 变了：已存的分数对不上
    before = (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8")
    assert main([str(run.path), "--relabel-only"]) == 2
    err = capsys.readouterr().err
    assert "Nothing was written" in err and "--speaker" in err
    assert (run.scores_dir / "badcase.jsonl").read_text(encoding="utf-8") == before


def test_relabel_only_without_the_switch_reuses_records_scored_with_it(tmp_path, monkeypatch):
    monkeypatch.setattr("d3eval.badcase.cli.open_embedder", lambda *a, **k: Voices())
    run = _cli_run(tmp_path)
    assert main([str(run.path), "--speaker"]) == 0
    assert main([str(run.path), "--relabel-only"]) == 0  # 指纹不同不等于对不上：分数原样沿用
    summary = json.loads((run.path / "badcase_summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["n_incomplete"] == 0

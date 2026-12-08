"""--relabel-only 只重算标签：不比声学指纹、不加载模型、不用空分数覆盖已存的分数；
scores/cer.jsonl 的行带的 wav 指纹和现在的 wav 不符时当没有这条 ASR 行；单条检测失败不中断整批。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from d3eval.badcase import cli
from d3eval.runfiles import read_jsonl
from tests.badcase_support import speech_like, write_wav
from tests.test_badcase_cli import build_run, load_records, load_summary, run_cli

CLEAN_VALUES = {
    "c50_mean_db": 50.0, "c50_min_db": 49.0, "snr_db": 40.0,
    "dnsmos_bak": 4.2, "dnsmos_sig": 3.5, "dnsmos_ovrl": 3.1, "speech_s": 1.0,
}


class FakeDetector:
    fingerprint = "fake-detector"

    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on

    def score(self, wav_path):
        if self.fail_on and Path(wav_path).stem == self.fail_on:
            raise RuntimeError("boom")
        return dict(CLEAN_VALUES)


def use_detector(monkeypatch, detector) -> None:
    monkeypatch.setattr(cli, "open_scorer", lambda: detector)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def edit_cer_row(run, rid: str, mutate) -> None:
    path = run.scores_dir / "cer.jsonl"
    rows = read_jsonl(path)
    for row in rows:
        if row["id"] == rid:
            mutate(row)
    write_rows(path, rows)


def test_relabel_only_keeps_scores_stored_under_another_acoustic_setting(tmp_path, monkeypatch):
    run = build_run(tmp_path)
    use_detector(monkeypatch, FakeDetector())
    assert run_cli(run, "--acoustic") == 0
    stored = load_records(run)["clean"]
    assert stored["status"] == "analyzed"
    monkeypatch.undo()
    assert run_cli(run, "--relabel-only") == 0  # 不带 --acoustic：指纹里的声学设置不同，也不能丢分数
    after = load_records(run)["clean"]
    assert after["status"] == "analyzed"
    assert after["scores"] == stored["scores"]
    assert load_summary(run)["overall"]["n_not_analyzed"] == 0


def test_relabel_only_does_not_open_the_detector_even_with_the_flag(tmp_path, monkeypatch):
    run = build_run(tmp_path)
    use_detector(monkeypatch, FakeDetector())
    assert run_cli(run, "--acoustic") == 0

    def no_model():
        raise AssertionError("--relabel-only must not load the detector")

    monkeypatch.setattr(cli, "open_scorer", no_model)
    assert run_cli(run, "--relabel-only", "--acoustic") == 0
    assert load_records(run)["clean"]["status"] == "analyzed"


def test_relabel_only_refuses_when_the_wav_has_gone_and_writes_nothing(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    out = run.scores_dir / "badcase.jsonl"
    before = out.read_bytes()
    run.wav_path("clean").unlink()
    assert run_cli(run, "--relabel-only") == 2  # 分数对不上现在的输入：不沿用，也不覆盖
    assert out.read_bytes() == before


def test_relabel_only_refuses_a_replaced_wav_and_writes_nothing(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    out = run.scores_dir / "badcase.jsonl"
    before = out.read_bytes()
    write_wav(run.wav_path("clean"), speech_like(1.0))  # 换了一段音频：大小和时长都变了
    assert run_cli(run, "--relabel-only") == 2
    assert out.read_bytes() == before


def test_relabel_only_refuses_when_the_asr_row_changed_and_writes_nothing(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    out = run.scores_dir / "badcase.jsonl"
    before = out.read_bytes()
    edit_cer_row(run, "clean", lambda row: row.update(hyp_norm="改 了"))
    assert run_cli(run, "--relabel-only") == 2
    assert out.read_bytes() == before


def test_a_rerun_after_a_detector_error_retries_that_clip(tmp_path, monkeypatch):
    run = build_run(tmp_path)
    use_detector(monkeypatch, FakeDetector(fail_on="lead"))
    assert run_cli(run, "--acoustic") == 0
    assert load_records(run)["lead"]["status"] == "incomplete"
    use_detector(monkeypatch, FakeDetector())  # 指纹不变，检测器恢复正常
    assert run_cli(run, "--acoustic") == 0
    assert load_records(run)["lead"]["status"] == "analyzed"


def test_relabel_only_refuses_scores_from_another_analyzer_and_writes_nothing(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    out = run.scores_dir / "badcase.jsonl"
    rows = read_jsonl(out)
    for row in rows:
        row["analyzer"] = row["analyzer"] - 1
    write_rows(out, rows)
    before = out.read_bytes()
    assert run_cli(run, "--relabel-only") == 2
    assert out.read_bytes() == before


def test_a_cer_row_fingerprinted_to_another_wav_is_treated_as_no_asr_row(tmp_path):
    run = build_run(tmp_path)
    edit_cer_row(run, "clean", lambda row: row.update(input={"wav": {"size": 1, "sha256": "0" * 64}}))
    assert run_cli(run) == 0
    clean = load_records(run)["clean"]
    assert clean["status"] == "incomplete"
    reasons = [item["reason"] for item in clean["incomplete"] if item["check"] == "transcript"]
    assert "no ASR row (scores/cer.jsonl)" in reasons


def test_a_cer_row_with_the_matching_wav_fingerprint_is_used(tmp_path):
    run = build_run(tmp_path)
    wav = run.wav_path("clean")
    digest = hashlib.sha256(wav.read_bytes()).hexdigest()
    edit_cer_row(run, "clean", lambda row: row.update(input={"wav": {"size": wav.stat().st_size, "sha256": digest}}))
    assert run_cli(run) == 0
    assert load_records(run)["clean"]["status"] == "analyzed"


def test_a_detector_error_on_one_clip_makes_that_clip_incomplete_and_the_batch_goes_on(tmp_path, monkeypatch):
    run = build_run(tmp_path)
    use_detector(monkeypatch, FakeDetector(fail_on="lead"))
    assert run_cli(run, "--acoustic") == 0
    records = load_records(run)
    assert records["clean"]["status"] == "analyzed"
    lead = records["lead"]
    assert lead["status"] == "incomplete"
    reasons = {item["check"]: item["reason"] for item in lead["incomplete"]}
    assert reasons["reverb"].startswith("detector error: RuntimeError: boom")
    assert reasons["noise"].startswith("detector error: RuntimeError: boom")


def test_relabel_only_with_acoustic_refuses_records_scored_without_it(tmp_path, capsys):
    run = build_run(tmp_path)
    assert run_cli(run) == 0  # 没开声学打的分
    stored = (run.scores_dir / "badcase.jsonl").read_bytes()
    capsys.readouterr()
    assert run_cli(run, "--relabel-only", "--acoustic") == 2  # 重标补不出声学检查，不能装作查过了
    assert (run.scores_dir / "badcase.jsonl").read_bytes() == stored
    assert "--acoustic and without --relabel-only" in capsys.readouterr().err


def test_stale_refusal_says_to_keep_the_acoustic_flag(tmp_path, monkeypatch, capsys):
    run = build_run(tmp_path)
    use_detector(monkeypatch, FakeDetector())
    assert run_cli(run, "--acoustic") == 0
    edit_cer_row(run, "clean", lambda row: row.update(hyp_norm="改 过"))
    capsys.readouterr()
    assert run_cli(run, "--relabel-only") == 2
    # 照提示重跑时漏了 --acoustic，声学剔除会悄悄消失
    assert "--acoustic and without --relabel-only" in capsys.readouterr().err

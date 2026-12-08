"""CLI 的外部行为：运行目录 → scores/badcase.jsonl 和 badcase_summary.json。
续跑、--relabel-only、--exclude-tier、坏阈值文件、不完整的评测（fail closed）都在这里测。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from d3eval.badcase.cli import main
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl
from tests.badcase_support import asr_row, silence, speech_like, write_wav

EVAL_DIR = Path(__file__).resolve().parents[1]
TEXT = "今天天气很好我们一起去公园散步然后回家吃饭休息"
SECONDS = 0.25 * len(TEXT)
META = {"dataset": "test-zh", "ability": "voice_cloning", "ref_source": "zh", "cer_text": TEXT}


def add_request(run: RunDir, rid: str, meta: dict) -> None:
    append_jsonl(
        run.requests_path,
        {
            "id": rid,
            "text": meta["cer_text"],
            "references": [{"audio_path": "prompt.wav", "text": "提示"}],
            "previous_takes": [],
            "sampling": {},
            "meta": meta,
        },
    )


def add_result(
    run: RunDir, rid: str, *, status: str = "ok", error_kind: str | None = None, finish_reason="stop"
) -> None:
    append_jsonl(
        run.results_path,
        {
            "id": rid,
            "status": status,
            "wav": run.wav_relpath(rid) if status == "ok" else None,
            "finish_reason": finish_reason if status == "ok" else None,
            "completion_tokens": 40,
            "sample_rate": 16000,
            "duration_s": None,
            "elapsed_s": 0.1,
            "error_kind": error_kind,
            "attempts": 1,
            "error": None if status == "ok" else "boom",
        },
    )


def build_run(root: Path) -> RunDir:
    """clean（完整）、lead（前导静音，软）、pause（内部静音，硬）、empty（0 帧，硬）是分析过的；
    err 是生成失败；nores 没有结果行；miss（ok 但 wav 不存在）和 junk（ok 但读不了）是不完整。"""
    run = RunDir(root / "run")
    speech = speech_like(SECONDS)
    half = len(speech) // 2
    audio = {
        "clean": speech,
        "lead": np.concatenate([silence(3.0), speech]),
        "pause": np.concatenate([speech[:half], silence(4.5), speech[half:]]),
        "empty": np.zeros(0),
    }
    for rid, x in audio.items():
        write_wav(run.wav_path(rid), x)
        meta = {k: v for k, v in META.items() if not (rid == "pause" and k == "ref_source")}
        add_request(run, rid, meta)
        add_result(run, rid)
        hyp = "" if rid == "empty" else TEXT
        append_jsonl(run.scores_dir / "cer.jsonl", asr_row(hyp, TEXT, rid=rid))
    add_request(run, "err", META)
    add_result(run, "err", status="error", error_kind="rejected")
    add_request(run, "miss", META)
    add_result(run, "miss")  # 结果说 ok，wav 却不存在
    add_request(run, "nores", META)  # 没有任何结果行
    add_request(run, "junk", META)
    add_result(run, "junk")
    run.wav_path("junk").parent.mkdir(parents=True, exist_ok=True)
    run.wav_path("junk").write_bytes(b"this is not a wav file")
    return run


def run_cli(run: RunDir, *extra: str) -> int:
    return main([str(run.path), *extra])


def load_summary(run: RunDir) -> dict:
    return json.loads((run.path / "badcase_summary.json").read_text(encoding="utf-8"))


def load_records(run: RunDir) -> dict:
    return {row["id"]: row for row in read_jsonl(run.scores_dir / "badcase.jsonl")}


def corrupt_keeping_stat(path: Path) -> None:
    st = path.stat()
    path.write_bytes(b"\0" * st.st_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_summary_counts_analyzed_incomplete_and_not_generated_items_separately(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    overall = load_summary(run)["overall"]
    assert overall["n_requests"] == 8
    assert overall["n_analyzed"] == 4
    assert overall["n_incomplete"] == 2
    assert overall["incomplete_by_reason"] == {"wav: missing_wav": 1, "wav: unreadable_wav": 1}
    assert overall["n_not_generated"]["by_reason"] == {"error:rejected": 1, "no_result": 1}
    assert overall["labels"]["silence_internal_long"]["hard"]["hit"] == 1
    assert overall["labels"]["silence_internal_long"]["hard"]["den"] == 3  # empty 没有静音检查
    assert overall["labels"]["silence_lead_long"]["soft"]["hit"] == 1
    assert overall["labels"]["silence_lead_long"]["hard"]["hit"] == 0
    assert overall["labels"]["cer_high"]["hard"]["den"] == 4
    assert overall["labels"]["empty_audio"]["hard"] == {"hit": 1, "den": 4, "rate": 0.25}


def test_train_exclusion_has_both_hard_and_any_label_rates_over_analyzed_items_only(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    exclude = load_summary(run)["overall"]["train_exclude"]
    assert exclude["any_hard"]["hit"] == 2  # pause（内部静音）和 empty（0 帧）
    assert exclude["any_hard"]["den"] == 4
    assert exclude["any_label"]["hit"] == 3  # lead（软）、pause、empty
    assert exclude["any_label"]["den"] == 4


def test_groups_by_ability_and_ref_source_with_unknown_default(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    by = load_summary(run)["by"]
    assert by["ref_source"]["zh"]["n_analyzed"] == 3
    assert by["ref_source"]["unknown"]["n_analyzed"] == 1
    assert by["ability"]["voice_cloning"]["n_analyzed"] == 4
    assert by["len_bucket"]["21–60"]["n_analyzed"] == 4


def test_default_exclude_tier_is_soft_and_hard_can_still_be_asked_for(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    default = load_records(run)
    assert default["lead"]["excluded"] is True  # 只有软标签，默认 soft 即剔除
    assert default["clean"]["excluded"] is False
    assert load_summary(run)["exclude_tier"] == "soft"

    run_cli(run, "--exclude-tier", "hard")
    hard = load_records(run)
    assert hard["lead"]["excluded"] is False
    assert hard["pause"]["excluded"] is True
    assert hard["err"]["excluded"] is True
    assert load_summary(run)["exclude_tier"] == "hard"


def test_incomplete_and_not_generated_items_are_never_released(tmp_path):
    run = build_run(tmp_path)
    run_cli(run, "--exclude-tier", "hard")
    records = load_records(run)
    for rid in ("err", "nores", "miss", "junk"):
        assert records[rid]["excluded"] is True, rid
    assert records["miss"]["status"] == "incomplete"
    assert records["junk"]["status"] == "incomplete"


def test_split_by_tier_gives_each_tier_its_own_numerator_and_denominator(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    lead = load_summary(run)["overall"]["labels"]["silence_lead_long"]
    assert lead["soft"] == {"hit": 1, "den": 3, "rate": 1 / 3}
    assert lead["hard"] == {"hit": 0, "den": 3, "rate": 0.0}
    pause = load_summary(run)["overall"]["labels"]["silence_internal_long"]
    assert pause["hard"] == {"hit": 1, "den": 3, "rate": 1 / 3}
    assert pause["soft"] == {"hit": 0, "den": 3, "rate": 0.0}


def test_missing_wav_and_unreadable_wav_are_incomplete_not_not_generated(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    records = load_records(run)
    assert records["miss"]["status"] == "incomplete"
    assert records["miss"]["incomplete"] == [{"check": "wav", "reason": "missing_wav"}]
    assert records["junk"]["incomplete"] == [{"check": "wav", "reason": "unreadable_wav"}]


def test_empty_audio_counts_as_a_hard_label_in_numerator_and_denominator(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    empty = load_records(run)["empty"]
    assert empty["status"] == "analyzed"
    assert {"name": "empty_audio", "tier": "hard"} in empty["labels"]
    assert empty["excluded"] is True


def test_rerun_reuses_stored_scores_without_reading_the_audio_again(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    first = load_records(run)["clean"]["scores"]
    corrupt_keeping_stat(run.wav_path("clean"))  # 大小和时间戳不变，内容坏了
    assert run_cli(run) == 0
    again = load_records(run)["clean"]
    assert again["status"] == "analyzed"
    assert again["scores"] == first


def test_relabel_only_uses_stored_scores_and_counts_items_without_scores(tmp_path):
    run = build_run(tmp_path)
    run_cli(run)
    corrupt_keeping_stat(run.wav_path("pause"))
    thresholds = tmp_path / "t.json"
    thresholds.write_text(
        json.dumps({"silence_internal_soft_s": 20, "silence_internal_hard_s": 20}), encoding="utf-8"
    )
    add_request(run, "late", META)
    write_wav(run.wav_path("late"), speech_like(SECONDS))
    add_result(run, "late")

    assert run_cli(run, "--thresholds", str(thresholds), "--relabel-only") == 0
    summary = load_summary(run)
    assert summary["overall"]["n_analyzed"] == 4
    assert summary["overall"]["n_not_analyzed"] == 1
    assert summary["overall"]["labels"]["silence_internal_long"]["hard"]["hit"] == 0
    assert summary["thresholds"]["silence_internal_hard_s"] == 20
    assert load_records(run)["pause"]["labels"] == []


def test_missing_cer_file_makes_every_analyzed_item_incomplete_not_silently_unevaluated(tmp_path):
    run = build_run(tmp_path)
    (run.scores_dir / "cer.jsonl").unlink()
    run_cli(run)
    overall = load_summary(run)["overall"]
    assert overall["n_analyzed"] == 0
    assert overall["n_incomplete"] == 6
    assert overall["incomplete_by_reason"]["transcript: no ASR row (scores/cer.jsonl)"] == 4
    assert overall["labels"]["cer_high"]["hard"]["den"] == 0
    assert overall["n_incomplete_flagged"] == 3  # lead、pause、empty 已有波形标签
    assert overall["n_undetermined"] == 3  # clean、miss、junk 既不完整又没有标签


def test_incomplete_items_with_a_label_count_in_the_rates_and_only_unlabelled_ones_are_undetermined(tmp_path):
    run = build_run(tmp_path)
    rows = [row for row in read_jsonl(run.scores_dir / "cer.jsonl") if row["id"] != "lead"]
    (run.scores_dir / "cer.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    run_cli(run)
    overall = load_summary(run)["overall"]
    assert overall["n_analyzed"] == 3
    assert overall["n_incomplete"] == 3
    assert overall["n_incomplete_flagged"] == 1  # lead：转写缺失，但前导静音已标
    assert overall["n_undetermined"] == 2  # miss、junk：不完整且无标签
    assert overall["train_exclude"]["any_label"] == {"hit": 3, "den": 4, "rate": 0.75}
    assert overall["train_exclude"]["any_hard"] == {"hit": 2, "den": 4, "rate": 0.5}
    assert overall["labels"]["silence_lead_long"]["soft"]["hit"] == 1
    assert overall["labels"]["cer_high"]["hard"]["den"] == 3  # lead 的转写没评，不进分母


def test_an_empty_wav_without_a_cer_row_still_shows_in_the_empty_audio_rate(tmp_path):
    run = build_run(tmp_path)
    rows = [row for row in read_jsonl(run.scores_dir / "cer.jsonl") if row["id"] != "empty"]
    (run.scores_dir / "cer.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    run_cli(run)
    empty = load_records(run)["empty"]
    assert empty["status"] == "incomplete"
    assert {"name": "empty_audio", "tier": "hard"} in empty["labels"]
    rule = load_summary(run)["overall"]["labels"]["empty_audio"]["hard"]
    assert rule["hit"] == 1
    assert rule["den"] == 4  # clean、lead、pause 和 empty 都跑了波形检查


def test_scoring_gaps_do_not_inflate_the_rates_and_the_any_rate_is_a_lower_bound(tmp_path):
    # 没有转写行：clean 没有标签，但它的波形检查都跑了，必须进分母；miss、junk 读不了 wav，不进任何分母
    run = build_run(tmp_path)
    (run.scores_dir / "cer.jsonl").unlink()
    run_cli(run)
    overall = load_summary(run)["overall"]
    assert overall["train_exclude"]["any_label"] == {"hit": 3, "den": 4, "rate": 0.75}
    assert overall["train_exclude"]["any_is_lower_bound"] is True
    assert overall["train_exclude"]["n_undetermined_with_audio"] == 1  # clean
    assert overall["labels"]["silence_internal_long"]["hard"] == {"hit": 1, "den": 3, "rate": 1 / 3}
    assert overall["labels"]["empty_audio"]["hard"] == {"hit": 1, "den": 4, "rate": 0.25}


def test_a_run_with_no_incomplete_items_has_no_lower_bound(tmp_path):
    run = build_run(tmp_path)
    keep = {"clean", "lead", "pause", "empty"}  # 去掉 miss、junk（读不了 wav）和 err、nores（没有音频）
    for path in (run.requests_path, run.results_path):
        rows = [row for row in read_jsonl(path) if row["id"] in keep]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    run_cli(run)
    overall = load_summary(run)["overall"]
    assert overall["n_incomplete"] == 0
    assert overall["train_exclude"]["any_is_lower_bound"] is False
    assert overall["train_exclude"]["n_undetermined_with_audio"] == 0


def test_a_short_target_without_an_anchor_is_outside_the_early_stop_denominator(tmp_path):
    run = build_run(tmp_path)
    add_request(run, "short", {**META, "cer_text": "知道了"})
    write_wav(run.wav_path("short"), speech_like(0.75))
    add_result(run, "short")
    append_jsonl(run.scores_dir / "cer.jsonl", asr_row("知吃了", "知道了", rid="short"))  # 道和到同读，换成不同音的字
    run_cli(run)
    early = load_summary(run)["overall"]["labels"]["early_stop"]
    assert early["soft"] == {"hit": 0, "den": 4, "rate": 0.0}  # 3 字错 1 字不判早停；clean、lead、pause、empty 照常


def test_a_cer_row_without_hyp_norm_is_incomplete_and_does_not_stop_the_run(tmp_path):
    run = build_run(tmp_path)
    rows = read_jsonl(run.scores_dir / "cer.jsonl")
    for row in rows:
        if row["id"] == "lead":
            del row["hyp_norm"]
    (run.scores_dir / "cer.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    assert run_cli(run) == 0
    lead = load_records(run)["lead"]
    assert lead["status"] == "incomplete"
    assert lead["excluded"] is True
    # build_run 带参考文字稿：转写不完整时，参考泄漏也没法比，同样记为不完整
    assert [item["check"] for item in lead["incomplete"]] == ["transcript", "ref_leak"]
    assert "hyp_norm" in lead["incomplete"][0]["reason"]
    assert load_summary(run)["overall"]["n_incomplete"] == 3


def test_missing_finish_reason_is_incomplete_only_when_the_backend_reports_finish_reason(tmp_path):
    run = build_run(tmp_path)
    add_result(run, "clean", finish_reason=None)  # 结果行的最后一行为准
    run_cli(run)
    assert load_records(run)["clean"]["status"] == "incomplete"

    run.write_run({"backend": "ground-truth"})  # 真人录音：后端从不报 finish_reason
    run_cli(run)
    assert load_records(run)["clean"]["status"] == "analyzed"


def test_unknown_threshold_key_is_refused_before_anything_is_written(tmp_path):
    run = build_run(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"nope": 1}), encoding="utf-8")
    assert run_cli(run, "--thresholds", str(bad)) == 2
    assert not (run.path / "badcase_summary.json").exists()
    assert not (run.scores_dir / "badcase.jsonl").exists()


def test_nan_threshold_is_refused_before_anything_is_written(tmp_path):
    run = build_run(tmp_path)
    bad = tmp_path / "nan.json"
    bad.write_text('{"duration_ratio_high": NaN}', encoding="utf-8")
    assert run_cli(run, "--thresholds", str(bad)) == 2
    assert not (run.path / "badcase_summary.json").exists()


def test_module_entry_point_runs_relabel_only(tmp_path):
    run = build_run(tmp_path)
    assert run_cli(run) == 0
    proc = subprocess.run(
        [sys.executable, "-m", "d3eval.badcase", str(run.path), "--relabel-only"],
        cwd=EVAL_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    assert load_summary(run)["overall"]["n_analyzed"] == 4

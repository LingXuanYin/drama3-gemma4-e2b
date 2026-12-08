"""teacher/rounds.py 的外部行为：假轮目录 → NEXT.jsonl / FINAL 运行目录 / 退出码。

假轮目录按 eval/d3eval/runfiles.py 的格式造：run.json、requests.jsonl、results.jsonl、wavs/、codes/、
scores/cer.jsonl、scores/badcase.jsonl。wav 是真文件；badcase 记录的输入指纹按这些真文件算
（大小、mtime、finish_reason、cer 行的 sha1），改了 wav、结果行或 cer 行，记录就对不上。
badcase 记录按 badcase CLI 收尾后的形状写（excluded、labels、reasons 齐全），只有 raw 是例外。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from teacher.rounds import (
    ANALYZER_VERSION,
    DETECTOR_ERROR,
    DETECTOR_UNAVAILABLE,
    NO_ASR_ROW,
    NO_RESULT,
    NO_SPEECH,
    _digest,
    main,
)

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Take:
    """一轮里一个请求的结果（造假数据用）。outcome：

    pass               生成成功，badcase 过检（analyzed、无标签、excluded 为假）
    fail               生成成功，被 reverb 标记（analyzed、excluded 为真，照常重生成）
    no_speech          音频里没有语音帧：音频内容的失败（incomplete、excluded 为真，照常重生成）
    incomplete         badcase 有一条不完整，原因是 reason（默认没有 ASR 行：QC 缺口，拒绝）
    detector_unavailable、detector_error   声学检测器不可用、出错（QC 缺口，拒绝）
    gen_error          生成失败，服务端错误（not_generated，照常重试）
    no_result          results.jsonl 里没有这个 id 的行（not_generated、reason no_result：QC 缺口，拒绝）
    rejected           教师接不了这个请求（results 的 error_kind=rejected，不重试）
    missing            这一轮没有 badcase 记录
    raw                只有分析中途写的原始行（没有 excluded、labels、reasons）
    not_analyzed       relabel-only 下没有已存分数（status=not_analyzed）
    labelled_pass      有标签却没剔除（只会在 --exclude-tier hard 下出现）
    """

    id: str
    outcome: str = "pass"
    ability: str | None = "voice_cloning"
    duration: float = 2.0
    timestamps: bool = False
    reason: str = NO_ASR_ROW
    check: str = "transcript"  # incomplete 条目的检查名：说话人的原因要带 speaker 这类名字才归说话人一类


_ERROR_KIND = {"gen_error": "server_or_unknown", "rejected": "rejected"}
_INCOMPLETE = ("incomplete", "no_speech", "detector_unavailable", "detector_error")


def request_row(take: Take) -> dict:
    meta = {"dataset": "t", "ref_source": "zh", "cer_text": f"文本{take.id}"}
    if take.ability is not None:
        meta["ability"] = take.ability
    return {"id": take.id, "text": f"文本{take.id}", "references": [], "previous_takes": [],
            "sampling": {"temperature": 0.7}, "meta": meta}


def result_row(take: Take) -> dict:
    if take.outcome in _ERROR_KIND:
        return {
            "id": take.id, "status": "error", "wav": None, "finish_reason": None, "completion_tokens": None,
            "sample_rate": None, "duration_s": None, "elapsed_s": 1.0,
            "error_kind": _ERROR_KIND[take.outcome], "attempts": 1, "error": "boom",
        }
    return {
        "id": take.id, "status": "ok", "wav": f"wavs/{take.id}.wav", "finish_reason": "stop",
        "completion_tokens": 50, "sample_rate": 24000, "duration_s": take.duration, "elapsed_s": 1.0,
        "error_kind": None, "attempts": 1, "error": None,
    }


def cer_row(take: Take, name: str, wav: bytes) -> dict:
    """scores/cer.jsonl 的一行：input.wav 是这条 wav 的大小和 sha256（score.py 的写法）。
    fixture_round 只为区分两轮的同一个 id。"""
    text = f"文本{take.id}"
    return {
        "id": take.id, "cer": 0.0, "ref_norm": text, "hyp_text": text, "hyp_norm": text,
        "ins": 0, "del": 0, "sub": 0, "ref_len": len(text),
        "timestamps": [[0, 100]] if take.timestamps else None, "empty_audio": False,
        "elapsed_s": 0.1, "scoring_version": 1, "fixture_round": name,
        "input": {"wav": {"size": len(wav), "sha256": hashlib.sha256(wav).hexdigest()},
                  "cer_text": text, "prompt": None},
    }


def _incomplete_items(take: Take) -> list[dict]:
    if take.outcome == "no_speech":
        return [{"check": "reverb", "reason": NO_SPEECH}, {"check": "noise", "reason": NO_SPEECH}]
    if take.outcome == "detector_unavailable":
        return [{"check": c, "reason": f"{DETECTOR_UNAVAILABLE}Brouhaha checkpoint not found: x.ckpt"}
                for c in ("reverb", "noise")]
    if take.outcome == "detector_error":
        return [{"check": c, "reason": f"{DETECTOR_ERROR}RuntimeError: boom"} for c in ("reverb", "noise")]
    return [{"check": take.check, "reason": take.reason}]


def badcase_record(take: Take, rd: Path, *, cer: dict | None, acoustic: str, acoustic_key: bool,
                   speaker: str = "speaker-test", speaker_key: bool = True) -> dict:
    """badcase 收尾后的一条记录。输入指纹按 rd 里现在的 wav 和传进来的 cer 行算。"""
    wav = rd / "wavs" / f"{take.id}.wav"
    st = wav.stat() if wav.is_file() else None
    base = {
        "id": take.id,
        "group": {"ability": take.ability or "unknown", "ref_source": "zh", "len_bucket": "≤20"},
        "analyzer": ANALYZER_VERSION,
        "wav": f"wavs/{take.id}.wav",
        "scores": {"duration_s": take.duration},
        "evidence": {},
        "not_evaluated": [] if take.timestamps else [{"check": "timestamps", "reason": "no timestamps"}],
        "incomplete": [],
        "labels": [],
        "excluded": False,
        "reasons": [],
    }
    o = take.outcome
    if o in _ERROR_KIND:
        reason = f"error:{_ERROR_KIND[o]}"
        return {**base, "status": "not_generated", "reason": reason, "input": None,
                "excluded": True, "reasons": [f"not_generated:{reason}"]}
    if o == "no_result":
        return {**base, "status": "not_generated", "reason": NO_RESULT, "input": None,
                "excluded": True, "reasons": [f"not_generated:{NO_RESULT}"]}
    if o == "not_analyzed":
        return {**base, "status": "not_analyzed", "reason": "no stored scores", "input": None,
                "excluded": True, "reasons": ["not_analyzed:no stored scores"]}
    fingerprint = {
        "wav_bytes": st.st_size, "wav_mtime_ns": st.st_mtime_ns,
        "finish_reason": "stop", "finish_reason_reported": True,
        "cer_sha1": _digest(cer) if cer is not None else None,
    }
    if acoustic_key:
        fingerprint["acoustic"] = "unavailable" if o == "detector_unavailable" else acoustic
    if speaker_key:
        fingerprint["speaker"] = speaker
    if o == "raw":
        return {k: v for k, v in {**base, "status": "analyzed", "input": fingerprint}.items()
                if k not in ("labels", "excluded", "reasons")}
    if o in _INCOMPLETE:
        items = _incomplete_items(take)
        return {**base, "status": "incomplete", "input": fingerprint, "incomplete": items,
                "excluded": True, "reasons": [f"incomplete:{i['check']}:{i['reason']}" for i in items]}
    if o == "fail":
        return {**base, "status": "analyzed", "input": fingerprint, "excluded": True,
                "labels": [{"name": "reverb", "tier": "soft"}], "reasons": ["reverb:soft"]}
    if o == "labelled_pass":
        return {**base, "status": "analyzed", "input": fingerprint, "excluded": False,
                "labels": [{"name": "noise", "tier": "soft"}], "reasons": []}
    if o == "pass":
        return {**base, "status": "analyzed", "input": fingerprint}
    if o == "speaker_not_applicable":  # 单角色、没有参考音色：说话人的两项是「不适用」（未评），不是缺口
        return {**base, "status": "analyzed", "input": fingerprint, "not_evaluated": [
            {"check": "drift", "reason": "no reference audio: drift not judged (drift_gap needs a reference, drift_window_gap needs the reference language)"},
            {"check": "voice", "reason": "no reference audio: voice check not run"},
        ]}
    raise AssertionError(f"no record for outcome {o!r}")


def _write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def build_round(
    root: Path, name: str, takes: list[Take], *, acoustic: str = "brouhaha-test", acoustic_key: bool = True,
    speaker: str = "speaker-test", speaker_key: bool = True,
) -> Path:
    """造一轮运行目录。wav 内容带轮名和 id，方便断言入库的是哪一轮的音频。"""
    rd = root / name
    rd.mkdir(parents=True)
    (rd / "run.json").write_text(
        json.dumps({"backend": "teacher", "backend_url": "http://x", "model_tag": "t", "dataset": "t",
                    "sampling": {}, "created_at": "2026-11-27T00:00:00+00:00", "git_commit": "x"}),
        encoding="utf-8",
    )
    _write_lines(rd / "requests.jsonl", [request_row(t) for t in takes])
    _write_lines(rd / "results.jsonl", [result_row(t) for t in takes if t.outcome not in ("missing", "no_result")])
    cers: dict[str, dict] = {}
    for t in takes:
        if t.outcome in ("missing", "no_result") or t.outcome in _ERROR_KIND:
            continue
        wav = f"{name}:{t.id}".encode("utf-8")
        (rd / "wavs").mkdir(exist_ok=True)
        (rd / "wavs" / f"{t.id}.wav").write_bytes(wav)
        (rd / "codes").mkdir(exist_ok=True)
        (rd / "codes" / f"{t.id}.npy").write_bytes(f"codes:{name}:{t.id}".encode("utf-8"))
        if not (t.outcome == "incomplete" and t.reason == NO_ASR_ROW):
            cers[t.id] = cer_row(t, name, wav)
    _write_lines(rd / "scores" / "cer.jsonl", list(cers.values()))
    records = [
        badcase_record(t, rd, cer=cers.get(t.id), acoustic=acoustic, acoustic_key=acoustic_key,
                       speaker=speaker, speaker_key=speaker_key)
        for t in takes if t.outcome != "missing"
    ]
    _write_lines(rd / "scores" / "badcase.jsonl", records)
    return rd


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_of(rd: Path, rid: str, file: str = "requests.jsonl") -> dict:
    return next(row for row in read_rows(rd / file) if row["id"] == rid)


def request_lines(rd: Path, ids: set[str]) -> list[str]:
    """requests.jsonl 里属于 ids 的原始行（不重新序列化）。"""
    return [line for line in (rd / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if json.loads(line)["id"] in ids]


def edit_row(path: Path, rid: str, change) -> None:
    rows = read_rows(path)
    for row in rows:
        if row["id"] == rid:
            change(row)
    _write_lines(path, rows)


def resync_cer_sha1(rd: Path, rid: str) -> None:
    """把 badcase 记录里的 cer_sha1 对齐到 cer 行现在的样子：只改指纹，不改别的（让别的检查单独红）。"""
    cer = row_of(rd, rid, "scores/cer.jsonl")
    edit_row(rd / "scores" / "badcase.jsonl", rid, lambda rec: rec["input"].update(cer_sha1=_digest(cer)))


def run_next(out: Path, *rounds: Path, extra: tuple[str, ...] = ()) -> int:
    return main(["next", "--rounds", *map(str, rounds), "--out", str(out), *extra])


def run_collect(out: Path, *rounds: Path, extra: tuple[str, ...] = ()) -> int:
    return main(["collect", "--rounds", *map(str, rounds), "--out", str(out), *extra])


# ---------------------------------------------------------------- next：挑重生成


def test_next_repeats_failed_request_verbatim_and_skips_passing_ones(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail"), Take("c", outcome="gen_error")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"b", "c"})


def test_next_refuses_without_writing_when_a_request_has_no_badcase_record(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("missing-id", outcome="missing")])
    out = tmp_path / "NEXT.jsonl"
    out.write_text("stale\n", encoding="utf-8")

    assert run_next(out, r1) != 0

    assert out.read_text(encoding="utf-8") == "stale\n"
    assert "missing-id" in capsys.readouterr().err


def test_next_refuses_when_round_one_is_missing_a_record_even_with_a_second_round(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("gone-id", outcome="missing")])
    r2 = build_round(tmp_path, "r2", [Take("a", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2) != 0

    assert not out.exists()
    assert "gone-id" in capsys.readouterr().err


def test_next_refuses_acoustic_off_records_unless_allowed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("acoustic-fail", outcome="fail")], acoustic="off")
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert not out.exists()
    assert "acoustic-fail" in capsys.readouterr().err

    assert run_next(out, r1, extra=("--allow-no-acoustic",)) == 0
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"acoustic-fail"})


def test_next_refuses_a_round_that_was_never_fully_analysed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a", outcome="fail"), Take("unanalysed-id", outcome="not_analyzed")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert not out.exists()
    assert "unanalysed-id" in capsys.readouterr().err


def test_next_refuses_a_labelled_take_that_was_not_excluded(tmp_path, capsys):
    # --exclude-tier hard 下，软标签的样本 excluded 为假；训练集里不允许有任何被标记的样本
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("labelled-id", outcome="labelled_pass")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert not out.exists()
    assert "labelled-id" in capsys.readouterr().err


def test_next_treats_a_raw_row_from_an_interrupted_analysis_as_no_record(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("raw1", outcome="raw")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert not out.exists()
    assert "raw1" in capsys.readouterr().err


def test_next_refuses_a_later_round_with_an_id_that_round_one_does_not_have(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("stray", outcome="fail")])  # 轮次顺序或拼接错了
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2) != 0
    assert not out.exists()
    assert "stray" in capsys.readouterr().err


def test_next_runs_as_a_script_from_the_repo_root(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    proc = subprocess.run(
        [sys.executable, "-m", "teacher.rounds", "next", "--rounds", str(r1), "--out", str(out)],
        cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8",
    )

    assert proc.returncode == 0, proc.stderr
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"b"})


def test_next_stops_retrying_at_the_take_cap_counted_across_rounds(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("x", outcome="fail"), Take("y", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("x", outcome="fail"), Take("y", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2, extra=("--max-takes", "2")) == 0
    assert out.read_text(encoding="utf-8") == ""  # x、y 都已经用了 2 个 take，到上限，不再挑

    assert run_next(out, r1, r2, extra=("--max-takes", "3")) == 0
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r2, {"x", "y"})


def test_next_never_retries_a_request_the_teacher_rejected(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("rej", outcome="rejected"), Take("err", outcome="gen_error")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"err"})


def test_next_counts_a_missing_acoustic_key_as_off(tmp_path):
    # 没有声学检测那次改动的 badcase CLI 写的 input 没有 acoustic 这个键：没有这个键就是没开声学检测
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")], acoustic_key=False)
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert run_next(out, r1, extra=("--allow-no-acoustic",)) == 0


def test_next_refuses_speaker_off_records_unless_allowed(tmp_path, capsys):
    # 照 --allow-no-acoustic：没开 --speaker 的 badcase 默认拒绝，确需放行加 --allow-no-speaker
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("speaker-fail", outcome="fail")], speaker="off")
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert not out.exists()
    err = capsys.readouterr().err
    assert "speaker-fail" in err and "--allow-no-speaker" in err

    assert run_next(out, r1, extra=("--allow-no-speaker",)) == 0
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"speaker-fail"})


def test_next_counts_a_missing_speaker_key_as_off(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")], speaker_key=False)
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0
    assert run_next(out, r1, extra=("--allow-no-speaker",)) == 0


def test_next_writes_an_empty_file_and_says_so_when_nothing_is_left(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8") == ""
    assert "没有要重生成的" in capsys.readouterr().out


def test_next_says_how_many_it_picked_by_status(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="gen_error"), Take("c", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    printed = capsys.readouterr().out
    assert "挑出重生成 2 个" in printed
    assert "analyzed 1" in printed and "not_generated 1" in printed


def test_next_refuses_a_round_file_with_a_corrupt_line_in_the_middle(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    lines = (r1 / "results.jsonl").read_text(encoding="utf-8").splitlines()
    (r1 / "results.jsonl").write_text("\n".join([lines[0], "{not json", *lines[1:]]) + "\n", encoding="utf-8")
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    assert "results.jsonl" in capsys.readouterr().err


def test_next_still_exits_zero_when_the_console_cannot_encode_its_messages(tmp_path):
    # NEXT 先写出，打印在后面：控制台编码装不下中文时，打印不能让命令以为失败
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}

    proc = subprocess.run(
        [sys.executable, "-m", "teacher.rounds", "next", "--rounds", str(r1), "--out", str(out)],
        cwd=REPO, env=env, capture_output=True,
    )

    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"b"})
    assert "挑出重生成".encode("utf-8") in proc.stdout


# ---------------------------------------------------------------- 1：QC 缺口不能变成坏样本


@pytest.mark.parametrize("outcome", ["detector_unavailable", "detector_error"])
def test_next_refuses_a_detector_problem_and_names_the_acoustic_step(tmp_path, capsys, outcome):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("no-detector-id", outcome=outcome)])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "no-detector-id" in err and "重跑声学检测" in err


@pytest.mark.parametrize("reason", [
    NO_ASR_ROW,
    "no hyp_text in the ASR row",
    "malformed hyp_text: not a string",
    "malformed timestamps",
])
def test_next_refuses_an_asr_gap_and_names_the_cer_step(tmp_path, capsys, reason):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("asr-gap-id", outcome="incomplete", reason=reason)])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "asr-gap-id" in err and "重跑 cer 打分" in err


@pytest.mark.parametrize("reason", [
    "model unavailable: FileNotFoundError: x",
    f"{DETECTOR_ERROR}RuntimeError: boom",
])
def test_next_refuses_a_speaker_detector_problem_and_names_the_speaker_step(tmp_path, capsys, reason):
    # 说话人检测器出错是说话人的缺口：以前按前缀归到声学，提示成了 --acoustic
    r1 = build_round(tmp_path, "r1", [
        Take("a"), Take("speaker-gap-id", outcome="incomplete", reason=reason, check="speaker"),
    ])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "speaker-gap-id" in err and "重跑说话人检测" in err and "--acoustic --speaker" in err
    assert "重跑声学检测" not in err  # 说话人检测器的错不能提示去修声学


@pytest.mark.parametrize("reason", [
    "reference for speaker 1 is missing or unreadable: x",
    "reference has no samples",
    "reference without a speaker tag: cannot tell which role it belongs to",
    "two references carry the speaker tag 0",
    "no reference for speaker [1]",
    "no request text and references for the speaker check",
])
def test_next_refuses_a_speaker_reference_gap_and_names_the_speaker_step(tmp_path, capsys, reason):
    # 参考输入缺了或坏了：修输入后重跑说话人检测；不是坏样本，也不重生成
    r1 = build_round(tmp_path, "r1", [
        Take("a"), Take("ref-gap-id", outcome="incomplete", reason=reason, check="speaker"),
    ])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "ref-gap-id" in err and "重跑说话人检测" in err


@pytest.mark.parametrize("reason", [
    "segment 1 (speaker 1) not found in the ASR text",
    "alignment too poor in segment 1 (speaker 1): 1 of 5 characters matched",
    "boundary between segments 0 and 1 is not matched on both sides",
    "speaker 1: 0.80 s of speech in total (< 1 s), cannot attribute",
    "unreadable audio: x",
    "target text has no parsable speaker structure",
    "text before the first speaker tag",
    "speaker 1 has no speakable characters",
    "no timestamps",
    "7 timestamps for 3 words in hyp_text",
])
def test_speaker_audio_and_target_problems_regenerate_the_take(tmp_path, reason):
    # 音频或目标文字本身不行：剔除重生成，不是缺口，也不拒收。
    # 「没有时间戳」：cer 不给时间戳是可选能力（空音频，或后端不给），重跑 cer 也一样；「条数不符」：同一段 wav 的 ASR 输出自己对不上，重跑也一样
    r1 = build_round(tmp_path, "r1", [
        Take("a"), Take("failing-id", outcome="incomplete", reason=reason, check="speaker"),
    ])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0
    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"failing-id"})


@pytest.mark.parametrize("reason, step", [
    ("model unavailable: ", "gap"),  # 异常文字是空的
    ("model unavailable: first line\nsecond line", "gap"),  # 异常文字跨行
    ("detector error: RuntimeError: a\nb", "gap"),
    ("reference for speaker 1 is missing or unreadable: \n", "gap"),
    ("unreadable audio: ", "failing"),
    ("unreadable audio: first\nsecond", "failing"),
    ("alignment too poor in segment 1 (speaker 1): \n", "failing"),
])
def test_speaker_reasons_with_empty_or_multiline_text_are_still_recognised(tmp_path, capsys, reason, step):
    # 异常文字可能是空的或跨行：照样认得出来，不能因此整批拒收
    r1 = build_round(tmp_path, "r1", [
        Take("a"), Take("odd-id", outcome="incomplete", reason=reason, check="speaker"),
    ])
    out = tmp_path / "NEXT.jsonl"

    if step == "gap":
        assert run_next(out, r1) != 0
        assert not out.exists()
        assert "重跑说话人检测" in capsys.readouterr().err
    else:
        assert run_next(out, r1) == 0
        assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"odd-id"})


def test_a_speaker_entry_with_no_reference_voice_is_not_applicable_not_a_gap(tmp_path):
    # 单角色、没有参考音色：说话人两项是未评（不适用），不是缺口；这条照常通过
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("no-ref-id", outcome="speaker_not_applicable")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0
    assert out.read_text(encoding="utf-8") == ""


def test_next_refuses_a_not_generated_take_with_no_result_and_names_the_generation_step(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("no-result-id", outcome="no_result")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "no-result-id" in err and "重跑生成" in err


def test_next_refuses_an_incomplete_reason_it_does_not_recognise(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [
        Take("a"), Take("new-reason-id", outcome="incomplete", reason="some reason nobody has seen"),
    ])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "new-reason-id" in err and "没认出来" in err


@pytest.mark.parametrize("reason", [
    "empty target text",
    "missing finish_reason from a backend that reports it",
    "unreadable_wav",
    "7 timestamps for 3 words in hyp_text",
])
def test_next_regenerates_a_failing_incomplete_reason_instead_of_refusing(tmp_path, reason):
    # 重跑 cer、声学检测也变不了的：算失败，照常重生成（不是缺口）
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("fail-id", outcome="incomplete", reason=reason)])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"fail-id"})


def test_no_speech_is_a_failing_take_so_next_regenerates_it(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("silent-id", outcome="no_speech")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"silent-id"})


def test_a_missing_wav_with_no_audio_record_is_a_failing_take(tmp_path):
    # badcase 对没有 wav 的记录写 input 为 None（真实的形状）：没有音频就是失败，照常重生成
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("no-wav-id", outcome="incomplete", reason="missing_wav")])
    (r1 / "wavs" / "no-wav-id.wav").unlink()
    edit_row(r1 / "scores" / "badcase.jsonl", "no-wav-id", lambda rec: rec.update(input=None))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"no-wav-id"})


def test_next_refuses_a_missing_wav_record_whose_wav_has_appeared_since(tmp_path, capsys):
    # 分析时没有 wav，现在有了：记录是旧的，重跑 badcase 才会用上这段音频
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("late-wav-id", outcome="incomplete", reason="missing_wav")])
    edit_row(r1 / "scores" / "badcase.jsonl", "late-wav-id", lambda rec: rec.update(input=None))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "late-wav-id" in err and "现在有 wav" in err


def test_a_failed_generation_with_a_stray_wav_still_counts_as_failing(tmp_path):
    # badcase 对 not_generated 不读音频：多出来的 wav 不改变这条记录，不能因此拒绝（重跑 badcase 也解不开）
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("stray-id", outcome="gen_error")])
    (r1 / "wavs").mkdir(exist_ok=True)
    (r1 / "wavs" / "stray-id.wav").write_bytes(b"stray")
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"stray-id"})


def test_allow_incomplete_lets_next_regenerate_a_gap_as_a_failing_take(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("gap-id", outcome="incomplete")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, extra=("--allow-incomplete",)) == 0

    assert out.read_text(encoding="utf-8").splitlines() == request_lines(r1, {"gap-id"})


def test_collect_refuses_incomplete_qc_until_allowed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("gap-id", outcome="incomplete")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, extra=("--max-takes", "1")) != 0

    assert not final.exists()
    assert "gap-id" in capsys.readouterr().err

    assert run_collect(final, r1, extra=("--max-takes", "1", "--allow-incomplete")) == 0

    assert [row["id"] for row in read_rows(final / "rejected.jsonl")] == ["gap-id"]
    summary = json.loads((final / "collect_summary.json").read_text(encoding="utf-8"))
    assert summary["allow_incomplete"] is True


# ---------------------------------------------------------------- 2：collect 的 pending


def test_collect_refuses_while_a_failed_request_still_has_takes_left(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("keep-a"), Take("still-failing", outcome="fail")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    err = capsys.readouterr().err
    assert "still-failing" in err and "next" in err


def test_collect_allow_pending_writes_pending_rows_and_counts_them_apart(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("passing"), Take("pending-id", outcome="fail")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, extra=("--allow-pending",)) == 0

    assert read_rows(final / "rejected.jsonl") == [{
        "id": "pending-id", "ability": "voice_cloning", "n_takes": 1, "teacher_rejected": False, "pending": True,
        "rounds": [{"round": 1, "status": "analyzed", "excluded": True, "reasons": ["reverb:soft"]}],
    }]
    total = json.loads((final / "collect_summary.json").read_text(encoding="utf-8"))["total"]
    assert (total["n_requests"], total["n_accepted"], total["n_rejected"], total["n_pending"]) == (2, 1, 0, 1)
    assert total["n_requests"] == total["n_accepted"] + total["n_rejected"] + total["n_pending"]


def test_max_takes_decides_what_is_still_pending(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("capped-id", outcome="fail")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0  # 默认上限 5：这个 id 还有 take 可用
    assert not final.exists()

    assert run_collect(final, r1, extra=("--max-takes", "1")) == 0  # 上限 1：已经用完，不是 pending
    assert read_rows(final / "rejected.jsonl")[0]["pending"] is False


def test_collect_default_cap_is_the_same_as_next(tmp_path):
    # 默认上限和 next 一样是 5：4 次都失败还能再 next 一次，所以是 pending；5 次才到上限
    four = [build_round(tmp_path, f"r{n}", [Take("x-id", outcome="fail")]) for n in range(1, 5)]
    final = tmp_path / "FINAL"

    assert run_collect(final, *four) != 0
    assert not final.exists()

    five = [*four, build_round(tmp_path, "r5", [Take("x-id", outcome="fail")])]
    assert run_collect(final, *five) == 0
    assert read_rows(final / "rejected.jsonl")[0]["pending"] is False


# ---------------------------------------------------------------- 3：轮的链


def test_next_refuses_a_round_missing_ids_the_previous_round_left_for_retry(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("keep-a", outcome="fail"), Take("lost-id", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("keep-a", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "缺 1 个" in err and "lost-id" in err


def test_next_refuses_a_round_with_ids_the_previous_round_passed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("kept-id"), Take("fail-id", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("kept-id", outcome="fail"), Take("fail-id", outcome="fail")])
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "多出 1 个" in err and "kept-id" in err


def test_a_lower_max_takes_than_the_rounds_were_made_with_shows_as_extra_ids(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("x-id", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("x-id", outcome="fail")])  # 用默认上限 5 生成的
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1, r2, extra=("--max-takes", "1")) != 0

    assert not out.exists()
    assert "多出 1 个" in capsys.readouterr().err


def test_collect_refuses_a_round_that_regenerates_an_id_the_previous_round_passed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("passed-again-id")])
    r2 = build_round(tmp_path, "r2", [Take("passed-again-id")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2) != 0

    assert not final.exists()
    assert "passed-again-id" in capsys.readouterr().err


def test_collect_refuses_the_same_round_directory_given_twice_under_another_spelling(tmp_path, monkeypatch, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    final = tmp_path / "FINAL"
    monkeypatch.chdir(tmp_path)

    assert run_collect(final, r1, Path("r1")) != 0

    assert not final.exists()
    assert "同一个目录" in capsys.readouterr().err


# ---------------------------------------------------------------- 4：FINAL 带 cer 行，和 wav 对得上


def test_final_scores_cer_rows_come_from_the_round_each_take_was_accepted_in(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("b")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2) == 0

    rows = {row["id"]: row for row in read_rows(final / "scores" / "cer.jsonl")}
    assert set(rows) == {"a", "b"}
    assert rows["a"] == row_of(r1, "a", "scores/cer.jsonl")
    assert rows["b"] == row_of(r2, "b", "scores/cer.jsonl")
    assert rows["b"]["fixture_round"] == "r2"


def test_final_cer_rows_match_their_wavs_by_size_and_sha256(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    rows = read_rows(final / "scores" / "cer.jsonl")
    assert [row["id"] for row in rows] == ["a", "b"]
    for row in rows:
        wav = (final / "wavs" / f"{row['id']}.wav").read_bytes()
        assert row["input"]["wav"] == {"size": len(wav), "sha256": hashlib.sha256(wav).hexdigest()}


def test_collect_refuses_a_cer_row_whose_wav_fingerprint_does_not_match(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("sha-id")])
    edit_row(r1 / "scores" / "cer.jsonl", "sha-id", lambda row: row["input"]["wav"].update(sha256="0" * 64))
    resync_cer_sha1(r1, "sha-id")  # 记录和 cer 行对得上，只剩指纹和 wav 对不上这一处
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    err = capsys.readouterr().err
    assert "cer 行的 wav 指纹" in err and "sha-id" in err


def test_collect_refuses_a_cer_row_without_a_wav_fingerprint(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("nofp-id")])
    edit_row(r1 / "scores" / "cer.jsonl", "nofp-id", lambda row: row.pop("input"))
    resync_cer_sha1(r1, "nofp-id")
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    assert "nofp-id" in capsys.readouterr().err


def test_self_check_catches_a_copy_that_lost_the_mtime(tmp_path, monkeypatch, capsys):
    # badcase 在 FINAL 上会看 wav 的 mtime：拷贝丢了 mtime，FINAL 就复现不了记录
    r1 = build_round(tmp_path, "r1", [Take("lost-mtime-id")])

    def no_links(src, dst):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(shutil, "copy2", shutil.copyfile)
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not (final / "collect_summary.json").exists()
    assert "lost-mtime-id" in capsys.readouterr().err


# ---------------------------------------------------------------- 5：记录和现在的文件对得上


def test_next_refuses_a_record_whose_wav_bytes_changed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("rewritten-id", outcome="fail")])
    (r1 / "wavs" / "rewritten-id.wav").write_bytes(b"rewritten after analysis, longer")
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "rewritten-id" in err and "wav 大小变了" in err


def test_next_refuses_a_record_whose_wav_mtime_changed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("touched-id", outcome="fail")])
    wav = r1 / "wavs" / "touched-id.wav"
    st = wav.stat()
    os.utime(wav, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # 大小不变，只有 mtime 变了
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "touched-id" in err and "wav 修改时间变了" in err


def test_next_refuses_a_record_whose_finish_reason_changed(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("fr-id", outcome="fail")])
    edit_row(r1 / "results.jsonl", "fr-id", lambda row: row.update(finish_reason="length"))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "fr-id" in err and "finish_reason 变了" in err


def test_next_refuses_a_record_whose_cer_row_changed_since_analysis(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("cer-id", outcome="fail")])
    edit_row(r1 / "scores" / "cer.jsonl", "cer-id", lambda row: row.update(hyp_text="重新打分后的文字"))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "cer-id" in err and "cer 行变了" in err


def test_next_refuses_a_not_generated_record_whose_result_is_now_ok(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("ng-id", outcome="gen_error")])
    edit_row(r1 / "results.jsonl", "ng-id", lambda row: row.update(
        status="ok", wav="wavs/ng-id.wav", error_kind=None, error=None, duration_s=1.0))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "ng-id" in err and "生成结果变了" in err


def test_collect_refuses_stale_records_before_writing(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    (r1 / "wavs" / "a.wav").write_bytes(b"changed")
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    assert "wav 大小变了" in capsys.readouterr().err


# ---------------------------------------------------------------- 6：汇总里的两个计数


def test_collect_counts_accepted_entries_without_timestamps_and_prints_it(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("no-ts"), Take("with-ts", timestamps=True)])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    summary = json.loads((final / "collect_summary.json").read_text(encoding="utf-8"))
    assert summary["total"]["n_accepted_no_timestamps"] == 1
    assert "入库里没有时间戳（时间戳规则没跑）：1 条" in capsys.readouterr().out


def test_collect_counts_accepted_entries_without_ability_as_unknown_and_prints_it(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("no-ability", ability=None), Take("has-ability")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    summary = json.loads((final / "collect_summary.json").read_text(encoding="utf-8"))
    assert summary["total"]["n_accepted_ability_unknown"] == 1
    assert summary["by_ability"]["unknown"]["n_accepted"] == 1
    assert "meta.ability 缺失（记作 unknown）：1 条" in capsys.readouterr().out


# ---------------------------------------------------------------- 旧的 collect 行为


def test_collect_takes_each_request_from_its_first_passing_round(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("b")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2) == 0

    assert [(row["id"], row["round"]) for row in read_rows(final / "results.jsonl")] == [("a", 1), ("b", 2)]
    assert read_rows(final / "requests.jsonl") == [row_of(r1, "a"), row_of(r2, "b")]
    assert (final / "wavs" / "a.wav").read_bytes() == b"r1:a"
    assert (final / "wavs" / "b.wav").read_bytes() == b"r2:b"
    assert (final / "codes" / "b.npy").read_bytes() == b"codes:r2:b"
    records = read_rows(final / "scores" / "badcase.jsonl")
    assert [rec["id"] for rec in records] == ["a", "b"]
    assert all(rec["excluded"] is False for rec in records)
    assert read_rows(final / "rejected.jsonl") == []
    assert (final / "collect_summary.json").is_file()


def summary_rounds(root: Path) -> tuple[Path, Path, Path]:
    """三轮：a 第 1 轮过；b 第 1 轮剔除（reverb），第 2 轮过；c 第 1 轮生成失败、第 2 轮有音频但没有语音、第 3 轮过；
    d 第 1 轮过；e 第 1 轮被教师拒绝。"""
    r1 = build_round(root, "r1", [
        Take("a", ability="voice_cloning", duration=2.0),
        Take("b", outcome="fail", ability="voice_cloning"),
        Take("c", outcome="gen_error", ability="voice_cloning"),
        Take("d", ability="multi_role", duration=4.0),
        Take("e", outcome="rejected", ability="multi_role"),
    ])
    r2 = build_round(root, "r2", [
        Take("b", ability="voice_cloning", duration=3.0),
        Take("c", outcome="no_speech", ability="voice_cloning"),
    ])
    r3 = build_round(root, "r3", [Take("c", ability="voice_cloning", duration=1.5)])
    return r1, r2, r3


def assert_close(actual, expected) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (actual, expected)
        for key in expected:
            assert_close(actual[key], expected[key])
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def test_collect_summary_counts_takes_passes_reasons_and_seconds_by_hand(tmp_path):
    r1, r2, r3 = summary_rounds(tmp_path)
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2, r3) == 0

    summary = json.loads((final / "collect_summary.json").read_text(encoding="utf-8"))
    # take：a=1, b=2, c=3, d=1, e=1，共 8。过检的 take：a、b、c、d 各一个，共 4。
    # mean_takes_per_accepted = 8 / 4 = 2.0（另一种读法 “入库那一轮的平均序号” = 7 / 4 = 1.75，这里能分开）。
    # 剔除原因按规则名计 take 数：reverb 是 1 个 take；c 的 no_speech 在 badcase 里是两条（reverb、noise），各 1 个 take。
    # 入库里没有时间戳（时间戳规则没跑）的：a、b、c、d 四条。
    assert_close(summary["total"], {
        "n_requests": 5, "n_accepted": 4, "n_rejected": 1, "n_pending": 0, "n_takes": 8,
        "mean_takes_per_accepted": 2.0, "pass_rate": 0.5, "first_take_pass_rate": 0.4,
        "exclusion_reasons": {
            "reverb": {"takes": 1, "rate": 0.125},
            "not_generated:error:server_or_unknown": {"takes": 1, "rate": 0.125},
            "incomplete:reverb:no speech frames (VAD)": {"takes": 1, "rate": 0.125},
            "incomplete:noise:no speech frames (VAD)": {"takes": 1, "rate": 0.125},
            "not_generated:error:rejected": {"takes": 1, "rate": 0.125},
        },
        "accepted_audio_seconds": 10.5,
        "n_accepted_no_timestamps": 4,
        "n_accepted_ability_unknown": 0,
    })
    assert set(summary["by_ability"]) == {"voice_cloning", "multi_role"}
    assert_close(summary["by_ability"]["voice_cloning"], {
        "n_requests": 3, "n_accepted": 3, "n_rejected": 0, "n_pending": 0, "n_takes": 6,
        "mean_takes_per_accepted": 2.0, "pass_rate": 0.5, "first_take_pass_rate": 1 / 3,
        "exclusion_reasons": {
            "reverb": {"takes": 1, "rate": 1 / 6},
            "not_generated:error:server_or_unknown": {"takes": 1, "rate": 1 / 6},
            "incomplete:reverb:no speech frames (VAD)": {"takes": 1, "rate": 1 / 6},
            "incomplete:noise:no speech frames (VAD)": {"takes": 1, "rate": 1 / 6},
        },
        "accepted_audio_seconds": 6.5,
        "n_accepted_no_timestamps": 3,
        "n_accepted_ability_unknown": 0,
    })
    assert_close(summary["by_ability"]["multi_role"], {
        "n_requests": 2, "n_accepted": 1, "n_rejected": 1, "n_pending": 0, "n_takes": 2,
        "mean_takes_per_accepted": 2.0, "pass_rate": 0.5, "first_take_pass_rate": 0.5,
        "exclusion_reasons": {"not_generated:error:rejected": {"takes": 1, "rate": 0.5}},
        "accepted_audio_seconds": 4.0,
        "n_accepted_no_timestamps": 1,
        "n_accepted_ability_unknown": 0,
    })


def test_collect_lists_never_accepted_requests_with_each_rounds_reasons(tmp_path):
    r1, r2, r3 = summary_rounds(tmp_path)
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2, r3) == 0

    assert read_rows(final / "rejected.jsonl") == [{
        "id": "e", "ability": "multi_role", "n_takes": 1, "teacher_rejected": True, "pending": False,
        "rounds": [{"round": 1, "status": "not_generated", "excluded": True,
                    "reasons": ["not_generated:error:rejected"]}],
    }]


def test_collect_marks_a_request_that_used_up_its_takes_as_not_teacher_rejected(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("f", outcome="gen_error")])
    r2 = build_round(tmp_path, "r2", [Take("f", outcome="incomplete")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2, extra=("--max-takes", "2", "--allow-incomplete")) == 0

    assert read_rows(final / "rejected.jsonl") == [{
        "id": "f", "ability": "voice_cloning", "n_takes": 2, "teacher_rejected": False, "pending": False,
        "rounds": [
            {"round": 1, "status": "not_generated", "excluded": True,
             "reasons": ["not_generated:error:server_or_unknown"]},
            {"round": 2, "status": "incomplete", "excluded": True,
             "reasons": [f"incomplete:transcript:{NO_ASR_ROW}"]},
        ],
    }]


def test_collect_refuses_before_writing_when_an_accepted_take_has_no_codes(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("nocodes-id")])
    (r1 / "codes" / "nocodes-id.npy").unlink()
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    assert "nocodes-id" in capsys.readouterr().err


def test_collect_refuses_an_accepted_take_whose_duration_is_unknown(tmp_path, capsys):
    # 生成端的 wav 头读不出来时 duration_s 为 null：入库音频的总时长算不对，不能放行
    r1 = build_round(tmp_path, "r1", [Take("null-duration-id")])
    rows = read_rows(r1 / "results.jsonl")
    rows[0]["duration_s"] = None
    _write_lines(r1 / "results.jsonl", rows)
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not final.exists()
    assert "null-duration-id" in capsys.readouterr().err


def test_collect_refuses_to_overwrite_a_non_empty_final_dir(tmp_path):
    # 重复运行的拒绝：已经收过的 FINAL 不动
    r1 = build_round(tmp_path, "r1", [Take("a")])
    final = tmp_path / "FINAL"
    final.mkdir()
    (final / "keep.txt").write_text("x", encoding="utf-8")

    assert run_collect(final, r1) != 0

    assert [p.name for p in final.iterdir()] == ["keep.txt"]


def test_collect_accepts_an_existing_empty_final_dir(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    final = tmp_path / "FINAL"
    final.mkdir()

    assert run_collect(final, r1) == 0

    assert (final / "wavs" / "a.wav").is_file()


def test_collect_self_check_reports_an_incomplete_final_dir(tmp_path, monkeypatch, capsys):
    import teacher.rounds as rounds_module

    monkeypatch.setattr(rounds_module, "_link_or_copy", lambda src, dst: None)  # 模拟音频没写进去
    r1 = build_round(tmp_path, "r1", [Take("selfcheck-id")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0

    assert not (final / "collect_summary.json").exists()
    assert "selfcheck-id" in capsys.readouterr().err


def test_collect_copies_with_mtime_when_hard_links_fail(tmp_path, monkeypatch):
    r1 = build_round(tmp_path, "r1", [Take("a")])

    def no_links(src, dst):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", no_links)
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    for rel in ("wavs/a.wav", "codes/a.npy"):
        src, dst = r1 / rel, final / rel
        assert dst.read_bytes() == src.read_bytes()
        assert dst.stat().st_mtime_ns == src.stat().st_mtime_ns  # badcase 的输入指纹记了 mtime

    from d3eval.badcase.cli import main as badcase_main

    assert badcase_main([str(final), "--relabel-only"]) == 0  # 拷贝的 FINAL 也要被 badcase 自己的检查认可


def test_collect_hard_links_audio_and_codes_when_the_volume_allows(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    assert os.path.samefile(r1 / "wavs" / "a.wav", final / "wavs" / "a.wav")
    assert os.path.samefile(r1 / "codes" / "a.npy", final / "codes" / "a.npy")


def test_collect_refuses_acoustic_off_records_unless_allowed(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a")], acoustic="off")
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0
    assert not final.exists()

    assert run_collect(final, r1, extra=("--allow-no-acoustic",)) == 0


def test_collect_refuses_speaker_off_records_unless_allowed(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a")], speaker="off")
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) != 0
    assert not final.exists()

    assert run_collect(final, r1, extra=("--allow-no-speaker",)) == 0


def set_identity(rd: Path, identity) -> None:
    run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    run["backend_identity"] = identity
    (rd / "run.json").write_text(json.dumps(run), encoding="utf-8")


def identity_of(revision: str) -> dict:
    return {"checkpoint": "/ckpt/int4", "checkpoint_revision": revision, "fish_speech_commit": "f00d"}


def test_collect_refuses_rounds_made_from_different_checkpoint_revisions_and_names_the_rounds(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("a", outcome="fail")])
    r3 = build_round(tmp_path, "r3", [Take("a")])
    set_identity(r1, identity_of("rev-one"))
    set_identity(r2, identity_of("rev-two"))
    set_identity(r3, identity_of("rev-one"))
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2, r3) != 0

    err = capsys.readouterr().err
    assert "第 1、3 轮是 rev-one" in err and "第 2 轮是 rev-two" in err
    assert not final.exists()


def test_collect_carries_the_identity_of_the_first_round_that_records_a_revision(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])  # round one predates the identity
    r2 = build_round(tmp_path, "r2", [Take("b")])
    set_identity(r2, identity_of("rev-one"))
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2) == 0

    run = json.loads((final / "run.json").read_text(encoding="utf-8"))
    assert run["backend_identity"] == identity_of("rev-one")
    assert run["backend"] == "teacher"  # the rest of round one's run.json is kept


def test_rounds_with_a_null_or_empty_identity_do_not_conflict_with_the_one_revision(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("b", outcome="fail")])
    r3 = build_round(tmp_path, "r3", [Take("b")])
    set_identity(r1, None)
    set_identity(r2, {})  # what the eval runner writes where it had no identity
    set_identity(r3, identity_of("rev-one"))
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2, r3) == 0

    assert json.loads((final / "run.json").read_text(encoding="utf-8"))["backend_identity"] == identity_of("rev-one")


def test_a_collect_of_rounds_that_record_no_revision_leaves_round_ones_run_json_as_it_is(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a")])
    final = tmp_path / "FINAL"

    assert run_collect(final, r1) == 0

    assert json.loads((final / "run.json").read_text(encoding="utf-8")) == json.loads((r1 / "run.json").read_text(encoding="utf-8"))


def test_collect_takes_run_json_from_round_one(tmp_path):
    r1 = build_round(tmp_path, "r1", [Take("a", outcome="fail")])
    r2 = build_round(tmp_path, "r2", [Take("a")])
    run2 = json.loads((r2 / "run.json").read_text(encoding="utf-8"))
    (r2 / "run.json").write_text(json.dumps({**run2, "model_tag": "other"}), encoding="utf-8")
    final = tmp_path / "FINAL"

    assert run_collect(final, r1, r2) == 0

    assert json.loads((final / "run.json").read_text(encoding="utf-8")) == json.loads(
        (r1 / "run.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 对 badcase 源码的钉子


def test_digest_matches_the_badcase_cli():
    # rounds 的 cer_sha1 算法要和 badcase 的一致，否则每条记录都会被当作过期
    from d3eval.badcase.cli import _digest as badcase_digest

    row = {"id": "a", "hyp_text": "中文 text", "timestamps": [[0, 100]], "input": {"wav": {"size": 3}}}
    assert _digest(row) == badcase_digest(row)


def test_analyzer_version_is_the_badcase_one():
    # 分数定义变了 badcase 会加版本号；rounds 照抄的这个数要跟着改，否则旧记录会被当作现在的
    core = (REPO / "eval" / "d3eval" / "badcase" / "core.py").read_text(encoding="utf-8")
    assert f"ANALYZER_VERSION = {ANALYZER_VERSION}  #" in core


def test_next_refuses_a_record_scored_under_an_older_analyzer(tmp_path, capsys):
    r1 = build_round(tmp_path, "r1", [Take("a"), Take("old-id", outcome="fail")])
    edit_row(r1 / "scores" / "badcase.jsonl", "old-id", lambda rec: rec.update(analyzer=ANALYZER_VERSION - 1))
    out = tmp_path / "NEXT.jsonl"

    assert run_next(out, r1) != 0

    assert not out.exists()
    err = capsys.readouterr().err
    assert "old-id" in err and "analyzer 版本变了" in err


def test_badcase_relabel_only_accepts_the_final_dir_the_real_cli_way(tmp_path):
    # badcase 自己的 --relabel-only 比对 FINAL 里现在的 wav、cer 行和分数的指纹，对不上就整批拒绝（退出码 2）：
    # 这是 badcase 那边的检查，不是 rounds 的复述
    from d3eval.badcase.cli import main as badcase_main

    r1 = build_round(tmp_path, "r1", [Take("a"), Take("b", timestamps=True)])
    final = tmp_path / "FINAL"
    assert run_collect(final, r1) == 0

    assert badcase_main([str(final), "--relabel-only"]) == 0


def test_reason_strings_are_still_the_ones_the_badcase_writes():
    # rounds 按这些字符串分类；badcase 改了写法，这里先红，免得分类悄悄失效
    badcase = REPO / "eval" / "d3eval" / "badcase"
    core = (badcase / "core.py").read_text(encoding="utf-8")
    transcript = (badcase / "transcript.py").read_text(encoding="utf-8")
    cli = (badcase / "cli.py").read_text(encoding="utf-8")
    assert f'NO_SPEECH = "{NO_SPEECH}"' in core
    assert NO_ASR_ROW in transcript
    assert DETECTOR_UNAVAILABLE in core and DETECTOR_ERROR in core
    assert f'return "{NO_RESULT}"' in cli


def test_speaker_reason_strings_are_still_the_ones_the_speaker_code_writes():
    # rounds 的说话人分类按这些片段匹配；说话人代码改了写法，这里先红
    eval_dir = REPO / "eval" / "d3eval"
    text = "".join((eval_dir / p).read_text(encoding="utf-8") for p in (
        "speaker/analysis.py", "speaker/drift.py", "speaker/segments.py", "badcase/core.py",
    ))
    for fragment in (
        "model unavailable: ", "detector error: ", "reference is missing or unreadable: ", "reference has no samples",
        "reference for speaker ", "reference without a speaker tag: cannot tell which role it belongs to",
        "two references carry the speaker tag ", "no reference for speaker ",
        "no request text and references for the speaker check", "target text has no parsable speaker structure",
        "text before the first speaker tag", "has no speakable characters", "not found in the ASR text",
        "alignment too poor in segment", "is not matched on both sides",
        "of speech in total (< 1 s), cannot attribute", "unreadable audio: ", "no timestamps",
    ):
        assert fragment in text, fragment


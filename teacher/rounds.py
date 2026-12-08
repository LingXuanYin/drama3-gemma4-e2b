"""训练数据按轮生成：挑出要重生成的（next），汇总入库（collect）。

一轮是一个运行目录（格式见 eval/d3eval/runfiles.py 的文件头）。每轮的 scores/cer.jsonl 由 cer 打分写，
scores/badcase.jsonl 由 badcase 命令写。

定义：
- take：一个请求在一轮里的一次生成。一个 id 的 take 数 = 它出现在 requests.jsonl 里的轮数（生成失败、被拒的也算）。
  轮次顺序里，第 1 轮是全集；后面每一轮的 id 都得是第 1 轮的 id。
- 过检：badcase 记录 status 为 analyzed、excluded 为假。有标签却没剔除的直接拒绝。
- 剔除：excluded 为真。音频内容的不合格（比如没有语音帧）算剔除，照常重生成。
- QC 缺口：badcase 的输入没做成（检测器不可用或出错、没有 ASR 行、结果行缺了等）。这不是音频的问题，不能当成坏样本：
  拒绝，并说先重跑哪一步；--allow-incomplete 放行时才按剔除处理。_classify_incomplete 逐个列了原因。
- 重试集 _retry_ids(轮, max_takes)：最后一轮里剔除、不是教师拒绝、take 数没到上限的 id。第 k+1 轮的 id 必须正好是
  前 k 轮算出的重试集（用同一个 --max-takes；上限比生成时低，多出来的 id 会在这里报出来）。
- 过期的记录：badcase 记录的输入指纹（wav 的大小和 mtime、finish_reason、cer 行的 sha1）或分数版本（analyzer），
  和这一轮现在的文件对不上，拒绝（分数是旧 wav 或旧定义算的）。

next：只看最后一轮的重试集，按请求行原样写进 NEXT.jsonl（整文件原子替换，允许空文件）。
collect：每个 id 取第一个过检的轮，入库。入库行是那一轮 results.jsonl 的行，加 round（从 1 起）。
  run.json 是第 1 轮的，backend_identity 换成第一个记了 checkpoint_revision 的那一轮的；各轮记的 checkpoint_revision
  不一样的拒绝（不写任何输出）。
  还在重试集里的（没过检、没被拒、没到上限）拒绝；--allow-pending 放行，它们写进 rejected.jsonl 并标 pending。
  FINAL 的 scores/cer.jsonl 是每个入库 id 在入库那一轮的 cer 行：在 FINAL 上重跑 badcase 得到同样的记录。
  统计（collect_summary.json，按 meta.ability 分组，另有 total）：
  - n_requests = n_accepted + n_rejected + n_pending。
  - n_takes：全部 take 数（含没入库的请求上花掉的）。
  - pass_rate：过检的 take 数 / n_takes。
  - mean_takes_per_accepted：n_takes / n_accepted。每个入库样本花掉的 take 数，等于 1 / pass_rate（每个入库 id 恰好一个过检的 take 时）。
  - first_take_pass_rate：第 1 轮过检的请求数 / n_requests。
  - exclusion_reasons：每个剔除原因出现在几个 take 里，除以 n_takes。原因按规则名计：reverb:soft 记作 reverb，
    incomplete:检查:原因、not_generated:原因 原样记。同一个 take 里重复出现只计一次。
  - accepted_audio_seconds：入库行的 duration_s 之和（不打开 wav）。
  - n_accepted_no_timestamps：入库里 cer 行没有时间戳、时间戳类规则也没跑的条数。
  - n_accepted_ability_unknown：入库里 meta.ability 缺失（记作 unknown）的条数。

任何拿不准的情况都非零退出、什么都不写（fail closed）。收尾自查没过的，FINAL 已经写出，报错提示不要用它。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"  # d3eval 在这里；append，不让 eval/ 下的 tests、tools 抢顶层名字
if str(_EVAL_DIR) not in sys.path:
    sys.path.append(str(_EVAL_DIR))

from d3eval.runfiles import read_jsonl, write_json_atomic  # noqa: E402

BADCASE_JSONL = "scores/badcase.jsonl"  # 与 d3eval.badcase.cli.BADCASE_JSONL 相同；不 import 它（会拉 numpy）
CER_JSONL = "scores/cer.jsonl"
SHOW_IDS = 50  # 报错时最多列出的 id 数

# badcase 记录里的原因字符串，照 eval/d3eval/badcase 里写的原样（test_rounds 核对它们还在源码里）
NO_SPEECH = "no speech frames (VAD)"  # core.py：音频里没有语音帧。音频内容的失败，不是缺口
NO_ASR_ROW = "no ASR row (scores/cer.jsonl)"  # transcript.py：没有（或指纹对不上）这条的 cer 行
DETECTOR_UNAVAILABLE = "detector unavailable: "  # core.py：声学检测器不可用
DETECTOR_ERROR = "detector error: "  # core.py：声学检测器对这条出错
NO_RESULT = "no_result"  # cli.py：results.jsonl 里没有这个 id 的行
SPEAKER_CHECKS = frozenset({"speaker", "speaker_attribution", "drift", "voice"})  # badcase 的 SPEAKER_CHECKS：这些检查的原因归说话人一类
ANALYZER_VERSION = 9  # 与 d3eval.badcase.core.ANALYZER_VERSION 相同（不 import：会拉 numpy）；分数定义变了就要跟着改，test_rounds 核对

# QC 缺口的类别：先后就是报错时的顺序（先重跑生成，再 cer 打分，再声学检测，最后说话人检测）
_GEN, _CER, _ACOUSTIC, _SPEAKER = 0, 1, 2, 3
_UNKNOWN_ORDER = 4
_STEP_TEXT = {
    _GEN: "重跑生成（results.jsonl 里没有这些 id 的结果行）",
    _CER: "重跑 cer 打分（scores/cer.jsonl 缺这些 id 的行、行坏了，或者和 wav 对不上）",
    _ACOUSTIC: "重跑声学检测（修好检测器后，对这一轮用 --acoustic --speaker 重跑 badcase；两个开关都要开）",
    _SPEAKER: "重跑说话人检测（修好说话人模型，或补齐参考的音色和 <|speaker:N|> 标签后，"
              "对这一轮用 --acoustic --speaker 重跑 badcase；两个开关都要开）",
}
# 不是缺口的不完整：算剔除、照常重生成（音频内容的，或者重跑 cer、声学检测也变不了的）
_FAILING = "failing"
_UNKNOWN = "unknown"  # 认不出来：拒绝，并且说认不出来
_CER_REASONS = frozenset({
    NO_ASR_ROW,
    "no hyp_text in the ASR row",
    "malformed hyp_text: not a string",
    "malformed ASR row: hyp_norm must be a string",
    "no hyp_text to count the timestamps against",
    "malformed timestamps",
})
_FAILING_REASONS = frozenset({
    NO_SPEECH,
    "empty target text",  # 请求本身的目标文字是空的：重跑 cer 也一样
    # cer 没给时间戳：空音频，或后端不给这个可选能力；重跑 cer 出的还是没有（cer 来源那边是未评，到不了这里）
    "no timestamps",
    "missing finish_reason from a backend that reports it",
    "missing_wav",
    "unreadable_wav",
})
_TIMESTAMP_COUNT = re.compile(r"\d+ timestamps for \d+ words in hyp_text")  # 输出自己前后对不上：同一段 wav 同一个 ASR，重跑也一样
# 说话人检查（SPEAKER_CHECKS）的原因，照 eval 里写的原样匹配（test_rounds 核对它们还在源码里）
# 尾巴（异常的文字）可以是空的、可以跨行：用 .* 和 DOTALL，否则一条带换行或空尾巴的原因会认不出来、整批拒收
_SPEAKER_GAP_RE = re.compile(  # 缺口：修好模型，或补齐参考的音色和标签之后重跑说话人检测
    r"model unavailable: .*|detector error: .*"
    r"|reference is missing or unreadable: .*|reference has no samples"
    r"|reference for speaker \d+ is missing or unreadable: .*|reference for speaker \d+ has no samples"
    r"|reference without a speaker tag: cannot tell which role it belongs to|two references carry the speaker tag \d+"
    r"|no reference for speaker \[[\d, ]*\]|no request text and references for the speaker check",
    re.DOTALL,
)
_SPEAKER_FAILING_RE = re.compile(  # 失败：音频或目标文字本身不行，重生成
    r"unreadable audio: .*|target text has no parsable speaker structure|text before the first speaker tag"
    r"|speaker \d+ has no speakable characters|segment \d+ \(speaker \d+\) not found in the ASR text"
    r"|alignment too poor in segment \d+ \(speaker \d+\): .*"
    r"|boundary between segments \d+ and \d+ is not matched on both sides"
    r"|speaker \d+: [\d.]+ s of speech in total \(< 1 s\), cannot attribute",
    re.DOTALL,
)
_TRANSCRIPT_PREFIX = "transcript incomplete: "  # ref_leak 的原因 = transcript 的原因加这个前缀


class RoundsError(Exception):
    """fail closed：不写任何输出（collect 的 FINAL 自查除外，见 _self_check），main() 打印后返回 1。"""


@dataclass
class Round:
    number: int  # 从 1 起，按 --rounds 的顺序
    path: Path
    requests: dict[str, dict]  # id -> 请求行，文件顺序
    results: dict[str, dict]  # id -> results.jsonl 的最后一行
    records: dict[str, dict]  # id -> badcase 的最后一行；没有 boolean excluded 的行当作没有记录
    cers: dict[str, dict]  # id -> scores/cer.jsonl 的最后一行


@dataclass
class _Request:
    rid: str
    ability: str  # 缺失记作 unknown
    ability_missing: bool
    takes: list[tuple[Round, dict]]  # (轮, badcase 记录)，按轮次顺序
    accepted: Round | None  # 第一个过检的轮；没有就是 None
    accepted_rec: dict | None  # 入库那一轮的 badcase 记录
    pending: bool  # 没过检、没被拒、take 数没到上限：还会被 next 重生成


def _latest_by_id(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["id"]] = row
    return latest


def _ids_text(ids: list[str]) -> str:
    shown = ", ".join(ids[:SHOW_IDS])
    return f"{shown} …（共 {len(ids)} 个）" if len(ids) > SHOW_IDS else shown


def _read_rows(path: Path) -> list[dict]:
    try:
        return read_jsonl(path)
    except ValueError as exc:  # read_jsonl 只容忍最后一行的残行；中间的坏行在这里拒绝，不跳过
        raise RoundsError(str(exc)) from None


def _load_round(number: int, raw: str) -> Round:
    path = Path(raw)
    if not path.is_dir():
        raise RoundsError(f"第 {number} 轮不是目录：{raw}")
    if not (path / "requests.jsonl").is_file():
        raise RoundsError(f"第 {number} 轮没有 requests.jsonl：{raw}")
    requests: dict[str, dict] = {}
    for row in _read_rows(path / "requests.jsonl"):
        if row["id"] in requests:
            raise RoundsError(f"第 {number} 轮（{raw}）的 requests.jsonl 里 id 重复：{row['id']}")
        requests[row["id"]] = row
    last = _latest_by_id(_read_rows(path / BADCASE_JSONL))
    records = {rid: row for rid, row in last.items() if isinstance(row.get("excluded"), bool)}
    return Round(
        number=number,
        path=path,
        requests=requests,
        results=_latest_by_id(_read_rows(path / "results.jsonl")),
        records=records,
        cers=_latest_by_id(_read_rows(path / CER_JSONL)),
    )


def _acoustic_off(rec: dict) -> bool:
    """有 input 的记录里，声学检测是 off（没开 --acoustic）。没有 acoustic 这个键的也算 off：那就是没跑声学检测。"""
    inp = rec.get("input")
    return isinstance(inp, dict) and inp.get("acoustic") in (None, "off")


def _speaker_off(rec: dict) -> bool:
    """有 input 的记录里，说话人检测是 off（没开 --speaker）。没有 speaker 这个键的也算 off。"""
    inp = rec.get("input")
    return isinstance(inp, dict) and inp.get("speaker") in (None, "off")


def _qc_problem(rec: dict) -> str | None:
    """记录的状态和剔除判定对不上（或根本没有 QC 结果）时返回原因；对得上返回 None。"""
    status, excluded = rec.get("status"), rec["excluded"]
    if status not in ("analyzed", "incomplete", "not_generated"):
        return f"没有 QC 结果（status={status}）"
    if status in ("incomplete", "not_generated") and excluded is not True:
        return f"status={status} 却没有剔除"
    if excluded is False and rec.get("labels"):
        return "有标签却没有剔除（--exclude-tier hard？训练集里不允许有任何被标记的样本）"
    return None


def _classify_incomplete(item: dict) -> int | str:
    """一条不完整（{check, reason}）归哪一类：_GEN/_CER/_ACOUSTIC/_SPEAKER 是 QC 缺口（先重跑那一步），
    _FAILING 是失败（照常重生成），_UNKNOWN 是认不出来的（拒绝）。说话人检查的原因按 check 名归：
    说话人检测器的 detector error 不能按前缀归到声学去。"""
    reason = str(item.get("reason", ""))
    if item.get("check") in SPEAKER_CHECKS:
        return _classify_speaker(reason)
    if reason.startswith((DETECTOR_UNAVAILABLE, DETECTOR_ERROR)):
        return _ACOUSTIC
    if reason.startswith(_TRANSCRIPT_PREFIX):
        return _classify_incomplete({"reason": reason[len(_TRANSCRIPT_PREFIX):]})
    if reason in _CER_REASONS:
        return _CER
    if reason in _FAILING_REASONS or _TIMESTAMP_COUNT.fullmatch(reason):
        return _FAILING
    return _UNKNOWN


def _classify_speaker(reason: str) -> int | str:
    if reason in _CER_REASONS:  # 说话人也从 cer 行取时间戳和文字：同一类缺口
        return _CER
    if reason in _FAILING_REASONS or _TIMESTAMP_COUNT.fullmatch(reason) or _SPEAKER_FAILING_RE.fullmatch(reason):
        return _FAILING
    if _SPEAKER_GAP_RE.fullmatch(reason):
        return _SPEAKER
    return _UNKNOWN


def _gap_notes(rec: dict) -> list[tuple[int, str]]:
    """记录里的 QC 缺口：[(步骤顺序, 说明)]。没有缺口返回空列表：过检、音频内容的失败、生成失败都不算缺口。"""
    if rec.get("status") == "not_generated":
        return [(_GEN, _STEP_TEXT[_GEN])] if rec.get("reason") == NO_RESULT else []
    notes: list[tuple[int, str]] = []
    for item in rec.get("incomplete") or []:
        kind = _classify_incomplete(item)
        if kind == _FAILING:
            continue
        if kind == _UNKNOWN:
            notes.append((_UNKNOWN_ORDER, f"没认出来的 QC 不完整原因（{item.get('check')}：{item.get('reason')}），"
                                          "查清它是什么，再重跑 badcase"))
        else:
            notes.append((kind, _STEP_TEXT[kind]))
    return notes


def _not_generated_now(result: dict | None) -> str | None:
    """现在的结果行会给的 not_generated 原因（和 badcase 的 _not_generated_reason 一样；None 表示现在是 ok）。"""
    if result is None:
        return NO_RESULT
    status = result.get("status")
    if status == "ok":
        return None
    if status == "error":
        return f"error:{result.get('error_kind') or 'unknown'}"
    return f"unknown_status:{status}"


def _stale_reasons(rnd: Round, rid: str, rec: dict) -> list[str]:
    """badcase 记录的输入指纹和这一轮现在的文件对不上的地方（空列表：对得上）。
    记录是按当时的 wav、结果行、cer 行算的，它们之中任何一样变了，这条记录就不是现在这段音频的分数。"""
    if rec.get("analyzer") != ANALYZER_VERSION:
        return [f"analyzer 版本变了（记录是 v{rec.get('analyzer')} 算的，现在是 v{ANALYZER_VERSION}）"]
    result = rnd.results.get(rid)
    wav = rnd.path / "wavs" / f"{rid}.wav"
    if rec.get("status") == "not_generated":
        reasons = []
        if _not_generated_now(result) != rec.get("reason"):
            reasons.append("生成结果变了（results.jsonl 的行和记录的 not_generated 原因对不上）")
        return reasons  # 不看 wav：badcase 对 not_generated 不读音频，有没有 wav 都还是这条记录
    inp = rec.get("input")
    if not isinstance(inp, dict):
        # 分析时没有 wav（missing_wav，input 为 None）。现在有了，记录就是旧的；重跑 badcase 会把它算出来
        return ["现在有 wav，记录里却没有音频"] if wav.is_file() else []
    reasons = []
    if not wav.is_file():
        reasons.append("wav 没有了")
    else:
        st = wav.stat()
        if inp.get("wav_bytes") != st.st_size:
            reasons.append("wav 大小变了")
        if inp.get("wav_mtime_ns") != st.st_mtime_ns:
            reasons.append("wav 修改时间变了")
    if inp.get("finish_reason") != (result or {}).get("finish_reason"):
        reasons.append("finish_reason 变了")
    cer = rnd.cers.get(rid)
    if inp.get("cer_sha1") != (_digest(cer) if cer is not None else None):
        reasons.append("cer 行变了")
    return reasons


def _digest(row: dict) -> str:
    """badcase 输入指纹里 cer_sha1 的算法（eval/d3eval/badcase/cli.py 的 _digest，逐字相同）。"""
    return hashlib.sha1(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _duplicate_problems(raw_rounds: list[str]) -> list[str]:
    problems = []
    for j, later in enumerate(raw_rounds):
        for i in range(j):
            a, b = Path(raw_rounds[i]), Path(later)
            if a.is_dir() and b.is_dir() and os.path.samefile(a, b):
                problems.append(f"第 {j + 1} 轮（{later}）和第 {i + 1} 轮是同一个目录：每一轮只能给一次")
    return problems


def _takes(rounds: list[Round]) -> Counter:
    counts: Counter = Counter()
    for rnd in rounds:
        counts.update(rnd.requests.keys())
    return counts


def _teacher_rejected(rnd: Round, rid: str) -> bool:
    return (rnd.results.get(rid, {}).get("error_kind") == "rejected"
            or rnd.records.get(rid, {}).get("reason") == "error:rejected")


def _retry_ids(rounds: list[Round], max_takes: int) -> list[str]:
    """最后一轮的重试集（按请求行的顺序）：剔除、不是教师拒绝、take 数没到上限。"""
    last = rounds[-1]
    takes = _takes(rounds)
    return [
        rid for rid in last.requests
        if rid in last.records and last.records[rid]["excluded"] is True
        and not _teacher_rejected(last, rid) and takes[rid] < max_takes
    ]


def _chain_problems(rounds: list[Round], max_takes: int) -> list[str]:
    problems = []
    for i in range(1, len(rounds)):
        prev, cur = rounds[i - 1], rounds[i]
        if any(rid not in prev.records for rid in prev.requests):
            continue  # 前一轮缺记录，上面已经报过了；重试集算不准，这里不再报
        expected = set(_retry_ids(rounds[:i], max_takes))
        actual = set(cur.requests)
        if expected == actual:
            continue
        missing = [rid for rid in prev.requests if rid in expected and rid not in actual]
        extra = [rid for rid in cur.requests if rid not in expected]
        lines = [f"第 {cur.number} 轮（{cur.path}）的 id 和第 {prev.number} 轮的重试集对不上"
                 f"（重试集 = 第 {prev.number} 轮里剔除、不是教师拒绝、take 数没到 {max_takes} 的 id）："]
        if missing:
            lines.append(f"  缺 {len(missing)} 个：{_ids_text(missing)}")
        if extra:
            lines.append(f"  多出 {len(extra)} 个：{_ids_text(extra)}")
        lines.append("  两边的 --max-takes 是同一个吗？上限比生成那一轮时低，就会在这里多出 id")
        problems.append("\n".join(lines))
    return problems


def _load_checked_rounds(raw_rounds: list[str], *, max_takes: int, allow_no_acoustic: bool, allow_no_speaker: bool,
                         allow_incomplete: bool) -> list[Round]:
    dups = _duplicate_problems(raw_rounds)
    if dups:
        raise RoundsError("\n".join(dups))
    rounds = [_load_round(number, raw) for number, raw in enumerate(raw_rounds, start=1)]
    problems: list[str] = []
    for rnd in rounds:
        where = f"第 {rnd.number} 轮（{rnd.path}）"
        missing = [rid for rid in rnd.requests if rid not in rnd.records]
        if missing:
            problems.append(f"{where}没有完成的 badcase 记录（{len(missing)} 个）：{_ids_text(missing)}")
        by_problem: dict[str, list[str]] = {}
        gaps: dict[tuple[int, str], list[str]] = {}
        stale: dict[str, list[str]] = {}
        off: list[str] = []
        speaker_off: list[str] = []
        for rid in rnd.requests:
            rec = rnd.records.get(rid)
            if rec is None:
                continue
            if (reason := _qc_problem(rec)) is not None:
                by_problem.setdefault(reason, []).append(rid)
            for note in sorted(set(_gap_notes(rec))):
                gaps.setdefault(note, []).append(rid)
            for reason in _stale_reasons(rnd, rid, rec):
                stale.setdefault(reason, []).append(rid)
            if _acoustic_off(rec):
                off.append(rid)
            if _speaker_off(rec):
                speaker_off.append(rid)
        for reason, ids in by_problem.items():
            problems.append(f"{where}{reason}（{len(ids)} 个）：{_ids_text(ids)}")
        if gaps and not allow_incomplete:
            lines = [f"{where}有 QC 没做完的 id。先重跑下面的步骤，再重跑 badcase（确认是误判才加 --allow-incomplete）："]
            for (_, text), ids in sorted(gaps.items()):
                lines.append(f"  {text}：{len(ids)} 个：{_ids_text(ids)}")
            problems.append("\n".join(lines))
        for reason, ids in stale.items():
            problems.append(f"{where}的 badcase 记录和现在的文件对不上（{reason}，{len(ids)} 个）：{_ids_text(ids)}；"
                            "重跑这一轮的 badcase（wav、结果行或 cer 行变过的话，先重跑生成或 cer 打分）")
        if off and not allow_no_acoustic:
            problems.append(
                f"{where}声学检测是 off 的 id（{len(off)} 个）：{_ids_text(off)}；"
                "没开 --acoustic 的 badcase 不能进训练数据，确需放行加 --allow-no-acoustic"
            )
        if speaker_off and not allow_no_speaker:
            problems.append(
                f"{where}说话人检测是 off 的 id（{len(speaker_off)} 个）：{_ids_text(speaker_off)}；"
                "没开 --speaker 的 badcase 不能进训练数据，确需放行加 --allow-no-speaker"
            )
    problems.extend(_chain_problems(rounds, max_takes))
    if problems:
        raise RoundsError("\n".join(problems))
    return rounds


def _plan_next(rounds: list[Round], max_takes: int) -> tuple[list[dict], dict]:
    """最后一轮的重试集，按请求行原样给出；stats 是按最后一轮各种情况的计数（打印用）。"""
    last = rounds[-1]
    takes = _takes(rounds)
    picked = set(_retry_ids(rounds, max_takes))
    rows = [row for rid, row in last.requests.items() if rid in picked]
    stats: dict = {"requests": len(last.requests), "passed": 0, "rejected": 0, "capped": 0, "gap": 0,
                   "by_status": Counter()}
    for rid in last.requests:
        rec = last.records[rid]
        if rec["excluded"] is False:
            stats["passed"] += 1
        elif _teacher_rejected(last, rid):
            stats["rejected"] += 1
        elif takes[rid] >= max_takes:
            stats["capped"] += 1
        else:
            stats["by_status"][rec["status"]] += 1
            if _gap_notes(rec):
                stats["gap"] += 1
    return rows, stats


def _cause(reason: str) -> str:
    """剔除原因按规则名计：'reverb:soft' 去掉档位；incomplete:… 和 not_generated:… 原样保留。"""
    head, sep, tier = reason.rpartition(":")
    if sep and tier in ("soft", "hard") and not reason.startswith(("incomplete:", "not_generated:")):
        return head
    return reason


def _passes(rec: dict) -> bool:
    return rec["status"] == "analyzed" and rec["excluded"] is False


def _gather(rounds: list[Round], max_takes: int) -> list[_Request]:
    retry = set(_retry_ids(rounds, max_takes))
    reqs = []
    for rid in rounds[0].requests:
        takes = [(rnd, rnd.records[rid]) for rnd in rounds if rid in rnd.requests]
        accepted = next((rnd for rnd, rec in takes if _passes(rec)), None)
        accepted_rec = next((rec for rnd, rec in takes if rnd is accepted), None)
        final_round = accepted or takes[-1][0]
        ability = (final_round.requests[rid].get("meta") or {}).get("ability")
        reqs.append(_Request(
            rid=rid,
            ability=ability or "unknown",
            ability_missing=not ability,
            takes=takes,
            accepted=accepted,
            accepted_rec=accepted_rec,
            pending=accepted is None and rid in retry,
        ))
    return reqs


def _is_seconds(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cer_matches_wav(row: dict, path: Path) -> bool:
    """cer 行的 input.wav（大小和 sha256，score.py 的写法）和这个 wav 对得上。没有这个指纹就算对不上。"""
    inputs = row.get("input")
    fp = inputs.get("wav") if isinstance(inputs, dict) else None
    if not isinstance(fp, dict):
        return False
    return fp.get("size") == path.stat().st_size and fp.get("sha256") == _sha256(path)


def _check_accepted(reqs: list[_Request]) -> None:
    """入库之前先把每个入库 id 的源文件、结果行、cer 行查全：缺了或对不上，就什么都不写。"""
    found: dict[tuple[str, int], list[str]] = {}
    for r in reqs:
        acc = r.accepted
        if acc is None:
            continue
        res = acc.results.get(r.rid, {})
        wav = acc.path / "wavs" / f"{r.rid}.wav"
        if res.get("status") != "ok" or not _is_seconds(res.get("duration_s")) or res.get("wav") != f"wavs/{r.rid}.wav":
            found.setdefault(("结果行不是 ok、缺 duration_s、或 wav 字段不是 wavs/<id>.wav", acc.number), []).append(r.rid)
        if not wav.is_file():
            found.setdefault(("缺 wav 文件", acc.number), []).append(r.rid)
        if not (acc.path / "codes" / f"{r.rid}.npy").is_file():
            found.setdefault(("缺 codes 文件", acc.number), []).append(r.rid)
        row = acc.cers.get(r.rid)
        if row is None:
            found.setdefault(("scores/cer.jsonl 里没有这个 id 的行", acc.number), []).append(r.rid)
        elif wav.is_file() and not _cer_matches_wav(row, wav):
            found.setdefault(("cer 行的 wav 指纹（大小、sha256）和音频对不上，或者没有指纹", acc.number), []).append(r.rid)
    if found:
        raise RoundsError("\n".join(
            f"第 {number} 轮里入库的 id 有问题：{what}（{len(ids)} 个）：{_ids_text(ids)}"
            for (what, number), ids in found.items()
        ))


def _accepted_without_timestamps(r: _Request) -> bool:
    """入库的 id：cer 行没有时间戳，并且时间戳类规则没跑（badcase 记录的 not_evaluated 里有 timestamps 这一项）。"""
    if r.accepted is None:
        return False
    row = r.accepted.cers.get(r.rid, {})
    rules_skipped = any(item.get("check") == "timestamps" for item in (r.accepted_rec or {}).get("not_evaluated", []))
    return not row.get("timestamps") and rules_skipped


def _group_stats(reqs: list[_Request]) -> dict:
    accepted = [r for r in reqs if r.accepted is not None]
    pending = [r for r in reqs if r.pending]
    n_takes = sum(len(r.takes) for r in reqs)
    passed = sum(_passes(rec) for r in reqs for _, rec in r.takes)
    reasons: Counter = Counter()
    for r in reqs:
        for _, rec in r.takes:
            reasons.update({_cause(reason) for reason in rec.get("reasons", [])})
    return {
        "n_requests": len(reqs),
        "n_accepted": len(accepted),
        "n_rejected": len(reqs) - len(accepted) - len(pending),
        "n_pending": len(pending),
        "n_takes": n_takes,
        "mean_takes_per_accepted": n_takes / len(accepted) if accepted else None,
        "pass_rate": passed / n_takes if n_takes else None,
        "first_take_pass_rate": sum(_passes(r.takes[0][1]) for r in reqs) / len(reqs) if reqs else None,
        "exclusion_reasons": {key: {"takes": n, "rate": n / n_takes} for key, n in sorted(reasons.items())},
        "accepted_audio_seconds": sum(r.accepted.results[r.rid]["duration_s"] for r in accepted),
        "n_accepted_no_timestamps": sum(_accepted_without_timestamps(r) for r in accepted),
        "n_accepted_ability_unknown": sum(r.ability_missing for r in accepted),
    }


def _summary(raw_rounds: list[str], reqs: list[_Request], *, max_takes: int, allow_no_acoustic: bool,
             allow_no_speaker: bool, allow_incomplete: bool, allow_pending: bool) -> dict:
    abilities = sorted({r.ability for r in reqs})
    return {
        "rounds": list(raw_rounds),
        "max_takes": max_takes,
        "allow_no_acoustic": allow_no_acoustic,
        "allow_no_speaker": allow_no_speaker,
        "allow_incomplete": allow_incomplete,
        "allow_pending": allow_pending,
        "total": _group_stats(reqs),
        "by_ability": {a: _group_stats([r for r in reqs if r.ability == a]) for a in abilities},
    }


def _rejected_rows(reqs: list[_Request]) -> list[dict]:
    return [
        {
            "id": r.rid,
            "ability": r.ability,
            "n_takes": len(r.takes),
            "teacher_rejected": any(_teacher_rejected(rnd, r.rid) for rnd, _ in r.takes),
            "pending": r.pending,
            "rounds": [
                {"round": rnd.number, "status": rec["status"], "excluded": rec["excluded"],
                 "reasons": rec.get("reasons", [])}
                for rnd, rec in r.takes
            ],
        }
        for r in reqs
        if r.accepted is None
    ]


def _read_run(first: Round) -> dict:
    path = first.path / "run.json"
    if not path.is_file():
        raise RoundsError(f"第 1 轮没有 run.json：{first.path}")
    return _load_run(path, "第 1 轮")


def _load_run(path: Path, label: str) -> dict:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RoundsError(f"{label}的 run.json 读不了：{path}（{exc}）") from None
    if not isinstance(run, dict):
        raise RoundsError(f"{label}的 run.json 不是对象：{path}")
    return run


def _checkpoint_identity(rounds: list[Round]) -> dict | None:
    """The backend_identity the collected run.json carries: that of the first round recording a checkpoint_revision.
    Rounds made before the identity was recorded, and runs that wrote {} or null, record none. Rounds recording
    different revisions were made from different checkpoints and cannot be collected together."""
    chosen = None
    by_revision: dict[str, list[int]] = {}
    for rnd in rounds:
        path = rnd.path / "run.json"
        if not path.is_file():
            continue
        identity = _load_run(path, f"第 {rnd.number} 轮").get("backend_identity")
        revision = identity.get("checkpoint_revision") if isinstance(identity, dict) else None
        if not revision:
            continue
        by_revision.setdefault(revision, []).append(rnd.number)
        if chosen is None:
            chosen = identity
    if len(by_revision) > 1:
        groups = "；".join(f"第 {'、'.join(map(str, numbers))} 轮是 {revision}" for revision, numbers in by_revision.items())
        raise RoundsError(f"各轮记的 checkpoint_revision 不一样，不能收成一份数据（{groups}）：它们不是从同一个教师 checkpoint 生成的")
    return chosen


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)  # copy2 保留 mtime：badcase 的输入指纹里有 wav 的 mtime


def _write_lines_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _self_check(out: Path, accepted_ids: list[str]) -> None:
    """FINAL 写出之后，按它自己的文件核对：id 一致，badcase 记录的输入指纹和 FINAL 里现在的 wav、结果行、cer 行一致。"""
    problems = []
    for name in ("requests.jsonl", "results.jsonl"):
        if [row["id"] for row in read_jsonl(out / name)] != accepted_ids:
            problems.append(f"{name} 的 id 和入库的不一致")
    records = read_jsonl(out / "scores" / "badcase.jsonl")
    if [rec["id"] for rec in records] != accepted_ids:
        problems.append("scores/badcase.jsonl 的 id 和入库的不一致")
    cer_rows = read_jsonl(out / "scores" / "cer.jsonl")
    if [row["id"] for row in cer_rows] != accepted_ids:
        problems.append("scores/cer.jsonl 的 id 和入库的不一致")
    dirty = [rec["id"] for rec in records if rec.get("excluded") is not False]
    if dirty:
        problems.append(f"入库记录里 excluded 不为假的：{_ids_text(dirty)}")
    gone = [rid for rid in accepted_ids
            if not (out / "wavs" / f"{rid}.wav").is_file() or not (out / "codes" / f"{rid}.npy").is_file()]
    if gone:
        problems.append(f"入库的 id 缺 wav 或 codes：{_ids_text(gone)}")
    results = _latest_by_id(read_jsonl(out / "results.jsonl"))
    cers = _latest_by_id(cer_rows)
    wrong_cer: list[str] = []
    mismatched: list[str] = []
    for rec in records:
        rid = rec["id"]
        wav = out / "wavs" / f"{rid}.wav"
        if not wav.is_file():
            continue  # 缺文件已经报过了
        if rid in cers and not _cer_matches_wav(cers[rid], wav):
            wrong_cer.append(rid)
        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
        st = wav.stat()
        bad = []
        if inp.get("wav_bytes") != st.st_size or inp.get("wav_mtime_ns") != st.st_mtime_ns:
            bad.append("wav 大小或修改时间")
        if inp.get("finish_reason") != results.get(rid, {}).get("finish_reason"):
            bad.append("finish_reason")
        if inp.get("cer_sha1") != (_digest(cers[rid]) if rid in cers else None):
            bad.append("cer 行")
        if bad:
            mismatched.append(f"{rid}（{'、'.join(bad)}）")
    if wrong_cer:
        problems.append(f"scores/cer.jsonl 的行和 wav 对不上：{_ids_text(wrong_cer)}")
    if mismatched:
        problems.append("入库的 badcase 记录和 FINAL 里的文件对不上，在 FINAL 上重跑 badcase 会得到不同的结果："
                        + _ids_text(mismatched))
    if problems:
        raise RoundsError(f"{out} 已写出，但自查没过，不要用它：\n" + "\n".join(problems))


def _collect(raw_rounds: list[str], out: Path, *, max_takes: int, allow_no_acoustic: bool, allow_no_speaker: bool,
             allow_incomplete: bool, allow_pending: bool) -> dict:
    if out.exists() and (out.is_file() or any(out.iterdir())):
        raise RoundsError(f"{out} 已经存在且非空（或是个文件），拒绝覆盖；要重收，先删掉它")
    rounds = _load_checked_rounds(raw_rounds, max_takes=max_takes, allow_no_acoustic=allow_no_acoustic,
                                  allow_no_speaker=allow_no_speaker, allow_incomplete=allow_incomplete)
    reqs = _gather(rounds, max_takes)
    pending = [r.rid for r in reqs if r.pending]
    if pending and not allow_pending:
        raise RoundsError(
            f"还有 {len(pending)} 个 id 没过检、没被教师拒、take 数没到 {max_takes}，collect 会把它们漏掉：{_ids_text(pending)}\n"
            "先用 next 重生成一轮（生成、badcase，再 next）；确认不要它们了，加 --allow-pending 记成 pending 写进 rejected.jsonl"
        )
    _check_accepted(reqs)
    run = _read_run(rounds[0])
    identity = _checkpoint_identity(rounds)
    if identity is not None:
        run["backend_identity"] = identity
    accepted = [r for r in reqs if r.accepted is not None]

    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "run.json", run)
    _write_lines_atomic(out / "requests.jsonl", [r.accepted.requests[r.rid] for r in accepted])
    _write_lines_atomic(out / "results.jsonl", [{**r.accepted.results[r.rid], "round": r.accepted.number} for r in accepted])
    _write_lines_atomic(out / "scores" / "badcase.jsonl", [r.accepted.records[r.rid] for r in accepted])
    _write_lines_atomic(out / "scores" / "cer.jsonl", [r.accepted.cers[r.rid] for r in accepted])
    _write_lines_atomic(out / "rejected.jsonl", _rejected_rows(reqs))
    for r in accepted:
        _link_or_copy(r.accepted.path / "wavs" / f"{r.rid}.wav", out / "wavs" / f"{r.rid}.wav")
        _link_or_copy(r.accepted.path / "codes" / f"{r.rid}.npy", out / "codes" / f"{r.rid}.npy")
    _self_check(out, [r.rid for r in accepted])

    summary = _summary(raw_rounds, reqs, max_takes=max_takes, allow_no_acoustic=allow_no_acoustic,
                       allow_no_speaker=allow_no_speaker, allow_incomplete=allow_incomplete,
                       allow_pending=allow_pending)
    write_json_atomic(out / "collect_summary.json", summary)
    return summary


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _utf8_stdio() -> None:
    """管道和控制台的编码不一定装得下中文（cp1252、ascii 都装不下）：统一成 UTF-8，装不下的字符转义。
    打印发生在 NEXT、FINAL 已经写出之后，打印报错会让人以为没成功。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = argparse.ArgumentParser(prog="python -m teacher.rounds")
    sub = parser.add_subparsers(dest="command", required=True)
    nxt = sub.add_parser("next")
    nxt.add_argument("--rounds", nargs="+", required=True)
    nxt.add_argument("--out", required=True)
    nxt.add_argument("--max-takes", type=int, default=5)
    nxt.add_argument("--allow-no-acoustic", action="store_true")
    nxt.add_argument("--allow-no-speaker", action="store_true")
    nxt.add_argument("--allow-incomplete", action="store_true")
    col = sub.add_parser("collect")
    col.add_argument("--rounds", nargs="+", required=True)
    col.add_argument("--out", required=True)
    col.add_argument("--max-takes", type=int, default=5)
    col.add_argument("--allow-no-acoustic", action="store_true")
    col.add_argument("--allow-no-speaker", action="store_true")
    col.add_argument("--allow-incomplete", action="store_true")
    col.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "next":
            rounds = _load_checked_rounds(args.rounds, max_takes=args.max_takes,
                                          allow_no_acoustic=args.allow_no_acoustic,
                                          allow_no_speaker=args.allow_no_speaker,
                                          allow_incomplete=args.allow_incomplete)
            rows, stats = _plan_next(rounds, args.max_takes)
            _write_lines_atomic(Path(args.out), rows)
            by_status = "，".join(f"{status} {n}" for status, n in sorted(stats["by_status"].items())) or "无"
            head = (f"最后一轮（第 {len(rounds)} 轮）：请求 {stats['requests']}，过检 {stats['passed']}，"
                    f"教师拒绝跳过 {stats['rejected']}，已到上限跳过 {stats['capped']}")
            gap = (f"；--allow-incomplete 放行了 {stats['gap']} 个 QC 没做完的（按剔除重生成）"
                   if args.allow_incomplete and stats["gap"] else "")
            if rows:
                print(f"{head}。挑出重生成 {len(rows)} 个（按状态：{by_status}）{gap} → {args.out}")
            else:
                print(f"{head}。没有要重生成的{gap}，{args.out} 写成空文件")
        else:
            summary = _collect(args.rounds, Path(args.out), max_takes=args.max_takes,
                               allow_no_acoustic=args.allow_no_acoustic, allow_no_speaker=args.allow_no_speaker,
                               allow_incomplete=args.allow_incomplete, allow_pending=args.allow_pending)
            total = summary["total"]
            print(
                f"入库 {total['n_accepted']} / {total['n_requests']} 条，take {total['n_takes']}，"
                f"过检率 {_fmt(total['pass_rate'])}，入库音频 {total['accepted_audio_seconds']:.1f} 秒 → {args.out}"
            )
            print(f"  没过检、没被拒、也没到上限（pending，写进 rejected.jsonl）：{total['n_pending']} 条")
            print(f"  入库里没有时间戳（时间戳规则没跑）：{total['n_accepted_no_timestamps']} 条")
            print(f"  入库里 meta.ability 缺失（记作 unknown）：{total['n_accepted_ability_unknown']} 条")
    except RoundsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""badcase 命令行。

  python -m d3eval.badcase <run_dir> [--thresholds f.json] [--relabel-only] [--exclude-tier soft|hard] [--acoustic] [--speaker] [--device cpu|cuda] [--gpu-uuid UUID] [--lock-held LINE（整行相等，不按前缀）] [--lock-timeout SECONDS]

--acoustic：开声学检测（reverb、noise；要 refqc 环境和 Brouhaha 权重，见 acoustic.py）。不开则这两条记为未评、不剔除；
            开了但检测器起不来（权重缺或不符、加载失败、所选卡不可用或显存不够）则退出码 5，什么都不写，已有的分数原样留着。
            指纹里带检测器标识，开关或环境变了就重算。
--speaker：开说话人检测（speaker_mix 多角色归属、voice_drift 单角色漂移、voice_mismatch 整条音色；官方 ECAPA-WavLM，见 speaker/）。
            不开则记为未评、不剔除；开了但模型加载失败则退出码 5，什么都不写，已有的分数原样留着（同 --acoustic）。
            模型中途对某一条出错，才把那一条记为不完整、剔除（fail closed）。

读：requests.jsonl（meta 和参考文字稿）、results.jsonl（同一 id 以最后一行为准）、wavs/、
    scores/cer.jsonl（缺了、或某行缺字段，文本类检查记为不完整；行里 input.wav 的大小和 sha256 和现在的 wav 不符，当作没有这一行）、
    run.json（后端：决定缺失的 finish_reason 算不算不完整）。
写：scores/badcase.jsonl（每个请求一条；分析时逐条追加，收尾时整文件原子重写）和 <run_dir>/badcase_summary.json。

状态（status）：
  analyzed       完整，有音频，进所有分母。
  incomplete     应有的评测没做成：文本行缺失或坏、finish_reason 缺失（后端会报的）、wav 缺失或读不了。excluded 一律为 true。
                 wav 读得了的，进分母：每条规则只算它的检查实际跑过的（有没有标签都算）；any 的分母是全部有音频的记录。
                 wav 缺失或读不了的，不进任何分母。缺口按项计数在 incomplete_by_reason。
                 不完整且无标签的记为未定（n_undetermined）：它没跑的检查不知道有没有标签，所以有未定时 any 标为下界。
  not_generated  没有音频：生成失败（error:<kind>）或没有结果行。excluded 为 true。
  not_analyzed   --relabel-only 下没有可用的已存分数。excluded 为 true。

续跑：每条记录带 input 指纹（wav 大小、mtime、finish_reason、是否报 finish_reason、cer 行的 sha1，都是原始行）、
      声学设置和 ANALYZER_VERSION，指纹一致就复用已存的分数，不再读音频。检测器出错的那条（detector error）下次续跑重试。
--relabel-only：不读音频（只看文件大小和时间戳）、不比声学设置、不加载模型，只用已存的分数重算标签、剔除判定和汇总。
            已存分数对不上现在的 wav、原始 cer 行或 analyzer 版本时，整批拒绝（退出码 2，什么都不写），
            去掉 --relabel-only 重新分析。绝不用空分数覆盖已存的分数。
--exclude-tier：soft（默认）时任一标签（含软）即剔除；hard 时只剔除硬标签。
--device cuda：声学和说话人检测放到 GPU 上（只和 --acoustic、--speaker 一起用，默认 cpu）。卡默认 A100，--gpu-uuid 或环境变量 D3_GPU_UUID 换卡（表外的 UUID 退出码 2）。两个检测器都在开跑前核对所选卡：显存需求相加（说话人 8 GiB、声学 1.5 GiB），外加 2 GiB 余量。
            先按这张卡的锁排队（A100 是 D:/drama3_data/locks/a100.lock）：
            锁被别人占着就等，--lock-timeout 秒（默认 3600）后超时，退出码 4，什么都不写。
            调用方自己持着这把锁（它写下的那一整行）时用 --lock-held "<那一整行>"：只核对锁文件在、
            内容整行相同、持锁的 pid 还在；不取、不删、不改；对不上退出码 4。持锁行里的 pid 已经不在时，不等、不删，提示里说明让人处理。
退出码：0 成功；2 用法或输入错误（什么都没写，含表外的 --gpu-uuid）；4 GPU 锁（超时、被别人持有、--lock-held 对不上、持有者已不在）；
        5 检测器起不来（什么都没写）；6 设备在运行中出错（CUDA 错误、显存不够、掉卡、ORT 执行提供者失败）：整轮不落盘，本轮追加的行回滚，旧记录原样。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from d3eval import gpu
from d3eval.badcase.acoustic import ACOUSTIC_GPU_NEED_BYTES, UnavailableScorer, open_scorer
from d3eval.badcase.core import ANALYZER_VERSION, RULES, analyze, judge, label
from d3eval.badcase.thresholds import Thresholds, load_thresholds
from d3eval.badcase.transcript import spoken_chars
from d3eval.badcase.waveform import BadWav
from d3eval.gpu_errors import DeviceFailure
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl, write_json_atomic
from d3eval.speaker.embedder import UnavailableEmbedder, open_embedder
from d3eval.tts import GroundTruthSynthesizer

BADCASE_JSONL = "badcase.jsonl"
SUMMARY_JSON = "badcase_summary.json"
LEN_BUCKETS = ("≤20", "21–60", ">60")
GROUP_KEYS = ("ability", "ref_source", "len_bucket")
DETECTOR_KEYS = ("acoustic", "speaker")  # 检测器的设置：不参与 relabel-only 的输入比对（它是 --acoustic、--speaker 开关的事）
# 这些后端从不报 finish_reason（tts.py 里 GroundTruthSynthesizer 返回 None）。其余后端（teacher 读 X-Finish-Reason 头）缺了就是不完整。
NO_FINISH_REASON_BACKENDS = frozenset({GroundTruthSynthesizer.name})
EXIT_LOCK = 4  # GPU 锁：超时、被别人持有、--lock-held 对不上、持有者已不在
EXIT_DETECTOR_UNAVAILABLE = 5  # 检测器起不来：什么都不写，已有的分数原样留着
EXIT_DEVICE = 6  # 设备在运行中出错（CUDA 错误、显存不够、掉卡、ORT 执行提供者失败）：整轮不落盘，旧记录原样


def _len_bucket(n: int) -> str:
    if n <= 20:
        return "≤20"
    if n <= 60:
        return "21–60"
    return ">60"


def _latest_by_id(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["id"]] = row
    return latest


def _digest(row: dict) -> str:
    return hashlib.sha1(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asr_row_for_wav(cer_row: dict | None, path: Path) -> dict | None:
    """scores/cer.jsonl 的行若带 wav 指纹（input.wav：大小和 sha256，见 d3eval/score.py），而和现在的 wav 不符，
    这一行就不是这段音频的转写，当作没有这条 ASR 行。没有指纹的老行照用。"""
    if cer_row is None:
        return None
    inputs = cer_row.get("input")
    fingerprint = inputs.get("wav") if isinstance(inputs, dict) else None
    if fingerprint is None:
        return cer_row
    if not isinstance(fingerprint, dict):
        return None
    if fingerprint.get("size") != path.stat().st_size or fingerprint.get("sha256") != _sha256_file(path):
        return None
    return cer_row


def _input_fingerprint(path: Path, finish, finish_reported: bool, cer_row: dict | None) -> dict:
    """分数对应的输入（不含声学设置）：wav 的大小和 mtime、finish_reason、是否报 finish_reason、原始 cer 行的 sha1。
    只看文件的 stat，不读音频。"""
    stat = path.stat()
    return {
        "wav_bytes": stat.st_size,
        "wav_mtime_ns": stat.st_mtime_ns,
        "finish_reason": finish,
        "finish_reason_reported": finish_reported,
        "cer_sha1": _digest(cer_row) if cer_row is not None else None,
    }


def _relabel_mismatch(prior: dict, path: Path, finish, finish_reported: bool, cer_row: dict | None) -> bool:
    """relabel-only：已存的分数还对得上现在的输入吗？analyzer 版本不同、wav 或原始 cer 行变了，都是对不上。
    声学、说话人的设置不比（那是 --acoustic、--speaker 开关的事）。"""
    if prior.get("analyzer") != ANALYZER_VERSION:
        return True
    stored = prior.get("input")
    if stored is None:  # 分析时 wav 就不在：现在也不在才对得上
        return path.is_file()
    if not path.is_file():
        return True
    now = _input_fingerprint(path, finish, finish_reported, cer_row)
    return {key: value for key, value in stored.items() if key not in DETECTOR_KEYS} != now


def _has_detector_error(record: dict) -> bool:
    return any(str(item.get("reason", "")).startswith("detector error") for item in record.get("incomplete", []))


def _not_generated_reason(result: dict | None) -> str | None:
    if result is None:
        return "no_result"
    status = result.get("status")
    if status == "ok":
        return None
    if status == "error":
        return f"error:{result.get('error_kind') or 'unknown'}"
    return f"unknown_status:{status}"


def _process_one(
    run,
    req,
    result,
    cer_row,
    prior,
    *,
    relabel_only: bool,
    out_path: Path,
    finish_reported: bool,
    acoustic=None,
    speaker=None,
    fatal_device_errors: bool = False,
) -> dict:
    rid = req["id"]
    meta = req.get("meta") or {}
    target = meta.get("cer_text") or req.get("text") or ""
    refs = [r.get("text", "") for r in (req.get("references") or [])]
    group = {
        "ability": meta.get("ability") or "unknown",
        "ref_source": meta.get("ref_source") or "unknown",
        "len_bucket": _len_bucket(len(spoken_chars(target))),
    }
    base = {"id": rid, "group": group, "analyzer": ANALYZER_VERSION}

    rel = Path((result or {}).get("wav") or run.wav_relpath(rid)).as_posix()
    path = run.path / rel
    finish = (result or {}).get("finish_reason")

    if relabel_only and prior is not None and prior.get("status") in ("analyzed", "incomplete"):
        # 只重算标签：已存的分数原样沿用，不读音频、不加载模型、不比声学设置。输入对不上（wav、原始 cer 行、analyzer）
        # 的记为 stale，main() 整批拒绝、什么都不写。绝不用空分数覆盖已存的分数。
        if _relabel_mismatch(prior, path, finish, finish_reported, cer_row):
            return {**base, "status": "stale", "wav": rel, "input": None,
                    "reason": "wav, ASR row or analyzer changed since analysis"}
        return {
            **base,
            "status": prior["status"],
            "wav": prior.get("wav"),
            "input": prior.get("input"),
            "scores": prior.get("scores", {}),
            "evidence": prior.get("evidence", {}),
            "not_evaluated": prior.get("not_evaluated", []),
            "incomplete": prior.get("incomplete", []),
        }

    reason = _not_generated_reason(result)
    if reason is not None:
        return {**base, "status": "not_generated", "reason": reason, "input": None}

    if not path.is_file():
        return {
            **base,
            "status": "incomplete",
            "wav": rel,
            "input": None,
            "scores": {},
            "evidence": {},
            "not_evaluated": [],
            "incomplete": [{"check": "wav", "reason": "missing_wav"}],
        }

    fingerprint = {
        **_input_fingerprint(path, finish, finish_reported, cer_row),
        "acoustic": "off" if acoustic is None else acoustic.fingerprint,
        "speaker": "off" if speaker is None else speaker.fingerprint,
    }
    same_input = (
        prior is not None
        and prior.get("input") == fingerprint
        and prior.get("analyzer") == ANALYZER_VERSION
        and not _has_detector_error(prior)  # 检测器出错的记录下次续跑重试
    )
    if same_input and prior.get("status") in ("analyzed", "incomplete"):
        return {
            **base,
            "status": prior["status"],
            "wav": rel,
            "input": fingerprint,
            "scores": prior.get("scores", {}),
            "evidence": prior.get("evidence", {}),
            "not_evaluated": prior.get("not_evaluated", []),
            "incomplete": prior.get("incomplete", []),
        }
    if relabel_only:
        return {
            **base,
            "status": "not_analyzed",
            "reason": "no stored scores for this audio (--relabel-only)",
            "wav": rel,
            "input": fingerprint,
        }
    try:
        raw = analyze(
            path,
            cer_text=target,
            reference_texts=refs,
            finish_reason=finish,
            asr=_asr_row_for_wav(cer_row, path),
            finish_reason_reported=finish_reported,
            acoustic=acoustic,
            speaker=speaker,
            speaker_request=req,
            fatal_device_errors=fatal_device_errors,
        )
    except BadWav:
        bad = {
            **base,
            "status": "incomplete",
            "wav": rel,
            "input": fingerprint,
            "scores": {},
            "evidence": {},
            "not_evaluated": [],
            "incomplete": [{"check": "wav", "reason": "unreadable_wav"}],
        }
        append_jsonl(out_path, bad)
        return bad
    gaps = raw.get("_incomplete", [])
    record = {
        **base,
        "status": "incomplete" if gaps else "analyzed",
        "wav": rel,
        "input": fingerprint,
        "scores": {k: v for k, v in raw.items() if not k.startswith("_")},
        "evidence": raw.get("_evidence", {}),
        "not_evaluated": raw.get("_not_evaluated", []),
        "incomplete": gaps,
    }
    append_jsonl(out_path, record)  # 逐条落盘：中途被杀掉，下次跑从这里续
    return record


def _finalize(record: dict, thresholds: Thresholds, exclude_tier: str) -> dict:
    out = dict(record)
    if out["status"] in ("analyzed", "incomplete"):
        out["labels"] = label(out["scores"], thresholds)
        verdict = judge({"_incomplete": out.get("incomplete", [])}, out["labels"], exclude_tier=exclude_tier)
        out["excluded"] = verdict.excluded
        out["reasons"] = list(verdict.reasons)
    else:
        out.update({"scores": {}, "evidence": {}, "not_evaluated": [], "incomplete": [], "labels": [], "excluded": True})
        out["reasons"] = [f"{out['status']}:{out.get('reason') or ''}"]
    return out


def _rollback_appends(path: Path, size_before: int | None) -> None:
    """把本轮追加到 badcase.jsonl 的行去掉：文件回到开跑前的字节；开跑前没有这个文件，就删掉。"""
    if size_before is None:
        path.unlink(missing_ok=True)
    elif path.exists():
        with open(path, "r+b") as handle:
            handle.truncate(size_before)


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rate(hit: int, den: int) -> dict:
    return {"hit": hit, "den": den, "rate": (hit / den) if den else None}


def _rule_tiers(rule) -> list[str]:
    tiers = []
    if any(term.soft for term in rule.terms):
        tiers.append("soft")
    if any(term.hard for term in rule.terms):
        tiers.append("hard")
    return tiers


def _percentiles(values: list) -> dict | None:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return None
    p01, p50, p99 = np.percentile(arr, [1, 50, 99])
    return {"n": int(arr.size), "p01": float(p01), "p50": float(p50), "p99": float(p99)}


def _has_audio(r: dict) -> bool:
    """wav 读得了：分析过的，或不完整但 wav 本身没问题。wav 缺失或读不了的不进任何分母。"""
    return r["status"] in ("analyzed", "incomplete") and not any(item["check"] == "wav" for item in r["incomplete"])


def _checked(r: dict, check: str) -> bool:
    """这条记录的某个检查真的跑了：既不是没跑（not_evaluated），也不是缺输入（incomplete）。"""
    return not any(item["check"] == check for item in [*r["not_evaluated"], *r["incomplete"]])


def _block(records: list[dict], thresholds: Thresholds) -> dict:
    """汇总一组记录。分母只看有音频的记录（完整的，加上 wav 读得了的不完整记录）：
    每条规则的分母 = 有音频、该规则的检查实际跑过、且规则适用于这条的记录，有没有标签都算；
    any 的分母 = 全部有音频的记录。不完整且无标签的是未定：它没跑的检查不知道有没有标签，所以有未定时 any 是下界。"""
    complete = [r for r in records if r["status"] == "analyzed"]
    incomplete = [r for r in records if r["status"] == "incomplete"]
    audio = [r for r in records if _has_audio(r)]
    n_aud = len(audio)
    n_undet = sum(1 for r in incomplete if not r["labels"])
    n_undet_aud = sum(1 for r in audio if r["status"] == "incomplete" and not r["labels"])
    reasons = Counter(r.get("reason") for r in records if r["status"] == "not_generated")
    gap_reasons = Counter(f"{item['check']}: {item['reason']}" for r in incomplete for item in r.get("incomplete", []))
    not_eval: dict[str, Counter] = {}
    for r in complete + incomplete:
        for item in r["not_evaluated"]:
            not_eval.setdefault(item["check"], Counter())[item["reason"]] += 1
    labels = {}
    for rule in RULES:
        tiers = _rule_tiers(rule)
        ran = [
            r
            for r in audio
            if _checked(r, rule.check) and (rule.applies is None or rule.applies(r["scores"], thresholds))
        ]
        den = len(ran)
        entry: dict = {"check": rule.check, "tiers": tiers, "n_not_evaluated": n_aud - den}
        for tier in ("soft", "hard"):
            if tier in tiers:
                hit = sum(1 for r in ran if any(i["name"] == rule.name and i["tier"] == tier for i in r["labels"]))
                entry[tier] = _rate(hit, den)
            else:
                entry[tier] = None
        labels[rule.name] = entry
    return {
        "n_requests": len(records),
        "n_analyzed": len(complete),
        "n_incomplete": len(incomplete),
        "n_incomplete_flagged": sum(1 for r in incomplete if r["labels"]),
        "n_undetermined": n_undet,
        "incomplete_by_reason": dict(sorted(gap_reasons.items())),
        "n_not_analyzed": sum(1 for r in records if r["status"] == "not_analyzed"),
        "n_not_generated": {"total": sum(reasons.values()), "by_reason": dict(sorted(reasons.items()))},
        "n_excluded": sum(1 for r in records if r["excluded"]),
        "train_exclude": {
            "any_hard": _rate(sum(1 for r in audio if any(i["tier"] == "hard" for i in r["labels"])), n_aud),
            "any_label": _rate(sum(1 for r in audio if r["labels"]), n_aud),
            "any_is_lower_bound": n_undet > 0,
            "n_undetermined_with_audio": n_undet_aud,
            "n_with_unevaluated_check": sum(1 for r in audio if r["not_evaluated"] or r["incomplete"]),
        },
        "not_evaluated": {check: dict(counter) for check, counter in sorted(not_eval.items())},
        "labels": labels,
        "dist": {
            key: _percentiles([r["scores"].get(key) for r in complete])
            for key in ("sec_per_char", "rms_dbfs", "duration_s")
        },
    }


def _ordered(key: str, values: set) -> list:
    if key == "len_bucket":
        return [b for b in LEN_BUCKETS if b in values] + sorted(v for v in values if v not in LEN_BUCKETS)
    return sorted(values)


def _summarize(run_path: Path, records: list[dict], thresholds: Thresholds, exclude_tier: str) -> dict:
    by = {}
    for key in GROUP_KEYS:
        values = {r["group"][key] for r in records}
        by[key] = {
            v: _block([r for r in records if r["group"][key] == v], thresholds) for v in _ordered(key, values)
        }
    return {
        "run_dir": Path(run_path).as_posix(),
        "analyzer": ANALYZER_VERSION,
        "exclude_tier": exclude_tier,
        "thresholds": asdict(thresholds),
        "overall": _block(records, thresholds),
        "by": by,
    }


def _print_summary(summary: dict, cer_missing: bool) -> None:
    overall = summary["overall"]
    print(
        f"analyzed {overall['n_analyzed']} of {overall['n_requests']}; "
        f"incomplete {overall['n_incomplete']} (with labels {overall['n_incomplete_flagged']}, "
        f"undetermined {overall['n_undetermined']}) {overall['incomplete_by_reason']}; "
        f"not analyzed {overall['n_not_analyzed']}; "
        f"not generated {overall['n_not_generated']['total']} {overall['n_not_generated']['by_reason']}"
    )
    hard = overall["train_exclude"]["any_hard"]
    anylab = overall["train_exclude"]["any_label"]
    bound = f" (lower bound: {overall['n_undetermined']} undetermined)" if overall["train_exclude"]["any_is_lower_bound"] else ""
    print(
        f"train exclusion (of {anylab['den']} records with audio): any hard {hard['hit']}/{hard['den']}; "
        f"any label {anylab['hit']}/{anylab['den']}{bound}; excluded by --exclude-tier {summary['exclude_tier']}: "
        f"{overall['n_excluded']}"
    )
    if cer_missing:
        print("scores/cer.jsonl is missing: every item is incomplete for the transcript check")


def _gpu_need_bytes(args) -> int:
    """开跑前的显存门槛（不含 2 GiB 余量）。两个检测器都在打分循环前打开、整轮驻留，所以需求相加：
    只开 --speaker 时是 sim 的 8 GiB，再开声学就加上 1.5 GiB。"""
    sim = gpu.metric_need_bytes(["sim"]) if args.speaker else 0
    acoustic = ACOUSTIC_GPU_NEED_BYTES if args.acoustic else 0
    return sim + acoustic


def _probe_card(card: gpu.GpuDevice, need_bytes: int) -> None:
    """开跑前核对所选卡（和 score.py 的 _probe_card 同一做法）：钉住 CUDA_VISIBLE_DEVICES，再 import torch；
    卡在、名字对、空闲显存够 need_bytes＋2 GiB。不对就抛 GpuError，两个检测器都还没开。"""
    gpu.pin_visible(card)
    os.environ.setdefault("KMP_BLOCKTIME", "0")  # 和 AcousticScorer 一样：要在 import torch 之前设，否则线程空转
    try:
        import torch
    except ImportError as exc:
        raise gpu.GpuError(f"device cuda: torch is not importable: {exc}") from exc
    gpu.check_card(torch, card, need_bytes)


def _lock_line(run: RunDir, card: gpu.GpuDevice, n_requests: int, args) -> str:
    """锁里的一行。预计结束时间每条按 0.5 秒加 10 分钟估，写给别人看的，不参与任何判断。"""
    switches = " ".join(flag for flag, on in (("--acoustic", args.acoustic), ("--speaker", args.speaker)) if on)
    return gpu.lock_line(
        "qcspeed",
        f"badcase {switches} --device cuda {run.path.as_posix()}",
        card,
        eta=gpu.eta_text(n_requests, 0.5),
    )


def _to_stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.badcase", description="badcase 检测（分数 + 标签 + 汇总）")
    parser.add_argument("run_dir")
    parser.add_argument("--thresholds", help="阈值 JSON，只写要改的键")
    parser.add_argument("--relabel-only", action="store_true", help="不读音频，只用已存的分数重算标签和汇总")
    parser.add_argument(
        "--exclude-tier",
        choices=("soft", "hard"),
        default="soft",
        help="记录的 excluded 字段：soft = 任一标签（含软）即剔除（默认，对应「任何被标记的样本都不入库」）；hard = 只剔除硬标签",
    )
    parser.add_argument(
        "--acoustic",
        action="store_true",
        help="开声学检测 reverb、noise（需要 refqc 环境和 Brouhaha 权重）；检测器起不来退出码 5、什么都不写，单条出错记为不完整、剔除",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="声学和说话人检测跑在哪：cpu（默认）或 cuda（默认卡 A100，--gpu-uuid 换卡；先按该卡的锁排队；只和 --acoustic、--speaker 一起用）",
    )
    parser.add_argument(
        "--gpu-uuid",
        metavar="UUID",
        help=f"--device cuda 用哪张卡，默认 A100（{gpu.A100_UUID}）；也可用环境变量 {gpu.GPU_UUID_ENV}；表外的 UUID 退出码 2",
    )
    parser.add_argument(
        "--lock-held",
        metavar="LINE",
        help="调用方自己持着这张卡的锁（LINE 是它写下的那一整行）：只核对锁文件内容和 LINE 整行相同，不取、不删；对不上退出码 4（需要 --device cuda，并且 --acoustic 或 --speaker）",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=gpu.DEFAULT_TIMEOUT_S,
        metavar="SECONDS",
        help="等这张卡的锁的最长秒数，默认 3600（60 分钟）；超时退出码 4，什么都不写",
    )
    parser.add_argument(
        "--speaker",
        action="store_true",
        help="开说话人检测 speaker_mix（多角色归属）、voice_drift（单角色漂移）和 voice_mismatch（整条音色），需要官方 ECAPA-WavLM 权重；"
             "模型加载失败则退出码 5、什么都不写（同 --acoustic）；--device cuda 时模型装到所选卡上",
    )
    args = parser.parse_args(argv)

    run = RunDir(args.run_dir)
    if not run.requests_path.is_file():
        print(f"error: no requests.jsonl under {run.path}", file=sys.stderr)
        return 2
    try:
        thresholds = load_thresholds(args.thresholds)
    except (OSError, ValueError) as exc:
        print(f"error: bad thresholds: {exc}", file=sys.stderr)
        return 2
    detectors = args.acoustic or args.speaker
    if args.device == "cuda" and not detectors:
        print("error: --device cuda only applies to the acoustic and speaker checks; add --acoustic or --speaker", file=sys.stderr)
        return 2
    use_gpu = detectors and args.device == "cuda" and not args.relabel_only
    if args.gpu_uuid is not None and not use_gpu:
        print("error: --gpu-uuid needs --device cuda with --acoustic or --speaker (not --relabel-only)", file=sys.stderr)
        return 2
    if args.lock_held is not None and (not use_gpu or not args.lock_held.strip()):
        print(
            "error: --lock-held needs --device cuda with --acoustic or --speaker (not --relabel-only) and the non-empty lock line",
            file=sys.stderr,
        )
        return 2
    if not use_gpu:
        return _badcase(args, run, thresholds, None)
    try:
        card = gpu.resolve(args.gpu_uuid)
    except gpu.UnknownGpu as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # 先排队（不抢）拿这张卡的锁，拿到了才开检测器；--lock-held 时只核对。出了 with 就放掉自己写的那一行
    try:
        with gpu.device_lock(
            card,
            _lock_line(run, card, len(run.read_requests()), args),
            timeout_s=args.lock_timeout,
            lock_held=args.lock_held,
            log=_to_stderr,
        ):
            return _badcase(args, run, thresholds, card)
    except (gpu.LockTimeout, gpu.LockStale, gpu.LockMismatch) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_LOCK


def _badcase(args, run: RunDir, thresholds: Thresholds, card: gpu.GpuDevice | None) -> int:
    backend = (run.read_run() or {}).get("backend")
    finish_reported = backend not in NO_FINISH_REASON_BACKENDS
    if card is not None:  # 拿着锁、开任何检测器之前：核对卡和两个模型的显存需求之和
        try:
            _probe_card(card, _gpu_need_bytes(args))
        except gpu.GpuError as exc:
            print(f"error: detector unavailable, nothing was written: {exc}", file=sys.stderr)
            return EXIT_DETECTOR_UNAVAILABLE
    scorer_kwargs = {} if card is None else {"device": "cuda", "gpu_uuid": card.uuid}  # cpu 的调用和以前一模一样
    scorer = open_scorer(**scorer_kwargs) if args.acoustic and not args.relabel_only else None  # --relabel-only 不加载模型
    if isinstance(scorer, UnavailableScorer):  # 检测器起不来：什么都不写，已有的分数原样留着
        print(f"error: detector unavailable, nothing was written: {scorer.reason}", file=sys.stderr)
        return EXIT_DETECTOR_UNAVAILABLE
    speaker_scorer = open_embedder(**scorer_kwargs) if args.speaker and not args.relabel_only else None  # 有卡时装到所选卡上
    if isinstance(speaker_scorer, UnavailableEmbedder):  # 说话人模型起不来：什么都不写，和声学一样
        print(f"error: speaker model unavailable, nothing was written: {speaker_scorer.reason}", file=sys.stderr)
        return EXIT_DETECTOR_UNAVAILABLE
    requests: dict[str, dict] = {}
    for row in run.read_requests():
        requests[row["id"]] = row
    results = run.latest_results()
    cer_path = run.scores_dir / "cer.jsonl"
    cer_rows = _latest_by_id(read_jsonl(cer_path))
    out_path = run.scores_dir / BADCASE_JSONL
    prior = _latest_by_id(read_jsonl(out_path))
    kept = [  # 这次请求里、已经打过分的记录用的声学设置
        (prior[rid].get("input") or {}).get("acoustic")
        for rid in requests
        if rid in prior and prior[rid].get("status") in ("analyzed", "incomplete")
    ]
    kept_speaker = [  # 已经打过分的记录用的说话人设置
        (prior[rid].get("input") or {}).get("speaker")
        for rid in requests
        if rid in prior and prior[rid].get("status") in ("analyzed", "incomplete")
    ]
    with_acoustic = args.acoustic or any(setting not in (None, "off") for setting in kept)
    with_speaker = args.speaker or any(setting not in (None, "off") for setting in kept_speaker)
    flags = " ".join(name for name, on in (("--acoustic", with_acoustic), ("--speaker", with_speaker)) if on)
    rerun = f"Run with {flags} and without --relabel-only" if flags else "Run without --relabel-only"
    if args.relabel_only and args.acoustic and "off" in kept:
        print(
            f"error: --relabel-only refused: {kept.count('off')} stored record(s) were scored without --acoustic, "
            f"and relabelling cannot add the acoustic checks. Nothing was written. {rerun}.",
            file=sys.stderr,
        )
        return 2
    if args.relabel_only and args.speaker and "off" in kept_speaker:
        print(
            f"error: --relabel-only refused: {kept_speaker.count('off')} stored record(s) were scored without --speaker, "
            f"and relabelling cannot add the speaker checks. Nothing was written. "
            f"Run without --relabel-only (with --speaker).",
            file=sys.stderr,
        )
        return 2

    size_before = out_path.stat().st_size if out_path.exists() else None  # 设备出错时据此回到开跑前的字节
    try:
        records = [
            _process_one(
                run,
                req,
                results.get(rid),
                cer_rows.get(rid),
                prior.get(rid),
                relabel_only=args.relabel_only,
                out_path=out_path,
                finish_reported=finish_reported,
                acoustic=scorer,
                speaker=speaker_scorer,
                fatal_device_errors=card is not None,  # 只有 --device cuda 才把设备错误当整轮停下
            )
            for rid, req in requests.items()
        ]
    except DeviceFailure as exc:  # 设备在运行中出错：整轮不落盘，本轮追加的行去掉，旧记录原样（汇总也不写）
        _rollback_appends(out_path, size_before)
        print(f"error: the device failed during the run, nothing was written: {exc}", file=sys.stderr)
        return EXIT_DEVICE
    stale = [record["id"] for record in records if record["status"] == "stale"]
    if stale:  # 整批拒绝：什么都不写，已存的分数原样留着
        print(
            f"error: --relabel-only refused: {len(stale)} stored record(s) no longer match their wav, ASR row or "
            f"analyzer (e.g. {', '.join(stale[:3])}). Nothing was written. "
            f"{rerun} to re-analyze them.",
            file=sys.stderr,
        )
        return 2
    final = [_finalize(record, thresholds, args.exclude_tier) for record in records]
    _write_jsonl_atomic(out_path, final)
    summary = _summarize(run.path, final, thresholds, args.exclude_tier)
    write_json_atomic(run.path / SUMMARY_JSON, summary)
    _print_summary(summary, cer_missing=not cer_path.is_file())
    return 0

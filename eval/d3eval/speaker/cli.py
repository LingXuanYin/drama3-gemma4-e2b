"""说话人检查的命令行：运行目录 → scores/speaker.jsonl 和 speaker_summary.json。

  python -m d3eval.speaker <run_dir> [--thresholds f.json]

读：requests.jsonl（text 带 <|speaker:N|>，references 的 text 带标签前缀）、results.jsonl（同一 id 以最后一行为准）、
    wavs/、scores/cer.jsonl（多角色的段时间；缺了或对不上，记为不完整）。
写：scores/speaker.jsonl（每个请求一条，续跑时输入不变就复用）、speaker_summary.json（按能力、参考来源分列：
    归属正确率、各段与自己参考的 SIM 均值、speaker_mix 和 voice_drift 的标记率、未评和不完整的条数）。
CPU 推理（官方 ECAPA-WavLM），线程数 ≤ 8；模型只在有要算的条目时才加载。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from d3eval.badcase.cli import _asr_row_for_wav
from d3eval.badcase.core import RULE_BY_NAME, label
from d3eval.badcase.thresholds import Thresholds, load_thresholds
from d3eval.badcase.waveform import BadWav
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl, write_json_atomic
from d3eval.sim import OfficialSim
from d3eval.speaker.analysis import CHECK_ATTRIBUTION, ROLE_SHORT_TAIL, SPEAKER_VERSION, analyze_speaker, role_count
from d3eval.speaker.drift import analyze_drift
from d3eval.speaker.embedder import open_embedder

SPEAKER_JSONL = "speaker.jsonl"
SUMMARY_JSON = "speaker_summary.json"
GROUP_KEYS = ("ability", "ref_source")


def _digest(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _latest_by_id(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["id"]] = row
    return latest


def _not_generated(result: dict | None) -> str | None:
    if result is None:
        return "no_result"
    if result.get("status") == "ok":
        return None
    if result.get("status") == "error":
        return f"error:{result.get('error_kind') or 'unknown'}"
    return f"unknown_status:{result.get('status')}"


def _fingerprint(path: Path, req: dict, cer_row: dict | None) -> dict:
    stat = path.stat()
    return {
        "wav_bytes": stat.st_size,
        "wav_mtime_ns": stat.st_mtime_ns,
        "cer_sha1": _digest(cer_row) if cer_row is not None else None,
        "text_sha1": _digest(req.get("text") or ""),
        "references_sha1": _digest(req.get("references") or []),
        "embedder": OfficialSim.fingerprint,  # 不加载模型也能比；模型不可用的记录另行重算（见 _transient）
    }


def _transient(record: dict) -> bool:
    """模型不可用或推理出错的记录：下次续跑重算，不当作已有结果。"""
    return any(str(item.get("reason", "")).startswith(("model unavailable", "detector error"))
               for item in record.get("incomplete", []))


def _analyze_one(run: RunDir, req: dict, result: dict | None, cer_row: dict | None, prior: dict | None,
                 holder: dict) -> dict:
    rid = req["id"]
    meta = req.get("meta") or {}
    group = {"ability": meta.get("ability") or "unknown", "ref_source": meta.get("ref_source") or "unknown"}
    base = {"id": rid, "group": group, "analyzer": SPEAKER_VERSION}
    reason = _not_generated(result)
    if reason is not None:
        return {**base, "status": "not_generated", "reason": reason, "input": None, "scores": {}, "segments": [],
                "units": [], "windows": [], "not_evaluated": [], "incomplete": []}
    rel = Path(result.get("wav") or run.wav_relpath(rid)).as_posix()
    path = run.path / rel
    if not path.is_file():
        return {**base, "status": "incomplete", "wav": rel, "input": None, "scores": {}, "segments": [], "units": [],
                "windows": [], "not_evaluated": [], "incomplete": [{"check": "wav", "reason": "missing_wav"}]}

    fingerprint = _fingerprint(path, req, cer_row)
    if (prior is not None and prior.get("analyzer") == SPEAKER_VERSION and prior.get("input") == fingerprint
            and not _transient(prior)):
        return {**prior, "group": group}  # 输入没变：复用已存的结果，不加载模型

    if holder["embedder"] is None:
        holder["embedder"] = open_embedder(device="cpu", threads=holder["threads"])
    embedder = holder["embedder"]
    text = req.get("text") or ""
    references = req.get("references") or []
    try:
        asr = _asr_row_for_wav(cer_row, path)
    except BadWav:
        asr = None
    measured = analyze_speaker(path, text=text, references=references, asr=asr, embedder=embedder)
    drift = analyze_drift(path, references=references, embedder=embedder, n_roles=role_count(text), text=text)
    incomplete = measured["incomplete"] + drift["incomplete"]
    scores = {**measured["scores"], **drift["scores"]}
    return {
        **base,
        "status": "incomplete" if incomplete else "analyzed",
        "wav": rel,
        "input": fingerprint,
        "scores": scores,
        "segments": measured["segments"],
        "units": measured["units"],
        "windows": drift["windows"],
        "not_evaluated": measured["not_evaluated"] + drift["not_evaluated"],
        "incomplete": incomplete,
    }


def _ran(record: dict, check: str) -> bool:
    return record.get("status") in ("analyzed", "incomplete") and not any(
        item["check"] == check for item in [*record.get("not_evaluated", []), *record.get("incomplete", [])]
    )


def _rate(hit: int, den: int) -> dict:
    return {"hit": hit, "den": den, "rate": (hit / den) if den else None}


def _applies(record: dict, rule_name: str, thresholds: Thresholds) -> bool:
    """规则这条样本判得了吗（语种门槛关着、分数缺失都是判不了）。label() 用同一个判断，分母和标签不会对不上。"""
    rule = RULE_BY_NAME[rule_name]
    return rule.applies is None or bool(rule.applies(record["scores"], thresholds))


def _block(records: list[dict], thresholds: Thresholds) -> dict:
    labelled = {id(r): {item["name"]: item["tier"] for item in label(r["scores"], thresholds)} for r in records}
    speaker = [r for r in records if _ran(r, "speaker") and _applies(r, "speaker_mix", thresholds)]
    drift = [r for r in records if _ran(r, "drift") and _applies(r, "voice_drift", thresholds)]
    voice = [r for r in records if _ran(r, "voice") and _applies(r, "voice_mismatch", thresholds)]
    units_n = sum(int(r["scores"].get("spk_units_n", 0)) for r in speaker)
    units_ok = sum(int(r["scores"].get("spk_units_correct", 0)) for r in speaker)
    segs_n = sum(int(r["scores"].get("spk_seg_n", 0)) for r in speaker)
    segs_ok = sum(int(r["scores"].get("spk_seg_correct", 0)) for r in speaker)
    own = [r["scores"]["spk_own_sim_mean"] for r in speaker if "spk_own_sim_mean" in r["scores"]]
    gaps = [r["scores"]["drift_gap"] for r in drift if "drift_gap" in r["scores"]]
    return {
        "n_requests": len(records),
        "n_analyzed": sum(1 for r in records if r["status"] == "analyzed"),
        "n_incomplete": sum(1 for r in records if r["status"] == "incomplete"),
        "n_not_generated": sum(1 for r in records if r["status"] == "not_generated"),
        "n_speaker_ran": len(speaker),
        "n_speaker_not_evaluated": sum(1 for r in records if any(i["check"] == "speaker" for i in r["not_evaluated"])),
        "n_speaker_incomplete": sum(1 for r in records if any(i["check"] == "speaker" for i in r["incomplete"])),
        "n_attribution_not_run": sum(
            1 for r in records if any(i["check"] == CHECK_ATTRIBUTION for i in r["not_evaluated"])
        ),
        "n_role_too_short": sum(
            1 for r in records if any(i["reason"].endswith(ROLE_SHORT_TAIL) for i in r["incomplete"])
        ),
        "n_short_unjudged_segments": sum(int(r["scores"].get("spk_n_short_unjudged", 0)) for r in speaker),
        "n_short_grouped_segments": sum(int(r["scores"].get("spk_n_grouped", 0)) for r in speaker),
        "n_margin_only_probes": sum(int(r["scores"].get("spk_n_margin_only", 0)) for r in speaker),
        "attribution_accuracy": _rate(units_ok, units_n),  # 角色级：同一角色的段先拼起来算一次
        "segment_accuracy": _rate(segs_ok, segs_n),
        "own_sim_mean": (sum(own) / len(own)) if own else None,
        "speaker_mix_flagged": _rate(sum(1 for r in speaker if "speaker_mix" in labelled[id(r)]), len(speaker)),
        "speaker_mix_hard": _rate(
            sum(1 for r in speaker if labelled[id(r)].get("speaker_mix") == "hard"), len(speaker)
        ),
        "n_drift_ran": len(drift),
        "drift_flagged": _rate(sum(1 for r in drift if "voice_drift" in labelled[id(r)]), len(drift)),
        "drift_gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
        "n_voice_ran": len(voice),
        "voice_mismatch_flagged": _rate(sum(1 for r in voice if "voice_mismatch" in labelled[id(r)]), len(voice)),
    }


def _summarize(records: list[dict], thresholds: Thresholds) -> dict:
    by: dict[str, dict] = {}
    for key in GROUP_KEYS:
        values = sorted({r["group"][key] for r in records})
        by[key] = {v: _block([r for r in records if r["group"][key] == v], thresholds) for v in values}
    return {
        "run_dir": None,
        "analyzer": SPEAKER_VERSION,
        "thresholds": asdict(thresholds),
        "overall": _block(records, thresholds),
        "by": by,
    }


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.speaker", description="多角色归属与单角色漂移（SIM）")
    parser.add_argument("run_dir")
    parser.add_argument("--thresholds", help="阈值 JSON，只写要改的键")
    parser.add_argument("--threads", type=int, default=8, help="CPU 线程数（1–8）")
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 8:
        print("error: --threads must be 1..8", file=sys.stderr)
        return 2

    run = RunDir(args.run_dir)
    if not run.requests_path.is_file():
        print(f"error: no requests.jsonl under {run.path}", file=sys.stderr)
        return 2
    try:
        thresholds = load_thresholds(args.thresholds)
    except (OSError, ValueError) as exc:
        print(f"error: bad thresholds: {exc}", file=sys.stderr)
        return 2

    requests = {row["id"]: row for row in run.read_requests()}
    results = run.latest_results()
    cer_rows = _latest_by_id(read_jsonl(run.scores_dir / "cer.jsonl"))
    out_path = run.scores_dir / SPEAKER_JSONL
    prior = _latest_by_id(read_jsonl(out_path))
    holder = {"embedder": None, "threads": args.threads}

    records = []
    for rid, req in requests.items():
        record = _analyze_one(run, req, results.get(rid), cer_rows.get(rid), prior.get(rid), holder)
        records.append(record)
        append_jsonl(out_path, record)  # 逐条落盘：中途被杀掉，下次跑从这里续
    _write_jsonl_atomic(out_path, records)
    summary = _summarize(records, thresholds)
    summary["run_dir"] = run.path.as_posix()
    write_json_atomic(run.path / SUMMARY_JSON, summary)
    overall = summary["overall"]
    rate = overall["attribution_accuracy"]
    print(
        f"analyzed {overall['n_analyzed']} of {overall['n_requests']}; incomplete {overall['n_incomplete']}; "
        f"not generated {overall['n_not_generated']}; attribution {rate['hit']}/{rate['den']}; "
        f"speaker_mix flagged {overall['speaker_mix_flagged']['hit']}/{overall['speaker_mix_flagged']['den']}; "
        f"drift flagged {overall['drift_flagged']['hit']}/{overall['drift_flagged']['den']}"
    )
    return 0

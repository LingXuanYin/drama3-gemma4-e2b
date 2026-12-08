"""打分端：运行目录 → scores/{cer,sim,utmos}.jsonl 和 summary.json。

  python -m d3eval.score <run_dir> [--metrics cer,sim,utmos] [--limit N] [--device cpu|cuda] [--threads 1..8]
                                  [--gpu-uuid UUID] [--lock-held LINE] [--lock-timeout SECONDS]

分母沿用生成端（generate.py）：n_total 是 requests.jsonl 的全部 id。每个 id 以 results.jsonl 的最后一行为准，
status 为 ok 且 wav 在盘上才算 n_ok；其余（status=error、没有结果行、wav 缺失）计入 n_failed，并逐条打印原因。

音频按帧数和能否读出分开处理（只读文件头，不解码）：
- 0 帧，或短于 0.1 s（MIN_SCORABLE_SECONDS；教师一开头就 EOS 时是 0 帧）：空音频。CER 按识别结果为空记全删（cer=1.0）。
  SIM、UTMOS 不打分，计入 skipped 的 sim_empty_audio / utmos_empty_audio，同时 n_empty_audio 计数。
- 读不出来（损坏、截断、不是音频）：三个指标都不打分，计入 n_unreadable_audio。生成本身是成功的，所以不算 n_failed。
- 参考音频：没有、不在盘上、0 帧、读不出来，分别计入 sim_no_reference、sim_reference_missing、sim_reference_empty、
  sim_reference_unreadable。
CER 的参考文本先去掉 <|...|> 和 [...] 标签（不是要念的字），圆括号里的内容照常念，保留。

续跑按指纹：每条分数行记下 wav 与参考音频的大小和 sha256、cer_text、SCORING_VERSION。任一不符就重打；旧行留在文件里，
同一 id 以最后一行为准。summary 只收指纹相符、当前可打分的行。开跑前先删掉旧的 summary.json，中途出错就不会留下过期汇总。
三个模型逐个加载，打完立即释放。

summary 的分母：cer_mean、sim_mean、utmos_mean 只除以已打分的条数（*_n），没有分数的请求数写在 *_missing。
sim、utmos 的 *_missing 包括 --limit 没轮到的。
cer_mean_failed_as_100 的分母是已打分的条数加上生成失败、缺 wav、读不出（各按 100% 计，条数在 cer_failed_as_100_failures）。
归一化后参考为空的（先于其余判断，不论生成如何），以及 --limit 没轮到的（能读、参考非空、又没有旧分），从分母里去掉，
各自计在 cer_failed_as_100_excluded_empty_reference 和 cer_failed_as_100_excluded_not_reached。没请求 cer 时这些字段为 null。

设备：cpu 时入口在 import torch 之前把 CUDA_VISIBLE_DEVICES 设成 -1，任何卡都不可见。cuda 时卡默认 A100（--gpu-uuid 或环境变量
D3_GPU_UUID 换卡，表外的 UUID 退出码 2）：先按这张卡的锁排队（不抢；超时退出码 4；调用方自己持着锁时用 --lock-held <它写下的那一整行>），
再把 CUDA_VISIBLE_DEVICES 钉成它（调用方设了别的值就拒绝），再核对卡在、名字对、空闲显存够；所选卡不可用退出码 5，什么都不写。
任何路径都不静默退回 CPU。
退出码：0 全部打分；1 有没打全的；2 用法错误；4 GPU 锁；5 所选卡开跑前不可用（什么都没写）；6 设备在运行中出错（已写的行保留，没有汇总）。
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from d3eval import gpu
from d3eval.audio import UnreadableAudio, is_empty_audio
from d3eval.cer import load_paraformer, normalize_reference
from d3eval.gpu_errors import describe_error, is_device_error
from d3eval.fetch import apply_direct_env, sha256_file
from d3eval.paths import Layout, layout
from d3eval.runfiles import RunDir, append_jsonl, read_jsonl, write_json_atomic
from d3eval.sim import load_official_sim
from d3eval.utmos import load_utmos

METRICS = ("cer", "sim", "utmos")
MAX_THREADS = 8
MAX_FAILURE_LINES = 50
# 打分规则、模型或它的预处理一改就加一：旧分数行的版本对不上，就整条重打。
SCORING_VERSION = "1"

# 音频状态（_audio_state）：ok 可以打分；empty 是 0 帧，只有 CER 能记（全删）；unreadable 读不出来，三个指标都不打分。
# 参考音频另有两种：none 没有参考，missing 文件不在。
OK, EMPTY, UNREADABLE, MISSING, NO_PROMPT = "ok", "empty", "unreadable", "missing", "none"
# 跳过原因（按条目 × 指标计数）。unreadable_audio 按条目计数，单独放在 n_unreadable_audio 里。
SKIP_REASONS = (
    "cer_empty_reference",
    "sim_no_reference",
    "sim_reference_missing",
    "sim_reference_empty",
    "sim_reference_unreadable",
    "sim_empty_audio",
    "utmos_empty_audio",
)
UNREADABLE_REASON = "unreadable_audio"

Loader = Callable[[], Any]


@dataclass(frozen=True)
class Item:
    """一条 status=ok、wav 在盘上的生成结果，和它的打分输入。"""

    id: str
    wav: Path
    cer_text: str | None
    prompt: Path | None  # 第一条参考音频；没有参考就是 None
    audio: str  # ok | empty | unreadable
    prompt_state: str  # none | missing | ok | empty | unreadable
    wav_fp: dict[str, Any]  # {"size", "sha256"}
    prompt_fp: dict[str, Any] | None  # 参考音频在盘上才有


def _canonical(names: list[str]) -> tuple[str, ...]:
    if not names:
        raise ValueError("no metrics given")
    unknown = sorted(set(names) - set(METRICS))
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; choose from {list(METRICS)}")
    return tuple(m for m in METRICS if m in names)


def _audio_state(path: Path) -> str:
    """wav 的状态（只读文件头）：missing | empty（0 帧，或短于 MIN_SCORABLE_SECONDS）| unreadable | ok。"""
    if not path.is_file():
        return MISSING
    try:
        return EMPTY if is_empty_audio(path) else OK
    except UnreadableAudio:
        return UNREADABLE


def _fingerprint(path: Path, cache: dict[Path, dict[str, Any]]) -> dict[str, Any]:
    """大小和 sha256。同一个文件在一次运行里只读一遍。"""
    if path not in cache:
        cache[path] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return cache[path]


def _plan(rd: RunDir) -> tuple[list[dict], list[Item], list[tuple[str, str]]]:
    requests = rd.read_requests()
    latest = rd.latest_results()
    fingerprints: dict[Path, dict[str, Any]] = {}
    items: list[Item] = []
    failures: list[tuple[str, str]] = []
    for req in requests:
        uid = req["id"]
        row = latest.get(uid)
        wav_rel = row.get("wav") if row else None
        if row is None:
            failures.append((uid, "no result line (not generated)"))
        elif row.get("status") != "ok":
            failures.append((uid, f"error ({row.get('error_kind')}): {row.get('error')}"))
        elif not wav_rel or not (rd.path / wav_rel).is_file():
            failures.append((uid, f"wav missing: {rd.path / (wav_rel or '')}"))
        else:
            wav = rd.path / wav_rel
            refs = req.get("references") or []
            prompt = Path(refs[0]["audio_path"]) if refs else None
            items.append(
                Item(
                    id=uid,
                    wav=wav,
                    cer_text=(req.get("meta") or {}).get("cer_text"),
                    prompt=prompt,
                    audio=_audio_state(wav),
                    prompt_state=NO_PROMPT if prompt is None else _audio_state(prompt),
                    wav_fp=_fingerprint(wav, fingerprints),
                    prompt_fp=None if prompt is None or not prompt.is_file() else _fingerprint(prompt, fingerprints),
                )
            )
    return requests, items, failures


def _skip_reason(metric: str, item: Item) -> str | None:
    """这一条这个指标不打分的原因；None 表示要打分。"""
    if item.audio == UNREADABLE:
        return UNREADABLE_REASON
    if metric == "cer":
        # 空音频照常打分（识别结果为空，全删）；只有参考文本本身是空的才跳过
        return None if normalize_reference(item.cer_text or "").strip() else "cer_empty_reference"
    if item.audio == EMPTY:
        return f"{metric}_empty_audio"
    if metric == "utmos":
        return None
    return {
        NO_PROMPT: "sim_no_reference",
        MISSING: "sim_reference_missing",
        EMPTY: "sim_reference_empty",
        UNREADABLE: "sim_reference_unreadable",
    }.get(item.prompt_state)


def _skip_counts(items: list[Item], metrics: tuple[str, ...]) -> dict[str, int]:
    """每个跳过原因的条数（按条目 × 指标）。unreadable_audio 不在这里，它按条目计数。"""
    counts = dict.fromkeys(SKIP_REASONS, 0)
    for item in items:
        for metric in metrics:
            reason = _skip_reason(metric, item)
            if reason is not None and reason != UNREADABLE_REASON:
                counts[reason] += 1
    return counts


def _item_input(item: Item) -> dict[str, Any]:
    """分数行要记下的输入。换了其中任何一样，这条分数就不再沿用。"""
    return {"wav": item.wav_fp, "prompt": item.prompt_fp, "cer_text": item.cer_text}


def _is_current(row: dict | None, item: Item) -> bool:
    """分数行的版本和输入，和现在这一条的完全相同。"""
    return row is not None and row.get("scoring_version") == SCORING_VERSION and row.get("input") == _item_input(item)


def _latest_by_id(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        latest[row["id"]] = row
    return latest


def _score_one(metric: str, scorer: Any, item: Item) -> dict[str, Any]:
    if metric == "cer":
        return dict(scorer.score(item.wav, item.cer_text))
    if metric == "sim":
        return {"sim": float(scorer.score(item.wav, item.prompt))}
    return {"utmos": float(scorer.score(item.wav))}


def _release_memory() -> float | None:
    """释放当前模型占的显存。返回释放前这段时间的 CUDA 峰值（MiB）；没用过 CUDA 就是 None。"""
    gc.collect()
    torch = sys.modules.get("torch")  # never import torch here: _prepare_process must run first
    if torch is None or not torch.cuda.is_initialized():
        return None
    peak = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    return round(peak, 1)


def _current_values(rd: RunDir, items: list[Item], metric: str) -> dict[str, Any]:
    """指纹相符、当前可打分的分数：uid → 值。"""
    rows = _latest_by_id(rd.scores_dir / f"{metric}.jsonl")
    values: dict[str, Any] = {}
    for item in items:
        row = rows.get(item.id)
        if _is_current(row, item) and _skip_reason(metric, item) is None and metric in row:
            values[item.id] = row[metric]
    return values


def _mean(values: list[float], scale: float, digits: int) -> float | None:
    return round(math.fsum(values) / len(values) * scale, digits) if values else None


# 只在请求了 cer 时才有的字段：没请求就是 null，不是 0，也不是 100
CER_EXTRA_KEYS = (
    "cer_n_over_50pct",
    "cer_mean_failed_as_100",
    "cer_mean_failed_as_100_n",
    "cer_failed_as_100_failures",
    "cer_failed_as_100_excluded_empty_reference",
    "cer_failed_as_100_excluded_not_reached",
)


def _stats(name: str, vals: list[float], n_total: int, scale: float, digits: int, asked: bool) -> dict[str, Any]:
    """name_mean、name_n、name_missing。没请求这个指标，三个都是 None。"""
    if not asked:
        return {f"{name}_mean": None, f"{name}_n": None, f"{name}_missing": None}
    return {
        f"{name}_mean": _mean(vals, scale, digits),
        f"{name}_n": len(vals),
        f"{name}_missing": n_total - len(vals),
    }


def _cer_extras(
    requests: list[dict],
    items: list[Item],
    failures: list[tuple[str, str]],
    cer_values: dict[str, float],
    asked: bool,
) -> dict[str, Any]:
    """cer_mean_failed_as_100 的分母，以及被排除在分母之外的各类计数。

    分母 = 已打分的条数 + 生成失败、缺 wav、读不出（各按 1.0 计）。
    排除（各自计数，不进分母）：归一化后参考为空的，先于其余判断，不论生成如何；
    --limit 没轮到的（能读、参考非空、又没有旧分）。
    """
    if not asked:
        return dict.fromkeys(CER_EXTRA_KEYS)
    ok_by_id = {item.id: item for item in items}
    failed_ids = {uid for uid, _ in failures}
    denominator: list[float] = []
    counted_as_100 = 0
    left_out = {"empty_reference": 0, "not_reached": 0}
    for req in requests:
        uid = req["id"]
        if not normalize_reference((req.get("meta") or {}).get("cer_text") or "").strip():
            left_out["empty_reference"] += 1
        elif uid in failed_ids or (uid in ok_by_id and ok_by_id[uid].audio == UNREADABLE):
            denominator.append(1.0)
            counted_as_100 += 1
        elif uid in cer_values:
            denominator.append(cer_values[uid])
        else:
            left_out["not_reached"] += 1
    return {
        "cer_n_over_50pct": sum(1 for v in cer_values.values() if v > 0.5),  # 严格大于，同 average_wer.py
        "cer_mean_failed_as_100": _mean(denominator, 100, 3),
        "cer_mean_failed_as_100_n": len(denominator),
        "cer_failed_as_100_failures": counted_as_100,
        "cer_failed_as_100_excluded_empty_reference": left_out["empty_reference"],
        "cer_failed_as_100_excluded_not_reached": left_out["not_reached"],
    }


def _summary(
    rd: RunDir,
    items: list[Item],
    requests: list[dict],
    failures: list[tuple[str, str]],
    metrics: tuple[str, ...],
    limit: int | None,
    scoring_info: Mapping[str, Any] | None,
    peak_cuda_mb: Mapping[str, float],
) -> dict[str, Any]:
    n_total = len(requests)
    values = {metric: _current_values(rd, items, metric) for metric in METRICS}
    summary: dict[str, Any] = {
        "scoring_version": SCORING_VERSION,
        "n_total": n_total,
        "n_ok": len(items),
        "n_failed": n_total - len(items),
        "n_empty_audio": sum(1 for item in items if item.audio == EMPTY),
        "n_unreadable_audio": sum(1 for item in items if item.audio == UNREADABLE),
        "n_scored": {m: len(values[m]) for m in METRICS},
        "n_items_scored": sum(1 for item in items if all(item.id in values[m] for m in metrics)),
        "metrics": list(metrics),
        "skipped": _skip_counts(items, metrics),
    }
    # 均值只除以已打分条数（*_n）；没有分数的请求数写在 *_missing
    summary.update(_stats("cer", list(values["cer"].values()), n_total, 100, 3, "cer" in metrics))
    summary.update(_stats("sim", list(values["sim"].values()), n_total, 1, 3, "sim" in metrics))
    summary.update(_stats("utmos", list(values["utmos"].values()), n_total, 1, 3, "utmos" in metrics))
    summary.update(_cer_extras(requests, items, failures, values["cer"], "cer" in metrics))
    summary.update(
        {
            "limit": limit,
            "scoring": dict(scoring_info or {}),
            "peak_cuda_mb": dict(peak_cuda_mb),  # 每个模型释放前的 CUDA 峰值；CPU 运行为空
        }
    )
    return summary


def _scored_line(summary: dict[str, Any]) -> str:
    skipped = ", ".join(f"{k}={v}" for k, v in summary["skipped"].items() if v) or "none"
    return (
        f"scored {summary['n_items_scored']} / total {summary['n_total']} "
        f"(ok {summary['n_ok']}, failed {summary['n_failed']}, "
        f"empty audio {summary['n_empty_audio']}, unreadable audio {summary['n_unreadable_audio']}, "
        f"skipped: {skipped})"
    )


def score_run(
    run_dir: str | os.PathLike,
    metrics: tuple[str, ...] | list[str] = METRICS,
    *,
    loaders: Mapping[str, Loader],
    limit: int | None = None,
    out: Callable[[str], None] = print,
    scoring_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """给运行目录里的 ok 条目打分（按指纹续跑），写 scores/*.jsonl 和 summary.json，返回 summary。

    loaders[metric]() 返回一个打分对象：cer 的 score(wav, cer_text) -> dict，sim 的 score(wav, prompt) -> float，
    utmos 的 score(wav) -> float；三者都有 close()。limit 只限制这次打分的条数：没轮到的条目（能读、参考非空、又没有旧分）
    会从 cer_mean_failed_as_100 的分母里去掉，计在 cer_failed_as_100_excluded_not_reached。
    """
    wanted = _canonical(list(metrics))
    rd = RunDir(run_dir)
    rd.summary_path.unlink(missing_ok=True)  # 先删旧汇总：这次中途出错，不能留下过期的
    requests, items, failures = _plan(rd)
    if "cer" in wanted:
        missing = [item.id for item in items if item.cer_text is None]
        if missing:
            raise ValueError(f"requests.jsonl has no meta.cer_text for {len(missing)} ok id(s), e.g. {missing[:3]}")

    out(f"run {rd.path}: total {len(requests)}, ok {len(items)}, failed {len(failures)}")
    for uid, reason in failures[:MAX_FAILURE_LINES]:
        out(f"  failed {uid}: {reason}")
    if len(failures) > MAX_FAILURE_LINES:
        out(f"  ... {len(failures) - MAX_FAILURE_LINES} more failures not shown")
    for item in [i for i in items if i.audio == UNREADABLE][:MAX_FAILURE_LINES]:
        out(f"  unreadable audio {item.id}: {item.wav} (no metric scores it)")
    for item in [i for i in items if i.audio == EMPTY][:MAX_FAILURE_LINES]:
        out(f"  empty audio {item.id}: {item.wav} (CER counts it as all deletions; SIM and UTMOS skip it)")

    work = items if limit is None else items[:limit]
    peak_cuda_mb: dict[str, float] = {}
    for metric in wanted:
        path = rd.scores_dir / f"{metric}.jsonl"
        rows = _latest_by_id(path)
        current = [item for item in work if _is_current(rows.get(item.id), item)]
        pending = [
            item for item in work
            if not _is_current(rows.get(item.id), item) and _skip_reason(metric, item) is None
        ]
        if not pending:
            out(f"[{metric}] nothing to score ({len(current)} current on disk)")
            continue
        started = time.perf_counter()
        scorer = loaders[metric]()
        if metric == "sim" and hasattr(scorer, "prefetch"):  # CachedSim：按打分顺序后台预读音频
            scorer.prefetch([(item.wav, item.prompt) for item in pending])
        try:
            if metric == "cer" and getattr(scorer, "can_batch", False):
                for start in range(0, len(pending), 64):
                    chunk = pending[start : start + 64]
                    t0 = time.perf_counter()
                    try:
                        batch_fields = scorer.score_batch([(item.wav, item.cer_text) for item in chunk])
                        per_s = round((time.perf_counter() - t0) / max(len(chunk), 1), 4)
                        for item, fields in zip(chunk, batch_fields):
                            append_jsonl(path, {
                                "id": item.id,
                                **fields,
                                "elapsed_s": per_s,
                                "scoring_version": SCORING_VERSION,
                                "input": _item_input(item),
                            })
                    except Exception:
                        for item in chunk:
                            t1 = time.perf_counter()
                            fields = _score_one(metric, scorer, item)
                            append_jsonl(path, {
                                "id": item.id,
                                **fields,
                                "elapsed_s": round(time.perf_counter() - t1, 4),
                                "scoring_version": SCORING_VERSION,
                                "input": _item_input(item),
                            })
            else:
                for item in pending:
                    t0 = time.perf_counter()
                    fields = _score_one(metric, scorer, item)
                    append_jsonl(path, {
                        "id": item.id,
                        **fields,
                        "elapsed_s": round(time.perf_counter() - t0, 4),
                        "scoring_version": SCORING_VERSION,
                        "input": _item_input(item),
                    })
        finally:
            scorer.close()
            scorer = None
            peak = _release_memory()
            if peak is not None:
                peak_cuda_mb[metric] = peak
        out(f"[{metric}] scored {len(pending)} new ({len(current)} current on disk) in {time.perf_counter() - started:.1f} s")

    summary = _summary(rd, items, requests, failures, wanted, limit, scoring_info, peak_cuda_mb)
    write_json_atomic(rd.summary_path, summary)
    out(_scored_line(summary))
    return summary


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _threads(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_THREADS:
        raise argparse.ArgumentTypeError(f"must be between 1 and {MAX_THREADS}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m d3eval.score", description="Score a run directory: CER, SIM, UTMOS.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--metrics", default=",".join(METRICS), help="comma-separated subset of cer,sim,utmos")
    parser.add_argument("--limit", type=_positive_int, default=None, help="score only the first N ok items")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--gpu-uuid",
        metavar="UUID",
        help=f"--device cuda 用哪张卡，默认 A100（{gpu.A100_UUID}）；也可用环境变量 {gpu.GPU_UUID_ENV}；表外的 UUID 退出码 2",
    )
    parser.add_argument(
        "--lock-held",
        metavar="LINE",
        help="调用方自己持着这张卡的锁（LINE 是它写下的那一整行）：只核对锁文件内容和 LINE 整行相同，不取、不删；对不上退出码 4（只和 --device cuda 一起用）",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=gpu.DEFAULT_TIMEOUT_S,
        metavar="SECONDS",
        help="等这张卡的锁的最长秒数，默认 3600（60 分钟）；超时退出码 4，什么都不写",
    )
    parser.add_argument("--threads", type=_threads, default=MAX_THREADS, help=f"1..{MAX_THREADS} (default {MAX_THREADS})")
    return parser


def _prepare_process(device: str, threads: int) -> None:
    """import torch 之前做完：清代理并设 NO_PROXY=*，缓存和临时目录指到 O:，s3prl 的 HOME，设备和线程数。"""
    lay = layout()
    apply_direct_env()  # ModelScope、torch.hub 都不许走代理；NO_PROXY=* 让库不回落到注册表里的代理
    os.environ.update(lay.sim_env())  # 包含 cache_env；HOME/USERPROFILE 给 s3prl 用
    if device == "cpu":
        # 不能设成空串：Windows 上给环境变量赋空串会把它删掉，CUDA 就又看得到所有卡了。"-1" 没有任何卡。
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)


def default_loaders(
    device: str, threads: int, lay: Layout | None = None, log: Callable[[str], None] = print
) -> dict[str, Loader]:
    lay = lay or layout()
    torch_device = "cuda:0" if device == "cuda" else "cpu"
    return {
        "cer": lambda: load_paraformer(torch_device, threads, log),
        "sim": lambda: load_official_sim(lay, torch_device, threads, log),
        "utmos": lambda: load_utmos(lay.utmos_jit, torch_device, threads, log),
    }


EXIT_LOCK = 4  # 这张卡的锁等不到、被别人持有、--lock-held 对不上、持有者已不在：什么都没写
EXIT_GPU = 5  # 所选卡开跑前就不可用（看不到、名字对不上、掉卡、显存不够）：什么都没写
EXIT_DEVICE = 6  # 设备在运行中出错（CUDA 错误、显存不够、掉卡）：已写的行保留（每行都是完整的分数），没有汇总


def _probe_card(card: gpu.GpuDevice, need_bytes: int) -> None:
    """pin 之后才 import torch，核对卡在、名字对、空闲显存够。不对就抛 GpuError。"""
    try:
        import torch
    except ImportError as exc:
        raise gpu.GpuError(f"device cuda: torch is not importable: {exc}") from exc
    gpu.check_card(torch, card, need_bytes)


def _lock_line(args, card: gpu.GpuDevice) -> str:
    return gpu.lock_line("score", f"{args.run_dir.as_posix()} --metrics {args.metrics}", card, eta="未估计")


def _score(args, metrics, loaders: Mapping[str, Loader], out: Callable[[str], None]) -> int:
    summary = score_run(
        args.run_dir,
        metrics,
        loaders=loaders,
        limit=args.limit,
        out=out,
        scoring_info={"device": args.device, "threads": args.threads},
    )
    return 0 if summary["n_items_scored"] == summary["n_total"] else 1


def main(
    argv: list[str] | None = None,
    *,
    loaders: Mapping[str, Loader] | None = None,
    out: Callable[[str], None] = print,
    gpu_probe: Callable[[gpu.GpuDevice, int], None] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        metrics = _canonical([m.strip() for m in args.metrics.split(",") if m.strip()])
    except ValueError as exc:
        parser.error(str(exc))
    if args.device == "cpu" and (args.gpu_uuid is not None or args.lock_held is not None):
        parser.error("--gpu-uuid and --lock-held only apply to --device cuda")
    if args.lock_held is not None and not args.lock_held.strip():
        parser.error("--lock-held needs the whole line the caller wrote; an empty value is refused")
    if args.gpu_uuid is not None and not args.gpu_uuid.strip():
        parser.error("--gpu-uuid is empty; give the card's UUID or leave the option out")
    card = None
    if args.device == "cuda":
        try:
            card = gpu.resolve(args.gpu_uuid)
        except gpu.UnknownGpu as exc:
            parser.error(str(exc))
    if not (args.run_dir / "run.json").is_file():
        out(f"not a run directory (no run.json): {args.run_dir}")
        return 2
    if loaders is None:
        _prepare_process(args.device, args.threads)  # 在 import torch 之前：代理、缓存目录、线程数
    if card is None:
        if loaders is None:
            loaders = default_loaders("cpu", args.threads, log=out)
        return _score(args, metrics, loaders, out)
    # cuda：先排队拿这张卡的锁（不抢），再钉住 CUDA_VISIBLE_DEVICES，再核对卡，最后才加载模型。出了 with 就放掉自己写的那一行
    try:
        with gpu.device_lock(
            card,
            _lock_line(args, card),
            timeout_s=args.lock_timeout,
            lock_held=args.lock_held,
            log=out,
        ):
            gpu.pin_visible(card)
            (gpu_probe or _probe_card)(card, gpu.metric_need_bytes(metrics))
            if loaders is None:
                loaders = default_loaders("cuda", args.threads, log=out)
            try:
                return _score(args, metrics, loaders, out)
            except Exception as exc:  # 运行中的设备错误：已写的行保留，没有汇总（开跑前已删旧的），退出码 6
                if not is_device_error(exc):
                    raise
                out(f"error: the device failed during scoring, no summary was written: {describe_error(exc)}")
                return EXIT_DEVICE
    except (gpu.LockTimeout, gpu.LockStale, gpu.LockMismatch) as exc:
        out(f"error: {exc}")
        return EXIT_LOCK
    except gpu.GpuError as exc:
        out(f"error: {exc}; nothing was written")
        return EXIT_GPU


if __name__ == "__main__":
    raise SystemExit(main())

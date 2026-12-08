"""请求 → 运行目录。可续跑，失败留在 results.jsonl 里并计数。

每次运行的顺序：
1. 检查输入：id 不重复；每条的 sampling / dataset 与参数一致（否则运行目录会记错设置）。
2. 拿运行目录的独占锁（run.lock）。
3. 读 run.json：backend / backend_url / model_tag / dataset / sampling 任一不同就拒绝；
   已存的请求行逐条比对，同一 id 内容不同就拒绝。
4. 算要跑的条目：没有结果行的、最后一行是 not_started 或 local_io 的；--retry-errors 时所有非 ok 的。
5. 有要跑的才查后端就绪（check_ready）：返回的模型身份记进 run.json；续跑时身份不同就拒绝。
   不就绪直接抛 BackendNotReadyError，什么都不写。
6. 先写 run.json（新目录），再追加新的请求行。
7. 执行。按并发数逐条提交（不一次性全部提交），只有主线程写 results.jsonl。
   连续 ERROR_STREAK_LIMIT 条失败（任何 error_kind）就停止提交，剩下的没有结果行。
   单行写失败短暂重试；仍失败或有其他异常时，停止提交，在途的等它们返回并尽量写下，再抛出。
8. 释放锁（正常结束和异常都释放）。

n_failed = 计划里的 id 数 - 最后一行是 ok 的 id 数，所以没跑到的也算在内。
attempts 是这个 id 累计发出去的请求次数（续跑时在上一次的基础上累加）。
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from d3eval.runfiles import RunDir, RunLock, request_row
from d3eval.tts import EvalItem, SamplingParams, Synthesizer, wav_info

_WRITE_RETRY_DELAYS_S = (0.1, 0.3)  # 写文件或写一行结果失败时，两次短暂重试之前的等待
_RUN_KEYS = ("backend", "backend_url", "model_tag", "dataset", "sampling")
ERROR_STREAK_LIMIT = 5  # 连续这么多条失败就停下整次运行：多半是后端或本机坏了，不是单条的问题
_RERUN_KINDS = frozenset({"not_started", "local_io"})  # 续跑时默认会重跑的错误类型


class RunMismatchError(RuntimeError):
    """续跑时的设置，或已存的请求，和这次的不一致。"""


@dataclass(frozen=True)
class GenerateCounts:
    n_total: int
    n_ok: int
    n_failed: int
    failures: tuple[tuple[str, str], ...]  # (id, 原因)；没跑到的原因是 "not attempted"
    stopped: str | None = None  # 熔断等原因导致提前停止时的说明；正常跑完是 None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _canonical(obj: Any) -> Any:
    """和 JSON 文件里读出来的形状一致（比较前用）。"""
    return json.loads(json.dumps(obj, ensure_ascii=False))


def _error_row(
    item_id: str,
    elapsed_s: float | None,
    exc: BaseException,
    *,
    attempts: int,
    error_kind: str | None = None,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "status": "error",
        "wav": None,
        "finish_reason": None,
        "completion_tokens": None,
        "sample_rate": None,
        "duration_s": None,
        "elapsed_s": elapsed_s,
        "error_kind": error_kind or getattr(exc, "error_kind", "server_or_unknown"),
        "attempts": attempts,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _with_retries(action: Callable[[], Any]) -> Any:
    """只对 OSError 短暂重试（写 wav、写结果行）；其他异常直接抛出。"""
    delays = list(_WRITE_RETRY_DELAYS_S)
    while True:
        try:
            return action()
        except OSError:
            if not delays:
                raise
            time.sleep(delays.pop(0))


def _attempt(item: EvalItem, synthesizer: Synthesizer, rd: RunDir, prior: int) -> dict[str, Any]:
    """在工作线程里跑：合成，写 wav（临时文件再替换），返回要追加到 results.jsonl 的一行。"""
    item_id = item.request.id
    started = time.monotonic()
    try:
        result = synthesizer.synthesize(item.request)
    except Exception as exc:  # 任何单条失败都要留痕，不能让整个运行崩掉
        return _error_row(
            item_id,
            round(time.monotonic() - started, 3),
            exc,
            attempts=prior + int(getattr(exc, "attempts", 1)),
        )
    elapsed = round(time.monotonic() - started, 3)
    try:
        wav_rel = _with_retries(lambda: rd.write_wav(item_id, result.wav_bytes))
    except Exception as exc:  # 生成成功了，但写不下 wav：本地 IO 问题，不是服务端的错；续跑会重新生成
        return _error_row(
            item_id,
            elapsed,
            exc,
            attempts=prior + result.attempts,
            error_kind="local_io",
        )
    try:
        duration = wav_info(result.wav_bytes)[1]
    except ValueError:
        duration = None
    return {
        "id": item_id,
        "status": "ok",
        "wav": wav_rel,
        "finish_reason": result.finish_reason,
        "completion_tokens": result.completion_tokens,
        "sample_rate": result.sample_rate,
        "duration_s": duration,
        "elapsed_s": elapsed,
        "error_kind": None,
        "attempts": prior + result.attempts,
        "error": None,
    }


def _row_from(future: Future, item: EvalItem, prior: int) -> dict[str, Any]:
    try:
        return future.result()
    except Exception as exc:  # _attempt 已经兜住 Exception，这里只防意外。KeyboardInterrupt 不记成错误：没有行，续跑会重跑
        return _error_row(item.request.id, None, exc, attempts=prior + 1)


def _write_row(rd: RunDir, row: dict[str, Any]) -> None:
    _with_retries(lambda: rd.append_result(row))


def _stop_reason(item_id: str, row: dict[str, Any]) -> str:
    detail = str(row.get("error") or "")[:200]
    return (
        f"{ERROR_STREAK_LIMIT} consecutive errors "
        f"(last: {item_id}: {row.get('error_kind')}: {detail}); the remaining items were not sent and have no result rows; "
        "fix the backend and run the same command again to resume"
    )


def _execute(
    todo: Sequence[EvalItem],
    synthesizer: Synthesizer,
    rd: RunDir,
    concurrency: int,
    prior: dict[str, int],
) -> str | None:
    """按并发数逐条提交，不一次性全部提交。返回停止原因；正常跑完为 None。

    - 同时在途的最多 concurrency 条；每完成一条并写下它的结果，才补提交下一条。
    - 连续 ERROR_STREAK_LIMIT 条失败之后不再提交；在途的等它们返回并写下。
    - 写结果失败或中断：不再提交；在途的等它们返回并尽量写下；再抛出原异常。
    """
    if not todo:
        return None
    width = max(1, concurrency)
    pool = ThreadPoolExecutor(max_workers=width)
    queue = list(todo)
    inflight: dict[Future, EvalItem] = {}
    written: set[str] = set()
    streak = 0
    stop_reason: str | None = None

    def submit_up_to_width() -> None:
        while queue and len(inflight) < width and stop_reason is None:
            item = queue.pop(0)
            future = pool.submit(_attempt, item, synthesizer, rd, prior.get(item.request.id, 0))
            inflight[future] = item

    try:
        submit_up_to_width()
        while inflight:
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for future in done:
                item = inflight[future]
                row = _row_from(future, item, prior.get(item.request.id, 0))
                _write_row(rd, row)
                written.add(item.request.id)
                del inflight[future]
                if row["status"] == "error":
                    streak += 1
                    if streak >= ERROR_STREAK_LIMIT and stop_reason is None:
                        stop_reason = _stop_reason(item.request.id, row)
                else:
                    streak = 0
            submit_up_to_width()
    except BaseException:
        # 中断、写入失败或其他异常：不再提交；还没开始的取消；在途的等它们回来，结果尽量写下；再抛出原异常
        pool.shutdown(wait=False, cancel_futures=True)
        for future, item in list(inflight.items()):
            if future.cancelled() or item.request.id in written:
                continue  # 还没开始就被取消的没有发出去：不写行，续跑会重跑它
            try:
                _write_row(rd, _row_from(future, item, prior.get(item.request.id, 0)))
                written.add(item.request.id)
            except Exception:
                continue  # 写不进去的，下次续跑会重跑（KeyboardInterrupt 不在这里吞掉：再按一次 Ctrl+C 结果就不写了）
        raise
    finally:
        pool.shutdown(wait=True)
    return stop_reason


def _needs_run(row: dict[str, Any] | None, retry_errors: bool) -> bool:
    if row is None:
        return True
    if row.get("status") == "ok":
        return False
    return retry_errors or row.get("error_kind") in _RERUN_KINDS


def run_generation(
    items: Sequence[EvalItem],
    synthesizer: Synthesizer,
    run_dir: str | Path,
    *,
    dataset: str,
    sampling: SamplingParams,
    url: str | None = None,
    model_tag: str | None = None,
    concurrency: int = 1,
    retry_errors: bool = False,
) -> GenerateCounts:
    per_id = Counter(item.request.id for item in items)
    duplicates = sorted(i for i, n in per_id.items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate request ids: {duplicates[:10]}")
    # 运行目录记的 dataset / sampling 来自参数；条目里的必须一致，否则续跑时会悄悄混进别的设置
    for item in items:
        if item.request.sampling != sampling:
            raise ValueError(
                f"item {item.request.id!r} has sampling {item.request.sampling}, this run uses {sampling}"
            )
        if item.meta.get("dataset") != dataset:
            raise ValueError(
                f"item {item.request.id!r} has dataset {item.meta.get('dataset')!r}, "
                f"this run uses {dataset!r}"
            )

    rd = RunDir(run_dir)
    expected = {
        "backend": synthesizer.name,
        "backend_url": url,
        "model_tag": model_tag,
        "dataset": dataset,
        "sampling": asdict(sampling),
    }
    with RunLock(rd.path):
        existing = rd.read_run()
        if existing is not None:
            differences = [
                f"{key}: run dir has {existing.get(key)!r}, this call has {expected[key]!r}"
                for key in _RUN_KEYS
                if existing.get(key) != expected[key]
            ]
            if differences:
                raise RunMismatchError(f"refusing to resume {rd.path}: " + "; ".join(differences))

        stored = {row["id"]: _canonical(row) for row in rd.read_requests()}
        new_rows: list[dict[str, Any]] = []
        for item in items:
            planned = _canonical(request_row(item))
            have = stored.get(item.request.id)
            if have is None:
                new_rows.append(planned)
                stored[item.request.id] = planned
            elif have != planned:
                raise RunMismatchError(
                    f"request {item.request.id!r} differs from the one already stored in "
                    f"{rd.requests_path}; use a new run dir for changed requests"
                )

        latest = rd.latest_results()
        todo = [item for item in items if _needs_run(latest.get(item.request.id), retry_errors)]
        identity: dict[str, Any] | None = None  # 没有要跑的就不去问后端，也就不比对身份
        if todo:
            check_ready = getattr(synthesizer, "check_ready", None)
            identity = (check_ready() if callable(check_ready) else None) or {}

        if existing is None:
            rd.write_run(
                {
                    **expected,
                    "backend_identity": identity or {},
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "git_commit": _git_commit(),
                }
            )
        elif identity is not None and existing.get("backend_identity", {}) != identity:
            raise RunMismatchError(
                f"refusing to resume {rd.path}: backend_identity: run dir has "
                f"{existing.get('backend_identity', {})!r}, this call has {identity!r}"
            )
        rd.append_requests(new_rows)

        prior = {
            item.request.id: int(latest.get(item.request.id, {}).get("attempts") or 0)
            for item in todo
        }
        stopped = _execute(todo, synthesizer, rd, concurrency, prior)

        planned_ids = [row["id"] for row in rd.read_requests()]
        latest = rd.latest_results()
        failures: list[tuple[str, str]] = []
        n_ok = 0
        for item_id in planned_ids:
            row = latest.get(item_id)
            if row is not None and row.get("status") == "ok":
                n_ok += 1
            elif row is not None:
                failures.append((item_id, str(row.get("error") or "error")))
            else:
                failures.append((item_id, "not attempted"))
    return GenerateCounts(
        n_total=len(planned_ids),
        n_ok=n_ok,
        n_failed=len(planned_ids) - n_ok,
        failures=tuple(failures),
        stopped=stopped,
    )

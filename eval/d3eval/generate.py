"""CLI：python -m d3eval.generate --dataset test-zh --backend teacher --model-tag v2-experts-int4 --out <run_dir>

退出码：
  0    全部成功
  1    有失败（或没跑到的）：逐条打印原因，结果也在 results.jsonl 里
  2    参数或数据错误；续跑被拒（设置或请求不同、运行目录被锁）
  3    后端没有就绪（没有写任何东西）
  130  被中断（再跑同一条命令即可续跑）
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from d3eval.datasets import DATASET_META, DatasetError, load_dataset, load_request_file
from d3eval.runfiles import RunLockedError
from d3eval.runner import RunMismatchError, run_generation
from d3eval.teacher import DEFAULT_TEACHER_URL, TeacherHTTPSynthesizer
from d3eval.tts import (
    SAMPLING_PRESETS,
    BackendNotReadyError,
    EvalItem,
    GroundTruthSynthesizer,
    SamplingParams,
)

EXIT_OK, EXIT_FAILURES, EXIT_REFUSED, EXIT_NOT_READY, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
_MAX_PRINTED_FAILURES = 50
_UNSET = object()  # 「没给这个参数」，和「给了 none」区分开


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return value


def _top_k_arg(text: str) -> int | None:
    return None if text.lower() == "none" else _positive_int(text)


def _epsilon_arg(text: str) -> float | None:
    return None if text.lower() == "none" else float(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m d3eval.generate", description="生成评测用的音频运行目录")
    p.add_argument("--dataset", choices=sorted(DATASET_META), default=None,
                   help="一个 Seed-TTS-eval 测试集（和 --requests 二选一）")
    p.add_argument("--requests", type=Path, default=None,
                   help="一个 requests.jsonl（运行目录的请求格式，请求构造器写的也是这个格式）；"
                        "和 --dataset 二选一；请求文件里的 sampling 被命令行的采样参数覆盖；只能用 teacher 后端")
    p.add_argument("--backend", required=True, choices=["teacher", "ground-truth"])
    p.add_argument("--url", default=DEFAULT_TEACHER_URL, help="教师服务地址（teacher 后端用，默认 %(default)s）")
    p.add_argument("--model-tag", default=None,
                   help="模型标签，如 v2-experts-int4；teacher 后端必填，写进 run.json，续跑时必须一致")
    p.add_argument("--out", required=True, type=Path, help="运行目录")
    p.add_argument("--data-root", type=Path, default=None,
                   help="Seed-TTS-eval 数据根目录（默认 D3EVAL_SEEDTTS_ROOT，再默认 O 盘约定路径）")
    p.add_argument("--limit", type=_positive_int, default=None, help="只取数据集前 N 条（N ≥ 1）")
    p.add_argument("--ids-file", type=Path, default=None, help="只跑这些 id（一行一个，都必须在数据集里）")
    p.add_argument("--sampling", choices=sorted(SAMPLING_PRESETS), default="report",
                   help="采样预设：report（默认，T0.7 top_p0.7 top_k30）| nocap | reference")
    p.add_argument("--temperature", type=float, default=None, help="覆盖预设")
    p.add_argument("--top-p", type=float, default=None, help="覆盖预设")
    p.add_argument("--top-k", type=_top_k_arg, default=_UNSET, help="覆盖预设；none = 不带 top_k")
    p.add_argument("--epsilon-cutoff", type=_epsilon_arg, default=_UNSET,
                   help="覆盖预设；none = 不带 epsilon_cutoff")
    p.add_argument("--max-new-tokens", type=_positive_int, default=None,
                   help="不给就用服务端默认（教师服务是 2048）")
    p.add_argument("--concurrency", type=_positive_int, default=1,
                   help="默认 1：服务一次处理一条，多开只会排队")
    p.add_argument("--retry-errors", action="store_true",
                   help="续跑时也重跑已经记过的 rejected / server_or_unknown 错误（默认只重跑没跑过的和 not_started）")
    return p


def build_sampling(args: argparse.Namespace) -> SamplingParams:
    changes = {}
    if args.temperature is not None:
        changes["temperature"] = args.temperature
    if args.top_p is not None:
        changes["top_p"] = args.top_p
    if args.top_k is not _UNSET:
        changes["top_k"] = args.top_k
    if args.epsilon_cutoff is not _UNSET:
        changes["epsilon_cutoff"] = args.epsilon_cutoff
    if args.max_new_tokens is not None:
        changes["max_new_tokens"] = args.max_new_tokens
    return replace(SAMPLING_PRESETS[args.sampling], **changes)


def select(items: list[EvalItem], limit: int | None, ids_file: Path | None) -> list[EvalItem]:
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be a positive integer, got {limit}")
    if ids_file is not None:
        wanted = [
            line.strip()
            for line in ids_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        known = {item.request.id for item in items}
        unknown = [w for w in wanted if w not in known]
        if unknown:
            raise DatasetError(f"ids not in dataset: {unknown[:10]}")
        wanted_set = set(wanted)
        items = [item for item in items if item.request.id in wanted_set]
    if limit is not None:
        items = items[:limit]
    return items


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.dataset is None) == (args.requests is None):
        parser.error("give exactly one of --dataset (a Seed-TTS-eval set) or --requests (a requests.jsonl)")
    if args.requests is not None and args.backend == "ground-truth":
        parser.error("--requests needs the teacher backend: constructed requests have no ground-truth recordings")
    if args.backend == "teacher" and not args.model_tag:
        parser.error("--model-tag is required for the teacher backend")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    sampling = build_sampling(args)
    try:
        if args.requests is not None:
            loaded = load_request_file(args.requests, sampling)
            dataset = loaded[0].meta["dataset"]  # load_request_file: one dataset label, never empty
            items = select(loaded, args.limit, args.ids_file)
        else:
            dataset = args.dataset
            items = select(
                load_dataset(args.dataset, root=args.data_root, sampling=sampling),
                args.limit,
                args.ids_file,
            )
    except (ValueError, OSError) as exc:  # 数据或参数读不进来：什么都还没写，退出码 2（DatasetError 是 ValueError）
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        if args.backend == "teacher":
            synthesizer = TeacherHTTPSynthesizer(args.url)
            url: str | None = args.url
        else:
            synthesizer = GroundTruthSynthesizer(
                {
                    item.request.id: (Path(item.meta["gt_wav"]) if item.meta["gt_wav"] else None)
                    for item in items
                }
            )
            url = None
        counts = run_generation(
            items,
            synthesizer,
            args.out,
            dataset=dataset,
            sampling=sampling,
            url=url,
            model_tag=args.model_tag,
            concurrency=args.concurrency,
            retry_errors=args.retry_errors,
        )
    except BackendNotReadyError as exc:
        print(f"error: {exc}; nothing was written", file=sys.stderr)
        return EXIT_NOT_READY
    except (DatasetError, RunMismatchError, RunLockedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        print("interrupted; finished results were kept; run the same command again to resume",
              file=sys.stderr)
        return EXIT_INTERRUPTED
    except OSError as exc:
        print(f"error: could not write the run dir: {exc}; finished results were kept; "
              "run the same command again to resume", file=sys.stderr)
        return EXIT_FAILURES

    print(f"n_total={counts.n_total} n_ok={counts.n_ok} n_failed={counts.n_failed}")
    if counts.stopped:
        print(f"stopped early: {counts.stopped}")
    for item_id, reason in counts.failures[:_MAX_PRINTED_FAILURES]:
        print(f"failed: {item_id}: {reason}")
    hidden = len(counts.failures) - _MAX_PRINTED_FAILURES
    if hidden > 0:
        print(f"... and {hidden} more failed (see results.jsonl)")
    return EXIT_OK if counts.n_failed == 0 else EXIT_FAILURES


if __name__ == "__main__":
    sys.exit(main())

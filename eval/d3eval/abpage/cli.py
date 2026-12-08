"""盲听 A/B 页的命令行。

  python -m d3eval.abpage build --a <运行目录> --b <运行目录> --out <目录> [--per-ability 10] [--worst 3] [--seed N] [--no-cer] [--force]
      [--allow-own-prev] [--include-ids id1,id2,...]
  python -m d3eval.abpage summarize <导出的 json>...

退出码：0 成功；2 输入问题（目录不对、CER 缺了、导出文件不对、某个能力整项丢光、--out 里已是另一版页面等）。
出错时不写页面，也不写音频：报告（每个能力的候选、配对、未配对原因）照样打印在标准输出，错误在标准错误。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from d3eval.abpage.page import ABILITY_LABELS, ability_order, write_page
from d3eval.abpage.select import (
    DEFAULT_PER_ABILITY,
    DEFAULT_SEED,
    DEFAULT_WORST,
    REASONS,
    AbpageError,
    Selection,
    display_labels,
    select,
)
from d3eval.abpage.summary import ExportError, summarize

EXIT_OK, EXIT_INPUT = 0, 2


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"必须是正整数：{text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"必须是正整数：{text!r}")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"必须是非负整数：{text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"必须是非负整数：{text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m d3eval.abpage", description="盲听 A/B 页：生成、汇总")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="两个运行目录配对、抽样，写出一页静态网页")
    b.add_argument("--a", required=True, type=Path, help="运行目录 A（和 --b 按请求 id 配对）")
    b.add_argument("--b", required=True, type=Path, help="运行目录 B")
    b.add_argument("--out", required=True, type=Path, help="输出目录（里面会有 index.html 和 audio/）")
    b.add_argument("--per-ability", type=_positive_int, default=DEFAULT_PER_ABILITY,
                   help="每项能力抽几条，不足就全取（默认 %(default)s）")
    b.add_argument("--worst", type=_non_negative_int, default=DEFAULT_WORST,
                   help="其中含两边任一 CER 最差的几条（默认 %(default)s）")
    b.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机抽样的种子（默认 %(default)s）")
    b.add_argument("--no-cer", action="store_true",
                   help="不用 CER：没有 scores/cer.jsonl 也能建页，但不按 CER 抽最差的条")
    b.add_argument("--force", action="store_true",
                   help="out 里已经是另一版页面时仍然覆盖（那一版的评分会看不到，先在旧页导出）")
    b.add_argument("--allow-own-prev", action="store_true",
                   help="两边各自接着自己的上一版改（Step-Audio-Edit 第 k >= 1 轮）：上一版只有音频不同也配对")
    b.add_argument("--include-ids", type=lambda s: tuple(i.strip() for i in s.split(",") if i.strip()), default=(),
                   help="逗号分隔的 id：一定抽进页面，排在各自能力组的最前面")

    s = sub.add_parser("summarize", help="汇总导出的盲听结果：按模型对、能力分列")
    s.add_argument("files", nargs="+", type=Path, help="导出的 JSON（可以多个）")
    return parser


def _inside(child: Path, parent: Path) -> bool:
    a = os.path.normcase(os.path.abspath(child))
    p = os.path.normcase(os.path.abspath(parent))
    return a == p or a.startswith(p.rstrip(os.sep) + os.sep)


def _build_report(sel: Selection) -> str:
    label_a, label_b = display_labels(sel.run_a, sel.run_b)
    lines = [
        f"--a {sel.run_a.identity}  [{label_a}]",
        f"--b {sel.run_b.identity}  [{label_b}]",
        f"配对 {sel.paired} 条（两边都生成成功，且原文、参考、上一版一致）",
        f"只在一边有请求：A 独有 {sel.only_a}，B 独有 {sel.only_b}",
        f"原文、参考或上一版不同，没有配对：{sel.mismatched} 条（补全窗口不同也算在里面）",
        f"生成失败或未生成：A {sel.not_ok_a}，B {sel.not_ok_b}",
    ]
    if sel.excluded_stage_one:
        lines.append(f"排除续写编辑的阶段一原文合成：{sel.excluded_stage_one} 条（它是普通声音克隆，不进续写编辑的抽样）")
    if not sel.use_cer:
        lines.append("未用 CER：没有按 CER 抽最差的条（--no-cer）")
    for ability in sorted(sel.abilities, key=ability_order):
        st = sel.abilities[ability]
        label = ABILITY_LABELS.get(ability, ability)
        line = f"{label}：候选 {st.candidates}，可配对 {st.paired}，抽 {st.picked} 条"
        if sel.use_cer and st.picked:
            line += f"（点名 {st.included} 条，CER 最差 {st.worst} 条，其余随机 {st.picked - st.worst - st.included} 条）"
        elif st.included:
            line += f"（点名 {st.included} 条）"
        if st.unpaired:
            reasons = "、".join(f"{reason} {st.unpaired[reason]}" for reason in REASONS if reason in st.unpaired)
            line += f"，未配对：{reasons}"
        lines.append(line)
    return "\n".join(lines)


def _build(args: argparse.Namespace) -> int:
    if args.worst > args.per_ability:
        raise AbpageError(f"--worst（{args.worst}）不能大于 --per-ability（{args.per_ability}）")
    for run in (args.a, args.b):
        if _inside(args.out, run):
            raise AbpageError(f"--out 不能放在运行目录里面：{args.out} 在 {run} 之内")
    sel = select(args.a, args.b, per_ability=args.per_ability, worst=args.worst, seed=args.seed,
                 use_cer=not args.no_cer, allow_own_prev=args.allow_own_prev, include_ids=args.include_ids)
    if sel.dropped or not sel.picked:
        print(_build_report(sel))  # 每一类为什么没配上都打出来，方便对着修输入
        if sel.dropped:
            names = "、".join(ABILITY_LABELS.get(a, a) for a in sorted(sel.dropped, key=ability_order))
            raise AbpageError(f"这些能力整项丢光，一条都没配上：{names}。没有写出页面，修好输入后再建。")
        raise AbpageError(
            f"两边没有可以配对的条目（配对 {sel.paired}，输入不同 {sel.mismatched}，"
            f"A 没成功 {sel.not_ok_a}，B 没成功 {sel.not_ok_b}）。没有写出页面。"
        )
    written = write_page(args.out, sel, force=args.force)
    print(_build_report(sel))
    print(f"写出 {written.index}：{written.items} 条，音频 {written.audio_files} 个（build {written.build_id}）")
    if written.replaced:
        print(f"覆盖了另一版页面（build {written.replaced}）：那一版里的评分在这一版看不到。")
    return EXIT_OK


def _summarize(args: argparse.Namespace) -> int:
    print(summarize(list(args.files)), end="")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            return _build(args)
        return _summarize(args)
    except (AbpageError, ExportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT

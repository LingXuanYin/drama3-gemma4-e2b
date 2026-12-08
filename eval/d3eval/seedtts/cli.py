"""CLI: python -m d3eval.seedtts <command>. Run from eval/ in the eval env.

  requests    --dataset test-zh|test-hard [--out F] [--data-root D]
              writes the zh set's requests.jsonl (default D:/drama3_data/eval/sets/seedtts-zh-full/<set>/)
  flag        RUN FLAGS_OUT
              signal checks on every request of a run dir; one row per id, written to FLAGS_OUT
  regen       --run RUN --flags FLAGS --out REQ [--round K] [--max-rounds N=1] [--seed S]
              the flagged requests of RUN; prints the batch_generate.py command for the regeneration run
  assemble    --out FINAL --take RUN FLAGS [--take RUN2 FLAGS2 ...] [--max-rounds N=1]
              the Final view: first take first, then each regeneration round in order
  report      --set NAME FIRST_RUN FIRST_FLAGS FINAL_RUN [--set ...]
              prints the First take / Final / Flagged % table (needs scores/*.jsonl in both run dirs)

§5.1 regeneration for every benchmark (agy 12-02): flag, regen and assemble read any teacher.batch_generate run
dir, so MiniMax, Ming-Freeform and Step-Audio-Edit use them as they are. Each report gives First take (the first
run dir), Final (the assembled view) and Flagged % (the `flag` summary of the first run) side by side; score both
dirs with the benchmark's own scorer (d3eval.minimax_cer, d3eval.ming_score, d3eval.stepedit_export). Step-Audio-Edit
chains on the Final view: iterk --prev-run FINAL and ptinfill --source-run FINAL (the view carries codes/ for that).

Regeneration happens elsewhere on a GPU: `regen` only writes the request file, and the generator is
`python -m teacher.batch_generate` run from the repo root (it needs --checkpoint and takes --seed). Then score
the regen run dir if wanted, and the Final view:
  python -m d3eval.score RUN2 --metrics cer,sim
  python -m d3eval.score FINAL --metrics cer,sim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from d3eval.datasets import DatasetError
from d3eval.seedtts import report
from d3eval.seedtts.flags import flag_run
from d3eval.seedtts.requests import ZH_SETS, build_requests, default_out
from d3eval.seedtts.takes import TakesError, assemble, regen_requests


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m d3eval.seedtts", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("requests", help="write a zh set's requests.jsonl")
    r.add_argument("--dataset", required=True, choices=ZH_SETS)
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--data-root", type=Path, default=None)

    f = sub.add_parser("flag", help="signal checks for every request of a run dir")
    f.add_argument("run", type=Path)
    f.add_argument("flags_out", type=Path)

    g = sub.add_parser("regen", help="write the flagged requests of a run dir for the next round")
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--flags", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--round", type=int, default=1, dest="round_no")
    g.add_argument("--max-rounds", type=int, default=1)
    g.add_argument("--seed", type=int, default=None, help="for the printed batch_generate command; must differ from the first take's")

    a = sub.add_parser("assemble", help="build the Final run dir from the first take and its regen rounds")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--take", nargs=2, action="append", metavar=("RUN", "FLAGS"), required=True,
                   help="a run dir and its flags file; give the first take first, then rounds in order")
    a.add_argument("--max-rounds", type=int, default=1)

    rp = sub.add_parser("report", help="First take / Final / Flagged %% table")
    rp.add_argument("--set", nargs=4, action="append", required=True,
                    metavar=("NAME", "FIRST_RUN", "FIRST_FLAGS", "FINAL_RUN"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "requests":
            out = args.out or default_out(args.dataset)
            n = build_requests(args.dataset, out, args.data_root)
            print(f"wrote {n} requests -> {out}")
            return 0
        if args.command == "flag":
            counts = flag_run(args.run, args.flags_out)
            print(_flag_summary(counts))
            print(f"wrote {args.flags_out}")
            return 0
        if args.command == "regen":
            n = regen_requests(args.run, args.flags, args.out, round_no=args.round_no, max_rounds=args.max_rounds)
            if n == 0:
                print("nothing flagged: no requests written")
                return 0
            seed = f" --seed {args.seed}" if args.seed is not None else " --seed <different from the first take's>"
            print(f"wrote {n} regeneration requests -> {args.out}")
            print(f"next (on the GPU, elsewhere, from the repo root): python -m teacher.batch_generate "
                  f"--requests {args.out} --out <new run dir> --checkpoint <same checkpoint as the first take>{seed}")
            return 0
        if args.command == "assemble":
            summary = assemble([(run, flags) for run, flags in args.take], args.out, max_rounds=args.max_rounds)
            print(f"final view: {summary['n_requests']} requests, chosen by round {summary['chosen_by_round']}, "
                  f"still flagged {summary['n_still_flagged']}, no ok take {summary['n_no_ok_take']} -> {summary['out']}")
            return 0
        if args.command == "report":
            rows = [report.set_row(name, first, flags, final) for name, first, flags, final in args.set]
            print(report.format_table(rows))
            return 0
    except (DatasetError, TakesError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


def _flag_summary(counts: dict) -> str:
    reasons = ", ".join(f"{k}={v}" for k, v in counts["by_reason"].items() if v) or "none"
    return (f"requests {counts['n_requests']}, ok {counts['n_ok']}, flagged {counts['n_flagged']} "
            f"({reasons})")


if __name__ == "__main__":
    raise SystemExit(main())

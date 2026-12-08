#!/usr/bin/env python3
"""Request builder for the eval and training sets. Four steps, each a subcommand:

  plan         choose texts, abilities, reference sources and length buckets; write the requests that
               need no rewrite (voice cloning, continuation stage 1), the rewrite tasks, and the ids
               of the paired subset (paired-ids.txt)
  apply        validate the rewrites handed back (rewrites.jsonl, optionally retry files); write the
               complete requests.jsonl, the accepted / rejected lists, and paired-ids-applied.txt
               (the paired ids that are in requests.jsonl: the list to pass to generate --ids-file)
  retry        write rewrite_tasks_retry.jsonl with the tasks that have no accepted rewrite (rejected, or
               with no row at all), for a second pass
  edit-stage2  build continuation stage-2 requests from a finished stage-1 run dir

    python datagen/build_requests.py plan --config stats --total 1000 --seed 1 --out D:/drama3_data/datagen/stats
    python datagen/build_requests.py apply --out D:/drama3_data/datagen/stats --rewrites D:/.../rewrites.jsonl
    python datagen/build_requests.py retry --out D:/drama3_data/datagen/stats
    python datagen/build_requests.py edit-stage2 --out D:/drama3_data/datagen/stats --run-dir <stage-1 run>

Exit codes: 0 done; 2 refused (missing reference pool, missing input, bad plan or rewrite file).
Nothing here calls a language model: rewrites come from files written by someone else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))

from d3eval.datasets import DEFAULT_SEEDTTS_ROOT  # noqa: E402

import corpus  # noqa: E402
import rewrite as rw  # noqa: E402
import plan_train  # noqa: E402
from plan import (  # noqa: E402
    CONFIGS,
    Plan,
    PlanError,
    build_plan,
    paired_ids,
    plan_request_rows,
    plan_summary,
    rewrite_tasks,
)
from refs import GENSHIN, ZH, apply_zh_screen, load_genshin_refs, load_zh_refs, load_zh_screen  # noqa: E402

DATA_ROOT = Path("D:/drama3_data")
DEFAULT_POOL = DATA_ROOT / "datagen" / "corpus" / "pool.jsonl"
DEFAULT_DIALOGUES = DATA_ROOT / "datagen" / "corpus" / "dialogues" / "dialogues.jsonl"
DEFAULT_REF_POOL = DATA_ROOT / "voices" / "game" / "genshin" / "pool-v1" / "pool.jsonl"
DEFAULT_ZH_SCREEN = HERE / "zh_refs_excluded.json"  # eval04 only; written by tools/screen_zh_refs.py

EXIT_OK, EXIT_REFUSED = 0, 2


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(_dumps(row) + "\n" for row in rows))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: not JSON ({exc})") from exc
    return rows


def sha256_of(path: Path) -> str:
    return corpus.file_sha256(path)


def _sha256_if_file(path: Path | None) -> str | None:
    return sha256_of(path) if path is not None and path.is_file() else None


def _load_plan(out: Path) -> Plan:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    items = read_jsonl(out / "plan.jsonl")
    return Plan(config=CONFIGS[manifest["config"]], seed=manifest["seed"], total=manifest["total"],
                items=items)


def cmd_plan(args) -> int:
    config = CONFIGS[args.config]
    out: Path = args.out
    seed_root = Path(args.seed_tts_root)
    try:
        exclusions = corpus.load_seed_tts_exclusions(seed_root)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    pool_all = read_jsonl(args.pool)
    pool_records = [r for r in pool_all if r["split"] == config.split]
    colloquial = config.dialogue_multi or config.colloquial_total_share > 0  # train: dialogue sources
    dialogues = read_jsonl(args.dialogues) if colloquial else []
    guard_texts = [r["text"] for r in pool_all if r["split"] in ("stats", "eval")] if colloquial else []
    # the train planner also plans eval04 (train's rules, no dialogue sources): dialogues are read only for train
    train_rules = colloquial or config.topic_filter

    refs_by_source: dict[str, list] = {}
    try:
        genshin, genshin_report = load_genshin_refs(args.ref_pool)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    refs_by_source[GENSHIN] = genshin
    zh_report = None
    zh_screen = None
    if config.ref_share.get(ZH, 0) > 0:
        zh_refs = load_zh_refs(seed_root)
        zh_report = {"usable": len(zh_refs)}
        if config.zh_screened:  # eval04: only the prompts the acoustic screen passed
            try:
                zh_refs, counts = apply_zh_screen(zh_refs, load_zh_screen(args.zh_screen), args.zh_screen)
            except (OSError, ValueError, KeyError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_REFUSED
            zh_screen = {"path": args.zh_screen.as_posix(), "sha256": sha256_of(args.zh_screen), **counts}
            zh_report = {"usable": len(zh_refs), "screen": zh_screen}
        refs_by_source[ZH] = zh_refs

    try:
        if train_rules:
            plan = plan_train.build_colloquial_plan(
                config=config, total=args.total, seed=args.seed, pool_records=pool_all,
                refs_by_source=refs_by_source, exclusions=exclusions, seed_root=seed_root,
                dialogues=dialogues, guard_texts=guard_texts,
            )
        else:
            plan = build_plan(
                config=config, total=args.total, seed=args.seed, pool_records=pool_records,
                refs_by_source=refs_by_source, exclusions=exclusions, seed_root=seed_root,
            )
    except PlanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    inputs = {
        "pool": {"path": args.pool.as_posix(), "sha256": sha256_of(args.pool)},
        "ref_pool": {"path": args.ref_pool.as_posix(), "sha256": sha256_of(args.ref_pool)},
        "seed_tts_root": seed_root.as_posix(),
    }
    if colloquial:  # train only: which dialogue build the plan was drawn from
        dialogue_manifest = args.dialogues.parent / "manifest.json"
        inputs["dialogues"] = {"path": args.dialogues.as_posix(), "sha256": sha256_of(args.dialogues),
                               "manifest_sha256": _sha256_if_file(dialogue_manifest),
                               "rows": len(dialogues)}
        inputs["guard_texts"] = len(guard_texts)
    if zh_screen is not None:  # eval04 only
        inputs["zh_screen"] = zh_screen
    write_jsonl(out / "plan.jsonl", sorted(plan.items, key=lambda i: i["id"]))
    write_jsonl(out / "requests.jsonl", plan_request_rows(plan))
    write_jsonl(out / "rewrite_tasks.jsonl", rewrite_tasks(plan))
    write_text(out / "paired-ids.txt", "".join(f"{pid}\n" for pid in paired_ids(plan)))
    write_json(out / "refs_report.json", {"genshin": genshin_report, "zh": zh_report})
    write_json(out / "manifest.json", {
        "config": config.name,
        "split": config.split,
        "seed": args.seed,
        "total": args.total,
        "inputs": inputs,
        "summary": plan_summary(plan),
        "text_sources": dict(sorted(Counter(
            f"{i['source']['source']}/{i['source']['kind']}" for i in plan.items).items())),
        "references_excluded": genshin_report["excluded"],
    })
    print(json.dumps(plan_summary(plan), ensure_ascii=False, indent=2, sort_keys=True))
    print(f"references: genshin {genshin_report['usable']} clips from {genshin_report['speakers']} characters"
          f"; excluded {len(genshin_report['excluded'])} of {genshin_report['pool_lines']}")
    return EXIT_OK


def cmd_apply(args) -> int:
    out: Path = args.out
    try:
        plan = _load_plan(out)
        rewrites = rw.read_rewrites(args.rewrites)
        result = rw.apply_rewrites(plan, rewrites)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    write_jsonl(out / "requests.jsonl", result["requests"])
    write_jsonl(out / "rewrites_accepted.jsonl", result["accepted"])
    write_jsonl(out / "rejected.jsonl", result["rejected"])
    # generate --ids-file refuses any id that is not in requests.jsonl, so the runnable paired list
    # holds only the paired ids that were applied; the rest are reported here
    listed = paired_ids(plan)
    in_requests = {r["id"] for r in result["requests"]}
    write_text(out / "paired-ids-applied.txt",
               "".join(f"{pid}\n" for pid in listed if pid in in_requests))
    report = {
        "accepted": dict(sorted(Counter(r["type"] for r in result["accepted"]).items())),
        "rejected": dict(sorted(Counter(r["type"] for r in result["rejected"]).items())),
        "rejected_reasons": dict(sorted(Counter(r["reason"] for r in result["rejected"]).items())),
        "missing": len(result["missing"]),
        "requests_written": len(result["requests"]),
        "paired": {
            "listed": len(listed),
            "applied": sum(1 for pid in listed if pid in in_requests),
            "missing": [pid for pid in listed if pid not in in_requests],
        },
    }
    write_json(out / "apply_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return EXIT_OK


def cmd_retry(args) -> int:
    out: Path = args.out
    try:
        plan = _load_plan(out)
        accepted = {r["task_id"] for r in read_jsonl(out / "rewrites_accepted.jsonl")}
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    # every task without an accepted rewrite: the rejected ones and the ones that got no row at all
    wanted = {t["task_id"] for t in rewrite_tasks(plan)} - accepted
    tasks = rewrite_tasks(plan, wanted)
    write_jsonl(out / "rewrite_tasks_retry.jsonl", tasks)
    print(f"retry tasks: {len(tasks)} (rejected or without a rewrite; write the new rewrites to a file and "
          f"pass it to apply with --rewrites)")
    return EXIT_OK


def cmd_edit_stage2(args) -> int:
    out: Path = args.out
    try:
        edits = rw.accepted_edits(read_jsonl(out / "rewrites_accepted.jsonl"))
        ids = None
        if args.ids_file:
            ids = {line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()}
        rows, skipped, floor_rows = rw.stage_two_rows(args.run_dir, edits, ids=ids,
                                                      allow_length=args.allow_length, floor=args.floor)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    output = args.output or (out / "requests_stage2.jsonl")
    write_jsonl(output, sorted(rows, key=lambda r: r["id"]))
    summary = {"written": len(rows), "output": output.as_posix(), "skipped": skipped}
    if args.floor:
        floor_output = output.with_name(f"{output.stem}_floor{output.suffix}")  # next to its stage-2 file
        write_jsonl(floor_output, sorted(floor_rows, key=lambda r: r["id"]))
        summary["floor"] = {"written": len(floor_rows), "output": floor_output.as_posix()}
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python datagen/build_requests.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="choose texts and references; write requests and rewrite tasks")
    plan.add_argument("--config", choices=sorted(CONFIGS), default="stats")
    plan.add_argument("--total", type=int, default=1000)
    plan.add_argument("--seed", type=int, default=1)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    plan.add_argument("--ref-pool", type=Path, default=DEFAULT_REF_POOL,
                      help="Genshin reference pool: pool.jsonl, with the clips in audio/ next to it")
    plan.add_argument("--seed-tts-root", type=Path, default=Path(DEFAULT_SEEDTTS_ROOT))
    plan.add_argument("--dialogues", type=Path, default=DEFAULT_DIALOGUES,
                      help="dialogues.jsonl from datagen/dialogues.py (train only)")
    plan.add_argument("--zh-screen", type=Path, default=DEFAULT_ZH_SCREEN,
                      help="acoustic screen of the zh prompts from tools/screen_zh_refs.py (eval04 only)")
    plan.set_defaults(func=cmd_plan)

    apply = sub.add_parser("apply", help="validate rewrites and write the complete request set")
    apply.add_argument("--out", type=Path, required=True)
    apply.add_argument("--rewrites", type=Path, action="append", required=True,
                       help="rewrites.jsonl (repeat for a retry file; later files win)")
    apply.set_defaults(func=cmd_apply)

    retry = sub.add_parser("retry", help="write the tasks without an accepted rewrite as rewrite_tasks_retry.jsonl")
    retry.add_argument("--out", type=Path, required=True)
    retry.set_defaults(func=cmd_retry)

    stage2 = sub.add_parser("edit-stage2", help="stage-2 requests from a finished stage-1 run")
    stage2.add_argument("--out", type=Path, required=True)
    stage2.add_argument("--run-dir", type=Path, required=True)
    stage2.add_argument("--ids-file", type=Path, default=None,
                        help="only these ids (stage-1 ids like stats-ce-0001-s1, or item ids)")
    stage2.add_argument("--output", type=Path, default=None)
    stage2.add_argument("--allow-length", action="store_true",
                        help="also use stage-1 audio that stopped at the length limit (cut off mid-sentence)")
    stage2.add_argument("--floor", action="store_true",
                        help="also write <output>_floor.jsonl next to the stage-2 file: the same requests without previous_takes "
                             "(meta control floor), for a teacher that does not see the stage-1 take")
    stage2.set_defaults(func=cmd_edit_stage2)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

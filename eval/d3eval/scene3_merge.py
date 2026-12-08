"""Merge the category run dirs of a scene3 eval set into one request file, so the model loads once.

    python -m d3eval.scene3_merge merge --set D:/drama3_data/eval/sets/scene3-v1 --out OUT
    python -m d3eval.scene3_merge fill-history --first-run RUN --history OUT/history_requests.jsonl --out DIR2
    python -m d3eval.scene3_merge split --requests OUT/requests.jsonl [--history DIR2/requests.jsonl] --out SPLIT_DIR

merge   reads SET/<category>/requests.jsonl (what d3eval.scene3_requests wrote) and writes
          OUT/requests.jsonl          every row without meta.history_text, in category order, plus one generation request
                                      per history row (see below);
          OUT/history_requests.jsonl  the rows with meta.history_text, previous_takes still empty;
          OUT/listen_ids.txt          copied from SET (one id per line) when it is there; OUT/merge.json (counts).
        Generate OUT/requests.jsonl in one run (`separators` is set on no row, so one run is fine). The check
        (d3eval.scene3_check) groups by meta.category from that one run dir.
        A history row's previous turn (meta.history_text) is not the text of any other row, so there is nothing to take
        the "generated take of the previous turn" from. merge therefore adds, for every history row, one request
        `<id>-hist` into the main file: text = meta.history_text, the same references and sampling, meta.category
        "history_turn" (its own category: it stays out of the multi_speaker numbers), meta.history_of = the row's id.
fill-history  after the first run: for each history row, previous_takes = [{audio_path: the generated wav of `<id>-hist`
        (its latest ok result), text: meta.history_text}], the take shape teacher.batch_generate takes. Writes
        DIR2/requests.jsonl (the rows to generate in the second run) and DIR2/fill.json. A row whose previous take is
        missing or failed is NOT written (it would run without its context); it is listed under "no_previous_take" and
        counted on stdout.
split   the inverse of merge: the rows of the merged file(s) back into per-category files (the `-hist` generation rows
        are dropped), so merge then split gives the original category files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from d3eval.runfiles import RunDir
from d3eval.scene3_requests import CATEGORIES

HISTORY_SUFFIX = "-hist"
HISTORY_CATEGORY = "history_turn"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_history(row: dict) -> bool:
    return bool((row.get("meta") or {}).get("history_text"))


def load_set(set_dir: Path) -> dict[str, list[dict]]:
    """category -> rows, for the categories of scene3_requests that have a requests.jsonl in the set dir."""
    out: dict[str, list[dict]] = {}
    for category in CATEGORIES:
        path = Path(set_dir) / category / "requests.jsonl"
        if path.is_file():
            out[category] = read_rows(path)
    if not out:
        raise SystemExit(f"{set_dir}: no <category>/requests.jsonl found")
    return out


def history_turn_request(row: dict) -> dict:
    """The generation request for a history row's previous turn: same references and sampling, its own id and category.
    The references and the text are copied as they are (the previous turn is spoken by the same scene cast)."""
    meta = row["meta"]
    return {
        "id": row["id"] + HISTORY_SUFFIX,
        "text": meta["history_text"],
        "references": json.loads(json.dumps(row["references"])),
        "previous_takes": [],
        "sampling": dict(row["sampling"]),
        "meta": {
            "ability": "scene3_history_turn",
            "category": HISTORY_CATEGORY,
            "expressiveness": meta.get("expressiveness"),
            "cer_text": _history_cer_text(meta["history_text"]),
            "dataset": meta.get("dataset"),
            "history_of": row["id"],
            "speakers": meta.get("speakers"),
            "n_speakers": meta.get("n_speakers"),
        },
    }


def _history_cer_text(text: str) -> str:
    from d3eval.scene3_requests import spoken_text

    return spoken_text(text)


def merge(rows_by_category: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    """(main rows, history rows). Main = every row without history_text in category order, then one `-hist` generation
    request per history row."""
    main: list[dict] = []
    history: list[dict] = []
    for rows in rows_by_category.values():
        for row in rows:
            (history if is_history(row) else main).append(row)
    main += [history_turn_request(row) for row in history]
    ids = [r["id"] for r in main + history]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate request ids after the merge")
    return main, history


def split(main: list[dict], history: list[dict] = ()) -> dict[str, list[dict]]:
    """Per-category rows from the merged file(s): the generation rows of history turns are dropped; a category keeps the
    order it had in the merged file(s) (history rows after the others of their category)."""
    out: dict[str, list[dict]] = {}
    for row in list(main) + list(history):
        category = row["meta"]["category"]
        if category == HISTORY_CATEGORY:
            continue
        out.setdefault(category, []).append(row)
    return out


def fill_history(history: list[dict], first_run: Path) -> tuple[list[dict], list[dict]]:
    """(filled rows, skipped). A history row gets its previous take from `<id>-hist` in the first run: the latest result
    has to be ok with a wav that exists."""
    run = RunDir(first_run)
    latest = run.latest_results()
    filled: list[dict] = []
    skipped: list[dict] = []
    for row in history:
        uid = row["id"] + HISTORY_SUFFIX
        result = latest.get(uid)
        wav = (run.path / result["wav"]) if result and result.get("status") == "ok" and result.get("wav") else None
        if wav is None or not wav.is_file():
            why = "not in the first run" if result is None else (result.get("error_kind") or result.get("status") or "no wav")
            skipped.append({"id": row["id"], "previous": uid, "reason": str(why)})
            continue
        new = json.loads(json.dumps(row))
        new["previous_takes"] = [{"audio_path": wav.resolve().as_posix(), "text": row["meta"]["history_text"]}]
        filled.append(new)
    return filled, skipped


def cmd_merge(args) -> int:
    rows_by_category = load_set(args.set)
    main, history = merge(rows_by_category)
    out = Path(args.out)
    for name in ("requests.jsonl", "history_requests.jsonl"):
        if (out / name).exists() and not args.force:
            raise SystemExit(f"{out / name} exists (use --force)")
    write_rows(out / "requests.jsonl", main)
    write_rows(out / "history_requests.jsonl", history)
    listen = Path(args.set) / "listen_ids.txt"
    if listen.is_file():
        (out / "listen_ids.txt").write_text(listen.read_text(encoding="utf-8"), encoding="utf-8")
    counts = {category: len(rows) for category, rows in rows_by_category.items()}
    info = {
        "set": str(args.set),
        "categories": counts,
        "main_rows": len(main),
        "history_rows": len(history),
        "history_turn_requests": len(history),
        "note": "requests.jsonl = rows without history_text + one -hist request per history row (category history_turn); "
                "history_requests.jsonl = the history rows, to be filled by `fill-history` after the first run",
    }
    (out / "merge.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(main)} rows -> {out / 'requests.jsonl'} (of which {len(history)} history-turn requests); "
          f"{len(history)} history rows -> {out / 'history_requests.jsonl'}")
    return 0


def cmd_fill(args) -> int:
    history = read_rows(args.history)
    filled, skipped = fill_history(history, args.first_run)
    out = Path(args.out)
    write_rows(out / "requests.jsonl", filled)
    (out / "fill.json").write_text(json.dumps(
        {"first_run": str(args.first_run), "history_rows": len(history), "filled": len(filled), "no_previous_take": skipped},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(filled)} of {len(history)} history rows filled -> {out / 'requests.jsonl'}; "
          f"{len(skipped)} without a usable previous take")
    return 0


def cmd_split(args) -> int:
    main = read_rows(args.requests)
    history = read_rows(args.history) if args.history else []
    by_category = split(main, history)
    for category, rows in by_category.items():
        write_rows(Path(args.out) / category / "requests.jsonl", rows)
    print(f"{sum(len(r) for r in by_category.values())} rows -> {len(by_category)} categories under {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.scene3_merge", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--set", type=Path, required=True, help="the scene3 eval set dir (<category>/requests.jsonl)")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--force", action="store_true")
    f = sub.add_parser("fill-history")
    f.add_argument("--first-run", type=Path, required=True, help="the run dir generated from the merged requests.jsonl")
    f.add_argument("--history", type=Path, required=True, help="history_requests.jsonl of the merge")
    f.add_argument("--out", type=Path, required=True, help="dir that gets requests.jsonl for the second run")
    s = sub.add_parser("split")
    s.add_argument("--requests", type=Path, required=True)
    s.add_argument("--history", type=Path, default=None)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    return {"merge": cmd_merge, "fill-history": cmd_fill, "split": cmd_split}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

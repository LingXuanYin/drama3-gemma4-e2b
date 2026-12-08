"""Redraw the reference groups of multi-role requests whose voices collapsed.

    python datagen/redraw_refs.py --requests <requests.jsonl> --ref-pool <pool.jsonl> --embeddings <dir> --seed <int>
        [--mixed-from <previous run dir>] [--out <path>]

Only rows whose target text has two or more distinct role tags (<|speaker:N|>) and at least two references are
looked at. Every other row is copied through byte for byte: rows with one role, rows without references, point tags
and continuations.

First round (no --mixed-from): a row with a pair of references at or above the threshold (from <dir>/meta.json)
gets a new group. A row whose group is already fine is left alone.

Retry round (--mixed-from <previous run dir>): the rows must be the ids teacher/rounds.py retries after that run --
those of its requests.jsonl whose last line in scores/badcase.jsonl is excluded and that the teacher did not refuse
(results.jsonl) -- or the tool stops and writes nothing: a wrong or older run dir would otherwise redraw nothing and
still succeed. An empty file is left as it is (that is what is left once the take cap is reached). A row whose last
badcase line carries a speaker_mix label gets a whole new group, whatever its similarities. No character of the new
group may appear in the row's current group or in any group in meta.tried_ref_sets. Other rows are left alone,
collapsed or not. A row already redrawn for this same run dir (meta.ref_redraw_round) is left alone, so the same
retry run twice changes nothing the second time.

A new group has one reference per speaker. Characters are drawn uniformly without replacement, then one reference of
each character is drawn uniformly, and every pair in the group must be under the threshold. If 1000 draws give no such
group the tool stops and writes nothing. The random source depends only on the seed, the row id and the number of
groups the row has tried, so the order of the rows in the file does not matter.

When a group is replaced, only references, meta.ref_ids, meta.ref_speakers and meta.speakers[].ref_id change. The
replaced group is appended to meta.tried_ref_sets, and in a retry meta.ref_redraw_round is set. Output is written
atomically: an error leaves the input (and --out) as it was.

The directory that gets the output (that of --out, or of --requests when rewriting in place) must not hold
results.jsonl or run.json: a round that has been generated already must not get new references under its old audio.
Such a run is refused before anything is read.

Prints one JSON line: rows, multi_ref_rows, redrawn, speaker_mix_without_refs (retry only, else null), threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # datagen/: refs.py
sys.path.insert(0, str(HERE.parent / "eval"))  # d3eval

from d3eval.runfiles import read_jsonl  # noqa: E402
from d3eval.speaker.embedder import cosine  # noqa: E402
from refs import load_genshin_refs  # noqa: E402

MAX_DRAWS = 1000
EXIT_ERROR = 1
SPEAKER_TAG = re.compile(r"<\|speaker:([^|]*)\|>")  # the tag rewrite.py reads
SPEAKER_MIX = "speaker_mix"
RESULTS = "results.jsonl"
BADCASE = "scores/badcase.jsonl"  # the path teacher/rounds.py reads (its BADCASE_JSONL)
GENERATED = ("results.jsonl", "run.json")  # a run dir holding either one has been generated already
SHOWN = 10  # ids listed per kind in an error message


class RedrawError(RuntimeError):
    """Stops the redraw before anything is written."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_multi_role_with_refs(row: dict) -> bool:
    return len(set(SPEAKER_TAG.findall(row["text"]))) >= 2 and len(row["references"]) >= 2


def parse_line(raw: bytes, path: Path, number: int) -> dict:
    try:
        row = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RedrawError(f"{path} line {number} is not JSON: {exc}") from None
    if not isinstance(row, dict):
        raise RedrawError(f"{path} line {number} is not a JSON object")
    return row


def load_embeddings(directory: Path, pool: Path, refs) -> tuple[float, dict[str, np.ndarray]]:
    meta_path, npz_path = directory / "meta.json", directory / "embeddings.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        raise RedrawError(f"no embeddings.npz and meta.json under {directory}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("pool_sha256") != sha256_file(pool):
        raise RedrawError(f"{directory} was made from another pool: its pool_sha256 is not the sha256 of {pool}")
    with np.load(npz_path, allow_pickle=False) as data:
        ids = [str(i) for i in data["ref_ids"]]
        matrix = data["embeddings"]
    if len(ids) != len(matrix):
        raise RedrawError(f"{npz_path}: {len(ids)} ref_ids but {len(matrix)} embeddings")
    vectors = dict(zip(ids, matrix))
    missing = sorted(ref.ref_id for ref in refs if ref.ref_id not in vectors)
    if missing:
        raise RedrawError(f"{len(missing)} pool references have no embedding in {directory}, e.g. {missing[:5]}")
    return float(meta["threshold"]), vectors


def last_rows(path: Path) -> dict[str, dict]:
    """The last row for each id: a later line replaces an earlier one, as in teacher/rounds.py."""
    try:
        rows = read_jsonl(path)
    except ValueError as exc:
        raise RedrawError(str(exc)) from None
    return {row["id"]: row for row in rows}


def round_badcase(run_dir: Path) -> dict[str, dict]:
    path = run_dir / BADCASE
    if not path.is_file():
        raise RedrawError(f"no {BADCASE} under {run_dir}: analyse the round before retrying it")
    return last_rows(path)


def speaker_mix_ids(run_dir: Path) -> set[str]:
    """The ids whose last badcase record in run_dir carries a speaker_mix label."""
    return {rid for rid, record in round_badcase(run_dir).items()
            if any(label.get("name") == SPEAKER_MIX for label in record.get("labels") or [])}


def retry_ids(run_dir: Path) -> set[str]:
    """The ids teacher/rounds.py retries after the round in run_dir (its _retry_ids, take cap aside): requests whose
    last badcase record is excluded and that the teacher did not refuse (_teacher_rejected)."""
    path = run_dir / "requests.jsonl"
    if not path.is_file():
        raise RedrawError(f"no requests.jsonl under {run_dir}: --mixed-from is the previous round's run dir")
    try:
        ids = [row["id"] for row in read_jsonl(path)]
    except ValueError as exc:
        raise RedrawError(str(exc)) from None
    records = round_badcase(run_dir)
    results = last_rows(run_dir / RESULTS)
    retry = set()
    for rid in ids:
        record = records.get(rid)
        if record is None or record.get("excluded") is not True:
            continue
        if results.get(rid, {}).get("error_kind") == "rejected" or record.get("reason") == "error:rejected":
            continue
        retry.add(rid)
    return retry


def _listed(ids: list[str]) -> str:
    if not ids:
        return "none"
    more = f" … ({len(ids)} in all)" if len(ids) > SHOWN else ""
    return ", ".join(ids[:SHOWN]) + more


def current_group(row: dict, by_id: dict, vectors: dict) -> list:
    ids = row["meta"]["ref_ids"]
    unknown = [i for i in ids if i not in by_id or i not in vectors]
    if unknown:
        raise RedrawError(f"row {row['id']}: references {unknown} are not in the pool; the row was planned from another pool")
    return [by_id[i] for i in ids]


def speakers_of(ids, by_id: dict, row_id: str) -> set[str]:
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise RedrawError(f"row {row_id}: tried references {unknown} are not in the pool")
    return {by_id[i].speaker for i in ids}


def has_collapsed_pair(group, vectors: dict, threshold: float) -> bool:
    return any(cosine(vectors[a.ref_id], vectors[b.ref_id]) >= threshold for a, b in combinations(group, 2))


def draw_group(row_id: str, k: int, *, seed: int, n_tried: int, by_char: dict, excluded: set, vectors: dict,
               threshold: float) -> list:
    rng = random.Random(f"{seed}|{row_id}|{n_tried}")
    chars = sorted(char for char in by_char if char not in excluded)
    if len(chars) < k:
        raise RedrawError(f"row {row_id}: {len(chars)} characters are free, a group of {k} needs {k}")
    for _ in range(MAX_DRAWS):
        picked = rng.sample(chars, k)
        group = [rng.choice(by_char[char]) for char in picked]
        if all(cosine(vectors[a.ref_id], vectors[b.ref_id]) < threshold for a, b in combinations(group, 2)):
            return group
    raise RedrawError(f"row {row_id}: no group of {k} characters under the threshold in {MAX_DRAWS} draws")


# json.dumps leaves these raw, and str.splitlines (which d3eval.datasets.load_request_file uses) breaks a line at
# them. Redrawn rows are written with escapes, the way datagen/local_rewrite.py writes its rows; the text reads back
# the same. Rows that are not redrawn keep their bytes.
LINE_BREAKS = {"\u2028": "\\u2028", "\u2029": "\\u2029", "\u0085": "\\u0085"}


def row_line(row: dict) -> bytes:
    line = json.dumps(row, ensure_ascii=False)
    for char, escape in LINE_BREAKS.items():
        line = line.replace(char, escape)
    return line.encode("utf-8")


def with_refs(row: dict, group) -> dict:
    """Puts a group of references into a request row in the shape plan.dialogue_row writes it."""
    row["references"] = [{"audio_path": Path(ref.audio_path).as_posix(), "text": f"<|speaker:{n}|> {ref.text}"}
                         for n, ref in enumerate(group)]
    meta = row["meta"]
    meta["ref_ids"] = [ref.ref_id for ref in group]
    meta["ref_speakers"] = [ref.speaker for ref in group]
    meta["speakers"] = [{"speaker": n, "ref_id": ref.ref_id} for n, ref in enumerate(group)]
    return row


def redraw(requests: Path, pool: Path, embeddings: Path, seed: int,
           mixed_from: Path | None = None) -> tuple[bytes, dict]:
    refs, _report = load_genshin_refs(pool)
    threshold, vectors = load_embeddings(embeddings, pool, refs)
    by_id = {ref.ref_id: ref for ref in refs}
    by_char: dict = defaultdict(list)
    for ref in refs:
        by_char[ref.speaker].append(ref)
    retry = mixed_from is not None
    flagged = speaker_mix_ids(mixed_from) if retry else set()
    wanted = retry_ids(mixed_from) if retry else set()
    round_key = mixed_from.resolve().as_posix() if retry else None

    out_lines: list[bytes] = []
    got: set[str] = set()
    summary = {"rows": 0, "multi_ref_rows": 0, "redrawn": 0,
               "speaker_mix_without_refs": 0 if retry else None, "threshold": threshold}
    # Split on b"\n" only: a row may hold U+2028 or U+0085 raw, which str.splitlines would break apart.
    for number, raw in enumerate(requests.read_bytes().split(b"\n"), start=1):
        if not raw.strip():
            out_lines.append(raw)
            continue
        row = parse_line(raw, requests, number)
        summary["rows"] += 1
        got.add(row["id"])
        if not is_multi_role_with_refs(row):
            if retry and row["id"] in flagged:
                summary["speaker_mix_without_refs"] += 1
            out_lines.append(raw)
            continue
        summary["multi_ref_rows"] += 1
        meta = row["meta"]
        if retry:
            if row["id"] not in flagged or meta.get("ref_redraw_round") == round_key:
                out_lines.append(raw)
                continue
            group = current_group(row, by_id, vectors)
            excluded = {ref.speaker for ref in group}
            for tried in meta.get("tried_ref_sets", []):
                excluded |= speakers_of(tried, by_id, row["id"])
        else:
            group = current_group(row, by_id, vectors)
            if not has_collapsed_pair(group, vectors, threshold):
                out_lines.append(raw)
                continue
            excluded = set()
        n_tried = len(meta.get("tried_ref_sets", []))
        new_group = draw_group(row["id"], len(group), seed=seed, n_tried=n_tried, by_char=by_char,
                               excluded=excluded, vectors=vectors, threshold=threshold)
        meta["tried_ref_sets"] = list(meta.get("tried_ref_sets", [])) + [[ref.ref_id for ref in group]]
        if retry:
            meta["ref_redraw_round"] = round_key
        out_lines.append(row_line(with_refs(row, new_group)))
        summary["redrawn"] += 1
    if retry and got and got != wanted:
        raise RedrawError(
            f"{requests} does not hold the retry set of {mixed_from}: it should hold {len(wanted)} ids and holds "
            f"{len(got)}. Missing: {_listed(sorted(wanted - got))}. Not in the retry set: {_listed(sorted(got - wanted))}. "
            "Check that --mixed-from is the previous round's run dir and that the file came from teacher.rounds next.")
    return b"\n".join(out_lines), summary


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw the reference groups of multi-role requests whose voices collapsed.")
    parser.add_argument("--requests", required=True)
    parser.add_argument("--ref-pool", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mixed-from", default=None, help="the previous round's run dir: retry mode")
    parser.add_argument("--out", default=None, help="default: rewrite --requests in place")
    args = parser.parse_args(argv)
    requests = Path(args.requests)
    out = Path(args.out) if args.out else requests
    generated = [name for name in GENERATED if (out.parent / name).exists()]
    if generated:
        print(f"error: {out.parent} already has {' and '.join(generated)}: the round was generated already, and "
              "writing it again would pair old audio with new references. Nothing written.", file=sys.stderr)
        return EXIT_ERROR
    mixed_from = Path(args.mixed_from) if args.mixed_from is not None else None
    try:
        data, summary = redraw(requests, Path(args.ref_pool), Path(args.embeddings), args.seed, mixed_from)
    except (RedrawError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    write_atomic(out, data)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

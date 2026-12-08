"""Regeneration round and the Final view.

regen_requests: the flagged requests of one run, copied verbatim from its requests.jsonl, for the next
batch_generate.py run (with a different --seed). The next round's set is the flagged takes of this round, so
round k's requests come from round k-1's run dir. Only ids flagged by flags.py are in it.

assemble: the Final view, as a run dir that d3eval.score reads without any change to it:
  run.json        copied from the first take, with "derived": "final" and the source takes
  requests.jsonl  copied from the first take (all ids, meta.cer_text included)
  results.jsonl   one row per id: the chosen take's row, wav rewritten to wavs/<id>.wav
  wavs/<id>.wav   the chosen take's wav, copied
  takes.jsonl     per id: which take was used (round, run), whether it is still flagged, and why
score.py only reads run.json (to exist), requests.jsonl, results.jsonl and the wavs, so this view is the
simplest option that lets `python -m d3eval.score FINAL --metrics cer,sim` score Final. A mapping file would need
a change in score.py; this needs none.

Pick rule per id, in round order (first take, then regen rounds): the first take with an ok wav and no flag.
If none passes, the last take that has an ok wav is used and recorded as still flagged. Takes are never compared
on CER or SIM. An id with no ok wav in any take keeps its last error row, so the scorer counts it as failed.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from d3eval.runfiles import RunDir, write_json_atomic
from d3eval.seedtts.flags import read_flags
from d3eval.seedtts.requests import write_jsonl


class TakesError(ValueError):
    """Inputs that cannot make a valid round or Final view (too many rounds, missing files, out == a source)."""


def regen_requests(
    run_dir: str | Path,
    flags_path: str | Path,
    out: str | Path,
    *,
    round_no: int = 1,
    max_rounds: int = 1,
) -> int:
    """Write the flagged requests of `run_dir` to `out`. Returns the count; writes nothing when there are none.

    round_no is 1-based (round 1 regenerates the first take). Refused above max_rounds (default 1).
    """
    if not 1 <= round_no <= max_rounds:
        raise TakesError(f"round {round_no} is outside 1..{max_rounds} (--max-rounds)")
    flags = read_flags(flags_path)
    rows = [req for req in RunDir(run_dir).read_requests() if flags.get(req["id"], {}).get("flagged") is True]
    if rows:
        write_jsonl(out, rows)
    return len(rows)


@dataclass(frozen=True)
class _Take:
    round_no: int  # 0 = first take, 1.. = regeneration rounds
    rd: RunDir
    flags: dict[str, dict[str, Any]]
    latest: dict[str, dict[str, Any]]


def _has_wav(take: _Take, uid: str) -> bool:
    row = take.latest.get(uid)
    return bool(row) and row.get("status") == "ok" and bool(row.get("wav")) and (take.rd.path / row["wav"]).is_file()


def _pick(uid: str, takes: list[_Take]) -> tuple[_Take | None, dict[str, Any] | None, str, list[dict[str, Any]]]:
    """Returns (chosen take, its flag row, reason, candidates). A chosen take of None means no ok wav anywhere."""
    candidates: list[dict[str, Any]] = []
    chosen: tuple[_Take, dict[str, Any] | None] | None = None
    for take in takes:
        if not _has_wav(take, uid):
            continue
        flag = take.flags.get(uid)
        # fail closed: an ok take without a flags row is treated as flagged
        flagged = flag is None or flag.get("flagged") is True
        reasons = list(flag.get("reasons", [])) if flag else ["no flags row"]
        candidates.append({"round": take.round_no, "run": str(take.rd.path), "flagged": flagged, "reasons": reasons})
        if chosen is None and not flagged:
            chosen = (take, flag)
    if chosen is not None:
        take, flag = chosen
        if take.round_no == 0:
            reason = "first take passes the signal checks"
        else:
            earlier = "; ".join(f"round {c['round']}: {', '.join(c['reasons'])}" for c in candidates if c["flagged"])
            reason = f"round {take.round_no} take passes; earlier flagged ({earlier})"
        return take, flag, reason, candidates
    if candidates:
        last = candidates[-1]
        take = next(t for t in takes if t.round_no == last["round"])
        reason = f"no take passes; last attempt (round {last['round']}) used, still flagged: {', '.join(last['reasons'])}"
        return take, take.flags.get(uid), reason, candidates
    return None, None, "no ok take in any round", candidates


def assemble(takes: list[tuple[str | Path, str | Path]], out: str | Path, *, max_rounds: int = 1) -> dict[str, Any]:
    """Build the Final view in `out` from [(run_dir, flags_path), ...], first take first. See the module docstring."""
    if not takes:
        raise TakesError("need at least the first take")
    if len(takes) > max_rounds + 1:
        raise TakesError(f"{len(takes) - 1} regeneration round(s) given; --max-rounds is {max_rounds}")
    out_dir = Path(out)
    for run, _ in takes:
        if Path(run).resolve() == out_dir.resolve():
            raise TakesError(f"out is one of the source run dirs: {run}")

    loaded: list[_Take] = []
    for round_no, (run, flags_path) in enumerate(takes):
        rd = RunDir(run)
        if not rd.run_json.is_file():
            raise TakesError(f"not a run directory (no run.json): {rd.path}")
        loaded.append(_Take(round_no, rd, read_flags(flags_path), rd.latest_results()))
    first = loaded[0]
    revision = (first.rd.read_run().get("backend_identity") or {}).get("checkpoint_revision")
    for take in loaded[1:]:
        other = (take.rd.read_run().get("backend_identity") or {}).get("checkpoint_revision")
        if other != revision:
            raise TakesError(f"round {take.round_no} ({take.rd.path}) was made by checkpoint revision {other!r}, "
                             f"the first take by {revision!r}")
    requests = first.rd.read_requests()

    results: list[dict[str, Any]] = []
    takes_rows: list[dict[str, Any]] = []
    chosen_wavs: list[tuple[Path, Path]] = []
    by_round: dict[int, int] = {}
    n_no_ok = 0
    for req in requests:
        uid = req["id"]
        take, flag, reason, candidates = _pick(uid, loaded)
        if take is None:
            n_no_ok += 1
            last_row = next((t.latest[uid] for t in reversed(loaded) if uid in t.latest), None)
            if last_row is not None:
                results.append(last_row)  # the scorer counts this id as failed
            takes_rows.append({"id": uid, "round": None, "run": None, "flagged": None, "reasons": [],
                               "reason": reason, "candidates": candidates})
            continue
        row = take.latest[uid]
        by_round[take.round_no] = by_round.get(take.round_no, 0) + 1
        still = flag is None or flag.get("flagged") is True
        wav_rel = f"wavs/{uid}.wav"
        chosen_wavs.append((take.rd.path / row["wav"], out_dir / wav_rel))
        codes = take.rd.path / "codes" / f"{uid}.npy"
        if codes.is_file():  # the next round of a chained benchmark (step-edit iterk / ptinfill) reads it
            chosen_wavs.append((codes, out_dir / "codes" / f"{uid}.npy"))
        results.append({**row, "wav": wav_rel, "source_round": take.round_no, "source_run": str(take.rd.path)})
        takes_rows.append({
            "id": uid,
            "round": take.round_no,
            "run": str(take.rd.path),
            "flagged": still,
            "reasons": list(flag.get("reasons", [])) if flag else ["no flags row"],
            "reason": reason,
            "candidates": candidates,
        })

    _clear_final(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # run.json first: if a copy below fails, out is already a Final view and a rerun may overwrite it
    write_json_atomic(out_dir / "run.json", {
        **first.rd.read_run(),
        "derived": "final",
        "final_of": [{"round": t.round_no, "run": str(t.rd.path)} for t in loaded],
        "assembled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    for src, dst in chosen_wavs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    shutil.copyfile(first.rd.requests_path, out_dir / "requests.jsonl")
    write_jsonl(out_dir / "results.jsonl", results)
    write_jsonl(out_dir / "takes.jsonl", takes_rows)
    return {
        "n_requests": len(requests),
        "chosen_by_round": dict(sorted(by_round.items())),
        "n_still_flagged": sum(1 for r in takes_rows if r.get("flagged")),
        "n_no_ok_take": n_no_ok,
        "out": str(out_dir),
    }


def _clear_final(out_dir: Path) -> None:
    """Make `out_dir` ready for a Final view. Only an existing Final view (run.json with derived == "final") is
    overwritten, scores included, since they are stale now. Any other non-empty dir is refused, before anything
    is deleted: a mistyped --out must not wipe another run's wavs or scores."""
    if out_dir.is_dir() and any(out_dir.iterdir()):
        existing = RunDir(out_dir).read_run()
        if existing is None or existing.get("derived") != "final":
            raise TakesError(f"{out_dir} is not empty and is not a Final view (run.json lacks derived=final); refusing to overwrite")
    for name in ("results.jsonl", "takes.jsonl", "summary.json"):
        (out_dir / name).unlink(missing_ok=True)
    for name in ("wavs", "scores", "codes"):
        target = out_dir / name
        if target.is_dir():
            shutil.rmtree(target)

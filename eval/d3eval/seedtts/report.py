"""The First take / Final / Flagged % table (Drama 3 report Table 4 layout), from existing scores.

Inputs per set: the first-take run dir (its requests.jsonl, scores/cer.jsonl, scores/sim.jsonl), its flags file
(flags.py output) and the Final run dir (scores/cer.jsonl, scores/sim.jsonl). The scores come from
`python -m d3eval.score RUN --metrics cer,sim` in the eval env.

Arithmetic:
- Per metric, the latest row per request id (the scorer's rule), restricted to the set's request ids.
- CER is a fraction in cer.jsonl; the table shows percent (x 100). SIM is shown as is (cosine, 0..1).
- Each mean is over the ids that have a score for that run; n is shown per cell. A failed take has no score, so
  it is left out of the mean and counted in the n.
- Flagged % = flagged first takes / all request ids of the set, x 100 (the report's "share of first takes"; a
  failed generation is not flagged, it is not a take that could be checked; n_failed is shown next to it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from d3eval.runfiles import RunDir, read_jsonl
from d3eval.seedtts.flags import read_flags


@dataclass(frozen=True)
class SetRow:
    name: str
    n_requests: int
    n_failed_first: int
    cer_first_pct: float | None
    n_cer_first: int
    cer_final_pct: float | None
    n_cer_final: int
    sim_first: float | None
    n_sim_first: int
    sim_final: float | None
    n_sim_final: int
    flagged_pct: float
    n_flagged: int


def _latest_values(run_dir: str | Path, metric: str, ids: set[str]) -> dict[str, float]:
    """id -> value of `metric` from scores/<metric>.jsonl, the last row per id, restricted to `ids`."""
    path = RunDir(run_dir).scores_dir / f"{metric}.jsonl"
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        latest[row["id"]] = row
    return {uid: float(row[metric]) for uid, row in latest.items() if uid in ids and metric in row}


def _mean(values: dict[str, float]) -> float | None:
    return math.fsum(values.values()) / len(values) if values else None


def set_row(name: str, first_run: str | Path, first_flags: str | Path, final_run: str | Path) -> SetRow:
    requests = RunDir(first_run).read_requests()
    ids = {req["id"] for req in requests}
    flags = read_flags(first_flags)
    flagged = {uid for uid in ids if flags.get(uid, {}).get("flagged") is True}
    failed_first = sum(1 for uid in ids if flags.get(uid, {}).get("status") not in ("ok",))

    cer_first = _latest_values(first_run, "cer", ids)
    cer_final = _latest_values(final_run, "cer", ids)
    sim_first = _latest_values(first_run, "sim", ids)
    sim_final = _latest_values(final_run, "sim", ids)
    cer_first_mean, cer_final_mean = _mean(cer_first), _mean(cer_final)
    sim_first_mean, sim_final_mean = _mean(sim_first), _mean(sim_final)
    return SetRow(
        name=name,
        n_requests=len(ids),
        n_failed_first=failed_first,
        cer_first_pct=None if cer_first_mean is None else cer_first_mean * 100,
        n_cer_first=len(cer_first),
        cer_final_pct=None if cer_final_mean is None else cer_final_mean * 100,
        n_cer_final=len(cer_final),
        sim_first=sim_first_mean,
        n_sim_first=len(sim_first),
        sim_final=sim_final_mean,
        n_sim_final=len(sim_final),
        flagged_pct=100.0 * len(flagged) / len(ids) if ids else 0.0,
        n_flagged=len(flagged),
    )


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_table(rows: list[SetRow]) -> str:
    """Markdown table: one row per set. n columns say how many ids each mean is over."""
    head = (
        "| Set | CER First take (%) | CER Final (%) | SIM First take | SIM Final | Flagged (%) | "
        "n (CER first/final, SIM first/final) | flagged / requests | failed first takes |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        lines.append(
            f"| {r.name} | {_fmt(r.cer_first_pct, 2)} | {_fmt(r.cer_final_pct, 2)} | "
            f"{_fmt(r.sim_first, 3)} | {_fmt(r.sim_final, 3)} | {r.flagged_pct:.2f} | "
            f"{r.n_cer_first}/{r.n_cer_final}, {r.n_sim_first}/{r.n_sim_final} | "
            f"{r.n_flagged} / {r.n_requests} | {r.n_failed_first} |\n"
        )
    return head + "".join(lines)

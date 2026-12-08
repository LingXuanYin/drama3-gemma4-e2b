"""Pins for the stats and eval outputs: the plan items, the request rows, the rewrite tasks and the
validator's verdicts must stay byte-identical while train-only changes land. stats is in use (the teacher
is generating from it), so a digest that moves here is a regression, not a refresh.

The digests were taken from the code before the train-only changes (HEAD 1a97c2c, synthetic fixtures).
Re-pinned at the Genshin reference merge (62c8dd4): the reference draws now use the plan's shared rng, so
stats and eval items move beyond their reference fields (111 of 200 items per config change length_bucket,
source and speakers). Had both the old and the new code drawn references from a private stream, the outputs
would match once the reference fields are blanked; a private stream in the new code alone still changes 108 of
200 stats and 109 of 200 eval items against the old output. That is not done here.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_fixtures import synthetic_pool, synthetic_refs  # noqa: E402

import rewrite as rw  # noqa: E402
from plan import CONFIGS, build_plan, plan_request_rows, rewrite_tasks  # noqa: E402

GOLDEN = {
    "stats/seed1/items": "ca8a9f87c77bdac7d9baec533898497e5e63c38528b3e3052b08658f14c08c24",
    "stats/seed1/request_rows": "cf42ff9598a225c3a4cbcd3b0b0af17f4e9bf8b9d165db34d38fabcd6887a7b8",
    "stats/seed1/rewrite_tasks": "c043d14fe4375a18ddc4a5b65adae68c759291d6c065577fb169292ccf6a7509",
    "stats/seed1/verdicts": "0d3b0133569a4de6d31b7d5670fbe1dfa6cc5fb693ab3d74aede1c0ac686c194",
    "eval/seed1/items": "f6d11e8a229ef5cb7a3a44116c584410aae7d6ec0109fc75cbdcc787c6160128",
    "eval/seed1/request_rows": "a74e5b44041c2f51708a0a40fab5f8fcb7bf7dc5c9e543b4b3a853cdd2f36175",
    "eval/seed1/rewrite_tasks": "93c27308096229e5f3ab8de461386d2a3dd9ffe5cd093ae359e5c816ec409d63",
    "eval/seed1/verdicts": "337beea944211174c7ab01550ef47cb00e832ff6e01c202cc78f43e0727e3d72",
}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _candidate(task: dict) -> str:
    """A fixed, deterministic rewrite for each task type, so the validator's verdict is what is pinned."""
    src = task["source_text"]
    kind = task["type"]
    if kind == "point_tag":
        return "[laughs]" + src
    if kind == "multi_speaker":
        k = task["constraints"]["speakers"]
        n = len(src)
        pieces = [src[i * n // k:(i + 1) * n // k] for i in range(k)]
        if not all(pieces):
            pieces = [src] + [""] * (k - 1)
        return " ".join(f"<|speaker:{i}|> {p}。" for i, p in enumerate(pieces) if p or i == 0)
    return src[:-1] + "吗" if len(src) >= 2 else src + "啊"


def _pins(config: str, seed: int, total: int) -> dict:
    pool = synthetic_pool()
    refs = synthetic_refs()
    plan = build_plan(
        config=CONFIGS[config], total=total, seed=seed, pool_records=pool,
        refs_by_source=refs, exclusions=set(), seed_root=None,
    )
    tasks = rewrite_tasks(plan)
    verdicts = []
    for task in tasks:
        outcome = rw.validate(task, _candidate(task))
        verdicts.append([outcome.task_id, outcome.accepted, outcome.reason, outcome.text])
    return {
        "items": _digest(plan.items),
        "request_rows": _digest(plan_request_rows(plan)),
        "rewrite_tasks": _digest(tasks),
        "verdicts": _digest(verdicts),
    }


@pytest.mark.parametrize("config", ["stats", "eval"])
def test_stats_and_eval_outputs_do_not_move(config):
    got = _pins(config, seed=1, total=200)
    for name, digest in got.items():
        assert GOLDEN[f"{config}/seed1/{name}"] == digest, f"{config} {name} changed"

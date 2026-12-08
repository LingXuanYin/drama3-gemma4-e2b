"""V4 tiered QC (agy msg_9881f7be84a0): a foreign-language or dialect take is never judged by the Mandarin ASR.

    python -m datagen.v4_qc apply --run RUN [--max-cer 0.10] [--ratio 0.45,2.2] [--dry-run]

Run it after `datagen.real_speech signal-check` (every row) and `datagen.real_speech qc-cer` (the meta.qc == "cer" rows need
it; the others ignore it). Every request whose latest result is ok is judged by its meta.qc:

  every row      finish_reason must be "eos"; the signal check must not flag it (a row without a signal-check row fails);
                 the audio length (results duration_s, else completion_tokens / FPS) over meta.expected_seconds (else
                 meta.est_seconds) must be inside --ratio.
  qc "cer"       also the CER of meta.cer_text <= --max-cer (a row without a CER score fails).
  qc "signal"    nothing more (dialects, whole foreign lines, inline foreign words).
  an old label   "cer_relaxed" (scene3_gaps) is judged as "signal".

A failed row gets one result line {"status": "error", "error_kind": "qc", "error": "qc: <reasons>"} appended, so encode and
extract_targets skip it. Writes RUN/scores/v4_qc.json: kept and rejected by kind and by reason, and the length-ratio
quantiles by kind (to see a speaking-rate bias before the full run).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

FPS = 21.533203125  # 44100 / 2048, the codec frame rate (scene3_synth.FPS)
MAX_CER = 0.10
RATIO = (0.45, 2.2)


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def seconds_of(result: dict) -> float | None:
    if result.get("duration_s") is not None:
        return float(result["duration_s"])
    if result.get("completion_tokens") is not None:
        return float(result["completion_tokens"]) / FPS
    return None


def judge(request: dict, result: dict, signal: dict | None, cer: dict | None, *, max_cer: float = MAX_CER,
          ratio: tuple[float, float] = RATIO) -> tuple[list[str], float | None]:
    """(reasons it fails, length ratio). No reason: keep."""
    meta = request.get("meta") or {}
    why = []
    if result.get("finish_reason") != "eos":
        why.append(f"finish {result.get('finish_reason')}")
    if signal is None:
        why.append("signal: no signal-check row")
    elif signal.get("flagged"):
        why.append("signal: " + ", ".join(signal.get("reasons") or []))
    expected = meta.get("expected_seconds", meta.get("est_seconds"))
    got = seconds_of(result)
    r = None
    if not expected or got is None:
        why.append("length: no expected or measured seconds")
    else:
        r = got / float(expected)
        if not ratio[0] <= r <= ratio[1]:
            why.append(f"length ratio {r:.2f} outside {ratio[0]}-{ratio[1]}")
    if meta.get("qc", "cer") == "cer":
        value = (cer or {}).get("cer")
        if value is None:
            why.append("cer: no score")
        elif value > max_cer:
            why.append(f"cer {value:.3f} > {max_cer}")
    return why, r


def apply(run: Path, *, max_cer: float = MAX_CER, ratio: tuple[float, float] = RATIO, dry_run: bool = False) -> dict:
    run = Path(run)
    requests = _jsonl(run / "requests.jsonl")
    latest = {}
    for row in _jsonl(run / "results.jsonl"):
        latest[row["id"]] = row
    signal = {r["id"]: r for r in _jsonl(run / "scores" / "signal.jsonl")}
    cer = {r["id"]: r for r in _jsonl(run / "scores" / "cer.jsonl")}
    kept, rejected, reasons = Counter(), Counter(), Counter()
    ratios: dict[str, list[float]] = defaultdict(list)
    out = []
    for item in requests:
        result = latest.get(item["id"])
        if not result or result.get("status") != "ok":
            continue
        kind = (item.get("meta") or {}).get("kind", "-")
        why, r = judge(item, result, signal.get(item["id"]), cer.get(item["id"]), max_cer=max_cer, ratio=ratio)
        if r is not None:
            ratios[kind].append(r)
        if why:
            rejected[kind] += 1
            reasons.update(w.split(" ")[0].rstrip(":") for w in why)
            out.append({"id": item["id"], "status": "error", "wav": None, "finish_reason": None, "error_kind": "qc",
                        "error": "qc: " + "; ".join(why), "attempts": 1})
        else:
            kept[kind] += 1

    def quantiles(values):
        values = sorted(values)
        return {q: round(values[min(len(values) - 1, int(q * len(values)))], 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}

    summary = {"run": str(run), "max_cer": max_cer, "ratio": list(ratio), "kept": dict(kept), "rejected": dict(rejected),
               "reasons": dict(reasons), "length_ratio": {k: quantiles(v) for k, v in sorted(ratios.items())}, "dry_run": dry_run}
    if not dry_run:
        if out:
            with open(run / "results.jsonl", "a", encoding="utf-8") as f:
                f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in out)
        (run / "scores").mkdir(exist_ok=True)
        (run / "scores" / "v4_qc.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.v4_qc", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--run", required=True, type=Path)
    a.add_argument("--max-cer", type=float, default=MAX_CER)
    a.add_argument("--ratio", default=f"{RATIO[0]},{RATIO[1]}")
    a.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    low, high = (float(x) for x in args.ratio.split(","))
    print(json.dumps(apply(args.run, max_cer=args.max_cer, ratio=(low, high), dry_run=args.dry_run), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

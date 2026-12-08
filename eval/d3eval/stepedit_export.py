"""Blind judging for Step-Audio-Edit (Chinese): export a manifest for the judge, then score its answers.

export:
    python -m d3eval.stepedit_export export --run <run dir> [--run <run dir> ...] [--system NAME ...]
        --out <export dir> --key <key file> [--seed N]
  <export dir>/manifest.jsonl   one row per take, shuffled. Row: {opaque_id, wav, task, labels, prompt, text}.
  <export dir>/wavs/<opaque_id>.wav   copies of the takes (no links).
  <key file>                    PRIVATE. Row: {opaque_id, system, iteration, task, item, row_id, bench_id,
                                speaker, target, run_dir}. It must sit outside <export dir>; export refuses otherwise.
  Nothing in the export dir names a system, an iteration, a target or a run. The text is the benchmark gen_text,
  never the request text, which carries the note. Paralinguistic rows carry the benchmark label in the text
  and the checklist, as the official judge needs.

answers (written by the judge, one JSON object per line):
    {"opaque_id": "...", "label": "happy"}     emotion and style
    {"opaque_id": "...", "score": 2}           paralinguistic, 1..3
  An answer that is not a valid label or score is dropped and counted, as gemini_infer.py drops it.

score:
    python -m d3eval.stepedit_export score --key <key file> --answers <answers.jsonl> [--out scores.json]
  Emotion and style accuracy per iteration, and the paralinguistic mean per iteration, per system, mirroring
  get_gemini_emotion_style_acc.py and get_gemini_paralingustic_score.py (see the functions below).
  Numbers:
    emotion          valid = one of the six labels of gemini_prompt.json. Deviation: an answer "None" is dropped;
                     gemini_infer.py L175 keeps it and the script counts it as a miss. The emotion prompt does not
                     list "None", so this should not occur.
    style            THE PRIMARY NUMBER (agy 12-02): the report's rule (valid = one of the seven target styles, any
                     other answer not counted) plus the script's STYLE_ALIAS (act_cute -> act_coy, whisper (ASMR) -> whisper).
    style_literal    the seven-label rule without the aliases.
    style_official   gemini_infer.py's filter (labels or "None") then the script's match; "None" counts as a miss.
  Pairs with no valid takes (speaker, style) are left out of the average in every style variant.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from d3eval.runfiles import RunDir
from d3eval.stepedit import (
    BENCH_DIR,
    EMOTION_TARGETS,
    STYLE_ALIAS,
    STYLE_TARGETS,
    judge_spec,
    load_prompts,
)

# "none" is the official stage-1 answer that passes gemini_infer.py L175 for style.
OFFICIAL_NONE = "None"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def export(runs: list[tuple[str, Path]], out_dir: Path, key_path: Path, seed: int | None,
           bench_dir: Path = BENCH_DIR) -> int:
    out_dir = Path(out_dir)
    key_path = Path(key_path)
    if out_dir.resolve() in key_path.resolve().parents:
        raise ValueError(f"the key file {key_path} must sit outside the export dir {out_dir}")
    if (out_dir / "manifest.jsonl").exists():
        raise FileExistsError(f"{out_dir}/manifest.jsonl exists; export to a new directory")
    if key_path.exists():
        raise FileExistsError(f"{key_path} exists; the answers of that export need it, use a new key path")
    prompts = load_prompts(bench_dir)
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    entries: list[tuple[dict[str, Any], dict[str, Any], Path]] = []  # (manifest row, key row, source wav)
    used: set[str] = set()
    seen: set[tuple] = set()  # (system, task, item, iteration): two runs under one system name would pool
    for system, run_path in runs:
        run = RunDir(run_path.resolve())
        results = run.latest_results()
        for req in run.read_requests():
            meta = req["meta"]
            res = results.get(req["id"])
            wav = run.wav_path(req["id"])
            if res is None or res.get("status") != "ok" or not wav.is_file():
                continue
            slot = (system, meta["task"], meta["item"], meta["iteration"])
            if slot in seen:
                raise ValueError(f"{slot} appears twice (two runs with system name {system!r}?); name the systems apart")
            seen.add(slot)
            oid = _new_id(rng, used)
            spec = judge_spec(meta["task"], meta["gen_text"], prompts)
            para = meta["task"] == "paralinguistic"
            manifest = {
                "opaque_id": oid, "wav": f"wavs/{oid}.wav", "task": meta["task"],
                "prompt": spec["prompt"],
                # The prompt decides what the judge may answer (for style, any style it lists, or "None").
                # Only answers in filter_labels are counted, as gemini_infer.py keeps them.
                "filter_labels": spec["labels"],
                "answer_policy": "score 1-3 as the prompt says" if para else
                                 "answer as the prompt says; counted only if the answer is in filter_labels",
                # emotion and style: the official call sends the prompt and the audio only, and every text belongs
                # to one target, so the text would give the target away. Paralinguistic prompts quote the text.
                "text": meta["gen_text"] if para else None,
                "text_in_judge_prompt": para,
            }
            key = {"opaque_id": oid, "system": system, "iteration": meta["iteration"], "task": meta["task"],
                   "item": meta["item"], "row_id": req["id"], "bench_id": meta["bench_id"],
                   "speaker": meta["speaker"], "target": meta["target"], "run_dir": run.path.as_posix()}
            entries.append((manifest, key, wav))
    rng.shuffle(entries)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wavs").mkdir(exist_ok=True)
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for manifest, _, wav in entries:
            shutil.copyfile(wav, out_dir / manifest["wav"])
            f.write(json.dumps(manifest, ensure_ascii=False) + "\n")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with open(key_path, "w", encoding="utf-8", newline="\n") as f:
        for _, key, _ in entries:
            f.write(json.dumps(key, ensure_ascii=False) + "\n")
    print(f"exported {len(entries)} takes to {out_dir}; key {key_path}")
    return len(entries)


def _new_id(rng: random.Random, used: set[str]) -> str:
    """A random opaque id; rng is SystemRandom unless a seed was given (tests)."""
    while True:
        oid = f"ob-{rng.getrandbits(48):012x}"
        if oid not in used:
            used.add(oid)
            return oid


# ---- scoring -------------------------------------------------------------------------------------------------

def emotion_hit(label: str, target: str) -> tuple[bool, bool]:
    """(valid, hit) for an emotion answer: valid means one of the six labels of gemini_prompt.json."""
    valid = label in ("natural", *EMOTION_TARGETS)
    return valid, valid and label == target


def style_hit_literal(label: str, target: str) -> tuple[bool, bool]:
    """The task's rule (report 5.6): count only takes named with one of the seven target styles, exactly.
    Any other answer, including "None" and the prompt's other styles, is not counted."""
    valid = label in STYLE_TARGETS
    return valid, valid and label == target


def style_hit_alias(label: str, target: str) -> tuple[bool, bool]:
    """Literal rule plus the script's two aliases (act_cute -> act_coy, whisper (ASMR) -> whisper). Reported
    as its own number: the aliases are our reading of get_gemini_emotion_style_acc.py L65, not the task's rule."""
    canonical = STYLE_ALIAS.get(label, label)
    valid = canonical in STYLE_TARGETS
    return valid, valid and canonical == target


def style_hit_official(label: str, target: str) -> tuple[bool, bool]:
    """gemini_infer.py L175 keeps style answers in the labels or "None"; get_gemini_emotion_style_acc.py L65 then
    matches. The aliases there are only reached by answers that stage 1 already dropped, so they never count."""
    valid = label in STYLE_TARGETS or label == OFFICIAL_NONE
    hit = label == target or (label == "act_cute" and target == "act_coy") or (label == "whisper (ASMR)" and target == "whisper")
    return valid, valid and hit


def _macro(per_pair: dict[tuple[str, str], list[int]]) -> float | None:
    """Mean over speakers of the mean over their (style) pairs with valid takes, as the official Excel rows."""
    by_speaker: dict[str, list[float]] = defaultdict(list)
    for (speaker, _), (hits, valid) in per_pair.items():
        if valid:
            by_speaker[speaker].append(hits / valid)
    if not by_speaker:
        return None
    speaker_means = [sum(v) / len(v) for v in by_speaker.values()]
    return sum(speaker_means) / len(speaker_means)


def score_accuracy(key_rows: list[dict[str, Any]], answers: dict[str, dict[str, Any]], task: str, hit_fn) -> dict[str, Any]:
    per_pair: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    total = valid = hits = dropped = missing = 0
    for row in key_rows:
        total += 1
        answer = answers.get(row["opaque_id"])
        if answer is None:
            missing += 1
            continue
        label = answer.get("label")
        if not isinstance(label, str):
            dropped += 1
            continue
        ok, hit = hit_fn(label, row["target"])
        if not ok:
            dropped += 1
            continue
        valid += 1
        hits += int(hit)
        pair = per_pair[(row["speaker"], row["target"])]
        pair[0] += int(hit)
        pair[1] += 1
    return {"accuracy": _macro(per_pair), "micro": (hits / valid) if valid else None,
            "hits": hits, "valid": valid, "dropped": dropped, "missing": missing, "total": total,
            "pairs": sum(1 for v in per_pair.values() if v[1])}


def score_paralinguistic(key_rows: list[dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_speaker: dict[str, list[float]] = defaultdict(list)
    total = dropped = missing = 0
    for row in key_rows:
        total += 1
        answer = answers.get(row["opaque_id"])
        if answer is None:
            missing += 1
            continue
        try:
            score = float(answer.get("score"))
        except (TypeError, ValueError):
            dropped += 1
            continue
        if not 1 <= score <= 3:
            dropped += 1
            continue
        by_speaker[row["speaker"]].append(score)
    scores = [s for v in by_speaker.values() for s in v]
    means = [sum(v) / len(v) for v in by_speaker.values()]
    return {"mean": (sum(means) / len(means)) if means else None,
            "micro": (sum(scores) / len(scores)) if scores else None,
            "valid": len(scores), "dropped": dropped, "missing": missing, "total": total}


def score_system(key_rows: list[dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Metrics of one system's rows, per iteration. style (seven-label rule with the script's aliases) is the
    primary number; style_literal and style_official are reported beside it under their own names."""
    result: dict[str, Any] = {"emotion": {}, "style": {}, "style_literal": {}, "style_official": {}, "paralinguistic": {}}
    for it in sorted({r["iteration"] for r in key_rows if r["task"] in ("emotion", "style")}):
        emo = [r for r in key_rows if r["task"] == "emotion" and r["iteration"] == it]
        sty = [r for r in key_rows if r["task"] == "style" and r["iteration"] == it]
        if emo:
            result["emotion"][it] = score_accuracy(emo, answers, "emotion", emotion_hit)
        if sty:
            result["style"][it] = score_accuracy(sty, answers, "style", style_hit_alias)
            result["style_literal"][it] = score_accuracy(sty, answers, "style", style_hit_literal)
            result["style_official"][it] = score_accuracy(sty, answers, "style", style_hit_official)
    for it in sorted({r["iteration"] for r in key_rows if r["task"] == "paralinguistic"}):
        para = [r for r in key_rows if r["task"] == "paralinguistic" and r["iteration"] == it]
        result["paralinguistic"][it] = score_paralinguistic(para, answers)
    return result


def score(key_rows: list[dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """{"systems": {system: score_system(...)}}. Systems are never pooled. answers maps opaque_id to
    {"label": ...} (emotion, style) or {"score": ...} (paralinguistic)."""
    known = {row["opaque_id"] for row in key_rows}
    unknown = sorted(set(answers) - known)
    if unknown:
        raise ValueError(f"{len(unknown)} answers name opaque ids that are not in the key, e.g. {unknown[:3]}")
    systems = sorted({row["system"] for row in key_rows})
    return {"systems": {s: score_system([r for r in key_rows if r["system"] == s], answers) for s in systems}}


def read_answers(path: Path) -> dict[str, dict[str, Any]]:
    answers: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        oid = row.get("opaque_id")
        if oid in answers:
            raise ValueError(f"{path}: two answers for {oid}")
        answers[oid] = row
    return answers


def _print(result: dict[str, Any]) -> None:
    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}"

    for system, res in result["systems"].items():
        print(f"== system {system}")
        for name in ("emotion", "style", "style_literal", "style_official"):
            for it, m in res[name].items():
                print(f"{name:15s} iter {it}: acc {pct(m['accuracy'])}  micro {pct(m['micro'])}  "
                      f"valid {m['valid']}/{m['total']} dropped {m['dropped']} missing {m['missing']} "
                      f"pairs {m['pairs']}")
        for it, m in res["paralinguistic"].items():
            mean = "-" if m["mean"] is None else f"{m['mean']:.3f}"
            print(f"paralinguistic  iter {it}: mean {mean}  valid {m['valid']}/{m['total']} "
                  f"dropped {m['dropped']} missing {m['missing']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("--run", type=Path, action="append", required=True)
    pe.add_argument("--system", action="append", default=None, help="one per --run; default: run.json model_tag or the dir name")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--key", type=Path, required=True)
    pe.add_argument("--seed", type=int, default=None, help="for tests; omit for a random export")
    pe.add_argument("--bench", type=Path, default=BENCH_DIR)
    ps = sub.add_parser("score")
    ps.add_argument("--key", type=Path, required=True)
    ps.add_argument("--answers", type=Path, required=True)
    ps.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "export":
        systems = args.system or [_system_of(p) for p in args.run]
        if len(systems) != len(args.run):
            raise SystemExit("give one --system per --run, or none")
        export(list(zip(systems, args.run)), args.out, args.key, args.seed, args.bench)
    else:
        key_rows = _load_jsonl(args.key)
        result = score(key_rows, read_answers(args.answers))
        _print(result)
        if args.out is not None:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


def _system_of(run_path: Path) -> str:
    run_json = Path(run_path) / "run.json"
    if run_json.is_file():
        tag = json.loads(run_json.read_text(encoding="utf-8")).get("model_tag")
        if tag:
            return str(tag)
    return Path(run_path).name


if __name__ == "__main__":
    sys.exit(main())

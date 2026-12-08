"""Check generated + scored scene3 run dirs, per category.

    python -m d3eval.scene3_check --run RUN [--run RUN ...] --out summary.json

A run dir is what d3eval.scene3_requests wrote a category to, after generation (results.jsonl, wavs/) and scoring
(scores/cer.jsonl, optionally scores/sim.jsonl from d3eval.score). Runs are grouped into systems by run.json model_tag
(a run without one is its own system, named by its directory), so the run dirs of one system's nine categories give one
table; the categories come from request meta.category. Runs that share a tag but hold the same request id (two student
checkpoints get the same default tag) are not pooled: each is named "<tag> [<run dir name>]". Both results.jsonl and the
score files are append-only: the last row of an id counts. A missing score file makes that metric null, not an error.

Per category:
  n_ok / n_failed        generated with a wav on disk / everything else (error, no result, wav missing)
  cer_mean_pct, cer_over_10pct   over the items that have a cer row; the count is cer > 0.10
  cue_leak               hyp text has Latin letters while cer_text has none (a cue or tag was read aloud)
  length_over / length_under     wav longer than 2.5x / shorter than 0.4x the estimate (loop or overrun / cut off)
  cps_mean               cer_text characters per second of audio
  sim_mean               mean of scores/sim.jsonl (similarity to the first reference)
  phoneme_tag: focus_all_share (every focus word appears literally in the hyp), focus_char_share (focus characters found)
                 and focus_pinyin_share (literal or as its pinyin: a followed tag may be written as a homophone)
  variants               ref_annotated by name_on_reference, expressiveness_sweep by expressiveness, multi_speaker by has_history
What CER cannot see: a wrong polyphone reading (the characters transcribe back the same) and a mispronounced tagged word
that paraformer still writes correctly; the Japanese, English and dialect items have a noisy CER. Listen to those.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from d3eval.runfiles import RunDir, read_jsonl
from d3eval.scene3_requests import estimate_seconds, extract_events, spoken_units

OVER_FACTOR = 2.5
UNDER_FACTOR = 0.4
CER_BAD = 0.10
VARIANT_KEY = {"ref_annotated": "name_on_reference", "expressiveness_sweep": "expressiveness", "multi_speaker": "has_history"}

_LATIN = re.compile(r"[A-Za-z]")


def has_cue_leak(cer_text: str, hyp_text: str | None) -> bool:
    """The words to speak have no Latin letters but the transcription does: a cue, tag name or event was read aloud."""
    return bool(hyp_text) and not _LATIN.search(cer_text or "") and bool(_LATIN.search(hyp_text))


def _last_by_id(path: Path) -> dict[str, dict] | None:
    """The last row per id of a score file; None when the file does not exist."""
    if not path.is_file():
        return None
    return {row["id"]: row for row in read_jsonl(path)}


def _wav_seconds(path: Path) -> float | None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate) if info.samplerate else None
    except Exception:
        return None


def load_run(run_dir: Path) -> tuple[str, list[dict]]:
    """(system name, one record per request of the run)."""
    run = RunDir(run_dir)
    info = run.read_run() or {}
    system = info.get("model_tag") or Path(run_dir).name
    latest = run.latest_results()
    cer = _last_by_id(run.scores_dir / "cer.jsonl")
    sim = _last_by_id(run.scores_dir / "sim.jsonl")
    records = []
    for request in run.read_requests():
        uid = request["id"]
        meta = request.get("meta") or {}
        result = latest.get(uid)
        wav = None
        if result and result.get("status") == "ok" and result.get("wav"):
            candidate = run.path / result["wav"]
            wav = candidate if candidate.is_file() else None
        duration = None
        if wav is not None:
            duration = _wav_seconds(wav)
            if duration is None and isinstance(result.get("duration_s"), (int, float)):
                duration = float(result["duration_s"])
        cer_text = meta.get("cer_text") or ""
        events = extract_events(request.get("text") or "")
        cer_row = None if cer is None else cer.get(uid)
        sim_row = None if sim is None else sim.get(uid)
        records.append({
            "id": uid,
            "category": meta.get("category") or "unknown",
            "ok": wav is not None,
            "duration": duration,
            "estimate": estimate_seconds(cer_text, events),
            "units": spoken_units(cer_text),
            "cer_text": cer_text,
            "cer": cer_row.get("cer") if cer_row else None,
            "hyp": cer_row.get("hyp_text") if cer_row else None,
            "sim": sim_row.get("sim") if sim_row else None,
            "focus": meta.get("focus"),
            "focus_pinyin": meta.get("focus_pinyin"),
            "meta": meta,
        })
    return system, records


def _mean(values: list[float], digits: int = 3) -> float | None:
    return round(sum(values) / len(values), digits) if values else None


def category_stats(records: list[dict], category: str) -> dict:
    ok = [r for r in records if r["ok"]]
    scored = [r for r in ok if r["cer"] is not None]
    timed = [r for r in ok if r["duration"] is not None and r["estimate"] > 0]
    over = sum(1 for r in timed if r["duration"] > OVER_FACTOR * r["estimate"])
    under = sum(1 for r in timed if r["duration"] < UNDER_FACTOR * r["estimate"])
    cps = [r["units"] / r["duration"] for r in timed if r["duration"] > 0]
    sims = [r["sim"] for r in ok if r["sim"] is not None]
    stats = {
        "n_total": len(records),
        "n_ok": len(ok),
        "n_failed": len(records) - len(ok),
        "n_cer_scored": len(scored),
        "cer_mean_pct": _mean([100 * r["cer"] for r in scored], 2),
        "cer_over_10pct": sum(1 for r in scored if r["cer"] > CER_BAD) if scored else None,
        "cue_leak": sum(1 for r in scored if has_cue_leak(r["cer_text"], r["hyp"])) if scored else None,
        "length_over": over if timed else None,
        "length_under": under if timed else None,
        "length_anomalies": over + under if timed else None,
        "cps_mean": _mean(cps, 2),
        "n_sim_scored": len(sims),
        "sim_mean": _mean(sims, 3),
    }
    if category == "phoneme_tag":
        stats.update(_focus_stats([r for r in scored if r["focus"] and r["hyp"] is not None]))
    key = VARIANT_KEY.get(category)
    if key:
        values = sorted({str(r["meta"].get(key)) for r in records})
        stats["variants"] = {
            f"{key}={value}": _variant_stats([r for r in records if str(r["meta"].get(key)) == value]) for value in values
        }
    return stats


def _hyp_syllables(hyp: str) -> list[str] | None:
    """Toned pinyin syllables of a transcription (None when pypinyin is not installed)."""
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return None
    return lazy_pinyin(hyp, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: list(s))


def _contains_run(sequence: list[str], run: list[str]) -> bool:
    n = len(run)
    return bool(n) and any(sequence[i : i + n] == run for i in range(len(sequence) - n + 1))


def _focus_stats(rows: list[dict]) -> dict:
    """phoneme_tag: was the tag followed. A tag replaces the characters, so the model only has the pinyin and paraformer
    may write a homophone (xie4 as 谢, not the intended 解). Three readings:
      focus_all_share     every focus word appears literally in the hyp
      focus_char_share    the share of focus characters that appear in the hyp
      focus_pinyin_share  every focus word is there literally or as its pinyin syllables in a row in the hyp's pinyin
                          (homophones count); null when pypinyin is missing"""
    if not rows:
        return {"focus_all_share": None, "focus_char_share": None, "focus_pinyin_share": None, "n_focus_scored": 0}
    all_found, followed, char_shares = 0, 0, []
    tolerant = True
    for r in rows:
        words = r["focus"] if isinstance(r["focus"], list) else [r["focus"]]
        readings = r.get("focus_pinyin") or []
        all_found += all(w in r["hyp"] for w in words)
        chars = [c for w in words for c in w]
        char_shares.append(sum(c in r["hyp"] for c in chars) / len(chars))
        syllables = _hyp_syllables(r["hyp"])
        if syllables is None:
            tolerant = False
            continue
        followed += all(
            w in r["hyp"] or (i < len(readings) and _contains_run(syllables, readings[i].split())) for i, w in enumerate(words)
        )
    return {
        "focus_all_share": round(all_found / len(rows), 3),
        "focus_char_share": _mean(char_shares, 3),
        "focus_pinyin_share": round(followed / len(rows), 3) if tolerant else None,
        "n_focus_scored": len(rows),
    }


def _variant_stats(records: list[dict]) -> dict:
    ok = [r for r in records if r["ok"]]
    scored = [r for r in ok if r["cer"] is not None]
    timed = [r for r in ok if r["duration"]]
    return {
        "n_ok": len(ok),
        "cer_mean_pct": _mean([100 * r["cer"] for r in scored], 2),
        "cps_mean": _mean([r["units"] / r["duration"] for r in timed], 2),
        "sim_mean": _mean([r["sim"] for r in ok if r["sim"] is not None], 3),
    }


def _split_shared_tags(loaded: list[tuple[str, Path, list[dict]]]) -> list[tuple[str, Path, list[dict]]]:
    """Two runs with the same model_tag that both hold the same request id are two systems that happen to share a tag (two
    student checkpoints get the same default tag): name each of those runs by its directory instead of pooling them."""
    by_tag: dict[str, list[int]] = {}
    for index, (tag, _, _) in enumerate(loaded):
        by_tag.setdefault(tag, []).append(index)
    renamed = list(loaded)
    for tag, indices in by_tag.items():
        seen: set[str] = set()
        clash = False
        for index in indices:
            ids = {r["id"] for r in loaded[index][2]}
            clash = clash or bool(seen & ids)
            seen |= ids
        if clash:
            for index in indices:
                _, path, records = loaded[index]
                renamed[index] = (f"{tag} [{path.name}]", path, records)
    return renamed


def check_runs(run_dirs: list[Path]) -> dict:
    systems: dict[str, list[dict]] = {}
    runs = {}
    loaded = []
    for path in run_dirs:
        system, records = load_run(Path(path))
        loaded.append((system, Path(path), records))
    for system, path, records in _split_shared_tags(loaded):
        systems.setdefault(system, []).extend(records)
        runs.setdefault(system, []).append(path.as_posix())
    result = {"thresholds": {"length_over_factor": OVER_FACTOR, "length_under_factor": UNDER_FACTOR, "cer_bad": CER_BAD},
              "systems": {}}
    for system, records in systems.items():
        categories = sorted({r["category"] for r in records})
        result["systems"][system] = {
            "runs": runs[system],
            "categories": {c: category_stats([r for r in records if r["category"] == c], c) for c in categories},
        }
    return result


def _cell(value, spec: str = "") -> str:
    return "-" if value is None else format(value, spec)


def format_table(summary: dict) -> str:
    lines = []
    for system, body in summary["systems"].items():
        lines.append(f"system {system}")
        header = f"{'category':<21}{'ok/n':>7}{'CER%':>7}{'>10%':>5}{'leak':>5}{'long':>5}{'short':>6}{'cps':>6}{'SIM':>7}{'focus':>7}"
        lines.append(header)
        for category, s in body["categories"].items():
            lines.append(
                f"{category:<21}{s['n_ok']:>3}/{s['n_total']:<3}"
                f"{_cell(s['cer_mean_pct'], '.1f'):>7}{_cell(s['cer_over_10pct']):>5}{_cell(s['cue_leak']):>5}"
                f"{_cell(s['length_over']):>5}{_cell(s['length_under']):>6}{_cell(s['cps_mean'], '.1f'):>6}"
                f"{_cell(s['sim_mean'], '.3f'):>7}{_cell(s.get('focus_pinyin_share'), '.2f'):>7}"
            )
            for name, v in (s.get("variants") or {}).items():
                lines.append(
                    f"  {name:<19}{v['n_ok']:>3}    {_cell(v['cer_mean_pct'], '.1f'):>7}{'':>25}"
                    f"{_cell(v['cps_mean'], '.1f'):>6}{_cell(v['sim_mean'], '.3f'):>7}"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.scene3_check", description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, action="append", required=True, help="a generated and scored run dir (repeat)")
    parser.add_argument("--out", type=Path, required=True, help="summary json")
    args = parser.parse_args(argv)
    summary = check_runs(args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_table(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

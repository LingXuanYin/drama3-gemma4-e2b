"""Score a Ming-Freeform run directory (CosyEdit protocol, report 5.5): CER, SIM, MAED, per op and per split.

Per item (a request row of the run's requests.jsonl whose meta has cer_text, source_wav, split, op):
- CER: Paraformer-zh transcribes the generated wav (zhconv to zh-cn, as Ming's run_wer.py), and it is scored against
  meta.cer_text (= the target text) with Ming's Chinese normalisation (characterize below, from eval_wer.py).
  Two aggregations are reported: micro (sum of edits over sum of reference tokens, eval_wer.py) and macro (the mean
  of per-item rates, average_wer.py). The primary number is micro.
- SIM: the official WavLM-large + ECAPA cosine between the generated wav and meta.source_wav (sim.py).
- MAED: |DNSMOS P.835 OVRL of the generated wav - OVRL of the source wav| (badcase.acoustic's speechmos loader),
  averaged over items. The source's OVRL is computed once per source wav.

Models are loaded lazily by the default_* loaders; the tests inject stub scorers. A failing scorer marks only its
own metric for that item (with a reason); the other metrics still count.

Normalisation difference from d3eval/cer.py (checked against Ming's scripts, not run):
- Ming's eval_wer.py characterize() removes only its own punctuation list (puncts below), so an unlisted mark such as
  curly quotes, dashes, ellipsis or ASCII punctuation stays as a token; cer.py strips all of zhon + ASCII punctuation.
- Ming keeps a run of ASCII letters and digits as one token ("2024" counts as one word); cer.py splits every character.
- Ming's <...> tags are removed (remove_tag), cer.py removes <|...|> and [...] tags from the reference.
- Ming's headline is the micro corpus WER of eval_wer.py; cer.py averages per item (average_wer.py). Both are reported here.

CLI:
    python -m d3eval.ming_score --run <run dir> [--device cuda] [--threads 8] [--no-sim] [--no-dnsmos]
writes <run>/scores/ming.jsonl (one row per request, overwritten) and <run>/scores/ming-summary.json.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Callable

from jiwer import compute_measures

from d3eval.runfiles import RunDir

OP_ORDER = ("deletion", "insertion", "substitution")
SPLIT_ORDER = ("basic", "open")

# eval_wer.py's puncts and spacelist, copied as written.
MING_PUNCTS = frozenset(["!", ",", "?", "、", "。", "！", "，", "；", "？", "：", "「", "」", "︰", "『", "』", "《", "》", "|"])
MING_SPACES = frozenset([" ", "\t", "\r", "\n"])


def stripoff_tags(x: str) -> str:
    """eval_wer.py stripoff_tags: drop everything from '<' to the next '>'."""
    if not x:
        return ""
    chars = []
    i, n = 0, len(x)
    while i < n:
        if x[i] == "<":
            while i < n and x[i] != ">":
                i += 1
            i += 1
        else:
            chars.append(x[i])
            i += 1
    return "".join(chars)


def characterize(string: str) -> list[str]:
    """eval_wer.py characterize(): Chinese characters one by one; a run of other non-space characters (ASCII letters,
    digits, marks not in MING_PUNCTS) stays together up to the next space, non-ASCII character or '>' tag end."""
    res = []
    i = 0
    while i < len(string):
        char = string[i]
        if char in MING_PUNCTS:
            i += 1
            continue
        cat1 = unicodedata.category(char)
        if cat1 == "Zs" or cat1 == "Cn" or char in MING_SPACES:
            i += 1
            continue
        if cat1 == "Lo":
            res.append(char)
            i += 1
        else:
            sep = ">" if char == "<" else " "
            j = i + 1
            while j < len(string):
                c = string[j]
                if ord(c) >= 128 or (c in MING_SPACES) or (c == sep):
                    break
                j += 1
            if j < len(string) and string[j] == ">":
                j += 1
            res.append(string[i:j])
            i = j
    return res


def ming_tokens(text: str) -> list[str]:
    """Tokens after eval_wer.py's normalize (case-insensitive, tags removed, empty tokens dropped)."""
    tokens = []
    for token in characterize(text or ""):
        x = stripoff_tags(token.upper())
        if x:
            tokens.append(x)
    return tokens


def ming_counts(reference: str, hypothesis: str) -> dict:
    """Edit counts of hypothesis against reference under Ming's normalisation (word level over the tokens)."""
    ref = ming_tokens(reference)
    if not ref:
        raise ValueError("empty reference after normalization")
    hyp = ming_tokens(hypothesis)
    measures = compute_measures(" ".join(ref), " ".join(hyp))
    return {
        "sub": int(measures["substitutions"]),
        "del": int(measures["deletions"]),
        "ins": int(measures["insertions"]),
        "ref_len": len(ref),
        "ref_tokens": ref,
        "hyp_tokens": hyp,
    }


def edit_rate(counts: dict) -> float:
    return (counts["sub"] + counts["del"] + counts["ins"]) / counts["ref_len"]


def paraformer_text(model, wav: Path) -> tuple[str, str | None]:
    """Paraformer-zh's text for a wav, as Ming's run_asr: zhconv to zh-cn; an exception gives "" (a full deletion),
    and the error text is returned with it so the row shows it."""
    from d3eval.audio import is_empty_audio
    import zhconv

    if is_empty_audio(wav):
        return "", "empty audio"
    try:
        res = model.generate(input=str(wav), batch_size_s=300)
        text = res[0]["text"] if res else ""
        return zhconv.convert(text or "", "zh-cn"), None
    except Exception as exc:  # Ming's run_asr turns any failure into an empty hypothesis
        return "", f"asr: {type(exc).__name__}: {exc}"


ASR_BATCH = 64


class ParaformerASR:
    """asr(wav) 同 paraformer_text；many(wavs) 一次分批转写（d3eval.cer.transcribe_batch，每批 ASR_BATCH 条），返回
    {wav: (text, error)}。空音频不交给识别器（同 paraformer_text）；一批出错时这批逐条重跑，坏的那条照 paraformer_text 记空。"""

    def __init__(self, model, batch: int = ASR_BATCH):
        self.model = model
        self.batch = batch

    def __call__(self, wav: Path) -> tuple[str, str | None]:
        return paraformer_text(self.model, wav)

    def many(self, wavs: list[Path]) -> dict[Path, tuple[str, str | None]]:
        from d3eval.audio import is_empty_audio
        from d3eval.cer import transcribe_batch
        import zhconv

        out: dict[Path, tuple[str, str | None]] = {}
        todo = []
        for wav in wavs:
            if is_empty_audio(wav):
                out[wav] = ("", "empty audio")
            else:
                todo.append(wav)
        for start in range(0, len(todo), self.batch):
            chunk = todo[start:start + self.batch]
            try:
                results = transcribe_batch(self.model, chunk, self.batch)
            except Exception:
                for wav in chunk:
                    out[wav] = paraformer_text(self.model, wav)
                continue
            for wav in chunk:
                result = results.get(wav.stem)
                out[wav] = (zhconv.convert((result or {}).get("text") or "", "zh-cn"), None)
        return out


def default_asr(device: str, threads: int) -> ParaformerASR:
    from d3eval.cer import open_paraformer
    from d3eval.paths import layout

    return ParaformerASR(open_paraformer(device, threads, lay=layout()))


def default_sim(device: str, threads: int):
    """CachedSim：参考音 embedding 只算一次，音频后台预读；可直接当 sim(gen, source) 调。"""
    from d3eval.paths import layout
    from d3eval.sim import load_official_sim

    return load_official_sim(layout(), device, threads)


class ParallelDnsmos:
    """Thread-safe parallel DNSMOS P.835 OVRL scorer: 1 intra-op ORT thread per worker across `workers` threads."""

    def __init__(self, model, sample_rate: int, read_fn, resample_fn, workers: int = 8):
        self._model = model
        self._sr = sample_rate
        self._read = read_fn
        self._resample = resample_fn
        self._workers = max(1, workers)

    def __call__(self, wav: Path) -> float:
        x, sr = self._read(wav)
        x16 = self._resample(x, sr)
        return float(self._model(x16, self._sr, False)["ovrl_mos"])

    def many(self, wavs: list[Path]) -> dict[Path, float | Exception]:
        from concurrent.futures import ThreadPoolExecutor

        unique = list(dict.fromkeys(wavs))

        def _one(w: Path) -> tuple[Path, float | Exception]:
            try:
                return w, self(w)
            except Exception as exc:
                return w, exc

        with ThreadPoolExecutor(self._workers) as pool:
            return dict(pool.map(_one, unique))


def default_dnsmos(threads: int) -> Callable[[Path], float]:
    """OVRL of a wav with the speechmos DNSMOS loader of badcase.acoustic, parallelized across `threads` workers."""
    from d3eval.badcase.acoustic import SAMPLE_RATE, _load_dnsmos, _resample_16k
    from d3eval.badcase.waveform import read_wav

    model = _load_dnsmos(1)
    return ParallelDnsmos(model, SAMPLE_RATE, read_wav, _resample_16k, workers=threads)


def score_run(
    run_dir: Path,
    *,
    asr: Callable[[Path], tuple[str, str | None]] | None,
    sim: Callable[[Path, Path], float] | None,
    dnsmos: Callable[[Path], float] | None,
) -> list[dict]:
    """One row per request, in requests.jsonl order. A None scorer leaves its metric unscored (reason says so)."""
    rd = RunDir(run_dir)
    results = rd.latest_results()
    source_ovrl: dict[str, float | str] = {}
    rows = []
    ok = [(rd.path / results[req["id"]]["wav"], req["meta"].get("source_wav")) for req in rd.read_requests()
          if (results.get(req["id"]) or {}).get("status") == "ok"]
    hyps = asr.many([wav for wav, _ in ok]) if asr is not None and hasattr(asr, "many") else None  # 一次分批转写
    if sim is not None and hasattr(sim, "prefetch"):
        sim.prefetch([(wav, Path(source)) for wav, source in ok if source])
    ovrl_map = (
        dnsmos.many([Path(source) for _, source in ok if source] + [wav for wav, _ in ok])
        if dnsmos is not None and hasattr(dnsmos, "many")
        else None
    )
    for req in rd.read_requests():
        meta = req["meta"]
        row = {"id": req["id"], "split": meta["split"], "op": meta["op"], "item_id": meta.get("item_id")}
        result = results.get(req["id"])
        if result is None:
            rows.append({**row, "generated": False, "reason": "not generated (no result row)"})
            continue
        if result.get("status") != "ok":
            rows.append({**row, "generated": False,
                         "reason": f"generation failed ({result.get('error_kind')}): {result.get('error')}"})
            continue
        row["generated"] = True
        wav = rd.path / result["wav"]

        if asr is None:
            row.update(cer=None, cer_reason="no ASR scorer")
        else:
            hyp, asr_error = hyps[wav] if hyps is not None else asr(wav)
            counts = ming_counts(meta["cer_text"], hyp)
            row.update(sub=counts["sub"], dele=counts["del"], ins=counts["ins"], ref_len=counts["ref_len"],
                       cer=edit_rate(counts), hyp_text=hyp, cer_reason=asr_error)

        if sim is None:
            row.update(sim=None, sim_reason="no SIM scorer")
        else:
            try:
                row.update(sim=float(sim(wav, Path(meta["source_wav"]))), sim_reason=None)
            except Exception as exc:
                row.update(sim=None, sim_reason=f"{type(exc).__name__}: {exc}")

        if dnsmos is None:
            row.update(maed=None, maed_reason="no DNSMOS scorer")
        else:
            try:
                src_key = meta["source_wav"]
                src_path = Path(src_key)
                if src_key not in source_ovrl:
                    if ovrl_map is not None and src_path in ovrl_map:
                        sv = ovrl_map[src_path]
                        if isinstance(sv, Exception):
                            raise sv
                        source_ovrl[src_key] = float(sv)
                    else:
                        source_ovrl[src_key] = float(dnsmos(src_path))
                if ovrl_map is not None and wav in ovrl_map:
                    gv = ovrl_map[wav]
                    if isinstance(gv, Exception):
                        raise gv
                    gen_ovrl = float(gv)
                else:
                    gen_ovrl = float(dnsmos(wav))
                row.update(maed=abs(gen_ovrl - source_ovrl[src_key]), ovrl_gen=gen_ovrl,
                           ovrl_src=source_ovrl[src_key], maed_reason=None)
            except Exception as exc:
                row.update(maed=None, maed_reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    return rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(rows: list[dict]) -> dict:
    """Per (split, op), per split, per op, and overall. CER micro and macro in percent; SIM and MAED means."""

    def summarise(group: list[dict]) -> dict:
        cer_rows = [r for r in group if r.get("cer") is not None]
        sim_rows = [r for r in group if r.get("sim") is not None]
        maed_rows = [r for r in group if r.get("maed") is not None]
        ref = sum(r["ref_len"] for r in cer_rows)
        edits = sum(r["sub"] + r["dele"] + r["ins"] for r in cer_rows)
        return {
            "items": len(group),
            "generated": sum(1 for r in group if r.get("generated")),
            "cer_n": len(cer_rows),
            "cer_micro_pct": 100.0 * edits / ref if ref else None,
            "cer_macro_pct": 100.0 * _mean([r["cer"] for r in cer_rows]) if cer_rows else None,
            "sub": sum(r["sub"] for r in cer_rows),
            "del": sum(r["dele"] for r in cer_rows),
            "ins": sum(r["ins"] for r in cer_rows),
            "ref_len": ref,
            "sim_n": len(sim_rows),
            "sim_mean": _mean([r["sim"] for r in sim_rows]),
            "maed_n": len(maed_rows),
            "maed_mean": _mean([r["maed"] for r in maed_rows]),
        }

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["op"])].append(row)
    out = {"per_split_op": {}, "per_split": {}, "per_op": {}, "overall": summarise(rows)}
    for split in SPLIT_ORDER:
        for op in OP_ORDER:
            if (split, op) in groups:
                out["per_split_op"][f"{split}/{op}"] = summarise(groups[(split, op)])
        split_rows = [r for r in rows if r["split"] == split]
        if split_rows:
            out["per_split"][split] = summarise(split_rows)
            # Table 8: "each cell averages deletion, insertion, and substitution" = the mean of the three per-op rates
            ops = [out["per_split_op"][f"{split}/{op}"] for op in OP_ORDER if f"{split}/{op}" in out["per_split_op"]]
            for key in ("cer_micro_pct", "cer_macro_pct"):
                values = [o[key] for o in ops if o.get(key) is not None]
                out["per_split"][split][f"{key}_mean_of_ops"] = sum(values) / len(values) if len(values) == len(OP_ORDER) else None
    for op in OP_ORDER:
        op_rows = [r for r in rows if r["op"] == op]
        if op_rows:
            out["per_op"][op] = summarise(op_rows)
    return out


def write_scores(run_dir: Path, rows: list[dict]) -> Path:
    scores = Path(run_dir) / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    with open(scores / "ming.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = aggregate(rows)
    (scores / "ming-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return scores / "ming-summary.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.ming_score", description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--no-sim", action="store_true")
    parser.add_argument("--no-dnsmos", action="store_true")
    args = parser.parse_args(argv)
    asr = default_asr(args.device, args.threads)
    sim = None if args.no_sim else default_sim(args.device, args.threads)
    dnsmos = None if args.no_dnsmos else default_dnsmos(args.threads)
    rows = score_run(args.run, asr=asr, sim=sim, dnsmos=dnsmos)
    path = write_scores(args.run, rows)
    print(f"scored {len(rows)} requests -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

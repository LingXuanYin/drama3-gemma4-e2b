"""Stage-2 gap requests for teacher synthesis: the abilities the Stage-2 student lacked data for (2026-12-06 audit).

    python -m datagen.scene3_gaps build --from RUN [--from RUN2 ...] --out DIR [--seed 0] [--counts kind=N,...]
    python -m datagen.scene3_gaps chain --out DIR --hist-run RUN [--hist-run RUN2 ...] --into DIR2
    python -m datagen.scene3_gaps subset --run RUN --keep N --out DIR [--seed 0] [--copy-codes]

build writes DIR/requests.jsonl (one teacher.batch_generate round: every kind, plus the history parts of the scene_hist kind),
DIR/scene_hist_pending.json (the scene_hist rows, waiting for their history audio) and DIR/manifest.json.
chain reads the ok takes of the history parts from the run dirs that generated DIR/requests.jsonl (one per shard) and writes
DIR2/requests.jsonl: the scene_hist rows with previous_takes (a second, smaller round). A row whose history part failed is
dropped and counted.
subset writes a run dir holding N of a run's ok samples (deterministic for the seed): requests and latest results of those ids,
run.json, and codes/ linked to the source's codes (--copy-codes copies the N files). For downsampling a run in the --runs mix.

Kinds (--counts, defaults in DEFAULT_COUNTS, 8,000 rows plus the history parts):
  lang_inline  a Chinese line with a few words wrapped in <english>/<japanese>/<korean>/<french>/<spanish>/<german>.
  lang_whole   a whole line in English, Japanese or Korean with a Chinese reference: the name is the pair
               [中文名|line-language name] on the line and on the reference (models_scene3.md "Put the character name first").
  dialect      Sichuan, Cantonese and Northeastern lines written in the dialect itself, no dialect tag or cue
               (models_scene3.md "Cross-language and accent"); meta.dialect says which.
  emotion      lines whose words carry one feeling, cued with that feeling (datagen.gap_banks.EMOTION_LINES); events and
               paired tags that fit it; a fifth switch once to a second feeling with its own lines and cue.
  nonverbal    half breathy / whisper lines (scene3_synth's breathy builder), half chat lines with nonverbal events between clauses.
  scene_hist   2-4 people, 1-4 history takes of 1-3 turns each before the current 2-5 turns. Every history take is its own
               request with the scene's references (id <row id>-hN); chain puts the takes into previous_takes in order.
Expressiveness: emotion and nonverbal 70-90, the rest from scene3_synth's registers. Sampling is s3.sampling_for(v).

QC note: CER on meta.cer_text does not fit every row. meta.qc says which check fits: "cer" (Mandarin text), "cer_relaxed"
(dialect and inline foreign words: the Mandarin ASR mishears them), "signal" (whole foreign lines and Cantonese: check
the signal only, or use an ASR of that language).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from datagen import gap_banks as banks
from datagen import scene3_synth as syn
from datagen.scene3_synth import (CUES, FPS, LONG_REF_FRAMES_MAX, PAIRED_BY_FAMILY, SCENE_REF_FRAMES_MAX, TRANSITIONS, UsageError, V_DIALOGUE, Builder,
                                  clauses_of, estimate, fits, make_arc, make_row, references_for, refs_info, render_line, s3,
                                  wrap_words)

DATASET = "scene3-gaps"
DEFAULT_COUNTS = {"lang_inline": 1200, "lang_whole": 800, "dialect": 1500, "emotion": 1800, "nonverbal": 700, "scene_hist": 2000}
KINDS = tuple(DEFAULT_COUNTS)
V_STRONG = (70, 75, 80, 85, 90)
INLINE_LANGS = (("english", 0.5), ("japanese", 0.33), ("korean", 0.06), ("french", 0.05), ("spanish", 0.03), ("german", 0.03))
WHOLE_LANGS = (("english", 0.55), ("japanese", 0.3), ("korean", 0.15))
DIALECTS = (("sichuan", 0.4), ("cantonese", 0.3), ("dongbei", 0.3))
SPEAKERS_K = ((2, 0.45), (3, 0.35), (4, 0.2))
HISTORY_TAKES = (1, 4)
HISTORY_TURNS = (1, 3)
CURRENT_TURNS = (2, 5)
EMOTION_PAIRED = {"fear": "nervous", "tender": "warm", "pleading": "sad"}  # banks without a PAIRED_BY_FAMILY entry of their own
DIALECT_CUES = ("casual", "relaxed, teasing", "lively, bright voice", "warm, relaxed", "casual, rising tone", "amused")
PENDING = "scene_hist_pending.json"


def weighted(rng: random.Random, pairs) -> str:
    return rng.choices([k for k, _ in pairs], weights=[w for _, w in pairs])[0]


def relabel(row: dict, kind: str, **meta) -> dict:
    row["meta"].update(ability=f"scene3_gap_{kind}", category=kind, kind=kind, dataset=DATASET, **meta)
    return row


class GapBuilder(Builder):
    """scene3_synth's builder with one method per gap kind. Every method returns a row without its id, or None."""

    def __init__(self, source, clips, seed: int):
        super().__init__(source, clips, seed)
        self.lines = {
            "emotion": {k: banks.lines(v) for k, v in banks.EMOTION_LINES.items()},
            "dialect": {k: banks.lines(v) for k, v in banks.DIALECT_LINES.items()},
            "whole": {k: banks.lines(v) for k, v in banks.WHOLE_LINES.items()},
        }

    def gap_single(self, rng, kind, body, name, v, register, *, qc, **meta) -> dict | None:
        row = self.single(rng, kind, body, name, v, register, **meta)
        return relabel(row, kind, qc=qc) if row else None

    def lang_inline(self, rng: random.Random) -> dict | None:
        lang = weighted(rng, INLINE_LANGS)
        words = banks.INLINE_WORDS[lang]
        sentences = self.source.chat_run(rng, rng.choice((0, 1, 1))) if rng.random() < 0.6 else []
        wrapped = []
        for template in rng.sample(banks.INLINE_TEMPLATES, rng.choice((1, 1, 2))):
            word = rng.choice(words)
            wrapped.append(word)
            sentences.append(template.replace("{W}", f"<{lang}>{word}</{lang}>"))
        if rng.random() < 0.5:
            rng.shuffle(sentences)
        switches = rng.choice((0, 0, 1))
        line = render_line(rng, clauses_of("".join(sentences)), make_arc(rng, switches + 1, tuple(CUES)), switches=switches)
        if re.findall(rf"<{lang}>(.*?)</{lang}>", line.body) != wrapped:  # the renderer never cuts inside a tag pair
            return None
        return self.gap_single(rng, "lang_inline", line.body, self.name(rng), self.v_for(rng, "dialogue"), "dialogue",
                               qc="cer_relaxed" if lang == "english" else "signal", lang=lang, words=wrapped,
                               n_cues=line.cues, states=line.families)

    def lang_whole(self, rng: random.Random) -> dict | None:
        lang = weighted(rng, WHOLE_LANGS)
        pool = self.lines["whole"][lang]
        sentences = rng.sample(pool, rng.choice((1, 1, 2)))
        sep = " " if lang == "english" else ""
        body = f"[{rng.choice(banks.LANG_CUES[lang])}]" + sep.join(sentences)
        name = f"{self.name(rng)}|{rng.choice(banks.LANG_NAMES[lang])}"  # [reference-language name|line-language name]
        return self.gap_single(rng, "lang_whole", body, name, self.v_for(rng, "dialogue"), "dialogue",
                               qc="cer_relaxed" if lang == "english" else "signal", lang=lang, n_cues=1)

    def dialect(self, rng: random.Random) -> dict | None:
        dialect = weighted(rng, DIALECTS)
        sentences = rng.sample(self.lines["dialect"][dialect], rng.choice((1, 2, 2, 3)))
        cue = f"[{rng.choice(DIALECT_CUES)}]" if rng.random() < 0.6 else ""
        return self.gap_single(rng, "dialect", cue + "".join(sentences), self.name(rng), self.v_for(rng, "dialogue"), "dialogue",
                               qc="signal" if dialect == "cantonese" else "cer_relaxed", dialect=dialect, n_cues=int(bool(cue)))

    def emotion_part(self, rng: random.Random, family: str, n: int, used: set) -> tuple[str, list[str], list[str]]:
        """One feeling: its cue, n of its lines (none said twice in the row), maybe an event at a clause start and a paired tag."""
        pool = [line for line in self.lines["emotion"][family] if line not in used]
        chosen = rng.sample(pool, min(n, len(pool)))
        used.update(chosen)
        clauses = clauses_of("".join(chosen))
        events, paired = [], []
        if rng.random() < 0.5:
            at = rng.randrange(len(clauses))
            event = rng.choice(banks.EMOTION_EVENTS[family])
            clauses[at] = event + clauses[at]
            events.append(event)
        tags = PAIRED_BY_FAMILY.get(EMOTION_PAIRED.get(family, family), ())
        if tags and rng.random() < 0.3:
            at = rng.randrange(len(clauses))
            tag = rng.choice(tags)
            wrapped = wrap_words(rng, clauses[at], tag)
            if wrapped != clauses[at]:
                paired.append(tag)
                clauses[at] = wrapped
        return f"[{rng.choice(banks.EMOTION_CUES[family])}]" + "".join(clauses), events, paired

    def emotion(self, rng: random.Random) -> dict | None:
        families = sorted(banks.EMOTION_LINES)
        first = rng.choice(families)
        used: set = set()
        body, events, paired = self.emotion_part(rng, first, rng.choice((1, 2, 2, 3)), used)
        states = [first]
        if rng.random() < 0.2:
            nexts = [f for f in TRANSITIONS.get(EMOTION_PAIRED.get(first, first), ()) if f in banks.EMOTION_LINES] or families
            second = rng.choice([f for f in nexts if f != first] or families)
            more, more_events, more_paired = self.emotion_part(rng, second, rng.choice((1, 2)), used)
            body, events, paired, states = body + more, events + more_events, paired + more_paired, [first, second]
        return self.gap_single(rng, "emotion", body, self.name(rng), rng.choice(V_STRONG), "dialogue", qc="cer", states=states,
                               events=events, paired_tags=sorted(set(paired)), n_cues=len(states), n_switches=len(states) - 1)

    def nonverbal(self, rng: random.Random) -> dict | None:
        if rng.random() < 0.5:
            row = self.breathy(rng)
            return relabel(row, "nonverbal", qc="cer", breathy=True) if row else None
        clauses = clauses_of("".join(self.source.chat_run(rng, rng.randint(1, 3))))
        if len(clauses) < 2:
            return None
        events = []
        for at in sorted(rng.sample(range(1, len(clauses)), min(len(clauses) - 1, rng.choice((1, 1, 2, 3)))), reverse=True):
            event = rng.choice(banks.NONVERBAL_ONLY)
            clauses.insert(at, event)
            events.append(event)
        family = rng.choice(sorted(CUES))
        body = f"[{rng.choice(CUES[family])}]" + "".join(clauses)
        return self.gap_single(rng, "nonverbal", body, self.name(rng), rng.choice(V_STRONG), "dialogue", qc="cer", breathy=False,
                               events=events[::-1], states=[family], n_cues=1)

    def scene_hist(self, rng: random.Random, mode: str = "plain", kind: str = "scene_hist") -> dict | None:
        """The current turns with meta.history (the history takes' ids and texts, in order) and meta.history_rows (the history
        requests, generated in the first round). Every person of the scene has a reference; the current turns hold at least
        two of them.
        mode "confusable": one or two current turns open with the first clause of a history turn (the same words, then a
        different continuation), so a model that points back into the history text re-reads it (V3 audit s3-multi-005).
        mode "new_speaker": 3-4 people; the history has only some of them and every other one first speaks in the current
        turns (V3 audit 023: voices drifting to the history speakers)."""
        k = int(weighted(rng, SPEAKERS_K)) if mode != "new_speaker" else rng.choice((3, 3, 4))
        n_hist = rng.randint(*HISTORY_TAKES)
        sizes = [rng.randint(*HISTORY_TURNS) for _ in range(n_hist)] + [rng.randint(*CURRENT_TURNS)]
        old = k
        if mode == "new_speaker":  # every history speaker speaks in the history: no more of them than history turns
            old = max(1, min(rng.randint(2, k - 1), sum(sizes[:-1])))
            sizes[-1] = max(sizes[-1], k - old + 2)
        drawn = self.turns(rng, sum(sizes), k, director=False)
        if drawn is None:
            return None
        turns, names, origin = drawn
        extra: dict = {}
        if mode == "new_speaker":
            turns = assign_new_speakers(rng, [t for _, t in turns], sizes, k, old)
            extra = {"history_speakers": old, "new_speakers": list(range(old, k))}
        elif mode == "confusable":
            turns, pairs = confusable_openings(rng, turns, sum(sizes[:-1]))
            if not pairs:
                return None
            extra = {"confusable": pairs}
        if len({who for who, _ in turns}) < k:
            return None
        arc = make_arc(rng, len(turns), tuple(CUES))
        # the turns of a confusable pair keep their words verbatim (no cue switch, event, pause or paired tag inside)
        verbatim = {t for pair in extra.get("confusable", ()) for t in (pair["history_turn"], pair["turn"])}
        lines = []
        for n, (who, sentence) in enumerate(turns):
            switches = 1 if (len(clauses_of(sentence)) >= 3 and rng.random() < 0.3) else 0
            event_n = 1 if rng.random() < 0.2 else 0
            pause_n = 1 if rng.random() < 0.15 else 0
            paired_n = 1 if rng.random() < 0.15 else 0
            if n in verbatim:
                switches = event_n = pause_n = paired_n = 0
            line = render_line(rng, clauses_of(sentence), [arc[n], rng.choice(TRANSITIONS[arc[n]])], switches=switches,
                               event_n=event_n, pause_n=pause_n, paired_n=paired_n)
            lines.append((who, f"<|speaker:{who}|>[{names[who]}]{line.body}"))
        chunks, at = [], 0
        for size in sizes:
            chunks.append(lines[at : at + size])
            at += size
        current = chunks[-1]
        if len({who for who, _ in current}) < 2:
            return None
        texts = ["\n".join(text for _, text in chunk) for chunk in chunks]
        cers = [s3.spoken_text(text) for text in texts]
        ests = [estimate(text, cer) for text, cer in zip(texts, cers)]
        try:  # short references leave room for the history; a pool without k short-reference speakers takes longer ones
            refs = self.refs.distinct(k, SCENE_REF_FRAMES_MAX)
        except UsageError:
            refs = self.refs.distinct(k, LONG_REF_FRAMES_MAX)
        history = [SimpleNamespace(text=t, frames=int(e * FPS * 1.15)) for t, e in zip(texts[:-1], ests[:-1])]
        if not fits(texts[-1], refs + history, ests[-1]) or not all(fits(t, refs, e) for t, e in zip(texts[:-1], ests[:-1])):
            self.refs.queue = refs + self.refs.queue
            return None
        references = references_for(refs, names, True)
        v = rng.choice(V_DIALOGUE)
        parts = [relabel(make_row(f"{kind}_part", text, references, refs_info(refs), names, v, cer, register="dialogue",
                                  origin=origin, speakers_n=k, n_turns=len(chunk), part=j), f"{kind}_part", qc="cer")
                 for j, (text, cer, chunk) in enumerate(zip(texts[:-1], cers[:-1], chunks[:-1]))]
        row = make_row(kind, texts[-1], references, refs_info(refs), names, v, cers[-1], register="dialogue",
                       origin=origin, speakers_n=k, n_turns=len(current), history_takes=n_hist,
                       history_turns=sizes[:-1], history_text="\n".join(texts[:-1]), **extra)
        row = relabel(row, kind, qc="cer", has_history=True)
        row["meta"]["history_rows"] = parts
        return row


def assign_new_speakers(rng: random.Random, sentences: list[str], sizes: list[int], k: int, old: int) -> list[tuple[int, str]]:
    """Speakers for the turns of a new_speaker scene: the history turns go round 0..old-1 in a shuffled order (each of them
    speaks, no one twice in a row; old <= history turns), the current turns hold every new speaker old..k-1 at least once,
    at a random place, and at least one history speaker."""
    n_hist = sum(sizes[:-1])
    if not 1 <= old <= n_hist:
        raise ValueError(f"old {old} must be between 1 and the {n_hist} history turns")
    order = rng.sample(range(old), old)
    who: list[int] = [order[i % old] for i in range(n_hist)]
    current = sizes[-1]
    fixed = dict(zip(rng.sample(range(current), k - old), range(old, k)))
    free = [i for i in range(current) if i not in fixed]
    fixed[rng.choice(free)] = rng.randrange(old)  # a speaker the history already has
    for i in range(current):
        if i in fixed:
            who.append(fixed[i])
            continue
        avoid = {who[-1] if who else -1, fixed.get(i + 1, -1)}
        who.append(rng.choice([s for s in range(k) if s not in avoid] or list(range(k))))
    return list(zip(who, sentences))


def confusable_openings(rng: random.Random, turns: list[tuple[int, str]], n_hist: int):
    """One or two current turns get the first clause of a history turn put in front (that clause, then their own words).
    Returns (turns, [{"history_turn", "turn", "opening"}]) with turn numbers over the whole scene; no pair when no history
    turn has two clauses or more."""
    sources = [i for i in range(n_hist) if len(clauses_of(turns[i][1])) >= 2]
    targets = list(range(n_hist, len(turns)))
    if not sources or not targets:
        return turns, []
    out = list(turns)
    pairs = []
    for j in rng.sample(targets, min(len(targets), rng.choice((1, 1, 2)))):
        i = rng.choice(sources)
        opening = clauses_of(turns[i][1])[0]
        out[j] = (out[j][0], opening + out[j][1])
        pairs.append({"history_turn": i, "turn": j, "opening": opening})
    return out, pairs


def generate(builder: GapBuilder, counts: dict[str, int], seed: int, prefix: str = "s3gap") -> tuple[list[dict], list[dict]]:
    """(first-round requests, rows with history waiting for it). Ids <prefix>-<kind>-NNNNN; a history part is
    <row id>-hJ. Kinds in the order of counts."""
    first: list[dict] = []
    pending: list[dict] = []
    for kind in counts:
        n = counts.get(kind, 0)
        rng = random.Random(f"{seed}/gap/{kind}")
        made = attempts = 0
        while made < n:
            attempts += 1
            if attempts > 60 * n + 200:
                raise UsageError(f"{kind}: {n} asked for, only {made} fit after {attempts} tries")
            row = getattr(builder, kind)(rng)
            if row is None:
                continue
            made += 1
            row["id"] = f"{prefix}-{kind.replace('_', '-')}-{made:05d}"
            if "history_rows" in row["meta"]:
                parts = row["meta"].pop("history_rows")
                for j, part in enumerate(parts):
                    part["id"] = f"{row['id']}-h{j}"
                row["meta"]["history"] = [{"id": p["id"], "text": p["text"]} for p in parts]
                first += parts
                pending.append(row)
            else:
                first.append(row)
    return first, pending


def manifest_of(first: list[dict], pending: list[dict], *, seed: int, counts: dict, sources: dict) -> dict:
    def tally(rows, key):
        out: dict = {}
        for r in rows:
            value = r["meta"].get(key)
            if value is not None:
                out[value] = out.get(value, 0) + 1
        return dict(sorted(out.items()))

    rows = first + pending
    return {
        "dataset": DATASET, "seed": seed, "requested": counts, "first_round": len(first), "pending_scene_hist": len(pending),
        "by_kind": tally(rows, "kind"), "lang": tally(rows, "lang"), "dialect": tally(rows, "dialect"), "qc": tally(rows, "qc"),
        "speakers": tally(pending, "speakers_n"), "history_takes": tally(pending, "history_takes"),
        "expressiveness": tally(rows, "expressiveness"), "sources": sources,
    }


def build(run_dirs: list[Path], dialogues: Path, director_bank: Path, counts: dict[str, int], *, seed: int = 0,
          dialogue_sample: int = 40000) -> tuple[list[dict], list[dict], dict]:
    from datagen.native_mix import real_clips

    clips = [c for cs in real_clips(list(run_dirs)).values() for c in cs
             if syn.REF_FRAMES[0] <= c.frames <= syn.REF_FRAMES[1] and 6 <= sum(map(str.isalnum, c.text)) <= 40
             and not re.search(r"[\[\]<>|]", c.text)]
    clips.sort(key=lambda c: c.id)
    rng = random.Random(f"{seed}/sources")
    dialogue_rows = syn.load_dialogues(Path(dialogues), dialogue_sample // 10, dialogue_sample, rng)
    director, scenes = syn.load_director(Path(director_bank)) if director_bank and Path(director_bank).is_file() else ({}, [])
    builder = GapBuilder(syn.TextSource(dialogue_rows, director, scenes), clips, seed)
    first, pending = generate(builder, counts, seed)
    ids = [r["id"] for r in first + pending]
    if len(set(ids)) != len(ids):
        raise UsageError("request ids collide")
    info = {"reference_runs": [str(Path(p)) for p in run_dirs], "reference_clips": len(clips), "dialogues": str(dialogues),
            "dialogues_sampled": len(dialogue_rows)}
    return first, pending, manifest_of(first, pending, seed=seed, counts=counts, sources=info)


def chain(pending: list[dict], hist_runs: list[Path]) -> tuple[list[dict], dict]:
    """The scene_hist rows with previous_takes from the ok takes of their history parts (latest result per id, across the
    runs). A row with a history part missing, not ok or without a wav is dropped."""
    from d3eval.runfiles import RunDir

    takes: dict[str, Path] = {}
    for path in hist_runs:
        run = RunDir(path)
        for uid, row in run.latest_results().items():
            if row.get("status") == "ok" and row.get("wav"):
                takes[uid] = (run.path / row["wav"]).resolve()
            else:
                takes.pop(uid, None)
    out, dropped = [], 0
    for row in pending:
        history = row["meta"]["history"]
        if not all(h["id"] in takes for h in history):
            dropped += 1
            continue
        item = json.loads(json.dumps(row))
        item["previous_takes"] = [{"audio_path": takes[h["id"]].as_posix(), "text": h["text"]} for h in history]
        out.append(item)
    return out, {"pending": len(pending), "chained": len(out), "dropped": dropped, "hist_runs": [str(p) for p in hist_runs]}


def subset(run_dir: Path, keep: int, out: Path, *, seed: int = 0, copy_codes: bool = False) -> dict:
    """A run dir with `keep` of the run's ok samples that have codes (sorted ids, shuffled by the seed)."""
    from d3eval.runfiles import RunDir, append_jsonl_many

    run = RunDir(run_dir)
    latest = run.latest_results()
    requests = {r["id"]: r for r in run.read_requests()}
    usable = sorted(uid for uid, row in latest.items()
                    if uid in requests and row.get("status") == "ok" and (run.path / "codes" / f"{uid}.npy").is_file())
    if keep > len(usable):
        raise UsageError(f"{run_dir} has {len(usable)} usable samples, fewer than --keep {keep}")
    random.Random(f"{seed}/subset").shuffle(usable)
    chosen = sorted(usable[:keep])
    if (out / "requests.jsonl").exists():
        raise UsageError(f"{out / 'requests.jsonl'} exists")
    target = RunDir(out)
    out.mkdir(parents=True, exist_ok=True)
    target.write_run({**(run.read_run() or {}), "subset_of": str(Path(run_dir).resolve()), "subset_keep": keep, "subset_seed": seed})
    target.append_requests([requests[uid] for uid in chosen])
    append_jsonl_many(target.results_path, [latest[uid] for uid in chosen])
    codes = out / "codes"
    if copy_codes:
        codes.mkdir()
        for uid in chosen:
            shutil.copy2(run.path / "codes" / f"{uid}.npy", codes / f"{uid}.npy")
    else:
        codes.symlink_to((run.path / "codes").resolve(), target_is_directory=True)
    return {"source": str(run_dir), "usable": len(usable), "kept": len(chosen), "codes": "copied" if copy_codes else "linked"}


def parse_counts(text: str, defaults: dict[str, int] = DEFAULT_COUNTS) -> dict[str, int]:
    counts = dict(defaults)
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, value = part.partition("=")
        if not sep or name not in counts or not value.isdigit():
            raise UsageError(f"--counts takes kind=N for {', '.join(counts)}; got {part!r}")
        counts[name] = int(value)
    return counts


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.scene3_gaps", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="first-round requests and the scene_hist rows waiting for their history")
    b.add_argument("--from", dest="runs", action="append", required=True, type=Path, help="a QC'd and encoded real-speech run (repeat)")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--counts", default="", help="kind=N,... (default %s)" % ",".join(f"{k}={v}" for k, v in DEFAULT_COUNTS.items()))
    b.add_argument("--dialogues", type=Path, default=Path("D:/drama3_data/datagen/corpus/dialogues/dialogues.jsonl"))
    b.add_argument("--director-bank", type=Path, default=Path("D:/drama3_data/datagen/director_scene_bank.json"))
    b.add_argument("--dialogue-sample", type=int, default=40000)
    c = sub.add_parser("chain", help="scene_hist rows with previous_takes from the generated history parts")
    c.add_argument("--out", required=True, type=Path, help="the build dir (holds scene_hist_pending.json)")
    c.add_argument("--hist-run", action="append", required=True, type=Path, help="a run dir that generated the build's requests (repeat per shard)")
    c.add_argument("--into", required=True, type=Path)
    s = sub.add_parser("subset", help="a run dir holding N of a run's ok samples")
    s.add_argument("--run", required=True, type=Path)
    s.add_argument("--keep", required=True, type=int)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--copy-codes", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            counts = parse_counts(args.counts)
            if (args.out / "requests.jsonl").exists():
                raise UsageError(f"{args.out / 'requests.jsonl'} exists")
            first, pending, manifest = build(args.runs, args.dialogues, args.director_bank, counts, seed=args.seed,
                                             dialogue_sample=args.dialogue_sample)
            args.out.mkdir(parents=True, exist_ok=True)
            _write_jsonl(args.out / "requests.jsonl", first)
            (args.out / PENDING).write_text(json.dumps(pending, ensure_ascii=False) + "\n", encoding="utf-8")
            (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{len(first)} first-round requests {manifest['by_kind']}; {len(pending)} scene_hist rows pending -> {args.out}")
        elif args.command == "chain":
            pending = json.loads((args.out / PENDING).read_text(encoding="utf-8"))
            if (args.into / "requests.jsonl").exists():
                raise UsageError(f"{args.into / 'requests.jsonl'} exists")
            rows, info = chain(pending, args.hist_run)
            args.into.mkdir(parents=True, exist_ok=True)
            _write_jsonl(args.into / "requests.jsonl", rows)
            (args.into / "chain.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{info['chained']} scene_hist requests ({info['dropped']} dropped) -> {args.into}")
        else:
            info = subset(args.run, args.keep, args.out, seed=args.seed, copy_codes=args.copy_codes)
            print(f"{info['kept']} of {info['usable']} samples, codes {info['codes']} -> {args.out}")
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

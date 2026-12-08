"""scene3 eval set: request files for Fish Audio Drama 3 as production writes it (CPU only, no model, no network).

    python -m d3eval.scene3_requests --out DIR [--seed N] [--listen-seconds 180]

Writes DIR/<category>/requests.jsonl (one run dir per category: a run sets `separators` on every request or on
none, and categories differ in what they need), DIR/<category>/listen_ids.txt (one comma-joined line, the form
`d3eval.abpage build --include-ids` takes; a run dir only knows its own ids), DIR/listen_ids.txt (all listening ids,
one per line) and DIR/manifest.json. All hand-written content is in scene3_bank.json; this module only assembles.
Usage rules the text follows: models_scene3.md (Cues, Paired tags, Language tags, Phoneme tags, Speaker markers,
Pause between lines, Punctuation, Expressiveness, Breathy voice).

Request row: {id, text, references [{audio_path, text}], previous_takes [], sampling, meta}. `separators` is never set
(production writes turns joined by newline). Sampling comes from the expressiveness v: sampling_for(v). Note that
d3eval.generate replaces the row sampling with its --sampling flags; teacher.batch_generate honours the row.

meta.cer_text is built by spoken_text(): every `[...]` cue/event, speaker marker and paired/language tag removed, ASCII
lowercased (paraformer writes English in lowercase), newlines dropped. d3eval.cer only strips `<|...|>` and `[...]`
from the reference, and for a paired tag only `<`, `>`, `/` would go (the tag name stays as letters), and the pinyin
between phoneme tags stays too; so the clean text has to be made here. Phoneme-tag items keep the plain characters.

multi_speaker history: a third of the items carry one history turn. previous_takes stays EMPTY in the file; the
previous turn's text as it was sent is in meta.history_text, and the generating side fills previous_takes with the
previous generation (audio + this text) before it runs the item. meta.has_history says which items.

References are Seed-TTS-eval zh prompts (meta.lst: id|prompt_text|prompt_wav|target_text), chosen with
random.Random(f"{seed}/{category}") so a seed reproduces the set. Reference text is `[名字][calm]原文`; the Seed
transcripts have no annotation to add beyond that.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DATASET = "scene3-eval"
BANK_PATH = Path(__file__).with_name("scene3_bank.json")

CATEGORIES = (
    "polyphone",
    "phoneme_tag",
    "clause_cues",
    "nonverbal",
    "breathy_sfw",
    "ref_annotated",
    "multi_speaker",
    "lang_dialect",
    "expressiveness_sweep",
)
ID_PREFIX = {
    "polyphone": "poly",
    "phoneme_tag": "phon",
    "clause_cues": "cue",
    "nonverbal": "nonv",
    "breathy_sfw": "breath",
    "ref_annotated": "ref",
    "multi_speaker": "multi",
    "lang_dialect": "lang",
    "expressiveness_sweep": "sweep",
}
# expressiveness when a bank item does not give its own `v`
DEFAULT_V = {
    "polyphone": 50,
    "phoneme_tag": 50,
    "clause_cues": 70,
    "nonverbal": 70,
    "breathy_sfw": 85,
    "ref_annotated": 70,
    "multi_speaker": 70,
    "lang_dialect": 50,
}
SWEEP_V = (30, 50, 70, 90)
# listening subset: these categories get the budget left after one item per category
LISTEN_PRIORITY = ("polyphone", "clause_cues", "nonverbal", "breathy_sfw", "multi_speaker")

# sudden sounds and pauses: a bracket that is exactly one of these is an event, not a state cue
EVENT_CUES = frozenset(
    {"sighs", "small laugh", "laughs", "shaky breath", "gasping", "hums", "panting", "kisses", "pause"}
)
PAIRED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
LANG_TAGS = ("english", "japanese", "chinese", "korean", "french", "german", "spanish", "italian")
PUNCT_MARKS = ("～", "？？", "？！", "……")  # punctuation prosody the nonverbal category exercises

SECONDS_PER_UNIT = 1 / 4.5  # one Chinese character
SECONDS_PER_EVENT = 0.5
ASCII_UNIT = 0.3  # one Latin letter in units of a Chinese character (English runs about 3 letters per character)

DEFAULT_NAMES = ("林晚", "沈砚", "苏念", "顾白", "江野", "周言", "许然", "陆远")

_ANY_PIPE_TAG = re.compile(r"<\|[^|>]*\|>")
_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_PAIRED = re.compile(r"</?(?:%s)>" % "|".join(PAIRED_TAGS + LANG_TAGS))
_NON_ASCII_SPACE = re.compile(r"(?<=[^\x00-\x7f]) | (?=[^\x00-\x7f])")
_PHONEME_MARK = re.compile(r"\{([^{}|]+)\|([^{}]+)\}")  # bank syntax for a phoneme-tagged word: {年长|nian2 zhang3}
_PUNCT_STRIP = re.compile(r"[\s，。！？、；：…～—·“”‘’「」『』（）()《》,.!?;:~\-'\"]")


def sampling_for(v: float) -> dict:
    """The sampler values for expressiveness v (0 to 100): temperature 0.8 + 0.4 v/100, top_p 1.0 - 0.2 v/100, top_k null
    (no cap on the main token). models_scene3.md "Expressiveness: drama_value"."""
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 100:
        raise ValueError(f"expressiveness must be a number from 0 to 100; got {v!r}")
    return {
        "temperature": round(0.8 + 0.4 * v / 100, 4),
        "top_p": round(1.0 - 0.2 * v / 100, 4),
        "top_k": None,
        "max_new_tokens": None,
        "epsilon_cutoff": None,
    }


def spoken_text(text: str) -> str:
    """The words to be spoken in a request text: cues, events, speaker markers, paired and language tags removed (the
    words inside paired tags stay), newlines dropped, spaces next to non-ASCII removed, ASCII lowercased. Phoneme tags
    are not handled here (a tag cannot be mapped back to its characters); the builder passes the plain line for those."""
    out = _ANY_PIPE_TAG.sub("", text)
    out = _BRACKET.sub("", out)
    out = _PAIRED.sub("", out)
    out = out.replace("\n", " ")
    out = re.sub(r"\s+", " ", out).strip()
    out = _NON_ASCII_SPACE.sub("", out)
    return out.lower()


def bracket_contents(text: str) -> list[str]:
    return [m.group(1) for m in _BRACKET.finditer(text)]


def extract_events(text: str) -> list[str]:
    """The events (EVENT_CUES) in a request text, in order; a bracket counts only when it is exactly one event."""
    found = []
    for content in bracket_contents(text):
        key = content.strip().lower()
        if key in EVENT_CUES:
            found.append(key)
    return found


def state_cues(text: str) -> list[str]:
    """The brackets of a text after the character name that are not events."""
    return [c for c in bracket_contents(text) if c.strip().lower() not in EVENT_CUES]


def spoken_units(spoken: str) -> float:
    """Length of spoken text in Chinese-character units: punctuation and spaces are free, a Latin letter or digit
    is ASCII_UNIT."""
    total = 0.0
    for ch in _PUNCT_STRIP.sub("", spoken):
        total += ASCII_UNIT if ch.isascii() else 1.0
    return total


def estimate_seconds(spoken: str, events=()) -> float:
    """Estimated audio length: spoken characters / 4.5 plus 0.5 s per event (pauses included). The checker uses the same."""
    return spoken_units(spoken) * SECONDS_PER_UNIT + SECONDS_PER_EVENT * len(list(events))


def estimate_for_row(row: dict) -> float:
    return estimate_seconds(row["meta"]["cer_text"], extract_events(row["text"]))


# ---- references ----


@dataclass(frozen=True)
class Prompt:
    id: str
    speaker: str
    audio_path: str
    text: str


def load_prompts(meta_lst: Path, *, check_files: bool = True, min_chars: int = 6, max_chars: int = 40) -> list[Prompt]:
    """Unique prompt wavs of a Seed-TTS-eval meta.lst (id|prompt_text|prompt_wav|target_text), sorted by id. The speaker
    is the id before the first '-'. Prompts with markup characters or an odd length are left out; with check_files the
    wav has to exist."""
    meta_lst = Path(meta_lst)
    base = meta_lst.parent
    seen: dict[str, Prompt] = {}
    for raw in meta_lst.read_text(encoding="utf-8-sig").splitlines():
        parts = raw.rstrip("\r").split("|")
        if len(parts) < 4:
            continue
        text, wav = parts[1].strip(), parts[2].strip()
        if wav in seen or not (min_chars <= len(text) <= max_chars) or re.search(r"[\[\]<>|]", text):
            continue
        path = base / wav
        if check_files and not path.is_file():
            continue
        uid = Path(wav).stem
        seen[wav] = Prompt(uid, uid.split("-")[0], path.as_posix(), text)
    return sorted(seen.values(), key=lambda p: p.id)


class Picker:
    """Deterministic reference choice: a shuffled queue of the prompts, refilled when it runs out."""

    def __init__(self, prompts: list[Prompt], rng: random.Random):
        if not prompts:
            raise ValueError("no reference prompts")
        self.prompts = list(prompts)
        self.rng = rng
        self.queue: list[Prompt] = []

    def _refill(self) -> None:
        batch = list(self.prompts)
        self.rng.shuffle(batch)
        self.queue.extend(batch)

    def one(self) -> Prompt:
        if not self.queue:
            self._refill()
        return self.queue.pop(0)

    def distinct(self, k: int) -> list[Prompt]:
        """k prompts of k different speakers (the same prompt sentence recurs across speakers, so ids are not enough)."""
        if len({p.speaker for p in self.prompts}) < k:
            raise ValueError(f"fewer than {k} speakers among the prompts")
        chosen: list[Prompt] = []
        speakers: set[str] = set()
        i = 0
        while len(chosen) < k:
            if i >= len(self.queue):
                self._refill()
            prompt = self.queue[i]
            if prompt.speaker in speakers:
                i += 1
                continue
            speakers.add(prompt.speaker)
            chosen.append(self.queue.pop(i))
        return chosen


def _reference(name: str, prompt: Prompt, *, named: bool = True, speaker: int | None = None, cue: str = "calm") -> dict:
    head = f"<|speaker:{speaker}|>" if speaker is not None else ""
    label = f"[{name}]" if named else ""
    return {"audio_path": prompt.audio_path, "text": f"{head}{label}[{cue}]{prompt.text}"}


# ---- rows ----


def _row(uid: str, category: str, text: str, references: list, v: int, cer_text: str, **meta) -> dict:
    if not cer_text.strip():
        raise ValueError(f"{uid}: empty cer_text")
    if any(ch in cer_text for ch in "[]<>|\n"):
        raise ValueError(f"{uid}: cer_text still has markup: {cer_text!r}")
    return {
        "id": uid,
        "text": text,
        "references": references,
        "previous_takes": [],
        "sampling": sampling_for(v),
        "meta": {
            "ability": f"scene3_{category}",
            "category": category,
            "expressiveness": v,
            "cer_text": cer_text,
            "dataset": DATASET,
            **meta,
        },
    }


def _ids(category: str):
    n = 0
    while True:
        n += 1
        yield f"s3-{ID_PREFIX[category]}-{n:03d}"


def _name(entry: dict, names: list[str], rng: random.Random) -> str:
    return entry.get("name") or rng.choice(names)


def _single(category, bank, prompts, seed, make) -> list[dict]:
    """The common loop for single-speaker categories: make(entry, name, uid) -> (text, cer_text, meta)."""
    rng = random.Random(f"{seed}/{category}")
    picker = Picker(prompts, rng)
    names = list(bank.get("names") or DEFAULT_NAMES)
    ids = _ids(category)
    rows = []
    for entry in bank.get(category, []):
        uid = next(ids)
        name = _name(entry, names, rng)
        prompt = picker.one()
        text, cer_text, meta = make(entry, name)
        rows.append(_row(
            uid, category, text, [_reference(name, prompt)], entry.get("v", DEFAULT_V[category]), cer_text,
            name=name, reference_id=prompt.id, **meta,
        ))
    return rows


def build_polyphone(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        text = f"[{name}][{e.get('cue', 'calm')}]{e['line']}"
        return text, spoken_text(e["line"]), {
            "focus": e["focus"],
            "expected_pinyin": e["expected_pinyin"],
            "wrong_pinyin": e["wrong_pinyin"],
            "pypinyin_disagrees": bool(e.get("pypinyin_disagrees", False)),
            "blind_test": bool(e.get("blind_test", False)),  # an error seen in a blind test: always in the listening subset
        }

    return _single("polyphone", bank, prompts, seed, make)


def expand_phonemes(line: str) -> tuple[str, str, list[str], list[str]]:
    """A bank line with {词|pin1 yin1} marks -> (tagged text, plain line, focus words, their pinyin). One tag per syllable;
    the number of characters has to equal the number of syllables."""
    words: list[str] = []
    readings: list[str] = []

    def tag(match: re.Match) -> str:
        word, pinyin = match.group(1), match.group(2).split()
        if len(word) != len(pinyin):
            raise ValueError(f"{match.group(0)}: {len(word)} characters, {len(pinyin)} syllables")
        words.append(word)
        readings.append(" ".join(pinyin))
        return "".join(f"<|phoneme_start|>{s}<|phoneme_end|>" for s in pinyin)

    tagged = _PHONEME_MARK.sub(tag, line)
    plain = _PHONEME_MARK.sub(lambda m: m.group(1), line)
    return tagged, plain, words, readings


def build_phoneme_tag(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        tagged, plain, words, readings = expand_phonemes(e["line"])
        if not words:
            raise ValueError(f"phoneme_tag item without a mark: {e['line']!r}")
        return f"[{name}][{e.get('cue', 'calm')}]{tagged}", spoken_text(plain), {
            "focus": words,
            "focus_pinyin": readings,
            "n_tags": sum(len(w) for w in words),
            "plain_text": plain,
            "pypinyin_disagrees": list(e.get("pypinyin_disagrees", [])),
        }

    return _single("phoneme_tag", bank, prompts, seed, make)


def _body_meta(body: str) -> dict:
    return {"n_cues": len(state_cues(body)), "paired_tags": sorted(set(re.findall(r"<(%s)>" % "|".join(PAIRED_TAGS), body)))}


def build_clause_cues(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        body = e["text"]
        return f"[{name}]{body}", spoken_text(body), {**_body_meta(body), "verbatim_spec_example": bool(e.get("verbatim"))}

    return _single("clause_cues", bank, prompts, seed, make)


def build_nonverbal(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        body = e["text"]
        return f"[{name}]{body}", spoken_text(body), {
            "events": extract_events(body),
            "punct": [p for p in PUNCT_MARKS if p in body],
            **_body_meta(body),
        }

    return _single("nonverbal", bank, prompts, seed, make)


def build_breathy_sfw(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        body = e["text"]
        return f"[{name}]{body}", spoken_text(body), {"events": extract_events(body), **_body_meta(body)}

    return _single("breathy_sfw", bank, prompts, seed, make)


def build_lang_dialect(bank, prompts, seed) -> list[dict]:
    def make(e, name):
        body = e["text"]
        return f"[{name}]{body}", spoken_text(body), {"lang": e.get("lang"), "dialect": e.get("dialect"), **_body_meta(body)}

    return _single("lang_dialect", bank, prompts, seed, make)


def build_ref_annotated(bank, prompts, seed) -> list[dict]:
    """Pairs: the reference text carries the name (`[名字][calm]原文`), and the control drops only the name (`[calm]原文`);
    the line starts with the name in both."""
    category = "ref_annotated"
    rng = random.Random(f"{seed}/{category}")
    picker = Picker(prompts, rng)
    names = list(bank.get("names") or DEFAULT_NAMES)
    rows = []
    for n, entry in enumerate(bank.get(category, []), 1):
        name = _name(entry, names, rng)
        prompt = picker.one()
        body = entry["text"]
        pair = f"s3-ref-{n:03d}"
        for named in (True, False):
            rows.append(_row(
                f"{pair}-{'named' if named else 'noname'}", category, f"[{name}]{body}",
                [_reference(name, prompt, named=named)], entry.get("v", DEFAULT_V[category]), spoken_text(body),
                name=name, reference_id=prompt.id, name_on_reference=named, pair_id=pair, group=pair, **_body_meta(body),
            ))
    return rows


def _turn_line(names: list[str], turn) -> str:
    speaker, cue, text = turn
    cues = "".join(f"[{c}]" for c in ([cue] if isinstance(cue, str) else cue))
    return f"<|speaker:{speaker}|>[{names[speaker]}]{cues}{text}"


def _without_names(text: str, names: list[str]) -> str:
    for name in names:
        text = text.replace(f"[{name}]", "")
    return text


def build_multi_speaker(bank, prompts, seed) -> list[dict]:
    category = "multi_speaker"
    rng = random.Random(f"{seed}/{category}")
    picker = Picker(prompts, rng)
    ids = _ids(category)
    rows = []
    for entry in bank.get(category, []):
        uid = next(ids)
        names = list(entry["cast"])
        k = len(names)
        picked = picker.distinct(k)
        lines = [_turn_line(names, t) for t in entry["turns"]]
        text = "\n".join(lines)
        meta = {
            "speakers": names,
            "n_speakers": k,
            "n_turns": len(lines),
            "reference_ids": [p.id for p in picked],
            "has_history": bool(entry.get("history")),
            **_body_meta(_without_names(text, names)),
        }
        if entry.get("history"):
            meta["history_text"] = "\n".join(_turn_line(names, t) for t in entry["history"])
        rows.append(_row(
            uid, category, text, [_reference(names[i], p, speaker=i) for i, p in enumerate(picked)],
            entry.get("v", DEFAULT_V[category]), spoken_text(text), **meta,
        ))
    return rows


def build_expressiveness_sweep(bank, prompts, seed) -> list[dict]:
    category = "expressiveness_sweep"
    rng = random.Random(f"{seed}/{category}")
    picker = Picker(prompts, rng)
    names = list(bank.get("names") or DEFAULT_NAMES)
    rows = []
    for n, entry in enumerate(bank.get(category, []), 1):
        name = _name(entry, names, rng)
        prompt = picker.one()
        body = entry["text"]
        for v in SWEEP_V:
            rows.append(_row(
                f"s3-sweep-{n:02d}-v{v}", category, f"[{name}]{body}", [_reference(name, prompt)], v, spoken_text(body),
                name=name, reference_id=prompt.id, group=f"s3-sweep-{n:02d}", **_body_meta(body),
            ))
    return rows


BUILDERS = {
    "polyphone": build_polyphone,
    "phoneme_tag": build_phoneme_tag,
    "clause_cues": build_clause_cues,
    "nonverbal": build_nonverbal,
    "breathy_sfw": build_breathy_sfw,
    "ref_annotated": build_ref_annotated,
    "multi_speaker": build_multi_speaker,
    "lang_dialect": build_lang_dialect,
    "expressiveness_sweep": build_expressiveness_sweep,
}


def build_all(bank: dict, prompts: list[Prompt], seed: int = 0) -> dict[str, list[dict]]:
    out = {category: BUILDERS[category](bank, prompts, seed) for category in CATEGORIES}
    ids = [row["id"] for rows in out.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate request ids")
    return out


# ---- listening subset ----


def pick_listen(rows_by_category: dict[str, list[dict]], budget: float, seed: int = 0) -> list[str]:
    """Ids to listen to: one group per category first (a group is a ref_annotated pair or a sweep line: the items that
    only mean something together), then the categories of LISTEN_PRIORITY in turn while the estimated audio fits the budget.
    Raises when one group per category does not fit."""
    rng = random.Random(f"{seed}/listen")
    groups: dict[str, list[list[dict]]] = {}
    for category, rows in rows_by_category.items():
        by_group: dict[str, list[dict]] = {}
        for row in rows:
            by_group.setdefault(row["meta"].get("group", row["id"]), []).append(row)
        groups[category] = list(by_group.values())

    def cost(group):
        return sum(estimate_for_row(r) for r in group)

    chosen: dict[str, list[list[dict]]] = {}
    for category, options in groups.items():
        must = [g for g in options if any(r["meta"].get("blind_test") for r in g)]
        if must:  # the readings seen failing in a blind test are always listened to
            chosen[category] = must
            continue
        if not options:
            continue
        costs = sorted(cost(g) for g in options)
        median = costs[len(costs) // 2]
        chosen[category] = [rng.choice([g for g in options if cost(g) <= median])]
    spent = sum(cost(g) for gs in chosen.values() for g in gs)
    if spent > budget:  # fall back to the cheapest group of each category (the blind-test items stay)
        chosen = {
            c: chosen[c] if any(r["meta"].get("blind_test") for g in chosen[c] for r in g) else [min(options, key=cost)]
            for c, options in groups.items() if options
        }
        spent = sum(cost(g) for gs in chosen.values() for g in gs)
        if spent > budget:
            raise ValueError(f"one group per category needs about {spent:.0f} s; the budget is {budget:.0f} s")
    progress = True
    while progress:
        progress = False
        for category in LISTEN_PRIORITY:
            taken = {id(g) for g in chosen.get(category, [])}
            fits = [g for g in groups.get(category, []) if id(g) not in taken and spent + cost(g) <= budget]
            if fits:
                pick = rng.choice(fits)
                chosen.setdefault(category, []).append(pick)
                spent += cost(pick)
                progress = True
    return [r["id"] for category in CATEGORIES for g in chosen.get(category, []) for r in g]


# ---- output ----


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_set(out: Path, rows_by_category: dict[str, list[dict]], listen_ids: list[str], *, seed: int, budget: float,
              prompts_source: str, force: bool = False) -> dict:
    out = Path(out)
    for category in CATEGORIES:
        path = out / category / "requests.jsonl"
        if path.exists() and not force:
            raise SystemExit(f"{path} exists (use --force to overwrite)")
    by_id = {row["id"]: row for rows in rows_by_category.values() for row in rows}
    listen_seconds = sum(estimate_for_row(by_id[i]) for i in listen_ids)
    for category in CATEGORIES:
        rows = rows_by_category[category]
        _write_jsonl(out / category / "requests.jsonl", rows)
        own = [i for i in listen_ids if i in {r["id"] for r in rows}]
        (out / category / "listen_ids.txt").write_text(",".join(own) + "\n", encoding="utf-8")
    (out / "listen_ids.txt").write_text("".join(i + "\n" for i in listen_ids), encoding="utf-8")
    manifest = {
        "dataset": DATASET,
        "seed": seed,
        "total": sum(len(r) for r in rows_by_category.values()),
        "categories": {c: len(rows_by_category[c]) for c in CATEGORIES},
        "sampling": {
            "rule": "temperature = 0.8 + 0.4*v/100, top_p = 1.0 - 0.2*v/100, top_k null",
            "expressiveness_per_category": {
                c: sorted({r["meta"]["expressiveness"] for r in rows_by_category[c]}) for c in CATEGORIES
            },
        },
        "separators": "not set on any request (turns are newline-joined, as in production)",
        "history": "multi_speaker items with meta.has_history carry the previous turn in meta.history_text; previous_takes "
                   "is empty and is filled after generation",
        "reference_source": prompts_source,
        "listen": {
            "budget_seconds": budget,
            "estimated_seconds": round(listen_seconds, 1),
            "estimate": "cer_text chars / 4.5 + 0.5 per event",
            "ids": listen_ids,
            "files": "listen_ids.txt (one per line); <category>/listen_ids.txt (comma-joined, for abpage --include-ids)",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def default_meta_lst(root: str | None = None) -> Path:
    from d3eval.datasets import DATASET_META, resolve_seedtts_root

    return resolve_seedtts_root(root) / DATASET_META["test-zh"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.scene3_requests", description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--listen-seconds", type=float, default=180.0)
    parser.add_argument("--bank", type=Path, default=BANK_PATH)
    parser.add_argument("--seedtts-root", default=None, help="Seed-TTS-eval root (default: D3EVAL_SEEDTTS_ROOT or the O: path)")
    parser.add_argument("--no-check-files", action="store_true", help="do not require the reference wavs to exist (tests)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    bank = json.loads(args.bank.read_text(encoding="utf-8"))
    meta_lst = default_meta_lst(args.seedtts_root)
    prompts = load_prompts(meta_lst, check_files=not args.no_check_files)
    rows = build_all(bank, prompts, args.seed)
    listen = pick_listen(rows, args.listen_seconds, args.seed)
    manifest = write_set(args.out, rows, listen, seed=args.seed, budget=args.listen_seconds,
                         prompts_source=f"{meta_lst.as_posix()} ({len(prompts)} unique prompts)", force=args.force)
    for category in CATEGORIES:
        print(f"{category}: {manifest['categories'][category]}")
    print(f"total {manifest['total']}; listening subset {len(listen)} items, about {manifest['listen']['estimated_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

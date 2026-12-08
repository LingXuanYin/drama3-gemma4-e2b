"""Plan one request set: abilities, reference sources, length buckets, source texts, references.

Everything that can be decided before a language model is involved is decided here, so the
reference assignment and the item ids do not depend on the rewrites:

  voice_cloning        plain request (no rewrite)
  continuation_edit    stage 1 is a plain request (no rewrite); stage 2 is built later from the
                       stage-1 run, after the one-word edit has been accepted
  point_tag            rewrite task (insert 1-3 point tags)
  multi_speaker        rewrite task (write 2-3 speakers from the source passage)

Source texts come from the split's pool. Within a split the picking order is: common-voice lines
first, then Wikipedia sentences (short and medium) or paragraphs (long). One Wikipedia paragraph
is used at most once per config, so its sentences and the paragraph never meet in one split.
Short-bucket sources have a floor: a multi-speaker item takes 12 characters for two speakers and 18
for three (MS_MIN_SOURCE_CHARS), and a continuation edit takes 12 (CE_MIN_SOURCE_CHARS), so each
speaker can have a whole sentence and an edit has room for its change.

The stats config also marks a paired subset (Config.paired_*): long multi-sentence voice-cloning
texts and multi-speaker items that have references. Pairing decides which slots and texts are
paired; the (ability, bucket, reference) counts of the plan are the same with or without it.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from d3eval.runfiles import request_row
from d3eval.tts import SAMPLING_PRESETS, Clip, EvalItem, TTSRequest

from corpus import CV_SOURCE, bucket_of, count_chars, normalize_key, split_sentences
from refs import GENSHIN, ZH, Ref

ABILITIES = ("voice_cloning", "multi_speaker", "point_tag", "continuation_edit")
CODES = {"voice_cloning": "vc", "multi_speaker": "ms", "point_tag": "pt", "continuation_edit": "ce"}
BUCKETS = ("le20", "21-60", "gt60")
BUCKET_BOUNDS = {"le20": (1, 20), "21-60": (21, 60), "gt60": (61, 160)}
REWRITE_ABILITIES = ("multi_speaker", "point_tag", "continuation_edit")
POINT_TAGS = ("laughs", "sighs", "pause", "gasps", "clears throat", "hesitates", "coughs")
EDIT_MAX_CHARS = 8
MS_SPEAKER_CHOICES = (2, 2, 3)  # two speakers twice as often as three
# train: two speakers in 70%, three in 20%, four in 10% (dialogues have two people, so 3-4 speakers are rewrites)
TRAIN_SPEAKER_CHOICES = (2, 2, 2, 2, 2, 2, 2, 3, 3, 4)
MIN_ROLE_CHARS = 7  # every speaker of a train multi-speaker item: at least this many characters (about 2 s)
# train: the colloquial items (dialogue runs and turns) are this share of the whole train set, split between the
# two dialogue sources by Config.colloquial_split
COLLOQUIAL_TOTAL_SHARE = 0.3
PAIR_LONG = "long-multi-sentence"  # voice cloning, 61-160 characters, three or more sentences
PAIR_SPEAKER = "multi-speaker"  # multi-speaker item whose speakers have references
# shortest source for a short-bucket item: a dialogue needs a whole sentence per speaker, and an edit of at
# most half the source needs room for its change
MS_MIN_SOURCE_CHARS = {2: 12, 3: 18}
CE_MIN_SOURCE_CHARS = 12


@dataclass(frozen=True)
class Config:
    name: str
    split: str
    ability_share: Mapping[str, float]
    ref_share: Mapping[str, float]
    bucket_share: Mapping[str, float]
    # Paired subset, as shares of all items (0 = none). Counted inside the total, not on top of it.
    paired_long_share: float = 0.0
    paired_speaker_share: float = 0.0
    # Train only (plan_train.py). Zero, empty or off for stats and eval, which keep their plans byte for byte.
    colloquial_total_share: float = 0.0  # share of all items that come from dialogues (runs and turns)
    colloquial_split: Mapping[str, float] = field(default_factory=dict)  # each dialogue source's share of those
    dialogue_multi: bool = False  # two-speaker multi-speaker items come from dialogue runs first
    topic_filter: bool = False  # drop politics, sexual and violence sentences (topicfilter.py)
    min_role_chars: int = 0  # every speaker of a multi-speaker item has at least this many characters
    speaker_choices: tuple = MS_SPEAKER_CHOICES
    short_max_speakers: int = 0  # 0: no limit; train gives the le20 bucket two speakers at most
    # eval04 only: Chinese prompts only where the acoustic screen (datagen/zh_refs_excluded.json) passed them
    zh_screened: bool = False


_STATS_ABILITY = {"voice_cloning": 0.4, "multi_speaker": 0.2, "point_tag": 0.2, "continuation_edit": 0.2}
_BUCKETS = {"le20": 0.4, "21-60": 0.4, "gt60": 0.2}
CONFIGS = {
    # 13's badcase statistics and the 04 test set: Chinese text; Genshin voices, Seed-TTS-eval prompts, none
    "stats": Config(
        "stats",
        "stats",
        _STATS_ABILITY,
        {"genshin": 0.5, "zh": 0.3, "none": 0.2},
        _BUCKETS,
        paired_long_share=0.06,  # about 60 of 1000
        paired_speaker_share=0.04,  # about 40 of 1000
    ),
    "eval": Config("eval", "eval", _STATS_ABILITY, {"genshin": 0.5, "zh": 0.3, "none": 0.2}, _BUCKETS),
    # 06's training data: no Chinese references (they are evaluation-set audio)
    "train": Config(
        "train",
        "train",
        {"voice_cloning": 0.30, "multi_speaker": 0.23, "point_tag": 0.23, "continuation_edit": 0.24},
        {"genshin": 0.75, "none": 0.25},
        _BUCKETS,
        colloquial_total_share=COLLOQUIAL_TOTAL_SHARE,
        colloquial_split={"kdconv": 0.5, "lccc": 0.5},
        dialogue_multi=True,
        topic_filter=True,
        min_role_chars=MIN_ROLE_CHARS,
        speaker_choices=TRAIN_SPEAKER_CHOICES,
        short_max_speakers=2,
    ),
    # the 04 test set in the train's rules (role floor, topic filter, two speakers in the short bucket), on the eval
    # split with no dialogues; Chinese prompts only where the acoustic screen passed them
    "eval04": Config(
        "eval04",
        "eval",
        {"voice_cloning": 0.0, "multi_speaker": 0.5, "point_tag": 0.0, "continuation_edit": 0.5},
        {"zh": 1.0},
        _BUCKETS,
        topic_filter=True,
        min_role_chars=MIN_ROLE_CHARS,
        speaker_choices=(2,),  # the teacher cannot keep three or more referenced voices apart (d3-eval, 11-30)
        short_max_speakers=2,
        zh_screened=True,
    ),
}


class PlanError(ValueError):
    """The pool or the reference pools cannot supply what the config asks for."""


def allocate(total: int, shares: Mapping[str, float]) -> dict[str, int]:
    """Integer counts that sum to total, proportional to shares (largest remainder, stable)."""
    keys = list(shares)
    raw = {k: round(total * shares[k], 9) for k in keys}
    counts = {k: math.floor(raw[k]) for k in keys}
    short = total - sum(counts.values())
    order = sorted(keys, key=lambda k: (-(raw[k] - counts[k]), keys.index(k)))
    for k in order[:short]:
        counts[k] += 1
    return counts


@dataclass
class Plan:
    config: Config
    seed: int
    total: int
    items: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    @property
    def dataset(self) -> str:
        return f"datagen-{self.config.name}"


class _Texts:
    """Picks source passages for one split, one unit at most once, CV lines before the rest."""

    def __init__(self, records: Sequence[dict], rng: random.Random, excluded: set[str]) -> None:
        # queues keyed by (bucket, minimum characters); the plain queue of a bucket has minimum 0
        self._queues: dict[tuple[str, int], list[dict]] = {}
        self._pos: dict[tuple[str, int], int] = {}
        self._used_units: set[str] = set()
        self._excluded = excluded
        self._records = records
        for bucket in BUCKETS:
            tiers = []
            for kind in ("line", "sentence", "paragraph"):
                tier = sorted(
                    (r for r in records if r["bucket"] == bucket and r["kind"] == kind),
                    key=lambda r: r["key"],
                )
                rng.shuffle(tier)
                tiers.extend(tier)
            self._queues[(bucket, 0)] = tiers
            self._pos[(bucket, 0)] = 0

    def _key(self, bucket: str, min_chars: int) -> tuple[str, int]:
        key = (bucket, min_chars)
        if key not in self._queues:
            plain = self._queues[(bucket, 0)]
            self._queues[key] = [r for r in plain if count_chars(r["text"]) >= min_chars]
            self._pos[key] = 0
        return key

    def _live(self, record: dict) -> bool:
        return record["unit"] not in self._used_units and normalize_key(record["text"]) not in self._excluded

    def take(self, bucket: str, min_chars: int = 0) -> dict:
        """The next usable passage of the bucket with at least min_chars characters."""
        key = self._key(bucket, min_chars)
        queue = self._queues[key]
        while self._pos[key] < len(queue):
            record = queue[self._pos[key]]
            self._pos[key] += 1
            if not self._live(record):
                continue
            self._used_units.add(record["unit"])
            return record
        if min_chars:
            raise PlanError(f"not enough {bucket} texts of {min_chars}+ characters in this split for this config")
        raise PlanError(f"not enough {bucket} texts in this split for this config")

    def available(self, bucket: str) -> int:
        key = (bucket, 0)
        queue = self._queues[key]
        return sum(1 for r in queue[self._pos[key]:] if self._live(r))

    def pick_long_multi(self, n: int, rng: random.Random) -> list[dict]:
        """n paragraphs of 61-160 characters with three or more sentences, one unit each.

        Called before the general picks, so the paired subset cannot be short of texts."""
        if n == 0:
            return []
        candidates = sorted(
            (r for r in self._records if r["bucket"] == "gt60" and is_multi_sentence(r["text"])),
            key=lambda r: r["key"],
        )
        rng.shuffle(candidates)
        picked: list[dict] = []
        for record in candidates:
            if len(picked) == n:
                break
            if record["unit"] in self._used_units or normalize_key(record["text"]) in self._excluded:
                continue
            self._used_units.add(record["unit"])
            picked.append(record)
        if len(picked) < n:
            raise PlanError(f"not enough multi-sentence long texts for the paired subset: {len(picked)} of {n}")
        return picked


def is_multi_sentence(text: str) -> bool:
    return len(split_sentences(text)) >= 3


def paired_count(total: int, share: float) -> int:
    """Size of a paired subset: its share of the total, rounded half up."""
    return math.floor(round(total * share, 9) + 0.5)


def _paired_slots(ability: str, ref_seq: Sequence[str], bucket_seq: Sequence[str],
                  n_long: int, n_speaker: int, pair_rng: random.Random) -> dict[int, str]:
    """1-based index (the id number) -> paired kind, for the items of one ability.

    Long pairs are voice-cloning items in the gt60 bucket. Speaker pairs are multi-speaker items with
    references and more than 20 characters: a speaker-bleed check needs both."""
    if ability == "voice_cloning" and n_long:
        slots = [i for i, b in enumerate(bucket_seq, start=1) if b == "gt60"]
        return {i: PAIR_LONG for i in pair_rng.sample(slots, n_long)}
    if ability == "multi_speaker" and n_speaker:
        slots = [i for i, (s, b) in enumerate(zip(ref_seq, bucket_seq), start=1)
                 if s != "none" and b != "le20"]
        if len(slots) < n_speaker:
            raise PlanError(f"paired subset needs {n_speaker} multi-speaker items with references and more "
                            f"than 20 characters; the plan has {len(slots)}")
        return {i: PAIR_SPEAKER for i in pair_rng.sample(slots, n_speaker)}
    return {}


def _check_refs_for(config: Config, refs_by_source: Mapping[str, Sequence[Ref]]) -> None:
    for source, share in config.ref_share.items():
        if share > 0 and source != "none" and not refs_by_source.get(source):
            raise PlanError(f"config {config.name} needs {source} references but none were loaded")
        if source == ZH and config.name == "train":
            raise PlanError("train must not use zh references: they are evaluation-set audio")


def build_plan(
    *,
    config: Config,
    total: int,
    seed: int,
    pool_records: Sequence[dict],
    refs_by_source: Mapping[str, Sequence[Ref]],
    exclusions: set[str],
    seed_root: str | Path | None = None,
) -> Plan:
    _check_refs_for(config, refs_by_source)
    split_records = [r for r in pool_records if r["split"] == config.split]
    rng = random.Random(f"{seed}|{config.name}|{total}|plan")
    texts = _Texts(split_records, rng, exclusions)
    plan = Plan(config=config, seed=seed, total=total)
    turns: Counter = Counter()  # uses of each character so far in this plan (Genshin picks)
    ability_counts = allocate(total, config.ability_share)

    # The paired subset draws from its own generator, so pairing decides which slots and texts are
    # paired without moving the (ability, bucket, reference) assignment of the rest of the plan.
    pair_rng = random.Random(f"{seed}|{config.name}|{total}|paired")
    n_long = paired_count(total, config.paired_long_share)
    n_speaker = paired_count(total, config.paired_speaker_share)
    vc_long_slots = allocate(ability_counts["voice_cloning"], config.bucket_share)["gt60"]
    if n_long > vc_long_slots:
        raise PlanError(f"paired subset needs {n_long} long voice-cloning items; "
                        f"config {config.name} has {vc_long_slots} gt60 slots")
    long_pairs = texts.pick_long_multi(n_long, pair_rng)

    for ability in ABILITIES:
        n = ability_counts[ability]
        ref_counts = allocate(n, config.ref_share)
        ref_seq = [s for s in config.ref_share for _ in range(ref_counts[s])]
        bucket_counts = allocate(n, config.bucket_share)
        bucket_seq = [b for b in config.bucket_share for _ in range(bucket_counts[b])]
        rng.shuffle(ref_seq)
        rng.shuffle(bucket_seq)
        paired = _paired_slots(ability, ref_seq, bucket_seq, n_long, n_speaker, pair_rng)
        for index in range(1, n + 1):
            ref_source = ref_seq[index - 1]
            bucket = bucket_seq[index - 1]
            pair = paired.get(index)
            speakers = rng.choice(MS_SPEAKER_CHOICES) if ability == "multi_speaker" else 1
            minimum = _min_source_chars(ability, bucket, speakers)
            source = long_pairs.pop() if pair == PAIR_LONG else texts.take(bucket, minimum)
            refs = _pick_refs(rng, ref_source, speakers, refs_by_source, turns, seed_root, config)
            item = {
                "id": f"{config.name}-{CODES[ability]}-{index:04d}",
                "ability": ability,
                "ref_source": ref_source,
                "length_bucket": bucket,
                "speakers": speakers,
                "refs": [
                    {"ref_id": r.ref_id, "audio_path": r.audio_path, "text": r.text, "source": r.source,
                     "speaker": r.speaker}
                    for r in refs
                ],
                "source": {
                    "text": source["text"],
                    "source": source["source"],
                    "kind": source["kind"],
                    "unit": source["unit"],
                    "key": source["key"],
                },
                "text": source["text"] if ability == "voice_cloning" else None,
                "paired": pair,
            }
            plan.items.append(item)
            if pair:
                plan.counts[f"paired:{pair}"] += 1
            plan.counts[f"{ability}"] += 1
            plan.counts[f"{ability}:{bucket}"] += 1
            plan.counts[f"{ability}:ref={ref_source}"] += 1
            plan.counts[f"source={source['source']}/{source['kind']}"] += 1
    _guard(plan, exclusions, seed_root)
    return plan


def _min_source_chars(ability: str, bucket: str, speakers: int) -> int:
    """Shortest source an item may take (0: any). Short multi-speaker dialogues need a whole sentence per
    speaker; continuation edits need room for their change."""
    if ability == "multi_speaker" and bucket == "le20":
        return MS_MIN_SOURCE_CHARS[speakers]
    if ability == "continuation_edit":
        return CE_MIN_SOURCE_CHARS
    return 0


def _pick_refs(rng, ref_source, speakers, refs_by_source, turns, seed_root, config) -> list[Ref]:
    if ref_source == "none":
        return []
    pool = list(refs_by_source[ref_source])
    if ref_source == GENSHIN:
        return _pick_characters(rng, speakers, pool, turns)
    if len(pool) < speakers:
        raise PlanError(f"{ref_source} has {len(pool)} references, need {speakers} distinct")
    return rng.sample(pool, speakers)


def _pick_characters(rng, speakers: int, pool: Sequence[Ref], turns: Counter) -> list[Ref]:
    """Distinct characters, each drawn uniformly; a character's clips are used in their own order, one
    after the other. turns counts how many clips of each character this plan has used so far."""
    clips: dict[str, list[Ref]] = {}
    for ref in pool:
        clips.setdefault(ref.speaker, []).append(ref)
    names = sorted(clips)
    if len(names) < speakers:
        raise PlanError(f"{GENSHIN} has {len(names)} characters, need {speakers} distinct")
    picked = []
    for name in rng.sample(names, speakers):
        own = clips[name]
        picked.append(own[turns[name] % len(own)])
        turns[name] += 1
    return picked


def _guard(plan: Plan, exclusions: set[str], seed_root) -> None:
    """Belt and braces: no evaluation text and, for train, no evaluation audio."""
    seed_prefix = Path(seed_root).resolve().as_posix().lower() if seed_root else None
    for item in plan.items:
        if normalize_key(item["source"]["text"]) in exclusions:
            raise PlanError(f"{item['id']}: source text is an evaluation-set text")
        for ref in item["refs"]:
            if seed_prefix and plan.config.name == "train":
                if ref["audio_path"].lower().startswith(seed_prefix):
                    raise PlanError(f"{item['id']}: train item uses evaluation-set audio")


def ability_meta(plan: Plan, item: dict, **extra) -> dict:
    meta = {
        "dataset": plan.dataset,
        "ability": item["ability"],
        "ref_source": item["ref_source"],
        "text_source": f"{item['source']['source']}/{item['source']['kind']}",
        "length_bucket": item["length_bucket"],
        "split": plan.config.split,
        "item_id": item["id"],
        "ref_ids": [r["ref_id"] for r in item["refs"]],
        "ref_speakers": [r["speaker"] for r in item["refs"]],
    }
    if item.get("paired"):
        meta["paired"] = item["paired"]
    meta.update(extra)
    return meta


def _clips(refs: Sequence[dict], texts: Sequence[str] | None = None) -> tuple[Clip, ...]:
    out = []
    for i, r in enumerate(refs):
        text = texts[i] if texts is not None else r["text"]
        out.append(Clip(audio_path=Path(r["audio_path"]), text=text))
    return tuple(out)


def make_request_row(request_id: str, text: str, refs: Sequence[dict], meta: dict,
                     *, text_refs: Sequence[str] | None = None,
                     previous_takes: Sequence[Clip] = ()) -> dict:
    """A row in the run-dir request format, written by d3eval.runfiles.request_row itself."""
    req = TTSRequest(
        id=request_id,
        text=text,
        references=_clips(refs, text_refs),
        previous_takes=tuple(previous_takes),
        sampling=SAMPLING_PRESETS["report"],
    )
    return request_row(EvalItem(request=req, meta=meta))


def plan_request_rows(plan: Plan) -> list[dict]:
    """Requests that need no rewrite: voice cloning, continuation-edit stage 1, and train multi-speaker items
    whose dialogue turns are the text already."""
    rows = []
    for item in plan.items:
        if item["ability"] == "voice_cloning":
            meta = ability_meta(plan, item, cer_text=item["source"]["text"])
            rows.append(make_request_row(item["id"], item["source"]["text"], item["refs"], meta))
        elif item["ability"] == "continuation_edit":
            meta = ability_meta(plan, item, cer_text=item["source"]["text"], stage=1)
            rows.append(make_request_row(f"{item['id']}-s1", item["source"]["text"], item["refs"], meta))
        elif item.get("dialogue"):
            rows.append(dialogue_row(plan, item))
    return sorted(rows, key=lambda r: r["id"])


def dialogue_row(plan: Plan, item: dict) -> dict:
    """The request row of a dialogue multi-speaker item. The same shape apply_rewrites writes for an accepted
    rewrite (canonical text, speakers, segments, reference text with its speaker tag), so the two cannot drift."""
    segments = item["dialogue"]["segments"]
    refs = item["refs"]
    text_refs = [f"<|speaker:{n}|> {r['text']}" for n, r in enumerate(refs)]
    speakers = [{"speaker": n, "ref_id": refs[n]["ref_id"] if refs else None} for n in range(item["speakers"])]
    meta = ability_meta(
        plan, item,
        cer_text="".join(s["text"] for s in segments),
        speakers=speakers,
        segments=segments,
        source_text=item["source"]["text"],
    )
    return make_request_row(item["id"], item["dialogue"]["canonical"], refs, meta, text_refs=text_refs)


def rewrite_tasks(plan: Plan, ids: set[str] | None = None) -> list[dict]:
    """The rewrite tasks for point_tag, multi_speaker and continuation_edit (optionally a subset)."""
    tasks = []
    for item in plan.items:
        if item["ability"] not in REWRITE_ABILITIES:
            continue
        if item.get("dialogue"):  # a dialogue window is already the multi-speaker text
            continue
        if ids is not None and item["id"] not in ids:
            continue
        lo, hi = BUCKET_BOUNDS[item["length_bucket"]]
        base = {
            "task_id": item["id"],
            "source_text": item["source"]["text"],
            "length_bucket": item["length_bucket"],
            # train has its own addendum (speaker floor, topic filter); stats and eval keep the one file
            "instructions": ("datagen/REWRITE_INSTRUCTIONS_TRAIN.md" if plan.config.topic_filter
                             else "datagen/REWRITE_INSTRUCTIONS.md"),
        }
        if item["ability"] == "point_tag":
            base["type"] = "point_tag"
            base["constraints"] = {
                "tags_min": 1,
                "tags_max": 3,
                "allowed_tags": [f"[{t}]" for t in POINT_TAGS],
            }
        elif item["ability"] == "multi_speaker":
            base["type"] = "multi_speaker"
            base["constraints"] = {
                "speakers": item["speakers"],
                "speaker_ids": list(range(item["speakers"])),
                "min_chars": lo,
                "max_chars": hi,
            }
            if plan.config.min_role_chars:  # train only: stats and eval tasks keep their exact shape
                base["constraints"]["min_role_chars"] = plan.config.min_role_chars
        else:
            base["type"] = "continuation_edit"
            base["constraints"] = {"edits": 1, "max_edit_chars": EDIT_MAX_CHARS,
                                   "ops": ["replace", "insert", "delete"]}
        if plan.config.topic_filter:  # train only
            base["topic_filter"] = True
        tasks.append(base)
    return sorted(tasks, key=lambda t: t["task_id"])


def plan_summary(plan: Plan) -> dict:
    return {
        "config": plan.config.name,
        "split": plan.config.split,
        "seed": plan.seed,
        "total": plan.total,
        "items": len(plan.items),
        "counts": dict(sorted(plan.counts.items())),
        "bucket_targets": dict(plan.config.bucket_share),
    }


def paired_ids(plan: Plan) -> list[str]:
    """Ids of the paired subset, sorted (written to paired-ids.txt by the plan command)."""
    return sorted(item["id"] for item in plan.items if item.get("paired"))

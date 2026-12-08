"""The train plan with dialogue sources. Train uses all of it; eval04 comes through here with no dialogues, for the
train rules (topic filter, role floor, short-bucket cap). Stats and eval never come through here.

Slots are drawn the same way as plan.build_plan (abilities, reference sources, length buckets, speaker counts),
then filled in three passes, so the scarce supply goes first. The colloquial total is Config.colloquial_total_share
of the train set (about 30%); it is split between the two dialogue sources by Config.colloquial_split:
  1. two-speaker multi-speaker items take a run of consecutive KdConv turns, up to KdConv's half of the total;
     the two-speaker items KdConv cannot reach take LCCC runs (they count against the LCCC part of the total);
  2. the single-sentence abilities (voice cloning, point tag, continuation edit) take LCCC turns for what is left
     of the total; each ability's share is what the total leaves over, split by the size of the ability;
  3. everything still open takes a common-voice line or a Wikipedia text, as in the stats plan.
Three and four speakers are never dialogue (dialogues have two people): they are rewrite tasks, as before.

One dialogue is one unit: it gives one item (a turn or a run of turns) per plan. A run keeps its speakers
alternating, every speaker keeps MIN_ROLE_CHARS characters, the run's length is in its bucket, no turn is
flagged by the topic filter and the run does not overlap a stats or eval text (dialogues.GuardIndex).
Reference voices are drawn at random per speaker (distinct within an item), from the seed.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Sequence

import corpus
import topicfilter
from corpus import bucket_of, count_chars, normalize_key
from dialogues import GuardIndex
from plan import (
    ABILITIES,
    CE_MIN_SOURCE_CHARS,
    CODES,
    MS_MIN_SOURCE_CHARS,
    Config,
    Plan,
    _Texts,
    _check_refs_for,
    _guard,
    _pick_refs,
    allocate,
)

SOURCES = ("lccc", "kdconv")
SINGLE_ABILITIES = ("voice_cloning", "point_tag", "continuation_edit")


def _round_half_up(x: float) -> int:
    return math.floor(round(x, 9) + 0.5)


class DialoguePicker:
    """Turns and runs of turns for train items. Each source is walked in an order fixed by the seed, with one
    pointer per (source, kind, bucket), so every dialogue is looked at once per pointer and a pick is cheap."""

    def __init__(self, dialogues: Sequence[dict], rng: random.Random, guard: GuardIndex,
                 min_role_chars: int) -> None:
        ordered = sorted(dialogues, key=lambda d: d["unit"])
        self._items = {src: [d for d in ordered if d["source"] == src] for src in SOURCES}
        for src in SOURCES:
            rng.shuffle(self._items[src])
        self._pos: dict[tuple[str, str, str], int] = {}
        self._used: set[str] = set()
        self._rng = rng
        self._guard = guard
        self._floor = min_role_chars

    def turn(self, bucket: str, source: str) -> tuple[dict, None] | None:
        return self._scan(source, "turn", bucket)

    def window(self, bucket: str, source: str) -> tuple[dict, dict] | None:
        return self._scan(source, "window", bucket)

    def _scan(self, source: str, kind: str, bucket: str):
        items = self._items[source]
        key = (source, kind, bucket)
        p = self._pos.get(key, 0)
        found = None
        while p < len(items):
            d = items[p]
            p += 1
            if d["unit"] in self._used:
                continue
            found = self._turn_in(d, bucket) if kind == "turn" else self._window_in(d, bucket)
            if found is not None:
                self._used.add(d["unit"])
                break
        self._pos[key] = p
        return found

    def _turn_in(self, d: dict, bucket: str):
        choices = [i for i, text in enumerate(d["turns"])
                   if text and bucket_of(text) == bucket and not topicfilter.is_flagged(text)]
        if not choices:
            return None
        text = d["turns"][self._rng.choice(choices)]
        return {"text": text, "source": d["source"], "kind": "turn", "unit": d["unit"],
                "key": normalize_key(text)}, None

    def _window_in(self, d: dict, bucket: str):
        turns = d["turns"]
        clean = [bool(text) and not topicfilter.is_flagged(text) for text in turns]  # once per dialogue
        options = []
        for start in range(len(turns)):
            for length in (2, 3, 4):
                end = start + length
                if end > len(turns):
                    break
                if not all(clean[start:end]):
                    break  # a dropped or flagged turn ends every longer run that starts here too
                run = turns[start:end]
                joined = "".join(run)
                if bucket_of(joined) != bucket:
                    continue
                roles = [0, 0]
                for k, text in enumerate(run):
                    roles[k % 2] += count_chars(text)
                if self._floor and min(roles) < self._floor:
                    continue
                if self._guard.conflicts(joined):
                    continue
                options.append(run)
        if not options:
            return None
        run = self._rng.choice(options)
        joined = "".join(run)
        segments = [{"speaker": k % 2, "text": text} for k, text in enumerate(run)]
        canonical = " ".join(f"<|speaker:{s['speaker']}|> {s['text']}" for s in segments)
        source = {"text": joined, "source": d["source"], "kind": "window", "unit": d["unit"],
                  "key": normalize_key(joined)}
        return source, {"segments": segments, "canonical": canonical}


def _train_min_source_chars(ability: str, bucket: str, speakers: int, floor: int) -> int:
    """Shortest text an open slot may take. A two-speaker item in the short bucket keeps the stats floor (12
    characters); above it every speaker needs its floor."""
    if ability == "multi_speaker":
        if bucket == "le20":
            return MS_MIN_SOURCE_CHARS[speakers]
        return floor * speakers
    if ability == "continuation_edit":
        return CE_MIN_SOURCE_CHARS
    return 0


def build_colloquial_plan(
    *,
    config: Config,
    total: int,
    seed: int,
    pool_records: Sequence[dict],
    refs_by_source: dict,
    exclusions: set[str],
    seed_root=None,
    dialogues: Sequence[dict],
    guard_texts: Sequence[str],
) -> Plan:
    """The train plan. pool_records: every record of the sentence pool (the split is taken from the config);
    dialogues: rows of dialogues.jsonl; guard_texts: the stats and eval texts."""
    _check_refs_for(config, refs_by_source)
    counts: Counter = Counter()
    split_records = [r for r in pool_records if r["split"] == config.split]
    if config.topic_filter:
        kept = []
        for r in split_records:
            if topicfilter.is_flagged(r["text"]):
                counts[f"topic_dropped:{r['source']}/{r['kind']}"] += 1
            else:
                kept.append(r)
        split_records = kept

    rng = random.Random(f"{seed}|{config.name}|{total}|colloquial")
    texts = _Texts(split_records, rng, exclusions)
    picker = DialoguePicker(dialogues, rng, GuardIndex(guard_texts), config.min_role_chars)
    plan = Plan(config=config, seed=seed, total=total)
    plan.counts.update(counts)
    turns: Counter = Counter()  # uses of each character so far in this plan (Genshin picks)
    ability_counts = allocate(total, config.ability_share)

    # slots: abilities, reference sources, buckets and speaker counts
    slots: list[dict] = []
    for ability in ABILITIES:
        n = ability_counts[ability]
        ref_counts = allocate(n, config.ref_share)
        ref_seq = [s for s in config.ref_share for _ in range(ref_counts[s])]
        bucket_counts = allocate(n, config.bucket_share)
        bucket_seq = [b for b in config.bucket_share for _ in range(bucket_counts[b])]
        rng.shuffle(ref_seq)
        rng.shuffle(bucket_seq)
        for index in range(1, n + 1):
            bucket = bucket_seq[index - 1]
            speakers = rng.choice(config.speaker_choices) if ability == "multi_speaker" else 1
            if ability == "multi_speaker" and config.short_max_speakers and bucket == "le20":
                speakers = min(speakers, config.short_max_speakers)
            slots.append({"ability": ability, "index": index, "ref_source": ref_seq[index - 1],
                          "bucket": bucket, "speakers": speakers, "colloquial": False,
                          "source": None, "dialogue": None})

    # the colloquial total, and KdConv's share of it
    colloquial_total = _round_half_up(config.colloquial_total_share * total)
    kdconv_cap = allocate(colloquial_total, config.colloquial_split).get("kdconv", 0)
    plan.counts["colloquial_target:total"] = colloquial_total
    plan.counts["colloquial_target:kdconv"] = kdconv_cap

    # pass 1: two-speaker multi-speaker items from dialogue runs; KdConv first, LCCC for the rest
    two = [s for s in slots if s["ability"] == "multi_speaker" and s["speakers"] == 2]
    rng.shuffle(two)
    kdconv_runs = lccc_runs = 0
    if config.dialogue_multi:
        for slot in two:
            if kdconv_runs >= kdconv_cap:
                break
            found = picker.window(slot["bucket"], "kdconv")
            if found is not None:
                slot["source"], slot["dialogue"] = found
                kdconv_runs += 1
        for slot in two:
            if slot["source"] is not None or kdconv_runs + lccc_runs >= colloquial_total:
                continue
            found = picker.window(slot["bucket"], "lccc")
            if found is not None:
                slot["source"], slot["dialogue"] = found
                lccc_runs += 1

    # pass 2: the single-sentence abilities take what the colloquial total has left, as LCCC turns
    singles_total = max(0, colloquial_total - kdconv_runs - lccc_runs)
    single_share_total = sum(ability_counts[a] for a in SINGLE_ABILITIES)
    per_ability = allocate(singles_total, {a: ability_counts[a] / single_share_total for a in SINGLE_ABILITIES})
    for ability in SINGLE_ABILITIES:
        plan.counts[f"colloquial_target:{ability}"] = per_ability[ability]
        indices = [k for k, s in enumerate(slots) if s["ability"] == ability]
        for k in (rng.sample(indices, per_ability[ability]) if per_ability[ability] else []):
            slots[k]["colloquial"] = True
    for slot in slots:
        if slot["colloquial"] and slot["source"] is None:
            found = picker.turn(slot["bucket"], "lccc")
            if found is not None:
                slot["source"] = found[0]

    # pass 3: everything still open takes a common-voice line or a Wikipedia text
    for slot in slots:
        if slot["source"] is None:
            minimum = _train_min_source_chars(slot["ability"], slot["bucket"], slot["speakers"],
                                              config.min_role_chars)
            slot["source"] = texts.take(slot["bucket"], minimum)

    # items, in slot order (ids follow the ability order, as in the stats plan)
    for slot in slots:
        ability, index, bucket, speakers = slot["ability"], slot["index"], slot["bucket"], slot["speakers"]
        src = slot["source"]
        refs = _pick_refs(rng, slot["ref_source"], speakers, refs_by_source, turns, seed_root, config)
        item = {
            "id": f"{config.name}-{CODES[ability]}-{index:04d}",
            "ability": ability,
            "ref_source": slot["ref_source"],
            "length_bucket": bucket,
            "speakers": speakers,
            "refs": [
                {"ref_id": r.ref_id, "audio_path": r.audio_path, "text": r.text, "source": r.source,
                 "speaker": r.speaker}
                for r in refs
            ],
            "source": {
                "text": src["text"],
                "source": src["source"],
                "kind": src["kind"],
                "unit": src["unit"],
                "key": src["key"],
            },
            "text": src["text"] if ability == "voice_cloning" else None,
            "paired": None,
        }
        if slot["dialogue"] is not None:
            item["dialogue"] = slot["dialogue"]
        plan.items.append(item)
        plan.counts[f"{ability}"] += 1
        plan.counts[f"{ability}:{bucket}"] += 1
        plan.counts[f"{ability}:ref={slot['ref_source']}"] += 1
        plan.counts[f"source={src['source']}/{src['kind']}"] += 1
        if src["source"] in SOURCES:
            plan.counts[f"colloquial:{ability}"] += 1
            plan.counts[f"colloquial:{ability}:{bucket}"] += 1
        if ability == "multi_speaker":
            kind = "dialogue" if slot["dialogue"] is not None else "rewrite"
            plan.counts[f"multi_{kind}:{speakers}"] += 1
    _guard(plan, exclusions, seed_root)
    return plan

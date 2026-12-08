"""Tests for the train plan with dialogue sources (datagen/plan_train.py and the train hooks in plan.py):
colloquial shares, dialogue windows (alternating speakers, the speaker floor, one unit per dialogue), the
rewrite tasks that remain, the request rows, the topic filter and the overlap guard.

The dialogues are synthetic and written in the shape datagen/dialogues.py writes. Nothing here reads D:."""

import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from build_fixtures import synthetic_pool, synthetic_refs  # noqa: E402

import corpus  # noqa: E402
import dialogues as dl  # noqa: E402
import plan  # noqa: E402
import plan_train  # noqa: E402
import rewrite as rw  # noqa: E402
import topicfilter  # noqa: E402
from plan import CONFIGS, MIN_ROLE_CHARS, plan_request_rows, rewrite_tasks  # noqa: E402

_DIGITS = "零一二三四五六七八九"
FILLER = "的是了我你他们好吗呢吧啊说来去看想要会能很都也就"
LENS_NC = (12, 15, 18, 22, 30, 45, 66, 90, 100)
LENS_LCCC = (8, 9, 10, 11, 12, 13, 15, 18, 20, 33, 48, 70)  # some turns in every length bucket


def _cnum(i: int) -> str:
    return "".join(_DIGITS[int(d)] for d in str(i))


def _text(tag: str, length: int) -> str:
    """Chinese only, `length` characters, distinct for each tag."""
    body = "".join(FILLER[(len(tag) * 5 + j * 3 + ord(tag[0])) % len(FILLER)] for j in range(length - len(tag)))
    return tag + body


def synthetic_dialogues() -> list[dict]:
    rows = []
    for d in range(160):  # KdConv-like: long, many turns, some over 60 characters
        turns = [_text(f"{_cnum(d)}{_cnum(t)}", LENS_NC[(d + t) % len(LENS_NC)]) for t in range(12)]
        rows.append({"unit": f"kdconv:{d}", "source": "kdconv", "turns": turns})
    for d in range(240):  # LCCC-like: three or four short turns
        turns = [_text(f"{_cnum(d)}{_cnum(t)}", LENS_LCCC[(d + t) % len(LENS_LCCC)]) for t in range(3 + d % 2)]
        rows.append({"unit": f"lccc:{d}", "source": "lccc", "turns": turns})
    return rows


def _long_mid_records(n: int = 160) -> list[dict]:
    """Common-voice-like train lines of 40 to 55 characters (the synthetic pool has none that long, and a
    four-speaker rewrite in the middle bucket needs 40)."""
    rows = []
    for i in range(n):
        text = _text(f"甲乙{_cnum(i)}", 40 + i % 16)
        key = corpus.normalize_key(text)
        rows.append({"key": key, "text": text, "source": "common-voice", "kind": "line", "unit": key,
                     "bucket": corpus.bucket_of(text), "split": "train"})
    return rows


@pytest.fixture(scope="module")
def pool():
    return synthetic_pool() + _long_mid_records()


@pytest.fixture(scope="module")
def refs():
    return synthetic_refs()


def make(pool, refs, *, total=200, seed=1, dialogues=None, guard_texts=(), exclusions=frozenset()):
    return plan_train.build_colloquial_plan(
        config=CONFIGS["train"], total=total, seed=seed, pool_records=pool, refs_by_source=refs,
        exclusions=set(exclusions), seed_root=None,
        dialogues=synthetic_dialogues() if dialogues is None else dialogues,
        guard_texts=list(guard_texts),
    )


def dialogue_items(p):
    return [i for i in p.items if i.get("dialogue")]


def test_the_train_config_turns_the_dialogue_features_on_and_stats_and_eval_keep_them_off():
    train = CONFIGS["train"]
    assert train.dialogue_multi and train.topic_filter
    assert train.min_role_chars == MIN_ROLE_CHARS == 7
    assert train.colloquial_total_share == 0.3  # the whole train set, dialogue windows included
    assert dict(train.colloquial_split) == {"kdconv": 0.5, "lccc": 0.5}
    assert train.short_max_speakers == 2
    for name in ("stats", "eval"):
        cfg = CONFIGS[name]
        assert not cfg.dialogue_multi and not cfg.topic_filter
        assert cfg.colloquial_total_share == 0 and not cfg.colloquial_split
        assert cfg.min_role_chars == 0


def test_only_lccc_and_kdconv_are_colloquial_sources():
    assert plan_train.SOURCES == ("lccc", "kdconv")


def test_a_two_speaker_window_can_be_under_twenty_characters_because_each_speaker_needs_seven(pool, refs):
    # two turns of 8 and 9 characters: each speaker has 7 or more, and the run is 17 characters, in the short bucket
    dialogues = [{"unit": f"lccc:s{d}", "source": "lccc",
                  "turns": [_text(f"甲{_cnum(d)}", 8), _text(f"乙{_cnum(d)}", 9)]} for d in range(60)]
    p = make(pool, refs, total=300, dialogues=dialogues)
    short = [i for i in dialogue_items(p) if i["length_bucket"] == "le20"]
    assert short, "two-speaker runs in the short bucket must be possible"
    assert min(corpus.count_chars(i["source"]["text"]) for i in short) < 20


def test_colloquial_items_carry_the_final_mark_that_the_build_gives_them(pool, refs):
    rows = [(d["source"], d["unit"].split(":", 1)[1], d["turns"]) for d in synthetic_dialogues()]
    built = [{"unit": d["unit"], "source": d["source"], "turns": [t["text"] for t in d["turns"]]}
             for d in dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                         counts=Counter())]
    p = make(pool, refs, total=200, dialogues=built)
    colloquial = [i for i in p.items if i["source"]["source"] in ("lccc", "kdconv")]
    assert colloquial
    for item in colloquial:
        assert corpus.FINAL_MARK.search(item["source"]["text"]), item["id"]
    for item in dialogue_items(p):
        for segment in item["dialogue"]["segments"]:
            assert corpus.FINAL_MARK.search(segment["text"]), item["id"]


def test_dialogue_windows_alternate_speakers_and_every_speaker_meets_the_floor(pool, refs):
    p = make(pool, refs, total=200)
    windows = dialogue_items(p)
    assert windows, "the synthetic dialogues must supply some windows"
    for item in windows:
        segments = item["dialogue"]["segments"]
        assert [s["speaker"] for s in segments] == [k % 2 for k in range(len(segments))]
        assert item["speakers"] == 2 and item["ability"] == "multi_speaker"
        totals = Counter()
        for s in segments:
            totals[s["speaker"]] += corpus.count_chars(s["text"])
        assert min(totals.values()) >= MIN_ROLE_CHARS, item["id"]
        expected = " ".join(f"<|speaker:{s['speaker']}|> {s['text']}" for s in segments)
        assert item["dialogue"]["canonical"] == expected


def test_a_two_speaker_item_in_the_short_bucket_gets_exactly_two_speakers(pool, refs):
    p = make(pool, refs, total=300)
    short = [i for i in p.items if i["ability"] == "multi_speaker" and i["length_bucket"] == "le20"]
    assert short and all(i["speakers"] == 2 for i in short)


def test_each_dialogue_is_used_at_most_once_across_windows_and_single_turns(pool, refs):
    p = make(pool, refs, total=300)
    units = [i["source"]["unit"] for i in p.items if i["source"]["kind"] in ("window", "turn")]
    assert len(units) == len(set(units))


def test_the_colloquial_items_are_thirty_percent_of_the_train_set_when_the_dialogues_supply_it(pool, refs):
    p = make(pool, refs, total=200)
    colloquial = [i for i in p.items if i["source"]["source"] in plan_train.SOURCES]
    assert len(colloquial) == round(0.3 * 200) == 60


def test_kdconv_runs_take_the_two_speaker_items_first_and_lccc_runs_the_rest(pool, refs):
    p = make(pool, refs, total=200)
    runs = dialogue_items(p)
    assert all(i["speakers"] == 2 for i in runs)
    kdconv = [i for i in runs if i["source"]["source"] == "kdconv"]
    lccc = [i for i in runs if i["source"]["source"] == "lccc"]
    assert kdconv and lccc
    assert all(i["length_bucket"] != "le20" for i in kdconv)  # the synthetic KdConv turns are long
    # every two-speaker item in the short bucket is a real run: LCCC supplies the ones KdConv cannot
    short_pairs = [i for i in p.items if i["ability"] == "multi_speaker" and i["speakers"] == 2
                   and i["length_bucket"] == "le20"]
    assert short_pairs and all(i.get("dialogue") for i in short_pairs)


def test_the_single_sentence_colloquial_share_is_what_the_total_leaves_over_and_is_not_fixed(pool, refs):
    p = make(pool, refs, total=200)
    runs = dialogue_items(p)
    singles = [i for i in p.items if i["ability"] in plan_train.SINGLE_ABILITIES]
    colloquial_singles = [i for i in singles if i["source"]["source"] in plan_train.SOURCES]
    assert len(colloquial_singles) == round(0.3 * 200) - len(runs)
    for ability in plan_train.SINGLE_ABILITIES:
        items = [i for i in singles if i["ability"] == ability]
        share = sum(1 for i in items if i["source"]["source"] in plan_train.SOURCES) / len(items)
        assert share < 0.3, ability


def test_three_and_four_speaker_items_are_rewrites_with_a_source_long_enough_for_their_speakers(pool, refs):
    p = make(pool, refs, total=300)
    multi = [i for i in p.items if i["ability"] == "multi_speaker" and i["speakers"] >= 3]
    assert multi, "the speaker choices include three and four speakers"
    for item in multi:
        assert not item.get("dialogue")
        assert corpus.count_chars(item["source"]["text"]) >= MIN_ROLE_CHARS * item["speakers"], item["id"]


def test_rewrite_tasks_leave_out_dialogue_items_and_carry_the_train_constraints(pool, refs):
    p = make(pool, refs, total=200)
    dialogue_ids = {i["id"] for i in dialogue_items(p)}
    tasks = rewrite_tasks(p)
    assert dialogue_ids.isdisjoint({t["task_id"] for t in tasks})
    for task in tasks:
        assert task["topic_filter"] is True
        if task["type"] == "multi_speaker":
            assert task["constraints"]["min_role_chars"] == MIN_ROLE_CHARS


def test_request_rows_include_the_dialogue_items_in_canonical_form(pool, refs):
    p = make(pool, refs, total=200)
    rows = {r["id"]: r for r in plan_request_rows(p)}
    for item in dialogue_items(p):
        row = rows[item["id"]]
        assert row["text"] == item["dialogue"]["canonical"]
        assert row["meta"]["speakers"] == [
            {"speaker": n, "ref_id": (item["refs"][n]["ref_id"] if item["refs"] else None)} for n in range(2)]
        assert row["meta"]["segments"] == item["dialogue"]["segments"]
        assert row["meta"]["text_source"].endswith("/window")


def test_dialogue_rows_and_accepted_rewrite_rows_have_the_same_shape(pool, refs):
    p = make(pool, refs, total=200)
    dialogue_row = next(r for r in plan_request_rows(p) if r["id"] == dialogue_items(p)[0]["id"])
    task = next(t for t in rewrite_tasks(p) if t["type"] == "multi_speaker" and t["constraints"]["speakers"] == 3)
    words = task["source_text"]
    k = 3
    pieces = [words[i * len(words) // k:(i + 1) * len(words) // k] for i in range(k)]
    candidate = " ".join(f"<|speaker:{n}|> {piece}。" for n, piece in enumerate(pieces))
    result = rw.apply_rewrites(p, {task["task_id"]: candidate})
    accepted = next(r for r in result["requests"] if r["id"] == task["task_id"])
    assert set(accepted) == set(dialogue_row)
    assert set(accepted["meta"]) == set(dialogue_row["meta"])


def test_topic_flagged_dialogue_turns_are_never_used(pool, refs):
    flagged = "习近平在会议上讲了话，大家都很关注。"
    dialogues = synthetic_dialogues()
    dialogues.append({"unit": "lccc:flagged", "source": "lccc",
                      "turns": [flagged, _text("一二三", 12), flagged, _text("四五六", 12)]})
    p = make(pool, refs, total=200, dialogues=dialogues)
    for item in p.items:
        assert not topicfilter.flags(item["source"]["text"]), item["id"]


def test_the_overlap_guard_keeps_windows_from_containing_a_stats_or_eval_text(pool, refs):
    dialogues = synthetic_dialogues()
    target = dialogues[0]["turns"][0]  # a turn that many windows of dialogue 0 would contain
    guarded = make(pool, refs, total=200, dialogues=dialogues, guard_texts=[target])
    for item in dialogue_items(guarded):
        assert target not in item["dialogue"]["canonical"], item["id"]


def test_eval_texts_are_never_handed_out(pool, refs):
    dialogues = synthetic_dialogues()
    banned = dialogues[5]["turns"][0]
    p = make(pool, refs, total=200, dialogues=dialogues, exclusions={corpus.normalize_key(banned)})
    for item in p.items:
        assert corpus.normalize_key(item["source"]["text"]) != corpus.normalize_key(banned)


def test_the_plan_is_identical_across_calls(pool, refs):
    a = make(pool, refs, total=200)
    b = make(pool, refs, total=200)
    assert a.items == b.items and a.counts == b.counts


def test_references_are_distinct_within_an_item_and_absent_for_no_reference_items(pool, refs):
    p = make(pool, refs, total=200)
    for item in p.items:
        ids = [r["ref_id"] for r in item["refs"]]
        assert len(ids) == len(set(ids))
        if item["ref_source"] == "none":
            assert item["refs"] == []
        else:
            assert len(item["refs"]) == item["speakers"]

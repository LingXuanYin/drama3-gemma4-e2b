"""Tests for datagen/plan.py: counts, reference assignment, unit use, guards, and the request rows."""

import inspect
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_fixtures import synthetic_pool, synthetic_refs  # noqa: E402

import corpus  # noqa: E402
import plan  # noqa: E402
from plan import CONFIGS, Config, PlanError, allocate, build_plan, plan_request_rows, rewrite_tasks  # noqa: E402
from refs import Ref  # noqa: E402


@pytest.fixture(scope="module")
def pool():
    return synthetic_pool()


@pytest.fixture(scope="module")
def refs():
    return synthetic_refs()


def make(pool, refs, config="stats", total=100, seed=1, exclusions=frozenset(), seed_root=None):
    return build_plan(
        config=CONFIGS[config] if isinstance(config, str) else config,
        total=total,
        seed=seed,
        pool_records=pool,
        refs_by_source=refs,
        exclusions=set(exclusions),
        seed_root=seed_root,
    )


def test_allocate_sums_to_total_and_follows_shares():
    assert allocate(1000, {"a": 0.4, "b": 0.2, "c": 0.2, "d": 0.2}) == {"a": 400, "b": 200, "c": 200, "d": 200}
    counts = allocate(7, {"x": 1 / 3, "y": 1 / 3, "z": 1 / 3})
    assert sum(counts.values()) == 7 and sorted(counts.values()) == [2, 2, 3]


def test_counts_follow_the_stats_shares_exactly(pool, refs):
    p = make(pool, refs, total=100)
    by_ability = Counter(item["ability"] for item in p.items)
    assert by_ability == {"voice_cloning": 40, "multi_speaker": 20, "point_tag": 20, "continuation_edit": 20}
    for ability, n in by_ability.items():
        buckets = Counter(i["length_bucket"] for i in p.items if i["ability"] == ability)
        assert buckets == {"le20": round(n * 0.4), "21-60": round(n * 0.4), "gt60": n - 2 * round(n * 0.4)}
        sources = Counter(i["ref_source"] for i in p.items if i["ability"] == ability)
        assert sources["genshin"] + sources["zh"] + sources["none"] == n
    vc = Counter(i["ref_source"] for i in p.items if i["ability"] == "voice_cloning")
    assert vc == {"genshin": 20, "zh": 12, "none": 8}


def test_ids_are_stable_readable_and_unique(pool, refs):
    first = make(pool, refs)
    second = make(pool, refs)
    assert [i["id"] for i in first.items] == [i["id"] for i in second.items]
    assert len({i["id"] for i in first.items}) == len(first.items)
    for item in first.items:
        assert re.fullmatch(r"stats-(vc|ms|pt|ce)-\d{4}", item["id"]), item["id"]


def test_plan_is_identical_across_calls(pool, refs):
    assert make(pool, refs).items == make(pool, refs).items


def test_each_source_unit_is_used_at_most_once(pool, refs):
    p = make(pool, refs, total=200)
    units = [i["source"]["unit"] for i in p.items]
    assert len(units) == len(set(units))


def test_source_texts_come_from_the_config_split(pool, refs):
    p = make(pool, refs)
    by_key = {r["key"]: r for r in pool}
    for item in p.items:
        record = by_key[item["source"]["key"]]
        assert record["split"] == "stats"
        assert record["bucket"] == item["length_bucket"]


def test_source_texts_never_include_excluded_text(pool, refs):
    banned = {corpus.normalize_key(r["text"]) for r in pool if r["split"] == "stats"}
    chosen = {i["source"]["key"] for i in make(pool, refs).items}
    some = sorted(chosen)[:5]
    p = make(pool, refs, exclusions=set(some))
    assert not ({i["source"]["key"] for i in p.items} & set(some))
    assert banned  # the fixture really had stats texts


def test_zh_references_are_distinct_within_a_multi_speaker_item(pool, refs):
    p = make(pool, refs, total=200)
    for item in p.items:
        if item["ability"] == "multi_speaker" and item["refs"]:
            ids = [r["ref_id"] for r in item["refs"]]
            assert len(ids) == item["speakers"] == len(set(ids))


def test_multi_speaker_items_have_two_or_three_speakers(pool, refs):
    p = make(pool, refs, total=200)
    counts = {i["speakers"] for i in p.items if i["ability"] == "multi_speaker"}
    assert counts <= {2, 3} and counts


def test_train_plan_refuses_zh_references(pool, refs):
    bad = Config("train", "train", CONFIGS["stats"].ability_share, {"zh": 1.0}, CONFIGS["stats"].bucket_share)
    with pytest.raises(PlanError, match="zh"):
        make(pool, refs, config=bad)


def test_train_plan_refuses_evaluation_audio(pool, tmp_path):
    seed_root = tmp_path / "seed-tts-eval"
    prompts = seed_root / "zh" / "prompt-wavs"
    tainted_refs = [
        Ref(ref_id=f"genshin-x{i}", source="genshin", speaker=f"s{i}",
            audio_path=(prompts / f"p{i}.wav").as_posix(), text="t", duration_s=3.0)
        for i in range(3)
    ]
    tainted = {"genshin": tainted_refs, "zh": [], "none": []}
    cfg = Config("train", "train", CONFIGS["train"].ability_share, {"genshin": 1.0},
                 CONFIGS["train"].bucket_share)
    train_pool = [dict(r, split="train") for r in pool]
    with pytest.raises(PlanError, match="evaluation-set audio"):
        make(train_pool, tainted, config=cfg, total=40, seed_root=seed_root)


def _stats_with_pairs():
    base = CONFIGS["stats"]
    return Config("stats", "stats", base.ability_share, base.ref_share, base.bucket_share,
                  paired_long_share=0.06, paired_speaker_share=0.04)


def test_stats_config_asks_for_about_100_paired_items_out_of_1000():
    assert CONFIGS["stats"].paired_long_share == 0.06 and CONFIGS["stats"].paired_speaker_share == 0.04
    assert round(1000 * CONFIGS["stats"].paired_long_share) == 60
    assert round(1000 * CONFIGS["stats"].paired_speaker_share) == 40
    assert CONFIGS["eval"].paired_long_share == 0 and CONFIGS["train"].paired_speaker_share == 0


def test_paired_subset_is_six_long_multi_sentence_texts_and_four_speaker_items(pool, refs):
    p = make(pool, refs, config=_stats_with_pairs(), total=100)
    long_pairs = [i for i in p.items if i.get("paired") == "long-multi-sentence"]
    speaker_pairs = [i for i in p.items if i.get("paired") == "multi-speaker"]
    assert len(long_pairs) == 6 and len(speaker_pairs) == 4
    for item in long_pairs:
        assert item["ability"] == "voice_cloning" and item["length_bucket"] == "gt60"
        assert len(corpus.split_sentences(item["source"]["text"])) >= 3
        assert corpus.count_chars(item["source"]["text"]) > 60
    for item in speaker_pairs:
        assert item["ability"] == "multi_speaker" and item["ref_source"] != "none"
        assert item["length_bucket"] != "le20"  # more than 20 characters: the speaker-bleed check needs it
    assert plan.paired_ids(p) == sorted(i["id"] for i in long_pairs + speaker_pairs)


def test_pairing_changes_no_marginal_count(pool, refs):
    def marginals(p):
        return Counter((i["ability"], i["length_bucket"], i["ref_source"]) for i in p.items)

    unpaired = make(pool, refs, config=CONFIGS["stats"], total=100)
    paired = make(pool, refs, config=_stats_with_pairs(), total=100)
    assert marginals(paired) == marginals(unpaired)
    assert len(paired.items) == len(unpaired.items) == 100


def test_pairing_refuses_when_there_are_not_enough_slots(pool, refs):
    base = CONFIGS["stats"]
    too_many = Config("stats", "stats", base.ability_share, base.ref_share, base.bucket_share,
                      paired_long_share=0.9, paired_speaker_share=0.0)
    with pytest.raises(PlanError):
        make(pool, refs, config=too_many, total=100)


def test_excluded_text_is_never_handed_out(pool):
    import random

    records = [r for r in pool if r["split"] == "stats"]
    banned = {corpus.normalize_key(records[0]["text"]), corpus.normalize_key(records[-1]["text"])}
    texts = plan._Texts(records, random.Random(1), banned)
    handed = []
    for bucket in plan.BUCKETS:
        while texts.available(bucket) > 0:
            handed.append(texts.take(bucket)["text"])
    assert handed
    assert not any(corpus.normalize_key(t) in banned for t in handed)


def test_running_out_of_texts_is_an_error_not_a_reuse(refs):
    tiny = synthetic_pool(n_short=10, n_mid=5, n_paragraphs=3, n_long_short=10)
    with pytest.raises(PlanError, match="not enough"):
        make(tiny, refs, total=200)


def test_voice_cloning_rows_have_the_run_dir_shape(pool, refs):
    p = make(pool, refs)
    rows = plan_request_rows(p)
    vc = [r for r in rows if r["meta"]["ability"] == "voice_cloning"]
    assert vc
    row = vc[0]
    assert set(row) == {"id", "text", "references", "previous_takes", "sampling", "meta"}
    assert row["previous_takes"] == []
    assert set(row["sampling"]) == {"temperature", "top_p", "top_k", "max_new_tokens", "epsilon_cutoff"}
    assert row["meta"]["dataset"] == "datagen-stats"
    assert row["meta"]["cer_text"] == row["text"]
    assert all("\\" not in r["audio_path"] for r in row["references"])


def test_continuation_edit_stage_one_is_a_plain_request_with_stage_marked(pool, refs):
    rows = plan_request_rows(make(pool, refs))
    stage1 = [r for r in rows if r["meta"]["ability"] == "continuation_edit"]
    assert stage1 and all(r["id"].endswith("-s1") and r["meta"]["stage"] == 1 for r in stage1)


def test_paired_rows_are_marked_in_their_meta_and_nothing_else_is(pool, refs):
    p = make(pool, refs, config=_stats_with_pairs(), total=100)
    rows = {r["id"]: r for r in plan_request_rows(p)}
    long_ids = {i["id"] for i in p.items if i.get("paired") == plan.PAIR_LONG}
    assert len(long_ids) == 6 and long_ids <= set(rows)
    for rid, row in rows.items():
        if rid in long_ids:
            assert row["meta"]["paired"] == plan.PAIR_LONG
        else:
            assert "paired" not in row["meta"]


def test_rewrite_tasks_cover_point_tag_multi_speaker_and_edits(pool, refs):
    p = make(pool, refs)
    tasks = rewrite_tasks(p)
    kinds = Counter(t["type"] for t in tasks)
    assert kinds == {"point_tag": 20, "multi_speaker": 20, "continuation_edit": 20}
    for t in tasks:
        assert set(t) >= {"task_id", "type", "source_text", "length_bucket", "constraints", "instructions"}
    ms = [t for t in tasks if t["type"] == "multi_speaker"][0]
    assert ms["constraints"]["speaker_ids"] == list(range(ms["constraints"]["speakers"]))


def test_rewrite_tasks_can_be_limited_to_some_ids(pool, refs):
    p = make(pool, refs)
    wanted = {t["task_id"] for t in rewrite_tasks(p)[:3]}
    assert {t["task_id"] for t in rewrite_tasks(p, wanted)} == wanted


# ---- source length floors for the rewrite abilities -----------------------------------------

def test_short_multi_speaker_sources_are_long_enough_for_their_speakers(pool, refs):
    # two speakers need 12 characters, three need 18, so each speaker can have a whole sentence
    p = make(pool, refs)
    short = [i for i in p.items if i["ability"] == "multi_speaker" and i["length_bucket"] == "le20"]
    assert short, "the plan should have short multi-speaker items to check"
    for item in short:
        need = 12 if item["speakers"] == 2 else 18
        assert corpus.count_chars(item["source"]["text"]) >= need, item["id"]


def test_continuation_edit_sources_are_at_least_twelve_characters(pool, refs):
    p = make(pool, refs)
    edits = [i for i in p.items if i["ability"] == "continuation_edit"]
    assert edits
    assert all(corpus.count_chars(i["source"]["text"]) >= 12 for i in edits)


# ---- reference picks from the Genshin pool: characters uniformly, each character's clips in turn ----

def _clip(speaker: str, k: int) -> Ref:
    return Ref(ref_id=f"genshin-{speaker}_{k}", source="genshin", audio_path=f"/fake/{speaker}_{k}.wav",
               text=f"{speaker}的台词{k}。", duration_s=5.0, speaker=speaker)


def test_plan_refs_carry_the_character_name_and_zh_refs_carry_none(pool, refs):
    p = make(pool, refs, total=100)
    sources = set()
    for item in p.items:
        for r in item["refs"]:
            sources.add(r["source"])
            if r["source"] == "genshin":
                assert isinstance(r["speaker"], str) and r["speaker"]
            else:
                assert r["speaker"] is None
    assert sources == {"genshin", "zh"}


def test_genshin_multi_speaker_items_have_distinct_characters(pool, refs):
    p = make(pool, refs, total=200)
    items = [i for i in p.items if i["ability"] == "multi_speaker" and i["ref_source"] == "genshin"]
    assert items
    for item in items:
        names = [r["speaker"] for r in item["refs"]]
        assert len(names) == item["speakers"] == len(set(names)), item["id"]


def test_each_character_clips_are_used_in_their_own_order():
    by_source = {"genshin": [_clip("A", 0), _clip("A", 1), _clip("A", 2)], "zh": [], "none": []}
    rng = random.Random(1)
    turns = Counter()
    got = [plan._pick_refs(rng, "genshin", 1, by_source, turns, None, None)[0].ref_id for _ in range(7)]
    assert got == ["genshin-A_0", "genshin-A_1", "genshin-A_2"] * 2 + ["genshin-A_0"]


def test_characters_are_drawn_uniformly_not_by_clip_count():
    by_source = {"genshin": [_clip("Many", k) for k in range(8)] + [_clip("Few", k) for k in range(2)]}
    rng = random.Random(7)
    turns = Counter()
    names = [plan._pick_refs(rng, "genshin", 1, by_source, turns, None, None)[0].speaker for _ in range(2000)]
    assert 0.45 < names.count("Few") / len(names) < 0.55


def test_turns_counter_is_a_required_argument_of_pick_refs():
    assert inspect.signature(plan._pick_refs).parameters["turns"].default is inspect.Parameter.empty


def test_request_rows_carry_ref_speakers_aligned_with_ref_ids(pool, refs):
    rows = plan_request_rows(make(pool, refs, total=100))
    assert rows
    named = 0
    for row in rows:
        meta = row["meta"]
        assert len(meta["ref_speakers"]) == len(meta["ref_ids"]), row["id"]
        for rid, speaker in zip(meta["ref_ids"], meta["ref_speakers"]):
            if rid.startswith("genshin-"):
                assert isinstance(speaker, str) and speaker, row["id"]
                named += 1
            else:
                assert rid.startswith("zh-") and speaker is None, row["id"]
    assert named

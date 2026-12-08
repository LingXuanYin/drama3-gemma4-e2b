"""datagen/scene3_synth.py: scene3 teacher-synthesis requests, built from tiny fixtures (a dialogue file, a director bank and a
real-speech run of random codes). No model, no GPU.

The phoneme tests need pypinyin (the eval env has it, the student env does not) and are skipped without it. The request-shape
check is teacher.batch_generate._check_request_shape where that imports (the student env) and a copy of its rules otherwise.
"""

import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest

from d3eval import scene3_requests as s3
from d3eval.ming_window import FPS
from d3eval.runfiles import RunDir, append_jsonl_many
from datagen import scene3_synth as syn

def replicated_shape_check(item: dict) -> None:
    """The rules of teacher.batch_generate._check_request_shape for a row without system, infill and separators (used where
    that module does not import: the eval env has no fish_speech)."""
    real = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    assert isinstance(item.get("text"), str)
    sampling = item.get("sampling") or {}
    assert isinstance(sampling, dict)
    for name in ("temperature", "top_p", "epsilon_cutoff"):
        assert sampling.get(name) is None or real(sampling[name])
    for name in ("top_k", "max_new_tokens"):
        assert sampling.get(name) is None or (isinstance(sampling[name], int) and not isinstance(sampling[name], bool))
    for take in item.get("references") or []:
        assert isinstance(take.get("text"), str) and isinstance(take.get("audio_path"), str)
    assert isinstance(item.get("previous_takes") or [], list)


try:
    from teacher.batch_generate import _check_request_shape as real_shape_check  # the student env
except Exception:  # the eval env has no fish_speech
    real_shape_check = None
shape_check = real_shape_check or replicated_shape_check

try:
    import pypinyin
except ImportError:
    pypinyin = None

needs_pypinyin = pytest.mark.skipif(pypinyin is None, reason="pypinyin is in the eval env")

POOL = "今天天气很好我们去公园散步吧听说明日有雨记得带伞路上小心别忘了喝水早点回家休息工作学习电影音乐旅行朋友"
COUNTS = {"clause_cues": 40, "point_events": 100, "named": 24, "multi_speaker": 40, "english": 24, "phoneme": 40, "long": 90}


def sentence(rng, lo=8, hi=24, question=False) -> str:
    chars = [POOL[i] for i in rng.integers(0, len(POOL), size=int(rng.integers(lo, hi)))]
    for at in sorted(rng.choice(range(2, len(chars) - 2), size=int(rng.integers(1, 3)), replace=False), reverse=True):
        chars.insert(int(at), "，")
    return "".join(chars) + ("？" if question else "。")


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    rng = np.random.default_rng(5)
    lines = []
    for k in range(180):
        source = "kdconv" if k < 30 else "lccc"
        turns = [None if rng.random() < 0.08 else sentence(rng, 10, 28, question=rng.random() < 0.2) for _ in range(int(rng.integers(8, 20)))]
        lines.append(json.dumps({"source": source, "turns": turns}, ensure_ascii=False))
    dialogues = root / "dialogues.jsonl"
    dialogues.write_text("\n".join(lines) + "\n", encoding="utf-8")
    categories = ["happy", "angry", "sad", "fear", "whisper", "child"]
    bank = {
        "multi_turn_directing": [{"id": f"d{c}{j}", "category": c, "line": sentence(rng, 8, 16), "turn1_direction": "[略感意外]"}
                                 for c in categories for j in range(6)],
        "paralinguistic_and_scoped": [{"id": "p1", "tag": "[hesitant uhm]", "kind": "point", "clean_text": "x", "tagged_text": "[hesitant uhm] x"}],
        "scenes_fig13": [{"id": f"s{k}", "scene": "雨夜", "characters": [{"name": "王阿姨", "description": "x"}, {"name": "林姐", "description": "y"}],
                          "lines": [{"speaker": ["王阿姨", "林姐"][i % 2], "direction": "[叹气]", "text": sentence(rng, 8, 14)} for i in range(6)]}
                         for k in range(6)],
    }
    bank_path = root / "bank.json"
    bank_path.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    run = RunDir(root / "real")
    (run.path / "codes").mkdir(parents=True)
    (run.path / "wavs").mkdir()
    run.write_run({"backend": "teacher-batch", "model_tag": "unit", "checkpoint": "T", "dataset": "aishell3"})
    requests, results = [], []
    for s in range(10):
        for j in range(4):
            uid = f"a3-SSB{s:04d}{j:02d}"
            text = "参考" + sentence(rng, 6, 12)
            frames = int(rng.integers(90, 200))
            requests.append({"id": uid, "text": text, "references": [], "previous_takes": [], "sampling": {},
                             "meta": {"speaker": f"a3-SSB{s:04d}", "dataset": "aishell3", "cer_text": text}})
            np.save(run.path / "codes" / f"{uid}.npy", np.zeros((10, frames), dtype=np.int16))
            results.append({"id": uid, "status": "ok", "wav": f"wavs/{uid}.wav", "completion_tokens": frames})
    run.append_requests(requests)
    append_jsonl_many(run.results_path, results)
    return {"dialogues": dialogues, "bank": bank_path, "run": run.path}


def make_set(sources, counts=None, seed=0):
    counts = dict(syn.DEFAULT_COUNTS if counts is None else counts)
    if pypinyin is None:
        counts["phoneme"] = 0
    return syn.build([sources["run"]], sources["dialogues"], sources["bank"], counts, seed=seed, dialogue_sample=150)


@pytest.fixture(scope="module")
def built(sources):
    rows, manifest = make_set(sources, COUNTS)
    return rows, manifest


def of_kind(rows, kind):
    return [r for r in rows if r["meta"]["kind"] == kind]


def lines_of(row):
    return row["text"].split("\n")


def brackets(text):
    return re.findall(r"\[([^\[\]]*)\]", text)


def test_defaults_are_about_22k_rows_with_a_fifth_long():
    total = sum(syn.DEFAULT_COUNTS.values())
    assert 20000 <= total <= 25000
    assert syn.DEFAULT_COUNTS["long"] / total >= 0.2
    from datagen import multitask

    assert syn.CAPACITY == multitask.CAPACITY
    assert 512 / FPS == pytest.approx(syn.LONG_SECONDS) and syn.LONG_TARGET_SECONDS[0] > syn.LONG_SECONDS


def test_counts_ids_dataset_and_determinism(sources, built):
    rows, manifest = built
    expected = {k: n for k, n in COUNTS.items() if n and (k != "phoneme" or pypinyin)}
    assert {k: len(of_kind(rows, k)) for k in expected} == expected
    assert manifest["by_kind"] == expected and manifest["total"] == len(rows)
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"s3syn-[a-z\-]+-\d{5}", i) for i in ids)
    assert {r["meta"]["dataset"] for r in rows} == {syn.DATASET}  # a run takes one dataset
    again, _ = make_set(sources, COUNTS, seed=0)
    assert again == rows
    other, _ = make_set(sources, COUNTS, seed=1)
    assert [r["text"] for r in other] != [r["text"] for r in rows]


def test_rows_pass_request_shape_and_sampling(built):
    rows, _ = built
    for row in rows:
        shape_check(row)
        assert isinstance(row["text"], str) and row["previous_takes"] == [] and "infill" not in row and "separators" not in row
        assert all(isinstance(r["audio_path"], str) and isinstance(r["text"], str) for r in row["references"])
        v = row["meta"]["expressiveness"]
        assert 30 <= v <= 90 and row["sampling"] == s3.sampling_for(v)
        register = row["meta"]["register"]
        assert (30 <= v <= 50) if register == "narration" else (60 <= v <= 90 if register == "dialogue" else 50 <= v <= 70)
    registers = {r["meta"]["register"] for r in rows}
    assert {"narration", "dialogue", "drill"} <= registers


def test_cer_text_is_clean_and_the_words_are_there(built):
    rows, _ = built
    for row in rows:
        cer = row["meta"]["cer_text"]
        assert cer.strip() and not any(ch in cer for ch in "[]<>|\n"), row["id"]
        if row["meta"]["kind"] != "phoneme":
            assert cer == s3.spoken_text(row["text"])
        assert "phoneme" not in cer and "speaker" not in cer
        assert not re.search(r"[a-z]\d", cer)  # no pinyin left behind


def test_name_first_and_mirrored_on_the_reference(built):
    rows, _ = built
    for row in rows:
        names = row["meta"]["names"]
        lines = lines_of(row)
        multi = row["meta"]["kind"] == "multi_speaker" or row["meta"].get("long_style") == "scene"
        if not multi:
            assert len(lines) == 1 and lines[0].startswith(f"[{names[0]}]") and len(names) == 1
            assert row["references"][0]["text"].startswith(f"[{names[0]}][calm]") and len(row["references"]) == 1
            continue
        # one turn per line, one speaker marker per line, numbered from 0 up with nobody left out
        used = []
        for line in lines:
            m = re.match(r"<\|speaker:(\d+)\|>\[([^\[\]]+)\]", line)
            assert m and line.count("<|speaker:") == 1, line
            used.append(int(m.group(1)))
            assert names[int(m.group(1))] == m.group(2)
        assert sorted(set(used)) == list(range(len(names))) and len(row["references"]) == len(names) >= 2
        for i, (ref, name) in enumerate(zip(row["references"], names)):
            assert ref["text"].startswith(f"<|speaker:{i}|>[{name}][calm]")
        assert len(set(row["meta"]["reference_ids"])) == len(names)
        assert len({s for s in re.findall(r"a3-SSB\d{4}", " ".join(r["audio_path"] for r in row["references"]))}) == len(names)  # different people


EVENT_WORDS = {e.strip("[]") for e in syn.EVENTS} | {"pause"}


def state_brackets(text):
    """The brackets of a text that are neither a name (non-ASCII) nor an event."""
    return [b for b in brackets(text) if b.isascii() and b.strip().lower() not in EVENT_WORDS]


def test_cues_are_english_plain_and_short(built):
    rows, _ = built
    for family, options in syn.CUES.items():
        assert all(syn.cue_words(c) <= 4 for c in options), family
    assert all(syn.cue_words(c) <= 4 for c in syn.EXTRA_CUES + syn.BREATHY_CUES)
    for row in rows:
        for cue in state_brackets(row["text"]):
            assert re.fullmatch(r"[a-z ,\-]+", cue), (row["id"], cue)
            assert syn.cue_words(cue) <= 4, (row["id"], cue)
            assert not re.search(r"\b(no|not|without)\b", cue)
        for name in (b for b in brackets(row["text"]) if not b.isascii()):
            assert name in row["meta"]["names"]


def test_paired_and_language_tags_are_balanced_and_from_the_list(built):
    rows, _ = built
    for row in rows:
        text = row["text"]
        for tag in re.findall(r"</?([a-z]+)>", text):
            assert tag in s3.PAIRED_TAGS or tag == "english", tag
        for tag in set(re.findall(r"<([a-z]+)>", text)):
            assert text.count(f"<{tag}>") == text.count(f"</{tag}>")
        for _, body in re.findall(r"<(%s)>(.*?)</\1>" % "|".join(s3.PAIRED_TAGS), text):
            assert 2 <= len(body) <= 4 and "[" not in body and "，" not in body  # a few words, no pause or cue inside
    assert any(r["meta"]["paired_tags"] for r in of_kind(rows, "clause_cues"))


def test_clause_cues_switch_where_the_state_changes(built):
    rows, _ = built
    for row in of_kind(rows, "clause_cues"):
        meta = row["meta"]
        assert 2 <= meta["n_switches"] <= 9 and meta["n_cues"] == meta["n_switches"] + 1
        # a cue is one bracket or two side by side; events are not state cues
        no_events = re.sub(r"\[(?:%s)\]" % "|".join(EVENT_WORDS), "", row["text"])
        groups = re.findall(r"(?:\[[a-z ,\-]+\])+", no_events)
        assert len(groups) == meta["n_cues"]
        firsts = [re.match(r"\[([^\]]*)\]", g).group(1) for g in groups]
        assert all(a != b for a, b in zip(firsts, firsts[1:]))  # a cue is written where the state changes: never the same words twice in a row
        assert row["text"].startswith(f"[{meta['names'][0]}][")  # the first clause has one
    switches = {r["meta"]["n_switches"] for r in of_kind(rows, "clause_cues")}
    assert min(switches) == 2 and max(switches) >= 6


def test_point_events_and_breathy_lines(built):
    rows, _ = built
    events = of_kind(rows, "point_events")
    breathy = [r for r in events if r["meta"]["breathy"]]
    assert 0.03 <= len(breathy) / len(events) <= 0.2  # about 10%
    seen = set()
    for row in events:
        found = [b.strip().lower() for b in brackets(row["text"]) if b.strip().lower() in EVENT_WORDS]
        assert found, row["id"]
        seen |= set(found)
        assert set(found) <= EVENT_WORDS
        for m in re.finditer(r"\[pause\]", row["text"]):
            assert row["text"][m.start() - 1] == "，", row["id"]  # `，[pause]`, never after a full stop
        assert "[kisses]" not in row["text"] and "。[pause]" not in row["text"]
    assert {"sighs", "pause"} <= seen
    for row in breathy:  # the hand-written non-explicit bank
        body = re.sub(r"<[a-z]+>|</[a-z]+>", "", re.sub(r"\[[^\[\]]*\]", "", row["text"]))
        assert all(piece in "".join(syn.BREATHY_LINES) for piece in re.split(r"(?<=[。，])", body) if piece)
        assert row["meta"]["expressiveness"] >= 70


def test_english_words_are_wrapped(built):
    rows, _ = built
    for row in of_kind(rows, "english"):
        words = re.findall(r"<english>(.*?)</english>", row["text"])
        assert words and words == row["meta"]["english"] and all(w in syn.ENGLISH_PHRASES for w in words)
        cer = row["meta"]["cer_text"]
        assert all(w.lower() in cer for w in words) and "<" not in cer  # the words are spoken: lowercased, spaces next to Chinese gone


def test_english_rows_keep_whole_sentences_in_order(built):
    rows, _ = built
    for row in of_kind(rows, "english"):
        assert not row["meta"]["cer_text"].endswith("，"), row["id"]  # never a half sentence at the end
        flat = s3.spoken_text(row["text"])
        for template in syn.ENGLISH_TEMPLATES:
            head, tail = template.split("<english>{E}</english>")
            pieces = [s3.spoken_text(p) for p in (head, tail) if len(s3.spoken_text(p)) >= 4]  # a bare "。" proves nothing
            if pieces and all(p in flat for p in pieces):  # a template used in this row: its halves are in order
                assert flat.index(pieces[0]) <= flat.index(pieces[-1]), (row["id"], template)


def test_no_sentence_is_said_twice_in_one_row(built):
    rows, _ = built
    for row in rows:
        if row["meta"].get("long_style") == "twister":
            continue
        sentences = [s for s in re.split(r"(?<=[。！？…])", row["meta"]["cer_text"]) if len(s) >= 6]
        assert len(sentences) == len(set(sentences)), row["id"]


def test_one_cue_per_clause_by_default(built):
    rows, _ = built
    for row in of_kind(rows, "clause_cues"):
        no_events = re.sub(r"\[(?:%s)\]" % "|".join(EVENT_WORDS), "", row["text"])
        body = re.sub(r"^\[[^\[\]]+\]", "", no_events)  # the name opens the line, right before the first cue
        assert "][" not in body, row["id"]  # no second bracket stacked on a cue


def test_a_fifth_of_the_rows_are_over_512_frames(built):
    rows, manifest = built
    over = [r for r in rows if s3.estimate_for_row(r) * FPS > 512]  # the checker's estimate (cleaned characters / 4.5 s + events)
    assert len(over) / len(rows) >= 0.2
    assert manifest["long_share"] >= 0.2 and manifest["long_rows"] == sum(r["meta"]["long"] for r in rows)
    longs = of_kind(rows, "long")
    assert all(s3.estimate_for_row(r) * FPS > 512 for r in longs)  # the kind always clears the line, with margin
    assert all(syn.LONG_TARGET_SECONDS[0] <= r["meta"]["est_seconds"] <= syn.LONG_TARGET_SECONDS[1] for r in longs)
    styles = {r["meta"]["long_style"] for r in longs}
    assert styles == {"monologue", "scene", "twister"}
    for row in longs:
        if row["meta"]["long_style"] == "twister":
            assert row["meta"]["cer_text"].count(s3.spoken_text(row["meta"]["phrase"]).rstrip("。")) >= 3
        if row["meta"]["long_style"] == "scene":
            assert len(lines_of(row)) >= 4


def _squeeze(text: str) -> str:
    return re.sub(r"\[[^\[\]]*\]|<\|[^|>]*\|>|</?[a-z]+>", "###", text)


def test_every_row_fits_the_capacity(built):
    from types import SimpleNamespace

    from datagen.multitask import prompt_rows_estimate

    rows, _ = built
    for row in rows:
        refs = [SimpleNamespace(text=_squeeze(r["text"]), frames=f) for r, f in zip(row["references"], row["meta"]["reference_frames"])]
        squeezed = re.sub(r"\[[^\[\]]*\]|<\|[^|>]*\|>|</?[a-z]+>", "###", row["text"])  # a bracket or tag is a few tokens
        assert prompt_rows_estimate(squeezed, refs) + int(row["meta"]["est_seconds"] * FPS) <= syn.CAPACITY, row["id"]
        if row["meta"]["kind"] == "long":
            assert all(f <= syn.LONG_REF_FRAMES_MAX for f in row["meta"]["reference_frames"])


# ---- phoneme tags ----

TAG = re.compile(r"<\|phoneme_start\|>(.*?)<\|phoneme_end\|>")


@needs_pypinyin
def test_phoneme_rows_are_well_formed_and_keep_the_original_characters(built):
    rows, manifest = built
    by_id = {r["id"]: r for r in rows}
    phon = of_kind(rows, "phoneme")
    assert len(phon) == COUNTS["phoneme"]
    tags_total = chars_total = 0
    for row in phon:
        base = by_id[row["meta"]["base_id"]]
        tags = TAG.findall(row["text"])
        assert tags and len(tags) == row["meta"]["n_phoneme_tags"] == len(row["meta"]["phoneme_tags"])
        for syllable, info in zip(tags, row["meta"]["phoneme_tags"]):
            assert re.fullmatch(r"[a-z]+[1-5]", syllable) and "ü" not in syllable and syllable == info["pinyin"]  # one syllable, tone 1-5, ü as v
        # putting the original characters back, in order, gives the base line: nothing but characters was replaced
        chars = iter(i["char"] for i in row["meta"]["phoneme_tags"])
        assert TAG.sub(lambda m: next(chars), row["text"]) == base["text"]
        assert row["meta"]["cer_text"] == base["meta"]["cer_text"] and "phoneme" not in row["meta"]["cer_text"]
        assert row["references"] == base["references"] and row["sampling"] == base["sampling"]
        for bracket in brackets(row["text"]):  # a tag is never inside a cue or a name
            assert "phoneme" not in bracket
        for _, body in re.findall(r"<(%s|english)>(.*?)</\1>" % "|".join(s3.PAIRED_TAGS), row["text"]):
            assert "phoneme" not in body  # nor inside a paired or language tag
        tags_total += len(tags)
        chars_total += row["meta"]["cjk_chars"]
    assert 0.025 <= tags_total / chars_total <= 0.10  # about 4% of the CJK characters (one tag at least per row)
    assert manifest["phoneme"]["tags"] == tags_total


@needs_pypinyin
def test_phoneme_variant_uses_the_phrase_reading_and_can_skip_polyphones():
    text = "[林晚][calm]我去银行办事，重庆很大。"
    tagged, tags = syn.phoneme_variant(random.Random(0), text, share=1.0, polyphone="phrase")
    by_char = {t["char"]: t for t in tags}
    assert by_char["行"] == {"char": "行", "pinyin": "hang2", "context_reading": True}  # 银行, not the single-character xing2
    assert by_char["重"]["pinyin"] == "chong2" and by_char["重"]["context_reading"] is True
    assert by_char["我"]["context_reading"] is False and len(tags) == 10  # every CJK character, one tag each
    assert tagged.startswith("[林晚][calm]") and tagged.count("<|phoneme_start|>") == 10  # nothing inside the name or the cue
    skipped, skipped_tags = syn.phoneme_variant(random.Random(0), text, share=1.0, polyphone="skip")
    assert "行" not in {t["char"] for t in skipped_tags} and "重" not in {t["char"] for t in skipped_tags}
    assert not any(t["context_reading"] for t in skipped_tags)
    # a v for ü, tone 5 for the neutral tone; protected spans stay as they are
    text2 = "[林晚][calm]<english>OK</english>女孩子，<whisper>绿色</whisper>的衣服。"
    out, tags2 = syn.phoneme_variant(random.Random(1), text2, share=1.0)
    assert "<english>OK</english>" in out and "<whisper>绿色</whisper>" in out
    assert all(re.fullmatch(r"[a-z]+[1-5]", t["pinyin"]) for t in tags2) and any(t["pinyin"].endswith("5") for t in tags2)
    assert syn.phoneme_variant(random.Random(0), "[林晚][calm]ok", share=1.0) is None  # no CJK character at all


# ---- command line ----


def test_command_line_writes_requests_and_manifest(tmp_path, sources, capsys):
    out = tmp_path / "out"
    counts = "clause_cues=6,point_events=6,named=4,multi_speaker=4,english=4,phoneme=0,long=8"
    argv = ["--from", str(sources["run"]), "--out", str(out), "--counts", counts, "--dialogues", str(sources["dialogues"]),
            "--director-bank", str(sources["bank"]), "--dialogue-sample", "150", "--seed", "3"]
    assert syn.main(argv) == 0
    rows = [json.loads(line) for line in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == 32 == manifest["total"] and manifest["by_kind"]["long"] == 8
    assert syn.main(argv) == 2  # not overwritten
    assert syn.main([*argv[:-4], "--out", str(tmp_path / "out2"), "--min-long-share", "0.9", "--seed", "3"]) == 2
    assert "long rows" in capsys.readouterr().err
    assert syn.main(["--from", str(sources["run"]), "--out", str(tmp_path / "out3"), "--counts", "bogus=1",
                     "--dialogues", str(sources["dialogues"])]) == 2

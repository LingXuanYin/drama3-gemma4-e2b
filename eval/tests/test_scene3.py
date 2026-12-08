"""scene3 eval set (d3eval.scene3_requests, scene3_bank.json) and its checker (d3eval.scene3_check). No models, no GPU.

teacher.batch_generate imports fish_speech (not in the eval env), so its _check_request_shape is replicated below
(text is a string, sampling fields are numbers or null, references need an audio_path and a text, previous_takes a list).
"""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path

import pytest
from pypinyin import Style, pinyin

from d3eval import scene3_check, scene3_requests as s3
from d3eval.runfiles import RunDir

BANK = json.loads(s3.BANK_PATH.read_text(encoding="utf-8"))
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")  # d3eval.datasets: the id becomes wavs/<id>.wav
NAMED_FIVE = {
    "年长": "nian2 zhang3",
    "还价": "huan2 jia4",
    "调经": "tiao2 jing1",
    "岌岌可危": "ji2 ji2 ke3 wei1",
    "烹饪": "peng1 ren4",
    "禽肉": "qin2 rou4",
}


def fake_prompts(n_speakers: int = 40) -> list[s3.Prompt]:
    return [
        s3.Prompt(f"{1000 + k}-{j:08d}", str(1000 + k), f"/fake/prompt-wavs/{1000 + k}-{j:08d}.wav", f"这是第{k}位说话人的第{j}条参考录音文本")
        for k in range(n_speakers)
        for j in range(2)
    ]


@pytest.fixture(scope="module")
def built() -> dict[str, list[dict]]:
    return s3.build_all(BANK, fake_prompts(), seed=0)


def all_rows(built) -> list[dict]:
    return [row for rows in built.values() for row in rows]


def is_real(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_request_shape(item: dict) -> None:
    """The checks of teacher.batch_generate._check_request_shape that apply to rows without system/infill/separators."""
    assert isinstance(item.get("text"), str)
    sampling = item.get("sampling") or {}
    for name in ("temperature", "top_p", "epsilon_cutoff"):
        assert sampling.get(name) is None or is_real(sampling[name]), name
    for name in ("top_k", "max_new_tokens"):
        assert sampling.get(name) is None or (isinstance(sampling[name], int) and not isinstance(sampling[name], bool)), name
    assert item.get("system") is None and item.get("infill") is None and item.get("separators") is None
    assert isinstance(item["references"], list) and isinstance(item["previous_takes"], list)
    for take in item["references"]:
        assert isinstance(take, dict) and isinstance(take.get("text"), str) and isinstance(take.get("audio_path"), str)


# ---- sampling ----


@pytest.mark.parametrize("v,temperature,top_p", [(30, 0.92, 0.94), (50, 1.0, 0.9), (90, 1.16, 0.82), (0, 0.8, 1.0), (100, 1.2, 0.8)])
def test_sampling_for(v, temperature, top_p):
    assert s3.sampling_for(v) == {"temperature": temperature, "top_p": top_p, "top_k": None, "max_new_tokens": None, "epsilon_cutoff": None}


def test_sampling_for_rejects_out_of_range():
    for bad in (-1, 101, True, None):
        with pytest.raises(ValueError):
            s3.sampling_for(bad)


# ---- shape of the whole set ----


def test_counts_and_ids(built):
    assert set(built) == set(s3.CATEGORIES)
    total = sum(len(rows) for rows in built.values())
    assert 230 <= total <= 280
    for category, rows in built.items():
        assert 20 <= len(rows) <= 45, category
    ids = [row["id"] for row in all_rows(built)]
    assert len(ids) == len(set(ids))
    assert all(ID_RE.match(i) for i in ids)


def test_rows_pass_request_shape(built):
    for row in all_rows(built):
        check_request_shape(row)
        assert set(row) == {"id", "text", "references", "previous_takes", "sampling", "meta"}
        assert row["previous_takes"] == []
        assert row["sampling"] == s3.sampling_for(row["meta"]["expressiveness"])
        meta = row["meta"]
        assert meta["dataset"] == "scene3-eval" and meta["category"] in s3.CATEGORIES
        assert meta["ability"] == f"scene3_{meta['category']}"


def test_cer_text_is_clean(built):
    for row in all_rows(built):
        cer = row["meta"]["cer_text"]
        assert cer.strip() and "\n" not in cer, row["id"]
        assert not any(ch in cer for ch in "[<|"), row["id"]
        assert not any(ch in cer for ch in "]>"), row["id"]
        assert not re.search(r"\d[a-z]|[a-z]\d", cer), row["id"]  # no pinyin from a phoneme tag
    # English words stay (lowercased), tags and their names do not
    english = [r for r in built["lang_dialect"] if r["meta"]["lang"] == "en"]
    assert english and all(re.search(r"[a-z]", r["meta"]["cer_text"]) for r in english)
    assert not any("english" in r["meta"]["cer_text"] or "japanese" in r["meta"]["cer_text"] for r in built["lang_dialect"])


def test_spoken_text_examples():
    assert s3.spoken_text("[林晚][calm]你好，[pause]<whisper>小声点</whisper>。[sighs]算了") == "你好，小声点。算了"
    assert s3.spoken_text("<|speaker:0|>[甲][sad]一\n<|speaker:1|>[乙][calm]二") == "一二"
    assert s3.spoken_text("看<english>Yesterday Once</english>吧") == "看yesterday once吧"


LINE_START = re.compile(r"^\[[^\[\]]+\]\[")  # [name][first cue]


def lines_of(row: dict) -> list[str]:
    return row["text"].split("\n")


def test_every_line_starts_with_name_then_cue(built):
    for row in all_rows(built):
        for line in lines_of(row):
            if row["meta"]["category"] == "multi_speaker":
                assert re.match(r"^<\|speaker:\d\|>\[[^\[\]]+\]\[", line), line
            else:
                assert LINE_START.match(line), line
        for ref in row["references"]:
            assert re.match(r"^(<\|speaker:\d\|>)?(\[[^\[\]]+\])?\[calm\]", ref["text"]), ref["text"]


def test_cues_are_english_and_short(built):
    for row in all_rows(built):
        for line in lines_of(row):
            line = re.sub(r"^<\|speaker:\d\|>", "", line)
            brackets = re.findall(r"\[([^\[\]]*)\]", line)
            for content in brackets[1:]:  # the first bracket is the name
                assert content.isascii(), (row["id"], content)
                assert 1 <= len(content.split()) <= 4, (row["id"], content)
                assert not re.search(r"\b(no|not|without)\b", content), (row["id"], content)


def test_pauses_and_spelled_sounds(built):
    for row in all_rows(built):
        text = row["text"]
        assert "。[pause" not in text and "！[pause" not in text and "？[pause" not in text, row["id"]
        assert "[long pause]" not in text and not re.search(r"\[pause [^\]]", text), row["id"]
        assert all(text[i - 1] == "，" for i in (m.start() for m in re.finditer(r"\[pause\]", text))), row["id"]
        assert not re.search(r"(?m)^……|\[[^\]]*\]……", text), row["id"]  # no lone ellipsis
        for spelled in ("哈哈", "嘿嘿", "呵呵", "啾", "哈啊"):
            assert spelled not in text, (row["id"], spelled)
        assert "separators" not in row


def test_paired_and_language_tags_are_balanced(built):
    for row in all_rows(built):
        for tag in s3.PAIRED_TAGS + s3.LANG_TAGS:
            assert row["text"].count(f"<{tag}>") == row["text"].count(f"</{tag}>"), (row["id"], tag)


# ---- per category ----


def char_pinyin(line: str) -> list[str]:
    items = pinyin(line, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: list(s))
    assert len(items) == len(line)
    return [it[0] for it in items]


def test_polyphone_named_five_and_pypinyin(built):
    by_focus = {}
    for row in built["polyphone"]:
        by_focus.setdefault(row["meta"]["focus"], []).append(row["meta"])
    for word, expected in NAMED_FIVE.items():
        assert word in by_focus and by_focus[word][0]["expected_pinyin"] == expected, word
        assert by_focus[word][0]["blind_test"] is True
    for row in built["polyphone"]:
        meta = row["meta"]
        line = meta["cer_text"]
        assert line.count(meta["focus"]) >= 1
        i = line.index(meta["focus"])
        assert len(meta["expected_pinyin"].split()) == len(meta["focus"]) == len(meta["wrong_pinyin"].split())
        assert meta["expected_pinyin"] != meta["wrong_pinyin"]
        got = " ".join(char_pinyin(line)[i : i + len(meta["focus"])])
        # the flag is exact: set exactly where pypinyin differs from the reading that is right in this context
        assert (got != meta["expected_pinyin"]) == meta["pypinyin_disagrees"], (meta["focus"], got, meta["expected_pinyin"])


def test_phoneme_tags_one_per_syllable(built):
    pattern = re.compile(r"<\|phoneme_start\|>([a-z]+[1-5])<\|phoneme_end\|>")
    for row in built["phoneme_tag"]:
        meta = row["meta"]
        tags = pattern.findall(row["text"])
        assert len(tags) == meta["n_tags"] == sum(len(w) for w in meta["focus"]), row["id"]
        assert row["text"].count("<|phoneme_start|>") == row["text"].count("<|phoneme_end|>") == len(tags)
        assert " ".join(tags) == " ".join(meta["focus_pinyin"])
        assert row["meta"]["cer_text"] == s3.spoken_text(meta["plain_text"])
        assert all(w in row["meta"]["cer_text"] for w in meta["focus"])
        plain = meta["plain_text"]
        got = char_pinyin(plain)
        disagree = set()
        cursor = 0
        for word, reading in zip(meta["focus"], meta["focus_pinyin"]):
            i = plain.index(word, cursor)
            cursor = i + len(word)
            if " ".join(got[i : i + len(word)]) != reading:
                disagree.add(word)
        assert disagree == set(meta["pypinyin_disagrees"]), row["id"]


def test_clause_cues_has_the_spec_examples(built):
    texts = [r["text"] for r in built["clause_cues"] if r["meta"]["verbatim_spec_example"]]
    assert len(texts) == 3
    joined = "\n".join(texts)
    assert "[happy, bright voice]哟——今儿倒舍得露面了" in joined and joined.count("<emphasis>") >= 2
    assert "[calm, restrained]我已知晓" in joined and "[steadying voice]罢了" in joined
    assert "[sad and suprise] 我不是不想留下来……[crying quietly]我只是，[crying and angry]没有办法再假装一切都很好了！" in joined
    nine = next(r for r in built["clause_cues"] if "[happy, bright voice]" in r["text"])
    assert nine["meta"]["n_cues"] == 9
    for row in built["clause_cues"]:
        assert 3 <= row["meta"]["n_cues"] <= 9, row["id"]
        assert 50 <= row["meta"]["expressiveness"] <= 90
    assert sum(1 for r in built["clause_cues"] if r["meta"]["paired_tags"]) >= 15


def test_nonverbal_events(built):
    seen_events = {e for r in built["nonverbal"] for e in r["meta"]["events"]}
    assert {"sighs", "small laugh", "laughs", "shaky breath", "gasping", "hums", "panting", "pause"} <= seen_events
    seen_punct = {p for r in built["nonverbal"] for p in r["meta"]["punct"]}
    assert set(s3.PUNCT_MARKS) <= seen_punct
    row = next(r for r in built["nonverbal"] if "[panting]让我喘口气" in r["text"])
    assert row["meta"]["events"] == ["shaky breath", "panting"]
    assert all(r["meta"]["events"] or r["meta"]["punct"] for r in built["nonverbal"])


def test_breathy_sfw(built):
    rows = built["breathy_sfw"]
    assert all(80 <= r["meta"]["expressiveness"] <= 90 for r in rows)
    assert any("[沈砚][panting][breathless, desperate]等……等一下" in r["text"] for r in rows)
    assert not any("[moaning]" in r["text"] or "moan" in r["text"] for r in rows)  # stays non-explicit


def test_ref_annotated_pairs(built):
    rows = {r["id"]: r for r in built["ref_annotated"]}
    pairs = {}
    for row in rows.values():
        pairs.setdefault(row["meta"]["pair_id"], []).append(row)
    assert len(pairs) >= 12
    for pair in pairs.values():
        named = next(r for r in pair if r["meta"]["name_on_reference"])
        control = next(r for r in pair if not r["meta"]["name_on_reference"])
        assert len(pair) == 2 and named["text"] == control["text"]
        name = named["meta"]["name"]
        assert named["text"].startswith(f"[{name}]") and control["text"].startswith(f"[{name}]")
        ref_named, ref_control = named["references"][0], control["references"][0]
        assert ref_named["text"].startswith(f"[{name}][calm]")
        assert ref_control["text"].startswith("[calm]") and name not in ref_control["text"]
        assert ref_named["audio_path"] == ref_control["audio_path"]
        assert ref_named["text"].replace(f"[{name}]", "", 1) == ref_control["text"]


def test_multi_speaker(built):
    rows = built["multi_speaker"]
    with_history = [r for r in rows if r["meta"]["has_history"]]
    assert len(with_history) == len(rows) // 3
    for row in rows:
        meta = row["meta"]
        k = meta["n_speakers"]
        assert 2 <= k <= 4 and 4 <= meta["n_turns"] <= 8
        lines = lines_of(row)
        assert len(lines) == meta["n_turns"]
        speakers = [int(re.match(r"<\|speaker:(\d)\|>", ln).group(1)) for ln in lines]
        assert set(speakers) == set(range(k)), row["id"]  # speakers are 0..k-1 and all of them speak
        assert len(row["references"]) == k
        for n, ref in enumerate(row["references"]):
            name = meta["speakers"][n]
            assert ref["text"].startswith(f"<|speaker:{n}|>[{name}][calm]")
        for ln, speaker in zip(lines, speakers):
            name = re.match(r"<\|speaker:\d\|>\[([^\]]+)\]", ln).group(1)
            assert name == meta["speakers"][speaker]  # one name per speaker
        assert len({ref["audio_path"] for ref in row["references"]}) == k
        assert len(set(meta["reference_ids"])) == k
        assert len({rid.split("-")[0] for rid in meta["reference_ids"]}) == k  # different speakers
        assert row["previous_takes"] == []
        if meta["has_history"]:
            history = meta["history_text"].split("\n")
            assert all(re.match(r"^<\|speaker:\d\|>\[[^\]]+\]\[", ln) for ln in history)
        else:
            assert "history_text" not in meta
        assert 'history_text' not in row


def test_lang_and_dialect(built):
    rows = built["lang_dialect"]
    langs = {r["meta"]["lang"] for r in rows}
    dialects = {r["meta"]["dialect"] for r in rows}
    assert {"en", "ja"} <= langs and "sichuan" in dialects
    assert any("<japanese>" in r["text"] for r in rows) and any("<english>" in r["text"] for r in rows)
    assert any("今天中午我们切吃火锅噻，巴适得板！" in r["text"] for r in rows)


def test_expressiveness_sweep(built):
    rows = built["expressiveness_sweep"]
    assert len(rows) == 8 * 4
    lines: dict[str, list[dict]] = {}
    for row in rows:
        lines.setdefault(row["meta"]["group"], []).append(row)
    assert len(lines) == 8
    for group in lines.values():
        assert sorted(r["meta"]["expressiveness"] for r in group) == [30, 50, 70, 90]
        assert len({r["text"] for r in group}) == 1 and len({r["references"][0]["audio_path"] for r in group}) == 1
        assert all(r["id"].endswith(f"-v{r['meta']['expressiveness']}") for r in group)


# ---- listening subset ----


def test_listen_subset_budget_and_coverage(built):
    by_id = {r["id"]: r for r in all_rows(built)}
    for budget in (180, 120):
        ids = s3.pick_listen(built, budget, seed=0)
        assert len(ids) == len(set(ids)) and set(ids) <= set(by_id)
        assert sum(s3.estimate_for_row(by_id[i]) for i in ids) <= budget
        assert {by_id[i]["meta"]["category"] for i in ids} == set(s3.CATEGORIES)
    ids = s3.pick_listen(built, 180, seed=0)
    chosen = {c: sum(1 for i in ids if by_id[i]["meta"]["category"] == c) for c in s3.CATEGORIES}
    # the readings that failed in the blind test are always in; the priority categories get the rest
    assert {r["id"] for r in built["polyphone"] if r["meta"]["blind_test"]} <= set(ids)
    assert chosen["polyphone"] + chosen["clause_cues"] + chosen["nonverbal"] + chosen["breathy_sfw"] + chosen["multi_speaker"] > 10
    # groups stay whole: both items of a ref pair, all four sweep levels
    for group_id in {by_id[i]["meta"]["group"] for i in ids if "group" in by_id[i]["meta"]}:
        members = [r["id"] for r in all_rows(built) if r["meta"].get("group") == group_id]
        assert set(members) <= set(ids)
    with pytest.raises(ValueError):
        s3.pick_listen(built, 5, seed=0)


def test_estimate_seconds():
    assert s3.estimate_seconds("一二三四五六七八九", []) == pytest.approx(2.0)  # 9 / 4.5
    assert s3.estimate_seconds("你好，世界。", ["sighs", "pause"]) == pytest.approx(4 / 4.5 + 1.0)
    assert s3.extract_events("[林晚][calm]好，[pause][sighs]嗯[breathless, panting][panting]") == ["pause", "sighs", "panting"]


def test_deterministic_and_seed_changes_references():
    a = s3.build_all(BANK, fake_prompts(), seed=3)
    b = s3.build_all(BANK, fake_prompts(), seed=3)
    c = s3.build_all(BANK, fake_prompts(), seed=4)
    assert a == b
    assert [r["references"] for r in a["polyphone"]] != [r["references"] for r in c["polyphone"]]
    assert [r["meta"]["focus"] for r in a["polyphone"]] == [r["meta"]["focus"] for r in c["polyphone"]]


def test_load_prompts_and_cli(tmp_path):
    root = tmp_path / "seed" / "zh"
    root.mkdir(parents=True)
    rows = []
    for k in range(6):
        rows.append(f"{2000 + k}-0001|这是第{k}位的参考文本|prompt-wavs/{2000 + k}-0001.wav|目标文本{k}")
    rows.append("9999-0001|有[标记]的文本不要|prompt-wavs/9999-0001.wav|x")
    rows.append("2000-0002|这是第0位的参考文本|prompt-wavs/2000-0001.wav|重复的音频只取一次")
    (root / "meta.lst").write_text("\n".join(rows) + "\n", encoding="utf-8")
    prompts = s3.load_prompts(root / "meta.lst", check_files=False)
    assert [p.id for p in prompts] == [f"{2000 + k}-0001" for k in range(6)]
    assert prompts[0].speaker == "2000" and prompts[0].audio_path.endswith("prompt-wavs/2000-0001.wav")
    assert s3.load_prompts(root / "meta.lst", check_files=True) == []  # the wavs do not exist
    # multi_speaker needs up to 4 distinct speakers: 6 are there
    out = tmp_path / "out"
    assert s3.main(["--out", str(out), "--seed", "1", "--bank", str(s3.BANK_PATH), "--seedtts-root", str(tmp_path / "seed"), "--no-check-files"]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["categories"]) == set(s3.CATEGORIES) and manifest["listen"]["estimated_seconds"] <= 180
    ids = (out / "listen_ids.txt").read_text(encoding="utf-8").split()
    assert ids == manifest["listen"]["ids"]
    for category in s3.CATEGORIES:
        rows_ = [json.loads(x) for x in (out / category / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows_) == manifest["categories"][category] and all(r["meta"]["category"] == category for r in rows_)
        csv = (out / category / "listen_ids.txt").read_text(encoding="utf-8").strip()
        assert set(csv.split(",")) <= {r["id"] for r in rows_} and csv
    with pytest.raises(SystemExit):  # an existing set is not overwritten
        s3.main(["--out", str(out), "--bank", str(s3.BANK_PATH), "--seedtts-root", str(tmp_path / "seed"), "--no-check-files"])


# ---- the checker ----


def write_wav(path: Path, seconds: float, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(seconds * rate))


def ok_result(uid: str) -> dict:
    return {"id": uid, "status": "ok", "wav": f"wavs/{uid}.wav", "finish_reason": "eos", "completion_tokens": 1, "sample_rate": 16000,
            "duration_s": 1.0, "elapsed_s": 0.1, "error_kind": None, "attempts": 1, "error": None}


def make_run(root: Path, name: str, tag: str | None, requests: list[dict], seconds: dict[str, float], cer: dict | None, sim: dict | None,
             failed: tuple[str, ...] = ()) -> Path:
    run = RunDir(root / name)
    run.path.mkdir(parents=True)
    if tag:
        run.write_run({"backend": "fake", "model_tag": tag})
    run.append_requests(requests)
    for req in requests:
        uid = req["id"]
        if uid in failed:
            run.append_result({"id": uid, "status": "error", "wav": None, "error_kind": "server_or_unknown", "error": "boom"})
            continue
        run.append_result(ok_result(uid))
        write_wav(run.wav_path(uid), seconds[uid])
    if cer is not None:
        for uid, (value, hyp) in cer.items():
            run.scores_dir.mkdir(exist_ok=True)
            with open(run.scores_dir / "cer.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": uid, "cer": value, "hyp_text": hyp}, ensure_ascii=False) + "\n")
    if sim is not None:
        run.scores_dir.mkdir(exist_ok=True)
        with open(run.scores_dir / "sim.jsonl", "w", encoding="utf-8") as f:
            for uid, value in sim.items():
                f.write(json.dumps({"id": uid, "sim": value}) + "\n")
    return run.path


def fake_request(uid: str, category: str, text: str, cer_text: str, **meta) -> dict:
    return {"id": uid, "text": text, "references": [], "previous_takes": [], "sampling": {},
            "meta": {"category": category, "cer_text": cer_text, **meta}}


def test_checker_counts(tmp_path):
    # polyphone: 4 requests. a: normal. b: read a cue aloud (hyp has Latin letters). c: overrun (> 2.5x). d: failed.
    poly_text = "他比我年长五岁，处处都照顾着我。"  # 14 chars -> 3.11 s estimated
    requests = [fake_request(f"p-{x}", "polyphone", f"[林晚][calm]{poly_text}", poly_text, focus="年长") for x in "abcd"]
    seconds = {"p-a": 3.0, "p-b": 3.5, "p-c": 12.0}
    cer = {"p-a": (0.0, poly_text), "p-b": (0.30, "他比我年长五岁calm处处都照顾着我"), "p-c": (0.05, poly_text)}
    poly = make_run(tmp_path, "poly", "sysA", requests, seconds, cer, {"p-a": 0.6, "p-b": 0.4, "p-c": 0.5}, failed=("p-d",))
    # phoneme_tag: one item whose focus word is heard, one where it is not; one too short (< 0.4x)
    ph_text = "他的复姓是万俟，很少有人能读对。"
    ph = [fake_request(f"t-{x}", "phoneme_tag", "[林晚][calm]x", ph_text, focus=["万俟"], focus_pinyin=["mo4 qi2"]) for x in "abc"]
    ph_run = make_run(tmp_path, "phon", "sysA", ph, {"t-a": 3.0, "t-b": 3.0, "t-c": 0.5},
                      {"t-a": (0.0, ph_text), "t-b": (0.1, "他的复姓是莫奇，很少有人能读对"), "t-c": (0.5, "他的")}, None)
    # no score files at all: metrics are null, nothing crashes
    bare = [fake_request("n-a", "nonverbal", "[林晚][calm]你好[sighs]", "你好", events=["sighs"])]
    bare_run = make_run(tmp_path, "bare", None, bare, {"n-a": 1.0}, None, None)
    summary = scene3_check.check_runs([poly, ph_run, bare_run])
    systems = summary["systems"]
    assert set(systems) == {"sysA", "bare"}
    p = systems["sysA"]["categories"]["polyphone"]
    assert (p["n_total"], p["n_ok"], p["n_failed"]) == (4, 3, 1)
    assert p["cer_mean_pct"] == pytest.approx(11.67, abs=0.01) and p["cer_over_10pct"] == 1
    assert p["cue_leak"] == 1
    assert p["length_over"] == 1 and p["length_under"] == 0 and p["length_anomalies"] == 1
    assert p["cps_mean"] == pytest.approx((14 / 3.0 + 14 / 3.5 + 14 / 12.0) / 3, abs=0.01)
    assert p["sim_mean"] == pytest.approx(0.5)
    t = systems["sysA"]["categories"]["phoneme_tag"]
    assert t["n_ok"] == 3 and t["length_under"] == 1 and t["cue_leak"] == 0
    assert t["focus_all_share"] == pytest.approx(1 / 3, abs=0.001)  # only t-a has 万俟 itself
    assert t["focus_pinyin_share"] == pytest.approx(2 / 3, abs=0.001)  # t-b wrote the homophone 莫奇, which sounds as mo4 qi2
    assert t["sim_mean"] is None
    n = systems["bare"]["categories"]["nonverbal"]
    assert n["n_ok"] == 1 and n["cer_mean_pct"] is None and n["cue_leak"] is None and n["sim_mean"] is None
    out = tmp_path / "summary.json"
    assert scene3_check.main(["--run", str(poly), "--run", str(ph_run), "--run", str(bare_run), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["systems"]["sysA"]["categories"]["polyphone"]["cue_leak"] == 1
    table = scene3_check.format_table(summary)
    assert "polyphone" in table and "phoneme_tag" in table and "system sysA" in table


def test_cue_leak_rules():
    assert scene3_check.has_cue_leak("你好世界", "你好 sighs 世界")
    assert not scene3_check.has_cue_leak("你好世界", "你好世界")
    assert not scene3_check.has_cue_leak("看concert吧", "看concert吧")  # the words themselves are Latin
    assert not scene3_check.has_cue_leak("你好", None)


def test_checker_does_not_pool_runs_that_share_a_tag(tmp_path):
    text = "今天的天气不错我们早点出发吧"
    requests = [fake_request("x-1", "polyphone", "x", text, focus="天气")]
    one = make_run(tmp_path, "ckpt-a", "gemma-student-l2", requests, {"x-1": 3.0}, {"x-1": (0.0, text)}, None)
    two = make_run(tmp_path, "ckpt-b", "gemma-student-l2", requests, {"x-1": 3.0}, {"x-1": (0.5, "错")}, None)
    summary = scene3_check.check_runs([one, two])
    assert set(summary["systems"]) == {"gemma-student-l2 [ckpt-a]", "gemma-student-l2 [ckpt-b]"}
    assert summary["systems"]["gemma-student-l2 [ckpt-b]"]["categories"]["polyphone"]["cer_mean_pct"] == pytest.approx(50.0)
    # disjoint ids under one tag (shards of one run) are pooled
    other = [fake_request("x-2", "polyphone", "x", text, focus="天气")]
    shard = make_run(tmp_path, "ckpt-c", "gemma-student-l2", other, {"x-2": 3.0}, {"x-2": (0.1, text)}, None)
    pooled = scene3_check.check_runs([one, shard])
    assert list(pooled["systems"]) == ["gemma-student-l2"]
    assert pooled["systems"]["gemma-student-l2"]["categories"]["polyphone"]["n_ok"] == 2


def test_checker_variants_and_last_row(tmp_path):
    text = "今天的天气不错我们早点出发吧"
    requests = [fake_request(f"s-{v}", "expressiveness_sweep", "x", text, expressiveness=v) for v in (30, 90)]
    run = make_run(tmp_path, "sweep", "sysB", requests, {"s-30": 3.0, "s-90": 3.0}, {"s-30": (0.5, "错"), "s-90": (0.0, text)}, None)
    with open(run / "scores" / "cer.jsonl", "a", encoding="utf-8") as f:  # a re-score: the last row of an id counts
        f.write(json.dumps({"id": "s-30", "cer": 0.1, "hyp_text": text}, ensure_ascii=False) + "\n")
    summary = scene3_check.check_runs([run])
    stats = summary["systems"]["sysB"]["categories"]["expressiveness_sweep"]
    assert stats["cer_mean_pct"] == pytest.approx(5.0)
    assert stats["variants"]["expressiveness=30"]["cer_mean_pct"] == pytest.approx(10.0)
    assert stats["variants"]["expressiveness=90"]["cer_mean_pct"] == pytest.approx(0.0)


# ---- scene3_merge: one run for the whole set, history rows filled after the first run ----


def _written_set(tmp_path: Path) -> tuple[Path, dict[str, list[dict]]]:
    rows = s3.build_all(BANK, fake_prompts(), seed=0)
    out = tmp_path / "set"
    s3.write_set(out, rows, s3.pick_listen(rows, 180.0, 0), seed=0, budget=180.0, prompts_source="fake")
    return out, rows


def test_merge_split_round_trip(tmp_path):
    from d3eval import scene3_merge as merge

    set_dir, rows = _written_set(tmp_path)
    out = tmp_path / "merged"
    assert merge.main(["merge", "--set", str(set_dir), "--out", str(out)]) == 0
    main_rows = merge.read_rows(out / "requests.jsonl")
    history = merge.read_rows(out / "history_requests.jsonl")
    n_history = sum(1 for rs in rows.values() for r in rs if r["meta"].get("history_text"))
    assert n_history > 0 and len(history) == n_history
    # the main file has every row without history_text and one generation request per history row
    plain = [r for rs in rows.values() for r in rs if not r["meta"].get("history_text")]
    assert len(main_rows) == len(plain) + n_history
    assert not any(r["meta"].get("history_text") for r in main_rows)
    assert all(r["previous_takes"] == [] for r in history)
    ids = [r["id"] for r in main_rows] + [r["id"] for r in history]
    assert len(ids) == len(set(ids))
    hist_turns = [r for r in main_rows if r["meta"]["category"] == "history_turn"]
    assert len(hist_turns) == n_history
    by_id = {r["id"]: r for r in history}
    for turn in hist_turns:  # the previous turn is spoken with the row's own references and sampling
        original = by_id[turn["meta"]["history_of"]]
        assert turn["id"] == original["id"] + "-hist" and turn["text"] == original["meta"]["history_text"]
        assert turn["references"] == original["references"] and turn["sampling"] == original["sampling"]
        check_request_shape(turn)
    assert (out / "listen_ids.txt").read_text(encoding="utf-8") == (set_dir / "listen_ids.txt").read_text(encoding="utf-8")
    # split gives the original per-category rows back (same rows; history rows come after the others of their category)
    back = merge.split(main_rows, history)
    assert set(back) == set(rows)
    for category, original in rows.items():
        assert sorted(back[category], key=lambda r: r["id"]) == sorted(original, key=lambda r: r["id"])
    split_dir = tmp_path / "split"
    assert merge.main(["split", "--requests", str(out / "requests.jsonl"), "--history", str(out / "history_requests.jsonl"),
                       "--out", str(split_dir)]) == 0
    for category, original in rows.items():
        again = merge.read_rows(split_dir / category / "requests.jsonl")
        assert sorted(r["id"] for r in again) == sorted(r["id"] for r in original)
    with pytest.raises(SystemExit):  # not overwritten
        merge.main(["merge", "--set", str(set_dir), "--out", str(out)])


def test_fill_history_uses_the_generated_previous_turn(tmp_path):
    from d3eval import scene3_merge as merge

    set_dir, _ = _written_set(tmp_path)
    out = tmp_path / "merged"
    merge.main(["merge", "--set", str(set_dir), "--out", str(out)])
    main_rows = merge.read_rows(out / "requests.jsonl")
    history = merge.read_rows(out / "history_requests.jsonl")
    turns = [r["id"] for r in main_rows if r["meta"]["category"] == "history_turn"]
    assert len(turns) >= 2
    failed, missing = turns[0], turns[1]
    kept = [r for r in main_rows if r["id"] != missing]  # the second one never ran
    first = make_run(tmp_path, "first", "tag", kept, {r["id"]: 2.0 for r in kept}, None, None, failed=(failed,))
    dest = tmp_path / "second"
    assert merge.main(["fill-history", "--first-run", str(first), "--history", str(out / "history_requests.jsonl"),
                       "--out", str(dest)]) == 0
    filled = merge.read_rows(dest / "requests.jsonl")
    info = json.loads((dest / "fill.json").read_text(encoding="utf-8"))
    assert len(filled) == len(history) - 2 and info["filled"] == len(filled)
    assert {s["id"] for s in info["no_previous_take"]} == {failed[:-5], missing[:-5]}
    for row in filled:
        (take,) = row["previous_takes"]
        assert take["text"] == row["meta"]["history_text"]
        assert Path(take["audio_path"]).is_file() and take["audio_path"].endswith(f"wavs/{row['id']}{merge.HISTORY_SUFFIX}.wav")
        assert set(take) == {"audio_path", "text"}
        check_request_shape(row)
    # a rerun of the failed turn that is ok now (the latest result counts) fills that row on the next call
    run = RunDir(first)
    write_wav(run.wav_path(failed), 1.0)
    run.append_result(ok_result(failed))
    again, skipped = merge.fill_history(history, first)
    assert len(again) == len(history) - 1 and [s["id"] for s in skipped] == [missing[:-5]]


def test_checker_reports_per_category_from_one_merged_run(tmp_path):
    ph_text = "他的复姓是万俟，很少有人能读对。"
    poly_text = "他比我年长五岁，处处都照顾着我。"
    requests = [
        fake_request("m-1", "polyphone", "x", poly_text, focus="年长"),
        fake_request("m-2", "polyphone", "x", poly_text, focus="年长"),
        fake_request("m-3", "phoneme_tag", "x", ph_text, focus=["万俟"], focus_pinyin=["mo4 qi2"]),
        fake_request("m-4", "multi_speaker", "x", poly_text, has_history=True),
        fake_request("m-5", "multi_speaker", "x", poly_text, has_history=False),
        fake_request("m-6-hist", "history_turn", "x", poly_text),
    ]
    seconds = {r["id"]: 3.0 for r in requests}
    cer = {"m-1": (0.0, poly_text), "m-2": (0.2, "错"), "m-3": (0.1, "他的复姓是莫奇，很少有人能读对"), "m-4": (0.4, "错"),
           "m-5": (0.0, poly_text), "m-6-hist": (0.0, poly_text)}
    run = make_run(tmp_path, "merged", "sysM", requests, seconds, cer, None)
    summary = scene3_check.check_runs([run])
    assert list(summary["systems"]) == ["sysM"]
    categories = summary["systems"]["sysM"]["categories"]
    assert set(categories) == {"polyphone", "phoneme_tag", "multi_speaker", "history_turn"}
    assert categories["polyphone"]["n_total"] == 2 and categories["polyphone"]["cer_mean_pct"] == pytest.approx(10.0)
    assert categories["phoneme_tag"]["n_ok"] == 1 and categories["phoneme_tag"]["focus_pinyin_share"] == pytest.approx(1.0)
    multi = categories["multi_speaker"]  # history rows compared with the others by their own variant key
    assert multi["variants"]["has_history=True"]["cer_mean_pct"] == pytest.approx(40.0)
    assert multi["variants"]["has_history=False"]["cer_mean_pct"] == pytest.approx(0.0)
    assert categories["history_turn"]["n_total"] == 1
    table = scene3_check.format_table(summary)
    assert all(name in table for name in ("polyphone", "phoneme_tag", "multi_speaker", "history_turn"))

"""Tests for datagen/dialogues.py: the LCCC and KdConv readers, the cleaners, the final mark of a colloquial
turn, the overlap guard (both directions, the same 8-character rule as the pool), dedupe and exclusion on the
raw and on the marked text, the topic flags, and the order the sources are read in. Nothing here reads the
D: drive: fixtures are written under tmp_path."""

import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import dialogues as dl  # noqa: E402
import corpus  # noqa: E402


def _gz_lines(path: Path, rows: list[list[str]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# ---------- LCCC cleaning: the rows are word-segmented with spaces

def test_lccc_spaces_between_words_are_removed_and_full_width_punctuation_kept():
    text, reason = dl.clean_lccc_turn("你 去 那儿 竟然 不喊 我 生气 了 ， 快点 给 我 道歉")
    assert (text, reason) == ("你去那儿竟然不喊我生气了，快点给我道歉", None)


@pytest.mark.parametrize("raw", ["哈哈哈 ！ 我 是 大姨妈 来 前后 会 冒 一点 ！", "呵呵呵 我 知道 了 啊", "我 七 封印 偷书 23333"])
def test_lccc_internet_laughter_and_233_are_network_speak(raw):
    assert dl.clean_lccc_turn(raw) == (None, "netspeak")


@pytest.mark.parametrize("raw", [
    "逐梦演艺圈 圈圈圈圈圈圈圈 我们是勇敢的少年 年年年年年年",  # one character four times or more: web speak
    "啊 啊 啊 啊 不唱了 不唱了",
])
def test_lccc_a_character_repeated_four_times_or_more_is_noise(raw):
    assert dl.clean_lccc_turn(raw) == (None, "repeat")


def test_lccc_three_repeats_are_speech_and_are_kept():
    assert dl.clean_lccc_turn("啊 啊 啊 你好 呀") == ("啊啊啊你好呀", None)


def test_lccc_a_run_of_dots_is_still_one_ellipsis_not_repeat_noise():
    assert dl.clean_lccc_turn("好的 。。。。 太好了") == ("好的…太好了", None)
    assert dl.clean_lccc_turn("好的 .... 太好了") == ("好的…太好了", None)


@pytest.mark.parametrize("raw", [
    "哦 啦 ～ 三亚 玩得 happy 不 ？",       # full-width tilde and Latin letters
    "我 ~ 很 好",                            # ASCII tilde
    "他 （ 她 ） 们 都 是 鹿晗 派 来 的",      # full-width parentheses
    "@小明 你 说 得 对",                      # mention
    "现在 很难 买 啊 = ￣ ω ￣ =",             # emoticon
    "我用 SEED.24 小时 签到 一次",            # Latin letters and digits
    "十二月 17 号 南宁 比赛",                 # digits
])
def test_lccc_symbols_mentions_emoticons_and_digits_are_rejected(raw):
    text, reason = dl.clean_lccc_turn(raw)
    assert text is None and reason == "rule"


def test_lccc_runs_of_dots_become_one_ellipsis_and_are_kept():
    text, reason = dl.clean_lccc_turn("阿门 ... 愿主 保佑 你 ...")
    assert reason is None and text == "阿门…愿主保佑你…"


def test_lccc_turn_that_is_only_fillers_is_rejected():
    assert dl.clean_lccc_turn("嗯 嗯") == (None, "rule")  # fewer than four Chinese characters
    assert dl.clean_lccc_turn("   ") == (None, "empty")


# ---------- KdConv cleaning: the sentence rules as they stand; digits and Latin letters are rejected

def test_kdconv_turn_keeps_chinese_names_and_titles_and_rejects_digits_and_latin():
    assert dl.clean_kdconv_turn("你最近有听说过《中国女排》这部电影嘛？") == (
        "你最近有听说过《中国女排》这部电影嘛？", None)
    assert dl.clean_kdconv_turn("嗨！") == (None, "rule")
    assert dl.clean_kdconv_turn("我们去 看 比赛吧") == (None, "rule")  # inner space is not Chinese text
    assert dl.clean_kdconv_turn("这部电影1994年上映的") == (None, "rule")
    assert dl.clean_kdconv_turn("我最喜欢Titanic这部电影") == (None, "rule")


# ---------- the final mark of a colloquial turn: a question after 吗 么 呢, otherwise a full stop

@pytest.mark.parametrize("text, expected", [
    ("你好吗", "你好吗？"),
    ("你在干嘛呢", "你在干嘛呢？"),
    ("这是什么么", "这是什么么？"),
    ("我们就这样定了", "我们就这样定了。"),
    ("好啊！", "好啊！"),
    ("这样也行吧？", "这样也行吧？"),
    ("他说“好”", "他说“好。”"),           # the mark goes inside the closing quote
    ("他说“真的吗”", "他说“真的吗？”"),
    ("他说“好。”", "他说“好。”"),
    ("好吧…", "好吧…。"),                  # an ellipsis is not a final mark: the rule gives a full stop
    ("我们看《中国女排》", "我们看《中国女排》。"),  # a title mark is part of the sentence: the stop comes after it
])
def test_a_turn_without_a_final_mark_gets_one(text, expected):
    assert dl.fill_final_mark(text) == expected


def test_build_writes_the_marked_turn_for_lccc_and_kdconv_alike():
    rows = [("lccc", "lccc-f", ["我 们 就 这 样 定 了", "你 今 天 有 空 吗"]),
            ("kdconv", "kdconv-f", ["我们就这样定了", "你今天有空吗"])]
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                  counts=Counter()))
    for dialogue in out:
        assert [t["text"] for t in dialogue["turns"]] == ["我们就这样定了。", "你今天有空吗？"], dialogue["unit"]


def test_a_marked_turn_is_still_at_most_160_characters_and_one_that_would_pass_it_is_dropped():
    under = "我们一起去看电影" * 19 + "我们走"  # 155 characters: 156 once marked
    over = "我们一起去看电影" * 20             # 160 characters: 161 once marked
    rows = [("kdconv", "kdconv-l", [under, "好的呀，我们走吧"]),
            ("kdconv", "kdconv-m", [over, "好的呀，我们去吧"])]
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                  counts=Counter()))
    assert out[0]["turns"][0]["text"] == under + "。"
    assert corpus.count_chars(out[0]["turns"][0]["text"]) == 156
    assert out[1]["turns"][0] == {"text": None, "reason": "rule"}


# ---------- readers

def test_lccc_reader_yields_every_dialogue_and_samples_by_content_hash(tmp_path):
    rows = [["你好", "你好呀"], ["今天 去哪", "去吃饭吧"], ["好的", "走"], ["再见啊", "拜拜吧"]]
    path = _gz_lines(tmp_path / "lccc.jsonl.gz", rows)
    everything = list(dl.read_lccc(path))
    assert [utterances for _, utterances in everything] == rows
    kept = list(dl.read_lccc(path, sample_mod=2))
    expected = [i for i, raw in enumerate(_raw_lines(path))
                if int(hashlib.sha256(raw).hexdigest()[:8], 16) % 2 == 0]
    assert [dialogue_id for dialogue_id, _ in kept] == [everything[i][0] for i in expected]


def _raw_lines(path: Path) -> list[bytes]:
    with gzip.open(path, "rb") as f:
        return f.readlines()


def test_lccc_dialogue_id_is_the_sha256_prefix_of_the_raw_line(tmp_path):
    path = _gz_lines(tmp_path / "lccc.jsonl.gz", [["a一", "b二"]])
    (dialogue_id, _), = list(dl.read_lccc(path))
    assert dialogue_id == hashlib.sha256(_raw_lines(path)[0]).hexdigest()[:16]


def test_kdconv_reader_yields_the_messages_of_each_dialogue_and_never_the_title_or_attrs(tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps([
        {"name": "某部电影", "messages": [
            {"message": "你好啊，最近怎么样？"},
            {"message": "还不错呀，你呢？", "attrs": [{"attrname": "类型", "attrvalue": "剧情", "name": "某部电影"}]},
        ]},
    ], ensure_ascii=False), encoding="utf-8")
    assert list(dl.read_kdconv(path, domain="film", split="train")) == [
        ("film-train-0000", ["你好啊，最近怎么样？", "还不错呀，你呢？"])]


def test_source_rows_read_kdconv_first_so_that_its_turns_win_the_shared_dedupe(tmp_path, monkeypatch):
    kd = tmp_path / "kdconv"
    (kd / "film").mkdir(parents=True)
    (kd / "film" / "train.json").write_text(json.dumps(
        [{"name": "某电影", "messages": [{"message": "我们就这样定了"}, {"message": "好的呀，走吧"}]}],
        ensure_ascii=False), encoding="utf-8")
    lccc = tmp_path / "lccc"
    lccc.mkdir()
    _gz_lines(lccc / "lccc_base_train.jsonl.gz", [["你好呀", "你好啊"]])
    monkeypatch.setattr(dl, "KDCONV_FILES", {"film/train.json": ""})
    monkeypatch.setattr(dl, "LCCC_FILES", {"lccc_base_train.jsonl.gz": ""})
    rows = list(dl.source_rows(lccc, kd, sample_mod=1))
    assert [source for source, _, _ in rows] == ["kdconv", "lccc"]
    assert rows[0][1] == "film-train-0000"


# ---------- the overlap guard

def test_guard_drops_a_candidate_that_sits_inside_a_guard_text():
    guard = dl.GuardIndex(["我们明天下午去公园散步吧，天气很好。"])
    assert guard.conflicts("我们明天下午去公园散步")


def test_guard_drops_a_candidate_that_contains_a_guard_text():
    guard = dl.GuardIndex(["今天天气很好适合出门"])
    assert guard.conflicts("听说今天天气很好适合出门呀，走吧")


def test_guard_ignores_candidates_and_guards_shorter_than_eight_characters():
    guard = dl.GuardIndex(["今天天气好"])  # core shorter than 8: never a conflict
    assert not guard.conflicts("今天天气好")
    assert not dl.GuardIndex(["我们明天下午去公园"]).conflicts("公园")


def test_guard_is_about_characters_not_punctuation():
    guard = dl.GuardIndex(["我们，明天。下午去公园吧"])
    assert guard.conflicts("我们明天下午去公园吧")


def test_guard_no_conflict_for_an_unrelated_text():
    guard = dl.GuardIndex(["中国是东亚的一个国家，拥有悠久的历史。"])
    assert not guard.conflicts("你最近在忙什么呢，要不要一起吃饭")


# ---------- building the dialogue records

def _source(name, dialogue_id, turns):
    return (name, dialogue_id, turns)


def test_build_keeps_usable_turns_and_drops_the_rest_with_a_reason():
    rows = [
        _source("lccc", "lccc-a", ["你 去 那儿 竟然 不喊 我", "哈哈哈 好 的", "我 知道 了 ， 等 我 一下"]),
    ]
    counts = Counter()
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                  counts=counts))
    assert len(out) == 1
    texts = [t["text"] for t in out[0]["turns"]]
    reasons = [t["reason"] for t in out[0]["turns"]]
    assert texts == ["你去那儿竟然不喊我。", None, "我知道了，等我一下。"]
    assert reasons == [None, "netspeak", None]
    assert out[0]["unit"] == "lccc:lccc-a" and out[0]["source"] == "lccc"


def test_build_drops_a_turn_already_in_the_pool_and_a_repeat_within_the_run():
    rows = [("kdconv", "kdconv-1", ["今天天气很好，适合出门。", "我也这么觉得，走吧。"]),
            ("kdconv", "kdconv-2", ["今天天气很好，适合出门。", "好的，那我们出发吧。"])]
    counts = Counter()
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys={corpus.normalize_key("我也这么觉得，走吧。")},
                                  excluded=set(), counts=counts))
    first = out[0]["turns"]
    assert first[0]["text"] == "今天天气很好，适合出门。" and first[0]["reason"] is None
    assert first[1]["text"] is None and first[1]["reason"] == "duplicate"
    second = out[1]["turns"]
    assert second[0]["text"] is None and second[0]["reason"] == "duplicate"
    assert counts["reason:kdconv:duplicate"] == 2


@pytest.mark.parametrize("banned", ["我们就这样定了", "我们就这样定了。"])
def test_a_turn_equal_to_an_evaluation_text_is_dropped_with_or_without_its_final_mark(banned):
    out = list(dl.build_dialogues([("lccc", "lccc-e", ["我们就这样定了", "你说呢吧"])],
                                  guard=dl.GuardIndex([]), existing_keys=set(),
                                  excluded={corpus.normalize_key(banned)}, counts=Counter()))
    assert out[0]["turns"][0]["reason"] == "excluded_eval_text"


@pytest.mark.parametrize("pool_text", ["我们就这样定了", "我们就这样定了。"])
def test_a_turn_equal_to_a_pool_text_is_a_duplicate_with_or_without_its_final_mark(pool_text):
    out = list(dl.build_dialogues([("lccc", "lccc-p", ["我们就这样定了", "你说呢吧"])],
                                  guard=dl.GuardIndex([]), existing_keys={corpus.normalize_key(pool_text)},
                                  excluded=set(), counts=Counter()))
    assert out[0]["turns"][0]["reason"] == "duplicate"


def test_build_drops_turns_that_overlap_a_stats_or_eval_text_but_never_touches_the_guard():
    guard_text = "一起去图书馆看书吧"
    rows = [("kdconv", "kdconv-4", ["好啊，我们一起去图书馆看书吧，好吗？", "好的呀，那就这么定了吧"])]
    guard = dl.GuardIndex([guard_text])
    out = list(dl.build_dialogues(rows, guard=guard, existing_keys=set(), excluded=set(), counts=Counter()))
    assert out[0]["turns"][0]["reason"] == "overlap"
    assert out[0]["turns"][1]["reason"] is None


def test_build_flags_political_and_gore_turns_with_their_category():
    rows = [("kdconv", "kdconv-5",
             ["习近平在会议上讲了话，大家都很关注。", "是啊，尸体的画面太吓人了。", "那我们换个话题聊聊吧。"])]
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                  counts=Counter()))
    assert [t["reason"] for t in out[0]["turns"]] == ["topic:politics", "topic:violence", None]


def test_a_dialogue_with_no_usable_turn_is_not_written():
    rows = [("lccc", "lccc-z", ["哈哈哈", "@某人 你好吗"])]
    assert list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                   counts=Counter())) == []


def test_write_dialogues_is_byte_identical_twice(tmp_path):
    rows = [("kdconv", "kdconv-9", ["今天天气很好，适合出门。", "我也觉得很好，走吧。"])]
    out = list(dl.build_dialogues(rows, guard=dl.GuardIndex([]), existing_keys=set(), excluded=set(),
                                  counts=Counter()))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    dl.write_dialogues(a, out)
    dl.write_dialogues(b, out)
    assert a.read_bytes() == b.read_bytes()
    row = json.loads(a.read_text(encoding="utf-8").splitlines()[0])
    assert row["unit"] == "kdconv:kdconv-9"
    assert row["turns"] == ["今天天气很好，适合出门。", "我也觉得很好，走吧。"]


# ---------- pins, the rules version, and the NaturalConv record

def test_kdconv_pins_the_rules_version_and_records_why_naturalconv_is_not_used():
    assert dl.KDCONV_COMMIT == "460c94a39c1498241b3c7e94a22be25e1489601e"
    assert sorted(dl.KDCONV_FILES) == sorted(f"{d}/{s}.json" for d in ("film", "music", "travel")
                                             for s in ("train", "dev", "test"))
    assert all(len(sha) == 64 for sha in dl.KDCONV_FILES.values())
    assert dl.KDCONV_README_SHA256 == "cf0cf807a0c52b4018c121b5ded65adcdb0e70942120e6385dbcf35f06bb5654"
    assert dl.RULES_VERSION == "6"
    record = dl.NOT_USED_SOURCES["naturalconv"]
    assert record["status"] == "not used"
    assert "available from any source other than Tencent" in record["clause_4b"]
    assert "official" in record["reason"]


def test_naturalconv_is_no_longer_read_or_cleaned():
    assert not hasattr(dl, "read_naturalconv")
    assert not hasattr(dl, "clean_naturalconv_turn")

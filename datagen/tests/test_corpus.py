"""Tests for datagen/corpus.py: cleaning, bucket sizes, the hash split, eval-text exclusion.

Only the outside behaviour is checked: which sentences come out of clean_sentence, which split
a sentence lands in, what build_pool keeps. Nothing here reads the D: drive.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import corpus  # noqa: E402

SHARES = {"eval": 0.2, "stats": 0.3, "train": 0.5}


def clean(text, **kw):
    return corpus.clean_sentence(text, **kw)


# ---- cleaning ---------------------------------------------------------------------------

def test_plain_sentence_is_kept_unchanged():
    assert clean("今天天气很好，我们去公园散步吧。") == "今天天气很好，我们去公园散步吧。"


def test_traditional_text_is_converted_to_simplified():
    assert clean("這個問題很重要，我們要認真討論。") == "这个问题很重要，我们要认真讨论。"


@pytest.mark.parametrize(
    "raw",
    [
        "详见 https://example.com/page 的说明。",          # link
        "请访问 www.example.com 查看更多内容。",            # link without scheme
        "公式为 $E=mc^2$ 这是一个很有名的公式。",           # formula markers
        "这是一句带括号的话（见附录）很长很长的句子。",        # round brackets
        "这是一句带方括号的话[laughs]不能进入语料。",         # square brackets collide with point tags
        "- 第一项的内容很长很长\n- 第二项的内容",           # list residue
        "1、这一条是列表残渣的句子内容很长很长。",           # numbered list residue
        "This is mostly English text with 很少的中文 words in it.",  # mostly foreign
        "这句话里有太多的英文 iPhone Android Windows 字母。",   # several Latin words
        "短",                                              # too short
    ],
)
def test_sentences_with_residue_or_foreign_text_are_rejected(raw):
    assert clean(raw) is None


def test_too_long_sentence_is_rejected_by_the_caller_bucket():
    long_text = "这是一个很长的句子。" * 10  # 100 chars
    assert clean(long_text, max_chars=60) is None
    assert clean(long_text, min_chars=61, max_chars=160) is not None
    assert clean("这是一个很长的句子。" * 20, min_chars=61, max_chars=160) is None  # 200 chars


def test_sentence_without_terminal_punctuation_is_kept():
    # most Common Voice sentence-list lines have no final mark; that is not residue
    assert clean("我想去北京看看长城") == "我想去北京看看长城"


def test_sentence_ending_in_a_dangling_comma_is_rejected():
    assert clean("我想去北京看看长城，") is None
    assert clean("我想去北京看看长城、") is None


def test_full_width_markup_and_bibliography_residue_is_rejected():
    # full-width slash and angle brackets are what a bibliography list looks like
    assert clean("台湾现代诗美学－台湾现代诗创作、理论与批评／北京师范大学珠海分校简政珍作品国际研讨会") is None
    assert clean("参见＜介入与抽离＞一文，内容较长需要的时候再看看。") is None
    assert clean("ＧＰＵＣＰＵ的性能指标明显提升，性价比很高很多。") is None  # five full-width Latin letters
    assert clean("ＡＩ的性能指标明显提升，性价比很高很多。") is None  # any Latin letter: no CER for the item


def test_digits_and_latin_letters_are_rejected_and_chinese_numerals_are_kept():
    # the scorer compares digits as written, so a digit target can score a correct ASR output as wrong
    assert clean("1980年1月13日，安东宁在克列特发现了此天体。", min_chars=20, max_chars=60) is None
    assert clean("GMT是一个时区的名称，很多人都知道它。") is None
    assert clean("一九八〇年一月十三日，安东宁在克列特发现了此天体。", min_chars=20, max_chars=60) is not None


def test_small_form_colon_at_the_end_is_a_cut_sentence():
    assert clean("南极幅合带以南也有两座教堂﹕") is None  # U+FE55, the NFKC form of a colon
    assert clean("﹕也有两座教堂的记载。") is None


def test_a_sentence_starting_with_a_stray_mark_is_a_cut_fragment():
    assert clean("：伊朗外交部发言人谴责袭击事件，并且认为这次选举前的攻击其目的是破坏伊拉克的稳定。",
                 min_chars=20, max_chars=60) is None
    assert clean("—为他用短片记录了美国人早期为自由而奋斗的历史。", min_chars=4, max_chars=60) is None
    assert clean("“我们走吧”他说。") is not None  # an opening quote is a fine start


def test_unbalanced_quotes_and_title_marks_are_rejected():
    assert clean("他说“我们走吧。") is None  # the closing quote is in the next sentence
    assert clean("他读了《红楼梦》这本书。") is not None
    assert clean("他读了《红楼梦这本书。") is None
    assert clean("他说“我们走吧”。") is not None


def test_ellipsis_is_not_repeated_punctuation():
    assert clean("他想了想……然后说我们走吧。") == "他想了想……然后说我们走吧。"


def test_repeated_punctuation_is_rejected():
    assert clean("这句话的标点重复了。。，然后继续说下去吧。") is None


def test_control_and_private_use_characters_are_rejected():
    assert clean("这句话里有一个不可见的控制字符\x07，不能要。") is None
    assert clean("这句话里有一个私用区字符，不能要。") is None


def test_clean_is_whitespace_and_crlf_insensitive():
    assert clean("  今天天气很好。\r") == "今天天气很好。"


# ---- characters: Chinese characters and the Chinese punctuation set only -----------------

@pytest.mark.parametrize(
    "raw",
    [
        "我们去日本的时候，买了很多ラーメン吃了。",          # kana
        "我们在首尔的时候，吃了很多간식吃了。",              # hangul
        "这是一个α-葡萄糖的例子，很多人都知道它。",          # Greek letter
        "这是一个Привет的例子，很多人都知道它很长。",        # Cyrillic
        "这句话里有一个零宽空格​不能要的句子。",        # zero-width space
        "﻿这句话开头有一个字节顺序标记，不能要。",        # byte-order mark
        "这句话里有一个软连字符­不能要的句子。",         # soft hyphen
        "这句话中间有一个空格 不能要的句子很长很长。",        # ordinary space inside the sentence
        "这句话中间有一个全角空格　不能要的句子很长很长。",  # ideographic space
        "他说\"我们走吧\"然后就走了很长一段路。",           # ASCII double quotes
        "这是一个†符号的例子，很多人都知道它很长。",          # dagger
        "这是一个×号的例子，很多人都知道它很长很长。",        # multiplication sign
        "这是一个･中点的例子，很多人都知道它很长很长。",      # halfwidth katakana middle dot
        "这是一个①序号的例子，很多人都知道它很长很长。",      # circled digit
    ],
)
def test_characters_outside_chinese_and_the_chinese_punctuation_are_rejected(raw):
    assert clean(raw, min_chars=4, max_chars=60) is None


def test_keyboard_punctuation_is_written_as_the_chinese_mark():
    assert clean("他说,我们走吧.然后就走了很长一段路。") == "他说，我们走吧。然后就走了很长一段路。"
    assert clean("他说\"我们走吧\"然后就走了很长一段路。") is None  # straight quotes have no direction: foreign


def test_chinese_punctuation_middle_dot_ellipsis_and_zero_numeral_are_kept():
    assert clean("约翰·塞纳在一九〇〇年出生……他很有名。", min_chars=4, max_chars=60) == "约翰·塞纳在一九〇〇年出生……他很有名。"


# ---- wiki sentences: a final mark, no template blanks ------------------------------------

def test_wiki_sentence_needs_a_final_mark_and_may_end_with_a_closing_quote_after_it():
    assert clean("一支独秀", min_chars=4, max_chars=60, final_mark=True) is None
    assert clean("专家视点：品牌价值相对论", min_chars=4, max_chars=60, final_mark=True) is None
    assert clean("他说：“我们走吧。”", min_chars=4, max_chars=60, final_mark=True) == "他说：“我们走吧。”"
    assert clean("他说：“我们走吧”", min_chars=4, max_chars=60, final_mark=True) is None
    assert clean("一支独秀", min_chars=4, max_chars=60) == "一支独秀"  # Common Voice lines keep their own rule


@pytest.mark.parametrize(
    "raw",
    [
        "他在词语“”中用了这个字很久。",                    # an empty quotation mark: a template blank
        "《》是法国的一个重要的省级刊物，总部位于昂古莱姆。",     # an empty title mark
        "一年内最多降雨：。",                              # a colon, then the stop
        "《法集论》提出十结，即欲贪，色贪，。",               # a comma, then the stop
        "可用于三种情境的变项比较：、和独立性检定。",          # a separator after a separator
        "“皮尔森卡方检定”可用于三种情境的变项比较，。",        # a comma, then the stop
        "这部电影由执导，也是他第一部作品。",                # the director's name was a link and is gone
        "该剧由担任主要角色，演技受到好评。",                # the actor's name is gone
        "这部剧由主演，演技受到好评。",                      # the lead's name is gone (主演 then a stop)
        "这部电影由饰演，也是他的代表作。",                  # the actor's name is gone (饰演)
        "目前对委内瑞拉的有关事务由。",                      # a 由 left before a stop: the name was a link
        "这部电影是由、和两位演员合作完成。",                  # a 由 left before a separator: the names were links
    ],
)
def test_template_blanks_are_rejected_for_wiki_sentences(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is None


@pytest.mark.parametrize(
    "raw",
    [
        "人人有权享有和平集会和结社的自由。",                # 自由 ends in 由: a whole sentence
        "他没有提出任何理由，只是沉默。",                    # 理由
        "此项权利包括改变他的宗教或信仰的自由,以及单独表示信仰。",  # 自由 before a keyboard comma, normalized
        "旅游事务由其所属的公共社区负责。",                  # 由其所属的 is ordinary French-commune wording
        "他以身体不适为由，请了一天假。",                    # 以…为由 (on the grounds of)
        "这件事的源由，至今仍不清楚。",                      # 源由 (origin)
        "这台设备的路由，必须重新配置。",                    # 路由 (router)
    ],
)
def test_ordinary_sentences_with_the_same_character_are_kept(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is not None


@pytest.mark.parametrize(
    "raw",
    [
        "丰特奈勒孔特属于。",                                # a 属于 with its object gone (the commune's department)
        "主场位于。",                                       # 位于 with nothing after it
        "一些机车不使用煤水车，而是直接装载所用的全部燃料和水，被称为。",  # 被称为 with the name gone
        "利纳尔所属的省级选区为，同时也是该县的中央投票站所在地。",  # the constituency value gone before a comma
        "按照美国人口调查局数据，布鲁克斯的总面积为，全部都是陆地。",  # the area value gone before a comma
        "丰特奈勒孔特下辖丰特奈勒孔特区，隶属于，管理，同时也是的办公驻地。",  # 隶属于 then a comma: the department gone
        "科芒特里位于，工业革命期间的煤矿开采活动致使当地部分区域出现地下采空区。",  # 位于 then a comma
        "乌尔斯河畔勒塞的旅游事务由其所属的负责。",                # 由其所属的 with the link gone before 负责
        "对于，其广义逆矩阵为。",                            # a 对于 and a 为 both with the object gone
    ],
)
def test_stripped_template_values_are_rejected_for_wiki_sentences(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is None


def test_a_stripped_value_in_a_long_paragraph_is_rejected():
    raw = ("在这里同时架设了接引轨道，除了放置了轨道工程、维护用车辆之外，井之头线的新车辆搬入、淘汰车辆的搬出等作业皆于处进行。")
    assert clean(raw, min_chars=4, max_chars=120, final_mark=True) is None


@pytest.mark.parametrize(
    "raw",
    [
        "最初的若干年里，双方间有着猜疑和小量的暴力行为。",       # 行为 is a noun: the word ends in 为 but is complete
        "不过古德曼却不这么认为。",                          # 认为 with nothing after it is a complete sentence
        "一名贪官在忏悔书中写道，上级的监督太远，同级的监督太软，于是一把手就变得为所欲为。",  # 为所欲为 is an idiom
        "五月，被汉朝度辽将军马续击败，九月，拥立车钮为单于。",    # 单于 is a title (the ruler of the Xiongnu)
        "主街为南北走向，并穿过直布罗陀老城。",                 # 走向， (the direction of a street) is a complete noun phrase
        "终于，他们在一个漆黑的谷仓里安顿下来。",               # 终于， (at last) is an adverb with a clause after it
        "三相发电机的特性在于，当各相的负载具有电阻性质时，其输出功率是恒定的。",  # 在于， (lies in) takes a clause
        "丰特奈勒孔特的旅游事务由其所属的公共社区负责。",          # 由其所属的 with its noun present
    ],
)
def test_complete_sentences_with_the_same_endings_are_kept(raw):
    assert clean(raw, min_chars=4, max_chars=120, final_mark=True) is not None


@pytest.mark.parametrize(
    "raw",
    [
        "大桥主跨为，两侧边跨分别为。",                        # two values gone: 为， and 分别为。
    ],
)
def test_stripped_values_in_a_bridge_sentence_are_rejected(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is None


@pytest.mark.parametrize(
    "raw",
    [
        "当时，涿郡频频碰到无能的太守，涿郡人毕野白等人因此败坏法纪，胡作非为。",  # 非为 (胡作非为, an idiom)
        "属青州刺史部，领六县：昌安、淳于、营陵、安丘、朱虚、琅邪，辖境相当今山东省安丘市及临朐县、昌乐县等县部分地。",  # 淳于 (a place and a surname)
    ],
)
def test_idioms_and_names_with_the_same_endings_are_kept(raw):
    assert clean(raw, min_chars=4, max_chars=120, final_mark=True) is not None


@pytest.mark.parametrize("raw", ["万贝于时的人口数量为人。", "上博斯达罗斯于时的人口数量为人。"])
def test_a_population_count_left_as_为人_is_rejected_for_wiki_sentences(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is None


@pytest.mark.parametrize(
    "raw",
    [
        "《金史》指完颜衮“桀惊强悍”，所以海陵王不喜欢他的为人。",  # 为人 as a noun (a person's character)
        "该村的人口数量为三万人。",                              # a stated count: 为 then 三万人, not 为人
    ],
)
def test_a_noun_为人_and_a_stated_count_are_kept(raw):
    assert clean(raw, min_chars=4, max_chars=60, final_mark=True) is not None


def _wiki_records(paragraphs):
    return corpus.build_pool(cv_lines=[], wiki_paragraphs=paragraphs, excluded=set(), shares=SHARES).records


def test_wiki_paragraph_without_a_final_mark_gives_no_records():
    assert _wiki_records(["专家视点：品牌价值相对论"]) == []
    assert [r["text"] for r in _wiki_records(["他说了一句话，然后走了。"])] == ["他说了一句话，然后走了。"]


# ---- no substring overlap between splits -------------------------------------------------

def _core(text: str) -> str:
    import re
    return re.sub(r"[\W_]+", "", corpus.normalize_key(text))


def test_a_sentence_inside_a_paragraph_of_another_split_is_dropped():
    inner = "这是一个很短的句子用来测试重叠的情况。"
    other = inner + "后面又接了一段比较长的内容，让它成为另一个段落。"  # its sentences: split X
    x = corpus.split_of(other, SHARES)
    # a host paragraph in another split that contains the sentence word for word; the split is a hash, so search
    host = next(
        text
        for text in (chr(0x4e00 + i) + "前文很多很多的内容用来拉长这一段，" * 2 + inner + "还有别的内容让它足够长。"
                     for i in range(5000))
        if corpus.split_of(text, SHARES) != x
    )
    texts = [r["text"] for r in _wiki_records([other, host])]
    assert inner not in texts
    assert "后面又接了一段比较长的内容，让它成为另一个段落。" in texts  # its other sentence is not inside anything


def test_no_record_contains_a_record_of_another_split():
    paragraphs = [
        "中国是东亚的一个国家，拥有悠久的历史和灿烂的文化，许多地方都有名胜古迹。这里的人民勤劳勇敢。",
        "中国是东亚的一个国家，拥有悠久的历史和灿烂的文化。北京是它的首都，人口众多。",
        "北京是中国的首都，人口众多，也是重要的政治与文化中心，有许多历史悠久的建筑。",
        "上海是中国最大的城市之一，经济发达，人口密集，是重要的国际金融与航运中心。",
    ]
    records = _wiki_records(paragraphs)
    for a in records:
        for b in records:
            if a["split"] != b["split"] and len(_core(a["text"])) >= 8:
                assert _core(a["text"]) not in _core(b["text"]), (a["text"], b["text"])


# ---- reading files ----------------------------------------------------------------------

def test_read_text_lines_handles_crlf_and_bom(tmp_path):
    path = tmp_path / "cn.txt"
    path.write_bytes("﻿第一句话。\r\n第二句话。\n\r\n".encode("utf-8"))
    assert corpus.read_text_lines(path) == ["第一句话。", "第二句话。"]


# ---- keys, buckets, split ---------------------------------------------------------------

def test_key_ignores_whitespace_width_and_case():
    assert corpus.normalize_key("Ａ 你好，世界 ") == corpus.normalize_key("a你好,世界")


def test_bucket_counts_characters_without_whitespace_and_tags():
    assert corpus.bucket_of("你好。") == "le20"
    assert corpus.bucket_of("你" * 20) == "le20"
    assert corpus.bucket_of("你" * 21) == "21-60"
    assert corpus.bucket_of("你" * 60) == "21-60"
    assert corpus.bucket_of("你" * 61) == "gt60"
    assert corpus.bucket_of("你" * 160) == "gt60"
    assert corpus.bucket_of("你" * 161) is None


def test_split_is_deterministic_and_covers_each_text_once():
    texts = [f"句子编号{i}。" for i in range(3000)]
    first = [corpus.split_of(t, SHARES) for t in texts]
    second = [corpus.split_of(t, SHARES) for t in texts]
    assert first == second
    assert set(first) <= {"eval", "stats", "train"}


def test_split_shares_are_close_to_the_requested_proportions():
    texts = [f"句子编号{i}。" for i in range(20000)]
    counts = {"eval": 0, "stats": 0, "train": 0}
    for t in texts:
        counts[corpus.split_of(t, SHARES)] += 1
    for name, share in SHARES.items():
        assert abs(counts[name] / len(texts) - share) < 0.02


def test_split_depends_only_on_normalized_content():
    assert corpus.split_of("你好，世界。", SHARES) == corpus.split_of(" 你好,世界。 ", SHARES)


# ---- pool ---------------------------------------------------------------------------------

def _seed_root(tmp_path, *, meta=(), hardcase=(), nonpara=()):
    zh = tmp_path / "seed" / "zh"
    zh.mkdir(parents=True)
    # meta.lst: id|prompt text|prompt wav|infer text ; hardcase/non-para use the same 4+ fields
    (zh / "meta.lst").write_text(
        "\n".join(f"u{i}|提示。|prompt-wavs/p{i}.wav|{t}" for i, t in enumerate(meta)) + "\n",
        encoding="utf-8",
    )
    (zh / "hardcase.lst").write_text(
        "\n".join(f"h{i}|提示。|prompt-wavs/p{i}.wav|{t}" for i, t in enumerate(hardcase)) + "\n",
        encoding="utf-8",
    )
    (zh / "non_para_reconstruct_meta.lst").write_text(
        "\n".join(f"n{i}|提示。|prompt-wavs/p{i}.wav|{t}|wavs/n{i}.wav" for i, t in enumerate(nonpara)) + "\n",
        encoding="utf-8",
    )
    return tmp_path / "seed"


def test_seed_tts_texts_from_all_three_zh_lists_are_excluded(tmp_path):
    root = _seed_root(
        tmp_path,
        meta=["这是测试集里的一句话。"],
        hardcase=["这是困难集里的一句话。"],
        nonpara=["这是非并行集里的一句话。"],
    )
    excluded = corpus.load_seed_tts_exclusions(root)
    cv_lines = [
        "这是测试集里的一句话。",
        "这是困难集里的一句话。",
        "这是非并行集里的一句话。",
        "这是一句普通的训练句子。",
    ]
    pool = corpus.build_pool(
        cv_lines=cv_lines, wiki_paragraphs=[], excluded=excluded, shares=SHARES
    )
    kept = {r["text"] for r in pool.records}
    assert kept == {"这是一句普通的训练句子。"}
    assert pool.counts["excluded_eval_text"] == 3


def test_pool_dedupes_on_normalized_key_and_keeps_the_first_occurrence(tmp_path):
    cv_lines = [
        "今天天气很好，我们去散步吧。",
        "今天天气很好,我们去散步吧。 ",  # same key: width of comma and trailing space differ
        "明天下雨，我们在家看书吧。",
    ]
    pool = corpus.build_pool(
        cv_lines=cv_lines, wiki_paragraphs=[], excluded=set(), shares=SHARES
    )
    texts = [r["text"] for r in pool.records]
    assert texts.count("今天天气很好，我们去散步吧。") == 1
    assert len(texts) == 2
    assert pool.counts["duplicate"] == 1


def test_pool_records_bucket_and_split_and_are_sorted(tmp_path):
    lines = [f"这是第{i}句测试用的中文句子。" for i in range(50)]
    pool = corpus.build_pool(cv_lines=lines, wiki_paragraphs=[], excluded=set(), shares=SHARES)
    keys = [r["key"] for r in pool.records]
    assert keys == sorted(keys)
    for r in pool.records:
        assert r["bucket"] == corpus.bucket_of(r["text"])
        assert r["split"] == corpus.split_of(r["text"], SHARES)
        assert r["source"] == "common-voice"


def test_wiki_long_record_needs_61_chars_and_too_short_paragraph_gives_nothing(tmp_path):
    long_para = "中国是东亚的一个国家，拥有悠久的历史和灿烂的文化，人口众多，地域辽阔。" * 2  # 72 chars
    pool = corpus.build_pool(
        cv_lines=["这是一句很短的话。"],
        wiki_paragraphs=[long_para, "太短。"],
        excluded=set(),
        shares=SHARES,
    )
    wiki = [r for r in pool.records if r["source"] == "wikipedia"]
    assert [r["kind"] for r in wiki if r["bucket"] == "gt60"] == ["paragraph"]
    assert all(r["unit"] == corpus.normalize_key(long_para) for r in wiki)  # "太短。" contributes nothing


def test_wiki_paragraph_contributes_a_long_record_and_its_sentences_under_one_unit():
    para = "中国是东亚的一个国家，拥有悠久的历史和灿烂的文化，人口众多，地域辽阔。" * 2  # 72 chars
    pool = corpus.build_pool(cv_lines=[], wiki_paragraphs=[para], excluded=set(), shares=SHARES)
    long_records = [r for r in pool.records if r["bucket"] == "gt60"]
    mid_records = [r for r in pool.records if r["bucket"] != "gt60"]
    assert len(long_records) == 1
    assert mid_records, "the paragraph's sentences should be offered as short or medium records"
    units = {r["unit"] for r in long_records + mid_records}
    assert len(units) == 1  # every record of this paragraph shares one unit: one paragraph, one use
    assert all(r["source"] == "wikipedia" for r in long_records + mid_records)
    assert {r["split"] for r in long_records + mid_records} == {corpus.split_of(para, SHARES)}


def test_cv_sentence_is_its_own_unit():
    pool = corpus.build_pool(
        cv_lines=["这是一句很短的话。"], wiki_paragraphs=[], excluded=set(), shares=SHARES
    )
    assert [r["unit"] for r in pool.records] == [pool.records[0]["key"]]


def test_build_writes_identical_bytes_twice(tmp_path):
    lines = [f"这是第{chr(0x4e00 + i)}句测试用的中文句子，内容各不相同。" for i in range(40)]  # no digits
    out1, out2 = tmp_path / "a", tmp_path / "b"
    for out in (out1, out2):
        pool = corpus.build_pool(cv_lines=lines, wiki_paragraphs=[], excluded=set(), shares=SHARES)
        corpus.write_pool(out / "pool.jsonl", pool)
    assert (out1 / "pool.jsonl").read_bytes() == (out2 / "pool.jsonl").read_bytes()
    first = json.loads((out1 / "pool.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(first) >= {"text", "source", "bucket", "split", "key"}


def test_wiki_parquet_reader_yields_paragraphs(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pa.table({"id": ["1", "2"], "text": ["第一段。\n\n第二段。", "另一篇文章。"]})
    path = tmp_path / "shard.parquet"
    pq.write_table(table, path)
    assert list(corpus.iter_wiki_paragraphs(path)) == ["第一段。", "第二段。", "另一篇文章。"]


def test_sha256_of_local_file_is_recorded(tmp_path):
    path = tmp_path / "cn.txt"
    path.write_bytes("你好。\r\n".encode("utf-8"))
    assert corpus.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_corpus_main_records_the_wiki_commit_and_the_licenses(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    shard = tmp_path / "train-00002-of-00006.parquet"
    pq.write_table(pa.table({"id": ["1"], "text": ["他说了一句话，然后走了。"]}), shard)
    cv = tmp_path / "cv"
    cv.mkdir()
    (cv / "cn.txt").write_text("我想去北京看看长城\n", encoding="utf-8")
    (cv / "sentence-collector.txt").write_text("", encoding="utf-8")
    seed = tmp_path / "seed" / "zh"
    seed.mkdir(parents=True)
    for name in corpus.SEED_TTS_LISTS:
        (seed / name).write_text("u|提示|p.wav|这是测试集里的一句话。\n", encoding="utf-8")
    out = tmp_path / "out"
    commit = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
    rc = corpus.main(["--cv-dir", str(cv), "--wiki-parquet", str(shard), "--seed-tts-root", str(tmp_path / "seed"),
                      "--out", str(out), "--wiki-hf-commit", commit])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["wikipedia"]["hf_commit"] == commit
    assert manifest["sources"]["wikipedia"]["license"] == "CC BY-SA 4.0"
    assert manifest["sources"]["common-voice"]["license"].startswith("CC0")

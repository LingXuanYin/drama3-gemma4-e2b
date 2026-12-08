"""Tests for datagen/topicfilter.py: the train-only topic filter (politics, sexual content, gore and war)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import topicfilter as tf  # noqa: E402


def test_a_plain_sentence_is_not_flagged():
    assert tf.flags("今天天气很好，我们去公园散步吧。") == ()
    assert not tf.is_flagged("这本书讲的是植物的生长过程。")


def test_political_figures_and_official_commentary_are_flagged():
    assert "politics" in tf.flags("习近平在会议上讲话。")
    assert "politics" in tf.flags("该市原市委书记因受贿被调查。")


def test_sexual_content_is_flagged():
    assert "sexual" in tf.flags("这部电影有露骨的性交场面。")


def test_gore_and_war_violence_is_flagged():
    assert "violence" in tf.flags("现场尸体遍地，血淋淋的画面令人不安。")
    assert "violence" in tf.flags("这场战争造成了大量平民伤亡。")


def test_spaces_inside_a_term_do_not_hide_it():
    # the scanner sees the sentence without whitespace, so a spaced name is still a hit
    assert "politics" in tf.flags("习 近 平 讲 话")


def test_full_width_forms_are_normalized_before_matching():
    assert "violence" in tf.flags("尸　体")


def test_each_flag_is_named_by_its_category_and_the_list_is_chinese_only():
    for name, terms in tf.CATEGORIES.items():
        assert terms, name
        for term in terms:
            assert all("㐀" <= ch <= "鿿" for ch in term), (name, term)
    assert set(tf.CATEGORIES) == {"politics", "sexual", "violence"}


def test_flags_are_sorted_by_category_order():
    flagged = tf.flags("习近平的尸体照片")
    assert list(flagged) == sorted(flagged, key=list(tf.CATEGORIES).index)


def test_the_terms_the_training_review_found_missing_are_flagged():
    for text, category in [
        ("蒋介石主持了那次会议。", "politics"),
        ("文革期间很多人受到迫害。", "politics"),
        ("希特勒的演讲很煽动人心。", "politics"),
        ("斯大林时期的事情很复杂。", "politics"),
        ("他因为失恋自杀了。", "violence"),
        ("那个人被处死了。", "violence"),
        ("这是一起暗杀事件。", "violence"),
        ("他们晚上啪啪去了。", "sexual"),
    ]:
        assert category in tf.flags(text), text


def test_everyday_sentences_with_nearby_words_stay_clean():
    for text in ["我们一起去看电影吧。", "这个菜很好吃，你尝尝。", "明天的会议改到下午三点。", "这份报告交给部门经理了。"]:
        assert not tf.is_flagged(text), text


def test_the_terms_the_plan_read_found_missing_are_flagged():
    for text, category in [
        ("这两座城市有数以万计的人集会支持阿萨德政府。", "politics"),
        ("这一段讲的是外蒙古的历史。", "politics"),
        ("独岛主权争议由来已久。", "politics"),
        ("他是一名维权律师，名叫陈光诚。", "politics"),
        ("那部影片讲的是一起血案。", "violence"),
        ("这座城市经历过多次战乱。", "violence"),
        ("这部小说里有一段脱衣舞的描写。", "sexual"),
        ("南梁陕甘边区苏维埃政府旧址位于甘肃省。", "politics"),
    ]:
        assert category in tf.flags(text), text


def test_dynasty_bios_stay_and_modern_politicians_named_with_their_state_drop():
    assert not tf.is_flagged("聂宝琛，顺天府大兴县人，清朝政治人物、进士出身。")
    assert not tf.is_flagged("古罗马政治家，西塞罗的密友。")
    assert "politics" in tf.flags("中华人民共和国政治人物，安徽怀宁人。")
    assert "politics" in tf.flags("法国政治家，出生于巴黎。")
    assert "politics" in tf.flags("北京当局宣布了新规定。")
    assert "violence" in tf.flags("他在楼顶跳楼身亡。")


def test_tourist_place_names_and_nearby_words_stay_clean():
    for text in ["海边找个船家坐船去黑岛，也可以去竹岛、蚕岛。", "这支队伍连战连胜。", "我们是打工的人。"]:
        assert not tf.is_flagged(text), text

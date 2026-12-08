"""d3eval.minimax_cer：OmniVoice 的 zh 归一化、合并汇总、运行目录打分。全部用固定字符串和桩转写器，不跑 Paraformer。"""

from __future__ import annotations

import json

import pytest

from d3eval import minimax_cer as mc
from d3eval.runfiles import RunDir
from tests.support import make_empty_wav_bytes, make_wav_bytes


@pytest.mark.parametrize(
    "text, expected",
    [
        ("你好，世界！", "你 好 世 界"),
        ("漢字", "汉 字"),  # zhconv 转 zh-cn（官方两边都转）
        ("ABC 你好", "a b c 你 好"),  # 小写，空格去掉再按字切
        ("１２ 你", "1 2 你"),  # NFKC：全角数字变半角，数字保留
        ("你(3)好", "你 好"),  # 含数字的括号整段删
        ("我’你", "我 ' 你"),  # 右单引号映射成 ASCII 撇号，撇号保留
        ("[laughs]你好", "l a u g h s 你 好"),  # 标签不剥：方括号是标点，字母计入（官方行为）
        ("你-好", "你 - 好"),  # 连字符不在官方标点表里，作为字符保留
        ("你·好", "你 好"),  # 中点在标点表里
        ("a\u200bb", "a b"),  # 零宽空格整段删
        ("", ""),
    ],
)
def test_omnivoice_zh_normalisation_examples(text, expected):
    assert mc.normalize_omnivoice_zh(text) == expected


def test_punctuation_table_is_read_like_upstream():
    # 官方 punctuations.lst 每行的第一段（不 strip）进入字符类；这里只确认文件已就位且被读到
    assert mc.PUNCT_LST.is_file()
    assert "\\u" not in mc.PUNCT_LST.read_text(encoding="utf-8")
    assert mc._PUNC_RE.search("，") and mc._PUNC_RE.search("%")


def test_reference_and_hypothesis_are_normalised_the_same_way():
    # 参考文本里的繁体也会被转（cer.py 的 normalize_reference 不转，这是两套协议的差别）
    assert mc.score_text("汉字", "漢字")["cer"] == 0.0


def test_pooled_cer_is_total_errors_over_total_characters_not_the_item_mean():
    rows = [mc.score_text("你好世界", "你好世界"), mc.score_text("", "你好")]
    assert rows[0]["ref_len"] == 4 and rows[1]["ref_len"] == 2
    assert rows[1]["del"] == 2 and rows[1]["cer"] == 1.0
    assert mc.pooled_cer_pct(rows) == round(2 / 6 * 100, 3)  # 33.333
    assert mc.mean_item_cer_pct(rows) == 50.0  # 诊断值，不是主数字


def test_insertions_count_and_can_push_an_item_above_one():
    row = mc.score_text("你好很好", "你好")
    assert row["ins"] == 2 and row["cer"] == 1.0


def test_empty_reference_cannot_be_scored():
    with pytest.raises(ValueError, match="empty reference"):
        mc.score_text("你好", "，。")


def test_pooled_is_none_without_words():
    assert mc.pooled_cer_pct([]) is None
    assert mc.mean_item_cer_pct([]) is None


def _make_run(tmp_path):
    run = tmp_path / "run"
    rd = RunDir(run)
    rows = []
    for number, text in ((1, "你好世界"), (2, "你好"), (3, "再见")):
        rows.append({
            "id": f"minimax-zh-{number:03d}",
            "text": text,
            "references": [{"audio_path": "D:/ref.mp3", "text": "参考"}],
            "previous_takes": [],
            "sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None},
            "meta": {"dataset": "minimax-zh", "ability": "voice_cloning", "cer_text": text},
        })
    rd.append_requests(rows)
    # 001：有声；002：0 帧，按空音频处理；003：生成失败，不打分
    rd.write_wav("minimax-zh-001", make_wav_bytes(1, n_samples=16000))
    rd.append_result({"id": "minimax-zh-001", "status": "ok", "wav": "wavs/minimax-zh-001.wav"})
    rd.write_wav("minimax-zh-002", make_empty_wav_bytes())
    rd.append_result({"id": "minimax-zh-002", "status": "ok", "wav": "wavs/minimax-zh-002.wav"})
    rd.append_result({"id": "minimax-zh-003", "status": "error", "wav": None, "error_kind": "server_or_unknown"})
    return run


def test_run_dir_is_scored_with_empty_audio_as_deletions_and_failures_not_scored(tmp_path):
    run = _make_run(tmp_path)
    seen: list[list[str]] = []

    def transcribe(wavs):
        seen.append([wav.stem for wav in wavs])
        return {"minimax-zh-001": {"text": "你好世界"}}

    summary = mc.score_run(run, transcribe)

    assert seen == [["minimax-zh-001"]]  # 空音频和失败的条目都没有送进转写器
    assert summary["protocol"] == "omnivoice-minimax-zh"
    assert summary["n_total"] == 3 and summary["n_scored"] == 2 and summary["n_not_scored"] == 1
    assert summary["not_scored_ids"] == ["minimax-zh-003"]
    assert summary["n_empty_audio"] == 1
    assert summary["comparable_to_table6"] is False
    assert summary["cer_pooled_pct"] == round(2 / 6 * 100, 3)  # 001 全对（4 字），002 空识别（2 字全删）
    assert summary["cer_item_mean_pct"] == 50.0
    assert (summary["sub"], summary["del"], summary["ins"], summary["ref_chars"]) == (0, 2, 0, 6)

    rows = [json.loads(line) for line in (run / mc.SCORES_JSONL).read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == ["minimax-zh-001", "minimax-zh-002"]
    assert rows[1]["empty_audio"] is True and rows[1]["hyp_text"] == ""
    assert json.loads((run / mc.SUMMARY_JSON).read_text(encoding="utf-8")) == summary
    assert not (run / "summary.json").exists()  # 不写 score.py 的文件


def test_a_failure_in_recognition_leaves_no_summary_behind(tmp_path):
    run = _make_run(tmp_path)
    (run / mc.SUMMARY_JSON).write_text("{\"stale\": true}", encoding="utf-8")

    def broken(wavs):
        raise RuntimeError("paraformer died")

    with pytest.raises(RuntimeError):
        mc.score_run(run, broken)
    assert not (run / mc.SUMMARY_JSON).exists()


def test_a_run_of_another_dataset_is_refused(tmp_path):
    run = _make_run(tmp_path)
    with pytest.raises(ValueError, match="expected 'test-zh'"):
        mc.score_run(run, lambda wavs: {}, dataset="test-zh")

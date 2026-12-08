"""CER 打分：归一化和逐条计数要和官方 run_wer.py 的 process_one 同输入同输出。

官方的 punctuation_all 和 process_one 直接从官方仓库抽出来执行（不拷贝）。compute_measures 换成
记录参数的壳，这样归一化后的 ref/hyp 字符串也能和我们的对上，不只是 WER 数字。官方仓库不在就跳过。

另外两条是我们自己的规则（官方没有）：参考里的多角色标签 <|...|> 和 point tag [...] 先去掉；空音频按
识别结果为空记全删，读不出的音频直接拒绝、不交给识别器。
"""

from __future__ import annotations

import ast
import os
import string
import sys
import types
from pathlib import Path

import pytest
from jiwer import compute_measures as real_compute_measures
from zhon.hanzi import punctuation as zhon_punctuation

from d3eval import pins
from d3eval.audio import UnreadableAudio
from d3eval.cer import CerScorer, edit_counts, load_paraformer, normalize_reference, normalize_zh, strip_point_tags
from d3eval.paths import layout
from tests.support import make_empty_wav_bytes, make_wav_bytes

OFFICIAL_RUN_WER = layout().official_dir / "run_wer.py"
needs_official = pytest.mark.skipif(
    not OFFICIAL_RUN_WER.is_file(), reason=f"official run_wer.py not found: {OFFICIAL_RUN_WER}"
)


def load_official_process_one():
    """抽出官方的 punctuation_all 和 process_one，原样执行；返回 (process_one, 记录的 compute_measures 调用)。"""
    tree = ast.parse(OFFICIAL_RUN_WER.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "process_one")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "punctuation_all" for t in node.targets)
        )
    ]
    assert len(nodes) == 2, "official run_wer.py layout changed; re-derive the oracle"
    code = compile(
        ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
        str(OFFICIAL_RUN_WER),
        "exec",
    )
    seen: list[tuple[str, str]] = []

    def recording_compute_measures(truth, hypothesis):
        seen.append((truth, hypothesis))
        return real_compute_measures(truth, hypothesis)

    namespace = {
        "punctuation": zhon_punctuation,
        "string": string,
        "compute_measures": recording_compute_measures,
        "lang": "zh",  # run_wer.py reads this from argv[3]
    }
    exec(code, namespace)
    return namespace["process_one"], seen


# (参考文本, 识别结果)：识别结果已经过 zhconv（官方在 process_one 之前做）
ORACLE_PAIRS = [
    # paraformer 原始输出的样子：字间带空格（smoke 里 10002287-00000095 就是这样）
    (
        "简单地说，这相当于惠普把消费领域市场拱手相让了。",
        "简 单 的 说 这 相 当 于 惠 普 把 消 费 领 域 市 场 拱 手 相 让 了",
    ),
    ("你好，世界！", "你好世界"),
    ("电脑的价格是3000元。", "电脑的价格是三千元"),
    ("“引号”和‘单引号’、全角：？", "引号和单引号全角"),
    ("It's a test, OK?", "it's a test ok"),  # 撇号保留；英文在 zh 分支里也是逐字
    ("don't stop  now", "dont stop now"),  # 参考里的双空格只替换一次
    ("a-b_c（括号）", "a b c"),
    ("你好世界", "你 好 世 界。"),
    ("电 脑", "电    脑"),  # 识别结果里三个空格
    ("電腦", "电脑"),  # 参考是繁体，不转换；识别结果已经转成简体
    ("你好", ""),  # 识别结果为空：全删
]


@needs_official
@pytest.mark.parametrize("ref, hyp", ORACLE_PAIRS)
def test_normalization_and_counts_match_official_process_one(ref, hyp):
    process_one, seen = load_official_process_one()
    _raw_truth, _raw_hypo, official_wer, _subs, _dele, _inse = process_one(hyp, ref)
    truth_norm, hyp_norm = seen[-1]
    assert normalize_zh(ref) == truth_norm
    assert normalize_zh(hyp) == hyp_norm
    assert edit_counts(normalize_zh(ref), normalize_zh(hyp)).cer == official_wer


def test_zh_normalization_examples():
    assert normalize_zh("你好，世界！") == "你 好 世 界"
    assert normalize_zh("it's") == "i t ' s"  # 撇号不去掉
    assert normalize_zh("。") == ""


def test_empty_hypothesis_is_all_deletions():
    expected = (0, 2, 0, 2, 1.0)  # sub, del, ins, ref_len, cer
    for hyp in ["", "。"]:  # 标点去掉以后也是空
        counts = edit_counts(normalize_zh("你好"), normalize_zh(hyp))
        assert (counts.sub, counts.dele, counts.ins, counts.ref_len, counts.cer) == expected


def test_empty_reference_cannot_be_scored():
    with pytest.raises(ValueError):
        edit_counts(normalize_zh("。"), normalize_zh("你好"))


def test_row_has_normalized_texts_counts_and_passes_timestamps_through(tmp_path):
    stamps = [[0, 120], [120, 300]]
    wav = tmp_path / "gen.wav"
    wav.write_bytes(make_wav_bytes(tag=3))
    scorer = CerScorer(
        transcribe=lambda path: [{"key": "u1", "text": "電腦 你號。", "timestamp": stamps}]
    )
    row = scorer.score(wav, "电脑你好")
    assert row["hyp_text"] == "电脑 你号。"  # zhconv 只作用于识别结果，标点保留在原始转写里
    assert row["ref_norm"] == normalize_zh("电脑你好")
    assert row["hyp_norm"] == normalize_zh("电脑 你号。")
    assert (row["sub"], row["del"], row["ins"], row["ref_len"]) == (1, 0, 0, 4)
    assert row["cer"] == pytest.approx(0.25)
    assert row["timestamps"] == stamps
    assert row["empty_audio"] is False


def test_missing_timestamp_is_none_and_empty_transcription_is_all_deletions(tmp_path):
    wav = tmp_path / "gen.wav"
    wav.write_bytes(make_wav_bytes(tag=3))
    no_result = CerScorer(transcribe=lambda path: [])
    blank_text = CerScorer(transcribe=lambda path: [{"key": "u1", "text": ""}])
    for scorer in (no_result, blank_text):
        row = scorer.score(wav, "你好")
        assert row["hyp_text"] == ""
        assert (row["sub"], row["del"], row["ins"], row["ref_len"]) == (0, 2, 0, 2)
        assert row["cer"] == 1.0
        assert row["timestamps"] is None


def test_point_tags_are_removed_before_normalization():
    assert strip_point_tags("<|speaker:1|>你好[laughs]世界[long pause]。") == "你好世界。"
    assert normalize_reference("<|speaker:1|>你好[laughs]世界") == normalize_zh("你好世界")


def test_parentheses_content_is_kept_as_speech():
    # 圆括号里的内容是要念的：官方归一化只去掉括号本身，内容保留
    assert normalize_reference("你好(笑)世界") == "你 好 笑 世 界"


def test_tag_letters_are_not_counted_against_a_correct_hypothesis(tmp_path):
    wav = tmp_path / "gen.wav"
    wav.write_bytes(make_wav_bytes(tag=3))
    row = CerScorer(transcribe=lambda path: [{"text": "你好"}]).score(wav, "[laughs]你好")
    assert row["ref_norm"] == normalize_zh("你好")
    assert (row["sub"], row["del"], row["ins"], row["cer"]) == (0, 0, 0, 0.0)


@pytest.mark.parametrize(
    "clip",
    [make_empty_wav_bytes(), make_wav_bytes(tag=1, n_samples=1200, sample_rate=24000)],  # 0 frames; 50 ms
    ids=["zero-frames", "shorter-than-minimum"],
)
def test_empty_or_too_short_audio_is_all_deletions_without_asking_the_recognizer(tmp_path, clip):
    wav = tmp_path / "empty.wav"
    wav.write_bytes(clip)

    def recognizer(path):
        raise RuntimeError("funasr raises on a 0-frame input")  # what the real model does with empty audio

    row = CerScorer(transcribe=recognizer).score(wav, "你好")
    assert row["empty_audio"] is True
    assert row["hyp_text"] == ""
    assert (row["sub"], row["del"], row["ins"], row["ref_len"]) == (0, 2, 0, 2)
    assert row["cer"] == 1.0
    assert row["timestamps"] is None


def test_unreadable_audio_is_refused_before_recognition(tmp_path):
    wav = tmp_path / "bad.wav"
    wav.write_bytes(b"not audio")
    calls: list[Path] = []
    with pytest.raises(UnreadableAudio):
        CerScorer(transcribe=lambda path: calls.append(path) or []).score(wav, "你好")
    assert calls == []


# 加载 paraformer：funasr 不许去查版本；缓存在 数据盘上（单独调用也一样）；加载后核对钉住的快照


def install_fake_funasr(monkeypatch, weights_on: str = "cpu") -> list[dict]:
    """记下 AutoModel 收到的参数。generate 不会被调用。weights_on：模型参数所在的设备类型（funasr 把 torch 模块挂在 .model 上）。"""
    seen: list[dict] = []

    class TorchModule:
        def parameters(self):
            yield types.SimpleNamespace(device=types.SimpleNamespace(type=weights_on))

    class AutoModel:
        def __init__(self, **kwargs):
            seen.append(kwargs)
            self.model = TorchModule()

        def generate(self, **kwargs):
            return []

    module = types.ModuleType("funasr")
    module.AutoModel = AutoModel
    monkeypatch.setitem(sys.modules, "funasr", module)
    return seen


def test_load_paraformer_disables_update_and_sets_its_own_cache_and_direct_env(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))  # restored after the test
    os.environ.pop("MODELSCOPE_CACHE", None)
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
    seen = install_fake_funasr(monkeypatch)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    monkeypatch.setattr(pins, "paraformer_snapshot_dir", lambda cache: snapshot)
    monkeypatch.setattr(pins, "paraformer_problems", lambda found: [])

    load_paraformer("cpu", 4, log=lambda _: None)

    # 钉住的快照已经在本地：按目录加载。按别名加载会先联网到 modelscope.cn（断网即失败，卡住时没有超时）
    assert seen == [{"model": str(snapshot), "device": "cpu", "ncpu": 4, "disable_update": True}]
    assert os.environ["MODELSCOPE_CACHE"] == str(layout().modelscope_cache)
    # funasr and ModelScope also write under the home directory, so HOME and USERPROFILE must be on D: too
    home = layout().sim_env()
    assert os.environ["HOME"] == home["HOME"] and os.environ["USERPROFILE"] == home["USERPROFILE"]
    assert "HTTPS_PROXY" not in os.environ and os.environ["NO_PROXY"] == "*"


def test_load_paraformer_refuses_a_snapshot_that_is_not_the_pinned_one(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    install_fake_funasr(monkeypatch)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.pt").write_bytes(b"not the pinned weights")
    monkeypatch.setattr(pins, "paraformer_snapshot_dir", lambda cache: snapshot)

    with pytest.raises(RuntimeError, match="model.pt"):
        load_paraformer("cpu", 4, log=lambda _: None)


def test_load_paraformer_refuses_when_no_snapshot_was_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    seen = install_fake_funasr(monkeypatch)
    monkeypatch.setattr(pins, "paraformer_snapshot_dir", lambda cache: tmp_path / "missing")

    with pytest.raises(RuntimeError, match="no snapshot"):
        load_paraformer("cpu", 4, log=lambda _: None)
    assert seen[0]["model"] == "paraformer-zh"  # 本地没有：按别名走首次下载


def test_load_paraformer_on_cuda_refuses_weights_that_stayed_on_the_cpu(monkeypatch):
    from d3eval.gpu_errors import GpuError

    monkeypatch.setattr(os, "environ", dict(os.environ))
    install_fake_funasr(monkeypatch, weights_on="cpu")  # 说是 cuda，权重却在 CPU 上：不许当作在卡上跑
    with pytest.raises(GpuError, match="not cuda"):
        load_paraformer("cuda", 4, log=lambda _: None)


def test_load_paraformer_on_cuda_goes_on_when_the_weights_are_on_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    seen = install_fake_funasr(monkeypatch, weights_on="cuda")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    monkeypatch.setattr(pins, "paraformer_snapshot_dir", lambda cache: snapshot)
    monkeypatch.setattr(pins, "paraformer_problems", lambda found: [])
    load_paraformer("cuda", 4, log=lambda _: None)
    assert seen[0]["device"] == "cuda"

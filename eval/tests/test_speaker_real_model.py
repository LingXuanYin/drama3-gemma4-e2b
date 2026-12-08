"""说话人检查的真模型端到端自检（CPU）：真人录音拼成两角色对话 → paraformer（和打分端同一个 load_paraformer）出时间戳
→ 官方 ECAPA-WavLM 出 embedding → 分析。干净的对话角色应当归对；两个角色是同一个人（角色 1 的参考却是别人）应当归错。
模型、官方仓库或录音不在时跳过，并写明原因。约一分钟（两个模型加载）。
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from d3eval.badcase.transcript import _is_pure_chinese
from d3eval.cer import load_paraformer
from d3eval.paths import layout
from d3eval.sim import load_official_model, speaker_verification_dir
from d3eval.speaker.analysis import analyze_speaker

GAP = np.zeros(int(0.3 * 24000), dtype=np.float32)


def _two_speakers(lay):
    """meta.lst 里：一个说话人的两句（纯中文），和另一个说话人的一句。"""
    by_spk: dict[str, list[tuple[str, str, str]]] = {}
    for line in (lay.testset_dir / "zh" / "meta.lst").read_text(encoding="utf-8").splitlines():
        utt, _prompt_text, prompt_rel, text = line.split("|")
        if not _is_pure_chinese(text):
            continue
        by_spk.setdefault(utt.split("-")[0], []).append((utt, text, prompt_rel))
    pairs = [(spk, rows) for spk, rows in by_spk.items() if len(rows) >= 2]
    spk, rows = pairs[0]
    other = next(rows2 for spk2, rows2 in by_spk.items() if spk2 != spk)
    return (spk, rows[0], rows[1]), (other[0][0].split("-")[0], other[0])


@pytest.fixture(scope="module")
def models():
    lay = layout()
    if not lay.sim_ckpt.is_file() or not speaker_verification_dir(lay).is_dir():
        pytest.skip(f"SIM 模型或官方仓库不在：{lay.sim_ckpt}")
    if not (lay.testset_dir / "zh" / "wavs").is_dir():
        pytest.skip("没有真人录音（seed-tts-eval zh）")
    embedder = load_official_model(lay, device="cpu", threads=8, log=lambda _msg: None)
    asr = load_paraformer("cpu", 8, log=lambda _msg: None, lay=lay)
    return lay, embedder, asr


def _dialogue(tmp_path, lay, asr, parts, roles_refs):
    """parts：[(角色号, utt, 文字)]；roles_refs：[(角色号, prompt 相对路径)]。返回 (wav, 带标签的目标文字, 打分行, 参考)。
    打分行是 CerScorer.score 的整条结果（和 scores/cer.jsonl 的行一样带 hyp_norm 和时间戳）。"""
    wavs = lay.testset_dir / "zh" / "wavs"
    pieces, text_parts = [], []
    for index, (role, utt, text) in enumerate(parts):
        x, _sr = sf.read(str(wavs / f"{utt}.wav"), dtype="float32")
        if index:
            pieces.append(GAP)
        pieces.append(x)
        text_parts.append(f"<|speaker:{role}|>{text}")
    wav = tmp_path / "dialogue.wav"
    sf.write(str(wav), np.concatenate(pieces), 24000, subtype="FLOAT")
    target = "".join(text_parts)
    cer_text = "".join(text for _, _, text in parts)
    row = asr.score(wav, ref_text=cer_text)
    refs = [
        {"audio_path": str(lay.testset_dir / "zh" / prompt_rel), "text": f"<|speaker:{role}|> 参考"}
        for role, prompt_rel in roles_refs
    ]
    return wav, target, row, refs


def test_two_real_speakers_are_attributed_to_their_own_references(tmp_path, models):
    lay, embedder, asr = models
    (spk, first, second), (other, other_row) = _two_speakers(lay)
    parts = [(0, first[0], first[1]), (1, other_row[0], other_row[1])]
    wav, target, row, refs = _dialogue(tmp_path, lay, asr, parts, [(0, first[2]), (1, other_row[2])])
    out = analyze_speaker(wav, text=target, references=refs, asr=row, embedder=embedder)
    assert out["incomplete"] == [], out["incomplete"]
    assert out["scores"]["spk_units_correct"] == out["scores"]["spk_units_n"] == 2
    assert out["scores"]["spk_seg_margin"] < 0


def test_the_same_person_in_both_roles_is_reported_as_misattribution(tmp_path, models):
    lay, embedder, asr = models
    (spk, first, second), (other, other_row) = _two_speakers(lay)
    parts = [(0, first[0], first[1]), (1, second[0], second[1])]  # 两个角色都是 spk
    wav, target, row, refs = _dialogue(tmp_path, lay, asr, parts, [(0, first[2]), (1, other_row[2])])
    out = analyze_speaker(wav, text=target, references=refs, asr=row, embedder=embedder)
    assert out["incomplete"] == [], out["incomplete"]
    assert out["scores"]["spk_seg_margin"] > 0
    assert out["scores"]["spk_units_correct"] == 1

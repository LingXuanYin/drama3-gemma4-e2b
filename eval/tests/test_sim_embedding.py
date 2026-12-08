"""SIM 的 embedding 入口和官方 verification() 给出同一个 cosine（真模型，CPU）。

分段和拼接要先取 embedding 再算 cosine；这条测试是「与官方零偏差」的依据：同一对音频，两条路径的值相差在 1e-5 以内。
模型或真人录音不在时跳过，并写明原因。
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from d3eval.paths import layout
from d3eval.sim import OfficialSim, load_official_model, speaker_verification_dir

PAIRS = (
    # 两条真人录音（24 kHz，需要重采样），一对同说话人的 gt、一对不同说话人的 gt
    ("00000309-00000009.wav", "00000309-00000039.wav"),
    ("00000309-00000009.wav", "00004501-00000029.wav"),
)


@pytest.fixture(scope="module")
def official():
    lay = layout()
    if not lay.sim_ckpt.is_file() or not speaker_verification_dir(lay).is_dir():
        pytest.skip(f"SIM 模型或官方仓库不在：{lay.sim_ckpt}")
    wavs = lay.testset_dir / "zh" / "wavs"
    if not (wavs / PAIRS[0][0]).is_file():
        pytest.skip(f"没有真人录音 {wavs}（干净参照在 O 盘 seed-tts-eval）")
    return load_official_model(lay, device="cpu", threads=8, log=lambda _msg: None)


@pytest.mark.parametrize("left, right", PAIRS)
def test_embedding_cosine_matches_official_verification(official: OfficialSim, left, right):
    wavs = layout().testset_dir / "zh" / "wavs"
    a, b = wavs / left, wavs / right
    expected = official.verification_similarity(a, b)
    x_a, sr_a = sf.read(a, dtype="float32")
    x_b, sr_b = sf.read(b, dtype="float32")
    got = OfficialSim.cosine(official.embed(x_a, sr_a), official.embed(x_b, sr_b))
    assert abs(got - expected) < 1e-5, (got, expected)


def test_embedding_is_a_fixed_vector_for_the_same_audio(official: OfficialSim):
    wavs = layout().testset_dir / "zh" / "wavs"
    x, sr = sf.read(wavs / PAIRS[0][0], dtype="float32")
    first, second = official.embed(x, sr), official.embed(x, sr)
    assert first.shape == second.shape and first.ndim == 1
    assert np.allclose(first, second)
    assert abs(OfficialSim.cosine(first, first) - 1.0) < 1e-9


def test_cached_sim_equals_official_verification_with_a_repeated_prompt(official: OfficialSim):
    from d3eval.sim import CachedSim

    wavs = layout().testset_dir / "zh" / "wavs"
    pairs = [(wavs / a, wavs / b) for a, b in PAIRS] + [(wavs / PAIRS[1][1], wavs / PAIRS[0][1])]
    expected = [official.verification_similarity(g, p) for g, p in pairs]
    cached = CachedSim(official, workers=2, lookahead=2)
    cached.prefetch(pairs)
    try:
        got = [cached.score(g, p) for g, p in pairs]
    finally:
        cached.close()
    assert got == pytest.approx(expected, abs=1e-6)

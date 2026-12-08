"""SIM 打分：生成音频对 prompt 音频的 cosine；s3prl 的 torch.hub 重定向只动 s3prl 那一个调用。

官方 verification() 的两路音频不对称（wav1 取第一声道，wav2 取第 0 行），所以顺序不能换：生成音频在前。
空音频和读不出的音频不交给模型（官方代码遇到它们会直接出错）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from d3eval.audio import EmptyAudio, UnreadableAudio
from d3eval.paths import layout
from d3eval.s3prl_hub import use_local_s3prl_hub
from d3eval.sim import SimScorer
from tests.support import make_empty_wav_bytes, make_wav_bytes


def test_sim_compares_generated_audio_to_prompt_in_that_order(tmp_path):
    gen = tmp_path / "gen.wav"
    prompt = tmp_path / "prompt.wav"
    gen.write_bytes(make_wav_bytes(tag=1))
    prompt.write_bytes(make_wav_bytes(tag=2))
    calls = []

    def similarity(gen_path: Path, prompt_path: Path) -> float:
        calls.append((gen_path, prompt_path))
        return 0.5

    assert SimScorer(similarity=similarity).score(gen, prompt) == 0.5
    assert calls == [(gen, prompt)]


def test_sim_refuses_empty_or_unreadable_audio_without_computing(tmp_path):
    prompt = tmp_path / "prompt.wav"
    prompt.write_bytes(make_wav_bytes(tag=2))
    empty = tmp_path / "empty.wav"
    empty.write_bytes(make_empty_wav_bytes())
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"junk")
    calls = []
    scorer = SimScorer(similarity=lambda gen_path, prompt_path: calls.append(gen_path) or 0.5)

    with pytest.raises(EmptyAudio):
        scorer.score(empty, prompt)
    with pytest.raises(UnreadableAudio):
        scorer.score(bad, prompt)
    with pytest.raises(EmptyAudio):
        scorer.score(prompt, empty)  # an empty prompt cannot be compared either
    assert calls == []


def test_sim_refuses_a_clip_shorter_than_the_minimum_without_computing(tmp_path):
    prompt = tmp_path / "prompt.wav"
    prompt.write_bytes(make_wav_bytes(tag=2))
    short = tmp_path / "short.wav"
    short.write_bytes(make_wav_bytes(tag=1, n_samples=960, sample_rate=24000))  # 40 ms: WavLM's convolutions fail here
    calls = []
    scorer = SimScorer(similarity=lambda gen_path, prompt_path: calls.append(gen_path) or 0.5)
    with pytest.raises(EmptyAudio):
        scorer.score(short, prompt)
    assert calls == []


def test_s3prl_hub_redirect_touches_only_the_s3prl_call(monkeypatch):
    hub = pytest.importorskip("torch.hub")
    calls = []

    def fake_load(repo_or_dir, model, *args, **kwargs):
        calls.append((repo_or_dir, model, kwargs))
        return "loaded"

    monkeypatch.setattr(hub, "load", fake_load)  # restored by monkeypatch at teardown
    lay = layout()

    use_local_s3prl_hub(lay)
    use_local_s3prl_hub(lay)  # idempotent: the second call must not wrap the first again

    assert hub.load("s3prl/s3prl", "wavlm_large") == "loaded"
    assert hub.load("other/repo", "x", source="github") == "loaded"
    assert calls == [
        (str(lay.torch_hub_dir / "s3prl_s3prl_main"), "wavlm_large", {"source": "local"}),
        ("other/repo", "x", {"source": "github"}),
    ]

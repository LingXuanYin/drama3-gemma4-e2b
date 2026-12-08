"""UTMOS 打分：喂给 utmos.jit 的是单声道、16 kHz、int16、形状 (1, T)；分数是模型输出的均值。

模型用假的 predictor 替代（测输入契约和返回值，不加载权重）。
"""

from __future__ import annotations

import io
import wave

import pytest

from d3eval.audio import EmptyAudio
from d3eval.utmos import UtmosScorer
from tests.support import make_empty_wav_bytes, make_wav_bytes


def write_stereo_wav(path, sample_rate: int, seconds: float) -> None:
    n = int(sample_rate * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x40\x00\xc0" * n)  # per frame: L = +0.5, R = -0.5 of full scale
    path.write_bytes(buf.getvalue())


def test_retarget_moves_hardcoded_cuda_device_to_cpu(tmp_path):
    # balacoon's utmos.jit pins torch.device("cuda:0") in its code; the retargeted copy must run on CPU.
    torch = pytest.importorskip("torch")
    from d3eval.utmos import retarget_jit_to_cpu

    class Pinned(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.device("cuda:0")).mean()

    src = tmp_path / "pinned.jit"
    torch.jit.save(torch.jit.script(Pinned()), str(src))
    dst = tmp_path / "pinned.cpu.jit"

    assert retarget_jit_to_cpu(src, dst) >= 1
    out = torch.jit.load(str(dst), map_location="cpu")(torch.ones(4))
    assert out.device.type == "cpu"
    assert float(out) == pytest.approx(1.0)


def test_utmos_input_is_mono_16k_int16_and_score_is_mean_of_output(tmp_path):
    torch = pytest.importorskip("torch")
    wav = tmp_path / "gen.wav"
    write_stereo_wav(wav, sample_rate=24000, seconds=0.5)
    seen = {}

    def predictor(x):
        seen["x"] = x
        return torch.tensor([3.0, 4.0])

    scorer = UtmosScorer(predictor=predictor, device="cpu")
    assert scorer.score(wav) == pytest.approx(3.5)

    x = seen["x"]
    assert x.dtype == torch.int16
    assert x.shape[0] == 1
    assert abs(x.shape[1] - 8000) <= 2  # 0.5 s at 16 kHz, resampler may be off by a sample


def test_utmos_refuses_empty_audio_before_the_model_sees_it(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(make_empty_wav_bytes())

    def predictor(x):
        raise AssertionError("the predictor must not see empty audio")

    with pytest.raises(EmptyAudio):
        UtmosScorer(predictor=predictor, device="cpu").score(empty)


def test_utmos_refuses_a_clip_shorter_than_the_minimum(tmp_path):
    short = tmp_path / "short.wav"
    short.write_bytes(make_wav_bytes(tag=1, n_samples=480, sample_rate=24000))  # 20 ms: UTMOS fails here

    def predictor(x):
        raise AssertionError("the predictor must not see a clip shorter than the minimum")

    with pytest.raises(EmptyAudio):
        UtmosScorer(predictor=predictor, device="cpu").score(short)

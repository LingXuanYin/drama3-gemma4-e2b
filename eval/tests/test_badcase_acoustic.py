"""声学检测（reverb、noise）的外部行为。

不需要模型的（任何环境都跑）：没开检测器记未评不剔除；检测器不可用时 core 记为不完整、剔除（fail closed），CLI 则退出 5、什么都不写；分数走同一套标签和阈值；
权重 sha1 不符记为不可用；CLI 的 --acoustic 端到端。
需要模型的（refqc 环境）：真人录音不报、人工混响报 reverb、人工噪声报 noise。模型或真人录音不在时跳过，并写明原因。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from d3eval.badcase import Thresholds, analyze, judge, label
from d3eval.badcase.acoustic import AcousticScorer, AcousticUnavailable, open_scorer
from d3eval.badcase.synthetic import add_noise, add_reverb
from d3eval.badcase.waveform import read_wav
from d3eval.badcase.cli import main
from tests.badcase_support import asr_row, pyannote_style_oom, speech_like, write_wav
from tests.test_badcase_cli import build_run, load_summary

ZH_DIR = Path("D:/drama3_data/eval/seed-tts-eval/zh/wavs")
# 两条真人中文录音（文件名排序最前的两条），C50 都远高于软线
CLEAN_CLIPS = ("00000309-00000009.wav", "00000309-00000039.wav")
TEXT = "今天天气很好"
ACOUSTIC = ("reverb", "noise")


def run_analyze(path, **kwargs):
    return analyze(path, cer_text=TEXT, reference_texts=[], finish_reason="stop", asr=asr_row(TEXT, TEXT), **kwargs)


def tiers(scores, names=ACOUSTIC):
    return {item["name"]: item["tier"] for item in label(scores, Thresholds()) if item["name"] in names}


class FakeScorer:
    fingerprint = "fake"

    def __init__(self, **values):
        self.values = {
            "c50_mean_db": None, "c50_min_db": None, "snr_db": None,
            "dnsmos_bak": None, "dnsmos_sig": None, "dnsmos_ovrl": None, "speech_s": 1.0,
            **values,
        }

    def score(self, wav_path):
        return dict(self.values)


class RaisingScorer:
    fingerprint = "raising"

    def __init__(self, error):
        self.error = error

    def score(self, wav_path):
        raise self.error


class OrtFail(Exception):
    """onnxruntime_pybind11_state.Fail 的替身：直接继承 Exception，不是 RuntimeError（1.20.1 实测）。"""


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RuntimeError("CUDA error: an illegal memory access\nwas encountered"), "illegal memory access"),
        (
            OrtFail(
                "[ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned\n"
                "Status Message: CUDA failure 700: an illegal memory access"
            ),
            "illegal memory access",
        ),
        (pyannote_style_oom(), "CUDA out of memory"),
    ],
    ids=["torch-style", "onnxruntime-style", "pyannote-style"],
)
def test_a_device_error_stops_the_round_under_cuda_as_one_line_not_a_clip_record(tmp_path, error, reason):
    from d3eval.gpu_errors import DeviceFailure

    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    with pytest.raises(DeviceFailure) as exc:
        run_analyze(wav, acoustic=RaisingScorer(error), fatal_device_errors=True)
    assert "\n" not in str(exc.value) and reason in str(exc.value)


def test_without_the_cuda_flag_a_device_looking_error_is_only_that_clips_incomplete(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav, acoustic=RaisingScorer(RuntimeError("CUDA error: odd")))
    gaps = {item["check"]: item["reason"] for item in scores["_incomplete"]}
    assert set(ACOUSTIC) <= set(gaps)
    assert all(reason.startswith("detector error: RuntimeError") for reason in (gaps["reverb"], gaps["noise"]))


def test_under_cuda_an_ordinary_error_is_still_only_that_clips_incomplete(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav, acoustic=RaisingScorer(ValueError("odd clip")), fatal_device_errors=True)
    gaps = {item["check"]: item["reason"] for item in scores["_incomplete"]}
    assert gaps["reverb"].startswith("detector error: ValueError")


def test_dnsmos_sessions_never_fall_back_to_cpu_at_run_time(tmp_path, monkeypatch):
    """ORT 的 run() 遇到执行提供者失败会自己换到 CPU 再跑。两个 DNSMOS 会话都要关掉这个回退。"""
    import sys
    import types

    from d3eval.badcase import acoustic

    class SessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

        def add_session_config_entry(self, key, value):
            pass

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.fallback_disabled = False

        def disable_fallback(self):
            self.fallback_disabled = True

        def get_providers(self):
            return ["CPUExecutionProvider"]  # 没有 CUDA 的环境：cuda 路径要报不可用，不许留在 CPU 上

    class DNSMOS:
        pass

    dnsmos = types.ModuleType("speechmos.dnsmos")
    dnsmos.__file__ = str(tmp_path / "speechmos" / "dnsmos.py")
    dnsmos.DNSMOS = DNSMOS
    pkg = types.ModuleType("speechmos")
    pkg.dnsmos = dnsmos
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = SessionOptions
    ort.InferenceSession = InferenceSession
    for name, module in (("onnxruntime", ort), ("speechmos", pkg), ("speechmos.dnsmos", dnsmos)):
        monkeypatch.setitem(sys.modules, name, module)

    obj = acoustic._load_dnsmos(2, device="cpu")
    assert obj.onnx_sess.fallback_disabled and obj.p808_onnx_sess.fallback_disabled
    with pytest.raises(AcousticUnavailable, match="DNSMOS session is on CPUExecutionProvider"):
        acoustic._load_dnsmos(2, device="cuda")


def test_without_a_detector_reverb_and_noise_are_not_evaluated_and_do_not_exclude(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav)
    assert {"reverb", "noise"} <= {item["check"] for item in scores["_not_evaluated"]}
    assert not [item for item in scores["_incomplete"] if item["check"] in ACOUSTIC]
    assert "c50_mean_db" not in scores and "snr_db" not in scores
    assert tiers(scores) == {}


def test_an_unavailable_detector_makes_reverb_and_noise_incomplete_so_the_sample_is_excluded(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav, acoustic=open_scorer(ckpt=tmp_path / "no-such.ckpt"))
    gaps = {item["check"]: item["reason"] for item in scores["_incomplete"]}
    assert set(ACOUSTIC) <= set(gaps)
    assert "not found" in gaps["reverb"] and "not found" in gaps["noise"]
    verdict = judge(scores, label(scores, Thresholds()))
    assert verdict.excluded and verdict.incomplete


def test_detector_scores_go_through_the_same_labels_and_thresholds(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    reverberant = run_analyze(wav, acoustic=FakeScorer(c50_mean_db=5.0, c50_min_db=4.0, snr_db=40.0, dnsmos_bak=4.2))
    assert tiers(reverberant) == {"reverb": "hard"}
    noisy = run_analyze(wav, acoustic=FakeScorer(c50_mean_db=50.0, snr_db=8.0, dnsmos_bak=2.0))
    assert tiers(noisy) == {"noise": "hard"}
    clean = run_analyze(wav, acoustic=FakeScorer(c50_mean_db=50.0, snr_db=40.0, dnsmos_bak=4.2))
    assert tiers(clean) == {}
    assert clean["_incomplete"] == []


def test_no_speech_frames_make_the_acoustic_checks_incomplete(tmp_path):
    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav, acoustic=FakeScorer())
    gaps = {(item["check"], item["reason"]) for item in scores["_incomplete"]}
    assert {("reverb", "no speech frames (VAD)"), ("noise", "no speech frames (VAD)")} <= gaps


def test_a_checkpoint_that_is_not_the_pinned_weights_is_unavailable_not_loaded(tmp_path):
    bad = tmp_path / "best.ckpt"
    bad.write_bytes(b"not the brouhaha weights")
    with pytest.raises(AcousticUnavailable, match="sha1"):
        AcousticScorer(ckpt=bad)


def test_cli_with_acoustic_and_no_detector_exits_5_and_writes_nothing(tmp_path, monkeypatch):
    # 检测器起不来：退出 5，什么都不写。不能把已有的好分数覆盖成 unavailable（CPU 和 cuda 一样）。
    monkeypatch.setenv("D3_BROUHAHA_CKPT", str(tmp_path / "missing.ckpt"))
    run = build_run(tmp_path)
    assert main([str(run.path), "--acoustic"]) == 5
    assert not (run.scores_dir / "badcase.jsonl").exists()
    assert not (run.path / "badcase_summary.json").exists()


def test_cli_without_the_flag_leaves_reverb_and_noise_unevaluated_and_does_not_exclude(tmp_path):
    run = build_run(tmp_path)
    assert main([str(run.path)]) == 0
    overall = load_summary(run)["overall"]
    assert overall["labels"]["reverb"]["n_not_evaluated"] == 4
    assert overall["labels"]["noise"]["n_not_evaluated"] == 4
    assert overall["n_analyzed"] == 4


def test_16khz_input_is_clipped_to_the_unit_range_like_every_other_rate():
    from d3eval.badcase.acoustic import _resample_16k

    y = _resample_16k(np.array([1.5, -2.0, 0.25]), 16000)
    assert y.dtype == np.float32
    assert float(y.max()) <= 1.0 and float(y.min()) >= -1.0


def test_a_detector_exception_is_recorded_for_that_clip_instead_of_raised(tmp_path):
    class Broken:
        fingerprint = "broken"

        def score(self, wav_path):
            raise RuntimeError("cuda out of memory")

    wav = write_wav(tmp_path / "s.wav", speech_like(2.0))
    scores = run_analyze(wav, acoustic=Broken())
    gaps = {item["check"]: item["reason"] for item in scores["_incomplete"]}
    assert gaps["reverb"].startswith("detector error: RuntimeError: cuda out of memory")
    assert gaps["noise"].startswith("detector error: RuntimeError: cuda out of memory")
    assert judge(scores, label(scores, Thresholds())).excluded


# —— 需要模型：refqc 环境才会跑，其余环境跳过并写明原因 ——


@pytest.fixture(scope="module")
def real_scorer():
    try:
        return AcousticScorer()  # 整个模块只构造一次
    except AcousticUnavailable as exc:
        pytest.skip(f"Brouhaha / DNSMOS 检测器不可用（只在 refqc 环境有）：{exc}")


def clean_clip(name: str) -> Path:
    path = ZH_DIR / name
    if not path.is_file():
        pytest.skip(f"没有真人录音 {path}（干净参照在 O 盘 seed-tts-eval）")
    return path


def test_clean_human_recordings_are_not_flagged(real_scorer):
    for name in CLEAN_CLIPS:
        assert tiers(real_scorer.score(clean_clip(name))) == {}, name


def test_added_reverb_is_reported_as_reverb(real_scorer):
    x, sr = read_wav(clean_clip(CLEAN_CLIPS[0]))
    y = add_reverb(x, rt60_s=1.5, drr_db=10.0, sr=sr, seed=0)
    assert "reverb" in tiers(real_scorer.score_signal(y, sr))


def test_added_noise_is_reported_as_noise(real_scorer):
    x, sr = read_wav(clean_clip(CLEAN_CLIPS[0]))
    y = add_noise(x, snr_db=5.0, color="white", sr=sr, seed=0)
    assert "noise" in tiers(real_scorer.score_signal(y, sr))

"""说话人模型上卡：open_embedder(device="cuda") 选卡、钉住 CUDA_VISIBLE_DEVICES、核对卡（名字、可见、余量），
再把模型装到所选卡（cuda:0）；指纹带卡的名字，和声学一样。装不上就是 UnavailableEmbedder（调用方退出码 5），不回退到 CPU。
显存的门槛（sim 的 8 GiB 加上声学的）在开跑前由 badcase 的 cli 核对，那部分见 test_badcase_gpu.py。

analysis.py、drift.py 的 except 在 fatal_device_errors 下把设备错误升成 DeviceFailure（整轮停下）；单条音频自己的错误照旧记在那一条。
替身 embedding、假 torch 和假模型，不碰 GPU。"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from d3eval.badcase.core import analyze
from d3eval.gpu import A100_UUID, V100_UUID
from d3eval.gpu_errors import DeviceFailure
from d3eval.speaker import embedder as embedder_module
from d3eval.speaker.analysis import analyze_speaker
from d3eval.speaker.drift import analyze_drift
from d3eval.speaker.embedder import UnavailableEmbedder, open_embedder
from tests.gpu_support import GIB, fake_torch
from tests.test_speaker_analysis import A, B, TEXT0, TEXT1, refs_for, tone, timeline, write

CUDA_ERROR = RuntimeError("CUDA error: an illegal memory access was encountered")
TARGET = f"<|speaker:0|>{TEXT0}<|speaker:1|>{TEXT1}"


class FakeModule:
    """官方 wavlm 模块的替身：to() 记下装到了哪；state["place_error"] 有值就抛它（装不上）。"""

    def __init__(self, state):
        self.state = state
        self.placed = []

    def to(self, device):
        if self.state["place_error"] is not None:
            raise self.state["place_error"]
        self.placed.append(device)
        return self


class FakeSim:
    """OfficialSim 的替身：device 和 use_gpu 与真的一样（由 load_official_model 的参数定）。模型不在构造时装到卡上，open_embedder 装。"""

    fingerprint = "official-ecapa-wavlm-large"

    def __init__(self, device, state):
        self.device = device
        self.use_gpu = device.startswith("cuda")
        self.model = FakeModule(state)


@pytest.fixture(autouse=True)
def nothing_visible(monkeypatch):
    """pin_visible 的起点是「没设」：conftest 把它设成 -1，这里撤掉（conftest 结束时会恢复）。"""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@pytest.fixture
def loads(monkeypatch):
    """替换加载器：记下每次被要求的 device，和装好的模型；state 里的 load_error、place_error 有值就抛它。"""
    seen = SimpleNamespace(devices=[], models=[], state={"load_error": None, "place_error": None})

    def load(lay, device, threads, log):
        seen.devices.append(device)
        if seen.state["load_error"] is not None:
            raise seen.state["load_error"]
        model = FakeSim(device, seen.state)
        seen.models.append(model)
        return model

    monkeypatch.setattr(embedder_module, "load_official_model", load)
    return seen


def test_on_cuda_the_model_goes_onto_the_chosen_card_and_the_fingerprint_names_it(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    model = open_embedder(device="cuda")  # 默认 A100
    assert isinstance(model, FakeSim)
    assert loads.devices == ["cuda:0"]  # 钉住以后，所选卡就是 cuda:0
    assert model.model.placed == ["cuda:0"]  # 真的装到了卡上
    assert os.environ["CUDA_VISIBLE_DEVICES"] == A100_UUID
    assert model.fingerprint == "official-ecapa-wavlm-large+cuda-a100"  # 和声学一样：卡的标识进指纹


def test_the_v100_is_tagged_as_the_v100(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(name="Tesla V100-SXM2-16GB"))
    model = open_embedder(device="cuda", gpu_uuid=V100_UUID)
    assert model.model.placed == ["cuda:0"]
    assert model.fingerprint == "official-ecapa-wavlm-large+cuda-v100"


def test_torch_seeing_no_cuda_is_unavailable_and_nothing_is_loaded(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(available=False))
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "is_available" in model.reason
    assert loads.devices == []


def test_a_card_with_less_than_the_headroom_left_is_unavailable_before_loading(loads, monkeypatch):
    # 显存的门槛（sim 的 8 GiB 加上声学的）在开跑前由 badcase 的 cli 核对；这里只要求卡上还剩 2 GiB 余量
    monkeypatch.setitem(sys.modules, "torch", fake_torch(free=1 * GIB))
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "headroom" in model.reason
    assert loads.devices == []


def test_a_card_that_is_not_the_chosen_one_is_unavailable(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(name="Tesla V100-SXM2-16GB"))
    model = open_embedder(device="cuda")  # 选的是 A100，看到的是 V100
    assert isinstance(model, UnavailableEmbedder) and "not the A100" in model.reason
    assert loads.devices == []


def test_an_unknown_gpu_uuid_is_unavailable_before_the_environment_is_touched(loads):
    model = open_embedder(device="cuda", gpu_uuid="GPU-deadbeef")
    assert isinstance(model, UnavailableEmbedder) and "not one of the known cards" in model.reason
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert loads.devices == []


def test_a_caller_value_for_visible_devices_that_is_not_the_card_is_unavailable(loads, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", V100_UUID)
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "must be exactly" in model.reason
    assert loads.devices == []


def test_a_load_failure_on_the_card_is_unavailable_and_never_falls_back_to_cpu(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    loads.state["load_error"] = RuntimeError("checkpoint key mismatch")
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "checkpoint key mismatch" in model.reason
    assert loads.devices == ["cuda:0"]  # 只试了卡，没有再试 cpu


def test_a_placement_failure_is_unavailable_at_open_not_at_the_first_clip(loads, monkeypatch):
    # 装到卡上在 open 时做：装不上就是退出码 5，不会拖到第一条音频（那时只会被记成单条的错误）
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    loads.state["place_error"] = CUDA_ERROR
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "illegal memory access" in model.reason
    assert loads.devices == ["cuda:0"]


def test_torch_that_cannot_be_imported_is_unavailable_not_a_crash(loads, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch 会失败
    model = open_embedder(device="cuda")
    assert isinstance(model, UnavailableEmbedder) and "torch" in model.reason
    assert loads.devices == []


def test_cpu_loads_on_cpu_places_nothing_and_keeps_the_fingerprint(loads):
    model = open_embedder(device="cpu")
    assert loads.devices == ["cpu"]
    assert model.model.placed == []
    assert model.fingerprint == "official-ecapa-wavlm-large"


# ---- 运行中的设备错误：analysis.py、drift.py 的 except 在 fatal_device_errors 下停下整轮 ----


class Dying:
    """embed 每次都抛同一个错：设备错误（默认）或单条音频的错误。"""

    fingerprint = "dying"

    def __init__(self, error=CUDA_ERROR):
        self.error = error

    def embed(self, x, sr):
        raise self.error


def _two_roles(tmp_path, embedder, *, fatal):
    audio, row = timeline([(A, TEXT0), (B, TEXT1)])
    wav = write(tmp_path, "d.wav", audio)
    return analyze_speaker(
        wav,
        text=TARGET,
        references=refs_for(tmp_path, (0, A), (1, B)),
        asr=row,
        embedder=embedder,
        fatal_device_errors=fatal,
    )


def _single_role(tmp_path, embedder, *, fatal):
    wav = write(tmp_path, "single.wav", tone(A, 9.0))  # 9 s：有两个以上的窗，drift 会 embed
    return analyze_drift(wav, references=[], embedder=embedder, n_roles=1, fatal_device_errors=fatal)


def test_a_device_error_in_the_speaker_check_stops_the_round_under_cuda(tmp_path):
    with pytest.raises(DeviceFailure, match="illegal memory access"):
        _two_roles(tmp_path, Dying(), fatal=True)


def test_without_cuda_the_same_device_error_is_only_that_items_incomplete(tmp_path):
    out = _two_roles(tmp_path, Dying(), fatal=False)
    assert any(item["reason"].startswith("detector error") for item in out["incomplete"])


def test_an_ordinary_error_in_the_speaker_check_stays_on_its_item_under_cuda(tmp_path):
    out = _two_roles(tmp_path, Dying(ValueError("odd clip")), fatal=True)
    assert any("odd clip" in item["reason"] for item in out["incomplete"])


def test_a_device_error_in_the_drift_check_stops_the_round_under_cuda(tmp_path):
    with pytest.raises(DeviceFailure):
        _single_role(tmp_path, Dying(), fatal=True)


def test_without_cuda_the_drift_device_error_is_only_that_items_incomplete(tmp_path):
    out = _single_role(tmp_path, Dying(), fatal=False)
    assert any(item["reason"].startswith("detector error") for item in out["incomplete"])


def test_core_passes_the_flag_on_to_the_drift_check(tmp_path):
    wav = write(tmp_path, "single.wav", tone(A, 9.0))
    with pytest.raises(DeviceFailure):
        analyze(
            wav,
            cer_text=TEXT0,
            reference_texts=[],
            finish_reason="stop",
            speaker=Dying(),
            speaker_request={"text": TEXT0, "references": []},
            fatal_device_errors=True,
        )

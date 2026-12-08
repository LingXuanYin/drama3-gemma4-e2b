"""学生权重目录、学生引擎的测试（CPU）。

seams：load_teacher_frozen（教师的非 backbone 部分）；save/load 学生目录；init -> load_engine -> synthesize；
teacher/server.py 的 --engine 路径（测试模式）；report 命令。
"""

import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from student.frozen import frozen_plan, load_teacher_frozen
from student.gemma import GEMMA_DIR
from student.lora import apply_lora, is_lora_key, lora_config
from student.runtime import (
    StudentFormatError,
    checkpoint_revision,
    init_student,
    load_engine,
    load_model,
    load_student_weights,
    main,
    read_meta,
    save_student,
)
from student.tests.runtime_fixtures import HOP, FakeCodec, write_gemma, write_teacher
from student.tests.tiny import gemma_backbone, random_decoder, randomise_lora_b
from teacher import server
from teacher.engine import SynthesisRequest
from teacher.load import CheckpointError, load_teacher
from teacher.tests.fake_checkpoint import build_fake_checkpoint

BF16 = torch.bfloat16
EMBED = "model.language_model.embed_tokens.weight"
PROJECTION_KEYS = {
    "input_projection.to_embed.weight",
    "input_projection.to_embed.bias",
    "input_projection.to_ple.weight",
    "input_projection.to_ple.bias",
    "output_projection.weight",
    "output_projection.bias",
}


@pytest.fixture(scope="module")
def fake_tensors():
    return build_fake_checkpoint(seed=7, dtype=torch.float32, variant="v1").tensors


@pytest.fixture(scope="module")
def sharded_teacher(tmp_path_factory, fake_tensors):
    # 真实 checkpoint 里 embed_tokens 在第 1 片、lm_head 在第 14 片：这里也分开放
    keys = sorted(fake_tensors)
    shards = [[key for key in keys if key != "lm_head.weight"], ["lm_head.weight"]]
    return write_teacher(tmp_path_factory.mktemp("sharded_teacher"), shards=shards)


def test_frozen_parts_equal_the_full_teacher_load_with_the_same_dtype(sharded_teacher):
    frozen = load_teacher_frozen(sharded_teacher, "cpu", BF16)
    full = load_teacher(sharded_teacher, "cpu", dtype=BF16)

    assert frozen.embed_tokens.weight.dtype == full.backbone.model.embed_tokens.weight.dtype == BF16
    assert torch.equal(frozen.embed_tokens.weight, full.backbone.model.embed_tokens.weight)
    assert frozen.lm_head.weight.dtype == full.backbone.lm_head.weight.dtype == BF16
    assert torch.equal(frozen.lm_head.weight, full.backbone.lm_head.weight)

    want = dict(full.audio_decoder.named_parameters())
    got = dict(frozen.audio_decoder.named_parameters())
    assert got.keys() == want.keys()
    for name, param in got.items():
        assert param.dtype == want[name].dtype, name
        assert torch.equal(param, want[name]), name


def test_frozen_load_works_where_the_full_load_fails_on_garbage_experts(tmp_path, fake_tensors):
    bad = write_teacher(tmp_path / "garbage_experts", garbage_experts=True)
    # 整装会读专家权重，遇到形状不对的垃圾就报错：先确认这个目录确实是坏的
    with pytest.raises(CheckpointError):
        load_teacher(bad, "cpu", dtype=BF16)
    frozen = load_teacher_frozen(bad, "cpu", BF16)
    assert torch.equal(frozen.embed_tokens.weight, fake_tensors[EMBED].to(BF16))
    assert torch.equal(frozen.lm_head.weight, fake_tensors["lm_head.weight"].to(BF16))


# ---------------------------------------------------------------- 学生权重目录


def _student(seed, decoder):
    """投影随机化：to_ple 默认是零，不随机化的话丢了它的键也测不出来。"""
    backbone = gemma_backbone(seed=seed, decoder=decoder)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in [*backbone.input_projection.parameters(), *backbone.output_projection.parameters()]:
            param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
    return backbone


def _save(directory, backbone, *, step=3, extra=()):
    return save_student(
        directory, backbone, teacher_checkpoint="teacher", gemma_checkpoint="gemma",
        level=0, step=step, seed=0, extra=extra,
    )


def _rewrite(directory, *, drop=(), add=None):
    path = directory / "student.safetensors"
    tensors = load_file(str(path))
    for key in drop:
        del tensors[key]
    tensors.update(add or {})
    save_file(tensors, str(path), metadata={"format": "pt"})


def _forward(backbone):
    x = torch.randn(1, 5, 256, generator=torch.Generator().manual_seed(60))  # 教师 hidden 256
    with torch.no_grad():
        return backbone(inputs_embeds=x)


def test_saved_projections_load_into_another_backbone_with_the_same_output(tmp_path):
    decoder = random_decoder(seed=40)
    src = _student(41, decoder)
    _save(tmp_path, src, extra=("core.decoder.norm.weight",))
    with safe_open(str(tmp_path / "student.safetensors"), framework="pt", device="cpu") as f:
        assert set(f.keys()) == PROJECTION_KEYS | {"core.decoder.norm.weight"}
    dst = gemma_backbone(seed=42, decoder=decoder)
    assert not torch.equal(_forward(dst), _forward(src))  # 加载前确实不同
    load_student_weights(dst, tmp_path)
    assert torch.equal(_forward(dst), _forward(src))


def test_a_projection_key_missing_from_the_file_is_refused(tmp_path):
    decoder = random_decoder(seed=40)
    _save(tmp_path, _student(41, decoder))
    _rewrite(tmp_path, drop=["output_projection.bias"])
    with pytest.raises(StudentFormatError, match="output_projection.bias"):
        load_student_weights(gemma_backbone(seed=42, decoder=decoder), tmp_path)


def test_a_key_the_backbone_does_not_have_is_refused(tmp_path):
    decoder = random_decoder(seed=40)
    _save(tmp_path, _student(41, decoder))
    _rewrite(tmp_path, add={"core.decoder.no_such_slot.weight": torch.zeros(3)})
    with pytest.raises(StudentFormatError, match="no_such_slot"):
        load_student_weights(gemma_backbone(seed=42, decoder=decoder), tmp_path)


def test_a_projection_of_the_wrong_shape_is_refused(tmp_path):
    decoder = random_decoder(seed=40)
    _save(tmp_path, _student(41, decoder))
    _rewrite(tmp_path, add={"output_projection.bias": torch.zeros(7)})
    with pytest.raises(StudentFormatError, match="output_projection.bias"):
        load_student_weights(gemma_backbone(seed=42, decoder=decoder), tmp_path)


def test_the_revision_names_the_step_and_changes_with_the_weights(tmp_path):
    decoder = random_decoder(seed=40)
    _save(tmp_path, _student(41, decoder), step=3)
    first = checkpoint_revision(tmp_path)
    assert re.fullmatch(r"step3-[0-9a-f]{12}", first)
    _save(tmp_path, _student(43, decoder), step=3)
    assert checkpoint_revision(tmp_path) != first


def test_the_revision_changes_when_only_the_recorded_precision_changes(tmp_path):
    _save(tmp_path, _student(41, random_decoder(seed=40)), step=3)
    first = checkpoint_revision(tmp_path)
    meta_path = tmp_path / "student.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["decoder_dtype"] == "float32"
    meta_path.write_text(json.dumps({**meta, "decoder_dtype": "bfloat16"}), encoding="utf-8")
    assert checkpoint_revision(tmp_path) != first


def _set_meta(directory, *, drop=(), **values):
    """只改 student.json：drop 里的键删掉，values 里的键写入。权重文件不动。"""
    path = directory / "student.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in drop:
        meta.pop(key, None)
    path.write_text(json.dumps({**meta, **values}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _revision_before_the_rms_key(directory, step):
    """加 output_input_rms 之前的 revision：权重文件的字节，接上 decoder 和 projection 两个精度名。"""
    meta = read_meta(directory)
    raw = (directory / "student.safetensors").read_bytes()
    raw += f"{meta['decoder_dtype']}/{meta['projection_dtype']}".encode()
    return f"step{step}-{hashlib.sha256(raw).hexdigest()[:12]}"


def test_save_student_writes_the_backbone_output_input_rms(tmp_path):
    backbone = _student(41, random_decoder(seed=40))
    backbone.output_input_rms = 8.0
    _save(tmp_path, backbone)
    assert read_meta(tmp_path)["output_input_rms"] == 8.0


def test_a_directory_without_the_rms_key_or_with_1_keeps_the_revision_it_had_before(tmp_path):
    """旧目录没有 output_input_rms，或它是 1.0：revision 和加这一项之前一样（评测续跑靠 revision 认身份）。"""
    _save(tmp_path, _student(41, random_decoder(seed=40)), step=3)
    _set_meta(tmp_path, drop=["output_input_rms"])
    assert checkpoint_revision(tmp_path) == _revision_before_the_rms_key(tmp_path, 3)
    _set_meta(tmp_path, output_input_rms=1.0)
    assert checkpoint_revision(tmp_path) == _revision_before_the_rms_key(tmp_path, 3)


def test_the_revision_changes_when_only_the_output_input_rms_changes(tmp_path):
    _save(tmp_path, _student(41, random_decoder(seed=40)), step=3)
    at_one = checkpoint_revision(tmp_path)
    _set_meta(tmp_path, output_input_rms=2.0)
    at_two = checkpoint_revision(tmp_path)
    _set_meta(tmp_path, output_input_rms=4.0)
    assert len({at_one, at_two, checkpoint_revision(tmp_path)}) == 3


def test_a_saved_output_input_rms_loads_back_and_the_output_matches_the_weights_divided_by_it(student_dirs, tmp_path):
    """rms 为 8 的目录：装回来的 backbone 带着 8；输出和「rms 为 1、权重除以 8」的目录逐位相同（同一个线性映射，缩放挪到了输入上）。"""
    kwargs = dict(
        teacher_checkpoint=student_dirs.teacher,
        gemma_checkpoint=student_dirs.gemma,
        seed=SEED,
        decoder_dtype="float32",
        projection_dtype="float32",
    )
    src = init_student(tmp_path / "src", **kwargs)
    ref = init_student(tmp_path / "ref", **kwargs)
    _set_meta(src, output_input_rms=8.0)
    _set_meta(ref, output_input_rms=1.0)
    weight = load_file(str(src / "student.safetensors"))["output_projection.weight"]
    _rewrite(ref, add={"output_projection.weight": weight / 8.0})
    scaled, meta = load_model(src, "cpu")
    plain, _ = load_model(ref, "cpu")
    assert scaled.backbone.output_input_rms == 8.0 and meta["output_input_rms"] == 8.0
    x = torch.randn(1, 5, 256, generator=torch.Generator().manual_seed(61))
    with torch.no_grad():
        assert torch.equal(scaled.backbone.projected_hidden(x), plain.backbone.projected_hidden(x))


def test_a_directory_without_the_rms_key_loads_with_one(student_dirs, tmp_path):
    directory = init_student(
        tmp_path / "old", teacher_checkpoint=student_dirs.teacher, gemma_checkpoint=student_dirs.gemma, seed=SEED
    )
    _set_meta(directory, drop=["output_input_rms"])
    model, meta = load_model(directory, "cpu")
    assert model.backbone.output_input_rms == 1.0 and meta["output_input_rms"] == 1.0


# ---------------------------------------------------------------- LoRA 的学生目录


def _lora_save(directory, student_dirs, *, alpha=4.0):
    """student_dirs 装出来的 backbone 加上 LoRA（B 随机化，LoRA 才起作用），存到 directory；返回这个 backbone。"""
    model, meta = load_model(student_dirs.student, "cpu")
    apply_lora(model.backbone, rank=2, alpha=alpha, layers=[1, 2, 3, 4], seed=SEED)
    randomise_lora_b(model.backbone, seed=5)
    save_student(
        directory,
        model.backbone,
        teacher_checkpoint=meta["teacher_checkpoint"],
        gemma_checkpoint=meta["gemma_checkpoint"],
        level=2,
        step=3,
        seed=SEED,
    )
    return model.backbone


def test_a_lora_student_saved_and_loaded_again_gives_the_same_output_and_writes_its_lora(student_dirs, tmp_path):
    backbone = _lora_save(tmp_path / "lora", student_dirs)
    with safe_open(str(tmp_path / "lora" / "student.safetensors"), framework="pt", device="cpu") as f:
        assert len([key for key in f.keys() if is_lora_key(key)]) == 4 * 4 * 2  # 4 层 × 4 个投影 × (A, B)
    assert read_meta(tmp_path / "lora")["lora"] == {"rank": 2, "alpha": 4.0, "layers": [1, 2, 3, 4]}
    loaded, meta = load_model(tmp_path / "lora", "cpu")
    assert lora_config(loaded.backbone) == lora_config(backbone) == meta["lora"]
    assert torch.equal(_forward(loaded.backbone), _forward(backbone))


def test_the_revision_changes_with_a_lora_weight_or_its_alpha(student_dirs, tmp_path):
    _lora_save(tmp_path, student_dirs)
    first = checkpoint_revision(tmp_path)
    _set_meta(tmp_path, lora={"rank": 2, "alpha": 8.0, "layers": [1, 2, 3, 4]})
    second = checkpoint_revision(tmp_path)
    weights = load_file(str(tmp_path / "student.safetensors"))
    key = next(name for name in weights if name.endswith("lora_B"))
    _rewrite(tmp_path, add={key: weights[key] + 1e-3})
    assert len({first, second, checkpoint_revision(tmp_path)}) == 3


def test_a_lora_key_missing_from_the_file_is_refused(student_dirs, tmp_path):
    _lora_save(tmp_path, student_dirs)
    _rewrite(tmp_path, drop=["core.decoder.layers.2.self_attn.o_proj.lora_B"])
    target = gemma_backbone(seed=42)
    apply_lora(target, rank=2, alpha=4.0, layers=[1, 2, 3, 4], seed=0)
    with pytest.raises(StudentFormatError, match="lora_B"):
        load_student_weights(target, tmp_path)


def test_a_lora_file_is_refused_by_a_backbone_without_lora(student_dirs, tmp_path):
    _lora_save(tmp_path, student_dirs)
    with pytest.raises(StudentFormatError, match="lora"):
        load_student_weights(gemma_backbone(seed=42), tmp_path)


def test_a_directory_saved_without_lora_has_no_lora_item_in_student_json(tmp_path):
    _save(tmp_path, _student(41, random_decoder(seed=40)))
    assert "lora" not in read_meta(tmp_path)


def _precision_student(seed, *, decoder_dtype, projection_dtype):
    """decoder、投影、输出的精度各不相同；投影随机化后保留的是各自 dtype 的完整位。"""
    decoder = random_decoder(seed=40, dtype=getattr(torch, decoder_dtype))
    backbone = gemma_backbone(seed=seed, decoder=decoder, projection_dtype=getattr(torch, projection_dtype), dtype=BF16)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in [*backbone.input_projection.parameters(), *backbone.output_projection.parameters()]:
            param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
    return backbone


@pytest.mark.parametrize("decoder_dtype, projection_dtype", [("bfloat16", "float32"), ("float32", "bfloat16")])
def test_save_records_the_dtypes_and_a_backbone_built_from_the_record_gets_the_same_weights(
    tmp_path, decoder_dtype, projection_dtype
):
    src = _precision_student(41, decoder_dtype=decoder_dtype, projection_dtype=projection_dtype)
    _save(tmp_path, src)
    meta = read_meta(tmp_path)
    assert (meta["decoder_dtype"], meta["projection_dtype"]) == (decoder_dtype, projection_dtype)
    dst = gemma_backbone(
        seed=42,
        decoder=random_decoder(seed=40, dtype=getattr(torch, meta["decoder_dtype"])),
        projection_dtype=getattr(torch, meta["projection_dtype"]),
        dtype=BF16,
    )
    load_student_weights(dst, tmp_path)
    assert dst.core.decoder.norm.weight.dtype == getattr(torch, decoder_dtype)
    got, want = dst.state_dict(), src.state_dict()
    for name in PROJECTION_KEYS:
        assert got[name].dtype == want[name].dtype == getattr(torch, projection_dtype), name
        assert torch.equal(got[name], want[name]), name
    if projection_dtype == "float32":  # 样本确实带着 bf16 放不下的位，丢精度会被比出来
        weight = want["input_projection.to_embed.weight"]
        assert not torch.equal(weight.to(BF16).float(), weight)


# ---------------------------------------------------------------- init -> load_engine -> synthesize

SEED = 0  # 下面的测试跑出至少一帧的种子（空结果没法验证音频）


@pytest.fixture(scope="module")
def student_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("student_root")
    teacher = write_teacher(root / "teacher")
    gemma = write_gemma(root / "gemma")
    student = init_student(root / "student", teacher_checkpoint=teacher, gemma_checkpoint=gemma, seed=SEED)
    return SimpleNamespace(teacher=teacher, gemma=gemma, student=student)


@pytest.fixture
def fake_codec(monkeypatch):
    # 真 codec 要 codec.pth（几 GB 级的 DAC），测试里换成假的；引擎其余部分照常
    # load_engine 会写 FISH_DRAMA3_CUDA_GRAPH：先记下原值，测试结束时由 monkeypatch 恢复
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())


def test_init_writes_an_untrained_level_0_student_at_the_teacher_width(student_dirs):
    meta = json.loads((student_dirs.student / "student.json").read_text(encoding="utf-8"))
    assert meta == {
        "format": 1,
        "teacher_checkpoint": str(student_dirs.teacher),
        "gemma_checkpoint": str(student_dirs.gemma),
        "level": 0,
        "step": 0,
        "seed": SEED,
        "decoder_dtype": "bfloat16",
        "projection_dtype": "float32",
        "output_input_rms": 1.0,
    }
    with safe_open(str(student_dirs.student / "student.safetensors"), framework="pt", device="cpu") as f:
        assert set(f.keys()) == PROJECTION_KEYS
        assert f.get_tensor("input_projection.to_embed.weight").shape == (32, 256)  # Gemma 宽 32，教师 hidden 256
        assert f.get_tensor("input_projection.to_ple.weight").shape == (6 * 8, 256)  # 6 层，每层 PLE 8
        assert f.get_tensor("output_projection.weight").shape == (256, 32)
        assert not f.get_tensor("input_projection.to_ple.weight").any()  # to_ple 零初始化


def test_init_stores_the_projections_in_the_requested_precision(student_dirs, tmp_path):
    out = init_student(
        tmp_path / "bf16", teacher_checkpoint=student_dirs.teacher, gemma_checkpoint=student_dirs.gemma,
        seed=SEED, projection_dtype="bfloat16",
    )
    with safe_open(str(out / "student.safetensors"), framework="pt", device="cpu") as f:
        assert {f.get_tensor(key).dtype for key in f.keys()} == {torch.bfloat16}


def test_the_same_seed_gives_the_same_student_and_another_seed_does_not(student_dirs, tmp_path):
    again = init_student(
        tmp_path / "again", teacher_checkpoint=student_dirs.teacher, gemma_checkpoint=student_dirs.gemma, seed=SEED
    )
    other = init_student(
        tmp_path / "other", teacher_checkpoint=student_dirs.teacher, gemma_checkpoint=student_dirs.gemma, seed=SEED + 1
    )
    assert checkpoint_revision(again) == checkpoint_revision(student_dirs.student)
    assert checkpoint_revision(other) != checkpoint_revision(student_dirs.student)


def test_loaded_engine_reports_the_student_and_its_revision(student_dirs, fake_codec):
    engine = load_engine(student_dirs.student, "cpu")
    assert os.environ["FISH_DRAMA3_CUDA_GRAPH"] == "0"
    info = engine.info()
    json.dumps(info)  # /health 会把它序列化
    assert info["student"] is True and info["level"] == 0 and info["step"] == 0
    assert info["checkpoint"] == str(student_dirs.student)
    assert info["checkpoint_revision"] == checkpoint_revision(student_dirs.student)
    assert re.fullmatch(r"step0-[0-9a-f]{12}", info["checkpoint_revision"])
    assert info["teacher_checkpoint"] == str(student_dirs.teacher)
    assert info["gemma_checkpoint"] == str(student_dirs.gemma)
    assert info["device"] == "cpu" and info["torch"] == torch.__version__
    assert engine.model.dtype == torch.bfloat16  # 与教师同一个精度，CPU 上也用它


def test_the_untrained_student_finishes_a_request_and_returns_frames_and_audio(student_dirs, fake_codec):
    engine = load_engine(student_dirs.student, "cpu")
    torch.manual_seed(SEED)
    result = engine.synthesize(SynthesisRequest(text="你好", max_new_tokens=8))
    assert result.finish_reason in ("eos", "length")
    assert result.completion_tokens >= 1  # 空结果验证不了音频
    assert result.codes.shape == (4, result.completion_tokens)  # 假教师的 num_codebooks 是 4
    assert result.audio.dtype == np.float32
    assert len(result.audio) == result.completion_tokens * HOP


def test_load_engine_builds_the_decoder_and_projections_in_the_dtypes_the_meta_names(student_dirs, fake_codec, tmp_path):
    # 非默认组合（decoder fp32、投影 bf16）：默认组合下分不出是读了字段还是写死了
    directory = init_student(
        tmp_path / "student",
        teacher_checkpoint=student_dirs.teacher,
        gemma_checkpoint=student_dirs.gemma,
        seed=SEED,
        decoder_dtype="float32",
        projection_dtype="bfloat16",
    )
    engine = load_engine(directory, "cpu")
    backbone = engine.model.backbone
    assert backbone.core.decoder.norm.weight.dtype == torch.float32
    assert backbone.input_projection.to_embed.weight.dtype == backbone.input_projection.to_ple.weight.dtype == BF16
    assert backbone.output_projection.weight.dtype == BF16
    assert backbone.embed_tokens.weight.dtype == backbone.lm_head.weight.dtype == BF16  # 教师冻结部分不变
    info = engine.info()
    assert (info["decoder_dtype"], info["projection_dtype"]) == ("float32", "bfloat16")


def test_a_student_json_without_the_dtype_fields_loads_with_bfloat16_decoder_and_projections(
    student_dirs, fake_codec, tmp_path
):
    directory = init_student(
        tmp_path / "old", teacher_checkpoint=student_dirs.teacher, gemma_checkpoint=student_dirs.gemma, seed=SEED
    )
    path = directory / "student.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["decoder_dtype"], meta["projection_dtype"]  # 旧目录的样子
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    engine = load_engine(directory, "cpu")
    backbone = engine.model.backbone
    assert backbone.core.decoder.norm.weight.dtype == BF16
    assert backbone.input_projection.to_embed.weight.dtype == backbone.output_projection.weight.dtype == BF16
    info = engine.info()
    assert (info["decoder_dtype"], info["projection_dtype"]) == ("bfloat16", "bfloat16")


# ---------------------------------------------------------------- teacher/server.py 的 --engine 路径（测试模式）

HOST = "127.0.0.1"
TIMEOUT = 120


def _wait_for_port(state_path: Path, deadline: float) -> int:
    while time.monotonic() < deadline:
        if state_path.is_file():
            fields = dict(
                line.partition("=")[::2] for line in state_path.read_text(encoding="utf-8").splitlines() if "=" in line
            )
            return int(fields["port"])
        time.sleep(0.05)
    raise TimeoutError("the server never wrote its state file")


def _request(port: int, method: str, path: str, *, body=None, headers=None, timeout=TIMEOUT):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        conn.close()


def _drive(state_path: Path, outcome: dict, errors: list) -> None:
    """客户端线程：等端口，等 /health 变 200，发一条请求；最后一定发 /shutdown，让 server.main 能返回。"""
    port = None
    try:
        deadline = time.monotonic() + TIMEOUT
        port = _wait_for_port(state_path, deadline)
        while True:
            status, _, body = _request(port, "GET", "/health", timeout=10)
            if status == 200:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"/health stayed at {status}")
            time.sleep(0.2)
        outcome["health"] = json.loads(body)
        torch.manual_seed(SEED)  # 生成和 server 在同一个进程里，种子在请求前设
        payload = json.dumps({"input": "你好", "max_new_tokens": 8}).encode("utf-8")
        outcome["status"], outcome["headers"], outcome["body"] = _request(
            port, "POST", "/v1/audio/speech", body=payload, headers={"Content-Type": "application/json"}
        )
    except BaseException as exc:
        errors.append(exc)
    finally:
        if port is not None:
            try:
                _request(port, "POST", "/shutdown", headers={"X-D3-Shutdown": "1"}, timeout=10)
            except BaseException as exc:
                errors.append(exc)


def test_the_engine_flag_serves_the_student_over_http(student_dirs, fake_codec, tmp_path):
    state, lock = tmp_path / "state.txt", tmp_path / "a100.lock"
    argv = [
        "--checkpoint", str(student_dirs.student), "--fake-engine", "--lock-path", str(lock), "--port", "0",
        "--state-file", str(state), "--engine", "student.runtime:load_engine",
        "--lock-owner", "d3-student", "--lock-ticket", "08",
    ]
    outcome, errors = {}, []
    client = threading.Thread(target=_drive, args=(state, outcome, errors), name="client", daemon=True)
    client.start()
    code = server.main(argv)  # 在本线程跑，和 test_server.py 的 --engine 用例一样
    client.join(TIMEOUT)

    assert not errors, errors
    assert code == 0 and not client.is_alive()
    assert outcome["health"]["engine"]["student"] is True
    assert outcome["health"]["engine"]["checkpoint_revision"] == checkpoint_revision(student_dirs.student)
    assert outcome["status"] == 200
    frames = int(outcome["headers"]["x-completion-tokens"])
    assert frames >= 1 and outcome["headers"]["x-finish-reason"] in ("eos", "length")
    with wave.open(io.BytesIO(outcome["body"])) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, FakeCodec.sample_rate)
        assert wav.getnframes() == frames * HOP


# ---------------------------------------------------------------- 命令行：init、report


def test_cli_init_writes_the_directory_with_the_given_seed(student_dirs, tmp_path):
    out = tmp_path / "cli_student"
    code = main(
        ["init", str(out), "--teacher", str(student_dirs.teacher), "--gemma", str(student_dirs.gemma), "--seed", "5"]
    )
    assert code == 0
    meta = json.loads((out / "student.json").read_text(encoding="utf-8"))
    assert (meta["seed"], meta["level"], meta["step"]) == (5, 0, 0)
    with safe_open(str(out / "student.safetensors"), framework="pt", device="cpu") as f:
        assert set(f.keys()) == PROJECTION_KEYS


def test_report_prints_each_part_and_the_total_on_cpu(student_dirs, fake_codec, capsys):
    assert main(["report", str(student_dirs.student), "--device", "cpu", "--text", "你好"]) == 0
    counts = {}
    for line in capsys.readouterr().out.splitlines():
        name, sep, value = line.partition(": ")
        if sep and value.replace(",", "").isdigit():
            counts[name] = int(value.replace(",", ""))
    # 小号尺寸：vocab 64、教师 hidden 256、Gemma 宽 32、6 层、PLE 8
    assert counts["embed_tokens"] == 64 * 256
    assert counts["lm_head"] == 64 * 256
    assert counts["输入投影"] == (32 * 256 + 32) + (6 * 8 * 256 + 6 * 8)  # to_embed + to_ple
    assert counts["输出投影"] == 256 * 32 + 256
    assert counts["codec"] == 1  # 假 codec 只有一个参数
    assert counts["Gemma decoder"] > 0 and counts["音频解码器"] > 0
    assert counts["合计"] == sum(value for name, value in counts.items() if name != "合计")


# ---------------------------------------------------------------- 真实 checkpoint：只读，不读张量


REAL_TEACHER = Path(os.environ.get("D3_TEACHER_CKPT", "D:/drama3_data/models/drama-3-v2-experts-int4"))
REAL_NEEDS = pytest.mark.skipif(
    not (REAL_TEACHER / "model.safetensors.index.json").is_file() or not GEMMA_DIR.is_dir(),
    reason="real teacher or Gemma checkpoint not present",
)


@REAL_NEEDS
def test_real_checkpoint_plans_the_two_frozen_slots_from_their_shards():
    _, _, _, slots = frozen_plan(REAL_TEACHER)  # 只看索引和结构
    weight_map = json.loads((REAL_TEACHER / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    want = {
        "model.embed_tokens.weight": (EMBED, "model-00001-of-00015.safetensors"),
        "lm_head.weight": ("lm_head.weight", "model-00014-of-00015.safetensors"),
    }
    for name, (key, shard_name) in want.items():
        got_key, slot, shard = slots[name]
        assert got_key == key and shard.name == weight_map[key] == shard_name
        assert slot.shape == (252288, 2048)
        with safe_open(str(shard), framework="pt", device="cpu") as f:  # 只读分片文件头
            header = f.get_slice(key)
            assert header.get_dtype() == "BF16" and header.get_shape() == [252288, 2048]


@REAL_NEEDS
def test_real_configs_give_the_projection_widths_of_the_spec(tmp_path):
    init_student(tmp_path, teacher_checkpoint=REAL_TEACHER, gemma_checkpoint=GEMMA_DIR, seed=0)
    with safe_open(str(tmp_path / "student.safetensors"), framework="pt", device="cpu") as f:
        shapes = {key: tuple(f.get_slice(key).get_shape()) for key in f.keys()}
    assert shapes["input_projection.to_embed.weight"] == (1536, 2048)  # 2048 -> 1536
    assert shapes["input_projection.to_ple.weight"] == (35 * 256, 2048)  # 35 层，每层 PLE 256
    assert shapes["output_projection.weight"] == (2048, 1536)  # 1536 -> 2048


def test_importing_the_runtime_does_not_load_torch():
    """main() 要在 torch 加载之前设 CUDA_VISIBLE_DEVICES，所以 student.runtime 顶层不能 import torch。"""
    root = Path(__file__).resolve().parents[2]
    code = "import sys, student.runtime; assert 'torch' not in sys.modules, 'torch loaded at import'"
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr

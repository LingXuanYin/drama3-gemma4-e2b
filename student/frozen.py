"""教师的非 backbone 部分：embed_tokens、lm_head、音频解码器、tokenizer、config。

学生只用这些，40 层 backbone 和专家权重整份不读（23 GiB）。键名映射复用 teacher/load.py 的 plan_checkpoint，
这里只取两个槽，按计划读对应的两个张量。
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from fish_speech.models.text2semantic.fish_omni.backbone import CHECKPOINT_BACKBONE_PREFIX, CHECKPOINT_LM_HEAD_KEY
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.model import iter_checkpoint_tensors
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder, load_audio_decoder_weights
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

from teacher.load import (
    CheckpointError,
    backbone_to_checkpoint,
    build_modules,
    checkpoint_keys,
    plain_config,
    plan_checkpoint,
    read_quant_spec,
)

# 模块里要填的两个参数名（checkpoint 里的键由 backbone_to_checkpoint 得到）
FROZEN_NAMES = ("model.embed_tokens.weight", "lm_head.weight")


@dataclass
class TeacherFrozen:
    config: FishOmniConfig
    tokenizer: Tokenizer
    embed_tokens: nn.Embedding
    lm_head: nn.Linear
    audio_decoder: FishOmniAudioDecoder


def frozen_plan(teacher_dir, dtype: torch.dtype = torch.bfloat16):
    """只看结构和键名，不读张量。支持 int4 教师目录及上游 fishaudio/drama-3 原版目录。

    返回 (config, backbone, audio_decoder, slots)：backbone 和 audio_decoder 在 meta 上；
    slots 是 {模块参数名: (checkpoint 键, Slot, 所在分片)}。
    """
    teacher_dir = Path(teacher_dir)
    data = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = data.get("quantization_config") or {}
    if qcfg.get("quant_method") == "bsgemm-moe" or (data.get("quantization_config") is None):
        from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
        from teacher.load import Slot

        config = FishOmniConfig.from_dict(plain_config(data))
        keys = checkpoint_keys(teacher_dir)
        with torch.device("meta"):
            backbone = FishOmniBackbone(config.text).to(dtype)
            audio_decoder = FishOmniAudioDecoder(config).to(dtype)
        slots = {}
        for name in FROZEN_NAMES:
            key = backbone_to_checkpoint(name)
            if key not in keys:
                raise CheckpointError(f"{key} is not in the teacher checkpoint")
            param = backbone.model.embed_tokens.weight if "embed_tokens" in name else backbone.lm_head.weight
            slots[name] = (
                key,
                Slot(kind="copy", target=name, dtype=dtype, shape=tuple(param.shape)),
                _shard(teacher_dir, key),
            )
        return config, backbone, audio_decoder, slots
    spec = read_quant_spec(data)
    config = FishOmniConfig.from_dict(plain_config(data))
    keys = checkpoint_keys(teacher_dir)
    backbone, audio_decoder, dense = build_modules(config, dtype, keys, spec)
    plan = plan_checkpoint(backbone, audio_decoder, dense)
    slots = {}
    for name in FROZEN_NAMES:
        key = backbone_to_checkpoint(name)
        if key not in keys:
            raise CheckpointError(f"{key} is not in the teacher checkpoint")
        slots[name] = (key, plan[key], _shard(teacher_dir, key))
    return config, backbone, audio_decoder, slots


def load_teacher_frozen(teacher_dir, device, dtype: torch.dtype = torch.bfloat16) -> TeacherFrozen:
    teacher_dir = Path(teacher_dir)
    config, backbone, audio_decoder, slots = frozen_plan(teacher_dir, dtype)
    modules = {
        "model.embed_tokens.weight": backbone.model.embed_tokens.to_empty(device=device),
        "lm_head.weight": backbone.lm_head.to_empty(device=device),
    }
    for name, (key, slot, shard) in slots.items():
        tensor = _read(shard, key)
        _check(key, tensor, slot)
        with torch.no_grad():
            modules[name].weight.copy_(tensor)
    audio_decoder.to_empty(device=device)
    load_audio_decoder_weights(
        audio_decoder,
        iter_checkpoint_tensors(teacher_dir, skip_prefixes=(CHECKPOINT_BACKBONE_PREFIX, CHECKPOINT_LM_HEAD_KEY)),
    )
    tokenizer = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    return TeacherFrozen(
        config=config,
        tokenizer=tokenizer,
        embed_tokens=modules["model.embed_tokens.weight"],
        lm_head=modules["lm_head.weight"],
        audio_decoder=audio_decoder,
    )


def _shard(teacher_dir: Path, key: str) -> Path:
    """键所在的分片：有 index 查 weight_map，否则是单文件。"""
    index = teacher_dir / "model.safetensors.index.json"
    if index.is_file():
        return teacher_dir / json.loads(index.read_text(encoding="utf-8"))["weight_map"][key]
    return teacher_dir / "model.safetensors"


def _read(shard: Path, key: str) -> torch.Tensor:
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def _check(key: str, tensor: torch.Tensor, slot) -> None:
    """copy_ 会悄悄转 dtype，所以先比 dtype 和形状。"""
    if tensor.dtype != slot.dtype:
        raise CheckpointError(f"{key}: dtype {tensor.dtype} != {slot.dtype}")
    if tuple(tensor.shape) != slot.shape:
        raise CheckpointError(f"{key}: shape {tuple(tensor.shape)} != {slot.shape}")

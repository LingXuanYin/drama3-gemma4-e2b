"""学生引擎测试用的小号 checkpoint：假教师（int4 键名，见 teacher/tests/fake_checkpoint.py）、
Gemma decoder（student/tests/tiny.py 的随机 decoder）、假 codec，以及能认出三个特殊 token 的 tokenizer。
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from tokenizers import Tokenizer, models

from student.tests.tiny import gemma_config, random_decoder
from teacher.tests.fake_checkpoint import build_fake_checkpoint, write_checkpoint

GEMMA_PREFIX = "model.language_model."
# 假 codec：每帧 4 个 latent 步，每步 HOP // 4 个样本
HOP = 160
# build_drama3_prompt 要查的三个特殊 token，id 与假教师的 config 一致
SPECIAL_IDS = {"<|semantic:0|>": 40, "<|semantic:7|>": 47, "<|im_end|>": 63}


def write_teacher(directory, *, shards=None, garbage_experts=False) -> Path:
    """假教师 checkpoint。garbage_experts：专家权重换成形状和 dtype 都不对的垃圾。"""
    fake = build_fake_checkpoint(seed=7, dtype=torch.float32, variant="v1")
    tensors = dict(fake.tensors)
    if garbage_experts:
        for key in tensors:
            if ".mlp.experts." in key:
                tensors[key] = torch.zeros(3)
    directory = write_checkpoint(directory, tensors, fake.config, shards=shards)
    # write_checkpoint 写的 tokenizer 没有特殊 token，换成认得它们的
    vocab = {"[UNK]": 0, **SPECIAL_IDS}
    Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]")).save(str(directory / "tokenizer.json"))
    return directory


def write_gemma(directory, seed: int = 0) -> Path:
    """小号 Gemma checkpoint：键名带真实的前缀，config.json 只有 text_config。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    decoder = random_decoder(seed)
    tensors = {
        GEMMA_PREFIX + name: tensor.detach().clone().contiguous() for name, tensor in decoder.state_dict().items()
    }
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps({"text_config": gemma_config().to_dict()}), encoding="utf-8")
    return directory


class _FakeQuantizer:
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return indices[:, :1].float().repeat_interleave(4, dim=-1)


class _FakeDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.gain * latents.repeat_interleave(HOP // 4, dim=-1)


class FakeCodec(nn.Module):
    """假 codec：T 帧解成 T * HOP 个样本。只有一个参数，给 dtype 和 device 用。"""

    sample_rate = 16000

    def __init__(self) -> None:
        super().__init__()
        self.quantizer = _FakeQuantizer()
        self.decoder = _FakeDecoder()

"""学生模型测试用的小号构造。

decoder 是随机初始化的 Gemma4TextModel：几层、滑窗与全注意力混合、末尾几层与前面共享 KV、带 PLE；
教师侧的小号配置复用 teacher/tests/fake_checkpoint.py。
"""

import json
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt
from student.backbone import StudentBackbone
from teacher.tests.fake_checkpoint import tiny_config

# Gemma 宽度与教师 hidden（256）不同；滑窗远短于测试序列
DECODER_HIDDEN = 32
PLE_DIM = 8
SLIDING_WINDOW = 4
LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]
KV_SHARED_LAYERS = 2
VOCAB = 64


def teacher_text_config():
    """小号教师的文本 config（hidden 256、vocab 64）。"""
    data = {key: value for key, value in tiny_config().items() if key != "quantization_config"}
    return FishOmniConfig.from_dict(json.loads(json.dumps(data))).text


def gemma_config(sliding_window: int = SLIDING_WINDOW) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=VOCAB,
        hidden_size=DECODER_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        layer_types=list(LAYER_TYPES),
        sliding_window=sliding_window,
        num_kv_shared_layers=KV_SHARED_LAYERS,
        hidden_size_per_layer_input=PLE_DIM,
        vocab_size_per_layer_input=VOCAB,
        attn_implementation="sdpa",
    )


def random_decoder(seed: int, dtype: torch.dtype = torch.float32, *, sliding_window: int = SLIDING_WINDOW) -> Gemma4TextModel:
    """所有参数随机非零（norm 围绕 1），这样输出对每个权重都敏感。同一个 seed 换窗宽，权重完全相同。"""
    model = Gemma4TextModel(gemma_config(sliding_window))
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            noise = 0.1 * torch.randn(param.shape, generator=gen)
            param.copy_(1 + noise if "norm" in name else noise)
    return model.to(dtype)


def randomise_lora_b(backbone, seed: int = 1) -> None:
    """LoRA 的 B 随机化：零初始化时 LoRA 不起作用，输出和梯度的比较测不出东西。"""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in backbone.named_parameters():
            if name.endswith("lora_B"):
                param.copy_(0.1 * torch.randn(param.shape, generator=gen))


def gemma_backbone(
    seed: int = 0,
    *,
    decoder: Gemma4TextModel | None = None,
    decoder_dtype: torch.dtype = torch.float32,
    projection_dtype: torch.dtype | None = None,
    dtype: torch.dtype = torch.float32,
    output_input_rms: float = 1.0,
) -> StudentBackbone:
    """Gemma 学生：embed 与 lm_head 随机（代表教师的），decoder 随机或由调用方给。"""
    torch.manual_seed(seed)
    text = teacher_text_config()
    if decoder is None:
        decoder = random_decoder(seed, decoder_dtype)
    embed = nn.Embedding(text.vocab_size, text.hidden_size).to(dtype)
    lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False).to(dtype)
    return StudentBackbone.gemma(
        embed_tokens=embed,
        lm_head=lm_head,
        decoder=decoder,
        config=text,
        dtype=dtype,
        projection_dtype=projection_dtype,
        output_input_rms=output_input_rms,
    )


class PromptTokenizer:
    """build_drama3_prompt 要的最小词表：三个特殊 token 与小号 config 对齐，其余字符映到 3..29。"""

    SPECIAL = {"<|semantic:0|>": 40, "<|semantic:7|>": 47, "<|im_end|>": 63}

    def token_to_id(self, token: str) -> int | None:
        return self.SPECIAL.get(token)

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=[3 + ord(char) % 27 for char in text])


def make_prompt(config: FishOmniConfig, text: str, seed: int = 0) -> torch.Tensor:
    """带一段参考音频的提示行 [rows, 1 + num_codebooks]，音频行的码在 [0, codebook_size) 内。"""
    gen = torch.Generator().manual_seed(seed)
    codebooks = config.audio_decoder.num_codebooks
    codebook_size = config.audio_decoder.vocab_size
    codes = torch.randint(0, codebook_size, (codebooks, 3), generator=gen)
    return build_drama3_prompt(
        text, PromptTokenizer(), config, ["reference"], [codes]
    )

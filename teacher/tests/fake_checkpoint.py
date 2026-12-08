"""小号假 int4 checkpoint：键名、dtype、形状与真实 checkpoint 同构。

同一组权重还会解成稠密张量（fish-speech 原版 backbone 的命名），给原版 backbone 对照用。
只用 referee（测试里的裁判）和 fish-speech 原版代码，不 import teacher 的实现。
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.tower import (
    TOWER_CHECKPOINT_PREFIXES,
    FishOmniAudioDecoder,
)
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

from teacher.tests.referee import dense_reference, g_idx_for, qzeros_for, random_packed

HIDDEN = 256
VOCAB = 64
LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 64
LIN_KEY_HEADS, LIN_KEY_DIM, LIN_VAL_HEADS, LIN_VAL_DIM = 2, 64, 2, 128
# MOE_I 与 HIDDEN 故意不等（都是 128 的倍数）：w2 的两个维度写反时形状对不上，测试会变红
EXPERTS, TOP_K, MOE_I, SHARED_I = 8, 2, 384, 128
SEMANTIC_START, SEMANTIC_END, EOS = 40, 47, 63
DENSE_TARGETS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
]
QUANT_BLOCK = {
    "quant_method": "drama3-int4",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
    "experts": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True},
    "dense": {
        "quant_method": "gptq_marlin",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "targets": DENSE_TARGETS,
    },
}


QUANT_EXPERTS_ONLY = {key: value for key, value in QUANT_BLOCK.items() if key != "dense"}


def tiny_config(variant: str = "v1") -> dict:
    """与真实 config.json 同结构的小号配置（含 quantization_config）。v1 全量 int4，v2 experts-only。"""
    return {
        "architectures": ["FishOmniModel"],
        "model_type": "fish_omni",
        "dtype": "bfloat16",
        "audio_encoder_config": None,
        "speech_template_version": "reference-bracket-v1",
        "fish_schema_version": 1,
        "semantic_start_token_id": SEMANTIC_START,
        "semantic_end_token_id": SEMANTIC_END,
        "eos_token_id": EOS,
        "pad_token_id": 62,
        "audio_pad_token_id": 61,
        "text_config": {
            "model_type": "fish_omni_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": len(LAYER_TYPES),
            "layer_types": LAYER_TYPES,
            "mlp_layer_types": ["moe"] * len(LAYER_TYPES),
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 512,
            "attn_output_gate": True,
            "use_qk_norm": True,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25, "rope_type": "default"},
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": LIN_KEY_DIM,
            "linear_value_head_dim": LIN_VAL_DIM,
            "linear_num_key_heads": LIN_KEY_HEADS,
            "linear_num_value_heads": LIN_VAL_HEADS,
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": MOE_I,
            "shared_expert_intermediate_size": SHARED_I,
            "shared_expert_gate": True,
            "norm_topk_prob": True,
            "layernorm_zero_centered_gamma": True,
            "tie_word_embeddings": False,
        },
        "audio_decoder_config": {
            "model_type": "fish_qwen3_audio_decoder",
            "dim": HIDDEN,
            "intermediate_size": 512,
            "n_head": 4,
            "n_local_heads": 2,
            "head_dim": 64,
            "norm_eps": 1e-6,
            "rope_base": 10000.0,
            "rotary_percent": 0.25,
            "vocab_size": SEMANTIC_END - SEMANTIC_START + 1,
            "num_codebooks": 4,
            "shared_enrichment_layers": 1,
            "n_layer": 1,
            "vq_backbone_codebooks": 0,
            "vq_feature_placement": "backbone_partial",
            "text_dim": HIDDEN,
            "decoder_type": "codebook_mtp_shared",
            "rotary_interleaved": True,
            "attention_output_gate": True,
            "layernorm_zero_centered_gamma": True,
            "use_moe": False,
            "mtp_use_swa": False,
            "attention_qkv_bias": False,
            "attention_o_bias": False,
            "dropout": 0.0,
        },
        "quantization_config": json.loads(json.dumps(QUANT_BLOCK if variant == "v1" else QUANT_EXPERTS_ONLY)),
    }


@dataclass
class FakeCheckpoint:
    tensors: dict  # int4 checkpoint naming (incl. tower)
    dense: dict  # the same weights dequantized, fish-speech backbone naming (no tower)
    config: dict


def build_fake_checkpoint(seed: int, dtype: torch.dtype, variant: str = "v1") -> FakeCheckpoint:
    gen = torch.Generator().manual_seed(seed)
    counter = itertools.count(seed * 100000 + 1)
    tensors: dict = {}
    dense: dict = {}
    root = "model.language_model"
    quantize_attention = variant == "v1"

    def plain(name, shape, scale=0.05):
        value = (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)
        tensors[name] = value
        dense[name] = value

    def packed(prefix, n_out, k_in, quantize_dense):
        _, qweight, scales = random_packed(n_out, k_in, seed=next(counter))
        tensors[f"{prefix}.qweight"] = qweight
        tensors[f"{prefix}.scales"] = scales
        if quantize_dense:
            tensors[f"{prefix}.qzeros"] = qzeros_for(k_in, n_out)
            tensors[f"{prefix}.g_idx"] = g_idx_for(k_in)
        dense[f"{prefix}.weight"] = dense_reference(qweight, scales, dtype)

    def projection(prefix, n_out, k_in):
        """V1: attention / linear attention 投影是 int4；V2: 是 bf16 普通权重。"""
        if quantize_attention:
            packed(prefix, n_out, k_in, True)
        else:
            plain(f"{prefix}.weight", (n_out, k_in))

    plain(f"{root}.embed_tokens.weight", (VOCAB, HIDDEN))
    plain(f"{root}.norm.weight", (HIDDEN,))
    plain("lm_head.weight", (VOCAB, HIDDEN))
    for index, layer_type in enumerate(LAYER_TYPES):
        base = f"{root}.layers.{index}"
        plain(f"{base}.input_layernorm.weight", (HIDDEN,))
        plain(f"{base}.post_attention_layernorm.weight", (HIDDEN,))
        if layer_type == "full_attention":
            plain(f"{base}.self_attn.q_norm.weight", (HEAD_DIM,))
            plain(f"{base}.self_attn.k_norm.weight", (HEAD_DIM,))
            projection(f"{base}.self_attn.q_proj", HEADS * HEAD_DIM * 2, HIDDEN)
            projection(f"{base}.self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN)
            projection(f"{base}.self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN)
            projection(f"{base}.self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM)
        else:
            key_dim = LIN_KEY_HEADS * LIN_KEY_DIM
            value_dim = LIN_VAL_HEADS * LIN_VAL_DIM
            conv_dim = 2 * key_dim + value_dim
            plain(f"{base}.linear_attn.in_proj_b.weight", (LIN_VAL_HEADS, HIDDEN))
            plain(f"{base}.linear_attn.in_proj_a.weight", (LIN_VAL_HEADS, HIDDEN))
            plain(f"{base}.linear_attn.conv1d.weight", (conv_dim, 1, 4))
            plain(f"{base}.linear_attn.dt_bias", (LIN_VAL_HEADS,))
            plain(f"{base}.linear_attn.A_log", (LIN_VAL_HEADS,))
            plain(f"{base}.linear_attn.norm.weight", (LIN_VAL_DIM,))
            projection(f"{base}.linear_attn.in_proj_qkv", conv_dim, HIDDEN)
            projection(f"{base}.linear_attn.in_proj_z", value_dim, HIDDEN)
            projection(f"{base}.linear_attn.out_proj", HIDDEN, value_dim)
        plain(f"{base}.mlp.gate.weight", (EXPERTS, HIDDEN))
        plain(f"{base}.mlp.shared_expert.gate_proj.weight", (SHARED_I, HIDDEN))
        plain(f"{base}.mlp.shared_expert.up_proj.weight", (SHARED_I, HIDDEN))
        plain(f"{base}.mlp.shared_expert.down_proj.weight", (HIDDEN, SHARED_I))
        plain(f"{base}.mlp.shared_expert_gate.weight", (1, HIDDEN))
        for expert in range(EXPERTS):
            for proj, (n_out, k_in) in (
                ("gate_proj", (MOE_I, HIDDEN)),
                ("up_proj", (MOE_I, HIDDEN)),
                ("down_proj", (HIDDEN, MOE_I)),
            ):
                packed(f"{base}.mlp.experts.{expert}.{proj}", n_out, k_in, False)

    # tower: 名字从 fish-speech 的模块取，键名用 fish-speech 的前缀表
    audio = FishOmniAudioDecoder(_config(), dtype=torch.bfloat16)  # meta-free: small enough on CPU
    for name, param in audio.named_parameters():
        for old, new in TOWER_CHECKPOINT_PREFIXES.items():
            if name.startswith(new):
                tensors[old + name[len(new) :]] = (torch.randn(tuple(param.shape), generator=gen) * 0.05).to(torch.bfloat16)
                break
        else:
            raise AssertionError(f"no checkpoint prefix for tower parameter {name}")
    return FakeCheckpoint(tensors=tensors, dense=dense, config=tiny_config(variant))


def _config():
    return FishOmniConfig.from_dict(json.loads(json.dumps({k: v for k, v in tiny_config().items() if k != "quantization_config"})))


def write_checkpoint(directory, tensors, config, *, shards=None) -> Path:
    """写 config.json、tokenizer.json，以及权重（单文件，或按 shards=[[键...], ...] 分片并写 index.json）。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tokenizer = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.save(str(directory / "tokenizer.json"))
    if shards is None:
        save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
        return directory
    weight_map: dict[str, str] = {}
    for index, keys in enumerate(shards, start=1):
        name = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        save_file({key: tensors[key] for key in keys}, str(directory / name), metadata={"format": "pt"})
        for key in keys:
            weight_map.setdefault(key, name)
    index_doc = {"metadata": {}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index_doc), encoding="utf-8")
    return directory


def dense_backbone(dense: dict, dtype: torch.dtype) -> FishOmniBackbone:
    """fish-speech 原版 backbone（不做任何替换），用它自己的 load_backbone_weights 装稠密权重。"""
    from fish_speech.models.text2semantic.fish_omni.backbone import load_backbone_weights

    text = FishOmniConfig.from_dict(
        json.loads(json.dumps({k: v for k, v in tiny_config().items() if k != "quantization_config"}))
    ).text
    backbone = FishOmniBackbone(text, fp8_experts=False, dtype=dtype)
    load_backbone_weights(backbone, dense.items())
    return backbone.eval()

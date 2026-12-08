"""Gemma-4-E2B 文本 decoder 加载器（student/gemma.py）的测试。

参照模型：随机初始化的 Gemma4TextModel，state_dict 每一项都覆盖成随机值（默认初始化里 layer_scalar、norm 的 weight 都是 1，
填错位置测不出来）。写成 safetensors 时用真实 checkpoint 的键名前缀，并混入真实 checkpoint 里有、加载器不装的键：
两张 embedding 表、音频塔、视觉塔、两个投影、KV 共享层的假 k/v。
小号 config 的结构照真实 config：最后一层是 full_attention，两种 layer type 都出现在共享段之前，
use_double_wide_mlp=True，global_head_dim 与 head_dim 不等。
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from student.gemma import (
    GEMMA_DIR,
    CheckpointError,
    build_decoder,
    load_gemma_decoder,
    load_text_config,
    plan_checkpoint,
    read_header,
)

TEXT_CONFIG = {
    "model_type": "gemma4_text",
    "vocab_size": 64,
    "vocab_size_per_layer_input": 64,
    "hidden_size": 32,
    "hidden_size_per_layer_input": 8,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "global_head_dim": 16,
    "num_kv_shared_layers": 2,
    "use_double_wide_mlp": True,
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "sliding_window": 4,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
}
PREFIX = "model.language_model."
SHARED_LAYERS = (2, 3)  # 最后两层是 KV 共享层（num_kv_shared_layers=2）


def _reference(seed: int = 0) -> Gemma4TextModel:
    torch.manual_seed(seed)
    model = Gemma4TextModel(Gemma4TextConfig.from_dict(TEXT_CONFIG)).eval()
    with torch.no_grad():
        for tensor in model.state_dict(keep_vars=True).values():
            tensor.copy_(torch.randn_like(tensor) * 0.5)
    return model


def _checkpoint_tensors(reference: Gemma4TextModel) -> dict[str, torch.Tensor]:
    tensors = {PREFIX + name: tensor.detach().clone().contiguous() for name, tensor in reference.state_dict().items()}
    gen = torch.Generator().manual_seed(7)

    def junk(*shape):
        return torch.randn(*shape, generator=gen)

    for layer in SHARED_LAYERS:  # checkpoint 里有、模块里没有
        tensors[f"{PREFIX}layers.{layer}.self_attn.k_proj.weight"] = junk(8, 32)
        tensors[f"{PREFIX}layers.{layer}.self_attn.v_proj.weight"] = junk(8, 32)
        tensors[f"{PREFIX}layers.{layer}.self_attn.k_norm.weight"] = junk(16)
    tensors["model.audio_tower.layers.0.linear.weight"] = junk(4, 4)
    tensors["model.vision_tower.encoder.layers.0.mlp.weight"] = junk(4, 4)
    tensors["model.embed_audio.embedding_projection.weight"] = junk(32, 32)
    tensors["model.embed_vision.embedding_projection.weight"] = junk(32, 16)
    return tensors


def _write(directory: Path, tensors: dict[str, torch.Tensor]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": TEXT_CONFIG,
        "vision_config": {"model_type": "gemma4_vision"},
        "audio_config": {"model_type": "gemma4_audio"},
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def _inputs(seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    inputs_embeds = torch.randn(2, 6, TEXT_CONFIG["hidden_size"], generator=gen)
    per_layer_inputs = torch.randn(
        2, 6, TEXT_CONFIG["num_hidden_layers"], TEXT_CONFIG["hidden_size_per_layer_input"], generator=gen
    )
    return inputs_embeds, per_layer_inputs


def test_loaded_decoder_matches_reference_on_same_inputs(tmp_path):
    reference = _reference()
    ckpt = _write(tmp_path, _checkpoint_tensors(reference))
    loaded = load_gemma_decoder(ckpt, device="cpu", dtype=torch.float32)
    inputs_embeds, per_layer_inputs = _inputs()
    with torch.no_grad():
        want = reference(
            inputs_embeds=inputs_embeds, per_layer_inputs=per_layer_inputs, use_cache=False
        ).last_hidden_state
        got = loaded(inputs_embeds=inputs_embeds, per_layer_inputs=per_layer_inputs, use_cache=False).last_hidden_state
    assert torch.isfinite(want).all()
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_bf16_load_keeps_rotary_in_float32_and_is_eval_sdpa(tmp_path):
    """真卡用 bf16 装：rotary 的 inv_freq 必须在转完 dtype 之后重建（否则降成 bf16），eval、sdpa。"""
    loaded = load_gemma_decoder(
        _write(tmp_path, _checkpoint_tensors(_reference())), device="cpu", dtype=torch.bfloat16
    )
    inv_freqs = [t for name, t in loaded.rotary_emb.named_buffers() if name.endswith("inv_freq")]
    assert inv_freqs and all(t.dtype == torch.float32 for t in inv_freqs)
    assert all(p.dtype == torch.bfloat16 for p in loaded.parameters())
    assert not loaded.training
    assert loaded.config._attn_implementation == "sdpa"


def test_missing_key_raises(tmp_path):
    tensors = _checkpoint_tensors(_reference())
    del tensors[PREFIX + "layers.0.layer_scalar"]
    with pytest.raises(CheckpointError):
        load_gemma_decoder(_write(tmp_path, tensors), device="cpu", dtype=torch.float32)


def test_unknown_key_raises(tmp_path):
    tensors = _checkpoint_tensors(_reference())
    tensors[PREFIX + "layers.0.self_attn.rotary.weight"] = torch.zeros(3)  # 模块里没有，也不在跳过集合里
    with pytest.raises(CheckpointError):
        load_gemma_decoder(_write(tmp_path, tensors), device="cpu", dtype=torch.float32)


def test_shape_mismatch_raises(tmp_path):
    tensors = _checkpoint_tensors(_reference())
    key = PREFIX + "layers.1.self_attn.q_proj.weight"
    tensors[key] = tensors[key][:-1].contiguous()  # 少一行
    with pytest.raises(CheckpointError):
        load_gemma_decoder(_write(tmp_path, tensors), device="cpu", dtype=torch.float32)


REAL_CKPT = GEMMA_DIR / "model.safetensors"


@pytest.mark.skipif(not REAL_CKPT.is_file(), reason=f"{REAL_CKPT} not present")
def test_real_checkpoint_keys_all_have_a_home():
    """只读文件头：2011 个键每个都有归属；装进来 538 个键、1,877,105,920 个参数（不含 embedding 表）。"""
    config = load_text_config(GEMMA_DIR)
    header = read_header(REAL_CKPT)
    plan = plan_checkpoint(config, header)  # 未知键、缺槽、形状不符都在这里报错
    assert len(header) == 2011
    assert len(plan.fill) == 538
    assert {group: len(keys) for group, keys in plan.skipped.items()} == {
        "embed_tokens": 1,
        "embed_tokens_per_layer": 1,
        "kv_shared": 60,
        "audio_tower": 751,
        "vision_tower": 658,
        "embed_audio": 1,
        "embed_vision": 1,
    }
    params = sum(p.numel() for p in build_decoder(config, device="meta").parameters())
    assert params == 1_877_105_920


@pytest.mark.skipif(not REAL_CKPT.is_file(), reason=f"{REAL_CKPT} not present")
def test_cli_reports_loaded_params_and_skipped_groups(capsys):
    from student.gemma import main

    main()
    out = capsys.readouterr().out
    assert "1,877,105,920" in out
    for group in ("embed_tokens_per_layer", "kv_shared", "audio_tower", "vision_tower"):
        assert group in out


@pytest.mark.skipif(not REAL_CKPT.is_file(), reason=f"{REAL_CKPT} not present")
def test_sliding_window_override_is_in_every_sliding_layer_of_the_built_decoder():
    """Gemma4 的注意力层构造时把 config.sliding_window 存进 self.sliding_window：窗宽必须在建模型之前替换。"""
    for window, expected in ((None, 512), (4096, 4096)):
        config = load_text_config(GEMMA_DIR, sliding_window=window)
        assert config.sliding_window == expected
        decoder = build_decoder(config, device="meta")
        sliding = [layer.self_attn.sliding_window for layer in decoder.layers if layer.self_attn.is_sliding]
        assert len(sliding) == 28 and set(sliding) == {expected}
    with pytest.raises(ValueError, match="positive"):
        load_text_config(GEMMA_DIR, sliding_window=0)

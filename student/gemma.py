"""Gemma-4-E2B 文本 decoder 的加载：只装 35 层 decoder、final norm 和 PLE 投影。

checkpoint 的键名带前缀 model.language_model.。每个键要么映到模块的一个参数或持久 buffer，要么在明确列出的跳过集合里（不读张量）。
建模永远在 meta 设备上（不占内存）；to_empty 之后非持久 buffer（rotary 的 inv_freq）是垃圾值，要重建。
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, Gemma4TextRotaryEmbedding

GEMMA_DIR = Path("D:/drama3_data/models/gemma-4-E2B")
LM_PREFIX = "model.language_model."
# 整组不装：音频塔、视觉塔和它们的投影
SKIP_PREFIXES = ("model.audio_tower.", "model.vision_tower.", "model.embed_audio.", "model.embed_vision.")
# 两张 embedding 大表：不实例化、不读取
EMBED_GROUPS = {
    LM_PREFIX + "embed_tokens.weight": "embed_tokens",
    LM_PREFIX + "embed_tokens_per_layer.weight": "embed_tokens_per_layer",
}
KV_SHARED_PROJS = ("k_proj", "v_proj", "k_norm")


class CheckpointError(ValueError):
    """checkpoint 与模型结构对不上：缺键、多出不认识的键、形状不符。"""


@dataclass(frozen=True)
class Plan:
    fill: dict[str, str]  # checkpoint 键 -> 模型 state_dict 键
    skipped: dict[str, list[str]]  # 跳过组 -> 键名


def load_text_config(ckpt_dir, *, sliding_window: int | None = None) -> Gemma4TextConfig:
    """sliding_window：给了就替换 config 里的滑窗宽度（Gemma-4-E2B 原生 512）。必须在建模型之前定：
    Gemma4 的注意力层构造时就把 config.sliding_window 存进 self.sliding_window，建好之后再改 config 不会生效。"""
    data = json.loads((Path(ckpt_dir) / "config.json").read_text(encoding="utf-8"))
    config = Gemma4TextConfig.from_dict(data["text_config"])
    config._attn_implementation = "sdpa"  # 显式指定，不靠 transformers 的默认解析
    if sliding_window is not None:
        if int(sliding_window) < 1:
            raise ValueError(f"sliding_window must be positive; got {sliding_window}")
        config.sliding_window = int(sliding_window)
    return config


def read_header(path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """只读文件头：键 -> (dtype, 形状)。"""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {key: (f.get_slice(key).get_dtype(), tuple(f.get_slice(key).get_shape())) for key in f.keys()}


def plan_checkpoint(config: Gemma4TextConfig, header: dict[str, tuple[str, tuple[int, ...]]]) -> Plan:
    """逐键对照文件头：每个键要么映到模块的一个槽且形状相符，要么在跳过集合里；
    模型的每个参数和持久 buffer 恰好有一个键。全部在读第一个张量之前完成。"""
    shapes = {name: tuple(t.shape) for name, t in build_decoder(config, device="meta").state_dict().items()}
    shared_kv = _kv_shared_keys(config)
    fill: dict[str, str] = {}
    skipped: dict[str, list[str]] = {}
    for key in sorted(header):
        group = _skip_group(key, shared_kv)
        if group is not None:
            skipped.setdefault(group, []).append(key)
            continue
        name = key[len(LM_PREFIX) :] if key.startswith(LM_PREFIX) else None
        if name not in shapes:
            raise CheckpointError(f"checkpoint key {key!r} has no slot in the decoder")
        if header[key][1] != shapes[name]:
            raise CheckpointError(f"{key}: shape {header[key][1]} != {shapes[name]}")
        fill[key] = name
    missing = sorted(set(shapes) - set(fill.values()))
    if missing:
        raise CheckpointError(f"{len(missing)} decoder slots have no checkpoint key, e.g. {missing[:6]}")
    return Plan(fill=fill, skipped=skipped)


def _kv_shared_keys(config) -> frozenset[str]:
    """KV 共享层（kv_sharing_modes 为 reuse）的 k/v/k_norm：checkpoint 里有，模块里没有。"""
    return frozenset(
        f"{LM_PREFIX}layers.{i}.self_attn.{proj}.weight"
        for i, mode in enumerate(config.kv_sharing_modes)
        if mode == "reuse"
        for proj in KV_SHARED_PROJS
    )


def _skip_group(key: str, shared_kv: frozenset[str]) -> str | None:
    if key in EMBED_GROUPS:
        return EMBED_GROUPS[key]
    if key.startswith(SKIP_PREFIXES):
        return key.split(".")[1]
    if key in shared_kv:
        return "kv_shared"
    return None


def _materialize(model: Gemma4TextModel, config: Gemma4TextConfig, device) -> Gemma4TextModel:
    """to_empty 之后重建非持久 buffer：rotary 的 inv_freq 在 meta 上只是形状，to_empty 后是垃圾值。"""
    model.to_empty(device=device)
    model.rotary_emb = Gemma4TextRotaryEmbedding(config, device=device)
    return model


def build_decoder(config: Gemma4TextConfig, *, device="meta") -> Gemma4TextModel:
    """只建文本 decoder：先在 meta 上构造（不占内存），再把两张 embedding 表置空。
    device 非 meta 时 to_empty 过去，权重未初始化，由 load_gemma_decoder 填。"""
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    model.embed_tokens = None
    model.embed_tokens_per_layer = None
    if device != "meta":
        model = _materialize(model, config, device)
    return model


def load_gemma_decoder(ckpt_dir=GEMMA_DIR, *, device="cpu", dtype=torch.bfloat16, sliding_window: int | None = None) -> Gemma4TextModel:
    ckpt_dir = Path(ckpt_dir)
    config = load_text_config(ckpt_dir, sliding_window=sliding_window)
    path = ckpt_dir / "model.safetensors"
    plan = plan_checkpoint(config, read_header(path))  # 先校验，不读张量
    model = _materialize(build_decoder(config, device="meta").to(dtype), config, device)
    targets = model.state_dict(keep_vars=True)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key, name in plan.fill.items():
            with torch.no_grad():
                targets[name].copy_(f.get_tensor(key))
    return model.eval()


def main() -> None:
    """打印装进来的参数量和跳过的组。只读文件头和 meta 模型，不读权重。"""
    config = load_text_config(GEMMA_DIR)
    header = read_header(GEMMA_DIR / "model.safetensors")
    plan = plan_checkpoint(config, header)
    model = build_decoder(config, device="meta")
    total = sum(p.numel() for p in model.parameters())
    layers = sum(p.numel() for name, p in model.named_parameters() if name.startswith("layers."))
    loaded_bytes = 2 * sum(math.prod(header[key][1]) for key in plan.fill)  # 全部是 bf16
    print(f"装进来：{len(plan.fill)} 个键，{total:,} 个参数")
    print(f"  decoder 层 layers.0-34：{layers:,}")
    print(f"  其他（final norm、PLE 投影）：{total - layers:,}")
    print(f"  bf16 字节数（含 layer_scalar 持久 buffer）：{loaded_bytes:,}（{loaded_bytes / 2**30:.2f} GiB）")
    print("跳过（只读文件头，不读张量）：")
    for group, keys in plan.skipped.items():
        print(f"  {group}：{len(keys)} 个键，{sum(math.prod(header[key][1]) for key in keys):,} 个参数")


if __name__ == "__main__":
    main()

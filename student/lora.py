"""Gemma decoder 的 LoRA（不引入 peft）：包住 nn.Linear，输出是 base(x) + B(A(x)) * alpha / rank。

A、B 是 fp32，不管 base 什么精度；输出转回 base 的输出精度。B 零初始化，所以刚加上时输出和没加时逐位一致。
配置记在 backbone.lora 上：{"rank", "alpha", "layers"}，层号从小到大。
"""

import math

import torch
from torch import Tensor, nn

# 每个 decoder 层上加 LoRA 的投影（相对于 decoder 层）
TARGETS = ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ALL_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
TARGET_PRESETS = {"default": TARGETS, "all": ALL_TARGETS}
LORA_NAMES = ("lora_A", "lora_B")  # 参数名的末段：学生目录靠它认出 LoRA 参数


def resolve_targets(targets) -> tuple[str, ...]:
    if targets is None:
        return TARGETS
    if isinstance(targets, str):
        if targets not in TARGET_PRESETS:
            raise ValueError(f"unknown lora targets preset {targets!r}; expected one of {tuple(TARGET_PRESETS)}")
        return TARGET_PRESETS[targets]
    resolved = tuple(str(item) for item in targets)
    if not resolved:
        raise ValueError("LoRA needs at least one target projection")
    return resolved


def is_lora_key(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in LORA_NAMES


def lora_config(backbone) -> dict | None:
    """backbone 上的 LoRA 配置；没有 LoRA 时 None。"""
    return getattr(backbone, "lora", None)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        # A 用 kaiming-uniform（a = √5）的界，在 CPU 上按 generator 取，所以同一个 seed 在哪个设备上都是同一组数
        bound = 1 / math.sqrt(base.in_features)
        init_a = torch.empty(rank, base.in_features, dtype=torch.float32).uniform_(-bound, bound, generator=generator)
        device = base.weight.device
        self.lora_A = nn.Parameter(init_a.to(device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> Tensor:  # 音频解码器直接读 wqkv.weight（建 cache、取精度）
        return self.base.weight

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.T @ self.lora_B.T) * (self.alpha / self.rank)
        return (y.to(delta.dtype) + delta).to(y.dtype)


def apply_lora(backbone, *, rank: int, alpha: float, layers, seed: int, targets=None) -> None:
    """给 backbone 的 decoder 层加 LoRA，配置记在 backbone.lora 上。
    rank < 1、层号为空、重复、超出范围，或 backbone 已经有 LoRA：报 ValueError，什么都不改。
    Gemma4 KV 共享层没有 k_proj / v_proj 时自动跳过这两项。"""
    if rank < 1:
        raise ValueError(f"LoRA rank must be at least 1; got {rank}")
    if not (math.isfinite(alpha) and alpha > 0):  # 0 让 LoRA 永远不起作用，nan/inf 要到训练里才现形
        raise ValueError(f"LoRA alpha must be a positive finite number; got {alpha}")
    if lora_config(backbone) is not None:
        raise ValueError("the backbone already has LoRA; a second set is refused")
    target_list = resolve_targets(targets)
    layers = sorted(int(index) for index in layers)
    if not layers:
        raise ValueError("LoRA needs at least one decoder layer")
    if len(set(layers)) != len(layers):
        raise ValueError(f"LoRA layers repeat: {layers}")
    decoder_layers = backbone.core.decoder.layers
    outside = [index for index in layers if not 0 <= index < len(decoder_layers)]
    if outside:
        raise ValueError(f"LoRA layers out of range for {len(decoder_layers)} decoder layers: {outside}")
    sites = []
    for index in layers:
        for target in target_list:
            parent_name, attr = target.rsplit(".", 1)
            parent = decoder_layers[index].get_submodule(parent_name)
            module = getattr(parent, attr, None)
            if module is None and attr in ("k_proj", "v_proj") and (
                getattr(parent, "is_kv_shared_layer", False) or attr == "v_proj"
            ):
                continue
            if not isinstance(module, nn.Linear):
                raise ValueError(f"layer {index} {target} is not an nn.Linear")
            sites.append((parent, attr))
    if not sites:
        raise ValueError("LoRA matched zero linear modules")
    generator = torch.Generator().manual_seed(seed)
    for parent, attr in sites:  # 顺序固定（层号从小到大），同一个 seed 得到同样的 A
        setattr(parent, attr, LoRALinear(getattr(parent, attr), int(rank), float(alpha), generator))
    config = {"rank": int(rank), "alpha": float(alpha), "layers": layers}
    if target_list != TARGETS:
        config["targets"] = list(target_list)
    backbone.lora = config


def merge_lora(backbone) -> int:
    """把 LoRA 合进基座权重（W += alpha/rank · B A，fp32 里算再转回 W 的精度），LoRALinear 换回原来的 nn.Linear，
    backbone.lora 置 None。第 3 级从第 2 级的 checkpoint 热启时用。返回合并的模块数；没有 LoRA 时 0。"""
    if lora_config(backbone) is None:
        return 0
    sites = [(parent, attr, module) for parent in backbone.core.decoder.modules()
             for attr, module in list(parent.named_children()) if isinstance(module, LoRALinear)]
    with torch.no_grad():
        for parent, attr, module in sites:
            weight = module.base.weight
            delta = (module.lora_B.float() @ module.lora_A.float()) * (module.alpha / module.rank)
            weight.copy_((weight.float() + delta.to(weight.device)).to(weight.dtype))
            setattr(parent, attr, module.base)
    backbone.lora = None
    return len(sites)


# 音频解码器（tower）每个 TowerLayer 上加 LoRA 的线性层：hidden 进 tower 的入口 eh_proj，和 block 里的全部投影。
# w2 是 FP32OutputLinear（fp16 输入时输出 fp32）：LoRALinear 的输出跟 base 的输出精度走，不会被压回 fp16。
TOWER_TARGETS = (
    "eh_proj",
    "transformer_layer.attention.wqkv",
    "transformer_layer.attention.wo",
    "transformer_layer.feed_forward.w1",
    "transformer_layer.feed_forward.w2",
    "transformer_layer.feed_forward.w3",
)


def apply_tower_lora(audio_decoder, *, rank: int, alpha: float, seed: int) -> None:
    """给音频解码器的全部 TowerLayer（shared + residual）加 LoRA，配置记在 audio_decoder.lora 上。
    spec 第 33 条的退路：解冻音频解码器（这里只训低秩增量，基座权重不动）。"""
    if rank < 1:
        raise ValueError(f"tower LoRA rank must be at least 1; got {rank}")
    if not (math.isfinite(alpha) and alpha > 0):
        raise ValueError(f"tower LoRA alpha must be a positive finite number; got {alpha}")
    if getattr(audio_decoder, "lora", None) is not None:
        raise ValueError("the audio decoder already has LoRA; a second set is refused")
    generator = torch.Generator().manual_seed(seed)
    for layer in (*audio_decoder.shared_layers, *audio_decoder.residual_layers):
        for target in TOWER_TARGETS:
            parent_name, _, attr = target.rpartition(".")
            parent = layer.get_submodule(parent_name) if parent_name else layer
            module = getattr(parent, attr)
            if not isinstance(module, nn.Linear):
                raise ValueError(f"tower {target} is not an nn.Linear")
            setattr(parent, attr, LoRALinear(module, int(rank), float(alpha), generator))
    audio_decoder.lora = {"rank": int(rank), "alpha": float(alpha)}


def tower_lora_state(audio_decoder) -> dict[str, Tensor]:
    """音频解码器上的 LoRA 参数（名字相对于 audio_decoder）；没有 LoRA 时空。"""
    return {name: param for name, param in audio_decoder.named_parameters() if is_lora_key(name)}

"""教师模型加载：routed experts 是 int4，其余按 checkpoint 实际情况决定。

两种 checkpoint：
  V1  全量 int4：routed experts + attention / linear attention 投影（config 的 dense.targets 列出它们）
  V2  experts-only int4：只有 routed experts（config 没有 dense 或 dense.targets 为空）
哪个投影是 int4 由 checkpoint 里有没有 <投影>.qweight 决定，再和 config.json 的 quantization_config 对照，对不上就报错。
稠密 int4 投影在加载时解包一次，写进普通 nn.Linear，所以 V1 与 V2 运行时走同一条路径；routed experts 仍是 int4，
在 forward 里解包（见 teacher/int4.py）。其余张量（shared expert、gate、embedding、lm_head、tower）按 bf16 原样装。

plan_checkpoint 是唯一的键名映射（键名 -> Slot：去处、dtype、shape），只看模块结构，不读权重。
load_teacher 按计划流式填槽：逐分片、逐张量读出，拷进目标 device 后即释放，不把整份权重同时留在主机内存里。
real-index 检查也用 plan_checkpoint。tower 仍用 fish-speech 的 load_audio_decoder_weights。
fish-speech 的 load_backbone_weights 不认 qweight / scales，所以 backbone 自己填。
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import Tensor, nn

from fish_speech.models.text2semantic.fish_omni.backbone import (
    CHECKPOINT_BACKBONE_PREFIX,
    CHECKPOINT_LM_HEAD_KEY,
    FishOmniBackbone,
)
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.model import (
    AUDIO_DECODER_PREFIXES,
    FishOmniModel,
    iter_checkpoint_tensors,
)
from fish_speech.models.text2semantic.fish_omni.tower import (
    TOWER_CHECKPOINT_PREFIXES,
    FishOmniAudioDecoder,
    load_audio_decoder_weights,
)

from teacher.int4 import GROUP, Int4MoEExperts, unpack_int4

QUANT_METHOD = "drama3-int4"
# 打包的 zero point 8：每个 nibble 都是 8，位型 0x88888888 当作 int32
PACKED_EIGHTS = -2004318072
PROJECTIONS_BY_LAYER = {
    "full_attention": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "linear_attention": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
}
DENSE_PROJECTIONS = frozenset(p for group in PROJECTIONS_BY_LAYER.values() for p in group)
EXPERT_PART = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
LAYER_RELATIVE = re.compile(r"model\.layers\.\d+\.(.+)")


class CheckpointError(ValueError):
    """checkpoint 与模型结构对不上：缺键、多键、键重复、形状或 dtype 不符、不变式不成立、与 config 不一致。"""


@dataclass(frozen=True)
class QuantSpec:
    """config.json 的 quantization_config 里我们认的部分。dense_targets 为空即 experts-only。"""

    dense_targets: frozenset


@dataclass(frozen=True)
class Slot:
    """checkpoint 张量的去处。

    kind = "copy"          填进 target（普通参数或 int4 expert buffer）；expert >= 0 时只填那个专家的一块
    kind = "dense"         稠密 int4 投影的 qweight / scales（part 指明是哪一块）；两块到齐后解包进 target（module.weight）
    kind = "check_qzeros"  校验打包的 zero point 全是 8，不存
    kind = "check_g_idx"   校验 g_idx == arange(K) // 128，不存
    kind = "tower"         由 fish-speech 的 load_audio_decoder_weights 填
    dtype / shape 是 checkpoint 里这个张量必须有的样子（普通张量按 bf16 存）。
    """

    kind: str
    target: str = ""
    module: str = ""
    expert: int = -1
    part: str = "whole"  # gate / up / down / qweight / scales / whole
    dtype: torch.dtype = torch.bfloat16
    shape: tuple = ()


def backbone_to_checkpoint(name: str) -> str:
    if name == "lm_head" or name.startswith("lm_head."):
        return name
    if name.startswith("model."):
        return CHECKPOINT_BACKBONE_PREFIX + name[len("model.") :]
    raise CheckpointError(f"backbone name {name!r} has no checkpoint prefix")


def tower_to_checkpoint(name: str) -> str:
    for old, new in TOWER_CHECKPOINT_PREFIXES.items():
        if name.startswith(new):
            return old + name[len(new) :]
    raise CheckpointError(f"tower parameter {name!r} has no checkpoint prefix")


def read_quant_spec(data: dict) -> QuantSpec:
    """校验 quantization_config：experts 必须是 gptq int4；dense 可缺省或 targets 为空（experts-only）。"""
    quant = data.get("quantization_config")
    if quant is None:
        raise CheckpointError("config.json has no quantization_config; not an int4 checkpoint")
    want = {"quant_method": QUANT_METHOD, "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False}
    if {key: quant.get(key) for key in want} != want:
        raise CheckpointError(f"quantization_config {quant} is not the {QUANT_METHOD} int4 format")
    if quant.get("experts") != {"quant_method": "gptq", "bits": 4, "group_size": GROUP, "sym": True}:
        raise CheckpointError(f"experts quantization {quant.get('experts')} is not gptq int4")
    dense = quant.get("dense")
    if dense is None:
        return QuantSpec(dense_targets=frozenset())
    dense_want = {"quant_method": "gptq_marlin", "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False}
    if {key: dense.get(key) for key in dense_want} != dense_want:
        raise CheckpointError(f"dense quantization {dense} is not gptq_marlin int4")
    targets = dense.get("targets")
    if not isinstance(targets, list) or len(set(targets)) != len(targets):
        raise CheckpointError(f"dense.targets {targets!r} must be a list without repeats")
    unknown = sorted(set(targets) - DENSE_PROJECTIONS)
    if unknown:
        raise CheckpointError(f"dense.targets {unknown} are not attention / linear attention projections")
    return QuantSpec(dense_targets=frozenset(targets))


def plain_config(data: dict) -> dict:
    return {key: value for key, value in data.items() if key != "quantization_config"}


def checkpoint_keys(checkpoint_dir: Path) -> set[str]:
    """只读键名：有 index 用 index 的 weight_map，否则读 model.safetensors 的文件头。"""
    index = checkpoint_dir / "model.safetensors.index.json"
    if index.is_file():
        return set(json.loads(index.read_text(encoding="utf-8"))["weight_map"])
    with safe_open(str(checkpoint_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        return set(f.keys())


def quantize_by_presence(backbone: FishOmniBackbone, keys: set[str], spec: QuantSpec) -> frozenset[str]:
    """按 checkpoint 里实际有没有 <投影>.qweight 决定稠密 int4 投影，再和 spec 对照；routed experts 换成 Int4MoEExperts。

    有 qweight 的 nn.Linear 名字必须在 spec.dense_targets 里。它保持 nn.Linear（bf16），由 _fill_backbone 解包填入。
    spec 列出的投影必须全部有 qweight；experts 必须全部是 int4。返回稠密 int4 投影的模块名。
    """
    dense: set[str] = set()
    for name, module in list(backbone.named_modules()):
        if not isinstance(module, nn.Linear) or f"{backbone_to_checkpoint(name)}.qweight" not in keys:
            continue
        match = LAYER_RELATIVE.fullmatch(name)
        if match is None or match.group(1) not in spec.dense_targets:
            raise CheckpointError(
                f"{name} has a qweight in the checkpoint, but quantization_config does not quantize it"
            )
        if module.in_features % GROUP or module.out_features % 8:
            raise CheckpointError(
                f"{name}: {module.in_features} x {module.out_features} cannot be GPTQ-packed"
            )
        dense.add(name)
    for index, layer_type in enumerate(backbone.config.layer_types):
        for proj in PROJECTIONS_BY_LAYER[layer_type]:
            if proj in spec.dense_targets and f"model.layers.{index}.{proj}" not in dense:
                raise CheckpointError(
                    f"quantization_config quantizes model.layers.{index}.{proj}, "
                    "but the checkpoint has no qweight for it"
                )
    cfg = backbone.config
    for index, layer in enumerate(backbone.model.layers):
        probe = f"{backbone_to_checkpoint(f'model.layers.{index}.mlp.experts')}.0.gate_proj.qweight"
        if probe not in keys:
            raise CheckpointError(f"layer {index}: routed experts have no int4 qweight in the checkpoint")
        layer.mlp.experts = Int4MoEExperts(
            cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, device="meta"
        )
    return frozenset(dense)


def build_modules(config: FishOmniConfig, dtype: torch.dtype, keys: set[str], spec: QuantSpec):
    """meta 设备上的模块树（不分配内存）：backbone、tower，以及稠密 int4 投影的模块名。"""
    with torch.device("meta"):
        backbone = FishOmniBackbone(config.text, fp8_experts=False, dtype=dtype)
        audio_decoder = FishOmniAudioDecoder(config, dtype=dtype)
    dense = quantize_by_presence(backbone, keys, spec)
    return backbone, audio_decoder, dense


def plan_checkpoint(
    backbone: FishOmniBackbone, audio_decoder: FishOmniAudioDecoder, dense: frozenset[str]
) -> dict[str, Slot]:
    """checkpoint 键名 -> Slot。键映到两个槽、或者某个参数/buffer 没有键，都在这里报错。

    dense 里的投影，其 weight 不是 checkpoint 的键（由 qweight 与 scales 解包得到），所以不进普通参数槽。
    """
    plan: dict[str, Slot] = {}

    def claim(key: str, slot: Slot) -> None:
        if key in plan:
            raise CheckpointError(f"checkpoint key {key!r} maps to two slots")
        plan[key] = slot

    for name in sorted(dense):
        module = backbone.get_submodule(name)
        k, n = module.in_features, module.out_features
        base = backbone_to_checkpoint(name)
        target = f"{name}.weight"
        claim(f"{base}.qweight", Slot("dense", target, name, part="qweight", dtype=torch.int32, shape=(k // 8, n)))
        claim(f"{base}.scales", Slot("dense", target, name, part="scales", dtype=torch.float16, shape=(k // GROUP, n)))
        claim(f"{base}.qzeros", Slot("check_qzeros", module=name, dtype=torch.int32, shape=(k // GROUP, n // 8)))
        claim(f"{base}.g_idx", Slot("check_g_idx", module=name, dtype=torch.int32, shape=(k,)))

    int4_owners: set[str] = set()
    for module_name, module in backbone.named_modules():
        if isinstance(module, Int4MoEExperts):
            int4_owners.add(module_name)
            base = backbone_to_checkpoint(module_name)
            for expert in range(module.num_experts):
                for proj, part in EXPERT_PART.items():
                    target = "w2" if part == "down" else "w13"
                    for field, dtype in (("qweight", torch.int32), ("scales", torch.float16)):
                        buffer = getattr(module, f"{target}_{field}")
                        rows, cols = buffer.shape[1], buffer.shape[2]
                        shape = (rows, cols // 2) if part in ("gate", "up") else (rows, cols)
                        claim(
                            f"{base}.{expert}.{proj}.{field}",
                            Slot("copy", f"{module_name}.{target}_{field}", module_name, expert, part, dtype, shape),
                        )

    derived = {f"{name}.weight" for name in dense}
    for name, tensor in itertools.chain(backbone.named_parameters(), backbone.named_buffers()):
        if name in derived or name.rsplit(".", 1)[0] in int4_owners:
            continue
        claim(backbone_to_checkpoint(name), Slot("copy", name, shape=tuple(tensor.shape)))

    for name, tensor in audio_decoder.named_parameters():
        claim(tower_to_checkpoint(name), Slot("tower", name, shape=tuple(tensor.shape)))
    return plan


def _require(key: str, tensor: Tensor, slot: Slot) -> None:
    """copy_ 会悄悄转 dtype，所以先比 dtype 和 shape。"""
    if tensor.dtype != slot.dtype:
        raise CheckpointError(f"{key}: dtype {tensor.dtype} != {slot.dtype}")
    if tuple(tensor.shape) != slot.shape:
        raise CheckpointError(f"{key}: shape {tuple(tensor.shape)} != {slot.shape}")


def _fill_copy(key: str, slot: Slot, tensor: Tensor, targets: dict, filled: set) -> None:
    slot_id = (slot.target, slot.expert, slot.part)
    if slot_id in filled:
        raise CheckpointError(f"backbone slot {slot_id} filled twice (at {key!r})")
    filled.add(slot_id)
    buffer = targets[slot.target]
    if slot.expert < 0:
        view = buffer
    else:
        view = buffer[slot.expert]
        if slot.part == "gate":  # w13 的列：先 gate 再 up（输出轴 N 在最后）
            view = view[..., : view.shape[-1] // 2]
        elif slot.part == "up":
            view = view[..., view.shape[-1] // 2 :]
    if tuple(view.shape) != slot.shape:
        raise CheckpointError(f"{key}: target view {tuple(view.shape)} != planned {slot.shape}")
    _require(key, tensor, slot)
    view.copy_(tensor)


def _fill_dense(key: str, slot: Slot, tensor: Tensor, targets: dict, pending: dict[str, dict[str, Tensor]]) -> None:
    """稠密 int4 投影：qweight 与 scales 到齐后，在目标 device 上解包进 module.weight，一次。

    一个投影的两块通常在同一分片；跨分片时先到的那块留在 pending 里，直到另一块到齐。
    """
    _require(key, tensor, slot)
    weight = targets[slot.target]
    group = pending.setdefault(slot.module, {})
    if slot.part in group:
        raise CheckpointError(f"{key}: dense piece {slot.part} appears twice")
    group[slot.part] = tensor.to(weight.device)
    if len(group) == 2:
        weight.copy_(unpack_int4(group["qweight"], group["scales"], weight.dtype))
        del pending[slot.module]


@torch.no_grad()
def _fill_backbone(backbone: FishOmniBackbone, plan: dict[str, Slot], checkpoint_dir: Path) -> None:
    """逐分片、逐张量流式读 backbone 的张量：键必须在计划里、只出现一次；每个槽恰好填一次；缺键报错。"""
    targets = dict(backbone.named_parameters())
    targets.update(backbone.named_buffers())
    seen: set[str] = set()
    filled: set[tuple[str, int, str]] = set()
    pending: dict[str, dict[str, Tensor]] = {}
    for key, tensor in iter_checkpoint_tensors(checkpoint_dir, skip_prefixes=AUDIO_DECODER_PREFIXES):
        slot = plan.get(key)
        if slot is None or slot.kind == "tower":
            raise CheckpointError(f"checkpoint key {key!r} has no backbone slot")
        if key in seen:
            raise CheckpointError(f"checkpoint key {key!r} appears twice")
        seen.add(key)
        if slot.kind == "copy":
            _fill_copy(key, slot, tensor, targets, filled)
        elif slot.kind == "dense":
            _fill_dense(key, slot, tensor, targets, pending)
        else:
            _require(key, tensor, slot)
            if slot.kind == "check_qzeros":
                if not torch.equal(tensor, torch.full_like(tensor, PACKED_EIGHTS)):
                    raise CheckpointError(f"{key}: packed zero points are not all 0x88888888 (8)")
            elif slot.kind == "check_g_idx":
                if not torch.equal(tensor, torch.arange(slot.shape[0], dtype=torch.int32) // GROUP):
                    raise CheckpointError(f"{key}: g_idx is not arange(K) // {GROUP}")
    if pending:
        raise CheckpointError(f"dense projections missing a piece: {sorted(pending)}")
    missing = sorted(k for k, s in plan.items() if s.kind != "tower" and k not in seen)
    if missing:
        raise CheckpointError(f"{len(missing)} backbone checkpoint keys missing, e.g. {missing[:6]}")


def _embed_via(backbone: FishOmniBackbone, device) -> None:
    """backbone.embed 改成在词表所在的 device（CPU）上查表、再把结果搬到 device：查表是逐行拷贝，数值不变，
    之后的运算照旧在 device 上做。"""
    table = backbone.model.embed_tokens
    device = torch.device(device)

    def embed(input_ids: Tensor) -> Tensor:
        return table(input_ids.to(table.weight.device)).to(device)

    backbone.embed = embed


def load_teacher(
    checkpoint_dir: str | Path, device, dtype: torch.dtype = torch.bfloat16, *, offload: bool = False
) -> FishOmniModel:
    """加载教师，返回 fish-speech 的 FishOmniModel。V1 / V2 的 int4 范围由 checkpoint 决定。

    offload=True 只给教师强制抽取（teacher_forced 的 codebooks=False）用，显存小的卡（L4，22.5 GiB）才开：
    词表嵌入（embed_tokens，0.96 GiB）、lm_head（0.96 GiB）和 tower 里除 codebook_embeddings 以外的全部
    （2.1 GiB）留在 CPU。抽取只用 lm_head 的 1 + S 行（_main_logits 搬到卡上算），只用 tower 的
    codebook_embeddings（embed_backbone），词表查表在 CPU 上做、结果搬到卡上（_embed_via），所以数值和不卸载时一样。
    这样装出来的模型不能生成（tower 的层在 CPU 上）。
    """
    checkpoint_dir = Path(checkpoint_dir)
    data = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    spec = read_quant_spec(data)
    config = FishOmniConfig.from_dict(plain_config(data))
    backbone, audio_decoder, dense = build_modules(config, dtype, checkpoint_keys(checkpoint_dir), spec)
    backbone.materialize([device])
    if offload:
        backbone.model.embed_tokens.to_empty(device="cpu")
        backbone.lm_head.to_empty(device="cpu")
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()  # materialize put both on the card first
        audio_decoder.to_empty(device="cpu")
    else:
        audio_decoder.to_empty(device=device)
    plan = plan_checkpoint(backbone, audio_decoder, dense)
    _fill_backbone(backbone, plan, checkpoint_dir)
    load_audio_decoder_weights(
        audio_decoder,
        iter_checkpoint_tensors(
            checkpoint_dir,
            skip_prefixes=(CHECKPOINT_BACKBONE_PREFIX, CHECKPOINT_LM_HEAD_KEY),
        ),
    )
    if offload:
        audio_decoder.codebook_embeddings.to(device)  # tower.device follows it, so the model's device is the card
        _embed_via(backbone, device)
    tokenizer = Tokenizer.from_file(str(checkpoint_dir / "tokenizer.json"))
    return FishOmniModel(config, backbone, audio_decoder, tokenizer).eval()

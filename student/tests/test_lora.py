"""LoRA（student/lora.py）的外部行为：加上之后的输出、只包住哪些投影、拒绝的设置、A 与 B 的初始化和精度。"""

import pytest
import torch

from student.lora import LoRALinear, apply_lora, lora_config
from student.tests.tiny import gemma_backbone, randomise_lora_b, teacher_text_config

HIDDEN = teacher_text_config().hidden_size  # 教师 hidden 256：backbone 的输入
TARGETS = ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _inputs(seed: int = 0) -> torch.Tensor:
    return torch.randn(2, 5, HIDDEN, generator=torch.Generator().manual_seed(seed))


def _forward(backbone, x):
    with torch.no_grad():
        return backbone(inputs_embeds=x)


def _lora_params(backbone, suffix):
    return {name: param for name, param in backbone.named_parameters() if name.endswith(suffix)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_fresh_lora_leaves_the_output_bit_for_bit_unchanged(dtype):
    backbone = gemma_backbone(seed=0, decoder_dtype=dtype, dtype=dtype)
    x = _inputs().to(dtype)
    before = _forward(backbone, x)
    apply_lora(backbone, rank=4, alpha=4, layers=[0, 2, 5], seed=3)
    after = _forward(backbone, x)
    assert after.dtype == before.dtype == dtype
    assert torch.equal(after, before)


def test_once_B_is_nonzero_the_projection_is_the_base_plus_the_scaled_low_rank_product():
    backbone = gemma_backbone(seed=0)
    apply_lora(backbone, rank=4, alpha=8, layers=[1], seed=2)
    randomise_lora_b(backbone)
    proj = backbone.core.decoder.layers[1].mlp.down_proj
    x = torch.randn(3, proj.base.in_features, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        want = proj.base(x) + (x @ proj.lora_A.T @ proj.lora_B.T) * (8 / 4)
        assert torch.allclose(proj(x), want, rtol=0, atol=1e-5)


def test_lora_wraps_exactly_the_four_projections_of_each_chosen_layer_and_records_the_config():
    backbone = gemma_backbone(seed=0)
    apply_lora(backbone, rank=2, alpha=2, layers=[1, 4], seed=0)
    wrapped = {name for name, module in backbone.named_modules() if isinstance(module, LoRALinear)}
    assert wrapped == {f"core.decoder.layers.{index}.{target}" for index in (1, 4) for target in TARGETS}
    assert lora_config(backbone) == {"rank": 2, "alpha": 2.0, "layers": [1, 4]}


def test_a_backbone_without_lora_has_no_lora_config():
    assert lora_config(gemma_backbone(seed=0)) is None


@pytest.mark.parametrize(
    "rank, layers",
    [
        pytest.param(4, [6], id="layer-past-the-end"),
        pytest.param(4, [-1], id="negative-layer"),
        pytest.param(4, [1, 1], id="repeated-layer"),
        pytest.param(4, [], id="no-layers"),
        pytest.param(0, [1], id="rank-zero"),
    ],
)
def test_refused_settings_raise_and_leave_the_backbone_as_it_was(rank, layers):
    backbone = gemma_backbone(seed=0)
    with pytest.raises(ValueError):
        apply_lora(backbone, rank=rank, alpha=rank, layers=layers, seed=0)
    assert lora_config(backbone) is None
    assert not any(isinstance(module, LoRALinear) for module in backbone.modules())


def test_adding_lora_to_a_backbone_that_has_it_is_refused_and_keeps_the_first_one():
    backbone = gemma_backbone(seed=0)
    apply_lora(backbone, rank=2, alpha=2, layers=[1], seed=0)
    with pytest.raises(ValueError):
        apply_lora(backbone, rank=2, alpha=2, layers=[2], seed=0)
    assert lora_config(backbone)["layers"] == [1]
    assert not isinstance(backbone.core.decoder.layers[2].mlp.down_proj, LoRALinear)  # 拒绝之后层 2 没被动过


def test_the_same_seed_gives_the_same_A_and_B_starts_at_zero():
    first, second, other = gemma_backbone(seed=0), gemma_backbone(seed=0), gemma_backbone(seed=0)
    apply_lora(first, rank=3, alpha=3, layers=[0, 3], seed=7)
    apply_lora(second, rank=3, alpha=3, layers=[0, 3], seed=7)
    apply_lora(other, rank=3, alpha=3, layers=[0, 3], seed=8)
    a_first, a_second, a_other = (_lora_params(b, "lora_A") for b in (first, second, other))
    assert a_first.keys() == a_second.keys() and a_first
    assert all(torch.equal(a_first[name], a_second[name]) for name in a_first)
    assert any(not torch.equal(a_first[name], a_other[name]) for name in a_first)
    assert all(torch.count_nonzero(param) == 0 for param in _lora_params(first, "lora_B").values())


def test_A_and_B_are_float32_on_a_bfloat16_base_and_the_output_keeps_the_base_dtype():
    backbone = gemma_backbone(seed=0, decoder_dtype=torch.bfloat16, dtype=torch.bfloat16)
    apply_lora(backbone, rank=2, alpha=2, layers=[2], seed=0)
    proj = backbone.core.decoder.layers[2].self_attn.o_proj
    assert proj.base.weight.dtype == torch.bfloat16
    assert proj.lora_A.dtype == proj.lora_B.dtype == torch.float32
    x = torch.randn(1, 3, proj.base.in_features).to(torch.bfloat16)
    assert proj(x).dtype == torch.bfloat16

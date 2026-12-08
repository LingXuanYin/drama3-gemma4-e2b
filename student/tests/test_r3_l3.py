"""R3：LoRA 合进基座、第 3 级（decoder 全量）训练步、存取闭环、掩码概率。"""
import pytest
import torch

from student.lora import LoRALinear, apply_lora, lora_config, merge_lora
from student.runtime import load_student_weights
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.tests.tiny import gemma_backbone, randomise_lora_b, teacher_text_config
from student.trainer import Level1Trainer, TrainConfig

HIDDEN = teacher_text_config().hidden_size


def test_merge_lora_keeps_the_output_and_unwraps_to_plain_linear():
    backbone = gemma_backbone(seed=0)
    apply_lora(backbone, rank=4, alpha=8, layers=[0, 2], seed=1, targets="all")
    randomise_lora_b(backbone)
    x = torch.randn(2, 5, HIDDEN, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        before = backbone(inputs_embeds=x)
    merged = merge_lora(backbone)
    with torch.no_grad():
        after = backbone(inputs_embeds=x)
    assert merged > 0
    assert lora_config(backbone) is None
    assert not any(isinstance(m, LoRALinear) for m in backbone.modules())
    assert not any("lora_" in name or ".base." in name for name, _ in backbone.named_parameters())
    assert torch.allclose(after, before, rtol=0, atol=1e-4)


def test_level3_step_moves_decoder_weights_and_the_saved_directory_loads_back(tmp_path):
    model, meta, samples = tiny_model_and_samples()
    cfg = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, train_decoder=True, decoder_lr=1e-3)
    trainer = Level1Trainer(model, cfg, meta)
    weight = model.backbone.core.decoder.layers[0].mlp.down_proj.weight
    before = weight.detach().clone()
    report = trainer.step([samples])
    assert "decoder_lr" in report and report["grad_norm"] > 0
    assert not torch.equal(weight.detach(), before)
    assert all(p.grad is None for p in trainer.decoder_params)
    out = trainer.save_checkpoint(tmp_path / "ck", {"config": {}})
    fresh, _, _ = tiny_model_and_samples()
    load_student_weights(fresh.backbone, out)
    assert torch.equal(fresh.backbone.core.decoder.layers[0].mlp.down_proj.weight, weight.detach())
    assert '"level": 3' in (out / "student.json").read_text(encoding="utf-8")


def test_level3_keeps_every_per_layer_parameter_frozen(tmp_path):
    model, meta, samples = tiny_model_and_samples()
    decoder = model.backbone.core.decoder
    ple = {name: param.detach().clone() for name, param in decoder.named_parameters() if "per_layer" in name}
    assert ple  # per_layer_input_gate / per_layer_projection / post_per_layer_input_norm 等
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, train_decoder=True, decoder_lr=1e-2), meta)
    assert trainer.decoder_names and not any("per_layer" in name for name in trainer.decoder_names)
    trainer.step([samples])
    trainer.step([samples])
    for name, param in decoder.named_parameters():
        if "per_layer" in name:
            assert not param.requires_grad and torch.equal(param.detach(), ple[name]), name
    saved = (trainer.save_checkpoint(tmp_path / "ck", {"config": {}}) / "student.safetensors")
    from safetensors import safe_open

    with safe_open(str(saved), framework="pt", device="cpu") as f:  # 冻结的 per_layer 也存（原值），装回来不退回 Gemma 原生值
        stored = {key: f.get_tensor(key) for key in f.keys() if "per_layer" in key}
    assert {key.removeprefix("core.decoder.") for key in stored} == set(ple)
    assert all(torch.equal(stored["core.decoder." + name], ple[name]) for name in ple)


def test_level3_refuses_unmerged_lora():
    model, meta, _ = tiny_model_and_samples()
    apply_lora(model.backbone, rank=2, alpha=2, layers=[0], seed=0)
    with pytest.raises(ValueError):
        Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1, train_decoder=True), meta)


def test_span_mask_prob_leaves_some_samples_unmasked():
    model, meta, samples = tiny_model_and_samples()
    cfg = TrainConfig(total_steps=10, warmup_steps=1, span_mask=(0.45, 2, 3), span_mask_prob=0.5)
    trainer = Level1Trainer(model, cfg, meta)
    torch.manual_seed(0)
    masked = [bool(trainer._span_masks(samples).any()) for _ in range(40)]
    assert 5 < sum(masked) < 35
    with pytest.raises(ValueError):
        TrainConfig(total_steps=10, warmup_steps=1, span_mask_prob=0.0)

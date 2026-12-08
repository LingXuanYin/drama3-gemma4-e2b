"""Tests for all-target LoRA (including KV-shared layer skipping), var_mse hidden loss, and step-0 weight calibration."""

import math
import pytest
import torch

from student import loss
from student.lora import ALL_TARGETS, LoRALinear, apply_lora, lora_config
from student.tests.tiny import gemma_backbone
from student.trainer import Level1Trainer, TrainConfig


def test_apply_lora_all_targets_skips_missing_kv_on_kv_shared_layers():
    backbone = gemma_backbone(seed=0)
    # Mark layer 2 as KV-shared without k_proj / v_proj
    attn2 = backbone.core.decoder.layers[2].self_attn
    attn2.is_kv_shared_layer = True
    del attn2.k_proj
    del attn2.v_proj

    apply_lora(backbone, rank=2, alpha=2.0, layers=[0, 2], seed=0, targets="all")
    wrapped = {name for name, mod in backbone.named_modules() if isinstance(mod, LoRALinear)}
    want_0 = {f"core.decoder.layers.0.{t}" for t in ALL_TARGETS}
    want_2 = {
        f"core.decoder.layers.2.{t}"
        for t in ALL_TARGETS
        if t not in ("self_attn.k_proj", "self_attn.v_proj")
    }
    assert wrapped == want_0 | want_2
    cfg = lora_config(backbone)
    assert cfg["targets"] == list(ALL_TARGETS)
    # LoRALinear forwards in_features / out_features so open_slot_caches works on wrapped k_proj
    caches = backbone.open_slot_caches(2, 16)
    assert len(caches) > 0


def test_apply_lora_default_omits_targets_key_for_backward_compat():
    backbone = gemma_backbone(seed=0)
    apply_lora(backbone, rank=2, alpha=2.0, layers=[1], seed=0)
    assert lora_config(backbone) == {"rank": 2, "alpha": 2.0, "layers": [1]}


def test_var_mse_counts_audio_prediction_rows_and_reports_r2():
    # L = 5, P = 3, T = 2 -> audio prediction rows are P-1..L-1 = rows 2, 3, 4 (T + 1 = 3 rows)
    teacher = torch.tensor([
        [99.0, 99.0],  # prompt row 0 (ignored by var_mse)
        [99.0, 99.0],  # prompt row 1 (ignored by var_mse)
        [1.0, 0.0],    # row P-1 = 2
        [3.0, 0.0],    # row 3
        [5.0, 0.0],    # row 4
    ])
    # Constant mean predictor on rows 2..4 is [3.0, 0.0]; centered var = ((2^2 + 0 + 2^2)/3) = 8/3
    var_t = 8.0 / 3.0
    student_mean = torch.zeros_like(teacher)
    student_mean[2:, 0] = 3.0
    sums, counts = loss.sample_sums(
        student_hidden=student_mean,
        teacher_hidden=teacher,
        student_main=torch.zeros(3, 4),
        teacher_main=torch.zeros(3, 4),
        student_codebook=torch.zeros(2, 9, 8),
        codes=torch.zeros(10, 2, dtype=torch.long),
        hidden_mode="var_mse",
        prompt_rows=3,
        hidden_var=var_t,
    )
    assert counts == loss.Counts(hidden=3, code0=3, codebook=18)
    m = loss.means(sums, counts)
    assert m["hidden"] == pytest.approx(1.0, rel=1e-5)  # mean predictor -> normalized MSE = 1.0 (R^2 = 0.0)

    sums_exact, counts_exact = loss.sample_sums(
        student_hidden=teacher.clone(),
        teacher_hidden=teacher,
        student_main=torch.zeros(3, 4),
        teacher_main=torch.zeros(3, 4),
        student_codebook=torch.zeros(2, 9, 8),
        codes=torch.zeros(10, 2, dtype=torch.long),
        hidden_mode="var_mse",
        prompt_rows=3,
        hidden_var=var_t,
    )
    assert loss.means(sums_exact, counts_exact)["hidden"] == pytest.approx(0.0, abs=1e-6)


def test_trainer_calibrate_hidden_weight_matches_grad_norms_without_mutating_weights():
    model, meta, samples = tiny_model_and_samples()
    cfg = TrainConfig(total_steps=10, warmup_steps=2, hidden_mode="var_mse", hidden_var=1.0)
    trainer = Level1Trainer(model, cfg, meta)
    before = model.backbone.output_projection.weight.detach().clone()
    w_h, norm_h, norm_task = trainer.calibrate_hidden_weight([samples])
    after = model.backbone.output_projection.weight.detach()
    assert torch.equal(before, after)
    assert trainer.step_count == 0
    assert math.isfinite(w_h) and w_h > 0
    assert w_h == pytest.approx(norm_task / norm_h, rel=1e-5)
    assert model.backbone.output_projection.weight.grad is None


def tiny_model_and_samples():
    from student.backbone import StudentBackbone, student_model
    from student.data import Sample
    from student.tests.tiny import random_decoder
    from teacher import teacher_forced as tf
    from teacher.check_teacher_forced import fake_engine
    from teacher.tests.test_teacher_forced import greedy, prompt_of, reference_codes

    eng = fake_engine(seed=8, head_width=8)
    t_model = eng.model
    bb = StudentBackbone.gemma(
        embed_tokens=t_model.backbone.model.embed_tokens,
        lm_head=t_model.backbone.lm_head,
        decoder=random_decoder(seed=0),
        config=t_model.config.text,
        dtype=torch.float32,
        projection_dtype=torch.float32,
    )
    s_model = student_model(t_model, bb)
    prompt = prompt_of(t_model, "hi", references=[("ab", reference_codes(t_model, 3, seed=1))])
    frames, _ = greedy(t_model, prompt, 6)
    codes = frames[:, 1:].T.contiguous()
    tgt = tf.forward_targets(t_model, prompt, codes)
    sample = Sample(prompt=prompt, codes=codes, hidden=tgt.hidden, main_logits=tgt.main_logits)
    meta = {"teacher_checkpoint": "t", "gemma_checkpoint": "g", "seed": 0}
    return s_model, meta, [sample]

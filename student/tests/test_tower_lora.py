"""音频解码器 LoRA：刚加上时输出不变、训练时有梯度、存盘读回一致。"""
import pytest
import torch

from student.lora import apply_tower_lora, tower_lora_state
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.trainer import Level1Trainer, TrainConfig


def _config():
    return TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.0, 1.0))


def test_fresh_tower_lora_keeps_the_output_and_trains():
    model, meta, samples = tiny_model_and_samples()
    before = Level1Trainer(model, _config(), meta).evaluate([samples])
    apply_tower_lora(model.audio_decoder, rank=4, alpha=4.0, seed=0)
    layer = model.audio_decoder.shared_layers[0]
    assert layer.transformer_layer.attention.wqkv.weight is layer.transformer_layer.attention.wqkv.base.weight
    trainer = Level1Trainer(model, _config(), meta)
    assert trainer.evaluate([samples]) == pytest.approx(before)
    assert trainer.tower_params and all(p.requires_grad for p in trainer.tower_params)
    start = {name: p.detach().clone() for name, p in tower_lora_state(model.audio_decoder).items()}
    trainer.step([samples])
    moved = [name for name, p in tower_lora_state(model.audio_decoder).items() if not torch.equal(p, start[name])]
    assert any(name.endswith("lora_B") for name in moved)
    with pytest.raises(ValueError):
        apply_tower_lora(model.audio_decoder, rank=4, alpha=4.0, seed=0)


def test_tower_lora_round_trips_through_the_student_directory(tmp_path):
    from student.runtime import TOWER_WEIGHTS, _load_tower_lora, read_meta

    model, meta, samples = tiny_model_and_samples()
    apply_tower_lora(model.audio_decoder, rank=4, alpha=8.0, seed=0)
    trainer = Level1Trainer(model, _config(), meta)
    trainer.step([samples])
    trainer.save_checkpoint(tmp_path / "ck", {})
    saved = read_meta(tmp_path / "ck")
    assert saved["tower_lora"] == {"rank": 4, "alpha": 8.0} and (tmp_path / "ck" / TOWER_WEIGHTS).is_file()
    fresh, _, _ = tiny_model_and_samples()
    _load_tower_lora(fresh.audio_decoder, tmp_path / "ck", saved["tower_lora"])
    want, got = tower_lora_state(model.audio_decoder), tower_lora_state(fresh.audio_decoder)
    assert set(want) == set(got) and all(torch.equal(want[n], got[n]) for n in want)

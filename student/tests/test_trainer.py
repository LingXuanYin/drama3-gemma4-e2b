"""第 1 级训练器的外部行为：经 load_model、Level1Trainer 的公开方法、学生目录和 load_engine 检查。

夹具：假教师和小号 Gemma 的 checkpoint 写到临时目录；学生全部 fp32，教师的 embed、lm_head 和音频解码器同样 fp32，
梯度比较才是精确的。
"""

import math
from types import SimpleNamespace

import pytest
import torch

from student import loss
from student.backbone import StudentBackbone, student_model
from student.data import Sample
from student.inputs import training_inputs
from student.lora import apply_lora, is_lora_key
from student.runtime import init_student, load_engine, load_model, read_meta
from student.tests.runtime_fixtures import FakeCodec, write_gemma, write_teacher
from student.tests.tiny import make_prompt, random_decoder, randomise_lora_b
from student.trainer import Level1Trainer, TrainConfig
from teacher.load import load_teacher
from teacher.teacher_forced import forward_targets, heads_from_hidden

PROJECTION_PREFIXES = ("backbone.input_projection.", "backbone.output_projection.")


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("trainer")
    return SimpleNamespace(teacher=write_teacher(root / "teacher"), gemma=write_gemma(root / "gemma"), root=root)


def test_load_model_returns_the_student_backbone_and_the_metadata_with_both_dtypes_named(roots):
    student = init_student(
        roots.root / "student",
        teacher_checkpoint=roots.teacher,
        gemma_checkpoint=roots.gemma,
        seed=0,
        decoder_dtype="float32",
        projection_dtype="float32",
    )
    model, meta = load_model(student, "cpu")
    assert isinstance(model.backbone, StudentBackbone)
    assert model.backbone.core.decoder.norm.weight.dtype == torch.float32
    assert model.backbone.output_projection.weight.dtype == torch.float32
    assert (meta["level"], meta["step"]) == (0, 0)
    assert meta["teacher_checkpoint"] == str(roots.teacher)
    assert meta["gemma_checkpoint"] == str(roots.gemma)
    assert (meta["decoder_dtype"], meta["projection_dtype"]) == ("float32", "float32")


@pytest.fixture
def teacher(roots):
    # 每个测试重新加载：教师的 cache 是共享状态
    return load_teacher(roots.teacher, "cpu", torch.float32)


def build_student(teacher, seed: int = 0):
    """fp32 学生：教师的 embed 与 lm_head，随机的 Gemma decoder，随机的投影。同一个 seed 得到同样的权重。"""
    torch.manual_seed(seed)
    backbone = StudentBackbone.gemma(
        embed_tokens=teacher.backbone.model.embed_tokens,
        lm_head=teacher.backbone.lm_head,
        decoder=random_decoder(seed, torch.float32),
        config=teacher.config.text,
        dtype=torch.float32,
        projection_dtype=torch.float32,
    )
    return student_model(teacher, backbone)


def meta_of(roots) -> dict:
    return {"teacher_checkpoint": str(roots.teacher), "gemma_checkpoint": str(roots.gemma), "seed": 0}


def cfg(**changes) -> TrainConfig:
    values = dict(total_steps=20, lr=1e-2, warmup_steps=0)
    values.update(changes)
    return TrainConfig(**values)


def test_only_the_projections_train_and_the_decoder_checkpoints_while_the_teacher_parts_stay_in_eval(roots, teacher):
    model = build_student(teacher)
    Level1Trainer(model, cfg(), meta_of(roots))
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert any(name.startswith(PROJECTION_PREFIXES[0]) for name in trainable)
    assert any(name.startswith(PROJECTION_PREFIXES[1]) for name in trainable)
    assert all(name.startswith(PROJECTION_PREFIXES) for name in trainable)
    decoder = model.backbone.core.decoder
    assert decoder.training and decoder.is_activation_checkpointing
    assert not model.audio_decoder.training and not model.backbone.lm_head.training


def test_a_trainer_checkpoint_keeps_the_output_input_rms_and_loads_back_with_it(roots, teacher, tmp_path):
    model = build_student(teacher)
    model.backbone.output_input_rms = 8.0
    trainer = Level1Trainer(model, cfg(), meta_of(roots))
    trainer.save_checkpoint(tmp_path / "step-000000", {})
    loaded, meta = load_model(tmp_path / "step-000000", "cpu")
    assert loaded.backbone.output_input_rms == 8.0 and meta["output_input_rms"] == 8.0


def test_a_model_whose_projections_are_identities_has_nothing_to_train_and_is_refused(roots, teacher):
    model = student_model(teacher, StudentBackbone.passthrough(teacher.backbone))
    with pytest.raises(ValueError):
        Level1Trainer(model, cfg(), meta_of(roots))


# 三条长短不同的样本（批内要补零）：(文本, 帧数)
TEXTS = [("你好", 4), ("今天天气很好，我们去公园散散步吧。", 6), ("好", 3)]


def make_codes(teacher, frames: int, seed: int) -> torch.Tensor:
    """[N, T] 的码，N 取教师的码本数（假教师是 4，不是 teacher/tests 里 reference_codes 写死的 10）。"""
    generator = torch.Generator().manual_seed(seed)
    head = teacher.config.audio_decoder.vocab_size
    return torch.randint(0, head, (teacher.config.audio_decoder.num_codebooks, frames), generator=generator)


def make_samples(teacher) -> list[Sample]:
    """假教师上的三条样本：prompt 与 codes 是输入，教师 forward 出的 hidden 与 main_logits 是 target。"""
    samples = []
    for index, (text, frames) in enumerate(TEXTS):
        prompt = make_prompt(teacher.config, text, seed=index)
        codes = make_codes(teacher, frames, seed=index)
        targets = forward_targets(teacher, prompt, codes)
        samples.append(Sample(prompt=prompt, codes=codes, hidden=targets.hidden, main_logits=targets.main_logits))
    return samples


def projection_params(model):
    return [(name, param) for name, param in model.named_parameters() if name.startswith(PROJECTION_PREFIXES)]


def reference_grads(model, samples) -> dict:
    """参考答案：不做检查点（模型保持 eval），每条样本各自前向（不补零），各项 loss 用整窗计数相加，一次反传。"""
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(PROJECTION_PREFIXES))
    window = loss.Counts(0, 0, 0)
    for sample in samples:
        frames = int(sample.codes.shape[1])
        window = window + loss.counts_of(int(sample.prompt.shape[0]) + frames, frames, int(sample.codes.shape[0]))
    total = None
    for sample in samples:
        inputs = training_inputs(model, sample.prompt, sample.codes)  # [L, D]，加上 batch 维后过投影
        hidden = model.backbone.projected_hidden(inputs[None])[0]
        main, codebook = heads_from_hidden(model, hidden, sample.prompt, sample.codes)
        sums, _ = loss.sample_sums(
            student_hidden=hidden,
            teacher_hidden=sample.hidden,
            student_main=main,
            teacher_main=sample.main_logits,
            student_codebook=codebook,
            codes=sample.codes,
        )
        term = loss.total_loss(sums, window)
        total = term if total is None else total + term
    total.backward()
    return {name: param.grad.clone() for name, param in projection_params(model)}


@pytest.mark.parametrize(
    "split",
    [[[0, 1, 2]], [[0], [1], [2]], [[0, 2], [1]]],
    ids=["one-micro-batch", "three-micro-batches", "two-micro-batches"],
)
def test_the_gradient_of_a_window_is_the_same_however_the_window_is_split_into_micro_batches(roots, teacher, split):
    samples = make_samples(teacher)
    reference = reference_grads(build_student(teacher), samples)
    model = build_student(teacher)
    trainer = Level1Trainer(model, cfg(grad_checkpointing=True), meta_of(roots))
    trainer.accumulate([[samples[index] for index in group] for group in split])
    # 容限：fp32 下补零与求和顺序造成的舍入，取该张量最大梯度的 1e-4
    for name, param in projection_params(model):
        scale = float(reference[name].abs().max())
        assert param.grad is not None and scale > 0
        torch.testing.assert_close(param.grad, reference[name], rtol=0, atol=1e-4 * scale)


def test_the_total_steps_must_be_more_than_the_warmup_steps():
    with pytest.raises(ValueError):
        TrainConfig(total_steps=5, warmup_steps=5)


def test_a_step_reports_its_numbers_and_moves_only_the_two_projections(roots, teacher):
    samples = make_samples(teacher)
    model = build_student(teacher)
    others_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith(PROJECTION_PREFIXES)
    }
    projections_before = {name: param.detach().clone() for name, param in projection_params(model)}
    trainer = Level1Trainer(model, cfg(), meta_of(roots))
    report = trainer.step([samples[:2], samples[2:]])
    assert report["step"] == 1 and isinstance(report["step"], int)
    expected_keys = {"lr", "grad_norm", "loss", "hidden", "code0", "codebook", "cos", "code0_match", "codebook_match"}
    assert expected_keys | {"step", "residual_over"} == set(report)
    assert all(isinstance(value, float) for key, value in report.items() if key != "step")
    current = dict(model.named_parameters())
    for name, before in others_before.items():
        assert torch.equal(current[name], before), name
    for name, before in projections_before.items():
        assert not torch.equal(current[name], before), name


def test_the_learning_rate_warms_up_then_follows_a_cosine_down_to_a_tenth(roots, teacher):
    samples = make_samples(teacher)[:1]
    trainer = Level1Trainer(build_student(teacher), cfg(total_steps=10, warmup_steps=2, lr=1e-3), meta_of(roots))
    lrs = [trainer.step([samples])["lr"] for _ in range(3)]
    assert lrs[0] == pytest.approx(0.5e-3)  # 线性 warmup：第一步是 1 / 2
    assert lrs[1] == pytest.approx(1e-3)
    assert lrs[2] == pytest.approx(1e-3)  # 余弦段从这里起
    for _ in range(7):
        trainer.step([samples])
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)  # 第 total_steps 步起是 lr 的 10%


def test_repeated_steps_on_the_same_samples_lower_the_hidden_and_the_total_loss(roots, teacher):
    samples = make_samples(teacher)
    trainer = Level1Trainer(build_student(teacher), cfg(total_steps=100, lr=1e-2), meta_of(roots))
    first = trainer.step([samples])
    for _ in range(39):
        last = trainer.step([samples])
    assert last["step"] == 40
    assert last["hidden"] < 0.8 * first["hidden"]  # 诊断时 40 步后约为 0.67 / 0.998
    assert last["loss"] < 0.5 * first["loss"]  # 诊断时约为 1.15 / 3.73


def test_evaluate_changes_no_parameter_and_reports_the_same_numbers_as_a_step_before_it(roots, teacher):
    samples = make_samples(teacher)
    windows = [samples[:2], samples[2:]]
    model = build_student(teacher)
    trainer = Level1Trainer(model, cfg(), meta_of(roots))
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    report = trainer.evaluate(windows)
    current = dict(model.named_parameters())
    assert all(torch.equal(current[name], value) for name, value in before.items())
    assert trainer.step_count == 0
    assert set(report) == {"loss", "hidden", "code0", "codebook", "cos", "code0_match", "codebook_match", "residual_over"}
    stepped = trainer.step(windows)  # 同一个窗口、同样的权重：step 报告的是更新之前的前向
    assert stepped["loss"] == pytest.approx(report["loss"], rel=1e-5)
    for key in ("hidden", "code0", "codebook", "cos"):
        assert stepped[key] == pytest.approx(report[key], rel=1e-5)


def test_teacher_reference_feeds_the_teacher_hidden_through_the_same_heads_so_its_cosine_is_one(roots, teacher):
    trainer = Level1Trainer(build_student(teacher), cfg(), meta_of(roots))
    reference = trainer.teacher_reference([make_samples(teacher)])
    assert reference["cos"] == pytest.approx(1.0, abs=1e-5)
    assert reference["hidden"] == pytest.approx(0.0, abs=1e-5)
    assert trainer.step_count == 0


def test_six_steps_equal_three_saved_then_loaded_into_a_fresh_trainer_and_three_more(roots, teacher, tmp_path):
    samples = make_samples(teacher)
    windows = [[[samples[k % 3]], [samples[(k + 1) % 3]]] for k in range(6)]
    schedule = cfg(total_steps=20, warmup_steps=2, lr=1e-2)  # 有 warmup 和余弦段，恢复 scheduler 才有意义
    model_a = build_student(teacher)
    unbroken = Level1Trainer(model_a, schedule, meta_of(roots))
    for window in windows:
        unbroken.step(window)
    first = Level1Trainer(build_student(teacher), schedule, meta_of(roots))
    for window in windows[:3]:
        first.step(window)
    saved = first.save_checkpoint(tmp_path / "step3", {"next_window": 3})
    model_c = build_student(teacher)  # 新的模型、新的训练器：权重只能从 checkpoint 来
    resumed = Level1Trainer(model_c, schedule, meta_of(roots))
    assert resumed.load_checkpoint(saved) == {"next_window": 3}
    assert resumed.step_count == 3
    for window in windows[3:]:
        resumed.step(window)
    assert resumed.step_count == 6
    for (name, want), (_, got) in zip(projection_params(model_a), projection_params(model_c)):
        assert torch.equal(got.detach(), want.detach()), name


def test_a_saved_checkpoint_is_a_student_directory_that_load_engine_loads_as_level_1_at_its_step(
    roots, teacher, tmp_path, monkeypatch
):
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")  # load_engine 会写这个变量：记下原值，测试结束时恢复
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())
    samples = make_samples(teacher)
    trainer = Level1Trainer(build_student(teacher), cfg(total_steps=20), meta_of(roots))
    for _ in range(3):
        trainer.step([samples])
    saved = trainer.save_checkpoint(tmp_path / "step3", {})
    info = load_engine(saved, "cpu").info()
    assert info["student"] is True and info["level"] == 1 and info["step"] == 3
    assert info["checkpoint_revision"].startswith("step3-")


def test_a_save_that_fails_midway_leaves_no_checkpoint_and_a_second_save_replaces_the_first(
    roots, teacher, tmp_path, monkeypatch
):
    samples = make_samples(teacher)
    trainer = Level1Trainer(build_student(teacher), cfg(total_steps=20), meta_of(roots))
    trainer.step([samples])
    target = tmp_path / "ckpt"
    with monkeypatch.context() as patch:

        def disk_full(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(torch, "save", disk_full)
        with pytest.raises(OSError):
            trainer.save_checkpoint(target, {"round": 1})
    assert not target.exists()
    trainer.save_checkpoint(target, {"round": 1})
    trainer.step([samples])
    trainer.save_checkpoint(target, {"round": 2})  # 覆盖：旧的那份被替换掉
    fresh = Level1Trainer(build_student(teacher), cfg(total_steps=20), meta_of(roots))
    assert fresh.load_checkpoint(target) == {"round": 2}
    assert fresh.step_count == 2
    assert not (tmp_path / "ckpt.tmp").exists() and not (tmp_path / "ckpt.old").exists()


def test_an_empty_evaluation_is_refused_with_a_message_and_changes_nothing(roots, teacher):
    trainer = Level1Trainer(build_student(teacher), cfg(), meta_of(roots))
    with pytest.raises(ValueError):
        trainer.evaluate([])
    assert trainer.step_count == 0


def test_a_student_from_init_trains_through_load_model_with_the_gpu_dtypes(roots, teacher, tmp_path):
    # load_model 装出来的模型：教师部件和 decoder 是 bf16，投影是 fp32（与 GPU 上的配置相同）
    directory = init_student(tmp_path / "student", teacher_checkpoint=roots.teacher, gemma_checkpoint=roots.gemma, seed=0)
    model, meta = load_model(directory, "cpu")
    assert meta["decoder_dtype"] == "bfloat16" and meta["projection_dtype"] == "float32"
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    trainer = Level1Trainer(model, cfg(lr=1e-2), meta)
    report = trainer.step([make_samples(teacher)])
    assert math.isfinite(report["loss"]) and report["grad_norm"] > 0
    current = dict(model.named_parameters())
    changed = [name for name, value in before.items() if not torch.equal(current[name], value)]
    assert changed and all(name.startswith(PROJECTION_PREFIXES) for name in changed)


def test_a_gradient_left_by_an_unfinished_window_does_not_leak_into_the_next_step(roots, teacher):
    samples = make_samples(teacher)
    window = [samples[:2], samples[2:]]
    model_a = build_student(teacher)
    leaky = Level1Trainer(model_a, cfg(), meta_of(roots))
    leaky.accumulate([samples])  # 模拟一个半途而废的窗口：梯度留在了 .grad 上
    leaky.step(window)
    model_b = build_student(teacher)
    fresh = Level1Trainer(model_b, cfg(), meta_of(roots))
    fresh.step(window)
    for (name, got), (_, want) in zip(projection_params(model_a), projection_params(model_b)):
        assert torch.equal(got.detach(), want.detach()), name


# ---- 带 LoRA 的训练（第 2 级）----


def test_with_lora_only_the_projections_and_the_lora_train_and_the_gemma_weights_do_not_move(roots, teacher):
    samples = make_samples(teacher)
    model = build_student(teacher)
    apply_lora(model.backbone, rank=2, alpha=2.0, layers=[1, 2], seed=0)
    trainer = Level1Trainer(model, cfg(), meta_of(roots))
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert any(is_lora_key(name) for name in trainable)
    assert all(name.startswith(PROJECTION_PREFIXES) or is_lora_key(name) for name in trainable)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    trainer.step([samples[:2], samples[2:]])
    trainer.step([samples[:2], samples[2:]])
    current = dict(model.named_parameters())
    changed = {name for name in before if not torch.equal(current[name], before[name])}
    assert {name for name in before if name.startswith(PROJECTION_PREFIXES)} <= changed  # 两个投影都动了
    assert {name for name in before if name.endswith("lora_B")} <= changed
    assert {name for name in before if name.endswith("lora_A")} <= changed  # 第二步起 A 有梯度
    assert all(name.startswith(PROJECTION_PREFIXES) or is_lora_key(name) for name in changed)  # Gemma 的 base 权重、教师部件都没动


def test_the_lora_gradients_are_the_same_with_and_without_gradient_checkpointing(roots, teacher):
    samples = make_samples(teacher)
    grads = {}
    for checkpointing in (True, False):
        model = build_student(teacher)
        apply_lora(model.backbone, rank=2, alpha=2.0, layers=[1, 2], seed=0)
        randomise_lora_b(model.backbone, seed=3)  # B 为零时 A 的梯度恒为零，比较测不出东西
        trainer = Level1Trainer(model, cfg(grad_checkpointing=checkpointing), meta_of(roots))
        trainer.accumulate([samples[:2], samples[2:]])
        grads[checkpointing] = {name: param.grad.clone() for name, param in model.named_parameters() if is_lora_key(name)}
    assert grads[True].keys() == grads[False].keys() and grads[True]
    for name, want in grads[False].items():
        scale = float(want.abs().max())
        assert scale > 0, name
        torch.testing.assert_close(grads[True][name], want, rtol=0, atol=1e-4 * scale)


def test_a_checkpoint_of_a_lora_model_is_level_2_and_one_of_a_projection_model_is_level_1(roots, teacher, tmp_path):
    model = build_student(teacher)
    apply_lora(model.backbone, rank=2, alpha=2.0, layers=[1, 2], seed=0)
    Level1Trainer(model, cfg(), meta_of(roots)).save_checkpoint(tmp_path / "lora", {})
    Level1Trainer(build_student(teacher), cfg(), meta_of(roots)).save_checkpoint(tmp_path / "plain", {})
    lora_meta, plain_meta = read_meta(tmp_path / "lora"), read_meta(tmp_path / "plain")
    assert lora_meta["level"] == 2 and lora_meta["lora"] == {"rank": 2, "alpha": 2.0, "layers": [1, 2]}
    assert plain_meta["level"] == 1 and "lora" not in plain_meta

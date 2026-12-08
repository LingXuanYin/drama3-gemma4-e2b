"""gen_hidden_mult：var_mse_split 下生成行的 hidden 权重。mult 为 1 时和以前一样；为 2 时只放大生成行那一部分，
分母是行权重之和，所以 hidden 和 r2 仍是加权均值。"""

import pytest
import torch

from student import loss
from student.trainer import TrainConfig

L, T = 5, 2  # 3 个 prompt 行（下标 0..2，其中 1 行是音频语义行），2 个生成行（下标 3..4）
PROMPT = L - T
C, N, V = 8, 3, 5


def _sums(student_hidden, *, mult=None, audio=None, hidden_var=(1.0, 1.0)):
    kwargs = {} if mult is None else {"gen_hidden_mult": mult}
    audio = torch.tensor([False, True, False, True, True]) if audio is None else audio
    return loss.sample_sums(
        student_hidden=student_hidden,
        teacher_hidden=torch.zeros(L, 4),
        student_main=torch.zeros(T + 1, C),
        teacher_main=torch.zeros(T + 1, C),
        student_codebook=torch.zeros(T, N - 1, V),
        codes=torch.zeros(N, T, dtype=torch.long),
        hidden_mode="var_mse_split",
        prompt_rows=PROMPT,
        hidden_var=hidden_var,
        audio_rows=audio,
        **kwargs,
    )


def _row_terms(student_hidden, audio, hidden_var=(1.0, 1.0)):
    """每行 ||h_s - h_t||^2 / 本类方差（不乘权重）。"""
    text_var, audio_var = hidden_var
    scale = torch.where(audio, 1.0 / audio_var, 1.0 / text_var)
    return (student_hidden.float().pow(2).sum(dim=-1) * scale).tolist()


def _hidden(seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(L, 4, generator=gen)


def test_mult_one_is_the_default_and_counts_stay_integer():
    h = _hidden()
    default, counts_default = _sums(h)
    explicit, counts_one = _sums(h, mult=1.0)
    for name in ("hidden", "cos", "code0", "codebook"):
        assert torch.equal(getattr(default, name), getattr(explicit, name))
    assert counts_default == counts_one == loss.Counts(hidden=L, code0=T + 1, codebook=T * (N - 1))
    assert isinstance(counts_one.hidden, int)


def test_mult_one_matches_the_inline_expression_bit_for_bit():
    """以前的 var_mse_split 公式（不带权重）逐位相同。"""
    h = _hidden(2)
    audio = torch.tensor([False, True, False, True, True])
    sums, _ = _sums(h)
    sh, th = h.float(), torch.zeros(L, 4)
    scale = torch.where(audio, 1.0 / 1.0, 1.0 / 1.0)
    expected = ((sh - th).pow(2).sum(dim=-1) * scale).sum()
    assert torch.equal(sums.hidden, expected)
    assert torch.equal(sums.cos, torch.nn.functional.cosine_similarity(sh, th, dim=-1).sum())


def test_mult_two_weights_cos_on_the_same_rows():
    h = _hidden(3)
    base, _ = _sums(h)
    doubled, counts = _sums(h, mult=2.0)
    cos = torch.nn.functional.cosine_similarity(h.float(), torch.zeros(L, 4), dim=-1)
    assert torch.isclose(doubled.cos, cos[:PROMPT].sum() + 2 * cos[PROMPT:].sum())
    assert torch.isclose(base.cos, cos.sum())


def test_trainer_runs_with_gen_mult_on_plain_and_split_samples():
    from student.tests.test_char_split import _split_by_duplicating
    from student.tests.test_g1_extensions import tiny_model_and_samples
    from student.trainer import Level1Trainer

    model, meta, samples = tiny_model_and_samples()
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split",
                         hidden_var=(1.0, 1.0), gen_hidden_mult=2.0)
    trainer = Level1Trainer(model, config, meta)
    sample = samples[0]
    split = _split_by_duplicating(sample, 3)
    frames = int(sample.codes.shape[1])
    for item in (sample, split):
        _, window = trainer.accumulate([[item]])
        rows = len(item.teacher_rows) if item.teacher_rows is not None else int(item.prompt.shape[0]) + frames
        assert window.hidden == rows + frames  # 分母是行权重之和
        report = trainer.evaluate([[item]])
        assert all(torch.isfinite(torch.tensor(report[k])) for k in ("loss", "hidden", "cos", "r2"))
    step = trainer.step([[split]])
    assert step["grad_norm"] > 0


def test_mult_two_doubles_exactly_the_generated_rows():
    h = _hidden(1)
    audio = torch.tensor([False, True, False, True, True])
    base, _ = _sums(h, audio=audio)
    doubled, counts = _sums(h, mult=2.0, audio=audio)
    terms = _row_terms(h, audio)
    generated = sum(terms[PROMPT:])
    assert torch.isclose(doubled.hidden, base.hidden + generated, rtol=1e-6)
    assert torch.isclose(doubled.hidden, torch.tensor(sum(terms[:PROMPT]) + 2 * generated), rtol=1e-6)
    assert counts.hidden == L + (2.0 - 1.0) * T  # 分母是行权重之和
    # 其余项不受影响
    for name in ("code0", "codebook", "code0_match", "codebook_match", "residual_over"):
        assert torch.equal(getattr(doubled, name), getattr(base, name))


def test_prompt_rows_are_not_reweighted():
    h = torch.zeros(L, 4)
    h[1, 0] = 2.0  # 只有 prompt 里的音频语义行有误差
    h[2, 0] = 1.0  # 和一个 prompt 文本行
    one, _ = _sums(h)
    two, _ = _sums(h, mult=2.0)
    assert torch.equal(one.hidden, two.hidden)
    assert torch.equal(one.cos, two.cos)


def test_constant_predictor_keeps_hidden_at_one_for_any_mult():
    # 每行的归一误差都是 1 时（常数基线），加权均值仍是 1：r2 = 1 - hidden 的含义不变
    h = torch.zeros(L, 4)
    h[:, 0] = 1.0
    for mult in (1.0, 2.0, 0.5):
        sums, counts = _sums(h, mult=mult)
        assert torch.isclose(sums.hidden / counts.hidden, torch.tensor(1.0), rtol=1e-6)


def test_counts_of_matches_sample_sums_and_rejects_bad_values():
    _, counts = _sums(_hidden(), mult=3.0)
    assert counts == loss.counts_of(L, T, N, hidden_mode="var_mse_split", gen_hidden_mult=3.0)
    assert loss.counts_of(L, T, N, hidden_mode="var_mse_split", gen_hidden_mult=3.0).hidden == L + 2 * T
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            loss.check_gen_hidden_mult(bad, "var_mse_split")
    with pytest.raises(ValueError):
        loss.check_gen_hidden_mult(2.0, "cosine")
    with pytest.raises(ValueError):  # 非 split 模式下 mult 不是 1：拒绝，不静默忽略
        loss.sample_sums(
            student_hidden=_hidden(),
            teacher_hidden=torch.zeros(L, 4),
            student_main=torch.zeros(T + 1, C),
            teacher_main=torch.zeros(T + 1, C),
            student_codebook=torch.zeros(T, N - 1, V),
            codes=torch.zeros(N, T, dtype=torch.long),
            hidden_mode="cosine",
            gen_hidden_mult=2.0,
        )


def test_train_config_takes_gen_hidden_mult_only_for_split_mode():
    TrainConfig(total_steps=10, warmup_steps=1, hidden_mode="var_mse_split", hidden_var=(1.0, 1.0), gen_hidden_mult=2.0)
    with pytest.raises(ValueError):
        TrainConfig(total_steps=10, warmup_steps=1, gen_hidden_mult=2.0)
    with pytest.raises(ValueError):
        TrainConfig(total_steps=10, warmup_steps=1, hidden_mode="var_mse_split", hidden_var=(1.0, 1.0), gen_hidden_mult=0.0)

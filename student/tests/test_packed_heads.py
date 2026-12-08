"""The packed head path (teacher_forced.packed_heads, trainer pack_rows) against the one-sample path.

Tiny fp32 model: the packed tower pass (block-diagonal causal attention) must give each sample the
logits it gets alone, and a window must accumulate the same sums and gradients either way, with
var_mse_split, gen_hidden_mult 2, a char-split sample and tower LoRA on.
"""

import pytest
import torch

from student.data import Sample
from student.lora import apply_tower_lora
from student.tests.test_char_split import _split_by_duplicating
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.trainer import Level1Trainer, TrainConfig, _packs
from teacher import teacher_forced as tf


def _samples_from(teacher, base):
    """Two more samples of other lengths, teacher-forced by the same tiny teacher the student was built on."""
    from teacher.tests.test_teacher_forced import greedy, prompt_of, reference_codes

    out = list(base)
    for text, ref_frames, frames, seed in (("hello there", 4, 5, 2), ("ok", 2, 3, 3)):
        prompt = prompt_of(teacher, text, references=[("ab", reference_codes(teacher, ref_frames, seed=seed))])
        generated, _ = greedy(teacher, prompt, frames)
        codes = generated[:, 1:].T.contiguous()
        target = tf.forward_targets(teacher, prompt, codes)
        out.append(Sample(prompt=prompt, codes=codes, hidden=target.hidden, main_logits=target.main_logits))
    return out


@pytest.fixture
def setup():
    from teacher.check_teacher_forced import fake_engine

    model, meta, samples = tiny_model_and_samples()
    samples = _samples_from(fake_engine(seed=8, head_width=8).model, samples)  # the teacher tiny_model_and_samples uses
    samples.append(_split_by_duplicating(samples[0], 3))
    return model, meta, samples


def test_packed_heads_equal_the_heads_of_each_sample_alone(setup):
    model, _, samples = setup
    items = []
    for s in samples[:3]:
        hidden = torch.randn(int(s.prompt.shape[0]) + int(s.codes.shape[1]), model.config.text.hidden_size,
                             generator=torch.Generator().manual_seed(len(items)))
        items.append((hidden, s.prompt, s.codes))
    with torch.enable_grad():
        packed = tf.packed_heads(model, items)
        alone = [tf.heads_from_hidden(model, h, p, c) for h, p, c in items]
    for (pm, pc), (am, ac) in zip(packed, alone):
        torch.testing.assert_close(pm, am, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(pc, ac, rtol=1e-5, atol=1e-5)


def test_the_document_mask_matters(setup):
    """Without the block-diagonal mask a later sample would attend to the earlier one's rows."""
    model, _, samples = setup
    items = [(torch.randn(int(s.prompt.shape[0]) + int(s.codes.shape[1]), model.config.text.hidden_size), s.prompt, s.codes)
             for s in samples[:2]]
    with torch.enable_grad():
        alone = tf.heads_from_hidden(model, *items[1])[1]
        original = tf._document_mask
        try:
            tf._document_mask = lambda documents: __import__("contextlib").nullcontext()
            leaky = tf.packed_heads(model, items)[1][1]
        finally:
            tf._document_mask = original
    assert not torch.allclose(leaky, alone, atol=1e-5)


@pytest.mark.parametrize("lora", [False, True])
def test_a_packed_window_accumulates_the_same_sums_and_gradients(setup, lora):
    model, meta, samples = setup
    if lora:
        apply_tower_lora(model.audio_decoder, rank=4, alpha=4.0, seed=0)
        for name, p in model.audio_decoder.named_parameters():
            if name.endswith("lora_B"):
                torch.nn.init.normal_(p, std=0.02, generator=torch.Generator().manual_seed(1))  # B = 0 would leave A's grad 0
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split",
                         hidden_var=(1.0, 2.0), gen_hidden_mult=2.0)
    trainer = Level1Trainer(model, config, meta)
    window = [samples[:2], samples[2:]]
    results = []
    for pack_rows in (0, 1024):
        trainer.config.pack_rows = pack_rows
        trainer._clear_grads()
        sums, counts = trainer.accumulate(window)
        grads = [None if p.grad is None else p.grad.detach().clone() for p in trainer.params]
        results.append((sums, counts, grads))
    assert any(len(pack) > 1 for batch in window for pack in _packs(batch, 1024))  # the packed path really ran
    (s0, c0, g0), (s1, c1, g1) = results
    assert c0 == c1
    for name in s0.__dataclass_fields__:
        torch.testing.assert_close(getattr(s1, name), getattr(s0, name), rtol=1e-5, atol=1e-6)
    assert len(g0) == len(g1) and any(g is not None for g in g0)
    for a, b in zip(g0, g1):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
    if lora:
        assert trainer.tower_params


def test_packs_keep_order_and_the_row_limit():
    def sample(rows):
        return Sample(prompt=torch.zeros(rows - 2, 11, dtype=torch.long), codes=torch.zeros(10, 2, dtype=torch.long),
                      hidden=None, main_logits=None)

    batch = [sample(300), sample(400), sample(500), sample(2000), sample(100)]
    packs = _packs(batch, 1024)
    # 299 + 399 fit, + 499 does not; the 2000-row sample goes alone (recompute); 499 + 99 fit
    assert [[i for i, _ in p] for p in packs] == [[0, 1], [3], [2, 4]]
    assert [[i for i, _ in p] for p in _packs(batch, 0)] == [[0], [1], [2], [3], [4]]


def test_batched_inputs_equal_the_inputs_of_each_sample(setup):
    from student.data import pad_right
    from student.inputs import training_inputs

    model, meta, samples = setup
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1), meta)
    with torch.no_grad():
        want = pad_right([training_inputs(model, s.prompt, s.codes) for s in samples])[0]
    assert torch.equal(trainer._inputs(samples), want)


def test_grad_norm_matches_the_per_tensor_norm():
    from student.full_finetune import grad_norm

    params = [torch.nn.Parameter(torch.zeros(n, dtype=dtype)) for n, dtype in ((7, torch.bfloat16), (5, torch.float32), (3, torch.bfloat16))]
    for k, p in enumerate(params):
        p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(k)).to(p.dtype)
    want = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in params])))
    assert grad_norm(params) == pytest.approx(want, rel=1e-6)
    assert grad_norm([torch.nn.Parameter(torch.zeros(2))]) == 0.0


def test_samples_without_main_logits_train_like_samples_with_them(setup):
    """--no-main-logits targets: the trainer recomputes the teacher's main logits from its hidden; same sums and grads."""
    import dataclasses

    model, meta, samples = setup
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.0, 2.0))
    trainer = Level1Trainer(model, config, meta)
    lean = [dataclasses.replace(s, main_logits=None) for s in samples]  # includes the char-split sample
    results = []
    for window in ([samples[:2], samples[2:]], [lean[:2], lean[2:]]):
        trainer._clear_grads()
        sums, counts = trainer.accumulate(window)
        results.append((sums, counts, [p.grad.detach().clone() for p in trainer.params if p.grad is not None]))
    (s0, c0, g0), (s1, c1, g1) = results
    assert c0 == c1
    for name in s0.__dataclass_fields__:
        torch.testing.assert_close(getattr(s1, name), getattr(s0, name), rtol=1e-5, atol=1e-6)
    for a, b in zip(g0, g1):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)


def test_one_linear_per_micro_batch_gives_each_sample_its_own_teacher_main(setup):
    import dataclasses

    model, meta, samples = setup
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1), meta)
    lean = [dataclasses.replace(s, main_logits=None) for s in samples]
    mains = trainer._teacher_mains(lean)
    for s, got in zip(samples, mains):
        torch.testing.assert_close(got, s.main_logits.float(), rtol=1e-5, atol=1e-5)
    assert trainer._teacher_mains(samples) == [None] * len(samples)

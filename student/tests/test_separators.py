"""<|audio_separator|> frames end to end on the tiny model: rows, teacher targets with the extra main column, and training.

The tiny tokenizer has no separator; the tests give it id 41.
"""

import dataclasses

import numpy as np
import pytest
import torch

from student.data import Sample
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.trainer import Level1Trainer, TrainConfig, _counts, _packs
from teacher import teacher_forced as tf

SEPARATOR = 41  # after the band (32..39) like the real 252196 (band end + 2), inside the vocabulary (48)


def _with_separator_tokenizer(model):
    lookup = model.tokenizer.token_to_id
    model.tokenizer.token_to_id = lambda token: SEPARATOR if token == tf.AUDIO_SEPARATOR else lookup(token)


@pytest.fixture
def setup():
    from teacher.check_teacher_forced import fake_engine

    model, meta, samples = tiny_model_and_samples()
    teacher = fake_engine(seed=8, head_width=8).model  # the teacher tiny_model_and_samples is built from
    for m in (model, teacher):
        _with_separator_tokenizer(m)
    base = samples[0]
    codes = tf.with_separators(base.codes, [3, 0, base.codes.shape[1] - 3])  # two separators, one of them doubled
    target = tf.forward_targets(teacher, base.prompt, codes)
    sample = Sample(prompt=base.prompt, codes=codes, hidden=target.hidden, main_logits=target.main_logits)
    return model, meta, teacher, base, sample


def test_sequence_rows_writes_separator_rows_and_refuses_bad_columns():
    from teacher.check_teacher_forced import fake_engine

    config = fake_engine(seed=8, head_width=8).model.config
    prompt = torch.zeros(2, 11, dtype=torch.long)
    codes = torch.arange(30).reshape(10, 3) % 8
    with_sep = tf.with_separators(codes, [1, 2])
    rows = tf.sequence_rows(config, prompt, with_sep, SEPARATOR)
    assert rows.shape == (2 + 4, 11)
    assert rows[3].tolist() == [SEPARATOR] + [0] * 10
    assert torch.equal(rows[[2, 4, 5]], tf.sequence_rows(config, prompt, codes)[2:])
    with pytest.raises(ValueError):
        tf.sequence_rows(config, prompt, with_sep)  # no separator id
    partial = codes.clone()
    partial[0, 1] = -1
    with pytest.raises(ValueError):
        tf.sequence_rows(config, prompt, partial, SEPARATOR)  # -1 only as a whole column


def test_with_separators_inverts_split_segments():
    from teacher.batch_generate import split_segments

    codes = np.arange(40, dtype=np.int16).reshape(10, 4)
    full = tf.with_separators(codes, [1, 0, 3])
    assert full.shape == (10, 6) and (full[:, 1] == -1).all() and (full[:, 2] == -1).all()
    frames = np.concatenate([np.where(full[:1] == -1, SEPARATOR, full[:1] + 100), full]).T
    audio, segments = split_segments(frames, SEPARATOR)
    assert segments == [1, 0, 3] and np.array_equal(audio[:, 1:].T, codes)
    with pytest.raises(ValueError):
        tf.with_separators(codes, [1, 1])


def test_teacher_targets_get_the_separator_column_and_rows(setup):
    _, _, teacher, base, sample = setup
    ids = tf.main_candidate_ids(teacher.config, SEPARATOR)
    assert int(ids[-1]) == SEPARATOR and torch.equal(ids[:-1], tf.main_candidate_ids(teacher.config))
    frames = int(sample.codes.shape[1])
    assert frames == base.codes.shape[1] + 2
    assert tuple(sample.main_logits.shape) == (frames + 1, len(ids))
    assert sample.hidden.shape[0] == base.prompt.shape[0] + frames


def test_separator_frames_have_no_codebook_terms_and_train(setup):
    model, meta, _, _, sample = setup
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.0, 2.0),
                         gen_hidden_mult=2.0)
    trainer = Level1Trainer(model, config, meta)
    count = _counts(sample, "var_mse_split", 2.0)
    assert count.codebook == (sample.codes.shape[1] - 2) * 9 and count.code0 == sample.codes.shape[1] + 1
    audio = trainer._audio_rows(sample)
    prompt_rows = int(sample.prompt.shape[0])
    assert audio[prompt_rows:].tolist() == (sample.codes[0] != -1).tolist()
    report = trainer.step([[sample]])
    assert report["grad_norm"] > 0 and np.isfinite(report["loss"])


def test_recomputed_and_old_4097_column_targets_train_like_stored_ones(setup):
    model, meta, _, base, sample = setup
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.0, 2.0))
    trainer = Level1Trainer(model, config, meta)
    lean = dataclasses.replace(sample, main_logits=None)
    results = []
    for window in ([[sample, base]], [[lean, base]]):
        trainer._clear_grads()
        sums, counts = trainer.accumulate(window)
        results.append((sums, counts, [p.grad.clone() for p in trainer.params if p.grad is not None]))
    assert any(len(p) > 1 for p in _packs([sample, base], 1024))
    (s0, c0, g0), (s1, c1, g1) = results
    assert c0 == c1
    for name in s0.__dataclass_fields__:
        torch.testing.assert_close(getattr(s1, name), getattr(s0, name), rtol=1e-5, atol=1e-6)
    for a, b in zip(g0, g1):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
    # a target extracted before the separator column existed: 1 + S columns, the student's last column is dropped
    old = Sample(prompt=base.prompt, codes=base.codes, hidden=base.hidden, main_logits=base.main_logits)
    assert base.main_logits.shape[1] == len(tf.main_candidate_ids(model.config))
    report = trainer.evaluate([[old]])
    assert np.isfinite(report["code0"])

"""Teacher-forced targets (teacher/teacher_forced.py) against fish's own generation path.

Every expected value comes from fish: the greedy frames are what generate_drama3 sampled, and
the hidden states, logits and head outputs are what fish computed while sampling them (recorded
with hooks). The tiny model is random, so a wrong row or frame offset changes the argmax.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fish_speech.models.text2semantic.fish_omni import generate as fish_generate

from teacher import teacher_forced as tf
from teacher.check_teacher_forced import NUM_CODEBOOKS, build_tiny_model

RESIDUAL_LIMIT = 1024  # residual codebooks are codec codes; reference sampling keeps them below this
FP32_RTOL, FP32_ATOL = 1e-4, 1e-5  # measured maxima are far below these; see the report


def prompt_of(model, text, references=()):
    return fish_generate.build_drama3_prompt(
        text,
        model.tokenizer,
        model.config,
        [transcript for transcript, _ in references],
        [codes for _, codes in references],
        (),
    )


def reference_codes(model, frames, seed):
    """Integer codes [N, frames] a reference clip could hold: semantic code 0 in the band's
    range, residual codes below the residual codebook size."""
    generator = torch.Generator().manual_seed(seed)
    head = model.config.audio_decoder.vocab_size
    codes = torch.empty(NUM_CODEBOOKS, frames, dtype=torch.long)
    codes[0] = torch.randint(0, head, (frames,), generator=generator)
    codes[1:] = torch.randint(0, min(RESIDUAL_LIMIT, head), (NUM_CODEBOOKS - 1, frames), generator=generator)
    return codes


def greedy(model, prompt, max_new_tokens):
    """fish's generate_drama3 with both samplers set to argmax: main token over eos + band,
    each codebook head over the legal residual ids. Returns (frames [T, 1 + N], finish)."""
    tower = model.audio_decoder
    saved = tower.reference_sampling
    tower.reference_sampling = "argmax"
    try:
        return fish_generate.generate_drama3(
            model,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            epsilon_cutoff=0.0,
        )
    finally:
        tower.reference_sampling = saved


class Recorder:
    """Records, while fish generates: every backbone output row, every main-token logits row
    (lm_head over the whole vocabulary) and every codebook head's output, one entry per step."""

    def __init__(self, model) -> None:
        self.model = model
        self.hidden: list[torch.Tensor] = []
        self.main: list[torch.Tensor] = []
        self.heads: list[list[torch.Tensor]] = [[] for _ in range(NUM_CODEBOOKS - 1)]
        self._handles = []

    def __enter__(self):
        backbone, tower = self.model.backbone, self.model.audio_decoder
        self._handles.append(
            backbone.register_forward_hook(lambda module, args, output: self.hidden.append(output[0].clone()))
        )
        for index, head in enumerate(tower.codebook_heads):
            self._handles.append(
                head.register_forward_hook(
                    lambda module, args, output, index=index: self.heads[index].append(output[0].clone())
                )
            )
        original = backbone.compute_logits

        def recording(hidden):
            logits = original(hidden)
            self.main.append(logits[0].clone())
            return logits

        backbone.compute_logits = recording
        return self

    def __exit__(self, *exc_info):
        for handle in self._handles:
            handle.remove()
        del self.model.backbone.compute_logits  # back to the class method
        return False

    def hidden_rows(self) -> torch.Tensor:
        return torch.cat(self.hidden)


def heads(model, hidden, prompt, codes, *, cached: bool, chunk: int = tf.DEFAULT_CHUNK):
    """heads_from_hidden on the cached path (no_grad, as forward_targets runs it) or on the
    gradient path (autograd on, hidden as a leaf that requires grad). Outputs are detached."""
    if cached:
        with torch.no_grad():
            main, codebook = tf.heads_from_hidden(model, hidden, prompt, codes, chunk=chunk)
    else:
        main, codebook = tf.heads_from_hidden(
            model, hidden.detach().clone().requires_grad_(True), prompt, codes, chunk=chunk
        )
    return main.detach(), codebook.detach()


def count_calls(monkeypatch, owner, name):
    """Wraps owner.name in place; the returned list gets one entry per call."""
    calls = []
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)
    return calls


def test_backbone_hidden_rows_are_the_hidden_states_fish_computes_while_generating():
    model = build_tiny_model(seed=0, head_width=8)
    prompt = prompt_of(model, "hello", references=[("ab", reference_codes(model, 5, seed=1))])
    with Recorder(model) as recorded:
        frames, _ = greedy(model, prompt, 12)
    codes = frames[:, 1:].T.contiguous()

    hidden, index = tf.backbone_hidden(model, prompt, codes)

    fish_rows = recorded.hidden_rows()
    # fish runs the backbone on a new frame only when another step follows, so a run that stops
    # at the length limit never computes the hidden of its last frame.
    assert fish_rows.shape[0] == prompt.shape[0] + len(frames) - 1
    assert hidden.shape == (prompt.shape[0] + len(frames), model.config.text.hidden_size)
    torch.testing.assert_close(hidden[: fish_rows.shape[0]], fish_rows, rtol=1e-4, atol=1e-5)
    assert index.frame_rows().tolist() == list(range(prompt.shape[0], prompt.shape[0] + len(frames)))


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "autograd"])
@pytest.mark.parametrize(
    "seed, max_new, stops_on_eos",
    [(8, 30, True), (11, 30, True), (5, 30, True), (0, 12, False)],  # seed 5 stops before any frame
)
def test_main_logits_argmax_is_the_generated_main_token_at_every_position_including_eos(
    seed, max_new, stops_on_eos, cached
):
    model = build_tiny_model(seed=seed, head_width=8)
    prompt = prompt_of(model, "hello", references=[("ab", reference_codes(model, 5, seed=1))])
    frames, reason = greedy(model, prompt, max_new)
    assert (reason == "eos") == stops_on_eos
    codes = frames[:, 1:].T.contiguous()
    hidden, _ = tf.backbone_hidden(model, prompt, codes)

    main_logits, _ = heads(model, hidden, prompt, codes, cached=cached)

    ids = tf.main_candidate_ids(model.config)
    frame_count = len(frames)
    assert main_logits.shape == (frame_count + 1, ids.numel())
    predicted = ids[main_logits.argmax(-1)]
    assert predicted[:frame_count].tolist() == frames[:, 0].tolist()
    if stops_on_eos:
        assert predicted[frame_count].item() == model.config.eos_token_id


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "autograd"])
@pytest.mark.parametrize(
    "head_width, seed, max_new, stops_on_eos",
    [(8, 8, 30, True), (8, 5, 30, True), (2048, 0, 6, False)],
)
def test_codebook_argmax_over_legal_ids_is_the_generated_code_of_every_frame(
    head_width, seed, max_new, stops_on_eos, cached
):
    model = build_tiny_model(seed=seed, head_width=head_width)
    prompt = prompt_of(model, "hello", references=[("ab", reference_codes(model, 5, seed=1))])
    frames, reason = greedy(model, prompt, max_new)
    assert (reason == "eos") == stops_on_eos
    codes = frames[:, 1:].T.contiguous()
    hidden, _ = tf.backbone_hidden(model, prompt, codes)

    _, codebook_logits = heads(model, hidden, prompt, codes, cached=cached)

    frame_count = len(frames)
    width = model.config.audio_decoder.vocab_size
    assert codebook_logits.shape == (frame_count, NUM_CODEBOOKS - 1, width)
    legal = min(RESIDUAL_LIMIT, width)
    if frame_count:
        # reference sampling never draws a residual code at or above the codebook size
        assert int(frames[:, 2:].max()) < RESIDUAL_LIMIT
        predicted = codebook_logits[:, :, :legal].argmax(-1)
        assert predicted.tolist() == frames[:, 2:].tolist()
    if width > RESIDUAL_LIMIT:
        # the limit has to matter here, or the check proves nothing about it
        assert (codebook_logits.argmax(-1) != codebook_logits[:, :, :legal].argmax(-1)).any()


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "autograd"])
@pytest.mark.parametrize("head_width, seed, max_new", [(8, 8, 30), (2048, 0, 6)])
def test_teacher_forced_logits_match_fish_step_by_step_decoding_in_fp32(head_width, seed, max_new, cached):
    model = build_tiny_model(seed=seed, head_width=head_width)
    prompt = prompt_of(model, "hello", references=[("ab", reference_codes(model, 5, seed=1))])
    with Recorder(model) as recorded:
        frames, reason = greedy(model, prompt, max_new)
    codes = frames[:, 1:].T.contiguous()
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    main_logits, codebook_logits = heads(model, hidden, prompt, codes, cached=cached)
    ids = tf.main_candidate_ids(model.config).to(main_logits.device)
    frame_count = len(frames)

    # fish's main logits are the full vocabulary; the step that drew eos is one more step.
    fish_main = torch.stack(recorded.main)[:, ids]
    steps = fish_main.shape[0]
    assert steps == frame_count + (1 if reason == "eos" else 0)
    torch.testing.assert_close(main_logits[:steps], fish_main, rtol=FP32_RTOL, atol=FP32_ATOL)

    # every step runs all heads; the step that drew eos has no frame to compare with
    fish_heads = torch.stack([torch.stack(per_head) for per_head in recorded.heads], dim=1)
    torch.testing.assert_close(codebook_logits, fish_heads[:frame_count], rtol=FP32_RTOL, atol=FP32_ATOL)


def sequence_of(model, seed=8, max_new=30, text="hello"):
    """A greedy run of the tiny model; returns (prompt, codes) of the frames it wrote."""
    prompt = prompt_of(model, text, references=[("ab", reference_codes(model, 5, seed=1))])
    frames, _ = greedy(model, prompt, max_new)
    return prompt, frames[:, 1:].T.contiguous()


@pytest.mark.parametrize("chunk", [1, 3, 7, 64])
def test_backbone_chunk_size_does_not_change_the_hidden_states(chunk, monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    length = prompt.shape[0] + codes.shape[1]
    whole, _ = tf.backbone_hidden(model, prompt, codes, chunk=1_000_000)
    calls = count_calls(monkeypatch, model.backbone, "forward")

    hidden, _ = tf.backbone_hidden(model, prompt, codes, chunk=chunk)

    assert len(calls) == math.ceil(length / chunk)  # the rows really went through in pieces
    torch.testing.assert_close(hidden, whole, rtol=FP32_RTOL, atol=FP32_ATOL)


def assert_cached_heads_match_one_pass(model, monkeypatch, chunk):
    """Under no_grad the tower runs in pieces of `chunk` rows: the outputs must equal one piece's,
    and the tower must have run ceil((L - 1) / chunk) times."""
    prompt, codes = sequence_of(model)
    length = prompt.shape[0] + codes.shape[1]
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    with torch.no_grad():
        whole_main, whole_codebook = tf.heads_from_hidden(model, hidden, prompt, codes, chunk=1_000_000)
    calls = count_calls(monkeypatch, model.audio_decoder, "run_shared")

    with torch.no_grad():
        main, codebook = tf.heads_from_hidden(model, hidden, prompt, codes, chunk=chunk)

    assert len(calls) == math.ceil((length - 1) / chunk)
    torch.testing.assert_close(main, whole_main, rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(codebook, whole_codebook, rtol=FP32_RTOL, atol=FP32_ATOL)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7, 64])
def test_cached_heads_under_no_grad_do_not_depend_on_the_chunk_size(chunk, monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    assert_cached_heads_match_one_pass(model, monkeypatch, chunk)


def test_a_tower_chunk_boundary_on_the_first_kept_row_changes_nothing(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    prompt_rows = sequence_of(model)[0].shape[0]
    # chunks start at 0, P - 1, 2 (P - 1), ...: one starts exactly on the first row a head keeps
    assert_cached_heads_match_one_pass(model, monkeypatch, chunk=prompt_rows - 1)


@pytest.mark.parametrize("chunk", [1, 3, 7, 64])
def test_the_heads_under_autograd_do_not_depend_on_the_chunk_size(chunk):
    # the gradient path runs the tower in one pass whatever the chunk; only the main logits are chunked
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    whole = 1_000_000  # one chunk covers the sequence
    hidden_whole, _ = tf.backbone_hidden(model, prompt, codes, chunk=whole)
    main_whole, codebook_whole = tf.heads_from_hidden(model, hidden_whole, prompt, codes, chunk=whole)

    hidden, _ = tf.backbone_hidden(model, prompt, codes, chunk=chunk)
    main, codebook = tf.heads_from_hidden(model, hidden_whole, prompt, codes, chunk=chunk)

    torch.testing.assert_close(hidden, hidden_whole, rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(main, main_whole, rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(codebook, codebook_whole, rtol=FP32_RTOL, atol=FP32_ATOL)


def test_cached_heads_grow_the_tower_caches_to_the_sequence_when_they_are_too_small():
    """heads_from_hidden is public and may run first on a model whose caches are small: the
    cached path must size them itself. Deleting its ensure_drama3_caches call makes this fail."""
    model = build_tiny_model(seed=8, head_width=8)
    prompt = prompt_of(model, "hello")
    codes = reference_codes(model, 12, seed=3)
    length = prompt.shape[0] + codes.shape[1]
    hidden = torch.randn(length, model.config.text.hidden_size, generator=torch.Generator().manual_seed(4))
    graded_main, graded_codebook = tf.heads_from_hidden(
        model, hidden.clone().requires_grad_(True), prompt, codes
    )  # the gradient path needs no caches

    fish_generate.ensure_drama3_caches(model, 4)  # too small for this sequence
    with torch.no_grad():
        main, codebook = tf.heads_from_hidden(model, hidden, prompt, codes, chunk=5)

    assert model.cache_capacity >= length
    torch.testing.assert_close(main, graded_main.detach(), rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(codebook, graded_codebook.detach(), rtol=FP32_RTOL, atol=FP32_ATOL)


def test_targets_do_not_depend_on_an_earlier_generation_in_the_caches():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    before = tf.forward_targets(model, prompt, codes)

    other_prompt = prompt_of(model, "a longer sentence, so the caches hold other rows and states too")
    greedy(model, other_prompt, 40)

    after = tf.forward_targets(model, prompt, codes)
    assert torch.equal(before.hidden, after.hidden)
    assert torch.equal(before.main_logits, after.main_logits)
    assert torch.equal(before.codebook_logits, after.codebook_logits)


def test_a_generation_after_forward_targets_is_unchanged():
    fresh = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(fresh)
    expected, _ = greedy(fresh, prompt_of(fresh, "another prompt"), 25)

    model = build_tiny_model(seed=8, head_width=8)
    prompt_used, codes_used = sequence_of(model)
    tf.forward_targets(model, prompt_used, codes_used)
    actual, _ = greedy(model, prompt_of(model, "another prompt"), 25)

    assert torch.equal(expected, actual)


def test_backward_from_the_heads_reaches_a_hidden_input_that_requires_grad():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    student_hidden = hidden.clone().requires_grad_(True)

    main_logits, codebook_logits = tf.heads_from_hidden(model, student_hidden, prompt, codes)
    (main_logits.square().sum() + codebook_logits.square().sum()).backward()

    assert student_hidden.grad is not None
    assert torch.isfinite(student_hidden.grad).all()
    assert student_hidden.grad.abs().sum() > 0


def test_the_gradient_path_and_the_cached_path_agree_in_fp32():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    source = hidden.clone().requires_grad_(True)

    graded_main, graded_codebook = tf.heads_from_hidden(model, source, prompt, codes)
    with torch.no_grad():
        cached_main, cached_codebook = tf.heads_from_hidden(model, hidden, prompt, codes, chunk=7)

    torch.testing.assert_close(graded_main.detach(), cached_main, rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(graded_codebook.detach(), cached_codebook, rtol=FP32_RTOL, atol=FP32_ATOL)


def test_the_gradient_path_leaves_the_tower_caches_as_they_were():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    attentions = [layer.transformer_layer.attention for layer in model.audio_decoder.shared_layers]
    before = [(attention.k_cache, attention.v_cache) for attention in attentions]
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    source = hidden.clone().requires_grad_(True)

    main_logits, codebook_logits = tf.heads_from_hidden(model, source, prompt, codes)
    (main_logits.sum() + codebook_logits.sum()).backward()

    for attention, (k_cache, v_cache) in zip(attentions, before):
        assert attention.k_cache is k_cache and attention.v_cache is v_cache
        assert not k_cache.requires_grad and k_cache.grad_fn is None


def test_heads_do_not_run_the_backbone(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    hidden, _ = tf.backbone_hidden(model, prompt, codes)

    def backbone_must_not_run(*args, **kwargs):
        raise AssertionError("heads_from_hidden ran the backbone")

    monkeypatch.setattr(model.backbone, "forward", backbone_must_not_run)
    with torch.no_grad():
        main_logits, codebook_logits = tf.heads_from_hidden(model, hidden, prompt, codes)
    graded_main, _ = tf.heads_from_hidden(model, hidden.clone().requires_grad_(True), prompt, codes)
    assert main_logits.shape[0] == codes.shape[1] + 1 and codebook_logits.shape[0] == codes.shape[1]
    assert graded_main.shape == main_logits.shape


def test_backbone_hidden_returns_ordinary_tensors_even_with_autograd_on():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)

    hidden, _ = tf.backbone_hidden(model, prompt, codes)

    assert not torch.is_inference(hidden)
    assert not hidden.requires_grad
    assert hidden.grad_fn is None


def test_forward_targets_packs_the_documented_shapes_indices_and_ids_on_the_cpu():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)  # eos after 12 frames

    targets = tf.forward_targets(model, prompt, codes)

    prompt_rows, frame_count = prompt.shape[0], codes.shape[1]
    length = prompt_rows + frame_count
    assert frame_count == 12
    assert targets.hidden.shape == (length, model.config.text.hidden_size)
    assert targets.main_logits.shape == (frame_count + 1, 1 + 8)
    assert targets.codebook_logits.shape == (frame_count, NUM_CODEBOOKS - 1, 8)
    assert targets.main_ids.tolist() == [model.config.eos_token_id, *range(32, 40)]
    assert targets.frame_rows.tolist() == list(range(prompt_rows, length))
    assert targets.main_rows.tolist() == list(range(prompt_rows - 1, length))
    assert targets.codebook_rows.tolist() == list(range(prompt_rows - 1, length - 1))
    assert (targets.prompt_rows, targets.frames) == (prompt_rows, frame_count)
    for tensor in (targets.hidden, targets.main_logits, targets.codebook_logits, targets.main_ids):
        assert tensor.device.type == "cpu" and not torch.is_inference(tensor) and not tensor.requires_grad
    assert targets.hidden.dtype == torch.float32 and targets.codebook_logits.dtype == torch.float32
    assert targets.main_ids.dtype == torch.long and targets.frame_rows.dtype == torch.long


def test_forward_targets_without_codebooks_skips_the_tower_and_keeps_the_main_logits(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    full = tf.forward_targets(model, prompt, codes)

    def tower_must_not_run(*args, **kwargs):
        raise AssertionError("forward_targets(codebooks=False) ran the codebook heads")

    monkeypatch.setattr(tf, "_tower_heads", tower_must_not_run)
    lean = tf.forward_targets(model, prompt, codes, codebooks=False)

    assert lean.codebook_logits is None
    assert torch.equal(lean.main_logits, full.main_logits)
    assert torch.equal(lean.hidden, full.hidden)
    assert lean.main_rows.tolist() == full.main_rows.tolist()
    with pytest.raises(AssertionError, match="codebook heads"):
        tf.forward_targets(model, prompt, codes)  # the patch is live: the default does run the tower
    frames = torch.cat((codes[:1] + model.config.semantic_start_token_id, codes)).T
    with pytest.raises(ValueError, match="codebooks=False"):
        tf.argmax_agreement(lean, frames, eos_id=model.config.eos_token_id, finished_by_eos=True)


def test_argmax_agreement_counts_every_position_and_reports_each_miss_with_its_margin():
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)  # eos after 12 frames
    frames = torch.cat((codes[:1] + model.config.semantic_start_token_id, codes)).T
    targets = tf.forward_targets(model, prompt, codes)

    agreement = tf.argmax_agreement(targets, frames, eos_id=model.config.eos_token_id, finished_by_eos=True)

    assert set(agreement.compared) == {"code0", *(f"code{j}" for j in range(1, NUM_CODEBOOKS))}
    assert agreement.compared["code0"] == 13  # 12 frames and the eos after them
    assert agreement.compared["code9"] == 12
    assert agreement.matched == agreement.compared
    assert agreement.mismatches == []

    # a frame misaligned by one row must show up, with the margin and the gap of each miss
    misaligned = tf.argmax_agreement(
        targets, frames.roll(1, dims=0), eos_id=model.config.eos_token_id, finished_by_eos=True
    )
    assert misaligned.mismatches
    for miss in misaligned.mismatches:
        assert {"output", "frame", "teacher_forced", "generated", "margin", "gap"} <= set(miss)
        assert miss["margin"] >= 0 and miss["gap"] >= 0
    assert sum(misaligned.matched.values()) < sum(misaligned.compared.values())


def striped_frames(config, count):
    """[count, 1 + N] frames in which neighbouring frames differ in every output, so that a
    one-frame shift can never match by chance."""
    k = torch.arange(count)
    rows = torch.zeros(count, 2 + NUM_CODEBOOKS - 1, dtype=torch.long)
    rows[:, 0] = config.semantic_start_token_id + k % 8
    rows[:, 1] = k % 8  # code 0, which is the main token minus semantic_start
    for j in range(NUM_CODEBOOKS - 1):
        rows[:, 2 + j] = (k + j) % 8
    return rows


def targets_predicting(config, rows):
    """Targets whose heads put all their mass on `rows` ([T, 1 + N]: the main token and the codes
    each frame is predicted to have), with eos predicted after the last frame."""
    head_width = config.audio_decoder.vocab_size
    ids = tf.main_candidate_ids(config)
    count = rows.shape[0]
    main = torch.zeros(count + 1, ids.numel())
    main[torch.arange(count), (ids[None, :] == rows[:, :1]).long().argmax(-1)] = 1.0
    main[count, (ids == config.eos_token_id).long().argmax()] = 1.0
    codebook = torch.zeros(count, NUM_CODEBOOKS - 1, head_width)
    for j in range(NUM_CODEBOOKS - 1):
        codebook[torch.arange(count), j, rows[:, 2 + j]] = 1.0
    length = count + 1
    return tf.Targets(
        hidden=torch.zeros(length, 1),
        main_logits=main,
        main_ids=ids,
        codebook_logits=codebook,
        frame_rows=torch.arange(1, length),
        main_rows=torch.arange(0, length),
        codebook_rows=torch.arange(0, count),
        prompt_rows=1,
        frames=count,
    )


def test_a_correct_alignment_matches_its_own_frames_and_not_the_neighbouring_ones():
    config = build_tiny_model(seed=8, head_width=8).config
    frames = striped_frames(config, 12)
    targets = targets_predicting(config, frames)

    agreement = tf.argmax_agreement(targets, frames, eos_id=config.eos_token_id, finished_by_eos=True)

    assert agreement.mismatches == [] and agreement.matched == agreement.compared
    for shift in (-1, 1):
        counts = tf.shifted_agreement(targets, frames, shift)
        assert all(matched == 0 for matched, _ in counts.values())
        assert all(compared == 11 for _, compared in counts.values())  # the overlap, no eos


def test_the_one_frame_control_catches_a_target_that_is_one_frame_late():
    config = build_tiny_model(seed=8, head_width=8).config
    frames = striped_frames(config, 12)
    late = torch.cat((frames[1:], frames[-1:]))  # the head for frame k predicts frame k + 1
    targets = targets_predicting(config, late)

    agreement = tf.argmax_agreement(targets, frames, eos_id=config.eos_token_id, finished_by_eos=True)

    assert agreement.matched["code0"] < agreement.compared["code0"]  # aligned agreement is low
    assert tf.shifted_agreement(targets, frames, +1)["code0"] == (11, 11)  # the control is perfect


@pytest.mark.parametrize(
    "kwargs, verdict",
    [
        (dict(frames=40, distinct_main=12, aligned_rate=1.0, main_rate=1.0, control_rate=0.2), "pass"),
        (dict(frames=40, distinct_main=12, aligned_rate=0.94, main_rate=1.0, control_rate=0.2), "inconclusive"),
        (dict(frames=40, distinct_main=7, aligned_rate=1.0, main_rate=1.0, control_rate=0.2), "inconclusive"),
        (dict(frames=40, distinct_main=12, aligned_rate=1.0, main_rate=1.0, control_rate=0.6), "inconclusive"),
        (dict(frames=1, distinct_main=1, aligned_rate=1.0, main_rate=1.0, control_rate=None), "inconclusive"),
        (dict(frames=0, distinct_main=0, aligned_rate=None, main_rate=None, control_rate=None), "inconclusive"),
    ],
)
def test_the_verdict_is_pass_only_when_alignment_the_control_and_the_diversity_all_hold(kwargs, verdict):
    from teacher import check_teacher_forced as check

    assert check.judge(**kwargs)[0] == verdict


def test_the_check_script_writes_a_report_and_a_sample_on_the_fake_model(tmp_path):
    from teacher import check_teacher_forced as check

    assert check.main(["--checkpoint", "fake", "--out", str(tmp_path)]) == 0

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["complete"] is True and report["cases_done"] == report["cases_total"] == 3
    assert report["verdict"] in {"pass", "inconclusive"}
    assert [case["name"] for case in report["cases"]] == ["short", "clone", "long"]
    assert report["cases"][1]["references"] == 1 and report["cases"][0]["references"] == 0
    for case in report["cases"]:
        assert case["mismatch_count"] == 0
        assert all(counts["matched"] == counts["compared"] for counts in case["agreement"].values())
        assert case["aligned"]["rate"] == 1.0
        assert case["verdict"] in {"pass", "inconclusive"} and case["distinct_main_tokens"] >= 1
        assert set(case["control"]) == set(case["agreement"])
        assert case["tensors"]["hidden"]["shape"][0] == case["prompt_rows"] + case["frames"]
        assert case["bytes"]["measured"] >= case["bytes"]["measured_hidden_and_main"] > 0
    sample = torch.load(tmp_path / "sample.pt", weights_only=True)
    assert sample["name"] == "short"
    assert sample["hidden"].shape[0] == sample["prompt"].shape[0] + sample["codes"].shape[1]


def test_report_json_is_written_after_every_case_so_a_failing_third_case_keeps_the_first_two(tmp_path, monkeypatch):
    from teacher import check_teacher_forced as check

    engine = check.fake_engine()
    cases = check.fake_cases(engine)
    synthesize = engine.synthesize
    calls = []

    def third_case_fails(request):
        calls.append(request)
        if len(calls) == 3:
            raise RuntimeError("third case fails")
        return synthesize(request)

    monkeypatch.setattr(engine, "synthesize", third_case_fails)
    with pytest.raises(RuntimeError, match="third case fails"):
        check.run_checks(engine, cases, tmp_path, voice=None, max_new_tokens=check.FAKE_MAX_FRAMES)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert [case["name"] for case in report["cases"]] == ["short", "clone"]
    assert report["cases_done"] == 2 and report["cases_total"] == 3 and report["complete"] is False
    assert report["verdict"] == "inconclusive"
    assert torch.load(tmp_path / "sample.pt", weights_only=True)["name"] == "short"


@pytest.mark.parametrize("how", ["file", "module"])
def test_the_check_script_runs_by_file_path_and_as_a_module(tmp_path, how):
    repo = Path(__file__).resolve().parents[2]
    out = tmp_path / how
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)  # the repo root must come from the script, not from the environment
    arguments = ["--checkpoint", "fake", "--out", str(out)]
    if how == "file":
        # -I: no script directory, no cwd and no PYTHON* variables on sys.path; run from another directory
        command = [sys.executable, "-I", str(repo / "teacher" / "check_teacher_forced.py"), *arguments]
        cwd = tmp_path
    else:
        command = [sys.executable, "-m", "teacher.check_teacher_forced", *arguments]
        cwd = repo
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["cases_done"] == report["cases_total"] == 3


def test_recomputed_tower_layers_give_the_same_gradient_with_live_caches(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    prompt, codes = sequence_of(model)
    hidden, _ = tf.backbone_hidden(model, prompt, codes)
    with torch.no_grad():
        tf.heads_from_hidden(model, hidden, prompt, codes, chunk=7)  # leaves the tower caches allocated

    def grad_with(rows):
        monkeypatch.setattr(tf, "RECOMPUTE_ROWS", rows)
        source = hidden.clone().requires_grad_(True)
        main_logits, codebook_logits = tf.heads_from_hidden(model, source, prompt, codes)
        (main_logits.square().sum() + codebook_logits.square().sum()).backward()
        return source.grad

    kept, recomputed = grad_with(10**9), grad_with(0)
    torch.testing.assert_close(recomputed, kept, rtol=FP32_RTOL, atol=FP32_ATOL)


BATCH_LENGTHS = [(5, 1), (40, 2), (70, 3), (140, 4), (0, 5)]  # frames per sample: lengths straddle the 64-row GDN chunk


def batch_items(model):
    """Four samples of different lengths and one with no frames, as (prompt, codes) pairs."""
    items = []
    texts = ["hi", "a longer sentence for the batch, more rows here", "hello", "hello there friend", "ok"]
    for text, (frames, seed) in zip(texts, BATCH_LENGTHS):
        prompt = prompt_of(model, text, references=[("ab", reference_codes(model, 5, seed=seed))])
        items.append((prompt, reference_codes(model, frames, seed=seed + 10)))
    return items


def max_abs_difference(left, right):
    return max((a.float() - b.float()).abs().max().item() for a, b in zip(left, right))


@pytest.mark.parametrize("codebooks", [False, True], ids=["main", "codebooks"])
def test_batched_targets_match_one_by_one_in_fp32(codebooks):
    model = build_tiny_model(seed=8, head_width=8)
    items = batch_items(model)
    singles = [tf.forward_targets(model, prompt, codes, codebooks=codebooks) for prompt, codes in items]

    batched = tf.forward_targets_batch(model, items, codebooks=codebooks)

    assert len(batched) == len(items)
    for single, together in zip(singles, batched):
        assert together.hidden.shape == single.hidden.shape and together.main_logits.shape == single.main_logits.shape
        assert (together.prompt_rows, together.frames) == (single.prompt_rows, single.frames)
        assert together.frame_rows.tolist() == single.frame_rows.tolist()
        assert together.main_rows.tolist() == single.main_rows.tolist()
        torch.testing.assert_close(together.hidden, single.hidden, rtol=0, atol=1e-5)
        torch.testing.assert_close(together.main_logits, single.main_logits, rtol=0, atol=1e-5)
        if codebooks:
            torch.testing.assert_close(together.codebook_logits, single.codebook_logits, rtol=0, atol=1e-5)
        else:
            assert together.codebook_logits is None
    print("fp32 max abs diff hidden", max_abs_difference([s.hidden for s in singles], [t.hidden for t in batched]))
    print("fp32 max abs diff main_logits", max_abs_difference([s.main_logits for s in singles], [t.main_logits for t in batched]))


def test_batched_targets_match_one_by_one_in_bf16():
    model = build_tiny_model(seed=8, head_width=8, dtype=torch.bfloat16)
    items = batch_items(model)
    singles = [tf.forward_targets(model, prompt, codes, codebooks=False) for prompt, codes in items]

    batched = tf.forward_targets_batch(model, items)

    for name in ("hidden", "main_logits"):
        left = [getattr(s, name) for s in singles]
        right = [getattr(t, name) for t in batched]
        scale = max(x.float().abs().max().item() for x in left)
        difference = max_abs_difference(left, right)
        # Measured on the tiny model (CPU, 2024-era torch): 0.0 for both outputs. The bound is 1% of the
        # largest magnitude, about two bf16 ulps at that size; a wrong row or a leaked pad is far larger.
        assert difference <= 0.01 * scale, f"{name}: max abs diff {difference} against scale {scale}"
    assert all(t.hidden.dtype == torch.bfloat16 for t in batched)


def test_a_batch_runs_the_backbone_once_for_all_its_samples(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    items = batch_items(model)
    calls = count_calls(monkeypatch, model.backbone, "forward")

    tf.forward_targets_batch(model, items)

    assert len(calls) == 1


def test_a_batched_sample_longer_than_the_batch_limit_is_refused(monkeypatch):
    model = build_tiny_model(seed=8, head_width=8)
    items = batch_items(model)
    monkeypatch.setattr(tf, "BATCH_MAX_LENGTH", 100)
    with pytest.raises(ValueError, match="at most 100 rows"):
        tf.backbone_hidden_batch(model, items)


def test_caches_left_by_a_batch_or_a_single_sample_do_not_change_the_next_result_in_either_order():
    """Batch size changes the cache allocation: a long batch followed by a short single, a single
    followed by a longer batch, and a batch of two after a batch of four. Each single must equal the
    result it gave before any batch ran, and each batch must equal its one-by-one results."""
    model = build_tiny_model(seed=8, head_width=8)
    items = batch_items(model)
    short, long_sample = items[0], items[3]
    baseline_short = tf.backbone_hidden(model, *short)[0]
    baseline_long = tf.backbone_hidden(model, *long_sample)[0]

    batched = tf.backbone_hidden_batch(model, items)  # batch of five, longest sample last
    after_batch = tf.backbone_hidden(model, *short)[0]
    torch.testing.assert_close(after_batch, baseline_short, rtol=0, atol=1e-5)

    tf.backbone_hidden(model, *long_sample)  # a single that needs a longer cache than the batch had
    batched_again = tf.backbone_hidden_batch(model, [items[0], items[1]])  # a smaller batch after a single
    torch.testing.assert_close(batched_again[0][0], baseline_short, rtol=0, atol=1e-5)
    after_small_batch = tf.backbone_hidden(model, *long_sample)[0]
    torch.testing.assert_close(after_small_batch, baseline_long, rtol=0, atol=1e-5)
    for (hidden, _), (prompt, codes) in zip(batched, items):
        torch.testing.assert_close(hidden, tf.backbone_hidden(model, prompt, codes)[0], rtol=0, atol=1e-5)

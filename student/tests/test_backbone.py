"""StudentBackbone 的外部行为：只经 forward、embed、compute_logits、setup_caches 这些公开接口检查。"""

import pytest
import torch

from fish_speech.models.text2semantic.fish_omni.generate import generate_drama3
from student.backbone import StudentBackbone, student_model
from student.tests.tiny import gemma_backbone, make_prompt, random_decoder, teacher_text_config
from teacher.load import load_teacher
from teacher.tests.fake_checkpoint import build_fake_checkpoint, write_checkpoint

WIDTH = teacher_text_config().hidden_size  # 教师 hidden，学生的输入宽度
LENGTH = 20  # 远长于滑窗 4


def _inputs(seed: int, batch: int = 1, length: int = LENGTH) -> torch.Tensor:
    return torch.randn(batch, length, WIDTH, generator=torch.Generator().manual_seed(seed))


def test_chunked_prefill_then_single_steps_with_cache_matches_whole_sequence():
    backbone = gemma_backbone(seed=1)
    x = _inputs(1)
    with torch.no_grad():
        whole = backbone(inputs_embeds=x)  # 整段、不用 cache
        backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
        parts = [
            backbone(inputs_embeds=x[:, start:end], input_pos=torch.arange(start, end))
            for start, end in [(0, 7), (7, 14)]
        ]
        for pos in range(14, LENGTH):  # 逐行解码
            parts.append(backbone(inputs_embeds=x[:, pos : pos + 1], input_pos=torch.arange(pos, pos + 1)))
    assert torch.allclose(torch.cat(parts, dim=1), whole, atol=1e-4, rtol=1e-4)


def test_decoder_embedding_tables_are_never_read():
    # 库若用 embedding 表反查 token（PLE 的老路），输出会变 NaN；这里两张表都是 NaN，输出必须仍然有限
    decoder = random_decoder(seed=2)
    with torch.no_grad():
        decoder.embed_tokens.weight.fill_(float("nan"))
        decoder.embed_tokens_per_layer.weight.fill_(float("nan"))
    backbone = gemma_backbone(decoder=decoder)
    with torch.no_grad():
        out = backbone(inputs_embeds=_inputs(2))
    assert out.shape == (1, LENGTH, WIDTH)
    assert torch.isfinite(out).all()


def _positions(start: int, end: int) -> torch.Tensor:
    return torch.arange(start, end)


def test_continuing_must_start_where_the_cache_ends():
    backbone = gemma_backbone(seed=10)
    backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
    x = _inputs(10)
    with torch.no_grad():
        backbone(inputs_embeds=x[:, :5], input_pos=_positions(0, 5))
        with pytest.raises(ValueError):  # 缓存只到 5，位置 7 接不上
            backbone(inputs_embeds=x[:, 7:9], input_pos=_positions(7, 9))


def test_without_setup_caches_only_a_run_from_zero_is_accepted():
    backbone = gemma_backbone(seed=8)
    x = _inputs(8, length=8)
    with torch.no_grad():
        whole = backbone(inputs_embeds=x)
        assert torch.allclose(backbone(inputs_embeds=x, input_pos=_positions(0, 8)), whole, atol=1e-4)
        with pytest.raises(ValueError):  # 没有 cache，不能从位置 8 接着跑
            backbone(inputs_embeds=x[:, :4], input_pos=_positions(8, 12))


def test_positions_must_be_contiguous():
    backbone = gemma_backbone(seed=11)
    backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
    x = _inputs(11, length=3)
    with torch.no_grad(), pytest.raises(ValueError):
        backbone(inputs_embeds=x, input_pos=torch.tensor([0, 1, 3]))


def test_rows_and_positions_beyond_the_setup_capacity_are_refused():
    backbone = gemma_backbone(seed=12)
    backbone.setup_caches(max_batch_size=1, max_seq_len=10)
    with torch.no_grad():
        with pytest.raises(ValueError):
            backbone(inputs_embeds=_inputs(12, length=11), input_pos=_positions(0, 11))
        with pytest.raises(ValueError):
            backbone(inputs_embeds=_inputs(12, batch=2, length=4), input_pos=_positions(0, 4))


def test_second_request_on_the_same_object_matches_a_fresh_object():
    used, fresh = gemma_backbone(seed=5), gemma_backbone(seed=5)
    long_request, short_request = _inputs(6), _inputs(7, length=9)
    used.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
    fresh.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
    with torch.no_grad():
        used(inputs_embeds=long_request[:, :11], input_pos=_positions(0, 11))
        used(inputs_embeds=long_request[:, 11:], input_pos=_positions(11, LENGTH))
        got = used(inputs_embeds=short_request, input_pos=_positions(0, 9))
        want = fresh(inputs_embeds=short_request, input_pos=_positions(0, 9))
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)


def test_training_call_in_the_middle_of_a_cached_request_leaves_the_cache_alone():
    backbone = gemma_backbone(seed=3)
    x, other = _inputs(3), _inputs(4)
    with torch.no_grad():
        whole = backbone(inputs_embeds=x)
        other_whole = backbone(inputs_embeds=other)
        backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
        first = backbone(inputs_embeds=x[:, :7], input_pos=_positions(0, 7))
        assert torch.allclose(backbone(inputs_embeds=other), other_whole, atol=1e-4)
        rest = backbone(inputs_embeds=x[:, 7:], input_pos=_positions(7, LENGTH))
    assert torch.allclose(torch.cat([first, rest], dim=1), whole, atol=1e-4, rtol=1e-4)


def test_right_padded_batch_rows_equal_their_rows_run_alone():
    backbone = gemma_backbone(seed=13)
    x = _inputs(13, batch=2)
    x[1, 12:] = 100.0 * torch.randn(LENGTH - 12, WIDTH, generator=torch.Generator().manual_seed(99))
    with torch.no_grad():
        batched = backbone(inputs_embeds=x)
        alone_full = backbone(inputs_embeds=x[:1])
        alone_short = backbone(inputs_embeds=x[1:, :12])
    assert torch.allclose(batched[:1], alone_full, atol=1e-4, rtol=1e-4)
    assert torch.allclose(batched[1:, :12], alone_short, atol=1e-4, rtol=1e-4)


def test_static_kv_len_is_refused_with_the_env_switch_in_the_message():
    backbone = gemma_backbone(seed=14)
    backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
    with pytest.raises(NotImplementedError, match="设 FISH_DRAMA3_CUDA_GRAPH=0"):
        backbone(inputs_embeds=_inputs(14, length=1), input_pos=_positions(0, 1), static_kv_len=1)


def test_output_is_in_the_backbone_dtype_and_teacher_width_when_the_decoder_is_float64():
    backbone = gemma_backbone(seed=9, decoder_dtype=torch.float64, dtype=torch.float32)
    with torch.no_grad():
        out = backbone(inputs_embeds=_inputs(9, length=6))
    assert out.dtype == torch.float32
    assert out.shape == (1, 6, WIDTH)
    assert torch.isfinite(out).all()


def test_projections_follow_the_decoder_norm_not_its_unused_embedding_tables():
    # 嵌入表不加载、dtype 可能与 decoder 其余部分不同；投影的 dtype 要跟着 decoder 的 norm 走
    decoder = random_decoder(seed=34)
    decoder.embed_tokens.to(torch.float64)
    decoder.embed_tokens_per_layer.to(torch.float64)
    backbone = gemma_backbone(decoder=decoder)
    with torch.no_grad():
        out = backbone(inputs_embeds=_inputs(34, length=6))
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


@pytest.fixture(scope="module")
def teacher_dir(tmp_path_factory):
    fake = build_fake_checkpoint(seed=7, dtype=torch.float32, variant="v1")
    return write_checkpoint(tmp_path_factory.mktemp("teacher"), fake.tensors, fake.config)


@pytest.fixture
def teacher(teacher_dir):
    # 每个测试重新加载：教师的 cache 与 cache_capacity 是共享状态，不让测试之间串味
    return load_teacher(teacher_dir, device="cpu", dtype=torch.float32)


def _teacher_inputs(teacher, seed: int, length: int) -> torch.Tensor:
    width = teacher.config.text.hidden_size
    return torch.randn(1, length, width, generator=torch.Generator().manual_seed(seed))


def test_passthrough_equals_the_teacher_backbone_on_a_whole_sequence(teacher):
    x = _teacher_inputs(teacher, seed=20, length=9)
    student = StudentBackbone.passthrough(teacher.backbone)
    with torch.no_grad():
        assert torch.equal(student(inputs_embeds=x), teacher.backbone(inputs_embeds=x))


def test_passthrough_equals_the_teacher_backbone_chunked_with_cache(teacher):
    x = _teacher_inputs(teacher, seed=21, length=12)
    spans = [(0, 5), (5, 9), (9, 12)]
    student = StudentBackbone.passthrough(teacher.backbone)
    with torch.no_grad():
        student.setup_caches(max_batch_size=1, max_seq_len=12)
        got = torch.cat([student(inputs_embeds=x[:, s:e], input_pos=_positions(s, e)) for s, e in spans], dim=1)
        teacher.backbone.setup_caches(max_batch_size=1, max_seq_len=12)
        want = torch.cat(
            [teacher.backbone(inputs_embeds=x[:, s:e], input_pos=_positions(s, e)) for s, e in spans], dim=1
        )
    assert torch.equal(got, want)


def test_passthrough_embeds_and_scores_like_the_teacher(teacher):
    ids = torch.tensor([[3, 4, 5, 6]])
    hidden = _teacher_inputs(teacher, seed=22, length=4)
    student = StudentBackbone.passthrough(teacher.backbone)
    with torch.no_grad():
        assert torch.equal(student.embed(ids), teacher.backbone.embed(ids))
        assert torch.equal(student.compute_logits(hidden), teacher.backbone.compute_logits(hidden))


# 25 跑满 8 帧，31 在第 7 帧出 eos：两种结束都要比对，且都走过单行带 cache 的解码
@pytest.mark.parametrize("sample_seed", [25, 31])
def test_passthrough_student_generates_the_teacher_frames_under_the_same_seed(teacher, monkeypatch, sample_seed):
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "0")
    prompt = make_prompt(teacher.config, "hello there", seed=23)
    torch.manual_seed(sample_seed)
    want, want_reason = generate_drama3(teacher, prompt, max_new_tokens=8, prefill_chunk_size=5)
    student = student_model(teacher, StudentBackbone.passthrough(teacher.backbone))
    torch.manual_seed(sample_seed)
    got, got_reason = generate_drama3(student, prompt, max_new_tokens=8, prefill_chunk_size=5)
    assert len(want) >= 7
    assert torch.equal(got, want)
    assert got_reason == want_reason


def test_untrained_gemma_student_finishes_a_request_through_the_same_interface(teacher, monkeypatch):
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "0")
    prompt = make_prompt(teacher.config, "hello there", seed=25)
    backbone = gemma_backbone(seed=25)
    student = student_model(teacher, backbone)
    assert student.backbone is backbone
    torch.manual_seed(29)  # 跑满 8 帧，每一步都走过 Gemma 的单行带 cache 解码
    frames, reason = generate_drama3(student, prompt, max_new_tokens=8, prefill_chunk_size=5)
    assert frames.shape == (8, 1 + teacher.config.audio_decoder.num_codebooks)
    assert reason == "length"


def test_frozen_decoder_passes_gradients_only_to_the_input_and_output_projections():
    decoder = random_decoder(seed=30)
    decoder.requires_grad_(False)
    backbone = gemma_backbone(decoder=decoder)
    x = _inputs(30, length=6).requires_grad_(True)
    backbone(inputs_embeds=x).pow(2).sum().backward()
    projections = [*backbone.input_projection.parameters(), *backbone.output_projection.parameters()]
    assert x.grad is not None and x.grad.abs().sum() > 0
    for param in projections:
        assert param.grad is not None and param.grad.abs().sum() > 0
    trainable_elsewhere = [p for p in backbone.parameters() if all(p is not q for q in projections)]
    assert all(p.grad is None for p in trainable_elsewhere)


def test_to_ple_starts_at_zero_and_its_weight_changes_the_output():
    backbone = gemma_backbone(seed=31)
    x = _inputs(31, length=8)
    to_ple = backbone.input_projection.to_ple
    assert torch.count_nonzero(to_ple.weight) == 0 and torch.count_nonzero(to_ple.bias) == 0
    with torch.no_grad():
        before = backbone(inputs_embeds=x)
        to_ple.weight.copy_(torch.randn(to_ple.weight.shape, generator=torch.Generator().manual_seed(32)) * 0.1)
        after = backbone(inputs_embeds=x)
    assert not torch.allclose(before, after, atol=1e-5)


def test_a_failed_cached_step_cannot_be_resumed_in_place():
    """decoder 中途抛异常时 cache 只写了一部分：同一位置续跑必须报错，从位置 0 重来正常。"""
    backbone = gemma_backbone(seed=34)
    x = _inputs(34, length=8)
    with torch.no_grad():
        backbone.setup_caches(max_batch_size=1, max_seq_len=16)
        want = backbone(inputs_embeds=x[:, :5], input_pos=_positions(0, 5))
        last_layer = backbone.core.decoder.layers[-1]
        hook = last_layer.register_forward_pre_hook(lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            backbone(inputs_embeds=x[:, 5:6], input_pos=_positions(5, 6))
        hook.remove()
        with pytest.raises(ValueError):
            backbone(inputs_embeds=x[:, 5:6], input_pos=_positions(5, 6))
        got = backbone(inputs_embeds=x[:, :5], input_pos=_positions(0, 5))
    assert torch.equal(got, want)


def test_setup_caches_records_the_capacity_on_gemma_and_passthrough(teacher):
    backbone = gemma_backbone(seed=33)
    backbone.setup_caches(max_batch_size=2, max_seq_len=40)
    assert (backbone.max_batch_size, backbone.max_seq_len) == (2, 40)
    student = StudentBackbone.passthrough(teacher.backbone)
    student.setup_caches(max_batch_size=1, max_seq_len=12)
    assert (student.max_batch_size, student.max_seq_len) == (1, 12)


# ---------------------------------------------------------------- 混合精度：decoder、投影、输出各自的 dtype

# bf16 decoder 的分块偏差：种子 43、44、45 实测最大 0.023、0.031、0.089（同路径 fp32 约 1e-5）；
# 丢掉历史的坏 cache 最大约 2.4（输出绝对值最大约 2.2）。容限 0.15 夹在两者之间
MIXED_ATOL = 0.15


def _mixed(seed: int, decoder=None) -> StudentBackbone:
    """三种精度各不相同：decoder bf16、投影 fp32、backbone 的输出 bf16（与教师一致）。"""
    return gemma_backbone(
        seed, decoder=decoder, decoder_dtype=torch.bfloat16, projection_dtype=torch.float32, dtype=torch.bfloat16
    )


@pytest.mark.parametrize(
    "decoder_dtype, projection_dtype", [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)]
)
def test_decoder_and_projections_in_different_dtypes_run_and_each_keeps_its_own(decoder_dtype, projection_dtype):
    backbone = gemma_backbone(
        seed=40, decoder_dtype=decoder_dtype, projection_dtype=projection_dtype, dtype=torch.bfloat16
    )
    x = _inputs(40)
    with torch.no_grad():
        hidden = backbone.projected_hidden(x)
        out = backbone(inputs_embeds=x)
    assert backbone.core.decoder.norm.weight.dtype == decoder_dtype
    assert hidden.dtype == projection_dtype
    assert out.dtype == torch.bfloat16 and out.shape == (1, LENGTH, WIDTH)
    assert torch.isfinite(hidden).all() and torch.isfinite(out).all()


def test_forward_is_projected_hidden_cast_to_the_backbone_dtype():
    backbone = _mixed(seed=41)
    x = _inputs(41)
    with torch.no_grad():
        hidden = backbone.projected_hidden(x)
        out = backbone(inputs_embeds=x)
    assert hidden.dtype == torch.float32 and out.dtype == torch.bfloat16
    assert torch.equal(hidden.to(backbone.dtype), out)


def test_output_input_rms_divides_the_decoder_output_before_the_output_projection():
    """rms 是固定标量：decoder 输出除以它，再过输出投影。权重乘 r、rms 设成 r 的学生，和 rms 为 1 的学生输出逐位相同（r 取 2 的幂，缩放精确）。"""
    plain = gemma_backbone(seed=43)
    scaled = gemma_backbone(seed=43, output_input_rms=8.0)
    with torch.no_grad():
        scaled.output_projection.weight.copy_(plain.output_projection.weight * 8.0)
        scaled.output_projection.bias.copy_(plain.output_projection.bias)
    x = _inputs(43)
    with torch.no_grad():
        assert torch.equal(scaled.projected_hidden(x), plain.projected_hidden(x))
    assert (plain.output_input_rms, scaled.output_input_rms) == (1.0, 8.0)
    assert "output_input_rms" not in scaled.state_dict()  # 固定标量：不是参数，也不进 state


def test_gradients_from_projected_hidden_reach_both_fp32_projections_and_stop_at_the_frozen_decoder():
    decoder = random_decoder(seed=42, dtype=torch.bfloat16)
    decoder.requires_grad_(False)
    backbone = _mixed(seed=42, decoder=decoder)
    x = _inputs(42).requires_grad_(True)
    backbone.projected_hidden(x).pow(2).sum().backward()
    projections = [*backbone.input_projection.parameters(), *backbone.output_projection.parameters()]
    for param in projections:
        assert param.dtype == torch.float32
        assert param.grad is not None and param.grad.dtype == torch.float32 and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in backbone.parameters() if all(p is not q for q in projections))


def test_mixed_precision_chunked_with_cache_matches_the_whole_sequence():
    backbone = _mixed(seed=43)
    x = _inputs(43)
    with torch.no_grad():
        whole = backbone.projected_hidden(x)
        backbone.setup_caches(max_batch_size=1, max_seq_len=LENGTH)
        parts = [backbone.projected_hidden(x[:, s:e], input_pos=_positions(s, e)) for s, e in [(0, 7), (7, 14)]]
        for pos in range(14, LENGTH):  # 逐行解码
            parts.append(backbone.projected_hidden(x[:, pos : pos + 1], input_pos=_positions(pos, pos + 1)))
    assert torch.allclose(torch.cat(parts, dim=1), whole, atol=MIXED_ATOL, rtol=0)

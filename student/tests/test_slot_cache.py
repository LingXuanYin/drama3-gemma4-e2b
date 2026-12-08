"""按路固定缓存（open_slot_caches）：只经 forward 和缓存项的 k_cache、v_cache 属性检查外部行为。"""

from contextlib import contextmanager

import pytest
import torch

from student.tests.tiny import KV_SHARED_LAYERS, LAYER_TYPES, gemma_backbone, random_decoder, teacher_text_config
from teacher.tests.test_int4_experts import host_sync_refused

WIDTH = teacher_text_config().hidden_size  # 教师 hidden，学生的输入宽度
SLOTS = 3
CAPACITY = 20
PROMPTS = (9, 12, 7)  # 三条长度不同，都明显长过滑窗 4
CHUNK = 5  # prefill 分两块：[0, CHUNK) 和 [CHUNK, 长度)
STEPS = 5  # 之后三条一起逐行解码的步数

# 容限：fp64 下按路路径与整段前向只差 ~1e-15，逻辑是精确的，容限取 1e-10。
# fp32 下两边走的 sdpa 核不同（带掩码 vs is_causal），实测偏差 prefill 3.0e-5、decode 1.1e-5，
# 是舍入噪声（现有单条 DynamicCache 路径对整段前向的 fp32 偏差也是 2.9e-5），所以 fp32 容限放到 1e-4。
TOLERANCE = {torch.float64: 1e-10, torch.float32: 1e-4}


def _sequences(seed: int, dtype: torch.dtype) -> list[torch.Tensor]:
    """每条序列 = prompt + 之后逐行解码要喂的输入，形状 [长度, WIDTH]。"""
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(length + STEPS, WIDTH, generator=gen).to(dtype) for length in PROMPTS]


@contextmanager
def _bound_to(caches, slot: int):
    """与批量解码器的 bound_to 相同：每项的 k_cache、v_cache 换成 [slot:slot+1] 视图，退出时换回整块。"""
    full = [(item.k_cache, item.v_cache) for item in caches]
    for item, (k, v) in zip(caches, full):
        item.k_cache, item.v_cache = k[slot : slot + 1], v[slot : slot + 1]
    try:
        yield
    finally:
        for item, (k, v) in zip(caches, full):
            item.k_cache, item.v_cache = k, v


def _prefill_all(backbone, caches, seqs) -> None:
    """逐条写进各自的槽，每条分两块 prefill。"""
    for slot, (x, length) in enumerate(zip(seqs, PROMPTS)):
        with _bound_to(caches, slot):
            for start, end in [(0, CHUNK), (CHUNK, length)]:
                backbone(inputs_embeds=x[None, start:end], input_pos=torch.arange(start, end))


def _decode_inputs(seqs, step: int):
    """三条一起解码第 step 步：每行喂自己 prompt 之后的第 step 个输入，位置各不相同。"""
    rows = torch.stack([seqs[b][PROMPTS[b] + step] for b in range(SLOTS)])[:, None]  # [B, 1, WIDTH]
    pos = torch.tensor([PROMPTS[b] + step for b in range(SLOTS)])
    return rows, pos


def _assert_matches(actual: torch.Tensor, expected: torch.Tensor, tol: float) -> None:
    diff = (actual - expected).abs().max().item()
    assert diff <= tol, f"最大偏差 {diff:.3g}，容限 {tol}"


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_chunked_prefill_then_rowwise_decode_matches_whole_sequence_at_each_row_position(dtype):
    tol = TOLERANCE[dtype]
    backbone = gemma_backbone(seed=50, decoder_dtype=dtype, projection_dtype=dtype, dtype=dtype)
    seqs = _sequences(50, dtype)
    with torch.no_grad():
        whole = [backbone(inputs_embeds=x[None])[0] for x in seqs]  # 整段、不用缓存：训练走的那条
        caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        for slot, (x, length) in enumerate(zip(seqs, PROMPTS)):
            with _bound_to(caches, slot):
                for start, end in [(0, CHUNK), (CHUNK, length)]:
                    out = backbone(inputs_embeds=x[None, start:end], input_pos=torch.arange(start, end))[0]
                    _assert_matches(out, whole[slot][start:end], tol)
        for step in range(STEPS):
            rows, pos = _decode_inputs(seqs, step)
            out = backbone(inputs_embeds=rows, input_pos=pos)  # [B, 1, WIDTH]
            for b in range(SLOTS):
                _assert_matches(out[b, 0], whole[b][PROMPTS[b] + step], tol)


def test_open_slot_caches_gives_one_zeroed_pair_per_kv_layer_at_the_decoder_dtype():
    backbone = gemma_backbone(
        seed=51, decoder_dtype=torch.bfloat16, projection_dtype=torch.float32, dtype=torch.float32
    )
    caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
    kv_layer_types = LAYER_TYPES[: len(LAYER_TYPES) - KV_SHARED_LAYERS]  # 末尾的复用层不存 KV
    assert len(caches) == len(kv_layer_types)
    for item, layer_type in zip(caches, kv_layer_types):
        head_dim = 8 if layer_type == "sliding_attention" else 16  # tiny.py：head_dim 8、global_head_dim 16
        for tensor in (item.k_cache, item.v_cache):
            assert tensor.shape == (SLOTS, 2, CAPACITY, head_dim)  # tiny.py：num_key_value_heads 2
            assert tensor.dtype == torch.bfloat16
            assert torch.count_nonzero(tensor) == 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_rowwise_decode_matches_the_single_dynamic_cache_path_step_by_step(dtype):
    tol = TOLERANCE[dtype]
    seqs = _sequences(53, dtype)
    slotted = gemma_backbone(seed=53, decoder_dtype=dtype, projection_dtype=dtype, dtype=dtype)
    single = gemma_backbone(seed=53, decoder_dtype=dtype, projection_dtype=dtype, dtype=dtype)  # 同种子同权重，只走单条路径
    with torch.no_grad():
        caches = slotted.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        _prefill_all(slotted, caches, seqs)
        slot_steps = []
        for step in range(STEPS):
            rows, pos = _decode_inputs(seqs, step)
            slot_steps.append(slotted(inputs_embeds=rows, input_pos=pos))  # [B, 1, WIDTH]
        for b, (x, length) in enumerate(zip(seqs, PROMPTS)):
            single.setup_caches(max_batch_size=1, max_seq_len=CAPACITY)
            single(inputs_embeds=x[None, :length], input_pos=torch.arange(length))
            for step in range(STEPS):
                p = length + step
                expect = single(inputs_embeds=x[None, p : p + 1], input_pos=torch.arange(p, p + 1))
                _assert_matches(slot_steps[step][b], expect[0], tol)


@pytest.mark.parametrize("dtype, tol", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
def test_static_kv_len_at_the_exact_needed_length_gives_the_same_result_as_capacity(dtype, tol):
    seqs = _sequences(56, dtype)
    backbone = gemma_backbone(seed=56, decoder_dtype=dtype, projection_dtype=dtype, dtype=dtype)
    with torch.no_grad():
        caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        _prefill_all(backbone, caches, seqs)
        for step in range(STEPS):
            rows, pos = _decode_inputs(seqs, step)
            at_capacity = backbone(inputs_embeds=rows, input_pos=pos)  # 不给 static_kv_len：用 capacity
            exact = int(pos.max()) + 1  # 刚好够用：最大位置 + 1
            at_exact = backbone(inputs_embeds=rows, input_pos=pos, static_kv_len=exact)
            _assert_matches(at_exact, at_capacity, tol)


def test_a_decode_step_reads_nothing_at_or_past_static_kv_len():
    """kv_len 之后的缓存格填 NaN：只要读到一格（哪怕被掩掉），输出就不再有限。"""
    seqs = _sequences(61, torch.float64)
    backbone = gemma_backbone(seed=61, decoder_dtype=torch.float64, projection_dtype=torch.float64, dtype=torch.float64)
    with torch.no_grad():
        caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        _prefill_all(backbone, caches, seqs)
        rows, pos = _decode_inputs(seqs, 0)
        kv_len = int(pos.max()) + 1
        for item in caches:
            item.k_cache[:, :, kv_len:] = float("nan")
            item.v_cache[:, :, kv_len:] = float("nan")
        out = backbone(inputs_embeds=rows, input_pos=pos, static_kv_len=kv_len)
    assert torch.isfinite(out).all()


def test_several_rows_prefilled_together_at_the_same_positions_each_match_their_whole_sequence():
    length = min(PROMPTS)
    x = torch.stack([seq[:length] for seq in _sequences(62, torch.float64)])  # [B, length, WIDTH]
    backbone = gemma_backbone(seed=62, decoder_dtype=torch.float64, projection_dtype=torch.float64, dtype=torch.float64)
    with torch.no_grad():
        whole = torch.cat([backbone(inputs_embeds=row[None]) for row in x])
        backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        parts = [
            backbone(inputs_embeds=x[:, start:end], input_pos=torch.arange(start, end))
            for start, end in [(0, CHUNK), (CHUNK, length)]
        ]
    _assert_matches(torch.cat(parts, dim=1), whole, TOLERANCE[torch.float64])


def test_setup_caches_empties_the_old_slot_items_and_the_single_path_still_matches_whole_sequence():
    length = PROMPTS[0]
    x = _sequences(57, torch.float64)[0]
    backbone = gemma_backbone(seed=57, decoder_dtype=torch.float64, projection_dtype=torch.float64, dtype=torch.float64)
    with torch.no_grad():
        whole = backbone(inputs_embeds=x[None])[0]  # 整段、不用缓存
        caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        backbone.setup_caches(max_batch_size=1, max_seq_len=CAPACITY)  # 退出按路模式
        assert all(item.k_cache is None and item.v_cache is None for item in caches)
        parts = [backbone(inputs_embeds=x[None, s:e], input_pos=torch.arange(s, e))[0] for s, e in [(0, CHUNK), (CHUNK, length)]]
        for p in range(length, length + STEPS):
            parts.append(backbone(inputs_embeds=x[None, p : p + 1], input_pos=torch.arange(p, p + 1))[0])
    _assert_matches(torch.cat(parts), whole, TOLERANCE[torch.float64])


def test_reopening_the_slot_caches_empties_the_earlier_items():
    backbone = gemma_backbone(seed=58)
    first = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
    second = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
    assert all(item.k_cache is None and item.v_cache is None for item in first)
    assert all(item.k_cache is not None and item.v_cache is not None for item in second)


def test_batch_must_match_the_rows_of_the_caches():
    backbone = gemma_backbone(seed=59)
    backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
    with torch.no_grad(), pytest.raises(ValueError):
        backbone(inputs_embeds=torch.zeros(2, 1, WIDTH), input_pos=torch.tensor([0, 1]))


def test_slot_caches_refuse_an_attention_that_is_not_sdpa():
    backbone = gemma_backbone(seed=60)
    backbone.core.decoder.config._attn_implementation = "eager"  # 布尔掩码在 eager 里会被当成 0/1 静默相加
    with pytest.raises(ValueError, match="sdpa"):
        backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)


def test_prefill_through_one_slot_view_writes_only_that_slot():
    seqs = _sequences(54, torch.float32)
    backbone = gemma_backbone(seed=54)
    caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
    x, length = seqs[0], PROMPTS[0]
    with torch.no_grad(), _bound_to(caches, 1):
        backbone(inputs_embeds=x[None, :length], input_pos=torch.arange(length))
    for item in caches:
        for tensor in (item.k_cache, item.v_cache):
            assert torch.count_nonzero(tensor[0]) == 0
            assert torch.count_nonzero(tensor[2]) == 0
            assert torch.count_nonzero(tensor[1]) > 0


def test_rowwise_decode_step_passes_the_host_sync_guard(monkeypatch):
    seqs = _sequences(55, torch.float32)
    backbone = gemma_backbone(seed=55)
    rows, pos = _decode_inputs(seqs, 0)
    kv = int(pos.max()) + 1  # 调用方（批量解码器）给的静态长度，在守卫之外算好
    with torch.inference_mode():  # 与批量解码器的 admit、_run 相同
        caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
        _prefill_all(backbone, caches, seqs)
        with host_sync_refused(monkeypatch):
            out = backbone(inputs_embeds=rows, input_pos=pos, static_kv_len=kv)
    assert out.shape == (SLOTS, 1, WIDTH)
    assert torch.isfinite(out).all()


def test_bf16_decoder_with_fp32_projections_runs_on_slot_caches():
    seqs = _sequences(52, torch.float32)
    backbone = gemma_backbone(
        seed=52, decoder_dtype=torch.bfloat16, projection_dtype=torch.float32, dtype=torch.bfloat16
    )
    x, length = seqs[0], PROMPTS[0]
    with torch.no_grad():
        backbone.open_slot_caches(slots=1, capacity=CAPACITY)
        outs = [backbone(inputs_embeds=x[None, :length], input_pos=torch.arange(length))]
        for step in range(STEPS):
            p = length + step
            outs.append(backbone(inputs_embeds=x[None, p : p + 1], input_pos=torch.arange(p, p + 1)))
    assert all(out.dtype == torch.bfloat16 for out in outs)
    assert all(torch.isfinite(out).all() for out in outs)


def test_a_widened_sliding_window_reaches_the_slot_path_and_the_whole_sequence_alike():
    """窗宽在建模型时定（student/gemma.py load_text_config）：放宽到盖住整条之后，按路缓存的掩码和整段前向（训练走的那条）
    仍逐行一致；同样的权重换回窗宽 4，长过 4 的行输出不同（新窗宽确实生效了，不是两边都还在用 4）。"""
    seqs = _sequences(51, torch.float64)
    outputs = {}
    for window in (4, CAPACITY):
        decoder = random_decoder(51, torch.float64, sliding_window=window)
        assert {layer.self_attn.sliding_window for layer in decoder.layers if layer.self_attn.is_sliding} == {window}
        backbone = gemma_backbone(seed=51, decoder=decoder, projection_dtype=torch.float64, dtype=torch.float64)
        with torch.no_grad():
            whole = [backbone(inputs_embeds=x[None])[0] for x in seqs]
            caches = backbone.open_slot_caches(slots=SLOTS, capacity=CAPACITY)
            _prefill_all(backbone, caches, seqs)
            for step in range(STEPS):
                rows, pos = _decode_inputs(seqs, step)
                out = backbone(inputs_embeds=rows, input_pos=pos)
                for b in range(SLOTS):
                    _assert_matches(out[b, 0], whole[b][PROMPTS[b] + step], TOLERANCE[torch.float64])
        outputs[window] = whole
    for narrow, wide in zip(outputs[4], outputs[CAPACITY]):
        assert torch.equal(narrow[:4], wide[:4])  # 窗内的行两种窗宽一样
        assert (narrow[4:] - wide[4:]).abs().max() > 1e-3

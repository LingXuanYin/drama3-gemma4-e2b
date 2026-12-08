"""学生 backbone 接进批量解码器（teacher/batch_decode.py）：和单条路径（Engine.synthesize，学生现有的 DynamicCache）
逐帧、逐 logits 对照。模型照教师测试里 build_models 的做法搭，backbone 换成小 Gemma（滑窗 4，序列远长过滑窗）；
请求、抽样噪声、比较和守卫都用教师测试的辅助函数，不另写一套。
"""

import copy

import pytest
import torch
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from torch import nn

from student.backbone import StudentBackbone
from student.tests.tiny import random_decoder
from teacher.batch_decode import BatchDecoder, row_sampling
from teacher.engine import Engine
from teacher.tests.test_batch_decode import (
    SCENARIO_BUCKETS,
    assert_same_outcomes,
    build_prompt,
    decode_batched,
    decode_with_engine,
    draws,
    record_logits,
    scenario_requests,
)
from teacher.tests.test_engine import CharTokenizer, FakeCodec, randomized, tiny_config
from teacher.tests.test_int4_experts import host_sync_refused


# 学生 hidden 的尺度和教师不同：教师的 EOS_BIAS=4 会让学生一步都不选 eos（实测边际均值约 -6）。
EOS_OFFSET = 0.75  # 0.75 时场景里两种结束都出现（下面的测试断言了这一点）


def _student_eos(model) -> None:
    """同 teacher/tests/test_batch_decode.py 的 _content_driven_eos：eos 的 logit 跟着第 0 维 hidden 走，只是偏置按学生的尺度调。"""
    original = model.backbone.compute_logits
    eos = model.config.eos_token_id

    def biased(hidden):
        logits = original(hidden).clone()
        logits[..., eos] += 4.0 * hidden[..., 0].to(logits.dtype) - EOS_OFFSET
        return logits

    model.backbone.compute_logits = biased


def build_student_models():
    """两个相同的学生模型：一个给 Engine 单条参照，一个给批量解码器。配方照教师的 build_models，只把 backbone 换成 Gemma。"""
    torch.manual_seed(0)
    config = tiny_config()
    text = config.text
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    # Gemma 核和投影用 fp64，交给音频解码器的输出是 fp32：两条路径只剩舍入差，logits 能在 1e-5 内比较。
    # fp32 下两边 sdpa 的核不同，偏差在 1e-5 量级（bd1 实测），那是舍入，不是逻辑。
    backbone = StudentBackbone.gemma(
        embed_tokens=randomized(nn.Embedding(text.vocab_size, text.hidden_size)),
        lm_head=randomized(nn.Linear(text.hidden_size, text.vocab_size, bias=False)),
        decoder=random_decoder(0, torch.float64),
        config=text,
        dtype=torch.float32,
        projection_dtype=torch.float64,
    )
    tokenizer = CharTokenizer()
    reference = FishOmniModel(config, backbone, tower, tokenizer).eval()
    batch = copy.deepcopy(reference)
    for model in (reference, batch):
        _student_eos(model)
    return reference, batch, tokenizer


@pytest.mark.parametrize("reference", [False, True], ids=["default-sampler", "reference-sampling"])
def test_seven_requests_through_three_slots_match_the_single_request_path(draws, reference):
    reference_model, batch, tokenizer = build_student_models()
    engine = Engine.from_parts(reference_model, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(reference)
    expected = decode_with_engine(engine, record_logits(reference_model), requests)
    got, facts = decode_batched(
        batch,
        tokenizer,
        requests,
        record_logits(batch),
        slots=3,
        reference_sampling="argmax" if reference else None,
    )
    assert_same_outcomes(expected, got)
    # 场景要真的发生，比较才有意义：七条都进过槽，用到了不止一个 kv 桶，两种结束原因都出现。
    # 学生的桶只有 448 和 512：446 行的那条一开始就在槽里，最大位置一直压在 448 以上（教师的场景能到三个桶）。
    assert facts.fills == len(requests)
    assert len(facts.kv_buckets) >= 2
    assert {outcome.finish_reason for outcome in got} == {"eos", "length"}
    assert any(outcome.codes.shape[1] > 0 for outcome in got)
    rows = [len(build_prompt(request, tokenizer, batch.config)) for request in requests]
    assert min(rows) == 142 and max(rows) == 446


@pytest.mark.parametrize("reference", [None, "argmax"], ids=["default-sampler", "reference-sampling"])
def test_a_student_decode_step_pulls_no_data_to_the_host(draws, monkeypatch, reference):
    """这一步要录成 CUDA graph，所以学生按行解码的那一段也不能把数据拿回 host。两个槽在解码，一个槽停着。"""
    _, batch, tokenizer = build_student_models()
    decoder = BatchDecoder(
        batch, slots=3, capacity=512, kv_buckets=SCENARIO_BUCKETS, reference_sampling=reference
    )
    requests = scenario_requests(reference is not None)
    for slot in (0, 1):
        decoder.admit(slot, build_prompt(requests[slot], tokenizer, batch.config), row_sampling(requests[slot], reference))
    kv_len = decoder.kv_bucket()
    draws.rows = [0, 0, 0]
    with host_sync_refused(monkeypatch):
        with pytest.raises(AssertionError):
            torch.zeros(1).tolist()  # 守卫确实开着
        decoder._run(kv_len)
    draws.rows = None


def test_a_reallocated_student_cache_stops_the_decoder(draws):
    _, batch, _ = build_student_models()
    decoder = BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    decoder.cache.check_owned()
    fish_generate.ensure_drama3_caches(batch, 128)  # 重新分配了批量解码器不拥有的缓存
    with pytest.raises(RuntimeError):
        decoder.step()


def test_a_single_request_after_the_student_decoder_is_built_reallocates_and_stops_it():
    """单条路径的 ensure_drama3_caches 在建解码器之后调用：要重新分配（退出按路模式），解码器要认出自己过期了。"""
    _, batch, _ = build_student_models()
    fish_generate.ensure_drama3_caches(batch, 128)
    decoder = BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    fish_generate.ensure_drama3_caches(batch, 64)
    assert batch.cache_capacity == 64
    with pytest.raises(RuntimeError):
        decoder.step()

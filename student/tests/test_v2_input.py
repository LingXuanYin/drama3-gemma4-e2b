"""V2InputAdapter、var_mse_all 与 V2 批量解码/存盘往返单测。"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
from safetensors import safe_open
from torch import nn

from student import loss
from student.backbone import GemmaCore, StudentBackbone
from student.data import Sample
from student.input_v2 import V2InputAdapter, v2_embed_backbone_passthrough
from student.inputs import training_inputs
from student.lora import apply_lora
from student.runtime import WEIGHTS, checkpoint_revision, load_student_weights, read_meta, save_student
from student.tests.tiny import random_decoder
from student.trainer import Level1Trainer, TrainConfig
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


def _make_v2_adapter(config, dec, *, dtype=torch.float64, buffer_dtype=torch.float64):
    """为 tiny_config 构造一个填充了合成冻结表的 V2InputAdapter（测试专用，无需真实权重文件）。"""
    g = torch.Generator().manual_seed(42)
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    vocab = config.text.vocab_size
    cb_vocab = config.audio_decoder.vocab_size
    # 把特殊 token（0..5，非语义）当 ctrl，其余非语义当 text
    ctrl_ids = [i for i in range(6) if not (sem_s <= i <= sem_e)]
    text_ids = [i for i in range(vocab) if i not in ctrl_ids and not (sem_s <= i <= sem_e)]
    adapter = V2InputAdapter(
        vocab_size=vocab,
        num_text=len(text_ids),
        num_ctrl=len(ctrl_ids),
        semantic_start=sem_s,
        semantic_end=sem_e,
        cb1_vocab=cb_vocab,
        teacher_dim=config.text.hidden_size,
        gemma_hidden=dec.hidden_size,
        num_layers=dec.num_hidden_layers,
        ple_dim=dec.hidden_size_per_layer_input,
        table_path="/fake/v2-table",
        dtype=dtype,
        buffer_dtype=buffer_dtype,
    )
    with torch.no_grad():
        for compact, tid in enumerate(text_ids):
            adapter.text_id_map[tid] = compact
        for compact, tid in enumerate(ctrl_ids):
            adapter.ctrl_id_map[tid] = compact
        adapter.text_embed.copy_(torch.randn(len(text_ids), dec.hidden_size, generator=g, dtype=buffer_dtype))
        adapter.text_ple.copy_(
            torch.randn(len(text_ids), dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g, dtype=buffer_dtype)
        )
        adapter.bos_embed.copy_(torch.randn(dec.hidden_size, generator=g, dtype=buffer_dtype))
        adapter.bos_ple.copy_(
            torch.randn(dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g, dtype=buffer_dtype)
        )
        adapter.audio_pad_ple.copy_(
            torch.randn(dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g, dtype=buffer_dtype)
        )
        # 故意把 cb1_prior 放大 200 倍，模拟 Drama 3 真实的 209:1 能量不平衡
        adapter.sem_prior.copy_(torch.randn(adapter.num_semantic, config.text.hidden_size, generator=g, dtype=buffer_dtype) * 0.04)
        adapter.cb1_prior.copy_(torch.randn(cb_vocab, config.text.hidden_size, generator=g, dtype=buffer_dtype) * 8.0)
        adapter.ctrl_embed.copy_(torch.randn_like(adapter.ctrl_embed))
        adapter.ctrl_ple.copy_(torch.randn_like(adapter.ctrl_ple))
    return adapter, text_ids, ctrl_ids


def test_v2_adapter_bos_decoupling_rms_and_gradients():
    config = tiny_config()
    decoder = random_decoder(0, torch.float64)
    adapter, text_ids, ctrl_ids = _make_v2_adapter(config, decoder.config, dtype=torch.float32, buffer_dtype=torch.float32)

    sem_id = config.semantic_start_token_id + 1
    rows = torch.tensor(
        [
            [
                [ctrl_ids[0], 0, 0],     # pos 0 -> 强制 BOS
                [ctrl_ids[1], 0, 0],     # pos 1 -> ctrl
                [text_ids[0], 0, 0],     # pos 2 -> text
                [sem_id, 1, 2],          # pos 3 -> audio (code0=1, code1=2)
            ]
        ],
        dtype=torch.long,
    )
    emb, ple = adapter(rows)
    assert torch.allclose(emb[0, 0], adapter.bos_embed)
    assert torch.allclose(ple[0, 0], adapter.bos_ple)
    assert torch.allclose(emb[0, 1], adapter.ctrl_embed[1])
    assert torch.allclose(ple[0, 1], adapter.ctrl_ple[1])
    assert torch.allclose(emb[0, 2], adapter.text_embed[0])
    assert torch.allclose(ple[0, 2], adapter.text_ple[0])

    # 音频行 RMS 验证：即使 cb1_prior 比 sem_prior 大 200 倍，解耦 RMS 归一后两者贡献对称，合成 RMS 接近 1.0
    audio_rms = emb[0, 3].pow(2).mean().sqrt().item()
    assert 0.5 < audio_rms < 1.5, f"unexpected audio RMS {audio_rms}"
    assert torch.allclose(ple[0, 3], adapter.audio_pad_ple + adapter.audio_ple_bias)

    # input_pos 切片与批量单步解码：仅 pos==0 走 BOS
    emb_chunk, _ = adapter(rows, input_pos=torch.arange(4, 8))
    assert torch.allclose(emb_chunk[0, 0], adapter.ctrl_embed[0])  # 不再是 pos 0，走 ctrl
    step_rows = torch.tensor([[[ctrl_ids[0], 0, 0]], [[ctrl_ids[0], 0, 0]]], dtype=torch.long)
    emb_step, _ = adapter(step_rows, input_pos=torch.tensor([0, 7]))
    assert torch.allclose(emb_step[0, 0], adapter.bos_embed)
    assert torch.allclose(emb_step[1, 0], adapter.ctrl_embed[0])

    # 反向传播覆盖所有可训练参数
    (emb.sum() + ple.sum()).backward()
    for name, param in adapter.named_parameters():
        assert param.grad is not None, f"{name} has no grad"
        assert param.grad.abs().sum().item() > 0, f"{name} grad is zero"


def test_v2_save_load_roundtrip_excludes_frozen_buffers(tmp_path):
    config = tiny_config()
    decoder = random_decoder(0, torch.float32)
    adapter, _, _ = _make_v2_adapter(config, decoder.config, dtype=torch.float32, buffer_dtype=torch.float32)
    backbone = StudentBackbone(
        embed_tokens=None,
        lm_head=randomized(nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)),
        input_projection=adapter,
        core=GemmaCore(decoder),
        output_projection=nn.Linear(decoder.config.hidden_size, config.text.hidden_size, dtype=torch.float32),
        config=config.text,
        dtype=torch.float32,
        output_input_rms=3.5,
    )
    apply_lora(backbone, rank=2, alpha=4.0, layers=[0], seed=0, targets="all")
    save_student(
        tmp_path,
        backbone,
        teacher_checkpoint="/t",
        gemma_checkpoint="/g",
        level=2,
        step=10,
        seed=0,
    )
    meta = read_meta(tmp_path)
    assert "input_v2" in meta
    assert meta["input_v2"]["table_dir"] == "/fake/v2-table"
    with safe_open(str(tmp_path / WEIGHTS), framework="pt", device="cpu") as f:
        saved_keys = set(f.keys())
    # 冻结大表（non-persistent buffers）不得写入 student.safetensors
    for forbidden in ("text_embed", "text_ple", "text_id_map", "sem_prior", "cb1_prior", "bos_embed"):
        assert not any(forbidden in k for k in saved_keys), f"buffer {forbidden} leaked into {WEIGHTS}"
    assert "input_projection.c0_proj.weight" in saved_keys
    assert "input_projection.ctrl_embed" in saved_keys

    # 扰乱参数后 load_student_weights 恢复完全一致
    rev1 = checkpoint_revision(tmp_path)
    saved_ctrl = backbone.input_projection.ctrl_embed.detach().clone()
    with torch.no_grad():
        backbone.input_projection.ctrl_embed.zero_()
    load_student_weights(backbone, tmp_path)
    assert torch.equal(backbone.input_projection.ctrl_embed, saved_ctrl)
    assert rev1 == checkpoint_revision(tmp_path)


def _build_v2_student_models():
    torch.manual_seed(0)
    config = tiny_config()
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    tower.embed_backbone = v2_embed_backbone_passthrough
    decoder = random_decoder(0, torch.float64)
    adapter, _, _ = _make_v2_adapter(config, decoder.config, dtype=torch.float64, buffer_dtype=torch.float64)
    backbone = StudentBackbone(
        embed_tokens=None,
        lm_head=randomized(nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)),
        input_projection=adapter,
        core=GemmaCore(decoder),
        output_projection=nn.Linear(decoder.config.hidden_size, config.text.hidden_size, dtype=torch.float64),
        config=config.text,
        dtype=torch.float32,
    )
    apply_lora(backbone, rank=2, alpha=4.0, layers=list(range(decoder.config.num_hidden_layers)), seed=0, targets="all")
    tokenizer = CharTokenizer()
    ref = FishOmniModel(config, backbone, tower, tokenizer).eval()
    batch = copy.deepcopy(ref)
    for model in (ref, batch):
        original = model.backbone.compute_logits
        eos = model.config.eos_token_id

        def make_biased(orig):
            def biased(hidden):
                logits = orig(hidden).clone()
                logits[..., eos] += 4.0 * hidden[..., 0].to(logits.dtype) - 0.75
                return logits
            return biased

        model.backbone.compute_logits = make_biased(original)
    return ref, batch, tokenizer


def test_v2_batch_decode_matches_single_and_no_host_sync(draws, monkeypatch):
    ref, batch, tokenizer = _build_v2_student_models()
    engine = Engine.from_parts(ref, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(False)[:3]
    expected = decode_with_engine(engine, record_logits(ref), requests)
    got, _ = decode_batched(batch, tokenizer, requests, record_logits(batch), slots=2)
    assert_same_outcomes(expected, got)

    # 核验 zero host sync（CUDA-graph 安全）
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    for slot in (0, 1):
        decoder.admit(slot, build_prompt(requests[slot], tokenizer, batch.config), row_sampling(requests[slot], None))
    kv_len = decoder.kv_bucket()
    draws.rows = [0, 0]
    with host_sync_refused(monkeypatch):
        decoder._run(kv_len)
    draws.rows = None


def test_var_mse_all_supervises_prompt_rows_and_calibrates_ratio():
    ref, _, _ = _build_v2_student_models()
    cfg = ref.config
    P, T = 5, 4
    L = P + T
    H = cfg.text.hidden_size
    N = cfg.audio_decoder.num_codebooks
    sem_s = cfg.semantic_start_token_id
    prompt = torch.zeros((P, 1 + N), dtype=torch.long)
    prompt[:, 0] = torch.tensor([0, 1, 10, 11, 12])
    codes = torch.randint(0, cfg.audio_decoder.vocab_size, (N, T), dtype=torch.long)

    # 1) training_inputs 透传 [L, 3] int64
    ti = training_inputs(ref, prompt, codes)
    assert ti.shape == (L, 3) and ti.dtype == torch.long

    # 2) var_mse_all 给 prompt 文本行 0..P-2 产生非零梯度；var_mse 仅监督 P-1..L-1
    t_hidden = torch.randn(L, H)
    t_main = torch.randn(T + 1, cfg.audio_decoder.vocab_size + 1)
    s_main = torch.randn(T + 1, cfg.audio_decoder.vocab_size + 1)
    s_cb = torch.randn(T, N - 1, cfg.audio_decoder.vocab_size)

    sh_audio = torch.randn(L, H, requires_grad=True)
    sums_audio, counts_audio = loss.sample_sums(
        student_hidden=sh_audio,
        teacher_hidden=t_hidden,
        student_main=s_main,
        teacher_main=t_main,
        student_codebook=s_cb,
        codes=codes,
        hidden_mode="var_mse",
        prompt_rows=P,
        hidden_var=2.0,
    )
    assert counts_audio.hidden == T + 1
    loss.total_loss(sums_audio, counts_audio, (1.0, 0.0, 0.0)).backward()
    assert sh_audio.grad[: P - 1].abs().sum().item() == 0.0
    assert sh_audio.grad[P - 1 :].abs().sum().item() > 0.0

    sh_all = torch.randn(L, H, requires_grad=True)
    sums_all, counts_all = loss.sample_sums(
        student_hidden=sh_all,
        teacher_hidden=t_hidden,
        student_main=s_main,
        teacher_main=t_main,
        student_codebook=s_cb,
        codes=codes,
        hidden_mode="var_mse_all",
        prompt_rows=P,
        hidden_var=2.0,
    )
    assert counts_all.hidden == L
    loss.total_loss(sums_all, counts_all, (1.0, 0.0, 0.0)).backward()
    assert sh_all.grad[: P - 1].abs().sum().item() > 0.0
    assert sh_all.grad[P - 1 :].abs().sum().item() > 0.0

    # 3) Level1Trainer + calibrate_hidden_weight(ratio=0.5) 端到端跑一步
    sample = Sample(prompt=prompt, codes=codes, hidden=t_hidden, main_logits=t_main)
    tcfg = TrainConfig(total_steps=4, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_all", hidden_var=2.0, grad_checkpointing=False)
    trainer = Level1Trainer(ref, tcfg, {"teacher_checkpoint": "/t", "gemma_checkpoint": "/g", "seed": 0})
    w1, nh1, nt1 = trainer.calibrate_hidden_weight([[sample]], ratio=1.0)
    w_half, nh2, nt2 = trainer.calibrate_hidden_weight([[sample]], ratio=0.5)
    assert math.isclose(w_half, 0.5 * w1, rel_tol=1e-5)
    assert math.isclose(nh1, nh2, rel_tol=1e-5) and math.isclose(nt1, nt2, rel_tol=1e-5)
    rep = trainer.step([[sample]])
    assert "r2" in rep and math.isfinite(rep["loss"])


def test_byte_fallback_maps_each_raw_byte_of_a_split_character_to_gemma_byte_tokens():
    from student.input_v2 import _U2B, byte_fallback_ids

    b2u = {b: ch for ch, b in _U2B.items()}
    assert sorted(_U2B.values()) == list(range(256)) and _U2B["A"] == ord("A")

    class Tok:
        def __init__(self, pieces):
            self.pieces = pieces

        def id_to_token(self, i):
            return self.pieces.get(i)

        def token_to_id(self, s):
            return self.pieces.get(s)

    teacher = Tok({1: b2u[0xE5] + b2u[0x8B], 2: b2u[0x94], 3: "中"})
    gemma = Tok({f"<0x{b:02X}>": 1000 + b for b in range(256)})
    assert byte_fallback_ids(teacher, gemma, 1) == [1000 + 0xE5, 1000 + 0x8B]
    assert byte_fallback_ids(teacher, gemma, 2) == [1000 + 0x94]
    assert byte_fallback_ids(teacher, gemma, 3) is None  # 不是纯 byte-level 字符
    assert byte_fallback_ids(teacher, Tok({}), 1) is None  # Gemma 没有字节 token

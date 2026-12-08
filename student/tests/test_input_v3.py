"""V3 学生输入（student/input_v3.py）：Gemma 原生分词的 prompt 网格、Gemma 原生表、V3 批量解码与几步训练。

真实分词器的测试用本机的教师（drama-3-int4）和 Gemma-4-E2B 的 tokenizer.json，没有就跳过；其余用小号假模型。
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from teacher.tests.test_batch_decode import draws  # noqa: F401  (fixture)
from student.input_v3 import TEXT_ID_OFFSET, GemmaTextSplit, control_ids, gemma_tokenizer, load_gemma_tables, orthogonal_rows

TEACHER = Path("D:/drama3_data/models/drama-3-int4")
GEMMA = Path("D:/drama3_data/models/gemma-4-E2B")
real = pytest.mark.skipif(not (TEACHER / "tokenizer.json").is_file() or not (GEMMA / "tokenizer.json").is_file(),
                          reason="the teacher and Gemma tokenizers are on this machine only")

REQUESTS = [
    {"id": "scene", "text": "<|speaker:0|>[江野][hushed, excited]<whisper>小声点，他们快过来了</whisper>。\n<|speaker:1|>[周言][nervous]计划真的没问题吗？",
     "references": [{"audio_path": "a.wav", "text": "<|speaker:0|>[江野][calm]谢谢，也许我以后也会通过网络做生意。"},
                    {"audio_path": "b.wav", "text": "<|speaker:1|>[周言][calm]你拍二，我拍二。"}],
     "previous_takes": [{"codes_path": "p.npy", "text": "<|speaker:1|>[周言][low]这么晚了，怎么还没睡？\n<|speaker:0|>[江野]睡不着。"}]},
    {"id": "lang", "text": "[苏念][cheerful]主角总说<japanese>頑張ります</japanese>，还有<english>good morning</english>！",
     "references": [{"audio_path": "c.wav", "text": "[苏念][calm]除了赞扬朝鲜的政治地位。"}], "previous_takes": []},
    {"id": "dialect", "text": "[陆远][lively]你切不切嘛？莫得啥子事噻，要得不？我哋去饮茶啦。", "references": [], "previous_takes": []},
    {"id": "phoneme", "text": "[林晚]请把这个字读作<|phoneme_start|>hang2<|phoneme_end|>，魑魅魍魉🙂。",
     "references": [{"audio_path": "d.wav", "text": "[林晚][calm]十二国内银行存款年增率明显衰退。"}], "previous_takes": []},
    {"id": "pair", "text": "[林晚|Lin Wan][calm]I can't believe it's already been ten years.",
     "references": [{"audio_path": "e.wav", "text": "[林晚|Lin Wan][calm]刚开始，家人还怀疑。"}], "previous_takes": []},
]


@pytest.fixture(scope="module")
def prompts():
    from student.online import prompt_engine
    from teacher.batch_generate import prompt_for

    engine = prompt_engine(TEACHER)
    cfg = engine.model.config
    n, width = cfg.audio_decoder.num_codebooks, cfg.audio_decoder.vocab_size
    gen = torch.Generator().manual_seed(0)

    class Clips:
        def audio_codes(self, path, limit):
            return torch.randint(0, width, (n, 40), generator=gen)

        def codes_file(self, path):
            return torch.randint(0, width, (n, 120), generator=gen)

        def previous_codes(self, take):
            return torch.randint(0, width, (n, 30), generator=gen)

    items = copy.deepcopy(REQUESTS)
    infill = copy.deepcopy(REQUESTS[2])
    infill.update(id="infill", infill={"source": {"codes_path": "x.npy"}, "prefix_frames": 30, "suffix_frames": 80, "frames_hint": 20})
    items.append(infill)
    out = {item["id"]: prompt_for(item, engine, Clips()).long() for item in items}
    return engine, out


@real
def test_text_runs_become_gemma_tokens_and_every_other_row_stays(prompts):
    engine, built = prompts
    tok = engine.tokenizer
    cfg = engine.model.config
    lo, hi = cfg.semantic_start_token_id, cfg.semantic_end_token_id
    split = GemmaTextSplit(tok, gemma_tokenizer(GEMMA))
    added = set(tok.get_added_tokens_decoder())
    for name, prompt in built.items():
        info = split.split_info(prompt)
        new, index, main = info.prompt, info.index, prompt[:, 0]
        ids = new[:, 0]
        # 教师的普通文本 id 一个不剩：要么 Gemma 文本，要么教师的 added token（控制、语义）
        assert all(i >= TEXT_ID_OFFSET or i in added for i in ids.tolist()), name
        kept = torch.tensor([int(i) in added for i in main.tolist()])
        assert torch.equal(new[index[kept]], prompt[kept]), name  # 控制行、音频行一行不差，位置随网格走
        assert int(((ids >= lo) & (ids <= hi)).sum()) == int(((main >= lo) & (main <= hi)).sum())
        assert bool((index[1:] >= index[:-1]).all()) and int(index[-1]) == info.rows - 1 and torch.equal(new[-1], prompt[-1])
        assert not new[ids >= TEXT_ID_OFFSET][:, 1:].any()  # 文本行除第 0 列外全 0
        # 文本原样：Gemma 段解码回来和教师的文本一字不差
        assert split.text(ids) == tok.decode(main.tolist(), skip_special_tokens=False), name


@real
def test_gemma_cuts_what_its_own_tokenizer_cuts(prompts):
    engine, built = prompts
    split = GemmaTextSplit(engine.tokenizer, gemma_tokenizer(GEMMA))
    g = gemma_tokenizer(GEMMA)
    pieces = [g.id_to_token(i - TEXT_ID_OFFSET) for i in split.prompt(built["lang"])[:, 0].tolist() if i >= TEXT_ID_OFFSET]
    assert "頑張" in pieces and "ります" in pieces and "japanese" in pieces
    pieces = [g.id_to_token(i - TEXT_ID_OFFSET) for i in split.prompt(built["dialect"])[:, 0].tolist() if i >= TEXT_ID_OFFSET]
    assert "噻" in pieces
    phon = split.prompt(built["phoneme"])[:, 0].tolist()
    ps, pe = engine.tokenizer.token_to_id("<|phoneme_start|>"), engine.tokenizer.token_to_id("<|phoneme_end|>")
    inside = phon[phon.index(ps) + 1 : phon.index(pe)]
    assert g.decode([i - TEXT_ID_OFFSET for i in inside]) == "hang2"


@real
def test_gemma_atomic_splits_cjk_kana_and_long_alpha_words_losslessly(prompts):
    engine, built = prompts
    tok = engine.tokenizer
    g = gemma_tokenizer(GEMMA)
    split = GemmaTextSplit(tok, g, atomic=True)
    assert split.split_tag == "gemma_atomic"
    for name, prompt in built.items():
        info = split.split_info(prompt)
        new, index, main = info.prompt, info.index, prompt[:, 0]
        assert bool((index[1:] >= index[:-1]).all()) and int(index[-1]) == info.rows - 1
        assert split.text(new[:, 0]) == tok.decode(main.tolist(), skip_special_tokens=False), name
    lang_pieces = [g.id_to_token(i - TEXT_ID_OFFSET) for i in split.prompt(built["lang"])[:, 0].tolist() if i >= TEXT_ID_OFFSET]
    assert "頑" in lang_pieces and "張" in lang_pieces and "り" in lang_pieces and "ま" in lang_pieces and "す" in lang_pieces
    assert "japanese" in lang_pieces and "english" in lang_pieces


@real
def test_control_ids_are_every_added_token_but_the_semantic_ones():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TEACHER / "tokenizer.json"))
    cfg = json.loads((TEACHER / "config.json").read_text(encoding="utf-8"))
    ids = control_ids(tok, cfg["semantic_start_token_id"], cfg["semantic_end_token_id"])
    names = {tok.id_to_token(i) for i in ids}
    assert {"<|im_start|>", "<|im_end|>", "<|speaker:0|>", "<|phoneme_start|>", "<|fim_prefix|>", "<|audio_separator|>"} <= names
    assert max(ids) < TEXT_ID_OFFSET and not any(cfg["semantic_start_token_id"] <= i <= cfg["semantic_end_token_id"] for i in ids)


def test_orthogonal_rows_are_orthogonal_with_rms_one():
    rows = orthogonal_rows(12, 32, torch.Generator().manual_seed(0)).double()
    assert torch.allclose(rows.pow(2).mean(1), torch.ones(12, dtype=torch.float64), atol=1e-5)
    gram = rows @ rows.T
    assert (gram - torch.diag(torch.diag(gram))).abs().max() < 1e-4


# ---- 小号假模型：Gemma 原生表、批量解码、几步训练 ----


def _tiny_gemma_dir(tmp_path, vocab, hidden, layers, ple_dim):
    from student.tests.tiny import gemma_config

    gen = torch.Generator().manual_seed(3)
    directory = tmp_path / "gemma"
    directory.mkdir()
    emb = torch.randn(vocab, hidden, generator=gen).to(torch.bfloat16)
    ple = torch.randn(vocab, layers * ple_dim, generator=gen).to(torch.bfloat16)
    from student.init_projection import GEMMA_EMBED, GEMMA_PLE

    save_file({GEMMA_EMBED: emb, GEMMA_PLE: ple}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps({"text_config": gemma_config().to_dict()}), encoding="utf-8")
    return directory, emb, ple


def _v3_adapter(config, dec, vocab, ctrl, *, dtype=torch.float64):
    from student.input_v2 import V2InputAdapter

    return V2InputAdapter(
        vocab_size=TEXT_ID_OFFSET + vocab, num_text=vocab, num_ctrl=len(ctrl), semantic_start=config.semantic_start_token_id,
        semantic_end=config.semantic_end_token_id, cb1_vocab=config.audio_decoder.vocab_size, teacher_dim=config.text.hidden_size,
        gemma_hidden=dec.hidden_size, num_layers=dec.num_hidden_layers, ple_dim=dec.hidden_size_per_layer_input, dtype=dtype,
        buffer_dtype=dtype,
    )


def test_gemma_tables_are_the_native_rows_scaled_like_gemma(tmp_path):
    from student.tests.tiny import gemma_config
    from teacher.tests.test_engine import tiny_config

    config, dec = tiny_config(), gemma_config()
    vocab = 64
    directory, emb, ple = _tiny_gemma_dir(tmp_path, vocab, dec.hidden_size, dec.num_hidden_layers, dec.hidden_size_per_layer_input)
    ctrl = [0, 1, 2, 3]
    adapter = _v3_adapter(config, dec, vocab, ctrl)
    width = config.text.hidden_size
    load_gemma_tables(adapter, directory, ctrl, sem_prior=torch.randn(adapter.num_semantic, width),
                      cb1_prior=torch.randn(config.audio_decoder.vocab_size, width))
    with torch.no_grad():
        adapter.ctrl_embed.copy_(torch.randn_like(adapter.ctrl_embed))
    sem = config.semantic_start_token_id
    rows = torch.tensor([[[1, 0, 0], [TEXT_ID_OFFSET + 5, 0, 0], [TEXT_ID_OFFSET + 63, 0, 0], [2, 0, 0], [sem + 1, 1, 3]]])
    e, p = adapter(rows)
    scale, pscale = math.sqrt(dec.hidden_size), math.sqrt(dec.hidden_size_per_layer_input)
    expect = lambda g: (emb[g].double() * scale).to(torch.float64)  # noqa: E731
    assert torch.allclose(e[0, 1], expect(5)) and torch.allclose(e[0, 2], expect(63))
    assert torch.allclose(p[0, 1], (ple[5].double() * pscale).reshape(dec.num_hidden_layers, -1))
    assert torch.allclose(e[0, 3], adapter.ctrl_embed[ctrl.index(2)])  # 控制行走可训的小表
    assert torch.allclose(e[0, 0], (emb[2].double() * scale))  # 位置 0 是 Gemma <bos>
    assert not torch.allclose(e[0, 4], e[0, 1])  # 音频行走音频分支
    with pytest.raises(ValueError, match="control ids"):
        load_gemma_tables(adapter, directory, ctrl[:2], sem_prior=torch.zeros(1), cb1_prior=torch.zeros(1))


def _shifted(prompt: torch.Tensor, ctrl) -> torch.Tensor:
    """假 tokenizer 的文本 id 挪到 Gemma 段（V3 的 prompt_transform 在小号模型上的替身）。"""
    out = prompt.clone()
    main = out[:, 0]
    text = torch.tensor([int(i) not in ctrl for i in main.tolist()]) & (main < 40)
    out[text, 0] = main[text] + TEXT_ID_OFFSET
    return out


def _v3_models(tmp_path):
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
    from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder

    from student.backbone import GemmaCore, StudentBackbone
    from student.input_v2 import v2_embed_backbone_passthrough
    from student.lora import apply_lora
    from student.tests.tiny import random_decoder
    from teacher.tests.test_engine import CharTokenizer, randomized, tiny_config

    torch.manual_seed(0)
    config = tiny_config()
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    ctrl = [i for i in range(6) if not sem_s <= i <= sem_e]
    decoder = random_decoder(0, torch.float64)
    dec = decoder.config
    directory, _, _ = _tiny_gemma_dir(tmp_path, 64, dec.hidden_size, dec.num_hidden_layers, dec.hidden_size_per_layer_input)
    adapter = _v3_adapter(config, dec, 64, ctrl)
    gen = torch.Generator().manual_seed(1)
    load_gemma_tables(adapter, directory, ctrl, sem_prior=torch.randn(adapter.num_semantic, config.text.hidden_size, generator=gen) * 0.04,
                      cb1_prior=torch.randn(config.audio_decoder.vocab_size, config.text.hidden_size, generator=gen) * 8.0)
    with torch.no_grad():
        adapter.ctrl_embed.copy_(torch.randn_like(adapter.ctrl_embed))
        adapter.ctrl_ple.copy_(torch.randn_like(adapter.ctrl_ple))
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    tower.embed_backbone = v2_embed_backbone_passthrough
    backbone = StudentBackbone(
        embed_tokens=None, lm_head=randomized(nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False)),
        input_projection=adapter, core=GemmaCore(decoder),
        output_projection=nn.Linear(dec.hidden_size, config.text.hidden_size, dtype=torch.float64), config=config.text,
        dtype=torch.float32,
    )
    apply_lora(backbone, rank=2, alpha=4.0, layers=list(range(dec.num_hidden_layers)), seed=0, targets="all")
    tokenizer = CharTokenizer()
    ref = FishOmniModel(config, backbone, tower, tokenizer).eval()
    ref.prompt_transform = lambda prompt: _shifted(prompt, ctrl)
    batch = copy.deepcopy(ref)
    batch.prompt_transform = ref.prompt_transform
    for model in (ref, batch):
        original, eos = model.backbone.compute_logits, model.config.eos_token_id

        def make_biased(orig):
            def biased(hidden):
                logits = orig(hidden).clone()
                logits[..., eos] += 4.0 * hidden[..., 0].to(logits.dtype) - 0.75
                return logits
            return biased

        model.backbone.compute_logits = make_biased(original)
    return ref, batch, tokenizer, ctrl


def test_v3_batch_decode_matches_single_decode(tmp_path, draws, monkeypatch):
    from teacher.engine import Engine
    from teacher.tests import test_batch_decode as tbd
    from teacher.tests.test_batch_decode import assert_same_outcomes, decode_batched, decode_with_engine, record_logits, scenario_requests
    from teacher.tests.test_engine import FakeCodec

    ref, batch, tokenizer, _ = _v3_models(tmp_path)
    # 生产里 batch_generate.prompt_for 拼好 prompt 就过 prompt_transform；测试的批量路径直接 build_prompt，这里补上同一步
    plain = tbd.build_prompt
    monkeypatch.setattr(tbd, "build_prompt", lambda request, tok, config: batch.prompt_transform(plain(request, tok, config)))
    engine = Engine.from_parts(ref, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(False)[:3]
    expected = decode_with_engine(engine, record_logits(ref), requests)
    got, _ = decode_batched(batch, tokenizer, requests, record_logits(batch), slots=2)
    assert_same_outcomes(expected, got)


def test_v3_trains_five_steps_with_tail_hidden_and_frozen_text_rows(tmp_path):
    from student.data import Sample
    from student.trainer import Level1Trainer, TrainConfig

    ref, _, _, ctrl = _v3_models(tmp_path)
    cfg = ref.config
    n = cfg.audio_decoder.num_codebooks
    gen = torch.Generator().manual_seed(4)
    prompt = torch.zeros((6, 1 + n), dtype=torch.long)
    prompt[:, 0] = torch.tensor([0, 1, TEXT_ID_OFFSET + 10, TEXT_ID_OFFSET + 11, 2, TEXT_ID_OFFSET + 12])
    codes = torch.randint(0, cfg.audio_decoder.vocab_size, (n, 5), generator=gen)
    rows = prompt.shape[0] + codes.shape[1]
    sample = Sample(prompt=prompt, codes=codes, hidden=torch.randn(rows, cfg.text.hidden_size, generator=gen),
                    main_logits=torch.randn(codes.shape[1] + 1, cfg.audio_decoder.vocab_size + 1, generator=gen))
    adapter = ref.backbone.input_projection
    text_before = adapter.text_embed.clone()
    tcfg = TrainConfig(total_steps=6, warmup_steps=1, lr=3e-3, hidden_mode="var_mse", hidden_var=2.0, grad_checkpointing=False)
    trainer = Level1Trainer(ref, tcfg, {"teacher_checkpoint": "/t", "gemma_checkpoint": "/g", "seed": 0})
    ctrl_before = adapter.ctrl_embed.detach().clone()
    reports = [trainer.step([[sample]]) for _ in range(5)]
    assert all(math.isfinite(r["loss"]) for r in reports)
    assert reports[-1]["loss"] < reports[0]["loss"]
    assert not torch.equal(adapter.ctrl_embed.detach(), ctrl_before)  # 控制行在训
    assert torch.equal(adapter.text_embed, text_before)  # Gemma 文本行冻结


def test_init_load_save_round_trip_of_a_v3_student(tmp_path):
    """init_v3_student -> load_model（V3 适配器、Gemma 原生表、GemmaTextSplit 解码入口）-> save_student：student.json 的
    input_v2 与滑窗原样，存下再装的输出逐位相同；冻结的 Gemma 表不进 student.safetensors。"""
    from safetensors import safe_open
    from safetensors.torch import load_file
    from tokenizers import Tokenizer, models

    from student.init_projection import GEMMA_EMBED, GEMMA_PLE
    from student.input_v3 import init_v3_student
    from student.runtime import WEIGHTS, _write, load_model, read_meta, save_student
    from student.tests.runtime_fixtures import SPECIAL_IDS, write_gemma, write_teacher
    from student.tests.tiny import gemma_config

    teacher = write_teacher(tmp_path / "teacher")
    vocab = {"[UNK]": 0, **SPECIAL_IDS, **{ch: 10 + i for i, ch in enumerate("abcdefghij")}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.add_special_tokens(list(SPECIAL_IDS))
    tok.save(str(teacher / "tokenizer.json"))
    tconfig = json.loads((teacher / "config.json").read_text(encoding="utf-8"))
    gemma = write_gemma(tmp_path / "gemma")
    dec = gemma_config()
    tensors = load_file(str(gemma / "model.safetensors"))
    gen = torch.Generator().manual_seed(9)
    tensors[GEMMA_EMBED] = torch.randn(dec.vocab_size, dec.hidden_size, generator=gen)
    tensors[GEMMA_PLE] = torch.randn(dec.vocab_size, dec.num_hidden_layers * dec.hidden_size_per_layer_input, generator=gen)
    save_file(tensors, str(gemma / "model.safetensors"), metadata={"format": "pt"})
    from tokenizers import Regex, pre_tokenizers

    gtok = Tokenizer(models.WordLevel(vocab={"<unk>": 3, **{ch: 20 + i for i, ch in enumerate("abcdefghij")}}, unk_token="<unk>"))
    gtok.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")  # 逐字符
    gtok.save(str(gemma / "tokenizer.json"))
    width = tconfig["text_config"]["hidden_size"] if "text_config" in tconfig else tconfig["hidden_size"]
    sem = tconfig["semantic_end_token_id"] - tconfig["semantic_start_token_id"] + 1
    cb = tconfig["audio_decoder_config"]["vocab_size"]
    h = dec.hidden_size
    audio = {
        "input_projection.c0_proj.weight": torch.randn(h, width), "input_projection.c0_proj.bias": torch.zeros(h),
        "input_projection.c1_proj.weight": torch.randn(h, width), "input_projection.c1_proj.bias": torch.zeros(h),
        "input_projection.c0_delta.weight": torch.zeros(sem, h), "input_projection.c1_delta.weight": torch.zeros(cb, h),
        "input_projection.c0_scale": torch.tensor(0.7), "input_projection.c1_scale": torch.tensor(0.7),
        "input_projection.audio_ple_bias": torch.zeros(dec.num_hidden_layers, dec.hidden_size_per_layer_input),
        "output_projection.weight": torch.randn(width, h), "output_projection.bias": torch.zeros(width),
    }
    _write(tmp_path / "v2", audio, teacher_checkpoint=str(teacher), gemma_checkpoint=str(gemma), level=0, step=0, seed=0,
           decoder_dtype="float32", projection_dtype="float32", output_input_rms=2.5,
           input_v2={"table_dir": "/fake", "num_text": 10, "num_ctrl": 1})
    out = tmp_path / "v3"
    info = init_v3_student(teacher_dir=teacher, gemma_dir=gemma, audio_from=tmp_path / "v2", out_dir=out, sliding_window=64)
    meta = read_meta(out)
    assert meta["sliding_window"] == 64 and meta["output_input_rms"] == 2.5
    assert meta["input_v2"] == {"text": "gemma", "num_text": dec.vocab_size, "num_ctrl": info["num_ctrl"], "ctrl_ids": [63]}
    model, loaded = load_model(out, "cpu")
    adapter = model.backbone.input_projection
    assert adapter.gemma_text and loaded["sliding_window"] == 64
    assert {layer.self_attn.sliding_window for layer in model.backbone.core.decoder.layers if layer.self_attn.is_sliding} == {64}
    assert isinstance(model.prompt_transform.__self__, GemmaTextSplit)
    prompt = torch.zeros((5, 1 + tconfig["audio_decoder_config"]["num_codebooks"]), dtype=torch.long)
    prompt[:, 0] = torch.tensor([63, 10, 11, 63, 12])
    rows = model.prompt_transform(prompt)
    assert rows[:, 0].tolist() == [63, TEXT_ID_OFFSET + 20, TEXT_ID_OFFSET + 21, 63, TEXT_ID_OFFSET + 22]
    with torch.no_grad():
        before = model.backbone.projected_hidden(rows[None, :, :3])
    save_student(tmp_path / "again", model.backbone, teacher_checkpoint=str(teacher), gemma_checkpoint=str(gemma), level=0, step=1, seed=0)
    assert read_meta(tmp_path / "again")["input_v2"] == meta["input_v2"] and read_meta(tmp_path / "again")["sliding_window"] == 64
    with safe_open(str(tmp_path / "again" / WEIGHTS), framework="pt", device="cpu") as f:
        assert not any("text_embed" in k or "text_ple" in k for k in f.keys())
    again, _ = load_model(tmp_path / "again", "cpu")
    with torch.no_grad():
        assert torch.equal(again.backbone.projected_hidden(rows[None, :, :3]), before)


@real
def test_latin_words_keep_spoken_latin_whole_and_cjk_per_character(prompts):
    from student.input_v3 import encode_gemma_atomic

    engine, built = prompts
    g = gemma_tokenizer(GEMMA)
    text = "我最喜欢的歌是 Yesterday，你听过吗？Nice to meet you"
    ids, starts = encode_gemma_atomic(g, text, latin_words=True)
    pieces = [g.id_to_token(i) for i in ids]
    assert "▁Yesterday" in pieces or "Yesterday" in pieces  # 原生整词，不拆成 Yes|ter|day
    assert pieces[:7] == [g.id_to_token(g.encode(ch, add_special_tokens=False).ids[0]) for ch in "我最喜欢的歌是"]
    assert g.decode(ids) == text and starts == sorted(starts)
    chunked = [g.id_to_token(i) for i in encode_gemma_atomic(g, text)[0]]
    assert "▁Yesterday" not in chunked and "Yesterday" not in chunked  # V3-Atomic 原样：拆块
    split = GemmaTextSplit(engine.tokenizer, g, atomic=True, latin_words=True)
    assert split.split_tag == "gemma_atomic_lw"
    for name, prompt in built.items():
        info = split.split_info(prompt)
        assert split.text(info.prompt[:, 0]) == engine.tokenizer.decode(prompt[:, 0].tolist(), skip_special_tokens=False), name
    with pytest.raises(ValueError):
        GemmaTextSplit(engine.tokenizer, g, latin_words=True)


@real
def test_exact_rows_are_the_rows_where_teacher_and_student_have_read_the_same_text(prompts):
    """exact 为 True 的教师行：教师读到这个 token 为止的文本，和学生读到它对到的那一行为止的文本完全相同（控制、音频行原样）。"""
    engine, built = prompts
    tok = engine.tokenizer
    split = GemmaTextSplit(tok, gemma_tokenizer(GEMMA), atomic=True, latin_words=True)
    total = hits = 0
    for name, prompt in built.items():
        info = split.split_info(prompt)
        main, new = prompt[:, 0].tolist(), info.prompt[:, 0].tolist()
        assert info.exact.shape[0] == len(main)
        for i in range(len(main)):
            if split.token_bytes(main[i]) is None:
                assert bool(info.exact[i]) and new[int(info.index[i])] == main[i]
                continue
            total += 1
            if not bool(info.exact[i]):
                continue
            hits += 1
            teacher_text = tok.decode(main[: i + 1], skip_special_tokens=False)
            student_text = split.text(new[: int(info.index[i]) + 1])
            assert teacher_text == student_text, (name, i)
    assert hits / total > 0.9

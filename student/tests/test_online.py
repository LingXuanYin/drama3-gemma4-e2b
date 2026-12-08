"""在线蒸馏（student/online.py、训练器和命令行里的在线路径）：小号教师加小号学生，CPU。

训练器一级的测试用 test_g1_extensions 的小模型（fp32，教师是 fake_engine(seed=8)）；命令行的测试用 runtime_fixtures 的假 checkpoint
（load_teacher / load_model 装出来的 bf16 模型），运行目录是手写的 requests / results / codes。
"""

import json
import math
import random
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from student import online
from student.data import Sample, TargetDataError
from student.full_finetune import MasterWeightAdamW
from student.online import OnlineSet, OnlineTeacher, RefCodes, ref_codes_name, share_lm_head, teacher_batches
from student.runtime import TOWER_WEIGHTS, init_student, load_model, read_meta, save_student
from student.tests.runtime_fixtures import write_gemma, write_teacher
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.train import _compute_hidden_var, main
from student.trainer import DECODER_STATE, Level1Trainer, TrainConfig, jitter_rows
from teacher import teacher_forced as tf
from teacher.batch_generate import prompt_for
from teacher.check_teacher_forced import fake_engine
from teacher.tests.test_teacher_forced import prompt_of, reference_codes

from d3eval.runfiles import RunDir  # noqa: E402  (teacher.batch_generate put eval/ on sys.path)

SEPARATOR = 41  # 同 test_separators：小号词表里给 <|audio_separator|> 的 id
TEXTS = ("hi", "good morning", "a", "the wind stops", "see you")
REAL_TEACHER = Path("D:/drama3_data/models/drama-3-v2-experts-int4")


def with_separator(model):
    lookup = model.tokenizer.token_to_id
    model.tokenizer.token_to_id = lambda token: SEPARATOR if token == tf.AUDIO_SEPARATOR else lookup(token)
    return model


def build():
    """学生（小号 Gemma 接在小号教师的 lm_head 和 tower 上）、它的元数据，和同一组权重的教师（单独一个模型）。"""
    model, meta, _ = tiny_model_and_samples()
    teacher = fake_engine(seed=8, head_width=8).model
    return with_separator(model), meta, with_separator(teacher)


def make_items(teacher, count):
    """(教师 prompt, codes) 若干条，长度各不相同；每三条里有一条带分隔符帧。"""
    items = []
    for k in range(count):
        prompt = prompt_of(teacher, TEXTS[k % len(TEXTS)], references=[("ab", reference_codes(teacher, 2 + k % 3, seed=k))])
        codes = reference_codes(teacher, 4 + (3 * k) % 7, seed=100 + k)
        if k % 3 == 1:
            codes = tf.with_separators(codes, [2, codes.shape[1] - 2])
        items.append((prompt, codes))
    return items


def dup_split(prompt):
    """代替拆字：第 3 个 prompt 行复制一份（P' = P + 1），返回 (新 prompt, 旧行在新网格上的下标)，同 CharSplit.split。"""
    split = torch.cat([prompt[:4], prompt[3:]])
    return split, torch.cat([torch.arange(4), torch.arange(4, prompt.shape[0]) + 1])


def offline_sample(teacher, prompt, codes):
    """离线路径的样本：同一个教师逐条抽的整条 hidden（不存 main_logits，同 --no-main-logits），拆字用 teacher_rows 对回教师网格。"""
    target = tf.forward_targets(teacher, prompt, codes, codebooks=False)
    split, index = dup_split(prompt)
    rows = torch.cat([index, split.shape[0] + torch.arange(codes.shape[1])])
    return Sample(prompt=split, codes=codes, hidden=target.hidden, main_logits=None, teacher_rows=rows, teacher_prompt=prompt)


def online_sample(prompt, codes):
    return Sample(prompt=dup_split(prompt)[0], codes=codes, hidden=None, main_logits=None, teacher_prompt=prompt, tail=True)


def var_mse_config(**extra):
    return TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse", hidden_var=0.37, loss_weights=(1.0, 2.5, 0.5), **extra)


# ---- 训练器：在线和离线等价 ----


def test_one_online_window_has_the_losses_and_gradients_of_the_offline_path_on_the_same_teachers_targets():
    model, meta, teacher = build()
    items = make_items(teacher, 5)
    offline = [offline_sample(teacher, prompt, codes) for prompt, codes in items]
    live = [online_sample(prompt, codes) for prompt, codes in items]
    assert all(s.prompt.shape[0] == s.teacher_prompt.shape[0] + 1 for s in live)  # P' != P：尾对齐不能靠行号相同
    trainer = Level1Trainer(model, var_mse_config(), meta)
    results = []
    for window, teacher_of in (([offline[:3], offline[3:]], None), ([live[:3], live[3:]], OnlineTeacher(teacher))):
        trainer.teacher = teacher_of
        trainer._clear_grads()
        sums, counts = trainer.accumulate(window)
        results.append((sums, counts, [param.grad.clone() for param in trainer.params]))
    (sums0, counts0, grads0), (sums1, counts1, grads1) = results
    assert counts1 == counts0
    for field in fields(sums0):
        torch.testing.assert_close(getattr(sums1, field.name), getattr(sums0, field.name), rtol=1e-4, atol=1e-5)
    assert any(float(grad.abs().max()) > 0 for grad in grads0)
    for a, b in zip(grads0, grads1):
        torch.testing.assert_close(b, a, rtol=1e-3, atol=1e-6)
    assert all(sample.hidden is None for sample in live)  # 教师的 hidden 只活在这一步里，样本没有被改
    report = trainer.step([live[:3], live[3:]])
    assert report["grad_norm"] > 0 and math.isfinite(report["loss"]) and "r2" in report
    assert trainer.seconds["teacher"] > 0 and trainer.seconds["student"] > 0


def test_var_mse_split_online_window_has_the_losses_and_gradients_of_the_offline_split_path_prompt_rows_included():
    """整条模式（var_mse_split）：教师整条 hidden 现算，用 teacher_rows 对回拆字后的学生网格，和离线拆字样本逐项一致。"""
    model, meta, teacher = build()
    items = make_items(teacher, 5)
    offline = [offline_sample(teacher, prompt, codes) for prompt, codes in items]
    live = [Sample(prompt=s.prompt, codes=s.codes, hidden=None, main_logits=None, teacher_rows=s.teacher_rows, teacher_prompt=s.teacher_prompt)
            for s in offline]
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.3, 0.37),
                         gen_hidden_mult=2.0, loss_weights=(2.0, 2.0, 1.0))
    trainer = Level1Trainer(model, config, meta)
    results = []
    for window, teacher_of in (([offline[:3], offline[3:]], None), ([live[:3], live[3:]], OnlineTeacher(teacher))):
        trainer.teacher = teacher_of
        trainer._clear_grads()
        sums, counts = trainer.accumulate(window)
        results.append((sums, counts, [param.grad.clone() for param in trainer.params]))
    (sums0, counts0, grads0), (sums1, counts1, grads1) = results
    rows = sum(int(s.teacher_prompt.shape[0]) + int(s.codes.shape[1]) for s in offline)
    frames = sum(int(s.codes.shape[1]) for s in offline)
    assert counts1 == counts0 and counts0.hidden == pytest.approx(rows + frames)  # 全部教师行，生成行权重 2
    for field in fields(sums0):
        torch.testing.assert_close(getattr(sums1, field.name), getattr(sums0, field.name), rtol=1e-4, atol=1e-5)
    for a, b in zip(grads0, grads1):
        torch.testing.assert_close(b, a, rtol=1e-3, atol=1e-6)
    filled = OnlineTeacher(teacher).fill(live[:1])[0]
    assert filled.hidden.shape[0] == live[0].teacher_prompt.shape[0] + live[0].codes.shape[1] and not filled.tail
    assert all(sample.hidden is None for sample in live)


def test_the_teachers_lm_head_is_the_students_one_copy_and_another_teachers_head_is_refused():
    model, _, teacher = build()
    assert teacher.backbone.lm_head is not model.backbone.lm_head
    share_lm_head(teacher, model)
    assert teacher.backbone.lm_head is model.backbone.lm_head
    other = fake_engine(seed=9, head_width=8).model
    with pytest.raises(ValueError):
        share_lm_head(other, model)


def test_a_tail_sample_needs_var_mse_and_a_sample_without_hidden_needs_a_teacher():
    model, meta, teacher = build()
    live = [online_sample(*make_items(teacher, 1)[0])]
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1), meta)  # cosine
    with pytest.raises(ValueError, match="no online teacher"):
        trainer.accumulate([live])
    trainer.teacher = OnlineTeacher(teacher)
    with pytest.raises(ValueError, match="var_mse"):
        trainer.accumulate([live])


# ---- 教师的子批 ----


def test_teacher_batches_hold_at_most_16_samples_of_at_most_2048_rows_and_refuse_longer_ones():
    rng = random.Random(0)
    lengths = [rng.randint(1, 2048) for _ in range(100)]
    batches = teacher_batches(lengths)
    assert sorted(k for batch in batches for k in batch) == list(range(100))
    assert all(len(batch) <= 16 for batch in batches) and len(batches) == 7
    capped = teacher_batches(lengths, max_rows=4096)
    assert sorted(k for batch in capped for k in batch) == list(range(100))
    assert all(len(batch) <= 16 and (len(batch) == 1 or len(batch) * max(lengths[k] for k in batch) <= 4096) for batch in capped)
    with pytest.raises(ValueError):
        teacher_batches([10, 2049])


def test_the_online_teacher_only_runs_batched_forwards_and_allocates_its_caches_once(monkeypatch):
    model, meta, teacher_model = build()

    def fallback(*args, **kwargs):
        raise AssertionError("the single-sample path must not run in the online loop")

    monkeypatch.setattr(tf, "backbone_hidden", fallback)
    monkeypatch.setattr(tf, "forward_targets", fallback)
    setups, emptied, seen = [], [], []
    setup = teacher_model.backbone.setup_caches
    teacher_model.backbone.setup_caches = lambda **kwargs: (setups.append(kwargs), setup(**kwargs))[1]
    teacher = OnlineTeacher(teacher_model)
    assert len(setups) == 1 and setups[0]["max_batch_size"] == 16
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    forward = online.backbone_hidden_batch

    def recorded(model_, items, **kwargs):
        seen.append((len(items), max(int(p.shape[0]) + int(c.shape[1]) for p, c in items)))
        return forward(model_, items, **kwargs)

    monkeypatch.setattr(online, "backbone_hidden_batch", recorded)
    live = [online_sample(prompt, codes) for prompt, codes in make_items(teacher_model, 40)]
    trainer = Level1Trainer(model, var_mse_config(), meta)
    trainer.teacher = teacher
    for _ in range(2):
        trainer.step([live[:22], live[22:]])
    assert [count for count, _ in seen] == [16, 6, 16, 2] * 2  # 22 条 -> 16 + 6，18 条 -> 16 + 2
    assert all(count <= 16 and rows <= 2048 for count, rows in seen)
    assert len(setups) == 1 and emptied == []  # 批缓存只在装教师时分配过一次，循环里没有 empty_cache


# ---- 音频抖动 ----


def test_audio_jitter_changes_code0_and_code1_of_frame_rows_at_the_rate_and_nothing_else():
    teacher = with_separator(fake_engine(seed=8, head_width=8).model)
    config = teacher.config
    semantic = (config.semantic_start_token_id, config.semantic_end_token_id)
    prompt = prompt_of(teacher, "hi", references=[("ab", reference_codes(teacher, 3, seed=1))])
    codes = tf.with_separators(reference_codes(teacher, 4000, seed=2), [1500, 2500])
    rows = tf.sequence_rows(config, prompt, codes, SEPARATOR)
    kept = rows.clone()
    count = int(prompt.shape[0])

    def jitter(seed):
        return jitter_rows(rows, count, 0.15, semantic=semantic, code1_size=8, generator=torch.Generator().manual_seed(seed))

    out = jitter(5)
    assert torch.equal(rows, kept)  # 原来的行（target 那边用的）不动
    assert torch.equal(out, jitter(5)) and not torch.equal(out, jitter(6))
    assert torch.equal(out[:count], rows[:count])  # prompt 行（含参考音频）不动
    assert torch.equal(out[:, 3:], rows[:, 3:])  # code 2..9 不动
    separator = rows[count:, 0] == SEPARATOR
    assert int(separator.sum()) == 1 and torch.equal(out[count:][separator], rows[count:][separator])
    after, before = out[count:][~separator], rows[count:][~separator]
    assert torch.equal(after[:, 0], after[:, 1] + semantic[0])  # main 列跟着 code0 走
    assert int(after[:, 1:3].min()) >= 0 and int(after[:, 1:3].max()) < 8
    for column in (1, 2):
        rate = float((after[:, column] != before[:, column]).float().mean())
        assert abs(rate - 0.15) < 0.03
    both = float(((after[:, 1] != before[:, 1]) & (after[:, 2] != before[:, 2])).float().mean())
    assert abs(both - 0.15 * 0.15) < 0.02  # 两个码各自独立


def test_the_trainer_jitters_only_the_students_input_reproducibly_and_not_in_eval(monkeypatch):
    model, meta, teacher = build()
    samples = [offline_sample(teacher, prompt, codes) for prompt, codes in make_items(teacher, 2)]
    codes = [sample.codes.clone() for sample in samples]
    trainer = Level1Trainer(model, var_mse_config(audio_jitter=0.5, jitter_seed=3), meta)
    plain = Level1Trainer(model, var_mse_config(), meta)
    clean = trainer._inputs(samples)
    jittered = trainer._inputs(samples, jitter_from=0)
    assert torch.equal(jittered, trainer._inputs(samples, jitter_from=0)) and not torch.equal(jittered, clean)
    for k, sample in enumerate(samples):
        rows = int(sample.prompt.shape[0])
        assert torch.equal(jittered[k, :rows], clean[k, :rows]) and not torch.equal(jittered[k, rows:], clean[k, rows:])
    assert not torch.equal(trainer._inputs(samples[:1], jitter_from=1)[0], jittered[0, : clean.shape[1]])  # 窗口里的位置不同，抖动不同
    assert torch.equal(trainer._inputs(samples[1:], jitter_from=1)[0, : jittered.shape[1]], jittered[1])  # 只看位置，不看怎么分批
    assert all(torch.equal(sample.codes, kept) for sample, kept in zip(samples, codes))
    assert trainer.evaluate([samples]) == plain.evaluate([samples])  # eval 不抖
    # 抖动只进 backbone 的输入：音频解码器的 teacher forcing 和各项 loss 的标签、教师量，抖不抖都是同一份
    from student import trainer as trainer_module

    seen = []
    heads, packed, sample_sums = trainer_module.heads_from_hidden, trainer_module.packed_heads, trainer_module.loss.sample_sums

    def spy_heads(model_, hidden, prompt, codes_):
        seen.append(("heads", prompt.clone(), codes_.clone()))
        return heads(model_, hidden, prompt, codes_)

    def spy_packed(model_, items):
        seen.extend(("packed", prompt.clone(), codes_.clone()) for _, prompt, codes_ in items)
        return packed(model_, items)

    def spy_sums(**kwargs):
        seen.append(("loss", kwargs["codes"].clone(), kwargs["teacher_hidden"].clone(), kwargs["teacher_main"].clone()))
        return sample_sums(**kwargs)

    monkeypatch.setattr(trainer_module, "heads_from_hidden", spy_heads)
    monkeypatch.setattr(trainer_module, "packed_heads", spy_packed)
    monkeypatch.setattr(trainer_module.loss, "sample_sums", spy_sums)
    trainer._clear_grads()
    sums, _ = trainer.accumulate([samples])
    with_jitter, seen = seen, []
    plain._clear_grads()
    clean_sums, _ = plain.accumulate([samples])
    assert float(sums.hidden) != float(clean_sums.hidden)  # 训练的前向用的是抖过的输入
    assert len(with_jitter) == len(seen) >= 2 * len(samples)
    for a, b in zip(with_jitter, seen):
        assert a[0] == b[0] and all(torch.equal(x, y) for x, y in zip(a[1:], b[1:]))
    assert {kind for kind, *_ in seen} >= {"loss"} and all(
        torch.equal(entry[1], sample.codes) for entry, sample in zip([e for e in seen if e[0] == "loss"], samples))
    trainer.step_count = 1
    assert not torch.equal(trainer._inputs(samples, jitter_from=0), jittered)  # 换一步，抖动也换


# ---- 主权重优化器的存取 ----


def _bf16_params(fill=None):
    generator = torch.Generator().manual_seed(0)
    shapes = ((5, 3), (7,))
    values = [torch.randn(shape, generator=generator) if fill is None else torch.full(shape, fill) for shape in shapes]
    return [nn.Parameter(value.to(torch.bfloat16)) for value in values]


def _run(optimizer, params, grads, first):
    for number, step in enumerate(grads, first):
        for param, grad in zip(params, step):
            param.grad = grad.clone()
        optimizer.set_lr(1e-3 * (1 + number))
        optimizer.step(grad_scale=0.7)


def test_master_weight_adamw_saved_and_loaded_goes_on_exactly_like_an_uninterrupted_run(tmp_path):
    generator = torch.Generator().manual_seed(1)
    grads = [[torch.randn(shape, generator=generator).to(torch.bfloat16) for shape in ((5, 3), (7,))] for _ in range(5)]
    whole = _bf16_params()
    one = MasterWeightAdamW(whole, lr=1e-3, weight_decay=0.01, block_elements=16)
    assert len(one.blocks) == 2
    _run(one, whole, grads, 0)
    first = _bf16_params()
    two = MasterWeightAdamW(first, lr=1e-3, weight_decay=0.01, block_elements=16)
    _run(two, first, grads[:3], 0)
    torch.save(two.state_dict(), tmp_path / "state.pt")
    resumed = _bf16_params(fill=0.0)  # 工作权重先放别的值：装回的主权重要盖掉它
    three = MasterWeightAdamW(resumed, lr=1e-3, weight_decay=0.01, block_elements=16)
    three.load_state_dict(torch.load(tmp_path / "state.pt", map_location="cpu"))
    assert all(torch.equal(a, b) for a, b in zip(resumed, first))
    _run(three, resumed, grads[3:], 3)
    assert all(torch.equal(a, b) for a, b in zip(resumed, whole))
    for (_, masters, _), (_, wanted, _) in zip(three.blocks, one.blocks):
        assert all(master.dtype == torch.float32 and torch.equal(master, want) for master, want in zip(masters, wanted))
    other = MasterWeightAdamW([nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))], lr=1e-3, weight_decay=0.01)
    with pytest.raises(ValueError):
        other.load_state_dict(two.state_dict())


def test_a_level3_checkpoint_resumes_to_the_weights_of_an_uninterrupted_run_and_best_holds_no_optimizer_state(tmp_path):
    def trainer_of():
        model, meta, samples = tiny_model_and_samples()
        config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, train_decoder=True, decoder_lr=1e-3)
        return Level1Trainer(model, config, meta), samples

    one, samples = trainer_of()
    for _ in range(3):
        one.step([samples])
    two, _ = trainer_of()
    two.step([samples])
    two.step([samples])
    saved = two.save_checkpoint(tmp_path / "ck", {"config": {}})
    assert (saved / DECODER_STATE).is_file()
    three, _ = trainer_of()
    three.load_checkpoint(saved)
    report = three.step([samples])
    assert report["step"] == 3
    want, got = dict(one.backbone.named_parameters()), dict(three.backbone.named_parameters())
    assert all(torch.equal(got[name], want[name]) for name in want)
    best = two.save_checkpoint(tmp_path / "best", {"config": {}}, decoder_state=False)
    assert not (best / DECODER_STATE).exists()
    with pytest.raises(ValueError, match=DECODER_STATE):
        trainer_of()[0].load_checkpoint(best)


# ---- 假 checkpoint 上的学生目录、运行目录 ----


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("online")
    teacher = write_teacher(root / "teacher")
    init = init_student(root / "init", teacher_checkpoint=teacher, gemma_checkpoint=write_gemma(root / "gemma"), seed=0)
    return root, teacher, init


@pytest.fixture(scope="module")
def lora_init(roots):
    """带音频解码器 LoRA（B 不是零）的学生目录。"""
    from student.lora import apply_tower_lora, tower_lora_state

    root, _, init = roots
    model, meta = load_model(init, "cpu")
    apply_tower_lora(model.audio_decoder, rank=2, alpha=2.0, seed=0)
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for name, param in tower_lora_state(model.audio_decoder).items():
            if name.endswith("lora_B"):
                param.copy_(0.1 * torch.randn(param.shape, generator=generator))
    return save_student(root / "lora-init", model.backbone, teacher_checkpoint=meta["teacher_checkpoint"],
                        gemma_checkpoint=meta["gemma_checkpoint"], level=1, step=0, seed=0, audio_decoder=model.audio_decoder)


def test_no_tower_lora_loads_no_lora_and_leaves_the_audio_decoder_frozen(lora_init, tmp_path):
    from student.lora import LoRALinear

    with_lora, meta = load_model(lora_init, "cpu")
    assert meta["tower_lora"] == {"rank": 2, "alpha": 2.0} and (lora_init / TOWER_WEIGHTS).is_file()
    assert any(isinstance(module, LoRALinear) for module in with_lora.audio_decoder.modules())
    model, meta = load_model(lora_init, "cpu", tower_lora=False)
    assert "tower_lora" not in meta and getattr(model.audio_decoder, "lora", None) is None
    assert not any(isinstance(module, LoRALinear) for module in model.audio_decoder.modules())
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1), meta)
    assert trainer.tower_params == []
    assert not any(param.requires_grad for param in model.audio_decoder.parameters())
    saved = trainer.save_checkpoint(tmp_path / "ck", {"config": {}})
    assert "tower_lora" not in read_meta(saved) and not (saved / TOWER_WEIGHTS).exists()


def request(sample_id, text, references=()):
    return {
        "id": sample_id, "text": text, "references": list(references), "previous_takes": [],
        "sampling": {"temperature": None, "top_p": None, "top_k": None, "max_new_tokens": None, "epsilon_cutoff": None},
        "meta": {"dataset": "unit", "ability": "voice_cloning", "ref_source": "zh" if references else "none"},
    }


def write_run(root, items, codes, results=None, checkpoint=None):
    """batch_generate 格式的运行目录：requests、每条一行结果、codes/<id>.npy。results 给个别 id 换掉结果行里的字段。"""
    run = RunDir(root)
    root.mkdir(parents=True)
    (root / "codes").mkdir()
    run.write_run({"backend": "teacher-batch", "model_tag": "unit", "checkpoint": checkpoint, "dataset": "unit", "capacity": 2048})
    run.append_requests(items)
    for item in items:
        np.save(root / "codes" / f"{item['id']}.npy", codes[item["id"]].numpy().astype(np.int16))
        row = {"id": item["id"], "status": "ok", "finish_reason": "eos", "completion_tokens": int(codes[item["id"]].shape[1])}
        run.append_result({**row, **(results or {}).get(item["id"], {})})
    return root


def write_ref_codes(directory, audio_path, codes):
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / ref_codes_name(audio_path), codes.numpy().astype(np.int16))


def test_the_online_set_takes_ok_eos_samples_builds_both_prompts_and_caches_the_row_counts(tmp_path, monkeypatch):
    engine = fake_engine(seed=8, head_width=8)
    with_separator(engine.model)
    refs = tmp_path / "refs"
    voice = "X:/voices/a.wav"
    write_ref_codes(refs, voice, reference_codes(engine.model, 3, seed=1))
    items = [
        request("a", "hi"),
        request("b", "good morning"),
        request("c", "not ok"),
        request("d", "cut off"),
        request("e", "no ref codes", [{"text": "ab", "audio_path": "X:/voices/missing.wav"}]),
        request("f", "see you", [{"text": "ab", "audio_path": voice}]),
    ]
    codes = {item["id"]: reference_codes(engine.model, 5 + k, seed=k) for k, item in enumerate(items)}
    results = {"b": {"segments": [2, 4], "separators": 1}, "c": {"status": "error"}, "d": {"finish_reason": "length"}}
    run = write_run(tmp_path / "run", items, codes, results)
    index = tmp_path / "index.json"
    data = OnlineSet([run], engine, "teacher", split=dup_split, ref_codes=refs, index_path=index)
    assert [entry.id for entry in data.entries] == ["a", "b", "f"]
    assert data.skipped == {"result": 1, "finish": 1, "build": 1, "rows": 0} and "missing.wav" in data.errors["e"]
    plain, separated, cloned = data[0], data[1], data[2]
    assert plain.hidden is None and plain.main_logits is None and plain.tail and plain.teacher_rows is None
    for sample, item in ((plain, items[0]), (cloned, items[5])):
        assert torch.equal(sample.teacher_prompt, prompt_for(item, engine, RefCodes(refs)))  # 教师 prompt：prompt_for 的原样
        assert torch.equal(sample.prompt, dup_split(sample.teacher_prompt)[0])  # 学生 prompt：split 返回的新 prompt
        assert torch.equal(sample.codes, codes[item["id"]])
    band = (engine.model.config.semantic_start_token_id, engine.model.config.semantic_end_token_id)
    audio_rows = [int(((s.teacher_prompt[:, 0] >= band[0]) & (s.teacher_prompt[:, 0] <= band[1])).sum()) for s in (plain, cloned)]
    assert audio_rows == [0, 3]  # 参考音的 3 帧来自 REF_CODES 里的离线 codes
    assert torch.equal(separated.codes, tf.with_separators(codes["b"], [2, 4]))  # 分隔符帧按 segments 放回去
    entry = data.entries[1]
    assert (entry.teacher_prompt_rows, entry.rows_prompt, entry.frames) == (
        separated.teacher_prompt.shape[0], separated.prompt.shape[0], 7) and entry.rows == entry.teacher_rows + 1
    saved = json.loads(index.read_text(encoding="utf-8"))["rows"]
    assert set(saved) == {"a", "b", "f"}

    whole = OnlineSet([run], engine, "teacher", split=dup_split, ref_codes=refs, index_path=index, full_hidden=True)
    for k in range(3):  # 整条模式：不是 tail，teacher_rows 和离线拆字样本一样（生成行尾对齐）
        sample, tail = whole[k], data[k]
        index_of = dup_split(sample.teacher_prompt)[1]
        assert not sample.tail and torch.equal(sample.prompt, tail.prompt) and torch.equal(sample.codes, tail.codes)
        assert torch.equal(sample.teacher_rows, torch.cat([index_of, sample.prompt.shape[0] + torch.arange(sample.codes.shape[1])]))
    assert OnlineSet([run], engine, "teacher", ref_codes=refs, full_hidden=True)[0].teacher_rows is None  # 不拆字：两网格相同
    built = []
    prepare = online._prepare
    monkeypatch.setattr(online, "_prepare", lambda *args, **kwargs: (built.append(args[2]["id"]), prepare(*args, **kwargs))[1])
    again = OnlineSet([run], engine, "teacher", split=dup_split, ref_codes=refs, index_path=index, max_rows=entry.rows - 1)
    assert built == ["e"]  # 有索引的不重拼；拼不出来的不进索引，下次再试
    assert again.skipped["rows"] == 2 and [e.id for e in again.entries] == ["a"]  # b 和更长的 f 超过 max_rows
    saved["a"][1] += 1
    index.write_text(json.dumps({"version": 1, "rows": saved}), encoding="utf-8")
    stale = OnlineSet([run], engine, "teacher", split=dup_split, ref_codes=refs, index_path=index)
    with pytest.raises(TargetDataError, match="stale"):
        stale[0]
    other = write_run(tmp_path / "other", items[:1], codes)
    with pytest.raises(TargetDataError, match="two runs"):
        OnlineSet([run, other], engine, "teacher", ref_codes=refs)
    with pytest.raises(TargetDataError):  # 运行目录记的 checkpoint 不是这个教师
        OnlineSet([write_run(tmp_path / "foreign", items[:1], codes, checkpoint="another-teacher")], engine, "teacher")


def test_encode_refs_writes_the_codes_of_every_reference_once_and_the_trainer_side_reads_them(tmp_path):
    import soundfile as sf

    class Codec(nn.Module):
        sample_rate = 16000

        def __init__(self):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))
            self.calls = 0

        def encode(self, audios, lengths):
            self.calls += 1
            frames = -(-lengths // 160)
            return torch.arange(10)[None, :, None].expand(audios.shape[0], 10, int(frames.max())), frames

    wavs = {}
    for name, seconds in (("a", 0.5), ("b", 0.3)):
        wavs[name] = (tmp_path / f"{name}.wav").as_posix()
        sf.write(wavs[name], np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    items = [request("x", "hi", [{"text": "ab", "audio_path": wavs["a"]}]),
             request("y", "hi", [{"text": "ab", "audio_path": wavs["a"]}, {"text": "cd", "audio_path": wavs["b"]}]),
             request("z", "dropped", [{"text": "ab", "audio_path": (tmp_path / "never-read.wav").as_posix()}])]
    codes = {item["id"]: torch.zeros(10, 4, dtype=torch.long) for item in items}
    run = write_run(tmp_path / "run", items, codes, {"z": {"status": "error"}})
    out = tmp_path / "refs"
    codec = Codec()
    parsed = type("Args", (), {"runs": [str(run)], "checkpoint": "unused", "out": str(out), "device": "cpu", "workers": 2})()
    assert online.encode_refs(parsed, load_codec=lambda checkpoint, device: codec) == 0
    assert sorted(path.name for path in out.iterdir()) == sorted(ref_codes_name(wavs[name]) for name in ("a", "b"))
    assert codec.calls == 1  # 两条参考音一个 codec 批
    got = RefCodes(out).audio_codes(wavs["a"], 60.0)
    assert got.dtype == torch.long and tuple(got.shape) == (10, 50) and got[:, 0].tolist() == list(range(10))
    assert online.encode_refs(parsed, load_codec=lambda checkpoint, device: pytest.fail("nothing is left to encode")) == 0


def test_phoneme_tags_are_the_same_rows_in_both_prompts_while_the_text_around_them_is_split(tmp_path):
    if not (REAL_TEACHER / "tokenizer.json").is_file():
        pytest.skip("teacher tokenizer not on this machine")
    from student.char_split import CharSplit

    engine = online.prompt_engine(REAL_TEACHER)
    text = "我们去银<|phoneme_start|>hang2<|phoneme_end|>办事，今天<|phoneme_start|>tian1<|phoneme_end|>气很好。"
    codes = {"p": torch.zeros(10, 4, dtype=torch.long)}
    run = write_run(tmp_path / "run", [request("p", text)], codes)
    sample = OnlineSet([run], engine, str(REAL_TEACHER), split=CharSplit(engine.tokenizer).split)[0]
    start, end = engine.tokenizer.token_to_id("<|phoneme_start|>"), engine.tokenizer.token_to_id("<|phoneme_end|>")

    def tags(prompt):
        main = prompt[:, 0].tolist()
        spans, at = [], 0
        while start in main[at:]:
            first = main.index(start, at)
            at = main.index(end, first) + 1
            spans.append(main[first:at])
        return spans

    assert len(tags(sample.teacher_prompt)) == 2 and tags(sample.prompt) == tags(sample.teacher_prompt)
    assert sample.prompt.shape[0] > sample.teacher_prompt.shape[0]  # 标签外面的多字词拆了
    decode = engine.tokenizer.decode
    assert decode(sample.prompt[:, 0].tolist(), skip_special_tokens=False) == decode(sample.teacher_prompt[:, 0].tolist(), skip_special_tokens=False)


# ---- 方差统计 ----


def test_the_hidden_variance_estimated_online_is_finite_and_close_to_the_offline_estimate():
    _, _, teacher = build()
    items = make_items(teacher, 12)
    offline = [Sample(prompt=p, codes=c, hidden=tf.forward_targets(teacher, p, c, codebooks=False).hidden, main_logits=None) for p, c in items]
    live = OnlineTeacher(teacher).offline_samples([online_sample(p, c) for p, c in items])
    indices = list(range(len(items)))
    want, got = _compute_hidden_var(offline, indices), _compute_hidden_var(live, indices)
    assert math.isfinite(got) and got > 0 and got == pytest.approx(want, rel=1e-4)
    assert all(torch.equal(a.prompt, b.prompt) and a.hidden.shape == b.hidden.shape for a, b in zip(live, offline))


# ---- 命令行 ----

VOICE = "X:/voices/speaker.wav"
CLI_SAMPLES = [("s0", "你好", 4), ("s1", "今天天气很好", 6), ("s2", "好", 3), ("s3", "夜深了", 5), ("s4", "我们明天见", 4),
               ("s5", "再见", 3), ("s6", "新的一句", 7)]  # 按 id 的哈希，25% 时 s0 在 val，其余在 train


@pytest.fixture(scope="module")
def cli(roots):
    """运行目录（一半样本带参考音）和参考音的 codes。假教师的码本数是 4，码宽 64。"""
    root, teacher, init = roots
    config = online.prompt_engine(teacher).model.config
    count, width = config.audio_decoder.num_codebooks, config.audio_decoder.vocab_size
    generator = torch.Generator().manual_seed(0)
    write_ref_codes(root / "refs", VOICE, torch.randint(0, width, (count, 3), generator=generator))
    items = [request(sample_id, text, [{"text": "参考", "audio_path": VOICE}] if k % 2 else ()) for k, (sample_id, text, _) in enumerate(CLI_SAMPLES)]
    codes = {sample_id: torch.randint(0, width, (count, frames), generator=generator) for sample_id, _, frames in CLI_SAMPLES}
    run = write_run(root / "run", items, codes, checkpoint=str(teacher))
    return run, root / "refs", items, codes


def cli_args(cli, roots, init, out, steps, *extra):
    run, refs, _, _ = cli
    return [
        "--online-teacher", str(roots[1]), "--runs", str(run), "--ref-codes", str(refs), "--init", str(init), "--out", str(out),
        "--steps", str(steps), "--micro-batch-rows", "60", "--step-rows", "60", "--val-percent", "25", "--eval-every", "2",
        "--save-every", "2", "--lr", "0.01", "--warmup", "1", "--seed", "0", "--device", "cpu", *extra,
    ]


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_an_online_run_trains_from_run_dirs_writes_no_targets_and_records_how_it_got_its_statistics(cli, roots, lora_init, tmp_path):
    from student.data import is_val
    from teacher.load import load_teacher

    run_dir, refs, items, codes = cli
    out = tmp_path / "out"
    assert main(cli_args(cli, roots, lora_init, out, 4, "--audio-jitter", "0.15", "--no-tower-lora")) == 0
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["args"]["hidden_loss"] == "var_mse" and record["args"]["loss_weights"] == "1.0,2.5,0.5"
    assert record["config"]["loss_weights"] == [1.0, 2.5, 0.5] and record["config"]["audio_jitter"] == 0.15
    assert record["online"]["stats_samples"] == 6 and record["data"]["train"] == 6 and record["data"]["val"] == 1
    assert set(record["trivial_baseline"]) == {"cos", "code0", "codebook", "codebook_match"}
    assert [row["step"] for row in read_lines(out / "log.jsonl")] == [1, 2, 3, 4]
    assert [row["step"] for row in read_lines(out / "eval.jsonl")] == [0, 2, 4]
    assert all("r2" in row and math.isfinite(row["loss"]) for row in read_lines(out / "eval.jsonl"))
    last = out / "checkpoints" / "step-000004"
    assert "tower_lora" not in read_meta(last) and not (last / TOWER_WEIGHTS).exists()  # --no-tower-lora
    assert (out / "online_index.json").is_file() and not list(out.rglob("targets"))
    # 开训时估的方差，和离线路径（同一个教师逐条抽 target，再算 _compute_hidden_var）在同一批训练样本上的结果一致
    teacher = load_teacher(roots[1], "cpu", torch.bfloat16)
    engine = online.prompt_engine(roots[1])
    train = [item for item in items if not is_val(item["id"], 25)]
    offline = []
    for item in train:
        prompt = prompt_for(item, engine, RefCodes(refs))
        target = tf.forward_targets(teacher, prompt, codes[item["id"]], codebooks=False)
        offline.append(Sample(prompt=prompt, codes=codes[item["id"]], hidden=target.hidden, main_logits=None))
    assert len(train) == 6
    assert record["hidden_var"] == pytest.approx(_compute_hidden_var(offline, list(range(len(offline)))), rel=1e-3)


def test_an_online_var_mse_split_run_estimates_both_variances_like_the_offline_path_and_reuses_them(cli, roots, tmp_path, capsys):
    from student.data import is_val
    from student.train import _compute_hidden_var_split
    from teacher.load import load_teacher

    run_dir, refs, items, codes = cli
    out = tmp_path / "split"
    extra = ("--hidden-loss", "var_mse_split", "--gen-hidden-mult", "2", "--loss-weights", "2,2,1")
    assert main(cli_args(cli, roots, roots[2], out, 2, *extra)) == 0
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["args"]["hidden_loss"] == "var_mse_split" and record["config"]["loss_weights"] == [2.0, 2.0, 1.0]
    assert all(math.isfinite(row["loss"]) and "r2" in row for row in read_lines(out / "eval.jsonl"))
    teacher = load_teacher(roots[1], "cpu", torch.bfloat16)
    engine = online.prompt_engine(roots[1])
    offline = []
    for item in [item for item in items if not is_val(item["id"], 25)]:
        prompt = prompt_for(item, engine, RefCodes(refs))
        target = tf.forward_targets(teacher, prompt, codes[item["id"]], codebooks=False)
        offline.append(Sample(prompt=prompt, codes=codes[item["id"]], hidden=target.hidden, main_logits=None))
    config = engine.model.config
    want = _compute_hidden_var_split(offline, list(range(len(offline))), (config.semantic_start_token_id, config.semantic_end_token_id))
    assert record["hidden_var"] == pytest.approx(list(want), rel=1e-3)
    # --hidden-var-from 要同一种 loss 的统计
    capsys.readouterr()
    assert main(cli_args(cli, roots, roots[2], tmp_path / "m", 2, *extra, "--measure-steps", "1", "--hidden-var-from", str(out / "run.json"))) == 0
    plain = tmp_path / "plain"
    assert main(cli_args(cli, roots, roots[2], plain, 2)) == 0
    assert main(cli_args(cli, roots, roots[2], tmp_path / "m2", 2, *extra, "--measure-steps", "1", "--hidden-var-from", str(plain / "run.json"))) == 2
    assert "pair" in capsys.readouterr().err


def projections_of(run, step):
    from safetensors.torch import load_file

    return load_file(run / "checkpoints" / f"step-{step:06d}" / "student.safetensors")


@pytest.mark.parametrize("level3", [False, True])
def test_an_online_run_stopped_and_resumed_ends_with_the_weights_of_one_uninterrupted_run(cli, roots, tmp_path, level3):
    extra = ["--audio-jitter", "0.15"] + (["--train-decoder", "--decoder-lr", "0.001"] if level3 else [])
    one = tmp_path / "one"
    assert main(cli_args(cli, roots, roots[2], one, 4, *extra)) == 0
    split = tmp_path / "split"
    assert main(cli_args(cli, roots, roots[2], split, 4, *extra, "--stop-after-step", "2")) == 0
    assert (split / "checkpoints" / "step-000002" / DECODER_STATE).is_file() == level3
    assert not (split / "best" / DECODER_STATE).exists()
    assert main(cli_args(cli, roots, roots[2], split, 4, *extra)) == 0
    assert [row["step"] for row in read_lines(split / "log.jsonl")] == [1, 2, 3, 4]
    want, got = projections_of(one, 4), projections_of(split, 4)
    assert want.keys() == got.keys() and (len(want) > 20) == level3
    assert all(torch.equal(got[name], want[name]) for name in want)
    assert [row["loss"] for row in read_lines(split / "log.jsonl")] == [row["loss"] for row in read_lines(one / "log.jsonl")]


def test_reschedule_steps_on_resume_keeps_the_optimizer_state_and_decays_the_lr_smoothly_to_a_tenth(cli, roots, tmp_path, capsys):
    """--steps 8 的第 3 级运行停在第 4 步，续训时 --reschedule-steps 6：第 5 步和不停的运行逐项相同（权重、动量都续上，学习率连续），
    之后余弦降到 0.1 倍，第 6 步停；再续训自动沿用，没有事做。"""
    from student.trainer import TrainConfig, lr_factor

    extra = ["--train-decoder", "--decoder-lr", "0.001", "--warmup", "2"]
    one = tmp_path / "one"
    assert main(cli_args(cli, roots, roots[2], one, 8, *extra)) == 0
    split = tmp_path / "split"
    assert main(cli_args(cli, roots, roots[2], split, 8, *extra, "--stop-after-step", "4")) == 0
    assert (split / "checkpoints" / "step-000004" / DECODER_STATE).is_file()
    assert main(cli_args(cli, roots, roots[2], split, 8, *extra, "--reschedule-steps", "6")) == 0
    whole, cut = read_lines(one / "log.jsonl"), read_lines(split / "log.jsonl")
    assert [row["step"] for row in cut] == [1, 2, 3, 4, 5, 6]
    for k in range(5):  # 第 1-5 步：同样的学习率、同样的 loss（第 5 步的 loss 由续上的权重算）
        assert cut[k]["lr"] == pytest.approx(whole[k]["lr"], rel=1e-9) and cut[k]["loss"] == whole[k]["loss"]
    assert cut[5]["loss"] == whole[5]["loss"]  # 第 6 步的 loss 由第 5 步更新后的权重算：动量和主权重都续上了
    base = TrainConfig(total_steps=8, warmup_steps=2)
    start = lr_factor(base, 4)
    assert cut[5]["lr"] == pytest.approx(0.01 * (0.1 + (start - 0.1) * 0.5), rel=1e-6)  # 第 6 步：新的一段走到一半
    rescheduled = TrainConfig(total_steps=8, warmup_steps=2, reschedule=((4, 6, start),))
    assert lr_factor(rescheduled, 4) == pytest.approx(start) and lr_factor(rescheduled, 6) == pytest.approx(0.1)
    assert lr_factor(rescheduled, 3) == lr_factor(base, 3)
    assert sorted(p.name for p in (split / "checkpoints").iterdir())[-1] == "step-000006"
    capsys.readouterr()
    assert main(cli_args(cli, roots, roots[2], split, 8, *extra)) == 0  # 沿用记下的那一段：已经到第 6 步
    assert "nothing to do" in capsys.readouterr().out
    fresh = tmp_path / "fresh"
    assert main(cli_args(cli, roots, roots[2], fresh, 8, "--reschedule-steps", "6")) == 2


def test_measure_steps_prints_the_timings_of_each_step_and_leaves_no_run_behind(cli, roots, tmp_path, capsys):
    out = tmp_path / "measure"
    first = tmp_path / "first"
    assert main(cli_args(cli, roots, roots[2], first, 2)) == 0
    capsys.readouterr()
    assert main(cli_args(cli, roots, roots[2], out, 2, "--measure-steps", "2", "--hidden-var-from", str(first / "run.json"))) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("measure step")]
    assert len(lines) == 2
    for line in lines:
        words = line.split()
        values = {name: words[words.index(name) + 1] for name in
                  ("rows", "data_ms", "wait_ms", "teacher_ms", "student_fwd_bwd_ms", "optim_ms", "peak_alloc_gib", "rows_per_s")}
        assert float(values["teacher_ms"]) > 0 and float(values["student_fwd_bwd_ms"]) > 0 and float(values["rows_per_s"]) > 0
    assert sorted(path.name for path in out.iterdir()) == ["online_index.json"]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--targets", "somewhere"], "either --targets"),
        (["--hidden-loss", "cosine"], "var_mse"),
        (["--hidden-loss", "var_mse_all"], "var_mse_split"),
        (["--offload-text-ple", "off"], "text_ple"),
        (["--no-tower-lora", "--tower-lora-rank", "2"], "cannot be combined"),
        (["--audio-jitter", "1.5"], "audio-jitter"),
    ],
)
def test_online_arguments_that_do_not_fit_are_refused_before_anything_is_written(cli, roots, tmp_path, capsys, extra, message):
    out = tmp_path / "out"
    assert main(cli_args(cli, roots, roots[2], out, 4, *extra)) == 2
    assert message in capsys.readouterr().err and not out.exists()


def test_an_offline_run_keeps_its_defaults(roots, tmp_path, monkeypatch):
    from student import data as data_module
    from student.tests.test_train import SAMPLES, write_targets
    from teacher.load import load_teacher

    monkeypatch.setattr(data_module, "CODEBOOKS", 4)  # 假教师的码本数
    _, teacher_dir, init = roots
    targets = write_targets(tmp_path / "targets", load_teacher(teacher_dir, "cpu", torch.bfloat16), teacher_dir, SAMPLES)
    out = tmp_path / "out"
    assert main(["--targets", str(targets), "--init", str(init), "--out", str(out), "--steps", "2", "--micro-batch-rows", "500",
                 "--step-rows", "600", "--val-percent", "25", "--eval-every", "2", "--save-every", "2", "--lr", "0.01",
                 "--warmup", "1", "--device", "cpu"]) == 0
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["args"]["hidden_loss"] == "cosine" and record["args"]["loss_weights"] == "1,1,1" and record["online"] is None
    assert "loss_weights" not in record["config"] and record["trivial_baseline"] is not None
    assert [row["step"] for row in read_lines(out / "log.jsonl")] == [1, 2]


def test_an_online_teacher_that_is_not_the_students_teacher_is_refused(cli, roots, tmp_path, capsys):
    out = tmp_path / "out"
    args = cli_args(cli, roots, roots[2], out, 4)
    args[1] = str(tmp_path / "another-teacher")
    assert main(args) == 2
    assert "teacher_checkpoint" in capsys.readouterr().err and not out.exists()


def _cache(cli, roots, out, *extra):
    run, refs, _, _ = cli
    return online.main(["cache-teacher", "--runs", str(run), "--teacher", str(roots[1]), "--ref-codes", str(refs),
                        "--student", str(roots[2]), "--out", str(out), "--val-percent", "25", "--device", "cpu", *extra])


def test_the_teacher_cache_holds_the_online_teachers_hidden_whole_for_val_and_audio_rows_for_the_rest(cli, roots, tmp_path):
    from student.data import is_val
    from teacher.load import load_teacher

    run, refs, items, codes = cli
    out = tmp_path / "cache"
    assert _cache(cli, roots, out, "--max-samples", "3") == 0
    assert _cache(cli, roots, out) == 0  # 全有了：不装教师就返回
    cache = online.TeacherCache(out, roots[1])
    engine = online.prompt_engine(roots[1])
    data = OnlineSet([run], engine, str(roots[1]), ref_codes=refs, teacher_cache=cache)
    assert len(data) == len(items) and cache.missing(e.id for e in data.entries) == []
    teacher = OnlineTeacher(load_teacher(roots[1], "cpu", torch.bfloat16, offload=True))
    plain = OnlineSet([run], engine, str(roots[1]), ref_codes=refs)
    for k, entry in enumerate(data.entries):
        sample, bare = data[k], plain[k]
        (want,) = [h for _, h in teacher.hidden([bare])]
        P = int(bare.teacher_prompt.shape[0])
        assert sample.tail and torch.allclose(sample.hidden.float(), want[P - 1:].float(), atol=2e-2, rtol=0)
        if is_val(entry.id, 25):
            full = data.cached_full(k)
            assert torch.equal(full.prompt, bare.teacher_prompt) and full.hidden.shape[0] == P + entry.frames
        else:
            with pytest.raises(TargetDataError, match="audio rows"):
                data.cached_full(k)
    # 样本的 prompt 变了：缓存对不上，拒绝
    other = OnlineSet([run], engine, str(roots[1]), ref_codes=refs, teacher_cache=cache)
    entry = other.entries[0]
    with pytest.raises(TargetDataError, match="does not match"):
        cache.read(entry.id, torch.zeros(entry.teacher_prompt_rows, dtype=torch.long), entry.frames, full=False)
    with pytest.raises(TargetDataError, match="not"):
        online.TeacherCache(out, tmp_path)  # 别的教师


def test_a_cached_run_loads_no_teacher_and_trains_like_the_online_run(cli, roots, tmp_path, monkeypatch, capsys):
    first = tmp_path / "online"
    assert main(cli_args(cli, roots, roots[2], first, 2, "--audio-jitter", "0.15")) == 0
    cache = tmp_path / "cache"
    assert _cache(cli, roots, cache) == 0

    def refuse(*args, **kwargs):
        raise AssertionError("the teacher was loaded")

    monkeypatch.setattr(OnlineTeacher, "load", refuse)
    cached = tmp_path / "cached"
    extra = ("--audio-jitter", "0.15", "--teacher-cache", str(cache), "--hidden-var-from", str(first / "run.json"))
    assert main(cli_args(cli, roots, roots[2], cached, 2, *extra)) == 0
    want, got = read_lines(first / "log.jsonl"), read_lines(cached / "log.jsonl")
    assert [row["step"] for row in got] == [1, 2]
    assert [row["loss"] for row in got] == pytest.approx([row["loss"] for row in want], rel=2e-2)
    assert json.loads((cached / "run.json").read_text(encoding="utf-8"))["online"]["teacher_cache"] == str(cache)
    capsys.readouterr()
    assert main(cli_args(cli, roots, roots[2], tmp_path / "m", 2, *extra, "--measure-steps", "1", "--offload-text-ple", "off")) == 0
    (line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("measure step")]
    words = line.split()
    assert float(words[words.index("teacher_ms") + 1]) < 50
    assert all(float(words[words.index(name) + 1].rstrip(")")) >= 0 for name in ("(backbone_fwd_ms", "heads_ms", "backbone_bwd_ms"))


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--teacher-cache", "c"], "--hidden-var-from"),
        (["--teacher-cache", "c", "--hidden-var-from", "r.json", "--hidden-loss", "var_mse_split"], "--rows full"),
    ],
)
def test_teacher_cache_arguments_that_do_not_fit_are_refused(cli, roots, tmp_path, capsys, extra, message):
    out = tmp_path / "out"
    assert main(cli_args(cli, roots, roots[2], out, 2, *extra)) == 2
    assert message in capsys.readouterr().err and not out.exists()


def test_exact_row_split_loss_counts_and_compares_only_the_kept_teacher_rows():
    """teacher_keep：没保留的教师行既不进 hidden 的分母，它们的教师 hidden 怎么变也不影响 loss；结果等于先删掉这些行再算。"""
    model, meta, teacher = build()
    items = make_items(teacher, 3)
    offline = [offline_sample(teacher, prompt, codes) for prompt, codes in items]
    config = TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.3, 0.37),
                         gen_hidden_mult=2.0, loss_weights=(2.0, 2.0, 1.0))
    trainer = Level1Trainer(model, config, meta)
    generator = torch.Generator().manual_seed(3)
    kept, noisy = [], []
    for s in offline:
        P = int(s.teacher_prompt.shape[0])
        keep = torch.cat([torch.rand(P, generator=generator) > 0.3, torch.ones(s.codes.shape[1], dtype=torch.bool)])
        keep[P - 1] = True  # 第一个音频预测行（控制行）总是严格对应
        sample = Sample(prompt=s.prompt, codes=s.codes, hidden=s.hidden, main_logits=None, teacher_rows=s.teacher_rows,
                        teacher_prompt=s.teacher_prompt, teacher_keep=keep)
        kept.append(sample)
        poisoned = s.hidden.clone()
        poisoned[~keep] = 1e3  # 没保留的行写成离谱的值
        noisy.append(Sample(**{**sample.__dict__, "hidden": poisoned}))
    trainer._clear_grads()
    sums_a, counts_a = trainer.accumulate([kept])
    trainer._clear_grads()
    sums_b, counts_b = trainer.accumulate([noisy])
    rows = sum(int(s.teacher_keep[: s.teacher_prompt.shape[0]].sum()) + 2 * int(s.codes.shape[1]) for s in kept)
    assert counts_a == counts_b and counts_a.hidden == pytest.approx(rows)
    for field in fields(sums_a):
        torch.testing.assert_close(getattr(sums_b, field.name), getattr(sums_a, field.name), rtol=1e-5, atol=1e-6)


def test_int8_rows_keep_the_direction_of_hidden_rows_with_outliers():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(512, 2048, generator=generator)
    x[:, :4] *= 30  # 少数离群维（LLM hidden 常见）
    packed = online.quantize_rows(x.to(torch.bfloat16))
    back = online.dequantize_rows(packed).float()
    cos = torch.nn.functional.cosine_similarity(back, x.to(torch.bfloat16).float(), dim=-1)
    assert packed["q"].dtype == torch.int8 and float(cos.min()) > 0.9998  # 离群维单独存：不拆时这里只有 0.996
    plain = online.quantize_rows(x.to(torch.bfloat16), outliers=0)
    worse = torch.nn.functional.cosine_similarity(online.dequantize_rows(plain).float(), x.to(torch.bfloat16).float(), dim=-1)
    assert float(worse.min()) < 0.999
    assert torch.equal(online.dequantize_rows(online.quantize_rows(torch.zeros(2, 8))).float(), torch.zeros(2, 8))


def test_a_full_int8_cache_trains_var_mse_split_without_the_teacher_or_hidden_var_from(cli, roots, tmp_path, monkeypatch):
    from teacher.load import load_teacher

    run, refs, items, codes = cli
    cache = tmp_path / "cache8"
    assert _cache(cli, roots, cache, "--rows", "full", "--dtype", "int8") == 0
    tc = online.TeacherCache(cache, roots[1])
    engine = online.prompt_engine(roots[1])
    data = OnlineSet([run], engine, str(roots[1]), ref_codes=refs, teacher_cache=tc, full_hidden=True)
    plain = OnlineSet([run], engine, str(roots[1]), ref_codes=refs, full_hidden=True)
    teacher = OnlineTeacher(load_teacher(roots[1], "cpu", torch.bfloat16, offload=True))
    for k in range(len(data)):
        (want,) = [h for _, h in teacher.hidden([plain[k]])]
        got = data[k].hidden
        assert got.shape == want.shape
        cos = torch.nn.functional.cosine_similarity(got.float(), want.float(), dim=-1)
        assert float(cos.min()) > 0.999
    monkeypatch.setattr(OnlineTeacher, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the teacher was loaded")))
    out = tmp_path / "split8"
    extra = ("--hidden-loss", "var_mse_split", "--gen-hidden-mult", "2", "--loss-weights", "2,2,1", "--teacher-cache", str(cache))
    assert main(cli_args(cli, roots, roots[2], out, 2, *extra)) == 0
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert isinstance(record["hidden_var"], list) and len(record["hidden_var"]) == 2 and record["online"]["teacher_cache"] == str(cache)
    assert all(math.isfinite(row["loss"]) for row in read_lines(out / "log.jsonl"))

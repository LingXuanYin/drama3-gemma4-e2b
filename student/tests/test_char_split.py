"""拆字：只拆最后一个 user 轮的多字中文 token；训练把学生 hidden 对回教师网格；解码入口过 prompt_transform。"""
from pathlib import Path

import pytest
import torch

from student.char_split import CharSplit
from student.data import Sample
from student.tests.test_g1_extensions import tiny_model_and_samples
from student.trainer import Level1Trainer, TrainConfig

TOKENIZER = Path("D:/drama3_data/models/drama-3-v2-experts-int4/tokenizer.json")


@pytest.fixture(scope="module")
def splitter():
    if not TOKENIZER.is_file():
        pytest.skip("teacher tokenizer not on this machine")
    from tokenizers import Tokenizer

    return CharSplit(Tokenizer.from_file(str(TOKENIZER)))


def _rows(tok, texts):
    ids = [i for t in texts for i in tok.encode(t, add_special_tokens=False).ids]
    prompt = torch.zeros(len(ids), 11, dtype=torch.long)
    prompt[:, 0] = torch.tensor(ids)
    return prompt


def test_only_the_last_user_turn_is_split_and_old_rows_map_to_their_last_character(splitter):
    tok = splitter.tokenizer
    parts = ["<|im_start|>", "system\n", "Text: 已经没有多少", "<|im_end|>\n",
             "<|im_start|>", "user\n", "已经没有多少", "<|im_end|>\n", "<|im_start|>", "user\n", "已经没有多少重合。", "<|im_end|>\n"]
    prompt = _rows(tok, parts)
    new, index = splitter.split(prompt)
    old_main, new_main = prompt[:, 0].tolist(), new[:, 0].tolist()
    assert tok.decode(new_main, skip_special_tokens=False) == tok.decode(old_main, skip_special_tokens=False)
    a, b = splitter.user_span(new_main)
    assert all(len(tok.decode([i])) == 1 for i in new_main[a:b])  # 最后一轮逐字
    first_user = splitter.user_span(old_main[: old_main.index(splitter.im_end, old_main.index(splitter.user)) + 1])
    assert new_main[: first_user[1]] == old_main[: first_user[1]]  # system 段和前一个 user 轮原样
    assert len(new) > len(prompt)
    assert torch.equal(new[index, 1:], prompt[:, 1:])
    for old_row, new_row in enumerate(index.tolist()):  # 旧行对到它最后一个字（没拆的行就是它自己）
        old, new_id = old_main[old_row], new_main[new_row]
        assert new_id == old or tok.decode([old]).endswith(tok.decode([new_id]))


def _split_by_duplicating(sample, row):
    """把第 row 个 prompt 行复制一份放在它前面：等价于把这个 token「拆」成两行，教师行对到后一行。"""
    p = sample.prompt
    split = torch.cat([p[: row + 1], p[row:]])
    index = torch.cat([torch.arange(row + 1), torch.arange(row + 1, p.shape[0]) + 1])
    rows = torch.cat([index, split.shape[0] + torch.arange(sample.codes.shape[1])])
    return Sample(prompt=split, codes=sample.codes, hidden=sample.hidden, main_logits=sample.main_logits,
                  teacher_rows=rows, teacher_prompt=p)


def test_split_samples_train_and_compare_hidden_on_the_teacher_grid():
    model, meta, samples = tiny_model_and_samples()
    trainer = Level1Trainer(model, TrainConfig(total_steps=10, warmup_steps=1, lr=1e-3, hidden_mode="var_mse_split", hidden_var=(1.0, 1.0)), meta)
    split = _split_by_duplicating(samples[0], 3)
    plain, split_report = trainer.evaluate([samples]), trainer.evaluate([[split]])
    assert split_report["hidden"] == pytest.approx(split_report["hidden"])  # 有限
    assert trainer.teacher_reference([[split]]) == trainer.teacher_reference([samples])  # 教师参照用拆前的 prompt
    assert set(plain) == set(split_report)
    report = trainer.step([[split]])
    assert report["grad_norm"] > 0


def test_batch_generate_prompt_goes_through_the_model_transform(monkeypatch):
    from teacher import batch_generate

    seen = {}

    class Model:
        config = object()

        @staticmethod
        def prompt_transform(prompt):
            seen["in"] = prompt
            return prompt + 1

    class Engine:
        tokenizer = object()
        model = Model()

    monkeypatch.setattr(batch_generate.fish_generate, "build_drama3_prompt", lambda *a, **k: torch.zeros(2, 3, dtype=torch.long))
    out = batch_generate.prompt_for({"text": "x"}, Engine(), clips=None)
    assert torch.equal(out, torch.ones(2, 3, dtype=torch.long)) and "in" in seen


def test_shape_bookkeeping_uses_the_teacher_grid_for_split_samples():
    from student.baselines import _row_kind
    from student.train import _compute_hidden_var, _compute_hidden_var_split
    from student.trainer import _counts

    model, _, samples = tiny_model_and_samples()
    plain = samples[0]
    split = _split_by_duplicating(plain, 3)
    cfg = model.config
    sem = (cfg.semantic_start_token_id, cfg.semantic_end_token_id)
    for mode in ("cosine", "var_mse", "var_mse_split"):
        assert _counts(split, mode) == _counts(plain, mode)
    assert torch.equal(_row_kind(split, *sem), _row_kind(plain, *sem))
    assert _compute_hidden_var_split([split], [0], sem) == _compute_hidden_var_split([plain], [0], sem)
    assert _compute_hidden_var([split], [0]) == _compute_hidden_var([plain], [0])

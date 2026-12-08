"""额外的控制 id：V2 适配器的 extra_ctrl_ids、student.json 往返、迁移 CLI（student/add_ctrl_ids.py）。
表目录是小号的假表（两个 text_ple 分片），学生和 decoder 用 tiny.py 的随机小模型。"""

import json
import shutil

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from student.add_ctrl_ids import add_ctrl_ids, main
from student.backbone import GemmaCore, StudentBackbone
from student.input_v2 import TABLE_META, TABLE_WEIGHTS, V2InputAdapter
from student.runtime import WEIGHTS, checkpoint_revision, load_student_weights, read_meta, save_student
from student.tests.tiny import random_decoder
from teacher.tests.test_engine import tiny_config


def _write_table(directory, config, dec):
    """假表：text_id_map / ctrl_id_map / text_embed / text_ple 分两片 / bos 与 pad 行，和 build_offline_table 的布局一致。"""
    directory.mkdir(parents=True)
    vocab = config.text.vocab_size
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    ctrl_ids = [i for i in range(6) if not (sem_s <= i <= sem_e)]
    text_ids = [i for i in range(vocab) if i not in ctrl_ids and not (sem_s <= i <= sem_e)]
    text_id_map = torch.full((vocab,), -1, dtype=torch.int32)
    for compact, tid in enumerate(text_ids):
        text_id_map[tid] = compact
    ctrl_id_map = torch.full((vocab,), -1, dtype=torch.int32)
    for compact, tid in enumerate(ctrl_ids):
        ctrl_id_map[tid] = compact
    g = torch.Generator().manual_seed(3)
    n, half = len(text_ids), len(text_ids) // 2
    ple = torch.randn(n, dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g)
    tensors = {
        "text_id_map": text_id_map,
        "ctrl_id_map": ctrl_id_map,
        "text_embed": torch.randn(n, dec.hidden_size, generator=g),
        "text_ple_0": ple[:half].contiguous(),
        "text_ple_1": ple[half:].contiguous(),
        "bos_embed": torch.randn(dec.hidden_size, generator=g),
        "bos_ple": torch.randn(dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g),
        "audio_pad_ple": torch.randn(dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g),
    }
    save_file(tensors, str(directory / TABLE_WEIGHTS), metadata={"format": "pt"})
    meta = {"vocab_size": vocab, "num_text": n, "num_ctrl": len(ctrl_ids), "ctrl_ids": ctrl_ids}
    (directory / TABLE_META).write_text(json.dumps(meta), encoding="utf-8")
    return directory


def _adapter(config, dec, table_dir, num_ctrl):
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    cb_vocab = config.audio_decoder.vocab_size
    adapter = V2InputAdapter(
        vocab_size=config.text.vocab_size,
        num_text=_num_text(config),
        num_ctrl=num_ctrl,
        semantic_start=sem_s,
        semantic_end=sem_e,
        cb1_vocab=cb_vocab,
        teacher_dim=config.text.hidden_size,
        gemma_hidden=dec.hidden_size,
        num_layers=dec.num_hidden_layers,
        ple_dim=dec.hidden_size_per_layer_input,
        dtype=torch.float32,
        buffer_dtype=torch.float32,
    )
    adapter.load_frozen_tables(
        table_dir,
        sem_prior=torch.zeros(adapter.num_semantic, config.text.hidden_size),
        cb1_prior=torch.zeros(cb_vocab, config.text.hidden_size),
    )
    return adapter


def _num_text(config) -> int:
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    ctrl = [i for i in range(6) if not (sem_s <= i <= sem_e)]
    return sum(1 for i in range(config.text.vocab_size) if i not in ctrl and not (sem_s <= i <= sem_e))


def _backbone(config, dec, adapter, decoder):
    return StudentBackbone(
        embed_tokens=None,
        lm_head=nn.Linear(config.text.hidden_size, config.text.vocab_size, bias=False),
        input_projection=adapter,
        core=GemmaCore(decoder),
        output_projection=nn.Linear(dec.hidden_size, config.text.hidden_size, dtype=torch.float32),
        config=config.text,
        dtype=torch.float32,
        output_input_rms=1.0,
    )


def _extra_ids(config):
    """首、中、末三个文本 token：压缩行号分别落在 text_ple_0 和 text_ple_1 两个分片里（末个在第二片）。"""
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    cand = [i for i in range(6, config.text.vocab_size) if not (sem_s <= i <= sem_e)]
    return [cand[0], cand[len(cand) // 2], cand[-1]]


@pytest.fixture
def setup(tmp_path):
    """旧学生（只有表里的控制行，随机初始化）存成 dir_old，迁移成 dir_new（加了 3 个 id）。"""
    config = tiny_config()
    decoder = random_decoder(0, torch.float32)
    dec = decoder.config
    table = _write_table(tmp_path / "table", config, dec)
    base = len(json.loads((table / TABLE_META).read_text(encoding="utf-8"))["ctrl_ids"])
    adapter_old = _adapter(config, dec, table, base)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        adapter_old.ctrl_embed.copy_(torch.randn(base, dec.hidden_size, generator=g))
        adapter_old.ctrl_ple.copy_(torch.randn(base, dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g))
    dir_old = tmp_path / "old"
    save_student(dir_old, _backbone(config, dec, adapter_old, decoder), teacher_checkpoint="/t", gemma_checkpoint="/g", level=1, step=0, seed=0)
    (dir_old / "tower_lora.safetensors").write_bytes(b"tower")
    (dir_old / "trainer.pt").write_bytes(b"optimizer")
    extra = _extra_ids(config)
    dir_new = add_ctrl_ids(dir_old, tmp_path / "new", extra)
    return dict(config=config, dec=dec, decoder=decoder, table=table, base=base, dir_old=dir_old, dir_new=dir_new, extra=extra, tmp=tmp_path)


def test_fresh_adapter_with_extra_ids_matches_the_frozen_text_path(setup):
    config, dec, extra = setup["config"], setup["dec"], setup["extra"]
    old = _adapter(config, dec, setup["table"], setup["base"])
    # 迁移之后的目录（dir_new）装进来：extra 的行是从文本表复制的，所以和没有 extra 时的文本路径逐位相同
    loaded = _adapter(config, dec, setup["table"], setup["base"] + len(extra))
    load_student_weights(_backbone(config, dec, loaded, setup["decoder"]), setup["dir_new"])
    loaded.set_extra_ctrl_ids(read_meta(setup["dir_new"])["input_v2"]["extra_ctrl_ids"])
    # 位置 0 固定映射到 BOS，所以把 extra 放在后面
    rows = torch.tensor([[[_plain_text_id(config), 0, 0]] + [[i, 0, 0] for i in extra]], dtype=torch.long)
    text_emb, text_ple = old.forward(rows)
    ctrl_emb, ctrl_ple = loaded.forward(rows)
    assert int(loaded.text_id_map[extra[-1]]) >= _num_text(config) // 2  # 末个 id 在第二个 text_ple 分片里
    assert torch.equal(text_emb[0, 1:], ctrl_emb[0, 1:])
    assert torch.equal(text_ple[0, 1:], ctrl_ple[0, 1:])
    for tid in extra:
        assert int(loaded.ctrl_id_map[tid]) >= setup["base"]  # 走 ctrl 分支
        assert int(old.ctrl_id_map[tid]) < 0 and int(old.text_id_map[tid]) >= 0  # 旧的走文本表
    assert loaded.extra_ctrl_ids == extra


def _plain_text_id(config) -> int:
    """一个普通文本 token（占位用）。"""
    sem_s, sem_e = config.semantic_start_token_id, config.semantic_end_token_id
    return next(i for i in range(6, config.text.vocab_size) if not (sem_s <= i <= sem_e))


def test_extra_ids_take_the_ctrl_branch_and_get_gradient(setup):
    config, dec, extra, base = setup["config"], setup["dec"], setup["extra"], setup["base"]
    adapter = _adapter(config, dec, setup["table"], base + len(extra))
    load_student_weights(_backbone(config, dec, adapter, setup["decoder"]), setup["dir_new"])
    adapter.set_extra_ctrl_ids(extra)
    rows = torch.tensor([[[_plain_text_id(config), 0, 0]] + [[i, 0, 0] for i in extra]], dtype=torch.long)
    emb, ple = adapter(rows)
    (emb.sum() + ple.sum()).backward()
    grad = adapter.ctrl_embed.grad
    assert grad is not None
    assert all(grad[base + k].abs().sum() > 0 for k in range(len(extra)))  # 新行有梯度
    assert grad[:base].abs().sum() == 0  # 表里的控制行这次没用到


def test_save_load_round_trip_keeps_extra_ids_and_values(setup):
    config, dec, extra, base = setup["config"], setup["dec"], setup["extra"], setup["base"]
    adapter = _adapter(config, dec, setup["table"], base + len(extra))
    load_student_weights(_backbone(config, dec, adapter, setup["decoder"]), setup["dir_new"])
    adapter.set_extra_ctrl_ids(extra)
    dir_rt = setup["tmp"] / "round"
    save_student(dir_rt, _backbone(config, dec, adapter, setup["decoder"]), teacher_checkpoint="/t", gemma_checkpoint="/g", level=1, step=0, seed=0)
    meta = read_meta(dir_rt)
    assert meta["input_v2"]["extra_ctrl_ids"] == extra
    assert meta["input_v2"]["num_ctrl"] == base  # 表的个数，不含 extra（否则装载时会加两次）
    again = _adapter(config, dec, setup["table"], base + len(extra))
    load_student_weights(_backbone(config, dec, again, setup["decoder"]), dir_rt)
    again.set_extra_ctrl_ids(meta["input_v2"]["extra_ctrl_ids"])
    assert torch.equal(again.ctrl_embed, adapter.ctrl_embed)
    assert torch.equal(again.ctrl_ple, adapter.ctrl_ple)
    assert again.extra_ctrl_ids == extra


def test_extra_ids_change_the_checkpoint_revision(setup):
    dir_new = setup["dir_new"]
    without = setup["tmp"] / "without"
    shutil.copytree(dir_new, without)
    meta = read_meta(without)
    meta["input_v2"].pop("extra_ctrl_ids")
    (without / "student.json").write_text(json.dumps(meta), encoding="utf-8")
    assert checkpoint_revision(dir_new) != checkpoint_revision(without)


def test_migration_writes_rows_copies_other_files_and_keeps_old_dir(setup):
    dir_new = setup["dir_new"]
    assert (dir_new / "tower_lora.safetensors").read_bytes() == b"tower"
    assert not (dir_new / "trainer.pt").exists()
    assert read_meta(dir_new)["input_v2"]["extra_ctrl_ids"] == setup["extra"]
    assert read_meta(setup["dir_old"])["input_v2"].get("extra_ctrl_ids") is None
    from safetensors import safe_open

    with safe_open(str(dir_new / WEIGHTS), framework="pt", device="cpu") as f:
        assert f.get_tensor("input_projection.ctrl_embed").shape[0] == setup["base"] + 3
        assert f.get_tensor("input_projection.ctrl_ple").shape[0] == setup["base"] + 3


def test_migration_refuses_bad_ids_and_existing_out(setup):
    config, extra = setup["config"], setup["extra"]
    old, new, tmp = setup["dir_old"], setup["dir_new"], setup["tmp"]
    sem_s = config.semantic_start_token_id
    cases = [
        (old, [extra[0], extra[0]]),  # 重复
        (old, [0]),  # 表里已经是控制 id
        (old, [config.text.vocab_size]),  # 词表外
        (old, [sem_s]),  # 语义 id：没有文本行
        (new, [extra[0]]),  # 已经加过
    ]
    for source, ids in cases:
        with pytest.raises(ValueError):
            add_ctrl_ids(source, tmp / f"bad-{len(ids)}-{ids[0]}", ids)
    with pytest.raises(ValueError):
        add_ctrl_ids(old, new, [extra[1]])  # 输出目录已存在
    assert main(["--checkpoint", str(old), "--out", str(tmp / "cli-bad"), "--ids", f"{extra[0]},{extra[0]}"]) == 2
    assert main(["--checkpoint", str(old), "--out", str(tmp / "cli-ok"), "--ids", ",".join(map(str, extra[:1]))]) == 0


def test_adapter_refuses_bad_extra_ids_directly(setup):
    config, dec, base = setup["config"], setup["dec"], setup["base"]
    adapter = _adapter(config, dec, setup["table"], base + 1)
    with pytest.raises(ValueError):
        adapter.set_extra_ctrl_ids([0])
    with pytest.raises(ValueError):
        adapter.set_extra_ctrl_ids([setup["extra"][0]] * 2)

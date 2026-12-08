"""逐字行扩展（student/char_rows.py）和逐字行模式的拆字（student/char_split.py）：真分词器，Gemma 只读用到的几行。
学生目录、表目录用临时的小号假货；真的表和 checkpoint 只读它们的 student.json 和一行表（在这台机器上有才查）。

    python -m pytest student/tests/test_char_rows.py -q --basetemp=.tmp/pytest
"""

import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from student.add_char_rows import add_char_rows, main
from student.char_rows import NUM_BYTES, ROWS_META, ROWS_WEIGHTS, CharRows, build_char_rows, gemma_rows, is_han, single_token, special_ids
from student.char_split import CharSplit, splitter_for
from student.input_v2 import TABLE_META, V2InputAdapter
from student.runtime import META, WEIGHTS, checkpoint_revision, load_student_weights, read_meta, save_student

TEACHER = Path("D:/drama3_data/models/drama-3-v2-experts-int4")
GEMMA = Path("D:/drama3_data/models/gemma-4-E2B")
TABLE = Path("D:/drama3_data/ticket11/v2-text-table-bytefix")
CHECKPOINT = Path("D:/drama3_data/tier1/checkpoints/gemma-student-tier1")
GEMMA_ONLY = "岌獒窈窕逑"  # Gemma 是单个 token、Qwen 是字节碎片
NEITHER = "丌"  # 两边都不是单个 token：UTF-8 是 E4 B8 8C
PHRASE = "岌岌可危的藏獒，窈窕淑女。"
COLUMNS = 11


@pytest.fixture(scope="module")
def tok():
    if not (TEACHER / "tokenizer.json").is_file():
        pytest.skip("teacher tokenizer not on this machine")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TEACHER / "tokenizer.json"))


@pytest.fixture(scope="module")
def gtok():
    if not (GEMMA / "model.safetensors").is_file():
        pytest.skip("Gemma checkpoint not on this machine")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(GEMMA / "tokenizer.json"))


@pytest.fixture(scope="module")
def rows(tok, gtok, tmp_path_factory):
    """小号扩展：256 个字节行加 5 个字。"""
    return build_char_rows(teacher_dir=TEACHER, gemma_dir=GEMMA, out_dir=tmp_path_factory.mktemp("rows") / "char-rows", chars=GEMMA_ONLY)


@pytest.fixture(scope="module")
def splitter(tok, rows):
    return CharSplit(tok, rows)


def _text(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    prompt = torch.zeros(len(ids), COLUMNS, dtype=torch.long)
    prompt[:, 0] = torch.tensor(ids)
    return prompt


def _audio(tok, frames, seed):
    codes = torch.randint(0, 4096, (frames, COLUMNS - 1), generator=torch.Generator().manual_seed(seed))
    return torch.cat([codes[:, :1] + tok.token_to_id("<|semantic:0|>"), codes], dim=1)


def _is_audio(tok, prompt):
    return (prompt[:, 0] >= tok.token_to_id("<|semantic:0|>")) & (prompt[:, 0] <= tok.token_to_id("<|semantic:4095|>"))


def _native(gtok, token):
    """Gemma 这个 token 的原生行，按库查表时的缩放（embed × √hidden，PLE × √ple_dim），bf16。不经过 gemma_rows。"""
    from student.gemma import load_text_config
    from student.init_projection import GEMMA_EMBED, GEMMA_PLE

    config = load_text_config(GEMMA)
    gid = gtok.token_to_id(token)
    assert gid is not None
    with safe_open(str(GEMMA / "model.safetensors"), framework="pt", device="cpu") as f:
        embed = f.get_slice(GEMMA_EMBED)[gid : gid + 1][0]
        ple = f.get_slice(GEMMA_PLE)[gid : gid + 1][0]
    embed = (embed.float() * math.sqrt(config.hidden_size)).to(torch.bfloat16)
    ple = (ple.float() * math.sqrt(config.hidden_size_per_layer_input)).to(torch.bfloat16)
    return embed, ple.reshape(config.num_hidden_layers, config.hidden_size_per_layer_input)


def _adapter(tok, rows, text_ids, num_ext=None):
    """真的 id 空间和 Gemma 维度，文本表只有 text_ids 这几行（随机）。"""
    adapter = V2InputAdapter(
        vocab_size=rows.id_base,
        num_text=len(text_ids),
        num_ctrl=1,
        semantic_start=tok.token_to_id("<|semantic:0|>"),
        semantic_end=tok.token_to_id("<|semantic:4095|>"),
        cb1_vocab=4,
        teacher_dim=4,
        gemma_hidden=rows.gemma_hidden,
        num_layers=rows.num_layers,
        ple_dim=rows.ple_dim,
        num_ext=rows.num_rows if num_ext is None else num_ext,
        dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    g = torch.Generator().manual_seed(1)
    n = len(text_ids)
    adapter.text_embed[:n].copy_(torch.randn(n, rows.gemma_hidden, generator=g))
    adapter.text_ple[:n].copy_(torch.randn(n, rows.num_layers, rows.ple_dim, generator=g))
    for k, tid in enumerate(text_ids):
        adapter.text_id_map[tid] = k
    if adapter.num_ext:
        adapter.load_char_rows(rows.directory)
    return adapter


def _forward(adapter, main_ids):
    """一行 <|im_start|>（位置 0 被换成 <bos>）加这些 id，返回这些 id 的 (embed [n, H], ple [n, L, P])。"""
    frames = torch.zeros(1, len(main_ids) + 1, 3, dtype=torch.long)
    frames[0, 1:, 0] = torch.tensor(main_ids)
    with torch.no_grad():
        embed, ple = adapter(frames)
    return embed[0, 1:], ple[0, 1:]


def test_gemma_only_characters_are_one_row_each_with_gemma_native_rows(tok, gtok, rows, splitter):
    prompt = _text(tok, "岌岌可危")
    assert len(prompt) == 6  # Qwen：两个岌各是两个字节碎片
    info = splitter.split_info(prompt)
    new = info.prompt[:, 0].tolist()
    ke, wei = tok.encode("可", add_special_tokens=False).ids[0], tok.encode("危", add_special_tokens=False).ids[0]
    ji = rows.char_ids()["岌"]
    assert new == [ji, ji, ke, wei] and info.rows == 4
    assert ji >= rows.id_base > tok.get_vocab_size(with_added_tokens=True)  # 新 id 在教师词表之外
    assert info.index.tolist() == [0, 0, 1, 1, 2, 3]  # 两个碎片行对到同一个字
    assert torch.equal(info.prompt[:, 1:], torch.zeros(4, COLUMNS - 1, dtype=torch.long))

    adapter = _adapter(tok, rows, [ke, wei])
    embed, ple = _forward(adapter, new)
    native_embed, native_ple = _native(gtok, "岌")
    for row in (0, 1):
        assert torch.equal(embed[row], native_embed.float())
        assert torch.equal(ple[row], native_ple.float())
    assert torch.equal(embed[2], adapter.text_embed[0].float())  # 可、危 还是表里的行
    assert torch.equal(ple[3], adapter.text_ple[1].float())
    other_embed, _ = _forward(adapter, [rows.char_ids()["獒"]])
    assert not torch.equal(other_embed[0], embed[0])  # 不同的字，不同的行


def test_extension_rows_use_the_scaling_of_the_tables_exact_rows(tok, gtok):
    """可 在两边都是单个 token：真表里它的行（build_offline_table 的 1 对 1 分支）等于 gemma_rows 给的行。"""
    if not (TABLE / "table.safetensors").is_file():
        pytest.skip("the V2 table is not on this machine")
    from student.add_ctrl_ids import _text_rows

    ke = tok.encode("可", add_special_tokens=False).ids[0]
    gid = single_token(gtok, "可", special_ids(gtok))
    assert gid is not None
    with safe_open(str(TABLE / "table.safetensors"), framework="pt", device="cpu") as f:
        compact = int(f.get_tensor("text_id_map")[ke])
    table_embed, table_ple = _text_rows(TABLE, [compact])
    embed, ple = gemma_rows(GEMMA, [gid])
    assert torch.equal(embed, table_embed) and torch.equal(ple, table_ple)


def test_a_character_neither_tokenizer_has_is_its_utf8_bytes_as_gemma_byte_rows(tok, gtok, rows, splitter):
    assert single_token(gtok, NEITHER, special_ids(gtok)) is None and single_token(tok, NEITHER, special_ids(tok)) is None
    info = splitter.split_info(_text(tok, NEITHER))
    new = info.prompt[:, 0].tolist()
    assert new == [rows.id_base + byte for byte in NEITHER.encode("utf-8")] and len(new) == 3
    embed, ple = _forward(_adapter(tok, rows, []), new)
    for row, byte in enumerate(NEITHER.encode("utf-8")):
        native_embed, native_ple = _native(gtok, f"<0x{byte:02X}>")
        assert torch.equal(embed[row], native_embed.float())
        assert torch.equal(ple[row], native_ple.float())
    assert len({tuple(e.tolist()) for e in embed}) == 3  # 三行各不相同，不是均值
    # 扩展里没收的字（小号扩展只有 5 个字）也走字节；四字节的字是四行
    assert splitter.split_info(_text(tok, "踌")).prompt[:, 0].tolist() == [rows.id_base + b for b in "踌".encode("utf-8")]
    assert splitter.split_info(_text(tok, "\U00020000")).rows == 4


def test_cues_tags_control_tokens_and_pinyin_stay_as_they_were(tok, splitter):
    plain = "<|im_start|>user\n<|speaker:1|>[sad, quietly]你<whisper>好</whisper>，<fast>快</fast>公<|phoneme_start|>gong1<|phoneme_end|>平 OK 3.5%。<|im_end|>\n"
    prompt = _text(tok, plain)
    info = splitter.split_info(prompt)
    assert torch.equal(info.prompt, prompt) and info.index.tolist() == list(range(len(prompt)))  # 没有多字词：一行都不变

    mixed = ("<|im_start|>user\n<|speaker:1|>[sad, quietly]你好<whisper>悄悄话岌</whisper>，<fast>快点</fast>公<|phoneme_start|>gong1<|phoneme_end|>"
             "平<|phoneme_start|>你好<|phoneme_end|>お願い。😀<|im_end|>\n<|im_start|>assistant\n<|voice|>")
    prompt = _text(tok, mixed)
    old = prompt[:, 0].tolist()
    info = splitter.split_info(prompt)
    new = info.prompt[:, 0].tolist()
    assert splitter.text(new) == splitter.text(old) == mixed
    for piece in ("[sad, quietly]", "<whisper>", "</whisper>", "<fast>", "</fast>", "gong1", "お願い", "😀"):
        ids = tok.encode(piece, add_special_tokens=False).ids
        present = [k for k in range(len(old)) if old[k : k + len(ids)] == ids]
        assert present, piece
        for k in present:  # 这几行原样搬到新网格，还连在一起
            at = info.index[k].item()
            assert new[at : at + len(ids)] == ids, piece
    for name in ("<|im_start|>", "<|im_end|>", "<|speaker:1|>", "<|phoneme_start|>", "<|phoneme_end|>", "<|voice|>"):
        tid = tok.token_to_id(name)
        assert old.count(tid) == new.count(tid) >= 1
        assert all(new[info.index[k]] == tid for k in range(len(old)) if old[k] == tid)
    hello = tok.encode("你好", add_special_tokens=False).ids
    assert len(hello) == 1
    assert old.count(hello[0]) == 2 and new.count(hello[0]) == 1  # 拼音段里的那个不拆
    start = new.index(tok.token_to_id("<|phoneme_start|>"), new.index(tok.token_to_id("<|phoneme_end|>")))
    assert new[start + 1] == hello[0]
    assert tok.encode("悄悄", add_special_tokens=False).ids[0] not in new
    assert splitter.char_rows.char_ids()["岌"] in new
    # 拆过的再拆一遍不变（扩展 id 不再动）
    again = splitter.split_info(info.prompt)
    assert torch.equal(again.prompt, info.prompt) and again.index.tolist() == list(range(info.rows))


def test_system_history_and_user_segments_split_alike_and_audio_rows_stay_tail_aligned(tok, rows, splitter):
    turn = "<|im_end|>\n<|im_start|>user\n<|speaker:0|>" + PHRASE + "<|im_end|>\n<|im_start|>assistant\n<|voice|>"
    prompt = torch.cat([
        _text(tok, "<|im_start|>system\nconvert the provided text to speech\n\n[Reference 1]\nText: <|speaker:0|>" + PHRASE + "\nSpeech: "),
        _audio(tok, 5, 0),
        _text(tok, turn),  # 历史轮
        _audio(tok, 4, 1),
        _text(tok, turn),  # 当前轮
    ])
    old = prompt[:, 0].tolist()
    info = splitter.split_info(prompt)
    new, index = info.prompt[:, 0].tolist(), info.index
    assert splitter.split(prompt)[0].equal(info.prompt) and splitter.split(prompt)[1].equal(index)  # split 的签名没变
    assert torch.equal(splitter.prompt(prompt), info.prompt)
    assert info.rows == len(new) == info.prompt.shape[0]

    ext = rows.char_ids()
    phrase = [ext[ch] if ch in ext else tok.encode(ch, add_special_tokens=False).ids[0] for ch in PHRASE]
    assert len(phrase) == len(PHRASE)  # 一个字（或标点）一行
    found = [k for k in range(len(new)) if new[k : k + len(phrase)] == phrase]
    assert len(found) == 3  # system 段、历史轮、当前轮拆出来一样
    assert splitter.text(new) == splitter.text(old)

    audio = _is_audio(tok, prompt)
    assert int(audio.sum()) == 9 and int(_is_audio(tok, info.prompt).sum()) == 9
    assert torch.equal(info.prompt[index[audio]], prompt[audio])  # 音频行整行不变，下标找得到它们
    assert torch.equal(info.prompt[_is_audio(tok, info.prompt)], prompt[audio])
    assert bool((index[1:] >= index[:-1]).all()) and index[0] == 0
    assert index[-1] == info.rows - 1 and new[-1] == old[-1] == tok.token_to_id("<|voice|>")  # 最后一个 prompt 行对最后一行
    frames = 7
    teacher_rows = info.teacher_rows(frames)
    assert teacher_rows.shape[0] == len(old) + frames
    # 生成行尾部对齐：教师第 P - 1 + t 行对学生第 P' - 1 + t 行
    assert teacher_rows[len(old) - 1 :].tolist() == list(range(info.rows - 1, info.rows + frames))

    # 旧模式在同一个 prompt 上只拆当前轮
    plain = CharSplit(tok).split_info(prompt)
    user = tok.encode("淑女", add_special_tokens=False).ids
    assert len(user) == 1 and plain.prompt[:, 0].tolist().count(user[0]) == 2 and new.count(user[0]) == 0


def _reference_split(tok, prompt):
    """加逐字行之前的 CharSplit.split（ba4de2a），照抄：只拆最后一个 user 轮，字全是单个 token 的多字中文 token 才拆。"""
    im_start, im_end = tok.token_to_id("<|im_start|>"), tok.token_to_id("<|im_end|>")
    user = tok.encode("user", add_special_tokens=False).ids[0]
    main = prompt[:, 0].tolist()
    starts = [i for i in range(len(main) - 1) if main[i] == im_start and main[i + 1] == user]
    span = None
    if starts:
        a = starts[-1] + 2
        span = (a, next((i for i in range(a, len(main)) if main[i] == im_end), len(main)))
    out, index = [], []
    for i, tid in enumerate(main):
        parts = None
        if span and span[0] <= i < span[1]:
            text = tok.decode([tid], skip_special_tokens=False)
            if len(text) >= 2 and all("\u4e00" <= ch <= "\u9fff" for ch in text):
                ids = [tok.encode(ch, add_special_tokens=False).ids for ch in text]
                if all(len(i) == 1 for i in ids):
                    parts = [i[0] for i in ids]
        if parts:
            for cid in parts:
                row = prompt[i].clone()
                row[0] = cid
                out.append(row)
        else:
            out.append(prompt[i])
        index.append(len(out) - 1)
    return torch.stack(out), torch.tensor(index, dtype=torch.long)


def _old_student_json(directory):
    """没有扩展的学生目录的 student.json：有真的 checkpoint 就抄它的，否则写一份同样字段的。"""
    directory.mkdir(parents=True)
    if (CHECKPOINT / META).is_file():
        shutil.copyfile(CHECKPOINT / META, directory / META)
    else:
        (directory / META).write_text(json.dumps({
            "format": 1, "teacher_checkpoint": str(TEACHER), "gemma_checkpoint": str(GEMMA), "level": 3, "step": 3600, "seed": 0,
            "decoder_dtype": "bfloat16", "projection_dtype": "float32", "output_input_rms": 4.8,
            "input_v2": {"table_dir": str(TABLE), "num_text": 248052, "num_ctrl": 68, "extra_ctrl_ids": [248060, 248061, 248062], "char_split": True},
            "tower_lora": {"rank": 32, "alpha": 32.0},
        }), encoding="utf-8")
    return directory


def test_a_checkpoint_without_the_extension_splits_exactly_as_before(tok, rows, tmp_path):
    meta = read_meta(_old_student_json(tmp_path / "old"))
    assert "char_rows" not in meta["input_v2"] and meta["input_v2"]["char_split"] is True
    old = splitter_for(meta["input_v2"], tok)
    assert old.char_rows is None
    assert splitter_for({k: v for k, v in meta["input_v2"].items() if k != "char_split"}, tok) is None  # 两个开关都没有：不拆
    assert splitter_for(None, tok) is None
    turn = "<|im_end|>\n<|im_start|>user\n<|speaker:0|>已经没有多少重合，" + PHRASE + NEITHER + "お願い<|im_end|>\n<|im_start|>assistant\n<|voice|>"
    prompts = [
        torch.cat([
            _text(tok, "<|im_start|>system\nconvert the provided text to speech\n\n[Reference 1]\nText: <|speaker:0|>" + PHRASE + "\nSpeech: "),
            _audio(tok, 5, 0), _text(tok, turn), _audio(tok, 4, 1), _text(tok, turn),
        ]),
        _text(tok, "<|im_start|>system\nconvert the provided text to speech<|im_end|>\n<|im_start|>user\n今天天气很好，我们去公园散散步吧。<|im_end|>\n<|im_start|>assistant\n<|voice|>"),
        _text(tok, "没有 user 轮的文本，岌岌可危"),
    ]
    for prompt in prompts:
        want, want_index = _reference_split(tok, prompt)
        got, got_index = old.split(prompt)
        assert torch.equal(got, want) and torch.equal(got_index, want_index)
        info = old.split_info(prompt)
        assert torch.equal(info.prompt, want) and torch.equal(info.index, want_index) and info.rows == want.shape[0]
        assert int(got[:, 0].max()) < rows.id_base  # 旧模式不出扩展 id
    assert len(prompts[1]) < len(old.split(prompts[1])[0])  # 确实拆了

    # 没有扩展的适配器：buffer 和以前一样大，越界的 id 和以前一样夹到词表末尾
    adapter = _adapter(tok, rows, [5, 6], num_ext=0)
    assert adapter.text_id_map.shape == adapter.ctrl_id_map.shape == (rows.id_base,)
    assert adapter.text_embed.shape[0] == 2 and adapter.text_ple.shape[0] == 2 and adapter.char_rows_path is None
    a, _ = _forward(adapter, [rows.id_base + 300])
    b, _ = _forward(adapter, [rows.id_base - 1])
    assert torch.equal(a, b)


def _student_dir(directory, table_dir):
    """小号学生目录：student.json 是旧目录那份（table_dir 指到假表），权重文件是占位的字节。"""
    _old_student_json(directory)
    meta = json.loads((directory / META).read_text(encoding="utf-8"))
    meta["input_v2"]["table_dir"] = str(table_dir)
    (directory / META).write_text(json.dumps(meta), encoding="utf-8")
    (directory / WEIGHTS).write_bytes(b"weights")
    (directory / "tower_lora.safetensors").write_bytes(b"tower")
    (directory / "trainer.pt").write_bytes(b"optimizer")
    return directory


def _table_json(directory, rows, **changes):
    directory.mkdir(parents=True)
    meta = {"vocab_size": rows.id_base, "gemma_hidden": rows.gemma_hidden, "num_layers": rows.num_layers, "ple_dim": rows.ple_dim, **changes}
    (directory / TABLE_META).write_text(json.dumps(meta), encoding="utf-8")
    return directory


def test_cli_adds_the_extension_to_a_copy_and_leaves_the_old_directory(tok, rows, tmp_path, capsys):
    old = _student_dir(tmp_path / "old", _table_json(tmp_path / "table", rows))
    before = (old / META).read_bytes()
    assert main(["--checkpoint", str(old), "--out", str(tmp_path / "new"), "--rows", str(rows.directory)]) == 0
    new = tmp_path / "new"
    assert (old / META).read_bytes() == before
    meta, old_meta = read_meta(new), read_meta(old)
    assert meta["input_v2"]["char_rows"] == str(rows.directory) and meta["input_v2"]["char_split"] is True
    assert {k: v for k, v in meta["input_v2"].items() if k != "char_rows"} == old_meta["input_v2"]
    assert {k: v for k, v in meta.items() if k != "input_v2"} == {k: v for k, v in old_meta.items() if k != "input_v2"}
    assert (new / WEIGHTS).read_bytes() == b"weights" and (new / "tower_lora.safetensors").read_bytes() == b"tower"
    assert not (new / "trainer.pt").exists()
    assert checkpoint_revision(new) != checkpoint_revision(old)  # 评测续跑不会把两种输入混在一起
    # 两个目录从同一个入口拿拆字器：新的是逐字行模式，旧的还是旧模式
    exact, plain = splitter_for(meta["input_v2"], tok), splitter_for(old_meta["input_v2"], tok)
    assert exact.char_rows.chars == rows.chars and plain.char_rows is None
    prompt = _text(tok, "<|im_start|>user\n岌岌可危<|im_end|>\n")
    assert exact.split_info(prompt).rows == len(prompt) - 2 and plain.split_info(prompt).rows == len(prompt)

    capsys.readouterr()
    assert main(["--checkpoint", str(new), "--out", str(tmp_path / "again"), "--rows", str(rows.directory)]) == 2  # 已经有扩展
    assert main(["--checkpoint", str(old), "--out", str(new), "--rows", str(rows.directory)]) == 2  # 目标已存在
    wrong = _student_dir(tmp_path / "wrong", _table_json(tmp_path / "table-wrong", rows, vocab_size=rows.id_base - 1))
    assert main(["--checkpoint", str(wrong), "--out", str(tmp_path / "wrong-new"), "--rows", str(rows.directory)]) == 2
    assert "already has char rows" in capsys.readouterr().err
    assert not (tmp_path / "again").exists() and not (tmp_path / "wrong-new").exists()


def test_the_full_extension_holds_every_han_character_only_gemma_has(tok, gtok, tmp_path):
    """CLI 在扩展目录不存在时现建的那一份（全部字）。"""
    old = _student_dir(tmp_path / "old", TABLE if (TABLE / TABLE_META).is_file() else _table_json(tmp_path / "table", CharRows(tmp_path, 252288, "", 1536, 35, 256)))
    out = add_char_rows(old, tmp_path / "new", tmp_path / "rows")
    full = CharRows.read(read_meta(out)["input_v2"]["char_rows"])
    assert full.directory == tmp_path / "rows" and (tmp_path / "rows" / ROWS_META).is_file()
    assert all(ch in full.chars for ch in "岌獒窈窕逑饽髋踌") and all(is_han(ch) for ch in full.chars)
    teacher_special, gemma_special = special_ids(tok), special_ids(gtok)
    basic = [ch for ch in full.chars if "\u4e00" <= ch <= "\u9fff"]
    assert len(basic) > 3900 and len(full.chars) >= len(basic)
    for ch in full.chars[::97] + NEITHER + "可":
        only_gemma = single_token(gtok, ch, gemma_special) is not None and single_token(tok, ch, teacher_special) is None
        assert only_gemma == (ch in full.chars)
    with safe_open(str(full.directory / ROWS_WEIGHTS), framework="pt", device="cpu") as f:
        gemma_ids = f.get_tensor("gemma_ids").tolist()
        assert f.get_slice("embed").get_shape() == [full.num_rows, 1536] and f.get_slice("ple").get_shape() == [full.num_rows, 35, 256]
        k = NUM_BYTES + full.chars.index("獒")
        embed, ple = f.get_slice("embed")[k : k + 1][0], f.get_slice("ple")[k : k + 1][0]
    assert gemma_ids[:NUM_BYTES] == [gtok.token_to_id(f"<0x{b:02X}>") for b in range(NUM_BYTES)]
    assert gemma_ids[k] == gtok.token_to_id("獒") and len(set(gemma_ids)) == full.num_rows
    native_embed, native_ple = _native(gtok, "獒")
    assert torch.equal(embed, native_embed) and torch.equal(ple, native_ple)
    splitter = CharSplit(tok, full)
    new = splitter.split_info(_text(tok, "踌躇")).prompt[:, 0].tolist()
    assert new == [full.char_ids()["踌"], tok.encode("躇", add_special_tokens=False).ids[0]]


def test_save_student_records_the_extension_and_the_weights_load_with_or_without_it(tmp_path):
    """小模型：带扩展的适配器存盘、读回，行一样；student.safetensors 里没有扩展的键，不带扩展的适配器也装得进。"""
    from student.tests.test_extra_ctrl import _backbone, _num_text, _write_table
    from student.tests.tiny import random_decoder
    from teacher.tests.test_engine import tiny_config

    config = tiny_config()
    decoder = random_decoder(0, torch.float32)
    dec = decoder.config
    table = _write_table(tmp_path / "table", config, dec)
    base = len(json.loads((table / TABLE_META).read_text(encoding="utf-8"))["ctrl_ids"])
    vocab = config.text.vocab_size
    ext_dir = tmp_path / "char-rows"
    ext_dir.mkdir()
    chars = "岌獒"
    g = torch.Generator().manual_seed(7)
    ext_embed = torch.randn(NUM_BYTES + len(chars), dec.hidden_size, generator=g)
    ext_ple = torch.randn(NUM_BYTES + len(chars), dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g)
    save_file({"embed": ext_embed, "ple": ext_ple}, str(ext_dir / ROWS_WEIGHTS))
    (ext_dir / ROWS_META).write_text(json.dumps({
        "format": 1, "id_base": vocab, "num_bytes": NUM_BYTES, "chars": chars,
        "gemma_hidden": dec.hidden_size, "num_layers": dec.num_hidden_layers, "ple_dim": dec.hidden_size_per_layer_input,
    }), encoding="utf-8")

    def adapter(num_ext):
        made = V2InputAdapter(
            vocab_size=vocab, num_text=_num_text(config), num_ctrl=base,
            semantic_start=config.semantic_start_token_id, semantic_end=config.semantic_end_token_id,
            cb1_vocab=config.audio_decoder.vocab_size, teacher_dim=config.text.hidden_size,
            gemma_hidden=dec.hidden_size, num_layers=dec.num_hidden_layers, ple_dim=dec.hidden_size_per_layer_input,
            num_ext=num_ext, dtype=torch.float32, buffer_dtype=torch.float32,
        )
        made.load_frozen_tables(table, sem_prior=torch.zeros(made.num_semantic, config.text.hidden_size),
                                cb1_prior=torch.zeros(config.audio_decoder.vocab_size, config.text.hidden_size))
        return made

    with_rows = adapter(NUM_BYTES + len(chars))
    with_rows.load_char_rows(ext_dir)
    plain = adapter(0)
    assert torch.equal(with_rows.text_id_map[:vocab], plain.text_id_map) and torch.equal(with_rows.ctrl_id_map[:vocab], plain.ctrl_id_map)
    assert torch.equal(with_rows.text_embed[: _num_text(config)], plain.text_embed)  # 表的行（两个 text_ple 分片）没有挪位置
    assert torch.equal(with_rows.text_ple[: _num_text(config)], plain.text_ple)
    with pytest.raises(ValueError):
        adapter(3).load_char_rows(ext_dir)  # 行数对不上

    saved = tmp_path / "student"
    save_student(saved, _backbone(config, dec, with_rows, decoder), teacher_checkpoint="/t", gemma_checkpoint="/g", level=1, step=0, seed=0)
    meta = read_meta(saved)
    assert meta["input_v2"]["char_rows"] == str(ext_dir)
    assert meta["input_v2"]["num_text"] == _num_text(config) and meta["input_v2"]["num_ctrl"] == base  # 表的行数，不含扩展
    without = tmp_path / "student-plain"
    save_student(without, _backbone(config, dec, plain, decoder), teacher_checkpoint="/t", gemma_checkpoint="/g", level=1, step=0, seed=0)
    assert "char_rows" not in read_meta(without)["input_v2"]

    again = adapter(CharRows.read(meta["input_v2"]["char_rows"]).num_rows)
    again.load_char_rows(meta["input_v2"]["char_rows"])
    load_student_weights(_backbone(config, dec, again, decoder), saved)
    load_student_weights(_backbone(config, dec, adapter(0), decoder), saved)  # 没有扩展的键：旧的装法也认这份权重
    text_id = next(i for i in range(6, vocab) if int(plain.text_id_map[i]) >= 0)
    ids = [vocab + 0xE4, vocab + NUM_BYTES + 1, text_id]
    embed, ple = _forward(again, ids)
    assert torch.equal(embed[0], ext_embed[0xE4]) and torch.equal(ple[1], ext_ple[NUM_BYTES + 1])
    want_embed, want_ple = _forward(with_rows, ids)
    assert torch.equal(embed, want_embed) and torch.equal(ple, want_ple)
    plain_embed, plain_ple = _forward(plain, [text_id])
    assert torch.equal(embed[2], plain_embed[0]) and torch.equal(ple[2], plain_ple[0])  # 教师 id 的行和没有扩展时一样


def test_load_model_takes_the_extension_and_the_same_directory_without_it_loads_as_before(tmp_path):
    """小号教师 + 小号 Gemma，经 load_model：带扩展的目录装出逐字行的拆字器和扩展行；去掉 char_rows 的同一份目录和以前一样。"""
    from tokenizers import Tokenizer, models

    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from student.input_v2 import _U2B
    from student.runtime import load_model
    from student.tests.runtime_fixtures import write_gemma, write_teacher
    from student.tests.test_extra_ctrl import _backbone, _num_text, _write_table
    from student.tests.tiny import random_decoder
    from teacher.load import plain_config

    teacher, gemma = write_teacher(tmp_path / "teacher"), write_gemma(tmp_path / "gemma")
    # byte-level 写法的「你好」（token 的字面是它的 UTF-8 字节各映射成一个字符），和 Qwen 的词表一样
    to_piece = {byte: ch for ch, byte in _U2B.items()}
    word = "".join(to_piece[byte] for byte in "你好".encode("utf-8"))
    names = {"[UNK]": 0, "<|im_start|>": 1, "user": 10, word: 11, "system": 20, "<|semantic:0|>": 40, "<|semantic:7|>": 47, "<|im_end|>": 63}
    Tokenizer(models.WordLevel(vocab=names, unk_token="[UNK]")).save(str(teacher / "tokenizer.json"))
    config = FishOmniConfig.from_dict(plain_config(json.loads((teacher / "config.json").read_text(encoding="utf-8"))))
    vocab = config.text.vocab_size
    decoder = random_decoder(0, torch.float32)
    dec = decoder.config
    table = _write_table(tmp_path / "table", config, dec)
    base = len(json.loads((table / TABLE_META).read_text(encoding="utf-8"))["ctrl_ids"])
    ext_dir = tmp_path / "char-rows"
    ext_dir.mkdir()
    g = torch.Generator().manual_seed(11)
    ext_embed = torch.randn(NUM_BYTES + 1, dec.hidden_size, generator=g)
    ext_ple = torch.randn(NUM_BYTES + 1, dec.num_hidden_layers, dec.hidden_size_per_layer_input, generator=g)
    save_file({"embed": ext_embed, "ple": ext_ple}, str(ext_dir / ROWS_WEIGHTS))
    (ext_dir / ROWS_META).write_text(json.dumps({
        "format": 1, "id_base": vocab, "num_bytes": NUM_BYTES, "chars": "你",
        "gemma_hidden": dec.hidden_size, "num_layers": dec.num_hidden_layers, "ple_dim": dec.hidden_size_per_layer_input,
    }), encoding="utf-8")
    adapter = V2InputAdapter(
        vocab_size=vocab, num_text=_num_text(config), num_ctrl=base,
        semantic_start=config.semantic_start_token_id, semantic_end=config.semantic_end_token_id,
        cb1_vocab=config.audio_decoder.vocab_size, teacher_dim=config.text.hidden_size,
        gemma_hidden=dec.hidden_size, num_layers=dec.num_hidden_layers, ple_dim=dec.hidden_size_per_layer_input,
        num_ext=NUM_BYTES + 1, dtype=torch.float32, buffer_dtype=torch.float32,
    )
    adapter.load_frozen_tables(table, sem_prior=torch.zeros(adapter.num_semantic, config.text.hidden_size),
                               cb1_prior=torch.zeros(config.audio_decoder.vocab_size, config.text.hidden_size))
    adapter.load_char_rows(ext_dir)
    with_rows = tmp_path / "student"
    save_student(with_rows, _backbone(config, dec, adapter, decoder), teacher_checkpoint=str(teacher), gemma_checkpoint=str(gemma), level=1, step=0, seed=0)
    without = tmp_path / "student-plain"
    shutil.copytree(with_rows, without)
    meta = json.loads((without / META).read_text(encoding="utf-8"))
    assert meta["input_v2"].pop("char_rows") == str(ext_dir) and "char_split" not in meta["input_v2"]
    (without / META).write_text(json.dumps(meta), encoding="utf-8")

    model, _ = load_model(with_rows, "cpu")
    plain, _ = load_model(without, "cpu")
    loaded, loaded_plain = model.backbone.input_projection, plain.backbone.input_projection
    assert loaded.num_ext == NUM_BYTES + 1 and loaded.char_rows_path == str(ext_dir) and loaded.char_split is True
    assert loaded_plain.num_ext == 0 and loaded_plain.char_rows_path is None and loaded_plain.char_split is False
    assert loaded_plain.text_id_map.shape == (vocab,) and loaded_plain.text_embed.shape[0] == _num_text(config)
    assert getattr(plain, "prompt_transform", None) is None  # 没有 char_rows、没有 char_split：不拆，和以前一样

    # system 段和 user 轮各一个「你好」：带扩展的两处都拆（你 -> 扩展的字行，好 -> 三个字节行）
    prompt = torch.zeros(8, 1 + config.audio_decoder.num_codebooks, dtype=torch.long)
    prompt[:, 0] = torch.tensor([1, 20, 11, 63, 1, 10, 11, 63])
    split = model.prompt_transform(prompt)
    piece = [vocab + NUM_BYTES] + [vocab + byte for byte in "好".encode("utf-8")]
    assert split[:, 0].tolist() == [1, 20, *piece, 63, 1, 10, *piece, 63]

    def hidden(student, rows):
        frames = student.audio_decoder.embed_backbone(rows, student.backbone.embed(rows[:, 0]))
        with torch.no_grad():
            return student.backbone.projected_hidden(frames[None])[0]

    out = hidden(model, split)  # 词表之外的 id 走完适配器和 decoder
    assert out.shape[0] == len(split) and bool(torch.isfinite(out).all())
    embed, ple = _forward(loaded, piece)
    assert torch.equal(embed[0], ext_embed[NUM_BYTES]) and torch.equal(ple[1], ext_ple["好".encode("utf-8")[0]])
    assert torch.equal(hidden(model, prompt), hidden(plain, prompt))  # 教师的 id：有没有扩展，输出一样

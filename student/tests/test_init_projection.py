"""输入投影初始化（student/init_projection.py）的测试：小 tokenizer、小嵌入表，不读真权重。"""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from student.gemma import LM_PREFIX
from student.init_projection import DEFAULT_RIDGE, init_from, main, pair_tokens
from student.runtime import checkpoint_revision, load_student_weights, read_meta, save_student
from student.tests.tiny import gemma_backbone, gemma_config, teacher_text_config

TEACHER_EMBED = "model.language_model.embed_tokens.weight"
GEMMA_EMBED = LM_PREFIX + "embed_tokens.weight"
GEMMA_PLE = LM_PREFIX + "embed_tokens_per_layer.weight"
WORDS = 600  # 字串数（另有 [UNK]）：多于输入宽度 256，拟合才可辨认
TEACHER_DIM = teacher_text_config().hidden_size  # 256
GEMMA = gemma_config()  # hidden 32，每层 PLE 8，6 层
PLE_DIM = GEMMA.num_hidden_layers * GEMMA.hidden_size_per_layer_input  # 48


def _tokenizers() -> tuple[Tokenizer, Tokenizer]:
    """教师和 Gemma 两个小 tokenizer，id 故意对不上，配对必须按字串。
    教师：[UNK]0 a1 b2 "c d"3 zz4 替换字符5 <|eos|>6，另有特殊 token <|im_end|>7。
    Gemma：[UNK]0 b1 a2 替换字符3 c4 d5 <|im_end|>6，另有特殊 token <|eos|>7；按空白切词。
    """
    teacher = Tokenizer(
        models.WordLevel(
            vocab={"[UNK]": 0, "a": 1, "b": 2, "c d": 3, "zz": 4, "�": 5, "<|eos|>": 6}, unk_token="[UNK]"
        )
    )
    teacher.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    gemma = Tokenizer(
        models.WordLevel(
            vocab={"[UNK]": 0, "b": 1, "a": 2, "�": 3, "c": 4, "d": 5, "<|im_end|>": 6}, unk_token="[UNK]"
        )
    )
    gemma.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    gemma.add_special_tokens([AddedToken("<|eos|>", special=True)])
    return teacher, gemma


def test_pairs_match_by_string_and_drop_multi_token_one_sided_replacement_and_special():
    teacher, gemma = _tokenizers()
    pairs = pair_tokens(teacher, gemma)
    assert (1, 2) in pairs  # "a"：按字串配对，不按 id
    assert (2, 1) in pairs  # "b"
    # 3 多 token；4 只有教师有；5 含替换字符；6 Gemma 侧是特殊 token；7 教师侧是特殊 token
    assert {t for t, _ in pairs}.isdisjoint({3, 4, 5, 6, 7})


def test_semantic_range_is_dropped_on_the_teacher_side():
    teacher, gemma = _tokenizers()
    pairs = pair_tokens(teacher, gemma, semantic=range(1, 2))
    assert (1, 2) not in pairs
    assert (2, 1) in pairs


def _teacher_embed() -> torch.Tensor:
    gen = torch.Generator().manual_seed(11)
    return torch.randn(WORDS + 1, TEACHER_DIM, generator=gen)  # 第 0 行是 [UNK]


def _truth():
    """教师 embed 到库实际用的值（已乘 √scale）的真映射：to_embed 的 (A, b)，to_ple 的 (C, d)。"""
    gen = torch.Generator().manual_seed(12)
    A = torch.randn(TEACHER_DIM, GEMMA.hidden_size, generator=gen) * 0.05
    b = torch.randn(GEMMA.hidden_size, generator=gen)
    C = torch.randn(TEACHER_DIM, PLE_DIM, generator=gen) * 0.05
    d = torch.randn(PLE_DIM, generator=gen)
    return A, b, C, d


def _write_checkpoints(directory: Path) -> tuple[Path, Path]:
    """小教师和小 Gemma：同一批字串，Gemma 的 id 打乱。Gemma 的两张表按库的约定存成「真值 / √scale」，
    库查表时再乘回来，得到的正是真映射。"""
    teacher_dir, gemma_dir = directory / "teacher", directory / "gemma"
    teacher_dir.mkdir(parents=True)
    gemma_dir.mkdir()
    perm = torch.randperm(WORDS, generator=torch.Generator().manual_seed(13)).tolist()
    gemma_of = torch.tensor([0] + [1 + p for p in perm])  # 教师 id -> Gemma id
    teacher_vocab = {"[UNK]": 0, **{f"w{i}": 1 + i for i in range(WORDS)}}
    gemma_vocab = {"[UNK]": 0, **{f"w{i}": 1 + p for i, p in enumerate(perm)}}

    embed = _teacher_embed()
    A, b, C, d = _truth()
    table_embed = torch.empty(WORDS + 1, GEMMA.hidden_size)
    table_embed[gemma_of] = (embed @ A + b) / math.sqrt(GEMMA.hidden_size)
    table_ple = torch.empty(WORDS + 1, PLE_DIM)
    table_ple[gemma_of] = (embed @ C + d) / math.sqrt(GEMMA.hidden_size_per_layer_input)

    save_file({TEACHER_EMBED: embed}, str(teacher_dir / "model.safetensors"), metadata={"format": "pt"})
    (teacher_dir / "config.json").write_text(
        json.dumps({"semantic_start_token_id": 10**6, "semantic_end_token_id": 10**6 + 1}), encoding="utf-8"
    )
    Tokenizer(models.WordLevel(vocab=teacher_vocab, unk_token="[UNK]")).save(str(teacher_dir / "tokenizer.json"))

    save_file(
        {GEMMA_EMBED: table_embed, GEMMA_PLE: table_ple},
        str(gemma_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    (gemma_dir / "config.json").write_text(json.dumps({"text_config": GEMMA.to_dict()}), encoding="utf-8")
    gemma_tok = Tokenizer(models.WordLevel(vocab=gemma_vocab, unk_token="[UNK]"))
    gemma_tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    gemma_tok.save(str(gemma_dir / "tokenizer.json"))
    return teacher_dir, gemma_dir


def _source(directory: Path, teacher_dir: Path, gemma_dir: Path) -> Path:
    """源学生目录：随机的两个投影（output_projection 要原样照抄）。"""
    return save_student(
        directory / "src",
        gemma_backbone(0),
        teacher_checkpoint=teacher_dir,
        gemma_checkpoint=gemma_dir,
        level=0,
        step=0,
        seed=0,
    )


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_fit_recovers_the_linear_map_including_the_library_scales(tmp_path):
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    report = init_from(src, tmp_path / "out", ridge=1e-6)
    assert report["pairs"] == WORDS + 1
    assert report["fit_pairs"] + report["held_out_pairs"] == report["pairs"]  # 留出的配对不参与拟合
    assert report["to_embed"]["relative_error"] < 1e-3
    assert report["to_ple"]["relative_error"] < 1e-3
    for name in ("to_embed", "to_ple"):  # 拟合要明显好过“只猜均值”
        assert report[name]["mean_only_relative_error"] > 10 * report[name]["relative_error"]

    backbone = gemma_backbone(1)
    load_student_weights(backbone, tmp_path / "out")
    embed = _teacher_embed()
    A, b, C, d = _truth()
    with torch.no_grad():
        got_embed, got_ple = backbone.input_projection(embed)
    # 比的是绝对值：余弦不管尺度，漏乘 √hidden 或 √ple_dim 时只有这里会变红
    assert _rel(got_embed, embed @ A + b) < 1e-3
    assert _rel(got_ple.reshape(WORDS + 1, PLE_DIM), embed @ C + d) < 1e-3


def test_written_directory_keeps_output_projection_and_meta_and_changes_revision(tmp_path):
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    out = tmp_path / "out"
    init_from(src, out, ridge=1e-6)

    meta_src, meta_out = read_meta(src), read_meta(out)
    assert meta_out["teacher_checkpoint"] == meta_src["teacher_checkpoint"]
    assert meta_out["gemma_checkpoint"] == meta_src["gemma_checkpoint"]
    assert (meta_out["level"], meta_out["step"], meta_out["seed"]) == (0, 0, 0)
    assert checkpoint_revision(out) != checkpoint_revision(src)

    with safe_open(str(src / "student.safetensors"), framework="pt") as f_src:
        with safe_open(str(out / "student.safetensors"), framework="pt") as f_out:
            for key in f_src.keys():
                if key.startswith("output_projection."):
                    assert torch.equal(f_src.get_tensor(key), f_out.get_tensor(key))  # 逐位相同

    # 投影前向 = 教师 embed 经写出的映射（文件里的权重）
    backbone = gemma_backbone(1)
    load_student_weights(backbone, out)
    embed = _teacher_embed()
    with safe_open(str(out / "student.safetensors"), framework="pt") as f:
        w_e, b_e = f.get_tensor("input_projection.to_embed.weight"), f.get_tensor("input_projection.to_embed.bias")
        w_p, b_p = f.get_tensor("input_projection.to_ple.weight"), f.get_tensor("input_projection.to_ple.bias")
    with torch.no_grad():
        got_embed, got_ple = backbone.input_projection(embed)
    assert torch.allclose(got_embed, embed @ w_e.T + b_e, atol=1e-5)
    assert torch.allclose(got_ple.reshape(WORDS + 1, PLE_DIM), embed @ w_p.T + b_p, atol=1e-5)


def test_init_carries_the_source_output_input_rms_along_with_its_output_projection(tmp_path):
    """output_projection 原样照抄，它的权重是在源的缩放后的输入上的：源的 rms 要跟着带到新目录，否则新目录装起来就错了。"""
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    (src / "student.json").write_text(
        json.dumps({**read_meta(src), "output_input_rms": 8.0}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    init_from(src, tmp_path / "out", ridge=1e-6)
    assert read_meta(tmp_path / "out")["output_input_rms"] == 8.0
    before = load_file(str(src / "student.safetensors"))
    after = load_file(str(tmp_path / "out" / "student.safetensors"))
    assert torch.equal(after["output_projection.weight"], before["output_projection.weight"])


def test_old_format_source_defaults_projection_to_bfloat16_and_flags_override(tmp_path):
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    meta = read_meta(src)
    for key in ("decoder_dtype", "projection_dtype"):  # 旧格式没有精度字段
        meta.pop(key)
    (src / "student.json").write_text(json.dumps(meta), encoding="utf-8")

    init_from(src, tmp_path / "plain", ridge=1e-6)
    plain = read_meta(tmp_path / "plain")
    assert (plain["decoder_dtype"], plain["projection_dtype"]) == ("bfloat16", "bfloat16")
    with safe_open(str(tmp_path / "plain" / "student.safetensors"), framework="pt") as f:
        assert f.get_tensor("input_projection.to_embed.weight").dtype == torch.bfloat16

    init_from(src, tmp_path / "fp32", ridge=1e-6, decoder_dtype="bfloat16", projection_dtype="float32")
    flagged = read_meta(tmp_path / "fp32")
    assert (flagged["decoder_dtype"], flagged["projection_dtype"]) == ("bfloat16", "float32")
    with safe_open(str(tmp_path / "fp32" / "student.safetensors"), framework="pt") as f:
        assert f.get_tensor("input_projection.to_ple.weight").dtype == torch.float32


def test_cli_writes_the_directory_and_prints_the_report(tmp_path, capsys):
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    out = tmp_path / "cli"
    args = ["--from", str(src), "--out", str(out), "--decoder-dtype", "bfloat16", "--projection-dtype", "float32"]
    assert main(args) == 0
    report = json.loads((out / "init_report.json").read_text(encoding="utf-8"))
    assert report["ridge"] == DEFAULT_RIDGE
    meta = read_meta(out)
    assert (meta["decoder_dtype"], meta["projection_dtype"]) == ("bfloat16", "float32")
    assert json.loads(capsys.readouterr().out)["pairs"] == WORDS + 1


def test_the_cli_procrustes_method_writes_a_scaled_rotation_for_both_input_maps(tmp_path):
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    out = tmp_path / "cli"
    args = ["--from", str(src), "--out", str(out), "--projection-dtype", "float32", "--method", "procrustes"]
    assert main(args) == 0
    assert json.loads((out / "init_report.json").read_text(encoding="utf-8"))["method"] == "procrustes"
    tensors = load_file(str(out / "student.safetensors"))
    for name in ("to_embed", "to_ple"):  # 这里两个输出维度都小于教师宽度 256：行正交，各行同一个长度
        weight = tensors[f"input_projection.{name}.weight"].double()
        gram = weight @ weight.T
        scale = float(gram.diagonal().mean())
        torch.testing.assert_close(gram, scale * torch.eye(len(gram), dtype=gram.dtype), rtol=0, atol=1e-4 * scale)


def test_a_source_with_lora_is_refused_before_anything_is_written(tmp_path, capsys):
    """写出的目录只有两个投影，来源的 LoRA 会丢掉：带 LoRA 的来源直接拒绝，什么都不写。"""
    teacher_dir, gemma_dir = _write_checkpoints(tmp_path)
    src = _source(tmp_path, teacher_dir, gemma_dir)
    meta = read_meta(src)
    (src / "student.json").write_text(
        json.dumps({**meta, "lora": {"rank": 2, "alpha": 2.0, "layers": [1]}}, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="LoRA"):
        init_from(src, tmp_path / "out", ridge=1e-6)
    assert main(["--from", str(src), "--out", str(tmp_path / "out")]) == 2
    assert "LoRA" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()

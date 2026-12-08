"""第 2 级（投影 + LoRA）的命令行（student/train.py）：从第 1 级学生目录起、停下、续训；换 LoRA 参数续训被拒；
新 RUN_DIR 从带 LoRA 的 checkpoint 起时沿用它的 LoRA；不合法的 LoRA 参数退出码 2 且什么都不写。

夹具和命令行参数从 test_train.py 借（它的 cli_args 是六步能跑完的小参数）。
"""

import json
from types import SimpleNamespace

import pytest
import torch

from student.lora import is_lora_key
from student.runtime import load_engine, read_meta
from student.tests.runtime_fixtures import FakeCodec
from student.tests.test_train import (  # noqa: F401  （夹具，pytest 按名字找）
    bf16_teacher,
    cli_args,
    fake_codebooks,
    init_dir,
    projections_of,
    read_lines,
    roots,
    snapshot,
    targets,
)
from student.train import _lora_config, main

LORA = ["--lora-rank", "4", "--lora-layers", "1-4"]  # tiny Gemma 只有 6 层：1–4 是中段
LORA_CONFIG = {"rank": 4, "alpha": 4.0, "layers": [1, 2, 3, 4]}


def test_a_level_1_student_takes_lora_stops_resumes_without_lora_arguments_and_matches_one_run(
    targets, init_dir, tmp_path, monkeypatch
):
    one = tmp_path / "one"
    assert main(cli_args(targets, init_dir, one, 6, *LORA)) == 0
    split = tmp_path / "split"
    assert main(cli_args(targets, init_dir, split, 6, *LORA, "--stop-after-step", "3")) == 0
    checkpoint = split / "checkpoints" / "step-000003"
    assert read_meta(checkpoint)["level"] == 2 and read_meta(checkpoint)["lora"] == LORA_CONFIG
    assert main(cli_args(targets, init_dir, split, 6)) == 0  # 续训不给 LoRA 参数：沿用运行里的配置
    assert [row["step"] for row in read_lines(split / "log.jsonl")] == [1, 2, 3, 4, 5, 6]
    want, got = projections_of(one, 6), projections_of(split, 6)
    assert want.keys() == got.keys() and any(is_lora_key(name) for name in want)
    assert all(torch.equal(got[name], want[name]) for name in want)  # 含 LoRA 的键，逐位相同
    assert json.loads((split / "run.json").read_text(encoding="utf-8"))["lora"] == LORA_CONFIG
    # 推理引擎（教师服务的 --engine 路径）也要能装这个 checkpoint，并报出第 2 级
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")  # load_engine 会写这个变量：monkeypatch 负责恢复
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())
    info = load_engine(split / "checkpoints" / "step-000006", "cpu").info()
    assert info["level"] == 2 and info["step"] == 6


@pytest.mark.parametrize(
    "change",
    [["--lora-rank", "8"], ["--lora-layers", "2-5"], ["--lora-alpha", "8"]],
    ids=["rank", "layers", "alpha"],
)
def test_resuming_a_lora_run_with_other_lora_settings_is_refused_and_leaves_its_files_as_they_were(
    targets, init_dir, tmp_path, capsys, change
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, *LORA, "--stop-after-step", "3")) == 0
    before, log_before = snapshot(run / "checkpoints"), (run / "log.jsonl").read_bytes()
    assert main(cli_args(targets, init_dir, run, 6, *change)) == 2
    assert "LoRA" in capsys.readouterr().err
    assert snapshot(run / "checkpoints") == before
    assert (run / "log.jsonl").read_bytes() == log_before


def test_a_level_1_run_cannot_be_resumed_with_lora(targets, init_dir, tmp_path, capsys):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    before = snapshot(run / "checkpoints")
    assert main(cli_args(targets, init_dir, run, 6, *LORA)) == 2
    assert "lora" in capsys.readouterr().err
    assert snapshot(run / "checkpoints") == before


def test_a_new_run_from_a_lora_checkpoint_keeps_its_lora_weights_when_no_lora_argument_is_given(targets, init_dir, tmp_path):
    first = tmp_path / "first"
    assert main(cli_args(targets, init_dir, first, 3, *LORA)) == 0
    second = tmp_path / "second"
    # 学习率极小：一步之后 LoRA 的值不再有可见的变化。新 RUN_DIR 存下的 LoRA 应等于 checkpoint 的；
    # 如果被重新初始化，B 会是零，对不上。
    assert main(cli_args(targets, first / "checkpoints" / "step-000003", second, 1, "--warmup", "0", "--lr", "1e-12")) == 0
    want, got = projections_of(first, 3), projections_of(second, 1)
    lora_names = [name for name in want if is_lora_key(name)]
    assert any(name.endswith("lora_B") and float(want[name].abs().max()) > 1e-4 for name in lora_names)  # checkpoint 的 B 训过
    assert all(torch.allclose(got[name], want[name], rtol=0, atol=1e-8) for name in lora_names)
    assert read_meta(second / "checkpoints" / "step-000001")["lora"] == LORA_CONFIG


def test_a_new_run_from_a_lora_checkpoint_refuses_other_lora_settings_and_writes_nothing(targets, init_dir, tmp_path, capsys):
    first = tmp_path / "first"
    assert main(cli_args(targets, init_dir, first, 3, *LORA)) == 0
    second = tmp_path / "second"
    assert main(cli_args(targets, first / "checkpoints" / "step-000003", second, 3, "--lora-rank", "8")) == 2
    assert "LoRA" in capsys.readouterr().err
    assert not second.exists()


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--lora-layers", "1-4"], "--lora-rank"),
        (["--lora-alpha", "8"], "--lora-rank"),
        (["--lora-rank", "4", "--lora-layers", "4-1"], "A <= B"),
        (["--lora-rank", "4", "--lora-layers", "1"], "A-B"),
        (["--lora-rank", "0", "--lora-layers", "1-2"], "at least 1"),
        (["--lora-rank", "4", "--lora-layers", "1-9"], "out of range"),
        (["--lora-rank", "4", "--lora-layers", "1-4", "--lora-alpha", "0"], "alpha"),
        (["--lora-rank", "4", "--lora-layers", "1-4", "--lora-alpha", "nan"], "alpha"),
    ],
    ids=[
        "layers-without-rank", "alpha-without-rank", "reversed-range", "no-dash", "rank-zero", "past-the-last-layer",
        "alpha-zero", "alpha-nan",
    ],
)
def test_a_bad_lora_setting_exits_2_and_writes_nothing(targets, init_dir, tmp_path, capsys, extra, message):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, *extra)) == 2
    assert not run.exists()
    assert message in capsys.readouterr().err


def test_adding_lora_leaves_the_starting_student_as_it_was(targets, init_dir, tmp_path):
    """同一个起点，带和不带 LoRA 的两次运行，训练前的 val 指标一模一样：起点的权重原样接过来了。"""
    plain, lora = tmp_path / "plain", tmp_path / "lora"
    assert main(cli_args(targets, init_dir, plain, 6, "--stop-after-step", "1")) == 0
    assert main(cli_args(targets, init_dir, lora, 6, *LORA, "--stop-after-step", "1")) == 0
    before_training = read_lines(plain / "eval.jsonl")[0]
    assert before_training["step"] == 0
    assert read_lines(lora / "eval.jsonl")[0] == before_training


def test_lora_rank_alone_means_the_middle_third_of_the_35_gemma_layers_and_alpha_equal_to_rank():
    args = SimpleNamespace(lora_rank=16, lora_layers=None, lora_alpha=None, lora_targets=None)
    assert _lora_config(args, None) == {"rank": 16, "alpha": 16.0, "layers": list(range(12, 24))}


def test_a_level_1_run_whose_fingerprint_predates_the_lora_key_still_resumes(targets, init_dir, tmp_path):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    state_path = run / "checkpoints" / "step-000003" / "trainer.pt"
    state = torch.load(state_path, map_location="cpu")
    del state["extra"]["config"]["lora"]  # 以前存的运行，指纹里没有这一项
    torch.save(state, state_path)
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1, 2, 3, 4, 5, 6]

"""第 1 级训练的命令行（student/train.py），以及训练器的两处小改（非有限检查、随机数状态）。

训练器的两处测试放在这里（工单只列了这个测试文件），夹具和辅助函数从 test_trainer.py 借。
CLI 测试用 load_model 装出来的学生（教师部件和 decoder 是 bf16，与 GPU 上一致），
07 格式的 target 用同一个假教师的 bf16 forward 写出（只存 prompt、codes、hidden、main_logits，同 07 的 codebooks=False）。
"""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import matplotlib.axes
import pytest
import torch
from safetensors.torch import load_file, save_file

from student import data as data_module
from student.baselines import trivial_baseline
from student.data import TargetSet, pick_by_id
from student.runtime import init_student, load_engine
from student.tests.runtime_fixtures import FakeCodec, write_gemma, write_teacher
from student.tests.test_trainer import build_student, cfg, make_codes, make_samples, meta_of, projection_params
from student.tests.tiny import make_prompt
from student.train import _main_ids, main
from student.trainer import Level1Trainer, NonFiniteError
from teacher import gpu_lock, identity
from teacher.load import load_teacher
from teacher.teacher_forced import forward_targets

ROOT = Path(__file__).resolve().parents[2]
# 假教师的码本数是 4，07 的 CODEBOOKS 写死 10：测试里把 student.data 的 CODEBOOKS 改成 4（只在本模块内）
FAKE_CODEBOOKS = 4
VAL_PERCENT = 25  # 按 id 的哈希：s0 落在 val，s1..s5 在 train（student.data.is_val）
SAMPLES = [  # (id, 文本, 帧数)
    ("s0", "你好", 4),
    ("s1", "今天天气很好，我们去公园散散步吧。", 6),
    ("s2", "好", 3),
    ("s3", "夜深了，窗外的风慢慢停下来。", 5),
    ("s4", "我们明天见", 4),
    ("s5", "再见", 3),
]
EXTRA = [("s6", "新的一句", 4)]  # 只用来测「多加一条 target」：s6 落在 train


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    return SimpleNamespace(teacher=write_teacher(root / "teacher"), gemma=write_gemma(root / "gemma"), root=root)


@pytest.fixture(scope="module")
def fake_codebooks():
    patch = pytest.MonkeyPatch()
    patch.setattr(data_module, "CODEBOOKS", FAKE_CODEBOOKS)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def bf16_teacher(roots):
    return load_teacher(roots.teacher, "cpu", torch.bfloat16)


@pytest.fixture(scope="module")
def init_dir(roots):
    # 默认精度：bf16 的 decoder 与教师部件，fp32 的投影（与 GPU 上的配置相同）
    return init_student(roots.root / "init", teacher_checkpoint=roots.teacher, gemma_checkpoint=roots.gemma, seed=0)


def write_targets(directory, teacher, teacher_dir, samples, poison=()):
    """07 格式的一个 OUT_DIR：meta.json、manifest.jsonl、targets/<id>.safetensors。poison 里的 id 的 hidden 写成 NaN。"""
    (directory / "targets").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (sample_id, text, frames) in enumerate(samples):
        prompt = make_prompt(teacher.config, text, seed=index)
        codes = make_codes(teacher, frames, seed=index)
        out = forward_targets(teacher, prompt, codes, codebooks=False)
        hidden = torch.full_like(out.hidden, float("nan")) if sample_id in poison else out.hidden
        path = directory / "targets" / f"{sample_id}.safetensors"
        save_file(
            {
                "prompt": prompt.contiguous(),
                "codes": codes.to(torch.int16).contiguous(),
                "hidden": hidden.contiguous(),
                "main_logits": out.main_logits.contiguous(),
            },
            str(path),
        )
        rows.append(
            {
                "id": sample_id,
                "file": f"targets/{sample_id}.safetensors",
                "rows_prompt": int(prompt.shape[0]),
                "frames": frames,
                "finish_reason": "eos",
                "ability": "voice_cloning",
                "ref_source": "zh",
                "bytes": path.stat().st_size,
            }
        )
    (directory / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    meta = {
        "format_version": 1,
        "main_ids": out.main_ids.tolist(),
        "teacher": {"checkpoint": str(teacher_dir), "checkpoint_revision": None, "fish_speech_commit": None},
        "chunk": 2048,
    }
    (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def targets(roots, bf16_teacher, fake_codebooks):
    return write_targets(roots.root / "targets", bf16_teacher, roots.teacher, SAMPLES)


@pytest.fixture(scope="module")
def extra_targets(roots, bf16_teacher, fake_codebooks):
    return write_targets(roots.root / "extra", bf16_teacher, roots.teacher, EXTRA)


def cli_args(targets, init, out, steps, *extra):
    """六步能跑完的小参数。一条样本约 230–250 行：micro-batch 500 行装两条，一步 600 行约两个 micro-batch；
    5 条 train 每个 epoch 约 3 个批，6 步跨过 epoch 边界。warmup 2，每 3 步 eval 和存盘。
    targets 可以是一个目录或一个目录的列表；后面的 extra 覆盖前面的同名参数。"""
    dirs = targets if isinstance(targets, list) else [targets]
    return [
        "--targets", *[str(path) for path in dirs], "--init", str(init), "--out", str(out), "--steps", str(steps),
        "--micro-batch-rows", "500", "--step-rows", "600", "--max-rows", "4096",
        "--val-percent", str(VAL_PERCENT), "--val-max", "128", "--eval-every", "3", "--save-every", "3", "--keep", "3",
        "--lr", "0.01", "--warmup", "2", "--seed", "0", "--device", "cpu", *extra,
    ]


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def snapshot(directory):
    """目录里每个文件的相对路径 -> 字节内容：比较 checkpoint 是否原样。"""
    if not directory.exists():
        return {}
    return {path.relative_to(directory).as_posix(): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def projections_of(run, step):
    return load_file(str(run / "checkpoints" / f"step-{step:06d}" / "student.safetensors"))


# ---- 训练器的两处小改 ----


def test_a_step_whose_loss_is_not_finite_raises_before_the_optimizer_moves_the_weights(roots):
    teacher = load_teacher(roots.teacher, "cpu", torch.float32)
    samples = make_samples(teacher)
    poisoned = dataclasses.replace(samples[0], hidden=torch.full_like(samples[0].hidden, float("nan")))
    model = build_student(teacher)
    trainer = Level1Trainer(model, cfg(), meta_of(roots))
    before = {name: param.detach().clone() for name, param in projection_params(model)}
    with pytest.raises(NonFiniteError):
        trainer.step([[poisoned], [samples[1]]])
    assert trainer.step_count == 0 and trainer.scheduler.last_epoch == 0  # 步数和学习率调度都没前进
    current = dict(model.named_parameters())
    assert all(torch.equal(current[name], value) for name, value in before.items())


def test_loading_a_checkpoint_puts_back_the_random_state_the_save_had(roots, tmp_path):
    teacher = load_teacher(roots.teacher, "cpu", torch.float32)
    samples = make_samples(teacher)
    trainer = Level1Trainer(build_student(teacher), cfg(total_steps=20), meta_of(roots))
    trainer.step([samples])
    saved = trainer.save_checkpoint(tmp_path / "step1", {})
    expected = torch.rand(5)  # 存盘时刻之后的下一批随机数
    fresh = Level1Trainer(build_student(teacher), cfg(total_steps=20), meta_of(roots))
    torch.manual_seed(12345)  # 装回之前先把随机数状态打乱，证明下面的结果是装回来的
    torch.rand(3)
    fresh.load_checkpoint(saved)
    assert torch.equal(torch.rand(5), expected)


# ---- 命令行 ----


def test_six_steps_leave_the_run_logs_two_checkpoints_a_curve_and_a_best_the_engine_loads(
    targets, init_dir, tmp_path, monkeypatch, capsys
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert json.loads((run / "run.json").read_text(encoding="utf-8")).keys() >= {"args", "config", "data"}
    log = read_lines(run / "log.jsonl")
    assert [row["step"] for row in log] == [1, 2, 3, 4, 5, 6]
    assert all({"seconds", "rows", "peak_mem_gib"} <= row.keys() for row in log)
    evals = read_lines(run / "eval.jsonl")
    assert [row["step"] for row in evals] == [0, 3, 6]  # 第 0 步、每 eval_every 步、最后一步
    assert (run / "curves.png").stat().st_size > 0
    assert sorted(path.name for path in (run / "checkpoints").iterdir()) == ["step-000003", "step-000006"]
    assert "step 6/6" in capsys.readouterr().out
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")  # load_engine 会写这个变量：monkeypatch 负责恢复
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())
    best = min(evals, key=lambda row: row["loss"])
    info = load_engine(run / "best", "cpu").info()
    assert info["level"] == 1 and info["step"] == best["step"]


def test_stopping_after_step_3_and_running_the_same_command_to_6_gives_the_projections_of_one_run_to_6(
    targets, init_dir, tmp_path
):
    one = tmp_path / "one"
    assert main(cli_args(targets, init_dir, one, 6)) == 0
    split = tmp_path / "split"
    assert main(cli_args(targets, init_dir, split, 6, "--stop-after-step", "3")) == 0
    assert [row["step"] for row in read_lines(split / "log.jsonl")] == [1, 2, 3]
    assert sorted(path.name for path in (split / "checkpoints").iterdir()) == ["step-000003"]
    assert main(cli_args(targets, init_dir, split, 6)) == 0  # 去掉 --stop-after-step，续训到 6
    assert [row["step"] for row in read_lines(split / "log.jsonl")] == [1, 2, 3, 4, 5, 6]
    want, got = projections_of(one, 6), projections_of(split, 6)
    assert want.keys() == got.keys() and want
    assert all(torch.equal(got[name], want[name]) for name in want)  # 逐位相同
    assert [row["loss"] for row in read_lines(split / "log.jsonl")] == [row["loss"] for row in read_lines(one / "log.jsonl")]


def test_a_stop_file_stops_after_the_next_step_is_removed_and_the_next_run_goes_on(targets, init_dir, tmp_path):
    one = tmp_path / "one"
    assert main(cli_args(targets, init_dir, one, 6)) == 0
    run = tmp_path / "stopfile"
    run.mkdir()
    (run / "STOP").write_text("", encoding="utf-8")  # 启动前就放好：跑完第一步就停
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1]
    assert not (run / "STOP").exists()
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    want, got = projections_of(one, 6), projections_of(run, 6)
    assert all(torch.equal(got[name], want[name]) for name in want)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(("--lr", "0.02"), id="lr"),
        pytest.param(("--seed", "1"), id="seed"),
        pytest.param("extra-target", id="one-more-target"),
    ],
)
def test_resuming_with_a_changed_setting_is_refused_and_leaves_the_checkpoints_as_they_were(
    targets, extra_targets, init_dir, tmp_path, capsys, change
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    before = snapshot(run / "checkpoints")
    log_before = (run / "log.jsonl").read_bytes()
    if change == "extra-target":
        args = cli_args([targets, extra_targets], init_dir, run, 6)
    else:
        args = cli_args(targets, init_dir, run, 6, *change)
    assert main(args) == 2
    assert snapshot(run / "checkpoints") == before
    assert (run / "log.jsonl").read_bytes() == log_before
    err = capsys.readouterr().err
    assert "this command differs" in err and ("lr" if change == ("--lr", "0.02") else "seed" if change == ("--seed", "1") else "train") in err


def test_resuming_after_a_sample_was_added_to_the_same_directory_is_refused(
    roots, bf16_teacher, fake_codebooks, init_dir, tmp_path, capsys
):
    grown = write_targets(tmp_path / "grown", bf16_teacher, roots.teacher, SAMPLES)
    run = tmp_path / "run"
    assert main(cli_args(grown, init_dir, run, 6, "--stop-after-step", "3")) == 0
    before = snapshot(run / "checkpoints")
    write_targets(grown, bf16_teacher, roots.teacher, SAMPLES + EXTRA)  # 目录没换，train 子集变了
    capsys.readouterr()
    assert main(cli_args(grown, init_dir, run, 6)) == 2
    assert snapshot(run / "checkpoints") == before
    lines = capsys.readouterr().err.splitlines()
    assert any(line.startswith("  train:") for line in lines)
    assert not any(line.startswith("  targets:") for line in lines)


def test_the_val_subset_is_not_taken_in_id_order():
    entries = [SimpleNamespace(id=f"{ability}-{n:03d}") for ability in ("ce", "vc") for n in range(100)]
    picked = [entries[i].id.split("-")[0] for i in pick_by_id(entries, list(range(200)), 40)]
    assert len(picked) == 40 and 10 <= picked.count("vc") <= 30  # 按字典序取的话 vc 一条都没有


def test_a_non_finite_loss_exits_1_saves_nothing_and_names_the_samples(roots, bf16_teacher, fake_codebooks, init_dir, tmp_path, capsys):
    # 只毒 train 里排最后的 s5：位置没映回 TargetSet 下标的话（拿 train 内位置去读），永远读不到它
    poisoned = write_targets(tmp_path / "poisoned", bf16_teacher, roots.teacher, SAMPLES, poison={"s5"})
    run = tmp_path / "run"
    assert main(cli_args(poisoned, init_dir, run, 6)) == 1
    assert snapshot(run / "checkpoints") == {}
    assert not (run / "log.jsonl").exists() or read_lines(run / "log.jsonl") == []
    err = capsys.readouterr().err
    listed = err.split("samples in this step:")[-1].strip().split(", ")
    assert "non-finite at step" in err and "s5" in listed and set(listed) <= {"s1", "s2", "s3", "s4", "s5"}


def test_a_cpu_run_takes_no_gpu_lock(targets, init_dir, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a CPU run must not touch the GPU lock")

    monkeypatch.setattr(gpu_lock, "gpu_lock", refuse)
    assert main(cli_args(targets, init_dir, tmp_path / "run", 3)) == 0


def test_a_busy_gpu_lock_refuses_with_code_2_before_anything_is_written(targets, init_dir, tmp_path, monkeypatch, capsys):
    seen = {}

    @contextmanager
    def busy(purpose, eta_minutes, *, owner, ticket, path=None):
        seen.update(owner=owner, ticket=ticket)
        raise gpu_lock.GpuBusyError("GPU lock is held: 别的会话 / 00 / x / 2026-11-27 23:00")
        yield  # noqa: unreachable; makes this a generator context manager

    monkeypatch.setattr(gpu_lock, "gpu_lock", busy)
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 3, "--device", "cuda:0")) == 2
    assert seen == {"owner": "d3-student", "ticket": "09"}
    assert "GPU lock is held" in capsys.readouterr().err
    assert not run.exists()


def test_importing_the_cli_does_not_import_torch():
    code = "import sys, student.train; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    )
    assert result.returncode == 0 and result.stdout.strip() == "False", result.stderr


def test_a_fresh_run_without_init_is_refused(targets, tmp_path, capsys):
    run = tmp_path / "run"
    args = [a for a in cli_args(targets, "unused", run, 2) if a not in ("--init", "unused")]
    assert main(args) == 2
    assert not run.exists()
    assert "--init" in capsys.readouterr().err


def test_warmup_not_below_the_steps_is_refused(targets, init_dir, tmp_path):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 2, "--warmup", "2")) == 2
    assert not run.exists()


def test_a_val_set_that_is_empty_is_refused(targets, init_dir, tmp_path, capsys):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 3, "--val-percent", "0")) == 2
    assert "val is empty" in capsys.readouterr().err
    assert not run.exists()


def test_keep_leaves_only_the_newest_checkpoint(targets, init_dir, tmp_path):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--keep", "1")) == 0
    assert sorted(path.name for path in (run / "checkpoints").iterdir()) == ["step-000006"]


def test_a_resume_takes_a_lone_old_checkpoint_and_ignores_a_torn_tmp_one(targets, init_dir, tmp_path):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    checkpoints = run / "checkpoints"
    (checkpoints / "step-000003").rename(checkpoints / "step-000003.old")  # 目录只剩 .old：用它
    torn = checkpoints / "step-000009.tmp"  # 写了一半的 .tmp：不看
    torn.mkdir()
    (torn / "student.json").write_text("{", encoding="utf-8")
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1, 2, 3, 4, 5, 6]
    assert (checkpoints / "step-000006" / "student.json").is_file()


def test_log_lines_written_after_the_last_checkpoint_are_dropped_on_resume(targets, init_dir, tmp_path):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    last = read_lines(run / "log.jsonl")[-1]
    # 模拟：第 4、5 步的日志写了，但没有存盘就断了
    with open(run / "log.jsonl", "a", encoding="utf-8") as handle:
        for step in (4, 5):
            handle.write(json.dumps({**last, "step": step, "loss": 0.0}) + "\n")
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1, 2, 3, 4, 5, 6]
    assert [row["step"] for row in read_lines(run / "eval.jsonl")] == [0, 3, 6]


def test_ctrl_c_drops_the_step_in_progress_and_saves_nothing_of_it(targets, init_dir, tmp_path, monkeypatch, capsys):
    original = Level1Trainer.step
    calls = []

    def interrupted(self, micro_batches):
        calls.append(self.step_count)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(self, micro_batches)

    monkeypatch.setattr(Level1Trainer, "step", interrupted)
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6)) == 130
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1]
    assert not (run / "checkpoints").exists() or not any((run / "checkpoints").iterdir())
    assert "interrupted during step 2" in capsys.readouterr().err


def test_a_fresh_run_writes_the_trivial_baseline_into_run_json(
    roots, bf16_teacher, targets, init_dir, tmp_path, fake_codebooks
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 3)) == 0
    recorded = json.loads((run / "run.json").read_text(encoding="utf-8"))["trivial_baseline"]
    assert set(recorded) == {"cos", "code0", "codebook", "codebook_match"}
    # 与命令行相同的 train / val 取法（--val-max 128）、同一个语义段与码本词表：直接算应当相同，检查的是接线
    data = TargetSet([targets], _main_ids(roots.teacher), teacher_revision=identity.read_revision(roots.teacher), max_rows=4096)
    train_idx, val_all = data.split(VAL_PERCENT)
    val_idx = pick_by_id(data.entries, val_all, 128)
    config = bf16_teacher.config
    expected = trivial_baseline(
        data,
        train_idx,
        val_idx,
        semantic=range(config.semantic_start_token_id, config.semantic_end_token_id + 1),
        codebook_size=config.audio_decoder.vocab_size,
    )
    assert recorded == pytest.approx(expected)


def test_a_fresh_run_embeds_the_init_output_report_in_run_json(targets, init_dir, tmp_path):
    init = tmp_path / "init"
    shutil.copytree(init_dir, init)
    report = {"val_percent": VAL_PERCENT, "output_input_rms": 9.5, "targets": [str(targets)]}
    (init / "init_output_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert main(cli_args(targets, init, tmp_path / "run", 3)) == 0
    assert json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))["init_output_report"] == report


def test_an_init_output_fit_on_a_smaller_val_percent_warns_on_stderr_and_the_run_goes_on(
    targets, init_dir, tmp_path, capsys
):
    init = tmp_path / "init"
    shutil.copytree(init_dir, init)
    (init / "init_output_report.json").write_text(json.dumps({"val_percent": 2}), encoding="utf-8")
    assert main(cli_args(targets, init, tmp_path / "run", 3)) == 0
    assert "val_percent 2" in capsys.readouterr().err


def test_an_init_output_fit_on_the_same_val_percent_prints_no_warning(targets, init_dir, tmp_path, capsys):
    init = tmp_path / "init"
    shutil.copytree(init_dir, init)
    (init / "init_output_report.json").write_text(json.dumps({"val_percent": VAL_PERCENT}), encoding="utf-8")
    assert main(cli_args(targets, init, tmp_path / "run", 3)) == 0
    assert "val_percent" not in capsys.readouterr().err


def spy_axhline(monkeypatch):
    """记下每次画水平线的 (标签, 高度)：参照线画在 PNG 里，只能这样看到。"""
    drawn = []
    original = matplotlib.axes.Axes.axhline

    def record(self, y, *args, **kwargs):
        drawn.append((kwargs.get("label"), y))
        return original(self, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "axhline", record)
    return drawn


def test_the_curves_draw_the_trivial_baseline_as_its_own_labelled_line_beside_the_teacher_line(
    targets, init_dir, tmp_path, monkeypatch
):
    drawn = spy_axhline(monkeypatch)
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 3)) == 0
    recorded = json.loads((run / "run.json").read_text(encoding="utf-8"))["trivial_baseline"]
    plots = len(read_lines(run / "eval.jsonl"))  # 每次 eval 画一次图：第 0 步和第 3 步
    baseline = sorted(y for label, y in drawn if label == "trivial baseline")
    assert baseline == sorted([recorded["cos"], recorded["code0"], recorded["codebook"]] * plots)
    assert sum(label == "teacher reference" for label, _ in drawn) == 3 * plots


def test_a_resume_reads_the_trivial_baseline_back_from_run_json_and_does_not_recompute_it(
    targets, init_dir, tmp_path, monkeypatch
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    record_path = run / "run.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["trivial_baseline"]["cos"] = 0.123456  # 换成算不出来的值：续训若重算，画出来的就不是它
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    drawn = spy_axhline(monkeypatch)
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert 0.123456 in [y for label, y in drawn if label == "trivial baseline"]
    assert json.loads(record_path.read_text(encoding="utf-8"))["trivial_baseline"]["cos"] == 0.123456  # 不改写 run.json


def test_a_run_whose_run_json_has_no_baseline_resumes_and_draws_no_baseline_line(
    targets, init_dir, tmp_path, monkeypatch
):
    run = tmp_path / "run"
    assert main(cli_args(targets, init_dir, run, 6, "--stop-after-step", "3")) == 0
    record_path = run / "run.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    del record["trivial_baseline"]  # 加这一项之前开训的老 RUN_DIR
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    drawn = spy_axhline(monkeypatch)
    assert main(cli_args(targets, init_dir, run, 6)) == 0
    assert [row["step"] for row in read_lines(run / "log.jsonl")] == [1, 2, 3, 4, 5, 6]
    assert not any(label == "trivial baseline" for label, _ in drawn)
    assert any(label == "teacher reference" for label, _ in drawn)
    assert (run / "curves.png").stat().st_size > 0

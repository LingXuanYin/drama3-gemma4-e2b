"""输出投影的最小二乘初始化（student/init_output.py）的外部行为。

夹具：假教师和小号 Gemma 写到临时目录；源学生的 decoder 与投影都是 fp32（精确比较才有意义）。target 的 hidden 由源学生的
z 按 h = z Wᵀ + b 造出来，W、b 已知（b 含一个大分量）：拟合应当在没见过的样本上还原它。
"""

import json
import math
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from student import data as data_module
from student.data import is_val
from student.init_output import init_output, is_held_out, main
from student.inputs import training_inputs
from student.runtime import checkpoint_revision, init_student, load_engine, load_model, read_meta
from student.tests.runtime_fixtures import GEMMA_PREFIX, FakeCodec, write_gemma, write_teacher
from student.tests.tiny import DECODER_HIDDEN, make_prompt
from student.train import _main_ids
from teacher import gpu_lock
from teacher.load import load_teacher

ROOT = Path(__file__).resolve().parents[2]
FAKE_CODEBOOKS = 4  # 假教师的码本数；07 的 CODEBOOKS 写死 10，测试里把 student.data 的 CODEBOOKS 改成 4
VAL_PERCENT = 10
TEXTS = ["你好", "今天天气很好，我们去公园散散步吧。", "好", "夜深了，窗外的风慢慢停下来。", "我们明天见", "再见"]
SAMPLES = [(f"u{i:02d}", TEXTS[i % len(TEXTS)], 2 + i % 4) for i in range(40)]  # (id, 文字, 帧数)
VAL_IDS = [sample_id for sample_id, _, _ in SAMPLES if is_val(sample_id, VAL_PERCENT)]
HELD_IDS = [sample_id for sample_id, _, _ in SAMPLES if not is_val(sample_id, VAL_PERCENT) and is_held_out(sample_id)]  # 训练子集里的留出样本
SCALE = 9.5  # 末层 norm 乘上它：Gemma4RMSNorm 是「归一化 × weight」，decoder 输出的 rms 就约等于它（真卡上量到的量级）


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("init_output")
    return SimpleNamespace(teacher=write_teacher(root / "teacher"), gemma=write_gemma(root / "gemma"), root=root)


@pytest.fixture(scope="module")
def fake_codebooks():
    patch = pytest.MonkeyPatch()
    patch.setattr(data_module, "CODEBOOKS", FAKE_CODEBOOKS)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def source(roots):
    """fp32 的 decoder 和投影：z 与拟合都是精确的。"""
    return init_student(
        roots.root / "source",
        teacher_checkpoint=roots.teacher,
        gemma_checkpoint=roots.gemma,
        seed=0,
        decoder_dtype="float32",
        projection_dtype="float32",
    )


@pytest.fixture(scope="module")
def config(roots):
    return load_teacher(roots.teacher, "cpu", torch.float32).config


@pytest.fixture(scope="module")
def model(source):
    return load_model(source, "cpu")[0]


@pytest.fixture(scope="module")
def truth(config):
    """h = z Wᵀ + b 里的 W、b。b 含一个大分量（10.8，同真卡冒烟量到的情形），只输出均值的基线赢不了它。"""
    generator = torch.Generator().manual_seed(1)
    weight = 0.5 * torch.randn(config.text.hidden_size, DECODER_HIDDEN, generator=generator)
    bias = 0.1 * torch.randn(config.text.hidden_size, generator=generator)
    bias[0] += 10.8
    return weight, bias


def write_targets(directory, model, config, teacher_dir, truth, poison=(), rewrite=()):
    """07 格式的一个 OUT_DIR。hidden = z Wᵀ + b，z 是源学生在这条样本上、输出投影之前的向量；poison 里的 id 的 hidden 写成 NaN，rewrite 里的 id 改写成别的有限值。
    main_logits 只需要形状对，init_output 不用它。"""
    weight, bias = truth
    (directory / "targets").mkdir(parents=True, exist_ok=True)
    main_ids = _main_ids(teacher_dir)
    rows = []
    for index, (sample_id, text, frames) in enumerate(SAMPLES):
        prompt = make_prompt(config, text, seed=index)
        generator = torch.Generator().manual_seed(100 + index)
        codes = torch.randint(
            0, config.audio_decoder.vocab_size, (config.audio_decoder.num_codebooks, frames), generator=generator
        )
        with torch.no_grad():
            inputs = training_inputs(model, prompt, codes)[None]  # 带 batch 维
            z = model.backbone.core(model.backbone.input_projection(inputs), None)[0]
            hidden = (z.double() @ weight.double().T + bias.double()).float()
        if sample_id in rewrite:
            hidden = hidden * 3.0 + 7.0
        if sample_id in poison:
            hidden = torch.full_like(hidden, float("nan"))
        path = directory / "targets" / f"{sample_id}.safetensors"
        save_file(
            {
                "prompt": prompt.contiguous(),
                "codes": codes.to(torch.int16).contiguous(),
                "hidden": hidden.contiguous(),
                "main_logits": torch.zeros(frames + 1, len(main_ids)).contiguous(),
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
                "bytes": path.stat().st_size,
            }
        )
    (directory / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    meta = {
        "format_version": 1,
        "main_ids": main_ids,
        "teacher": {"checkpoint": str(teacher_dir), "checkpoint_revision": None, "fish_speech_commit": None},
        "chunk": 2048,
    }
    (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def clean_targets(roots, config, model, truth, fake_codebooks):
    return write_targets(roots.root / "clean", model, config, roots.teacher, truth)


def test_the_fit_recovers_a_linear_hidden_with_a_large_bias_on_samples_it_never_saw(clean_targets, source, tmp_path):
    report = init_output(source, [clean_targets], tmp_path / "out", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    assert report["samples"]["train"] == len(SAMPLES) - len(VAL_IDS)  # val 不进训练子集
    assert report["samples"]["fit"] > 0 and report["samples"]["held_out"] > 0
    assert report["hidden"]["cosine"] > 0.9999
    assert report["hidden"]["relative_error"] < 1e-3
    assert report["hidden"]["mean_only_cosine"] < report["hidden"]["cosine"]


@pytest.fixture(scope="module")
def poisoned_targets(roots, config, model, truth, fake_codebooks):
    """与 clean 相同，只有验证集样本的 hidden 是 NaN：拟合若读到了 val，输出就会是 NaN。"""
    return write_targets(roots.root / "poisoned", model, config, roots.teacher, truth, poison=VAL_IDS)


def test_the_val_samples_are_never_read(clean_targets, poisoned_targets, source, tmp_path):
    init_output(source, [clean_targets], tmp_path / "clean", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    init_output(source, [poisoned_targets], tmp_path / "poisoned", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    clean = load_file(str(tmp_path / "clean" / "student.safetensors"))
    poisoned = load_file(str(tmp_path / "poisoned" / "student.safetensors"))
    assert clean.keys() == poisoned.keys()
    assert all(torch.equal(clean[key], poisoned[key]) for key in clean)


def test_the_batch_size_does_not_change_the_fit(clean_targets, source, tmp_path):
    """micro-batch 1 行一条（没有 padding）和几十条装一批（padding 很多）：真实行的 z 相同，拟合结果在容限内相同。"""
    one = init_output(source, [clean_targets], tmp_path / "one", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8, micro_batch_rows=1)
    many = init_output(
        source, [clean_targets], tmp_path / "many", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8, micro_batch_rows=100_000
    )
    alone = load_file(str(tmp_path / "one" / "student.safetensors"))
    batched = load_file(str(tmp_path / "many" / "student.safetensors"))
    assert alone.keys() == batched.keys()
    assert all(torch.allclose(alone[key], batched[key], atol=1e-5, rtol=1e-4) for key in alone)
    assert one["hidden"]["cosine"] == pytest.approx(many["hidden"]["cosine"], abs=1e-6)


def test_the_written_student_loads_with_its_input_projection_unchanged_and_a_new_revision(
    clean_targets, source, tmp_path, monkeypatch
):
    out = tmp_path / "out"
    init_output(source, [clean_targets], out, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")  # load_engine 会写这个变量：monkeypatch 负责恢复
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())
    info = load_engine(out, "cpu").info()
    assert (info["level"], info["step"]) == (0, 0)
    assert info["checkpoint_revision"] != checkpoint_revision(source)
    before = load_file(str(source / "student.safetensors"))
    after = load_file(str(out / "student.safetensors"))
    inputs = [key for key in before if key.startswith("input_projection.")]
    assert inputs and all(torch.equal(after[key], before[key]) for key in inputs)  # 输入投影逐位不变
    assert not torch.equal(after["output_projection.weight"], before["output_projection.weight"])


def test_the_cli_writes_the_student_and_its_report_and_carries_the_source_init_report_along(clean_targets, source, tmp_path):
    carried = tmp_path / "carried"
    shutil.copytree(source, carried)
    (carried / "init_report.json").write_text('{"from": "init_projection"}\n', encoding="utf-8")
    out = tmp_path / "out"
    args = ["--from", str(carried), "--targets", str(clean_targets), "--out", str(out), "--device", "cpu"]
    assert main([*args, "--val-percent", str(VAL_PERCENT), "--ridge", "1e-8"]) == 0
    assert (out / "init_report.json").read_bytes() == (carried / "init_report.json").read_bytes()
    report = json.loads((out / "init_output_report.json").read_text(encoding="utf-8"))
    assert report["hidden"]["cosine"] > 0.9999
    assert report["targets"] == [str(clean_targets)] and report["val_percent"] == VAL_PERCENT  # 训练命令要用同一个 val-percent


def test_a_busy_gpu_lock_refuses_before_anything_is_written(clean_targets, source, tmp_path, monkeypatch, capsys):
    seen = {}

    @contextmanager
    def busy(purpose, eta_minutes, *, owner, ticket, path=None):
        seen.update(owner=owner, ticket=ticket)
        raise gpu_lock.GpuBusyError("GPU lock is held: 别的会话 / 00 / x / 2026-11-27 23:00")
        yield  # noqa: unreachable; makes this a generator context manager

    monkeypatch.setattr(gpu_lock, "gpu_lock", busy)
    out = tmp_path / "out"
    assert main(["--from", str(source), "--targets", str(clean_targets), "--out", str(out), "--device", "cuda:0"]) == 2
    assert seen == {"owner": "d3-student", "ticket": "09"}
    assert "GPU lock is held" in capsys.readouterr().err
    assert not out.exists()


def test_importing_the_cli_does_not_import_torch():
    code = "import sys, student.init_output; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    )
    assert result.returncode == 0 and result.stdout.strip() == "False", result.stderr


def _files(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir()) if path.is_file()}


def fit_rows_rms(model, targets_dir):
    """拟合集（train 且不在留出里）的真实行上，未缩放的 z 全部元素平方的均值的平方根。测试自己从 target 的 prompt、codes 算，不读报告。"""
    total, count = 0.0, 0
    for sample_id, _, _ in SAMPLES:
        if is_val(sample_id, VAL_PERCENT) or is_held_out(sample_id):
            continue
        sample = load_file(str(targets_dir / "targets" / f"{sample_id}.safetensors"))
        with torch.no_grad():
            inputs = training_inputs(model, sample["prompt"], sample["codes"].long())[None]
            z = model.backbone.core(model.backbone.input_projection(inputs), None)[0]
        total += float(z.double().pow(2).sum())
        count += z.numel()
    return math.sqrt(total / count)


@pytest.fixture(scope="module")
def scaled_gemma(roots):
    """与 roots.gemma 相同，只把末层 norm 的 weight 放大到 SCALE 上下、逐元素不等：decoder 输出的 rms 远离 1，
    缩放才测得出来；各行的 rms 互不相同，多算或少算了行（比如 padding）量出来的 rms 就不对。"""
    directory = roots.root / "gemma_scaled"
    directory.mkdir(parents=True, exist_ok=True)
    tensors = load_file(str(roots.gemma / "model.safetensors"))
    key = GEMMA_PREFIX + "norm.weight"
    tensors[key] = tensors[key] * SCALE * torch.linspace(0.2, 1.8, tensors[key].numel(), dtype=tensors[key].dtype)
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(roots.gemma / "config.json", directory / "config.json")
    return directory


@pytest.fixture(scope="module")
def scaled_source(roots, scaled_gemma):
    """fp32 的 decoder 与投影，末层 norm 放大过的 Gemma：源学生的 rms 远离 1。"""
    return init_student(
        roots.root / "scaled_source",
        teacher_checkpoint=roots.teacher,
        gemma_checkpoint=scaled_gemma,
        seed=0,
        decoder_dtype="float32",
        projection_dtype="float32",
    )


@pytest.fixture(scope="module")
def scaled_targets(roots, config, scaled_source, truth, fake_codebooks):
    return write_targets(roots.root / "scaled_clean", load_model(scaled_source, "cpu")[0], config, roots.teacher, truth)


@pytest.fixture(scope="module")
def rewritten_held_out_targets(roots, config, model, truth, fake_codebooks):
    """与 clean 相同，只有留出样本的 hidden 被改写成别的有限值：留出样本若进了拟合，解出的权重就会变。"""
    return write_targets(roots.root / "rewritten", model, config, roots.teacher, truth, rewrite=HELD_IDS)


def test_the_stored_weights_are_the_unscaled_fit_times_the_rms_and_the_loaded_student_matches_the_unscaled_solution(
    scaled_targets, scaled_source, truth, tmp_path
):
    assert HELD_IDS
    out = tmp_path / "out"
    report = init_output(scaled_source, [scaled_targets], out, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    source_model = load_model(scaled_source, "cpu")[0]
    rms = fit_rows_rms(source_model, scaled_targets)
    assert rms > SCALE / 2  # 离 1 很远：缩放没有退化成空操作
    assert report["output_input_rms"] == pytest.approx(rms, rel=1e-5)
    assert read_meta(out)["output_input_rms"] == pytest.approx(rms, rel=1e-5)
    weight, bias = truth
    stored = load_file(str(out / "student.safetensors"))
    assert torch.allclose(stored["output_projection.weight"], weight * rms, rtol=1e-3, atol=1e-4)  # 存的是原始解乘 rms
    assert torch.allclose(stored["output_projection.bias"], bias, rtol=1e-4, atol=1e-4)  # 偏置不变
    # 装回来的学生在留出样本上的输出，等于不缩放、用原始解（真 W、b）算出来的
    student = load_model(out, "cpu")[0]
    data = load_file(str(scaled_targets / "targets" / f"{HELD_IDS[0]}.safetensors"))
    with torch.no_grad():
        inputs = training_inputs(source_model, data["prompt"], data["codes"].long())[None]
        z = source_model.backbone.core(source_model.backbone.input_projection(inputs), None)
        want = z.double() @ weight.double().T + bias.double()
        got = student.backbone.projected_hidden(inputs).double()
    assert torch.allclose(got, want, rtol=1e-3, atol=1e-3)


def test_running_the_fit_again_on_its_own_output_gives_the_same_rms_and_projection(scaled_targets, scaled_source, tmp_path):
    """z 不叠乘：从 init_output 写出的目录再拟合一次，rms 和存下的权重与第一次相同。"""
    first, second = tmp_path / "first", tmp_path / "second"
    one = init_output(scaled_source, [scaled_targets], first, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    two = init_output(first, [scaled_targets], second, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    assert two["output_input_rms"] == pytest.approx(one["output_input_rms"], rel=1e-6)
    before = load_file(str(first / "student.safetensors"))
    after = load_file(str(second / "student.safetensors"))
    for key in ("output_projection.weight", "output_projection.bias"):
        assert torch.allclose(after[key], before[key], rtol=1e-5, atol=1e-6), key


def test_held_out_samples_never_enter_the_fit(clean_targets, rewritten_held_out_targets, source, tmp_path):
    """留出样本的 hidden 改了，解出的权重逐位不变：留出样本不参与拟合。"""
    assert HELD_IDS
    init_output(source, [clean_targets], tmp_path / "clean", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    init_output(
        source, [rewritten_held_out_targets], tmp_path / "rewritten", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8
    )
    clean = load_file(str(tmp_path / "clean" / "student.safetensors"))
    rewritten = load_file(str(tmp_path / "rewritten" / "student.safetensors"))
    assert torch.equal(clean["output_projection.weight"], rewritten["output_projection.weight"])
    assert torch.equal(clean["output_projection.bias"], rewritten["output_projection.bias"])


def test_the_stored_projection_keeps_the_precision_the_source_names(clean_targets, roots, tmp_path):
    """存盘的 output_projection 精度等于来源的 projection_dtype（这里是 bf16）。"""
    bf16_projection_source = init_student(
        tmp_path / "src",
        teacher_checkpoint=roots.teacher,
        gemma_checkpoint=roots.gemma,
        seed=0,
        decoder_dtype="float32",
        projection_dtype="bfloat16",
    )
    out = tmp_path / "out"
    init_output(bf16_projection_source, [clean_targets], out, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    stored = load_file(str(out / "student.safetensors"))
    assert stored["output_projection.weight"].dtype == torch.bfloat16
    assert stored["output_projection.bias"].dtype == torch.bfloat16
    assert read_meta(out)["projection_dtype"] == "bfloat16"


def test_the_same_directory_for_from_and_out_is_refused_before_anything_is_written(clean_targets, source, tmp_path):
    before = _files(source)
    spelled = source / ".." / source.name  # 同一个目录，写法不同
    with pytest.raises(ValueError, match="same directory"):
        init_output(source, [clean_targets], source, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    assert main(["--from", str(source), "--targets", str(clean_targets), "--out", str(spelled), "--device", "cpu"]) == 2
    assert _files(source) == before


def test_the_same_directory_is_refused_before_the_gpu_lock_is_taken(clean_targets, source, monkeypatch, capsys):
    taken = []

    @contextmanager
    def spy(purpose, eta_minutes, *, owner, ticket, path=None):
        taken.append(purpose)
        yield

    monkeypatch.setattr(gpu_lock, "gpu_lock", spy)
    args = ["--from", str(source), "--targets", str(clean_targets), "--out", str(source), "--device", "cuda:0"]
    assert main(args) == 2
    assert taken == []
    assert "same directory" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [0, -3])
def test_max_samples_below_one_is_refused_and_writes_nothing(clean_targets, source, tmp_path, bad):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="max-samples"):
        init_output(source, [clean_targets], out, device="cpu", max_samples=bad, val_percent=VAL_PERCENT, ridge=1e-8)
    args = ["--from", str(source), "--targets", str(clean_targets), "--out", str(out), "--device", "cpu"]
    assert main([*args, "--max-samples", str(bad)]) == 2
    assert not out.exists()


@pytest.fixture(scope="module")
def bf16_source(roots):
    """默认精度：decoder 与教师部件 bf16、投影 fp32，与 GPU 上的配置相同（其余测试用的是 fp32，才能精确比较）。"""
    return init_student(roots.root / "bf16_source", teacher_checkpoint=roots.teacher, gemma_checkpoint=roots.gemma, seed=0)


@pytest.fixture(scope="module")
def bf16_targets(roots, config, bf16_source, truth, fake_codebooks):
    return write_targets(roots.root / "bf16_clean", load_model(bf16_source, "cpu")[0], config, roots.teacher, truth)


def test_a_default_precision_student_recovers_the_linear_hidden_and_loads(bf16_targets, bf16_source, tmp_path, monkeypatch):
    """默认精度（bf16 的 decoder）：micro-batch 1 行一条，z 与造 target 时逐行一致，拟合应当还原它，输出能装起来。"""
    out = tmp_path / "out"
    report = init_output(bf16_source, [bf16_targets], out, device="cpu", val_percent=VAL_PERCENT, ridge=1e-8, micro_batch_rows=1)
    assert report["samples"]["fit"] > 0 and report["samples"]["held_out"] > 0
    assert report["hidden"]["cosine"] > 0.9999
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")
    monkeypatch.setattr("teacher.engine.load_codec", lambda path, device, dtype: FakeCodec())
    info = load_engine(out, "cpu").info()
    assert (info["level"], info["step"]) == (0, 0)


def test_a_source_with_lora_is_refused_before_anything_is_written(clean_targets, source, tmp_path):
    """输出只换输出投影、其余键照抄，但 student.json 不写 lora：带 LoRA 的来源直接拒绝，什么都不写。"""
    lora_source = shutil.copytree(source, tmp_path / "lora_source")
    meta = read_meta(lora_source)
    (lora_source / "student.json").write_text(
        json.dumps({**meta, "lora": {"rank": 2, "alpha": 2.0, "layers": [1]}}, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="LoRA"):
        init_output(lora_source, [clean_targets], tmp_path / "out", device="cpu", val_percent=VAL_PERCENT, ridge=1e-8)
    assert not (tmp_path / "out").exists()


def test_the_cli_procrustes_method_writes_a_scaled_rotation_as_the_output_weight(clean_targets, source, tmp_path):
    out = tmp_path / "procrustes"
    assert main(["--from", str(source), "--targets", str(clean_targets), "--out", str(out), "--val-percent", str(VAL_PERCENT),
                 "--method", "procrustes", "--device", "cpu"]) == 0
    weight = load_file(str(out / "student.safetensors"))["output_projection.weight"].double()
    gram = weight.T @ weight  # 教师宽度大于 Gemma 宽度：列正交，各列同一个长度
    torch.testing.assert_close(gram, gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype), rtol=0, atol=1e-4 * float(gram.diagonal().mean()))
    assert json.loads((out / "init_output_report.json").read_text(encoding="utf-8"))["method"] == "procrustes"

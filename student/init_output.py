"""输出投影的最小二乘初始化：Gemma 冻结时，「Gemma 输出 z → 教师 hidden h」是线性的，开训前直接解出来。

    python -m student.init_output --from 学生目录 --targets DIR [DIR ...] --out 新学生目录 [...]

只换 output_projection，其余权重和 student.json 照抄（level 0、step 0）。只用 train 子集拟合；每 10 条约留 1 条（按 id 哈希）
不参与拟合，报告它上面的 hidden cos 与相对误差，并和「只输出拟合集 h 均值」对照。报告写到 <out>/init_output_report.json。
写出的权重存在「输入除以 rms」之后的输入上：rms 是拟合集真实行上 z 的均方根，记进 student.json 的 output_input_rms（09g）。
本模块顶层不 import torch（同 student/train.py）：--device cuda 时要在 torch 加载之前设 CUDA_VISIBLE_DEVICES。
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

from student.runtime import WEIGHTS, _torch_dtype, _write, load_model, read_meta
from student.train import GPU_OWNER, GPU_TICKET, _in_order, _main_ids
from teacher import gpu_lock, identity

DEFAULT_RIDGE = 1e-3  # 同 student/init_projection.py：相对于中心化 Gram 对角的均值
METHODS = ("ridge", "procrustes")  # 同 student/init_projection.py（这里不能在顶层 import 它：它一进来就装 torch）
MAX_SAMPLES = 2000
HOLDOUT_EVERY = 10  # 约每这么多条留 1 条
INIT_REPORT = "init_report.json"  # 来源目录里的同名文件原样带过去
REPORT = "init_output_report.json"
THREADS = 8


def is_held_out(sample_id: str) -> bool:
    """留出的样本：id 的 sha256 的第 8 到 16 个字节对 HOLDOUT_EVERY 取模为 0。不用 pick_by_id 的排序键（那个决定上限取哪些条）。"""
    return int.from_bytes(hashlib.sha256(sample_id.encode("utf-8")).digest()[8:16], "big") % HOLDOUT_EVERY == 0


def _check_args(source, out, max_samples: int) -> None:
    """拒绝：--from 与 --out 解析后是同一个目录（会把源覆盖掉），--max-samples 小于 1。读任何文件、拿 GPU 锁之前调用。"""
    if Path(source).resolve() == Path(out).resolve():
        raise ValueError(f"--from and --out resolve to the same directory: {Path(out).resolve()}")
    if max_samples < 1:
        raise ValueError(f"--max-samples must be at least 1; got {max_samples}")


def init_output(
    source,
    targets,
    out,
    *,
    device: str = "cpu",
    max_samples: int = MAX_SAMPLES,
    max_rows: int = 4096,
    val_percent: float = 2,
    micro_batch_rows: int = 4096,
    ridge: float = DEFAULT_RIDGE,
    method: str = "ridge",
) -> dict:
    """在 targets（OUT_DIR 列表）的 train 子集上拟合 source 的输出投影，写出 out，返回报告。
    输入不合格（目录、格式、样本不够、--from 与 --out 是同一个目录）时在写任何东西之前抛 ValueError。"""
    import torch

    from student.data import TargetSet, pick_by_id
    from student.init_projection import _Stats

    _check_args(source, out, max_samples)
    source, out = Path(source), Path(out)
    meta = read_meta(source)
    if "lora" in meta:  # 输出只换输出投影、其余键照抄，但 student.json 不写 lora：带 LoRA 的来源拒绝
        raise ValueError(f"{source} has LoRA; this init would not record it (use a level-1 directory)")
    projection = meta.get("projection_dtype", "bfloat16")
    for name in (meta.get("decoder_dtype", "bfloat16"), projection):  # 名字不认识，拟合之前就报错
        _torch_dtype(name)
    teacher_dir = Path(meta["teacher_checkpoint"])
    revision = identity.read_revision(teacher_dir)
    data = TargetSet([Path(path) for path in targets], _main_ids(teacher_dir), teacher_revision=revision, max_rows=max_rows)
    train_idx, _ = data.split(val_percent)
    chosen = pick_by_id(data.entries, train_idx, max_samples)  # 超过上限按 id 的 sha256 取前面的
    fit = [i for i in chosen if not is_held_out(data.entries[i].id)]
    held = [i for i in chosen if is_held_out(data.entries[i].id)]
    if not fit or not held:
        raise ValueError(f"need train samples to fit and to hold out; got {len(fit)} to fit, {len(held)} held out")

    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        from teacher.engine import cap_device_memory, gpu_headroom_gib

        cap_device_memory(device_obj, gpu_headroom_gib())  # 权重装进来之前先封顶
    model, _ = load_model(source, device)

    stats = None
    square_sum, elements = 0.0, 0
    for z, h in _hidden_pairs(model, data, fit, micro_batch_rows):
        if stats is None:
            stats = _Stats(z.shape[1], {"hidden": h.shape[1]})
        stats.add(z, {"hidden": h})
        square_sum += float((z * z).sum())
        elements += z.numel()
    # z 永远是 core 的原始输出（源自带的 rms 不参与），所以这里解出的是未缩放的 W、b
    weight, bias = stats.fit_map("hidden", method, ridge)
    mean = stats.sy["hidden"] / stats.n
    rms = math.sqrt(square_sum / elements)  # 拟合集真实行上 z 全部元素平方的均值的平方根（不去均值）
    pdt = _torch_dtype(projection)
    # 存的是缩放后输入上的权重：W × rms，偏置不变（输出投影进来的是 z / rms）
    weight, bias = (weight * rms).to(pdt), bias.to(pdt)
    hidden, held_rows = _held_out(model, data, held, micro_batch_rows, weight.double(), bias.double(), mean, rms)
    report = {
        "source": str(source),
        "targets": [str(path) for path in targets],
        "val_percent": val_percent,  # 与训练命令的 --val-percent 必须相同：拟合和训练的 val 才不重叠
        "max_samples": max_samples,
        "max_rows": max_rows,
        "teacher_revision": revision,
        "skipped": data.skipped,
        "samples": {"train": len(train_idx), "used": len(chosen), "fit": len(fit), "held_out": len(held)},
        "rows": {"fit": stats.n, "held_out": held_rows},
        "method": method,
        "ridge": ridge,
        "projection_dtype": projection,
        "output_input_rms": rms,
        "hidden": hidden,
    }
    directory = _write_student(source, out, meta, weight, bias, rms)
    (directory / REPORT).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _hidden_pairs(model, data, indices, micro_batch_rows):
    """按批算输出投影之前的 z：训练输入 → 输入投影 → Gemma 核心（无 cache、无梯度），转成输出投影的 dtype。
    逐条 yield (z [L, D], 教师 hidden [L, H])，都是 CPU float64，只含真实的行（padding 不取）。"""
    import torch

    from student.data import pad_right
    from student.inputs import training_inputs

    backbone = model.backbone
    out_dtype = backbone.output_projection.weight.dtype
    lengths = [data.entries[i].rows for i in indices]
    for batch in _in_order(lengths, micro_batch_rows):
        samples = [data[indices[p]] for p in batch]
        with torch.no_grad():
            inputs = pad_right([training_inputs(model, sample.prompt, sample.codes) for sample in samples])[0]
            z = backbone.core(backbone._project_inputs(inputs, None), None).to(out_dtype)
        for row, sample in enumerate(samples):
            length = sample.hidden.shape[0]
            yield z[row, :length].double().cpu(), sample.hidden.double().cpu()


def _held_out(model, data, indices, micro_batch_rows, weight, bias, mean, rms) -> tuple[dict, int]:
    """留出样本上：存下的那一组（weight 已乘 rms，都是 float64）作用在 z / rms 上，即学生实际的输出；算拟合输出的 hidden cos 与相对误差，
    以及「只输出拟合集 h 均值」的同两项。返回 (指标, 行数)。"""
    from torch.nn.functional import cosine_similarity

    cos = err = target = base_cos = base_err = 0.0
    rows = 0
    for z, h in _hidden_pairs(model, data, indices, micro_batch_rows):
        pred = (z / rms) @ weight.T + bias
        guess = mean.expand_as(h)
        cos += cosine_similarity(pred, h, dim=1).sum().item()
        err += ((pred - h) ** 2).sum().item()
        target += (h ** 2).sum().item()
        base_cos += cosine_similarity(guess, h, dim=1).sum().item()
        base_err += ((guess - h) ** 2).sum().item()
        rows += h.shape[0]
    metrics = {
        "cosine": cos / rows,
        "relative_error": math.sqrt(err / target),
        "mean_only_cosine": base_cos / rows,
        "mean_only_relative_error": math.sqrt(base_err / target),
    }
    return metrics, rows


def _write_student(source: Path, out: Path, meta: dict, weight, bias, rms: float) -> Path:
    """out：source 的每个键照抄，只有 output_projection 换成拟合值（input_projection 逐位不变）；level 0、step 0；output_input_rms 记 rms。"""
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(source / WEIGHTS), framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith("output_projection."):
                tensors[key] = f.get_tensor(key)
    tensors["output_projection.weight"] = weight
    tensors["output_projection.bias"] = bias
    directory = _write(
        out,
        tensors,
        teacher_checkpoint=meta["teacher_checkpoint"],
        gemma_checkpoint=meta["gemma_checkpoint"],
        level=0,
        step=0,
        seed=meta["seed"],
        decoder_dtype=meta.get("decoder_dtype", "bfloat16"),
        projection_dtype=meta.get("projection_dtype", "bfloat16"),
        output_input_rms=rms,
        input_v2=meta.get("input_v2"),
    )
    if (source / INIT_REPORT).is_file():
        shutil.copyfile(source / INIT_REPORT, directory / INIT_REPORT)
    return directory


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m student.init_output", description="Gemma 冻结时，最小二乘解出输出投影（只用 train 子集）。"
    )
    parser.add_argument("--from", dest="source", required=True, help="源学生目录（读它的教师、Gemma、精度和 seed）")
    parser.add_argument("--targets", nargs="+", required=True, help="07 的 OUT_DIR（可以多个）")
    parser.add_argument("--out", required=True, help="新学生目录（level 0、step 0）")
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help="train 子集超过它时按 id 哈希取前面的")
    parser.add_argument("--max-rows", type=int, default=4096, help="超过的样本跳过")
    parser.add_argument("--val-percent", type=float, default=2)
    parser.add_argument("--micro-batch-rows", type=int, default=4096)
    parser.add_argument("--ridge", type=float, default=DEFAULT_RIDGE, help="岭系数，相对于中心化 Gram 对角的均值")
    parser.add_argument("--method", choices=METHODS, default="ridge", help="procrustes：旋转 + 全局缩放（不用 --ridge）")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eta-minutes", type=int, default=30, help="写进 GPU 锁文件的预计结束时间")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        _check_args(args.source, args.out, args.max_samples)  # 拿 GPU 锁之前就拒绝：什么都不写
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        if not args.device.startswith("cuda"):
            return _run(args)
        # 同 student/train.py：按 UUID 指定 A100（nvidia-smi 和 CUDA 的编号不一致），且在 torch 加载之前；锁拿到运行结束
        if gpu_lock.gpu_local():
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_lock.A100_UUID)
        with gpu_lock.gpu_lock(f"init output {Path(args.out).name}", args.eta_minutes, owner=GPU_OWNER, ticket=GPU_TICKET):
            return _run(args)
    except gpu_lock.GpuBusyError as error:
        print(error, file=sys.stderr)
        return 2


def _run(args) -> int:
    import torch

    torch.set_num_threads(THREADS)
    try:
        report = init_output(
            args.source,
            args.targets,
            args.out,
            device=args.device,
            max_samples=args.max_samples,
            max_rows=args.max_rows,
            val_percent=args.val_percent,
            micro_batch_rows=args.micro_batch_rows,
            ridge=args.ridge,
            method=args.method,
        )
    except (ValueError, OSError) as error:  # 目录不合格、学生目录不认识、样本不够：拒绝，什么都不写
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

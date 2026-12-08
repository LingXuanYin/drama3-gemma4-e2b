"""学生训练的命令行：读 07 的 target，装学生，跑训练循环，写日志和 checkpoint；RUN_DIR 里有完整 checkpoint 就续训。
只训两个投影是第 1 级；加 --lora-rank（或 --init 自带 LoRA）时投影和 LoRA 一起训，是第 2 级。

    python -m student.train --targets DIR [DIR ...] --init 学生目录 --out RUN_DIR --steps N [...]

在线蒸馏（教师和学生同卡，target 不落盘；数据和教师见 student/online.py）：

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m student.train --online-teacher 教师目录 --runs RUN [RUN ...]
        --ref-codes REF_CODES --init 学生目录 --out RUN_DIR --steps N [--audio-jitter 0.15] [--no-tower-lora] [--train-decoder] [...]

  --online-teacher 必须是学生 student.json 里的 teacher_checkpoint（lm_head 全进程只有学生模型里那一份）。样本是 --runs 里 ok、eos、
  有 codes 的条目；每个 micro-batch 先由教师 no_grad 前向（子批至多 16 条、补齐后至多 2048 行；教师行数超过 2048 的样本不进训练），
  再做学生的前向和反向。教师 prompt 是原样的 Qwen token，学生 prompt 是它的拆字版（拆字版学生）。
  hidden loss 固定是 var_mse，只比音频预测行：教师第 P-1 .. P+T-1 行对学生第 P'-1 .. P'+T-1 行（尾对齐，P' 是拆字后的 prompt 行数）；
  code0 的教师分布由冻结的 lm_head 从教师 hidden 现算（同 --no-main-logits）。--loss-weights 缺省 1.0,2.5,0.5（hidden,code0,codebook）。
  text_ple 缺省放 CPU（--offload-text-ple auto）。--teacher-cache CACHE（python -m student.online cache-teacher 先写好）：不装教师，
  hidden 读缓存，text_ple 在 50 GiB 以上的卡上留在卡上（也可 --offload-text-ple off）；要 --hidden-var-from。PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True：教师和学生的批形状每步都变，
  不开的话缓存的显存块会碎。
  hidden 的方差和什么都不学的基线没有离线文件可读：开训时取按 id 哈希的 --online-stats-samples 条（缺省 128）训练样本，教师前向一遍估；
  或者 --hidden-var-from 别的运行的 run.json（用它的 hidden_var 和 trivial_baseline）。续训读自己的 run.json。
  --online-index：样本行数的缓存（缺省 RUN_DIR/online_index.json，没有就现算并写下；可先用 python -m student.online index 在 CPU 上算好）。
  --audio-jitter R：只改学生的输入，生成帧的 code0 / code1 各以 R 的概率换成随机的合法码；target 不变，eval 不换（离线模式也能用）。
  --no-tower-lora：--init 带音频解码器 LoRA 也不装它，音频解码器保持教师的原样、冻结。
  --measure-steps N：只跑 N 个优化步，每步打印 data_ms（后台线程备这一步数据的耗时）、wait_ms（主线程等数据）、teacher_ms、
  student_fwd_bwd_ms、optim_ms、峰值显存、rows_per_s；不写日志和 checkpoint（上卡前的吞吐实测；离线模式也能用）。

第 3 级（--train-decoder）的 checkpoint 另存 decoder_optimizer.pt（fp32 主权重和优化器状态，约 6 字节/参数），所以能续训；best/ 不存它。

RUN_DIR 的内容：run.json（参数、数据统计、开训时算的什么都不学的基线）、log.jsonl（每步一行）、eval.jsonl（每次 eval 一行）、curves.png、
checkpoints/step-NNNNNN/（只留最近 keep 个）、best/（val 总 loss 最低的那次）。RUN_DIR/STOP 存在时，下一步之后存盘、停下（停下后删掉它）。

退出码：0 正常结束或按要求停下；1 loss 或 grad_norm 非有限（不存盘）；2 拒绝（参数不合法、续训参数对不上、拿不到 GPU 锁、数据不合格）；
130 Ctrl+C（丢掉正在算的那一步，不存盘）。

本模块顶层不 import torch（同 student/runtime.py）：CUDA_VISIBLE_DEVICES 要在 torch 加载之前设好。
"""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from student.runtime import read_meta
from teacher import gpu_lock, identity

GPU_OWNER = "d3-student"
GPU_TICKET = "09"
RUN_JSON = "run.json"
INIT_OUTPUT_REPORT = "init_output_report.json"  # 与 student/init_output.py 的 REPORT 相同（不 import 它：它 import 本模块）
LOG = "log.jsonl"
EVAL = "eval.jsonl"
CURVES = "curves.png"
CHECKPOINTS = "checkpoints"
BEST = "best"
STOP = "STOP"
STATE = "trainer.pt"  # 与 student.trainer 的 STATE 相同：checkpoint 里的训练状态
DECODER_STATE = "decoder_optimizer.pt"  # 与 student.trainer 的 DECODER_STATE 相同：第 3 级续训要的主权重和优化器状态
ONLINE_INDEX = "online_index.json"  # 在线模式：样本行数的缓存（--online-index 的缺省位置）
ONLINE_LOSS_WEIGHTS = "1.0,2.5,0.5"  # 在线模式 --loss-weights 的缺省值（hidden,code0,codebook）
GIB = 2**30
CHECKPOINT_NAME = re.compile(r"step-(\d+)(\.old)?")
GEMMA_SLIDING_WINDOW = 512  # Gemma-4-E2B config.json 的 sliding_window
DEFAULT_LORA_LAYERS = "12-23"  # Gemma 35 层的中段三分之一
# 续训时必须与第一次一致的参数（改了它们，续下去就和记录对不上）；eval、存盘、停下这些操作参数可以改。
# lora 是这次运行的 LoRA 配置（没有 LoRA 时 None）；指纹里没有这一项的老运行按 None 处理，照样能续。
RESUME_KEYS = (
    "targets", "train", "val", "seed", "micro_batch_rows", "step_rows", "max_rows",
    "val_percent", "val_max", "lr", "warmup", "steps", "lora", "gen_hidden_mult", "runs", "audio_jitter",
)


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m student.train", description="学生训练：训练两个投影；加 LoRA 时连同 LoRA 一起训。"
    )
    parser.add_argument("--targets", nargs="+", default=None, help="07 的 OUT_DIR（可以多个）；在线模式不用")
    parser.add_argument("--online-teacher", default=None, help="在线蒸馏：教师目录（就是学生的 teacher_checkpoint），和 --runs 一起给")
    parser.add_argument("--runs", nargs="+", default=None, help="在线蒸馏：QC 过的运行目录（requests.jsonl、results.jsonl、codes/）")
    parser.add_argument("--ref-codes", default=None, help="在线蒸馏：参考音的离线 codes 目录（python -m student.online encode-refs）")
    parser.add_argument("--online-index", default=None, help="在线蒸馏：样本行数的缓存 JSON，缺省 RUN_DIR/online_index.json")
    parser.add_argument("--teacher-cache", default=None,
                        help="在线蒸馏：python -m student.online cache-teacher 写的目录；给了就不装教师，hidden 从这里读（要 --hidden-var-from）")
    parser.add_argument("--online-stats-samples", type=int, default=128,
                        help="在线蒸馏：开训时估 hidden 方差和基线用的训练样本数（按 id 哈希取）")
    parser.add_argument("--hidden-var-from", default=None,
                        help="在线蒸馏：不估，用这个 run.json 里的 hidden_var 和 trivial_baseline")
    parser.add_argument("--audio-jitter", type=float, default=0.0,
                        help="学生输入里生成帧的 code0 / code1 各以这个概率换成随机的合法码（如 0.15）；target 不变")
    parser.add_argument("--sliding-window", type=int, default=None,
                        help="Gemma 滑动层的窗宽（原生 512）。缺省沿用 --init 的 student.json；给了就在建模型前替换，记进指纹和存下的 student.json")
    parser.add_argument("--no-tower-lora", action="store_true", help="不装 --init 里音频解码器的 LoRA，音频解码器保持冻结")
    parser.add_argument("--measure-steps", type=int, default=None,
                        help="只跑这么多个优化步，每步打印各段毫秒、峰值显存和行/秒；不写日志和 checkpoint")
    parser.add_argument("--init", help="起点学生目录（续训时不用）")
    parser.add_argument("--out", required=True, help="RUN_DIR")
    parser.add_argument("--steps", type=int, required=True, help="总优化步数（学习率调度按它排）")
    parser.add_argument("--micro-batch-rows", type=int, default=4096)
    parser.add_argument("--step-rows", type=int, default=16384, help="一个优化步至少累计的行数")
    parser.add_argument("--max-rows", type=int, default=4096, help="超过的样本跳过")
    parser.add_argument("--val-percent", type=float, default=2)
    parser.add_argument("--val-max", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--offload-text-ple", choices=("auto", "on", "off"), default="auto",
                        help="--train-decoder 时把 4 GiB 的冻结 text_ple 放 CPU：auto = 卡的总显存不到 50 GiB 就放（L4、32 GB、40 GB 卡都放，"
                             "40 GB 卡上省下的显存够 --no-grad-checkpointing 用）")
    parser.add_argument("--decoder-master", choices=("auto", "cuda", "cpu"), default="auto",
                        help="--train-decoder 时 decoder 的 fp32 主权重和优化器状态放哪：cpu 省约 10.6 GiB 显存，要约 21 GiB 主机内存，"
                             "优化器换成 fp32 的 fused AdamW；auto = 卡的总显存不到 30 GiB（L4）才放 CPU")
    parser.add_argument("--pack-rows", type=int, default=1024,
                        help="头的打包：micro-batch 里的样本凑成 tower 行数至多这么多的包，一包过一次 tower、反传一次；0 = 逐条")
    parser.add_argument("--hidden-var-sample", type=int, default=0,
                        help="hidden 方差只用按 id 哈希取的这么多条训练样本估计（0 = 全部），8 线程并行读")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eta-minutes", type=int, default=600, help="写进 GPU 锁文件的预计结束时间")
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--reschedule-steps", type=int, default=None,
                        help="续训时把总步数改成 N（--steps 仍写原值，续训检查照旧）：从最新 checkpoint 那一步起，学习率倍数从当时的值"
                             "余弦降到 0.1，第 N 步降完、训到第 N 步停；优化器状态照常续上。记在之后的 checkpoint 里，再续训时自动沿用")
    parser.add_argument("--lora-rank", type=int, default=None, help="加 LoRA（第 2 级）：没有 LoRA 的 --init 时新加一套")
    parser.add_argument("--lora-layers", default=None, help=f"LoRA 的 decoder 层号 A-B（含两端），缺省 {DEFAULT_LORA_LAYERS}")
    parser.add_argument("--lora-alpha", type=float, default=None, help="缺省等于 rank")
    parser.add_argument("--lora-targets", choices=("default", "all"), default=None, help="LoRA 挂点：default(o+mlp) 或 all(qkv+o+mlp)")
    parser.add_argument("--hidden-loss", choices=("cosine", "var_mse", "var_mse_all", "var_mse_split"), default=None, help="hidden loss 形式：cosine(全序列，缺省) / var_mse(音频预测行；在线模式缺省) / var_mse_split(文本与音频行分方差，全部行；在线也可用) / var_mse_all(全序列方差归一化 MSE)")
    parser.add_argument("--train-require-ref", action="store_true", help="训练集只留有参考音的样本（ref_source 不是 none）；val 不变")
    parser.add_argument("--table-lr-mult", type=float, default=1.0, help="输入小表（c0/c1_delta、ctrl_embed/ple）的学习率倍数")
    parser.add_argument("--table-wd", type=float, default=None, help="输入小表的 weight decay，缺省同其余参数")
    parser.add_argument("--span-mask", default=None, help="训练时生成帧输入的跨度掩码：比例,最短,最长[,每条加掩码的概率]（如 0.45,8,16,0.5）；缺省不掩")
    parser.add_argument("--char-split", action="store_true", help="拆字：目标文本的多字中文 token 拆成逐字（student/char_split.py）；需 V2 输入，存进 student.json。--init 的目录有逐字行扩展（student/add_char_rows.py）时不用给，按逐字行模式拆")
    parser.add_argument("--train-decoder", action="store_true", help="第 3 级：Gemma decoder 全量训练；--init 带 LoRA 时先合进基座。不能续训")
    parser.add_argument("--decoder-lr", type=float, default=3e-5, help="第 3 级 decoder 的峰值学习率")
    parser.add_argument("--tower-lora-rank", type=int, default=None, help="音频解码器（tower）加 LoRA（spec 第 33 条退路）；--init 已有 tower LoRA 时接着训它")
    parser.add_argument("--tower-lora-alpha", type=float, default=None, help="缺省等于 rank")
    parser.add_argument("--tower-lr", type=float, default=None, help="tower LoRA 的峰值学习率，缺省同 --lr")
    parser.add_argument("--textdep-probe", default=None, help="置换文本 prompt 的 .pt（{id: prompt}）：每次 eval 报 val 文本依赖差值")
    parser.add_argument("--loss-weights", default=None, help="hidden,code0,codebook 三项权重，逗号分隔；缺省 1,1,1，在线模式 1.0,2.5,0.5")
    parser.add_argument("--gen-hidden-mult", type=float, default=1.0, help="var_mse_split 下生成行（不含 prompt）的 hidden 权重，须 > 0；1 为不加权。分母是行权重和，所以 prompt 行的占比随之变小；val 的 r2/cos 也按此加权，和 M=1 的 run 不能直接比")
    parser.add_argument("--calibrate-hidden-weight", action="store_true", help="第 0 步一次性标定 hidden 权重到与 code0+codebook 梯度范数成比例")
    parser.add_argument("--calibrate-hidden-ratio", type=float, default=1.0, help="标定目标梯度比（hidden / task，默认 1.0）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        if not args.device.startswith("cuda"):
            return _run(args)
        # 同 student/runtime.py 的 report：按 UUID 指定 A100（nvidia-smi 和 CUDA 的编号不一致），且在 torch 加载之前；锁拿到运行结束
        if gpu_lock.gpu_local():
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_lock.A100_UUID)
        with gpu_lock.gpu_lock(
            f"student train {Path(args.out).name}", args.eta_minutes, owner=GPU_OWNER, ticket=GPU_TICKET
        ):
            return _run(args)
    except gpu_lock.GpuBusyError as error:
        print(error, file=sys.stderr)
        return 2


def _run(args) -> int:
    from student.data import TargetDataError

    try:
        return _train(args)
    except TargetDataError as error:  # target 与清单、或与训练对不上：拒绝，不写任何东西
        print(f"error: {error}", file=sys.stderr)
        return 2


def _train(args) -> int:
    import torch

    from student.baselines import trivial_baseline
    from student.data import BatchPlan, TargetSet, pick_by_id
    from student.lora import apply_lora, lora_config
    from student.runtime import load_model
    from student.trainer import Level1Trainer, NonFiniteError, TrainConfig

    problem = _check_args(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    online = args.online_teacher is not None
    if args.hidden_loss is None:  # 缺省值按模式定；写进 run.json 的 args 是定下来的值
        args.hidden_loss = "var_mse" if online else "cosine"
    if args.loss_weights is None:
        args.loss_weights = ONLINE_LOSS_WEIGHTS if online else "1,1,1"
    run = Path(args.out)
    latest = _latest_checkpoint(run / CHECKPOINTS)
    if latest is None and not args.init:
        print("error: a fresh run needs --init (there is no complete checkpoint in --out to resume)", file=sys.stderr)
        return 2
    if args.train_decoder and latest is not None and not (latest[1] / DECODER_STATE).is_file():
        print(f"error: {latest[1]} has no {DECODER_STATE} (the decoder's master weights and optimizer state), so this level-3 "
              "run cannot be resumed; start a new --out with --init pointing at that checkpoint", file=sys.stderr)
        return 2
    source = Path(args.init) if latest is None else latest[1]
    try:
        init_meta = read_meta(source)  # 续训时读的是 checkpoint 自己的 student.json
        lora = _lora_config(args, init_meta.get("lora"))
        loss_weights = _parse_loss_weights(args.loss_weights)
        teacher_dir = Path(init_meta["teacher_checkpoint"])
        revision = identity.read_revision(teacher_dir)
        init_v2 = init_meta.get("input_v2") or {}
        v3 = init_v2.get("text") == "gemma"  # V3 学生（student/input_v3.py）：文本永远走 Gemma 原生分词
        if v3 and args.char_split:
            raise ValueError("--char-split does not apply to a V3 student (its text is Gemma's own tokens)")
        char_rows = bool(init_v2.get("char_rows"))  # 逐字行扩展（student/char_rows.py）：有它就拆字，按逐字行模式
        char_split = (args.char_split or bool(init_v2.get("char_split")) or char_rows) and not v3
        if char_split and "input_v2" not in init_meta:
            raise ValueError("--char-split needs a V2 input student (student.json has no input_v2)")
        splitter = None
        if char_split or v3:
            from tokenizers import Tokenizer

            from student.char_split import splitter_for

            splitter = splitter_for(init_v2 if v3 else {**init_v2, "char_split": True},
                                    Tokenizer.from_file(str(teacher_dir / "tokenizer.json")), init_meta["gemma_checkpoint"])
        if online:
            from student.online import OnlineSet, prompt_engine
            from teacher.localpath import local

            if Path(local(args.online_teacher)).resolve() != teacher_dir.resolve():
                raise ValueError(f"--online-teacher {args.online_teacher} is not the student's teacher_checkpoint ({teacher_dir})")
            index_path = Path(args.online_index) if args.online_index else run / ONLINE_INDEX
            index_path.parent.mkdir(parents=True, exist_ok=True)
            cache = None
            if args.teacher_cache:
                from student.online import TeacherCache

                cache = TeacherCache(args.teacher_cache, teacher_dir)
            targets = OnlineSet(args.runs, prompt_engine(teacher_dir), str(teacher_dir), split=splitter.split if splitter else None,
                                ref_codes=args.ref_codes, max_rows=args.max_rows, index_path=index_path,
                                full_hidden=args.hidden_loss == "var_mse_split", teacher_cache=cache)
            print(f"online: {len(targets)} samples from {len(args.runs)} runs; skipped {targets.skipped}", flush=True)
            if cache is not None:
                missing = cache.missing(entry.id for entry in targets.entries)
                if missing:
                    raise ValueError(f"--teacher-cache {args.teacher_cache} lacks {len(missing)} of {len(targets)} samples "
                                     f"(e.g. {missing[:3]}); run python -m student.online cache-teacher on the same --runs")
                print(f"online: teacher hidden from the cache {args.teacher_cache}; the teacher is not loaded", flush=True)
            for sample_id, reason in list(targets.errors.items())[:5]:
                print(f"warning: sample {sample_id!r} was skipped: {reason}", file=sys.stderr)
        else:
            targets = TargetSet(args.targets, _main_ids(teacher_dir), teacher_revision=revision, max_rows=args.max_rows,
                                prompt_split=splitter.split if splitter else None)
    except (ValueError, OSError) as error:  # 学生目录、教师目录、target 格式或 warmup 不合法：拒绝
        print(f"error: {error}", file=sys.stderr)
        return 2
    train_idx, val_all = targets.split(args.val_percent)
    val_idx = pick_by_id(targets.entries, val_all, args.val_max)
    if not train_idx:
        print("error: no train samples (every sample is in val or was skipped)", file=sys.stderr)
        return 2
    if not val_idx:
        print("error: val is empty; raise --val-percent or add samples", file=sys.stderr)
        return 2
    if args.train_require_ref:
        train_idx = [i for i in train_idx if (targets.entries[i].ref_source or "none") != "none"]
        if not train_idx:
            print("error: no train samples with a reference", file=sys.stderr)
            return 2
    var_idx = pick_by_id(targets.entries, train_idx, args.hidden_var_sample) if args.hidden_var_sample > 0 else train_idx
    if online:
        # 占位：教师装好后才有真值（_online_stats），在建训练器之前换上
        hidden_var = (1.0, 1.0) if args.hidden_loss == "var_mse_split" else 1.0
    elif args.hidden_loss == "var_mse_split":
        hidden_var = _compute_hidden_var_split(targets, var_idx, _semantic_range(teacher_dir))
    elif args.hidden_loss in ("var_mse", "var_mse_all"):
        hidden_var = _compute_hidden_var(targets, var_idx, all_rows=(args.hidden_loss == "var_mse_all"))
    else:
        hidden_var = None
    try:
        config = TrainConfig(
            total_steps=args.steps,
            lr=args.lr,
            warmup_steps=args.warmup,
            loss_weights=loss_weights,
            grad_checkpointing=not args.no_grad_checkpointing,
            hidden_mode=args.hidden_loss,
            hidden_var=hidden_var,
            gen_hidden_mult=args.gen_hidden_mult,
            table_lr_mult=args.table_lr_mult,
            table_weight_decay=args.table_wd,
            span_mask=_parse_span_mask(args.span_mask),
            span_mask_prob=_parse_span_mask_prob(args.span_mask),
            train_decoder=args.train_decoder,
            decoder_lr=args.decoder_lr,
            tower_lr=args.tower_lr,
            pack_rows=args.pack_rows,
            audio_jitter=args.audio_jitter,
            jitter_seed=args.seed,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    plan = BatchPlan([targets.entries[i].rows for i in train_idx], args.micro_batch_rows, args.seed)
    fingerprint = {
        "targets": [Path(path).resolve().as_posix() for path in args.targets or []],
        "train": _summary([targets.entries[i] for i in train_idx]),
        "val": _summary([targets.entries[i] for i in val_idx]),
        "seed": args.seed,
        "micro_batch_rows": args.micro_batch_rows,
        "step_rows": args.step_rows,
        "max_rows": args.max_rows,
        "val_percent": float(args.val_percent),
        "val_max": args.val_max,
        "lr": float(args.lr),
        "warmup": args.warmup,
        "steps": args.steps,
        "lora": lora,
    }
    if args.span_mask:
        fingerprint["span_mask"] = args.span_mask
    if char_split:
        fingerprint["char_split"] = True
    if v3:
        fingerprint["text"] = "gemma"
        if init_v2.get("atomic"):
            fingerprint["atomic"] = True
        if init_v2.get("latin"):
            fingerprint["latin"] = init_v2["latin"]
    if char_rows:
        fingerprint["char_rows"] = True
    if online:
        fingerprint["runs"] = [Path(path).resolve().as_posix() for path in args.runs]
    if args.audio_jitter:
        fingerprint["audio_jitter"] = float(args.audio_jitter)
    window = args.sliding_window if args.sliding_window is not None else init_meta.get("sliding_window")
    if window is not None and int(window) != GEMMA_SLIDING_WINDOW:  # 原生值不写进指纹：加这一项之前的运行照样能续
        fingerprint["sliding_window"] = int(window)
    tower_lora = None if args.no_tower_lora else init_meta.get("tower_lora")
    if tower_lora is None and args.tower_lora_rank:
        rank = int(args.tower_lora_rank)
        tower_lora = {"rank": rank, "alpha": float(args.tower_lora_alpha or rank)}
    if tower_lora is not None:
        fingerprint["tower_lora"] = tower_lora
        fingerprint["tower_lr"] = args.tower_lr
    if args.train_decoder:  # 合进基座的 LoRA 记在 merged_lora，这次运行本身没有 LoRA
        fingerprint.update(train_decoder=True, decoder_lr=float(args.decoder_lr), merged_lora=lora, lora=None)
    if args.hidden_loss != "cosine" or loss_weights != (1.0, 1.0, 1.0) or args.calibrate_hidden_weight:
        fingerprint["hidden_loss"] = args.hidden_loss
        fingerprint["loss_weights"] = list(loss_weights)
        fingerprint["calibrate_hidden_weight"] = bool(args.calibrate_hidden_weight)
    if args.gen_hidden_mult != 1.0:  # 默认 1 不写进指纹：加这一项之前的运行指纹不变，照样能续
        fingerprint["gen_hidden_mult"] = float(args.gen_hidden_mult)
    if latest is not None:
        saved = torch.load(latest[1] / STATE, map_location="cpu")["extra"].get("config")
        if saved is None:
            print(f"error: {latest[1]} has no run config, so it cannot be resumed", file=sys.stderr)
            return 2
        differences = _differences(saved, fingerprint)
        if differences:
            print(f"error: cannot resume {latest[1]}: this command differs from the run", file=sys.stderr)
            for line in differences:
                print(f"  {line}", file=sys.stderr)
            return 2
    try:
        config = _rescheduled(config, saved.get("reschedule") if latest is not None else None, args.reschedule_steps,
                              None if latest is None else latest[0])
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if config.reschedule:
        fingerprint["reschedule"] = [list(segment) for segment in config.reschedule]  # 存进之后每个 checkpoint
        args.steps = config.reschedule[-1][1]  # 训到新的总步数为止
        print(f"reschedule: from step {config.reschedule[-1][0]} the lr factor goes from {config.reschedule[-1][2]:.4f} "
              f"to 0.1 at step {args.steps}", flush=True)

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    try:
        if cuda:
            from teacher.engine import cap_device_memory, gpu_headroom_gib

            cap_device_memory(device, gpu_headroom_gib())  # 权重装进来之前先封顶
        model, model_meta = load_model(source, args.device, tower_lora=not args.no_tower_lora, sliding_window=window)
        if lora is not None and lora_config(model.backbone) is None:  # 来源没有 LoRA：这里新加一套（seed 用 --seed）
            apply_lora(
                model.backbone,
                rank=lora["rank"],
                alpha=lora["alpha"],
                layers=lora["layers"],
                seed=args.seed,
                targets=lora.get("targets"),
            )
        if args.train_decoder:
            from student.lora import merge_lora

            merged = merge_lora(model.backbone)
            print(f"train_decoder: merged {merged} LoRA modules into the base", flush=True)
            master_cpu = args.decoder_master == "cpu" or (
                args.decoder_master == "auto" and device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 30 * 2**30
            )
            if master_cpu:
                config = dataclasses.replace(config, decoder_master_device="cpu")
            print(f"train_decoder: fp32 master weights and optimizer state {'on the CPU (fused AdamW)' if master_cpu else 'on the card (AdamW8bit)'}", flush=True)
        # 冻结的 text_ple（V2/V3 输入，约 4.7 GiB）：在线蒸馏（卡上还有教师）或小于 50 GiB 的卡挪到 CPU，各级训练都一样
        offload = args.offload_text_ple == "on" or (args.offload_text_ple == "auto" and ((online and not args.teacher_cache) or (
            device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 50 * 2**30)))
        offload = offload and hasattr(model.backbone.input_projection, "offload_text_ple")  # 只有 V2/V3 输入有这张表
        if offload:
            model.backbone.input_projection.offload_text_ple()
        print(f"text_ple {'offloaded to CPU' if offload else 'kept on the card'}", flush=True)
        if tower_lora is not None and getattr(model.audio_decoder, "lora", None) is None:  # 来源没有：新加一套
            from student.lora import apply_tower_lora

            apply_tower_lora(model.audio_decoder, rank=tower_lora["rank"], alpha=tower_lora["alpha"], seed=args.seed)
        if char_split:
            model.backbone.input_projection.char_split = True  # save_student 据此写进 student.json
        if splitter is not None:
            model.prompt_transform = splitter.prompt
        stats = None
        if online:
            from student.online import OnlineTeacher
            from teacher.teacher_forced import BATCH_MAX_LENGTH

            teacher = None if args.teacher_cache else OnlineTeacher.load(
                teacher_dir, args.device, model, max_rows=max(args.micro_batch_rows, BATCH_MAX_LENGTH))
            stats = _online_stats(args, run, targets, train_idx, val_idx, teacher, model, fresh=latest is None)
            hidden_var = stats["hidden_var"]
            config = dataclasses.replace(config, hidden_var=hidden_var)
        trainer = Level1Trainer(model, config, model_meta)
        if online:
            trainer.teacher = teacher
        if args.train_decoder:
            count = sum(param.numel() for param in trainer.decoder_params)
            print(f"train_decoder: {count:,} decoder parameters, decoder_lr {args.decoder_lr:g}", flush=True)
    except (ValueError, OSError) as error:  # 装不上（格式或形状不对、投影没有可训练参数、显存设置不合法）：拒绝
        print(f"error: {error}", file=sys.stderr)
        return 2
    def load_window(positions):  # 在后台线程里读这一步的样本；第二项是它花的秒数
        began = time.perf_counter()
        micro = [[targets[train_idx[j]] for j in batch] for batch in positions]
        return micro, time.perf_counter() - began

    if args.measure_steps is not None:
        return _measure(args, trainer, plan, load_window, device)
    val_sample = stats["val"].__getitem__ if online else targets.__getitem__  # 在线：教师的音频预测行已经算好，留在 CPU 上
    val_batches = [
        [val_sample(val_idx[j]) for j in batch]
        for batch in _in_order([targets.entries[i].rows for i in val_idx], args.micro_batch_rows)
    ]
    val_groups = {}
    for name, keep in (("val_ref", lambda e: (e.ref_source or "none") != "none"), ("val_noref", lambda e: (e.ref_source or "none") == "none")):
        part = [i for i in val_idx if keep(targets.entries[i])]
        if part:
            val_groups[name] = [
                [val_sample(part[j]) for j in batch]
                for batch in _in_order([targets.entries[i].rows for i in part], args.micro_batch_rows)
            ]
    probe = {}
    if args.textdep_probe:  # {id: 置换文本的 prompt}；只留 targets 里有的
        index_of = {entry.id: i for i, entry in enumerate(targets.entries)}
        probe = {k: (index_of[k], v) for k, v in torch.load(args.textdep_probe).items() if k in index_of}
        if splitter:  # 置换文本的 prompt 也要拆，和正确文本同一网格规则
            probe = {k: (i, splitter.prompt(v.long())) for k, (i, v) in probe.items()}
    # 在装 checkpoint 之前算：它用不用随机数都会被装回的状态覆盖。在线模式用教师网格上的整条 hidden（val 里留的只有音频预测行）
    reference = trainer.teacher_reference([stats["val_full"]] if online else val_batches)
    if online:
        del stats["val_full"]
    best = {"loss": None, "step": None}  # best/ 按 val 总 loss 最低挑：只看 cos 会停在最小二乘起点上（它的 cos 本来就高）

    def extra_of(cursor):
        return {
            "epoch": cursor[0],
            "index": cursor[1],
            "best_loss": best["loss"],
            "best_step": best["step"],
            "config": fingerprint,
        }

    def record_eval(step, cursor):
        result = trainer.evaluate(val_batches)
        for name, group in val_groups.items():  # 有参考 / 无参考分开报（判据只看有参考的那组）
            result[name] = trainer.evaluate(group)
        if probe:
            result["textdep"] = _textdep(trainer, targets, probe)
            print(f"eval {step}: textdep d10 {result['textdep']['d10']:.3f} dall {result['textdep']['dall']:.3f}", flush=True)
        _append(run / EVAL, {"step": step, **result})
        if best["loss"] is None or result["loss"] < best["loss"]:
            best["loss"], best["step"] = result["loss"], step
            trainer.save_checkpoint(run / BEST, extra_of(cursor), decoder_state=False)
        _plot(run, reference, baseline)

    calibration = None
    if latest is None:
        warning = _val_percent_warning(Path(args.init), args.val_percent)
        if warning:
            print(warning, file=sys.stderr)
        if args.calibrate_hidden_weight:
            first_positions, _ = next(_windows(plan, args.step_rows, (0, 0)))
            first_micro = load_window(first_positions)[0]
            cal_wh, norm_h, norm_task = trainer.calibrate_hidden_weight(first_micro, ratio=args.calibrate_hidden_ratio)
            trainer.config.loss_weights = (cal_wh, trainer.config.loss_weights[1], trainer.config.loss_weights[2])
            calibration = {
                "calibrated_hidden_weight": cal_wh,
                "target_ratio": args.calibrate_hidden_ratio,
                "output_proj_grad_norm_hidden": norm_h,
                "output_proj_grad_norm_task": norm_task,
                "loss_weights": list(trainer.config.loss_weights),
            }
            print(
                f"calibrated hidden weight: {cal_wh:.4f} (ratio={args.calibrate_hidden_ratio}, grad norm hidden={norm_h:.4f}, task={norm_task:.4f})",
                flush=True,
            )
        try:  # 开训时算一次，写进 run.json；续训时从 run.json 读回来
            if online:
                baseline = stats["baseline"]  # _online_stats 用同一个函数在取的那些样本上算的（或 --hidden-var-from 的）
            else:
                baseline = trivial_baseline(
                    targets,
                    train_idx,
                    val_idx,
                    semantic=range(model.config.semantic_start_token_id, model.config.semantic_end_token_id + 1),
                    codebook_size=model.config.audio_decoder.vocab_size,
                    main_weight=_main_weight(model),
                )
        except ValueError as error:  # 训练集缺某类行：基线算不出来，拒绝，什么都不写
            print(f"error: {error}", file=sys.stderr)
            return 2
        run.mkdir(parents=True, exist_ok=True)
        for stale in (LOG, EVAL):  # 没有 checkpoint 的旧日志只属于没存过盘的那次
            (run / stale).unlink(missing_ok=True)
        _clear(run / BEST)
        _write_run_json(
            run, args, fingerprint, targets, revision, init_meta, len(val_all), reference, baseline,
            hidden_var=hidden_var, calibration=calibration, online=stats["record"] if online else None,
        )
        start, cursor = 0, (0, 0)
        record_eval(0, cursor)
    else:
        baseline = _read_baseline(run)  # 续训不重算：从 run.json 读回开训时算的那个
        if args.calibrate_hidden_weight:
            saved_cal = json.loads((run / RUN_JSON).read_text(encoding="utf-8")).get("calibration")
            if saved_cal and "loss_weights" in saved_cal:
                trainer.config.loss_weights = tuple(saved_cal["loss_weights"])
        extra = trainer.load_checkpoint(latest[1])
        start, cursor = trainer.step_count, (extra["epoch"], extra["index"])
        # 按 cos 挑 best 时存的 checkpoint 没有 best_loss：续下去从下一次 eval 重新挑
        best.update(loss=extra.get("best_loss"), step=extra["best_step"])
        _keep_until(run / LOG, start)  # 检查点之后的旧行（那些步没有存下来）去掉
        _keep_until(run / EVAL, start)
    if start >= args.steps:
        print(f"nothing to do: the run is at step {start} of {args.steps}")
        return 0

    windows = _windows(plan, args.step_rows, cursor)
    try:
        with ThreadPoolExecutor(max_workers=1) as reader:
            current = next(windows)
            pending = reader.submit(load_window, current[0])
            for step in range(start + 1, args.steps + 1):
                positions, cursor = current  # 本步的批次，和本步结束时的游标
                micro = pending.result()[0]
                if step < args.steps:  # GPU 算这一步时读下一步，只预读一步
                    current = next(windows)
                    pending = reader.submit(load_window, current[0])
                rows = sum(plan.lengths[j] for batch in positions for j in batch)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                began = time.perf_counter()
                try:
                    report = trainer.step(micro)
                except NonFiniteError as error:
                    ids = [targets.entries[train_idx[j]].id for batch in positions for j in batch]
                    print(f"error: non-finite at step {step}: {error}; samples in this step: {', '.join(ids)}", file=sys.stderr)
                    return 1
                seconds = time.perf_counter() - began
                peak = torch.cuda.max_memory_allocated(device) / GIB if cuda else None
                _append(run / LOG, {**report, "seconds": round(seconds, 3), "rows": rows, "peak_mem_gib": peak})
                r2_part = f" r2 {report['r2']:.4f}" if "r2" in report else f" cos {report['cos']:.4f}"
                print(
                    f"step {step}/{args.steps} loss {report['loss']:.4f} hidden {report['hidden']:.4f} "
                    f"code0 {report['code0']:.4f} codebook {report['codebook']:.4f}{r2_part} "
                    f"lr {report['lr']:.2e} {seconds:.1f}s",
                    flush=True,
                )
                if step % args.eval_every == 0 or step == args.steps:
                    record_eval(step, cursor)
                stop_requested = (run / STOP).exists()
                stop_now = args.stop_after_step is not None and step >= args.stop_after_step
                if step == args.steps or step % args.save_every == 0 or stop_requested or stop_now:
                    trainer.save_checkpoint(run / CHECKPOINTS / f"step-{step:06d}", extra_of(cursor))
                    _prune(run / CHECKPOINTS, args.keep)
                if stop_requested:
                    (run / STOP).unlink(missing_ok=True)  # 停过一次就删掉，续训不会再停在第一步
                    print(f"stopped after step {step}: {STOP} file", flush=True)
                    return 0
                if stop_now:
                    print(f"stopped after step {step}: --stop-after-step", flush=True)
                    return 0
    except KeyboardInterrupt:
        print(f"interrupted during step {trainer.step_count + 1}; that step is dropped and nothing was saved", file=sys.stderr)
        return 130
    return 0


def _val_percent_warning(init: Path, val_percent: float) -> str | None:
    """--init 的输出投影是在它自己的 train 子集上拟合的：那次的 val_percent 小于本次训练的，本次 val 里有一部分样本进过那次拟合。只提示，不拒绝。"""
    path = init / INIT_OUTPUT_REPORT
    if not path.is_file():
        return None
    fit_val = json.loads(path.read_text(encoding="utf-8")).get("val_percent")  # 老报告可能没有这一项
    if fit_val is None or fit_val >= val_percent:
        return None
    return (
        f"warning: --init's output projection was fit with val_percent {fit_val}, below this run's {val_percent}; "
        "some of this run's val samples went into that fit"
    )


def _check_args(args) -> str | None:
    for name in ("steps", "micro_batch_rows", "step_rows", "max_rows", "val_max", "eval_every", "save_every", "keep", "eta_minutes"):
        if getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be at least 1; got {getattr(args, name)}"
    if args.warmup < 0:
        return f"--warmup must not be negative; got {args.warmup}"
    if not args.lr > 0:
        return f"--lr must be positive; got {args.lr}"
    if not 0 <= args.val_percent <= 100:
        return f"--val-percent must be between 0 and 100; got {args.val_percent}"
    if args.stop_after_step is not None and args.stop_after_step < 1:
        return f"--stop-after-step must be at least 1; got {args.stop_after_step}"
    if args.lora_rank is not None and args.lora_rank < 1:
        return f"--lora-rank must be at least 1; got {args.lora_rank}"
    online = args.online_teacher is not None
    if online != (args.runs is not None) or online == (args.targets is not None):
        return "give either --targets DIR ... (offline targets) or --online-teacher CHECKPOINT with --runs RUN ... (online)"
    if online and args.hidden_loss not in (None, "var_mse", "var_mse_split"):
        return f"online mode takes --hidden-loss var_mse (audio prediction rows) or var_mse_split (every row); got {args.hidden_loss}"
    if online and args.offload_text_ple == "off" and not args.teacher_cache:
        return "online mode keeps text_ple on the CPU; --offload-text-ple off is not available (it is with --teacher-cache)"
    if args.teacher_cache and not online:
        return "--teacher-cache is for online mode (--online-teacher with --runs)"
    if args.teacher_cache:
        cache_meta = Path(args.teacher_cache, "meta.json")
        cache_rows = json.loads(cache_meta.read_text(encoding="utf-8")).get("rows", "tail") if cache_meta.is_file() else "tail"
        if args.hidden_loss == "var_mse_split" and cache_rows != "full":
            return "--teacher-cache holds the audio prediction rows only (rows tail); --hidden-loss var_mse_split needs a --rows full cache"
        if cache_rows != "full" and not args.hidden_var_from:
            return "--teacher-cache (rows tail) needs --hidden-var-from RUN.json (the hidden variance and baseline of a run on the same teacher)"
    if online and args.online_stats_samples < 1:
        return f"--online-stats-samples must be at least 1; got {args.online_stats_samples}"
    if not online:
        for name in ("ref_codes", "online_index", "hidden_var_from"):
            if getattr(args, name) is not None:
                return f"--{name.replace('_', '-')} is for online mode (--online-teacher with --runs)"
    if args.sliding_window is not None and args.sliding_window < 1:
        return f"--sliding-window must be positive; got {args.sliding_window}"
    if not 0 <= args.audio_jitter < 1:
        return f"--audio-jitter must be in [0, 1); got {args.audio_jitter}"
    if args.no_tower_lora and args.tower_lora_rank:
        return "--no-tower-lora and --tower-lora-rank cannot be combined"
    if args.measure_steps is not None and args.measure_steps < 1:
        return f"--measure-steps must be at least 1; got {args.measure_steps}"
    return None


def _main_weight(model):
    """lm_head 的 main 候选行（eos、语义段、分隔符），fp32：教师的 main 分布由它从教师 hidden 现算。"""
    import torch

    from teacher.teacher_forced import audio_separator_id, main_candidate_ids

    lm_head = model.backbone.lm_head
    ids = main_candidate_ids(model.config, audio_separator_id(model)).to(lm_head.weight.device)
    return lm_head.weight.detach().index_select(0, ids).to(dtype=torch.float32)


class _Memory:
    """内存里的一组离线格式样本，给 trivial_baseline 当 targets 用（entries 只用 id，按下标取样本）。"""

    def __init__(self, entries, samples) -> None:
        self.entries, self.samples = entries, samples

    def __getitem__(self, index):
        return self.samples[index]


def _offline_samples(targets, indices, teacher, chunk: int = 64):
    """targets 里这些下标的样本，教师前向成离线格式（教师网格上的整条 hidden，在 CPU 上）：返回 (没有 hidden 的原样本, 离线格式的)。"""
    plain = list(_read_ahead(targets, indices))
    if teacher is None:  # 教师缓存：整条 hidden 从缓存读（只有 val 样本存了整条）
        return plain, [targets.cached_full(i) for i in indices]
    full = []
    for start in range(0, len(plain), chunk):  # 一次只让这么多条的 hidden 留在卡上
        full += teacher.offline_samples(plain[start : start + chunk])
    return plain, full


def _online_stats(args, run, targets, train_idx, val_idx, teacher, model, *, fresh: bool) -> dict:
    """在线模式没有离线 target 可读的那几样，教师前向现算：
    val：{下标: 样本}，带教师的音频预测行，在 CPU 上（每次 eval 复用，不再过教师）；val_full：同一批的离线格式，教师参照用。
    hidden_var、baseline：开训时（fresh）按 id 哈希取 --online-stats-samples 条训练样本，照离线的 _compute_hidden_var 和
    trivial_baseline 算；给了 --hidden-var-from 就读那个 run.json 的；续训读自己 run.json 的。--measure-steps 时不算 val 和基线。
    record：写进 run.json 的 online 一节。"""
    from student.baselines import trivial_baseline
    from student.data import pick_by_id
    from student.online import tail_sample

    measuring = args.measure_steps is not None
    split = args.hidden_loss == "var_mse_split"
    out = {"val": {}, "val_full": [], "baseline": None}
    if not measuring:
        plain, full = _offline_samples(targets, val_idx, teacher)
        out["val"] = {index: tail_sample(sample, whole) for index, sample, whole in zip(val_idx, plain, full)}
        out["val_full"] = full
    record = {"teacher": str(args.online_teacher), "runs": [str(path) for path in args.runs], "ref_codes": args.ref_codes,
              "teacher_cache": args.teacher_cache}
    source = None if fresh or measuring else run / RUN_JSON
    if args.hidden_var_from and (fresh or measuring):
        source = Path(args.hidden_var_from)
    if source is not None:
        saved = json.loads(source.read_text(encoding="utf-8"))
        value = saved.get("hidden_var")
        if split:
            if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value)):
                raise ValueError(f"{source} has no (text, audio) hidden_var pair (it must come from a var_mse_split run)")
            value = (float(value[0]), float(value[1]))
        elif isinstance(value, (int, float)):
            value = float(value)
        else:
            raise ValueError(f"{source} has no single hidden_var (it must come from a var_mse run)")
        out["hidden_var"], out["baseline"] = value, saved.get("trivial_baseline")
        record["hidden_var_from"] = str(source)
    else:
        picked = pick_by_id(targets.entries, train_idx, args.online_stats_samples)
        _, train_full = _offline_samples(targets, picked, teacher)
        if split:  # 文本/控制行和音频行各自的方差，同离线 --hidden-loss var_mse_split
            semantic = (model.config.semantic_start_token_id, model.config.semantic_end_token_id)
            out["hidden_var"] = _compute_hidden_var_split(train_full, list(range(len(train_full))), semantic)
        else:
            out["hidden_var"] = _compute_hidden_var(train_full, list(range(len(train_full))))
        record["stats_samples"] = len(picked)
        if not measuring:
            entries = [targets.entries[i] for i in picked] + [targets.entries[i] for i in val_idx]
            out["baseline"] = trivial_baseline(
                _Memory(entries, train_full + out["val_full"]),
                list(range(len(picked))),
                list(range(len(picked), len(entries))),
                semantic=range(model.config.semantic_start_token_id, model.config.semantic_end_token_id + 1),
                codebook_size=model.config.audio_decoder.vocab_size,
                main_weight=_main_weight(model),
            )
    out["record"] = record
    return out


def _measure(args, trainer, plan, load_window, device) -> int:
    """--measure-steps：从第 0 个 epoch 的头上跑 N 个优化步，和正式循环一样后台预读一步。每步一行：
    data_ms（后台线程备这一步数据的耗时）、wait_ms（主线程等它的时间，卡在这段时间里空着）、teacher_ms（教师前向）、
    student_fwd_bwd_ms（学生前向加反向，含头）、optim_ms（裁剪和优化器）、峰值显存、rows_per_s（行数 ÷ (wait + step)）。
    CUDA 上每个计时点先等卡上的活做完。不写 RUN_DIR 里的日志和 checkpoint，不 eval。"""
    import torch

    from student.trainer import NonFiniteError

    cuda = device.type == "cuda"
    trainer.timed = True
    if cuda:
        print(f"measure: {torch.cuda.memory_allocated(device) / GIB:.2f} GiB allocated before the first step "
              f"({torch.cuda.memory_reserved(device) / GIB:.2f} reserved)", flush=True)
    windows = _windows(plan, args.step_rows, (0, 0))
    with ThreadPoolExecutor(max_workers=1) as reader:
        current = next(windows)
        pending = reader.submit(load_window, current[0])
        for step in range(1, args.measure_steps + 1):
            positions = current[0]
            began = time.perf_counter()
            micro, data_s = pending.result()
            wait_s = time.perf_counter() - began
            if step < args.measure_steps:
                current = next(windows)
                pending = reader.submit(load_window, current[0])
            rows = sum(plan.lengths[j] for batch in positions for j in batch)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            trainer.seconds.update(dict.fromkeys(trainer.seconds, 0.0))
            began = trainer._now()
            try:
                report = trainer.step(micro)
            except NonFiniteError as error:
                print(f"error: non-finite at measure step {step}: {error}", file=sys.stderr)
                return 1
            step_s = trainer._now() - began
            teacher_s, student_s = trainer.seconds["teacher"], trainer.seconds["student"]
            peak = f"{torch.cuda.max_memory_allocated(device) / GIB:.2f}" if cuda else "n/a"
            reserved = f"{torch.cuda.max_memory_reserved(device) / GIB:.2f}" if cuda else "n/a"
            print(
                f"measure step {step}/{args.measure_steps}: rows {rows} samples {sum(len(batch) for batch in micro)} "
                f"micro_batches {len(micro)} data_ms {data_s * 1e3:.0f} wait_ms {wait_s * 1e3:.0f} teacher_ms {teacher_s * 1e3:.0f} "
                f"student_fwd_bwd_ms {student_s * 1e3:.0f} (backbone_fwd_ms {trainer.seconds['backbone_fwd'] * 1e3:.0f} "
                f"heads_ms {trainer.seconds['heads'] * 1e3:.0f} backbone_bwd_ms {trainer.seconds['backbone_bwd'] * 1e3:.0f}) "
                f"optim_ms {(step_s - teacher_s - student_s) * 1e3:.0f} "
                f"step_ms {step_s * 1e3:.0f} peak_alloc_gib {peak} peak_reserved_gib {reserved} "
                f"rows_per_s {rows / (wait_s + step_s):.0f} loss {report['loss']:.4f}",
                flush=True,
            )
    return 0


def _layer_range(text: str) -> list[int]:
    """A-B（两端都含）-> [A, ..., B]。格式不对，或 A 大于 B：报错。"""
    match = re.fullmatch(r"(\d+)-(\d+)", text.strip())
    if match is None or int(match.group(1)) > int(match.group(2)):
        raise ValueError(f"--lora-layers must be A-B with A <= B (both ends included); got {text!r}")
    return list(range(int(match.group(1)), int(match.group(2)) + 1))


def _parse_span_mask(text: str | None):
    if not text:
        return None
    ratio, lo, hi = text.split(",")[:3]
    return (float(ratio), int(lo), int(hi))


def _parse_span_mask_prob(text: str | None) -> float:
    parts = (text or "").split(",")
    return float(parts[3]) if len(parts) > 3 else 1.0


def _textdep(trainer, targets, probe: dict) -> dict:
    """置换文本后 code0 NLL 的涨幅（前 10 帧 d10、全部帧 dall），对各条取平均。教师在 val-ref16 上约 4.1 / 2.5。"""
    d10, dall = [], []
    for index, wrong_prompt in probe.values():
        sample = targets[index]
        frames = int(sample.codes.shape[1])
        right = trainer.code0_nll(sample.prompt, sample.codes)[:frames]
        wrong = trainer.code0_nll(wrong_prompt.long(), sample.codes)[:frames]
        d10.append(float(wrong[:10].mean() - right[:10].mean()))
        dall.append(float(wrong.mean() - right.mean()))
    return {"d10": sum(d10) / len(d10), "dall": sum(dall) / len(dall), "n": len(d10)}


def _parse_loss_weights(text: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--loss-weights must be three comma-separated numbers (hidden,code0,codebook); got {text!r}")
    values = tuple(float(p) for p in parts)
    if any(not (v >= 0 and v == v and v != float("inf")) for v in values):
        raise ValueError(f"--loss-weights values must be non-negative finite numbers; got {values}")
    return values  # type: ignore[return-value]


def _semantic_range(teacher_dir) -> tuple[int, int]:
    cfg = json.loads((Path(teacher_dir) / "config.json").read_text(encoding="utf-8"))
    return int(cfg["semantic_start_token_id"]), int(cfg["semantic_end_token_id"])


def _read_ahead(targets, indices: list[int], threads: int = 8):
    """targets[i] in order, read by a few threads ahead of the consumer (the reads are file I/O and safetensors parsing)."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(targets.__getitem__, indices)


def _compute_hidden_var_split(targets, indices: list[int], semantic: tuple[int, int]) -> tuple[float, float]:
    """(文本/控制行, 音频行) 教师 hidden 各自的中心化总方差。音频行 = prompt 里的语义行 + 全部生成行。"""
    import torch

    from student.data import teacher_prompt  # hidden 在教师网格上：拆字样本取拆前的 prompt

    acc = {False: [0, None, 0.0], True: [0, None, 0.0]}
    for sample in _read_ahead(targets, indices):
        h = sample.hidden.double()
        main = teacher_prompt(sample)[:, 0]
        prompt_audio = (main >= semantic[0]) & (main <= semantic[1])
        audio = torch.cat([prompt_audio, torch.ones(h.shape[0] - prompt_audio.shape[0], dtype=torch.bool)])
        for kind in (False, True):
            part = h[audio == kind]
            if part.shape[0] == 0:
                continue
            a = acc[kind]
            a[0] += part.shape[0]
            a[1] = part.sum(dim=0) if a[1] is None else a[1] + part.sum(dim=0)
            a[2] += float((part * part).sum().item())
    out = []
    for kind in (False, True):
        n, s1, sq = acc[kind]
        if n < 1:
            raise ValueError("cannot compute split hidden variance: a row kind is missing")
        mu = s1 / n
        out.append(sq / n - float(mu.dot(mu).item()))
    return out[0], out[1]


def _compute_hidden_var(targets, indices: list[int], *, all_rows: bool = False) -> float:
    """训练集教师 hidden 的中心化总方差 E[||h - mu||^2]（float64）。
    all_rows=False 时只取音频预测行 hidden[rows_prompt - 1:]；all_rows=True 时取全部 L 行。"""
    import torch

    from student.data import teacher_prompt  # hidden 在教师网格上：拆字样本取拆前的 prompt

    n_rows = 0
    s1 = None
    norm_sq = 0.0
    for sample in _read_ahead(targets, indices):
        h = sample.hidden.double() if all_rows else sample.hidden[int(teacher_prompt(sample).shape[0]) - 1 :].double()
        if s1 is None:
            s1 = torch.zeros(h.shape[1], dtype=torch.float64)
        n_rows += h.shape[0]
        s1 += h.sum(dim=0)
        norm_sq += float((h * h).sum().item())
    if n_rows < 1 or s1 is None:
        raise ValueError("cannot compute hidden variance: no hidden rows")
    mu = s1 / n_rows
    var = (norm_sq / n_rows) - float(mu.dot(mu).item())
    if not (var > 0):
        raise ValueError(f"teacher hidden variance must be positive; got {var}")
    return float(var)


def _lora_config(args, source: dict | None) -> dict | None:
    """这次运行的 LoRA 配置，None 表示没有。来源（--init，或续训的 checkpoint）自带 LoRA 时沿用它，命令行给出的 LoRA 参数
    只和它核对（没给的不比，也不套默认值）。来源没有 LoRA 时，由 --lora-rank 新加一套：层号缺省 12-23，alpha 缺省等于 rank。"""
    from student.lora import TARGETS, resolve_targets

    layers = None if args.lora_layers is None else _layer_range(args.lora_layers)
    targets = None if args.lora_targets is None else list(resolve_targets(args.lora_targets))
    if source is not None:
        saved_targets = source.get("targets") or list(TARGETS)
        given = (
            ("--lora-rank", args.lora_rank, source["rank"]),
            ("--lora-layers", layers, source["layers"]),
            ("--lora-alpha", args.lora_alpha, source["alpha"]),
            ("--lora-targets", targets, saved_targets),
        )
        for flag, value, saved in given:
            if value is not None and value != saved:
                raise ValueError(f"{flag} {value} differs from the LoRA in the source ({saved})")
        return source
    if args.lora_rank is None:
        if layers is not None or args.lora_alpha is not None or targets is not None:
            raise ValueError("--lora-layers, --lora-alpha, and --lora-targets need --lora-rank: neither --init nor the command has LoRA")
        return None
    cfg = {
        "rank": args.lora_rank,
        "alpha": float(args.lora_rank if args.lora_alpha is None else args.lora_alpha),
        "layers": layers or _layer_range(DEFAULT_LORA_LAYERS),
    }
    if targets is not None and tuple(targets) != TARGETS:
        cfg["targets"] = targets
    return cfg


def _main_ids(teacher_dir: Path) -> list[int]:
    """teacher 的 main 词表：只读 config.json，不装权重（和 07 写进 meta.json 的 main_ids 比对）。"""
    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from teacher.load import plain_config
    from teacher.teacher_forced import main_candidate_ids

    data = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    return main_candidate_ids(FishOmniConfig.from_dict(plain_config(data)), _separator_id(teacher_dir)).tolist()


def _separator_id(teacher_dir: Path) -> int | None:
    """tokenizer.json 里 <|audio_separator|> 的 id（added_tokens）；没有这个文件或这个 token 时 None。"""
    from teacher.teacher_forced import AUDIO_SEPARATOR

    path = teacher_dir / "tokenizer.json"
    if not path.is_file():
        return None
    added = json.loads(path.read_text(encoding="utf-8")).get("added_tokens") or []
    return next((int(t["id"]) for t in added if t.get("content") == AUDIO_SEPARATOR), None)


def _summary(entries) -> dict:
    """一组样本的 (id, 行数) 摘要：条数和 sha256。续训时比它，就知道 train 或 val 子集变没变。"""
    text = "".join(f"{entry.id}:{entry.rows}\n" for entry in entries)
    return {"count": len(entries), "digest": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def _differences(saved: dict, now: dict) -> list[str]:
    lines = []
    for key in RESUME_KEYS:
        if saved.get(key) != now.get(key):
            lines.append(f"{key}: the run has {_show(saved.get(key))}, this command has {_show(now.get(key))}")
    return lines


def _show(value) -> str:
    if isinstance(value, dict) and "digest" in value:
        return f"{value['count']} samples (digest {value['digest'][:12]})"
    return repr(value)


def _in_order(lengths: list[int], max_batch_rows: int) -> list[list[int]]:
    """按次序分批（不打乱）：每批「最长行数 × 条数 ≤ max_batch_rows」，单条超过上限的自成一批。返回的是 lengths 的位置。"""
    batches, current, longest = [], [], 0
    for position, length in enumerate(lengths):
        if current and max(longest, length) * (len(current) + 1) > max_batch_rows:
            batches.append(current)
            current, longest = [], 0
        current.append(position)
        longest = max(longest, length)
    if current:
        batches.append(current)
    return batches


def _windows(plan, step_rows: int, cursor: tuple[int, int]):
    """逐个优化步的窗口：yield (窗口里的批次，每批是 train 子集的位置列表；窗口结束后的游标 (epoch, 批次序号))。
    一个窗口连续取批次，直到累计行数不小于 step_rows；一个 epoch 取完就接下一个。"""
    epoch, index = cursor
    batches = plan.batches(epoch)
    while True:
        window, rows = [], 0
        while rows < step_rows:
            if index >= len(batches):
                epoch, index = epoch + 1, 0
                batches = plan.batches(epoch)
            batch = batches[index]
            index += 1
            window.append(batch)
            rows += sum(plan.lengths[j] for j in batch)
        yield window, (epoch, index)


def _complete(path: Path) -> bool:
    return all((path / name).is_file() for name in ("student.json", "student.safetensors", STATE))


def _rescheduled(config, saved, steps, at):
    """config 带上续训改过的总步数：saved 是 checkpoint 里记的段（之前改过的），steps 是这次的 --reschedule-steps，at 是
    要续的 checkpoint 的步数。新的一段从 at 起，起点倍数取原曲线在 at 的值（曲线连续）；和最后一段的总步数相同时不加。"""
    from student.trainer import lr_factor

    config = dataclasses.replace(config, reschedule=tuple(tuple(segment) for segment in saved or ()))
    if steps is None:
        return config
    if at is None:
        raise ValueError("--reschedule-steps changes a run being resumed; this run has no checkpoint yet (use --steps)")
    if config.reschedule and config.reschedule[-1][1] == steps:
        return config
    if at < config.warmup_steps:
        raise ValueError(f"--reschedule-steps: the run is at step {at}, still in its {config.warmup_steps}-step warmup")
    if steps <= at:
        raise ValueError(f"--reschedule-steps {steps} must be past the checkpoint's step {at}")
    return dataclasses.replace(config, reschedule=config.reschedule + ((at, steps, lr_factor(config, at)),))


def _latest_checkpoint(directory: Path):
    """目录里最新的完整 checkpoint：(步数, 路径)。同一步有目录和 .old 时用目录；只剩 .old 时用 .old；.tmp 不看。"""
    if not directory.is_dir():
        return None
    found = {}
    for path in directory.iterdir():
        match = CHECKPOINT_NAME.fullmatch(path.name)
        if not match or not _complete(path):
            continue
        step = int(match.group(1))
        if match.group(2) is None:
            found[step] = path
        else:
            found.setdefault(step, path)
    if not found:
        return None
    step = max(found)
    return step, found[step]


def _prune(directory: Path, keep: int) -> None:
    """只留最近 keep 个 checkpoint（按步数），它们的 .old 一并删掉。"""
    steps = sorted({int(match.group(1)) for path in directory.iterdir() if (match := CHECKPOINT_NAME.fullmatch(path.name))})
    for step in steps[: max(0, len(steps) - keep)]:
        _clear(directory / f"step-{step:06d}")
        _clear(directory / f"step-{step:06d}.old")


def _clear(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _keep_until(path: Path, step: int) -> None:
    """去掉 step 之后的行（那些步没有存进 checkpoint）。"""
    rows = _read_rows(path)
    kept = [row for row in rows if row["step"] <= step]
    if len(kept) != len(rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")


def _write_run_json(
    run, args, fingerprint, targets, revision, init_meta, val_available, reference, baseline,
    *, hidden_var=None, calibration=None, online=None,
) -> None:
    init_report = Path(args.init) / "init_report.json"
    init_output_report = Path(args.init) / INIT_OUTPUT_REPORT
    record = {
        "args": vars(args),
        "config": fingerprint,
        "lora": fingerprint["lora"],  # 层号写全的 LoRA 配置（None 表示没有）
        "hidden_var": hidden_var,
        "calibration": calibration,
        "online": online,  # 在线模式：教师、运行目录、hidden_var 是怎么来的；离线模式 None
        "data": {
            "by_ability": dict(Counter(entry.ability or "(none)" for entry in targets.entries)),
            "train": fingerprint["train"]["count"],
            "val": fingerprint["val"]["count"],
            "val_available": val_available,
            "skipped": targets.skipped,
            "teacher_revision": revision,
            "teacher_checkpoint": init_meta["teacher_checkpoint"],
            "gemma_checkpoint": init_meta["gemma_checkpoint"],
        },
        "init": init_meta,
        "init_report": json.loads(init_report.read_text(encoding="utf-8")) if init_report.is_file() else None,
        "init_output_report": (
            json.loads(init_output_report.read_text(encoding="utf-8")) if init_output_report.is_file() else None
        ),
        "teacher_reference": reference,
        "trivial_baseline": baseline,
    }
    (run / RUN_JSON).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_baseline(run: Path) -> dict | None:
    """续训时从 run.json 读回开训时算的基线；没有这一项的老 RUN_DIR 返回 None（曲线上不画这条线）。"""
    path = run / RUN_JSON
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("trivial_baseline")


def _plot(run: Path, reference: dict, baseline: dict | None) -> None:
    """四张图：train loss，和 val 的 cos、code0 KL、codebook CE。灰虚线是教师参照，橙点线是什么都不学的基线（没有基线就不画）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trivial = baseline or {}
    log, evals = _read_rows(run / LOG), _read_rows(run / EVAL)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    use_r2 = any("r2" in row for row in evals)
    second_panel = (
        (axes[0, 1], "val hidden R²", [(row["step"], row["r2"]) for row in evals if "r2" in row], 1.0, 0.0)
        if use_r2
        else (axes[0, 1], "val cos", [(row["step"], row["cos"]) for row in evals], reference["cos"], trivial.get("cos"))
    )
    panels = (
        (axes[0, 0], "train loss", [(row["step"], row["loss"]) for row in log], None, None),
        second_panel,
        (axes[1, 0], "val code0 KL", [(row["step"], row["code0"]) for row in evals], reference["code0"], trivial.get("code0")),
        (
            axes[1, 1],
            "val codebook CE",
            [(row["step"], row["codebook"]) for row in evals],
            reference["codebook"],
            trivial.get("codebook"),
        ),
    )
    for axis, title, points, teacher, floor in panels:
        if points:
            axis.plot([step for step, _ in points], [value for _, value in points], marker="o")
        if teacher is not None:
            axis.axhline(teacher, color="gray", linestyle="--", label="teacher reference")
        if floor is not None:
            axis.axhline(floor, color="tab:orange", linestyle=":", linewidth=2, label="trivial baseline")
        if teacher is not None or floor is not None:
            axis.legend(loc="best", fontsize="small")
        axis.set_title(title)
        axis.set_xlabel("step")
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(run / CURVES, dpi=100)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())

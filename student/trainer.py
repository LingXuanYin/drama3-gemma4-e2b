"""学生训练器：Gemma decoder 主体和教师部件冻结，训输入、输出两个投影；backbone 有 LoRA 时 LoRA 参数一起训（AdamW，同一个 lr）。
train_decoder 时（第 3 级）decoder 的参数也训（norm 也训；名字含 per_layer 的 PLE 门控、投影和它们的 norm 冻结，embedding 表不在 decoder 里），
走主权重优化器（student/full_finetune.py），lr 是 decoder_lr，和投影同一条调度曲线。

一个优化步是一个窗口（micro-batch 的列表）：loss 的分母用整个窗口的计数，所以 micro-batch 怎么切不改变结果。

在线蒸馏（trainer.teacher 不是 None，见 student/online.py）：样本来时没有 hidden，每个 micro-batch 先由教师 no_grad 前向出
音频预测行的 hidden（Sample.tail），再做学生的前向和反向；教师的 main 分布照 --no-main-logits 的路子由冻结的 lm_head 现算。
"""

import math
import shutil
import time
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from fish_speech.models.text2semantic.fish_omni.tower import RESIDUAL_CODEBOOK_SIZE
from student import loss
from student.data import Sample, pad_right
from student.full_finetune import DECODER_PREFIX, MasterWeightAdamW, grad_norm, is_trained_decoder_key
from student.lora import is_lora_key, lora_config
from student.runtime import load_student_weights, save_student
from teacher.teacher_forced import (
    RECOMPUTE_ROWS,
    SEPARATOR_CODE,
    audio_separator_id,
    heads_from_hidden,
    main_candidate_ids,
    packed_heads,
    sequence_rows,
    teacher_main_logits,
)

PROJECTIONS = ("input_projection.", "output_projection.")  # backbone 里可训练的两个投影的参数名前缀
STATE = "trainer.pt"  # checkpoint 里的训练状态；学生目录的其余部分（投影、student.json）与推理引擎共用
DECODER_STATE = "decoder_optimizer.pt"  # 第 3 级：decoder 的 fp32 主权重和优化器状态（MasterWeightAdamW.state_dict）


class NonFiniteError(FloatingPointError):
    """窗口的 loss 或 grad_norm 不是有限数。在 optimizer.step() 之前抛出：权重、步数和学习率调度都不动。"""


def _length(sample: Sample) -> int:
    """样本的行数：P 个 prompt 行加 T 帧。"""
    return int(sample.prompt.shape[0]) + int(sample.codes.shape[1])


def _counts(sample: Sample, hidden_mode: str = "cosine", gen_hidden_mult: float = 1.0) -> loss.Counts:
    """只由形状决定的计数（见 loss.counts_of）：窗口的分母要在前向之前就知道。hidden 在教师网格上比（拆字样本也是）。"""
    rows = _length(sample) if sample.teacher_rows is None else len(sample.teacher_rows)
    if sample.teacher_keep is not None:  # exact-row split loss：只有严格对应的教师行进 hidden 的分母
        rows = int(sample.teacher_keep.sum())
    return loss.counts_of(
        rows, int(sample.codes.shape[1]), int(sample.codes.shape[0]), hidden_mode=hidden_mode, gen_hidden_mult=gen_hidden_mult,
        separators=int((sample.codes[0] == SEPARATOR_CODE).sum()),
    )


def _teacher_main_from(sample: Sample) -> int:
    """sample.hidden 里第一个音频预测行的下标：教师网格上的 P - 1；在线样本（tail）的 hidden 只有这些行，是 0。"""
    if sample.tail:
        return 0
    return int((sample.prompt if sample.teacher_prompt is None else sample.teacher_prompt).shape[0]) - 1


def _packs(batch: list[Sample], pack_rows: int) -> list[list[tuple[int, Sample]]]:
    """micro-batch 里的样本按原顺序凑包：每包 tower 行数（各条 L-1 之和）不超过 pack_rows。pack_rows 为 0，或样本超过
    RECOMPUTE_ROWS 行（要逐层重算），或一条就超过 pack_rows 的，自成一包（走 heads_from_hidden）。元素是 (在 batch 里的位置, 样本)。"""
    packs: list[list[tuple[int, Sample]]] = []
    current: list[tuple[int, Sample]] = []
    rows = 0
    for index, sample in enumerate(batch):
        span = _length(sample) - 1
        if pack_rows <= 0 or _length(sample) > RECOMPUTE_ROWS or span > pack_rows:
            packs.append([(index, sample)])
            continue
        if current and rows + span > pack_rows:
            packs.append(current)
            current, rows = [], 0
        current.append((index, sample))
        rows += span
    if current:
        packs.append(current)
    return packs


def _detached(sums: loss.Sums) -> loss.Sums:
    return loss.Sums(**{field.name: getattr(sums, field.name).detach() for field in fields(sums)})


def _add(total, part):
    return part if total is None else total + part


def _sibling(path: Path, suffix: str) -> Path:
    """同级的另一个目录：名字是 path 的名字加 .suffix。"""
    return path.with_name(f"{path.name}.{suffix}")


def _clear(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _rng_state() -> dict:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def span_mask(prompt_rows: int, length: int, ratio: float, lo: int, hi: int, generator=None) -> Tensor:
    """[length] bool：在生成帧的输入行 [prompt_rows, length) 上随机放连续跨度（每段 lo..hi 行，可重叠，末尾截断），
    直到盖住约 ratio 的帧行。prompt 行（含参考音频）永远不盖。逐帧独立的掩码挡不住自注意力从 t-2 插值，所以用跨度。"""
    mask = torch.zeros(length, dtype=torch.bool)
    frames = length - prompt_rows
    target = int(round(ratio * frames))
    tries = 0
    while int(mask.sum()) < target and tries < 4 * frames + 8:
        span = int(torch.randint(lo, hi + 1, (1,), generator=generator))
        start = prompt_rows + int(torch.randint(0, frames, (1,), generator=generator))
        mask[start : min(start + span, length)] = True
        tries += 1
    return mask


def jitter_rows(rows: Tensor, prompt_rows: int, rate: float, *, semantic: tuple[int, int], code1_size: int, generator=None) -> Tensor:
    """学生输入的音频抖动：rows [L, 1 + N]（sequence_rows 的结果）里 prompt_rows 起的音频帧行，code0 和 code1 各自独立地
    以 rate 的概率换成另一个合法的随机码（一定和原来的不同）。code0 是经 main 列进 backbone 的（第 0 列 = code0 + 语义起点），
    所以第 0、1 两列一起改；code1 是第 2 列，取残差码本的合法码 [0, code1_size)。prompt 行（含参考音频）和分隔符帧不动。
    返回新张量，rows 不变；target（codes、教师 hidden）不经过这里。"""
    start, end = semantic
    out = rows.clone()
    frames = out[prompt_rows:]  # 视图：下面改的是 out
    count, width = int(frames.shape[0]), end - start + 1
    audio = (frames[:, 0] >= start) & (frames[:, 0] <= end)
    hit = (torch.rand(count, 2, generator=generator) < rate) & audio[:, None]
    shift0 = torch.randint(1, width, (count,), generator=generator)
    shift1 = torch.randint(1, code1_size, (count,), generator=generator)
    code0 = torch.where(hit[:, 0], (frames[:, 1] + shift0) % width, frames[:, 1])
    frames[:, 0] = torch.where(audio, code0 + start, frames[:, 0])
    frames[:, 1] = code0
    frames[:, 2] = torch.where(hit[:, 1], (frames[:, 2] + shift1) % code1_size, frames[:, 2])
    return out


# V2 输入适配器里按 id 查的小表：梯度稀疏，单独参数组（可设 wd=0、更高 lr）
TABLES = ("c0_delta", "c1_delta", "ctrl_embed", "ctrl_ple")


@dataclass
class TrainConfig:
    total_steps: int
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 200
    grad_clip: float = 1.0
    loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    grad_checkpointing: bool = True
    hidden_mode: str = "cosine"
    hidden_var: float | tuple[float, float] | None = None  # var_mse_split 时是 (文本行方差, 音频行方差)
    gen_hidden_mult: float = 1.0  # var_mse_split 时生成行的 hidden 权重（loss.counts_of 说明分母怎么算）
    table_lr_mult: float = 1.0  # 输入小表（TABLES）的学习率倍数
    table_weight_decay: float | None = None  # 输入小表的 weight decay；None 时同 weight_decay
    span_mask: tuple[float, int, int] | None = None  # (比例, 最短, 最长)：训练时生成帧输入行的跨度掩码；eval 不掩
    span_mask_prob: float = 1.0  # 每条样本加跨度掩码的概率；其余样本整条不掩（和推理一致）
    train_decoder: bool = False  # 第 3 级：decoder 也训；与 LoRA 不能同时有
    decoder_lr: float = 3e-5  # decoder 的峰值学习率
    decoder_master_device: str | None = None  # decoder 的 fp32 主权重和优化器状态放哪；None 同工作权重（见 full_finetune）
    tower_lr: float | None = None  # 音频解码器 LoRA 的峰值学习率（有 tower LoRA 时）；None 同 lr
    pack_rows: int = RECOMPUTE_ROWS  # 头的打包：一个 micro-batch 里的样本按 tower 行数（L-1）凑成至多这么多行的包，一包过一次
    # tower、反传一次（teacher_forced.packed_heads）；0 = 逐条（旧路径）。超过 RECOMPUTE_ROWS 的样本照旧单独走、逐层重算
    audio_jitter: float = 0.0  # 训练时学生输入里生成帧的 code0 / code1 各以这个概率换成随机码（jitter_rows）；eval 不换
    # 续训时改总步数（--reschedule-steps）：((从第几步, 新的总步数, 那一步原来的倍数), ...)。从那一步起学习率倍数从原值
    # 余弦降到 0.1，到新的总步数降完；在它之前的步不变，所以学习率曲线是连续的。
    reschedule: tuple = ()
    jitter_seed: int = 0  # 抖动的随机数只由（它，步号，样本在窗口里的位置）决定：不占全局随机状态，续训接得上

    def __post_init__(self) -> None:
        if self.total_steps <= self.warmup_steps:
            raise ValueError(f"total_steps ({self.total_steps}) must be more than warmup_steps ({self.warmup_steps})")
        if self.hidden_mode not in loss.HIDDEN_MODES:
            raise ValueError(f"unknown hidden_mode {self.hidden_mode!r}; expected one of {loss.HIDDEN_MODES}")
        loss.check_gen_hidden_mult(self.gen_hidden_mult, self.hidden_mode)
        if self.hidden_mode == "var_mse_split":
            if not (isinstance(self.hidden_var, tuple) and len(self.hidden_var) == 2 and all(v > 0 for v in self.hidden_var)):
                raise ValueError(f"var_mse_split needs (text_var, audio_var) both positive; got {self.hidden_var}")
        elif self.hidden_mode in ("var_mse", "var_mse_all") and (self.hidden_var is None or not (self.hidden_var > 0)):
            raise ValueError(f"{self.hidden_mode} needs positive hidden_var; got {self.hidden_var}")
        if self.span_mask is not None:
            ratio, lo, hi = self.span_mask
            if not (0 < ratio < 1 and 1 <= lo <= hi):
                raise ValueError(f"span_mask needs 0 < ratio < 1 and 1 <= lo <= hi; got {self.span_mask}")
        if not 0 < self.span_mask_prob <= 1:
            raise ValueError(f"span_mask_prob must be in (0, 1]; got {self.span_mask_prob}")
        if not 0 <= self.audio_jitter < 1:
            raise ValueError(f"audio_jitter must be in [0, 1); got {self.audio_jitter}")


def lr_factor(config: TrainConfig, step: int) -> float:
    """第 step 个优化步（从 0 数）的学习率倍数：线性 warmup 到 1，之后余弦降到 0.1（第 total_steps 步起就是 0.1）。"""
    for at, total, start in reversed(config.reschedule):  # 改过总步数：最后一段起点不晚于 step 的那段
        if step >= at:
            progress = min(1.0, (step - at) / (total - at))
            return 0.1 + (start - 0.1) * 0.5 * (1 + math.cos(math.pi * progress))
    if step < config.warmup_steps:
        return (step + 1) / config.warmup_steps
    progress = min(1.0, (step - config.warmup_steps) / (config.total_steps - config.warmup_steps))
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


class Level1Trainer:
    """model 是 load_model 装出来的 FishOmniModel；student_meta 是它返回的元数据（存 checkpoint 时用它写 student.json）。"""

    def __init__(self, model, config: TrainConfig, student_meta: dict) -> None:
        self.model = model
        self.backbone = model.backbone
        self.config = config
        self.meta = student_meta
        self.device = model.audio_decoder.device
        self.step_count = 0
        self.teacher = None  # 在线蒸馏的教师（student.online.OnlineTeacher）：没有 hidden 的样本由它现算
        self.timed = False  # True 时计时前先等卡上的活做完（--measure-steps）
        # accumulate 里累计的秒数：教师前向、学生前向加反向；学生那份再拆成 backbone 前向、头（tower 和 lm_head 的前向加反向）、backbone 反向
        self.seconds = {"teacher": 0.0, "student": 0.0, "backbone_fwd": 0.0, "heads": 0.0, "backbone_bwd": 0.0}
        if config.train_decoder and lora_config(self.backbone) is not None:
            raise ValueError("train_decoder (level 3) does not take LoRA: merge it first (student.lora.merge_lora)")
        for param in model.parameters():
            param.requires_grad_(False)
        for name, param in self.backbone.named_parameters():
            if name.startswith(PROJECTIONS) or is_lora_key(name) or (config.train_decoder and is_trained_decoder_key(name)):
                param.requires_grad_(True)
        # 两个投影都要有可训练参数（其余可训练的只有 LoRA）：投影是 Identity（没有参数）的学生不能训
        trainable = [name for name, param in self.backbone.named_parameters() if param.requires_grad]
        if not all(any(name.startswith(prefix) for name in trainable) for prefix in PROJECTIONS):
            raise ValueError(f"both projections need trainable parameters; trainable names: {trainable[:4]}")
        model.eval()  # 教师部件保持 eval
        decoder = self.backbone.core.decoder
        decoder.train()  # HF 的 checkpointing 只在 train 模式下生效
        if config.grad_checkpointing:
            decoder.activation_checkpointing_enable()
        named = [(name, param) for name, param in self.backbone.named_parameters() if param.requires_grad]
        in_decoder = is_trained_decoder_key if config.train_decoder else (lambda name: False)  # LoRA 也在 decoder 前缀下（第 3 级不带 LoRA）
        self.decoder_names = [name for name, _ in named if in_decoder(name)]
        # 存盘的 decoder 参数：第 3 级的 init（decoder 不是 Gemma 原生）或训 decoder 时整个 decoder 都写，冻结的 per_layer 也写——
        # 只写训练的那部分的话，装回来时没写的参数会退回 Gemma 原生值（init 带来的 per_layer 就丢了）
        whole = config.train_decoder or int(student_meta.get("level", 0)) >= 3
        self.saved_decoder_names = [name for name, _ in self.backbone.named_parameters()
                                    if whole and name.startswith(DECODER_PREFIX) and not is_lora_key(name)]
        self.decoder_params = [param for name, param in named if in_decoder(name)]
        named = [(name, param) for name, param in named if not in_decoder(name)]
        self.params = [param for _, param in named]
        tables = [param for name, param in named if name.rsplit(".", 1)[0].endswith(TABLES) or name.endswith(TABLES)]
        table_ids = {id(param) for param in tables}
        groups = [{"params": [param for param in self.params if id(param) not in table_ids]}]  # 第 0 组：报告里的 lr 取它
        if tables:
            table_wd = config.weight_decay if config.table_weight_decay is None else config.table_weight_decay
            groups.append({"params": tables, "lr": config.lr * config.table_lr_mult, "weight_decay": table_wd})
        # 音频解码器的 LoRA（spec 第 33 条的退路）：codebook loss 反传经过 tower 时顺带拿到梯度
        self.tower_params = [param for name, param in model.audio_decoder.named_parameters() if is_lora_key(name)]
        for param in self.tower_params:
            param.requires_grad_(True)
        if self.tower_params:
            groups.append({"params": self.tower_params, "lr": config.lr if config.tower_lr is None else config.tower_lr,
                           "weight_decay": 0.0})
            self.params = self.params + self.tower_params  # clip 和总范数覆盖它们
        self.optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = LambdaLR(self.optimizer, lambda step: lr_factor(config, step))
        self.decoder_optimizer = None
        if config.train_decoder:
            self.decoder_optimizer = MasterWeightAdamW(self.decoder_params, lr=config.decoder_lr, weight_decay=config.weight_decay,
                                                       master_device=config.decoder_master_device)

    def step(self, micro_batches) -> dict:
        """一个优化步：accumulate 整个窗口，clip、更新、调度、清梯度。返回可写进 JSON 的报告：
        step（完成后的步数）、lr（本步用的学习率）、grad_norm（clip 之前）、loss（窗口的总 loss），
        以及 loss.means 的各项均值（hidden、code0、codebook 三项 loss，和 cos 等指标）。
        loss 或 grad_norm 非有限时抛 NonFiniteError，optimizer.step() 不会执行。"""
        lr = float(self.optimizer.param_groups[0]["lr"])
        self._clear_grads()  # 丢掉半途而废的窗口留下的梯度
        sums, counts = self.accumulate(micro_batches)
        if self.decoder_optimizer is None:
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.config.grad_clip))
            scale = 1.0
        else:  # 总范数覆盖投影和 decoder（decoder 的梯度是 bf16，范数在 fp32 里算）；系数在 decoder 的 step 里乘
            norm = grad_norm(self.params + self.decoder_params)
            scale = min(1.0, self.config.grad_clip / (norm + 1e-6))
            for param in self.params:
                if param.grad is not None:
                    param.grad.mul_(scale)
        report = self._report(sums, counts)
        if not (math.isfinite(report["loss"]) and math.isfinite(norm)):
            self._clear_grads()  # 非有限的梯度不留在 .grad 上
            raise NonFiniteError(f"loss {report['loss']} and grad_norm {norm} at step {self.step_count + 1}")
        decoder_lr = self.config.decoder_lr * lr_factor(self.config, self.step_count)  # 和投影同一个步号
        self.optimizer.step()
        self.scheduler.step()
        if self.decoder_optimizer is not None:
            self.decoder_optimizer.set_lr(decoder_lr)
            self.decoder_optimizer.step(grad_scale=scale)
        self._clear_grads()
        self.step_count += 1
        out = {"step": self.step_count, "lr": lr, "grad_norm": norm, **report}
        if self.decoder_optimizer is not None:
            out["decoder_lr"] = decoder_lr
        return out

    def _clear_grads(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        if self.decoder_optimizer is not None:
            self.decoder_optimizer.zero_grad()

    def _report(self, sums, counts) -> dict:
        """窗口的总 loss 和各项均值，都是 Python float。没有样本时报错。"""
        if sums is None:
            raise ValueError("no samples to report on")
        m = loss.means(sums, counts)
        report = {"loss": float(loss.total_loss(sums, counts, self.config.loss_weights)), **m}
        if self.config.hidden_mode in ("var_mse", "var_mse_all", "var_mse_split"):
            report["r2"] = 1.0 - m["hidden"]
        return report

    def accumulate(self, micro_batches, *, weights: tuple[float, float, float] | None = None) -> tuple[loss.Sums, loss.Counts]:
        """反传一个窗口：梯度累加到投影的 .grad 上，不改参数。返回窗口的各项总和（已 detach）与计数。

        两段反传：每个 micro-batch 先在 hidden 的叶子上逐条算 loss 并反传（只经过头），再把叶子的梯度整批过一次
        Gemma 与投影。窗口的计数在前向之前算好，各条的 loss 都用它做分母。
        """
        samples = [sample for batch in micro_batches for sample in batch]
        if not samples:
            raise ValueError("a window needs at least one sample")
        w = self.config.loss_weights if weights is None else weights
        window = loss.Counts(0, 0, 0)
        for sample in samples:
            window = window + _counts(sample, self.config.hidden_mode, self.config.gen_hidden_mult)
        sums = None
        position = 0  # 这个 micro-batch 的第一条在窗口里的位置（抖动的随机数按它定）
        for batch in micro_batches:
            began = self._now()
            batch = self._with_targets(batch)
            filled = self._now()
            inputs = self._inputs(batch, jitter_from=position if self.config.audio_jitter > 0 else None)
            hidden = self.backbone.projected_hidden(inputs, audio_mask=self._span_masks(batch))
            forward_done = self._now()
            leaf = hidden.detach().requires_grad_(True)
            mains = self._teacher_mains(batch)
            for pack in _packs(batch, self.config.pack_rows):
                if len(pack) == 1:
                    index, sample = pack[0]
                    part, _ = self._sample_sums(leaf[index, : _length(sample)], sample, teacher_main=mains[index])
                    loss.total_loss(part, window, w).backward()
                    sums = _add(sums, _detached(part))
                    continue
                with torch.enable_grad():
                    outputs = packed_heads(self.model, [(leaf[i, : _length(s)], s.prompt, s.codes) for i, s in pack])
                total = None
                for (index, sample), heads in zip(pack, outputs):
                    part, _ = self._sample_sums(leaf[index, : _length(sample)], sample, heads=heads, teacher_main=mains[index])
                    total = _add(total, loss.total_loss(part, window, w))
                    sums = _add(sums, _detached(part))
                total.backward()
            heads_done = self._now()
            hidden.backward(leaf.grad)
            position += len(batch)
            ended = self._now()
            self.seconds["teacher"] += filled - began
            self.seconds["student"] += ended - filled
            self.seconds["backbone_fwd"] += forward_done - filled
            self.seconds["heads"] += heads_done - forward_done
            self.seconds["backbone_bwd"] += ended - heads_done
        return sums, window

    def _now(self) -> float:
        if self.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _with_targets(self, batch: list[Sample]) -> list[Sample]:
        """没有 hidden 的样本（在线蒸馏）由教师现算；都有就原样返回。"""
        if all(sample.hidden is not None for sample in batch):
            return batch
        if self.teacher is None:
            raise ValueError("a sample has no teacher hidden and the trainer has no online teacher")
        return self.teacher.fill(batch)

    def calibrate_hidden_weight(self, micro_batches, *, ratio: float = 1.0) -> tuple[float, float, float]:
        """第 0 步一次性标定 hidden 权重：让其在 output_projection.weight 上的梯度范数等于 ratio * (code0 + codebook) 之和。
        不改参数、不留梯度。返回 (calibrated_w_h, norm_hidden, norm_task)。"""
        out_w = self.backbone.output_projection.weight
        self.optimizer.zero_grad(set_to_none=True)
        self.accumulate(micro_batches, weights=(1.0, 0.0, 0.0))
        norm_hidden = float(out_w.grad.float().norm().item()) if out_w.grad is not None else 0.0
        self.optimizer.zero_grad(set_to_none=True)
        _, w_c0, w_cb = self.config.loss_weights
        self.accumulate(micro_batches, weights=(0.0, w_c0, w_cb))
        norm_task = float(out_w.grad.float().norm().item()) if out_w.grad is not None else 0.0
        self.optimizer.zero_grad(set_to_none=True)
        if not (norm_hidden > 0 and math.isfinite(norm_hidden) and math.isfinite(norm_task)):
            raise ValueError(f"cannot calibrate hidden weight: norm_hidden={norm_hidden}, norm_task={norm_task}")
        return ratio * norm_task / norm_hidden, norm_hidden, norm_task

    def _span_masks(self, batch: list[Sample]) -> Tensor | None:
        """micro-batch 的跨度掩码 [B, Lmax]（右侧补 False）；没开 span_mask 时 None。"""
        if self.config.span_mask is None:
            return None
        ratio, lo, hi = self.config.span_mask
        masks = [
            span_mask(int(s.prompt.shape[0]), _length(s), ratio, lo, hi)[:, None]
            if float(torch.rand(())) < self.config.span_mask_prob
            else torch.zeros(_length(s), 1, dtype=torch.bool)
            for s in batch
        ]
        return pad_right(masks)[0][..., 0].to(self.device)

    def code0_nll(self, prompt: Tensor, codes: Tensor) -> Tensor:
        """[T + 1]：teacher-forced 下学生对 codes 的 code0（末行是 eos）的 NLL，不掩、不反传。文本依赖探针用。"""
        sample = Sample(prompt=prompt, codes=codes, hidden=None, main_logits=None)
        with torch.no_grad():
            hidden = self.backbone.projected_hidden(self._inputs([sample]))[0]
            main, _ = heads_from_hidden(self.model, hidden, prompt, codes)
        target = torch.cat([codes[0].to(main.device) + 1, torch.zeros(1, dtype=torch.long, device=main.device)])
        return torch.nn.functional.cross_entropy(main.float(), target, reduction="none")

    def _inputs(self, batch: list[Sample], jitter_from: int | None = None) -> Tensor:
        """micro-batch 的输入 [B, Lmax, D]：每条的 training_inputs（无梯度），右侧补零。
        整批的行拼起来一次搬上卡、一次查表（embed 和 embed_backbone 都逐行算），再按条切开。
        jitter_from：给了就做音频抖动（config.audio_jitter），它是这批第一条在窗口里的位置；只改这里的输入行。"""
        cfg = self.model.config
        tower = self.model.audio_decoder
        with torch.no_grad():
            separator = audio_separator_id(self.model)
            rows = [sequence_rows(cfg, sample.prompt, sample.codes, separator) for sample in batch]
            if jitter_from is not None:
                semantic = (cfg.semantic_start_token_id, cfg.semantic_end_token_id)
                code1_size = min(RESIDUAL_CODEBOOK_SIZE, cfg.audio_decoder.vocab_size)
                for k, sample in enumerate(batch):
                    seed = ((self.config.jitter_seed * 1_000_003 + self.step_count) * 1_000_003 + jitter_from + k) % 2**63
                    rows[k] = jitter_rows(rows[k], int(sample.prompt.shape[0]), self.config.audio_jitter, semantic=semantic,
                                          code1_size=code1_size, generator=torch.Generator().manual_seed(seed))
            flat = torch.cat(rows).to(tower.device)
            embedded = tower.embed_backbone(flat, self.model.backbone.embed(flat[:, 0]))
            pieces = list(torch.split(embedded, [int(r.shape[0]) for r in rows]))
        return pad_right(pieces)[0]

    def _sample_sums(self, student_hidden: Tensor, sample: Sample, heads=None, teacher_main=None) -> tuple[loss.Sums, loss.Counts]:
        """一条样本的各项总和：学生 hidden 过教师的 lm_head 与音频解码器的头，再和 target 比较。
        头在有梯度的模式下算，走无 cache 的路径（训练和评测一致）；参数不要梯度，所以不建图。
        heads：已经算好的 (main, codebook)（打包路径 packed_heads 给的），给了就不再算。"""
        if heads is not None:
            main, codebook = heads
        else:
            with torch.enable_grad():
                main, codebook = heads_from_hidden(self.model, student_hidden, sample.prompt, sample.codes)
        teacher_main = self._teacher_main(sample) if teacher_main is None else teacher_main
        if teacher_main.shape[-1] == main.shape[-1] - 1:  # 旧 target 存的 4097 列（无分隔符）：分隔符是最后一列，去掉它
            main = main[..., : teacher_main.shape[-1]]
        audio_rows = self._audio_rows(sample)
        prompt_rows = int(sample.prompt.shape[0])
        teacher_hidden = sample.hidden.to(self.device)
        if sample.tail:  # 在线：教师 hidden 只有 T + 1 个音频预测行，学生取自己的最后 T + 1 行（尾对齐）
            if self.config.hidden_mode != "var_mse":
                raise ValueError(f"online (tail) samples take hidden_mode var_mse only; got {self.config.hidden_mode!r}")
            student_hidden = student_hidden[student_hidden.shape[0] - int(sample.codes.shape[1]) - 1 :]
            prompt_rows = 1
        elif sample.teacher_rows is not None:  # 拆字：头在学生网格上算（和解码一致），hidden 对回教师网格再比
            student_hidden = student_hidden[sample.teacher_rows.to(student_hidden.device)]
            audio_rows = audio_rows[sample.teacher_rows]
            prompt_rows = int(sample.teacher_prompt.shape[0])
            if sample.teacher_keep is not None:  # exact-row：只比严格对应的行（控制、音频、共边界文本行和全部生成行）
                keep = sample.teacher_keep
                student_hidden = student_hidden[keep.to(student_hidden.device)]
                teacher_hidden = teacher_hidden[keep.to(teacher_hidden.device)]
                audio_rows = audio_rows[keep.to(audio_rows.device)]
                prompt_rows = int(keep[:prompt_rows].sum())
        return loss.sample_sums(
            student_hidden=student_hidden,
            teacher_hidden=teacher_hidden,
            student_main=main,
            teacher_main=teacher_main,
            student_codebook=codebook,
            codes=sample.codes,
            hidden_mode=self.config.hidden_mode,
            prompt_rows=prompt_rows,
            hidden_var=self.config.hidden_var,
            audio_rows=audio_rows if self.config.hidden_mode == "var_mse_split" else None,
            gen_hidden_mult=self.config.gen_hidden_mult,
        )

    def _teacher_mains(self, batch: list[Sample]) -> list[Tensor | None]:
        """micro-batch 里没存 main_logits 的样本，教师 main logits 一次算完：各条教师网格上的 main 行拼起来，和 lm_head 的候选行
        做一次 fp32 linear（同 teacher_main_logits），再按条切开。存了 main_logits 的样本给 None（用存的）。"""
        lean = [k for k, s in enumerate(batch) if s.main_logits is None]
        out: list[Tensor | None] = [None] * len(batch)
        if not lean:
            return out
        if getattr(self, "_main_weight", None) is None:
            lm_head = self.model.backbone.lm_head
            ids = main_candidate_ids(self.model.config, audio_separator_id(self.model)).to(lm_head.weight.device)
            self._main_weight = lm_head.weight.index_select(0, ids).to(device=self.device, dtype=torch.float32)
        rows = []
        for k in lean:
            rows.append(batch[k].hidden[_teacher_main_from(batch[k]):])
        with torch.no_grad():
            logits = torch.nn.functional.linear(torch.cat(rows).to(device=self.device, dtype=torch.float32), self._main_weight)
        for k, piece in zip(lean, torch.split(logits, [int(r.shape[0]) for r in rows])):
            out[k] = piece
        return out

    def _teacher_main(self, sample: Sample) -> Tensor:
        """教师的 main logits [T + 1, 1 + S]：存了就用存的；没存（--no-main-logits）就用冻结的 lm_head 从教师 hidden 现算（fp32），
        在教师网格上（拆字样本用拆前的 prompt 行数）。"""
        if sample.main_logits is not None:
            return sample.main_logits.to(self.device)
        with torch.no_grad():
            return teacher_main_logits(self.model, sample.hidden.to(self.device), _teacher_main_from(sample) + 1)

    def _audio_rows(self, sample: Sample) -> Tensor:
        """[L] bool：输入是音频帧的行（prompt 里的语义行，和全部生成行）。"""
        cfg = self.model.config
        main = sample.prompt[:, 0]
        in_prompt = (main >= cfg.semantic_start_token_id) & (main <= cfg.semantic_end_token_id)
        generated = (sample.codes[0] != SEPARATOR_CODE).to(main.device)  # 分隔符帧的输入行不是音频
        return torch.cat([in_prompt, generated])

    def save_checkpoint(self, directory, extra_state, *, decoder_state: bool = True) -> Path:
        """写成一个学生目录（step 为当前步；train_decoder 时 level 3 并多存整个 decoder，有 LoRA 时 level 2，否则 level 1）
        加 trainer.pt（训练状态）。第 3 级另存 decoder_optimizer.pt（fp32 主权重和 8-bit 动量，约 6 字节/参数，续训靠它）；
        decoder_state=False 不存它（best/ 只给推理用）。先写到同级的临时目录，
        写完后把旧目录挪到 .old、临时目录改名进来，再删掉 .old：中途中断时不会留下看似完整的 checkpoint。"""
        directory = Path(directory)
        staging, previous = _sibling(directory, "tmp"), _sibling(directory, "old")
        _clear(staging)
        save_student(
            staging,
            self.backbone,
            teacher_checkpoint=self.meta["teacher_checkpoint"],
            gemma_checkpoint=self.meta["gemma_checkpoint"],
            level=3 if self.config.train_decoder else 2 if lora_config(self.backbone) else 1,
            step=self.step_count,
            seed=self.meta["seed"],
            extra=self.saved_decoder_names,
            audio_decoder=self.model.audio_decoder,
        )
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "step": self.step_count,
                "rng": _rng_state(),
                "extra": extra_state,
            },
            staging / STATE,
        )
        if self.decoder_optimizer is not None and decoder_state:
            torch.save(self.decoder_optimizer.state_dict(), staging / DECODER_STATE)
        _clear(previous)
        if directory.exists():
            directory.rename(previous)
        staging.rename(directory)
        _clear(previous)
        return directory

    def load_checkpoint(self, directory):
        """装回投影、optimizer、scheduler、step 和随机数状态（第 3 级还有 decoder 的主权重和优化器状态）；
        返回存 checkpoint 时的 extra_state。"""
        directory = Path(directory)
        if self.decoder_optimizer is not None and not (directory / DECODER_STATE).is_file():
            raise ValueError(f"{directory} has no {DECODER_STATE}, so its level-3 run cannot be resumed exactly")
        load_student_weights(self.backbone, directory)
        state = torch.load(directory / STATE, map_location="cpu")  # 默认 weights_only：只有张量和基本类型
        if self.decoder_optimizer is not None:
            self.decoder_optimizer.load_state_dict(torch.load(directory / DECODER_STATE, map_location="cpu"))
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step_count = state["step"]
        torch.set_rng_state(state["rng"]["cpu"])
        if "cuda" in state["rng"]:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        return state["extra"]

    def evaluate(self, micro_batches) -> dict:
        """同一套前向，不反传、不改参数：返回整批的 loss 与各项均值（和 step 的报告同名的键）。"""
        sums, counts = None, loss.Counts(0, 0, 0)
        for batch in micro_batches:
            batch = self._with_targets(batch)
            with torch.no_grad():
                hidden = self.backbone.projected_hidden(self._inputs(batch))
            for index, sample in enumerate(batch):
                part, count = self._sample_sums(hidden[index, : _length(sample)], sample)
                sums = _add(sums, _detached(part))
                counts = counts + count
        return self._report(sums, counts)

    def teacher_reference(self, micro_batches) -> dict:
        """把 target 里的教师 hidden 当学生 hidden，过同样的头和 loss：这批数据上各指标的上限（cos 为 1）。"""
        sums, counts = None, loss.Counts(0, 0, 0)
        for batch in micro_batches:
            for sample in batch:
                if sample.tail:
                    raise ValueError("the teacher reference needs the teacher's full hidden; a tail sample holds the audio rows only")
                if sample.teacher_rows is not None:  # 教师 hidden 在教师网格上：配拆字前的 prompt
                    sample = Sample(prompt=sample.teacher_prompt, codes=sample.codes, hidden=sample.hidden, main_logits=sample.main_logits)
                part, count = self._sample_sums(sample.hidden.to(self.device), sample)
                sums = _add(sums, _detached(part))
                counts = counts + count
        return self._report(sums, counts)

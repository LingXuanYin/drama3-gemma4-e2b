"""第 1 级训练的蒸馏 loss：一条样本的各项总和与计数，以及按窗口汇总。

三项 loss：hidden 是 1 − cos（全部 L 行）；code 0 是教师 main 分布到学生的 KL（T + 1 行）；
code 1–9 是学生 codebook 头对教师码的 CE（全宽 V，T × (N − 1) 项）。每一项旁边有同计数的指标：
cos、code 0 的 argmax 与教师一致的个数、codebook 的 argmax（全宽）与码一致的个数、codes[1:] 中 ≥ 1024 的标签个数。

计数只由 L、T、N 决定（counts_of），不看张量内容。训练时先算整个窗口的计数当分母：
单条的总和 ÷ 窗口计数 × 权重，各条相加就是可反传的窗口 loss；逐条反传的梯度累加等于一次合算的梯度。
"""

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from fish_speech.models.text2semantic.fish_omni.tower import RESIDUAL_CODEBOOK_SIZE

TERM_WEIGHTS = (1.0, 1.0, 1.0)  # hidden、code0、codebook 的默认权重
HIDDEN_MODES = ("cosine", "var_mse", "var_mse_all", "var_mse_split")

_COUNT_OF = {
    "hidden": "hidden",
    "cos": "hidden",
    "code0": "code0",
    "code0_match": "code0",
    "codebook": "codebook",
    "codebook_match": "codebook",
    "residual_over": "codebook",
}


def _values(obj) -> list:
    return [getattr(obj, field.name) for field in dataclasses.fields(obj)]


@dataclasses.dataclass(frozen=True)
class Counts:
    """各项的计数：hidden 是 L，code0 是 T + 1，codebook 是 T × (N − 1)。"""

    hidden: int
    code0: int
    codebook: int

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(*(a + b for a, b in zip(_values(self), _values(other))))


@dataclasses.dataclass(frozen=True)
class Sums:
    """一条或若干条样本的总和。hidden、code0、codebook 是 loss 项，其余是同计数的指标。"""

    hidden: Tensor  # Σ (1 − cos)
    code0: Tensor  # Σ KL(教师 ‖ 学生)
    codebook: Tensor  # Σ CE，全宽
    cos: Tensor  # Σ cos
    code0_match: Tensor  # code 0 的 argmax 与教师一致的个数
    codebook_match: Tensor  # codebook 的 argmax 与码一致的个数
    residual_over: Tensor  # codes[1:] 中 ≥ 1024 的标签个数

    def __add__(self, other: "Sums") -> "Sums":
        return Sums(*(a + b for a, b in zip(_values(self), _values(other))))


def check_gen_hidden_mult(gen_hidden_mult: float, hidden_mode: str) -> None:
    """生成行的 hidden 权重：正的有限数；不是 1 时只能用于 var_mse_split。"""
    if not (gen_hidden_mult > 0 and math.isfinite(gen_hidden_mult)):
        raise ValueError(f"gen_hidden_mult must be a positive finite number; got {gen_hidden_mult}")
    if gen_hidden_mult != 1.0 and hidden_mode != "var_mse_split":
        raise ValueError(f"gen_hidden_mult {gen_hidden_mult} needs hidden_mode var_mse_split; got {hidden_mode!r}")


def counts_of(length: int, frames: int, num_codebooks: int, *, hidden_mode: str = "cosine", gen_hidden_mult: float = 1.0,
              separators: int = 0) -> Counts:
    """只由 L、T、N 决定的计数，不看张量内容（梯度累积要先知道整个窗口的分母）。
    var_mse 只算音频预测行（main_rows，共 T + 1 行）。var_mse_split 的 hidden 分母是行权重之和：
    生成行（最后 T 行）的权重是 gen_hidden_mult，其余是 1，所以分母是 L + (mult − 1) T；mult 为 1 时就是 L（整数，和以前一样）。"""
    if hidden_mode not in HIDDEN_MODES:
        raise ValueError(f"unknown hidden_mode {hidden_mode!r}; expected one of {HIDDEN_MODES}")
    check_gen_hidden_mult(gen_hidden_mult, hidden_mode)
    if hidden_mode == "var_mse":
        hidden_count = frames + 1
    elif gen_hidden_mult != 1.0:
        hidden_count = length + (gen_hidden_mult - 1.0) * frames
    else:
        hidden_count = length
    # 分隔符帧（<|audio_separator|>）只有 hidden 和 code 0（main 分布）两项，没有码本标签
    return Counts(hidden=hidden_count, code0=frames + 1, codebook=(frames - separators) * (num_codebooks - 1))


def _check_shapes(student_hidden, teacher_hidden, student_main, teacher_main, student_codebook, codes) -> None:
    num_codebooks, frames = codes.shape
    main = (frames + 1, student_main.shape[-1])
    for name, got, want in (
        ("teacher_hidden", teacher_hidden.shape, student_hidden.shape),
        ("student_main", student_main.shape, main),
        ("teacher_main", teacher_main.shape, main),
        ("student_codebook", student_codebook.shape[:2], (frames, num_codebooks - 1)),
    ):
        if tuple(got) != tuple(want):
            raise ValueError(f"{name} must be {tuple(want)}; got {tuple(got)}")


def sample_sums(
    *,
    student_hidden: Tensor,  # [L, H]
    teacher_hidden: Tensor,  # [L, H]
    student_main: Tensor,  # [T + 1, C]
    teacher_main: Tensor,  # [T + 1, C]
    student_codebook: Tensor,  # [T, N - 1, V]
    codes: Tensor,  # [N, T]：codes[j + 1, k] 是第 k 帧的 code j + 1
    hidden_mode: str = "cosine",
    prompt_rows: int | None = None,
    hidden_var: float | tuple[float, float] | None = None,
    audio_rows: Tensor | None = None,  # [L] bool，var_mse_split 用：语义输入行和生成行为 True
    gen_hidden_mult: float = 1.0,  # var_mse_split 用：生成行（下标 >= prompt_rows）的 hidden 权重；1 时结果和以前逐位相同
) -> tuple[Sums, Counts]:
    """一条样本的各项总和与计数。在 fp32 里计算，梯度回到学生的三个输入。
    hidden_mode="cosine"：全部 L 行的 1 - cos；
    hidden_mode="var_mse"：音频预测行 [prompt_rows - 1 :]（T + 1 行）的 ||h_s - h_t||^2 / hidden_var；
    hidden_mode="var_mse_split"：全部 L 行，各按所属类的方差归一；mult != 1 时生成行的 hidden 项和 cos 都乘 mult，
    分母（见 counts_of）是行权重之和，所以 hidden 仍是加权均值、常数基线仍是 1，r2 = 1 − hidden 的含义不变。"""
    if hidden_mode not in HIDDEN_MODES:
        raise ValueError(f"unknown hidden_mode {hidden_mode!r}; expected one of {HIDDEN_MODES}")
    check_gen_hidden_mult(gen_hidden_mult, hidden_mode)
    _check_shapes(student_hidden, teacher_hidden, student_main, teacher_main, student_codebook, codes)
    num_codebooks, frames = codes.shape
    if hidden_mode == "var_mse":
        if prompt_rows is None or prompt_rows < 1 or prompt_rows + frames != student_hidden.shape[0]:
            raise ValueError(
                f"var_mse needs valid prompt_rows (prompt_rows + frames == L); got prompt_rows={prompt_rows}, "
                f"frames={frames}, L={student_hidden.shape[0]}"
            )
        if hidden_var is None or not (hidden_var > 0):
            raise ValueError(f"var_mse needs positive hidden_var; got {hidden_var}")
        sh = student_hidden[prompt_rows - 1 :].float()
        th = teacher_hidden[prompt_rows - 1 :].float()
        cos = F.cosine_similarity(sh, th, dim=-1)
        hidden_sum = ((sh - th).pow(2).sum(dim=-1) / float(hidden_var)).sum()
    elif hidden_mode == "var_mse_all":
        if hidden_var is None or not (hidden_var > 0):
            raise ValueError(f"var_mse_all needs positive hidden_var; got {hidden_var}")
        sh = student_hidden.float()
        th = teacher_hidden.float()
        cos = F.cosine_similarity(sh, th, dim=-1)
        hidden_sum = ((sh - th).pow(2).sum(dim=-1) / float(hidden_var)).sum()
    elif hidden_mode == "var_mse_split":
        # 文本/控制行和音频行的教师方差差 5 倍多：各按自己的方差归一，两类行的常数基线都是 1
        text_var, audio_var = hidden_var
        if audio_rows is None or audio_rows.shape[0] != student_hidden.shape[0]:
            raise ValueError("var_mse_split needs audio_rows of length L")
        sh = student_hidden.float()
        th = teacher_hidden.float()
        cos = F.cosine_similarity(sh, th, dim=-1)
        scale = torch.where(audio_rows.to(sh.device), 1.0 / float(audio_var), 1.0 / float(text_var))
        if gen_hidden_mult != 1.0:
            if prompt_rows is None or prompt_rows < 1 or prompt_rows + frames != sh.shape[0]:
                raise ValueError(
                    f"gen_hidden_mult needs valid prompt_rows (prompt_rows + frames == L); got prompt_rows={prompt_rows}, "
                    f"frames={frames}, L={sh.shape[0]}"
                )
            row_weight = torch.ones(sh.shape[0], dtype=torch.float32, device=sh.device)
            row_weight[prompt_rows:] = float(gen_hidden_mult)
            scale = scale * row_weight
            cos = cos * row_weight
        hidden_sum = ((sh - th).pow(2).sum(dim=-1) * scale).sum()
    else:
        cos = F.cosine_similarity(student_hidden.float(), teacher_hidden.float(), dim=-1)
        hidden_sum = (1 - cos).sum()
    student_logp = student_main.float().log_softmax(-1)
    teacher_logp = teacher_main.float().log_softmax(-1)
    logits = student_codebook.float()
    labels = codes[1:].T.to(device=logits.device, dtype=torch.long)  # [T, N - 1]；分隔符帧整列是 SEPARATOR_CODE（-1），不算码本
    sums = Sums(
        hidden=hidden_sum,
        code0=F.kl_div(student_logp, teacher_logp, reduction="sum", log_target=True),
        codebook=F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum", ignore_index=-1),
        cos=cos.sum(),
        code0_match=(student_logp.argmax(-1) == teacher_logp.argmax(-1)).sum(),
        codebook_match=(logits.argmax(-1) == labels).sum(),
        residual_over=(labels >= RESIDUAL_CODEBOOK_SIZE).sum(),
    )
    return sums, counts_of(
        student_hidden.shape[0], frames, num_codebooks, hidden_mode=hidden_mode, gen_hidden_mult=gen_hidden_mult,
        separators=int((codes[0] == -1).sum()),
    )


def means(sums: Sums, counts: Counts) -> dict[str, float]:
    """每一项（loss 项和指标）的均值；计数为 0 的项记 0。"""
    out = {}
    for field in dataclasses.fields(Sums):
        n = getattr(counts, _COUNT_OF[field.name])
        out[field.name] = float(getattr(sums, field.name).detach()) / n if n else 0.0
    return out


def total_loss(sums: Sums, counts: Counts, weights: tuple[float, float, float] = TERM_WEIGHTS) -> Tensor:
    """hidden、code0、codebook 三项的 Σ 权重 × 总和 ÷ 计数；计数为 0 的项不计（记 0）。
    单条样本传自己的计数，得到它的均值 loss；训练时传整个窗口的计数，各条的结果相加就是窗口 loss。"""
    total = sums.hidden.new_zeros(())
    for name, weight in zip(("hidden", "code0", "codebook"), weights):
        n = getattr(counts, name)
        if n:
            total = total + weight * getattr(sums, name) / n
    return total

"""第 1 级指标的“什么都不学”基线（CPU）：和 trainer.teacher_reference 同名的三个数，加 codebook_match。

不看输入，只按训练集的统计量输出，是训练要超过的下限：
- cos：按行的类型（主 token 在语义段内为音频行，否则为文字行）输出训练集上该类型教师 hidden 的均值，对 val 行求平均 cos；
- code0：输出训练集上教师 main 分布（逐行 softmax 后按行平均），对 val 求平均 KL(教师‖它)；
- codebook：每个 codebook（code 1 起）用训练集上的码频率（加一平滑）对 val 求平均 CE；codebook_match 是训练集上
  最常见的码在 val 上的命中率。
只读 CPU 上的 target 张量，计算全程用 float64。
"""

import torch
from torch.nn.functional import cosine_similarity

from student.data import pick_by_id

MAX_SAMPLES = 2000


def trivial_baseline(
    targets,
    train_idx,
    val_idx,
    *,
    semantic: range,
    codebook_size: int,
    max_samples: int = MAX_SAMPLES,
    main_weight: torch.Tensor | None = None,
) -> dict:
    """targets 是 TargetSet（或同样能按下标取样本的对象），train_idx、val_idx 是它的下标。
    semantic 是语义 token 范围的 range（两端都含），codebook_size 是码本词表宽度（audio_decoder.vocab_size）。
    训练集超过 max_samples 条时按 id 哈希取前面的 max_samples 条。--no-main-logits 的 target 由 main_weight 现算。"""
    start, end = semantic.start, semantic.stop - 1
    fit = pick_by_id(targets.entries, list(train_idx), max_samples)
    if not fit or not val_idx:
        raise ValueError("the trivial baseline needs train and val samples")

    sums = counts = main_prob = code_counts = None
    main_rows = 0
    for index in fit:
        sample = targets[index]
        hidden = sample.hidden.double()
        logits = _main_logits(sample, main_weight)
        kind = _row_kind(sample, start, end)
        if sums is None:
            sums = torch.zeros(2, hidden.shape[1], dtype=torch.float64)
            counts = torch.zeros(2, dtype=torch.float64)
            main_prob = torch.zeros(logits.shape[1], dtype=torch.float64)
            code_counts = torch.zeros(sample.codes.shape[0] - 1, codebook_size, dtype=torch.float64)
        sums.index_add_(0, kind, hidden)
        counts += torch.bincount(kind, minlength=2).double()
        main_prob += logits.double().softmax(-1).sum(0)
        main_rows += logits.shape[0]
        for j in range(code_counts.shape[0]):
            code_counts[j] += torch.bincount(_labels(sample, j, codebook_size), minlength=codebook_size).double()
    if bool((counts == 0).any()):
        raise ValueError("the train set has no text rows or no audio rows; the per-type baseline needs both")

    means = sums / counts[:, None]
    marginal = (main_prob / main_rows).clamp_min(1e-12)
    code_logp = ((code_counts + 1) / (code_counts + 1).sum(-1, keepdim=True)).log()
    top = code_counts.argmax(-1)

    cos_sum = kl_sum = ce_sum = 0.0
    rows = kl_rows = labels_total = hits = 0
    for index in val_idx:
        sample = targets[index]
        hidden = sample.hidden.double()
        logits = _main_logits(sample, main_weight)
        kind = _row_kind(sample, start, end)
        cos_sum += cosine_similarity(means[kind], hidden, dim=-1).sum().item()
        rows += hidden.shape[0]
        logp = logits.double().log_softmax(-1)
        kl_sum += (logp.exp() * (logp - marginal.log())).sum().item()
        kl_rows += logp.shape[0]
        for j in range(code_counts.shape[0]):
            labels = _labels(sample, j, codebook_size)
            ce_sum -= code_logp[j][labels].sum().item()
            hits += int((labels == top[j]).sum())
            labels_total += labels.numel()
    return {
        "cos": cos_sum / rows,
        "code0": kl_sum / kl_rows,
        "codebook": ce_sum / labels_total,
        "codebook_match": hits / labels_total,
    }


def _main_logits(sample, main_weight: torch.Tensor | None) -> torch.Tensor:
    if sample.main_logits is not None:
        return sample.main_logits
    if main_weight is None:
        raise ValueError("sample has no main_logits (--no-main-logits); trivial_baseline needs main_weight")
    prompt_rows = int((sample.prompt if sample.teacher_prompt is None else sample.teacher_prompt).shape[0])
    with torch.no_grad():
        h = sample.hidden[prompt_rows - 1 :].to(device=main_weight.device, dtype=torch.float32)
        return torch.nn.functional.linear(h, main_weight).cpu()


def _row_kind(sample, start: int, end: int) -> torch.Tensor:
    """每行的类型：1 = 主 token 在语义段内（音频帧行，含提示里的参考音频行），0 = 文字行。
    主 token：提示行取 prompt[:, 0]，帧行是 code0 + 语义起点。"""
    from student.data import teacher_prompt

    main = torch.cat((teacher_prompt(sample)[:, 0], sample.codes[0] + start))
    return ((main >= start) & (main <= end)).long()


def _labels(sample, j: int, codebook_size: int) -> torch.Tensor:
    """codebook j + 1 的码（长整数）；超出词表宽度的报错，不让计数悄悄变宽。"""
    labels = sample.codes[j + 1]
    labels = labels[labels >= 0]  # 分隔符帧整列是 -1，没有码本标签
    if labels.numel() and int(labels.max()) >= codebook_size:
        raise ValueError(f"code {j + 1} has a label of {int(labels.max())}, not below the codebook size {codebook_size}")
    return labels

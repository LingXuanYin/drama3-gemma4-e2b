"""学生的输入：backbone 看到的嵌入，与教师 teacher-forced 的拼装一致。

training_inputs 是训练要用的拼装（sequence_rows + tower.embed_backbone）。formula_inputs 按公式手算同一件事，
不调用 embed_backbone 与 sequence_rows，用来核对拼装（行的排列、码本下标、除数）没有拼错。
"""

import math
from typing import Callable

import torch
from torch import Tensor

from teacher.teacher_forced import audio_separator_id, sequence_rows


def training_inputs(model, prompt: Tensor, codes: Tensor) -> Tensor:
    """backbone 的输入 [L, H]：sequence_rows 的每一行，经 tower.embed_backbone 得到的嵌入。"""
    rows = sequence_rows(model.config, prompt, codes, audio_separator_id(model)).to(model.audio_decoder.device)
    return model.audio_decoder.embed_backbone(rows, model.backbone.embed(rows[:, 0]))


def formula_inputs(
    model, prompt: Tensor, codes: Tensor, codebook_row: Callable[[int, int], int] | None = None
) -> Tensor:
    """按公式手算的 [L, H]。

    行 = prompt 的行，接上每个帧 [code0 + 语义起点, code0, code1, ..., code_{N-1}]（code_i 在第 i+2 列，从 1 数）。
    语义行（主 token 在语义段内）= (embed[主 token] + Σ_{i=1..K} 码本嵌入[codebook_row(i, code_i)]) / √(1 + K)，
    K = vq_backbone_codebooks；其余行 = embed[主 token]。codebook_row(i, c) 默认为 i * 词表大小 + c。
    真配置 K = 1 时即 (embed[主 token] + 码本嵌入[词表大小 + code1]) / √2。
    """
    config = model.config
    vocab = config.audio_decoder.vocab_size
    count = config.audio_decoder.vq_backbone_codebooks
    start, end = config.semantic_start_token_id, config.semantic_end_token_id
    row_of = codebook_row or (lambda i, c: i * vocab + c)

    rows = prompt.tolist()
    for k in range(codes.shape[1]):
        column = [int(codes[j, k]) for j in range(codes.shape[0])]
        rows.append([column[0] + start] + column)
    ids = torch.tensor([row[0] for row in rows], dtype=torch.long)
    embed = model.backbone.embed(ids)

    table = model.audio_decoder.codebook_embeddings.weight
    extra = torch.zeros_like(embed)
    for i in range(1, count + 1):
        index = torch.tensor([row_of(i, row[i + 1]) for row in rows], dtype=torch.long, device=table.device)
        extra = extra + table[index].to(embed.device)
    semantic = ((ids >= start) & (ids <= end)).to(embed.device)
    mixed = (embed + extra) / math.sqrt(1 + count)
    return torch.where(semantic[:, None], mixed, embed)

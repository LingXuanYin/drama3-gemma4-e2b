"""V2 学生输入适配器（解决文本盲区 + <bos> attention sink + 音频 7.5x/187:1 尺度爆炸）：

1. 文本 token（保留 Drama 3 分词和行号）：
   - 位置 0（<|im_start|>）固定映射到 Gemma 原生 <bos>（id=2）的 embed + PLE，激活 Gemma attention sink；
   - 全部非语义、非特殊文本 token 查离线构建的冻结 Gemma 原生表（1 对 1 共享直接取原生行，未命中多字词取 Gemma 子 token 均值）。
2. 控制 token（Drama 3 约 68 个非语义特殊 token，含 <|im_start|>(pos>0)、<|im_end|>、<|voice|>、<|speaker:0..15|>）：
   - 独立可训小表（embed + PLE，fp32），用旧投影 L0-vocab-ls 作用在 Drama 3 控制 token 嵌入后按行 RMS 归一到 1.0 初始化，确保角色 token 起点可区分。
3. 音频帧（semantic_start <= main_id <= semantic_end）：
   - 彻底解耦 code0 与 code1：各自线性投影（2048 -> 1536）后 RMS 归一到 1.0 + 零初始化小残差表，再按可学标量 c0_scale / c1_scale（初值 1/√2）相加，进 Gemma 总 RMS 严格 1.000、50/50 均衡；
   - 砍掉 21.5M 音频 to_ple，改用 Gemma 原生多模态做法：静态 pad_token_id PLE（RMS=1.0）+ 可学 [num_layers, ple_dim] 全局偏置。

本模块完全纯张量操作、零 host sync，兼容训练、单条解码和 CUDA-graph 批量解码。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch import Tensor, nn

from student.frozen import _shard
from student.gemma import GEMMA_DIR, load_text_config
from student.init_projection import GEMMA_EMBED, GEMMA_PLE, TEACHER_EMBED, _semantic, pair_tokens

BOS_ID = 2  # Gemma-4-E2B <bos>
PAD_ID = 0  # Gemma-4-E2B <pad>
TABLE_WEIGHTS = "table.safetensors"
TABLE_META = "table.json"


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class V2InputAdapter(nn.Module):
    """输入离散行 [B, T, 3] int64（main_id, code0, code1）-> (embeds [B, T, H_g], ple [B, T, L, P_g])。"""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_text: int,
        num_ctrl: int,
        semantic_start: int,
        semantic_end: int,
        cb1_vocab: int,
        teacher_dim: int,
        gemma_hidden: int,
        num_layers: int,
        ple_dim: int,
        table_path: str | None = None,
        num_ext: int = 0,
        dtype: torch.dtype = torch.float32,
        buffer_dtype: torch.dtype = torch.bfloat16,
        device=None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_text = int(num_text)
        self.num_ctrl = int(num_ctrl)
        self.semantic_start = int(semantic_start)
        self.semantic_end = int(semantic_end)
        self.num_semantic = self.semantic_end - self.semantic_start + 1
        self.cb1_vocab = int(cb1_vocab)
        self.teacher_dim = int(teacher_dim)
        self.gemma_hidden = int(gemma_hidden)
        self.num_layers = int(num_layers)
        self.ple_dim = int(ple_dim)
        self.table_path = table_path
        self.extra_ctrl_ids: list[int] = []  # 表之外加进来的控制 id（student.json 的 input_v2.extra_ctrl_ids），排在表的 ctrl 行之后
        # 逐字行扩展（student/char_rows.py）：id 从 vocab_size 起的 num_ext 个，行接在文本表的后面，同样冻结；0 就是没有扩展
        self.num_ext = int(num_ext)
        self.num_ids = self.vocab_size + self.num_ext
        self.char_rows_path: str | None = None  # 扩展目录（student.json 的 input_v2.char_rows），load_char_rows 之后才有
        text_rows = max(1, self.num_text) + self.num_ext

        # 冻结查表 buffer（不存入 student.safetensors，从外部 table_path 与教师/Gemma 权重装入）
        self.register_buffer("text_id_map", torch.full((self.num_ids,), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("ctrl_id_map", torch.full((self.num_ids,), -1, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("text_embed", torch.zeros(text_rows, self.gemma_hidden, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("text_ple", torch.zeros(text_rows, self.num_layers, self.ple_dim, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("bos_embed", torch.zeros(self.gemma_hidden, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("bos_ple", torch.zeros(self.num_layers, self.ple_dim, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("audio_pad_ple", torch.zeros(self.num_layers, self.ple_dim, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("sem_prior", torch.zeros(self.num_semantic, self.teacher_dim, dtype=buffer_dtype, device=device), persistent=False)
        self.register_buffer("cb1_prior", torch.zeros(self.cb1_vocab, self.teacher_dim, dtype=buffer_dtype, device=device), persistent=False)

        # 可训练参数（全部存进 student.safetensors）
        self.ctrl_embed = nn.Parameter(torch.zeros(max(1, self.num_ctrl), self.gemma_hidden, dtype=dtype, device=device))
        self.ctrl_ple = nn.Parameter(torch.zeros(max(1, self.num_ctrl), self.num_layers, self.ple_dim, dtype=dtype, device=device))
        self.c0_proj = nn.Linear(self.teacher_dim, self.gemma_hidden, dtype=dtype, device=device)
        self.c1_proj = nn.Linear(self.teacher_dim, self.gemma_hidden, dtype=dtype, device=device)
        self.c0_delta = nn.Embedding(self.num_semantic, self.gemma_hidden, dtype=dtype, device=device)
        self.c1_delta = nn.Embedding(self.cb1_vocab, self.gemma_hidden, dtype=dtype, device=device)
        nn.init.zeros_(self.c0_delta.weight)
        nn.init.zeros_(self.c1_delta.weight)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.c0_scale = nn.Parameter(torch.tensor(inv_sqrt2, dtype=dtype, device=device))
        self.c1_scale = nn.Parameter(torch.tensor(inv_sqrt2, dtype=dtype, device=device))
        self.audio_ple_bias = nn.Parameter(torch.zeros(self.num_layers, self.ple_dim, dtype=dtype, device=device))

    char_split = False  # 拆字版学生（student/char_split.py）：存进 student.json 的 input_v2，解码时据此拆 prompt

    def offload_text_ple(self) -> None:
        """把冻结的 text_ple（约 4 GiB）挪到 CPU 的 pinned 内存，前向时按行取（训练省显存；推理不用）。"""
        self._buffers["text_ple"] = self.text_ple.cpu().pin_memory()

    def load_frozen_tables(self, table_dir: str | Path, *, sem_prior: Tensor, cb1_prior: Tensor) -> None:
        """从离线静态文本表与教师冻结权重填入全部非持久 buffer。"""
        table_dir = Path(table_dir)
        dev = self.c0_proj.weight.device
        bdt = self.text_embed.dtype
        # 表只管教师的 id 和表里的行；扩展的 id 和行在它们后面（load_char_rows 填）。没有扩展时这几个切片就是整个 buffer
        table_rows = self.text_embed.shape[0] - self.num_ext
        with safe_open(str(table_dir / TABLE_WEIGHTS), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            self.text_id_map[: self.vocab_size].copy_(f.get_tensor("text_id_map").to(device=dev, dtype=torch.long))
            self.ctrl_id_map[: self.vocab_size].copy_(f.get_tensor("ctrl_id_map").to(device=dev, dtype=torch.long))
            self.text_embed[:table_rows].copy_(f.get_tensor("text_embed").to(device=dev, dtype=bdt))
            if "text_ple" in keys:
                self.text_ple[:table_rows].copy_(f.get_tensor("text_ple").to(device=dev, dtype=bdt))
            else:
                # Windows ctypes 限制单张量 < 2 GiB，text_ple 按行分片存为 text_ple_0, text_ple_1, ...
                offset = 0
                shard_i = 0
                while f"text_ple_{shard_i}" in keys:
                    part = f.get_tensor(f"text_ple_{shard_i}")
                    n = part.shape[0]
                    self.text_ple[offset : offset + n].copy_(part.to(device=dev, dtype=bdt))
                    offset += n
                    shard_i += 1
                if offset != self.num_text:
                    raise ValueError(f"text_ple shards covered {offset} rows != num_text {self.num_text}")
            self.bos_embed.copy_(f.get_tensor("bos_embed").to(device=dev, dtype=bdt))
            self.bos_ple.copy_(f.get_tensor("bos_ple").to(device=dev, dtype=bdt))
            self.audio_pad_ple.copy_(f.get_tensor("audio_pad_ple").to(device=dev, dtype=bdt))
        self.sem_prior.copy_(sem_prior.to(device=dev, dtype=bdt))
        self.cb1_prior.copy_(cb1_prior.to(device=dev, dtype=bdt))
        self.table_path = str(table_dir)

    def load_char_rows(self, directory: str | Path) -> None:
        """装逐字行扩展（student/char_rows.py）：行放进文本表末尾的 num_ext 行，id vocab_size + k 查到第 k 行。
        扩展的 id_base 必须等于 vocab_size，行数等于构造时的 num_ext。"""
        from student.char_rows import ROWS_WEIGHTS, CharRows

        rows = CharRows.read(directory)
        if rows.id_base != self.vocab_size or rows.num_rows != self.num_ext:
            raise ValueError(
                f"{directory}: char rows start at id {rows.id_base} with {rows.num_rows} rows; "
                f"this adapter takes {self.num_ext} rows from id {self.vocab_size}"
            )
        first = self.text_embed.shape[0] - self.num_ext
        with safe_open(str(Path(directory) / ROWS_WEIGHTS), framework="pt", device="cpu") as f:
            embed, ple = f.get_tensor("embed"), f.get_tensor("ple")
        if tuple(embed.shape) != (self.num_ext, self.gemma_hidden) or tuple(ple.shape) != (self.num_ext, self.num_layers, self.ple_dim):
            raise ValueError(f"{directory}: rows are {tuple(embed.shape)} and {tuple(ple.shape)}; they do not fit this adapter")
        self.text_embed[first:].copy_(embed.to(dtype=self.text_embed.dtype))
        self.text_ple[first:].copy_(ple.to(dtype=self.text_ple.dtype))
        self.text_id_map[self.vocab_size :] = torch.arange(first, first + self.num_ext, device=self.text_id_map.device)
        self.char_rows_path = str(directory)

    def set_extra_ctrl_ids(self, ids) -> None:
        """加进额外的控制 id：num_ctrl 末尾的 len(ids) 行给它们，之后查 ctrl 分支（可训），不再查冻结文本表。
        须在 load_frozen_tables 之后调用（它会重写 ctrl_id_map）。id 必须是文本 token（有文本行可作初值）、不能重复、也不能已经是控制 id。"""
        ids = [int(i) for i in ids]
        if len(set(ids)) != len(ids):
            raise ValueError(f"extra ctrl ids repeat: {ids}")
        for tid in ids:
            if not 0 <= tid < self.vocab_size:
                raise ValueError(f"extra ctrl id {tid} is outside the vocab of {self.vocab_size}")
            if int(self.ctrl_id_map[tid]) >= 0:
                raise ValueError(f"extra ctrl id {tid} is already a control id")
            if int(self.text_id_map[tid]) < 0:
                raise ValueError(f"extra ctrl id {tid} is not a text token (no text row to start from)")
        base = self.num_ctrl - len(ids)
        if int(self.ctrl_id_map.max()) + 1 != base:  # the table's own control rows must end where the extra ones start
            raise ValueError(f"the table maps {int(self.ctrl_id_map.max()) + 1} control rows, but num_ctrl - extras is {base}")
        for i, tid in enumerate(ids):
            self.ctrl_id_map[tid] = base + i
        self.extra_ctrl_ids = ids

    def forward(self, rows: Tensor, input_pos: Tensor | None = None, audio_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """rows: [B, T, 3] int64 -> (embeds [B, T, H_g], ple [B, T, L, P_g]) in trainable param dtype.
        audio_mask [B, T] bool：只对音频帧行生效，嵌入置零、PLE 保留（训练时的 span mask）。"""
        pdt = self.c0_proj.weight.dtype
        dev = self.c0_proj.weight.device
        rows = rows.to(device=dev, dtype=torch.long)
        main_id = rows[..., 0].clamp(0, self.num_ids - 1)
        code1 = rows[..., 2].clamp(0, self.cb1_vocab - 1)

        is_sem = (main_id >= self.semantic_start) & (main_id <= self.semantic_end)
        ctrl_idx = self.ctrl_id_map[main_id]
        is_ctrl = ctrl_idx >= 0
        text_idx = self.text_id_map[main_id].clamp(min=0)

        # 1) 文本查表（默认分支）
        embeds = self.text_embed[text_idx].to(pdt)
        if self.text_ple.device == dev:
            ple = self.text_ple[text_idx].to(pdt)
        else:  # offload_text_ple 之后：在 CPU 上按行取，再拷到 GPU
            ple = self.text_ple[text_idx.cpu()].to(dev, non_blocking=True).to(pdt)

        # 2) 控制 token 分支
        c_idx_safe = ctrl_idx.clamp(min=0)
        ctrl_e = self.ctrl_embed[c_idx_safe]
        ctrl_p = self.ctrl_ple[c_idx_safe]
        embeds = torch.where(is_ctrl[..., None], ctrl_e, embeds)
        ple = torch.where(is_ctrl[..., None, None], ctrl_p, ple)

        # 3) 音频帧分支（解耦 code0 与 code1，各自 RMS 归一到 1.0 + 零初残差 + 1/√2 缩放）
        c0_idx = (main_id - self.semantic_start).clamp(0, self.num_semantic - 1)
        e0 = _rms_norm(self.c0_proj(self.sem_prior[c0_idx].to(pdt))) + self.c0_delta(c0_idx)
        e1 = _rms_norm(self.c1_proj(self.cb1_prior[code1].to(pdt))) + self.c1_delta(code1)
        audio_e = self.c0_scale * e0 + self.c1_scale * e1
        audio_p = (self.audio_pad_ple.to(pdt) + self.audio_ple_bias).expand_as(ple)
        embeds = torch.where(is_sem[..., None], audio_e, embeds)
        ple = torch.where(is_sem[..., None, None], audio_p, ple)
        if audio_mask is not None:
            drop = audio_mask.to(dev) & is_sem
            embeds = torch.where(drop[..., None], torch.zeros_like(embeds), embeds)

        # 4) 位置 0 强制映射到 Gemma <bos>（激活 Gemma4 attention sink；纯张量运算，CUDA-graph 安全）
        batch, length = main_id.shape
        if input_pos is None:
            pos = torch.arange(length, device=dev)[None, :].expand(batch, length)
        elif length == 1 and input_pos.shape[0] == batch:
            pos = input_pos.to(dev).reshape(batch, 1)
        else:
            pos = input_pos.to(dev)[None, :].expand(batch, length)
        is_pos0 = pos == 0
        embeds = torch.where(is_pos0[..., None], self.bos_embed.to(pdt), embeds)
        ple = torch.where(is_pos0[..., None, None], self.bos_ple.to(pdt), ple)
        return embeds, ple


def v2_embed_backbone_passthrough(frames: Tensor, _text_embeddings: Tensor) -> Tensor:
    """挂到 V2 学生 audio_decoder.embed_backbone：直接透传 [..., 3] 离散行 (main_id, code0, code1)。"""
    return frames[..., :3]


def _unicode_to_byte() -> dict[str, int]:
    """byte-level BPE（GPT-2 / Qwen）的字符 -> 原始字节：bytes_to_unicode 的逆表。"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _unicode_to_byte()


def byte_fallback_ids(t_tok, g_tok, tid: int) -> list[int] | None:
    """教师 token 的原始字节逐个对应 Gemma 的字节 token <0xNN>；token 不是纯 byte-level 字符或 Gemma 缺字节 token 时 None。"""
    piece = t_tok.id_to_token(tid)
    if not piece or any(ch not in _U2B for ch in piece):
        return None
    ids = [g_tok.token_to_id(f"<0x{_U2B[ch]:02X}>") for ch in piece]
    return None if any(i is None for i in ids) else ids


def build_offline_table(
    *,
    teacher_dir: str | Path,
    gemma_dir: str | Path,
    out_dir: str | Path,
) -> dict:
    """离线构建 Drama 3 -> Gemma 原生文本嵌入 + PLE 查表（纯 CPU，约 30–60 秒）。"""
    teacher_dir, gemma_dir, out_dir = Path(teacher_dir), Path(gemma_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d3_cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    vocab_size = int(d3_cfg["text_config"]["vocab_size"])
    sem_s = int(d3_cfg["semantic_start_token_id"])
    sem_e = int(d3_cfg["semantic_end_token_id"])
    gemma_cfg = load_text_config(gemma_dir)
    h_g = int(gemma_cfg.hidden_size)
    n_layers = int(gemma_cfg.num_hidden_layers)
    ple_dim = int(gemma_cfg.hidden_size_per_layer_input)
    emb_scale = math.sqrt(h_g)
    ple_scale = math.sqrt(ple_dim)

    t_tok = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    g_tok = Tokenizer.from_file(str(gemma_dir / "tokenizer.json"))
    tok_vocab = t_tok.get_vocab_size(with_added_tokens=True)
    special_ids = sorted(i for i, tok in t_tok.get_added_tokens_decoder().items() if tok.special and not (sem_s <= i <= sem_e))
    special_set = set(special_ids)

    pairs = pair_tokens(t_tok, g_tok, semantic=range(sem_s, sem_e + 1))
    t2g = dict(pairs)

    text_ids = [i for i in range(tok_vocab) if not (sem_s <= i <= sem_e) and i not in special_set]
    text_id_map = torch.full((vocab_size,), -1, dtype=torch.int32)
    for compact, tid in enumerate(text_ids):
        text_id_map[tid] = compact

    ctrl_id_map = torch.full((vocab_size,), -1, dtype=torch.int32)
    for compact, tid in enumerate(special_ids):
        ctrl_id_map[tid] = compact

    # 一次性顺序读入 Gemma 两张原生嵌入表（bf16，共 ~5.1 GiB 内存）
    with safe_open(str(gemma_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        g_emb = f.get_tensor(GEMMA_EMBED)  # [V_g, H_g] bf16
        g_ple = f.get_tensor(GEMMA_PLE)    # [V_g, L*P_g] bf16

    bos_embed = (g_emb[BOS_ID].float() * emb_scale).to(torch.bfloat16)
    bos_ple = (g_ple[BOS_ID].float() * ple_scale).reshape(n_layers, ple_dim).to(torch.bfloat16)
    audio_pad_ple = (g_ple[PAD_ID].float() * ple_scale).reshape(n_layers, ple_dim).to(torch.bfloat16)

    n_text = len(text_ids)
    text_embed = torch.empty((n_text, h_g), dtype=torch.bfloat16)
    text_ple = torch.empty((n_text, n_layers * ple_dim), dtype=torch.bfloat16)

    # 先批量填充精确共享的 1 对 1 token，未命中者批量走 Rust encode_batch + 向量化 index_add_
    exact_compacts: list[int] = []
    exact_gids: list[int] = []
    miss_compacts: list[int] = []
    miss_strings: list[str] = []
    miss_tids: list[int] = []
    for compact, tid in enumerate(text_ids):
        if tid in t2g:
            exact_compacts.append(compact)
            exact_gids.append(t2g[tid])
        else:
            miss_compacts.append(compact)
            miss_strings.append(t_tok.decode([tid], skip_special_tokens=False))
            miss_tids.append(tid)

    chunk = 8192
    for start in range(0, len(exact_compacts), chunk):
        c_idx = torch.tensor(exact_compacts[start : start + chunk], dtype=torch.long)
        g_idx = torch.tensor(exact_gids[start : start + chunk], dtype=torch.long)
        text_embed[c_idx] = (g_emb[g_idx].float() * emb_scale).to(torch.bfloat16)
        text_ple[c_idx] = (g_ple[g_idx].float() * ple_scale).to(torch.bfloat16)

    sub_list: list[tuple[int, list[int]]] = []
    empty_count = 0
    byte_count = 0
    if miss_strings:
        encoded = g_tok.encode_batch(miss_strings, add_special_tokens=False)
        for compact, enc, text, tid in zip(miss_compacts, encoded, miss_strings, miss_tids):
            byte_ids = byte_fallback_ids(t_tok, g_tok, tid) if "\ufffd" in text else None
            if byte_ids:  # 半个汉字：解码成「�」，原来全落到同一行；改按原始字节取 Gemma 的 <0xNN>
                byte_count += 1
                sub_list.append((compact, byte_ids))
            elif enc.ids:
                sub_list.append((compact, enc.ids))
            else:
                empty_count += 1
                sub_list.append((compact, [PAD_ID]))

    # 向量化均值聚合：每批 2048 条，一次 index_select + index_add_，比逐条循环快 50 倍以上
    sub_chunk = 2048
    for start in range(0, len(sub_list), sub_chunk):
        batch = sub_list[start : start + sub_chunk]
        bsz = len(batch)
        dst_rows = torch.tensor([c for c, _ in batch], dtype=torch.long)
        flat_gids = [gid for _, sub in batch for gid in sub]
        flat_dst = [local_i for local_i, (_, sub) in enumerate(batch) for _ in sub]
        inv_len = torch.tensor([1.0 / len(sub) for _, sub in batch], dtype=torch.float32)[:, None]
        g_idx = torch.tensor(flat_gids, dtype=torch.long)
        l_idx = torch.tensor(flat_dst, dtype=torch.long)

        acc_e = torch.zeros((bsz, h_g), dtype=torch.float32)
        acc_e.index_add_(0, l_idx, g_emb[g_idx].float())
        text_embed[dst_rows] = (acc_e * (inv_len * emb_scale)).to(torch.bfloat16)

        acc_p = torch.zeros((bsz, n_layers * ple_dim), dtype=torch.float32)
        acc_p.index_add_(0, l_idx, g_ple[g_idx].float())
        text_ple[dst_rows] = (acc_p * (inv_len * ple_scale)).to(torch.bfloat16)

    text_ple = text_ple.reshape(n_text, n_layers, ple_dim)
    del g_emb, g_ple

    # Windows safetensors 经 ctypes 限制单张量 < 2 GiB，text_ple 按每片 65536 行（~1.17 GiB）拆分存储
    tensors_to_save: dict[str, Tensor] = {
        "text_id_map": text_id_map,
        "ctrl_id_map": ctrl_id_map,
        "text_embed": text_embed.contiguous(),
        "bos_embed": bos_embed.contiguous(),
        "bos_ple": bos_ple.contiguous(),
        "audio_pad_ple": audio_pad_ple.contiguous(),
    }
    ple_shard_rows = 65536
    for shard_i, start in enumerate(range(0, n_text, ple_shard_rows)):
        tensors_to_save[f"text_ple_{shard_i}"] = text_ple[start : start + ple_shard_rows].contiguous()
    save_file(tensors_to_save, str(out_dir / TABLE_WEIGHTS), metadata={"format": "pt"})
    meta = {
        "format": 1,
        "teacher_checkpoint": str(teacher_dir),
        "gemma_checkpoint": str(gemma_dir),
        "vocab_size": vocab_size,
        "num_text": n_text,
        "num_ctrl": len(special_ids),
        "ctrl_ids": special_ids,
        "exact_shared": len(exact_compacts),
        "subtoken_mean": len(sub_list) - empty_count,
        "empty_fallback": empty_count,
        "byte_fallback": byte_count,
        "semantic_start": sem_s,
        "semantic_end": sem_e,
        "gemma_hidden": h_g,
        "num_layers": n_layers,
        "ple_dim": ple_dim,
    }
    (out_dir / TABLE_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def init_v2_student(
    *,
    source_dir: str | Path,
    table_dir: str | Path,
    out_dir: str | Path,
    seed: int = 0,
) -> dict:
    """从旧 L0/L1 学生目录（含 L0-vocab-ls 的 input_projection 和拟合好的 output_projection + output_input_rms）
    初始化一个 V2 学生目录：
    - 保留 output_projection 和 output_input_rms；
    - ctrl_embed / ctrl_ple 用旧 input_projection 作用在教师控制 token 嵌入后 RMS 归一到 1.0；
    - c0_proj / c1_proj 用旧 to_embed 权重初值（经过 forward 里 _rms_norm 自动落到 1.0），delta 零初始化。
    """
    from student.runtime import WEIGHTS, _torch_dtype, _write, read_meta

    source_dir, table_dir, out_dir = Path(source_dir), Path(table_dir), Path(out_dir)
    meta = read_meta(source_dir)
    if "lora" in meta:
        raise ValueError(f"{source_dir} has LoRA; initialize V2 from a level-0/level-1 projection directory")
    tmeta = json.loads((table_dir / TABLE_META).read_text(encoding="utf-8"))
    teacher_dir = Path(meta["teacher_checkpoint"])
    d3_cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    cb1_vocab = int(d3_cfg["audio_decoder_config"]["vocab_size"])
    num_semantic = int(tmeta["semantic_end"]) - int(tmeta["semantic_start"]) + 1
    h_g = int(tmeta["gemma_hidden"])
    n_layers = int(tmeta["num_layers"])
    ple_dim = int(tmeta["ple_dim"])
    pdt = _torch_dtype(meta.get("projection_dtype", "float32"))

    with safe_open(str(source_dir / WEIGHTS), framework="pt", device="cpu") as f:
        old_to_emb_w = f.get_tensor("input_projection.to_embed.weight").float()
        old_to_emb_b = f.get_tensor("input_projection.to_embed.bias").float()
        old_to_ple_w = f.get_tensor("input_projection.to_ple.weight").float()
        old_to_ple_b = f.get_tensor("input_projection.to_ple.bias").float()
        out_w = f.get_tensor("output_projection.weight")
        out_b = f.get_tensor("output_projection.bias")

    # 控制 token 初始化：经旧投影后逐行 RMS 归一到 1.0（确保 <|speaker:0..15|> 彼此可区分且尺度对齐 Gemma 原生 1.0）
    ctrl_ids = tmeta["ctrl_ids"]
    t_shard = _shard(teacher_dir, TEACHER_EMBED)
    with safe_open(str(t_shard), framework="pt", device="cpu") as f:
        view = f.get_slice(TEACHER_EMBED)
        lo, hi = min(ctrl_ids), max(ctrl_ids)
        block = view[lo : hi + 1]
        ctrl_raw = block.index_select(0, torch.tensor(ctrl_ids) - lo).float()

    ctrl_e = _rms_norm(torch.nn.functional.linear(ctrl_raw, old_to_emb_w, old_to_emb_b))
    ctrl_p_flat = torch.nn.functional.linear(ctrl_raw, old_to_ple_w, old_to_ple_b).reshape(len(ctrl_ids), n_layers, ple_dim)
    ctrl_p = _rms_norm(ctrl_p_flat)

    torch.manual_seed(seed)
    # c0_proj / c1_proj 用旧 to_embed 线性投影做平滑起点（前向带 _rms_norm，自动把 c0 与 c1 各自压到 RMS=1.0）
    tensors = {
        "input_projection.ctrl_embed": ctrl_e.to(pdt),
        "input_projection.ctrl_ple": ctrl_p.to(pdt),
        "input_projection.c0_proj.weight": old_to_emb_w.clone().to(pdt),
        "input_projection.c0_proj.bias": torch.zeros(h_g, dtype=pdt),
        "input_projection.c1_proj.weight": old_to_emb_w.clone().to(pdt),
        "input_projection.c1_proj.bias": torch.zeros(h_g, dtype=pdt),
        "input_projection.c0_delta.weight": torch.zeros(num_semantic, h_g, dtype=pdt),
        "input_projection.c1_delta.weight": torch.zeros(cb1_vocab, h_g, dtype=pdt),
        "input_projection.c0_scale": torch.tensor(1.0 / math.sqrt(2.0), dtype=pdt),
        "input_projection.c1_scale": torch.tensor(1.0 / math.sqrt(2.0), dtype=pdt),
        "input_projection.audio_ple_bias": torch.zeros(n_layers, ple_dim, dtype=pdt),
        "output_projection.weight": out_w,
        "output_projection.bias": out_b,
    }
    _write(
        out_dir,
        tensors,
        teacher_checkpoint=meta["teacher_checkpoint"],
        gemma_checkpoint=meta["gemma_checkpoint"],
        level=0,
        step=0,
        seed=seed,
        decoder_dtype=meta.get("decoder_dtype", "bfloat16"),
        projection_dtype=meta.get("projection_dtype", "float32"),
        output_input_rms=meta.get("output_input_rms", 1.0),
        input_v2={"table_dir": str(table_dir), "num_text": tmeta["num_text"], "num_ctrl": tmeta["num_ctrl"]},
    )
    return {"out_dir": str(out_dir), "table_dir": str(table_dir), "num_ctrl": len(ctrl_ids), "num_semantic": num_semantic, "cb1_vocab": cb1_vocab}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m student.input_v2")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-table")
    b.add_argument("--teacher", default="D:/drama3_data/models/drama-3-v2-experts-int4")
    b.add_argument("--gemma", default=str(GEMMA_DIR))
    b.add_argument("--out", required=True)

    i = sub.add_parser("init-student")
    i.add_argument("--from", dest="source", required=True)
    i.add_argument("--table", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.cmd == "build-table":
        torch.set_num_threads(8)
        meta = build_offline_table(teacher_dir=args.teacher, gemma_dir=args.gemma, out_dir=args.out)
        print(json.dumps({k: v for k, v in meta.items() if k != "ctrl_ids"}, ensure_ascii=False, indent=2))
    else:
        res = init_v2_student(source_dir=args.source, table_dir=args.table, out_dir=args.out, seed=args.seed)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

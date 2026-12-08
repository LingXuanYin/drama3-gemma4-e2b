"""V3 学生输入：文本走 Gemma-4-E2B 原生分词和原生 embed / PLE，控制 token 与音频帧沿用教师 id（M1，2026-12-06）。

教师（Drama 3，Qwen 词表）拼好的 prompt 行 [P, C] 里，连着的普通文本 token（不是 added token、不是语义 token）为一段：
按原始字节拼回字符串，用 Gemma 的 tokenizer 重新切，id 记成 TEXT_ID_OFFSET + Gemma id。特殊 / 控制 token
（<|im_start|>、<|speaker:N|>、<|phoneme_start|>、<|fim_*|> 等全部 added token）和音频帧行原样，所以它们隔断文本段。
Gemma 的文本行就是 Gemma 自己的嵌入：embed * sqrt(H)、PLE * sqrt(P)，冻结，和原生 Gemma 读文本时完全一样；
不再有 V2 离线表的多字词均值、拆字、逐字行扩展和字节行。

学生 id 空间：[0, TEXT_ID_OFFSET) 是教师 id（只会出现控制 token 和语义 token），[TEXT_ID_OFFSET, TEXT_ID_OFFSET + V_gemma)
是 Gemma 文本。适配器就是 V2InputAdapter（vocab_size = TEXT_ID_OFFSET + V_gemma，num_text = V_gemma），只是表从 Gemma
checkpoint 直接装（load_gemma_tables），控制 id 是教师全部非语义的 added token。

GemmaTextSplit 和 CharSplit 同一个接口（split / split_info / prompt），训练（online、offline）和解码都经 splitter_for 拿到它。
新行网格上 hidden 只对齐尾部的生成行（--hidden-loss var_mse 的 tail 模式）：教师第 P - 1 + t 行对学生第 P' - 1 + t 行。
index（教师 prompt 行 -> 学生行）按字符位置给出：一个教师 token 对到盖住它最后一个字符的 Gemma token。

    python -m student.input_v3 init --teacher DIR --gemma DIR --audio-from V2_STUDENT --out DIR [--seed 0] [--sliding-window 4096]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import Tensor

from student.char_split import Split
from student.init_projection import GEMMA_EMBED, GEMMA_PLE

TEXT_ID_OFFSET = 252288  # 教师 tokenizer 的 id 都在它之下（含 added token 和语义 token）
TEXT_MODE = "gemma"  # student.json input_v2.text
BOS_ID = 2
PAD_ID = 0
_BOILER_RE = re.compile(r"^(?:system\nSpeak out the provided text\.|system\n|user\n|assistant\n)")
_META_SPAN_RE = re.compile(r"\[[^\[\]\n]{1,120}\]|</?[A-Za-z][A-Za-z0-9_-]{0,30}>")
_SPOKEN_WORD_RE = re.compile(r" ?[^\W\d_]+", re.UNICODE)


def is_atomic_script_char(ch: str) -> bool:
    """汉字（含粤语扩展区）、日文假名、韩文音节：每个字符对应单个原生 Gemma token，按单字拆开以保证 50h 语料上的发音泛化。"""
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
        or 0x3040 <= cp <= 0x30FF
        or 0x31F0 <= cp <= 0x31FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _encode_plain(gemma: Tokenizer, sub: str, base_off: int) -> tuple[list[int], list[int]]:
    if not sub:
        return [], []
    enc = gemma.encode(sub, add_special_tokens=False)
    return list(enc.ids), [base_off + s for s, _ in enc.offsets]


def _encode_alpha_chunks(gemma: Tokenizer, word_with_opt_space: str, base_off: int) -> tuple[list[int], list[int]]:
    """口语拉丁/西文词拆成 <=3 字母的原生 Gemma 子词（首块保留前导空格 ▁ 词界），消除未见长词的语义近邻误读。"""
    has_sp = word_with_opt_space.startswith(" ")
    letters = word_with_opt_space[1:] if has_sp else word_with_opt_space
    if len(letters) <= 3:
        ids = gemma.encode(word_with_opt_space, add_special_tokens=False).ids
        if len(ids) == 1:
            return list(ids), [base_off]
    out_ids: list[int] = []
    out_starts: list[int] = []
    pos = 0
    first = True
    while pos < len(letters):
        matched = None
        for length in (3, 2, 1):
            if pos + length <= len(letters):
                piece = (" " + letters[pos : pos + length]) if (first and has_sp) else letters[pos : pos + length]
                c_off = base_off if (first and has_sp) else (base_off + (1 if has_sp else 0) + pos)
                ids = gemma.encode(piece, add_special_tokens=False).ids
                if len(ids) == 1:
                    matched = (ids[0], c_off, length)
                    break
        if matched is not None:
            out_ids.append(matched[0])
            out_starts.append(matched[1])
            pos += matched[2]
        else:
            piece = (" " + letters[pos]) if (first and has_sp) else letters[pos]
            c_off = base_off if (first and has_sp) else (base_off + (1 if has_sp else 0) + pos)
            sub_i, sub_s = _encode_plain(gemma, piece, c_off)
            out_ids.extend(sub_i)
            out_starts.extend(sub_s)
            pos += 1
        first = False
    return out_ids, out_starts


def _encode_span_atomic(gemma: Tokenizer, text: str, base_off: int, *, split_alpha: bool) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    starts: list[int] = []
    i, n = 0, len(text)
    while i < n:
        if is_atomic_script_char(text[i]):
            sub_i, sub_s = _encode_plain(gemma, text[i], base_off + i)
            ids.extend(sub_i)
            starts.extend(sub_s)
            i += 1
            continue
        j = i
        while j < n and not is_atomic_script_char(text[j]):
            j += 1
        seg = text[i:j]
        if not split_alpha:
            sub_i, sub_s = _encode_plain(gemma, seg, base_off + i)
            ids.extend(sub_i)
            starts.extend(sub_s)
        else:
            last = 0
            for m in _SPOKEN_WORD_RE.finditer(seg):
                if m.start() > last:
                    sub_i, sub_s = _encode_plain(gemma, seg[last : m.start()], base_off + i + last)
                    ids.extend(sub_i)
                    starts.extend(sub_s)
                sub_i, sub_s = _encode_alpha_chunks(gemma, m.group(0), base_off + i + m.start())
                ids.extend(sub_i)
                starts.extend(sub_s)
                last = m.end()
            if last < len(seg):
                sub_i, sub_s = _encode_plain(gemma, seg[last:], base_off + i + last)
                ids.extend(sub_i)
                starts.extend(sub_s)
        i = j
    return ids, starts


def encode_gemma_atomic(gemma: Tokenizer, text: str, *, is_phoneme: bool = False, after_im_start: bool = False,
                        latin_words: bool = False) -> tuple[list[int], list[int]]:
    """V3 原子发音切分：汉字/假名/韩文逐字走原生 Gemma token，[提示词]/<标签>/拼音串保持语义整词。口语拉丁词：latin_words 时
    是 Gemma 原生分词（整词，拼写到读音不按块组合；ADR-0005），否则拆成 <=3 字母的原生子词（V3-Atomic 原样）。"""
    split_alpha = not latin_words
    if is_phoneme:
        return _encode_plain(gemma, text, 0)
    ids: list[int] = []
    starts: list[int] = []
    pos = 0
    if after_im_start:
        bm = _BOILER_RE.match(text)
        if bm:
            sub_i, sub_s = _encode_plain(gemma, bm.group(0), 0)
            ids.extend(sub_i)
            starts.extend(sub_s)
            pos = bm.end()
    rem = text[pos:]
    last = 0
    for m in _META_SPAN_RE.finditer(rem):
        if m.start() > last:
            sub_i, sub_s = _encode_span_atomic(gemma, rem[last : m.start()], pos + last, split_alpha=split_alpha)
            ids.extend(sub_i)
            starts.extend(sub_s)
        sub_i, sub_s = _encode_span_atomic(gemma, m.group(0), pos + m.start(), split_alpha=False)
        ids.extend(sub_i)
        starts.extend(sub_s)
        last = m.end()
    if last < len(rem):
        sub_i, sub_s = _encode_span_atomic(gemma, rem[last:], pos + last, split_alpha=split_alpha)
        ids.extend(sub_i)
        starts.extend(sub_s)
    return ids, starts
AUDIO_KEYS = (  # init 时从 --audio-from 的 V2 学生拷过来的音频侧参数和输出投影
    "input_projection.c0_proj.weight", "input_projection.c0_proj.bias", "input_projection.c1_proj.weight",
    "input_projection.c1_proj.bias", "input_projection.c0_delta.weight", "input_projection.c1_delta.weight",
    "input_projection.c0_scale", "input_projection.c1_scale", "input_projection.audio_ple_bias",
    "output_projection.weight", "output_projection.bias",
)
CHUNK_ROWS = 16384  # 装表时一次换算这么多行（PLE 整表转 fp32 要 9 GiB）


def control_ids(tokenizer: Tokenizer, semantic_start: int, semantic_end: int) -> list[int]:
    """教师的控制 id：全部 added token（special 与否），语义 token 除外。"""
    return sorted(i for i in tokenizer.get_added_tokens_decoder() if not semantic_start <= i <= semantic_end)


class GemmaTextSplit:
    """教师 prompt 行 -> 学生 prompt 行：文本段换成 Gemma 原生分词（atomic=True 时汉字/假名/韩文逐字、口语西文 <=3 字母子词），其余行原样。"""

    split_tag = "gemma_text"  # online 索引按它区分拆法

    def __init__(self, tokenizer: Tokenizer, gemma_tokenizer: Tokenizer, *, atomic: bool = False, latin_words: bool = False) -> None:
        from student.input_v2 import _U2B  # byte-level BPE 的字符 -> 原始字节

        if tokenizer.get_vocab_size(with_added_tokens=True) > TEXT_ID_OFFSET:
            raise ValueError(f"the teacher tokenizer has ids past TEXT_ID_OFFSET {TEXT_ID_OFFSET}")
        self.tokenizer = tokenizer
        self.gemma = gemma_tokenizer
        self.atomic = bool(atomic)
        self.latin_words = bool(latin_words)
        if self.latin_words and not self.atomic:
            raise ValueError("latin_words is a variant of the atomic split")
        self.split_tag = ("gemma_atomic_lw" if self.latin_words else "gemma_atomic") if self.atomic else "gemma_text"
        self._u2b = _U2B
        self._added = set(tokenizer.get_added_tokens_decoder())
        self._phoneme_start = tokenizer.token_to_id("<|phoneme_start|>")
        self._im_start = tokenizer.token_to_id("<|im_start|>")
        self._vocab = tokenizer.get_vocab_size(with_added_tokens=True)
        self._bytes: dict[int, bytes | None] = {}
        self._runs: dict[tuple, tuple[list[int], list[int]]] = {}

    def token_bytes(self, tid: int) -> bytes | None:
        """普通文本 token 的原始字节；added token（控制、特殊、语义）、词表外的 id 是 None。"""
        if tid not in self._bytes:
            data = None
            if 0 <= tid < self._vocab and tid not in self._added:
                piece = self.tokenizer.id_to_token(tid)
                if piece and all(ch in self._u2b for ch in piece):
                    data = bytes(self._u2b[ch] for ch in piece)
            self._bytes[tid] = data
        return self._bytes[tid]

    def _run(self, run: tuple[int, ...], *, prev_tid: int = -1) -> tuple[list[int], list[int], list[bool]]:
        """一段文本 token -> (学生 id, 每个教师 token 对到的新行在这段里的下标, 每个教师 token 是否和那一行共边界：
        教师 token 的终点字符就是那一行的终点字符，且 token 本身在整字符上结束)。"""
        key = (run, prev_tid if self.atomic else -1)
        if key in self._runs:
            return self._runs[key]
        pieces = [self.token_bytes(tid) for tid in run]
        data = b"".join(pieces)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"a text run of the prompt is not whole UTF-8: {data!r}") from error
        if self.atomic:
            g_ids, starts = encode_gemma_atomic(
                self.gemma,
                text,
                is_phoneme=(prev_tid == self._phoneme_start and self._phoneme_start is not None),
                after_im_start=(prev_tid == self._im_start and self._im_start is not None),
                latin_words=self.latin_words,
            )
            if not g_ids:
                raise ValueError(f"Gemma gives no tokens for the text run {text!r}")
        else:
            enc = self.gemma.encode(text, add_special_tokens=False)
            if not enc.ids:
                raise ValueError(f"Gemma gives no tokens for the text run {text!r}")
            g_ids, starts = list(enc.ids), [start for start, _ in enc.offsets]
        index, exact, end, row = [], [], 0, 0
        for piece in pieces:
            end += len(piece)
            chars = len(data[:end].decode("utf-8", errors="ignore"))  # 到这个 token 为止的整字符数（只增不减，row 也是）
            while row + 1 < len(starts) and starts[row + 1] < chars:
                row += 1
            index.append(row)
            row_end = starts[row + 1] if row + 1 < len(starts) else len(text)
            try:
                whole = len(data[:end].decode("utf-8")) == chars  # token 在整字符上结束（字节级 BPE 会把一个字切成几段）
            except UnicodeDecodeError:
                whole = False
            exact.append(whole and row_end == chars)
        out = ([TEXT_ID_OFFSET + i for i in g_ids], index, exact)
        self._runs[key] = out
        return out

    def _exact(self, main: list[int]) -> tuple[list[int], list[int], list[int], list[bool]]:
        """(新网格的 main id, 每个新行照抄哪个旧行, 旧行 -> 新行下标, 旧行和新行是否严格对应)。"""
        ids: list[int] = []
        source: list[int] = []
        index: list[int] = []
        exact: list[bool] = []
        i, count = 0, len(main)
        while i < count:
            if self.token_bytes(main[i]) is None:
                ids.append(main[i])
                source.append(i)
                index.append(len(ids) - 1)
                exact.append(True)
                i += 1
                continue
            j = i + 1
            while j < count and self.token_bytes(main[j]) is not None:
                j += 1
            prev_tid = main[i - 1] if i > 0 else -1
            new, rows, same = self._run(tuple(main[i:j]), prev_tid=prev_tid)
            base = len(ids)
            ids += new
            source += [i] * len(new)  # 文本行除第 0 列外全 0，抄哪一行都一样
            index += [base + r for r in rows]
            exact += same
            i = j
        return ids, source, index, exact

    def split_info(self, prompt: Tensor) -> Split:
        ids, source, index, exact = self._exact(prompt[:, 0].tolist())
        new = prompt[torch.tensor(source, dtype=torch.long)]
        new[:, 0] = torch.tensor(ids, dtype=prompt.dtype)
        return Split(new, torch.tensor(index, dtype=torch.long), len(ids), torch.tensor(exact, dtype=torch.bool))

    def split(self, prompt: Tensor) -> tuple[Tensor, Tensor]:
        info = self.split_info(prompt)
        return info.prompt, info.index

    def prompt(self, prompt: Tensor) -> Tensor:
        """解码用：只要新 prompt。"""
        return self.split_info(prompt).prompt

    def text(self, main) -> str:
        """学生 main id 序列的文本：Gemma 段用 Gemma 解码，教师的 added token 写它的字面。核对用。"""
        out, run = [], []
        decoder = self.tokenizer.get_added_tokens_decoder()
        for tid in (int(i) for i in main):
            if tid >= TEXT_ID_OFFSET:
                run.append(tid - TEXT_ID_OFFSET)
                continue
            if run:
                out.append(self.gemma.decode(run, skip_special_tokens=False))
                run = []
            out.append(decoder[tid].content if tid in decoder else f"<{tid}>")
        if run:
            out.append(self.gemma.decode(run, skip_special_tokens=False))
        return "".join(out)


def gemma_tokenizer(gemma_dir) -> Tokenizer:
    return Tokenizer.from_file(str(Path(gemma_dir) / "tokenizer.json"))


def load_gemma_tables(adapter, gemma_dir, ctrl_ids: list[int], *, sem_prior: Tensor, cb1_prior: Tensor) -> None:
    """V2InputAdapter（vocab_size = TEXT_ID_OFFSET + V_gemma，num_text = V_gemma，num_ctrl = len(ctrl_ids)）的冻结 buffer
    直接从 Gemma checkpoint 装：文本行是原生 embed * sqrt(H) 和 PLE * sqrt(P)，<bos> 与音频的 <pad> PLE 同 V2 表。"""
    from student.gemma import load_text_config

    config = load_text_config(gemma_dir)
    hidden, layers, ple_dim = int(config.hidden_size), int(config.num_hidden_layers), int(config.hidden_size_per_layer_input)
    emb_scale, ple_scale = math.sqrt(hidden), math.sqrt(ple_dim)
    if adapter.vocab_size != TEXT_ID_OFFSET + adapter.num_text or adapter.num_ext:
        raise ValueError(f"the adapter is not a V3 one: vocab {adapter.vocab_size}, num_text {adapter.num_text}, num_ext {adapter.num_ext}")
    if adapter.num_ctrl != len(ctrl_ids) or max(ctrl_ids) >= TEXT_ID_OFFSET:
        raise ValueError(f"{len(ctrl_ids)} control ids for {adapter.num_ctrl} control rows")
    dev = adapter.c0_proj.weight.device
    bdt = adapter.text_embed.dtype
    with safe_open(str(Path(gemma_dir) / "model.safetensors"), framework="pt", device="cpu") as f:
        emb, ple = f.get_slice(GEMMA_EMBED), f.get_slice(GEMMA_PLE)
        vocab = int(emb.get_shape()[0])
        if vocab != adapter.num_text:
            raise ValueError(f"Gemma has {vocab} text rows; the adapter has {adapter.num_text}")
        for start in range(0, vocab, CHUNK_ROWS):
            stop = min(vocab, start + CHUNK_ROWS)
            adapter.text_embed[start:stop].copy_((emb[start:stop].float() * emb_scale).to(device=dev, dtype=bdt))
            rows = (ple[start:stop].float() * ple_scale).reshape(stop - start, layers, ple_dim)
            adapter.text_ple[start:stop].copy_(rows.to(device=adapter.text_ple.device, dtype=bdt))
        bos_e, bos_p, pad_p = emb[BOS_ID : BOS_ID + 1], ple[BOS_ID : BOS_ID + 1], ple[PAD_ID : PAD_ID + 1]
    adapter.bos_embed.copy_((bos_e[0].float() * emb_scale).to(device=dev, dtype=bdt))
    adapter.bos_ple.copy_((bos_p[0].float() * ple_scale).reshape(layers, ple_dim).to(device=dev, dtype=bdt))
    adapter.audio_pad_ple.copy_((pad_p[0].float() * ple_scale).reshape(layers, ple_dim).to(device=dev, dtype=bdt))
    adapter.text_id_map.fill_(-1)
    adapter.text_id_map[TEXT_ID_OFFSET:] = torch.arange(vocab, device=adapter.text_id_map.device)
    adapter.ctrl_id_map.fill_(-1)
    adapter.ctrl_id_map[torch.tensor(ctrl_ids, device=adapter.ctrl_id_map.device)] = torch.arange(len(ctrl_ids), device=adapter.ctrl_id_map.device)
    adapter.sem_prior.copy_(sem_prior.to(device=dev, dtype=bdt))
    adapter.cb1_prior.copy_(cb1_prior.to(device=dev, dtype=bdt))
    adapter.table_path = None
    adapter.gemma_text = True
    adapter.ctrl_ids = list(ctrl_ids)


def orthogonal_rows(count: int, width: int, generator: torch.Generator) -> Tensor:
    """[count, width]：两两正交、每行 RMS 1.0（范数 sqrt(width)）。count 不能超过 width。"""
    if count > width:
        raise ValueError(f"{count} orthogonal rows do not fit in {width} dimensions")
    q, _ = torch.linalg.qr(torch.randn(width, count, generator=generator, dtype=torch.float64))
    return (q.T * math.sqrt(width)).float()


def init_v3_student(*, teacher_dir, gemma_dir, audio_from, out_dir, seed: int = 0, sliding_window: int | None = None) -> dict:
    """新的 V3 学生目录（level 0，step 0）：Gemma decoder 是原生权重（不写进目录）；控制行正交、RMS 1.0
    （embed 一组，PLE 每层一组）；音频侧参数、输出投影和 output_input_rms 拷自 audio_from（一个 V2 学生目录）。"""
    from student.gemma import load_text_config
    from student.runtime import WEIGHTS, _write, read_meta

    teacher_dir, gemma_dir, audio_from, out_dir = Path(teacher_dir), Path(gemma_dir), Path(audio_from), Path(out_dir)
    d3 = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    ctrl = control_ids(Tokenizer.from_file(str(teacher_dir / "tokenizer.json")), int(d3["semantic_start_token_id"]),
                       int(d3["semantic_end_token_id"]))
    config = load_text_config(gemma_dir)
    hidden, layers, ple_dim = int(config.hidden_size), int(config.num_hidden_layers), int(config.hidden_size_per_layer_input)
    source = read_meta(audio_from)
    if "input_v2" not in source or "lora" in source:
        raise ValueError(f"{audio_from} is not a V2 student without LoRA; its audio side cannot seed a V3 student")
    with safe_open(str(audio_from / WEIGHTS), framework="pt", device="cpu") as f:
        missing = [k for k in AUDIO_KEYS if k not in f.keys()]
        if missing:
            raise ValueError(f"{audio_from} lacks {missing}")
        tensors = {k: f.get_tensor(k) for k in AUDIO_KEYS}
    pdt = tensors["input_projection.c0_proj.weight"].dtype
    gen = torch.Generator().manual_seed(seed)
    tensors["input_projection.ctrl_embed"] = orthogonal_rows(len(ctrl), hidden, gen).to(pdt)
    tensors["input_projection.ctrl_ple"] = torch.stack([orthogonal_rows(len(ctrl), ple_dim, gen) for _ in range(layers)], 1).to(pdt)
    window = int(sliding_window) if sliding_window is not None else int(config.sliding_window)
    _write(
        out_dir,
        tensors,
        teacher_checkpoint=str(teacher_dir),
        gemma_checkpoint=str(gemma_dir),
        level=0,
        step=0,
        seed=seed,
        decoder_dtype=source.get("decoder_dtype", "bfloat16"),
        projection_dtype=str(pdt).removeprefix("torch."),
        output_input_rms=float(source.get("output_input_rms", 1.0)),
        sliding_window=window,
        input_v2={"text": TEXT_MODE, "num_text": int(config.vocab_size), "num_ctrl": len(ctrl), "ctrl_ids": ctrl},
    )
    return {"out_dir": str(out_dir), "num_ctrl": len(ctrl), "num_text": int(config.vocab_size), "sliding_window": window,
            "audio_from": str(audio_from)}


def init_v3_from_stage2(*, stage2_dir, teacher_dir, gemma_dir, out_dir, sliding_window: int, latin_words: bool = True,
                        record_teacher=None, record_gemma=None, seed: int = 0) -> dict:
    """V2 的第 3 级学生（Stage-2）-> V3-atomic 学生目录（level 3，step 0），无损：
    decoder 的全部张量（含训过的 per_layer，之后的训练冻结它们，但存盘照写）原样拷贝；音频侧参数、输出投影、output_input_rms、
    tower LoRA 原样拷贝；控制行按 token id 搬 Stage-2 的行（V2 表的 ctrl_ids 加 extra_ctrl_ids），Stage-2 没有的 id 正交初始化、
    RMS 1.0。文本行是 Gemma 原生表（装载时从 Gemma checkpoint 读）。record_teacher / record_gemma：写进 student.json 的路径
    （缺省就是读文件用的路径；Colab 上的路径和本机不同时给）。"""
    from safetensors.torch import load_file

    from student.gemma import load_text_config
    from student.runtime import TOWER_WEIGHTS, WEIGHTS, _write, read_meta

    stage2_dir, teacher_dir, gemma_dir, out_dir = Path(stage2_dir), Path(teacher_dir), Path(gemma_dir), Path(out_dir)
    meta = read_meta(stage2_dir)
    v2 = meta.get("input_v2") or {}
    if meta.get("level") != 3 or "table_dir" not in v2 or "lora" in meta:
        raise ValueError(f"{stage2_dir} is not a level-3 V2 student without LoRA")
    d3 = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    ctrl = control_ids(Tokenizer.from_file(str(teacher_dir / "tokenizer.json")), int(d3["semantic_start_token_id"]),
                       int(d3["semantic_end_token_id"]))
    table = json.loads((Path(v2["table_dir"]) / "table.json").read_text(encoding="utf-8"))
    old_ctrl = [int(i) for i in table["ctrl_ids"]] + [int(i) for i in v2.get("extra_ctrl_ids", [])]
    old_row = {cid: k for k, cid in enumerate(old_ctrl)}
    config = load_text_config(gemma_dir)
    hidden, layers, ple_dim = int(config.hidden_size), int(config.num_hidden_layers), int(config.hidden_size_per_layer_input)
    with safe_open(str(stage2_dir / WEIGHTS), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        missing = [k for k in AUDIO_KEYS if k not in keys]
        if missing:
            raise ValueError(f"{stage2_dir} lacks {missing}")
        tensors = {k: f.get_tensor(k) for k in keys if k.startswith("core.decoder.") or k in AUDIO_KEYS}
        old_embed, old_ple = f.get_tensor("input_projection.ctrl_embed"), f.get_tensor("input_projection.ctrl_ple")
    if old_embed.shape[0] != len(old_ctrl):
        raise ValueError(f"{stage2_dir}: {old_embed.shape[0]} control rows for {len(old_ctrl)} control ids")
    gen = torch.Generator().manual_seed(seed)
    embed = orthogonal_rows(len(ctrl), hidden, gen).to(old_embed.dtype)
    ple = torch.stack([orthogonal_rows(len(ctrl), ple_dim, gen) for _ in range(layers)], 1).to(old_ple.dtype)
    carried = []
    for k, cid in enumerate(ctrl):
        if cid in old_row:
            embed[k] = old_embed[old_row[cid]]
            ple[k] = old_ple[old_row[cid]]
            carried.append(cid)
    tensors["input_projection.ctrl_embed"], tensors["input_projection.ctrl_ple"] = embed, ple
    tower = meta.get("tower_lora")
    tower_tensors = load_file(str(stage2_dir / TOWER_WEIGHTS)) if tower else None
    input_v2 = {"text": TEXT_MODE, "atomic": True, "num_text": int(config.vocab_size), "num_ctrl": len(ctrl), "ctrl_ids": ctrl}
    if latin_words:
        input_v2["latin"] = "word"
    _write(
        out_dir,
        tensors,
        teacher_checkpoint=str(record_teacher or teacher_dir),
        gemma_checkpoint=str(record_gemma or gemma_dir),
        level=3,
        step=0,
        seed=seed,
        decoder_dtype=meta.get("decoder_dtype", "bfloat16"),
        projection_dtype=meta.get("projection_dtype", "float32"),
        output_input_rms=float(meta.get("output_input_rms", 1.0)),
        sliding_window=int(sliding_window),
        input_v2=input_v2,
        tower_lora=tower,
        tower_tensors=tower_tensors,
    )
    decoder = [k for k in tensors if k.startswith("core.decoder.")]
    return {"out_dir": str(out_dir), "decoder_tensors": len(decoder), "per_layer_tensors": sum("per_layer" in k for k in decoder),
            "ctrl_carried": len(carried), "ctrl_new": [cid for cid in ctrl if cid not in old_row], "sliding_window": int(sliding_window),
            "latin": "word" if latin_words else "chunks", "tower_lora": tower}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m student.input_v3", description="V3 学生（Gemma 原生文本）")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init", help="新建 V3 学生目录")
    p.add_argument("--teacher", required=True)
    p.add_argument("--gemma", required=True)
    p.add_argument("--audio-from", required=True, help="V2 学生目录：拷它的音频侧参数、输出投影和 output_input_rms（建议 L0 拟合过输出投影的目录）")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sliding-window", type=int, default=None, help="写进 student.json；缺省是 Gemma 原生 512")
    q = sub.add_parser("from-stage2", help="Stage-2（V2 第 3 级）学生无损转成 V3-atomic 学生目录")
    q.add_argument("--stage2", required=True)
    q.add_argument("--teacher", required=True)
    q.add_argument("--gemma", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--sliding-window", type=int, required=True, help="写进 student.json（512 或 4096，见窗口 A/B）")
    q.add_argument("--latin", choices=("word", "chunks"), default="word", help="口语拉丁词：Gemma 原生整词（缺省）或 <=3 字母块")
    q.add_argument("--record-teacher", default=None, help="写进 student.json 的教师路径（缺省同 --teacher）")
    q.add_argument("--record-gemma", default=None, help="写进 student.json 的 Gemma 路径（缺省同 --gemma）")
    args = parser.parse_args(argv)
    if Path(args.out, "student.json").exists():
        print(f"error: {args.out} already holds a student", flush=True)
        return 2
    if args.command == "from-stage2":
        print(json.dumps(init_v3_from_stage2(stage2_dir=args.stage2, teacher_dir=args.teacher, gemma_dir=args.gemma, out_dir=args.out,
                                             sliding_window=args.sliding_window, latin_words=args.latin == "word",
                                             record_teacher=args.record_teacher, record_gemma=args.record_gemma),
                         ensure_ascii=False), flush=True)
        return 0
    print(json.dumps(init_v3_student(teacher_dir=args.teacher, gemma_dir=args.gemma, audio_from=args.audio_from, out_dir=args.out,
                                     seed=args.seed, sliding_window=args.sliding_window), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

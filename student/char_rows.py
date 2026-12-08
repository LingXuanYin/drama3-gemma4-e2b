"""逐字行：学生文本输入的扩展 id，让 Gemma 有而 Qwen 没有的汉字拿到 Gemma 的原生向量。

Qwen（Drama 3 的分词）只有 5425 个汉字（U+4E00–9FFF）是单个 token，Gemma 有 9438 个；差的 4016 个字（岌 獒 窈 窕 逑 …）
在 Qwen 里是字节碎片，V2 表给碎片的是 Gemma 字节 token 的均值行，学生分不清这些字。扩展加的 id 只给拆字
（student/char_split.py）之后的学生输入用，不进教师、lm_head、main 候选：

    id_base + b          b = 0..255：UTF-8 字节 b，行是 Gemma <0xNN> 的原生 embed + PLE（两边都没有的字逐字节用它）
    id_base + 256 + k    chars[k]：Gemma 是单个 token、Qwen 不是的汉字，行是该 Gemma token 的原生 embed + PLE

id_base 是教师 config 的 text vocab_size（252288），所有教师 id 都比它小。行的缩放和 V2 表里 1 对 1 的行一样
（embed × √hidden，PLE × √ple_dim，bf16；见 student/input_v2.py 的 build_offline_table）。

扩展目录和表目录一样放在学生目录之外，student.json 的 input_v2.char_rows 记它的路径（不重建表，已训的 checkpoint 和它的表照旧能用）：
  char_rows.json          format、id_base、chars、两个 checkpoint 的路径、维度
  char_rows.safetensors   embed [256 + n, H]、ple [256 + n, L, P]（bf16）、gemma_ids [256 + n]（各行取自 Gemma 的哪个 token）

    python -m student.add_char_rows --checkpoint 学生目录 --out 新目录 --rows 扩展目录
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

ROWS_META = "char_rows.json"
ROWS_WEIGHTS = "char_rows.safetensors"
FORMAT = 1
NUM_BYTES = 256
# 汉字：扩展 A、基本区、兼容表意文字、扩展 B 及以后。拆字（有扩展时）和扩展里收哪些字，用同一个判定。
HAN_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF))
BLOCK_GAP = 4096  # 读 Gemma 的行：行号相差不到这么多的并成一段顺序读


def is_han(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in HAN_RANGES)


def special_ids(tokenizer) -> frozenset[int]:
    return frozenset(i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special)


def single_token(tokenizer, ch: str, special: frozenset[int]) -> int | None:
    """ch 单独编码恰好是一个非特殊 token（special 是 special_ids(tokenizer)）、且它解码回 ch：那个 id；否则 None。"""
    ids = tokenizer.encode(ch, add_special_tokens=False).ids
    if len(ids) != 1 or ids[0] in special or tokenizer.decode(ids, skip_special_tokens=False) != ch:
        return None
    return ids[0]


@dataclass(frozen=True)
class CharRows:
    """扩展目录的清单（不读行）。"""

    directory: Path
    id_base: int
    chars: str
    gemma_hidden: int
    num_layers: int
    ple_dim: int

    @classmethod
    def read(cls, directory) -> "CharRows":
        directory = Path(directory)
        data = json.loads((directory / ROWS_META).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{directory / ROWS_META}: format {data.get('format')!r}; this code reads format {FORMAT}")
        if int(data.get("num_bytes", NUM_BYTES)) != NUM_BYTES:
            raise ValueError(f"{directory / ROWS_META}: num_bytes must be {NUM_BYTES}")
        chars = data["chars"]
        if len(set(chars)) != len(chars):
            raise ValueError(f"{directory / ROWS_META}: chars repeat")
        return cls(directory, int(data["id_base"]), chars, int(data["gemma_hidden"]), int(data["num_layers"]), int(data["ple_dim"]))

    @property
    def num_rows(self) -> int:
        return NUM_BYTES + len(self.chars)

    def byte_id(self, byte: int) -> int:
        return self.id_base + byte

    def char_ids(self) -> dict[str, int]:
        """字 -> 它的扩展 id。"""
        return {ch: self.id_base + NUM_BYTES + k for k, ch in enumerate(self.chars)}

    def piece(self, token_id: int) -> bytes | None:
        """扩展 id 代表的字节串（单个字节，或一个字的 UTF-8）；不是扩展 id 时 None。"""
        k = token_id - self.id_base
        if 0 <= k < NUM_BYTES:
            return bytes([k])
        if NUM_BYTES <= k < self.num_rows:
            return self.chars[k - NUM_BYTES].encode("utf-8")
        return None


def gemma_only_chars(teacher_tokenizer, gemma_tokenizer) -> str:
    """Gemma 是单个 token、教师（Qwen）不是的汉字，按码位排。"""
    teacher_special, gemma_special = special_ids(teacher_tokenizer), special_ids(gemma_tokenizer)
    out = []
    for low, high in HAN_RANGES:
        for code in range(low, high + 1):
            ch = chr(code)
            if single_token(gemma_tokenizer, ch, gemma_special) is not None and single_token(teacher_tokenizer, ch, teacher_special) is None:
                out.append(ch)
    return "".join(out)


def gemma_rows(gemma_dir, gemma_ids: list[int]):
    """Gemma 这些 token 的原生行，缩放成库实际用的值：(embed [n, H], ple [n, L, P])，bf16。
    只读覆盖这些行的几段（字节 token 在 238–493，汉字在 24 万到 25.6 万之间），不把两张表整个读进来。"""
    import torch
    from safetensors import safe_open

    from student.gemma import load_text_config
    from student.init_projection import GEMMA_EMBED, GEMMA_PLE

    config = load_text_config(gemma_dir)
    hidden, layers, ple_dim = int(config.hidden_size), int(config.num_hidden_layers), int(config.hidden_size_per_layer_input)
    order = sorted(set(gemma_ids))
    blocks: list[list[int]] = []
    for gid in order:
        if blocks and gid - blocks[-1][-1] <= BLOCK_GAP:
            blocks[-1].append(gid)
        else:
            blocks.append([gid])
    embed = torch.empty((len(order), hidden), dtype=torch.bfloat16)
    ple = torch.empty((len(order), layers * ple_dim), dtype=torch.bfloat16)
    with safe_open(str(Path(gemma_dir) / "model.safetensors"), framework="pt", device="cpu") as f:
        embed_view, ple_view = f.get_slice(GEMMA_EMBED), f.get_slice(GEMMA_PLE)
        count = embed_view.get_shape()[0]
        if order and (order[0] < 0 or order[-1] >= count):  # 越界切片会静默返回空
            raise ValueError(f"Gemma has {count} rows; asked for {order[0]}..{order[-1]}")
        done = 0
        for block in blocks:
            pick = torch.tensor(block) - block[0]
            rows = slice(done, done + len(block))
            embed[rows] = (embed_view[block[0] : block[-1] + 1].index_select(0, pick).float() * math.sqrt(hidden)).to(torch.bfloat16)
            ple[rows] = (ple_view[block[0] : block[-1] + 1].index_select(0, pick).float() * math.sqrt(ple_dim)).to(torch.bfloat16)
            done += len(block)
    place = {gid: k for k, gid in enumerate(order)}
    back = torch.tensor([place[gid] for gid in gemma_ids], dtype=torch.long)
    return embed[back], ple[back].reshape(len(gemma_ids), layers, ple_dim)


def build_char_rows(*, teacher_dir, gemma_dir, out_dir, chars: str | None = None) -> CharRows:
    """写扩展目录（纯 CPU）。chars 不给就是全部「Gemma 有、Qwen 没有」的汉字；给了就只收这些（每个都必须是这样的字）。"""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer

    teacher_dir, gemma_dir, out_dir = Path(teacher_dir), Path(gemma_dir), Path(out_dir)
    if (out_dir / ROWS_META).exists():
        raise ValueError(f"{out_dir / ROWS_META} already exists")
    id_base = int(json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))["text_config"]["vocab_size"])
    teacher = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    gemma = Tokenizer.from_file(str(gemma_dir / "tokenizer.json"))
    if teacher.get_vocab_size(with_added_tokens=True) > id_base:
        raise ValueError(f"the teacher tokenizer has ids past vocab_size {id_base}")
    teacher_special, gemma_special = special_ids(teacher), special_ids(gemma)
    if chars is None:
        chars = gemma_only_chars(teacher, gemma)
    else:
        chars = "".join(sorted(set(chars)))
        wrong = [
            ch for ch in chars
            if not is_han(ch) or single_token(gemma, ch, gemma_special) is None or single_token(teacher, ch, teacher_special) is not None
        ]
        if wrong:
            raise ValueError(f"not Han characters that only Gemma has as one token: {''.join(wrong)}")
    byte_ids = [gemma.token_to_id(f"<0x{byte:02X}>") for byte in range(NUM_BYTES)]
    if any(gid is None for gid in byte_ids):
        raise ValueError("the Gemma tokenizer lacks some <0xNN> byte tokens")
    gemma_ids = byte_ids + [single_token(gemma, ch, gemma_special) for ch in chars]
    embed, ple = gemma_rows(gemma_dir, gemma_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {"embed": embed.contiguous(), "ple": ple.contiguous(), "gemma_ids": torch.tensor(gemma_ids, dtype=torch.int32)},
        str(out_dir / ROWS_WEIGHTS),
        metadata={"format": "pt"},
    )
    meta = {
        "format": FORMAT,
        "teacher_checkpoint": str(teacher_dir),
        "gemma_checkpoint": str(gemma_dir),
        "id_base": id_base,
        "num_bytes": NUM_BYTES,
        "num_chars": len(chars),
        "gemma_hidden": int(embed.shape[1]),
        "num_layers": int(ple.shape[1]),
        "ple_dim": int(ple.shape[2]),
        "chars": chars,
    }
    (out_dir / ROWS_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return CharRows.read(out_dir)

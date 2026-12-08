"""拆字：把 prompt 里的多字中文 token 拆成逐字 token，学生按字学发音。两种模式，由 student.json 的 input_v2 决定（splitter_for）。

教师（Qwen）把中文切成多字词，训练文本里约 2 万个不同的词 token、频次中位数 2；学生的文本嵌入是冻结的逐 token 查表，
只能逐个词去背发音。逐字后只有约 3900 个字。

旧模式（input_v2 只有 char_split）：只拆最后一个 user 轮；一个 token 的字全是单个 Qwen token 才拆，所以 Qwen 没有的字
（岌 獒 …，约占字种的一半）仍是字节碎片，在 V2 表里是字节行的均值。当时只拆当前 user 轮的理由：tower 消融里目标文本段的
行网格可以自由变，系统和参考文本段不行。逐字行模式按工单改成各段都拆，这一条没有重新量过。

逐字行模式（input_v2 有 char_rows，见 student/char_rows.py）：system 段（参考文本）、历史轮、当前 user 轮一样拆。
文本先按 token 的原始字节拼回字符串，再逐个汉字（char_rows.is_han）：
    这个字是单个 Qwen token        -> 那个 Qwen id（和旧模式一样）
    否则 Gemma 有这个字（单个 token） -> 扩展 id，行是 Gemma 的原生 embed + PLE
    否则                           -> 它的 UTF-8 字节，每个字节一行（Gemma 的 <0xNN> 行，不取均值）
不动的：特殊 / 控制 token（<|...|>，含语义 token 即音频行）、<|phoneme_start|> 到 <|phoneme_end|> 之间的拼音、
不含汉字的 token（英文提示词 [sad, quietly]、<whisper> 这类尖括号标签、标点）、汉字和别的字符混在一个 token 里的
（日文「願い」这类，共 1902 个 token）。扩展 id 只进学生输入，教师、lm_head、main 候选都见不到。

split 返回新 prompt 和每个旧行在新网格上的下标（被拆的 token 取它最后一个字节所在的那一行），训练用它把学生 hidden 对回教师
网格。逐字行模式下两个碎片行可以对到同一个新行（下标不减、不一定递增），新 prompt 可能比旧的短。生成行是尾部对齐的：
教师第 P - 1 + t 行对学生第 P' - 1 + t 行（P' 是 split_info 的 rows）。
"""

from typing import NamedTuple

import torch
from torch import Tensor

from student.char_rows import CharRows, is_han


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿"


class Split(NamedTuple):
    """split_info 的结果。rows 是学生网格的 prompt 行数 P'。"""

    prompt: Tensor  # [P', C]
    index: Tensor  # [P]：教师网格的 prompt 行 -> 学生网格的行
    rows: int
    # [P] bool（V3 的 GemmaTextSplit 才给）：教师行和它对到的学生行严格对应——控制行、音频行，以及终点字符和学生某行终点
    # 字符相同的文本行（「共边界」）。只有这些行的 hidden 拿来和教师比（exact-row split loss）。None：不区分。
    exact: Tensor | None = None

    def teacher_rows(self, frames: int) -> Tensor:
        """[P + frames]：教师网格每一行（prompt 行，再加 frames 个生成行）在学生网格上的下标。生成行尾部对齐。"""
        return torch.cat([self.index, self.rows + torch.arange(frames)])


def _units(data: bytes) -> list[tuple[int, int, str | None]]:
    """字节串切成 (起, 止, 字)：合法的 UTF-8 序列是一个字；不合法的字节各自一段，字为 None。"""
    out = []
    i, n = 0, len(data)
    while i < n:
        lead = data[i]
        size = 1 if lead < 0x80 else 2 if 0xC2 <= lead <= 0xDF else 3 if 0xE0 <= lead <= 0xEF else 4 if 0xF0 <= lead <= 0xF4 else 0
        ch = None
        if size and i + size <= n:
            try:
                ch = data[i : i + size].decode("utf-8")
            except UnicodeDecodeError:
                ch = None
        if ch is None:
            size = 1
        out.append((i, i + size, ch))
        i += size
    return out


class CharSplit:
    def __init__(self, tokenizer, char_rows: CharRows | None = None) -> None:
        self.tokenizer = tokenizer
        self.im_start = tokenizer.token_to_id("<|im_start|>")
        self.im_end = tokenizer.token_to_id("<|im_end|>")
        user = tokenizer.encode("user", add_special_tokens=False).ids
        if self.im_start is None or self.im_end is None or len(user) != 1:
            raise ValueError("tokenizer lacks <|im_start|>, <|im_end|> or a single 'user' token")
        self.user = user[0]
        self._pieces: dict[int, list[int] | None] = {}
        self.char_rows = char_rows  # None：旧模式
        if char_rows is not None:
            from student.input_v2 import _U2B  # byte-level BPE 的字符 -> 原始字节

            self._u2b = _U2B
            self._added = dict(tokenizer.get_added_tokens_decoder())
            if tokenizer.get_vocab_size(with_added_tokens=True) > char_rows.id_base:
                raise ValueError(f"the tokenizer has ids past the char rows' id_base {char_rows.id_base}")
            self.phoneme_start = tokenizer.token_to_id("<|phoneme_start|>")
            self.phoneme_end = tokenizer.token_to_id("<|phoneme_end|>")
            self._ext = char_rows.char_ids()
            self._bytes: dict[int, bytes | None] = {}
            self._whole: dict[int, tuple[bool, list[int] | None]] = {}
            self._char: dict[str, list[int]] = {}
            self._runs: dict[tuple[int, ...], tuple[list[int], list[int]] | None] = {}

    # ---- 旧模式 ----

    def pieces(self, tid: int) -> list[int] | None:
        """多字中文 token -> 逐字的 token id；不是纯中文多字、或有字不是单个 token 时 None（不拆）。"""
        if tid not in self._pieces:
            text = self.tokenizer.decode([tid], skip_special_tokens=False)
            out = None
            if len(text) >= 2 and all(_is_cjk(ch) for ch in text):
                ids = [self.tokenizer.encode(ch, add_special_tokens=False).ids for ch in text]
                if all(len(i) == 1 for i in ids):
                    out = [i[0] for i in ids]
            self._pieces[tid] = out
        return self._pieces[tid]

    def user_span(self, main: list[int]) -> tuple[int, int] | None:
        """最后一个 user 轮的文本行 [a, b)：<|im_start|> user 之后到下一个 <|im_end|> 之前。"""
        starts = [i for i in range(len(main) - 1) if main[i] == self.im_start and main[i + 1] == self.user]
        if not starts:
            return None
        a = starts[-1] + 2
        b = next((i for i in range(a, len(main)) if main[i] == self.im_end), len(main))
        return a, b

    def split(self, prompt: Tensor) -> tuple[Tensor, Tensor]:
        """prompt [P, C] -> (新 prompt [P', C], 旧行 -> 新行下标 [P])。拆出来的行除第 0 列外照抄原行（文本行全 0）。"""
        if self.char_rows is not None:
            info = self.split_info(prompt)
            return info.prompt, info.index
        main = prompt[:, 0].tolist()
        span = self.user_span(main)
        rows, index = [], []
        for i, tid in enumerate(main):
            parts = self.pieces(tid) if span and span[0] <= i < span[1] else None
            if parts:
                for cid in parts:
                    row = prompt[i].clone()
                    row[0] = cid
                    rows.append(row)
            else:
                rows.append(prompt[i])
            index.append(len(rows) - 1)
        return torch.stack(rows), torch.tensor(index, dtype=torch.long)

    def prompt(self, prompt: Tensor) -> Tensor:
        """解码用：只要新 prompt。"""
        return self.split(prompt)[0]

    # ---- 两种模式共用 ----

    def split_info(self, prompt: Tensor) -> Split:
        """split 加上学生网格的 prompt 行数（Split.rows）。"""
        if self.char_rows is None:
            new, index = self.split(prompt)
            return Split(new, index, int(new.shape[0]))
        ids, source, index = self._exact(prompt[:, 0].tolist())
        new = prompt[torch.tensor(source, dtype=torch.long)]  # 拆出来的行除第 0 列外照抄原行
        new[:, 0] = torch.tensor(ids, dtype=prompt.dtype)
        return Split(new, torch.tensor(index, dtype=torch.long), len(ids))

    # ---- 逐字行模式 ----

    def token_bytes(self, tid: int) -> bytes | None:
        """普通文本 token 的原始字节；特殊 / 控制 / 语义 token、扩展 id、词表外的 id 是 None（不动，也隔断碎片）。"""
        if tid not in self._bytes:
            data = None
            if 0 <= tid < self.char_rows.id_base and tid not in self._added:  # 词表里没有的 id：id_to_token 给 None
                piece = self.tokenizer.id_to_token(tid)
                if piece and all(ch in self._u2b for ch in piece):
                    data = bytes(self._u2b[ch] for ch in piece)
            self._bytes[tid] = data
        return self._bytes[tid]

    def char_ids(self, ch: str) -> list[int]:
        """一个汉字的学生输入 id：Qwen 单 token；否则 Gemma 有的字的扩展 id；否则逐字节的扩展 id。"""
        if ch not in self._char:
            data = ch.encode("utf-8")
            own = self.tokenizer.encode(ch, add_special_tokens=False).ids
            if len(own) == 1 and self.token_bytes(own[0]) == data:
                ids = own
            elif ch in self._ext:
                ids = [self._ext[ch]]
            else:
                ids = [self.char_rows.byte_id(byte) for byte in data]
            self._char[ch] = ids
        return self._char[ch]

    def _whole_token(self, tid: int) -> tuple[bool, list[int] | None]:
        """(字节是不是完整的 UTF-8, 拆成的 id)。只有两个字以上、全是汉字的 token 才拆；其余第二项是 None。"""
        if tid not in self._whole:
            try:
                text = self.token_bytes(tid).decode("utf-8")
            except UnicodeDecodeError:
                self._whole[tid] = (False, None)
            else:
                parts = None
                if len(text) >= 2 and all(is_han(ch) for ch in text):
                    parts = [cid for ch in text for cid in self.char_ids(ch)]
                self._whole[tid] = (True, parts)
        return self._whole[tid]

    def _fragments(self, run: tuple[int, ...]) -> tuple[list[int], list[int]] | None:
        """一串连着的碎片 token（各自的字节都不是完整的 UTF-8）-> (新 id, 每个旧 token 对到的新行在这串里的下标)；
        这串里拼不出汉字时 None（原样）。按字的边界切成最小的组：拼出来全是汉字的组逐字换成 char_ids；
        汉字前后还带着别的整字符的组（「 」加半个字这类 token），别的字符重新编码，重新编码对不上原字节就整组原样；
        拼不成字的组（落单的碎片、表情的碎片）原样。"""
        if run in self._runs:
            return self._runs[run]
        pieces = [self.token_bytes(tid) for tid in run]
        ends, total = [], 0
        for piece in pieces:
            total += len(piece)
            ends.append(total)
        units = _units(b"".join(pieces))
        cuts = {stop for _, stop, _ in units}
        ids: list[int] = []
        spans: list[tuple[int, int]] = []  # 每个新行盖住的字节 [起, 止)
        changed = False
        first, start = 0, 0  # 当前组：token [first, k]，字节从 start 起
        for k, end in enumerate(ends):
            if end not in cuts:
                continue
            group = [unit for unit in units if start <= unit[0] < end]
            done = self._group(group) if any(ch is not None and is_han(ch) for _, _, ch in group) else None
            if done is None:  # 原样
                offset = start
                for j in range(first, k + 1):
                    ids.append(run[j])
                    spans.append((offset, ends[j]))
                    offset = ends[j]
            else:
                changed = True
                ids += done[0]
                spans += done[1]
            first, start = k + 1, end
        result = None
        if changed:
            index, row = [], 0
            for end in ends:  # 每个旧 token 的最后一个字节落在哪个新行
                while spans[row][1] < end:
                    row += 1
                index.append(row)
            result = (ids, index)
        self._runs[run] = result
        return result

    def _group(self, units) -> tuple[list[int], list[tuple[int, int]]] | None:
        """一组字 -> (新 id, 各自盖住的字节)。汉字走 char_ids；别的字符成段重新编码，对不上原字节或有不成字的字节时 None。"""
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        other: list[tuple[int, int, str]] = []

        def flush() -> bool:
            if not other:
                return True
            offset = other[0][0]
            for tid in self.tokenizer.encode("".join(ch for _, _, ch in other), add_special_tokens=False).ids:
                piece = self.token_bytes(tid)
                if piece is None:
                    return False
                ids.append(tid)
                spans.append((offset, offset + len(piece)))
                offset += len(piece)
            ok = offset == other[-1][1]
            other.clear()
            return ok

        for begin, stop, ch in units:
            if ch is None:
                return None
            if not is_han(ch):
                other.append((begin, stop, ch))
                continue
            if not flush():
                return None
            new = self.char_ids(ch)
            if len(new) == 1:
                ids.append(new[0])
                spans.append((begin, stop))
            else:  # 逐字节
                ids += new
                spans += [(begin + j, begin + j + 1) for j in range(len(new))]
        return (ids, spans) if flush() else None

    def _exact(self, main: list[int]) -> tuple[list[int], list[int], list[int]]:
        """(新网格的 main id, 每个新行照抄哪个旧行, 旧行 -> 新行下标)。"""
        ids: list[int] = []
        source: list[int] = []
        index: list[int] = []
        count = len(main)
        i = 0
        in_phoneme = False
        while i < count:
            tid = main[i]
            data = None if in_phoneme else self.token_bytes(tid)
            if data is None:  # 特殊 / 控制 / 音频行，或拼音段里面：原样
                if tid == self.phoneme_start:
                    in_phoneme = True
                elif tid in (self.phoneme_end, self.im_start, self.im_end):
                    in_phoneme = False
                ids.append(tid)
                source.append(i)
                index.append(len(ids) - 1)
                i += 1
                continue
            whole, parts = self._whole_token(tid)
            if whole:
                ids += parts or [tid]
                source += [i] * len(parts or [tid])
                index.append(len(ids) - 1)
                i += 1
                continue
            j = i + 1  # 碎片：连着的碎片 token 一起看
            while j < count and self.token_bytes(main[j]) is not None and not self._whole_token(main[j])[0]:
                j += 1
            done = self._fragments(tuple(main[i:j]))
            base = len(ids)
            if done is None:
                ids += main[i:j]
                source += range(i, j)
                index += range(base, base + j - i)
            else:
                ids += done[0]
                # 新行照抄的旧行：这串里第一个对到它或它之后的旧 token（文本行除第 0 列外全 0，抄哪个都一样）
                owner, k = [], 0
                for row in range(len(done[0])):
                    while done[1][k] < row:
                        k += 1
                    owner.append(i + k)
                source += owner
                index += [base + row for row in done[1]]
            i = j
        return ids, source, index

    def text(self, main) -> str:
        """main id 序列（可以带扩展 id）的文本：特殊 token 写它的字面，拼不成字的字节写成 U+FFFD。核对拆前拆后文本一样用。"""
        if self.char_rows is None:
            return self.tokenizer.decode([int(i) for i in main], skip_special_tokens=False)
        data = b""
        for tid in (int(i) for i in main):
            piece = self.token_bytes(tid)
            if piece is None:
                piece = self.char_rows.piece(tid)
            if piece is None:
                added = self._added.get(tid)
                piece = (added.content if added is not None else "�").encode("utf-8")
            data += piece
        return data.decode("utf-8", errors="replace")


def splitter_for(input_v2: dict | None, tokenizer, gemma_dir=None):
    """student.json 的 input_v2 -> 拆字器。训练（student/train.py）和解码（student/runtime.py）都从这里拿，两边拆法一样。
    text 是 gemma：V3 的 Gemma 原生分词（student/input_v3.py，要 gemma_dir 读 Gemma 的 tokenizer）；
    有 char_rows：逐字行模式；只有 char_split：旧模式；都没有：None（不拆）。"""
    input_v2 = input_v2 or {}
    if input_v2.get("text") == "gemma":
        from student.input_v3 import GemmaTextSplit, gemma_tokenizer

        if gemma_dir is None:
            raise ValueError("a V3 student (input_v2.text gemma) needs the Gemma checkpoint for its tokenizer")
        return GemmaTextSplit(tokenizer, gemma_tokenizer(gemma_dir), atomic=bool(input_v2.get("atomic")),
                              latin_words=input_v2.get("latin") == "word")
    if input_v2.get("char_rows"):
        return CharSplit(tokenizer, CharRows.read(input_v2["char_rows"]))
    if input_v2.get("char_split"):
        return CharSplit(tokenizer)
    return None

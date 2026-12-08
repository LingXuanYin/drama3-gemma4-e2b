"""训练数据：读 07 写出的离线 target（OUT_DIR），按条懒读。

TargetSet 逐目录读 meta.json 与 manifest.jsonl，内存里只放清单；ts[i] 才读那条的 safetensors。
"""

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

META = "meta.json"
MANIFEST = "manifest.jsonl"
FORMAT_VERSION = 1  # 07 写出的 meta.json 的 format_version
TEACHER_FIELDS = ("checkpoint_revision", "fish_speech_commit")  # teacher 里各目录必须一致的字段
CODEBOOKS = 10  # N：每帧的码本数，07 写出的格式（codes [N, T]，prompt 每行 1 + N 列）
VAL_BUCKETS = 10_000  # val 切分的分辨率：万分之一
POOL = 512  # 分批时先打乱，再在每个这么多条的池里按长度排


class TargetDataError(ValueError):
    """target 与清单、或与训练对不上。错误信息里点名目录或样本。"""


@dataclass
class Entry:
    """清单里的一条（不读张量）：id、ability、P 个 prompt 行、T 帧，以及 .safetensors 的路径。"""

    id: str
    ability: str | None
    rows_prompt: int
    frames: int
    path: Path
    ref_source: str | None = None

    @property
    def rows(self) -> int:
        return self.rows_prompt + self.frames


@dataclass
class Sample:
    """一条样本：prompt int64 [P, 1 + N]，codes int64 [N, T]；hidden [P + T, H] 与 main_logits [T + 1, 1 + S] 保持存盘 dtype。
    main_logits 为 None：target 没存它（extract_targets --no-main-logits），训练时由教师 hidden 现算（teacher_main_logits）。"""

    prompt: Tensor
    codes: Tensor
    hidden: Tensor
    main_logits: Tensor | None
    teacher_rows: Tensor | None = None  # 拆字后：教师网格每行（P + T）在学生网格上的下标；None 表示两网格相同
    teacher_prompt: Tensor | None = None  # 拆字前的 prompt（教师参照用）
    # 在线蒸馏（student/online.py）：hidden 只有教师的音频预测行 [T + 1, H]（教师第 P - 1 .. P + T - 1 行），和学生的最后
    # T + 1 行逐行对齐（两边 prompt 行数可以不同，不用 teacher_rows）；只配 var_mse。hidden 为 None 时由训练器现算。
    tail: bool = False
    # [P + T] bool（教师网格）：teacher_rows 对到的行里，哪些拿来比 hidden（exact-row split loss）；None 是全部
    teacher_keep: Tensor | None = None


def teacher_prompt(sample: Sample) -> Tensor:
    """教师网格上的 prompt（和 hidden、main_logits 同一网格）：拆字样本取拆前的，否则就是 prompt。"""
    return sample.prompt if sample.teacher_prompt is None else sample.teacher_prompt


class TargetSet:
    """OUT_DIR 的集合。main_ids 是调用方给的 main 词表（teacher.teacher_forced.main_candidate_ids(config).tolist()）。

    teacher_revision 给了就要求各目录的 teacher 版本等于它；max_rows 给了就跳过 P + T 超过它的样本。
    被跳过的行计入 self.skipped（file: 文件缺失或大小不符；rows: 超过 max_rows），不算错误。
    entries 按 id 排序，与目录和清单的次序无关；ts[i] 才读那条样本的张量。
    """

    def __init__(self, dirs, main_ids, teacher_revision=None, max_rows=None, prompt_split=None):
        self.main_ids = [int(value) for value in main_ids]
        self.prompt_split = prompt_split  # student.char_split.CharSplit.split；给了就在读样本时拆字
        self.entries: list[Entry] = []
        self.skipped = {"file": 0, "rows": 0}  # file: 文件缺失或大小与 bytes 不符；rows: 超过 max_rows
        first = None  # 第一个目录的 (目录, teacher)：其余目录的 teacher 要和它一致
        for directory in map(Path, dirs):
            teacher = _check_meta(directory, self.main_ids, teacher_revision)
            if first is None:
                first = (directory, teacher)
            for field in TEACHER_FIELDS:
                if teacher.get(field) != first[1].get(field):
                    raise TargetDataError(
                        f"{directory / META}: teacher.{field} is {teacher.get(field)!r}, but {first[0] / META} has "
                        f"{first[1].get(field)!r}; the directories must come from one teacher"
                    )
            latest = {}
            for row in _read_jsonl(directory / MANIFEST):
                latest[row["id"]] = row  # 同一 id 后面的行覆盖前面的
            for row in latest.values():
                path = directory / row["file"]
                if not path.is_file() or path.stat().st_size != row["bytes"]:
                    self.skipped["file"] += 1
                    continue
                entry = Entry(row["id"], row.get("ability"), row["rows_prompt"], row["frames"], path, row.get("ref_source"))
                if max_rows is not None and entry.rows > max_rows:
                    self.skipped["rows"] += 1
                    continue
                self.entries.append(entry)
        seen: dict[str, Entry] = {}
        for entry in self.entries:  # 只查留下的条目：被跳过的行不算样本
            if entry.id in seen:
                raise TargetDataError(
                    f"sample {entry.id!r} is stored in two directories: {seen[entry.id].path} and {entry.path}"
                )
            seen[entry.id] = entry
        self.entries.sort(key=lambda entry: entry.id)

    def __len__(self) -> int:
        return len(self.entries)

    def split(self, val_percent: float) -> tuple[list[int], list[int]]:
        """(train, val)：两边都是 self.entries 的下标，升序；每条按它的 id 归边（见 is_val）。"""
        train, val = [], []
        for index, entry in enumerate(self.entries):
            (val if is_val(entry.id, val_percent) else train).append(index)
        return train, val

    def __getitem__(self, index: int) -> Sample:
        entry = self.entries[index]
        try:
            with safe_open(str(entry.path), framework="pt", device="cpu") as handle:
                prompt = handle.get_tensor("prompt")
                codes = handle.get_tensor("codes")
                hidden = handle.get_tensor("hidden")
                main_logits = handle.get_tensor("main_logits") if "main_logits" in handle.keys() else None
        except Exception as error:  # 文件读不出来：点名样本
            raise TargetDataError(f"sample {entry.id!r}: {entry.path} cannot be read ({error})") from error
        _check_shapes(entry, prompt, codes, hidden, main_logits, len(self.main_ids))
        prompt, codes = prompt.long(), codes.long()
        if self.prompt_split is None:
            return Sample(prompt=prompt, codes=codes, hidden=hidden, main_logits=main_logits)
        split, index = self.prompt_split(prompt)
        rows = torch.cat([index, split.shape[0] + torch.arange(codes.shape[1])])
        return Sample(prompt=split, codes=codes, hidden=hidden, main_logits=main_logits, teacher_rows=rows, teacher_prompt=prompt)


class BatchPlan:
    """每个 epoch 的批次。lengths 是各样本的行数，批次里的数是它们在 lengths 里的位置（传 train 子集时就是子集里的位置）。

    一个 epoch 的批次只由 (seed, epoch) 与 lengths 决定，不读别的状态：续训时新建一个 BatchPlan，按 (epoch, 批次序号) 取，
    接上的就是原来的那一批。每批「最长行数 × 条数 ≤ max_batch_rows」；单条超过上限的自成一批。
    """

    def __init__(self, lengths, max_batch_rows: int, seed: int, pool: int = POOL):
        if max_batch_rows < 1:
            raise ValueError(f"max_batch_rows must be at least 1; got {max_batch_rows}")
        self.lengths = [int(length) for length in lengths]
        self.max_batch_rows = max_batch_rows
        self.seed = seed
        self.pool = pool

    def batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(f"{self.seed}:{epoch}")  # 私有的随机源：不碰全局和 torch 的随机状态
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        batches: list[list[int]] = []
        # 全体按长度排会让每个 epoch 的批次成员几乎不变；只在打乱后的池内排，成员随 epoch 变，padding 仍然小
        for begin in range(0, len(order), self.pool):
            current: list[int] = []
            for index in sorted(order[begin : begin + self.pool], key=lambda index: self.lengths[index]):
                if current and self.lengths[index] * (len(current) + 1) > self.max_batch_rows:  # 升序：它就是最长的
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
        rng.shuffle(batches)  # 批次的次序也打乱：训练不是从短到长走
        return batches

    def batch(self, epoch: int, index: int) -> list[int]:
        """第 epoch 个 epoch 的第 index 批（从 0 数）。每次调用都重算那个 epoch 的批次；逐批取的话用一次 batches(epoch)。"""
        return self.batches(epoch)[index]


def pad_right(items: list[Tensor]) -> tuple[Tensor, Tensor]:
    """[L_i, D] 的张量右侧补零到同一长度 Lmax：返回 batch [B, Lmax, D] 与 mask [B, Lmax]（真实的行为 True）。"""
    width = max(int(item.shape[0]) for item in items)
    batch = items[0].new_zeros((len(items), width, *items[0].shape[1:]))
    mask = torch.zeros((len(items), width), dtype=torch.bool)
    for index, item in enumerate(items):
        rows = int(item.shape[0])
        batch[index, :rows] = item
        mask[index, :rows] = True
    return batch, mask


def val_bucket(sample_id: str) -> int:
    """sample_id 的桶：sha256(id) 的前 8 字节（大端）对 VAL_BUCKETS 取模，0 到 VAL_BUCKETS - 1。只由 id 决定。"""
    return int.from_bytes(hashlib.sha256(sample_id.encode("utf-8")).digest()[:8], "big") % VAL_BUCKETS


def is_val(sample_id: str, val_percent: float) -> bool:
    """样本是否在 val 里：桶落在前 val_percent% 的为 val。只看 id，所以加数据不改变已有样本归哪边。"""
    if not 0 <= val_percent <= 100:
        raise ValueError(f"val_percent must be between 0 and 100; got {val_percent}")
    return val_bucket(sample_id) < round(val_percent * VAL_BUCKETS / 100)


def pick_by_id(entries, candidates: list[int], limit: int) -> list[int]:
    """candidates（entries 的下标）里取最多 limit 条：按 id 的 sha256 排序后取前面的，结果按下标升序。
    id 以能力名开头，按字典序取会偏向排在前面的能力，所以用哈希。"""
    chosen = sorted(candidates, key=lambda i: hashlib.sha256(entries[i].id.encode("utf-8")).digest())[:limit]
    return sorted(chosen)


def _check_shapes(entry: Entry, prompt: Tensor, codes: Tensor, hidden: Tensor, main_logits: Tensor | None, columns: int) -> None:
    """清单写明的形状：prompt [P, 1+N]、codes [N, T]、hidden [P+T, H]、main_logits [T+1, 1+S]（存了才查）。H 不由清单定，只查行数。"""
    checks = [
        ("prompt", tuple(prompt.shape), (entry.rows_prompt, CODEBOOKS + 1)),
        ("codes", tuple(codes.shape), (CODEBOOKS, entry.frames)),
        ("hidden rows", tuple(hidden.shape[:1]), (entry.rows,)),
    ]
    if main_logits is not None and tuple(main_logits.shape) == (entry.frames + 1, columns - 1):
        columns -= 1  # 带分隔符的 main 词表读旧目录（存的是不含分隔符的 4097 列；_check_meta 放行了它）
    if main_logits is not None:
        checks.append(("main_logits", tuple(main_logits.shape), (entry.frames + 1, columns)))
    for name, got, want in checks:
        if got != want:
            raise TargetDataError(f"sample {entry.id!r}: {name} is {got} in {entry.path}, but the manifest says {want}")


def _check_meta(directory: Path, main_ids: list[int], teacher_revision: str | None) -> dict:
    """meta.json 的格式、main 词表和（给了的话）teacher 版本必须对得上；返回它的 teacher 一节。错误信息里有文件路径。"""
    path = directory / META
    if not path.is_file():
        raise TargetDataError(f"{directory} has no {META}, so its targets cannot be checked")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise TargetDataError(f"{path}: format_version is {meta.get('format_version')!r}; this reader reads {FORMAT_VERSION}")
    stored = meta.get("main_ids") or []
    if stored != main_ids and stored != main_ids[:-1]:  # 后者：main 词表带分隔符（最后一列），目录是加分隔符之前抽的
        pairs = enumerate(zip(stored, main_ids))
        where = next((i for i, (a, b) in pairs if a != b), min(len(stored), len(main_ids)))
        raise TargetDataError(
            f"{path}: main_ids ({len(stored)} ids) differs from the {len(main_ids)} given, first at position {where}"
        )
    teacher = meta.get("teacher") or {}
    if teacher_revision is not None and teacher.get("checkpoint_revision") != teacher_revision:
        raise TargetDataError(
            f"{path}: teacher.checkpoint_revision is {teacher.get('checkpoint_revision')!r}, not the {teacher_revision!r} given"
        )
    return teacher


def _read_jsonl(path: Path) -> list[dict]:
    """manifest.jsonl 的行。最后一行读不成 JSON（写到一半，没有换行）就忽略，中间的坏行报错，同 d3eval.runfiles.read_jsonl。"""
    lines = path.read_bytes().split(b"\n")
    rows = []
    for index, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, ValueError):
            if index == len(lines) - 1:
                continue
            raise TargetDataError(f"{path}: line {index + 1} is not valid JSON")
    return rows

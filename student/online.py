"""在线蒸馏的数据和教师：教师（Drama 3 INT4）和学生在同一张卡上，教师只做前向，target 不落盘。

样本来自 QC 过的运行目录（requests.jsonl、每个 id 最新的一行结果、codes/<id>.npy、分隔符运行的 segments），取法和
teacher/extract_targets.py 一样（ok、eos、有 codes 文件；prompt 由 teacher.batch_generate.prompt_for 拼）。每条样本有两份 prompt：
教师的是原样的 Qwen token；学生的是它过一遍拆字（split 可调用对象，只取它返回的新 prompt）。请求文本原样喂给两边，
这里不改文本：`<|phoneme_start|>…<|phoneme_end|>` 之类的标注由造数那边写进请求。

不装 codec。prompt 里的参考音（references[].audio_path，以及只有 audio_path 的历史 take、infill 源）用离线编好的 codes：
    python -m student.online encode-refs --runs RUN [RUN ...] --checkpoint TEACHER --out REF_CODES [--device cuda:0]
写 REF_CODES/<sha256(audio_path)[:40]>.npy（只装 codec；已有的跳过）。训练时 --ref-codes REF_CODES；找不到 codes 的样本跳过并计数。

样本的行数（教师 prompt P、学生 prompt P'、帧数 T）要先拼一遍 prompt 才知道，是纯 CPU 的活，结果缓存在一个 JSON 里：
    python -m student.online index --runs RUN [RUN ...] --teacher TEACHER --out INDEX.json [--char-split] [--ref-codes REF_CODES]
训练时 --online-index INDEX.json（缺省 RUN_DIR/online_index.json，没有就现算并写下）。

教师缓存（可选）：教师只看干净的输入（音频抖动只加在学生那边），它的 hidden 每个 epoch 都一样，可以先算一遍落盘：
    python -m student.online cache-teacher --runs RUN [RUN ...] --teacher TEACHER --ref-codes REF_CODES --online-index INDEX.json
        [--student STUDENT] --out CACHE [--val-percent 2] [--device cuda:0]
写 CACHE/<sha256(id)[:40]>.safetensors：一个张量 hidden（bf16）。val 样本（按 --val-percent，和训练同一个哈希）存整条 [P + T, H]
（教师参照、val 都要整条），其余只存音频预测行 [T + 1, H]（教师第 P - 1 行起）。前向和在线是同一个函数（OnlineTeacher.hidden），
只是子批按全体样本的长度排（在线按 micro-batch 排）：子批的组成不同，bf16 的结果可以差在舍入位上，和在线训练里同一条样本
在不同步里的差别是同一类。已有的文件跳过（中断了重跑就接上）；CACHE/meta.json 记教师目录和 val 比例。
训练时 --teacher-cache CACHE：不装教师，样本在读的时候（后台线程）就带上缓存里的 hidden；每条都核对教师 prompt 的摘要和行数。

OnlineTeacher：教师按 offload 方式装（lm_head、词表嵌入、tower 的层在 CPU，见 teacher.load.load_teacher），lm_head 换成学生模型里
那一份（全进程一份）。前向只走 backbone_hidden_batch：每个子批至多 16 条、补齐后至多 2048 行，批缓存只在装好时分配一次。
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from student.data import Sample, TargetDataError, is_val
from teacher.batch_generate import Clips, RequestRejected
from teacher.extract_targets import Refusal, _check_run, _prepare
from teacher.localpath import local
from teacher.teacher_forced import (
    BATCH_MAX_LENGTH,
    BATCH_MAX_SAMPLES,
    _batch_caches,
    audio_separator_id,
    backbone_hidden_batch,
    main_candidate_ids,
)

from d3eval.runfiles import RunDir, write_json_atomic  # noqa: E402  (teacher.batch_generate 已把 eval/ 放进 sys.path)

INDEX_VERSION = 1
CACHE_FORMAT = 2  # 2：meta 多了 rows（tail / full）和 dtype（bf16 / int8）；1 的目录照读（tail、bf16）
CACHE_META = "meta.json"


OUTLIERS = 4  # int8 缓存每行单独存 bf16 的离群维个数（教师 hidden 每行最大值是 RMS 的 13–36 倍，少数通道特别大）


def quantize_rows(hidden: Tensor, outliers: int = OUTLIERS) -> dict[str, Tensor]:
    """逐行 int8：每行绝对值最大的 outliers 个维度原样存 bf16（下标 int16），其余维度对称量化 q = round(x / s)，
    s = 其余维度的最大绝对值 / 127（全零时 s = 1）。真实教师 hidden 上（ticket07 chunk-s2 前 40 条，22504 行）：
    cos 最小 0.999895、中位 0.99996，相对平方误差中位 8e-5、最大 2.1e-4，体积是 bf16 的 50.5%；
    不拆离群维时 cos 最小 0.9966、相对误差中位 9e-4。"""
    x = hidden.float()
    k = min(outliers, x.shape[-1])
    index = x.abs().topk(k, dim=-1).indices if k else torch.zeros(x.shape[0], 0, dtype=torch.long)
    values = x.gather(-1, index)
    rest = x.scatter(-1, index, 0.0)
    scale = rest.abs().amax(dim=-1) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(rest / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return {"q": q, "scale": scale, "out_index": index.to(torch.int16), "out_value": values.to(torch.bfloat16)}


def dequantize_rows(packed: dict[str, Tensor]) -> Tensor:
    x = packed["q"].float() * packed["scale"].float()[:, None]
    index = packed["out_index"].long()
    if index.shape[-1]:
        x = x.scatter(-1, index, packed["out_value"].float())
    return x.to(torch.bfloat16)


def cache_name(sample_id: str) -> str:
    return hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:40] + ".safetensors"


def prompt_digest(prompt: Tensor) -> str:
    return hashlib.sha256(prompt.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()[:32]


class TeacherCache:
    """cache-teacher 写的目录：按 id 读教师的 hidden（CPU，bf16），读的时候核对教师 prompt 的摘要和行数。"""

    def __init__(self, directory, teacher_checkpoint) -> None:
        self.directory = Path(directory)
        meta_path = self.directory / CACHE_META
        if not meta_path.is_file():
            raise TargetDataError(f"{self.directory} is not a teacher cache (no {CACHE_META}); run python -m student.online cache-teacher")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("format") not in (1, CACHE_FORMAT):
            raise TargetDataError(f"{meta_path}: cache format {self.meta.get('format')!r}; this code reads 1 and {CACHE_FORMAT}")
        self.rows = self.meta.get("rows", "tail")  # full：每条都存整条 [P + T, H]（var_mse_split 要）
        if Path(local(self.meta["teacher"])).resolve() != Path(local(str(teacher_checkpoint))).resolve():
            raise TargetDataError(f"{meta_path}: cached from teacher {self.meta['teacher']}, not {teacher_checkpoint}")

    def path(self, sample_id: str) -> Path:
        return self.directory / cache_name(sample_id)

    def missing(self, ids) -> list[str]:
        return [sample_id for sample_id in ids if not self.path(sample_id).is_file()]

    def read(self, sample_id: str, teacher_prompt: Tensor, frames: int, *, full: bool) -> Tensor:
        """full：整条 [P + T, H]（只有 val 样本存了整条）；否则音频预测行 [T + 1, H]。"""
        from safetensors import safe_open

        path = self.path(sample_id)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            hidden = f.get_tensor("hidden") if "hidden" in f.keys() else dequantize_rows({k: f.get_tensor(k) for k in f.keys()})
        rows = int(teacher_prompt.shape[0])
        if meta.get("id") != sample_id or meta.get("prompt") != prompt_digest(teacher_prompt) or int(meta.get("frames", -1)) != frames:
            raise TargetDataError(f"teacher cache {path} does not match sample {sample_id!r} (its prompt or codes changed); "
                                  f"delete the file and run cache-teacher again")
        whole = meta.get("kind") == "full"
        if hidden.shape[0] != (rows + frames if whole else frames + 1):
            raise TargetDataError(f"teacher cache {path}: {hidden.shape[0]} rows for a {meta.get('kind')} entry of P={rows}, T={frames}")
        if full:
            if not whole:
                raise TargetDataError(f"teacher cache {path} holds the audio rows of {sample_id!r} only; the whole hidden is cached "
                                      f"for val samples (--val-percent {self.meta.get('val_percent')}), or every sample with --rows full")
            return hidden
        return hidden[rows - 1:] if whole else hidden


def ref_codes_name(audio_path: str) -> str:
    """参考音的离线 codes 在 REF_CODES 目录里的文件名：请求里写的 audio_path 字符串的 sha256（不做路径映射，换机器不变）。"""
    return hashlib.sha256(str(audio_path).encode("utf-8")).hexdigest()[:40] + ".npy"


def _load_codes(path: Path) -> Tensor:
    try:
        return torch.as_tensor(np.load(path, allow_pickle=False).astype(np.int64))
    except (OSError, ValueError, EOFError) as error:
        raise RequestRejected(f"codes file {path} cannot be read: {error}") from None


class RefCodes(Clips):
    """prompt_for 要的音频 codes，全部从盘上读：音频路径查 REF_CODES 目录（encode-refs 写的），codes 文件照读。
    不装 codec，也不在内存里留（样本数是几十万，参考音大多各不相同）。时长上限不再查：这些请求在生成或建目录时已经过了。"""

    def __init__(self, directory=None) -> None:
        super().__init__(engine=None)
        self.directory = None if directory is None else Path(directory)

    def audio_codes(self, path: str, limit_seconds: float) -> Tensor:
        cached = None if self.directory is None else self.directory / ref_codes_name(path)
        if cached is None or not cached.is_file():
            raise RequestRejected(
                f"audio {path} has no offline codes (the trainer loads no codec); run python -m student.online encode-refs "
                "and pass its directory as --ref-codes"
            )
        return _load_codes(cached)

    def codes_file(self, path: Path) -> Tensor:
        return _load_codes(Path(local(path)))


def prompt_engine(teacher_dir):
    """prompt_for 和 _prepare 要的那一小部分 Engine：教师目录的 tokenizer 和 config，不读权重。"""
    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from tokenizers import Tokenizer

    from teacher.load import plain_config

    teacher_dir = Path(teacher_dir)
    tokenizer = Tokenizer.from_file(str(teacher_dir / "tokenizer.json"))
    data = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    config = FishOmniConfig.from_dict(plain_config(data))
    return SimpleNamespace(tokenizer=tokenizer, model=SimpleNamespace(config=config, tokenizer=tokenizer))


@dataclass
class OnlineEntry:
    """一条在线样本（不读张量）：请求行、它在第几个运行目录、分隔符运行的 segments，和三个行数。"""

    id: str
    ability: str | None
    ref_source: str | None
    run: int
    item: dict
    segments: list | None
    teacher_prompt_rows: int = 0  # P：教师 prompt 的行数
    rows_prompt: int = 0  # P'：学生 prompt（拆字后）的行数
    frames: int = 0  # T：帧数，含分隔符帧

    @property
    def rows(self) -> int:
        """学生网格上的行数（分批、max_rows 按它）。"""
        return self.rows_prompt + self.frames

    @property
    def teacher_rows(self) -> int:
        return self.teacher_prompt_rows + self.frames


class OnlineSet:
    """运行目录的集合，用法同 student.data.TargetSet（entries 按 id 排序、split、skipped、按下标取样本）。
    ts[i] 读 codes、拼两份 prompt，返回没有 hidden 的 Sample：hidden 由训练器里的教师现算。full_hidden=False（var_mse）时
    tail=True，只比音频预测行；full_hidden=True（var_mse_split）时 tail=False，教师整条 hidden 照离线拆字样本的路子用 teacher_rows
    对回学生网格（prompt 行也有 hidden 监督）。

    engine：有 tokenizer 和 model.config 的对象（prompt_engine，或一个真的 Engine）。checkpoint：教师目录，运行目录记的
    checkpoint 要和它一致（同 extract_targets）。split：prompt -> (新 prompt, ...)，只用第 0 项；None 时学生 prompt 就是教师的。
    skipped：result（结果不是 ok，或没有 codes 文件）、finish（不是 eos 结束）、build（拼不出来：缺参考音的 codes、codes 不合格、
    超过运行的 capacity；前几条原因在 self.errors）、rows（教师行数超过 2048，或学生行数超过 max_rows）。
    """

    def __init__(self, runs, engine, checkpoint, *, split=None, ref_codes=None, max_rows=None, index_path=None, threads=8,
                 full_hidden=False, teacher_cache=None):
        self.engine = engine
        self.teacher_cache = teacher_cache  # TeacherCache：样本读出来就带教师 hidden（tail 模式）
        self.split_prompt = split
        self.full_hidden = full_hidden
        self.clips = RefCodes(ref_codes)
        self.runs = [RunDir(path) for path in runs]
        self.capacities = []
        self.skipped = {"result": 0, "finish": 0, "build": 0, "rows": 0}
        self.errors: dict[str, str] = {}
        found: dict[str, OnlineEntry] = {}
        for number, run in enumerate(self.runs):
            try:
                _check_run(run, str(checkpoint))
            except Refusal as error:
                raise TargetDataError(str(error)) from error
            self.capacities.append((run.read_run() or {}).get("capacity"))
            latest = run.latest_results()
            for item in run.read_requests():
                result = latest.get(item["id"])
                if result is None or result["status"] != "ok" or not (run.path / "codes" / f"{item['id']}.npy").is_file():
                    self.skipped["result"] += 1
                    continue
                if result.get("finish_reason") != "eos":
                    self.skipped["finish"] += 1
                    continue
                if item["id"] in found:
                    raise TargetDataError(
                        f"sample {item['id']!r} is in two runs: {self.runs[found[item['id']].run].path} and {run.path}"
                    )
                segments = result["segments"] if len(result.get("segments") or []) > 1 else None
                meta = item.get("meta") or {}
                found[item["id"]] = OnlineEntry(item["id"], meta.get("ability"), meta.get("ref_source"), number, item, segments)
        split_tag = _split_tag(split)
        known = _read_index(index_path, split_tag)
        todo = [entry for entry in found.values() if entry.id not in known]
        if todo:
            with ThreadPoolExecutor(threads) as pool:
                for entry, built in zip(todo, pool.map(self._build, todo)):
                    if isinstance(built, str):
                        self.skipped["build"] += 1
                        if len(self.errors) < 20:
                            self.errors[entry.id] = built
                    else:
                        known[entry.id] = [int(built[0].shape[0]), int(built[1].shape[0]), int(built[2].shape[1])]
            if index_path is not None:
                write_json_atomic(Path(index_path), {"version": INDEX_VERSION, "split": split_tag, "rows": known})
        self.entries: list[OnlineEntry] = []
        for entry in found.values():
            if entry.id not in known:
                continue
            entry.teacher_prompt_rows, entry.rows_prompt, entry.frames = known[entry.id]
            if entry.teacher_rows > BATCH_MAX_LENGTH or (max_rows is not None and entry.rows > max_rows):
                self.skipped["rows"] += 1
                continue
            self.entries.append(entry)
        self.entries.sort(key=lambda entry: entry.id)

    def __len__(self) -> int:
        return len(self.entries)

    def split(self, val_percent: float) -> tuple[list[int], list[int]]:
        """(train, val)：self.entries 的下标，升序；按 id 归边（student.data.is_val）。"""
        train, val = [], []
        for index, entry in enumerate(self.entries):
            (val if is_val(entry.id, val_percent) else train).append(index)
        return train, val

    def cached_full(self, index: int) -> Sample:
        """离线 target 格式（教师 prompt、整条 hidden，CPU）的样本，hidden 从教师缓存读：同 OnlineTeacher.offline_samples。"""
        entry = self.entries[index]
        built = self._build(entry)
        if isinstance(built, str):
            raise TargetDataError(f"sample {entry.id!r} cannot be built any more: {built}")
        prompt, _, codes, _, _ = built
        return Sample(prompt=prompt, codes=codes, hidden=self.teacher_cache.read(entry.id, prompt, entry.frames, full=True), main_logits=None)

    def _build(self, entry: OnlineEntry):
        """(教师 prompt, 学生 prompt, codes [N, T], 教师 prompt 行 -> 学生行 [P] 或 None, 严格对应的教师 prompt 行 [P] bool 或 None)；
        拼不出来时返回原因（字符串）。"""
        errors: dict[str, str] = {}
        prepared = _prepare(self.engine, self.runs[entry.run], entry.item, self.clips, errors, self.capacities[entry.run],
                            entry.segments)
        if prepared is None:
            return errors[entry.id]
        prompt = prepared.prompt.long()
        exact = None
        owner = getattr(self.split_prompt, "__self__", None)
        if self.split_prompt is None:
            student, index = prompt, None
        elif hasattr(owner, "split_info"):  # V3：拆法同时给出哪些行严格对应（exact-row split loss）
            info = owner.split_info(prompt)
            student, index, exact = info.prompt.long(), info.index, getattr(info, "exact", None)
        else:
            student, index = self.split_prompt(prompt)[:2]
            student = student.long()
        return prompt, student, torch.as_tensor(prepared.codes.astype(np.int64)), index, exact

    def __getitem__(self, index: int) -> Sample:
        entry = self.entries[index]
        built = self._build(entry)
        if isinstance(built, str):
            raise TargetDataError(f"sample {entry.id!r} cannot be built any more: {built}")
        prompt, student, codes, index, exact = built
        rows = (int(prompt.shape[0]), int(student.shape[0]), int(codes.shape[1]))
        if rows != (entry.teacher_prompt_rows, entry.rows_prompt, entry.frames):
            raise TargetDataError(
                f"sample {entry.id!r} has (P, P', T) = {rows}, but the index says "
                f"{(entry.teacher_prompt_rows, entry.rows_prompt, entry.frames)}; the index is stale, delete it"
            )
        if not self.full_hidden:
            hidden = None if self.teacher_cache is None else self.teacher_cache.read(entry.id, prompt, entry.frames, full=False)
            return Sample(prompt=student, codes=codes, hidden=hidden, main_logits=None, teacher_prompt=prompt, tail=True)
        teacher_rows = None if index is None else torch.cat([index.long(), student.shape[0] + torch.arange(codes.shape[1])])
        keep = None if exact is None else torch.cat([exact, torch.ones(codes.shape[1], dtype=torch.bool)])
        hidden = None if self.teacher_cache is None else self.teacher_cache.read(entry.id, prompt, entry.frames, full=True)
        return Sample(prompt=student, codes=codes, hidden=hidden, main_logits=None, teacher_rows=teacher_rows, teacher_prompt=prompt,
                      teacher_keep=keep)


def _split_tag(split) -> str:
    """学生 prompt 的拆法：索引里缓存的 P' 只对同一种拆法有效。"""
    owner = getattr(split, "__self__", None)
    if split is None:
        return "none"
    if owner is None:
        return "custom"
    if getattr(owner, "split_tag", None):  # V3 的 Gemma 原生分词（student/input_v3.py）
        return owner.split_tag
    return "char_rows" if getattr(owner, "char_rows", None) is not None else "char_split"


def _read_index(path, split_tag: str = "none") -> dict[str, list[int]]:
    if path is None or not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != INDEX_VERSION:
        raise TargetDataError(f"{path}: index version {data.get('version')!r}; this code reads {INDEX_VERSION}")
    if data.get("split", split_tag) != split_tag:
        raise TargetDataError(f"{path}: built for student prompts split as {data.get('split')!r}, this run splits as "
                              f"{split_tag!r}; P' differs, use another --online-index")
    return dict(data["rows"])


def teacher_batches(lengths, max_samples: int = BATCH_MAX_SAMPLES, max_length: int = BATCH_MAX_LENGTH,
                    max_rows: int | None = None) -> list[list[int]]:
    """教师前向的子批（lengths 的下标）：按长度排好，每批至多 max_samples 条；给了 max_rows 时补齐后的行数（条数 × 最长）
    也不超过它（一条自己就超过的自成一批）。有样本超过 max_length 行就报错：批前向不分块，这里也不退回逐条。"""
    long = [length for length in lengths if length > max_length]
    if long:
        raise ValueError(f"a teacher batch takes samples of at most {max_length} rows; got {max(long)}")
    batches: list[list[int]] = []
    for k in sorted(range(len(lengths)), key=lambda k: (lengths[k], k)):  # 升序：新加的那条就是最长的
        full = batches and (len(batches[-1]) == max_samples or (max_rows is not None and (len(batches[-1]) + 1) * lengths[k] > max_rows))
        if not batches or full:
            batches.append([])
        batches[-1].append(k)
    return batches


def share_lm_head(teacher, student) -> None:
    """教师的 lm_head 换成学生模型里那一份（同一个 checkpoint 的同一张表）：全进程只有一份，教师 main 的重算
    （trainer._teacher_mains）和学生的头用的都是它。两张表的 main 候选行不相等就拒绝（学生不是从这个教师来的）。"""
    own, shared = teacher.backbone.lm_head.weight, student.backbone.lm_head.weight
    ids = main_candidate_ids(teacher.config, audio_separator_id(teacher))
    if own.shape != shared.shape or not torch.equal(
        own.index_select(0, ids.to(own.device)).float().cpu(), shared.index_select(0, ids.to(shared.device)).float().cpu()
    ):
        raise ValueError("the student's lm_head is not the online teacher's: --online-teacher must be the student's teacher")
    teacher.backbone.lm_head = student.backbone.lm_head


class OnlineTeacher:
    """训练循环里的教师：只算 backbone 的 hidden（no_grad），不用 codec，也不用 tower 的层。"""

    def __init__(self, model, *, max_samples: int = BATCH_MAX_SAMPLES, max_rows: int | None = None) -> None:
        self.model = model
        self.max_samples = max_samples
        self.max_rows = max_rows  # 一个子批补齐后的行数上限；None 时只有 max_samples × 2048 这个上限
        _batch_caches(model, 1, max_samples)  # 批缓存在这里分配一次（里面的 empty_cache 也只在这一次），循环里不再动

    @classmethod
    def load(cls, checkpoint, device, student_model, **kwargs) -> "OnlineTeacher":
        from teacher.load import load_teacher

        model = load_teacher(checkpoint, device, torch.bfloat16, offload=True)
        share_lm_head(model, student_model)
        return cls(model, **kwargs)

    def hidden(self, batch: list[Sample]):
        """逐个子批 yield (batch 里的下标, 教师网格上的整条 hidden [P + T, H]，在卡上)。"""
        items = [(sample.teacher_prompt if sample.teacher_prompt is not None else sample.prompt, sample.codes) for sample in batch]
        lengths = [int(prompt.shape[0]) + int(codes.shape[1]) for prompt, codes in items]
        for group in teacher_batches(lengths, self.max_samples, BATCH_MAX_LENGTH, self.max_rows):
            results = backbone_hidden_batch(self.model, [items[k] for k in group], max_samples=self.max_samples)
            for k, (hidden, _) in zip(group, results):
                yield k, hidden

    def fill(self, batch: list[Sample]) -> list[Sample]:
        """训练用，留在卡上：tail 样本补上教师的音频预测行 [T + 1, H]（教师第 P - 1 行起）；其余补整条 [P + T, H]（教师网格，
        拆字的由样本的 teacher_rows 对回学生网格）。"""
        out = list(batch)
        for k, hidden in self.hidden(batch):
            if batch[k].tail:
                first = int(batch[k].teacher_prompt.shape[0]) - 1 if batch[k].teacher_prompt is not None else int(batch[k].prompt.shape[0]) - 1
                hidden = hidden[first:]
            out[k] = replace(batch[k], hidden=hidden)
        return out

    def offline_samples(self, batch: list[Sample]) -> list[Sample]:
        """离线 target 格式的样本（教师网格：教师 prompt、整条 hidden，在 CPU 上，不带 main_logits）：
        方差统计、什么都不学的基线、教师参照都照离线的函数算。"""
        out: list = [None] * len(batch)
        for k, hidden in self.hidden(batch):
            prompt = batch[k].teacher_prompt if batch[k].teacher_prompt is not None else batch[k].prompt
            out[k] = Sample(prompt=prompt, codes=batch[k].codes, hidden=hidden.cpu(), main_logits=None)
        return out


def tail_sample(sample: Sample, full: Sample) -> Sample:
    """sample（学生 prompt，没有 hidden）配上 full（offline_samples 的结果）里的教师 hidden：val 用，留在 CPU 上。
    tail 样本只要音频预测行；整条模式（var_mse_split）的样本要整条。"""
    if not sample.tail:
        return replace(sample, hidden=full.hidden.clone())
    first = int(full.prompt.shape[0]) - 1
    return replace(sample, hidden=full.hidden[first:].clone(), tail=True)


def _audio_paths(runs) -> list[str]:
    """这些运行目录里会被 prompt_for 当音频编码的路径（去重、排序）：参考音、没有 codes 可用的历史 take、audio_path 的 infill 源。"""
    paths: set[str] = set()
    for run in map(RunDir, runs):
        latest = run.latest_results()
        for item in run.read_requests():
            result = latest.get(item["id"])
            if result is None or result["status"] != "ok" or result.get("finish_reason") != "eos":
                continue
            paths.update(take["audio_path"] for take in item.get("references") or [])
            for take in item.get("previous_takes") or []:
                audio = None if take.get("codes_path") is not None else take.get("audio_path")
                if audio is not None:
                    wav = Path(local(audio))
                    sibling = wav.parent.parent / "codes" / f"{wav.stem}.npy"
                    if not (wav.parent.name == "wavs" and wav.suffix == ".wav" and sibling.is_file()):
                        paths.add(audio)
            source = (item.get("infill") or {}).get("source") or {}
            if "audio_path" in source:
                paths.add(source["audio_path"])
    return sorted(paths)


def encode_refs(args, *, load_codec=None) -> int:
    """把运行目录里要编码的音频用教师的 codec 编成 OUT/<ref_codes_name>.npy（int16，[N, T]）。只装 codec，已有的跳过；
    读盘和重采样在线程里，codec 一批一批编（按长度凑批，同 datagen.real_speech encode）。"""
    from datagen.real_speech import ENCODE_CHUNK, _encode_groups, _load_codec, _read_wav
    from teacher.batch_generate import _npy_bytes
    from teacher.engine import codec_samples, encode_batch_with_codec

    from d3eval.runfiles import write_bytes_atomic

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [path for path in _audio_paths(args.runs) if not (out / ref_codes_name(path)).is_file()]
    if not todo:
        print("encode-refs: nothing to encode", flush=True)
        return 0
    codec = (load_codec or _load_codec)(args.checkpoint, args.device)
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        def prepared(path):
            wav, rate = _read_wav(Path(local(path)))
            return codec_samples(codec, wav, rate)

        chunks = [todo[start:start + ENCODE_CHUNK] for start in range(0, len(todo), ENCODE_CHUNK)]
        ahead = [pool.submit(prepared, path) for path in chunks[0]]
        for number, chunk in enumerate(chunks):
            samples = [future.result() for future in ahead]
            ahead = [pool.submit(prepared, path) for path in chunks[number + 1]] if number + 1 < len(chunks) else []
            for group in _encode_groups([int(x.shape[0]) for x in samples], codec.sample_rate):
                codes = encode_batch_with_codec(codec, [samples[k] for k in group])
                writes = [pool.submit(write_bytes_atomic, out / ref_codes_name(chunk[k]), _npy_bytes(c.numpy())) for k, c in zip(group, codes)]
                for write in writes:
                    write.result()
                done += len(group)
            print(f"encode-refs: {done}/{len(todo)}", flush=True)
    return 0


def build_index(args) -> int:
    """只做 CPU 的那一遍：拼每条样本的 prompt，把 (P, P', T) 写进 --out（已有的条目不重算）。"""
    engine = prompt_engine(args.teacher)
    split = None
    if args.char_split:
        from student.char_split import CharSplit, splitter_for

        split = CharSplit(engine.tokenizer).split
    if args.student:  # 和训练同一个拆字器（逐字行扩展只有学生目录知道）
        from student.char_split import splitter_for
        from student.runtime import read_meta

        meta = read_meta(Path(args.student)) or {}
        splitter = splitter_for(meta.get("input_v2"), engine.tokenizer, meta.get("gemma_checkpoint"))
        split = splitter.split if splitter else None
    try:
        data = OnlineSet(args.runs, engine, args.teacher, split=split, ref_codes=args.ref_codes, index_path=args.out)
    except TargetDataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"index: {len(data)} samples, skipped {data.skipped} -> {args.out}", flush=True)
    for sample_id, reason in data.errors.items():
        print(f"  {sample_id}: {reason}", file=sys.stderr)
    return 0


def cache_teacher(args, *, load=None) -> int:
    """全部样本过一遍教师（no_grad，子批至多 16 条），hidden 写进 --out（见文件头）。读样本、写文件在线程里，和教师前向重叠。"""
    import time

    from safetensors.torch import save_file

    from student.data import is_val

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / CACHE_META
    meta = {"format": CACHE_FORMAT, "teacher": str(args.teacher), "val_percent": args.val_percent, "rows": args.rows, "dtype": args.dtype,
            "kinds": {"full": "[P + T, H]: every sample with rows full, else the val samples",
                      "tail": "[T + 1, H] from teacher row P - 1 (rows tail, train samples)"}}
    if meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        same = ("format", "teacher", "val_percent", "rows", "dtype")
        if [old.get(k) for k in same] != [meta[k] for k in same]:
            print(f"error: {meta_path} was written for {old}; use another --out", file=sys.stderr)
            return 2
    else:
        write_json_atomic(meta_path, meta)
    engine = prompt_engine(args.teacher)
    split = None
    if args.student:
        from student.char_split import splitter_for
        from student.runtime import read_meta

        student_meta = read_meta(Path(args.student)) or {}
        splitter = splitter_for(student_meta.get("input_v2"), engine.tokenizer, student_meta.get("gemma_checkpoint"))
        split = splitter.split if splitter else None
    try:
        data = OnlineSet(args.runs, engine, args.teacher, split=split, ref_codes=args.ref_codes, index_path=args.online_index)
    except TargetDataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    todo = [k for k, entry in enumerate(data.entries) if not (out / cache_name(entry.id)).is_file()]
    print(f"cache-teacher: {len(data)} samples, {len(data) - len(todo)} already cached, skipped {data.skipped}", flush=True)
    if not todo:
        return 0
    if load is None:
        from teacher.load import load_teacher

        def load(checkpoint, device):
            return OnlineTeacher(load_teacher(checkpoint, device, torch.bfloat16, offload=True), max_samples=args.max_samples)
    teacher = load(args.teacher, args.device)
    lengths = [data.entries[k].teacher_rows for k in todo]
    groups = [[todo[j] for j in group] for group in teacher_batches(lengths, args.max_samples, BATCH_MAX_LENGTH, args.max_rows)]

    def write(entry, prompt, rows, whole):
        metadata = {"id": entry.id, "prompt": prompt_digest(prompt), "frames": str(entry.frames), "kind": "full" if whole else "tail"}
        tmp = out / (cache_name(entry.id) + ".tmp")
        if args.dtype == "int8":
            tensors = {name: t.contiguous() for name, t in quantize_rows(rows).items()}
        else:
            tensors = {"hidden": rows.contiguous()}
        save_file(tensors, str(tmp), metadata=metadata)
        tmp.replace(out / cache_name(entry.id))
        return sum(t.numel() * t.element_size() for t in tensors.values())

    def read(group):
        return [data[k] for k in group]

    done = written = rows_done = 0
    began = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        ahead = [pool.submit(read, group) for group in groups[: args.prefetch]]
        writes = []
        for number, group in enumerate(groups):
            batch = ahead[number].result()
            if number + args.prefetch < len(groups):
                ahead.append(pool.submit(read, groups[number + args.prefetch]))
            ahead[number] = None
            for k, hidden in teacher.hidden(batch):
                entry, prompt = data.entries[group[k]], batch[k].teacher_prompt
                whole = args.rows == "full" or is_val(entry.id, args.val_percent)
                rows = (hidden if whole else hidden[int(prompt.shape[0]) - 1:]).cpu()  # 先在卡上切，只搬要存的行
                writes.append(pool.submit(write, entry, prompt, rows, whole))
            rows_done += sum(data.entries[k].teacher_rows for k in group)
            done += len(group)
            while writes and (writes[0].done() or len(writes) > 4 * args.max_samples):
                written += writes.pop(0).result()
            if number % 50 == 0 or number == len(groups) - 1:
                seconds = time.perf_counter() - began
                print(f"cache-teacher: {done}/{len(todo)} samples, {rows_done / seconds:.0f} teacher rows/s, "
                      f"{written / 2**30:.2f} GiB written", flush=True)
        for future in writes:
            written += future.result()
    print(f"cache-teacher: done, {done} samples, {written / 2**30:.2f} GiB in {time.perf_counter() - began:.0f} s -> {out}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m student.online", description="在线蒸馏的预处理：参考音编码、行数索引、教师缓存。")
    commands = parser.add_subparsers(dest="command", required=True)
    refs = commands.add_parser("encode-refs", help="参考音编成 codes（只装 codec）")
    refs.add_argument("--runs", nargs="+", required=True)
    refs.add_argument("--checkpoint", required=True, help="教师目录（用它的 codec.pth）")
    refs.add_argument("--out", required=True, help="REF_CODES 目录")
    refs.add_argument("--device", default="cuda:0")
    refs.add_argument("--workers", type=int, default=16)
    index = commands.add_parser("index", help="每条样本的 (P, P', T)，纯 CPU")
    index.add_argument("--runs", nargs="+", required=True)
    index.add_argument("--teacher", required=True, help="教师目录（tokenizer.json、config.json）")
    index.add_argument("--out", required=True, help="索引 JSON")
    index.add_argument("--char-split", action="store_true", help="学生 prompt 过拆字（拆字版学生）")
    index.add_argument("--student", help="学生目录：按它 student.json 的 input_v2 拆字（有逐字行扩展时必须给）")
    index.add_argument("--ref-codes", default=None)
    cache = commands.add_parser("cache-teacher", help="教师 hidden 算一遍落盘（训练时 --teacher-cache，不装教师）")
    cache.add_argument("--runs", nargs="+", required=True)
    cache.add_argument("--teacher", required=True, help="教师目录（就是学生的 teacher_checkpoint）")
    cache.add_argument("--ref-codes", default=None)
    cache.add_argument("--online-index", default=None, help="行数索引 JSON（同训练的 --online-index）")
    cache.add_argument("--student", default=None, help="学生目录：索引按它的拆法建的时候给（V3 学生要给）")
    cache.add_argument("--out", required=True, help="缓存目录（Colab 上放 /dev/shm）")
    cache.add_argument("--val-percent", type=float, default=2, help="同训练的 --val-percent：这些样本存整条 hidden")
    cache.add_argument("--rows", choices=("tail", "full"), default="tail",
                       help="tail：训练样本只存音频预测行（var_mse）；full：每条都存整条（var_mse_split / exact-row）")
    cache.add_argument("--dtype", choices=("bf16", "int8"), default="bf16", help="int8：逐行对称量化、每行 4 个离群维存 bf16（体积约一半）")
    cache.add_argument("--device", default="cuda:0")
    cache.add_argument("--max-samples", type=int, default=BATCH_MAX_SAMPLES, help="教师子批的条数上限")
    cache.add_argument("--max-rows", type=int, default=None, help="教师子批补齐后的行数上限（缺省只受条数 × 2048 限制）")
    cache.add_argument("--workers", type=int, default=8)
    cache.add_argument("--prefetch", type=int, default=4, help="提前读几个子批的样本")
    args = parser.parse_args(argv)
    if args.command == "cache-teacher":
        return cache_teacher(args)
    return encode_refs(args) if args.command == "encode-refs" else build_index(args)


if __name__ == "__main__":
    raise SystemExit(main())

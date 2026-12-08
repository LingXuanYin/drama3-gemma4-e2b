"""盲听 A/B 页的选题：两个运行目录按请求 id 配对，每个能力抽样，并决定哪一边放在页面的 A 位置。

配对：两边都有这条请求；两边的结果都是 ok 且 wav 存在；原文、参考、上一版完全一致。
  只按 id 配会配错：datasets.py 里 hardcase.lst 复用了 meta.lst 的 id、换了文字。
  续写编辑两边必须是同一份上一版（盲听要求同一输入，spec 45）：上一版不同的不配对，报告里按原因计数。
  续写编辑的阶段一（meta.stage == 1，按盲听工单里的字段）是普通声音克隆的原文合成，直接排除，不进续写编辑的抽样。
CER：每条要两边都有可用的 CER。scores/cer.jsonl 取每个 id 最新的一行；行里 input.wav 的大小和 sha256
  和现在的 wav 不符，当作没有（和 badcase 的做法一样）。缺了就报错、列出条目；--no-cer 时不用 CER。
抽样（每个能力分开）：按 max(两边 CER) 降序取前 worst 条（平局按 id），其余用 random.Random("<seed>|<能力>")
  从剩下的里随机抽；不足 per_ability 条就全取。抽中的条目打乱顺序。
左右（哪边放 A 位置）：哈希输入是 seed、id、两个运行的路径（排序后）和这一条两边 wav 的内容哈希。
  排前面的那个运行放左边还是右边由哈希决定：对调 --a/--b 得到同一页；换一对运行、换 seed、换音频都会换规律。
整项丢光：某个能力出现在两边的请求里（排除阶段一之后），却一条都没配上。Selection.dropped 列出它；build 不写页面，退出码 2。
补全编辑（请求带 infill，Ming-Freeform 等）：infill（原录音、前后保留的帧数）两边也要一致，不一致按「补全窗口不同」计。
各自的上一版（allow_own_prev，Step-Audio-Edit 第 k >= 1 轮）：两边各自接着自己上一轮的成品改，previous_takes 的音频路径
  不同、条数和文字相同时也配对；页面上每一边的上一版跟着那一边放，看不出哪边是哪个运行。
点名条目（include_ids）：先放进它那个能力的抽样、排在组的最前面，再取 CER 最差、再随机补齐；点名的条目没配上就报错。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from d3eval.runfiles import RunDir, read_jsonl

DEFAULT_ABILITY = "voice_cloning"  # meta.ability 缺省时算声音克隆（datasets.py 目前只出这一种）
DEFAULT_PER_ABILITY = 10
DEFAULT_WORST = 3
DEFAULT_SEED = 20261127
STAGE_ONE_ABILITY = "continuation_edit"  # 阶段一原文合成挂在这个能力下
_LIST_LIMIT = 10  # 错误信息里最多列几个 id

# 没配上的原因（报告里按这个顺序列出）
REASON_ONE_SIDE = "只在一边有请求"
REASON_TEXT = "原文不同"
REASON_REFS = "参考不同"
REASON_PREV = "上一版不同"
REASON_INFILL = "补全窗口不同"
REASON_NOT_OK = "生成失败或未生成"
REASONS = (REASON_ONE_SIDE, REASON_TEXT, REASON_REFS, REASON_PREV, REASON_INFILL, REASON_NOT_OK)


class AbpageError(Exception):
    """用户能改的输入问题（命令行退出码 2）：目录不对、CER 缺了、输出位置不对、整项丢光等。"""


@dataclass(frozen=True)
class Side:
    """一个运行目录，读进来的样子：run.json、每个 id 的请求、每个 id 最新的结果、CER（可能不用）。"""

    run: RunDir
    info: dict[str, Any]
    requests: dict[str, dict]
    results: dict[str, dict]
    cer_rows: dict[str, dict] | None  # None = 不用 CER

    @property
    def identity(self) -> str:
        return os.path.abspath(self.run.path).replace("\\", "/")

    def wav_path(self, item_id: str) -> Path:
        return self.run.path / self.results[item_id]["wav"]

    def is_ok(self, item_id: str) -> bool:
        row = self.results.get(item_id)
        if row is None or row.get("status") != "ok" or not row.get("wav"):
            return False
        return self.wav_path(item_id).is_file()


@dataclass(frozen=True)
class Pair:
    """两边都生成成功、输入一致的一条。cer_a / cer_b 只在用 CER 时有值。"""

    id: str
    ability: str
    text: str
    refs: tuple[dict, ...]  # 请求里的 references（audio_path、text），原样
    prev: tuple[dict, ...]  # 请求里的 previous_takes，旧的在前（各自的上一版时是 --a 这一边的）
    a_wav: Path  # 运行目录 --a 这一边的 wav
    b_wav: Path
    cer_a: float | None
    cer_b: float | None
    prev_b: tuple[dict, ...] | None = None  # 各自的上一版：--b 这一边的 previous_takes；两边相同时是 None
    source: dict | None = None  # 补全编辑的原录音：audio_path（可能没有）、text、instruction、op


@dataclass(frozen=True)
class Picked:
    """抽中的一条。a_is_run_a：True 表示 --a 这一边放在页面的 A 位置（左边）。"""

    pair: Pair
    a_is_run_a: bool
    by_worst: bool
    included: bool = False  # 点名纳入（--include-ids）


@dataclass
class AbilityStat:
    """一个能力的计数。candidates：两边任一有请求的条数（排除阶段一之后）；unpaired：没配上的原因 -> 条数。"""

    candidates: int = 0
    paired: int = 0
    picked: int = 0
    worst: int = 0
    included: int = 0
    unpaired: dict[str, int] = field(default_factory=dict)


@dataclass
class Pairing:
    pairs: list[Pair]
    only_a: int
    only_b: int
    mismatched: int  # 两边都有这条请求，但原文 / 参考 / 上一版不一样
    not_ok_a: int  # 配得上 id、输入一致，但 A 这边没有成功的结果
    not_ok_b: int
    excluded_stage_one: int
    abilities: dict[str, AbilityStat]


@dataclass(frozen=True)
class Selection:
    run_a: Side
    run_b: Side
    paired: int
    only_a: int  # 只有 A 有这条请求（不含阶段一）
    only_b: int
    mismatched: int
    not_ok_a: int
    not_ok_b: int
    excluded_stage_one: int
    picked: tuple[Picked, ...]
    abilities: dict[str, AbilityStat]  # 能力 -> 计数
    use_cer: bool

    @property
    def dropped(self) -> tuple[str, ...]:
        """有候选、却一条都没配上的能力：整项丢光。"""
        return tuple(sorted(name for name, st in self.abilities.items() if st.candidates and not st.paired))


def model_tag(info: dict[str, Any]) -> str:
    return info.get("model_tag") or info.get("backend") or "未知模型"


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_new_tokens", "epsilon_cutoff")
MIXED = "按请求不同"


def effective_sampling(info: dict[str, Any], requests: dict[str, dict] | None = None) -> dict[str, Any]:
    """这个运行实际用的采样参数。teacher.batch_generate 的 run.json 里 sampling 只记运行级的缺省
    （{"sampler": "default", "max_new_tokens": 2048}），每条请求的 temperature、top_p、top_k 在
    requests.jsonl 的 sampling 里。请求里有值的键以请求为准：全部请求一样就取那个值，不一样记成 MIXED；
    请求里是 null 或没有的，用 run.json 的值。"""
    sampling = dict(info.get("sampling") or {})
    rows = [(row.get("sampling") or {}) for row in (requests or {}).values()]
    for key in SAMPLING_KEYS:
        values = {repr(row.get(key)) for row in rows if row.get(key) is not None}
        if len(values) == 1:
            sampling[key] = next(row[key] for row in rows if row.get(key) is not None)
        elif len(values) > 1:
            sampling[key] = MIXED
    return sampling


def model_label(info: dict[str, Any], requests: dict[str, dict] | None = None) -> str:
    """运行目录的名字：model_tag 加采样参数，例如 drama-3-v2-experts-int4 (T=0.7, top_p=0.7, top_k=30)。
    采样参数见 effective_sampling：requests 给了就以请求里的为准。"""
    sampling = effective_sampling(info, requests)

    def fmt(value: Any) -> str:
        return "无" if value is None else str(value)

    parts = [f"T={fmt(sampling.get('temperature'))}", f"top_p={fmt(sampling.get('top_p'))}",
             f"top_k={fmt(sampling.get('top_k'))}"]
    if sampling.get("max_new_tokens") is not None:
        parts.append(f"max_new_tokens={sampling['max_new_tokens']}")
    if sampling.get("epsilon_cutoff") is not None:
        parts.append(f"epsilon_cutoff={sampling['epsilon_cutoff']}")
    return f"{model_tag(info)} ({', '.join(parts)})"


def distinguishing_tails(paths: list[str]) -> list[str]:
    """每个路径取能和其他路径区分开的最短末尾段（用 / 连接）。两两不同的路径一定能分开。"""
    parts = [p.strip("/").split("/") for p in paths]
    depth = 1
    while True:
        tails = ["/".join(p[-depth:]) for p in parts]
        if len(set(tails)) == len(tails) or all(depth >= len(p) for p in parts):
            return tails
        depth += 1


def display_labels(a: Side, b: Side) -> tuple[str, str]:
    """两个运行在页面和报告里的显示名。撞名（model_tag 和采样都一样）时，各加上能把它们区分开的最短路径段，如 [rep1/stats]。"""
    labels = (model_label(a.info, a.requests), model_label(b.info, b.requests))
    if labels[0] != labels[1]:
        return labels
    tails = distinguishing_tails([a.identity, b.identity])
    return f"{labels[0]} [{tails[0]}]", f"{labels[1]} [{tails[1]}]"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_cer_rows(run: RunDir) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in read_jsonl(run.scores_dir / "cer.jsonl"):
        latest[row["id"]] = row
    return latest


def load_side(path: Path, *, use_cer: bool) -> Side:
    if not path.is_dir():
        raise AbpageError(f"运行目录不存在：{path}")
    run = RunDir(path)
    info = run.read_run()
    if info is None:
        raise AbpageError(f"不是运行目录（没有 run.json）：{path}")
    requests: dict[str, dict] = {}
    for row in run.read_requests():
        if row["id"] in requests:
            raise AbpageError(f"{run.requests_path}: 请求 id {row['id']} 重复")
        requests[row["id"]] = row
    cer_rows = _latest_cer_rows(run) if use_cer else None
    return Side(run=run, info=info, requests=requests, results=run.latest_results(), cer_rows=cer_rows)


def _ability_of(request: dict) -> str:
    return (request.get("meta") or {}).get("ability") or DEFAULT_ABILITY


def _is_stage_one(request: dict | None) -> bool:
    """续写编辑的阶段一原文合成：能力是续写编辑，meta.stage == 1。"""
    if request is None:
        return False
    return _ability_of(request) == STAGE_ONE_ABILITY and (request.get("meta") or {}).get("stage") == 1


def _clips(request: dict, name: str) -> tuple:
    return tuple((c.get("audio_path"), c.get("text")) for c in request.get(name) or [])


def _same_prev_text(ra: dict, rb: dict) -> bool:
    """上一版条数和文字都一样（只看文字，不看音频路径）。"""
    return [t for _, t in _clips(ra, "previous_takes")] == [t for _, t in _clips(rb, "previous_takes")]


def _infill_key(request: dict) -> str | None:
    infill = request.get("infill")
    return None if infill is None else json.dumps(infill, sort_keys=True, ensure_ascii=False)


def _first_difference(ra: dict, rb: dict, allow_own_prev: bool = False) -> str | None:
    """两边输入的第一处不同（按原文、参考、上一版、补全窗口的顺序）；完全一样返回 None。
    allow_own_prev：上一版只是音频路径不同（文字、条数一样）不算不同。"""
    if ra.get("text") != rb.get("text"):
        return REASON_TEXT
    if _clips(ra, "references") != _clips(rb, "references"):
        return REASON_REFS
    if _clips(ra, "previous_takes") != _clips(rb, "previous_takes"):
        if not (allow_own_prev and _same_prev_text(ra, rb)):
            return REASON_PREV
    if _infill_key(ra) != _infill_key(rb):
        return REASON_INFILL
    return None


def _source_of(request: dict) -> dict | None:
    """补全编辑卡片上的原录音：meta.source_wav（没有就用 infill.source.audio_path）和 meta.source_text，加编辑指令。"""
    infill = request.get("infill")
    if infill is None:
        return None
    meta = request.get("meta") or {}
    source = infill.get("source") if isinstance(infill.get("source"), dict) else {}
    return {"audio_path": meta.get("source_wav") or source.get("audio_path"), "text": meta.get("source_text"),
            "instruction": meta.get("instruction"), "op": meta.get("op") or meta.get("window_op")}


def _current_cer(side: Side, item_id: str) -> float | None:
    """这一条这一边的 CER；没有行、或行的 wav 指纹和现在的 wav 对不上，返回 None。"""
    row = side.cer_rows.get(item_id)
    if row is None:
        return None
    inputs = row.get("input")
    fingerprint = inputs.get("wav") if isinstance(inputs, dict) else None
    if fingerprint is not None:
        wav = side.wav_path(item_id)
        if not isinstance(fingerprint, dict) or fingerprint.get("size") != wav.stat().st_size:
            return None
        if fingerprint.get("sha256") != _sha256(wav):
            return None
    value = row.get("cer")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AbpageError(f"{side.run.scores_dir / 'cer.jsonl'}: id {item_id} 的 cer 不是数字：{value!r}")
    return float(value)


def _list_ids(ids: list[str]) -> str:
    shown = "、".join(ids[:_LIST_LIMIT])
    more = f" 等 {len(ids)} 条" if len(ids) > _LIST_LIMIT else ""
    return shown + more


def pair(a: Side, b: Side, *, allow_own_prev: bool = False) -> Pairing:
    """配对并计数。阶段一原文合成先排除（两边任一边是阶段一，这个 id 就不进任何计数和抽样）。
    用 CER 时，缺 CER 的条目统一报错。"""
    ids_a, ids_b = set(a.requests), set(b.requests)
    stage_one = {i for i in ids_a | ids_b if _is_stage_one(a.requests.get(i)) or _is_stage_one(b.requests.get(i))}
    ids_a -= stage_one
    ids_b -= stage_one
    result = Pairing(pairs=[], only_a=len(ids_a - ids_b), only_b=len(ids_b - ids_a), mismatched=0,
                     not_ok_a=0, not_ok_b=0, excluded_stage_one=len(stage_one), abilities={})

    def stat(ability: str) -> AbilityStat:
        return result.abilities.setdefault(ability, AbilityStat())

    def unpaired(ability: str, reason: str) -> None:
        bucket = stat(ability).unpaired
        bucket[reason] = bucket.get(reason, 0) + 1

    for item_id in sorted(ids_a - ids_b):
        ability = _ability_of(a.requests[item_id])
        stat(ability).candidates += 1
        unpaired(ability, REASON_ONE_SIDE)
    for item_id in sorted(ids_b - ids_a):
        ability = _ability_of(b.requests[item_id])
        stat(ability).candidates += 1
        unpaired(ability, REASON_ONE_SIDE)

    missing_a: list[str] = []
    missing_b: list[str] = []
    for item_id in sorted(ids_a & ids_b):
        ra, rb = a.requests[item_id], b.requests[item_id]
        ability = _ability_of(ra)
        stat(ability).candidates += 1
        difference = _first_difference(ra, rb, allow_own_prev)
        if difference is not None:
            result.mismatched += 1
            unpaired(ability, difference)
            continue
        ok_a, ok_b = a.is_ok(item_id), b.is_ok(item_id)
        if not ok_a:
            result.not_ok_a += 1
        if not ok_b:
            result.not_ok_b += 1
        if not (ok_a and ok_b):
            unpaired(ability, REASON_NOT_OK)
            continue
        cer_a = cer_b = None
        if a.cer_rows is not None:
            cer_a, cer_b = _current_cer(a, item_id), _current_cer(b, item_id)
            if cer_a is None:
                missing_a.append(item_id)
            if cer_b is None:
                missing_b.append(item_id)
        result.pairs.append(Pair(
            id=item_id,
            ability=ability,
            text=ra.get("text") or "",
            refs=tuple(ra.get("references") or ()),
            prev=tuple(ra.get("previous_takes") or ()),
            a_wav=a.wav_path(item_id),
            b_wav=b.wav_path(item_id),
            cer_a=cer_a,
            cer_b=cer_b,
            prev_b=None if _clips(ra, "previous_takes") == _clips(rb, "previous_takes")
            else tuple(rb.get("previous_takes") or ()),
            source=_source_of(ra),
        ))
        stat(ability).paired += 1
    if missing_a or missing_b:
        parts = []
        if missing_a:
            parts.append(f"A（{a.run.path}）{len(missing_a)} 条：{_list_ids(missing_a)}")
        if missing_b:
            parts.append(f"B（{b.run.path}）{len(missing_b)} 条：{_list_ids(missing_b)}")
        raise AbpageError(
            "这些条没有可用的 CER（scores/cer.jsonl 缺行，或 wav 已经变了、指纹对不上）："
            + "；".join(parts)
            + "。先给运行目录打分（python -m d3eval.score <运行目录>），或者加 --no-cer 不按 CER 抽样。"
        )
    return result


def sample(pairs: list[Pair], *, per_ability: int, worst: int, seed: int,
           use_cer: bool, include: frozenset[str] = frozenset()) -> list[tuple[Pair, bool, bool]]:
    """每个能力抽 per_ability 条（不足全取）：点名的条目先进（点名的多于 per_ability 也全进），再取 CER 最差的
    worst 条，再用固定 seed 随机补齐。返回 (条目, 是否因 CER 最差而抽中, 是否点名)；点名的排在能力组最前面，
    其余在组内打乱顺序。"""
    by_ability: dict[str, list[Pair]] = {}
    for p in pairs:
        by_ability.setdefault(p.ability, []).append(p)
    chosen_all: list[tuple[Pair, bool]] = []
    for ability in sorted(by_ability):
        named = sorted((p for p in by_ability[ability] if p.id in include), key=lambda p: p.id)
        cands = sorted((p for p in by_ability[ability] if p.id not in include), key=lambda p: p.id)
        rng = random.Random(f"{seed}|{ability}")
        n = min(max(per_ability - len(named), 0), len(cands))
        top: list[Pair] = []
        if use_cer and worst > 0 and n > 0:
            ranked = sorted(cands, key=lambda p: (-max(p.cer_a, p.cer_b), p.id))
            top = ranked[: min(worst, n)]
        top_ids = {p.id for p in top}
        rest = [p for p in cands if p.id not in top_ids]
        chosen = top + rng.sample(rest, n - len(top))
        rng.shuffle(chosen)
        chosen_all.extend((p, False, True) for p in named)
        chosen_all.extend((p, p.id in top_ids, False) for p in chosen)
    return chosen_all


def _a_is_left(seed: int, p: Pair, a_identity: str, b_identity: str) -> bool:
    """--a 这一边是否放在页面的 A 位置（左边）。

    两个运行按路径排序，排前面的那个放左边还是右边由哈希决定，哈希输入是 seed、id、排序后的两个路径、
    这一条两边 wav 的内容哈希。所以对调 --a/--b 结果不变，而换一对运行、换 seed、换音频，规律都会换。
    """
    a_first = a_identity < b_identity
    first, second = (a_identity, b_identity) if a_first else (b_identity, a_identity)
    first_wav, second_wav = (p.a_wav, p.b_wav) if a_first else (p.b_wav, p.a_wav)
    key = "\x1f".join([str(seed), p.id, first, second, _sha256(first_wav), _sha256(second_wav)])
    first_on_left = hashlib.sha256(key.encode("utf-8")).digest()[0] % 2 == 0
    return a_first == first_on_left


def select(a_dir: Path, b_dir: Path, *, per_ability: int, worst: int, seed: int, use_cer: bool,
           allow_own_prev: bool = False, include_ids: tuple[str, ...] = ()) -> Selection:
    a = load_side(a_dir, use_cer=use_cer)
    b = load_side(b_dir, use_cer=use_cer)
    if a.identity == b.identity:
        raise AbpageError("--a 和 --b 是同一个运行目录")
    result = pair(a, b, allow_own_prev=allow_own_prev)
    include = frozenset(include_ids)
    missing = sorted(include - {p.id for p in result.pairs})
    if missing:
        raise AbpageError(f"点名的条目没有配上（不在两边、输入不同或没生成成功）：{_list_ids(missing)}")
    chosen = sample(result.pairs, per_ability=per_ability, worst=worst, seed=seed, use_cer=use_cer, include=include)
    picked = tuple(
        Picked(pair=p, a_is_run_a=_a_is_left(seed, p, a.identity, b.identity), by_worst=by_worst, included=named)
        for p, by_worst, named in chosen
    )
    for item in picked:
        stat = result.abilities[item.pair.ability]
        stat.picked += 1
        stat.worst += 1 if item.by_worst else 0
        stat.included += 1 if item.included else 0
    return Selection(
        run_a=a, run_b=b, paired=len(result.pairs), only_a=result.only_a, only_b=result.only_b,
        mismatched=result.mismatched, not_ok_a=result.not_ok_a, not_ok_b=result.not_ok_b,
        excluded_stage_one=result.excluded_stage_one, picked=picked, abilities=result.abilities,
        use_cer=use_cer,
    )

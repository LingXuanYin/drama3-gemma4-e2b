"""CER 打分：官方 run_wer.py 的协议。

paraformer-zh 转写 → zhconv 转 zh-cn（只转识别结果，参考文本不动）→ 去标点（保留 '）→ 按字切 → jiwer 逐条，
最后取逐条平均（average_wer.py）。归一化对照的是官方 process_one（tests/test_cer.py 直接执行官方代码比对）。
"""

from __future__ import annotations

import os
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import zhconv
from jiwer import compute_measures
from zhon.hanzi import punctuation

from d3eval import pins
from d3eval.audio import is_empty_audio
from d3eval.gpu_errors import GpuError
from d3eval.fetch import apply_direct_env, digest_dir
from d3eval.paths import PARAFORMER_ZH_ALIAS, Layout, layout

# 官方：punctuation_all = zhon.hanzi.punctuation + string.punctuation，但跳过撇号。
_STRIP_TABLE = str.maketrans("", "", "".join(ch for ch in punctuation + string.punctuation if ch != "'"))

# 多角色标签 <|speaker:N|> 和 point tag [laughs] [long pause]：不是要念的字，官方归一化只去掉括号，
# 会把标签里的字母留进参考。圆括号里的内容是要念的，不在这里处理。
_SPEAKER_TAG = re.compile(r"<\|.*?\|>")
_POINT_TAG = re.compile(r"\[[^\[\]]*\]")


def strip_point_tags(text: str) -> str:
    """去掉 <|...|> 和 [...] 标签。只用于参考文本；识别结果里不会出现这些标签。"""
    return _POINT_TAG.sub("", _SPEAKER_TAG.sub("", text))


def normalize_zh(text: str) -> str:
    """官方 process_one 的 zh 归一化：去标点、连续双空格只替换一次、字与字之间加一个空格。

    去标点是逐个字符删除，和官方的逐个 replace 结果一样（删除不会产生新的标点）。
    """
    text = text.translate(_STRIP_TABLE).replace("  ", " ")
    return " ".join(list(text))


def normalize_reference(text: str) -> str:
    """参考文本的归一化：先去掉标签，再走官方的 zh 归一化。"""
    return normalize_zh(strip_point_tags(text))


@dataclass(frozen=True)
class EditCounts:
    sub: int
    dele: int
    ins: int
    ref_len: int  # 参考的词数（jiwer 口径：hits + sub + del）
    cer: float  # jiwer 的 wer，即官方逐条的值


def edit_counts(ref_norm: str, hyp_norm: str) -> EditCounts:
    """两段归一化文本的逐条计数（官方用的 jiwer.compute_measures）。

    识别结果为空：jiwer 直接给出全删（D = 参考词数，cer = 1）。
    参考为空：jiwer 会抛错，这里先报清楚是哪一段的问题。
    """
    if not ref_norm.strip():
        raise ValueError("empty reference after normalization")
    m = compute_measures(ref_norm, hyp_norm)
    return EditCounts(
        sub=m["substitutions"],
        dele=m["deletions"],
        ins=m["insertions"],
        ref_len=m["hits"] + m["substitutions"] + m["deletions"],
        cer=m["wer"],
    )


def score_hypothesis(
    hyp_raw: str | None,
    ref_text: str,
    *,
    empty: bool = False,
    timestamps: Any = None,
) -> dict[str, Any]:
    """一条识别结果（funasr 的 text 字段，可以是 None）和参考文本 -> 打分行。空音频传 empty=True，文本记为空。"""
    hyp_text = zhconv.convert(hyp_raw or "", "zh-cn")
    ref_norm = normalize_reference(ref_text)
    hyp_norm = normalize_zh(hyp_text)
    counts = edit_counts(ref_norm, hyp_norm)
    return {
        "cer": counts.cer,
        "ref_norm": ref_norm,
        "hyp_text": hyp_text,
        "hyp_norm": hyp_norm,
        "ins": counts.ins,
        "del": counts.dele,
        "sub": counts.sub,
        "ref_len": counts.ref_len,
        "timestamps": timestamps,  # 逐字时间戳原样存；没有则为 None
        "empty_audio": empty,
    }


class CerScorer:
    """转写器构造一次，单条调用。transcribe(wav) 返回 funasr generate() 的结果列表（取第一条）。

    空音频（0 帧，或短于 MIN_SCORABLE_SECONDS）不交给转写器：识别结果按空处理，整条记全删。
    读不出来的音频抛 UnreadableAudio。
    """

    def __init__(
        self,
        transcribe: Callable[[Path], list[dict[str, Any]]],
        transcribe_many: Callable[[list[Path]], dict[str, dict[str, Any]]] | None = None,
    ):
        self._transcribe = transcribe
        self._transcribe_many = transcribe_many
        self.can_batch = transcribe_many is not None

    def score(self, wav: str | Path, ref_text: str) -> dict[str, Any]:
        wav = Path(wav)
        empty = is_empty_audio(wav)
        results = [] if empty else (self._transcribe(wav) or [])
        first = results[0] if results else {}
        return score_hypothesis(first.get("text"), ref_text, empty=empty, timestamps=first.get("timestamp"))

    def score_batch(self, pairs: list[tuple[Path, str]]) -> list[dict[str, Any]]:
        if self._transcribe_many is None:
            return [self.score(w, r) for w, r in pairs]
        out: list[dict[str, Any] | None] = [None] * len(pairs)
        non_empty: list[tuple[int, Path, str]] = []
        for idx, (wav, ref_text) in enumerate(pairs):
            if is_empty_audio(wav):
                out[idx] = score_hypothesis(None, ref_text, empty=True, timestamps=None)
            else:
                non_empty.append((idx, wav, ref_text))
        if non_empty:
            batch_res = self._transcribe_many([w for _, w, _ in non_empty])
            for idx, wav, ref_text in non_empty:
                first = batch_res.get(wav.stem) or {}
                out[idx] = score_hypothesis(first.get("text"), ref_text, empty=False, timestamps=first.get("timestamp"))
        return [row for row in out if row is not None]

    def close(self) -> None:
        self._transcribe = None
        self._transcribe_many = None


def open_paraformer(
    device: str, threads: int, log: Callable[[str], None] = print, lay: Layout | None = None
) -> Any:
    """加载钉住的 paraformer-zh，返回 funasr 的 AutoModel。load_paraformer 和批量转写（datagen.real_speech qc-cer）共用。

    funasr 的 AutoModel 默认 device="cuda"，所以 device 必须显式传。ncpu 让 funasr 设 torch 线程数。
    disable_update=True：funasr 不再每次访问 pypi.org 查版本。
    单独调用也自己设好环境（要在 import funasr、torch 之前）：代理清掉并 NO_PROXY=*，缓存、临时目录和 home 都在 O:
    （与 score._prepare_process 相同）。
    AutoModel 返回后、第一条打分前，快照必须和 pins 一致；不符就失败，并列出不符的文件。
    """
    lay = lay or layout()
    apply_direct_env()
    os.environ.update(lay.sim_env())
    import torch
    from funasr import AutoModel

    torch.set_num_threads(threads)
    snapshot = pins.paraformer_snapshot_dir(lay.modelscope_cache)
    # 钉住的快照已经在本地就按目录加载：按别名加载会先联网到 modelscope.cn 查快照（断网即失败；卡住时没有超时，
    # 持着卡锁卡死过一次）。本地没有或对不上才用别名，走首次下载，加载后照样核对。
    local = snapshot.is_dir() and not pins.paraformer_problems(digest_dir(snapshot))
    source = str(snapshot) if local else PARAFORMER_ZH_ALIAS
    model = AutoModel(model=source, device=device, ncpu=threads, disable_update=True)
    if device.startswith("cuda"):  # 不许静默留在 CPU 上：funasr 把 torch 模块挂在 .model 上，它的参数必须真在卡上
        module = getattr(model, "model", None)
        first = next(iter(module.parameters()), None) if hasattr(module, "parameters") else None
        where = None if first is None else first.device.type
        if where != "cuda":
            raise GpuError(
                f"device cuda: paraformer-zh's weights are on {where or 'an unknown device'}, not cuda; refusing to run on CPU"
            )
    if not snapshot.is_dir():
        raise RuntimeError(f"paraformer: no snapshot at {snapshot} after AutoModel")
    problems = pins.paraformer_problems(digest_dir(snapshot))
    if problems:
        raise RuntimeError("paraformer snapshot is not the pinned one: " + "; ".join(problems))
    log(
        f"[cer] paraformer-zh loaded: device={device} torch_threads={torch.get_num_threads()} "
        f"cuda_available={torch.cuda.is_available()}"
    )
    return model


def load_paraformer(
    device: str, threads: int, log: Callable[[str], None] = print, lay: Layout | None = None
) -> CerScorer:
    """官方 run_wer.py 的 load_zh_model，加上 device、ncpu、disable_update，和加载后的钉住版本核对（见 open_paraformer）。"""
    model = open_paraformer(device, threads, log, lay)

    def transcribe(wav: Path) -> list[dict[str, Any]]:
        return model.generate(input=str(wav), batch_size_s=300)  # 官方 run_wer.py 的调用参数

    return CerScorer(
        transcribe=transcribe,
        transcribe_many=lambda wavs: transcribe_batch(model, wavs, batch_size=64),
    )


def transcribe_batch(model: Any, wavs: list[Path], batch_size: int) -> dict[str, dict[str, Any]]:
    """一批 wav 一起过 funasr，返回 {wav 文件名（不含扩展名）: 那条结果}。

    注意：funasr 在没有 VAD 时只按 generate 的 batch_size 分批（batch_size_s 只在 VAD 路径里用），所以这里传 batch_size。
    结果按 funasr 给的 key（= 文件名去扩展名）对回来，不按位置。模型对某条没给结果（例如整批都没有可识别的帧）就不在返回值里，
    调用方按空文本处理，和逐条调用时 results 为空的情况一致。
    """
    keys = [wav.stem for wav in wavs]
    if len(set(keys)) != len(keys):
        raise ValueError("transcribe_batch: duplicate file names in one batch")
    if not wavs:
        return {}
    results = model.generate(input=[str(wav) for wav in wavs], batch_size=batch_size, batch_size_s=300)
    out: dict[str, dict[str, Any]] = {}
    for result in results or []:
        key = result.get("key")
        if key not in keys:
            raise ValueError(f"funasr returned a result for an unknown key {key!r}")
        out[key] = result
    return out

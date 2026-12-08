"""多角色目标文字的分段，和 ASR 时间戳对出每段的起止时间（纯函数，不读音频）。

- parse_target：按 <|speaker:N|> 切段。没有标签的整条是角色 0。标签前有字、段内没有可说的字，都记为错误。
- locate：目标的字和识别结果的字做编辑距离对齐（与 badcase 转写分数同一套 _align），每个字取它对上的识别字的时间。
  段的起点、终点：相邻两段之间切在「前段末字结束」和「后段首字开始」的中点；整条的首尾用首字、末字（各加 PAD_S）。
  对不上（缺段、字对不上的比例太低、切点两侧的字没对上、时间戳不合格）记为不完整，原因写清楚，不硬切。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from d3eval.badcase.transcript import _align, _same_char, spoken_chars

SPEAKER_TAG = re.compile(r"<\|speaker:(\d+)\|>")
# 一段里精确对上（M）的字占这段字数的比例下限。低于它，这段的时间不可信，整条记为不完整。
ALIGN_MIN_MATCH = 0.5
# 段的起点、终点在首字、末字上各加的余量（秒）：paraformer 的字时间戳本身有几十毫秒的误差。
PAD_S = 0.1


@dataclass(frozen=True)
class Segment:
    role: int
    text: str  # 去掉标签后的原文（点标签照留，归一化时去掉）


@dataclass(frozen=True)
class Span:
    """一段在音频里的位置（秒）。speech_s 是首字到末字的语音跨度，不含切点的空隙：段长下限按它算。"""

    role: int
    start_s: float
    end_s: float
    speech_s: float
    n_chars: int
    n_match: int


def parse_target(text: str) -> tuple[list[Segment], str | None]:
    """目标文字 → (段列表, 错误原因)。错误时段列表为空。"""
    if not text or not text.strip():
        return [], "empty target text"
    pieces = SPEAKER_TAG.split(text)  # [前导文字, 角色号, 文字, 角色号, 文字, ...]
    if len(pieces) == 1:
        return [Segment(role=0, text=text)], None
    if pieces[0].strip():
        return [], "text before the first speaker tag"
    segments: list[Segment] = []
    for index in range(1, len(pieces), 2):
        role, body = int(pieces[index]), pieces[index + 1]
        if not spoken_chars(body):
            return [], f"speaker {role} has no speakable characters"
        segments.append(Segment(role=role, text=body))
    return segments, None


def _timing_problem(hyp_text: str, timestamps) -> str | None:
    """与 transcript.measure_timing 同一套检查：条数按 hyp_text.split() 数，每条是有限的 [开始, 结束]（毫秒）。"""
    if not timestamps:
        return "no timestamps"
    if not isinstance(timestamps, list):
        return "malformed timestamps"
    for item in timestamps:
        try:
            start, end = item
        except (TypeError, ValueError):
            return "malformed timestamps"
        for value in (start, end):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return "malformed timestamps"
        if not 0 <= start <= end:
            return "malformed timestamps"
    words = len(hyp_text.split())
    if len(timestamps) != words:
        return f"{len(timestamps)} timestamps for {words} words in hyp_text"
    return None


def locate(segments: list[Segment], asr: dict | None) -> tuple[list[Span] | None, list[str]]:
    """段 → 音频位置。返回 (spans, 不完整的原因列表)；原因非空时 spans 为 None。"""
    if asr is None:
        return None, ["no ASR row (scores/cer.jsonl)"]
    hyp_text = asr.get("hyp_text")
    if not isinstance(hyp_text, str):
        return None, ["no hyp_text in the ASR row"]
    problem = _timing_problem(hyp_text, asr.get("timestamps"))
    if problem is not None:
        return None, [problem]

    # 识别结果按字展开：一个词（split 的一项）里的每个字共用这个词的时间。
    hyp_chars: list[str] = []
    hyp_times: list[tuple[float, float]] = []
    for word, (start_ms, end_ms) in zip(hyp_text.split(), asr["timestamps"]):
        for ch in spoken_chars(word):
            hyp_chars.append(ch)
            hyp_times.append((float(start_ms) / 1000.0, float(end_ms) / 1000.0))

    ref_chars: list[str] = []
    ref_seg: list[int] = []
    for index, segment in enumerate(segments):
        chars = list(spoken_chars(segment.text))
        ref_chars.extend(chars)
        ref_seg.extend([index] * len(chars))

    ref_ops, hyp_ops = _align(ref_chars, hyp_chars, _same_char)  # 按字相同：和合并前的 _align（r == h）一样，校准数字不变
    # _align 把每一对 M/S 同时写进两侧的序列：第 k 个 M/S 对第 k 个 M/S。
    ref_hits = [i for i, op in enumerate(ref_ops) if op in ("M", "S")]
    hyp_hits = [j for j, op in enumerate(hyp_ops) if op in ("M", "S")]
    pair = dict(zip(ref_hits, hyp_hits))
    exact = {i for i, op in enumerate(ref_ops) if op == "M"}

    reasons: list[str] = []
    first_idx: list[int | None] = []
    last_idx: list[int | None] = []
    for index, segment in enumerate(segments):
        own = [i for i, s in enumerate(ref_seg) if s == index]
        aligned = [i for i in own if i in pair]
        if not aligned:
            reasons.append(f"segment {index} (speaker {segment.role}) not found in the ASR text")
            first_idx.append(None)
            last_idx.append(None)
            continue
        match = sum(1 for i in own if i in exact)
        if match / len(own) < ALIGN_MIN_MATCH:
            reasons.append(
                f"alignment too poor in segment {index} (speaker {segment.role}): "
                f"{match} of {len(own)} characters matched"
            )
        first_idx.append(aligned[0])
        last_idx.append(aligned[-1])
    if reasons:
        return None, reasons

    # 切点两侧：前段的末字、后段的首字都要对上，切点的时间才可信。
    starts: list[int] = []
    ends: list[int] = []
    for index in range(len(segments)):
        own = [i for i, s in enumerate(ref_seg) if s == index]
        starts.append(own[0])
        ends.append(own[-1])
    for index in range(len(segments) - 1):
        left_end, right_start = ends[index], starts[index + 1]
        if left_end not in pair or right_start not in pair:
            reasons.append(f"boundary between segments {index} and {index + 1} is not matched on both sides")
    if reasons:
        return None, reasons

    first_start = [hyp_times[pair[first_idx[k]]][0] for k in range(len(segments))]
    last_end = [hyp_times[pair[last_idx[k]]][1] for k in range(len(segments))]
    spans: list[Span] = []
    for index, segment in enumerate(segments):
        if index == 0:
            start = max(0.0, first_start[0] - PAD_S)
        else:
            start = (last_end[index - 1] + first_start[index]) / 2.0
        if index == len(segments) - 1:
            end = last_end[-1] + PAD_S
        else:
            end = (last_end[index] + first_start[index + 1]) / 2.0
        own = [i for i, s in enumerate(ref_seg) if s == index]
        spans.append(
            Span(
                role=segment.role,
                start_s=start,
                end_s=max(end, start),
                speech_s=max(0.0, last_end[index] - first_start[index]),
                n_chars=len(own),
                n_match=sum(1 for i in own if i in exact),
            )
        )
    return spans, []

"""转写类分数：ASR 结果（cer.jsonl 的一行）和目标文字按字对齐。

参考和识别结果都经 spoken_chars 归一（去点标签、标点、空白，全角折半角，小写）；参考只用目标文字，不用打分端的 ref_norm；
CER 在这里对齐重算，不用打分端的 cer。

对齐用编辑距离回溯：目标的每个字记 M（对）/ S（替换）/ D（缺失）；识别结果的每个字记 M / S / I（多出）。
「对」有两种口径：按字（字相同），和读音容忍（字相同，或两个汉字的带调读音集合有交集：同音字不算错，声调不同算错；
每个字的读音是主读音，加上词组表里常用（出现不少于 5 次）的读音；轻声记 5；逐字查，不整句转换）。cer 按字对齐；
cer_pinyin、早停、漏字、多字、复读按读音对齐，cer_high 判 cer_pinyin；参考泄漏、语种串扰仍按字。
对齐平局时优先字相同（代价：字同 0、同音 1、替换或增删各 n+m+1），连续漏字不会被同音的字拆开。
- 早停：最后一段连续 ≥2 个 M 之后，目标里剩下的字数（个数，及占目标字数的比例）。
- 漏字：目标里最长连续 D；占比为 D 的总数除以目标字数。
- 多字：识别结果里最长连续 I；占比为 I 的总数除以目标字数。
- 复读：识别结果里连续重复的单元（任意长度，单元本身不能再是更短单元的重复），
  每个单元多出来的字数 = (连续次数 − 目标里同一单元的最长连续次数) × 单元字数；取最大者。
- 参考泄漏：识别结果和某条参考文字稿的公共子串里，目标文字中没有的最长者。
- 拉丁词：目标是纯中文（无拉丁字母、含汉字）时，识别文本里的拉丁词个数。

不完整（incomplete，fail closed）：应当有而没有的评测输入：没有 ASR 行、行里 hyp_norm 不是字符串、目标文字为空、
纯中文目标却缺 hyp_text；有参考文字稿但没法比对时的 ref_leak 也记为不完整。
不适用（not_evaluated）：没有参考文字稿、目标不是纯中文，这些不是缺数据。
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable

# pypinyin 在用到读音时才 import：教师环境的测试和只做 --relabel-only 的调用方要能 import 本模块，但不算读音。

_POINT_TAG = re.compile(r"<\|[^|]*\|>|\[[^\]]*\]")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_CJK = re.compile(r"[㐀-鿿]")
_TONED = re.compile(r"[a-z]+[1-5]")  # pypinyin 带调读音（TONE3）。非汉字、字典外的字会原样回显，不符合这个形状


def _nfkc(text: str) -> str:
    # 全角字母、数字、方括号折成半角（目标里的「Ｇ」和识别出的 g 才能对上）
    return unicodedata.normalize("NFKC", text or "")


def spoken_chars(text: str) -> str:
    """说出来的字：去掉点标签（<|...|> 和 [...]）、标点和空白，全角折半角，小写。"""
    text = _POINT_TAG.sub("", _nfkc(text))
    return "".join(ch for ch in text if ch.isalnum()).lower()


_PHRASE_READING_MIN = 5  # 词组表里某个字取某个读音出现不少于这么多次，这个读音算常用
_ALWAYS_COMMON = frozenset({("地", "de5")})  # 结构助词「地」的轻声在词组表里不够次数，但和「得」「的」同音，常见


@functools.lru_cache(maxsize=1)
def _phrase_readings() -> Counter:
    """pypinyin 词组表里，每个字取每个读音的次数（读音带调，轻声记 5）。第一次用时统计。"""
    from pypinyin.constants import PHRASES_DICT
    from pypinyin.contrib.tone_convert import to_tone3

    raw: Counter = Counter()
    for phrase, groups in PHRASES_DICT.items():
        for ch, group in zip(phrase, groups):
            if group:
                raw[ch, group[0]] += 1
    counts: Counter = Counter()
    for (ch, reading), n in raw.items():
        counts[ch, to_tone3(reading, neutral_tone_with_five=True).replace("ü", "v")] += n
    return counts


@functools.lru_cache(maxsize=None)
def _readings(ch: str) -> frozenset[str]:
    """一个字的读音（带调，轻声记 5）：主读音，加上词组表里常用（出现不少于 _PHRASE_READING_MIN 次）的读音。
    非汉字和字典外的字为空集，只能按字相等。逐字查：整句转换时同一个字的读音会随上下文变，不用整句转换的结果。"""
    if not _CJK.fullmatch(ch):
        return frozenset()
    from pypinyin import Style, pinyin

    every = {
        reading
        for group in pinyin(ch, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)
        for reading in group
        if _TONED.fullmatch(reading)
    }
    if not every:
        return frozenset()
    main = pinyin(ch, style=Style.TONE3, heteronym=False, neutral_tone_with_five=True)[0][0]
    counts = _phrase_readings()
    return frozenset(
        r for r in every
        if r == main or counts[ch, r] >= _PHRASE_READING_MIN or (ch, r) in _ALWAYS_COMMON
    )


def _same_char(a: str, b: str) -> bool:
    """按字相同。"""
    return a == b


def _same_reading(a: str, b: str) -> bool:
    """读音容忍：字相同，或两个字的带调读音集合有交集（声调不同不算）。"""
    return a == b or not _readings(a).isdisjoint(_readings(b))


def _na(check: str, reason: str) -> dict:
    return {"check": check, "reason": reason}


def _align(ref: list[str], hyp: list[str], same: Callable[[str, str], bool]) -> tuple[list[str], list[str]]:
    """编辑距离对齐。返回 (目标每个字的操作, 识别结果每个字的操作)；same(目标的字, 识别的字) 为真才可能记 M。
    代价：字相同 0；同音（same 为真、字不同）1；替换、删除、多出各 big = n+m+1。big 比同音的总数还大，所以先让
    替换、删除、多出的次数最少（编辑距离不变）；平局时选字相同的多、同音的少，连续漏字不会被同音的字拆开。"""
    n, m = len(ref), len(hyp)
    big = n + m + 1

    def cost(a: str, b: str) -> int:
        return 0 if a == b else (1 if same(a, b) else big)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        dp[0][j] = j * big
    for i in range(1, n + 1):
        dp[i][0] = i * big
        row, prev, r = dp[i], dp[i - 1], ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + cost(r, hyp[j - 1]), prev[j] + big, row[j - 1] + big)
    ref_ops: list[str] = []
    hyp_ops: list[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + cost(ref[i - 1], hyp[j - 1]):
            op = "M" if same(ref[i - 1], hyp[j - 1]) else "S"
            ref_ops.append(op)
            hyp_ops.append(op)
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + big:
            ref_ops.append("D")
            i -= 1
        else:
            hyp_ops.append("I")
            j -= 1
    ref_ops.reverse()
    hyp_ops.reverse()
    return ref_ops, hyp_ops


def _longest(ops: list[str], symbol: str) -> int:
    best = run = 0
    for op in ops:
        run = run + 1 if op == symbol else 0
        best = max(best, run)
    return best


def _has_anchor(ref_ops: list[str]) -> bool:
    """有没有 ≥2 字的连续匹配（早停的锚点）：有两个相邻的 M 就有。"""
    return any(a == "M" and b == "M" for a, b in zip(ref_ops, ref_ops[1:]))


def _after_last_matched_run(ref_ops: list[str]) -> int:
    """最后一段连续 ≥2 个 M 之后，目标里剩下的字数；没有这样的段则为全部。"""
    last_end = -1
    i, n = 0, len(ref_ops)
    while i < n:
        if ref_ops[i] != "M":
            i += 1
            continue
        j = i
        while j + 1 < n and ref_ops[j + 1] == "M":
            j += 1
        if j - i + 1 >= 2:
            last_end = j
        i = j + 1
    return n - 1 - last_end


def _same_seq(a: list[str], b: list[str], same: Callable[[str, str], bool]) -> bool:
    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))


def _primitive(unit: list[str], same: Callable[[str, str], bool]) -> bool:
    size = len(unit)
    return not any(size % d == 0 and _same_seq(unit[:d] * (size // d), unit, same) for d in range(1, size))


def _max_run(target: list[str], unit: list[str], same: Callable[[str, str], bool]) -> int:
    """目标里同一单元连续出现的最大次数（没有则为 0）。单元之间按 same 比。"""
    best, size = 0, len(unit)
    for at in range(len(target) - size + 1):
        if _same_seq(target[at : at + size], unit, same):
            k = 1
            while _same_seq(target[at + k * size : at + (k + 1) * size], unit, same):
                k += 1
            best = max(best, k)
    return best


def _repeat_excess(hyp: list[str], target: list[str], same: Callable[[str, str], bool]) -> tuple[float, list[str]]:
    """识别结果里复读出来的字数（相对目标）。返回 (字数, 单元)；没有复读时为 (0, [])。"""
    best, best_unit = 0.0, []
    m = len(hyp)
    for size in range(1, m // 2 + 1):
        for i in range(m - 2 * size + 1):
            unit = hyp[i : i + size]
            if not _same_seq(hyp[i + size : i + 2 * size], unit, same) or not _primitive(unit, same):
                continue
            k = 2
            while _same_seq(hyp[i + k * size : i + (k + 1) * size], unit, same):
                k += 1
            if k * size <= best:  # 多出的字数不超过 k × 单元字数，不会更大
                continue
            extra = k - _max_run(target, unit, same)
            if extra > 0 and extra * size > best:
                best, best_unit = float(extra * size), unit
    return best, best_unit


def _suffix_max_per_end(a: str, b: str) -> list[int]:
    """out[i] = max_j（a[:i+1] 与 b[:j+1] 的公共后缀长度）。"""
    out = [0] * len(a)
    prev = [0] * (len(b) + 1)
    for i, ca in enumerate(a):
        cur = [0] * (len(b) + 1)
        best = 0
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        out[i] = best
        prev = cur
    return out


def _ref_leak(hyp: str, target: str, refs: list[str]) -> tuple[int, str]:
    """识别结果和参考文字稿的公共子串里，目标文字中没有的最长者。返回 (长度, 文字)。

    在识别结果的位置 i 处，长度为 L 的公共后缀不在目标里，当且仅当 L 大于「到 i 为止、在目标里出现的最长后缀」。
    """
    in_target = _suffix_max_per_end(hyp, target)
    best_len, best_text = 0, ""
    for ref in refs:
        for i, length in enumerate(_suffix_max_per_end(hyp, ref)):
            if length > in_target[i] and length > best_len:
                best_len, best_text = length, hyp[i + 1 - length : i + 1]
    return best_len, best_text


def _is_pure_chinese(cer_text: str) -> bool:
    target = _POINT_TAG.sub("", _nfkc(cer_text))
    return not _LATIN_LETTER.search(target) and bool(_CJK.search(target))


def _latin_words(hyp_text: str) -> int:
    return len(_LATIN_WORD.findall(_nfkc(hyp_text)))


def measure_transcript(asr: dict | None, *, cer_text: str, reference_texts: list[str]):
    """(转写分数, 证据字符串, 没跑的检查, 不完整的检查)。asr 是 cer.jsonl 的一行，可以是 None。"""
    scores: dict = {}
    evidence: dict = {}
    not_evaluated: list[dict] = []
    incomplete: list[dict] = []
    refs = [r for r in (spoken_chars(t) for t in reference_texts) if r]

    # 拉丁词只看 hyp_text，和对齐无关，先算
    if not _is_pure_chinese(cer_text):
        not_evaluated.append(_na("lang", "target is not pure Chinese"))
    elif asr is None:
        incomplete.append(_na("lang", "no ASR row (scores/cer.jsonl)"))
    elif asr.get("hyp_text") is None:
        incomplete.append(_na("lang", "no hyp_text in the ASR row"))
    elif not isinstance(asr["hyp_text"], str):
        incomplete.append(_na("lang", "malformed hyp_text: not a string"))
    else:
        scores["latin_words"] = float(_latin_words(asr["hyp_text"]))

    # 参考一律从目标文字来（去标签、去标点、小写），不用打分端行里的 ref_norm（它可能带着标签字符）
    ref_tokens = list(spoken_chars(cer_text))
    if asr is None:
        broken = "no ASR row (scores/cer.jsonl)"
    elif not isinstance(asr.get("hyp_norm"), str):
        broken = "malformed ASR row: hyp_norm must be a string"
    elif not ref_tokens:
        broken = "empty target text"
    else:
        broken = None
    if broken is not None:
        incomplete.append(_na("transcript", broken))
        if refs:
            incomplete.append(_na("ref_leak", "transcript incomplete: " + broken))
        else:
            not_evaluated.append(_na("ref_leak", "no reference text"))
        return scores, evidence, not_evaluated, incomplete

    # 识别结果在这里归一：去标签、去标点空白、小写。CER 自己对齐重算，不用打分端的 cer
    hyp_tokens = list(spoken_chars(asr["hyp_norm"]))
    n = len(ref_tokens)
    scores["n_ref_chars"] = float(n)
    char_ref_ops, char_hyp_ops = _align(ref_tokens, hyp_tokens, _same_char)  # 按字：只给 cer
    ref_ops, hyp_ops = _align(ref_tokens, hyp_tokens, _same_reading)  # 读音容忍：cer_pinyin、早停、漏字、多字、复读
    missing = ref_ops.count("D")
    substituted = ref_ops.count("S")
    inserted = hyp_ops.count("I")
    trailing = _after_last_matched_run(ref_ops)
    scores["early_stop_chars"] = float(trailing)
    scores["early_stop_ratio"] = trailing / n
    scores["early_stop_anchored"] = 1.0 if _has_anchor(ref_ops) else 0.0  # 没有锚点时 early_stop_chars 为全部字数，是否判见 core.early_stop_applies
    scores["missing_run_chars"] = float(_longest(ref_ops, "D"))
    scores["missing_ratio"] = missing / n
    scores["insert_run_chars"] = float(_longest(hyp_ops, "I"))
    scores["insert_ratio"] = inserted / n
    scores["cer_pinyin"] = (missing + substituted + inserted) / n
    scores["cer"] = (char_ref_ops.count("D") + char_ref_ops.count("S") + char_hyp_ops.count("I")) / n

    repeat, unit = _repeat_excess(hyp_tokens, ref_tokens, _same_reading)
    scores["repeat_excess_chars"] = repeat
    if repeat:
        evidence["repeat_unit"] = "".join(unit)

    if refs:
        leak_len, leak_text = _ref_leak("".join(hyp_tokens), "".join(ref_tokens), refs)
        scores["ref_leak_chars"] = float(leak_len)
        if leak_len:
            evidence["ref_leak_text"] = leak_text
    else:
        not_evaluated.append(_na("ref_leak", "no reference text"))

    return scores, evidence, not_evaluated, incomplete


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_span(item) -> bool:
    try:
        start, end = item
    except (TypeError, ValueError):
        return False
    if not (_is_finite_number(start) and _is_finite_number(end)):
        return False
    return 0 <= start <= end


def measure_timing(asr: dict | None, duration_s: float):
    """词级时间戳（毫秒，每个词一个 [开始, 结束]）→ 首字开始时间、最后一字之后的非语音、相邻词最大间隔（秒）。

    条数按 hyp_text.split() 数（Paraformer 按词给；串语种里的英文词算一个），不按字数。
    没有时间戳是可选能力，记为未评；有但格式不对、没有 hyp_text 可对、或条数对不上，记为不完整。
    返回 (分数, 没跑的检查, 不完整的检查)。
    """
    if asr is None:
        return {}, [_na("timestamps", "no ASR row (scores/cer.jsonl)")], []
    timestamps = asr.get("timestamps")
    if not timestamps:
        return {}, [_na("timestamps", "no timestamps")], []
    if not isinstance(timestamps, list) or not all(_valid_span(item) for item in timestamps):
        return {}, [], [_na("timestamps", "malformed timestamps")]
    hyp_text = asr.get("hyp_text")
    if not isinstance(hyp_text, str):
        return {}, [], [_na("timestamps", "no hyp_text to count the timestamps against")]
    words = len(hyp_text.split())
    if len(timestamps) != words:
        return {}, [], [_na("timestamps", f"{len(timestamps)} timestamps for {words} words in hyp_text")]
    starts = [float(start) / 1000.0 for start, _ in timestamps]
    ends = [float(end) / 1000.0 for _, end in timestamps]
    gaps = [starts[i + 1] - ends[i] for i in range(len(ends) - 1)]
    return {
        "first_char_start_s": starts[0],
        "tail_nonspeech_s": max(0.0, duration_s - max(ends)),
        "max_char_gap_s": max([0.0] + gaps),
    }, [], []

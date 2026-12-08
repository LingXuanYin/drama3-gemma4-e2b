"""analyze()：音频和文本 → 分数；label()：分数和阈值 → 标签（纯函数）；judge()：分数、标签 → 剔除与否及原因。

analyze 返回扁平 dict：数值或布尔，外加三个保留键（以 _ 开头，label 忽略，CLI 挪出去单独存）：
  _not_evaluated  列表 [{check, reason}]：不适用或没跑的检查（分母的依据，不影响剔除）
  _incomplete     列表 [{check, reason}]：应当有而没有的评测输入（fail closed：不完整的样本一律剔除）
  _evidence       字典：字符串证据（重复单元、泄漏文字），给盲听页用
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from d3eval.badcase.acoustic import ACOUSTIC_CHECKS, AcousticUnavailable
from d3eval.badcase.thresholds import Thresholds
from d3eval.badcase.transcript import _is_pure_chinese, _na, measure_timing, measure_transcript, spoken_chars
from d3eval.badcase.waveform import measure as measure_waveform
from d3eval.badcase.waveform import read_wav
from d3eval.gpu_errors import DeviceFailure, describe_error, is_device_error

ANALYZER_VERSION = 9  # 分数定义变了就加一，续跑时旧分数会被重算（v9：语种按占多数的脚本判，混合脚本的参考（如带 {NICKNAME} 占位的）不再静默判不了，lang_ref 门随之打开；判不了的 drift、voice 写明原因；v8：说话人短段按同角色合计、1–2 s 只按 margin、无参考的归属用 speaker_attribution 检查名、静音窗跳过、窗间比较 drift_window_gap、整条音色 voice_sim 和 voice_mismatch；v7（拼音分支）：读音容忍收窄为主读音加词组表常用读音，对齐平局优先字相同；v6（拼音分支）：cer_high 改判读音容忍的 cer_pinyin，cer 仍按字；v6（说话人分支）：加了说话人 speaker_mix、单角色漂移 voice_drift（--speaker）；v5：加了声学分数和 reverb、noise 两条规则；v4：早停锚点、开头 [long pause] 标记；v3：cer 自己对齐重算、参考只取目标文字、首字开始时间）
ACOUSTIC_OFF = "声学检测器未开启（--acoustic）"
SPEAKER_OFF = "说话人检测器未开启（--speaker）"
# 多角色归属（speaker，无参考时的归属未跑记在 speaker_attribution）、单角色漂移（drift）、整条音色（voice），都由 --speaker 打开
SPEAKER_CHECKS = ("speaker", "speaker_attribution", "drift", "voice")
NO_SPEECH = "no speech frames (VAD)"


@dataclass(frozen=True)
class Term:
    """一项判据：分数键（或派生量）越过软 / 硬阈值字段。sense 为 high 时越大越可疑，low 时越小越可疑。

    gate：(分数键, Thresholds 字段)，分数键的值小于该字段时这一项不判（用于占比类规则）。
    """

    key: str
    sense: Literal["high", "low"]
    soft: str | None = None
    hard: str | None = None
    strict_hard: bool = False
    gate: tuple[str, str] | None = None


@dataclass(frozen=True)
class Rule:
    name: str
    check: str                 # 所属检查：没跑时该标签不进分母
    terms: tuple[Term, ...]
    relax: bool = False        # 两档阈值各加 long_pause_relax_s，由 relax_key 指定的标记触发
    relax_key: str = "long_pause_tag"  # long_pause_tag：文本任意位置含 [long pause]；lead_pause_tag：文本以它开头
    applies: Callable[[dict, "Thresholds"], bool] | None = None  # 为 False 时本条样本不判，也不进这条规则的分母


def _hi(key: str, soft: str | None, hard: str | None, **kw) -> Term:
    return Term(key, "high", soft, hard, **kw)


def _lo(key: str, soft: str | None, hard: str | None, **kw) -> Term:
    return Term(key, "low", soft, hard, **kw)


def _term_open(term: Term, scores: dict, thr: "Thresholds") -> bool:
    """这一项此刻判得了：分数有值，且它的语种门槛是开的（gate 的值 ≥ 字段）。"""
    if not _is_num(scores.get(term.key)):
        return False
    if term.gate is None:
        return True
    gate_value = scores.get(term.gate[0])
    return _is_num(gate_value) and gate_value >= getattr(thr, term.gate[1])


def _applies_any(terms: tuple[Term, ...]) -> Callable[[dict, "Thresholds"], bool]:
    """规则适用：至少有一项判得了。判不了的（值缺失、语种关闭）不判，也不进这条规则的分母（汇总用同一个函数）。"""

    def applies(scores: dict, thr: "Thresholds") -> bool:
        return any(_term_open(term, scores, thr) for term in terms)

    return applies


_RATIO_GATE = ("n_ref_chars", "ratio_min_chars")
_LEAD_PAUSE = re.compile(r"\s*(?:<\|[^|]*\|>\s*)*\[long pause\]")  # 文本以 [long pause] 开头（可在说话人标记之后）


def early_stop_applies(scores: dict, thr: "Thresholds") -> bool:
    """早停只在有 ≥2 字连续匹配的锚点、或目标够长（≥ ratio_min_chars 字）时判。
    没有锚点的短目标（如 3 字错 1 字）测量照记，不判，也不进早停的分母。"""
    if scores.get("early_stop_anchored") == 1.0:
        return True
    n = scores.get("n_ref_chars")
    return _is_num(n) and n >= thr.ratio_min_chars


# 说话人的语种门槛：gate 的分数键（lang_*，0 或 1）须 ≥ 门槛字段才判；门槛字段设为 2 即关闭该语种（不判，不进分母）。
# 语种按「参考」的文字（不是目标）：教师输出的目标都是中文，只有参考语种能分开 preset 英文参考和真人中文参考。
# drift_gap（全条与窗对参考的落差）只对 zh 参考判：英文参考（preset）上它被压小。
# drift_window_gap（窗间落差，不依赖参考的绝对值）按参考语种分阈值：zh 用真人标定；en 在教师输出上误报高，关着（见 summary）。
_VOICE_DRIFT_TERMS: tuple[Term, ...] = (
    _hi("drift_gap", "drift_soft", "drift_hard", gate=("lang_ref_zh", "drift_gap_gate_zh")),
    _hi("drift_window_gap", "drift_window_soft_zh", "drift_window_hard_zh",
        gate=("lang_ref_zh", "drift_window_gate_zh")),
    _hi("drift_window_gap", "drift_window_soft_en", "drift_window_hard_en",
        gate=("lang_ref_en", "drift_window_gate_en")),
)
_VOICE_MISMATCH_TERMS: tuple[Term, ...] = (
    _lo("voice_sim", "voice_sim_soft_zh", "voice_sim_hard_zh", gate=("lang_ref_zh", "voice_gate_zh")),
    _lo("voice_sim", "voice_sim_soft_en", "voice_sim_hard_en", gate=("lang_ref_en", "voice_gate_en")),
)

RULES: tuple[Rule, ...] = (
    Rule("silence_lead_long", "silence", (
        _hi("lead_silence_abs_s", "silence_lead_soft_s", "silence_lead_hard_s"),
        _hi("lead_silence_rel_s", "silence_lead_soft_s", "silence_lead_hard_s"),
    ), relax=True, relax_key="lead_pause_tag"),
    Rule("silence_tail_long", "silence", (
        _hi("tail_silence_abs_s", "silence_tail_soft_s", "silence_tail_hard_s"),
        _hi("tail_silence_rel_s", "silence_tail_soft_s", "silence_tail_hard_s"),
    )),
    Rule("silence_internal_long", "silence", (
        _hi("max_internal_silence_abs_s", "silence_internal_soft_s", "silence_internal_hard_s"),
        _hi("max_internal_silence_rel_s", "silence_internal_soft_s", "silence_internal_hard_s"),
    ), relax=True),
    Rule("silence_ratio_high", "silence", (
        _hi("silence_ratio_abs", "silence_ratio_soft", "silence_ratio_hard"),
        _hi("silence_ratio_rel", "silence_ratio_soft", "silence_ratio_hard"),
    )),
    Rule("stationary_noise", "stationary", (
        _hi("stationary_run_s", "stationary_soft_s", "stationary_hard_s"),
    )),
    Rule("empty_audio", "waveform", (
        _hi("empty_audio", None, "empty_audio_hard"),
    )),
    Rule("first_char_late", "timestamps", (
        _hi("first_char_start_s", "first_char_soft_s", "first_char_hard_s"),
    ), relax=True, relax_key="lead_pause_tag"),
    Rule("nonspeech_tail_long", "timestamps", (
        _hi("tail_nonspeech_s", "nonspeech_tail_soft_s", "nonspeech_tail_hard_s"),
    )),
    Rule("char_gap_long", "timestamps", (
        _hi("max_char_gap_s", "char_gap_soft_s", "char_gap_hard_s"),
    ), relax=True),
    Rule("run_on_cap", "finish_reason", (
        Term("finish_length", "high", None, "finish_length_hard"),
    )),
    Rule("rate_slow", "rate", (Term("duration_over_expected", "high", None, "duration_ratio_high"),)),
    Rule("rate_fast", "rate", (Term("duration_ratio", "low", None, "duration_ratio_low"),)),
    Rule("clipping", "clipping", (
        _hi("clip_ratio", "clip_ratio_soft", "clip_ratio_hard"),
        _hi("clip_max_run", "clip_run_soft", "clip_run_hard"),
    )),
    Rule("loudness_low", "loudness", (
        _lo("rms_dbfs", "loudness_low_soft_db", "loudness_low_hard_db"),
    )),
    Rule("loudness_high", "loudness", (
        _hi("rms_dbfs", "loudness_high_soft_db", "loudness_high_hard_db"),
    )),
    Rule("onset_overshoot", "onset", (
        _hi("onset_overshoot_db", "onset_overshoot_soft_db", "onset_overshoot_hard_db"),
    )),
    Rule("tail_click", "click", (
        _hi("tail_click_db", "tail_click_soft_db", "tail_click_hard_db"),
    )),
    Rule("cer_high", "transcript", (
        _hi("cer_pinyin", "cer_soft", "cer_hard", strict_hard=True),
    )),
    Rule("early_stop", "transcript", (
        _hi("early_stop_chars", "early_stop_soft_chars", "early_stop_hard_chars"),
        _hi("early_stop_ratio", "early_stop_soft_ratio", "early_stop_hard_ratio", gate=_RATIO_GATE),
    ), applies=early_stop_applies),
    Rule("missing_run", "transcript", (
        _hi("missing_run_chars", "missing_run_soft_chars", "missing_run_hard_chars"),
        _hi("missing_ratio", "missing_soft_ratio", "missing_hard_ratio", gate=_RATIO_GATE),
    )),
    Rule("insert_run", "transcript", (
        _hi("insert_run_chars", "insert_run_soft_chars", "insert_run_hard_chars"),
        _hi("insert_ratio", "insert_soft_ratio", "insert_hard_ratio", gate=_RATIO_GATE),
    )),
    Rule("repeat_ngram", "transcript", (
        _hi("repeat_excess_chars", "repeat_soft_chars", "repeat_hard_chars"),
    )),
    Rule("ref_leak", "ref_leak", (
        _hi("ref_leak_chars", "ref_leak_soft_chars", "ref_leak_hard_chars"),
    )),
    Rule("lang_crosstalk", "lang", (
        _hi("latin_words", "latin_words_soft", None),
    )),
    # 声学（Brouhaha、DNSMOS）：C50 越低越混响；SNR、BAK 越低底噪越重。check 名对应 acoustic.ACOUSTIC_CHECKS
    Rule("reverb", "reverb", (
        _lo("c50_mean_db", "reverb_c50_soft_db", "reverb_c50_hard_db"),
    )),
    Rule("noise", "noise", (
        _lo("snr_db", "noise_snr_soft_db", "noise_snr_hard_db"),
        _lo("dnsmos_bak", "noise_bak_soft", "noise_bak_hard"),
    )),
    # 说话人（--speaker，speaker/analysis.py）：段与自己参考的 SIM 差（> 0 即归错）、不同角色的 SIM 均值（高 = 塌成一个音色）、
    # 同角色与异角色的 SIM 差（低 = 分不开）
    Rule("speaker_mix", "speaker", (
        _hi("spk_seg_margin", "speaker_margin_soft", "speaker_margin_hard"),
        _hi("spk_cross_mean", "speaker_cross_soft", "speaker_cross_hard"),
        _lo("spk_gap", "speaker_gap_soft", "speaker_gap_hard"),
    )),
    Rule("voice_drift", "drift", _VOICE_DRIFT_TERMS, applies=_applies_any(_VOICE_DRIFT_TERMS)),
    # 单角色整条和参考的 SIM（speaker/drift.py 的 voice_sim）：过低即整条和参考不像。按参考语种分开门槛（跨语种的同一音色本来就低）
    Rule("voice_mismatch", "voice", _VOICE_MISMATCH_TERMS, applies=_applies_any(_VOICE_MISMATCH_TERMS)),
)

RULE_BY_NAME = {rule.name: rule for rule in RULES}


def analyze(
    wav_path,
    *,
    cer_text: str,
    reference_texts: Sequence[str] | None,
    finish_reason: str | None,
    asr: dict | None = None,
    finish_reason_reported: bool = True,
    acoustic=None,
    speaker=None,
    speaker_request: Mapping | None = None,
    fatal_device_errors: bool = False,
) -> dict:
    """对单条音频打分。asr 是 cer.jsonl 的一行（hyp_norm 必须有，hyp_text 对纯中文目标必须有；timestamps 可选）。
    参考文字只取 cer_text，行里的 cer、ref_norm 不用（分数自己对齐重算）。

    finish_reason_reported：后端是否报 finish_reason。报了而缺失，记为不完整；不报则为未评。
    acoustic：声学检测器（acoustic.AcousticScorer 或 open_scorer() 的返回值）。None 则 reverb、noise 记为未评（不剔除）；
    检测器不可用（AcousticUnavailable）或没有语音帧，记为不完整（fail closed，剔除）。
    speaker：说话人 embedding（speaker.embedder.open_embedder() 的返回值）。None 则 speaker、drift 记为未评；
    speaker_request：这条请求（带 <|speaker:N|> 的 text 和 references，speaker_request 不给而 speaker 给了，记为不完整）。
    fatal_device_errors：为 True（--device cuda）时，设备类错误（CUDA、显存、掉卡、ORT 设备失败）抛 DeviceFailure，
    不记成这一条的错误：整轮由调用方停下。单条音频本身的错误照旧记在那一条上。
    读不了的音频抛 BadWav（ValueError 的子类）；0 帧的音频不抛，记为 empty_audio。
    """
    x, sr = read_wav(wav_path)
    scores, not_evaluated = measure_waveform(x, sr)
    incomplete: list[dict] = []
    evidence: dict = {}

    scores["sample_rate"] = float(sr)
    target_len = len(spoken_chars(cer_text))
    scores["n_target_chars"] = float(target_len)
    scores["long_pause_tag"] = 1.0 if "[long pause]" in (cer_text or "") else 0.0
    scores["lead_pause_tag"] = 1.0 if _LEAD_PAUSE.match(cer_text or "") else 0.0
    duration = scores["duration_s"]
    if target_len and duration > 0 and _is_pure_chinese(cer_text or ""):
        scores["sec_per_char"] = duration / target_len
    else:
        # 时长基线（sec_per_char_baseline）只在中文上标定过：英文按字母算会整片误判过快，混语种没有可比的基线
        scores["sec_per_char"] = None
        if duration <= 0:
            why = "empty audio"
        elif not target_len:
            why = "no target characters"
        else:
            why = "rate baseline is for pure Chinese targets only"
        not_evaluated.append(_na("rate", why))

    if finish_reason is None:
        if finish_reason_reported:
            incomplete.append(_na("finish_reason", "missing finish_reason from a backend that reports it"))
        else:
            not_evaluated.append(_na("finish_reason", "backend does not report finish_reason"))
    else:
        scores["finish_length"] = 1.0 if finish_reason == "length" else 0.0

    timing, timing_na, timing_inc = measure_timing(asr, duration)
    scores.update(timing)
    not_evaluated += timing_na
    incomplete += timing_inc

    text, text_evidence, text_na, text_inc = measure_transcript(
        asr, cer_text=cer_text or "", reference_texts=list(reference_texts or [])
    )
    scores.update(text)
    evidence.update(text_evidence)
    not_evaluated += text_na
    incomplete += text_inc

    if acoustic is None:
        not_evaluated += [_na(check, ACOUSTIC_OFF) for check in ACOUSTIC_CHECKS]
    else:
        try:
            measured = acoustic.score(wav_path)
        except AcousticUnavailable as exc:
            incomplete += [{"check": check, "reason": f"detector unavailable: {exc}"} for check in ACOUSTIC_CHECKS]
        except Exception as exc:
            if fatal_device_errors and is_device_error(exc):  # 设备出错不是这条音频的问题：整轮停下，不记成 detector error
                raise DeviceFailure(describe_error(exc)) from exc
            # 单条检测失败：只这一条记为不完整（fail closed），整批照常往下跑
            incomplete += [
                {"check": check, "reason": f"detector error: {type(exc).__name__}: {exc}"} for check in ACOUSTIC_CHECKS
            ]
        else:
            scores.update(measured)
            if measured["c50_mean_db"] is None:
                incomplete.append({"check": "reverb", "reason": NO_SPEECH})
            if measured["snr_db"] is None:
                incomplete.append({"check": "noise", "reason": NO_SPEECH})

    if speaker is None:
        not_evaluated += [_na(check, SPEAKER_OFF) for check in SPEAKER_CHECKS]
    elif speaker_request is None:
        incomplete += [{"check": check, "reason": "no request text and references for the speaker check"}
                       for check in SPEAKER_CHECKS]
    else:
        # 延迟导入：speaker 包依赖 badcase 的 transcript、waveform，放在模块顶部会循环导入
        from d3eval.speaker.analysis import analyze_speaker, role_count
        from d3eval.speaker.drift import analyze_drift

        text = speaker_request.get("text") or ""
        references = speaker_request.get("references") or []
        measured = analyze_speaker(
            wav_path, text=text, references=references, asr=asr, embedder=speaker, fatal_device_errors=fatal_device_errors
        )
        drift = analyze_drift(
            wav_path,
            references=references,
            embedder=speaker,
            n_roles=role_count(text),
            text=text,
            fatal_device_errors=fatal_device_errors,
        )
        scores.update(measured["scores"])
        scores.update(drift["scores"])
        not_evaluated += measured["not_evaluated"] + drift["not_evaluated"]
        incomplete += measured["incomplete"] + drift["incomplete"]

    scores["_not_evaluated"] = not_evaluated
    scores["_incomplete"] = incomplete
    scores["_evidence"] = evidence
    return scores


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_LEVEL = {None: 0, "soft": 1, "hard": 2}


def _term_tier(term: Term, value: float, thr: Thresholds, relax: bool) -> str | None:
    shift = thr.long_pause_relax_s if relax else 0.0
    hard = getattr(thr, term.hard) + shift if term.hard else None
    soft = getattr(thr, term.soft) + shift if term.soft else None
    if term.sense == "high":
        if hard is not None and (value > hard if term.strict_hard else value >= hard):
            return "hard"
        if soft is not None and value >= soft:
            return "soft"
    else:
        if hard is not None and value <= hard:
            return "hard"
        if soft is not None and value <= soft:
            return "soft"
    return None


def _rule_tier(rule: Rule, scores: dict, derived: dict, thr: Thresholds) -> str | None:
    if rule.applies is not None and not rule.applies(scores, thr):
        return None
    relax = rule.relax and scores.get(rule.relax_key) == 1.0
    best = None
    for term in rule.terms:
        value = derived[term.key] if term.key in derived else scores.get(term.key)
        if not _is_num(value):
            continue
        if term.gate is not None:
            gate_value = scores.get(term.gate[0])
            if not _is_num(gate_value) or gate_value < getattr(thr, term.gate[1]):
                continue
        level = _term_tier(term, value, thr, relax)
        if _LEVEL[level] > _LEVEL[best]:
            best = level
    return best


def _derived(scores: dict, thr: Thresholds) -> dict:
    """时长类派生量。只在 sec_per_char 有值（中文目标、时长大于 0）时算：没有 sec_per_char 就没有时长基线可比。"""
    derived: dict = {}
    spc = scores.get("sec_per_char")
    if not _is_num(spc) or thr.sec_per_char_baseline <= 0:
        return derived
    derived["duration_ratio"] = spc / thr.sec_per_char_baseline
    duration = scores.get("duration_s")
    chars = scores.get("n_target_chars")
    if _is_num(duration) and _is_num(chars) and chars > 0:
        expected = thr.sec_per_char_baseline * chars + thr.duration_margin_s
        derived["duration_over_expected"] = duration / expected
    return derived


def label(scores: dict, thresholds: Thresholds) -> list[dict]:
    """分数 + 阈值 → [{name, tier}]。每条规则至多一个标签，取它最高的档。缺失或为 None 的分数不判。"""
    derived = _derived(scores, thresholds)
    labels = []
    for rule in RULES:
        tier = _rule_tier(rule, scores, derived, thresholds)
        if tier is not None:
            labels.append({"name": rule.name, "tier": tier})
    return labels


@dataclass(frozen=True)
class Judgement:
    excluded: bool
    incomplete: bool
    reasons: tuple[str, ...]


def judge(analysis: Mapping, labels: Sequence[Mapping], exclude_tier: str = "soft") -> Judgement:
    """剔除判定（06 的逐条 QC 直接调它）。

    analysis：analyze() 的返回（读 _incomplete）；labels：label() 的返回。
    缺 _incomplete（或它不是列表）时报错，不放行：没有不完整信息就无法判定是否可用。
    exclude_tier：soft（默认）时任一标签（含软）即剔除；hard 时只剔除硬标签。
    任何不完整的评测一律剔除。reasons 列出每一个剔除原因：「规则:档」或「incomplete:检查:原因」。
    """
    if exclude_tier not in ("soft", "hard"):
        raise ValueError(f"exclude_tier must be soft or hard, got {exclude_tier!r}")
    if not isinstance(analysis, Mapping) or "_incomplete" not in analysis:
        raise ValueError("judge() needs the analyze() result with an _incomplete list; refusing to release an input without it")
    if not isinstance(analysis["_incomplete"], list):
        raise ValueError(f"_incomplete must be a list, got {type(analysis['_incomplete']).__name__}")
    flagged = [f"{item['name']}:{item['tier']}" for item in labels if exclude_tier == "soft" or item["tier"] == "hard"]
    gaps = [f"incomplete:{item['check']}:{item['reason']}" for item in analysis["_incomplete"]]
    reasons = tuple(flagged + gaps)
    return Judgement(excluded=bool(reasons), incomplete=bool(gaps), reasons=reasons)

"""多角色音色归属：每段（或同角色短段拼成的一段）对每条参考算 SIM，归到最像的那条（speaker_mix 的分数）。

analyze_speaker 返回 {applicable, scores, segments, units, not_evaluated, incomplete}：
  scores        扁平的数值，标签（badcase.core.label）和汇总都读它。
  segments      每段一行：{role, status, start_s, end_s, speech_s, chars, matched}，有参考时再带 sim_by_role、assigned_role、
                correct、margin、own_sim（同一探针的段共用探针的值）。status：evaluated（≥ MIN_SEGMENT_S，单独判）、
                grouped（不够单独判，并入同角色的合计判）、too_short（不够单独判，也没进任何合计，未评）。
  units         每个角色一行（同一角色的段先拼起来算一次），只在有参考时有。角色级的归属正确率按它算。
  not_evaluated 不适用或没跑的：单角色、非纯中文目标、无参考（check 为 speaker_attribution，不影响 speaker_mix 的分母）。
  incomplete    应有而没有的（缺段、对齐太差、时间戳不对、参考缺失、模型不可用、某角色合计不到 1 s）；不完整的一律剔除。

判法（探针 = 单独判的一段，或同角色的短段拼成的一段）：
  角色合计 < ROLE_MIN_S（1 s）：不完整（这个角色无法归属）。
  每个 ≥ MIN_SEGMENT_S 的段：一个完整的探针。
  同角色不够 MIN_SEGMENT_S 的段：拼成一个探针。合计 ≥ MIN_SEGMENT_S 为完整；合计在 ROLE_MIN_S 到 MIN_SEGMENT_S 之间的只按 margin 判。
  margin 对每个探针算；cross、gap 只用完整的探针。
  角色级归属（units）：每个角色的全部段拼起来算一次，角色合计 ≥ 1 s 即在分母里。

分数的定义（改了要 SPEAKER_VERSION 加一）：
  spk_seg_margin   各探针里「与其它参考的最大 SIM − 与自己参考的 SIM」的最大值。> 0 即有探针归错（spk_seg_correct 计正确的数）。
  spk_cross_mean   完整探针里不同角色两两 SIM 的平均。高 = 不同角色听起来一样（塌成一个音色）。
  spk_within_mean  完整探针里同一角色两两 SIM 的平均（同角色要有两个以上完整探针）。
  spk_gap          spk_within_mean − spk_cross_mean。低 = 分不开。
  spk_units_n、spk_units_correct   角色级的归属（分母和正确数）。
  计数：spk_n_segments 段数；spk_n_evaluated 单独判的段；spk_n_too_short 不够 MIN_SEGMENT_S 的段（如实计数）；
        spk_n_grouped 进了同角色合计的短段；spk_n_short_unjudged 没进任何合计、未评的短段；
        spk_n_probes 探针数；spk_n_margin_only 只按 margin 判的探针数。
"""

from __future__ import annotations

import re

import numpy as np

from d3eval.gpu_errors import DeviceFailure, describe_error, is_device_error
from d3eval.speaker.audio import read_mono, sample_range
from d3eval.speaker.embedder import SpeakerUnavailable, cosine
from d3eval.speaker.segments import Span, locate, parse_target

CHECK = "speaker"
CHECK_ATTRIBUTION = "speaker_attribution"  # 无参考：归属没跑。不用 speaker，免得把 speaker_mix 整条踢出分母
SPEAKER_VERSION = 3  # 分数的定义变了就加一（续跑时旧结果会重算）。v3：drift 的静音窗跳过、drift_window_gap、voice_sim（语音帧）、语种标记；v2：短段按同角色合计、1–2 s 只按 margin、无参考的 check 名
# 段（或探针）的语音跨度下限（秒，首字到末字，不含切点空隙）。低于它单独判的 SIM 不可靠：这样的段并入同角色的合计再判。
# 标定：eval/tools/calibrate_speaker.py，结果 D:/drama3_data/eval/speaker-calibration/summary.json（segment_floor_s、lengths）。
# 200 人的 2 s 中心裁剪：同说话人 / 异说话人 SIM 的 AUC 0.993（1 s 为 0.978，低于 0.99），2 s 上归错的比例 0.5%（≤ 2%）。
# 这是单段的 embedding 测量，没有经过 ASR 切段；对话里的段是整句，长度分布见 summary.json 的 scope。
MIN_SEGMENT_S = 2.0
# 角色合计的语音跨度下限：不到它，这个角色无法归属，整条记为不完整（质检会剔）。
ROLE_MIN_S = 1.0
# 角色合计不足时 incomplete 的 reason 以它结尾（汇总按它计数，教师线的 reason 清单也用这一句）
ROLE_SHORT_TAIL = "of speech in total (< 1 s), cannot attribute"
_REF_TAG = re.compile(r"^\s*<\|speaker:(\d+)\|>")


def _note(reason: str, check: str = CHECK) -> dict:
    """not_evaluated 和 incomplete 的条目长一样：区别只在放进哪个列表。check 决定跳过的是哪一项规则。"""
    return {"check": check, "reason": reason}


def _reference_by_role(references, roles):
    """参考按 text 前缀的 <|speaker:N|> 对角色，不靠列表顺序。返回 (角色 → 参考 或 None, 错误原因)。
    没有参考：返回 (None, None)，走无参考的路径。"""
    if not references:
        return None, None
    tagged: dict[int, dict] = {}
    for ref in references:
        match = _REF_TAG.match(ref.get("text") or "")
        if match is None:
            return None, "reference without a speaker tag: cannot tell which role it belongs to"
        role = int(match.group(1))
        if role in tagged:
            return None, f"two references carry the speaker tag {role}"
        tagged[role] = ref
    missing = [role for role in roles if role not in tagged]
    if missing:
        return None, f"no reference for speaker {missing}"
    return {role: tagged[role] for role in roles}, None


def _mean(values) -> float | None:
    return float(np.mean(values)) if values else None


def _probes(spans: list[Span], roles: list[int]) -> list[dict]:
    """探针：每个 ≥ MIN_SEGMENT_S 的段一个（完整）；同角色的其余段拼成一个（合计 ≥ MIN_SEGMENT_S 为完整，否则只按 margin）。
    合计不到 ROLE_MIN_S 的短段不进任何探针，未评。"""
    probes: list[dict] = []
    for role in roles:
        mine = [i for i, span in enumerate(spans) if span.role == role]
        for i in mine:
            if spans[i].speech_s >= MIN_SEGMENT_S:
                probes.append({"role": role, "idx": [i], "full": True, "kind": "segment"})
        short = [i for i in mine if spans[i].speech_s < MIN_SEGMENT_S]
        total = sum(spans[i].speech_s for i in short)
        if short and total >= ROLE_MIN_S:
            probes.append({"role": role, "idx": short, "full": total >= MIN_SEGMENT_S, "kind": "grouped"})
    return probes


def analyze_speaker(
    wav_path, *, text: str, references, asr: dict | None, embedder, fatal_device_errors: bool = False
) -> dict:
    from d3eval.badcase.transcript import _is_pure_chinese
    from d3eval.badcase.waveform import BadWav

    out: dict = {"applicable": False, "scores": {}, "segments": [], "units": [], "not_evaluated": [], "incomplete": []}
    segments, problem = parse_target(text or "")
    if problem:
        out["incomplete"].append(_note(problem))
        return out
    roles = sorted({segment.role for segment in segments})
    if len(roles) < 2:
        out["not_evaluated"].append(_note("single role: no speaker mix to check"))
        return out
    out["applicable"] = True
    if not _is_pure_chinese(text):
        out["not_evaluated"].append(_note("target is not pure Chinese"))
        return out

    spans, reasons = locate(segments, asr)
    if reasons:
        out["incomplete"] += [_note(reason) for reason in reasons]
        return out
    totals = {role: sum(span.speech_s for span in spans if span.role == role) for role in roles}
    for role in roles:
        if totals[role] < ROLE_MIN_S:
            out["incomplete"].append(_note(f"speaker {role}: {totals[role]:.2f} s {ROLE_SHORT_TAIL}"))
    if out["incomplete"]:
        return out

    ref_by_role, ref_problem = _reference_by_role(references, roles)
    if ref_problem:
        out["incomplete"].append(_note(ref_problem))
        return out
    try:
        x, sr = read_mono(wav_path)
    except BadWav as exc:
        out["incomplete"].append(_note(f"unreadable audio: {exc}"))
        return out
    ref_audio: dict[int, tuple[np.ndarray, int]] = {}
    for role, ref in (ref_by_role or {}).items():
        try:
            ref_x, ref_sr = read_mono(ref.get("audio_path") or "")
        except BadWav as exc:
            out["incomplete"].append(_note(f"reference for speaker {role} is missing or unreadable: {exc}"))
            return out
        if ref_x.size == 0:
            out["incomplete"].append(_note(f"reference for speaker {role} has no samples"))
            return out
        ref_audio[role] = (ref_x, ref_sr)

    probes = _probes(spans, roles)
    judged = {i for probe in probes for i in probe["idx"]}
    scores: dict = {
        "spk_n_segments": float(len(spans)),
        "spk_n_evaluated": float(sum(1 for span in spans if span.speech_s >= MIN_SEGMENT_S)),
        "spk_n_too_short": float(sum(1 for span in spans if span.speech_s < MIN_SEGMENT_S)),
        "spk_n_grouped": float(sum(len(probe["idx"]) for probe in probes if probe["kind"] == "grouped")),
        "spk_n_short_unjudged": float(
            sum(1 for i, span in enumerate(spans) if span.speech_s < MIN_SEGMENT_S and i not in judged)
        ),
        "spk_n_probes": float(len(probes)),
        "spk_n_margin_only": float(sum(1 for probe in probes if not probe["full"])),
    }
    out["scores"] = scores

    cache: dict[tuple[int, ...], np.ndarray] = {}

    def embed_of(idx: list[int]) -> np.ndarray:
        key = tuple(idx)
        if key not in cache:
            pieces = []
            for i in idx:
                a, b = sample_range(spans[i].start_s, spans[i].end_s, sr, x.size)
                pieces.append(x[a:b])
            cache[key] = embedder.embed(pieces[0] if len(pieces) == 1 else np.concatenate(pieces), sr)
        return cache[key]

    try:
        probe_emb = [embed_of(probe["idx"]) for probe in probes]
        unit_emb = {role: embed_of([i for i, span in enumerate(spans) if span.role == role]) for role in roles}
        ref_emb = {role: embedder.embed(ref_x, ref_sr) for role, (ref_x, ref_sr) in ref_audio.items()}
    except SpeakerUnavailable as exc:
        out["incomplete"].append(_note(f"model unavailable: {exc}"))
        out["scores"] = {}
        return out
    except Exception as exc:  # 单条的推理出错：只这一条记为不完整（fail closed），下次续跑重试
        if fatal_device_errors and is_device_error(exc):  # 设备出错（cuda）不是这条音频的问题：整轮停下，不记成 detector error
            raise DeviceFailure(describe_error(exc)) from exc
        out["incomplete"].append(_note(f"detector error: {type(exc).__name__}: {exc}"))
        out["scores"] = {}
        return out

    full = [k for k, probe in enumerate(probes) if probe["full"]]
    within, cross = [], []
    for a_pos, k in enumerate(full):
        for m in full[a_pos + 1 :]:
            value = cosine(probe_emb[k], probe_emb[m])
            (within if probes[k]["role"] == probes[m]["role"] else cross).append(value)
    if cross:
        scores["spk_cross_mean"] = _mean(cross)
    if within:
        scores["spk_within_mean"] = _mean(within)
    if cross and within:
        scores["spk_gap"] = scores["spk_within_mean"] - scores["spk_cross_mean"]

    status: dict[int, str] = {}
    for probe in probes:
        for i in probe["idx"]:
            status[i] = "evaluated" if probe["kind"] == "segment" else "grouped"
    rows = [_segment_row(span, status.get(i, "too_short")) for i, span in enumerate(spans)]
    out["segments"] = rows

    def margin_of(emb: np.ndarray, role: int) -> tuple[float, dict]:
        sims = {r: cosine(emb, ref_emb[r]) for r in roles}
        other = max(sims[r] for r in roles if r != role)
        return other - sims[role], sims

    if ref_by_role is None:
        out["not_evaluated"].append(
            _note("no reference audio: segment-vs-reference attribution not run", CHECK_ATTRIBUTION)
        )
        if "spk_cross_mean" not in scores:  # 没有参考、也没有一对完整探针：speaker_mix 一项都判不了，不能悄悄放行
            out["not_evaluated"].append(_note("no full segment pair and no reference: speaker_mix not evaluated"))
        return out

    for k, probe in enumerate(probes):
        margin, sims = margin_of(probe_emb[k], probe["role"])
        probe.update(margin=margin, own=sims[probe["role"]])
        for i in probe["idx"]:
            rows[i].update(
                sim_by_role={str(r): sims[r] for r in roles},
                assigned_role=max(roles, key=lambda r: sims[r]),
                correct=bool(margin < 0),
                margin=margin,
                own_sim=sims[probe["role"]],
            )
    margins = [probe["margin"] for probe in probes]
    scores.update(
        spk_seg_n=float(len(probes)),
        spk_seg_correct=float(sum(1 for margin in margins if margin < 0)),
        spk_seg_margin=float(max(margins)),
        spk_own_sim_mean=float(_mean([probe["own"] for probe in probes])),
    )

    unit_rows = []
    for role in roles:
        margin, sims = margin_of(unit_emb[role], role)
        unit_rows.append(
            {
                "role": role,
                "n_segments": sum(1 for span in spans if span.role == role),
                "sim_by_role": {str(r): sims[r] for r in roles},
                "assigned_role": max(roles, key=lambda r: sims[r]),
                "correct": bool(margin < 0),
                "margin": margin,
                "own_sim": sims[role],
            }
        )
    out["units"] = unit_rows
    scores.update(
        spk_units_n=float(len(unit_rows)),
        spk_units_correct=float(sum(1 for row in unit_rows if row["correct"])),
        spk_unit_own_sim_mean=float(_mean([row["own_sim"] for row in unit_rows])),
    )
    return out


def role_count(text: str) -> int | None:
    """目标文字里的角色数；标签结构不合法时为 None（两项说话人检查都记为不完整）。"""
    segments, problem = parse_target(text or "")
    return None if problem else len({segment.role for segment in segments})


def _segment_row(span: Span, status: str) -> dict:
    return {
        "role": span.role,
        "status": status,
        "start_s": span.start_s,
        "end_s": span.end_s,
        "speech_s": span.speech_s,
        "chars": span.n_chars,
        "matched": span.n_match,
    }

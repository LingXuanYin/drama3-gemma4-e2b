"""能力表：教师｜学生｜差值｜门槛｜是否过，markdown 和同内容的 json。只读，不打分。

  python -m d3eval.table [--voice 名字=教师目录,学生目录]... [--multi 教师目录,学生目录] \
      [--edit 教师目录,学生目录,地板目录]... [--multi-groups JSON] [--test-hard-margin N] [--md 文件] [--json 文件]

只认当前的分数：cer、sim、utmos 用 score.py 的 _plan 和 _current_values（指纹和 SCORING_VERSION 相符、能打分）；
badcase.jsonl 的行用 badcase 的 _relabel_mismatch（输入指纹和 analyzer 版本都对得上）；edit.jsonl 的行要求最新结果 ok、
新版 wav 在盘上，记的上一版和新版 wav 指纹和盘上的文件相符。不当前的分数等于没有这个值。
能力按请求的 meta.ability 分（缺省算声音克隆）：声音克隆 voice_cloning，多角色 multi_speaker，续写编辑 continuation_edit。

先核对同一批，不一致就列出位置、退出码 1、不出表：两边的 id 集合一样；每条的 dataset、文字、参考音频（路径和文字）、
采样设置一样；续写编辑还要学生的 previous_takes 和教师的一样，地板的请求里没有 previous_takes，地板的 run.json model_tag
和教师的一样。

判定：每个指标以教师有值的 id 为一组，学生缺值的按最差值补（CER 100%，SIM 和各角色 SIM 0，UTMOS 1.0，窗口 CER 100%，
一致性按地板）。交集（两边都有值）的结果不过就不过；交集过、补最差后也过才过；交集过、补后不过判不了（学生缺 N 条）。
- 声音克隆：CER 学生 ≤ 教师 + 0.7 pp；SIM ≥ 教师 − 0.03；UTMOS ≥ 教师 − 0.1。
- test-hard（请求的 meta.dataset 全是 test-hard，与 --voice 的名字无关）：CER 那一行换成两项。失败 = 撞长度上限
  （finish_reason 为 length），或 CER > 50%（含空音频）。① 失败条数学生 − 教师 ≤ --test-hard-margin；没给余量就判不了（余量未定），
  数字照样打出来。② 两边都没失败的条目按条配对，学生 − 教师的 CER 均值 ≤ +0.7 pp。SIM、UTMOS 照常。
- 多角色：CER 照 test-hard 换成两项（① 失败条数学生 − 教师 ≤ MULTI_FAIL_MARGIN；② 两边都没失败的题配对 ≤ +0.7 pp），另列整段 CER 均值只展示。题数不是 MARGIN_ITEMS 时，用到写死余量的两行判不了。
  主判据是角色归属正确率（每题 spk_units_correct / spk_units_n，逐题平均）≥ 教师 −
  ATTR_MARGIN_PP（百分点，spec 第 42 条）。各角色对自己参考的 SIM（badcase 的 spk_unit_own_sim_mean
  逐题平均）≥ 教师 × 0.9 并列判。只展示不判：speaker_mix 标签比例、spk_cross_mean 均值；给了 --multi-groups 时归属率和
  自参考 SIM 再按组各列一行。
- 续写编辑：整段 CER 和改动处窗口 CER 都 ≤ 教师 + 0.7 pp。一致性 (学生 − 地板) / (教师 − 地板) ≥ 0.9，只在带参考的条目上判；
  教师 − 地板 < 0.02 判不了。地板缺值的条目三边都去掉，表里写出条数；去掉的超过教师有值条数的 10% 判不了。
  无参考的条目另列一行，只展示三边的均值。
- point tag：待 05。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from d3eval import score
from d3eval.badcase.cli import NO_FINISH_REASON_BACKENDS, _relabel_mismatch
from d3eval.badcase.core import SPEAKER_OFF
from d3eval.runfiles import RunDir, read_jsonl
from d3eval.speaker.analysis import ROLE_SHORT_TAIL

# badcase 里说话人检查给不出值的正常原因（speaker/analysis.py、speaker/segments.py 的原话）
UNJUDGEABLE_STARTS = ("alignment too poor in segment", "boundary between segments")
UNJUDGEABLE_PART = "not found in the ASR text"
EPS = 1e-9  # 比较时的浮点余量：刚好过线（如 0.027 × 100 − 2.0 = 0.7000000000000006）不能判不过
CER_MARGIN_PP = 0.7
SIM_MARGIN = 0.03
UTMOS_MARGIN = 0.1
OWN_SIM_RATIO = 0.9
# 多角色主判据的余量（百分点）：学生角色归属率 ≥ 教师 − 它。eval04 的 212 条多角色题上用教师两个种子实测后写死
# （量法和实测值见 spec 第 42 条）。只在这套题上量过，换题集要重量。设成 None 时这一行判不了。
ATTR_MARGIN_PP: float | None = 3.8
# 多角色失败条数的余量：学生失败数 − 教师失败数 ≤ 它。同样只在 eval04 的 212 条上定（spec 第 42 条）。
MULTI_FAIL_MARGIN = 6
# 上面两个余量是在多少条的整套上定的。题数不同时（比如只跑子集），用到它们的两行判不了。
MARGIN_ITEMS = 212
ATTR_NAME = "角色归属正确率 (%)"
CONSISTENCY_RATIO = 0.9
CONSISTENCY_MIN_GAP = 0.02
DROP_SHARE = 0.10  # 地板缺值的条目超过教师有值条数的这个比例，一致性判不了
FAIL_CER_PCT = 50.0  # test-hard：CER 超过这个百分数算失败（空音频的 CER 是 100，也算失败）
WORST = {"cer": 100.0, "sim": 0.0, "utmos": 1.0, "own": 0.0, "window": 100.0, "attr": 0.0}  # 一致性不在这里：学生缺的按地板补

VOICE, MULTI, EDIT, TEST_HARD = "voice_cloning", "multi_speaker", "continuation_edit", "test-hard"
SIDE_NAMES = {"teacher": "教师", "student": "学生", "floor": "地板"}
CONSISTENCY_NAME = "一致性 mfcc_sim（三边，带参考）"
CONSISTENCY_DISPLAY = "一致性 mfcc_sim（无参考，只展示）"
FAIL_NAME = "失败条数（撞长度上限或 CER > 50%）"
PAIRED_NAME = "配对 CER（两边都没失败的条目）"
SIG_FIELDS = ("text", "cer_text", "original_text", "edited_text", "dataset", "references", "sampling")
MAX_PRINTED_PROBLEMS = 30


class BatchMismatch(Exception):
    """两边不是同一批。problems 是每一处的说明。"""

    def __init__(self, problems: list[str]):
        super().__init__(f"{len(problems)} mismatch(es)")
        self.problems = problems


# ---------------------------------------------------------------- 读
def _latest(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        latest[row["id"]] = row
    return latest


def _number(row: dict | None, key: str) -> float | None:
    value = None if row is None else row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _ability(req: dict) -> str:
    return (req.get("meta") or {}).get("ability") or VOICE


def _speaker_run_failed(row: dict) -> bool:
    """当前的 badcase 行里，说话人检查是不是没跑成。给不出值的正常原因只认白名单（某个角色语音太短、
    切段对不上）；别的 incomplete 原因（检测器出错、模型或 ASR 缺失、参考读不了……）、没开 --speaker、
    音频读不了都算没跑成。"""
    if row.get("status") not in ("analyzed", "incomplete"):
        return True
    if any(item.get("check") == "speaker" and item.get("reason") == SPEAKER_OFF
           for item in row.get("not_evaluated") or []):
        return True
    for item in row.get("incomplete") or []:
        reason = str(item.get("reason", ""))
        if item.get("check") == "wav":
            return True
        if item.get("check") == "speaker" and not (
            reason.endswith(ROLE_SHORT_TAIL) or reason.startswith(UNJUDGEABLE_STARTS) or UNJUDGEABLE_PART in reason
        ):
            return True
    return False


def _speaker_ran(row: dict) -> bool:
    """同 speaker 的 cli：状态是 analyzed 或 incomplete，且 speaker 检查没有标成未评或不完整。"""
    return row.get("status") in ("analyzed", "incomplete") and not any(
        item.get("check") == "speaker" for item in [*(row.get("not_evaluated") or []), *(row.get("incomplete") or [])]
    )


def _badcase_side(rd: RunDir, ids: list[str], results: dict[str, dict], cer_rows: dict[str, dict],
                  run_json: dict) -> dict:
    """多角色的 badcase 分数，只取当前的行（最新结果 ok、wav 在盘上、输入指纹对得上）。"""
    rows = _latest(rd.scores_dir / "badcase.jsonl")
    finish_reported = run_json.get("backend") not in NO_FINISH_REASON_BACKENDS
    own, attr, mix, cross, unscored = {}, {}, {}, {}, []
    for i in ids:
        row, result = rows.get(i), results.get(i)
        if result is None or result.get("status") != "ok":
            continue
        path = rd.path / Path(result.get("wav") or rd.wav_relpath(i)).as_posix()
        if row is None or not path.is_file() or _relabel_mismatch(
                row, path, result.get("finish_reason"), finish_reported, cer_rows.get(i)) or _speaker_run_failed(row):
            unscored.append(i)  # 生成成功，但没有当前的 badcase 行，或行里的说话人检查没跑成
            continue
        if not _speaker_ran(row):
            continue
        scores = row.get("scores") or {}
        mix[i] = any(item.get("name") == "speaker_mix" for item in (row.get("labels") or []))
        if (v := _number(scores, "spk_unit_own_sim_mean")) is not None:
            own[i] = v
        if "spk_units_n" in scores:
            attr[i] = (int(scores.get("spk_units_correct", 0)), int(scores["spk_units_n"]))
        if (v := _number(scores, "spk_cross_mean")) is not None:
            cross[i] = v
    failed = [i for i in ids if (results.get(i) or {}).get("status") != "ok"]
    return {"own": own, "attr": attr, "mix": mix, "cross": cross, "unscored": unscored, "failed": failed}


def _edit_current(rd: RunDir, result: dict | None, row: dict | None, prev: Path | None) -> bool:
    """edit.jsonl 的行当前：最新结果 ok、新版 wav 在盘上，记的上一版和新版指纹和盘上的文件相符。"""
    if row is None or prev is None or result is None or result.get("status") != "ok" or not result.get("wav"):
        return False
    new = rd.path / result["wav"]
    if not new.is_file() or not prev.is_file():
        return False
    return row.get("new_wav") == score._fingerprint(new, {}) and row.get("prev_wav") == score._fingerprint(prev, {})


def _edit_values(rd: RunDir, ids: list[str], results: dict[str, dict], prev: dict[str, Path]) -> tuple[dict, dict]:
    rows = _latest(rd.scores_dir / "edit.jsonl")
    window, mfcc = {}, {}
    for i in ids:
        row = rows.get(i)
        if not _edit_current(rd, results.get(i), row, prev.get(i)):
            continue
        if (v := _number(row, "window_cer")) is not None:
            window[i] = 100 * v
        if (v := _number(row, "mfcc_sim")) is not None:
            mfcc[i] = v
    return window, mfcc


def _side(run: Path, ability: str, prev: dict[str, Path] | None = None) -> dict:
    """一边的数据：只取能力 ability 的 id，分数只留当前的。prev 是编辑的上一版音频（id → 路径）；缺省取自本目录的请求。"""
    rd = RunDir(run)
    run_json = rd.read_run() or {}
    requests, items, _ = score._plan(rd)
    mine = [r for r in requests if _ability(r) == ability]
    ids = [r["id"] for r in mine]
    results = rd.latest_results()
    current = {m: score._current_values(rd, items, m) for m in ("cer", "sim", "utmos")}
    values = {
        "cer": {i: 100 * current["cer"][i] for i in ids if i in current["cer"]},
        "sim": {i: current["sim"][i] for i in ids if i in current["sim"]},
        "utmos": {i: current["utmos"][i] for i in ids if i in current["utmos"]},
    }
    own_prev = {r["id"]: Path(r["previous_takes"][0]["audio_path"]) for r in mine if r.get("previous_takes")}
    prev = own_prev if prev is None else prev
    badcase = _badcase_side(rd, ids, results, _latest(rd.scores_dir / "cer.jsonl"), run_json)
    values["own"] = badcase.pop("own")
    if ability == EDIT:
        values["window"], values["mfcc"] = _edit_values(rd, ids, results, prev)
    return {
        "dir": str(run),
        "backend": run_json.get("backend"),
        "model_tag": run_json.get("model_tag"),
        "requests": {r["id"]: r for r in mine},
        "ids": ids,
        "total": len(ids),
        "finish": {i: results[i].get("finish_reason") for i in ids if i in results},
        "values": values,
        "prev": prev,
        **badcase,
    }


def _is_test_hard(side: dict) -> bool:
    datasets = {(side["requests"][i].get("meta") or {}).get("dataset") for i in side["ids"]}
    return datasets == {TEST_HARD}


def _side_info(side: dict) -> dict:
    return {"dir": side["dir"], "backend": side["backend"], "model_tag": side["model_tag"]}


# ---------------------------------------------------------------- 核对同一批
def _signature(req: dict) -> dict:
    meta = req.get("meta") or {}
    return {
        "text": req.get("text"),
        "cer_text": meta.get("cer_text"),
        "original_text": meta.get("original_text"),
        "edited_text": meta.get("edited_text"),
        "dataset": meta.get("dataset"),
        "references": [[r.get("audio_path"), r.get("text")] for r in req.get("references") or []],
        "sampling": req.get("sampling"),
    }


def _ids_text(ids: list[str]) -> str:
    if not ids:
        return "无"
    shown = ", ".join(ids[:5])
    return shown if len(ids) <= 5 else f"{shown} 等 {len(ids)} 个"


def _batch_problems(name: str, sides: dict[str, dict], *, edit: bool) -> list[str]:
    teacher = sides["teacher"]
    problems: list[str] = []
    for role, side in sides.items():
        if role == "teacher":
            continue
        label = SIDE_NAMES[role]
        only_teacher = sorted(set(teacher["ids"]) - set(side["ids"]))
        only_side = sorted(set(side["ids"]) - set(teacher["ids"]))
        if only_teacher or only_side:
            problems.append(f"{name}: {label}的 id 和教师不同；教师有、{label}没有：{_ids_text(only_teacher)}；"
                            f"{label}有、教师没有：{_ids_text(only_side)}")
            continue
        for i in teacher["ids"]:
            t_req, s_req = teacher["requests"][i], side["requests"][i]
            t_sig, s_sig = _signature(t_req), _signature(s_req)
            differ = [f for f in SIG_FIELDS if t_sig[f] != s_sig[f]]
            if differ:
                problems.append(f"{name}: id {i} 的 {', '.join(differ)} 与教师不同（{label}）")
            if edit and role == "student" and (t_req.get("previous_takes") or []) != (s_req.get("previous_takes") or []):
                problems.append(f"{name}: id {i} 的 previous_takes 与教师不同（学生）")
        if edit and role == "floor":
            for i in side["ids"]:
                if side["requests"][i].get("previous_takes"):
                    problems.append(f"{name}: id {i} 地板的请求里有 previous_takes")
            if side["model_tag"] != teacher["model_tag"]:
                problems.append(f"{name}: 地板的 run.json model_tag（{side['model_tag']}）"
                                f"和教师（{teacher['model_tag']}）不同")
    return problems


# ---------------------------------------------------------------- 判
def _mean(values: dict[str, float], ids: list[str]) -> float:
    return sum(values[i] for i in ids) / len(ids)


def _row(metric: str, kind: str, threshold: str, digits: int, *, percent: bool = False, valid: dict) -> dict:
    """valid 是 {边: (有值条数, 总数)}。"""
    return {
        "metric": metric,
        "kind": kind,
        "threshold": threshold,
        "digits": digits,
        "percent": percent,
        "teacher": None,
        "student": None,
        "floor": None,
        "diff": None,
        "ratio": None,
        "filled": None,
        "missing": 0,
        "dropped": 0,
        "verdict": "判不了",
        "pass": None,
        "reason": None,
        "detail": None,
        "valid": {name: [n, total] for name, (n, total) in valid.items()},
    }


def _fmt(value: float | None, digits: int, *, signed: bool = False, percent: bool = False) -> str:
    if value is None:
        return "—"
    if percent:
        return f"{100 * value:.{digits}f}%"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _teacher_short(row: dict, have: int, total: int) -> bool:
    """教师缺值超过一成（打分中断、--limit、生成失败）：比的就不是这一批了，这一行不判。"""
    if have and total - have > DROP_SHARE * total + EPS:
        row["reason"] = f"教师缺 {total - have}/{total} 条，超过一成"
        return True
    return False


def _pair(metric: str, threshold: str, digits: int, teacher: tuple, student: tuple, passes, worst,
          *, percent: bool = False, teacher_gate: bool = True) -> dict:
    """teacher、student 是 (值表 {id: 值}, 这一边的总条数)。教师有值的 id 为一组；学生缺的按 worst 补。"""
    t_vals, t_total = teacher
    s_vals, s_total = student
    group = sorted(t_vals)
    common = [i for i in group if i in s_vals]
    row = _row(metric, "pair", threshold, digits, percent=percent,
               valid={"teacher": (len(group), t_total), "student": (len(common), s_total)})
    row["missing"] = len(group) - len(common)
    if teacher_gate and _teacher_short(row, len(group), t_total):
        return row
    if not common:
        row["reason"] = f"没有一条两边都有值，学生缺 {row['missing']} 条" if group else "教师没有一条有值"
        return row
    t, s = _mean(t_vals, common), _mean(s_vals, common)
    row.update(teacher=t, student=s, diff=s - t)
    ft = fs = None
    if row["missing"]:
        ft = _mean(t_vals, group)
        fs = _mean({i: s_vals.get(i, worst) for i in group}, group)
        row["filled"] = {"teacher": ft, "student": fs, "diff": fs - ft}
        row["detail"] = (f"交集学生 {_fmt(s, digits, percent=percent)}，"
                         f"补最差后学生 {_fmt(fs, digits, percent=percent)}")
    if not passes(t, s):
        row.update(verdict="不过", **{"pass": False})
    elif not row["missing"] or passes(ft, fs):
        row.update(verdict="过", **{"pass": True})
    else:
        row["reason"] = f"学生缺 {row['missing']} 条"
    return row


def _failed(side: dict, i: str) -> bool:
    cer = side["values"]["cer"].get(i)
    return side["finish"].get(i) == "length" or (cer is not None and cer > FAIL_CER_PCT + EPS)


def _failcount(teacher: dict, student: dict, margin: int | None) -> dict:
    """test-hard 和多角色的 ①：同一批条目上，学生失败数 − 教师失败数 ≤ 余量。判过还要在全部条目上也过：
    学生缺 CER 的补成失败，教师缺 CER 的当教师没失败（撞长度上限的照算）。"""
    t_vals, s_vals = teacher["values"]["cer"], student["values"]["cer"]
    group = sorted(t_vals)
    common = [i for i in group if i in s_vals]
    threshold = "学生−教师 ≤ 余量" if margin is None else f"学生−教师 ≤ {margin}"
    row = _row(FAIL_NAME, "failcount", threshold, 0,
               valid={"teacher": (len(group), teacher["total"]), "student": (len(common), student["total"])})
    row["missing"] = len(group) - len(common)
    if not group:
        row["reason"] = "没有教师有值的条目"
        return row
    if _teacher_short(row, len(group), teacher["total"]):
        return row
    teacher_missing = teacher["total"] - len(group)
    gaps = [text for n, text in ((row["missing"], f"学生缺 {row['missing']} 条"),
                                 (teacher_missing, f"教师缺 {teacher_missing} 条")) if n]
    t_n = sum(1 for i in common if _failed(teacher, i))
    s_n = sum(1 for i in common if _failed(student, i))
    t_full = sum(1 for i in teacher["ids"] if _failed(teacher, i))
    s_full = sum(1 for i in teacher["ids"] if i not in s_vals or _failed(student, i))
    inter_diff, full_diff = s_n - t_n, s_full - t_full
    row.update(teacher=t_n, student=s_n, diff=inter_diff)
    numbers = f"交集 学生 {s_n} − 教师 {t_n} = {inter_diff:+d}，补失败后 {s_full} − {t_full} = {full_diff:+d}"
    if gaps:
        row["filled"] = {"teacher": t_full, "student": s_full, "diff": full_diff}
    if margin is None:
        row["reason"] = "余量未定"
        row["detail"] = "".join(f"{gap}；" for gap in gaps) + numbers
        return row
    if gaps:
        row["detail"] = numbers
    if inter_diff > margin + EPS:
        row.update(verdict="不过", **{"pass": False})
    elif not gaps or full_diff <= margin + EPS:
        row.update(verdict="过", **{"pass": True})
    else:
        row["reason"] = "，".join(gaps)
    return row


def _paired(teacher: dict, student: dict) -> dict:
    """test-hard 和多角色的 ②：两边都没失败的条目按条配对，学生 − 教师的 CER 均值 ≤ +0.7 pp。"""
    t_vals, s_vals = teacher["values"]["cer"], student["values"]["cer"]
    group = sorted(t_vals)
    common = [i for i in group if i in s_vals]
    paired = [i for i in common if not _failed(teacher, i) and not _failed(student, i)]
    row = _row(PAIRED_NAME, "pair", "≤ 教师+0.7 pp（学生−教师）", 2,
               valid={"teacher": (len(group), teacher["total"]), "student": (len(common), student["total"])})
    row["missing"] = len(group) - len(common)
    if _teacher_short(row, len(group), teacher["total"]):
        return row
    if not paired:
        row["reason"] = "没有两边都没失败的条目"
        return row
    t, s = _mean(t_vals, paired), _mean(s_vals, paired)
    row.update(teacher=t, student=s, diff=s - t, detail=f"配对 {len(paired)} 条")
    ok = (s - t) <= CER_MARGIN_PP + EPS
    row.update(verdict="过" if ok else "不过", **{"pass": ok})
    return row


def _consistency(teacher: dict, student: dict, floor: dict, total: int) -> dict:
    """带参考的条目上的一致性。teacher、student、floor 是 {id: mfcc_sim}，total 是带参考的条数。"""
    group = [i for i in sorted(teacher) if i in floor]  # 地板缺值的，三边都去掉
    dropped = len(teacher) - len(group)
    common = [i for i in group if i in student]
    row = _row(CONSISTENCY_NAME, "consistency", "比例 ≥ 0.9", 3,
               valid={"teacher": (len(teacher), total), "student": (len(common), total), "floor": (len(group), total)})
    row.update(dropped=dropped, missing=len(group) - len(common))
    if _teacher_short(row, len(teacher), total):
        return row
    if dropped > DROP_SHARE * len(teacher) + EPS:
        row["reason"] = f"地板缺 {dropped} 条，超过教师有值条数的 10%"
        return row
    if not common:
        row["reason"] = f"没有一条三边都有值，学生缺 {row['missing']} 条" if group else "教师没有一条有值"
        return row
    t, s, f = _mean(teacher, common), _mean(student, common), _mean(floor, common)
    row.update(teacher=t, student=s, floor=f, diff=s - t)
    gap = t - f
    if gap < CONSISTENCY_MIN_GAP - EPS:
        row["reason"] = f"teacher − floor = {gap:.3f} < {CONSISTENCY_MIN_GAP}"
        return row
    ratio = (s - f) / gap
    row["ratio"] = ratio
    ratio_f = None
    if row["missing"]:
        tf, ff = _mean(teacher, group), _mean(floor, group)
        sf = _mean({i: student.get(i, floor[i]) for i in group}, group)  # 学生缺的按地板补：增益为 0
        gap_f = tf - ff
        if gap_f >= CONSISTENCY_MIN_GAP - EPS:
            ratio_f = (sf - ff) / gap_f
            row["detail"] = f"交集比例 {ratio:.2f}，补地板后比例 {ratio_f:.2f}"
        else:
            row["detail"] = f"补地板后 teacher − floor = {gap_f:.3f} < {CONSISTENCY_MIN_GAP}"
        row["filled"] = {"teacher": tf, "student": sf, "floor": ff, "ratio": ratio_f}
    if ratio < CONSISTENCY_RATIO - EPS:
        row.update(verdict="不过", **{"pass": False})
    elif not row["missing"] or (ratio_f is not None and ratio_f >= CONSISTENCY_RATIO - EPS):
        row.update(verdict="过", **{"pass": True})
    else:
        row["reason"] = f"学生缺 {row['missing']} 条"
    return row


def _display(metric: str, digits: int, values: dict[str, tuple], *, percent: bool = False) -> dict:
    """只展示不判。values：{边: (值或 None, 有值条数, 总数)}。"""
    row = _row(metric, "display", "—", digits, percent=percent,
               valid={role: (n, total) for role, (_, n, total) in values.items()})
    for role, (value, _n, _total) in values.items():
        row[role] = value
    row["verdict"] = "只展示"
    return row


def _display_consistency(teacher: dict, student: dict, floor: dict, total: int) -> dict:
    """无参考的条目：三边在同一批 id 上的原始均值，只展示。"""
    common = [i for i in sorted(teacher) if i in student and i in floor]
    values = {}
    for role, vals in (("teacher", teacher), ("student", student), ("floor", floor)):
        n = sum(1 for i in teacher if i in vals)
        values[role] = (_mean(vals, common) if common else None, n, total)
    return _display(CONSISTENCY_DISPLAY, 3, values)


def _point_tag() -> dict:
    row = _row("point tag", "point", "—", 0, valid={})
    row.update(verdict="待 05")
    return row


def _mix_ratio(side: dict) -> tuple:
    return (sum(side["mix"].values()) / len(side["mix"]) if side["mix"] else None, len(side["mix"]), side["total"])


def _cer_mean(side: dict) -> tuple:
    values = list(side["values"]["cer"].values())
    return (sum(values) / len(values) if values else None, len(values), side["total"])


def _cross_mean(side: dict) -> tuple:
    values = list(side["cross"].values())
    return (sum(values) / len(values) if values else None, len(values), side["total"])


# ---------------------------------------------------------------- 组装
def _pick(side: dict, key: str) -> tuple[dict, int]:
    return side["values"][key], side["total"]


def _cer_passes(a: float, b: float) -> bool:
    return b <= a + CER_MARGIN_PP + EPS


def _voice_rows(teacher: dict, student: dict, hard: bool, margin: int | None) -> list[dict]:
    rows = []
    if hard:
        rows += [_failcount(teacher, student, margin), _paired(teacher, student)]
    else:
        rows.append(_pair("CER (%)", "≤ 教师+0.7 pp", 2, _pick(teacher, "cer"), _pick(student, "cer"),
                          _cer_passes, WORST["cer"]))
    referenced = [i for i in teacher["ids"] if teacher["requests"][i].get("references")]

    def with_reference(side: dict) -> tuple[dict, int]:  # 没有参考的条目本来就没有 SIM，不算缺值
        return {i: side["values"]["sim"][i] for i in referenced if i in side["values"]["sim"]}, len(referenced)

    rows += [
        _pair("SIM", "≥ 教师−0.03", 3, with_reference(teacher), with_reference(student),
              lambda a, b: b >= a - SIM_MARGIN - EPS, WORST["sim"]),
        _pair("UTMOS", "≥ 教师−0.1", 3, _pick(teacher, "utmos"), _pick(student, "utmos"),
              lambda a, b: b >= a - UTMOS_MARGIN - EPS, WORST["utmos"]),
    ]
    return rows


def _attr_values(side: dict) -> dict:
    """每题归对的角色占比（百分数）。"""
    return {i: 100.0 * correct / n for i, (correct, n) in side["attr"].items() if n}


def _group_rows(teacher: dict, student: dict, groups: dict[str, str]) -> list[dict]:
    """按分组并列展示归属率和自参考 SIM（两边都有值的题上的均值），不判。"""
    rows = []
    values = ((ATTR_NAME, 1, _attr_values(teacher), _attr_values(student)),
              ("各角色对自己参考的 SIM", 3, teacher["values"]["own"], student["values"]["own"]))
    for metric, digits, t_vals, s_vals in values:
        for label in sorted(set(groups.values())):
            ids = [i for i in teacher["ids"] if groups.get(i) == label]
            common = [i for i in ids if i in t_vals and i in s_vals]
            rows.append(_display(f"{metric}［{label}］", digits, {
                role: (_mean(vals, common) if common else None, sum(i in vals for i in ids), len(ids))
                for role, vals in (("teacher", t_vals), ("student", s_vals))}))
    return rows


def _multi_rows(teacher: dict, student: dict, attr_margin: float | None, groups: dict[str, str] | None,
                written: bool = True) -> list[dict]:
    """written：归属率余量用的是写死的那个（调用方自己给余量时，题数由调用方负责）。"""
    # 说话人检查常给不出值（切段对不上），套不了"缺一成就不判"；要求的是教师每条生成成功的结果都跑过 badcase
    own = _pair("各角色对自己参考的 SIM", "≥ 教师×0.9", 3, _pick(teacher, "own"), _pick(student, "own"),
                lambda a, b: b >= OWN_SIM_RATIO * a - EPS, WORST["own"], teacher_gate=False)
    threshold = "≥ 教师−余量" if attr_margin is None else f"≥ 教师−{attr_margin:g} pp"
    attr = _pair(ATTR_NAME, threshold, 1, (_attr_values(teacher), teacher["total"]),
                 (_attr_values(student), student["total"]),
                 lambda a, b: attr_margin is None or b >= a - attr_margin - EPS, WORST["attr"], teacher_gate=False)
    if attr_margin is None and attr["teacher"] is not None:
        attr.update(verdict="判不了", reason="余量未定", **{"pass": None})
    blocked = None
    if len(teacher["failed"]) > DROP_SHARE * teacher["total"] + EPS:
        blocked = f"教师有 {len(teacher['failed'])}/{teacher['total']} 条没生成成功，超过一成"
    elif teacher["unscored"]:
        blocked = (f"教师有 {len(teacher['unscored'])} 条生成成功但说话人检查没跑成"
                   "（没有当前的 badcase 行、没开 --speaker 或检测器出错）")
    if blocked:
        for row in (attr, own):
            row.update(verdict="判不了", reason=blocked, detail=None, **{"pass": None})
    fail = _failcount(teacher, student, MULTI_FAIL_MARGIN)
    if teacher["total"] != MARGIN_ITEMS:
        why = f"余量是在 {MARGIN_ITEMS} 条的整套上定的，这次 {teacher['total']} 条，只看数字"
        for row in (fail, *((attr,) if written and attr_margin is not None and not blocked else ())):
            row.update(verdict="判不了", reason=why, **{"pass": None})
    return [
        fail,
        _paired(teacher, student),
        attr,
        own,
        # 失败条目错得多重不进上面两项 CER，整段均值留给人看
        _display("整段 CER 均值（只展示）", 2, {role: _cer_mean(side) for role, side in
                                             (("teacher", teacher), ("student", student))}),
        _display("speaker_mix 标签比例（只展示）", 1,
                 {"teacher": _mix_ratio(teacher), "student": _mix_ratio(student)}, percent=True),
        _display("spk_cross_mean 均值（只展示）", 3,
                 {"teacher": _cross_mean(teacher), "student": _cross_mean(student)}),
        *(_group_rows(teacher, student, groups) if groups else []),
    ]


def _edit_rows(teacher: dict, student: dict, floor: dict) -> list[dict]:
    referenced = [i for i in teacher["ids"] if teacher["requests"][i].get("references")]
    referenced_set = set(referenced)
    unreferenced = [i for i in teacher["ids"] if i not in referenced_set]

    def keep(side: dict, key: str, ids: list[str]) -> dict:
        return {i: side["values"][key][i] for i in ids if i in side["values"][key]}

    return [
        _pair("整段 CER (%)", "≤ 教师+0.7 pp", 2, _pick(teacher, "cer"), _pick(student, "cer"), _cer_passes,
              WORST["cer"]),
        _pair("改动处窗口 CER (%)", "≤ 教师+0.7 pp", 2, _pick(teacher, "window"), _pick(student, "window"),
              _cer_passes, WORST["window"]),
        _consistency(keep(teacher, "mfcc", referenced), keep(student, "mfcc", referenced),
                     keep(floor, "mfcc", referenced), len(referenced)),
        _display_consistency(keep(teacher, "mfcc", unreferenced), keep(student, "mfcc", unreferenced),
                             keep(floor, "mfcc", unreferenced), len(unreferenced)),
    ]


def _section(name: str, sides: dict[str, dict], rows: list[dict]) -> dict:
    return {"name": name, "sides": {role: _side_info(side) for role, side in sides.items()}, "rows": rows}


def build(*, voices=(), multi=None, edits=(), test_hard_margin: int | None = None,
          attr_margin: float | None = None, multi_groups: dict[str, str] | None = None) -> dict:
    """voices: [(名字, 教师目录, 学生目录)]；multi: (教师目录, 学生目录) 或 None；edits: [(教师, 学生, 地板)]。
    两边不是同一批时抛 BatchMismatch，不出表。"""
    sections, problems = [], []
    for name, teacher_dir, student_dir in voices:
        t, s = _side(Path(teacher_dir), VOICE), _side(Path(student_dir), VOICE)
        section = f"声音克隆 {name}"
        problems += _batch_problems(section, {"teacher": t, "student": s}, edit=False)
        datasets = {(t["requests"][i].get("meta") or {}).get("dataset") for i in t["ids"]}
        if TEST_HARD in datasets and len(datasets) > 1:  # 混着的话会不声不响地退回通用的 CER 门槛
            problems.append(f"{section}: 请求里 {TEST_HARD} 和别的数据集混在一起：{sorted(map(str, datasets))}")
        sections.append(_section(section, {"teacher": t, "student": s},
                                 _voice_rows(t, s, _is_test_hard(t), test_hard_margin)))
    if multi is not None:
        t, s = _side(Path(multi[0]), MULTI), _side(Path(multi[1]), MULTI)
        problems += _batch_problems("多角色", {"teacher": t, "student": s}, edit=False)
        if multi_groups is not None:
            ungrouped = [i for i in t["ids"] if i not in multi_groups]
            if ungrouped:
                problems.append(f"多角色: --multi-groups 里缺 {_ids_text(ungrouped)}")
        margin = ATTR_MARGIN_PP if attr_margin is None else attr_margin
        sections.append(_section("多角色", {"teacher": t, "student": s},
                                 _multi_rows(t, s, margin, multi_groups, written=attr_margin is None)))
    for teacher_dir, student_dir, floor_dir in edits:
        t = _side(Path(teacher_dir), EDIT)
        s = _side(Path(student_dir), EDIT, t["prev"])
        f = _side(Path(floor_dir), EDIT, t["prev"])
        sides = {"teacher": t, "student": s, "floor": f}
        problems += _batch_problems("续写编辑", sides, edit=True)
        sections.append(_section("续写编辑", sides, _edit_rows(t, s, f)))
    if problems:
        raise BatchMismatch(problems)
    sections.append({"name": "point tag", "sides": {}, "rows": [_point_tag()]})
    return {"sections": sections}


# ---------------------------------------------------------------- 渲染
def _diff_cell(row: dict) -> str:
    if row["kind"] == "consistency":
        parts = []
        if row["ratio"] is not None:
            parts.append(f"比例 {row['ratio']:.2f}")
        if row["floor"] is not None:
            parts.append(f"地板 {row['floor']:.3f}")
        if row["dropped"]:
            parts.append(f"地板缺 {row['dropped']} 条，已去掉")
        return "，".join(parts) or "—"
    if row["kind"] == "display":
        return "—" if row["floor"] is None else f"地板 {_fmt(row['floor'], row['digits'])}"
    if row["kind"] in ("pair", "failcount"):
        return _fmt(row["diff"], row["digits"], signed=True)
    return "—"


def _md_row(row: dict) -> str:
    digits, percent = row["digits"], row["percent"]
    bracket = row["reason"] or (f"学生缺 {row['missing']} 条" if row["missing"] else None)
    verdict = row["verdict"] + (f"（{bracket}）" if bracket else "") + (f"：{row['detail']}" if row["detail"] else "")
    if row["kind"] == "point":
        counts = "—"
    else:
        counts = " · ".join(f"{SIDE_NAMES[name]} {n}/{total}" for name, (n, total) in row["valid"].items())
    if row["kind"] == "failcount":
        teacher_cell, student_cell = _fmt(row["teacher"], 0), _fmt(row["student"], 0)
    else:
        teacher_cell = _fmt(row["teacher"], digits, percent=percent)
        student_cell = _fmt(row["student"], digits, percent=percent)
    cells = [row["metric"], teacher_cell, student_cell, _diff_cell(row), row["threshold"], verdict, counts]
    return "| " + " | ".join(cells) + " |"


def _side_text(role: str, side: dict) -> str:
    return f"{SIDE_NAMES[role]} `{side['dir']}`（backend {side['backend'] or '—'}，model_tag {side['model_tag'] or '—'}）"


def render_markdown(data: dict) -> str:
    out = []
    for section in data["sections"]:
        out.append(f"## {section['name']}")
        out.append("")
        if section.get("sides"):
            out.append(" · ".join(_side_text(role, side) for role, side in section["sides"].items()))
            out.append("")
        out.append("| 指标 | 教师 | 学生 | 差值 | 门槛 | 是否过 | 有值 |")
        out.append("|---|---|---|---|---|---|---|")
        out.extend(_md_row(row) for row in section["rows"])
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- CLI
def _split(text: str, n: int, flag: str) -> list[str]:
    parts = text.split(",")
    if len(parts) != n or not all(parts):
        raise argparse.ArgumentTypeError(f"{flag} needs {n} comma-separated directories, got {text!r}")
    return parts


def _voice_arg(text: str) -> tuple[str, str, str]:
    name, sep, rest = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"--voice needs NAME=teacher_dir,student_dir, got {text!r}")
    teacher, student = _split(rest, 2, "--voice")
    return name, teacher, student


def _multi_arg(text: str) -> tuple[str, str]:
    teacher, student = _split(text, 2, "--multi")
    return teacher, student


def _edit_arg(text: str) -> tuple[str, str, str]:
    teacher, student, floor = _split(text, 3, "--edit")
    return teacher, student, floor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m d3eval.table", description="Teacher vs student capability table.")
    parser.add_argument("--voice", type=_voice_arg, action="append", default=[], metavar="NAME=TEACHER,STUDENT")
    parser.add_argument("--multi", type=_multi_arg, metavar="TEACHER,STUDENT")
    parser.add_argument("--edit", type=_edit_arg, action="append", default=[], metavar="TEACHER,STUDENT,FLOOR")
    parser.add_argument("--multi-groups", type=Path, metavar="JSON",
                        help="{id: 组名}；多角色的归属率和自参考 SIM 另按组展示。要盖住全部多角色题")
    parser.add_argument("--test-hard-margin", type=int, default=None,
                        help="test-hard 失败条数的余量（学生 − 教师 ≤ 它）；没给就判不了（余量未定）")
    parser.add_argument("--md", type=Path, help="markdown 也写到这个文件（总是打印到标准输出）")
    parser.add_argument("--json", type=Path, help="同内容的 json 写到这个文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        groups = json.loads(args.multi_groups.read_text(encoding="utf-8")) if args.multi_groups else None
        data = build(voices=args.voice, multi=args.multi, edits=args.edit, test_hard_margin=args.test_hard_margin,
                     multi_groups=groups)
    except BatchMismatch as err:
        problems = err.problems
        print(f"两边不是同一批，没有出表（{len(problems)} 处）：", file=sys.stderr)
        for line in problems[:MAX_PRINTED_PROBLEMS]:
            print(f"  {line}", file=sys.stderr)
        if len(problems) > MAX_PRINTED_PROBLEMS:
            print(f"  ……另有 {len(problems) - MAX_PRINTED_PROBLEMS} 处", file=sys.stderr)
        return 1
    text = render_markdown(data)
    sys.stdout.write(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(text, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

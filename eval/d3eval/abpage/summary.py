"""盲听结果的汇总：python -m d3eval.abpage summarize <导出的 json>...

导出文件（页面的「导出结果」下载的 JSON）：
  format "d3eval-abpage-results"，version 1，build_id，exported_at
  runs    两边的运行目录 [{run, model, model_tag}, {run, model, model_tag}]（按路径排序，不表示 A/B；
          model_tag 是后来加的，旧版导出没有，可以没有）
  items   每条一行：id、ability、choice（选中的模型名；"same" 表示差不多；没评为 null）、
          a_run/b_run/a_model/b_model（揭晓后才有，没评为 null）、
          chosen_run（选中的运行目录路径；差不多和没评为 null；旧版导出没有这个字段，靠显示名判断）、
          note、rated_at、updated_at（最后一次改选择或备注）、changed_after_reveal（揭晓后改过选择）

汇总规则：
- 比较的单位是（两个运行目录, id）。同一对运行里的同一条只算一次，不管它来自哪个页面、哪次导出。
  同一条评过多次：取 updated_at 最晚的一次（文件顺序无关）；选择不一样的条数单独报出来。
- 缺条：页面上抽中了、但所有导出里都没有评过的条。缺条不进分母，只列出 id。
- 备注：取所有导出里 updated_at 最晚的那一行的备注。只写了备注、没选的条目也列出来（标「没选」）。
- 按能力分开。每个模型：好（选它）、差不多、差（选了另一边）；比例的分母是这个能力的已评条数。
- 分组按（运行目录路径, model_tag）：路径一样而 model_tag 变了（目录被重跑成另一个模型）不是同一组；
  旧版导出没有 model_tag 的，按路径并入同一个目录的新导出那一组；
  显示名撞了也不会合并，报告里加上能区分的路径段。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from d3eval.abpage.page import ABILITY_LABELS, RESULT_FORMAT, RESULT_VERSION, ability_order
from d3eval.abpage.select import distinguishing_tails

SAME = "same"
_LIST_LIMIT = 30
RunKey = tuple[str, str | None]  # (运行目录路径, model_tag)


class ExportError(ValueError):
    """导出文件读不了、不是盲听页导出的、或者揭晓信息对不上（命令行退出码 2）。"""


def _chosen_path(row: dict[str, Any]) -> str | None:
    """这一条选中的运行目录路径；差不多、没评为 None。
    旧版导出没有 chosen_run：靠显示名对上哪一边，两边显示名一样时判不出来，返回 None。"""
    if "chosen_run" in row:
        return row["chosen_run"]
    a_model, b_model = row.get("a_model"), row.get("b_model")
    if a_model == b_model:
        return None
    return row.get("a_run") if row.get("choice") == a_model else row.get("b_run")


def _load_export(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExportError(f"{path}: 读不出来（{exc}）") from None
    if not isinstance(doc, dict) or doc.get("format") != RESULT_FORMAT or doc.get("version") != RESULT_VERSION:
        raise ExportError(f"{path}: 不是盲听页导出的文件（需要 format={RESULT_FORMAT!r}、version={RESULT_VERSION}）")
    if not isinstance(doc.get("build_id"), str):
        raise ExportError(f"{path}: 缺 build_id")
    runs = doc.get("runs")
    if (not isinstance(runs, list) or len(runs) != 2
            or not all(isinstance(r, dict) and isinstance(r.get("run"), str) and isinstance(r.get("model"), str)
                       and (r.get("model_tag") is None or isinstance(r.get("model_tag"), str))
                       for r in runs)
            or runs[0]["run"] == runs[1]["run"]):
        raise ExportError(f"{path}: runs 应当是两个不同运行目录的 {{run, model}}")
    names = {r["run"]: r["model"] for r in runs}
    items = doc.get("items")
    if not isinstance(items, list):
        raise ExportError(f"{path}: items 不是列表")
    for row in items:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get("ability"), str)
                or not (row.get("updated_at") is None or isinstance(row.get("updated_at"), str))
                or not (row.get("note") is None or isinstance(row.get("note"), str))):
            raise ExportError(f"{path}: 有一条的字段不对：{row!r}"[:300])
        choice = row.get("choice")
        if choice is None or choice == SAME:
            continue
        a_run, b_run = row.get("a_run"), row.get("b_run")
        chosen = _chosen_path(row)
        consistent = (a_run in names and b_run in names and a_run != b_run
                      and names[a_run] == row.get("a_model") and names[b_run] == row.get("b_model")
                      and chosen in (a_run, b_run) and names[chosen] == choice)
        if not consistent:
            raise ExportError(f"{path}: 条目 {row['id']} 的揭晓信息和 runs 对不上")
    return doc


def _key_order(key: RunKey) -> tuple[str, str]:
    return key[0], key[1] or ""


@dataclass
class _Judgement:
    row: dict[str, Any]
    chosen: RunKey | str | None  # 选中的运行（RunKey）；差不多就是 SAME
    order: tuple[str, int]  # (updated_at, 文件序号)：排序用


class _Group:
    """一对运行（按 (路径, model_tag)）的所有判断。"""

    def __init__(self, runs: tuple[RunKey, RunKey]) -> None:
        self.runs = runs
        self.names: dict[RunKey, str] = {}
        self.ability: dict[str, str] = {}
        self.seen: set[str] = set()  # 所有导出里出现过的 id，包括没评的
        self.judged: dict[str, list[_Judgement]] = {}
        self.rows: dict[str, list[tuple[tuple[str, int], dict[str, Any]]]] = {}  # 所有行，取最新的备注用

    def add(self, row: dict[str, Any], file_index: int, keys: dict[str, RunKey]) -> None:
        item_id = row["id"]
        order = (row.get("updated_at") or "", file_index)
        self.seen.add(item_id)
        self.ability.setdefault(item_id, row["ability"])
        self.rows.setdefault(item_id, []).append((order, row))
        choice = row.get("choice")
        if choice is None:
            return
        chosen = SAME if choice == SAME else keys[_chosen_path(row)]
        self.judged.setdefault(item_id, []).append(_Judgement(row=row, chosen=chosen, order=order))

    def _display_names(self) -> dict[RunKey, str]:
        base = {run: self.names.get(run, run[0]) for run in self.runs}
        if base[self.runs[0]] == base[self.runs[1]]:  # 显示名撞了：加上能区分的路径段
            tails = distinguishing_tails([run[0] for run in self.runs])
            base = {run: f"{base[run]} [{tail}]" for run, tail in zip(self.runs, tails)}
        return base

    def report(self, number: int) -> list[str]:
        names = self._display_names()
        first, second = self.runs
        lines = [
            f"模型对 {number}：{names[first]}  vs  {names[second]}",
            f"  运行目录：{first[0]}",
            f"            {second[0]}",
        ]
        abilities: dict[str, list[str]] = {}
        for item_id in self.seen:
            abilities.setdefault(self.ability[item_id], []).append(item_id)
        for ability in sorted(abilities, key=ability_order):
            lines.extend(self._ability_report(ability, sorted(abilities[ability]), names))
        return lines

    def _ability_report(self, ability: str, ids: list[str], names: dict[RunKey, str]) -> list[str]:
        rated = [i for i in ids if i in self.judged]
        missing = [i for i in ids if i not in self.judged]
        duplicated = different = changed = 0
        counts = {run: {"good": 0, "same": 0, "bad": 0} for run in self.runs}
        for item_id in rated:
            found = self.judged[item_id]
            latest = max(found, key=lambda j: j.order)
            if len(found) > 1:
                duplicated += 1
                if len({j.chosen for j in found}) > 1:
                    different += 1
            if latest.row.get("changed_after_reveal"):
                changed += 1
            if latest.chosen == SAME:
                for run in self.runs:
                    counts[run]["same"] += 1
            else:
                for run in self.runs:
                    counts[run]["good" if run == latest.chosen else "bad"] += 1

        label = ABILITY_LABELS.get(ability, ability)
        dup_text = f"重复 {duplicated} 条" + (f"（其中选择不一样 {different} 条，取更新最晚的一次）" if duplicated else "")
        lines = [f"[{label}] 已评 {len(rated)}，缺 {len(missing)}，{dup_text}"]
        for run in self.runs:
            c = counts[run]
            lines.append(f"  {names[run]}：" + "  ".join(
                f"{text} {c[key]}（{_pct(c[key], len(rated))}）"
                for key, text in (("good", "好"), ("same", "差不多"), ("bad", "差"))
            ))
        lines.append(f"  揭晓后改过选择 {changed} 条")
        if missing:
            shown = "、".join(missing[:_LIST_LIMIT])
            more = f" 等 {len(missing)} 条" if len(missing) > _LIST_LIMIT else ""
            lines.append(f"  缺条：{shown}{more}")
        notes = self._note_lines(ids, names)
        if notes:
            lines.append("  备注：")
            lines.extend(notes)
        return lines

    def _note_lines(self, ids: list[str], names: dict[RunKey, str]) -> list[str]:
        lines: list[str] = []
        for item_id in ids:
            _, newest = max(self.rows[item_id], key=lambda pair: pair[0])
            note = (newest.get("note") or "").strip()
            if not note:
                continue
            if item_id in self.judged:
                latest = max(self.judged[item_id], key=lambda j: j.order)
                picked = "差不多" if latest.chosen == SAME else names[latest.chosen]
                lines.append(f"    {item_id} 选 {picked}：{note}")
            else:
                lines.append(f"    {item_id} 没选：{note}")
        return lines


def _pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "—"


def summarize(paths: list[Path]) -> str:
    """读所有导出文件，返回汇总文本。任何一个文件有问题就整体报错（不悄悄跳过）。"""
    docs = [(index, _load_export(path)) for index, path in enumerate(paths)]
    # 旧版导出没有 model_tag：借同一个运行目录在别的导出里的 model_tag，和那些导出归到一组
    known_tags: dict[str, str] = {}
    for _, doc in docs:
        for r in doc["runs"]:
            if isinstance(r.get("model_tag"), str):
                known_tags.setdefault(r["run"], r["model_tag"])
    groups: dict[tuple[RunKey, RunKey], _Group] = {}
    builds: set[str] = set()
    for index, doc in docs:
        builds.add(doc["build_id"])
        keys = {r["run"]: (r["run"], r.get("model_tag") or known_tags.get(r["run"])) for r in doc["runs"]}
        pair = tuple(sorted(keys.values(), key=_key_order))
        group = groups.setdefault(pair, _Group(pair))
        for r in doc["runs"]:
            group.names.setdefault(keys[r["run"]], r["model"])
        for row in doc["items"]:
            group.add(row, index, keys)
    lines = [f"汇总：{len(paths)} 个导出文件，{len(builds)} 个页面，{len(groups)} 组比较"]
    for number, group in enumerate(groups.values(), start=1):
        lines.extend(group.report(number))
    return "\n".join(lines) + "\n"

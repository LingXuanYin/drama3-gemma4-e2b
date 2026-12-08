"""盲听结果的汇总：python -m d3eval.abpage summarize <导出的 json>...。

导出文件的格式是页面和汇总之间的约定（见 d3eval/abpage/summary.py 的文档），这里按约定手写几份。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
T1 = "2026-11-27T10:00:00.000Z"
T2 = "2026-11-27T10:05:00.000Z"
T3 = "2026-11-27T10:09:00.000Z"
R1_RUN = {"run": "R1", "model": "m1"}
R2_RUN = {"run": "R2", "model": "m2"}


def cli(*args, timeout: float = 60) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "d3eval.abpage", *map(str, args)],
        cwd=EVAL_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def rated(item_id: str, choice: str, *, a_run: str = "R1", b_run: str = "R2", a_model: str = "m1",
          b_model: str = "m2", ability: str = "voice_cloning", note: str = "", at: str = T1,
          changed: bool = False) -> dict:
    """揭晓过的一条。choice 是模型名或 "same"。"""
    return {"id": item_id, "ability": ability, "a_run": a_run, "b_run": b_run, "a_model": a_model,
            "b_model": b_model, "choice": choice, "note": note, "rated_at": at, "updated_at": at,
            "changed_after_reveal": changed}


def rated_with_run(item_id: str, choice: str, chosen_run: str | None, **kwargs) -> dict:
    """新版导出：多一个 chosen_run（所选运行目录；差不多为 None）。"""
    row = rated(item_id, choice, **kwargs)
    row["chosen_run"] = chosen_run
    return row


def unrated(item_id: str, *, ability: str = "voice_cloning", note: str = "") -> dict:
    return {"id": item_id, "ability": ability, "a_run": None, "b_run": None, "a_model": None, "b_model": None,
            "choice": None, "note": note, "rated_at": None, "updated_at": None, "changed_after_reveal": False}


def export(path: Path, items: list[dict], *, build_id: str = "build-1", runs=(R1_RUN, R2_RUN),
           exported_at: str = T3) -> Path:
    doc = {"format": "d3eval-abpage-results", "version": 1, "build_id": build_id, "exported_at": exported_at,
           "runs": list(runs), "items": items}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_counts_and_ratios_per_model_and_ability(tmp_path):
    f = export(tmp_path / "a.json", [
        rated("v1", "m1"),
        rated("v2", "same"),
        rated("v3", "m2"),
        rated("v4", "m2", a_run="R2", b_run="R1", a_model="m2", b_model="m1"),
        rated("s1", "m2", ability="multi_speaker"),
    ])

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "[声音克隆] 已评 4" in out
    # m1：好 1 次（v1）、差不多 1 次（v2）、差 2 次（v3、v4 被判 m2 更好）
    assert "m1：好 1（25.0%）  差不多 1（25.0%）  差 2（50.0%）" in out
    assert "m2：好 2（50.0%）  差不多 1（25.0%）  差 1（25.0%）" in out
    assert "[多角色] 已评 1" in out
    assert "m2：好 1（100.0%）" in out


def test_unrated_items_are_missing_and_left_out_of_the_denominator(tmp_path):
    f = export(tmp_path / "a.json", [rated("v1", "m1"), unrated("v2")])

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    assert "[声音克隆] 已评 1，缺 1" in proc.stdout
    assert "缺条：v2" in proc.stdout
    assert "m1：好 1（100.0%）" in proc.stdout


def test_a_judgement_changed_later_replaces_the_earlier_one_and_is_reported(tmp_path):
    first = export(tmp_path / "first.json", [rated("v1", "m1", at=T1)], exported_at=T1)
    later = export(tmp_path / "later.json",
                   [rated("v1", "m2", at=T2, changed=True)], exported_at=T2)

    proc = cli("summarize", later, first)  # 文件顺序不影响结果：按 updated_at 取最后一次

    assert proc.returncode == 0, proc.stderr
    assert "重复 1 条" in proc.stdout
    assert "揭晓后改过选择 1 条" in proc.stdout
    assert "m2：好 1（100.0%）" in proc.stdout
    assert "m1：好 0（0.0%）" in proc.stdout


def test_the_same_pair_judged_in_two_builds_counts_once(tmp_path):
    page_one = export(tmp_path / "one.json", [rated("v1", "m1", at=T1)], build_id="build-1", exported_at=T1)
    page_two = export(tmp_path / "two.json", [rated("v1", "same", at=T2)], build_id="build-2", exported_at=T2)

    proc = cli("summarize", page_one, page_two)

    assert proc.returncode == 0, proc.stderr
    assert "[声音克隆] 已评 1" in proc.stdout
    assert "重复 1 条" in proc.stdout
    assert "m1：好 0（0.0%）  差不多 1（100.0%）  差 0（0.0%）" in proc.stdout


def test_an_item_unrated_in_one_build_but_rated_in_another_is_not_missing(tmp_path):
    page_one = export(tmp_path / "one.json", [rated("v1", "m1"), unrated("v2")], build_id="build-1")
    page_two = export(tmp_path / "two.json", [rated("v2", "m2", at=T2)], build_id="build-2", exported_at=T2)

    proc = cli("summarize", page_one, page_two)

    assert proc.returncode == 0, proc.stderr
    assert "[声音克隆] 已评 2，缺 0" in proc.stdout


def test_groups_follow_the_run_directories_not_the_display_names(tmp_path):
    # 两组运行的显示名都是 m、n：只靠名字合并就会把两组混在一起
    first = export(tmp_path / "x.json",
                   [rated("v1", "m", a_run="R1", b_run="R2", a_model="m", b_model="n")], build_id="build-x",
                   runs=({"run": "R1", "model": "m"}, {"run": "R2", "model": "n"}))
    second = export(tmp_path / "y.json",
                    [rated("v1", "m", a_run="R3", b_run="R4", a_model="m", b_model="n")], build_id="build-y",
                    runs=({"run": "R3", "model": "m"}, {"run": "R4", "model": "n"}))

    proc = cli("summarize", first, second)

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("模型对") == 2


def test_notes_are_listed_with_the_choice(tmp_path):
    f = export(tmp_path / "a.json", [rated("v1", "m2", note="左边更干，有混响"), rated("v2", "same")])

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    assert "v1" in proc.stdout and "左边更干，有混响" in proc.stdout
    assert "v2" not in proc.stdout.split("备注")[1]  # 没有备注的不列


def test_a_file_that_is_not_an_export_is_an_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "something-else", "items": []}), encoding="utf-8")

    proc = cli("summarize", bad)

    assert proc.returncode == 2
    assert "bad.json" in proc.stderr


def test_no_rated_items_prints_zero_without_dividing(tmp_path):
    f = export(tmp_path / "a.json", [unrated("v1"), unrated("v2")])

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    assert "[声音克隆] 已评 0，缺 2" in proc.stdout


def test_a_choice_between_two_runs_with_the_same_name_is_resolved_by_the_run_dir(tmp_path):
    # 两个运行的显示名一样：所选的运行目录决定是哪一边，不靠显示名
    row = rated_with_run("v1", "m", "R2", a_run="R1", b_run="R2", a_model="m", b_model="m")
    f = export(tmp_path / "a.json", [row], runs=({"run": "R1", "model": "m"}, {"run": "R2", "model": "m"}))

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    assert "好 1（100.0%）" in proc.stdout  # R2 被选
    assert "差 1（100.0%）" in proc.stdout  # R1 没被选


def test_a_chosen_run_that_is_neither_of_the_two_is_an_error(tmp_path):
    f = export(tmp_path / "a.json", [rated_with_run("v1", "m1", "R9")])

    proc = cli("summarize", f)

    assert proc.returncode == 2
    assert "a.json" in proc.stderr


def test_groups_are_split_by_run_dir_and_model_tag(tmp_path):
    # 同一个运行目录，model_tag 变了（目录被重跑成另一个模型）：不是同一组
    first = export(tmp_path / "x.json", [rated("v1", "m1")], build_id="build-x",
                   runs=({"run": "R1", "model": "m1", "model_tag": "t1"},
                         {"run": "R2", "model": "m2", "model_tag": "t2"}))
    second = export(tmp_path / "y.json", [rated("v1", "m1")], build_id="build-y",
                    runs=({"run": "R1", "model": "m1", "model_tag": "t9"},
                          {"run": "R2", "model": "m2", "model_tag": "t2"}))

    proc = cli("summarize", first, second)

    assert proc.returncode == 0, proc.stderr
    assert "2 组比较" in proc.stdout


def test_an_old_export_without_model_tag_joins_the_group_of_its_run_dir(tmp_path):
    # 旧版页面的导出没有 model_tag：和同一个运行目录的新导出归到一组，不另起一组
    old = export(tmp_path / "old.json", [rated("v1", "m1")], build_id="build-old",
                 runs=({"run": "R1", "model": "m1"}, {"run": "R2", "model": "m2"}))
    new = export(tmp_path / "new.json", [rated("v2", "m2")], build_id="build-new",
                 runs=({"run": "R1", "model": "m1", "model_tag": "t1"},
                       {"run": "R2", "model": "m2", "model_tag": "t2"}))

    proc = cli("summarize", old, new)

    assert proc.returncode == 0, proc.stderr
    assert "1 组比较" in proc.stdout
    assert "已评 2" in proc.stdout


def test_a_note_on_an_item_nobody_chose_is_listed_too(tmp_path):
    f = export(tmp_path / "a.json", [rated("v1", "m1"), unrated("v2", note="两边都不像人声")])

    proc = cli("summarize", f)

    assert proc.returncode == 0, proc.stderr
    assert "缺条：v2" in proc.stdout
    notes = proc.stdout.split("备注")[1]
    assert "v2" in notes and "两边都不像人声" in notes

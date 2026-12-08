"""盲听 A/B 页的 build：只看命令行、退出码、标准输出和输出目录里的文件。

页面的数据（条目 id、能力、A/B 对应的运行目录和模型名）放在 index.html 里的 abpage-data 块中；
测试用它来核对「页面 A 位置播放的字节」确实来自它声称的那个运行目录。
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from tests.support import make_wav_bytes

EVAL_DIR = Path(__file__).resolve().parents[1]
DATA_RE = re.compile(r'<script id="abpage-data" type="application/json">(.*?)</script>', re.S)
SAMPLING_A = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}
SAMPLING_B = {"temperature": 1.0, "top_p": 0.9, "top_k": None, "max_new_tokens": None, "epsilon_cutoff": None}


def cli(*args, timeout: float = 120) -> subprocess.CompletedProcess:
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


def _fingerprint(path: Path) -> dict:
    return {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def make_run(root: Path, name: str, *, model_tag: str, sampling: dict, items: list[dict], cer: bool = True) -> Path:
    """写一个最小的运行目录（格式见 eval/README-generate.md 和 d3eval/runfiles.py）。

    items 每条：id、text、ability（可省，省了算声音克隆）、stage（可省，写进 meta.stage）、
    refs=[(原文, 音色编号)]、prev=[(原文, 音色编号)]、
    status（"ok" / "error" / None 表示没有结果行）、wav（音色编号，决定 wav 的字节）、
    cer（数值，None 表示这条没有 CER 行）、stale=True（CER 行的指纹和 wav 对不上）。
    """
    run = root / name
    prompts = root / "prompts"
    run.mkdir(parents=True)
    prompts.mkdir(exist_ok=True)
    (run / "run.json").write_text(
        json.dumps({"backend": "teacher", "model_tag": model_tag, "dataset": "test-zh", "sampling": sampling},
                   ensure_ascii=False),
        encoding="utf-8",
    )

    def clip(text: str, tag: int) -> dict:
        path = prompts / f"prompt-{tag}.wav"
        if not path.exists():
            path.write_bytes(make_wav_bytes(tag=tag))
        return {"audio_path": path.as_posix(), "text": text}

    requests, results, cer_rows = [], [], []
    for it in items:
        meta = {"dataset": "test-zh", "gt_wav": None, "cer_text": it["text"], "ref_source": "zh"}
        if "ability" in it:
            meta["ability"] = it["ability"]
        if "stage" in it:
            meta["stage"] = it["stage"]
        meta.update(it.get("meta", {}))
        requests.append({
            "id": it["id"],
            "text": it["text"],
            "references": [clip(t, n) for t, n in it.get("refs", [])],
            "previous_takes": [clip(t, n) for t, n in it.get("prev", [])],
            "sampling": sampling,
            "meta": meta,
            **it.get("request", {}),
        })
        status = it.get("status", "ok")
        if status is None:
            continue
        if status == "ok":
            rel = f"wavs/{it['id']}.wav"
            (run / "wavs").mkdir(exist_ok=True)
            (run / rel).write_bytes(make_wav_bytes(tag=it["wav"]))
            results.append({"id": it["id"], "status": "ok", "wav": rel, "finish_reason": "eos",
                            "error_kind": None, "error": None})
            if cer and it.get("cer") is not None:
                fp = {"size": 1, "sha256": "0" * 64} if it.get("stale") else _fingerprint(run / rel)
                cer_rows.append({"id": it["id"], "cer": it["cer"],
                                 "input": {"wav": fp, "prompt": None, "cer_text": it["text"]},
                                 "scoring_version": 1})
        else:
            results.append({"id": it["id"], "status": "error", "wav": None,
                            "error_kind": "server_or_unknown", "error": "boom"})
    _jsonl(run / "requests.jsonl", requests)
    _jsonl(run / "results.jsonl", results)
    if cer_rows:
        _jsonl(run / "scores" / "cer.jsonl", cer_rows)
    return run


def build(tmp: Path, run_a: Path, run_b: Path, *extra: str, out_name: str = "page") -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp / out_name
    proc = cli("build", "--a", run_a, "--b", run_b, "--out", out, *extra)
    return proc, out


def page_text(out: Path) -> str:
    return (out / "index.html").read_text(encoding="utf-8")


def page_data(out: Path) -> dict:
    return json.loads(DATA_RE.search(page_text(out)).group(1))


def visible_html(out: Path) -> str:
    """页面里除数据块以外的部分：盲评时用户能看到、能在 DOM 里找到的内容。"""
    return DATA_RE.sub("", page_text(out))


def side_audio(out: Path, item_id: str, side: str) -> Path:
    html = page_text(out)
    start = html.index(f'data-item="{item_id}"')
    nxt = html.find('data-item="', start + 1)
    card = html[start: nxt if nxt != -1 else len(html)]
    after = card[card.index(f'data-side="{side}"'):]
    src = re.search(r'src="([^"]+)"', after).group(1)
    return out / src


def page_ids(out: Path) -> list[str]:
    return [item["id"] for item in page_data(out)["items"]]


def simple_items(prefix: str, n: int, *, ability: str | None = None) -> list[dict]:
    rows = []
    for i in range(n):
        row = {"id": f"{prefix}{i:02d}", "text": f"第{i}句话。", "refs": [("参考原文。", 1)], "wav": 10 + i}
        if ability is not None:
            row["ability"] = ability
        rows.append(row)
    return rows


def test_pairs_only_both_ok_items_and_prints_the_unpaired_counts(tmp_path):
    # 请求：A 有 u1-u7，B 有 u1-u6 和 u8。结果：u2 在 B 失败，u3 在 A 失败，u5 在 B 没有结果行，
    # u4 两边原文不同，u1 和 u6 两边都成功。
    a_items = [
        {"id": "u1", "text": "甲", "refs": [("参考。", 1)], "wav": 1, "cer": 0.1},
        {"id": "u2", "text": "乙", "refs": [("参考。", 1)], "wav": 2, "cer": 0.1},
        {"id": "u3", "text": "丙", "refs": [("参考。", 1)], "status": "error"},
        {"id": "u4", "text": "丁", "refs": [("参考。", 1)], "wav": 4, "cer": 0.1},
        {"id": "u5", "text": "庚", "refs": [("参考。", 1)], "wav": 5, "cer": 0.1},
        {"id": "u6", "text": "戊", "refs": [("参考。", 1)], "wav": 6, "cer": 0.1},
        {"id": "u7", "text": "己", "refs": [("参考。", 1)], "wav": 7, "cer": 0.1},
    ]
    b_items = [
        {"id": "u1", "text": "甲", "refs": [("参考。", 1)], "wav": 11, "cer": 0.2},
        {"id": "u2", "text": "乙", "refs": [("参考。", 1)], "status": "error"},
        {"id": "u3", "text": "丙", "refs": [("参考。", 1)], "wav": 13, "cer": 0.2},
        {"id": "u4", "text": "不同的原文", "refs": [("参考。", 1)], "wav": 14, "cer": 0.2},
        {"id": "u5", "text": "庚", "refs": [("参考。", 1)], "status": None},
        {"id": "u6", "text": "戊", "refs": [("参考。", 1)], "wav": 16, "cer": 0.2},
        {"id": "u8", "text": "辛", "refs": [("参考。", 1)], "wav": 18, "cer": 0.2},
    ]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=a_items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=b_items)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    assert sorted(page_ids(out)) == ["u1", "u6"]
    assert "配对 2" in proc.stdout
    assert "只在一边有请求：A 独有 1，B 独有 1" in proc.stdout  # u7 只在 A，u8 只在 B
    assert "原文、参考或上一版不同，没有配对：1 条" in proc.stdout  # u4
    assert "生成失败或未生成：A 1，B 2" in proc.stdout  # A 的 u3 失败；B 的 u2 失败、u5 没有结果行


def test_missing_or_stale_cer_is_an_error_unless_no_cer_is_given(tmp_path):
    items = simple_items("p", 3)
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items, cer=False)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items, cer=False)

    proc, out = build(tmp_path, run_a, run_b)
    assert proc.returncode == 2
    assert "cer" in proc.stderr.lower()
    assert "--no-cer" in proc.stderr
    assert not (out / "index.html").exists()

    proc, out = build(tmp_path, run_a, run_b, "--no-cer", out_name="page-nocer")
    assert proc.returncode == 0, proc.stderr
    assert "未用 CER" in proc.stdout
    assert len(page_ids(out)) == 3

    # 指纹对不上的 CER 行当作没有：照样报错（两边都打过分，只有 A 的 p01 指纹是旧的）
    stale_items = simple_items("p", 3)
    for row in stale_items:
        row["cer"] = 0.1
    stale_items[1]["stale"] = True
    run_a2 = make_run(tmp_path, "run-a2", model_tag="tag-alpha", sampling=SAMPLING_A, items=stale_items)
    run_b2 = make_run(tmp_path, "run-b2", model_tag="tag-beta", sampling=SAMPLING_B, items=stale_items)
    proc, _ = build(tmp_path, run_a2, run_b2, out_name="page-stale")
    assert proc.returncode == 2
    assert "p01" in proc.stderr


def test_small_ability_takes_every_paired_item(tmp_path):
    items = simple_items("k", 3)
    for i, row in enumerate(items):
        row["cer"] = 0.1 * i
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    assert sorted(page_ids(out)) == ["k00", "k01", "k02"]


def test_worst_cer_on_either_side_is_always_included_and_the_rest_is_seeded(tmp_path):
    items_a = [{"id": f"s{i:02d}", "text": f"第{i}句。", "refs": [("参考。", 1)], "wav": 20 + i,
                "cer": 0.01 + 0.001 * i} for i in range(30)]
    items_b = [dict(row, wav=60 + i) for i, row in enumerate(items_a)]
    items_b[17]["cer"] = 0.9  # 只有 B 的 s17 最差：两边任一最差都要进
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b, "--per-ability", "5", "--worst", "2", "--seed", "7")
    again, out2 = build(tmp_path, run_a, run_b, "--per-ability", "5", "--worst", "2", "--seed", "7", out_name="again")
    other, out3 = build(tmp_path, run_a, run_b, "--per-ability", "5", "--worst", "2", "--seed", "8", out_name="other")

    assert proc.returncode == 0, proc.stderr
    ids = page_ids(out)
    assert len(ids) == 5
    assert {"s17", "s29"} <= set(ids)  # s29 是 A、B 两边里第二差的
    assert sorted(page_ids(out2)) == sorted(ids)  # 同一个 seed 抽到的一样
    assert page_text(out2) == page_text(out)  # 整页逐字节一样
    assert sorted(page_ids(out3)) != sorted(ids)  # 换 seed 随机的那部分会变


def test_default_per_ability_is_ten_and_items_without_ability_are_voice_cloning(tmp_path):
    items = simple_items("d", 25)  # 没有 ability 字段
    for row in items:
        row["cer"] = 0.1
    items_b = [dict(row, wav=row["wav"] + 100) for row in items]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    data = page_data(out)
    assert len(data["items"]) == 10
    assert {row["ability"] for row in data["items"]} == {"voice_cloning"}


def test_a_position_plays_the_wav_of_the_run_the_key_names(tmp_path):
    items_a = simple_items("m", 24)
    items_b = [dict(row, wav=row["wav"] + 100) for row in items_a]
    for rows in (items_a, items_b):
        for row in rows:
            row["cer"] = 0.1
    run_a = make_run(tmp_path, "run-one", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-two", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)
    wav_tags = {run_a.as_posix(): {r["id"]: r["wav"] for r in items_a},
                run_b.as_posix(): {r["id"]: r["wav"] for r in items_b}}

    proc, out = build(tmp_path, run_a, run_b, "--per-ability", "24", "--worst", "0")

    assert proc.returncode == 0, proc.stderr
    data = page_data(out)
    assert {item["a_run"] for item in data["items"]} == {run_a.as_posix(), run_b.as_posix()}  # 左右都有随机
    for item in data["items"]:
        assert item["b_run"] != item["a_run"]
        for side, run in (("A", item["a_run"]), ("B", item["b_run"])):
            expected = make_wav_bytes(tag=wav_tags[run][item["id"]])
            assert side_audio(out, item["id"], side).read_bytes() == expected, (item["id"], side)
        assert {item["a_model"], item["b_model"]} == {"tag-alpha (T=0.7, top_p=0.7, top_k=30)",
                                                      "tag-beta (T=1.0, top_p=0.9, top_k=无)"}


def test_audio_names_reveal_neither_side_nor_model(tmp_path):
    items_a = simple_items("n", 4)
    items_b = [dict(row, wav=row["wav"] + 100) for row in items_a]
    for rows in (items_a, items_b):
        for row in rows:
            row["cer"] = 0.1
    run_a = make_run(tmp_path, "run-one", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-two", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    names = sorted(p.name for p in (out / "audio").iterdir())
    assert names and all(re.fullmatch(r"[0-9a-f]{16}\.wav", name) for name in names)
    shown = visible_html(out)
    for word in ("run-one", "run-two", "tag-alpha", "tag-beta", "drama"):
        assert word not in shown
        assert word not in " ".join(names)


def test_page_has_no_external_references_and_no_cer_numbers(tmp_path):
    items = simple_items("e", 3)
    for row in items:
        row["cer"] = 0.37
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    text = page_text(out)
    assert not re.search(r'(src|href)="(https?:)?//', text)
    assert "http://" not in text and "https://" not in text
    assert "<link" not in text
    assert "<script src" not in text
    assert "CER" not in visible_html(out)


def test_text_is_shown_verbatim_including_tags_and_escaped_markup(tmp_path):
    items = [{"id": "v1", "text": "<|speaker:0|>你好[laughs]世界</script><b>x</b>",
              "refs": [("<|speaker:1|>参考一。", 1), ("<|speaker:0|>参考二。", 2)], "wav": 3, "cer": 0.1}]
    items_b = [dict(items[0], wav=4)]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    shown = html_lib.unescape(visible_html(out))
    assert "<|speaker:0|>你好[laughs]世界</script><b>x</b>" in shown
    assert "参考一。" in shown and "参考二。" in shown
    assert "角色 1" in shown  # 参考转写里的标签标明是几号角色
    assert "</script><b>" not in visible_html(out)  # 文字里的标签不能被当成 HTML 执行


def test_previous_takes_are_shown_with_their_audio_for_continuation_editing(tmp_path):
    items = [{"id": "c1", "text": "改后的句子。", "ability": "continuation_edit",
              "refs": [("参考。", 1)], "prev": [("改前的句子。", 5)], "wav": 6, "cer": 0.1}]
    items_b = [dict(items[0], wav=7)]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    assert "改前的句子。" in visible_html(out)
    assert "上一版" in visible_html(out)
    start = page_text(out).index('data-item="c1"')
    card = page_text(out)[start:]
    prev_src = re.search(r'data-prev[^>]*src="([^"]+)"', card).group(1)
    assert (out / prev_src).read_bytes() == make_wav_bytes(tag=5)
    assert page_data(out)["items"][0]["ability"] == "continuation_edit"


def test_refuses_an_output_inside_a_run_dir_or_the_same_run_twice(tmp_path):
    items = simple_items("r", 2)
    for row in items:
        row["cer"] = 0.1
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items)

    proc = cli("build", "--a", run_a, "--b", run_b, "--out", run_a / "page")
    assert proc.returncode == 2
    assert not (run_a / "page").exists()

    proc = cli("build", "--a", run_a, "--b", run_a, "--out", tmp_path / "same")
    assert proc.returncode == 2


def test_build_is_reproducible_byte_for_byte_with_the_same_seed(tmp_path):
    items = simple_items("q", 12)
    items_b = [dict(row, wav=row["wav"] + 50) for row in items]
    for rows in (items, items_b):
        for row in rows:
            row["cer"] = 0.1
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    first, out1 = build(tmp_path, run_a, run_b, "--per-ability", "6", "--seed", "3", out_name="one")
    second, out2 = build(tmp_path, run_a, run_b, "--per-ability", "6", "--seed", "3", out_name="two")

    assert first.returncode == 0 and second.returncode == 0
    assert page_text(out1) == page_text(out2)
    assert sorted(p.name for p in (out1 / "audio").iterdir()) == sorted(p.name for p in (out2 / "audio").iterdir())


def test_identical_model_names_are_told_apart_by_the_run_dir_name(tmp_path):
    items = simple_items("c", 2)
    for row in items:
        row["cer"] = 0.1
    run_a = make_run(tmp_path, "run-a", model_tag="same-tag", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="same-tag", sampling=SAMPLING_A, items=items)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    names = set()
    for item in page_data(out)["items"]:
        names.update({item["a_model"], item["b_model"]})
    base = "same-tag (T=0.7, top_p=0.7, top_k=30)"
    assert names == {f"{base} [run-a]", f"{base} [run-b]"}


def test_each_card_shows_its_ability(tmp_path):
    items = [{"id": "k1", "text": "甲", "refs": [("参考。", 1)], "wav": 1, "cer": 0.1, "ability": "point_tag"}]
    items_b = [dict(items[0], wav=2)]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    start = page_text(out).index('data-item="k1"')
    card = page_text(out)[start: start + 400]
    assert "Point tag" in card


def test_stage_one_continuation_requests_are_not_continuation_samples(tmp_path):
    # 续写编辑的阶段一原文合成（meta.stage == 1）就是普通声音克隆，不进续写编辑的抽样
    stage_one = [{"id": f"s1-{i}", "text": f"原文{i}。", "ability": "continuation_edit", "stage": 1,
                  "refs": [("参考。", 1)], "wav": 30 + i, "cer": 0.1} for i in range(3)]
    plain = simple_items("v", 3)
    for row in plain:
        row["cer"] = 0.1
    items_a = stage_one + plain
    items_b = [dict(row, wav=row["wav"] + 100) for row in items_a]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    assert sorted(page_ids(out)) == ["v00", "v01", "v02"]
    assert "排除续写编辑的阶段一原文合成：3 条" in proc.stdout


def test_an_ability_with_nothing_pairable_fails_the_build_and_says_why(tmp_path):
    plain = simple_items("v", 3)
    for row in plain:
        row["cer"] = 0.1
    edit_a = [{"id": f"c{i}", "text": f"改后{i}。", "ability": "continuation_edit", "refs": [("参考。", 1)],
               "prev": [("改前。", 5)], "wav": 6 + i, "cer": 0.1} for i in range(2)]
    # B 的上一版是另一句话：两边不是同一份输入，续写编辑这两条都配不上
    edit_b = [dict(row, prev=[("改前不同。", 5)], wav=row["wav"] + 100) for row in edit_a]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=plain + edit_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B,
                     items=[dict(row, wav=row["wav"] + 100) for row in plain] + edit_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 2
    assert "续写编辑" in proc.stdout and "上一版不同 2" in proc.stdout  # 报告里说清条数和原因
    assert "续写编辑" in proc.stderr
    assert not (out / "index.html").exists()  # 整项丢光：不写页面


def test_swapping_a_and_b_gives_the_same_page(tmp_path):
    items_a = simple_items("w", 6)
    for row in items_a:
        row["cer"] = 0.1
    items_b = [dict(row, wav=row["wav"] + 100) for row in items_a]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    first, out1 = build(tmp_path, run_a, run_b, out_name="ab")
    second, out2 = build(tmp_path, run_b, run_a, out_name="ba")

    assert first.returncode == 0 and second.returncode == 0
    assert page_text(out1) == page_text(out2)  # 对调 --a/--b 不改页面，也不让旧评分失效


def test_the_side_placement_is_not_the_same_on_every_page(tmp_path):
    base = simple_items("p", 24)  # 24 条：两个页面的左右规律碰巧一样的概率约 2 的 -24 次方
    for row in base:
        row["cer"] = 0.1
    runs = [make_run(tmp_path, f"run-{k}", model_tag="tag-alpha", sampling=SAMPLING_A,
                     items=[dict(row, wav=row["wav"] + 100 * k) for row in base]) for k in (1, 2, 3)]
    patterns = []
    for i, (x, y) in enumerate(((runs[0], runs[1]), (runs[0], runs[2]), (runs[1], runs[2]))):
        proc, out = build(tmp_path, x, y, "--per-ability", "24", "--worst", "0", out_name=f"page-{i}")
        assert proc.returncode == 0, proc.stderr
        items = sorted(page_data(out)["items"], key=lambda item: item["id"])
        patterns.append(tuple(item["a_run"] < item["b_run"] for item in items))
    assert len(set(patterns)) > 1  # 默认 seed 下，换一对运行，哪边放 A 位置不能每次都一样


def test_rebuilding_over_another_build_is_refused_unless_forced(tmp_path):
    items_a = simple_items("g", 6)
    for row in items_a:
        row["cer"] = 0.1
    items_b = [dict(row, wav=row["wav"] + 100) for row in items_a]
    items_c = [dict(row, wav=row["wav"] + 300) for row in items_a]  # 音频内容是新的
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)
    run_c = make_run(tmp_path, "run-c", model_tag="tag-beta", sampling=SAMPLING_B, items=items_c)

    first, out = build(tmp_path, run_a, run_b)
    assert first.returncode == 0, first.stderr
    html_before = page_text(out)
    audio_before = sorted(p.name for p in (out / "audio").iterdir())

    refused = cli("build", "--a", run_a, "--b", run_c, "--out", out)
    assert refused.returncode == 2
    assert "--force" in refused.stderr and "导出" in refused.stderr
    assert page_text(out) == html_before  # 拒绝时 index.html 不动 ...
    assert sorted(p.name for p in (out / "audio").iterdir()) == audio_before  # ... 也不多写音频

    forced = cli("build", "--a", run_a, "--b", run_c, "--out", out, "--force")
    assert forced.returncode == 0, forced.stderr
    assert page_text(out) != html_before


def test_rebuilding_the_same_build_overwrites_quietly(tmp_path):
    items = simple_items("h", 4)
    for row in items:
        row["cer"] = 0.1
    items_b = [dict(row, wav=row["wav"] + 100) for row in items]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    first, out = build(tmp_path, run_a, run_b, "--seed", "5")
    again = cli("build", "--a", run_a, "--b", run_b, "--out", out, "--seed", "5")

    assert first.returncode == 0 and again.returncode == 0, again.stderr


def test_an_index_that_is_not_a_blind_page_is_not_overwritten(tmp_path):
    items = simple_items("x", 2)
    for row in items:
        row["cer"] = 0.1
    items_b = [dict(row, wav=row["wav"] + 100) for row in items]
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)
    out = tmp_path / "page"
    out.mkdir()
    (out / "index.html").write_text("<html>不是盲听页</html>", encoding="utf-8")

    proc, _ = build(tmp_path, run_a, run_b)

    assert proc.returncode == 2
    assert "--force" in proc.stderr
    assert (out / "index.html").read_text(encoding="utf-8") == "<html>不是盲听页</html>"


def test_identical_model_names_are_told_apart_by_the_shortest_path_suffix(tmp_path):
    items = simple_items("c", 2)
    for row in items:
        row["cer"] = 0.1
    # 目录名都是 stats，参考音频共用同一个 prompts 目录（和真实运行一样）
    run_a = make_run(tmp_path, "rep1/stats", model_tag="same-tag", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "rep2/stats", model_tag="same-tag", sampling=SAMPLING_A, items=items)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    base = "same-tag (T=0.7, top_p=0.7, top_k=30)"
    names = set()
    for item in page_data(out)["items"]:
        names.update({item["a_model"], item["b_model"]})
    assert names == {f"{base} [rep1/stats]", f"{base} [rep2/stats]"}  # 目录名一样，就加上能区分的最短路径段
    assert {run["model_tag"] for run in page_data(out)["runs"]} == {"same-tag"}  # 导出分组要用 model_tag


def test_a_student_run_shows_the_sampling_of_its_requests():
    """teacher.batch_generate 的 run.json 只记 {"sampler": "default", "max_new_tokens": 2048}；
    temperature、top_p、top_k 在每条请求里，显示名要以请求为准（ab-p2 页面曾显示成「无」）。"""
    from d3eval.abpage.select import MIXED, model_label

    info = {"model_tag": "gemma-student-l3", "sampling": {"sampler": "default", "max_new_tokens": 2048}}
    same = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}
    requests = {"a": {"sampling": same}, "b": {"sampling": dict(same)}}
    assert model_label(info, requests) == "gemma-student-l3 (T=0.7, top_p=0.7, top_k=30, max_new_tokens=2048)"
    requests["b"]["sampling"]["top_k"] = 50
    assert f"top_k={MIXED}" in model_label(info, requests)
    assert model_label(info) == "gemma-student-l3 (T=无, top_p=无, top_k=无, max_new_tokens=2048)"


def _ming_item(item_id: str, wav: int, *, prefix: int = 10, source_tag: int = 3) -> dict:
    src = make_wav_bytes(tag=source_tag)
    return {"id": item_id, "text": "改后的整句。", "ability": "continuation_edit", "wav": wav, "cer": 0.1,
            "meta": {"source_text": "改前的整句。", "instruction": "把「前」改成「后」", "op": "substitute",
                     "source_wav": f"@SRC{source_tag}"},
            "request": {"infill": {"source": {"audio_path": f"@SRC{source_tag}"}, "prefix_frames": prefix,
                                   "suffix_frames": 20, "frames_hint": 8}}, "_src": src}


def _resolve_sources(tmp: Path, items: list[dict]) -> list[dict]:
    """把 @SRC<n> 换成真文件路径（原录音不在任何运行目录里）。"""
    out = []
    for it in items:
        path = tmp / f"source-{it['meta']['source_wav'][4:]}.wav"
        path.write_bytes(it.pop("_src"))
        it["meta"]["source_wav"] = path.as_posix()
        it["request"]["infill"]["source"]["audio_path"] = path.as_posix()
        out.append(it)
    return out


def test_an_infill_card_shows_the_source_recording_and_the_edit_instruction(tmp_path):
    items_a = _resolve_sources(tmp_path, [_ming_item("m1", 6), _ming_item("m2", 8, prefix=11)])
    items_b = _resolve_sources(tmp_path, [_ming_item("m1", 7), _ming_item("m2", 9, prefix=12)])  # m2 的窗口不同
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items_a)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B, items=items_b)

    proc, out = build(tmp_path, run_a, run_b)

    assert proc.returncode == 0, proc.stderr
    assert page_ids(out) == ["m1"] and "补全窗口不同 1" in proc.stdout
    html = visible_html(out)
    assert "改前的整句。" in html and "把「前」改成「后」" in html and "substitute" in html
    src = re.search(r'data-source[^>]*src="([^"]+)"', html).group(1)
    assert (out / src).read_bytes() == make_wav_bytes(tag=3)
    assert "source-3" not in html  # 原录音也按内容哈希改名


def test_own_previous_takes_pair_only_with_the_flag_and_follow_their_side(tmp_path):
    base = {"id": "d1", "text": "[更开心一点] 我们走吧。", "refs": [("参考。", 1)], "cer": 0.1}
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A,
                     items=[dict(base, prev=[("我们走吧。", 21)], wav=6)])
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B,
                     items=[dict(base, prev=[("我们走吧。", 22)], wav=7)])

    proc, _ = build(tmp_path, run_a, run_b, out_name="strict")
    assert proc.returncode == 2 and "上一版不同 1" in proc.stdout

    proc, out = build(tmp_path, run_a, run_b, "--allow-own-prev")
    assert proc.returncode == 0, proc.stderr
    card = page_text(out)[page_text(out).index('data-item="d1"'):]
    for side in ("A", "B"):
        part = card[card.index(f'data-side="{side}"'):]
        main = side_audio(out, "d1", side).read_bytes()
        prev = out / re.search(r'data-prev[^>]*src="([^"]+)"', part).group(1)
        # 这一边的上一版和这一边的成品来自同一个运行：A 位置放的是 run-a 就配 21，放的是 run-b 就配 22
        assert (main == make_wav_bytes(tag=6)) == (prev.read_bytes() == make_wav_bytes(tag=21))
    assert "上一版（续写编辑的上下文）" not in visible_html(out)

    other = dict(base, text="别的句子。")  # 文字不同的照样不配
    run_c = make_run(tmp_path, "run-c", model_tag="tag-gamma", sampling=SAMPLING_B,
                     items=[dict(other, prev=[("我们走吧。", 22)], wav=7)])
    proc, _ = build(tmp_path, run_a, run_c, "--allow-own-prev", out_name="other")
    assert proc.returncode == 2


def test_included_ids_come_first_in_their_group_and_unknown_ones_fail(tmp_path):
    items = simple_items("v", 30)
    for k, it in enumerate(items):
        it["cer"] = k / 100
    run_a = make_run(tmp_path, "run-a", model_tag="tag-alpha", sampling=SAMPLING_A, items=items)
    run_b = make_run(tmp_path, "run-b", model_tag="tag-beta", sampling=SAMPLING_B,
                     items=[dict(it, wav=it["wav"] + 100) for it in items])

    proc, out = build(tmp_path, run_a, run_b, "--per-ability", "5", "--worst", "2", "--include-ids", "v03,v01")
    assert proc.returncode == 0, proc.stderr
    ids = page_ids(out)
    assert ids[:2] == ["v01", "v03"] and len(ids) == 5 and {"v29", "v28"} <= set(ids)
    assert "点名 2 条" in proc.stdout

    proc, _ = build(tmp_path, run_a, run_b, "--include-ids", "nope", out_name="bad")
    assert proc.returncode == 2 and "nope" in proc.stderr


def test_new_abilities_have_chinese_names():
    from d3eval.abpage.page import ABILITY_LABELS, ABILITY_ORDER

    for name in ("directing", "scoped_tag", "multi_ref", "long_form"):
        assert name in ABILITY_ORDER and ABILITY_LABELS[name] != name

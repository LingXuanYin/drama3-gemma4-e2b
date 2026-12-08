"""d3eval.tier1_report：从现成产物出 Markdown 对照表；缺的格子写「—」。"""

from __future__ import annotations

import json

from d3eval import tier1_report as t1
from d3eval.ming_score import aggregate
from d3eval.seedtts.requests import write_jsonl
from tests.seedtts_support import make_run, speech_like, write_scores


def _line(text: str, start: str) -> list[str]:
    row = next(line for line in text.splitlines() if line.startswith(f"| {start} |"))
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_an_empty_manifest_renders_every_table_with_dashes():
    text = t1.render({})
    for title in ("Table 4", "Table 6", "Table 7", "Table 8", "Table 9"):
        assert title in text
    assert _line(text, "test-zh CER Final (%)") == ["test-zh CER Final (%)", "—", "0.83", "—", ""]
    assert _line(text, "Emotion 准确率 (%) iter 3")[2] == "58.2"
    assert _line(text, "插入 CER micro (%)")[2] == "2.15"


def test_numbers_come_from_the_tool_outputs(tmp_path):
    first = make_run(tmp_path, [{"id": "a", "audio": speech_like(1.0)}, {"id": "b", "audio": speech_like(1.0)}], name="first")
    final = make_run(tmp_path, [{"id": "a"}, {"id": "b"}], name="final")
    flags = tmp_path / "flags.jsonl"
    write_jsonl(flags, [{"id": "a", "status": "ok", "flagged": True, "reasons": ["x"]},
                        {"id": "b", "status": "ok", "flagged": False, "reasons": []}])
    write_scores(first, "cer", {"a": 0.02, "b": 0.04})
    write_scores(final, "cer", {"a": 0.01, "b": 0.01})

    mm = tmp_path / "minimax"
    (mm / "scores").mkdir(parents=True)
    (mm / "minimax_zh_cer_summary.json").write_text(json.dumps(
        {"cer_pooled_pct": 0.7, "n_scored": 100, "n_total": 100, "comparable_to_table6": True}), encoding="utf-8")
    (mm / "scores" / "sim.jsonl").write_text('{"id": "x", "sim": 0.1}\n{"id": "x", "sim": 0.7}\n{"id": "y", "sim": 0.5}\n',
                                             encoding="utf-8")

    rows = [{"split": split, "op": op, "cer": c, "ref_len": 10, "sub": int(c * 10), "dele": 0, "ins": 0,
             "sim": 0.9, "maed": 0.1, "generated": True}
            for split, op, c in (("basic", "insertion", 0.2), ("basic", "deletion", 0.5), ("basic", "substitution", 0.2),
                                 ("open", "insertion", 0.1), ("open", "deletion", 0.1), ("open", "substitution", 0.1))]
    ming_runs = []
    for split in ("basic", "open"):
        run = tmp_path / f"ming-{split}"
        (run / "scores").mkdir(parents=True)
        (run / "scores" / "ming-summary.json").write_text(json.dumps(aggregate([r for r in rows if r["split"] == split])),
                                                         encoding="utf-8")
        ming_runs.append(str(run))

    scores = tmp_path / "stepedit.json"
    scores.write_text(json.dumps({"systems": {"student": {
        "emotion": {"0": {"accuracy": 0.5, "valid": 10, "total": 10}},
        "style": {"1": {"accuracy": 0.8, "valid": 9, "total": 10}},
        "paralinguistic": {"1": {"mean": 2.5, "valid": 20, "total": 20}}}}}), encoding="utf-8")

    manifest = {"system": "学生", "seedtts": {"test-zh": {"first": str(first), "flags": str(flags), "final": str(final)}},
                "minimax_zh": str(mm), "ming": ming_runs, "stepedit": {"scores": str(scores), "system": "student"}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "report.md"
    assert t1.main([str(path), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")

    assert _line(text, "test-zh CER First take (%)")[1:4] == ["3.00", "1.00", "+2.00"]
    assert _line(text, "test-zh Flagged (%)")[1] == "50.00"
    assert _line(text, "test-hard CER Final (%)")[1:3] == ["—", "—"]
    assert _line(text, "CER (%)，OmniVoice 协议")[1:4] == ["0.70", "0.63", "+0.07"]
    assert _line(text, "SIM")[1] == "0.600"  # last row per id: (0.7 + 0.5) / 2
    assert _line(text, "删除 CER micro (%)")[1:4] == ["50.00", "7.82", "+42.18"]
    assert _line(text, "basic 平均 CER micro (%)")[1:3] == ["30.00", "3.69"]
    assert _line(text, "full（open） 平均 CER micro (%)")[1:3] == ["10.00", "2.35"]
    assert _line(text, "Emotion 准确率 (%) iter 0")[1:4] == ["50.0", "55.5", "-5.5"]
    assert _line(text, "Emotion 准确率 (%) iter 1")[1] == "—"
    assert _line(text, "Style 准确率 (%) iter 1")[1] == "80.0"
    assert _line(text, "Paralinguistic 均分 iter 1")[1:3] == ["2.50", "2.32"]

    manifest["stepedit"]["system"] = "nobody"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert t1.main([str(path)]) == 2

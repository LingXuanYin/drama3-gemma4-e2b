"""check_testset: the zh/ lists and tree are compared with the pins, and a mismatch exits 1."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_testset  # noqa: E402


def test_a_test_set_that_is_not_the_pinned_one_exits_1_and_says_so(tmp_path, capsys):
    zh = tmp_path / "zh"
    zh.mkdir()
    (zh / "meta.lst").write_text("u1|prompt text|zh/prompt-wavs/p.wav|infer text\n", encoding="utf-8")
    (zh / "hardcase.lst").write_text("u1|prompt text|zh/prompt-wavs/p.wav|infer text\n", encoding="utf-8")
    code = check_testset.main(["--root", str(tmp_path), "--tree", str(tmp_path / "no-tree.json")])
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["pin_problems"]
    assert any("2020" in problem for problem in report["pin_problems"])

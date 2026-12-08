"""datagen/tools/screen_zh_refs.py, run as a command on hand-written scores.

A reference is excluded when its SNR, DNSMOS BAK or C50 reaches a soft or hard line of
eval/d3eval/badcase/thresholds.py (a value on a line has reached it, as in badcase's label()), when one of
those three values cannot be judged, or when its scoring row carries an error. Nothing here reads audio.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "eval"))
TOOL = HERE.parent / "tools" / "screen_zh_refs.py"

from d3eval.badcase.thresholds import Thresholds  # noqa: E402

THR = Thresholds()
THRESHOLD_KEYS = ("reverb_c50_soft_db", "reverb_c50_hard_db", "noise_snr_soft_db", "noise_snr_hard_db",
                  "noise_bak_soft", "noise_bak_hard")


def run_tool(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=120)


def clean(ref_id, **over):
    row = {
        "ref_id": ref_id,
        "audio_path": f"/fake/seed-tts-eval/zh/prompt-wavs/{ref_id}.wav",
        "duration_s": 4.0,
        "c50_mean_db": 40.0, "c50_min_db": 39.0,
        "snr_db": 35.0, "dnsmos_bak": 3.9, "dnsmos_sig": 3.5, "dnsmos_ovrl": 3.2,
        "speech_s": 3.5,
    }
    row.update(over)
    return row


def screen(tmp_path, lines):
    """Write scores (dicts as JSON, strings as they are), run the tool. Returns (process, out path)."""
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines),
                      encoding="utf-8")
    out = tmp_path / "zh_refs_excluded.json"
    return run_tool("--scores", scores, "--out", out), out


def report_of(out: Path) -> dict:
    return json.loads(out.read_text(encoding="utf-8"))


def reasons_of(out: Path) -> dict:
    return {row["ref_id"]: row["reasons"] for row in report_of(out)["excluded"]}


def test_clean_references_pass_and_the_report_records_the_thresholds_used(tmp_path):
    proc, out = screen(tmp_path, [clean("zh-b"), clean("zh-a")])
    assert proc.returncode == 0, proc.stderr
    report = report_of(out)
    assert report["passed"] == ["zh-a", "zh-b"]
    assert report["excluded"] == []
    assert report["rows"] == 2
    assert report["thresholds"] == {key: getattr(THR, key) for key in THRESHOLD_KEYS}


@pytest.mark.parametrize("over, tier", [
    ({"snr_db": THR.noise_snr_soft_db}, "soft"),  # exactly on the soft line has reached it
    ({"snr_db": THR.noise_snr_hard_db}, "hard"),
    ({"dnsmos_bak": THR.noise_bak_soft}, "soft"),
    ({"dnsmos_bak": THR.noise_bak_hard}, "hard"),
    ({"c50_mean_db": THR.reverb_c50_soft_db}, "soft"),
    ({"c50_mean_db": THR.reverb_c50_hard_db}, "hard"),
])
def test_a_value_on_or_past_a_line_excludes_the_reference(tmp_path, over, tier):
    proc, out = screen(tmp_path, [clean("zh-bad", **over), clean("zh-ok")])
    assert proc.returncode == 0, proc.stderr
    assert report_of(out)["passed"] == ["zh-ok"]
    reasons = reasons_of(out)["zh-bad"]
    assert any(tier in reason for reason in reasons), reasons


def test_a_value_just_above_every_line_passes(tmp_path):
    proc, out = screen(tmp_path, [clean("zh-ok", snr_db=THR.noise_snr_soft_db + 0.01,
                                        dnsmos_bak=THR.noise_bak_soft + 0.01,
                                        c50_mean_db=THR.reverb_c50_soft_db + 0.01)])
    assert proc.returncode == 0, proc.stderr
    assert report_of(out)["passed"] == ["zh-ok"]


@pytest.mark.parametrize("line, key", [
    (clean("zh-null", snr_db=None), "snr_db"),
    (clean("zh-null-c50", c50_mean_db=None), "c50_mean_db"),
    ({k: v for k, v in clean("zh-missing").items() if k != "dnsmos_bak"}, "dnsmos_bak"),
    ('{"ref_id": "zh-nan", "audio_path": "/x.wav", "c50_mean_db": 40.0, "snr_db": NaN, "dnsmos_bak": 3.9}',
     "snr_db"),
])
def test_a_value_that_cannot_be_judged_excludes_the_reference(tmp_path, line, key):
    proc, out = screen(tmp_path, [clean("zh-ok"), line])
    assert proc.returncode == 0, proc.stderr
    assert report_of(out)["passed"] == ["zh-ok"]
    ref_id = line["ref_id"] if isinstance(line, dict) else "zh-nan"
    assert any(key in reason for reason in reasons_of(out)[ref_id])


def test_a_scoring_error_excludes_the_reference_whatever_its_values(tmp_path):
    proc, out = screen(tmp_path, [clean("zh-err", error="RuntimeError: decoder failed")])
    assert proc.returncode == 0, proc.stderr
    assert report_of(out)["passed"] == []
    assert any("RuntimeError: decoder failed" in reason for reason in reasons_of(out)["zh-err"])


def test_a_duplicate_ref_id_refuses_and_writes_nothing(tmp_path):
    proc, out = screen(tmp_path, [clean("zh-a"), clean("zh-a", snr_db=10.0)])
    assert proc.returncode == 2
    assert "duplicate" in proc.stderr and "zh-a" in proc.stderr
    assert not out.exists()


@pytest.mark.parametrize("bad, where", [
    ("not json at all", "line 2"),
    ("[1, 2]", "line 2"),
    ('{"snr_db": 30.0}', "line 2"),  # an object with no ref_id cannot be keyed
])
def test_a_line_that_is_not_a_scored_reference_refuses_and_writes_nothing(tmp_path, bad, where):
    proc, out = screen(tmp_path, [clean("zh-a"), bad])
    assert proc.returncode == 2
    assert where in proc.stderr
    assert not out.exists()


def test_a_missing_scores_file_refuses_and_writes_nothing(tmp_path):
    out = tmp_path / "zh_refs_excluded.json"
    proc = run_tool("--scores", tmp_path / "nope.jsonl", "--out", out)
    assert proc.returncode == 2
    assert "nope.jsonl" in proc.stderr
    assert not out.exists()


def test_a_screen_made_with_other_thresholds_is_refused(tmp_path):
    sys.path.insert(0, str(HERE.parent))
    import refs

    committed = HERE.parent / "zh_refs_excluded.json"
    refs.load_zh_screen(committed)  # the committed list matches the current thresholds
    stale = json.loads(committed.read_text(encoding="utf-8"))
    stale["thresholds"]["noise_snr_soft_db"] += 1.0
    path = tmp_path / "stale.json"
    path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="other thresholds"):
        refs.load_zh_screen(path)

"""Signal checks (d3eval/seedtts/flags.py): one fixture per failure, the good take passes, nothing reads ASR/CER/SIM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from d3eval.seedtts.flags import check_wav, flag_run, read_flags
from tests.seedtts_support import TEXT, make_run, silence, speech_like, white_noise, write_wav

EVAL_DIR = Path(__file__).resolve().parent.parent
# speech, then 4.5 s of silence, then speech: a long internal silence (hard tier is 4 s)
LONG_INTERNAL_SILENCE = np.concatenate([speech_like(1.0), silence(4.5), speech_like(1.0)])


def test_silent_take_is_flagged_as_silent_and_short_of_speech(tmp_path):
    wav = tmp_path / "silent.wav"
    write_wav(wav, silence(3.0))
    verdict = check_wav(wav, text=TEXT, finish_reason="stop")
    assert verdict["flagged"]
    assert "silent_output" in verdict["reasons"]
    assert "too_little_speech" in verdict["reasons"]


def test_length_finished_take_is_flagged_only_as_runaway(tmp_path):
    wav = tmp_path / "long.wav"
    write_wav(wav, speech_like(3.0))
    verdict = check_wav(wav, text=TEXT, finish_reason="length")
    assert verdict["reasons"] == ["runaway_length"]


def test_good_take_passes(tmp_path):
    wav = tmp_path / "good.wav"
    write_wav(wav, speech_like(3.0))
    verdict = check_wav(wav, text=TEXT, finish_reason="stop")
    assert verdict == {"flagged": False, "reasons": [], "measures": verdict["measures"]}
    assert verdict["measures"]["speech_s"] > 2.0


@pytest.mark.parametrize(
    ("audio", "reason"),
    [
        (LONG_INTERNAL_SILENCE, "long_silence"),
        (white_noise(5.0), "long_noise"),
        (speech_like(0.3), "too_little_speech"),
    ],
    ids=["long_silence", "long_noise", "too_little_speech"],
)
def test_each_signal_check_fires(tmp_path, audio, reason):
    wav = tmp_path / "x.wav"
    write_wav(wav, audio)
    assert reason in check_wav(wav, text=TEXT, finish_reason="stop")["reasons"]


def test_long_pause_tag_relaxes_the_silence_limit(tmp_path):
    wav = tmp_path / "pause.wav"
    write_wav(wav, LONG_INTERNAL_SILENCE)
    assert "long_silence" in check_wav(wav, text=TEXT, finish_reason="stop")["reasons"]
    assert "long_silence" not in check_wav(wav, text="[long pause]" + TEXT, finish_reason="stop")["reasons"]


def test_missing_and_unreadable_audio_fail_closed(tmp_path):
    assert check_wav(tmp_path / "nope.wav", text=TEXT, finish_reason="stop")["reasons"] == ["missing_wav"]
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    assert check_wav(bad, text=TEXT, finish_reason="stop")["reasons"] == ["unreadable_wav"]


def test_flag_run_writes_one_row_per_request_and_ignores_scores(tmp_path):
    run = make_run(tmp_path, [
        {"id": "silent", "audio": silence(3.0)},
        {"id": "length", "audio": speech_like(3.0), "finish_reason": "length"},
        {"id": "good", "audio": speech_like(3.0)},
        {"id": "failed", "status": "error"},
    ])
    out = tmp_path / "flags.jsonl"
    summary = flag_run(run, out)
    rows = read_flags(out)
    assert set(rows) == {"silent", "length", "good", "failed"}
    assert rows["silent"]["flagged"] and "silent_output" in rows["silent"]["reasons"]
    assert rows["length"]["reasons"] == ["runaway_length"]
    assert rows["good"]["flagged"] is False
    assert rows["failed"]["status"] == "error" and rows["failed"]["flagged"] is True
    assert rows["failed"]["reasons"] == ["no_take"]
    assert summary["n_requests"] == 4 and summary["n_ok"] == 3 and summary["n_flagged"] == 3
    assert not (run / "scores").exists()  # the run dir is not written to


def test_flags_do_not_read_scores(tmp_path):
    """Hard rule: the flags are the same whatever the CER or SIM files say (they are never read)."""
    from tests.seedtts_support import write_scores

    run = make_run(tmp_path, [{"id": "silent", "audio": silence(3.0)}, {"id": "good", "audio": speech_like(3.0)}])
    flag_run(run, tmp_path / "before.jsonl")
    write_scores(run, "cer", {"silent": 0.0, "good": 1.0})
    write_scores(run, "sim", {"silent": 1.0, "good": 0.0})
    flag_run(run, tmp_path / "after.jsonl")
    assert read_flags(tmp_path / "before.jsonl") == read_flags(tmp_path / "after.jsonl")


def test_module_import_does_not_load_torch():
    code = (
        "import sys; import d3eval.seedtts.flags, d3eval.seedtts.takes, d3eval.seedtts.report; "
        "print('torch' in sys.modules)"
    )
    env = {**os.environ, "PYTHONPATH": str(EVAL_DIR), "CUDA_VISIBLE_DEVICES": "-1"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=50, check=True)
    assert out.stdout.strip() == "False"


def test_clipping_is_measured_but_does_not_flag(tmp_path):
    wav = tmp_path / "clip.wav"
    write_wav(wav, np.clip(speech_like(3.0) * 6, -1, 1))
    verdict = check_wav(wav, text=TEXT, finish_reason="stop")
    assert verdict["measures"]["clip_ratio"] > 0 and not verdict["flagged"]

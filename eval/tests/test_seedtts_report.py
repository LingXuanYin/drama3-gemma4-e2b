"""Report arithmetic (d3eval/seedtts/report.py) on fake run dirs with known numbers."""

from __future__ import annotations

import pytest

from d3eval.seedtts import report
from d3eval.seedtts.flags import read_flags
from d3eval.seedtts.requests import write_jsonl
from tests.seedtts_support import TEXT, make_run, silence, speech_like, write_scores


def test_report_row_matches_hand_computed_numbers(tmp_path):
    # four requests: a, b, c, d. Flagged first takes: a only (1 of 4 = 25%). d's first take errored.
    first = make_run(tmp_path, [
        {"id": "a", "audio": silence(3.0)},
        {"id": "b", "audio": speech_like(3.0)},
        {"id": "c", "audio": speech_like(3.0)},
        {"id": "d", "status": "error"},
    ], name="first")
    flags = tmp_path / "flags.jsonl"
    write_jsonl(flags, [
        {"id": "a", "status": "ok", "flagged": True, "reasons": ["silent_output"]},
        {"id": "b", "status": "ok", "flagged": False, "reasons": []},
        {"id": "c", "status": "ok", "flagged": False, "reasons": []},
        {"id": "d", "status": "error", "flagged": False, "reasons": []},
    ])
    write_scores(first, "cer", {"a": 0.10, "b": 0.02, "c": 0.04})
    write_scores(first, "sim", {"a": 0.80, "b": 0.90, "c": 0.85})
    final = make_run(tmp_path, [{"id": "a", "audio": speech_like(3.0)}, {"id": "b"}, {"id": "c"}, {"id": "d"}], name="final")
    write_scores(final, "cer", {"a": 0.01, "b": 0.02, "c": 0.04})
    write_scores(final, "sim", {"a": 0.90, "b": 0.90, "c": 0.90})

    row = report.set_row("test-zh", first, flags, final)
    assert row.n_requests == 4
    assert row.flagged_pct == pytest.approx(25.0)
    assert row.n_flagged == 1 and row.n_failed_first == 1
    assert row.cer_first_pct == pytest.approx((0.10 + 0.02 + 0.04) / 3 * 100)  # d has no score: out of the mean
    assert row.n_cer_first == 3
    assert row.cer_final_pct == pytest.approx((0.01 + 0.02 + 0.04) / 3 * 100)
    assert row.sim_first == pytest.approx((0.80 + 0.90 + 0.85) / 3)
    assert row.sim_final == pytest.approx(0.90)


def test_table_shows_percent_and_counts(tmp_path):
    first = make_run(tmp_path, [{"id": "a", "audio": speech_like(3.0)}], name="first")
    flags = tmp_path / "flags.jsonl"
    write_jsonl(flags, [{"id": "a", "status": "ok", "flagged": False, "reasons": []}])
    write_scores(first, "cer", {"a": 0.05})
    write_scores(first, "sim", {"a": 0.5})
    final = make_run(tmp_path, [{"id": "a", "audio": speech_like(3.0)}], name="final")
    write_scores(final, "cer", {"a": 0.0})
    rows = [report.set_row("test-hard", first, flags, final)]
    table = report.format_table(rows)
    assert "| test-hard | 5.00 | 0.00 | 0.500 | n/a | 0.00 | 1/1, 1/0 | 0 / 1 | 0 |" in table


def test_flags_file_is_read_with_last_row_winning(tmp_path):
    path = tmp_path / "f.jsonl"
    write_jsonl(path, [{"id": "a", "flagged": True, "status": "ok", "reasons": ["x"]},
                       {"id": "a", "flagged": False, "status": "ok", "reasons": []}])
    assert read_flags(path)["a"]["flagged"] is False

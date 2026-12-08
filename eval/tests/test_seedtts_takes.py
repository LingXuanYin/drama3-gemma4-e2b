"""Regeneration subset, Final assembly, and a real d3eval.score pass over the Final view (fake models)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval import score
from d3eval.runfiles import RunDir, read_jsonl
from d3eval.seedtts.flags import flag_run
from d3eval.seedtts.takes import TakesError, assemble, regen_requests
from tests.seedtts_support import TEXT, make_run, silence, speech_like, write_scores


def _first_and_regen(root: Path, regen_audio: dict):
    """First take: silent, length-finished, good. Regen: only the flagged ids, with the given audio."""
    first = make_run(root, [
        {"id": "silent", "audio": silence(3.0)},
        {"id": "length", "audio": speech_like(3.0), "finish_reason": "length"},
        {"id": "good", "audio": speech_like(3.0)},
    ], name="first")
    flag_run(first, root / "first-flags.jsonl")
    regen_takes = [{"id": uid, **spec} for uid, spec in regen_audio.items()]
    regen = make_run(root, regen_takes, name="regen1")
    flag_run(regen, root / "regen1-flags.jsonl")
    return first, root / "first-flags.jsonl", regen, root / "regen1-flags.jsonl"


def test_regen_requests_hold_only_the_flagged_rows_verbatim(tmp_path):
    first, first_flags, _, _ = _first_and_regen(tmp_path, {})
    out = tmp_path / "regen-req.jsonl"
    n = regen_requests(first, first_flags, out, round_no=1, max_rounds=1)
    assert n == 2
    rows = read_jsonl(out)
    original = {r["id"]: r for r in RunDir(first).read_requests()}
    assert [r["id"] for r in rows] == ["silent", "length"]
    assert all(r == original[r["id"]] for r in rows)


def test_regen_requests_refuse_rounds_past_max_and_write_nothing_when_clean(tmp_path):
    first, first_flags, _, _ = _first_and_regen(tmp_path, {})
    with pytest.raises(TakesError):
        regen_requests(first, first_flags, tmp_path / "x.jsonl", round_no=2, max_rounds=1)
    clean = make_run(tmp_path, [{"id": "good", "audio": speech_like(3.0)}], name="clean")
    flag_run(clean, tmp_path / "clean-flags.jsonl")
    out = tmp_path / "none.jsonl"
    assert regen_requests(clean, tmp_path / "clean-flags.jsonl", out) == 0
    assert not out.exists()


def test_assemble_picks_the_first_passing_take_and_records_why(tmp_path):
    first, first_flags, regen, regen_flags = _first_and_regen(
        tmp_path, {"silent": {"audio": speech_like(3.0)}, "length": {"audio": silence(3.0)}}
    )
    # round 1 regenerates silent (now good) and length (now silent, so still flagged)
    final = tmp_path / "final"
    summary = assemble([(first, first_flags), (regen, regen_flags)], final, max_rounds=1)
    takes = {r["id"]: r for r in read_jsonl(final / "takes.jsonl")}
    assert takes["good"]["round"] == 0 and takes["good"]["reason"] == "first take passes the signal checks"
    assert takes["silent"]["round"] == 1 and takes["silent"]["flagged"] is False
    assert "round 1 take passes" in takes["silent"]["reason"]
    assert takes["length"]["round"] == 1 and takes["length"]["flagged"] is True
    assert "no take passes" in takes["length"]["reason"]
    assert summary["n_still_flagged"] == 1 and summary["chosen_by_round"] == {0: 1, 1: 2}
    # the final run dir is a run dir: run.json, requests, one result row per id, the chosen wavs
    assert (final / "run.json").is_file() and json.loads((final / "run.json").read_text(encoding="utf-8"))["derived"] == "final"
    assert (final / "requests.jsonl").read_bytes() == (first / "requests.jsonl").read_bytes()
    rows = RunDir(final).latest_results()
    assert rows["silent"]["wav"] == "wavs/silent.wav" and (final / "wavs" / "silent.wav").is_file()


def test_two_rounds_round_two_only_requests_what_round_one_left_flagged(tmp_path):
    first = make_run(tmp_path, [
        {"id": "silent", "audio": silence(3.0)},
        {"id": "length", "audio": speech_like(3.0), "finish_reason": "length"},
        {"id": "good", "audio": speech_like(3.0)},
    ], name="first")
    first_flags = tmp_path / "f0.jsonl"
    flag_run(first, first_flags)
    # round 1: silent is still silent, length now passes
    r1 = make_run(tmp_path, [{"id": "silent", "audio": silence(3.0)}, {"id": "length", "audio": speech_like(3.0)}],
                  name="r1")
    r1_flags = tmp_path / "f1.jsonl"
    flag_run(r1, r1_flags)
    req2 = tmp_path / "req2.jsonl"
    assert regen_requests(r1, r1_flags, req2, round_no=2, max_rounds=2) == 1
    assert [r["id"] for r in read_jsonl(req2)] == ["silent"]
    # round 2: silent passes
    r2 = make_run(tmp_path, [{"id": "silent", "audio": speech_like(3.0)}], name="r2")
    r2_flags = tmp_path / "f2.jsonl"
    flag_run(r2, r2_flags)
    final = tmp_path / "final-2r"
    summary = assemble([(first, first_flags), (r1, r1_flags), (r2, r2_flags)], final, max_rounds=2)
    takes = {r["id"]: r for r in read_jsonl(final / "takes.jsonl")}
    assert (takes["good"]["round"], takes["length"]["round"], takes["silent"]["round"]) == (0, 1, 2)
    assert takes["silent"]["flagged"] is False and takes["silent"]["candidates"][0]["round"] == 0
    assert summary["chosen_by_round"] == {0: 1, 1: 1, 2: 1}


def test_assemble_refuses_to_overwrite_a_run_dir_and_reassembles_a_final_view(tmp_path):
    first, first_flags, regen, regen_flags = _first_and_regen(tmp_path, {"silent": {"audio": speech_like(3.0)}})
    other = make_run(tmp_path, [{"id": "x", "audio": speech_like(3.0)}], name="other-run")
    before = sorted(p.name for p in (other / "wavs").iterdir())
    with pytest.raises(TakesError, match="not a Final view"):
        assemble([(first, first_flags), (regen, regen_flags)], other)  # a mistyped out: another run dir
    assert sorted(p.name for p in (other / "wavs").iterdir()) == before
    assert (other / "results.jsonl").is_file()
    final = tmp_path / "final-again"
    assemble([(first, first_flags), (regen, regen_flags)], final)
    write_scores(final, "cer", {"good": 0.5})
    assemble([(first, first_flags), (regen, regen_flags)], final)  # an existing Final view is rebuilt
    assert not (final / "scores").exists()


def test_failed_regen_keeps_the_flagged_first_take(tmp_path):
    first, first_flags, _, _ = _first_and_regen(tmp_path, {})
    regen = make_run(tmp_path, [{"id": "silent", "status": "error"}], name="regen-err")
    flag_run(regen, tmp_path / "regen-err-flags.jsonl")
    final = tmp_path / "final-err"
    assemble([(first, first_flags), (regen, tmp_path / "regen-err-flags.jsonl")], final)
    takes = {r["id"]: r for r in read_jsonl(final / "takes.jsonl")}
    assert takes["silent"]["round"] == 0 and takes["silent"]["flagged"] is True


def test_assemble_refuses_too_many_rounds_and_out_inside_sources(tmp_path):
    first, first_flags, regen, regen_flags = _first_and_regen(tmp_path, {})
    with pytest.raises(TakesError):
        assemble([(first, first_flags), (regen, regen_flags), (regen, regen_flags)], tmp_path / "f", max_rounds=1)
    with pytest.raises(TakesError):
        assemble([(first, first_flags)], first)


def test_choice_does_not_depend_on_cer_or_sim(tmp_path):
    """Hard rule: the silent take gets a perfect CER and the good take a terrible one; the picks do not move."""
    first, first_flags, regen, regen_flags = _first_and_regen(tmp_path, {"silent": {"audio": speech_like(3.0)}})
    assemble([(first, first_flags), (regen, regen_flags)], tmp_path / "before")
    write_scores(first, "cer", {"silent": 0.0, "length": 0.0, "good": 1.0})
    write_scores(first, "sim", {"silent": 1.0, "good": 0.0})
    write_scores(regen, "cer", {"silent": 1.0})
    assemble([(first, first_flags), (regen, regen_flags)], tmp_path / "after")
    before = [(r["id"], r["round"], r["flagged"]) for r in read_jsonl(tmp_path / "before" / "takes.jsonl")]
    after = [(r["id"], r["round"], r["flagged"]) for r in read_jsonl(tmp_path / "after" / "takes.jsonl")]
    assert before == after


def test_final_view_is_scored_by_the_scorer_unchanged(tmp_path):
    """The Final view goes through d3eval.score.score_run with fake models: every id is scored."""
    first, first_flags, regen, regen_flags = _first_and_regen(tmp_path, {"silent": {"audio": speech_like(3.0)}})
    final = tmp_path / "final-score"
    assemble([(first, first_flags), (regen, regen_flags)], final)

    class FakeCer:
        def score(self, wav, ref_text):
            return {"cer": 0.05}

        def close(self):
            pass

    class FakeSim:
        def score(self, wav, prompt):
            return 0.8

        def close(self):
            pass

    summary = score.score_run(final, ("cer", "sim"), loaders={"cer": FakeCer, "sim": FakeSim}, out=lambda _: None)
    assert summary["n_total"] == 3 and summary["n_items_scored"] == 3
    assert summary["cer_mean"] == pytest.approx(5.0) and summary["sim_mean"] == pytest.approx(0.8)

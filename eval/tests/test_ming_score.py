"""Ming-Freeform scoring: Ming's Chinese normalisation, edit counts, the run-dir scorer and the aggregation, with stub scorers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from d3eval.ming_score import aggregate, characterize, edit_rate, ming_counts, ming_tokens, score_run, write_scores


def test_characterize_splits_chinese_and_keeps_ascii_runs_together():
    assert characterize("2024年") == ["2024", "年"]
    assert characterize("你好，世界。") == ["你", "好", "世", "界"]  # eval_wer's puncts are dropped
    assert characterize("“你”") == ["“", "你", "”"]  # curly quotes are not in puncts: they stay as tokens


def test_tags_are_removed_and_case_is_folded():
    assert ming_tokens("<laugh>你好") == ["你", "好"]
    assert ming_tokens("ab 你") == ["AB", "你"]


def test_ming_counts_identical_substitution_deletion_insertion():
    same = ming_counts("你好世界", "你好世界！")
    assert (same["sub"], same["del"], same["ins"], same["ref_len"]) == (0, 0, 0, 4)
    sub = ming_counts("你好世界", "你坏世界")
    assert (sub["sub"], sub["del"], sub["ins"]) == (1, 0, 0)
    dele = ming_counts("你好世界", "你世界")
    assert (dele["sub"], dele["del"], dele["ins"]) == (0, 1, 0)
    ins = ming_counts("你好", "你好很好")
    assert (ins["sub"], ins["del"], ins["ins"]) == (0, 0, 2)
    assert edit_rate(ins) == pytest.approx(1.0)


def test_empty_hypothesis_is_a_full_deletion():
    counts = ming_counts("你好", "")
    assert counts["del"] == 2 and edit_rate(counts) == 1.0


def test_empty_reference_is_refused():
    with pytest.raises(ValueError):
        ming_counts("，。", "你好")


def make_rows():
    """Stub-scored rows: two ops in one split, one op in the other, one generation failure."""
    return [
        {"id": "a", "split": "open", "op": "substitution", "generated": True,
         "sub": 1, "dele": 0, "ins": 0, "ref_len": 4, "cer": 0.25, "sim": 0.9, "maed": 0.1},
        {"id": "b", "split": "open", "op": "substitution", "generated": True,
         "sub": 0, "dele": 0, "ins": 0, "ref_len": 6, "cer": 0.0, "sim": 0.7, "maed": 0.3},
        {"id": "c", "split": "open", "op": "deletion", "generated": True,
         "sub": 0, "dele": 2, "ins": 0, "ref_len": 10, "cer": 0.2, "sim": None, "maed": 0.2},
        {"id": "d", "split": "basic", "op": "deletion", "generated": False, "reason": "generation failed"},
    ]


def test_aggregate_per_split_op_micro_and_macro():
    summary = aggregate(make_rows())
    sub = summary["per_split_op"]["open/substitution"]
    assert sub["items"] == 2 and sub["generated"] == 2
    assert sub["cer_micro_pct"] == pytest.approx(100.0 * 1 / 10)  # 1 edit over 10 reference tokens
    assert sub["cer_macro_pct"] == pytest.approx(100.0 * (0.25 + 0.0) / 2)
    assert sub["sim_mean"] == pytest.approx((0.9 + 0.7) / 2)
    assert sub["maed_mean"] == pytest.approx((0.1 + 0.3) / 2)

    dele = summary["per_split_op"]["open/deletion"]
    assert dele["sim_n"] == 0 and dele["sim_mean"] is None  # SIM unscored here: the mean is None, not 0
    assert dele["maed_mean"] == pytest.approx(0.2)

    basic = summary["per_split"]["basic"]
    assert basic["items"] == 1 and basic["generated"] == 0 and basic["cer_micro_pct"] is None

    assert summary["per_op"]["deletion"]["items"] == 2
    assert summary["overall"]["items"] == 4 and summary["overall"]["generated"] == 3
    assert summary["overall"]["cer_micro_pct"] == pytest.approx(100.0 * 3 / 20)


class FakeRunDir:
    """Writes a run directory: two requests, one generated ok, one failed; wavs are placeholder bytes."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        requests = [
            {"id": "r1", "text": "我喜欢狗", "meta": {"split": "open", "op": "substitution", "item_id": "x1",
                                                      "cer_text": "我喜欢狗", "source_wav": "D:/src/x1.wav"}},
            {"id": "r2", "text": "我喜欢狗", "meta": {"split": "open", "op": "substitution", "item_id": "x2",
                                                      "cer_text": "我喜欢狗", "source_wav": "D:/src/x2.wav"}},
        ]
        (root / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests),
                                             encoding="utf-8")
        (root / "wavs").mkdir(exist_ok=True)
        (root / "wavs" / "r1.wav").write_bytes(b"x")
        results = [
            {"id": "r1", "status": "ok", "wav": "wavs/r1.wav"},
            {"id": "r2", "status": "error", "error_kind": "rejected", "error": "bad request"},
        ]
        (root / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")


def test_score_run_with_stub_scorers_and_failure_row(tmp_path):
    run = FakeRunDir(tmp_path / "run")
    calls = {"dnsmos": []}

    def asr(wav):
        assert wav.name == "r1.wav"
        return "我喜欢猫", None  # one character wrong

    def sim(gen, prompt):
        return 0.8

    def dnsmos(wav):
        calls["dnsmos"].append(wav.name)
        return {"x1.wav": 3.0, "r1.wav": 3.5}[wav.name]

    rows = score_run(run.root, asr=asr, sim=sim, dnsmos=dnsmos)
    assert [r["id"] for r in rows] == ["r1", "r2"]
    ok, failed = rows
    assert ok["generated"] is True
    assert ok["cer"] == pytest.approx(0.25)  # 1 substitution over 4 reference characters
    assert ok["sim"] == pytest.approx(0.8)
    assert ok["ovrl_gen"] == pytest.approx(3.5) and ok["ovrl_src"] == pytest.approx(3.0)
    assert ok["maed"] == pytest.approx(0.5)
    assert failed["generated"] is False and "generation failed" in failed["reason"]
    # the source's OVRL is computed once per source wav (x1 is used once here)
    assert calls["dnsmos"] == ["x1.wav", "r1.wav"]

    path = write_scores(run.root, rows)
    assert path.name == "ming-summary.json"
    assert (run.root / "scores" / "ming.jsonl").exists()
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["per_split_op"]["open/substitution"]["cer_n"] == 1


def test_a_failing_scorer_only_blanks_its_own_metric(tmp_path):
    run = FakeRunDir(tmp_path / "run2")

    def broken_sim(gen, prompt):
        raise RuntimeError("wavlm not loaded")

    rows = score_run(run.root, asr=lambda wav: ("我喜欢狗", None), sim=broken_sim, dnsmos=lambda wav: 3.0)
    ok = rows[0]
    assert ok["cer"] == 0.0
    assert ok["sim"] is None and "wavlm not loaded" in ok["sim_reason"]
    assert ok["maed"] == pytest.approx(0.0)


def test_paraformer_many_batches_and_falls_back_row_by_row(tmp_path):
    import numpy as np
    import soundfile as sf

    from d3eval.ming_score import ParaformerASR

    wavs = []
    for name in ("a", "b", "bad", "c"):
        sf.write(tmp_path / f"{name}.wav", np.full(16000, 0.1, dtype=np.float32), 16000)
        wavs.append(tmp_path / f"{name}.wav")
    sf.write(tmp_path / "e.wav", np.zeros(0, dtype=np.float32), 16000)
    wavs.append(tmp_path / "e.wav")

    class Fake:
        def __init__(self):
            self.calls = []

        def generate(self, input, batch_size_s=300, batch_size=None):
            items = input if isinstance(input, list) else [input]
            self.calls.append(len(items))
            if any("bad" in i for i in items) and len(items) > 1:
                raise RuntimeError("batch broke")
            if any("bad" in i for i in items):
                raise RuntimeError("bad wav")
            return [{"key": Path(i).stem, "text": "說" + Path(i).stem} for i in items]

    fake = Fake()
    got = ParaformerASR(fake, batch=2).many(wavs)
    assert got[wavs[0]] == ("说a", None) and got[wavs[1]] == ("说b", None)  # zh-cn, as paraformer_text
    assert got[wavs[2]][0] == "" and "bad wav" in got[wavs[2]][1]  # the broken batch went row by row
    assert got[wavs[3]] == ("说c", None)
    assert got[wavs[4]] == ("", "empty audio")
    assert fake.calls[0] == 2

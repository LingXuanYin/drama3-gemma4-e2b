"""ming_align batching with a fake aligner (no qwen_asr, no GPU)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from d3eval import ming_align


class FakeAligner:
    """Returns one item per row whose times encode the wav's length; raises for wavs named bad*."""

    def __init__(self):
        self.calls = []

    def _one(self, wav, text):
        if "bad" in wav:
            raise RuntimeError("cannot decode")
        n = sf.info(wav).frames
        return [SimpleNamespace(text=text, start_time=0.0, end_time=n / 16000)]

    def align(self, audio, text, language):
        if isinstance(audio, list):
            self.calls.append(len(audio))
            assert len(audio) == len(text) == len(language)
            return [self._one(a, t) for a, t in zip(audio, text)]
        self.calls.append(1)
        return [self._one(audio, text)]


def _rows(tmp_path, lengths, bad=()):
    rows = []
    for k, n in enumerate(lengths):
        name = f"bad{k}.wav" if k in bad else f"w{k}.wav"
        path = tmp_path / name
        sf.write(path, np.zeros(n, dtype=np.float32), 16000)
        rows.append({"id": f"id{k}", "wav": str(path), "text": f"t{k}"})
    return rows


@pytest.mark.parametrize("batch", [1, 3, 32])
def test_batched_records_equal_the_one_by_one_records_in_input_order(tmp_path, batch):
    rows = _rows(tmp_path, [16000, 3200, 8000, 48000, 1600])
    one = ming_align.align_rows(FakeAligner(), rows, 1)
    fake = FakeAligner()
    got = ming_align.align_rows(fake, rows, batch)
    assert got == one
    assert [r["id"] for r in got] == [r["id"] for r in rows]
    assert max(fake.calls) == min(batch, len(rows))


def test_a_failing_batch_falls_back_to_rows_and_only_the_bad_row_errors(tmp_path):
    rows = _rows(tmp_path, [16000, 3200, 8000], bad=(1,))
    got = ming_align.align_rows(FakeAligner(), rows, 8)
    assert ["error" in r for r in got] == [False, True, False]
    assert got[0]["units"][0]["end_s"] == pytest.approx(1.0)


def test_unreadable_wav_is_an_error_row_without_calling_the_aligner(tmp_path):
    rows = _rows(tmp_path, [16000]) + [{"id": "gone", "wav": str(tmp_path / "missing.wav"), "text": "x"}]
    fake = FakeAligner()
    got = ming_align.align_rows(fake, rows, 8)
    assert "error" in got[1] and "units" in got[0]
    assert fake.calls == [1]


def test_run_resumes_and_writes_every_row(tmp_path):
    rows = _rows(tmp_path, [16000, 3200, 8000])
    out = tmp_path / "align.jsonl"
    out.write_text(json.dumps({"id": "id0", "wav": rows[0]["wav"], "text": "t0", "units": []}) + "\n", encoding="utf-8")
    counts = ming_align.run(rows, out, resume=True, batch=2, model=FakeAligner())
    assert counts == {"aligned": 2, "error": 0, "resumed": 1}
    ids = [json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()]
    assert ids == ["id0", "id1", "id2"]

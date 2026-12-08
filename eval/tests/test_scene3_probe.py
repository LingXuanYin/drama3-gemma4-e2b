"""d3eval/scene3_probe.py：逐轮切分、说话人混淆（假 embedding）和韵律起伏统计。没有模型。"""

import json

import numpy as np
import pytest
import soundfile as sf

from d3eval import scene3_probe as probe
from d3eval.cer import normalize_reference

SR = probe.SR


def tone(freq, seconds, vibrato=0.0):
    t = np.arange(int(SR * seconds)) / SR
    phase = 2 * np.pi * np.cumsum(freq * (1 + vibrato * np.sin(2 * np.pi * 3 * t))) / SR
    return (0.3 * np.sin(phase)).astype(np.float32)


def test_turns_and_their_spans_follow_the_matched_characters():
    text = "<|speaker:0|>[林晚][calm]你好吗？\n<|speaker:1|>[沈砚]<whisper>我很好</whisper>。"
    turns = probe.turns_of(text)
    assert turns == [(0, "你好吗？"), (1, "我很好。")]
    ref = normalize_reference("你好吗？我很好。")
    hyp = "你 好 我 很 好"  # 漏了「吗」
    stamps = [[0, 200], [200, 400], [900, 1100], [1100, 1300], [1300, 1500]]
    assert probe.turn_spans(turns, ref, hyp, stamps) == [(0, 400), (900, 1500)]
    assert probe.turn_spans(turns, ref, "你 好", stamps[:2]) == [(0, 400), None]  # 第二轮没听到
    assert probe.turn_spans(turns, ref, hyp, stamps[:3]) is None  # 时间戳和字数对不上


def _spectral(wave):
    spec = np.abs(np.fft.rfft(wave[: SR // 2], n=SR))[:1000]
    return spec / (np.linalg.norm(spec) + 1e-9)


def test_speaker_turns_flags_a_turn_spoken_in_the_other_voice(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, tone(200, 1.0), SR)
    sf.write(b, tone(400, 1.0), SR)
    run = tmp_path / "run"
    (run / "wavs").mkdir(parents=True)
    (run / "scores").mkdir()
    text = "<|speaker:0|>[林晚]你好吗。\n<|speaker:1|>[沈砚]我很好。"
    refs = [{"audio_path": str(a), "text": "x"}, {"audio_path": str(b), "text": "y"}]
    items = [{"id": "right", "text": text, "references": refs, "previous_takes": [], "meta": {"category": "multi_speaker"}},
             {"id": "leak", "text": text, "references": refs, "previous_takes": [{"text": "h"}], "meta": {"category": "multi_speaker"}}]
    sf.write(run / "wavs" / "right.wav", np.concatenate([tone(200, 1.0), tone(400, 1.0)]), SR)
    sf.write(run / "wavs" / "leak.wav", np.concatenate([tone(200, 1.0), tone(200, 1.0)]), SR)  # 第二轮还是第一个人的声音
    (run / "requests.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    (run / "results.jsonl").write_text("".join(json.dumps({"id": i["id"], "status": "ok", "wav": f"wavs/{i['id']}.wav"}) + "\n" for i in items), encoding="utf-8")
    ref = normalize_reference("你好吗。我很好。")
    stamps = [[0, 300], [300, 600], [600, 900], [1000, 1300], [1300, 1600], [1600, 1900]]
    (run / "scores" / "cer.jsonl").write_text("".join(json.dumps({"id": i["id"], "ref_norm": ref, "hyp_norm": ref, "timestamps": stamps}) + "\n" for i in items), encoding="utf-8")
    rows, summary = probe.speaker_turns(run, _spectral)
    by = {(r["id"], r["turn"]): r for r in rows}
    assert not by[("right", 0)]["confused"] and not by[("right", 1)]["confused"]
    assert not by[("leak", 0)]["confused"] and by[("leak", 1)]["confused"]
    assert summary["all"]["confused"] == 1 and summary["has_history"]["confused"] == 1 and summary["no_history"]["confused"] == 0


def test_prosody_stats_see_a_moving_pitch_and_a_flat_one():
    flat, moving = probe.prosody_stats(tone(220, 2.0)), probe.prosody_stats(tone(220, 2.0, vibrato=0.15))
    assert flat["f0_semitones_std"] < 0.2 < moving["f0_semitones_std"]
    loud_soft = np.concatenate([tone(220, 1.0), 0.2 * tone(220, 1.0)])
    assert probe.prosody_stats(loud_soft)["energy_db_std"] > probe.prosody_stats(tone(220, 2.0))["energy_db_std"] + 3


def test_prosody_compare_divides_student_by_teacher(tmp_path):
    for name, wave in (("s", tone(220, 2.0, vibrato=0.05)), ("t", tone(220, 2.0, vibrato=0.15))):
        run = tmp_path / name
        (run / "wavs").mkdir(parents=True)
        sf.write(run / "wavs" / "x.wav", wave, SR)
        (run / "requests.jsonl").write_text(json.dumps({"id": "x", "text": "t", "meta": {"category": "c"}}) + "\n", encoding="utf-8")
        (run / "results.jsonl").write_text(json.dumps({"id": "x", "status": "ok", "wav": "wavs/x.wav"}) + "\n", encoding="utf-8")
    rows, by = probe.prosody_compare(tmp_path / "s", tmp_path / "t")
    assert rows[0]["f0_semitones_std_ratio"] < 0.6 and by["c"]["n"] == 1 and by["all"]["f0_semitones_std_ratio"] == rows[0]["f0_semitones_std_ratio"]

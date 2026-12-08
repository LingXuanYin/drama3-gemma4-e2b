"""datagen/v4_requests.py and datagen/v4_qc.py: V4 requests from scene3_synth's tiny fixtures and the banks_v4 files. No model."""

import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest

from datagen import v4_qc
from datagen import v4_requests as v4  # puts eval/ on sys.path (through scene3_synth)
from d3eval import scene3_requests as s3  # noqa: E402
from datagen.scene3_synth import CAPACITY  # noqa: F401
from datagen.tests.test_scene3_synth import sources  # noqa: F401  (a fixture)

COUNTS = {"dialect": 30, "lang_whole": 24, "lang_inline": 24, "polyphone": 20, "emotion": 40, "nonverbal": 10,
          "scene_hist": 10, "scene_confusable": 20, "scene_newspk": 20}
SPEAKER = re.compile(r"<\|speaker:(\d+)\|>")


@pytest.fixture(scope="module")
def built(sources):
    return v4.build([sources["run"]], sources["dialogues"], sources["bank"], COUNTS, seed=0, dialogue_sample=150)


def of_kind(rows, kind):
    return [r for r in rows if r["meta"]["kind"] == kind]


def test_every_kind_is_built_with_v4_ids_qc_labels_and_an_expected_length(built):
    first, pending, manifest = built
    rows = first + pending
    for kind, n in COUNTS.items():
        assert len(of_kind(rows, kind)) == n, kind
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) and all(i.startswith("v4-") for i in ids)
    for r in rows:
        meta = r["meta"]
        assert meta["dataset"] == "v4" and meta["expected_seconds"] > 0
        assert meta["qc"] == ("signal" if meta["kind"] in v4.SIGNAL_KINDS else "cer"), meta["kind"]
        assert not any(ch in meta["cer_text"] for ch in "[]<>|\n")
    assert manifest["dataset"] == "v4" and manifest["pending_scene_hist"] == len(pending)


def test_dialect_lines_come_from_the_pure_banks_only(built):
    banks = v4.load_banks()
    for r in of_kind(built[0], "dialect"):
        body = re.sub(r"^\[[^\]]*\]", "", r["text"].split("]", 1)[1])
        pool = banks["dialect"][r["meta"]["dialect"]]
        rest = body
        while rest:
            hit = [line for line in pool if rest.startswith(line)]
            assert hit, (r["meta"]["dialect"], rest)
            rest = rest[len(max(hit, key=len)):]
    assert {r["meta"]["dialect"] for r in of_kind(built[0], "dialect")} == {"sichuan", "cantonese", "dongbei"}


def test_inline_rows_wrap_bank_words_and_whole_rows_use_the_name_pair(built):
    banks = v4.load_banks()
    for r in of_kind(built[0], "lang_inline"):
        lang = r["meta"]["lang"]
        assert re.findall(rf"<{lang}>(.*?)</{lang}>", r["text"]) == r["meta"]["words"]
        assert all(w in banks["inline"][lang] for w in r["meta"]["words"])
    for r in of_kind(built[0], "lang_whole"):
        assert re.match(r"^\[[^\]|]+\|[^\]]+\]\[", r["text"])


def test_emotion_rows_contrast_feelings_with_pace_tags_and_breath_or_laugh_events(built):
    rows = of_kind(built[0], "emotion")
    two = [r for r in rows if len(r["meta"]["states"]) == 2]
    assert two and all(r["meta"]["states"][1] in v4.CONTRAST[r["meta"]["states"][0]] for r in two)
    tags = {t for r in rows for t in r["meta"]["paired_tags"]}
    assert tags and tags <= {"slow", "fast", "whisper"}
    for r in rows:
        allowed = {e for s in r["meta"]["states"] for e in v4.BREATH_LAUGH[s]}
        assert set(r["meta"]["events"]) <= allowed
        for tag in r["meta"]["paired_tags"]:
            assert f"<{tag}>" in r["text"] and f"</{tag}>" in r["text"]


def test_polyphone_rows_hold_their_bank_sentence(built):
    for r in of_kind(built[0], "polyphone"):
        p = r["meta"]["polyphone"]
        assert p["sentence"] in r["text"] and p["char"] in p["sentence"] and re.fullmatch(r"[a-zü]+[1-5]", p["pinyin"])


def test_confusable_scenes_repeat_a_history_opening_in_the_current_turns(built):
    rows = of_kind(built[1], "scene_confusable")
    assert rows
    for r in rows:
        history = r["meta"]["history_text"]
        for pair in r["meta"]["confusable"]:
            assert pair["opening"] in history and pair["opening"] in r["text"]
            assert pair["history_turn"] < sum(r["meta"]["history_turns"]) <= pair["turn"]


def test_new_speaker_scenes_bring_people_the_history_never_had(built):
    rows = of_kind(built[1], "scene_newspk")
    assert rows
    for r in rows:
        meta = r["meta"]
        assert meta["speakers_n"] in (3, 4) and len(r["references"]) == meta["speakers_n"]
        in_history = {int(x) for x in SPEAKER.findall(meta["history_text"])}
        in_current = {int(x) for x in SPEAKER.findall(r["text"])}
        assert in_history <= set(range(meta["history_speakers"]))
        assert set(meta["new_speakers"]) <= in_current and in_current & in_history
        assert len(meta["history"]) == meta["history_takes"]


def test_expected_seconds_reads_kana_and_hangul_faster_than_chinese():
    zh = v4.expected_seconds("[x]我们明天见", "我们明天见")
    ja = v4.expected_seconds("[x]あしたあおう", "あしたあおう")
    assert zh == pytest.approx(5 / 4.5) and ja == pytest.approx(6 * v4.KANA_UNIT / 4.5)
    assert v4.expected_seconds("[x][laughs]好", "好") == pytest.approx(1 / 4.5 + 0.5)


def test_every_bank_passes_check_py():
    files = sorted(str(p) for p in v4.BANKS.iterdir() if p.suffix in (".txt", ".tsv"))
    assert len(files) == 3 + 3 + 6 + 16 + 1
    done = subprocess.run([sys.executable, str(v4.BANKS / "check.py"), *files], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


def test_tiered_qc_never_rejects_a_signal_row_by_mandarin_cer():
    ok = {"status": "ok", "finish_reason": "eos", "duration_s": 4.0}
    clean = {"flagged": False, "reasons": []}
    foreign = {"meta": {"qc": "signal", "expected_seconds": 4.0}}
    mandarin = {"meta": {"qc": "cer", "expected_seconds": 4.0}}
    assert v4_qc.judge(foreign, ok, clean, {"cer": 0.95})[0] == []
    assert v4_qc.judge({"meta": {"qc": "cer_relaxed", "expected_seconds": 4.0}}, ok, clean, {"cer": 0.95})[0] == []
    assert v4_qc.judge(mandarin, ok, clean, {"cer": 0.05})[0] == []
    assert v4_qc.judge(mandarin, ok, clean, {"cer": 0.2})[0] and v4_qc.judge(mandarin, ok, clean, None)[0]
    assert v4_qc.judge(foreign, {**ok, "duration_s": 1.0}, clean, None)[0]  # 0.25x: cut short
    assert v4_qc.judge(foreign, {**ok, "duration_s": 10.0}, clean, None)[0]  # 2.5x: rambling
    assert v4_qc.judge(foreign, {**ok, "finish_reason": "length"}, clean, None)[0]
    assert v4_qc.judge(foreign, ok, {"flagged": True, "reasons": ["silence"]}, None)[0]
    assert v4_qc.judge(foreign, ok, None, None)[0]


def test_apply_appends_one_error_line_per_rejected_take_and_writes_a_summary(tmp_path):
    run = tmp_path / "run"
    (run / "scores").mkdir(parents=True)
    reqs = [{"id": f"r{i}", "meta": {"qc": qc, "kind": kind, "expected_seconds": 2.0}}
            for i, (qc, kind) in enumerate([("signal", "dialect"), ("signal", "dialect"), ("cer", "emotion")])]
    results = [{"id": "r0", "status": "ok", "finish_reason": "eos", "duration_s": 2.0},
               {"id": "r1", "status": "ok", "finish_reason": "eos", "duration_s": 9.0},
               {"id": "r2", "status": "ok", "finish_reason": "eos", "duration_s": 2.2}]
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs), encoding="utf-8")
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    (run / "scores" / "signal.jsonl").write_text("".join(json.dumps({"id": f"r{i}", "flagged": False, "reasons": []}) + "\n"
                                                         for i in range(3)), encoding="utf-8")
    (run / "scores" / "cer.jsonl").write_text(json.dumps({"id": "r2", "cer": 0.5}) + "\n", encoding="utf-8")
    summary = v4_qc.apply(run)
    assert summary["kept"] == {"dialect": 1} and summary["rejected"] == {"dialect": 1, "emotion": 1}
    lines = [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [l["id"] for l in lines[3:]] == ["r1", "r2"] and all(l["error_kind"] == "qc" for l in lines[3:])
    assert (run / "scores" / "v4_qc.json").is_file()


class _PlainWriter:
    def __init__(self, out):
        self.f = open(out, "wb")

    def write(self, data):
        return self.f.write(data)

    def close(self):
        self.f.close()


def test_pack_holds_codes_ref_codes_and_jsonl_but_no_audio(tmp_path):
    run = tmp_path / "v4-run-a"
    for sub in ("codes", "ref_codes", "wavs"):
        (run / sub).mkdir(parents=True)
    np.save(run / "codes" / "x.npy", np.zeros((10, 3), dtype=np.int16))
    np.save(run / "ref_codes" / "r.npy", np.zeros((10, 2), dtype=np.int16))
    (run / "wavs" / "x.wav").write_bytes(b"RIFF")
    for name in ("requests.jsonl", "results.jsonl", "run.json"):
        (run / name).write_text("{}\n", encoding="utf-8")
    out = tmp_path / "corpus.tar.zst"
    info = v4.pack([run], out, writer=_PlainWriter)
    with tarfile.open(out) as tar:
        names = set(tar.getnames())
    assert {"v4-run-a/codes/x.npy", "v4-run-a/ref_codes/r.npy", "v4-run-a/requests.jsonl", "v4-run-a/results.jsonl",
            "manifest.json"} <= names
    assert not any(n.endswith(".wav") for n in names) and info["files"]["v4-run-a"] == {"codes": 1, "ref_codes": 1}
    with pytest.raises(v4.UsageError):
        v4.pack([run], out, writer=_PlainWriter)


def test_remap_moves_every_reference_to_the_teacher_machine_root(built, sources):
    rows = json.loads(json.dumps(built[0][:20] + built[1][:5]))
    rows[1]["references"] = rows[0]["references"]  # shared, as a scene and its history parts share one list
    n = v4.remap_references(rows, [sources["run"]], ["/content/work/a3-run"])
    assert n == sum(len(r["references"]) for r in rows) - len(rows[0]["references"])
    assert all(ref["audio_path"].startswith("/content/work/a3-run/") for r in rows for ref in r["references"])
    with pytest.raises(v4.UsageError):
        v4.remap_references(rows, [sources["run"]], ["/x"])


def test_wav_clips_count_the_codec_frames_from_the_wav_length_and_skip_rejected_ids(tmp_path):
    import soundfile as sf

    run = tmp_path / "run"
    (run / "wavs").mkdir(parents=True)
    lengths = {"a": (44100, 2048 * 10), "b": (44100, 2048 * 10 + 1), "c": (16000, 16000), "d": (44100, 5000)}
    for uid, (sr, n) in lengths.items():
        sf.write(run / "wavs" / f"{uid}.wav", np.zeros(n, dtype=np.float32), sr)
    reqs = [{"id": u, "text": "你好", "meta": {"speaker": "S1"}} for u in lengths]
    results = [{"id": u, "status": "ok", "wav": f"wavs/{u}.wav"} for u in lengths]
    results.append({"id": "d", "status": "error", "error_kind": "qc"})
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs), encoding="utf-8")
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    clips = {c.id: c.frames for c in v4.wav_clips([run])["S1"]}
    assert clips == {"a": 10, "b": 11, "c": 22}  # 16 kHz: 16000 -> 44100 samples -> ceil(44100 / 2048) = 22

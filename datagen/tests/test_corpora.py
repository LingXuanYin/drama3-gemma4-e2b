"""datagen/real_corpora.py：每个语料 adapter 的索引行；index 子命令；build-run / dedup 从索引读；dedup 的批量路径。

每个测试都用 tmp_path 里的小布局（几段短 wav、一个假 transcript 或 tsv），不碰真实语料。
"""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from datagen import real_speech
from datagen.real_corpora import build_index, read_index
from d3eval.runfiles import RunDir


def _tone(seconds: float, sr: int = 16000, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write(path: Path, x, sr: int = 16000, fmt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, format=fmt)
    return path


def test_aishell3_rows_keep_the_old_ids_and_prefix_the_speaker(tmp_path):
    root = tmp_path / "a3"
    _write(root / "train" / "wav" / "SSB0001" / "SSB00010001.wav", _tone(4.0))
    _write(root / "test" / "wav" / "SSB0002" / "SSB00020001.wav", _tone(1.0))
    (root / "train" / "content.txt").write_text("SSB00010001.wav\t你 ni3 好 hao3\n", encoding="utf-8")
    (root / "test" / "content.txt").write_text("SSB00020001.wav\t谢 xie4\n", encoding="utf-8")
    (root / "spk-info.txt").write_text("# header\nSSB0001\tB\tfemale\tsouth\n", encoding="utf-8")
    rows = sorted(build_index("aishell3", root, workers=2), key=lambda r: r["utt"])
    assert [r["utt"] for r in rows] == ["a3-SSB00010001", "a3-SSB00020001"]
    first, second = rows
    assert first == {"utt": "a3-SSB00010001", "corpus": "aishell3", "license": "Apache-2.0", "speaker": "a3-SSB0001",
                     "split": "train", "wav": (root / "train" / "wav" / "SSB0001" / "SSB00010001.wav").as_posix(),
                     "text": "你好", "duration_s": 4.0, "accent": "south"}
    assert second["split"] == "test" and second["text"] == "谢" and second["accent"] is None
    assert "cer_text" not in first


def test_aishell1_rows_join_the_words_and_accept_either_root(tmp_path):
    base = tmp_path / "parent" / "data_aishell"
    (base / "transcript").mkdir(parents=True)
    (base / "transcript" / "aishell_transcript_v0.8.txt").write_text(
        "BAC009S0002W0122 而 对 楼市 成交\nBAC009S0002W0123 也 许\n", encoding="utf-8")
    _write(base / "wav" / "train" / "S0002" / "BAC009S0002W0122.wav", _tone(2.0))
    _write(base / "wav" / "dev" / "S0002" / "BAC009S0002W0123.wav", _tone(1.5))
    for root in (tmp_path / "parent", base):  # ROOT 是 data_aishell 或它的上一级，结果一样
        rows = sorted(build_index("aishell1", root, workers=2), key=lambda r: r["utt"])
        assert [r["utt"] for r in rows] == ["a1-BAC009S0002W0122", "a1-BAC009S0002W0123"]
        assert rows[0] == {"utt": "a1-BAC009S0002W0122", "corpus": "aishell1", "license": "Apache-2.0",
                           "speaker": "a1-S0002", "split": "train",
                           "wav": (base / "wav" / "train" / "S0002" / "BAC009S0002W0122.wav").as_posix(),
                           "text": "而对楼市成交", "duration_s": 2.0, "accent": None}
        assert rows[1]["split"] == "dev" and rows[1]["text"] == "也许"


def test_commonvoice_rows_skip_down_voted_and_add_simplified_cer_text(tmp_path):
    pytest.importorskip("zhconv")  # eval env
    root = tmp_path / "cv"
    header = "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes\tgender\taccents\tlocale\tsegment\n"
    for locale, sentences in (("zh-CN", [("c1", "common_voice_zh-CN_1.mp3", "我们是中国人", 0, "")]),
                              ("zh-TW", [("c1", "common_voice_zh-TW_2.mp3", "這是測試句子", 0, "Mandarin"),
                                         ("c3", "common_voice_zh-TW_3.mp3", "不要的句子", 1, ""),
                                         ("c1", "common_voice_zh-TW_4.mp3", "没有音频", 0, "")])):
        rows = [f"{c}\t{p}\tsid\t{s}\t1\t{d}\tmale\t{a}\t{locale}\t" for c, p, s, d, a in sentences]
        (root / locale).mkdir(parents=True)
        (root / locale / "validated.tsv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
        for _, path, _, _, _ in sentences[:2]:  # the third zh-TW row has no clip on disk
            _write(root / locale / "clips" / path, _tone(4.0), fmt="MP3")
    rows = build_index("commonvoice", root, workers=2)
    assert [r["utt"] for r in rows] == ["cv-common_voice_zh-CN_1", "cv-common_voice_zh-TW_2"]  # down-voted and clip-less rows gone
    cn, tw = rows
    assert cn["license"] == "CC0-1.0" and cn["corpus"] == "commonvoice" and cn["split"] == "validated"
    assert cn["text"] == cn["cer_text"] == "我们是中国人" and cn["accent"] is None
    assert tw["text"] == "這是測試句子" and tw["cer_text"] == "这是测试句子" and tw["accent"] == "Mandarin"
    assert abs(tw["duration_s"] - 4.0) < 0.1
    # 同一个 client_id 得到同一个 speaker；speaker 是 cv- 加 12 位十六进制
    assert cn["speaker"].startswith("cv-") and len(cn["speaker"]) == 15
    assert tw["speaker"] == cn["speaker"]


def test_wenetspeech4tts_rows_have_no_speaker(tmp_path):
    root = tmp_path / "ws4"
    package = root / "WenetSpeech4TTS_Premium_0"
    _write(package / "wavs" / "X0000000021_240514196_S00041.wav", _tone(3.0))
    (package / "txts").mkdir()
    (package / "txts" / "X0000000021_240514196_S00041.txt").write_text(
        "X0000000021_240514196_S00041\t你 好 世界\n\t0.00 0.20 0.40\n", encoding="utf-8")
    _write(package / "wavs" / "X0000000022_1_S00001.wav", _tone(3.0))  # no transcript: not indexed
    rows = build_index("wenetspeech4tts", root, workers=2)
    assert rows == [{"utt": "ws4-X0000000021_240514196_S00041", "corpus": "wenetspeech4tts", "license": "CC-BY-NC-4.0",
                     "speaker": None, "split": "Premium",
                     "wav": (package / "wavs" / "X0000000021_240514196_S00041.wav").as_posix(),
                     "text": "你好世界", "duration_s": 3.0, "accent": None}]


def test_index_command_then_build_run_from_two_indexes_skips_null_speakers(tmp_path):
    pytest.importorskip("zhconv")  # eval env
    cv = tmp_path / "cv"
    (cv / "zh-CN" / "clips").mkdir(parents=True)
    rows = ["c1\tcommon_voice_zh-CN_1.mp3\ts\t我们是中国人\t1\t0\tmale\t\tzh-CN\t",
            "c1\tcommon_voice_zh-CN_2.mp3\ts\t这是测试句子\t1\t0\tmale\t\tzh-CN\t"]
    (cv / "zh-CN" / "validated.tsv").write_text("client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes\tgender\taccents\tlocale\tsegment\n"
                                                + "\n".join(rows) + "\n", encoding="utf-8")
    for name in ("common_voice_zh-CN_1.mp3", "common_voice_zh-CN_2.mp3"):
        _write(cv / "zh-CN" / "clips" / name, _tone(4.0), fmt="MP3")
    ws = tmp_path / "ws4"
    _write(ws / "WenetSpeech4TTS_Basic_0" / "wavs" / "a.wav", _tone(4.0))
    (ws / "WenetSpeech4TTS_Basic_0" / "txts").mkdir()
    (ws / "WenetSpeech4TTS_Basic_0" / "txts" / "a.txt").write_text("a\t你好\n", encoding="utf-8")
    cv_index, ws_index = tmp_path / "cv.jsonl", tmp_path / "ws4.jsonl"
    assert real_speech.main(["index", "--corpus", "commonvoice", "--root", str(cv), "--out", str(cv_index)]) == 0
    assert real_speech.main(["index", "--corpus", "wenetspeech4tts", "--root", str(ws), "--out", str(ws_index)]) == 0
    out = tmp_path / "run"
    assert real_speech.main(["build-run", "--index", str(cv_index), "--index", str(ws_index), "--out", str(out)]) == 0
    items = [json.loads(line) for line in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(items) == 2  # the WenetSpeech4TTS row has no speaker: never a target, never a reference
    assert {i["id"] for i in items} == {"cv-common_voice_zh-CN_1", "cv-common_voice_zh-CN_2"}
    assert sf.info(str(out / "wavs" / "cv-common_voice_zh-CN_1.wav")).format == "WAV"  # the mp3 clip was decoded
    for item in items:
        assert item["meta"]["ref_source"] == "commonvoice" and item["meta"]["dataset"] == "commonvoice"
        assert item["meta"]["cer_text"] == item["text"]
        assert Path(item["references"][0]["audio_path"]).stem != item["id"][3:]
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["dataset"] == "commonvoice"
    assert len(read_index([cv_index, ws_index])) == 3


def _stub_embedder(calls: list):
    """没有模型：embedding 是 16 个采样（每 4000 个取一个）。整条是常数 v 的音频，embedding 就是 v 的 16 倍向量。"""

    class Stub:
        fingerprint = "stub"

        def embed_fixed_batch(self, x):
            calls.append(x.shape)
            return x[:, ::4000][:, :16].astype(np.float64)

    return Stub()


def test_dedup_batched_path_crops_to_four_seconds_and_excludes_the_matching_speaker(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr("d3eval.speaker.embedder.open_embedder", lambda device="cpu": _stub_embedder(calls))
    root = tmp_path / "a3"
    rows = []
    for speaker, level in (("SSB0001", 0.3), ("SSB0002", -0.3)):  # SSB0001 sounds like the prompt, SSB0002 does not
        for k, seconds in enumerate([6.0, 2.0, 5.0], 1):
            _write(root / "train" / "wav" / speaker / f"{speaker}{k:04d}.wav", np.full(int(16000 * seconds), level, np.float32))
            rows.append(f"{speaker}{k:04d}.wav\t你 ni3 好 hao3\n")
    (root / "train" / "content.txt").write_text("".join(rows), encoding="utf-8")
    prompt = _write(tmp_path / "meta" / "prompt" / "p.wav", np.full(16000 * 3, 0.3, np.float32))
    prompt_b = _write(tmp_path / "refs" / "extra.wav", np.full(8000, 0.3, np.float32), sr=8000)  # 8 kHz: resampled to 16 kHz
    (tmp_path / "meta" / "meta.lst").write_text(f"u1|你好|prompt/p.wav\n", encoding="utf-8")
    (tmp_path / "refs.lst").write_text(f"{prompt_b}\n", encoding="utf-8")
    index = tmp_path / "a3.jsonl"
    assert real_speech.main(["index", "--corpus", "aishell3", "--root", str(root), "--out", str(index)]) == 0
    out = tmp_path / "exclude.json"
    assert real_speech.main(["dedup", "--index", str(index), "--testzh-meta", str(tmp_path / "meta" / "meta.lst"),
                             "--refs-list", str(tmp_path / "refs.lst"), "--out", str(out), "--batch", "2"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["excluded"] == ["a3-SSB0001"]
    assert report["test_prompts"] == 2
    assert report["max_cosine"]["a3-SSB0002"] < 0
    # 2 prompts + 2 speakers x 3 clips = 8 clips at batch 2: four forwards, each [2, 64000], no per-clip calls
    assert calls == [(2, 64000)] * 4
    assert prompt.is_file()


def test_fixed_length_centre_crops_and_repeat_pads():
    from d3eval.speaker.embedder import fixed_length

    assert fixed_length(np.arange(10), 4).tolist() == [3, 4, 5, 6]
    assert fixed_length(np.arange(3), 7).tolist() == [0, 1, 2, 0, 1, 2, 0]
    assert fixed_length(np.arange(4), 4).tolist() == [0, 1, 2, 3]


def test_build_index_rejects_unknown_corpus_at_argparse(tmp_path):
    with pytest.raises(SystemExit):
        real_speech.main(["index", "--corpus", "invalid_corpus", "--root", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])


def _run_dir(path: Path, ids: dict[str, str]) -> RunDir:
    """一个运行目录：每个 id 一条请求、一条 ok 结果（wav 是 1 s 的 _tone，除非调用方先写了别的）。"""
    run = RunDir(path)
    run.write_run({"backend": "teacher-batch", "checkpoint": None, "model_tag": "test", "dataset": "test"})
    (path / "wavs").mkdir(parents=True, exist_ok=True)
    run.append_requests([{"id": i, "text": t, "references": [], "previous_takes": [], "sampling": {}, "meta": {"cer_text": t}}
                         for i, t in ids.items()])
    for i in ids:
        if not run.wav_path(i).is_file():
            _write(run.wav_path(i), _tone(1.0))
        run.append_result({"id": i, "status": "ok", "wav": run.wav_relpath(i), "finish_reason": "eos", "completion_tokens": None,
                           "sample_rate": 16000, "duration_s": 1.0, "elapsed_s": None, "error_kind": None, "attempts": 1, "error": None})
    return run


def test_shards_are_disjoint_and_cover_all_ids():
    from d3eval.runfiles import in_shard, parse_shard

    ids = [f"a3-SSB{k:08d}" for k in range(300)]
    parts = [{i for i in ids if in_shard(i, (k, 3))} for k in range(3)]
    assert sum(len(p) for p in parts) == len(ids)
    assert set().union(*parts) == set(ids)
    assert all(parts[a].isdisjoint(parts[b]) for a in range(3) for b in range(a + 1, 3))
    assert all(len(p) > 60 for p in parts)  # sha256 spreads them about evenly
    assert parse_shard("1/3") == (1, 3)
    for bad in ("3/3", "-1/3", "1", "a/2", "0/0"):
        with pytest.raises(ValueError):
            parse_shard(bad)
    with pytest.raises(SystemExit):  # argparse refuses the value before the run dir is opened
        real_speech.main(["qc-cer", "--run", "unused", "--shard", "3/3"])


def test_merge_shards_appends_each_shards_new_rows_and_refuses_an_id_changed_twice(tmp_path):
    import shutil

    from d3eval.runfiles import read_jsonl

    ids = {f"a3-{k}": "你好" for k in range(4)}
    into = _run_dir(tmp_path / "into", ids)
    # 两个分片副本：各自是 into 的拷贝，各自改了不同的 id（编码 + 打分 + codes）
    shard_a, shard_b = tmp_path / "shard-a", tmp_path / "shard-b"
    shutil.copytree(into.path, shard_a)
    shutil.copytree(into.path, shard_b)
    for shard in (shard_a, shard_b):  # encode records the teacher checkpoint in the run.json of its copy
        RunDir(shard).write_run({**RunDir(shard).read_run(), "checkpoint": "/ck/teacher"})
    for shard, uid, tokens in ((shard_a, "a3-0", 5), (shard_b, "a3-1", 7)):
        RunDir(shard).append_result({"id": uid, "status": "ok", "wav": f"wavs/{uid}.wav", "finish_reason": "eos",
                                     "completion_tokens": tokens, "sample_rate": 16000, "duration_s": 1.0, "elapsed_s": None,
                                     "error_kind": None, "attempts": 1, "error": None})
        (shard / "scores").mkdir(exist_ok=True)
        (shard / "scores" / "cer.jsonl").write_text(json.dumps({"id": uid, "cer": 0.0}) + "\n", encoding="utf-8")
        (shard / "codes").mkdir(exist_ok=True)
        (shard / "codes" / f"{uid}.npy").write_bytes(f"codes-{uid}".encode())
    merge = ["merge-shards", "--into", str(into.path), "--from", str(shard_a), "--from", str(shard_b)]
    assert real_speech.main(merge) == 0
    latest = into.latest_results()
    assert latest["a3-0"]["completion_tokens"] == 5 and latest["a3-1"]["completion_tokens"] == 7
    assert latest["a3-2"]["completion_tokens"] is None
    assert [r["id"] for r in into.read_results()].count("a3-0") == 2  # appended, not rewritten
    assert {r["id"] for r in read_jsonl(into.path / "scores" / "cer.jsonl")} == {"a3-0", "a3-1"}
    assert (into.path / "codes" / "a3-0.npy").read_bytes() == b"codes-a3-0"
    assert not (into.path / "codes" / "a3-2.npy").exists()
    before = len(into.read_results())
    assert real_speech.main(merge) == 0
    assert len(into.read_results()) == before  # merging again adds nothing
    assert into.read_run()["checkpoint"] == "/ck/teacher"  # extract_targets' _check_run reads it from here

    # 两个分片都改了同一个 id：拒绝，什么都不写
    into2 = _run_dir(tmp_path / "into2", {"a3-3": "你好"})
    shard_c, shard_d = tmp_path / "shard-c", tmp_path / "shard-d"
    shutil.copytree(into2.path, shard_c)
    shutil.copytree(into2.path, shard_d)
    for shard in (shard_c, shard_d):
        RunDir(shard).append_result({"id": "a3-3", "status": "error", "wav": None, "finish_reason": None, "error_kind": "qc",
                                     "error": "x", "attempts": 1})
    with pytest.raises(SystemExit):
        real_speech.main(["merge-shards", "--into", str(into2.path), "--from", str(shard_c), "--from", str(shard_d)])
    assert len(into2.read_results()) == 1


def test_signal_check_flags_bad_audio_and_reject_signal_keeps_and_restores_the_right_rows(tmp_path, capsys):
    from d3eval.runfiles import read_jsonl

    speech = np.concatenate([np.concatenate([_tone(0.3), np.zeros(1600, np.float32)]) for _ in range(8)])  # 3.2 s, 0.1 s pauses
    lead = np.concatenate([np.zeros(16000 * 5, np.float32), speech])  # 5 s of silence first
    rng = np.random.default_rng(0)
    noise = (0.1 * rng.standard_normal(16000 * 5)).astype(np.float32)  # steady for 5 s
    run = _run_dir(tmp_path / "run", {"good": "你好", "lead": "你好", "noise": "你好", "mid": "你好"})
    _write(run.wav_path("good"), speech)
    _write(run.wav_path("mid"), speech)
    _write(run.wav_path("lead"), lead)
    _write(run.wav_path("noise"), noise)
    (run.path / "scores").mkdir()
    cer = {"good": 0.0, "lead": 0.0, "noise": 0.2, "mid": 0.2}
    (run.path / "scores" / "cer.jsonl").write_text(
        "".join(json.dumps({"id": i, "cer": c}) + "\n" for i, c in cer.items()), encoding="utf-8")
    assert real_speech.main(["reject", "--run", str(run.path), "--max-cer", "0.1"]) == 0  # CER alone: noise and mid go
    with pytest.raises(SystemExit):  # --signal before signal-check: refuses, nothing is appended
        real_speech.main(["reject", "--run", str(run.path), "--signal"])

    # signal-check reads the last ok take of every id, including the two the CER rule just rejected
    assert real_speech.main(["signal-check", "--run", str(run.path), "--workers", "2"]) == 0
    flags = {r["id"]: r for r in read_jsonl(run.path / "scores" / "signal.jsonl")}
    assert set(flags) == {"good", "lead", "noise", "mid"}
    assert flags["good"]["flagged"] is False and flags["good"]["reasons"] == []
    assert flags["mid"]["flagged"] is False
    assert flags["lead"]["flagged"] is True and "long_silence" in flags["lead"]["reasons"]
    assert flags["noise"]["flagged"] is True and "long_noise" in flags["noise"]["reasons"]

    assert real_speech.main(["reject", "--run", str(run.path), "--max-cer", "0.1", "--signal"]) == 0
    latest = run.latest_results()
    assert latest["good"]["status"] == "ok"
    assert latest["lead"]["error_kind"] == "qc" and "signal: long_silence" in latest["lead"]["error"]
    assert latest["noise"]["status"] == "error" and latest["mid"]["status"] == "error"
    # a plain reject does not undo a signal rejection
    assert real_speech.main(["reject", "--run", str(run.path), "--max-cer", "0.1"]) == 0
    assert run.latest_results()["lead"]["status"] == "error"
    # a relaxed CER with --signal restores mid (CER now passes, signal clean) but not noise or lead (signal flagged)
    assert real_speech.main(["reject", "--run", str(run.path), "--max-cer", "0.5", "--signal"]) == 0
    latest = run.latest_results()
    assert latest["mid"]["status"] == "ok"
    assert latest["noise"]["status"] == "error" and latest["lead"]["status"] == "error"
    assert "rejected 0 of 4, restored 1" in capsys.readouterr().out


def test_extract_targets_takes_a_shard_and_partitions_the_requests():
    pytest.importorskip("fish_speech")  # teacher.extract_targets needs the teacher/student env
    from d3eval.runfiles import shard_rows
    from teacher import extract_targets

    rows = [{"id": f"a3-{k}"} for k in range(90)]
    assert extract_targets._parse_args(["--run", "r", "--out", "o", "--checkpoint", "c", "--shard", "2/3"]).shard == (2, 3)
    assert extract_targets._parse_args(["--run", "r", "--out", "o", "--checkpoint", "c"]).shard is None
    kept = [shard_rows(rows, (k, 3)) for k in range(3)]
    assert sorted(r["id"] for part in kept for r in part) == sorted(r["id"] for r in rows)
    assert shard_rows(rows, None) is rows


def test_merge_refuses_a_shard_row_that_would_undo_a_later_reject_on_into(tmp_path):
    import shutil

    into = _run_dir(tmp_path / "into", {"a3-0": "你好"})
    shard = tmp_path / "shard"
    shutil.copytree(into.path, shard)
    RunDir(shard).append_result({"id": "a3-0", "status": "ok", "wav": "wavs/a3-0.wav", "finish_reason": "eos",
                                 "completion_tokens": 5, "error_kind": None, "attempts": 1, "error": None})
    into.append_result({"id": "a3-0", "status": "error", "error_kind": "qc", "error": "rejected", "attempts": 1})
    before = len(into.read_results())
    with pytest.raises(SystemExit):
        real_speech.main(["merge-shards", "--into", str(into.path), "--from", str(shard)])
    assert len(into.read_results()) == before and into.latest_results()["a3-0"]["status"] == "error"


def test_build_run_refuses_an_exclude_file_from_the_other_entry_point(tmp_path):
    from datagen.tests.test_real_speech import _corpus

    root = tmp_path / "a3"
    _corpus(root)
    exclude = tmp_path / "exclude.json"
    exclude.write_text(json.dumps({"excluded": ["a3-SSB0001"]}), encoding="utf-8")  # --index ids, used with --aishell3
    with pytest.raises(SystemExit):
        real_speech.main(["build-run", "--aishell3", str(root), "--out", str(tmp_path / "run"), "--exclude", str(exclude)])

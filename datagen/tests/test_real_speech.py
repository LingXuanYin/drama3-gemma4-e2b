import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from datagen import real_speech
from d3eval.runfiles import RunDir


class StubCodec(nn.Module):
    """The codec as encode_with_codec sees it: a sample rate, one parameter, encode(audios, lengths) -> ([B, codebooks, T], _)."""

    sample_rate = 16000

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = 0  # clips encoded (a batched call counts each clip)
        self.batches = []

    def encode(self, audios, lengths):
        """Causal like the real codec: frame t depends only on samples [t*2048, (t+1)*2048)."""
        self.calls += audios.shape[0]
        self.batches.append(audios.shape[0])
        frames = max(1, -(-audios.shape[-1] // 2048))
        padded = torch.nn.functional.pad(audios[:, 0], (0, frames * 2048 - audios.shape[-1]))
        energy = (padded.reshape(audios.shape[0], frames, 2048).abs().sum(-1) * 1000).long() % 1000
        codes = energy[:, None, :] + torch.arange(10)[None, :, None]
        return codes, torch.clamp(-(-lengths // 2048), min=1)


@pytest.fixture
def stub_codec(monkeypatch):
    pytest.importorskip("fish_speech")  # teacher.engine needs the teacher env
    codec = StubCodec()
    loaded = []

    def fake_load_codec(path, device, dtype):
        loaded.append((Path(path), device, dtype))
        return codec

    monkeypatch.setattr("teacher.engine.load_codec", fake_load_codec)
    monkeypatch.setattr("teacher.batch_generate._load_engine", lambda *a, **k: pytest.fail("encode must not load the LLM"))
    return codec, loaded


def _corpus(root):
    (root / "train" / "wav" / "SSB0001").mkdir(parents=True)
    lines = []
    for k, seconds in enumerate([4.0, 5.0, 2.5, 13.0, 1.0], 1):
        name = f"SSB0001{k:04d}"
        sf.write(root / "train" / "wav" / "SSB0001" / f"{name}.wav", np.zeros(int(16000 * seconds), np.float32), 16000)
        lines.append(f"{name}.wav\t你 ni3 好 hao3")
    (root / "train" / "content.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "spk-info.txt").write_text("# header\nSSB0001\tB\tfemale\tsouth\n", encoding="utf-8")


def test_build_run_pairs_each_target_with_another_clip_and_reject_drops_bad_ones(tmp_path, stub_codec):
    codec, loaded = stub_codec
    root = tmp_path / "a3"
    _corpus(root)
    out = tmp_path / "run"
    assert real_speech.main(["build-run", "--aishell3", str(root), "--out", str(out)]) == 0
    requests = [json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    # targets 2-12 s: clips 1, 2, 3; refs 3-10 s: clips 1, 2; every target gets a different clip as its reference
    assert sorted(r["id"] for r in requests) == ["a3-SSB00010001", "a3-SSB00010002", "a3-SSB00010003"]
    for r in requests:
        assert r["text"] == "你好" and r["meta"]["accent"] == "south"
        assert Path(r["references"][0]["audio_path"]).stem != r["id"][3:]
        assert (out / "wavs" / f"{r['id']}.wav").is_file()
    json.loads((out / "run.json").read_text(encoding="utf-8"))
    (out / "scores").mkdir()
    (out / "scores" / "cer.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "cer": c}) for r, c in zip(requests, [0.0, 0.2, 0.0])) + "\n", encoding="utf-8")
    assert real_speech.main(["reject", "--run", str(out)]) == 0

    kept = sorted([requests[0]["id"], requests[2]["id"]])
    latest = RunDir(out).latest_results()
    assert sorted(i for i, r in latest.items() if r["status"] == "ok") == kept
    assert real_speech.main(["encode", "--run", str(out), "--checkpoint", "T", "--device", "cpu"]) == 0
    assert sorted(p.stem for p in (out / "codes").glob("*.npy")) == kept
    latest = RunDir(out).latest_results()
    assert all(latest[i]["completion_tokens"] > 0 for i in kept)
    for i in kept:
        assert np.load(out / "codes" / f"{i}.npy").shape == (10, latest[i]["completion_tokens"])
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["checkpoint"] == "T"
    # only the codec was loaded, from the checkpoint's codec.pth, in bf16 (what Engine.load does)
    assert loaded == [(Path("T/codec.pth"), "cpu", torch.bfloat16)]
    assert codec.calls == len(kept)


def test_encode_again_only_encodes_rows_that_lost_their_completion_tokens(tmp_path, stub_codec):
    codec, _ = stub_codec
    root = tmp_path / "a3"
    _corpus(root)
    out = tmp_path / "run"
    real_speech.main(["build-run", "--aishell3", str(root), "--out", str(out)])
    assert real_speech.main(["encode", "--run", str(out), "--checkpoint", "T", "--device", "cpu"]) == 0
    assert codec.calls == 3
    # a crash after the codes file but before the result line: the latest ok row has no completion_tokens
    first = RunDir(out).read_results()[0]
    RunDir(out).append_result({**first, "completion_tokens": None})
    codec.calls = 0
    assert real_speech.main(["encode", "--run", str(out), "--checkpoint", "T", "--device", "cpu"]) == 0
    assert codec.calls == 1
    assert RunDir(out).latest_results()[first["id"]]["completion_tokens"] > 0


def _qc_run(tmp_path):
    """Four ok rows: A right, B 1 of 6 characters wrong, C empty audio, E with no model output; D is unreadable."""
    run = RunDir(tmp_path / "run")
    (run.path / "wavs").mkdir(parents=True)
    run.write_run({"backend": "teacher-batch", "checkpoint": None})
    texts = {"A": "你好世界", "B": "今天天气不好"}  # what the model says; B differs from its ref in one char, E gets nothing
    refs = {"A": "你好世界", "B": "今天天气很好", "C": "你好", "E": "再见", "D": "谢谢"}
    items, results = [], []
    for uid in ["A", "B", "C", "D", "E"]:
        rel = f"wavs/a3-{uid}.wav"
        if uid == "C":
            sf.write(run.path / rel, np.zeros(0, np.float32), 16000)
        elif uid == "D":
            (run.path / rel).write_bytes(b"not audio")
        else:
            sf.write(run.path / rel, np.zeros(16000 * 2, np.float32), 16000)
        items.append({"id": f"a3-{uid}", "text": refs.get(uid, ""), "meta": {"cer_text": refs[uid]}})
        results.append({"id": f"a3-{uid}", "status": "ok", "wav": rel, "completion_tokens": None})
    run.append_requests(items)
    for row in results:
        run.append_result(row)
    return run, texts


class FakeParaformer:
    """Returns the rows in reverse and leaves out one key, so the mapping has to go by key and handle a missing result."""

    def __init__(self, texts):
        self.texts = texts
        self.calls = []

    def generate(self, input, batch_size, batch_size_s):
        self.calls.append((list(input), batch_size, batch_size_s))
        stems = [Path(p).stem for p in input]
        return [{"key": s, "text": self.texts[s[3:]], "timestamp": [[0, 100]]}  # funasr keys are the file stems
                for s in reversed(stems) if s[3:] in self.texts]


def test_qc_cer_batches_by_key_scores_like_cer_py_and_reject_reads_it(tmp_path, monkeypatch):
    pytest.importorskip("zhconv")
    pytest.importorskip("jiwer")
    run, texts = _qc_run(tmp_path)
    fake = FakeParaformer(texts)
    monkeypatch.setattr("d3eval.cer.open_paraformer", lambda device, threads, *a, **k: fake)

    assert real_speech.main(["qc-cer", "--run", str(run.path), "--device", "cpu", "--batch", "8"]) == 0

    # one batch for the three clips with speech (A, B, E); the empty clip never reaches the model
    assert fake.calls == [([str(run.path / f"wavs/a3-{u}.wav") for u in "ABE"], 8, 300)]  # batch_size = --batch
    rows = {r["id"]: r for r in map(json.loads, (run.scores_dir / "cer.jsonl").read_text(encoding="utf-8").splitlines())}
    assert sorted(rows) == ["a3-A", "a3-B", "a3-C", "a3-E"]  # D (unreadable) has no row
    assert rows["a3-A"]["cer"] == 0.0 and rows["a3-A"]["hyp_text"] == "你好世界"
    assert rows["a3-B"]["cer"] == pytest.approx(1 / 6)  # one of six characters substituted
    assert rows["a3-C"]["empty_audio"] is True and rows["a3-C"]["cer"] == 1.0
    assert rows["a3-E"]["cer"] == 1.0 and rows["a3-E"]["hyp_text"] == ""  # no model output: scored as empty
    for r in rows.values():
        assert {"id", "cer", "hyp_text", "ref_norm", "hyp_norm"} <= set(r)

    assert real_speech.main(["reject", "--run", str(run.path), "--max-cer", "0.5"]) == 0
    latest = RunDir(run.path).latest_results()
    assert sorted(i for i, r in latest.items() if r["status"] == "ok") == ["a3-A", "a3-B"]


def _row(ref, hyp, ins=0, dele=0, sub=0):
    return {
        "cer": (ins + dele + sub) / len(ref),
        "ref_norm": " ".join(ref),
        "hyp_norm": "   ".join(hyp),
        "ins": ins,
        "del": dele,
        "sub": sub,
        "ref_len": len(ref),
    }


def test_qc_errors_forgive_homophones_and_with_fuzzy_also_accent_readings():
    pytest.importorskip("pypinyin")
    # 「在」->「再」：同音（zai4），只是写成了别的字
    assert real_speech.qc_errors(_row("我在家", "我再家", sub=1)) == 1
    assert real_speech.qc_errors(_row("我在家", "我再家", sub=1), "homophone") == 0
    # 「是」shi ->「四」si：平翘舌，模糊音才放过；「家」->「大」读音不同，三档都算错
    assert real_speech.qc_errors(_row("是的", "四的", sub=1), "homophone") == 1
    assert real_speech.qc_errors(_row("是的", "四的", sub=1), "fuzzy") == 0
    assert real_speech.qc_errors(_row("我在家", "我在大", sub=1), "fuzzy") == 1
    # 漏字照算
    assert real_speech.qc_errors(_row("我在家", "我家", dele=1), "fuzzy") == 1


def test_qc_errors_handles_triple_spaced_paraformer_hyp_norm_rows():
    pytest.importorskip("pypinyin")
    # Real Paraformer cer.jsonl rows: single-spaced ref_norm, triple-spaced hyp_norm.
    exact = {
        "cer": 0.0,
        "ref_norm": "也 都 打 出 了 豪 宅 的 旗 号",
        "hyp_norm": "也   都   打   出   了   豪   宅   的   旗   号",
        "ins": 0, "del": 0, "sub": 0, "ref_len": 10,
    }
    assert [real_speech.qc_errors(exact, t) for t in real_speech.TOLERANCES] == [0, 0, 0]

    # Same-tone homophone 傅/付 (fu4)
    fu = {
        "cer": 1 / 18,
        "ref_norm": "深 交 所 创 业 板 公 司 管 理 部 总 监 傅 炳 辉 表 示",
        "hyp_norm": "深   交   所   创   业   板   公   司   管   理   部   总   监   付   炳   辉   表   示",
        "ins": 0, "del": 0, "sub": 1, "ref_len": 18,
    }
    assert [real_speech.qc_errors(fu, t) for t in real_speech.TOLERANCES] == [1, 0, 0]

    # Toneless homophone 兴/型 (xing1/xing4 vs xing2)
    xing = {
        "cer": 1 / 19,
        "ref_norm": "深 交 所 召 开 创 业 板 与 战 略 性 新 兴 产 业 研 讨 会",
        "hyp_norm": "深   交   所   召   开   创   业   板   与   战   略   性   新   型   产   业   研   讨   会",
        "ins": 0, "del": 0, "sub": 1, "ref_len": 19,
    }
    assert [real_speech.qc_errors(xing, t) for t in real_speech.TOLERANCES] == [1, 0, 0]

    # Fuzzy initial 十/四 (shi vs si): forgiven only under fuzzy; non-fuzzy 群/勤 (qun vs qin) still counts
    shi_si = {
        "cer": 1 / 7,
        "ref_norm": "十 三 路 无 人 售 票",
        "hyp_norm": "四   三   路   无   人   售   票",
        "ins": 0, "del": 0, "sub": 1, "ref_len": 7,
    }
    assert [real_speech.qc_errors(shi_si, t) for t in real_speech.TOLERANCES] == [1, 1, 0]
    qun_qin = {
        "cer": 1 / 14,
        "ref_norm": "客 群 的 减 少 使 得 豪 宅 的 未 来 堪 忧",
        "hyp_norm": "客   勤   的   减   少   使   得   豪   宅   的   未   来   堪   忧",
        "ins": 0, "del": 0, "sub": 1, "ref_len": 14,
    }
    assert [real_speech.qc_errors(qun_qin, t) for t in real_speech.TOLERANCES] == [1, 1, 1]


def test_qc_passes_by_rate_or_by_error_count():
    row = _row("一二三四五六七八九十一", "一二三四五六七八九十二", sub=1)  # 11 字错 1 个，9%
    assert not real_speech.qc_passes(row, max_cer=0.05)
    assert real_speech.qc_passes(row, max_cer=0.05, max_errors=1)
    assert not real_speech.qc_passes(None, max_cer=1.0, max_errors=5)


def test_a_relaxed_reject_restores_rows_an_earlier_reject_dropped(tmp_path, capsys):
    pytest.importorskip("pypinyin")
    root = tmp_path / "a3"
    _corpus(root)
    out = tmp_path / "run"
    assert real_speech.main(["build-run", "--aishell3", str(root), "--out", str(out)]) == 0
    ids = sorted(json.loads(l)["id"] for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines())
    rows = [_row("我在家", "我在家"), _row("我在家", "我再家", sub=1), _row("我在家", "我大家", sub=1)]
    (out / "scores").mkdir()
    (out / "scores" / "cer.jsonl").write_text("\n".join(json.dumps({"id": i, **r}) for i, r in zip(ids, rows)) + "\n", encoding="utf-8")
    assert real_speech.main(["reject", "--run", str(out)]) == 0
    ok = lambda: sorted(i for i, r in RunDir(out).latest_results().items() if r["status"] == "ok")
    assert ok() == ids[:1]
    assert real_speech.main(["reject", "--run", str(out), "--tolerance", "homophone"]) == 0
    assert ok() == ids[:2]  # 同音那条补回来了，「大」那条还在外面
    assert "restored 1" in capsys.readouterr().out
    assert real_speech.main(["cer-report", "--run", str(out), "--out", str(tmp_path / "r.json")]) == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["by_rule"]["none"]["south"] == {"n": 3, "rejected": 2}
    assert report["by_rule"]["homophone"]["south"] == {"n": 3, "rejected": 1}


def test_batched_codes_equal_one_by_one_codes_and_groups_respect_the_limits():
    pytest.importorskip("fish_speech")
    from teacher.engine import codec_samples, encode_batch_with_codec, encode_with_codec

    codec = StubCodec()
    rng = np.random.default_rng(0)
    wavs = [(rng.standard_normal(n).astype(np.float32), sr) for n, sr in ((5000, 16000), (12000, 16000), (300, 16000), (9000, 24000))]
    single = [encode_with_codec(codec, x, sr) for x, sr in wavs]
    batched = encode_batch_with_codec(codec, [codec_samples(codec, x, sr) for x, sr in wavs])
    assert codec.batches[-1] == len(wavs)
    for a, b in zip(single, batched):
        assert torch.equal(a, b)

    groups = real_speech._encode_groups([16000 * s for s in (10, 1, 5, 2, 100)], 16000)
    assert sorted(k for g in groups for k in g) == [0, 1, 2, 3, 4]
    assert groups[0] == [1, 3, 2, 0]  # sorted by length; 4 x 10 s = 40 s fits 240 s
    assert groups[-1] == [4]  # 2 x 100 s would pass the budget
    assert all(len(g) <= real_speech.ENCODE_BATCH_MAX for g in real_speech._encode_groups([100] * 70, 16000))


# ---- build-run --split-no-speaker: a long utterance without a speaker id -> reference + target of the same recording ----

SR = 16000
TEXT = "今天天气很好我们一起去公园散步吧"  # 16 characters


def _speech(seconds: float, gap: tuple[float, float] | None = None, seed: int = 0) -> np.ndarray:
    x = (0.1 * np.random.default_rng(seed).standard_normal(int(SR * seconds))).astype(np.float32)
    if gap:
        x[int(gap[0] * SR):int(gap[1] * SR)] = 0.0
    return x


def _units(text: str, seconds: float) -> list[dict]:
    step = seconds / len(text)
    return [{"text": ch, "start_s": round(k * step, 6), "end_s": round((k + 1) * step, 6)} for k, ch in enumerate(text)]


def _align_row(uid: str, text: str, seconds: float) -> dict:
    return {"id": uid, "text": text, "duration_s": seconds, "units": _units(text, seconds), "aligner": "unit"}


def test_quietest_point_is_in_the_quiet_stretch_inside_the_range():
    x = _speech(12.0, gap=(7.0, 7.3))
    cut = real_speech.quietest_point(x, SR) / SR
    assert 7.0 <= cut <= 7.3
    # a quieter stretch outside 30%-70% is not chosen
    y = _speech(12.0, gap=(1.0, 1.5))
    y[int(8.0 * SR):int(8.2 * SR)] *= 0.01
    assert 8.0 <= real_speech.quietest_point(y, SR) / SR <= 8.2
    # digital silence everywhere: the tie goes to the middle of the range
    assert real_speech.quietest_point(np.zeros(SR * 10, np.float32), SR) == pytest.approx(SR * 5, abs=SR * 0.02)


def test_split_no_speaker_texts_and_skip_reasons():
    x = _speech(12.0, gap=(7.0, 7.3))
    ref, tgt, ref_text, tgt_text, split_s = real_speech.split_no_speaker(x, SR, TEXT, _align_row("u", TEXT, 12.0))
    assert len(ref) + len(tgt) == len(x) and len(ref) == int(split_s * SR)
    assert 7.0 <= split_s <= 7.3
    assert ref_text + tgt_text == TEXT and ref_text and tgt_text  # no punctuation here: the parts are the text, cut at a character
    assert ref_text == TEXT[:round(split_s / 12.0 * len(TEXT))]
    # punctuation at the cut goes with the reference; the target starts at a character
    punct = "今天天气很好，我们一起去公园散步吧。"
    parts = real_speech.split_no_speaker(_speech(12.0, gap=(4.4, 4.7)), SR, punct, _align_row("u", punct, 12.0))
    assert (parts[2], parts[3]) == ("今天天气很好，", "我们一起去公园散步吧。")
    parts = real_speech.split_no_speaker(_speech(12.0, gap=(6.0, 6.3)), SR, punct, _align_row("u", punct, 12.0))
    assert (parts[2], parts[3]) == ("今天天气很好，我们", "一起去公园散步吧。")
    assert real_speech.split_no_speaker(x, SR, TEXT, None) == "no_alignment"
    assert real_speech.split_no_speaker(x, SR, TEXT, _align_row("u", TEXT[:-1], 12.0)) == "no_alignment"  # another text
    assert real_speech.split_no_speaker(x, SR, TEXT, {"id": "u", "error": "boom"}) == "no_alignment"
    assert real_speech.split_no_speaker(x, SR, TEXT, _align_row("u", TEXT, 20.0)) == "mismatch"  # not this clip
    bad = _align_row("u", TEXT, 12.0)
    bad["units"] = bad["units"][:-1]
    assert real_speech.split_no_speaker(x, SR, TEXT, bad) == "mismatch"
    # the cut falls where the text has only two characters on one side
    assert real_speech.split_no_speaker(x, SR, "你好", _align_row("u", "你好", 12.0)) == "text_split"
    # a part longer than 12 s
    long_x = _speech(30.0, gap=(21.0, 21.2))
    assert real_speech.split_no_speaker(long_x, SR, TEXT, _align_row("u", TEXT, 30.0)) == "part_length"


def _index_rows(tmp_path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    spec = {  # name -> (seconds, speaker, gap)
        "sp-a": (5.0, "ws-1", None), "sp-b": (4.0, "ws-1", None),
        "long-ok": (12.0, None, (7.0, 7.3)), "long-noalign": (10.0, None, (5.5, 5.8)),
        "long-other": (9.0, None, (5.0, 5.3)), "short": (5.0, None, None),
    }
    rows = []
    for k, (name, (seconds, speaker, gap)) in enumerate(spec.items()):
        sf.write(wavs / f"{name}.wav", _speech(seconds, gap, seed=k), SR)
        rows.append({"utt": f"ws4-{name}", "corpus": "wenetspeech4tts", "license": "x", "speaker": speaker, "split": "t",
                     "wav": (wavs / f"{name}.wav").as_posix(), "text": TEXT, "duration_s": seconds, "accent": None})
    index = tmp_path / "index.jsonl"
    index.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    aligns = tmp_path / "align.jsonl"
    aligns.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [
        _align_row("ws4-long-ok", TEXT, 12.0), _align_row("ws4-long-other", TEXT[:-2], 9.0), _align_row("ws4-short", TEXT, 5.0),
    ]), encoding="utf-8")
    return index, aligns


def test_build_run_default_skips_rows_without_a_speaker(tmp_path):
    index, aligns = _index_rows(tmp_path)
    out = tmp_path / "run"
    assert real_speech.main(["build-run", "--index", str(index), "--out", str(out)]) == 0
    ids = sorted(r["id"] for r in RunDir(out).read_requests())
    assert ids == ["ws4-sp-a", "ws4-sp-b"] and not (out / "refs").exists()
    # --align alone changes nothing without the option
    out2 = tmp_path / "run2"
    assert real_speech.main(["build-run", "--index", str(index), "--align", str(aligns), "--out", str(out2)]) == 0
    assert RunDir(out2).read_requests() == RunDir(out).read_requests()


def test_build_run_split_no_speaker(tmp_path, capsys):
    index, aligns = _index_rows(tmp_path)
    out = tmp_path / "run"
    assert real_speech.main(["build-run", "--index", str(index), "--align", str(aligns), "--split-no-speaker", "--out", str(out)]) == 0
    requests = {r["id"]: r for r in RunDir(out).read_requests()}
    assert sorted(requests) == ["ws4-long-ok-tgt", "ws4-sp-a", "ws4-sp-b"]
    req = requests["ws4-long-ok-tgt"]
    (ref,) = req["references"]
    ref_wav, tgt_wav = Path(ref["audio_path"]), out / "wavs" / "ws4-long-ok-tgt.wav"
    assert ref_wav.is_file() and ref_wav.parent == (out / "refs").resolve() and ref_wav.name == "ws4-long-ok-ref.wav"
    ref_s, tgt_s = sf.info(str(ref_wav)).duration, sf.info(str(tgt_wav)).duration
    assert ref_s + tgt_s == pytest.approx(12.0, abs=0.01) and 7.0 <= ref_s <= 7.3
    assert ref["text"] + req["text"] == TEXT and req["text"] and ref["text"]
    meta = req["meta"]
    assert meta["speaker"] == "nospk-ws4-long-ok" and meta["cer_text"] == req["text"] and meta["dataset"] == "wenetspeech4tts"
    assert meta["no_speaker_split"]["source"] == "ws4-long-ok" and meta["no_speaker_split"]["split_s"] == pytest.approx(ref_s, abs=0.01)
    latest = RunDir(out).latest_results()
    assert latest["ws4-long-ok-tgt"]["status"] == "ok" and latest["ws4-long-ok-tgt"]["duration_s"] == pytest.approx(tgt_s, abs=0.01)
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["dataset"] == "wenetspeech4tts"
    printed = capsys.readouterr().out
    # eligible: long-ok, long-noalign, long-other (>= 8 s); short is not. 2 skipped for the alignment (none; another text)
    assert "'eligible': 3" in printed and "'split': 1" in printed and "'skipped_no_alignment': 2" in printed
    # --no-speaker-max caps the pairs
    out2 = tmp_path / "run2"
    assert real_speech.main(["build-run", "--index", str(index), "--align", str(aligns), "--split-no-speaker",
                             "--no-speaker-max", "0", "--out", str(out2)]) == 0
    assert sorted(r["id"] for r in RunDir(out2).read_requests()) == ["ws4-sp-a", "ws4-sp-b"]

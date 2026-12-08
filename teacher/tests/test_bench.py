import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch

from teacher import bench
from teacher.bench import (
    FIXED_EN,
    FIXED_ZH,
    THROUGHPUT_TEXTS,
    Voice,
    build_jobs,
    load_voices,
    main,
    parse_args,
    strip_annotations,
    summarize,
)
from teacher.engine import Engine, SynthesisResult
from teacher.gpu_lock import A100_UUID
from teacher.tests.test_engine import CODEC_RATE, main_token_sampler, make_engine
from fish_speech.models.text2semantic.fish_omni import tower as fish_tower


def throughput_item(
    repeat,
    frames_per_s,
    total_s,
    audio_s,
    setup_s=0.0,
    group="throughput",
    name="t1",
    finish_reason="eos",
):
    return {
        "group": group,
        "name": name,
        "repeat": repeat,
        "error": None,
        "finish_reason": finish_reason,
        "frames_per_s": frames_per_s,
        "total_s": total_s,
        "audio_s": audio_s,
        "setup_s": setup_s,
    }


def test_strip_annotations_removes_every_bracket_tag():
    assert strip_annotations("[gentle]我是清岚，愿我的声音。") == "我是清岚，愿我的声音。"
    assert (
        strip_annotations("[dramatic, joyful]亲爱的观众们。[proud, cheerful]水花将成为我们的舞伴。")
        == "亲爱的观众们。水花将成为我们的舞伴。"
    )


def test_throughput_texts_are_chinese_sentences_of_20_to_120_characters():
    assert len(THROUGHPUT_TEXTS) == 8
    lengths = [len(text) for text in THROUGHPUT_TEXTS]
    assert min(lengths) >= 20 and max(lengths) <= 120
    assert min(lengths) <= 30 and max(lengths) >= 110  # short and long both present
    assert len(set(lengths)) == len(lengths)  # no two the same length
    for text in THROUGHPUT_TEXTS:
        assert all("一" <= char <= "鿿" or char in "，。、：；！？" for char in text)


def test_jobs_without_voices_are_the_two_fixed_texts_then_the_throughput_rounds():
    jobs = build_jobs([], repeat=2)

    assert [(job.group, job.name) for job in jobs[:2]] == [("fixed", "zh"), ("fixed", "en")]
    assert jobs[0].text == FIXED_ZH == "今天天气很好，我们一起去公园散步吧。"
    assert jobs[1].text == FIXED_EN == "The meeting has been moved to three o'clock on Friday afternoon."
    throughput = jobs[2:]
    assert len(throughput) == 16
    assert [job.repeat for job in throughput] == [1] * 8 + [2] * 8
    assert all(job.group == "throughput" for job in throughput)


def test_each_named_voice_gets_one_clone_job_with_its_stripped_transcript(tmp_path):
    voices = [
        Voice("清岚", tmp_path / "qinglan.wav", "我是清岚，愿我的声音。"),
        Voice("小满", tmp_path / "xiaoman.wav", "我是小满。"),
    ]

    jobs = build_jobs(voices, repeat=1)

    clones = [job for job in jobs if job.group == "clone"]
    assert [job.name for job in clones] == ["清岚", "小满"]
    assert all(job.text == FIXED_ZH for job in clones)
    assert [job.voice for job in clones] == voices


def test_load_voices_reads_the_named_entries_and_strips_their_tags(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "voices": [
                    {"name": "其他", "audio_path": "other.wav", "ref_text": "[x]别的。"},
                    {"name": "小满", "audio_path": "audio/xiaoman.wav", "ref_text": "[happy]我是小满。"},
                    {"name": "清岚", "audio_path": "audio/qinglan.wav", "ref_text": "[gentle]我是清岚，愿我的声音。"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    voices = load_voices(manifest)

    assert [voice.name for voice in voices] == ["清岚", "小满"]
    assert voices[0].transcript == "我是清岚，愿我的声音。"
    assert voices[0].audio == tmp_path / "audio" / "qinglan.wav"


def test_load_voices_names_what_the_manifest_is_missing(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"name": "清岚", "audio_path": "q.wav", "ref_text": "我是清岚。"}], ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="小满"):
        load_voices(manifest)


# Ratios differ per item so that a wrong formula gives a different number:
# steady RTF is (4 + 9) / (2 + 3) = 2.6; a mean of per-item ratios would give 2.5, and
# counting the warm-up item in the aggregate would give 22 / 6 = 3.67.
THREE_ITEMS_WITH_WARM_UP = [
    throughput_item(repeat=1, frames_per_s=10.0, total_s=9.0, audio_s=1.0, setup_s=0.5),
    throughput_item(repeat=2, frames_per_s=20.0, total_s=4.0, audio_s=2.0),
    throughput_item(repeat=2, frames_per_s=30.0, total_s=9.0, audio_s=3.0),
]


def test_summary_steady_state_is_the_repeats_after_the_first_with_length_weighted_rtf():
    items = THREE_ITEMS_WITH_WARM_UP + [
        {"group": "fixed", "repeat": None, "error": None, "frames_per_s": 999.0, "total_s": 100.0, "audio_s": 1.0, "setup_s": 0.0},
    ]

    summary = summarize(items, smi_peak_mib=None, smi_total_mib=None, torch_stats={})

    assert summary["throughput_items"] == 3
    assert summary["steady_items"] == 2
    assert summary["frames_per_s_median"] == pytest.approx(25.0)  # median of 20 and 30
    assert summary["rtf_steady"] == pytest.approx(2.6)
    assert summary["mean_audio_s"] == pytest.approx(2.5)  # (2 + 3) / 2: the steady items only
    assert summary["setup_s_total"] == pytest.approx(0.5)


def test_machine_hours_are_20000_items_times_takes_times_mean_audio_times_rtf():
    summary = summarize(THREE_ITEMS_WITH_WARM_UP, smi_peak_mib=None, smi_total_mib=None, torch_stats={})

    measured = summary["machine_hours"]["measured"]
    assert measured["takes_2"] == pytest.approx(72.22, abs=0.01)  # 20000 * 2 * 2.5 * 2.6 / 3600
    assert measured["takes_3"] == pytest.approx(108.33, abs=0.01)
    assert measured["takes_4"] == pytest.approx(144.44, abs=0.01)


def test_the_spec_estimate_uses_8_1_seconds_and_gives_45_hours_of_audio():
    summary = summarize(THREE_ITEMS_WITH_WARM_UP, smi_peak_mib=None, smi_total_mib=None, torch_stats={})

    assert summary["spec_avg_seconds"] == 8.1
    assert summary["dataset_audio_hours_spec"] == pytest.approx(45.0)  # 20000 * 8.1 / 3600
    assert summary["machine_hours"]["spec"]["takes_2"] == pytest.approx(234.0)  # 20000 * 2 * 8.1 * 2.6 / 3600


def test_avg_seconds_replaces_the_spec_average_and_leaves_the_measured_one_alone():
    items = [throughput_item(repeat=2, frames_per_s=20.0, total_s=4.0, audio_s=2.0)]

    summary = summarize(items, smi_peak_mib=None, smi_total_mib=None, torch_stats={}, avg_seconds=5.0)

    assert summary["spec_avg_seconds"] == 5.0
    assert summary["mean_audio_s"] == pytest.approx(2.0)
    assert summary["machine_hours"]["spec"]["takes_2"] == pytest.approx(20000 * 2 * 5.0 * 2.0 / 3600)
    assert summary["machine_hours"]["measured"]["takes_2"] == pytest.approx(20000 * 2 * 2.0 * 2.0 / 3600)


def test_headroom_is_total_minus_peak_and_an_empty_run_gives_nothing_to_divide():
    summary = summarize([], smi_peak_mib=20000.0, smi_total_mib=32768.0, torch_stats={"max_allocated_gib": 1.5})

    assert summary["gpu"]["smi_headroom_mib"] == pytest.approx(12768.0)
    assert summary["gpu"]["max_allocated_gib"] == 1.5
    assert summary["throughput_items"] == 0
    assert summary["frames_per_s_median"] is None
    assert summary["rtf_steady"] is None
    assert summary["machine_hours"]["measured"]["takes_2"] is None


def test_parse_args_defaults_match_the_ticket():
    args = parse_args(["--checkpoint", "C", "--out", "O"])

    assert args.voices is None
    assert args.no_graph is False
    assert args.repeat == bench.DEFAULT_REPEAT
    assert args.avg_seconds == bench.DEFAULT_AVG_SECONDS == 8.1


@pytest.fixture
def bench_run(tmp_path, monkeypatch):
    """Short runs on the tiny engine: the lock lives under tmp_path, nvidia-smi is replaced,
    and each request stops after three frames."""
    lock = tmp_path / "locks" / "a100.lock"
    monkeypatch.setattr(bench, "A100_LOCK", lock)
    monkeypatch.setattr(bench, "read_gpu_memory", lambda uuid: (1024.0, 32768.0))
    # Never query torch's CUDA state from a test: the env-default test makes the A100 visible.
    monkeypatch.setattr(
        bench,
        "torch_memory_stats",
        lambda device="cuda:0": {"allocated_gib": None, "reserved_gib": None, "max_allocated_gib": None, "max_reserved_gib": None},
    )
    monkeypatch.setattr(bench, "MAX_NEW_TOKENS", 3)
    # main() sets CUDA_VISIBLE_DEVICES itself; recording it here makes teardown undo that.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("FISH_DRAMA3_CUDA_GRAPH", "1")
    return tmp_path, lock


def fake_loader(engine, seen, lock):
    def load(checkpoint_dir, device="cuda:0"):
        seen.append(
            {
                "device": device,
                "lock_exists": lock.exists(),
                "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "graph_env": os.environ.get("FISH_DRAMA3_CUDA_GRAPH"),
            }
        )
        return engine

    return load


def read_report(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def test_a_run_holds_the_lock_while_loading_and_writes_a_report_and_a_wav_per_item(
    bench_run, monkeypatch, capsys
):
    tmp, lock = bench_run
    seen = []
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(make_engine(), seen, lock)))
    out = tmp / "out"

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        code = main(["--checkpoint", str(tmp / "ckpt"), "--out", str(out), "--repeat", "1"])

    assert code == 0
    assert seen[0]["lock_exists"] is True and not lock.exists()
    assert seen[0]["device"] == "cuda:0"
    report = read_report(out)
    assert report["finished_at"] is not None
    assert len(report["items"]) == 2 + 8  # two fixed texts, eight throughput texts, one round
    assert all(Path(item["wav"]).is_file() for item in report["items"])
    assert all(item["error"] is None for item in report["items"])
    assert report["summary"]["throughput_items"] == 8
    assert report["summary"]["frames_per_s_median"] is not None
    item_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[")]
    assert len(item_lines) == 10  # one printed line per completed item


def test_a_clone_request_carries_the_voice_with_its_stripped_transcript(bench_run, monkeypatch):
    tmp, lock = bench_run
    engine = make_engine()
    requests = []
    original = engine.synthesize

    def recording(request):
        requests.append(request)
        return original(request)

    monkeypatch.setattr(engine, "synthesize", recording)
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(engine, [], lock)))
    sf.write(tmp / "qinglan.wav", 0.1 * np.sin(np.linspace(0, 440, 8000)), 16000)
    sf.write(tmp / "xiaoman.wav", 0.1 * np.sin(np.linspace(0, 330, 8000)), 16000)
    manifest = tmp / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "清岚", "audio_path": "qinglan.wav", "ref_text": "[gentle]我是清岚，愿我的声音。"},
                {"name": "小满", "audio_path": "xiaoman.wav", "ref_text": "[happy]我是小满。"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        code = main(
            ["--checkpoint", "C", "--out", str(tmp / "out"), "--repeat", "1", "--voices", str(manifest)]
        )

    assert code == 0
    clone_requests = [r for r in requests if r.references]
    assert [r.references[0].text for r in clone_requests] == ["我是清岚，愿我的声音。", "我是小满。"]
    assert all(r.text == FIXED_ZH for r in clone_requests)
    assert all(r.references[0].codes.shape[0] == 3 for r in clone_requests)
    assert len(requests) == 2 + 2 + 8
    assert [item["voice"] for item in read_report(tmp / "out")["items"] if item["group"] == "clone"] == [
        "清岚",
        "小满",
    ]


def test_a_locked_a100_refuses_the_run_and_leaves_the_other_lock_alone(
    bench_run, monkeypatch, capsys
):
    tmp, lock = bench_run
    lock.parent.mkdir(parents=True)
    other = "someone / 02 / training / 2026-11-27 01:00\n"
    lock.write_text(other, encoding="utf-8")
    loads = []

    def load(checkpoint_dir, device="cuda:0"):
        loads.append(checkpoint_dir)
        return make_engine()

    monkeypatch.setattr(Engine, "load", staticmethod(load))

    code = main(["--checkpoint", "C", "--out", str(tmp / "out")])

    assert code == 2
    assert loads == []
    assert lock.read_text(encoding="utf-8") == other
    assert "someone / 02 / training" in capsys.readouterr().err


def test_the_a100_is_the_default_device_and_no_graph_turns_cuda_graphs_off(
    bench_run, monkeypatch
):
    tmp, lock = bench_run
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen = []
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(make_engine(), seen, lock)))

    main(["--checkpoint", "C", "--out", str(tmp / "a"), "--repeat", "1", "--no-graph"])

    assert seen[0]["cuda_visible"] == A100_UUID
    assert seen[0]["graph_env"] == "0"


def test_an_item_that_fails_is_recorded_and_the_run_goes_on(bench_run, monkeypatch):
    tmp, lock = bench_run
    monkeypatch.setattr(bench, "FIXED_EN", "")  # an empty text is an invalid request
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(make_engine(), [], lock)))
    out = tmp / "out"

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        code = main(["--checkpoint", "C", "--out", str(out), "--repeat", "1"])

    assert code == 1
    report = read_report(out)
    failed = [item for item in report["items"] if item["error"]]
    assert [item["name"] for item in failed] == ["en"]
    assert "InvalidRequestError" in failed[0]["error"]
    assert report["summary"]["throughput_items"] == 8


def test_a_wav_that_cannot_be_written_is_an_item_error_and_the_run_goes_on(bench_run, monkeypatch):
    tmp, lock = bench_run
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(make_engine(), [], lock)))
    real_write = sf.write
    refused: list[str] = []

    def refuse_the_first_write(path, *args, **kwargs):
        if not refused:
            refused.append(str(path))
            raise PermissionError(13, "held by another program", str(path))
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(bench.sf, "write", refuse_the_first_write)
    out = tmp / "out"

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        code = main(["--checkpoint", "C", "--out", str(out), "--repeat", "1"])

    assert code == 1
    report = read_report(out)
    failed = [item for item in report["items"] if item["error"]]
    assert [item["name"] for item in failed] == ["zh"]
    assert "PermissionError" in failed[0]["error"]
    assert report["summary"]["throughput_items"] == 8


def test_failures_and_length_finishes_are_counted_and_named_not_dropped():
    items = [
        throughput_item(repeat=1, frames_per_s=10.0, total_s=2.0, audio_s=1.0, finish_reason="length"),
        throughput_item(repeat=1, frames_per_s=10.0, total_s=2.0, audio_s=1.0, name="t2"),
        {"group": "fixed", "name": "en", "repeat": None, "error": "InvalidRequestError: empty", "finish_reason": None},
    ]

    summary = summarize(items, smi_peak_mib=None, smi_total_mib=None, torch_stats={})

    assert summary["failed_items"] == 1
    assert summary["failed"] == ["fixed-en"]
    assert summary["finish_length_items"] == 1
    assert summary["throughput_items"] == 2


def test_the_steady_state_counts_the_clone_items_and_splits_rtf_by_group():
    items = [
        throughput_item(repeat=1, frames_per_s=10.0, total_s=9.0, audio_s=1.0),
        throughput_item(repeat=1, frames_per_s=10.0, total_s=9.0, audio_s=1.0, group="clone", name="清岚"),
        throughput_item(repeat=2, frames_per_s=20.0, total_s=4.0, audio_s=2.0),
        throughput_item(repeat=2, frames_per_s=30.0, total_s=9.0, audio_s=3.0, group="clone", name="清岚"),
    ]

    summary = summarize(items, smi_peak_mib=None, smi_total_mib=None, torch_stats={})

    assert summary["steady_items"] == 2
    assert summary["clone_items"] == 2
    assert summary["rtf_steady"] == pytest.approx((4.0 + 9.0) / (2.0 + 3.0))
    assert summary["rtf_by_group"]["no_reference"]["items"] == 1
    assert summary["rtf_by_group"]["no_reference"]["rtf"] == pytest.approx(2.0)
    assert summary["rtf_by_group"]["clone"]["items"] == 1
    assert summary["rtf_by_group"]["clone"]["rtf"] == pytest.approx(3.0)


def test_the_report_replace_is_retried_while_another_program_holds_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "REPORT_WRITE_PAUSE_S", 0)
    real_replace = os.replace
    refusals = {"left": 2}

    def held_then_free(source, target):
        if refusals["left"]:
            refusals["left"] -= 1
            raise PermissionError(32, "The process cannot access the file")
        return real_replace(source, target)

    monkeypatch.setattr(bench.os, "replace", held_then_free)

    assert bench.write_report(tmp_path / "report.json", {"items": []}) is True
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == {"items": []}


def test_the_temporary_report_file_is_retried_while_another_program_holds_it(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "REPORT_WRITE_PAUSE_S", 0)
    real_open = open
    refusals = [2]

    def held_then_free(path, *args, **kwargs):
        if str(path).endswith(".json.tmp") and refusals[0] > 0:
            refusals[0] -= 1
            raise PermissionError(13, "held by another program", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(bench, "open", held_then_free, raising=False)

    assert bench.write_report(tmp_path / "report.json", {"items": []}) is True
    assert refusals == [0]
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == {"items": []}


def test_a_report_held_for_good_is_skipped_with_a_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, "REPORT_WRITE_ATTEMPTS", 3)
    monkeypatch.setattr(bench, "REPORT_WRITE_PAUSE_S", 0)

    def always_held(source, target):
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr(bench.os, "replace", always_held)

    assert bench.write_report(tmp_path / "report.json", {"items": []}) is False
    assert "held by another program" in capsys.readouterr().err


def test_a_run_whose_report_stays_held_still_runs_every_item(bench_run, monkeypatch, capsys):
    tmp, lock = bench_run
    monkeypatch.setattr(bench, "REPORT_WRITE_ATTEMPTS", 2)
    monkeypatch.setattr(bench, "REPORT_WRITE_PAUSE_S", 0)

    def always_held(source, target):
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr(bench.os, "replace", always_held)
    engine = make_engine()
    requests = []
    original = engine.synthesize

    def recording(request):
        requests.append(request)
        return original(request)

    monkeypatch.setattr(engine, "synthesize", recording)
    monkeypatch.setattr(Engine, "load", staticmethod(fake_loader(engine, [], lock)))

    with patch.object(fish_tower, "sample_top_k_top_p", main_token_sampler(index=1)):
        code = main(["--checkpoint", "C", "--out", str(tmp / "out"), "--repeat", "1"])

    assert len(requests) == 2 + 8
    assert code == 1
    assert "report.json was not written" in capsys.readouterr().err


def test_a_failed_item_keeps_its_full_traceback_in_the_report(tmp_path):
    class Broken:
        def synthesize(self, request):
            raise RuntimeError("out of memory (test)")

    item = bench._run_job(Broken(), bench.Job("throughput", "t1", "ok", repeat=1), {}, tmp_path, 1, 1)

    assert item["error"] == "RuntimeError: out of memory (test)"
    assert "Traceback" in item["traceback"] and "out of memory (test)" in item["traceback"]


class FixedResult:
    """An engine that returns one fixed result and records the requests it was given."""

    def __init__(self, result) -> None:
        self.result = result
        self.requests = []

    def synthesize(self, request):
        self.requests.append(request)
        return self.result


def timed_result(prefill_s=1.0, generate_s=2.0, decode_audio_s=0.5, completion_tokens=4):
    return SynthesisResult(
        audio=np.zeros(16000, dtype=np.float32),
        sample_rate=16000,
        codes=torch.zeros(3, completion_tokens, dtype=torch.long),
        finish_reason="length",
        completion_tokens=completion_tokens,
        timings={
            "prefill_s": prefill_s,
            "generate_s": generate_s,
            "decode_audio_s": decode_audio_s,
            "prompt_rows": 20,
            "graph": True,
            "setup_s": 0.0,
        },
    )


def test_an_items_total_time_includes_its_prefill_and_frames_per_second_use_generate_time(tmp_path):
    engine = FixedResult(timed_result(prefill_s=1.0, generate_s=2.0, decode_audio_s=0.5, completion_tokens=4))

    item = bench._run_job(engine, bench.Job("throughput", "t1", "ok", repeat=1), {}, tmp_path, 1, 1)

    assert item["total_s"] == pytest.approx(3.5)  # prefill + generate + decode
    assert item["audio_s"] == pytest.approx(1.0)
    assert item["rtf"] == pytest.approx(3.5)
    assert item["frames_per_s"] == pytest.approx(2.0)  # 4 frames over the 2 s of generation


def test_bench_requests_sample_at_temperature_1_top_p_0_9_without_top_k(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "MAX_NEW_TOKENS", 77)
    engine = FixedResult(timed_result())

    bench._run_job(engine, bench.Job("fixed", "zh", FIXED_ZH), {}, tmp_path, 1, 1)

    request = engine.requests[0]
    assert (request.temperature, request.top_p, request.top_k, request.epsilon_cutoff) == (1.0, 0.9, None, None)
    assert request.max_new_tokens == 77


def test_each_round_repeats_every_clone_voice(tmp_path):
    voices = [
        Voice("清岚", tmp_path / "a.wav", "我是清岚。"),
        Voice("小满", tmp_path / "b.wav", "我是小满。"),
    ]

    jobs = build_jobs(voices, repeat=2)

    assert [job.repeat for job in jobs if job.group == "clone"] == [1, 1, 2, 2]
    assert len(jobs) == 2 + 2 * (8 + 2)

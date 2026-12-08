"""Throughput bench for the Drama 3 teacher on the A100.

    python -m teacher.bench --checkpoint DIR --out OUTDIR [--voices MANIFEST [--voice-names A,B]] [--no-graph] [--repeat N]

The fixed request set: two texts with no reference, then for each of N rounds the eight
throughput texts and every cloned voice given by --voices. The whole run holds the A100
lock. OUTDIR gets report.json and one wav per item; both are rewritten after every item,
and the summary is recomputed each time.

Top-level code here does not import torch: main() sets CUDA_VISIBLE_DEVICES first.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import soundfile as sf

from teacher.gpu_lock import A100_LOCK, A100_UUID, GpuBusyError, gpu_lock

DATASET_ITEMS = 20000
TAKE_COUNTS = (2, 3, 4)
MAX_NEW_TOKENS = 2048
DEFAULT_REPEAT = 3
DEFAULT_ETA_MINUTES = 240
DEFAULT_AVG_SECONDS = 8.1  # the spec: 20000 items come to about 45 hours of audio
REPORT_WRITE_ATTEMPTS = 20
REPORT_WRITE_PAUSE_S = 0.5
FIXED_ZH = "今天天气很好，我们一起去公园散步吧。"
FIXED_EN = "The meeting has been moved to three o'clock on Friday afternoon."
CLONE_NAMES = ("清岚", "小满")
THROUGHPUT_TEXTS = (
    "会议改到了周五下午三点，请大家准时到场，不要迟到。",
    "这次的版本更新主要修复了几个影响体验的问题，同时优化了启动速度，欢迎大家试用并反馈意见。",
    "湖边的风很轻，柳枝慢慢地摆动，远处的小船停在岸边，几个孩子正在沙滩上堆城堡，笑声一阵一阵地传过来。",
    "我们在山脚下的小镇住了三天，每天清晨都能听见寺庙里的钟声，街上的早点摊子冒着热气，老板总会多送一个包子给路过的旅人。",
    "调试这个问题花了我们整整一个下午，最后发现原因很简单：配置文件里的路径多写了一个斜杠，而程序只认了前一个路径，所以一直找不到模型。",
    "明年的计划表已经排好了，第一季度主要做数据清洗和标注规范，第二季度开始训练新的模型，夏天之前要把评测集全部补齐，大家有意见请尽快提出来，我们周五再统一讨论一次，之后就按照确定的时间表推进。",
    "那天晚上停电了，整栋楼都暗下来，大家陆续走到楼道里聊天，有人拿出手电筒照着纸牌，有人讲起小时候在乡下过夏天的故事，谁也没有急着回屋，直到来电的声音从楼下传上来，灯光一盏一盏亮起，大家都笑着说这一晚比平时的任何一个晚上都要安静。",
    "新同事入职的第一周，主要任务是熟悉代码仓库和发布流程，我们会安排一位老同事带着他完成三个小改动，每一步都要写清楚说明文档，方便以后查阅，也方便交接给其他人接手维护，第二周再开始参与真正的功能开发和代码评审工作。",
)


@dataclass(frozen=True)
class Voice:
    """One entry of the preset manifest; transcript is the reference text with [..] tags removed."""

    name: str
    audio: Path
    transcript: str


@dataclass(frozen=True)
class Job:
    group: str  # "fixed" | "clone" | "throughput"
    name: str
    text: str
    repeat: int | None = None  # 1-based, throughput and clone only
    voice: Voice | None = None


def strip_annotations(text: str) -> str:
    """Drop the [..] tags preset puts in front of reference transcripts, e.g. "[gentle]"."""
    return re.sub(r"\[[^\[\]]*\]", "", text).strip()


def load_voices(manifest_path: Path, names: tuple[str, ...] = CLONE_NAMES) -> list[Voice]:
    """The named voices from the preset manifest, in the order of names.

    The manifest is what datagen/fetch_preset_voices.py writes: an object with "voices",
    each entry with "name", "audio_path" (relative to the manifest's folder, or absolute)
    and "ref_text" (the plain form "ref_text_plain" is preferred when present).
    """
    manifest_path = Path(manifest_path)
    with open(manifest_path, encoding="utf-8") as manifest_file:
        document = json.load(manifest_file)
    entries = document["voices"] if isinstance(document, dict) else document
    by_name: dict[str, Voice] = {}
    for entry in entries:
        for key in ("name", "audio_path", "ref_text"):
            if key not in entry:
                raise ValueError(f"{manifest_path}: an entry has no {key!r}: {entry}")
        audio = Path(entry["audio_path"])
        if not audio.is_absolute():
            audio = manifest_path.parent / audio
        by_name[entry["name"]] = Voice(
            name=entry["name"],
            audio=audio,
            transcript=strip_annotations(entry.get("ref_text_plain") or entry["ref_text"]),
        )
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(
            f"{manifest_path}: no entry for {missing}; names present: {sorted(by_name)}"
        )
    return [by_name[name] for name in names]


def build_jobs(voices: list[Voice], repeat: int) -> list[Job]:
    """The fixed request set in run order. Each round runs the throughput texts and then every
    clone, so the steady state covers both. All jobs sample at temperature 1.0, top_p 0.9 and
    with no top_k."""
    jobs = [Job("fixed", "zh", FIXED_ZH), Job("fixed", "en", FIXED_EN)]
    for round_index in range(1, repeat + 1):
        for index, text in enumerate(THROUGHPUT_TEXTS, 1):
            jobs.append(Job("throughput", f"t{index}", text, repeat=round_index))
        for voice in voices:
            jobs.append(Job("clone", voice.name, FIXED_ZH, repeat=round_index, voice=voice))
    return jobs


def summarize(
    items: list[dict],
    *,
    smi_peak_mib: float | None,
    smi_total_mib: float | None,
    torch_stats: dict,
    avg_seconds: float = DEFAULT_AVG_SECONDS,
) -> dict:
    """Throughput numbers from the items of a run.

    Steady state is every reference-free and clone item after the first repeat (all of them
    when there is one repeat). RTF is total time over audio time across the steady items, so
    it is weighted by length; the two groups also get their own RTF. Machine time is
    DATASET_ITEMS x takes x mean audio seconds x RTF, in hours, given twice: with this run's
    measured mean, and with avg_seconds (the spec's 8.1 by default). Failed items are in no
    figure, but they are counted and named.
    """
    succeeded = [i for i in items if i["error"] is None]
    failed = [i for i in items if i["error"] is not None]
    measured_items = [i for i in succeeded if i["group"] in ("throughput", "clone")]
    if measured_items:
        first_repeat = min(i["repeat"] for i in measured_items)
        later = [i for i in measured_items if i["repeat"] > first_repeat]
        steady = later if later else measured_items
    else:
        steady = []
    no_reference = [i for i in steady if i["group"] == "throughput"]
    clone = [i for i in steady if i["group"] == "clone"]
    rates = [i["frames_per_s"] for i in steady if i["frames_per_s"] is not None]
    rtf = _rtf(steady)
    mean_audio = statistics.fmean(i["audio_s"] for i in steady) if steady else None
    headroom = (
        smi_total_mib - smi_peak_mib
        if smi_total_mib is not None and smi_peak_mib is not None
        else None
    )
    setup_values = [i["setup_s"] for i in items if i.get("setup_s") is not None]
    return {
        "throughput_items": sum(1 for i in succeeded if i["group"] == "throughput"),
        "clone_items": sum(1 for i in succeeded if i["group"] == "clone"),
        "failed_items": len(failed),
        "failed": [_label(i) for i in failed],
        "finish_length_items": sum(1 for i in succeeded if i.get("finish_reason") == "length"),
        "steady_items": len(steady),
        "frames_per_s_median": statistics.median(rates) if rates else None,
        "rtf_steady": rtf,
        "rtf_by_group": {
            "no_reference": {"items": len(no_reference), "rtf": _rtf(no_reference)},
            "clone": {"items": len(clone), "rtf": _rtf(clone)},
        },
        "mean_audio_s": mean_audio,
        "spec_avg_seconds": avg_seconds,
        "dataset_audio_hours_spec": DATASET_ITEMS * avg_seconds / 3600,
        "machine_hours": {
            "measured": _machine_hours(mean_audio, rtf),
            "spec": _machine_hours(avg_seconds, rtf),
        },
        "gpu": {
            "smi_peak_used_mib": smi_peak_mib,
            "smi_total_mib": smi_total_mib,
            "smi_headroom_mib": headroom,
            **torch_stats,
        },
        "setup_s_total": sum(setup_values),
    }


def _rtf(items: list[dict]) -> float | None:
    audio = sum(i["audio_s"] for i in items)
    return sum(i["total_s"] for i in items) / audio if audio > 0 else None


def _machine_hours(mean_audio: float | None, rtf: float | None) -> dict:
    return {
        f"takes_{takes}": (
            DATASET_ITEMS * takes * mean_audio * rtf / 3600
            if mean_audio is not None and rtf is not None
            else None
        )
        for takes in TAKE_COUNTS
    }


def _label(item: dict) -> str:
    return f"{item['group']}-{item['name']}" + (f"-r{item['repeat']}" if item.get("repeat") else "")


class GpuMemoryWatch:
    """Samples nvidia-smi's used memory for one GPU while the run is in progress."""

    def __init__(self, uuid: str, interval_s: float = 0.5) -> None:
        self.uuid = uuid
        self.interval_s = interval_s
        self.peak_used_mib: float | None = None
        self.total_mib: float | None = None
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used, total = read_gpu_memory(self.uuid)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                self.error = str(error)
                return
            if self.peak_used_mib is None or used > self.peak_used_mib:
                self.peak_used_mib = used
            self.total_mib = total
            self._stop.wait(self.interval_s)


def read_gpu_memory(uuid: str) -> tuple[float, float]:
    """(used MiB, total MiB) of one GPU, from nvidia-smi."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            uuid,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    used, total = (float(field) for field in result.stdout.strip().split(","))
    return used, total


def torch_memory_stats(device: str = "cuda:0") -> dict:
    """torch's allocator numbers for the device, in GiB; all None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return {"allocated_gib": None, "reserved_gib": None, "max_allocated_gib": None, "max_reserved_gib": None}
    gib = 2**30
    return {
        "allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "max_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "max_reserved_gib": torch.cuda.max_memory_reserved(device) / gib,
    }


def write_report(path: Path, report: dict) -> bool:
    """Replace report.json in one step, so a reader never sees half a file.

    Windows refuses the write of the temporary file or the replace while another program has
    the file open. Both are retried; if it stays refused the write is skipped with a warning,
    since the next write carries the same data. Returns whether the file was replaced.
    """
    temporary = path.with_suffix(".json.tmp")
    for _ in range(REPORT_WRITE_ATTEMPTS):
        try:
            with open(temporary, "w", encoding="utf-8") as report_file:
                json.dump(report, report_file, ensure_ascii=False, indent=2)
            os.replace(temporary, path)
            return True
        except PermissionError:
            time.sleep(REPORT_WRITE_PAUSE_S)
    print(f"warning: {path} is held by another program; this write was skipped", file=sys.stderr, flush=True)
    return False


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m teacher.bench")
    parser.add_argument("--checkpoint", required=True, help="teacher checkpoint directory")
    parser.add_argument("--out", required=True, help="output directory for report.json and wavs")
    parser.add_argument("--voices", default=None, help="preset manifest.json for the clone items")
    parser.add_argument(
        "--voice-names",
        default=",".join(CLONE_NAMES),
        help="comma-separated voice names in that manifest",
    )
    parser.add_argument("--no-graph", action="store_true", help="decode eagerly, without CUDA graphs")
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT, help="rounds of the throughput set")
    parser.add_argument(
        "--avg-seconds",
        type=float,
        default=DEFAULT_AVG_SECONDS,
        help="mean audio seconds for the spec estimate (default: the spec's 8.1)",
    )
    parser.add_argument("--eta-minutes", type=int, default=DEFAULT_ETA_MINUTES, help="lock ETA")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Before the first torch import: the A100 by UUID, unless the caller already chose.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", A100_UUID)
    if args.no_graph:
        os.environ["FISH_DRAMA3_CUDA_GRAPH"] = "0"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with gpu_lock(f"bench {out_dir.name}", args.eta_minutes, path=A100_LOCK):
            return _run(args, out_dir)
    except GpuBusyError as error:
        print(error, file=sys.stderr, flush=True)
        return 2


def _run(args: argparse.Namespace, out_dir: Path) -> int:
    from teacher.engine import Engine

    report_path = out_dir / "report.json"
    report: dict = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
        "checkpoint": str(Path(args.checkpoint)),
        "out": str(out_dir.resolve()),
        "args": {
            "voices": args.voices,
            "voice_names": args.voice_names,
            "no_graph": args.no_graph,
            "repeat": args.repeat,
            "avg_seconds": args.avg_seconds,
            "eta_minutes": args.eta_minutes,
        },
        "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu_uuid": A100_UUID},
        "load": None,
        "items": [],
        "summary": None,
    }
    load_started = time.perf_counter()
    engine = Engine.load(args.checkpoint, device="cuda:0")
    report["load"] = {"seconds": time.perf_counter() - load_started, **torch_memory_stats()}
    report["env"].update(engine.info())

    names = tuple(n.strip() for n in args.voice_names.split(",") if n.strip())
    voices = load_voices(Path(args.voices), names) if args.voices else []
    references = {}
    for voice in voices:
        wav, sample_rate = sf.read(voice.audio, dtype="float32")
        references[voice.name] = engine.encode_audio(wav, sample_rate)

    jobs = build_jobs(voices, args.repeat)
    watch = GpuMemoryWatch(A100_UUID)
    watch.start()
    try:
        for index, job in enumerate(jobs, 1):
            item = _run_job(engine, job, references, out_dir, index, len(jobs))
            report["items"].append(item)
            report["summary"] = _summary(report["items"], watch, args.avg_seconds)
            write_report(report_path, report)  # a skipped write is caught up by the next one
    finally:
        watch.stop()
    report["summary"] = _summary(report["items"], watch, args.avg_seconds)
    report["gpu_watch_error"] = watch.error
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    written = write_report(report_path, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    if not written:
        print("report.json was not written; the summary above is the run's result", file=sys.stderr, flush=True)
    any_failed = any(item["error"] for item in report["items"])
    return 0 if written and not any_failed else 1


def _summary(items: list[dict], watch: GpuMemoryWatch, avg_seconds: float) -> dict:
    return summarize(
        items,
        smi_peak_mib=watch.peak_used_mib,
        smi_total_mib=watch.total_mib,
        torch_stats=torch_memory_stats(),
        avg_seconds=avg_seconds,
    )


def _run_job(engine, job: Job, references: dict, out_dir: Path, index: int, total: int) -> dict:
    from teacher.engine import SynthesisRequest, Take

    name = f"{job.group}-{job.name}" + (f"-r{job.repeat}" if job.repeat else "")
    wav_path = out_dir / f"{name}.wav"
    item: dict = {
        "group": job.group,
        "name": job.name,
        "repeat": job.repeat,
        "text": job.text,
        "voice": job.voice.name if job.voice else None,
        "wav": str(wav_path.resolve()),
        "error": None,
    }
    references_for_job = []
    if job.voice is not None:
        references_for_job = [Take(text=job.voice.transcript, codes=references[job.voice.name])]
    request = SynthesisRequest(
        text=job.text,
        references=references_for_job,
        temperature=1.0,
        top_p=0.9,
        top_k=None,
        epsilon_cutoff=None,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    try:
        result = engine.synthesize(request)
        sf.write(wav_path, result.audio, result.sample_rate)
    except Exception as error:  # recorded with its traceback, so one bad item does not stop the run
        item["error"] = f"{type(error).__name__}: {error}"
        item["traceback"] = traceback.format_exc()
        print(f"[{index}/{total}] {name}: ERROR {item['error']}", flush=True)
        return item
    timings = result.timings
    audio_s = len(result.audio) / result.sample_rate
    total_s = timings["prefill_s"] + timings["generate_s"] + timings["decode_audio_s"]
    generate_s = timings["generate_s"]
    item.update(
        {
            "prompt_rows": timings["prompt_rows"],
            "prefill_s": timings["prefill_s"],
            "setup_s": timings["setup_s"],
            "generate_s": generate_s,
            "decode_audio_s": timings["decode_audio_s"],
            "completion_tokens": result.completion_tokens,
            "frames_per_s": result.completion_tokens / generate_s if generate_s > 0 else None,
            "audio_s": audio_s,
            "total_s": total_s,
            "rtf": total_s / audio_s if audio_s > 0 else None,
            "finish_reason": result.finish_reason,
            "graph": timings["graph"],
        }
    )
    print(_item_line(index, total, name, item), flush=True)
    return item


def _item_line(index: int, total: int, name: str, item: dict) -> str:
    line = (
        f"[{index}/{total}] {name}: prompt {item['prompt_rows']} rows, "
        f"prefill {item['prefill_s']:.2f}s, {item['completion_tokens']} frames "
        f"in {item['generate_s']:.2f}s"
    )
    if item["frames_per_s"] is not None:
        line += f" ({item['frames_per_s']:.1f} f/s)"
    if item["rtf"] is None:
        return line + f", no audio, finish {item['finish_reason']}, graph {item['graph']}"
    return (
        line
        + f", audio {item['audio_s']:.2f}s, RTF {item['rtf']:.3f}"
        + f", finish {item['finish_reason']}, graph {item['graph']}"
    )


if __name__ == "__main__":
    raise SystemExit(main())

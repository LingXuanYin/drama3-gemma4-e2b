"""Batch generation: requests.jsonl in, one run directory out (backend teacher-batch).

The scheduler (run_continuous) keeps the batch decoder's slots busy in input order. Each step
gives every active slot one frame; a slot ends on eos (that frame is not kept), on its budget, or on
a non-finite logit row (an error for that request only). Settled slots are parked before the next
step. The frames a request keeps are the ones fish's single-request generate_drama3 keeps.

Run directory: the layout of eval/d3eval/runfiles.py, with run.json backend "teacher-batch" and
backend_url null, plus codes/<id>.npy (int16 [num_codebooks, frames]) and gen_stats.json (one entry
appended per invocation that gets as far as the run directory). A request that cannot be built is
recorded as rejected and never retried. An exception from the model, the decoder or the codec stops
the run: the rows already written stand, the stats entry says why, and the exit code is 1. A rerun
resumes. Refusals (bad arguments, a mixed run, settings or requests that differ from the stored ones,
a busy run directory or GPU lock) exit 2 and write nothing.

run.json records backend_identity (checkpoint, checkpoint_revision, fish_speech_commit), read from the checkpoint
directory and git before the GPU lock and the model load. A resume whose checkpoint_revision differs from a recorded
non-null one is refused. A run dir made before the identity was recorded has no revision and resumes as before.

On CUDA the run takes the A100's GPU lock (teacher/gpu_lock.py) before the model is loaded and holds
it to the end, pins CUDA_VISIBLE_DEVICES to the A100's UUID, and replays captured CUDA graphs. On CPU
no lock is taken and the decoder's eager step runs.

学生目录（带 student.json，见 student/runtime.py）照同一条路径跑：引擎用学生的 load_engine，身份记学生的
checkpoint_revision，--model-tag 没给时取 gemma-student-l<level>，真卡上锁署名取 D3_SESSION（没设写 session-unset），工单号 09。

Request fields beyond text, references, previous_takes, sampling and meta (all optional; a request without
them is built and decoded as before, and its result row has the same keys):
- system (string or null): replaces the instruction text of the system turn; reference blocks still follow it.
- infill (object or null): Figure 14 editing. {"source": {"codes_path": ...} or {"audio_path": ...},
  "prefix_frames": a, "suffix_frames": b, "frames_hint": N or null} keeps codes[:, :a] and codes[:, b:] of the
  source around the generated middle. codes/<id>.npy holds the middle; the wav is the codec decode of
  prefix + middle + suffix; the result row gets "infill": {prefix_frames, suffix_frames_kept, middle_frames}.
  Not combined with references, previous_takes, system or separators.
- separators (bool or null): the model may emit <|audio_separator|> between audio segments. The result row
  gets "segments" (audio frames of each segment, len = separators + 1) and "separators" (their count), and
  codes/<id>.npy holds the audio rows only. A run sets it on every request or on none, and it cannot be
  combined with epsilon_cutoff. The budget (max_new_tokens) counts decode steps, separators included;
  completion_tokens counts audio frames only, so a length-finished row can have completion_tokens < budget.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# d3eval (the run-directory module shared with the scoring side) lives in eval/, which is not a package
# of this project. Put it on the path here, so the CLI and the tests both import it the same way.
_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from d3eval.runfiles import (  # noqa: E402
    RunDir,
    RunLock,
    RunLockedError,
    parse_shard,
    read_jsonl,
    shard_rows,
    write_bytes_atomic,
    write_json_atomic,
)
from fish_speech.models.text2semantic.errors import InvalidInputError  # noqa: E402
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate  # noqa: E402

from teacher.batch_decode import MAX_SLOTS, BatchDecoder, RowSampling, row_sampling  # noqa: E402
from teacher.batch_graphs import BatchDecodeGraphs  # noqa: E402
from teacher.engine import (  # noqa: E402
    DECODE_CACHE_RELEASE_FRAMES,
    MAX_CODEC_FRAMES,
    Engine,
    InvalidRequestError,
    SynthesisRequest,
    _check_parameters,
    _fish_commit,
    decode_codes,
)
from teacher.gpu_lock import A100_UUID, GpuBusyError, gpu_lock, pin_card  # noqa: E402
from teacher.localpath import local  # noqa: E402
from teacher.identity import read_revision  # noqa: E402
from teacher.native_prompt import AUDIO_SEPARATOR, Infill, build_native_prompt, cut_infill  # noqa: E402
from teacher.server import (  # noqa: E402
    BadRequest,
    MAX_PREVIOUS_TAKE_SECONDS,
    MAX_REFERENCE_SECONDS,
    TakeSpec,
    _encode_wav,
    _read_audio,
)
from student.runtime import META as STUDENT_META  # noqa: E402  (student/runtime.py 顶层不加载 torch)
from student.runtime import checkpoint_revision as student_checkpoint_revision  # noqa: E402
from student.runtime import read_meta as read_student_meta  # noqa: E402

BACKEND = "teacher-batch"
GEN_STATS = "gen_stats.json"
LOCK_TICKET = "06"
STUDENT_LOCK_TICKET = "09"
GIB = 2**30
DEVICE_SAMPLE_STEPS = 32  # on CUDA, free memory is also sampled every this many steps
DEFAULT_SLOTS = 16
DEFAULT_CAPACITY = 2048
DEFAULT_PREFILL_CHUNK = 2048
DEFAULT_MODEL_TAG = "drama3-v2-int4"
DEFAULT_MAX_NEW_TOKENS = 2048
DEFAULT_DEVICE = "cuda:0"
DEFAULT_ETA_MINUTES = 240
PROGRESS_EVERY = 50  # a progress line every this many completed requests
PROGRESS_SECONDS = 60  # and one at least this often while the loop runs
CLAMPED_ID_LIMIT = 50  # gen_stats lists at most this many ids of clamped budgets that ended by length
INFILL_FIELDS = ("source", "prefix_frames", "suffix_frames", "frames_hint")
CLOCK = time.perf_counter  # the progress clock; tests replace it to make a minute pass


@dataclass
class Job:
    """One request ready for the decoder: its prompt rows (CPU long [rows, 1 + N]), its sampler
    values, and how many frames it may keep. infill is the kept source around the middle, separators
    whether the request may emit separator frames (see split_segments)."""

    id: str
    prompt: torch.Tensor
    sampling: RowSampling
    budget: int
    clamped: bool = False  # the budget was cut below the request's own limit (by capacity, or the codec cap)
    infill: Infill | None = None
    separators: bool = False


@dataclass
class LoopTimes:
    prefill_s: float = 0.0
    step_s: float = 0.0
    loop_wall_s: float = 0.0


@dataclass
class _Live:
    job: Job
    began: float
    frames: list = field(default_factory=list)


def run_continuous(
    decoder,
    step: Callable[[], tuple],
    jobs: Sequence[Job],
    *,
    eos_id: int,
    on_finish: Callable,
    on_error: Callable,
    sync: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    times: LoopTimes | None = None,
) -> LoopTimes:
    """Run every job through the slots of decoder (admit, park, slots); step() is one decode step
    for all slots, returning (sampled [slots, 1 + N], finite [slots]). on_finish(job, frames, reason,
    elapsed_s) gets frames [T, 1 + N] with the eos step left out; on_error(job, message, elapsed_s)
    gets the failures. sync, if given, runs after each admission so prefill time is not left to
    the next step. times is filled in place, also when an exception ends the loop."""
    times = LoopTimes() if times is None else times
    queue = deque(jobs)
    live: list[_Live | None] = [None] * decoder.slots
    wall_began = clock()
    try:
        while True:
            for slot in range(decoder.slots):
                if live[slot] is None and queue:
                    job = queue.popleft()
                    began = clock()
                    decoder.admit(slot, job.prompt, job.sampling)
                    if sync is not None:
                        sync()
                    times.prefill_s += clock() - began
                    live[slot] = _Live(job, began)
            if all(item is None for item in live):
                return times
            began = clock()
            sampled, finite = step()
            times.step_s += clock() - began
            sampled = np.asarray(sampled)
            finite = np.asarray(finite)
            for slot, item in enumerate(live):
                if item is None:
                    continue
                if not bool(finite[slot]):
                    decoder.park(slot)
                    live[slot] = None
                    on_error(item.job, f"non-finite logits at frame {len(item.frames)}", clock() - item.began)
                    continue
                if int(sampled[slot, 0]) == eos_id:
                    reason = "eos"
                else:
                    item.frames.append(sampled[slot].copy())
                    if len(item.frames) < item.job.budget:
                        continue
                    reason = "length"
                decoder.park(slot)
                live[slot] = None
                frames = (
                    np.stack(item.frames)
                    if item.frames
                    else np.zeros((0, sampled.shape[1]), dtype=np.int64)
                )
                on_finish(item.job, frames, reason, clock() - item.began)
    finally:
        times.loop_wall_s = clock() - wall_began


class UsageError(Exception):
    """The requests or the arguments ask for a run this command cannot make (exit 2, nothing written)."""


class RequestRejected(Exception):
    """The request itself cannot be built: its audio or codes are unusable, its prompt does not fit the
    decoder, or its sampler values are out of range. It is recorded as rejected and never retried."""


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_infill_shape(infill) -> None:
    """The infill object by type. Its codes and cut points are checked when the source is loaded."""
    if not isinstance(infill, dict) or not {"source", "prefix_frames", "suffix_frames"} <= set(infill) <= set(INFILL_FIELDS):
        raise RequestRejected("infill must be an object with source, prefix_frames, suffix_frames and optionally frames_hint")
    source = infill["source"]
    if not (
        isinstance(source, dict)
        and len(source) == 1
        and next(iter(source)) in ("codes_path", "audio_path")
        and isinstance(next(iter(source.values())), str)
    ):
        raise RequestRejected('infill.source must be {"codes_path": string} or {"audio_path": string}')
    for name in ("prefix_frames", "suffix_frames"):
        if not _is_int(infill[name]):
            raise RequestRejected(f"infill.{name} must be an integer")
    hint = infill.get("frames_hint")
    if hint is not None and (not _is_int(hint) or hint < 0):
        raise RequestRejected("infill.frames_hint must be a non-negative integer or null")


def _check_request_shape(item: dict) -> None:
    """The fields the builder reads must have the types it reads them as. A wrong type is the request's
    fault and is rejected here by name; anything else that goes wrong while building is a bug, and stops
    the run instead (a rejection would be permanent)."""
    if not isinstance(item.get("text"), str):
        raise RequestRejected("text must be a string")
    sampling = item.get("sampling") or {}
    if not isinstance(sampling, dict):
        raise RequestRejected("sampling must be an object")
    for name in ("temperature", "top_p", "epsilon_cutoff"):
        if sampling.get(name) is not None and not _is_real(sampling[name]):
            raise RequestRejected(f"{name} must be a number or null")
    for name in ("top_k", "max_new_tokens"):
        if sampling.get(name) is not None and not _is_int(sampling[name]):
            raise RequestRejected(f"{name} must be an integer or null")
    if item.get("system") is not None and not isinstance(item["system"], str):
        raise RequestRejected("system must be a string or null")
    if item.get("separators") is not None and not isinstance(item["separators"], bool):
        raise RequestRejected("separators must be true, false or null")
    if _separators_set(item) and _epsilon_set(item):
        raise RequestRejected("separators cannot be combined with epsilon_cutoff: the reference sampler redraws separators")
    if item.get("infill") is not None:
        _check_infill_shape(item["infill"])
        if _separators_set(item):
            raise RequestRejected("infill and separators cannot be combined: the infill layout has one segment")
    references = item.get("references") or []
    previous = item.get("previous_takes") or []
    if not isinstance(references, list) or not isinstance(previous, list):
        raise RequestRejected("references and previous_takes must be lists")
    for take in references:
        if not (isinstance(take, dict) and isinstance(take.get("text"), str) and isinstance(take.get("audio_path"), str)):
            raise RequestRejected("each reference needs a text and an audio_path")
    for take in previous:
        if not (isinstance(take, dict) and isinstance(take.get("text"), str)):
            raise RequestRejected("each previous take needs a text")
        codes_path = take.get("codes_path")
        if codes_path is not None and not isinstance(codes_path, str):
            raise RequestRejected("codes_path must be a string or null")
        if codes_path is None and not isinstance(take.get("audio_path"), str):
            raise RequestRejected("each previous take needs a codes_path or an audio_path")


# What a request that cannot be built raises: its input is wrong (the shape check, the server's own
# checks, fish's prompt check). Anything else is a bug in this code or the device's problem (a CUDA
# error, an out-of-memory), and stops the run: nothing is recorded for the request, so a fix and a
# resume build it.
_REJECTS = (RequestRejected, BadRequest, InvalidRequestError, InvalidInputError)


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m teacher.batch_generate",
        description="Generate requests.jsonl with the batch decoder into a run directory (backend teacher-batch).",
    )
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="run directory (created if missing)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--slots", type=int, default=DEFAULT_SLOTS)
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    parser.add_argument("--prefill-chunk", type=int, default=DEFAULT_PREFILL_CHUNK)
    parser.add_argument("--model-tag", default=None, help="run.json model_tag (default: drama3-v2-int4, or gemma-student-l<level> for a student directory)")
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=parse_shard, default=None, metavar="i/N",
                        help="run only the requests whose sha256(id) %% N == i (after --ids-file and --limit); one --out per shard")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--eta-minutes", type=int, default=DEFAULT_ETA_MINUTES)
    parser.add_argument("--seed", type=int, default=None, help="fixed sampling seed (default: a fresh one, recorded in gen_stats)")
    return parser.parse_args(argv)


def _validate_args(args) -> None:
    """Refuses values the decoder cannot run with (exit 2, nothing written)."""
    if not 1 <= args.slots <= MAX_SLOTS:
        raise UsageError(f"--slots must be between 1 and {MAX_SLOTS}; got {args.slots}")
    for flag, value in (
        ("--capacity", args.capacity),
        ("--prefill-chunk", args.prefill_chunk),
        ("--max-new-tokens", args.max_new_tokens),
        ("--eta-minutes", args.eta_minutes),
    ):
        if value < 1:
            raise UsageError(f"{flag} must be at least 1; got {value}")
    if args.seed is not None and not 0 <= args.seed < 2**63:
        raise UsageError(f"--seed must be between 0 and 2**63 - 1; got {args.seed}")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        raise UsageError(f"--device {args.device!r} is not a torch device: {error}") from None
    if device.type == "cuda" and device.index not in (None, 0):
        raise UsageError(
            f"--device {args.device!r}: the run pins CUDA_VISIBLE_DEVICES to the A100, so its only device is cuda:0"
        )


def _is_student(checkpoint: str) -> bool:
    """带 student.json 的目录是学生目录：走学生引擎和学生的身份。"""
    return (Path(checkpoint) / STUDENT_META).is_file()


def _default_model_tag(checkpoint: str) -> str:
    """--model-tag 没给时的取值：教师是 drama3-v2-int4，学生是 gemma-student-l<level>。"""
    if _is_student(checkpoint):
        return f"gemma-student-l{read_student_meta(checkpoint)['level']}"
    return DEFAULT_MODEL_TAG


def _load_engine(checkpoint: str, device: str):
    if _is_student(checkpoint):
        from student.runtime import load_engine as load_student  # 用到时才 import：学生引擎要 student/ 的整套模块

        return load_student(checkpoint, device)
    return Engine.load(checkpoint, device=device)


def _cuda_synchronize(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def _device_free_gib(device: torch.device) -> float:
    return torch.cuda.mem_get_info(device)[0] / GIB


def _peak_reserved_gib(device: torch.device) -> float:
    return torch.cuda.max_memory_reserved(device) / GIB


def _seed_run(injected: int | None, cuda: bool) -> int:
    """The seed this run samples with, recorded in gen_stats. An injected seed (--seed) is used as it is.
    Otherwise a fresh one is drawn at startup: torch.seed() on CPU, torch.cuda.seed_all() on CUDA (read back
    from the CUDA generator). On CUDA this runs inside the GPU lock, after the card pin."""
    if injected is not None:
        torch.manual_seed(injected)
        if cuda:
            torch.cuda.manual_seed_all(injected)
        return injected
    if cuda:
        torch.cuda.seed_all()
        return torch.cuda.initial_seed()
    return torch.seed()


def _assert_one_card_visible(device: torch.device) -> None:
    """The run pins CUDA_VISIBLE_DEVICES to the A100's UUID, and that pin must leave exactly one card
    visible. CUDA reads the variable when it starts, so a pin that came too late leaves both cards
    visible; the count is the check that the pin took effect. The card's name is not used: the project
    records name the A100 in more than one way."""
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(
            f"{count} CUDA devices are visible to {device}; the pin to the A100 ({A100_UUID}) must leave exactly one"
        )


def _device_lock(args):
    """A CUDA run holds the A100's GPU lock for the whole run and sees the card by its UUID. A CPU run
    takes no lock. A student run is signed by D3_SESSION and takes ticket 09."""
    if torch.device(args.device).type != "cuda":
        return contextlib.nullcontext()
    pin_card()
    purpose = f"batch generate {args.out.name}"
    if _is_student(args.checkpoint):
        # 锁是几个会话共用的：署名取 D3_SESSION，没设就写 session-unset，不冒充某一个会话
        owner = os.environ.get("D3_SESSION") or "session-unset"
        return gpu_lock(purpose, args.eta_minutes, owner=owner, ticket=STUDENT_LOCK_TICKET)
    return gpu_lock(purpose, args.eta_minutes, ticket=LOCK_TICKET)


def _epsilon_set(item: dict) -> bool:
    sampling = item.get("sampling")
    return isinstance(sampling, dict) and sampling.get("epsilon_cutoff") is not None


def _separators_set(item: dict) -> bool:
    return item.get("separators") is True


def _dataset_of(item: dict):
    meta = item.get("meta")
    return meta.get("dataset") if isinstance(meta, dict) else None


def _check_run_rows(rows: list[dict]) -> bool:
    """Checks the selected requests as one run and returns whether it uses reference sampling. A run
    decodes with one sampler, so every request sets epsilon_cutoff or none does; and the run has one
    dataset, which goes into run.json."""
    if not rows:
        raise UsageError("requests.jsonl has no requests to run")
    flags = [_epsilon_set(item) for item in rows]
    if any(flags) and not all(flags):
        raise UsageError(
            f"epsilon_cutoff must be set on every request of a run or on none; {sum(flags)} of {len(flags)} set it"
        )
    separated = [_separators_set(item) for item in rows]
    if any(separated) and not all(separated):
        raise UsageError(
            f"separators must be true on every request of a run or on none; {sum(separated)} of {len(separated)} set it"
        )
    datasets = {_dataset_of(item) for item in rows}
    if len(datasets) != 1 or not isinstance(next(iter(datasets)), str) or not next(iter(datasets)):
        raise UsageError(
            "the requests of one run must share one meta.dataset, a non-empty string; "
            f"found {sorted(str(value) for value in datasets)}"
        )
    return all(flags)


_UNSAFE_ID_CHARS = frozenset('/\\:*?"<>|')


def _select(args, every: list[dict]) -> list[dict]:
    """The requests this invocation runs: all of them, or those named by --ids-file, then the first
    --limit of those. A request id must be unique in the file and must work as a file name."""
    seen: set[str] = set()
    for item in every:
        request_id = item.get("id")
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id != request_id.strip()
            or request_id in (".", "..")
            or set(request_id) & _UNSAFE_ID_CHARS
        ):
            raise UsageError(f"request id {request_id!r} cannot be a file name")
        if request_id in seen:
            raise UsageError(f"request id {request_id!r} appears more than once")
        seen.add(request_id)
    rows = every
    if args.ids_file is not None:
        wanted = {line.strip() for line in args.ids_file.read_text(encoding="utf-8").splitlines() if line.strip()}
        missing = sorted(wanted - seen)
        if missing:
            raise UsageError(f"--ids-file names ids that are not in {args.requests}: {missing[:10]}")
        rows = [item for item in every if item["id"] in wanted]
    if args.limit is not None:
        if args.limit < 1:
            raise UsageError("--limit must be at least 1")
        rows = rows[: args.limit]
    return rows


def _run_settings(args, rows: list[dict], reference: bool) -> dict:
    """What identifies a run directory: a resume must give the same values."""
    return {
        "backend": BACKEND,
        "backend_url": None,
        "model_tag": args.model_tag,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "capacity": args.capacity,
        "dataset": rows[0]["meta"]["dataset"],
        "sampling": {"sampler": "reference" if reference else "default", "max_new_tokens": args.max_new_tokens},
    }


def _backend_identity(checkpoint: str) -> dict:
    """What the run directory records about the checkpoint, with the keys of /health's engine block
    (eval/d3eval/teacher.py IDENTITY_KEYS). Read from the directory and git, so a refusal loads no model."""
    revision = student_checkpoint_revision(checkpoint) if _is_student(checkpoint) else read_revision(checkpoint)
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_revision": revision,
        "fish_speech_commit": _fish_commit(),
    }


def _refusal(rd: RunDir, rows: list[dict], expected: dict, identity: dict) -> str | None:
    """Why this invocation may not resume the run directory, or None. Checked before anything is written."""
    existing = rd.read_run()
    if existing is not None:
        for key in expected:
            if existing.get(key) != expected[key]:
                return f"refusing to resume {rd.path}: {key}: run dir has {existing.get(key)!r}, this call has {expected[key]!r}"
        recorded = (existing.get("backend_identity") or {}).get("checkpoint_revision")
        now = identity["checkpoint_revision"]
        if recorded is not None and recorded != now:
            return f"refusing to resume {rd.path}: backend_identity.checkpoint_revision: run dir has {recorded!r}, this call has {now!r}"
    stored = {item["id"]: item for item in rd.read_requests()}
    for item in rows:
        have = stored.get(item["id"])
        if have is not None and have != item:
            return f"refusing to resume {rd.path}: request {item['id']!r} differs from the one already stored in {rd.requests_path}"
    return None


class Clips:
    """Reference and previous-take audio. Each path is read and encoded once, and its length is checked
    against the limit of the role it is used in (references 60 s, previous takes 100 s). A codes file
    next to a generated take (<dir>/wavs/<id>.wav with <dir>/codes/<id>.npy) is used without encoding."""

    def __init__(self, engine) -> None:
        self._engine = engine
        self._audio: dict[str, tuple[torch.Tensor, float]] = {}
        self._files: dict[str, torch.Tensor] = {}

    def audio_codes(self, path: str, limit_seconds: float) -> torch.Tensor:
        path = local(path)  # D3_PATH_MAP (teacher/localpath.py); unchanged when unset
        if path not in self._audio:
            wav, rate = _read_audio(TakeSpec(text="", kind="audio_path", value=path), MAX_PREVIOUS_TAKE_SECONDS)
            self._audio[path] = (self._engine.encode_audio(wav, rate), len(wav) / rate)
        codes, seconds = self._audio[path]
        if seconds > limit_seconds:
            raise RequestRejected(f"audio is {seconds:.1f} s long; the limit is {limit_seconds} s")
        return codes

    def codes_file(self, path: Path) -> torch.Tensor:
        path = Path(local(path))
        key = str(path)
        if key not in self._files:
            try:
                self._files[key] = torch.as_tensor(np.load(path, allow_pickle=False).astype(np.int64))
            except (OSError, ValueError, EOFError) as error:  # EOFError: an empty file, which np.load reports as no data
                raise RequestRejected(f"codes file {path} cannot be read: {error}") from None
        return self._files[key]

    def previous_codes(self, take: dict) -> torch.Tensor:
        if take.get("codes_path") is not None:
            return self.codes_file(Path(take["codes_path"]))
        audio = Path(local(take["audio_path"]))
        sibling = audio.parent.parent / "codes" / f"{audio.stem}.npy"
        if audio.parent.name == "wavs" and audio.suffix == ".wav" and sibling.is_file():
            return self.codes_file(sibling)
        return self.audio_codes(take["audio_path"], MAX_PREVIOUS_TAKE_SECONDS)


def infill_for(item: dict, engine, clips: Clips) -> Infill | None:
    """The kept source audio of an infill request, cut at its prefix and suffix frames; None without infill."""
    spec = item.get("infill")
    if spec is None:
        return None
    source = spec["source"]
    if "codes_path" in source:
        codes = clips.codes_file(Path(source["codes_path"]))
    else:
        codes = clips.audio_codes(source["audio_path"], MAX_PREVIOUS_TAKE_SECONDS)
    return cut_infill(codes, spec["prefix_frames"], spec["suffix_frames"], spec.get("frames_hint"), engine.model.config)


def prompt_for(item: dict, engine, clips: Clips) -> torch.Tensor:
    """The prompt rows of one request, built as Engine.synthesize builds them. A request with a system
    text or infill goes through teacher/native_prompt.py; any other through fish's builder, as before."""
    references = item.get("references") or []
    previous = item.get("previous_takes") or []
    system = item.get("system")
    infill = infill_for(item, engine, clips)
    arguments = (
        item["text"],
        engine.tokenizer,
        engine.model.config,
        [reference["text"] for reference in references],
        [clips.audio_codes(reference["audio_path"], MAX_REFERENCE_SECONDS) for reference in references],
        [(take["text"], clips.previous_codes(take)) for take in previous],
    )
    if system is None and infill is None:
        prompt = fish_generate.build_drama3_prompt(*arguments)
    else:
        prompt = build_native_prompt(*arguments, system=system, infill=infill)
    transform = getattr(engine.model, "prompt_transform", None)  # 拆字版学生（student/char_split.py）
    return prompt if transform is None else transform(prompt)


def _request_for(item: dict, args) -> SynthesisRequest:
    """The request's sampler values as Engine.synthesize takes them: a null field keeps the Engine's
    default, and a null max_new_tokens is the command line's. The values are checked as the engine
    checks them."""
    sampling = item.get("sampling") or {}
    values = {
        name: sampling[name]
        for name in ("temperature", "top_p", "top_k", "epsilon_cutoff")
        if sampling.get(name) is not None
    }
    max_new_tokens = sampling.get("max_new_tokens")
    request = SynthesisRequest(
        text=item["text"],
        max_new_tokens=args.max_new_tokens if max_new_tokens is None else max_new_tokens,
        **values,
    )
    _check_parameters(request)
    return request


def _sampling_for(request: SynthesisRequest, reference_sampling: str | None) -> RowSampling:
    try:
        return row_sampling(request, reference_sampling)
    except ValueError as error:
        raise RequestRejected(str(error)) from None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _npy_bytes(codes: np.ndarray) -> bytes:
    """codes [N, T] as the int16 .npy that codes/<id>.npy holds."""
    buffer = io.BytesIO()
    np.save(buffer, codes.astype(np.int16), allow_pickle=False)
    return buffer.getvalue()


def split_segments(frames: np.ndarray, separator_id: int) -> tuple[np.ndarray, list[int]]:
    """The audio rows of a request's frames [T, 1 + N], with the separator rows dropped, and the number of
    audio frames in each segment between separators (len = separators + 1; a segment may be empty)."""
    segments = [0]
    audio = []
    for row in frames:
        if row[0] == separator_id:
            segments.append(0)
        else:
            segments[-1] += 1
            audio.append(row)
    return (np.stack(audio) if audio else frames[:0]), segments


def _separator_id(tokenizer) -> int:
    token = tokenizer.token_to_id(AUDIO_SEPARATOR)
    if token is None:
        raise RuntimeError(f"the tokenizer has no {AUDIO_SEPARATOR} token")
    return token


def _decode_audio(engine, codes: np.ndarray) -> np.ndarray:
    """One request's codec decode, as Engine.synthesize does it: the same autocast rule, and the
    cache handed back after a long take."""
    parameter = next(engine.codec.parameters())
    device = parameter.device
    indices = torch.as_tensor(codes, dtype=torch.long)[None].to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=parameter.dtype, enabled=device.type == "cuda"):
        decoded = decode_codes(engine.codec, indices)[0, 0]
    audio = decoded.float().cpu().numpy()
    del decoded, indices
    if codes.shape[1] > DECODE_CACHE_RELEASE_FRAMES and device.type == "cuda":
        torch.cuda.empty_cache()
    return audio


@dataclass
class _Totals:
    """What one invocation wrote, for its gen_stats.json entry."""

    n_ok: int = 0
    n_error: int = 0
    frames: int = 0
    audio_seconds: float = 0.0
    codec_s: float = 0.0
    finish_reasons: Counter = field(default_factory=Counter)
    device_free_gib_min: float | None = None
    n_clamped: int = 0
    n_clamped_length: int = 0
    clamped_length_ids: list = field(default_factory=list)


def _log(message: str) -> None:
    """A progress or clamp line: stderr, flushed, so a long run shows it as it happens."""
    print(message, file=sys.stderr, flush=True)


class _Progress:
    """Progress lines for the generation loop: one every PROGRESS_EVERY completed requests (the count covers the
    whole invocation, rejections included) and one every PROGRESS_SECONDS while the loop runs. free_gib is None
    on CPU, where the device reads n/a."""

    def __init__(self, *, total: int, began: float, totals: _Totals, device, free_gib, clock) -> None:
        self.total = total
        self.began = began
        self.totals = totals
        self.device = device
        self.free_gib = free_gib
        self.clock = clock
        self.next_mark = PROGRESS_EVERY
        self.last_at = clock()

    def completed(self) -> None:
        done = self.totals.n_ok + self.totals.n_error
        if done >= self.next_mark:
            self.next_mark = (done // PROGRESS_EVERY + 1) * PROGRESS_EVERY
            self._emit()

    def tick(self) -> None:
        if self.clock() - self.last_at >= PROGRESS_SECONDS:
            self._emit()

    def _emit(self) -> None:
        now = self.clock()
        self.last_at = now
        totals = self.totals
        done = totals.n_ok + totals.n_error
        elapsed = now - self.began
        rate = totals.frames / elapsed if elapsed > 0 else 0.0
        free = "n/a (cpu)" if self.free_gib is None else f"{self.free_gib(self.device):.1f} GiB"
        _log(
            f"progress: {done}/{self.total} done ({totals.n_ok} ok, {totals.n_error} error), "
            f"{rate:.1f} frames/s, device free {free}"
        )


def _append_stats(rd: RunDir, entry: dict) -> None:
    path = rd.path / GEN_STATS
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not isinstance(existing, list):
        raise ValueError(f"{path} does not hold a list")
    write_json_atomic(path, [*existing, entry])


def _stats_entry(totals: _Totals, timing: dict, loop: LoopTimes, args, stopped: str | None) -> dict:
    return {
        "n_ok": totals.n_ok,
        "n_error": totals.n_error,
        "frames": totals.frames,
        "audio_seconds": totals.audio_seconds,
        "prepare_s": timing.get("prepare_s", 0.0),
        "capture_s": timing.get("capture_s", 0.0),
        "loop_wall_s": loop.loop_wall_s,
        "prefill_s": loop.prefill_s,
        "step_s": loop.step_s,
        "codec_s": totals.codec_s,
        "frames_per_s_end_to_end": totals.frames / loop.loop_wall_s if loop.loop_wall_s else None,
        "finish_reasons": dict(totals.finish_reasons),
        "slots": args.slots,
        "capacity": timing.get("capacity"),
        "peak_reserved_gib": timing.get("peak_reserved_gib"),
        "device_free_gib_min": totals.device_free_gib_min,
        "n_clamped": totals.n_clamped,
        "n_clamped_length": totals.n_clamped_length,
        "clamped_length_ids": totals.clamped_length_ids,
        "seed": timing.get("seed"),
        "stopped": stopped,
    }


def _error_row(request_id: str, message: str, elapsed_s: float | None, error_kind: str, attempts: int) -> dict:
    return {
        "id": request_id,
        "status": "error",
        "wav": None,
        "finish_reason": None,
        "completion_tokens": None,
        "sample_rate": None,
        "duration_s": None,
        "elapsed_s": None if elapsed_s is None else round(elapsed_s, 3),
        "error_kind": error_kind,
        "attempts": attempts,
        "error": message,
    }


def _needs_run(latest_row: dict | None, rd: RunDir, request_id: str) -> bool:
    """A request is generated unless its latest result is ok with its wav and codes on disk, or is a
    rejection (a rejected request is not retried; the others are)."""
    if latest_row is None:
        return True
    if latest_row.get("status") == "ok":
        codes = rd.path / "codes" / f"{request_id}.npy"
        return not (rd.wav_path(request_id).is_file() and codes.is_file())
    return latest_row.get("error_kind") != "rejected"


def _exit_code(rd: RunDir) -> int:
    """0 when every planned request (every id in requests.jsonl) has an ok result, else 1."""
    latest = rd.latest_results()
    planned = [item["id"] for item in rd.read_requests()]
    return 0 if all((latest.get(request_id) or {}).get("status") == "ok" for request_id in planned) else 1


def _generate(args, rd: RunDir, todo: list[dict], latest: dict, loader, totals: _Totals, timing: dict, loop: LoopTimes, reference: bool) -> None:
    """The part that loads the model and writes results. Anything it raises stops the run; the caller
    writes the stats entry from totals, timing and loop, which hold what happened up to the failure.
    reference: every request sets epsilon_cutoff, so the run decodes with the reference sampler
    (argmax fallback), as Engine.synthesize does."""
    reference_sampling = "argmax" if reference else None
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        _assert_one_card_visible(device)  # before the model loads, so a wrong card is never loaded
    timing["seed"] = _seed_run(args.seed, cuda)
    engine = loader(args.checkpoint, args.device)
    prepare_began = time.perf_counter()  # prepare_s counts the request preparation, not the model load
    model = engine.model
    capacity = min(args.capacity, model.config.text.max_position_embeddings)
    timing["capacity"] = capacity
    clips = Clips(engine)

    def attempts_of(request_id: str) -> int:
        return int((latest.get(request_id) or {}).get("attempts") or 0) + 1

    def sample_device() -> None:
        if cuda:
            free = _device_free_gib(device)
            if totals.device_free_gib_min is None or free < totals.device_free_gib_min:
                totals.device_free_gib_min = free

    jobs = []
    for item in todo:
        try:
            _check_request_shape(item)
            request = _request_for(item, args)
            prompt = prompt_for(item, engine, clips)
            infill = infill_for(item, engine, clips)
            if capacity - len(prompt) < 1:
                raise RequestRejected(
                    f"prompt has {len(prompt)} rows and the decoder holds {capacity} positions; no room to generate"
                )
            # The codec decodes prefix + middle + suffix in one pass, so the kept frames count against its cap too.
            kept = 0 if infill is None else infill.prefix.shape[1] + infill.suffix.shape[1]
            if MAX_CODEC_FRAMES - kept < 1:
                raise RequestRejected(f"the kept infill frames ({kept}) leave no room under the codec cap {MAX_CODEC_FRAMES}")
            sampling = _sampling_for(request, reference_sampling)
        except _REJECTS as error:
            rd.append_result(_error_row(item["id"], f"{type(error).__name__}: {error}", None, "rejected", attempts_of(item["id"])))
            totals.n_error += 1
            sample_device()
            continue
        except Exception as error:
            # Not the request's input: the run stops, and the message names the request, so --ids-file can skip it.
            raise RuntimeError(f"building request {item['id']!r} failed: {type(error).__name__}: {error}") from error
        budget = min(request.max_new_tokens, capacity - len(prompt), MAX_CODEC_FRAMES - kept)
        clamped = budget < request.max_new_tokens
        if clamped:
            totals.n_clamped += 1
            _log(
                f"clamped {item['id']}: budget {budget} < requested {request.max_new_tokens} "
                f"(capacity {capacity}, prompt {len(prompt)} rows)"
            )
        jobs.append(
            Job(
                id=item["id"],
                prompt=prompt,
                sampling=sampling,
                budget=budget,
                clamped=clamped,
                infill=infill,
                separators=_separators_set(item),
            )
        )
    timing["prepare_s"] = time.perf_counter() - prepare_began

    # A run sets separators on every request or on none (_check_run_rows), so one decoder setting serves all.
    separator_id = _separator_id(engine.tokenizer) if any(job.separators for job in jobs) else None
    decoder = BatchDecoder(
        model,
        slots=args.slots,
        capacity=capacity,
        kv_buckets=(1024, 2048),
        reference_sampling=reference_sampling,
        prefill_chunk=args.prefill_chunk,
        separator_id=separator_id,
    )
    capture_began = time.perf_counter()
    if cuda:
        graphs = BatchDecodeGraphs(decoder)
        graphs.capture_all()
        base_step = graphs.step
    else:
        base_step = decoder.step
    timing["capture_s"] = time.perf_counter() - capture_began

    step_calls = 0

    def step():
        nonlocal step_calls
        step_calls += 1
        if cuda and step_calls % DEVICE_SAMPLE_STEPS == 0:
            sample_device()
        progress.tick()
        return base_step()

    def finish(job, frames, reason, elapsed):
        segments = None
        if job.separators:
            frames, segments = split_segments(frames, separator_id)
        codes = np.ascontiguousarray(frames[:, 1:].T).astype(np.int64)
        # The wav is the decode of the whole span: the kept prefix, the middle and the kept suffix.
        span = codes
        if job.infill is not None:
            span = np.concatenate((job.infill.prefix.numpy(), codes, job.infill.suffix.numpy()), axis=1)
        codec_began = time.perf_counter()
        audio = _decode_audio(engine, span) if span.shape[1] else np.zeros(0, dtype=np.float32)
        totals.codec_s += time.perf_counter() - codec_began
        rate = engine.codec.sample_rate
        relpath = rd.write_wav(job.id, _encode_wav(audio, rate))
        write_bytes_atomic(rd.path / "codes" / f"{job.id}.npy", _npy_bytes(codes))
        result = {
            "id": job.id,
            "status": "ok",
            "wav": relpath,
            "finish_reason": reason,
            "completion_tokens": codes.shape[1],
            "sample_rate": rate,
            "duration_s": round(len(audio) / rate, 3),
            "elapsed_s": round(elapsed, 3),
            "error_kind": None,
            "attempts": attempts_of(job.id),
            "error": None,
        }
        if job.infill is not None:
            result["infill"] = {
                "prefix_frames": job.infill.prefix.shape[1],
                "suffix_frames_kept": job.infill.suffix.shape[1],
                "middle_frames": codes.shape[1],
            }
        if segments is not None:
            result["segments"] = segments
            result["separators"] = len(segments) - 1
        rd.append_result(result)
        totals.n_ok += 1
        totals.frames += codes.shape[1]
        totals.audio_seconds += len(audio) / rate
        totals.finish_reasons[reason] += 1
        if job.clamped and reason == "length":
            totals.n_clamped_length += 1
            if len(totals.clamped_length_ids) < CLAMPED_ID_LIMIT:
                totals.clamped_length_ids.append(job.id)
        sample_device()
        progress.completed()

    def fail(job, message, elapsed):
        rd.append_result(_error_row(job.id, message, elapsed, "server_or_unknown", attempts_of(job.id)))
        totals.n_error += 1
        sample_device()
        progress.completed()

    progress = _Progress(
        total=len(todo),
        began=CLOCK(),
        totals=totals,
        device=device,
        free_gib=_device_free_gib if cuda else None,
        clock=CLOCK,
    )
    try:
        run_continuous(
            decoder,
            step,
            jobs,
            eos_id=model.config.eos_token_id,
            on_finish=finish,
            on_error=fail,
            sync=(lambda: _cuda_synchronize(device)) if cuda else None,
            times=loop,
        )
    finally:
        if cuda:
            # A stopped run may leave the device in an error state; the error that stopped it is the one
            # to report, so a failure to read the peak here is not allowed to replace it.
            with contextlib.suppress(Exception):
                timing["peak_reserved_gib"] = _peak_reserved_gib(device)


def _write_and_generate(args, rd: RunDir, rows: list[dict], expected: dict, identity: dict, todo: list[dict], latest: dict, loader, reference: bool) -> int:
    if rd.read_run() is None:
        rd.write_run({**expected, "backend_identity": identity,
                      "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": _git_commit()})
    stored = {item["id"] for item in rd.read_requests()}
    rd.append_requests([item for item in rows if item["id"] not in stored])

    totals, timing, loop = _Totals(), {}, LoopTimes()
    try:
        _generate(args, rd, todo, latest, loader, totals, timing, loop, reference)
    except Exception as error:  # the run stops here; the rows written so far stand, and a rerun resumes
        stopped = f"{type(error).__name__}: {error}"
        _append_stats(rd, _stats_entry(totals, timing, loop, args, stopped))
        print(f"error: the run stopped: {stopped}", file=sys.stderr)
        return 1
    _append_stats(rd, _stats_entry(totals, timing, loop, args, None))
    return _exit_code(rd)


def _run(args, rd: RunDir, rows: list[dict], expected: dict, identity: dict, reference: bool, loader) -> int:
    refusal = _refusal(rd, rows, expected, identity)
    if refusal is not None:
        print(f"error: {refusal}", file=sys.stderr)
        return 2
    latest = rd.latest_results()
    todo = [item for item in rows if _needs_run(latest.get(item["id"]), rd, item["id"])]
    if not todo:
        _append_stats(rd, _stats_entry(_Totals(), {}, LoopTimes(), args, None))
        return _exit_code(rd)
    try:
        with _device_lock(args):
            return _write_and_generate(args, rd, rows, expected, identity, todo, latest, loader, reference)
    except GpuBusyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None, *, load_engine=None) -> int:
    args = _parse_args(argv)
    loader = load_engine or _load_engine
    try:
        _validate_args(args)
        rows = shard_rows(_select(args, read_jsonl(args.requests)), args.shard)
        reference = _check_run_rows(rows)
        identity = _backend_identity(args.checkpoint)
        if args.model_tag is None:
            args.model_tag = _default_model_tag(args.checkpoint)
    except (UsageError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    expected = _run_settings(args, rows, reference)
    rd = RunDir(args.out)
    try:
        with RunLock(rd.path):
            return _run(args, rd, rows, expected, identity, reference, loader)
    except RunLockedError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

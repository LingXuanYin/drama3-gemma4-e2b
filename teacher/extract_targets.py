"""Offline targets for distillation (ticket 07): the teacher-forced pass over the samples of a run.

For every ok, eos-finished sample of a run directory, the batch generator's prompt is rebuilt, the
teacher runs forward_targets over prompt + codes, and the result is stored as
OUT_DIR/targets/<id>.safetensors. OUT_DIR/manifest.jsonl gets one row per stored sample, meta.json says
what the targets were made with, errors.jsonl holds the samples that could not be made.

    python -m teacher.extract_targets --run RUN_DIR --out OUT_DIR --checkpoint DIR [--verify K] [--batch-rows N]
        [--batch-samples B] [--offload auto|on|off] [--shard i/N]

--shard i/N keeps the ids with int(sha256(id), 16) % N == i (after --ids-file and --limit). Each shard writes its own
OUT_DIR; the student loader (student.data.TargetSet) takes several target dirs, and ids must not repeat across them.

--batch-rows N (default 8192) runs the teacher over several samples per forward: the samples are
sorted by length and cut into batches of at most N padded rows (samples x the longest) and at most
--batch-samples B samples (default 16; the batch caches are B x 2048 positions, 0.1 GiB per sample),
and the writes run on one background thread. --batch-rows 0 runs one sample at a time, as before.
--offload (default auto: on when the card has under 30 GiB, an L4) loads the teacher with lm_head,
the token embeddings and the tower's layers on the CPU (teacher.load.load_teacher), about 3 GiB less
on the card; the stored targets are the same.

Nothing is written before every refusal check has passed. A call with nothing to extract does not load
the model or take the GPU lock. On CUDA the run takes the A100's lock (teacher/gpu_lock.py) from the
load to the end, as batch_generate does. --verify K reads K random stored targets back and checks
their code 0 against their main-token logits (verify.json).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, safe_open, save

_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"  # d3eval lives here, not in a package of this project
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from d3eval.runfiles import (  # noqa: E402
    RunDir,
    RunLock,
    RunLockedError,
    append_jsonl,
    parse_shard,
    read_jsonl,
    shard_rows,
    write_bytes_atomic,
    write_json_atomic,
)

from teacher.batch_generate import (  # noqa: E402
    Clips,
    UsageError,
    _REJECTS,
    _assert_one_card_visible,
    _check_request_shape,
    _device_free_gib,
    _is_student,
    _load_engine,
    _select,
    prompt_for,
)
from teacher.engine import Engine  # noqa: E402
from teacher.gpu_lock import A100_UUID, GpuBusyError, gpu_lock, pin_card  # noqa: E402
from teacher.localpath import local  # noqa: E402
from teacher.identity import read_revision  # noqa: E402
from teacher.teacher_forced import (  # noqa: E402
    BATCH_MAX_LENGTH,
    BATCH_MAX_SAMPLES,
    DEFAULT_CHUNK,
    forward_targets,
    forward_targets_batch,
    audio_separator_id,
    main_candidate_ids,
    with_separators,
)  # noqa: E402

FORMAT_VERSION = 1
MAIN_RECOMPUTE = "recompute from hidden"  # meta.json main_logits under --no-main-logits
OFFLOAD_BELOW_GIB = 30  # --offload auto: an L4 (22.5 GiB) offloads; the 32 GiB A100 here and a 40 GiB one do not
META = "meta.json"
MANIFEST = "manifest.jsonl"
ERRORS = "errors.jsonl"
VERIFY = "verify.json"
LOCK_TICKET = "07"  # the GPU lock file names the ticket that holds it
DEFAULT_ETA_MINUTES = 240
PROGRESS_EVERY = 50  # a progress line every this many completed samples
PROGRESS_SECONDS = 60  # and one at least this often while the run goes
CLOCK = time.perf_counter  # tests replace it to make a minute pass
TEACHER_KEYS = ("checkpoint", "checkpoint_revision", "fish_speech_commit")
VERIFY_SEED = 20261127  # fixed, so the same K samples are checked on every call
VERIFY_TOP = 30  # the argmax must be among the top 30 main tokens
VERIFY_THRESHOLD = 0.98  # the share of frames whose code 0 is among the top 30 (the gate)
VERIFY_TEMPERATURE = 0.7  # the sampling temperature the samples were drawn at
CONFIDENT = 0.9  # a position is confident when its softmax maximum exceeds this
DEFAULT_BATCH_ROWS = 8192  # padded rows (samples x the longest) per backbone forward; 0 runs one sample at a time
MAX_PENDING_WRITES = 16  # target writes queued on the writer thread before the main thread waits for the oldest
PREPARE_WINDOW = 256  # samples prepared (read, prompt built) and sorted by length before their batches run


class Refusal(Exception):
    """The call may not go on (exit 2). It is raised before anything is written."""


@dataclass
class _Plan:
    """What this call does with the selected requests, decided without the model."""

    to_extract: list = field(default_factory=list)  # requests whose target is not stored yet
    errors: dict = field(default_factory=dict)  # id -> why it cannot be extracted (this call's)
    done: list = field(default_factory=list)  # ids already stored from the same codes
    skipped: int = 0  # not ok, or no codes file: not samples of the run
    stored: list = field(default_factory=list)  # ids stored by this call
    current: str | None = None  # the sample being stored now, named in the message if the run stops
    segments: dict = field(default_factory=dict)  # id -> audio frames per segment, for a separators run's samples


def _codes_problem(codes: np.ndarray, config) -> str | None:
    """Why these codes cannot be a sample, or None. Checked before the forward, so a bad sample is an
    error row and not a crash in the middle of the run."""
    width = config.audio_decoder.vocab_size
    count = config.audio_decoder.num_codebooks
    if codes.ndim != 2 or codes.shape[0] != count:
        return f"codes must be [{count}, frames]; got {tuple(codes.shape)}"
    if not np.issubdtype(codes.dtype, np.integer):
        return f"codes must be integers; got {codes.dtype}"
    if codes.size and (codes.min() < 0 or codes.max() >= width):
        return f"codes must be in [0, {width})"
    return None


def _manifest_rows(out: Path) -> dict[str, dict]:
    """manifest.jsonl by id. A later row for an id replaces an earlier one."""
    return {row["id"]: row for row in read_jsonl(out / MANIFEST)}


def _stored(out: Path, row: dict) -> bool:
    """A manifest row whose target file is there with the size the row records. A file that is
    missing or has another size (a torn write, say) is not stored and is extracted again."""
    path = out / row["file"]
    return path.is_file() and path.stat().st_size == row["bytes"]


def _stored_codes(out: Path, row: dict) -> np.ndarray:
    """The codes a stored target was made from, read on their own (the rest of the file is not read).
    A target that cannot be read cannot be compared with this run's codes, so it is a refusal."""
    try:
        with safe_open(out / row["file"], framework="pt") as handle:
            return handle.get_tensor("codes").numpy()
    except Exception as error:  # safetensors raises its own error class for a file it cannot parse
        raise Refusal(
            f"sample {row['id']!r}: {row['file']} is stored but cannot be read ({error}), so its codes cannot be "
            "compared with this run's. Nothing was written."
        ) from error


def _read_codes(path: Path) -> np.ndarray | None:
    """One sample's codes, or None when the file cannot be read as an array. An empty file raises EOFError
    in np.load, a partly written one ValueError: neither may stop the run, or the same sample blocks it."""
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None


def _rewrite_manifest(out: Path) -> None:
    """manifest.jsonl with only the stored rows, one per id. Rows whose file is gone or has another size
    are dropped (their samples are extracted again), and a torn last line goes with them."""
    rows = [row for row in _manifest_rows(out).values() if _stored(out, row)]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_bytes_atomic(out / MANIFEST, text.encode("utf-8"))


def _write_errors(out: Path, new: dict[str, str], done: list[str]) -> None:
    """errors.jsonl holds one row per id that could not be extracted. Samples extracted now leave it;
    the errors of this call are added; errors from earlier calls on other samples stay."""
    path = out / ERRORS
    merged = {row["id"]: row["error"] for row in read_jsonl(path)}
    for request_id in done:
        merged.pop(request_id, None)
    merged.update(new)
    text = "".join(json.dumps({"id": key, "error": value}, ensure_ascii=False) + "\n" for key, value in merged.items())
    write_bytes_atomic(path, text.encode("utf-8"))


def _expected_meta(engine, keep_main: bool = True) -> dict:
    """What meta.json holds for this engine: the format, the teacher's identity, the chunk size and the
    main-token layout. An OUT_DIR written under other values is refused."""
    config = engine.model.config
    main_ids = main_candidate_ids(config, audio_separator_id(engine.model)).tolist()
    if main_ids[0] != config.eos_token_id:
        raise Refusal(
            f"column 0 of the main-token layout is {main_ids[0]}, not eos ({config.eos_token_id}); verify reads "
            "the semantic start from column 1, so these targets could not be checked. Nothing was written."
        )
    info = engine.info()
    meta = {
        "format_version": FORMAT_VERSION,
        "main_ids": main_ids,
        "teacher": {key: info.get(key) for key in TEACHER_KEYS},
        "chunk": DEFAULT_CHUNK,
    }
    if not keep_main:  # absent = stored, as every OUT_DIR made before the option
        meta["main_logits"] = MAIN_RECOMPUTE
    return meta


def _meta_for(engine, run_path: Path, keep_main: bool = True) -> dict:
    return {
        **_expected_meta(engine, keep_main),
        "source_runs": [run_path.resolve().as_posix()],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _check_meta(engine, out: Path, keep_main: bool = True) -> None:
    """Refuses (before anything is written) an OUT_DIR whose meta.json was made under other values."""
    expected = _expected_meta(engine, keep_main)
    path = out / META
    if not path.is_file():
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in ("main_logits",):  # an OUT_DIR holds one format: stored main_logits, or none to recompute
        if meta.get(key) != expected.get(key):
            raise Refusal(
                f"refusing to extract into {out}: main_logits is {meta.get(key) or 'stored'} there and "
                f"{expected.get(key) or 'stored'} for this call. Nothing was written."
            )
    for key, value in expected.items():
        if meta.get(key) != value:
            raise Refusal(
                f"refusing to extract into {out}: {key} is {meta.get(key)!r} there and {value!r} for this call. "
                "Nothing was written."
            )


def _record_source(out: Path, run_path: Path) -> None:
    """Lists the run in meta.json's source_runs, once."""
    path = out / META
    meta = json.loads(path.read_text(encoding="utf-8"))
    source = run_path.resolve().as_posix()
    if source not in meta["source_runs"]:
        write_json_atomic(path, {**meta, "source_runs": [*meta["source_runs"], source]})


def _warn_fish_commit(run: RunDir, engine) -> None:
    """A warning, not a refusal: the run was made at one fish-speech commit and this engine is at another.
    The check needs the engine, so it runs once the model is loaded; nothing is compared when either side
    does not know its commit."""
    recorded = ((run.read_run() or {}).get("backend_identity") or {}).get("fish_speech_commit")
    current = engine.info().get("fish_speech_commit")
    if recorded is not None and current is not None and recorded != current:
        print(
            f"warning: {run.path} was made at fish_speech_commit {recorded}; this engine is at {current}",
            file=sys.stderr,
            flush=True,
        )


def _check_run(run: RunDir, checkpoint: str) -> None:
    """The run's samples are the teacher's own frames, so the targets must come from the same checkpoint:
    the same directory, and the revision the run recorded must be the directory's revision now. Read from
    the files, before any model is loaded. A run made before a revision was recorded has none to compare."""
    info = run.read_run()
    if info is None:
        raise Refusal(f"{run.path} is not a run directory (no run.json)")
    recorded = info.get("checkpoint") or (info.get("backend_identity") or {}).get("checkpoint")
    if recorded is not None and Path(local(recorded)).resolve() != Path(local(checkpoint)).resolve():
        raise Refusal(
            f"{run.path} was made by checkpoint {recorded!r}, and this call names {checkpoint!r}. Nothing was written."
        )
    recorded_revision = (info.get("backend_identity") or {}).get("checkpoint_revision")
    if recorded_revision is not None:
        try:
            revision = read_revision(checkpoint)
        except ValueError as error:  # an identity file that cannot be read is not a revision to fall back from
            raise Refusal(f"{checkpoint} has an identity file that cannot be read ({error}). Nothing was written.") from error
        if revision != recorded_revision:
            raise Refusal(
                f"{run.path} was made from checkpoint revision {recorded_revision!r}, and {checkpoint!r} has "
                f"revision {revision!r} now. Nothing was written."
            )


def _plan(run: RunDir, out: Path, rows: list[dict]) -> _Plan:
    """Decided without the model: which of the selected requests need extracting, the errors this run
    already shows, and the ids stored already. A stored target whose codes differ from this run's is a
    refusal: nothing is overwritten."""
    stored = _manifest_rows(out)
    if stored and not (out / META).is_file():
        raise Refusal(f"{out} has stored targets but no {META}; refusing to write into it. Nothing was written.")
    latest = run.latest_results()
    plan = _Plan()
    for item in rows:
        request_id = item["id"]
        result = latest.get(request_id)
        codes_path = run.path / "codes" / f"{request_id}.npy"
        if result is None or result["status"] != "ok" or not codes_path.is_file():
            plan.skipped += 1  # not a sample of this run: skipped, not an error
            continue
        if result["finish_reason"] != "eos":
            plan.errors[request_id] = f"finish_reason is {result['finish_reason']!r}, not 'eos'"
            continue
        if len(result.get("segments") or []) > 1:  # a separators run: codes/<id>.npy holds the audio frames only
            plan.segments[request_id] = result["segments"]
        row = stored.get(request_id)
        if row is not None and _stored(out, row):
            codes = _read_codes(codes_path)
            if codes is None:
                raise Refusal(
                    f"{codes_path} cannot be read, so {request_id!r} cannot be confirmed against its stored target "
                    f"{row['file']}. Nothing was written."
                )
            if request_id in plan.segments:
                codes = with_separators(codes, plan.segments[request_id])
            if not np.array_equal(_stored_codes(out, row), codes):
                raise Refusal(
                    f"{request_id!r} is already stored in {row['file']} from codes that differ from this run's; "
                    "refusing to overwrite it. Delete that target and its manifest row to replace it. Nothing was written."
                )
            plan.done.append(request_id)
        else:
            plan.to_extract.append(item)
    return plan


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m teacher.extract_targets")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eta-minutes", type=int, default=DEFAULT_ETA_MINUTES, help="the GPU lock's expected end")
    parser.add_argument("--verify", type=int, default=None, metavar="K", help="check K random stored targets afterwards")
    parser.add_argument("--ids-file", type=Path, help="extract only the ids listed in this file, one per line")
    parser.add_argument("--limit", type=int, help="extract only the first N selected requests")
    parser.add_argument("--shard", type=parse_shard, default=None, metavar="i/N",
                        help="extract only the ids whose sha256 %% N == i; each shard writes its own OUT_DIR")
    parser.add_argument("--batch-rows", type=int, default=DEFAULT_BATCH_ROWS,
                        help="padded rows per teacher forward (samples x the longest); 0 runs one sample at a time")
    parser.add_argument("--batch-samples", type=int, default=BATCH_MAX_SAMPLES,
                        help=f"samples per teacher forward, 1 to {BATCH_MAX_SAMPLES}: sizes the batch caches (0.1 GiB per sample)")
    parser.add_argument("--no-main-logits", action="store_true",
                        help="leave main_logits out of the targets (about half of each file); the trainer recomputes them "
                             "from the stored hidden with the frozen lm_head (teacher_forced.teacher_main_logits)")
    parser.add_argument("--offload", choices=("auto", "on", "off"), default="auto",
                        help="teacher lm_head, token embeddings and tower layers on the CPU; auto: on for a card under "
                             f"{OFFLOAD_BELOW_GIB} GiB")
    return parser.parse_args(argv)


def _validate(args) -> None:
    """Refuses values this run cannot use (exit 2, nothing written)."""
    if args.eta_minutes < 1:
        raise UsageError(f"--eta-minutes must be at least 1; got {args.eta_minutes}")
    if args.batch_rows < 0:
        raise UsageError(f"--batch-rows must be 0 or more; got {args.batch_rows}")
    if not 1 <= args.batch_samples <= BATCH_MAX_SAMPLES:
        raise UsageError(f"--batch-samples must be 1 to {BATCH_MAX_SAMPLES}; got {args.batch_samples}")
    if args.verify is not None and args.verify < 1:
        raise UsageError(f"--verify must be at least 1; got {args.verify}")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        raise UsageError(f"--device {args.device!r} is not a torch device: {error}") from None
    if device.type == "cuda" and device.index not in (None, 0):
        raise UsageError(
            f"--device {args.device!r}: the run pins CUDA_VISIBLE_DEVICES to the A100, so its only device is cuda:0"
        )


def _gpu_lock(args):
    """A CUDA run holds the A100's GPU lock from the load to the end and sees the card by its UUID, as
    batch_generate does. A CPU run takes no lock."""
    if torch.device(args.device).type != "cuda":
        return contextlib.nullcontext()
    pin_card()
    return gpu_lock(f"extract targets {args.out.name}", args.eta_minutes, ticket=LOCK_TICKET)


class _Progress:
    """Progress lines on stderr: one every PROGRESS_EVERY completed samples, and one every PROGRESS_SECONDS
    while the run goes. The free memory is the whole card's, and reads n/a on CPU."""

    def __init__(self, total: int, device: torch.device) -> None:
        self.total = total
        self.device = device
        self.began = CLOCK()
        self.last = self.began
        self.done = self.stored = self.errors = 0

    def completed(self, stored: bool) -> None:
        self.done += 1
        if stored:
            self.stored += 1
        else:
            self.errors += 1
        now = CLOCK()
        if self.done % PROGRESS_EVERY == 0 or now - self.last >= PROGRESS_SECONDS:
            self.last = now
            elapsed = now - self.began
            rate = self.stored / elapsed if elapsed > 0 else 0.0
            free = f"{_device_free_gib(self.device):.1f} GiB" if self.device.type == "cuda" else "n/a (cpu)"
            print(
                f"progress: {self.done}/{self.total} done ({self.stored} stored, {self.errors} errors), "
                f"{rate:.2f} targets/s, device free {free}",
                file=sys.stderr,
                flush=True,
            )


@dataclass
class _Prepared:
    """One sample ready for the teacher: its prompt and codes, and its place in the plan (order)."""

    item: dict
    prompt: torch.Tensor
    codes: np.ndarray
    order: int = 0

    @property
    def rows(self) -> int:
        return int(self.prompt.shape[0]) + int(self.codes.shape[1])


def _prepare(engine, run: RunDir, item: dict, clips: Clips, errors: dict[str, str], capacity: int | None,
             segments: list[int] | None = None) -> _Prepared | None:
    """The CPU side of one sample, with every check that needs no forward: its codes and prompt, the
    request shape, the codes' range, the run's capacity. A sample that fails one goes to errors and
    gives None. The prompt may encode reference audio on the card, so this stays on the main thread."""
    request_id = item["id"]
    codes = _read_codes(run.path / "codes" / f"{request_id}.npy")
    if codes is None:
        errors[request_id] = "codes file cannot be read as an array"
        return None
    try:
        _check_request_shape(item)
        prompt = prompt_for(item, engine, clips)
    except _REJECTS as error:
        errors[request_id] = f"{type(error).__name__}: {error}"
        return None
    problem = _codes_problem(codes, engine.model.config)
    if problem is not None:
        errors[request_id] = problem
        return None
    if segments is not None:  # <|audio_separator|> frames go back between the segments, as the model emitted them
        if audio_separator_id(engine.model) is None:
            errors[request_id] = "the run has separators, but the teacher's tokenizer has no <|audio_separator|>"
            return None
        try:
            codes = with_separators(codes, segments)
        except ValueError as error:
            errors[request_id] = f"segments do not match the codes: {error}"
            return None
    prompt_rows, frames = int(prompt.shape[0]), int(codes.shape[1])
    if capacity is not None and prompt_rows + frames > capacity:  # the teacher could not have made this sample
        errors[request_id] = (
            f"prompt and frames need {prompt_rows + frames} rows ({prompt_rows} + {frames}), more than the run's "
            f"capacity {capacity}; nothing is stored for this sample"
        )
        return None
    return _Prepared(item=item, prompt=prompt, codes=codes)


def _finite_problem(targets) -> str | None:
    """Why these targets cannot be stored, or None. A NaN or inf target would be stored and verified as if it were real."""
    for name, tensor in (("hidden", targets.hidden), ("main_logits", targets.main_logits)):
        if not bool(torch.isfinite(tensor).all()):
            return f"{name} has non-finite values (NaN or inf); nothing is stored for this sample"
    return None


def _store(out: Path, sample: _Prepared, targets) -> None:
    """The store step for one sample: its target file, whole or not at all, then its manifest row.
    targets is on the CPU already. In batched mode this runs on the writer thread. A targets.main_logits
    of None (--no-main-logits) is left out of the file."""
    request_id = sample.item["id"]
    tensors = {
        "prompt": sample.prompt.to(torch.int32).contiguous(),
        "codes": torch.as_tensor(sample.codes.astype(np.int16)).contiguous(),
        "hidden": targets.hidden.contiguous(),
    }
    if targets.main_logits is not None:
        tensors["main_logits"] = targets.main_logits.contiguous()
    relpath = f"targets/{request_id}.safetensors"
    path = out / relpath
    write_bytes_atomic(path, save(tensors))  # the target lands whole, or not at all
    meta = sample.item.get("meta") or {}
    append_jsonl(out / MANIFEST, {
        "id": request_id,
        "file": relpath,
        "rows_prompt": int(sample.prompt.shape[0]),
        "frames": int(sample.codes.shape[1]),
        "finish_reason": "eos",  # only eos samples are extracted
        "ability": meta.get("ability"),
        "ref_source": meta.get("ref_source"),
        "bytes": path.stat().st_size,
    })


def _store_one(engine, run: RunDir, out: Path, item: dict, clips: Clips, errors: dict[str, str], capacity: int | None,
               keep_main: bool = True, segments: list[int] | None = None) -> bool:
    """Runs the teacher over one request and stores its target, one sample at a time (batch_rows 0).
    A sample that cannot be built goes to errors and returns False; anything else that raises stops
    the run (the caller's business)."""
    sample = _prepare(engine, run, item, clips, errors, capacity, segments)
    if sample is None:
        return False
    targets = forward_targets(
        engine.model,
        sample.prompt,
        torch.as_tensor(sample.codes.astype(np.int64)),
        chunk=DEFAULT_CHUNK,
        codebooks=False,
    )
    problem = _finite_problem(targets)
    if problem is not None:
        errors[item["id"]] = problem
        return False
    _store(out, sample, targets if keep_main else dataclasses.replace(targets, main_logits=None))
    return True


def _batches(samples: list[_Prepared], batch_rows: int, max_samples: int = BATCH_MAX_SAMPLES) -> list[list[_Prepared]]:
    """Cuts samples into batches in order of length: a batch holds B <= max_samples samples whose padded size,
    B times the longest, stays within batch_rows (a sample alone may exceed it). A sample longer than
    BATCH_MAX_LENGTH is a batch of its own, on the chunked one-at-a-time path."""
    batches: list[list[_Prepared]] = []
    current: list[_Prepared] = []
    for sample in sorted(samples, key=lambda s: (s.rows, s.order)):
        if sample.rows > BATCH_MAX_LENGTH:
            if current:
                batches.append(current)
                current = []
            batches.append([sample])
            continue
        if current and ((len(current) + 1) * sample.rows > batch_rows or len(current) == max_samples):
            batches.append(current)
            current = []
        current.append(sample)
    if current:
        batches.append(current)
    return [sorted(batch, key=lambda s: s.order) for batch in batches]  # a batch's writes go in plan order


class _Writer:
    """The store step on one background thread. A single worker runs the writes in the order they were
    submitted, so manifest rows are appended one at a time and in that order. At most MAX_PENDING_WRITES
    are queued; submit waits for the oldest when there are that many. A failed write raises on the
    main thread (where the run stops, as for any other error); close waits for the rest."""

    def __init__(self, out: Path, plan: _Plan, progress: _Progress) -> None:
        self.out, self.plan, self.progress = out, plan, progress
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="store-target")
        self.pending: deque = deque()

    def submit(self, sample: _Prepared, targets) -> None:
        while len(self.pending) >= MAX_PENDING_WRITES:
            self._land_oldest()
        self.pending.append((sample.item["id"], self.pool.submit(_store, self.out, sample, targets)))

    def _land(self, request_id: str, future) -> None:
        future.result()  # raises the writer's exception
        self.plan.stored.append(request_id)
        self.progress.completed(True)

    def _land_oldest(self) -> None:
        request_id, future = self.pending.popleft()
        try:
            self._land(request_id, future)
        except Exception:
            self.plan.current = request_id  # the run's stop message names the sample whose write failed
            raise

    def close(self) -> None:
        """Waits for every queued write and records the ones that landed; then raises the first failure."""
        failure = None
        while self.pending:
            request_id, future = self.pending.popleft()
            try:
                self._land(request_id, future)
            except Exception as error:
                if failure is None:
                    failure = error
                    self.plan.current = request_id
        self.pool.shutdown(wait=True)
        if failure is not None:
            raise failure


def _extract_batched(engine, run: RunDir, out: Path, plan: _Plan, progress: _Progress, batch_rows: int,
                     clips: Clips, capacity: int | None, writer: _Writer, batch_samples: int = BATCH_MAX_SAMPLES,
                     keep_main: bool = True) -> None:
    """Prepares the plan's samples in windows of PREPARE_WINDOW, sorts each window by length, runs the
    teacher over batches of up to batch_rows padded rows, and hands each stored target to the writer."""
    for start in range(0, len(plan.to_extract), PREPARE_WINDOW):
        window: list[_Prepared] = []
        for order, item in enumerate(plan.to_extract[start : start + PREPARE_WINDOW], start):
            sample = _prepare(engine, run, item, clips, plan.errors, capacity, plan.segments.get(item["id"]))
            if sample is None:
                progress.completed(False)
            else:
                sample.order = order
                window.append(sample)
        for batch in _batches(window, batch_rows, batch_samples):
            plan.current = batch[0].item["id"] if len(batch) == 1 else f"batch of {len(batch)}: " + ", ".join(s.item["id"] for s in batch[:3]) + (", ..." if len(batch) > 3 else "")
            inputs = [(sample.prompt, torch.as_tensor(sample.codes.astype(np.int64))) for sample in batch]
            if len(batch) == 1:
                targets_list = [forward_targets(engine.model, *inputs[0], chunk=DEFAULT_CHUNK, codebooks=False)]
            else:
                targets_list = forward_targets_batch(engine.model, inputs, max_samples=batch_samples)
            plan.current = None
            for sample, targets in zip(batch, targets_list):
                problem = _finite_problem(targets)
                if problem is not None:
                    plan.errors[sample.item["id"]] = problem
                    progress.completed(False)
                else:
                    writer.submit(sample, targets if keep_main else dataclasses.replace(targets, main_logits=None))


def _extract(engine, run: RunDir, out: Path, plan: _Plan, progress: _Progress, batch_rows: int = 0,
             batch_samples: int = BATCH_MAX_SAMPLES, keep_main: bool = True) -> None:
    """Stores the targets of plan.to_extract, in request order when batch_rows is 0 and batched otherwise.
    Stored ids go to plan.stored and errors to plan.errors as they happen, so a stop in the middle still
    leaves an accurate record."""
    (out / "targets").mkdir(parents=True, exist_ok=True)
    for leftover in (out / "targets").glob("*.part-*"):  # a write that was cut off before its rename
        leftover.unlink()
    _rewrite_manifest(out)
    if not (out / META).exists():
        write_json_atomic(out / META, _meta_for(engine, run.path, keep_main))
    clips = Clips(engine)
    capacity = (run.read_run() or {}).get("capacity")  # the run's row budget, when it recorded one
    if batch_rows == 0:
        for item in plan.to_extract:
            plan.current = item["id"]  # if this sample stops the run, the message names it
            stored = _store_one(engine, run, out, item, clips, plan.errors, capacity, keep_main, plan.segments.get(item["id"]))
            plan.current = None
            if stored:
                plan.stored.append(item["id"])
            progress.completed(stored)
        return
    writer = _Writer(out, plan, progress)
    try:
        _extract_batched(engine, run, out, plan, progress, batch_rows, clips, capacity, writer, batch_samples, keep_main)
    finally:
        writer.close()


def candidate_lm_head(checkpoint: str | Path, main_ids: list[int]) -> torch.Tensor:
    """The rows of the teacher's lm_head for the main-token columns, fp32 [1 + S, H], read from the checkpoint's
    safetensors without loading the model (verify of --no-main-logits targets runs on the CPU)."""
    directory = Path(checkpoint)
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(directory / index["lm_head.weight"]), framework="pt", device="cpu") as handle:
        weight = handle.get_tensor("lm_head.weight")
    return weight.index_select(0, torch.tensor(main_ids)).float()


def _verify(out: Path, k: int, main_weight: torch.Tensor | None = None) -> dict:
    """Checks k stored targets, a fixed random sample, against their codes, read back from disk.

    The main token of frame f is code 0 of f plus the semantic start, which is main_ids[1] (column 0 is
    eos). For every frame: is code 0 among the top 30 columns of its row? Confident positions (softmax of
    the logits at the sampling temperature above CONFIDENT) are also checked for argmax == code 0. The
    control does the same against the codes one frame later. The eos row (row T) is reported, not gated.
    """
    meta = json.loads((out / META).read_text(encoding="utf-8"))
    main_ids = meta["main_ids"]
    column = {value: index for index, value in enumerate(main_ids)}
    start = main_ids[1]
    rows = [row for row in _manifest_rows(out).values() if _stored(out, row)]
    chosen = random.Random(VERIFY_SEED).sample(rows, min(k, len(rows)))
    tally = dict.fromkeys(
        ("frames", "hits", "eos_hits", "confident", "agreeing", "shift_frames", "shift_hits", "shift_confident", "shift_agreeing"),
        0,
    )
    for row in chosen:
        tensors = load_file(out / row["file"])
        codes = tensors["codes"].long()
        if "main_logits" in tensors:
            logits = tensors["main_logits"].float()
        else:  # --no-main-logits: the logits the trainer will use, from the stored hidden
            if main_weight is None:
                raise Refusal(f"{out} stores no main_logits; verify needs the teacher's lm_head (--checkpoint)")
            hidden = tensors["hidden"].float()
            logits = torch.nn.functional.linear(hidden[int(tensors["prompt"].shape[0]) - 1:], main_weight)
        frames = codes.shape[1]
        top = logits.topk(min(VERIFY_TOP, logits.shape[1]), dim=-1).indices
        tally["eos_hits"] += int((top[frames] == 0).any())
        if frames == 0:
            continue
        # a separator frame (codes column -1) is predicted by the separator column, the last of main_ids
        cols = torch.tensor([column.get(main_ids[-1] if int(value) == -1 else int(value) + start, -1) for value in codes[0]])
        confident = torch.softmax(logits[:frames] / VERIFY_TEMPERATURE, dim=-1).max(dim=-1).values > CONFIDENT
        argmax = logits[:frames].argmax(dim=-1)
        tally["frames"] += frames
        tally["hits"] += int((top[:frames] == cols[:, None]).any(dim=-1).sum())
        tally["confident"] += int(confident.sum())
        tally["agreeing"] += int((confident & (argmax == cols)).sum())
        if frames >= 2:
            shifted = cols[1:]
            confident_rows = confident[: frames - 1]
            tally["shift_frames"] += frames - 1
            tally["shift_hits"] += int((top[: frames - 1] == shifted[:, None]).any(dim=-1).sum())
            tally["shift_confident"] += int(confident_rows.sum())
            tally["shift_agreeing"] += int((confident_rows & (argmax[: frames - 1] == shifted)).sum())

    def share(part: int, whole: int):
        return part / whole if whole else None

    frames = tally["frames"]
    code0 = share(tally["hits"], frames)
    passed = code0 is not None and code0 >= VERIFY_THRESHOLD
    if passed:
        reason = None
    elif frames == 0:
        reason = "the sampled targets have no frames to check"
    else:
        reason = f"code0_in_top30 is {code0:.4f}, below {VERIFY_THRESHOLD}: the codes and the targets do not line up"
    return {
        "k": k,
        "seed": VERIFY_SEED,
        "samples": [row["id"] for row in chosen],
        "frames": frames,
        "code0_in_top30": code0,
        "eos_in_top30": share(tally["eos_hits"], len(chosen)),
        "confident_argmax_agreement": {
            "agreement": share(tally["agreeing"], tally["confident"]),
            "positions": tally["confident"],
        },
        "control_one_frame_shift": {
            "code0_in_top30": share(tally["shift_hits"], tally["shift_frames"]),
            "confident_argmax_agreement": {
                "agreement": share(tally["shift_agreeing"], tally["shift_confident"]),
                "positions": tally["shift_confident"],
            },
        },
        "threshold": VERIFY_THRESHOLD,
        "passed": passed,
        "reason": reason,
    }


def _verify_report(out: Path, k: int, checkpoint: str | None = None) -> bool:
    """Runs _verify, writes verify.json, says the numbers on stderr, and returns whether it passed."""
    meta = json.loads((out / META).read_text(encoding="utf-8"))
    weight = candidate_lm_head(checkpoint, meta["main_ids"]) if meta.get("main_logits") == MAIN_RECOMPUTE and checkpoint else None
    report = _verify(out, k) if weight is None else _verify(out, k, weight)
    write_json_atomic(out / VERIFY, report)
    confident = report["confident_argmax_agreement"]
    print(
        f"verify: {len(report['samples'])} samples, {report['frames']} frames: code0 in top {VERIFY_TOP} "
        f"{report['code0_in_top30']}, eos in top {VERIFY_TOP} {report['eos_in_top30']}, confident argmax agreement "
        f"{confident['agreement']} over {confident['positions']} positions, one-frame control "
        f"{report['control_one_frame_shift']['code0_in_top30']}",
        file=sys.stderr,
        flush=True,
    )
    if not report["passed"]:
        print(f"verify failed: {report['reason']}", file=sys.stderr, flush=True)
    return report["passed"]


def _verify_checked(out: Path, k: int, checkpoint: str | None = None) -> bool:
    """Whether the stored targets pass --verify. With nothing stored there is nothing to verify: that is a
    failed verify (exit 1), not a refusal, because a refusal makes main remove a directory that is holding
    the error rows. A verify that raises is reported here, so the summary and the exit code still come out."""
    if not (out / META).is_file():
        print(f"verify failed: nothing to verify: {out} has no {META}, so no target was stored", file=sys.stderr, flush=True)
        return False
    try:
        return _verify_report(out, k, checkpoint)
    except Exception as error:
        print(f"verify failed: it could not run: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return False


def _summary(out: Path, plan: _Plan) -> None:
    rows = [row for row in _manifest_rows(out).values() if _stored(out, row)]
    total = sum(row["bytes"] for row in rows)
    average = total / len(rows) if rows else 0
    print(
        f"done: {len(plan.stored)} stored now, {len(plan.done)} already stored, {len(plan.errors)} errors, "
        f"{plan.skipped} skipped (result not ok or no codes); manifest {len(rows)} rows, {total} bytes, "
        f"{average:.0f} bytes per row on average",
        file=sys.stderr,
        flush=True,
    )


def _extract_loader(offload: str):
    """The engine loader for extraction: batch_generate's, except that a teacher on a card under
    OFFLOAD_BELOW_GIB (or with --offload on) is loaded with offload=True (see teacher.load.load_teacher)."""

    def load(checkpoint: str, device: str):
        if _is_student(checkpoint) or offload == "off":
            return _load_engine(checkpoint, device)
        dev = torch.device(device)
        small = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < OFFLOAD_BELOW_GIB * 2**30
        if offload == "on" or small:
            print("loading the teacher with offload (lm_head, token embeddings and tower layers on the CPU)", file=sys.stderr, flush=True)
            return Engine.load(checkpoint, device=device, offload=True)
        return _load_engine(checkpoint, device)

    return load


def _run(args, run: RunDir, out: Path, loader, rows: list[dict]) -> int:
    try:
        _check_run(run, args.checkpoint)
        plan = _plan(run, out, rows)
    except Refusal as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 2
    stopped = False
    if plan.to_extract:  # nothing to extract: no lock and no model
        try:
            with _gpu_lock(args):
                device = torch.device(args.device)
                if device.type == "cuda":
                    _assert_one_card_visible(device)
                engine = loader(args.checkpoint, args.device)
                _check_meta(engine, out, not args.no_main_logits)
                _warn_fish_commit(run, engine)
                _extract(engine, run, out, plan, _Progress(len(plan.to_extract), device), args.batch_rows, args.batch_samples,
                         not args.no_main_logits)
        except (Refusal, GpuBusyError) as error:
            print(f"error: {error}", file=sys.stderr, flush=True)
            return 2
        except Exception as error:  # a device or codec fault: the run stops; what is stored stands, a rerun resumes
            stopped = True
            where = f" at sample {plan.current!r}" if plan.current is not None else ""
            print(f"error: the run stopped{where}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    if plan.done or plan.stored:
        _record_source(out, run.path)
    _write_errors(out, plan.errors, plan.done + plan.stored)  # before verify: the error rows outlive whatever verify does
    verify_failed = False
    if args.verify is not None and not stopped:
        verify_failed = not _verify_checked(out, args.verify, args.checkpoint)
    _summary(out, plan)
    return 1 if plan.errors or stopped or verify_failed else 0


def main(argv=None, *, load_engine=None) -> int:
    args = _parse_args(argv)
    run = RunDir(args.run)
    out = args.out
    try:
        _validate(args)
        rows = shard_rows(
            _select(SimpleNamespace(ids_file=args.ids_file, limit=args.limit, requests=run.requests_path), run.read_requests()),
            args.shard,
        )
    except (UsageError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 2
    created = not out.exists()
    try:
        with RunLock(out):  # one process per OUT_DIR
            code = _run(args, run, out, load_engine or _extract_loader(args.offload), rows)
    except RunLockedError as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 2
    if code == 2 and created:  # a refusal leaves nothing behind, the directory it made included
        with contextlib.suppress(OSError):
            out.rmdir()
    return code


if __name__ == "__main__":
    raise SystemExit(main())

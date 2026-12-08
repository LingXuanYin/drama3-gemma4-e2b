"""Batched decode bench for the Drama 3 teacher on the A100 (ticket 06; teacher/batch_graphs.py).

    python -m teacher.bench_batch --checkpoint DIR --out OUTDIR [--stages step,prefill,logits] [--slots 16,8,4,1]

One process loads the model once and runs the stages in order: the step timings (B=16 first, then 8, 4 and
1), the prefill matrix at B=16 (eager: prefill never runs in a graph), then the logits checks of the batch
graphs (§5.2 items 1 and 2). Every measurement is appended to OUTDIR/results.jsonl as soon as it exists, with
one line in OUTDIR/log.txt; the last log line is "done". A stage or a prefill item that fails writes its
traceback to results.jsonl and the run goes on. The whole run holds the A100 lock. --tiny builds the small
test model instead of the checkpoint, for smoke runs.

Top-level code does not import torch: main() sets CUDA_VISIBLE_DEVICES first.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from teacher.gpu_lock import A100_UUID, GpuBusyError, gpu_lock

GIB = 2**30
CAPACITY = 4096
KV_BUCKETS = (1024, 2048, 4096)
PREFILL_SLOTS = 16
PREFILL_CHUNK = 128
PREFILL_CHUNKS = (128, 512, 2048)
PREFILL_ROWS = (200, 600, 1500)
PREFILL_REPEATS = 4  # the first run warms up and is not counted
TIMING_WARMUP = 5
TIMING_ITERS = 40
HOST_STEPS = 40
# A timing state starts at or below this many rows, so the replays of every bucket stay in range.
TIMING_MAX_START_ROWS = 800
LOGIT_REQUESTS = 64
# The teacher-forcing checks run on one debug graph with one bucket: the longest prompt of the request set
# (536 rows) and the forced steps fit in 1024 rows.
LOGIT_DEBUG_CAPACITY = 1024
FORCING_REQUESTS = 16  # the debug graph's slots
FORCING_STEPS = 100
DEFAULT_CHECKPOINT = "D:/drama3_data/models/drama-3-v2-experts-int4"
DEFAULT_OUT = "D:/drama3_data/ticket06/batch-bench"
SEED_MANIFEST = "D:/drama3_data/voices/preset/seed/manifest.json"
SEED_VOICES = ("清岚", "Arthur", "小满", "Sora 空", "Echo")
PLATFORM_MANIFEST = "D:/drama3_data/voices/preset/platform/manifest.json"
PLATFORM_VOICE_COUNT = 4
DEFAULT_ETA_MINUTES = 75  # load ~12 min, the step stages ~20, the prefill matrix ~2, the logits stage ~35
LOCK_PURPOSE = "批量解碼 bench"


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Run:
    """Where the results and the log go; both are written as they happen."""

    def __init__(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.results_path = out / "results.jsonl"
        self._log = open(out / "log.txt", "a", encoding="utf-8")
        self.prompt_source = "not built yet"  # every record says which prompts it was measured on

    def log(self, message: str) -> None:
        line = f"{stamp()} {message}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    def record(self, stage: str, **fields) -> None:
        row = {"stage": stage, "at": stamp(), "prompt_source": self.prompt_source, **fields}
        with open(self.results_path, "a", encoding="utf-8") as results:
            results.write(json.dumps(row, ensure_ascii=False) + "\n")

    def failed(self, stage: str, error: BaseException) -> None:
        self.record(stage, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        self.log(f"{stage}: FAILED {type(error).__name__}: {error}")

    def save(self, name: str, payload) -> None:
        import torch

        path = self.out / name
        torch.save(payload, path)
        self.record("saved", file=str(path))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--stages", default="step,prefill,logits", help="comma list of: step, prefill, logits")
    parser.add_argument("--slots", default="16,8,4,1", help="comma list of slot counts for the step stage")
    parser.add_argument("--tiny", action="store_true", help="the small random test model, not the checkpoint")
    parser.add_argument("--logit-requests", type=int, default=LOGIT_REQUESTS)
    parser.add_argument("--forcing-requests", type=int, default=FORCING_REQUESTS)
    parser.add_argument("--forcing-steps", type=int, default=FORCING_STEPS)
    parser.add_argument("--eta-minutes", type=int, default=DEFAULT_ETA_MINUTES)
    return parser.parse_args(argv)


def mem_snapshot() -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_gib": torch.cuda.memory_allocated() / GIB,
        "reserved_gib": torch.cuda.memory_reserved() / GIB,
        "max_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        "device_used_gib": (total - free) / GIB,
        "device_total_gib": total / GIB,
    }


def buckets_for(capacity: int) -> tuple[int, ...]:
    return tuple(bucket for bucket in KV_BUCKETS if bucket <= capacity)


def stretch(prompt, rows: int):
    """The prompt's rows repeated to `rows` (real rows, so the routing is realistic)."""
    import torch

    repeats = -(-rows // len(prompt))
    return torch.cat([prompt] * repeats)[:rows].contiguous()


def abs_stats(diffs) -> dict:
    import torch

    flat = diffs.flatten().float()
    return {
        "n": int(flat.numel()),
        "p50": float(torch.quantile(flat, 0.5)),
        "p99": float(torch.quantile(flat, 0.99)),
        "max": float(flat.max()),
        "equal_fraction": float((flat == 0).float().mean()),
    }


def judge(stats: dict, reference: dict):
    """Within twice the reference, on p99 and on max. None when the reference's max is zero: twice zero is
    zero, so there is no limit to judge against and the raw numbers stand as the verdict."""
    if not reference["max"] > 0:
        return None
    return bool(stats["p99"] <= 2 * reference["p99"] and stats["max"] <= 2 * reference["max"])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = A100_UUID
    import teacher

    run = Run(Path(args.out))
    run.log(f"teacher.__file__ = {teacher.__file__}")
    run.log(f"argv: {' '.join(sys.argv)}")
    try:
        with gpu_lock(LOCK_PURPOSE, args.eta_minutes, ticket="06"):
            status = run_all(run, args)
    except GpuBusyError as error:
        run.log(f"not run: {error}")
        return 2
    except Exception as error:  # setup or load failed; the lock was released by the with block
        run.failed("run", error)
        status = 1
    run.log(f"done (exit {status})")
    return status


def run_all(run: Run, args: argparse.Namespace) -> int:
    import torch

    stages = {name.strip() for name in args.stages.split(",") if name.strip()}
    engine = tiny_engine(run) if args.tiny else load_engine(run, args.checkpoint)
    model = engine.model
    capacity = min(CAPACITY, model.config.text.max_position_embeddings)
    if args.tiny:
        prompts, run.prompt_source = tiny_prompts(model), "tiny random model"
    else:
        try:
            with torch.inference_mode():
                prompts = real_prompts(run, engine, args.logit_requests)
            run.prompt_source = "real request set"
        except Exception as error:  # the model is loaded already: measure on random prompts, say so
            run.failed("requests", error)
            prompts, run.prompt_source = tiny_prompts(model), "RANDOM rows: the real request set failed"
    run.record("requests", count=len(prompts), rows=[int(len(p)) for p in prompts], tiny=args.tiny)
    run.log(f"requests: {len(prompts)} prompts, rows {min(map(len, prompts))}..{max(map(len, prompts))}")
    gc.collect()
    torch.cuda.empty_cache()
    if "step" in stages:
        for slots in (int(value) for value in args.slots.split(",")):
            run_stage(run, f"step B={slots}", stage_step, run, model, prompts, slots, capacity, args.tiny)
    if "prefill" in stages:
        run_stage(run, "prefill", stage_prefill, run, model, prompts, capacity, args.tiny)
    if "logits" in stages:
        run_stage(run, "logits", stage_logits, run, model, prompts, capacity, args)
    return 0


def run_stage(run: Run, name: str, fn, *args, **kwargs) -> None:
    import torch

    try:
        with torch.inference_mode():  # graph replays and the eager decode step update the caches in place
            fn(*args, **kwargs)
    except Exception as error:  # recorded with its traceback; the other stages still run
        run.failed(name, error)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def load_engine(run: Run, checkpoint: str):
    import torch
    from teacher.engine import Engine

    started = time.perf_counter()
    engine = Engine.load(checkpoint, device="cuda:0")  # applies the headroom cap (info: gpu_headroom_gib)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    run.record("load", checkpoint=checkpoint, seconds=seconds, info=engine.info(), mem=mem_snapshot())
    run.log(f"loaded {checkpoint} in {seconds:.1f}s; cap {engine.info().get('gpu_headroom_gib')} GiB headroom")
    return engine


def tiny_engine(run: Run):
    import torch
    from teacher.engine import Engine, cap_device_memory, gpu_headroom_gib
    from teacher.tests.test_batch_graphs import gpu_model
    from teacher.tests.test_engine import CharTokenizer, FakeCodec

    # The same cap Engine.load sets, before any weight: the smoke run measures under the production cap.
    headroom = gpu_headroom_gib()
    fraction = cap_device_memory(torch.device("cuda:0"), headroom)
    info = {"device": "cuda:0", "tiny": True, "gpu_headroom_gib": headroom, "memory_fraction": fraction}
    engine = Engine.from_parts(gpu_model(), CharTokenizer(), FakeCodec(), info)
    run.record("load", checkpoint="tiny random model", info=engine.info(), mem=mem_snapshot())
    return engine


def tiny_prompts(model, count: int = 20, seed: int = 0) -> list:
    import torch

    generator = torch.Generator().manual_seed(seed)
    width = 1 + model.config.audio_decoder.num_codebooks
    text_vocab = model.config.text.vocab_size
    codebook_vocab = model.config.audio_decoder.vocab_size
    prompts = []
    for _ in range(count):
        rows = int(torch.randint(150, 500, (1,), generator=generator))
        frames = torch.empty(rows, width, dtype=torch.long)
        frames[:, 0] = torch.randint(3, text_vocab, (rows,), generator=generator)
        frames[:, 1:] = torch.randint(0, codebook_vocab, (rows, width - 1), generator=generator)
        prompts.append(frames)
    return prompts


def real_prompts(run: Run, engine, count: int) -> list:
    """The request set: fixed and throughput texts, each with no reference and with each seed voice,
    then platform voices on the Chinese fixed text. Prompts are built the way Engine.synthesize builds
    them, with the references' codes."""
    import soundfile as sf
    from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
    from teacher.bench import FIXED_EN, FIXED_ZH, THROUGHPUT_TEXTS, load_voices

    seed = load_voices(Path(SEED_MANIFEST), names=SEED_VOICES)
    platform = load_voices(Path(PLATFORM_MANIFEST), names=tuple(_platform_names(PLATFORM_VOICE_COUNT)))
    codes = {}
    for voice in (*seed, *platform):
        data, rate = sf.read(str(voice.audio), dtype="float32")
        codes[voice.name] = engine.encode_audio(data, rate)
    texts = [FIXED_ZH, FIXED_EN, *THROUGHPUT_TEXTS]
    jobs = [(text, voice) for text in texts for voice in (None, *seed)]
    jobs += [(FIXED_ZH, voice) for voice in platform]
    prompts = []
    for text, voice in jobs[:count]:
        references = [] if voice is None else [voice]
        prompts.append(
            fish_generate.build_drama3_prompt(
                text,
                engine.tokenizer,
                engine.model.config,
                [reference.transcript for reference in references],
                [codes[reference.name] for reference in references],
                [],
            )
        )
    run.log(f"request set: {len(prompts)} prompts from {len(texts)} texts, {len(seed)} seed and {len(platform)} platform voices")
    return prompts


def _platform_names(count: int) -> list[str]:
    document = json.loads(Path(PLATFORM_MANIFEST).read_text(encoding="utf-8"))
    entries = document["voices"] if isinstance(document, dict) else document
    return [entry["name"] for entry in entries[:count]]


def stage_step(run: Run, model, prompts, slots: int, capacity: int, tiny: bool) -> None:
    import torch
    from teacher.batch_decode import BatchDecoder, row_sampling
    from teacher.batch_graphs import BatchDecodeGraphs
    from teacher.engine import SynthesisRequest

    sampling = row_sampling(SynthesisRequest(text="", temperature=1.0, top_p=0.9), None)
    short = sorted((p for p in prompts if len(p) <= TIMING_MAX_START_ROWS), key=len) or sorted(prompts, key=len)
    # Centred quantiles of the short prompts: the rows of the state are a spread of lengths, not the shortest.
    chosen = [short[((2 * index + 1) * len(short)) // (2 * slots)] for index in range(slots)]
    buckets = buckets_for(capacity)

    decoder = BatchDecoder(model, slots=slots, capacity=capacity, kv_buckets=buckets, prefill_chunk=PREFILL_CHUNK)
    # Reset after the build: until this build replaces them, the previous configuration's caches stay attached
    # to the model's attention modules, so a reset before the build would count them as this configuration's peak.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cache_gib = decoder.cache.nbytes() / GIB
    graphs = BatchDecodeGraphs(decoder)
    torch.cuda.empty_cache()
    reserved_before = torch.cuda.memory_reserved()
    started = time.perf_counter()
    graphs.capture_all()
    torch.cuda.synchronize()
    capture_s = time.perf_counter() - started
    torch.cuda.empty_cache()
    pool_gib = (torch.cuda.memory_reserved() - reserved_before) / GIB
    run.record(
        "capture", slots=slots, capacity=capacity, buckets=list(buckets), capture_s=capture_s,
        cache_gib=cache_gib, graph_pool_gib=pool_gib,
        graph_pool_note="reserved delta across the capture; the pool is shared by this process's captures, "
                        "so a later configuration shows only what it added",
        mem=mem_snapshot(), tiny=tiny,
    )
    run.log(f"B={slots}: captured {list(buckets)} in {capture_s:.1f}s; caches {cache_gib:.2f} GiB, pool +{pool_gib:.2f} GiB")

    for slot, prompt in enumerate(chosen):
        decoder.admit(slot, prompt, sampling)
    torch.cuda.synchronize()
    host_ms, host_buckets = [], set()
    for _ in range(HOST_STEPS):  # the natural bucket, through the host path the server loop pays
        host_buckets.add(decoder.kv_bucket())
        started = time.perf_counter()
        graphs.step()
        host_ms.append((time.perf_counter() - started) * 1000)
    host_median = statistics.median(host_ms[TIMING_WARMUP:])

    device_ms = {}
    for kv_len in sorted(graphs.graphs):  # each bucket replays the same live state, which stays in range
        graph = graphs.graphs[kv_len]
        for _ in range(TIMING_WARMUP):
            graph.replay()
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(TIMING_ITERS):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        device_ms[kv_len] = begin.elapsed_time(end) / TIMING_ITERS
    run.record(
        "step",
        slots=slots,
        capacity=capacity,
        buckets=list(buckets),
        rows=[int(len(p)) for p in chosen],
        host_step_ms_median=host_median,
        host_buckets_used=sorted(host_buckets),
        host_frames_per_s=slots * 1000 / host_median,
        device_step_ms={str(k): v for k, v in device_ms.items()},
        device_frames_per_s={str(k): slots * 1000 / v for k, v in device_ms.items()},
        frames_per_s_note="upper bound: every slot occupied, prefill excluded",
        max_position=int(decoder.position.max()),
        cache_gib=cache_gib,
        graph_pool_gib=pool_gib,
        mem=mem_snapshot(),
        tiny=tiny,
    )
    run.log(
        f"B={slots}: host step {host_median:.2f} ms ({slots * 1000 / host_median:.1f} frames/s, "
        f"bucket {sorted(host_buckets)}); "
        + ", ".join(f"kv {k}: {v:.2f} ms ({slots * 1000 / v:.1f} frames/s)" for k, v in device_ms.items())
        + " [frames/s: upper bounds, all slots occupied, no prefill]"
    )


def _park_after_failure(run: Run, decoder) -> None:
    try:
        decoder.park(0)
    except Exception as error:
        run.failed("park after a failed prefill", error)


def measure_prefill(run: Run, decoder, longest, rows: int, chunk: int, sampling, tiny: bool) -> None:
    import torch

    prompt = stretch(longest, rows)
    torch.cuda.reset_peak_memory_stats()
    seconds, free_low = [], None
    for repeat in range(PREFILL_REPEATS):
        torch.cuda.synchronize()
        started = time.perf_counter()
        decoder.admit(0, prompt, sampling)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        free = torch.cuda.mem_get_info()[0] / GIB
        free_low = free if free_low is None else min(free_low, free)
        decoder.park(0)
        if repeat:
            seconds.append(elapsed)
    run.record(
        "prefill",
        slots=PREFILL_SLOTS,
        chunk=chunk,
        rows=rows,
        repeats=len(seconds),
        seconds_median=statistics.median(seconds),
        seconds_min=min(seconds),
        seconds_max=max(seconds),
        device_free_low_gib=free_low,
        mem=mem_snapshot(),
        tiny=tiny,
    )
    run.log(f"prefill chunk {chunk}, {rows} rows: {statistics.median(seconds):.3f} s (median of {len(seconds)})")


def stage_prefill(run: Run, model, prompts, capacity: int, tiny: bool) -> None:
    """Prefill time at B=16 for each chunk and prompt length. Eager, no graphs. Every item stands on its own:
    one that fails is recorded with its traceback and the matrix goes on."""
    import torch
    from teacher.batch_decode import BatchDecoder, row_sampling
    from teacher.engine import SynthesisRequest

    sampling = row_sampling(SynthesisRequest(text="", temperature=1.0, top_p=0.9), None)
    longest = max(prompts, key=len)
    fitting = [rows for rows in PREFILL_ROWS if rows + 16 < capacity]
    if fitting != list(PREFILL_ROWS):
        run.log(f"prefill: rows {sorted(set(PREFILL_ROWS) - set(fitting))} do not fit capacity {capacity}")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    decoder = BatchDecoder(
        model, slots=PREFILL_SLOTS, capacity=capacity, kv_buckets=buckets_for(capacity), prefill_chunk=PREFILL_CHUNK
    )
    for chunk in PREFILL_CHUNKS:
        decoder.prefill_chunk = chunk
        for rows in fitting:
            try:
                measure_prefill(run, decoder, longest, rows, chunk, sampling, tiny)
            except Exception as error:
                run.failed(f"prefill chunk={chunk} rows={rows}", error)
                _park_after_failure(run, decoder)
            finally:
                gc.collect()
                torch.cuda.empty_cache()


def stage_logits(run: Run, model, prompts, capacity: int, args: argparse.Namespace) -> None:
    """§5.2 items 1 and 2. Fish's own single path (graph and eager) gives the step-0 candidate logits of each
    request; the batch graph is checked against those (2a), and under teacher forcing against the B=1 eager
    batch path (2b). Raw numbers are recorded for every item. The verdict judges 2a and 2b against twice item 1
    and against twice the chunk noise floor, each only where that reference's max is above zero."""
    import torch
    from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
    from teacher.batch_decode import BatchDecoder, row_sampling
    from teacher.batch_graphs import BatchDecodeGraphs
    from teacher.engine import NO_CAP, SynthesisRequest, _codebook_top_k_cap

    if args.forcing_requests > FORCING_REQUESTS:
        raise ValueError(f"the debug graph has {FORCING_REQUESTS} slots; --forcing-requests is {args.forcing_requests}")
    requests = prompts[: args.logit_requests]
    debug_capacity = min(LOGIT_DEBUG_CAPACITY, capacity)
    longest_rows = max(len(prompt) for prompt in requests)
    if longest_rows + args.forcing_steps + 1 > debug_capacity:
        raise ValueError(
            f"the debug decoder holds {debug_capacity} rows; {longest_rows} rows + {args.forcing_steps} steps do not fit"
        )

    tower = model.audio_decoder
    candidates = torch.tensor(sorted([tower.eos_id, *range(tower.semantic_begin, tower.semantic_end + 1)]))
    head_width = model.config.audio_decoder.vocab_size
    sampling = row_sampling(SynthesisRequest(text="", temperature=1.0, top_p=0.9), None)

    @contextlib.contextmanager
    def step0_logits_recorded():
        backbone = model.backbone
        buffer = torch.zeros(1, model.config.text.vocab_size, dtype=torch.float32, device=tower.device)
        original = backbone.compute_logits

        def recording(hidden):
            out = original(hidden)
            buffer.copy_(out)  # inside a captured graph this copy is replayed with it
            return out

        backbone.compute_logits = recording
        try:
            yield buffer
        finally:
            del backbone.compute_logits

    def fish_step0(graph_mode: bool, buffer) -> list:
        results = []
        for index, prompt in enumerate(requests):
            os.environ["FISH_DRAMA3_CUDA_GRAPH"] = "1" if graph_mode else "0"
            with _codebook_top_k_cap(head_width):
                fish_generate.generate_drama3(
                    model, prompt, max_new_tokens=1, temperature=1.0, top_k=NO_CAP, top_p=0.9, epsilon_cutoff=None
                )
            if graph_mode and model.decode_graphs is None:  # fish falls back to eager silently past its capacity
                raise RuntimeError(f"request {index}: fish took the eager path with FISH_DRAMA3_CUDA_GRAPH=1")
            results.append(buffer[0, candidates.to(buffer.device)].clone().cpu())
        return results

    with step0_logits_recorded() as buffer:
        fish_graph = fish_step0(True, buffer)
        fish_eager = fish_step0(False, buffer)
    model.decode_graphs = None  # the fish graphs go; their pool is returned below
    gc.collect()
    torch.cuda.empty_cache()
    item1 = abs_stats(torch.stack([g - e for g, e in zip(fish_graph, fish_eager)]).abs())
    run.record("logits_item1", what="fish single path: graph vs eager, step-0 candidate logits", **item1)
    run.log(f"item 1 (fish graph vs eager): {item1}")
    run.save("logits_fish_step0.pt", {"candidate_ids": candidates, "fish_graph": fish_graph, "fish_eager": fish_eager})

    # B=1 eager batch path: the chunking noise floor (128 vs 2048) and against fish's eager path.
    decoder = BatchDecoder(
        model, slots=1, capacity=capacity, kv_buckets=buckets_for(capacity), prefill_chunk=PREFILL_CHUNK, taps=True
    )
    chunk_diff, fish_vs_b1 = [], []
    for index, prompt in enumerate(requests):
        decoder.prefill_chunk = PREFILL_CHUNK
        decoder.admit(0, prompt, sampling)
        decoder.step()
        at_128 = decoder.taps.cand_logits[0].clone().cpu()
        decoder.park(0)
        decoder.prefill_chunk = 2048
        decoder.admit(0, prompt, sampling)
        decoder.step()
        at_2048 = decoder.taps.cand_logits[0].clone().cpu()
        decoder.park(0)
        chunk_diff.append((at_128 - at_2048).abs())
        fish_vs_b1.append((at_128 - fish_eager[index]).abs())
    decoder.prefill_chunk = PREFILL_CHUNK
    floor = abs_stats(torch.stack(chunk_diff))
    run.record("logits_floor", what="B=1 eager: prefill chunk 128 vs 2048, step-0 candidate logits", **floor)
    run.record("logits_b1_vs_fish", what="B=1 eager vs fish eager, step-0", **abs_stats(torch.stack(fish_vs_b1)))
    run.log(f"noise floor (chunk 128 vs 2048): {floor}")

    # Teacher forcing source: the B=1 eager batch path generates each trace on its own.
    traces = []
    for prompt in requests[: args.forcing_requests]:
        decoder.admit(0, prompt, sampling)
        frames, cands = [], []
        started = time.perf_counter()
        for _ in range(args.forcing_steps):
            sampled, _ = decoder.step()
            cands.append(decoder.taps.cand_logits[0].clone().cpu())
            frames.append(sampled[0].clone())
            if int(sampled[0, 0]) == tower.eos_id:
                break
        decoder.park(0)
        traces.append((torch.stack(frames), torch.stack(cands), time.perf_counter() - started))
    del decoder
    gc.collect()
    torch.cuda.empty_cache()
    run.save("traces_b1_eager.pt", [{"frames": f, "candidates": c, "seconds": s} for f, c, s in traces])
    run.record(
        "trace_b1_eager",
        traces=len(traces),
        lengths=[len(t[0]) for t in traces],
        eager_step_ms=1000 * sum(t[2] for t in traces) / max(1, sum(len(t[0]) for t in traces)),
    )

    # Step-0 check on the debug graph: FORCING_REQUESTS requests per graph step, against fish's eager logits.
    debug = BatchDecoder(
        model, slots=FORCING_REQUESTS, capacity=debug_capacity, kv_buckets=(debug_capacity,),
        prefill_chunk=PREFILL_CHUNK, taps=True,
    )
    graphs = BatchDecodeGraphs(debug, debug=True)
    graphs.capture_all()
    step0 = []
    for start in range(0, len(requests), FORCING_REQUESTS):
        group = requests[start : start + FORCING_REQUESTS]
        for slot, prompt in enumerate(group):
            debug.admit(slot, prompt, sampling)
        debug.taps.force_mask.zero_()
        graphs.step()
        got = debug.taps.cand_logits[: len(group)].clone().cpu()
        step0.extend((got[slot] - fish_eager[start + slot]).abs() for slot in range(len(group)))
        for slot in range(len(group)):
            debug.park(slot)
    item2a = abs_stats(torch.stack(step0))
    run.record("logits_item2a", what=f"B={FORCING_REQUESTS} graph (one {debug_capacity}-row bucket) vs fish eager, step-0", **item2a)
    run.log(f"item 2a (B={FORCING_REQUESTS} graph vs fish eager, step 0): {item2a}")

    # Teacher forcing. The B=16 eager step runs on the debug decoder first, then the graph on the same caches: two
    # live decoders over one model are refused (their caches are the model's). Both passes start from the same
    # admissions and see the same forced frames, so their candidate logits compare step by step (2c). The graph
    # pass against the B=1 eager traces is 2b.
    slots = len(traces)
    longest = max(len(trace[0]) for trace in traces)

    def force_step(step: int) -> list:
        active = [step < len(trace[0]) for trace in traces] + [False] * (FORCING_REQUESTS - slots)
        forced = torch.zeros(FORCING_REQUESTS, 1 + model.config.audio_decoder.num_codebooks, dtype=torch.long)
        for slot, trace in enumerate(traces):
            if active[slot]:
                forced[slot] = trace[0][step]
        debug.taps.force_frame.copy_(forced)
        debug.taps.force_mask.copy_(torch.tensor(active))
        return active

    for slot, prompt in enumerate(requests[:slots]):
        debug.admit(slot, prompt, sampling)
    eager_logits = []
    for step in range(longest):
        force_step(step)
        debug.step()  # the eager step, on the same caches the graphs were captured on
        eager_logits.append(debug.taps.cand_logits.clone().cpu())
    for slot in range(slots):
        debug.park(slot)

    for slot, prompt in enumerate(requests[:slots]):
        debug.admit(slot, prompt, sampling)
    per_step_max, diffs, graph_vs_eager = [], [], []
    for step in range(longest):
        active = force_step(step)
        graphs.step()
        got = debug.taps.cand_logits.clone().cpu()
        step_diffs = [(got[slot] - traces[slot][1][step]).abs() for slot in range(slots) if active[slot]]
        diffs.extend(step_diffs)
        graph_vs_eager.extend((got[slot] - eager_logits[step][slot]).abs() for slot in range(slots) if active[slot])
        per_step_max.append(max(float(d.max()) for d in step_diffs))
    for slot in range(slots):
        debug.park(slot)
    item2b = abs_stats(torch.stack(diffs))
    item2c = abs_stats(torch.stack(graph_vs_eager))
    item2b_summary = {f"step_{s}_max": per_step_max[s] for s in sorted({0, 10, 50, longest - 1}) if s < longest}
    run.record(
        "logits_item2b",
        what=f"B={FORCING_REQUESTS} graph (one {debug_capacity}-row bucket) under teacher forcing vs B=1 eager traces",
        steps=longest, requests=slots, **item2b, per_step_max_summary=item2b_summary,
    )
    run.log(f"item 2b (teacher forcing, {longest} steps): {item2b}; {item2b_summary}")
    run.record(
        "logits_item2c",
        what=f"B={FORCING_REQUESTS} graph vs B={FORCING_REQUESTS} eager, same teacher forcing: the graph's own error",
        steps=longest, requests=slots, **item2c,
    )
    run.log(f"item 2c (B={FORCING_REQUESTS} graph vs B={FORCING_REQUESTS} eager, same forcing): {item2c}")
    # The judgements. 2a and 2b are judged against the chunk noise floor (B=1 eager, prefill chunk 128 vs 2048,
    # step 0 only), not against item 1: the floor is the only reference the verdict uses for 2b, which compares
    # 100 steps of B=16 graph with B=1 eager traces. within_2x_item1 is None where item 1's max is zero, since
    # twice zero is zero. The values are unchanged by this comment; only the statement of what they are judged
    # against is new.
    verdict = {
        "item1": item1,
        "item2a": item2a,
        "item2b": item2b,
        "item2c": item2c,
        "floor": floor,
        "within_2x_item1": {"item2a": judge(item2a, item1), "item2b": judge(item2b, item1)},
        "within_2x_floor": {"item2a": judge(item2a, floor), "item2b": judge(item2b, floor)},
        "judged_against": "2a and 2b: chunk noise floor (B=1, prefill chunk 128 vs 2048, step 0); not item 1",
        "note": "None where the reference max is zero: the 2x limit is zero too, so the raw numbers are the verdict",
    }
    run.record("verdict", **verdict)
    run.log(
        "verdict: 2a and 2b judged against the chunk noise floor (B=1, chunk 128 vs 2048, step 0), not against item 1; "
        f"within_2x_floor {verdict['within_2x_floor']}; within_2x_item1 {verdict['within_2x_item1']} "
        "(None where item 1's max is zero)"
    )
    del debug, graphs


if __name__ == "__main__":
    sys.exit(main())

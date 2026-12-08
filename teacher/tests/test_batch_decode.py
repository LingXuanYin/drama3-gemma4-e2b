"""Batched decode (teacher/batch_decode.py) against Engine.synthesize, one request at a time.

Everything runs on CPU with the tiny model from test_engine.py. The reference is the
single-request engine: the batch must give the same codes and finish reasons, and the same
main-token logits at every step.

The sampler's draws are replaced by a fixed table, indexed by (call, frames) of each row. A
row then draws the same noise alone or in a batch, and a wrong row, step or call changes the
chosen ids: that is what makes the comparison bite (see _row_exponential).
"""

import copy
import dataclasses

import numpy as np
import pytest
import torch
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from fish_speech.models.text2semantic.fish_omni.tower import RAS_WINDOW_FRAMES, FishOmniAudioDecoder

import teacher.engine as engine_module
from teacher.batch_decode import BatchDecoder, RowSampling, SlotCaches, row_sampling, rows_mode
from teacher.engine import NO_CAP, Engine, SynthesisRequest, Take, _codebook_top_k_cap
from teacher.tests.test_engine import (
    EOS,
    NUM_CODEBOOKS,
    SEMANTIC_END,
    SEMANTIC_START,
    CharTokenizer,
    FakeCodec,
    randomized,
    tiny_config,
)
from teacher.tests.test_int4_experts import host_sync_refused

# The random tiny model picks eos on step 0. With this bias the eos logit follows each row's
# own hidden feature 0, so takes end at different steps (some by eos, some by budget) and a row
# stops at the same step alone or in a batch.
EOS_BIAS = 4.0
# The tiny codebook heads are 8 wide; fish's 30 would never clamp them.
HEAD_TOP_K = 3
SCENARIO_BUCKETS = (160, 192, 224, 256, 320, 384, 448, 512)

_ORIGINAL_EXPONENTIAL = torch.Tensor.exponential_
_PATTERN = None


def _pattern() -> torch.Tensor:
    """The fixed noise table: 64 rows of exponential draws. Made outside inference mode, since the
    first draw may come from inside one."""
    global _PATTERN
    if _PATTERN is None:
        with torch.inference_mode(False):
            _PATTERN = torch.empty(64, 4096, dtype=torch.float64)
            _ORIGINAL_EXPONENTIAL(_PATTERN, generator=torch.Generator().manual_seed(1234))
    return _PATTERN


class Draws:
    """Which noise each batch row draws, set by the harness before every step.

    rows: one frame count per batch row (None outside a decode step); call: the index of the
    sampler call inside the current decode_step (main token, its retry, then each head).
    single: the Engine path, where each decode_step is one row whose frame count is the number
    of decode steps before it.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.rows = None
        self.call = 0
        self.single = False
        self.single_frames = 0


DRAWS = Draws()


def _row_exponential(self, *args, **kwargs):
    """Stands in for Tensor.exponential_ (the samplers' only draw): row b takes the table row
    (call + 7 * frames_b), so it changes with the row, its step and the call."""
    if args or kwargs:
        return _ORIGINAL_EXPONENTIAL(self, *args, **kwargs)
    rows = DRAWS.rows
    if rows is None or self.ndim != 2 or self.shape[0] != len(rows):
        raise AssertionError(f"sampler draw {tuple(self.shape)} without a matching row context: {rows}")
    index = [(DRAWS.call + 7 * frames) % 64 for frames in rows]
    DRAWS.call += 1
    return self.copy_(_pattern()[index, : self.shape[-1]].to(self.dtype))


def _counting(decode_step):
    """Wraps decode_step on the class: resets the call index, and in the Engine path gives the
    single row its frame count."""

    def counted(self, *args, **kwargs):
        DRAWS.call = 0
        if DRAWS.single:
            DRAWS.rows = [DRAWS.single_frames]
            DRAWS.single_frames += 1
        return decode_step(self, *args, **kwargs)

    return counted


@pytest.fixture
def draws(monkeypatch):
    """Installs the fixed draws, the decode_step counter and the codebook cap for one test."""
    DRAWS.reset()
    monkeypatch.setattr(torch.Tensor, "exponential_", _row_exponential)
    monkeypatch.setattr(FishOmniAudioDecoder, "decode_step", _counting(FishOmniAudioDecoder.decode_step))
    monkeypatch.setattr(engine_module, "CODEBOOK_TOP_K", HEAD_TOP_K)
    yield DRAWS
    DRAWS.reset()


@pytest.fixture
def seeded_tails(monkeypatch):
    """Every prompt's last rows hold eos and all eight semantic ids in column 0, so each request's
    RAS window starts with both: a window that is not seeded, or seeded wrongly, redraws different
    first draws. The engine and the batch both build their prompts through fish's builder, so both
    see the same rows."""
    original = fish_generate.build_drama3_prompt

    def seeded(*args, **kwargs):
        rows = original(*args, **kwargs).clone()
        rows[-9:-1, 0] = torch.arange(SEMANTIC_START, SEMANTIC_END + 1)
        rows[-10, 0] = EOS
        return rows

    monkeypatch.setattr(fish_generate, "build_drama3_prompt", seeded)


def build_models():
    """Two identical tiny models: one for the Engine reference, one for the batch decoder."""
    torch.manual_seed(0)
    config = tiny_config()
    backbone = randomized(FishOmniBackbone(config.text, dtype=torch.float32))
    tower = randomized(FishOmniAudioDecoder(config, dtype=torch.float32))
    tokenizer = CharTokenizer()
    reference = FishOmniModel(config, backbone, tower, tokenizer).eval()
    batch = copy.deepcopy(reference)
    for model in (reference, batch):
        _content_driven_eos(model)
    return reference, batch, tokenizer


def _content_driven_eos(model) -> None:
    original = model.backbone.compute_logits
    eos = model.config.eos_token_id

    def biased(hidden):
        logits = original(hidden).clone()
        logits[..., eos] += 4.0 * hidden[..., 0].to(logits.dtype) - EOS_BIAS
        return logits

    model.backbone.compute_logits = biased


def record_logits(model) -> list:
    """Collects the output of every backbone.compute_logits call: one per decode step."""
    calls = []
    inner = model.backbone.compute_logits

    def recording(hidden):
        out = inner(hidden)
        calls.append(out.detach().clone())
        return out

    model.backbone.compute_logits = recording
    return calls


def codes(frames: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 8, (NUM_CODEBOOKS, frames), generator=generator)


def build_prompt(request, tokenizer, config):
    return fish_generate.build_drama3_prompt(
        request.text,
        tokenizer,
        config,
        [take.text for take in request.references],
        [take.codes for take in request.references],
        [(take.text, take.codes) for take in request.previous_takes],
    )


@dataclasses.dataclass
class Outcome:
    codes: torch.Tensor
    finish_reason: str
    logits: list  # one [vocab] tensor per decode step, eos step included


def stacked_codes(frame_list) -> torch.Tensor:
    if not frame_list:
        return torch.zeros(NUM_CODEBOOKS, 0, dtype=torch.long)
    return torch.stack(frame_list)[:, 1:].T.contiguous()


def decode_with_engine(engine, calls, requests) -> list:
    """Engine.synthesize one request at a time."""
    outcomes = []
    for request in requests:
        calls.clear()
        DRAWS.single, DRAWS.single_frames = True, 0
        try:
            result = engine.synthesize(request)
        finally:
            DRAWS.single, DRAWS.rows = False, None
        outcomes.append(Outcome(result.codes, result.finish_reason, [call[0] for call in calls]))
    return outcomes


@dataclasses.dataclass
class Facts:
    kv_buckets: set
    fills: int


def decode_batched(model, tokenizer, requests, calls, *, slots=3, capacity=512,
                   reference_sampling=None, prefill_chunk=128, kv_buckets=SCENARIO_BUCKETS):
    """The batch decoder with a queue: a free slot takes the next request; a request leaves on
    eos or when its budget is used up, and its slot is parked for the next one."""
    decoder = BatchDecoder(
        model,
        slots=slots,
        capacity=capacity,
        kv_buckets=kv_buckets,
        reference_sampling=reference_sampling,
        prefill_chunk=prefill_chunk,
    )
    eos = model.config.eos_token_id
    queue = list(enumerate(requests))
    owner = [None] * slots
    budget = [0] * slots
    frames, logits = {}, {}
    outcomes = [None] * len(requests)
    facts = Facts(kv_buckets=set(), fills=0)
    while queue or any(index is not None for index in owner):
        for slot in range(slots):
            if owner[slot] is None and queue:
                index, request = queue.pop(0)
                sampling = row_sampling(request, reference_sampling)
                decoder.admit(slot, build_prompt(request, tokenizer, model.config), sampling)
                owner[slot], budget[slot] = index, request.max_new_tokens
                frames[index], logits[index] = [], []
                facts.fills += 1
        DRAWS.rows = [len(frames[index]) if index is not None else 0 for index in owner]
        facts.kv_buckets.add(decoder.kv_bucket())
        calls.clear()
        sampled, finite = decoder.step()
        assert len(calls) == 1, "one main-token logits call per decode step"
        for slot in range(slots):
            index = owner[slot]
            if index is None:
                continue
            assert bool(finite[slot]), f"request {index} got non-finite logits"
            logits[index].append(calls[-1][slot].clone())
            if int(sampled[slot, 0]) == eos:
                outcomes[index] = Outcome(stacked_codes(frames[index]), "eos", logits[index])
            else:
                frames[index].append(sampled[slot].clone())
                if len(frames[index]) < budget[slot]:
                    continue
                outcomes[index] = Outcome(stacked_codes(frames[index]), "length", logits[index])
            owner[slot] = None
            decoder.park(slot)
    DRAWS.rows = None
    return outcomes, facts


def assert_same_outcomes(expected, got) -> float:
    """Codes and finish reasons equal; logits within 1e-5 at every step. Returns the worst logits gap."""
    assert len(got) == len(expected)
    worst = 0.0
    for index, (want, have) in enumerate(zip(expected, got)):
        assert have.finish_reason == want.finish_reason, f"request {index}"
        assert have.codes.shape == want.codes.shape, f"request {index}: {tuple(have.codes.shape)}"
        assert torch.equal(have.codes, want.codes), f"request {index}"
        assert len(have.logits) == len(want.logits), f"request {index}: decode steps"
        for a, b in zip(want.logits, have.logits):
            worst = max(worst, float((a - b).abs().max()))
    assert worst <= 1e-5, f"logits differ by {worst}"
    return worst


def scenario_requests(reference: bool) -> list:
    """Seven requests: prompts of 142 to 446 rows (across the 128, 256 and 384 chunk boundaries),
    0 to 2 references, 0 to 2 previous takes, budgets 7 to 60. Every request has its own
    temperature, top_p and top_k; under reference sampling each has its own epsilon too, spread
    over 0 to 0.3 so that a row's epsilon changes which tokens survive."""
    epsilon = [0.0, 0.3, 0.15, 0.0, 0.25, 0.1, 0.2] if reference else [None] * 7
    requests = [
        SynthesisRequest(text="ni hao a", temperature=0.8, top_p=0.9, max_new_tokens=30),
        SynthesisRequest(
            text="a much longer line of text here",
            references=[Take("ref one", codes(60, 1))],
            temperature=1.1, top_p=0.7, top_k=5, max_new_tokens=12,
        ),
        SynthesisRequest(
            text="third",
            references=[Take("ref a", codes(40, 2)), Take("ref b", codes(25, 3))],
            previous_takes=[Take("before", codes(20, 4))],
            temperature=1.3, top_p=0.95, top_k=7, max_new_tokens=60,
        ),
        SynthesisRequest(text="four", temperature=0.6, top_p=0.5, top_k=2, max_new_tokens=7),
        SynthesisRequest(
            text="seven",
            previous_takes=[Take("p1", codes(30, 5)), Take("p2", codes(10, 6))],
            temperature=1.2, top_p=0.85, top_k=3, max_new_tokens=50,
        ),
        SynthesisRequest(
            text="five five",
            references=[Take("r", codes(150, 7))],
            temperature=0.9, top_p=1.0, top_k=6, max_new_tokens=40,
        ),
        SynthesisRequest(
            text="six",
            references=[Take("r", codes(115, 8))],
            temperature=1.0, top_p=0.8, top_k=4, max_new_tokens=25,
        ),
    ]
    return [dataclasses.replace(request, epsilon_cutoff=e) for request, e in zip(requests, epsilon)]


def test_slots_above_the_bound_are_refused():
    from teacher.batch_decode import MAX_SLOTS

    _, batch, _ = build_models()
    with pytest.raises(ValueError):
        BatchDecoder(batch, slots=MAX_SLOTS + 1, capacity=512)
    with pytest.raises(ValueError):
        BatchDecoder(batch, slots=0, capacity=512)


def test_row_sampling_fills_in_what_the_engine_passes():
    plain = SynthesisRequest(text="x", temperature=0.7, top_p=0.8)
    assert row_sampling(plain, None) == RowSampling(
        temperature=0.7, top_p=0.8, top_k=1 << 30, epsilon_cutoff=0.0
    )
    assert row_sampling(plain, "argmax") == RowSampling(
        temperature=0.7, top_p=0.8, top_k=0, epsilon_cutoff=1e-3
    )
    capped = dataclasses.replace(plain, top_k=5, epsilon_cutoff=0.02, temperature=1.2, top_p=0.5)
    assert row_sampling(capped, "argmax") == RowSampling(
        temperature=1.2, top_p=0.5, top_k=5, epsilon_cutoff=0.02
    )
    with pytest.raises(ValueError):
        row_sampling(capped, None)


def test_one_request_in_one_slot_matches_the_engine_codes_and_logits(draws):
    reference, batch, tokenizer = build_models()
    engine = Engine.from_parts(reference, tokenizer, FakeCodec(), {"device": "cpu"})
    request = SynthesisRequest(text="ni hao a", temperature=0.8, top_p=0.9, max_new_tokens=30)
    expected = decode_with_engine(engine, record_logits(reference), [request])
    got, _ = decode_batched(batch, tokenizer, [request], record_logits(batch), slots=1)
    assert_same_outcomes(expected, got)


def sampling_of(decoder: BatchDecoder) -> list:
    return [
        (
            float(decoder.temperature[s, 0]),
            float(decoder.top_p[s, 0]),
            int(decoder.top_k[s, 0]),
            float(decoder.epsilon[s, 0]),
        )
        for s in range(decoder.slots)
    ]


def as_buffer_values(sampling: RowSampling) -> tuple:
    """The values as the float32 buffers hold them."""
    return (
        float(np.float32(sampling.temperature)),
        float(np.float32(sampling.top_p)),
        sampling.top_k,
        float(np.float32(sampling.epsilon_cutoff)),
    )


def test_admit_writes_each_requests_sampling_into_its_own_slot(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=3, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    requests = scenario_requests(False)
    untouched = sampling_of(decoder)
    decoder.admit(2, build_prompt(requests[0], tokenizer, batch.config), row_sampling(requests[0], None))
    assert sampling_of(decoder)[:2] == untouched[:2]
    assert sampling_of(decoder)[2] == as_buffer_values(row_sampling(requests[0], None))
    decoder.admit(0, build_prompt(requests[2], tokenizer, batch.config), row_sampling(requests[2], None))
    decoder.admit(1, build_prompt(requests[3], tokenizer, batch.config), row_sampling(requests[3], None))
    for slot, request in ((0, requests[2]), (1, requests[3]), (2, requests[0])):
        assert sampling_of(decoder)[slot] == as_buffer_values(row_sampling(request, None))
    assert len(set(sampling_of(decoder))) == 3


@pytest.mark.parametrize("slots", [3, 16, 24], ids=["3-slots", "16-slots", "24-slots"])
@pytest.mark.parametrize("reference", [False, True], ids=["default-sampler", "reference-sampling"])
def test_seven_requests_through_the_slots_match_the_engine(draws, reference, slots):
    reference_model, batch, tokenizer = build_models()
    engine = Engine.from_parts(reference_model, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(reference)
    expected = decode_with_engine(engine, record_logits(reference_model), requests)
    got, facts = decode_batched(
        batch,
        tokenizer,
        requests,
        record_logits(batch),
        slots=slots,
        reference_sampling="argmax" if reference else None,
    )
    assert_same_outcomes(expected, got)
    # The scenario has to happen for the comparison to mean anything.
    assert facts.fills == len(requests)
    if slots == 3:
        # Three slots let the short requests run while the long ones wait, so the buckets move;
        # with 16 slots all seven start together and the longest prompt keeps the big buckets.
        assert len(facts.kv_buckets) >= 3
    assert {outcome.finish_reason for outcome in got} == {"eos", "length"}
    assert any(outcome.codes.shape[1] > 0 for outcome in got)
    rows = [len(build_prompt(request, tokenizer, batch.config)) for request in requests]
    assert min(rows) == 142 and max(rows) == 446


@pytest.mark.parametrize("reference", [False, True], ids=["default-sampler", "reference-sampling"])
def test_a_512_row_prefill_chunk_matches_the_engine_prefill_in_128_row_chunks(draws, reference):
    reference_model, batch, tokenizer = build_models()
    engine = Engine.from_parts(reference_model, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(reference)
    expected = decode_with_engine(engine, record_logits(reference_model), requests)
    got, _ = decode_batched(
        batch,
        tokenizer,
        requests,
        record_logits(batch),
        slots=3,
        reference_sampling="argmax" if reference else None,
        prefill_chunk=512,
    )
    assert_same_outcomes(expected, got)


@pytest.mark.parametrize("reference", [False, True], ids=["default-sampler", "reference-sampling"])
def test_the_ras_window_is_seeded_from_the_prompt_tail(draws, seeded_tails, reference):
    """With eos and the semantic ids in the prompt tails, the RAS seed decides which first draws
    are redrawn; the batch must seed the same window as the engine does."""
    reference_model, batch, tokenizer = build_models()
    engine = Engine.from_parts(reference_model, tokenizer, FakeCodec(), {"device": "cpu"})
    requests = scenario_requests(reference)
    expected = decode_with_engine(engine, record_logits(reference_model), requests)
    got, _ = decode_batched(
        batch,
        tokenizer,
        requests,
        record_logits(batch),
        slots=3,
        reference_sampling="argmax" if reference else None,
    )
    assert_same_outcomes(expected, got)


def test_admit_seeds_the_ras_window_with_the_last_sixteen_main_tokens(seeded_tails):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    request = scenario_requests(False)[3]  # "four": 142 rows
    prompt = build_prompt(request, tokenizer, batch.config)
    decoder.admit(1, prompt, row_sampling(request, None))
    window = prompt[-RAS_WINDOW_FRAMES:, 0]
    expected = torch.full((RAS_WINDOW_FRAMES,), -1, dtype=torch.long)
    expected[RAS_WINDOW_FRAMES - len(window) :] = window
    assert torch.equal(decoder.history[1], expected)


def test_parked_rows_stay_at_position_zero(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=3, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    request = scenario_requests(False)[3]
    prompt = build_prompt(request, tokenizer, batch.config)
    decoder.admit(1, prompt, row_sampling(request, None))
    for _ in range(4):
        draws.rows = [0, 0, 0]
        decoder.step()
    draws.rows = None
    assert int(decoder.position[0]) == 0 and int(decoder.position[2]) == 0
    assert int(decoder.position[1]) == len(prompt) - 1 + 4


@pytest.mark.parametrize("reference", [None, "argmax"], ids=["default-sampler", "reference-sampling"])
def test_a_decode_step_pulls_no_data_to_the_host(draws, monkeypatch, reference):
    """The step is what CUDA graphs capture, so it may not sync. Two slots decode and one stays parked."""
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(
        batch, slots=3, capacity=512, kv_buckets=SCENARIO_BUCKETS, reference_sampling=reference
    )
    requests = scenario_requests(reference is not None)
    for slot in (0, 1):
        decoder.admit(slot, build_prompt(requests[slot], tokenizer, batch.config), row_sampling(requests[slot], reference))
    kv_len = decoder.kv_bucket()
    draws.rows = [0, 0, 0]
    with host_sync_refused(monkeypatch):
        with pytest.raises(AssertionError):
            torch.zeros(1).tolist()  # the guard is really on
        decoder._run(kv_len)
    draws.rows = None


def test_a_bare_decode_step_leaves_no_autograd_history(draws):
    """A step run outside inference mode must not leave gradient history in the caches or the
    buffers, which later steps and parks then carry."""
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=(512,))
    request = scenario_requests(False)[3]
    decoder.admit(0, build_prompt(request, tokenizer, batch.config), row_sampling(request, None))
    draws.rows = [0, 0]
    decoder._run(decoder.kv_bucket())
    draws.rows = None
    assert not decoder.hidden.requires_grad
    assert not any(tensor.requires_grad for tensor in decoder.cache._owned)


def test_a_decoder_built_in_inference_mode_can_be_parked_outside_it():
    _, batch, _ = build_models()
    with torch.inference_mode():
        decoder = BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    decoder.park(1)
    assert not bool(decoder.active[1])


@pytest.mark.parametrize("reference", [None, "argmax"], ids=["default-sampler", "reference-sampling"])
def test_a_batched_decode_step_samples_each_row_as_it_would_alone(draws, reference):
    """The sampling part of decode_step, with [B, 1] parameters, against one row at a time.

    1000 random trials. Each trial has new logits, a new RAS history (drawn from the main
    candidates, so the window repeats often) and new per-row temperature, top_p, top_k and
    epsilon. The batch makes one decode_step call; each row alone makes its own call with Python
    scalars, as Engine.synthesize does, on the same draws. Every row writes cache position 0 only,
    so a row's answer depends on its own inputs and nothing else in the batch.
    """
    _, model, _ = build_models()
    model.audio_decoder.reference_sampling = reference
    rows, capacity = 4, 8
    caches = SlotCaches(model, rows, capacity)
    tower = model.audio_decoder
    text_vocab = model.config.text.vocab_size
    hidden_size = model.config.text.hidden_size
    frame_width = 1 + model.config.audio_decoder.num_codebooks
    head_width = model.config.audio_decoder.vocab_size
    main_candidates = torch.tensor([EOS, *range(SEMANTIC_START, SEMANTIC_END + 1)])
    top_k_choices = [NO_CAP, 2, 5] if reference is None else [0, 2, 5]
    epsilon_choices = [0.0, 0.1, 0.3]
    generator = torch.Generator().manual_seed(7)

    def pick(choices):
        index = torch.randint(0, len(choices), (rows,), generator=generator)
        return torch.tensor([choices[i] for i in index.tolist()])

    positions = torch.zeros(rows, dtype=torch.long)
    # Inference mode, as the decoder runs: otherwise the caches collect autograd history over the trials.
    with torch.inference_mode(), rows_mode(model, capacity), _codebook_top_k_cap(head_width):
        for trial in range(1000):
            logits = 2.0 * torch.randn(rows, text_vocab, generator=generator)
            hidden = torch.randn(rows, hidden_size, generator=generator)
            frames = torch.randint(0, 8, (rows, frame_width), generator=generator)
            history = main_candidates[
                torch.randint(0, len(main_candidates), (rows, RAS_WINDOW_FRAMES), generator=generator)
            ]
            temperature = (0.5 + torch.rand(rows, generator=generator)).float()
            top_p = (0.5 + 0.5 * torch.rand(rows, generator=generator)).float()
            top_k = pick(top_k_choices)
            epsilon = pick(epsilon_choices).float() if reference else torch.zeros(rows)
            steps = [(3 * trial + 5 * b) % 64 for b in range(rows)]
            draws.rows = steps
            batched = tower.decode_step(
                logits, hidden, positions, frames, history,
                temperature=temperature[:, None], top_k=top_k[:, None], top_p=top_p[:, None],
                epsilon_cutoff=epsilon[:, None], check_finite=False,
            )
            for b in range(rows):
                draws.rows = [steps[b]]
                with caches.bound_to(b):
                    alone = tower.decode_step(
                        logits[b : b + 1], hidden[b : b + 1], positions[b : b + 1],
                        frames[b : b + 1], history[b : b + 1],
                        temperature=float(temperature[b]), top_k=int(top_k[b]), top_p=float(top_p[b]),
                        epsilon_cutoff=float(epsilon[b]), check_finite=False,
                    )
                assert torch.equal(alone[0], batched[b]), f"trial {trial}, row {b}"
    draws.rows = None


def test_commit_step_moves_the_host_position_the_buckets_read(draws):
    """A graph step runs the device part, then commit_step(); the bucket must follow the rows."""
    _, batch, tokenizer = build_models()
    request = scenario_requests(False)[3]
    prompt = build_prompt(request, tokenizer, batch.config)
    rows = len(prompt)
    decoder = BatchDecoder(batch, slots=1, capacity=rows + 16, kv_buckets=(rows + 2, rows + 4))
    decoder.admit(0, prompt, row_sampling(request, None))
    assert decoder.kv_bucket() == rows + 2
    decoder.commit_step()
    decoder.commit_step()
    assert decoder.kv_bucket() == rows + 4


def test_a_reallocated_cache_stops_the_decoder(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    decoder.cache.check_owned()
    fish_generate.ensure_drama3_caches(batch, 128)  # reallocates caches the decoder does not own
    with pytest.raises(RuntimeError):
        decoder.step()


def test_building_the_decoder_drops_graphs_captured_for_the_caches_it_replaces():
    _, batch, _ = build_models()
    batch.decode_graphs = object()  # stands in for graphs captured on the caches being replaced
    BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    assert batch.decode_graphs is None


def test_a_single_request_after_the_decoder_is_built_reallocates_and_stops_it():
    """ensure_drama3_caches ran before the decoder, leaving a capacity the decoder then overwrote.
    The next single request must reallocate rather than reuse the slots' caches, and the decoder
    must notice and refuse to step."""
    _, batch, _ = build_models()
    fish_generate.ensure_drama3_caches(batch, 128)
    decoder = BatchDecoder(batch, slots=2, capacity=64, kv_buckets=(64,))
    fish_generate.ensure_drama3_caches(batch, 64)
    assert batch.cache_capacity == 64
    with pytest.raises(RuntimeError):
        decoder.step()


def main_candidate_ids() -> torch.Tensor:
    """The ids the main token is drawn from: eos and the semantic band, sorted (as the tower sorts them)."""
    return torch.tensor(sorted([EOS, *range(SEMANTIC_START, SEMANTIC_END + 1)]))


def test_taps_record_the_main_candidate_logits_of_the_step(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=SCENARIO_BUCKETS, taps=True)
    requests = scenario_requests(False)
    for slot in (0, 1):
        decoder.admit(slot, build_prompt(requests[slot], tokenizer, batch.config), row_sampling(requests[slot], None))
    calls = record_logits(batch)
    draws.rows = [0, 0]
    decoder.step()
    draws.rows = None
    assert len(calls) == 1
    assert torch.equal(decoder.taps.cand_logits, calls[0][:, main_candidate_ids()])


def test_a_forced_frame_is_the_frame_the_step_emits_and_feeds_the_next_step(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=SCENARIO_BUCKETS, taps=True)
    request = scenario_requests(False)[3]
    decoder.admit(1, build_prompt(request, tokenizer, batch.config), row_sampling(request, None))
    width = decoder.frame.shape[1]
    forced = torch.tensor([SEMANTIC_START + 2] + [1] * (width - 1))
    decoder.taps.force_mask[1] = True
    decoder.taps.force_frame[1] = forced
    draws.rows = [0, 0]
    sampled, _ = decoder.step()
    draws.rows = None
    assert torch.equal(sampled[1], forced)
    assert torch.equal(decoder.frame[1], forced)
    assert int(decoder.history[1, -1]) == int(forced[0])


def test_reset_empties_every_slot_and_the_slots_take_requests_again(draws):
    _, batch, tokenizer = build_models()
    decoder = BatchDecoder(batch, slots=2, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    request = scenario_requests(False)[3]
    prompt = build_prompt(request, tokenizer, batch.config)
    decoder.admit(0, prompt, row_sampling(request, None))
    draws.rows = [0, 0]
    decoder.step()
    draws.rows = None
    decoder.reset()
    assert not bool(decoder.active.any())
    assert int(decoder.position.abs().sum()) == 0
    assert not bool(decoder.hidden.any())
    assert bool((decoder.history == -1).all())
    assert decoder.kv_bucket() == SCENARIO_BUCKETS[0]
    decoder.admit(0, prompt, row_sampling(request, None))
    assert bool(decoder.active[0])


def test_device_step_runs_only_at_a_kv_bucket(draws):
    _, batch, _ = build_models()
    decoder = BatchDecoder(batch, slots=1, capacity=512, kv_buckets=SCENARIO_BUCKETS)
    with pytest.raises(ValueError):
        decoder.device_step(300)


def test_the_cache_bytes_of_a_decoder_scale_with_its_slots():
    """Every cache row is per slot, so twice the slots are twice the bytes, whatever the model
    (the bench reads this for each configuration, so it must not count another decoder's caches)."""
    _, batch, _ = build_models()
    two = SlotCaches(batch, 2, 64).nbytes()
    four = SlotCaches(batch, 4, 64).nbytes()
    assert two > 0
    assert four == 2 * two


def test_a_slot_reused_after_nan_steps_like_a_clean_slot():
    """A slot whose caches and GDN state went non-finite is reused for a shorter request: every step of the new
    request is finite and bit-identical to the same request in a decoder that never held anything. Without the
    zeroing in admit, the poisoned rows past the new prompt are masked but still multiplied (0 * NaN), and the
    decode steps read NaN."""
    _, dirty_model, tokenizer = build_models()
    _, clean_model, _ = build_models()
    dirty = BatchDecoder(dirty_model, slots=3, capacity=512, kv_buckets=(256, 512), taps=True)
    clean = BatchDecoder(clean_model, slots=3, capacity=512, kv_buckets=(256, 512), taps=True)
    sampling = row_sampling(SynthesisRequest(text="", temperature=1.0, top_p=0.9), None)
    long = build_prompt(SynthesisRequest(text="a" * 60), tokenizer, dirty_model.config)
    short = build_prompt(SynthesisRequest(text="b" * 5), tokenizer, dirty_model.config)
    assert len(short) < len(long)
    slot = 2

    dirty.admit(slot, long, sampling)
    dirty.step()
    with torch.inference_mode():  # every row of the slot's KV and GDN state goes non-finite, as a bad step leaves it
        for tensor in dirty.cache._owned:
            tensor[slot].fill_(float("nan"))
    dirty.park(slot)
    dirty.admit(slot, short, sampling)
    clean.admit(slot, short, sampling)

    width = dirty.frame.shape[1]
    for step in range(6):
        forced = torch.tensor([SEMANTIC_START + step] + [1] * (width - 1))
        for decoder in (dirty, clean):
            decoder.taps.force_mask[slot] = True
            decoder.taps.force_frame[slot] = forced
        dirty.step()
        clean.step()
        assert bool(dirty.out_finite[slot]), f"step {step}: the reused slot reads non-finite values"
        assert torch.equal(dirty.taps.cand_logits[slot], clean.taps.cand_logits[slot]), f"step {step}"
        assert torch.equal(dirty.hidden[slot], clean.hidden[slot]), f"step {step}"
        assert int(dirty.position[slot]) == int(clean.position[slot])


def test_clearing_a_slot_leaves_the_other_slots_as_they_were():
    _, batch, _ = build_models()
    caches = SlotCaches(batch, 3, 64)
    for tensor in caches._owned:
        tensor.fill_(1.0)
    caches.clear_slot(1)
    for tensor in caches._owned:
        assert bool((tensor[1] == 0).all())
        assert bool((tensor[0] == 1).all()) and bool((tensor[2] == 1).all())

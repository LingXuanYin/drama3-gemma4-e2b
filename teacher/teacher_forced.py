"""Teacher-forced forward of the Drama 3 teacher: per-position targets for distillation.

The sequence is the prompt rows followed by the generated frames, one row per position. A row
is [main token, code 0, ..., code N-1] with N = num_codebooks (10):

    prompt rows     rows 0 .. P-1, as build_drama3_prompt writes them (text rows have codes 0)
    frame rows      row P + k is generated frame k: [code0 + semantic_start, code0, ..., code9]
    L = P + T       T generated frames; the frame rows are exactly what generate_drama3 wrote
                    into its frames tensor, so the greedy frames of a run are these rows.

Index convention (RowIndex): frame k is row P + k. The hidden row P - 1 + k predicts frame k:
its main-token logits give frame k's main token, and the codebook heads on the same row
(tower row P - 1 + k, labelled with frame k) give codes 1..9 of frame k. Hidden row L - 1 is the
last one, and its main-token logits are the prediction after the last frame (eos when the run
ended on eos). So main_rows = P-1 .. L-1 (T + 1 rows), codebook_rows = P-1 .. L-2 (T rows).

Conditioning, read from fish_omni (tower.py, generate.py), with all codes teacher-forced:
  - backbone input of row r, as embed_backbone computes it: on a semantic row,
    (backbone.embed(main) + codebook embedding of code 1) / sqrt(2); on a text row,
    backbone.embed(main). Codes 2..9 never enter the backbone.
  - main token logits: lm_head on the hidden row, kept for eos and the semantic band only
    (candidate ids sorted ascending, see main_candidate_ids).
  - code 0 is determined by the main token: code0 = main - semantic_start.
  - codebook heads are the decoder's: the tower runs over rows 0 .. L-2, and for row r it is
    labelled with frame r + 1. Its shared layers take code 0 of that frame and, through the
    'unseen' input, codes 2..9 of row r itself (zero on non-semantic rows). Residual layer j
    then takes code j of the labelled frame, and codebook head j reads the output to predict
    code j + 1 of that frame. So code j + 1 of frame k is predicted from codes 0..j of frame k
    and from the frames before it, as decode_step samples them one by one.

Chunks: the backbone runs over the whole sequence in chunks of `chunk` rows with its KV and
linear-attention caches, from position 0, so no state from an earlier generation is read. The
tower does the same in the cached path, which runs under inference mode (the caches may be
inference tensors allocated by a generation) and copies its result out. Under autograd the
tower runs as one pass with its caches switched off. Measured on the tiny model: a cache written
chunk by chunk keeps autograd history in the live cache; without grouped-query attention the next
chunk overwrites the cache views that attention saved, and the backward fails; one-row chunks
fail the same way; grouped-query attention over chunks of two or more rows does not fail, but
the cache still holds the graph.

Chunk size and results: in fp32 the targets agree across chunk sizes within 1e-5 (measured on the
tiny model). In bf16 a chunk size that is not a multiple of 64 gives different results (measured
by the reviewer, not re-measured on this branch). The offline extraction uses chunk = 2048.

Batches: backbone_hidden_batch runs several samples (each at most BATCH_MAX_LENGTH = 2048 rows, unchunked)
in one backbone forward, right-padded to the longest. Causality keeps the real rows unaffected by the pad
rows after them. Measured on the tiny model: fp32 within 2.4e-7 of one-by-one, bf16 identical.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni import tower as fish_tower
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
from fish_speech.models.text2semantic.fish_omni.tower import RESIDUAL_CODEBOOK_SIZE

SEPARATOR_CODE = -1  # a codes column of this value everywhere is an <|audio_separator|> frame (see sequence_rows)
AUDIO_SEPARATOR = "<|audio_separator|>"
DEFAULT_CHUNK = 2048  # the offline extraction's chunk size (a multiple of 64, see the module docstring)
RECOMPUTE_ROWS = 1024  # autograd path: longer sequences checkpoint each tower layer (about +40% step time if every sample did)


@dataclass(frozen=True)
class RowIndex:
    """Where the rows of one teacher-forced sequence sit: P prompt rows, then T frames."""

    prompt_rows: int
    frames: int

    @property
    def length(self) -> int:
        return self.prompt_rows + self.frames

    def frame_rows(self) -> Tensor:
        """Row of each generated frame: P + k for frame k. Length T."""
        return torch.arange(self.prompt_rows, self.length)

    def main_rows(self) -> Tensor:
        """Hidden rows whose main-token logits predict frame k's main token (k < T) and, last, the
        token after the final frame. Length T + 1."""
        return torch.arange(self.prompt_rows - 1, self.length)

    def codebook_rows(self) -> Tensor:
        """Hidden rows whose codebook heads predict codes 1..N-1 of frame k. Length T."""
        return torch.arange(self.prompt_rows - 1, self.length - 1)


def sequence_rows(config: FishOmniConfig, prompt: Tensor, codes: Tensor, separator_id: int | None = None) -> Tensor:
    """CPU int64 rows [P + T, 1 + N]: the prompt rows, then the frames built from codes [N, T].
    A codes column that is all SEPARATOR_CODE is an <|audio_separator|> frame: row [separator_id, 0, ..., 0], the row
    the batch decoder embeds and feeds back (its codebook columns zeroed, as a text row's). Needs separator_id."""
    num_codebooks = config.audio_decoder.num_codebooks
    if prompt.ndim != 2 or prompt.shape[1] != 1 + num_codebooks or prompt.shape[0] < 1:
        raise ValueError(f"prompt must be [rows >= 1, {1 + num_codebooks}]; got {tuple(prompt.shape)}")
    if codes.ndim != 2 or codes.shape[0] != num_codebooks:
        raise ValueError(f"codes must be [{num_codebooks}, frames]; got {tuple(codes.shape)}")
    if codes.dtype.is_floating_point or codes.dtype == torch.bool:
        raise ValueError(f"codes must be integers; got {codes.dtype}")
    codes = codes.to(device="cpu", dtype=torch.long)
    head_width = config.audio_decoder.vocab_size
    separator = (codes == SEPARATOR_CODE).all(0) if codes.numel() else torch.zeros(codes.shape[1], dtype=torch.bool)
    audio = codes[:, ~separator]
    if audio.numel() and (int(audio.min()) < 0 or int(audio.max()) >= head_width):
        raise ValueError(f"codes must be in [0, {head_width}) (or a whole column of {SEPARATOR_CODE} for a separator)")
    if bool(separator.any()) and separator_id is None:
        raise ValueError("codes hold separator frames, but no separator id was given")
    main = codes[:1] + config.semantic_start_token_id
    frames = torch.cat((main, codes)).T
    if bool(separator.any()):
        frames = frames.clone()
        frames[separator] = 0
        frames[separator, 0] = separator_id
    return torch.cat((prompt.to(device="cpu", dtype=torch.long), frames))


def backbone_hidden(
    model, prompt: Tensor, codes: Tensor, *, chunk: int = DEFAULT_CHUNK
) -> tuple[Tensor, RowIndex]:
    """Post-norm backbone hidden of every row of the sequence: [P + T, H], model dtype.

    Runs the backbone over the whole sequence in chunks of `chunk` rows, from position 0 and under
    inference mode. Every cache row it reads was written by this call, and the linear-attention
    state starts from zero, so nothing left by an earlier generation is read. The result is an
    ordinary tensor (not an inference tensor), so it can be the input of heads_from_hidden under
    autograd. Gradients do not reach the backbone through this function: its output is a constant
    target. Chunk size: in fp32 the result agrees within 1e-5 across chunk sizes (measured on the
    tiny model); in bf16 a chunk size that is not a multiple of 64 gives different results
    (measured by the reviewer, not re-measured here). The offline extraction uses chunk = 2048.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1; got {chunk}")
    rows = sequence_rows(model.config, prompt, codes, audio_separator_id(model))
    index = RowIndex(prompt_rows=int(prompt.shape[0]), frames=int(codes.shape[1]))
    # Allocates or grows the caches as an ordinary tensor (outside inference mode); the engine's
    # CUDA graphs are dropped by ensure_drama3_caches whenever it has to reallocate.
    fish_generate.ensure_drama3_caches(model, index.length)
    backbone, tower = model.backbone, model.audio_decoder
    with torch.inference_mode():
        frames = rows.to(tower.device)
        pieces = []
        for start in range(0, index.length, chunk):
            end = min(start + chunk, index.length)
            piece = frames[start:end]
            embeddings = tower.embed_backbone(piece, backbone.embed(piece[:, 0]))
            positions = torch.arange(start, end, device=tower.device)
            hidden = backbone(inputs_embeds=embeddings[None], input_pos=positions)
            pieces.append(hidden[0].to(tower.device))
        out = torch.cat(pieces)
    return out.clone(), index


def main_candidate_ids(config: FishOmniConfig, separator_id: int | None = None) -> Tensor:
    """Vocabulary id of each column of main_logits: eos, the semantic band and, given its id, <|audio_separator|>,
    sorted ascending. This is the candidate order the batch decoder draws the main token from (with separators on).
    The separator (252196) sorts after the band (.. 252194), so it is the last column and the first 1 + S columns
    are the same with and without it."""
    band = torch.arange(config.semantic_start_token_id, config.semantic_end_token_id + 1)
    eos = torch.tensor([config.eos_token_id])
    extra = [] if separator_id is None else [torch.tensor([separator_id])]
    return torch.cat((eos, band, *extra)).sort().values


def audio_separator_id(model) -> int | None:
    """The model tokenizer's <|audio_separator|> id, or None when it has none (the tiny test models)."""
    lookup = getattr(getattr(model, "tokenizer", None), "token_to_id", None)
    return None if lookup is None else lookup(AUDIO_SEPARATOR)


def with_separators(codes, segments):
    """codes [N, A] of the audio frames (a separators run's codes/<id>.npy) -> [N, A + S] with a SEPARATOR_CODE column
    between consecutive segments (segments: audio frames per segment, len = S + 1, as batch_generate records them).
    numpy or torch in, the same out."""
    segments = [int(n) for n in segments]
    if sum(segments) != codes.shape[1]:
        raise ValueError(f"segments add up to {sum(segments)} frames; codes have {codes.shape[1]}")
    lib = torch if isinstance(codes, Tensor) else __import__("numpy")
    pieces, start = [], 0
    for number, length in enumerate(segments):
        if number:
            gap = lib.full((codes.shape[0], 1), SEPARATOR_CODE, dtype=codes.dtype)
            pieces.append(gap)
        pieces.append(codes[:, start:start + length])
        start += length
    return lib.concatenate(pieces, 1) if lib is not torch else torch.cat(pieces, 1)


@contextmanager
def _without_tower_caches(tower):
    """Run the tower's attention without its KV caches (each layer attends only to the rows it
    is given), restoring the caches afterwards. The cached buffers keep no autograd history."""
    attentions = [layer.transformer_layer.attention for layer in (*tower.shared_layers, *tower.residual_layers)]
    saved = [(attention.k_cache, attention.v_cache) for attention in attentions]
    for attention in attentions:
        attention.k_cache = None
        attention.v_cache = None
    try:
        yield
    finally:
        for attention, (k_cache, v_cache) in zip(attentions, saved):
            attention.k_cache = k_cache
            attention.v_cache = v_cache


def teacher_main_logits(model, hidden: Tensor, prompt_rows: int) -> Tensor:
    """The stored main_logits recomputed from the stored teacher hidden [P + T, H]: the candidate rows of
    lm_head applied to the main rows (P - 1 .. P + T - 1), in fp32. [T + 1, 1 + S] float32 on hidden's device.

    Targets written with --no-main-logits leave main_logits out and the trainer calls this instead. Measured on
    30 stored targets (ticket07 chunk-01, CPU): against the stored bf16 main_logits the mean KL per row is
    8.7e-4 nats and the largest logit difference 0.22, the size of bf16 rounding at these logit magnitudes."""
    lm_head = model.backbone.lm_head
    ids = main_candidate_ids(model.config, audio_separator_id(model)).to(lm_head.weight.device)
    weight = lm_head.weight.index_select(0, ids).to(device=hidden.device, dtype=torch.float32)
    rows = torch.arange(prompt_rows - 1, hidden.shape[0], device=hidden.device)
    return torch.nn.functional.linear(hidden.index_select(0, rows).float(), weight)


def _main_logits(model, hidden: Tensor, index: RowIndex, chunk: int) -> Tensor:
    """lm_head over the eos and semantic-band rows only: [T + 1, 1 + S], lm_head dtype."""
    lm_head = model.backbone.lm_head
    ids = main_candidate_ids(model.config, audio_separator_id(model)).to(lm_head.weight.device)
    # The candidate rows go to the hidden's device: an offloaded load (teacher.load, offload=True) keeps
    # lm_head on the CPU, and only these 1 + S rows of it are needed.
    weight = lm_head.weight.index_select(0, ids).to(hidden.device)
    rows = index.main_rows().to(hidden.device)
    pieces = []
    for start in range(0, rows.numel(), chunk):
        picked = hidden.index_select(0, rows[start : start + chunk])
        pieces.append(torch.nn.functional.linear(picked.to(device=weight.device, dtype=weight.dtype), weight))
    return torch.cat(pieces)


def _tower_heads(tower, hidden: Tensor, frames: Tensor, index: RowIndex, step: int, *, recompute: bool = False) -> Tensor:
    """Run the tower over rows 0 .. L-2 in pieces of `step` rows and apply the codebook heads to
    the rows that predict a generated frame. Returns [T, N - 1, V] in the head dtype.

    recompute: checkpoint each tower layer (autograd path), so backward recomputes a layer instead of
    keeping its activations; a 2000-row sample otherwise holds all ten layers' activations at once."""
    def uncached(fn, *args):  # the recompute runs during backward, after _codebook_logits has put the caches back
        with _without_tower_caches(tower):
            return fn(*args)

    def call(fn, *args):
        return checkpoint(uncached, fn, *args, use_reentrant=False) if recompute else fn(*args)

    heads = tower.codebook_heads
    dtype = heads[0].weight.dtype
    span = index.length - 1
    first = index.prompt_rows - 1
    hidden = hidden.to(device=tower.device, dtype=dtype)
    kept: list[list[Tensor]] = [[] for _ in heads]
    for start in range(0, span, step):
        end = min(start + step, span)
        positions = torch.arange(start, end, device=tower.device)
        label = frames[start + 1 : end + 1]
        semantic = tower.is_semantic(label[:, 0])
        state = call(tower.run_shared, hidden[start:end], label[:, 1], semantic, positions, frames[start:end])
        keep = max(start, first)
        for position, (layer, head) in enumerate(zip(tower.residual_layers, heads)):
            state = call(layer, state, label[:, 1 + position], semantic, positions)
            if keep < end:
                kept[position].append(head(state[keep - start :]))
    return torch.stack([torch.cat(pieces) for pieces in kept], dim=1)


def _codebook_logits(model, hidden: Tensor, frames: Tensor, index: RowIndex, chunk: int) -> Tensor:
    """Codebook head outputs for codes 1..N-1 of every generated frame: [T, N - 1, V], tower dtype.

    With autograd on, the whole sequence goes through the tower in one pass with its caches
    switched off, so the graph reaches hidden and the live caches stay untouched; the chunk size
    does not apply on this path. Otherwise the tower runs in chunks of `chunk` rows on its caches
    from position 0, inside inference mode (the caches may be inference tensors, allocated by a
    generation); the result is copied out. Chunk size: in fp32 the results agree within 1e-5
    across chunk sizes (tiny model, measured); in bf16 a chunk size that is not a multiple of 64
    gives different results (reviewer-measured, not re-measured here).
    """
    tower = model.audio_decoder
    heads = tower.codebook_heads
    if index.frames == 0:
        return torch.empty(0, len(heads), heads[0].out_features, dtype=heads[0].weight.dtype, device=tower.device)
    if torch.is_grad_enabled():
        with _without_tower_caches(tower):
            return _tower_heads(tower, hidden, frames, index, index.length - 1, recompute=index.length > RECOMPUTE_ROWS)
    fish_generate.ensure_drama3_caches(model, index.length)
    with torch.inference_mode():
        logits = _tower_heads(tower, hidden, frames, index, chunk)
    return logits.clone()


def heads_from_hidden(
    model, hidden: Tensor, prompt: Tensor, codes: Tensor, *, chunk: int = DEFAULT_CHUNK
) -> tuple[Tensor, Tensor]:
    """Main-token and codebook logits from any hidden [P + T, H], using only lm_head and the
    audio decoder (the backbone is not run). Returns (main_logits [T + 1, 1 + S],
    codebook_logits [T, N - 1, V]); column ids of main_logits are main_candidate_ids(config).

    hidden may come from anywhere (the student's projection, say). Autograd flows from the
    outputs back to hidden; the teacher's own parameters are not frozen here, so the caller
    should set requires_grad to False on them if it does not want their gradients.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1; got {chunk}")
    rows = sequence_rows(model.config, prompt, codes, audio_separator_id(model))
    index = RowIndex(prompt_rows=int(prompt.shape[0]), frames=int(codes.shape[1]))
    expected = (index.length, model.config.text.hidden_size)
    if tuple(hidden.shape) != expected:
        raise ValueError(f"hidden must be {expected}; got {tuple(hidden.shape)}")
    main = _main_logits(model, hidden, index, chunk)
    codebook = _codebook_logits(model, hidden, rows.to(model.audio_decoder.device), index, chunk)
    return main, codebook



@contextmanager
def _document_mask(documents: Tensor):
    """While open, the tower's attention over a packed sequence also masks keys of other documents.

    Packed rows restart their positions at 0 per document, so the tower's own no-cache mask
    (key position <= query position) alone would let a row see earlier rows of other documents.
    The mask is applied where the tower calls grouped_attention with a [L, L] mask for the packed
    length L; every other call passes through unchanged. Not for the recompute path (checkpoint
    recomputes after the context has closed): packed_heads never recomputes."""
    original = fish_tower.grouped_attention
    same = documents[None, :] == documents[:, None]

    def masked(query, key, value, mask, **kwargs):
        if mask is not None and tuple(mask.shape) == tuple(same.shape):
            mask = mask & same
        return original(query, key, value, mask, **kwargs)

    fish_tower.grouped_attention = masked
    try:
        yield
    finally:
        fish_tower.grouped_attention = original


def packed_heads(model, items: list[tuple[Tensor, Tensor, Tensor]]) -> list[tuple[Tensor, Tensor]]:
    """heads_from_hidden for several samples with autograd on, the tower run once over all of them.

    items: (hidden [P + T, H], prompt, codes) per sample. Returns (main_logits, codebook_logits) per
    sample, as heads_from_hidden returns them. The tower rows 0 .. L-2 of every sample are packed end to
    end (no padding), each with its own positions 0 .. L-2, and attention is block-diagonal causal
    (_document_mask), so every row sees exactly the rows it sees alone; lm_head's candidate rows are
    applied to all main rows in one linear. Caches are off, as on heads_from_hidden's autograd path,
    and no layer is recomputed: keep the packed rows within RECOMPUTE_ROWS (the trainer does)."""
    if not torch.is_grad_enabled():
        raise RuntimeError("packed_heads is the autograd path; use heads_from_hidden under no_grad")
    config = model.config
    tower = model.audio_decoder
    heads = tower.codebook_heads
    dtype = heads[0].weight.dtype
    indexes, hidden_rows, frames_in, labels, positions, documents, kept, main_rows = [], [], [], [], [], [], [], []
    offset = 0
    for number, (hidden, prompt, codes) in enumerate(items):
        index = RowIndex(prompt_rows=int(prompt.shape[0]), frames=int(codes.shape[1]))
        if tuple(hidden.shape) != (index.length, config.text.hidden_size):
            raise ValueError(f"hidden must be {(index.length, config.text.hidden_size)}; got {tuple(hidden.shape)}")
        rows = sequence_rows(config, prompt, codes, audio_separator_id(model)).to(tower.device)
        span = index.length - 1
        indexes.append(index)
        hidden_rows.append(hidden[:span].to(device=tower.device, dtype=dtype))
        frames_in.append(rows[:span])
        labels.append(rows[1:span + 1])
        positions.append(torch.arange(span, device=tower.device))
        documents.append(torch.full((span,), number, device=tower.device))
        kept.append(torch.arange(offset + index.prompt_rows - 1, offset + span, device=tower.device))
        main_rows.append(hidden.index_select(0, index.main_rows().to(hidden.device)))
        offset += span
    lm_head = model.backbone.lm_head
    weight = lm_head.weight.index_select(0, main_candidate_ids(config, audio_separator_id(model)).to(lm_head.weight.device))
    picked = torch.cat(main_rows)
    weight = weight.to(picked.device)
    main = torch.nn.functional.linear(picked.to(dtype=weight.dtype), weight)
    hidden = torch.cat(hidden_rows)
    frames, label, position, keep = torch.cat(frames_in), torch.cat(labels), torch.cat(positions), torch.cat(kept)
    semantic = tower.is_semantic(label[:, 0])
    pieces = []
    with _without_tower_caches(tower), _document_mask(torch.cat(documents)):
        state = tower.run_shared(hidden, label[:, 1], semantic, position, frames)
        for number, (layer, head) in enumerate(zip(tower.residual_layers, heads)):
            state = layer(state, label[:, 1 + number], semantic, position)
            pieces.append(head(state.index_select(0, keep)))
    codebook = torch.stack(pieces, dim=1)
    out = []
    main_at = code_at = 0
    for index in indexes:
        out.append((main[main_at:main_at + index.frames + 1], codebook[code_at:code_at + index.frames]))
        main_at += index.frames + 1
        code_at += index.frames
    return out

@dataclass
class Targets:
    """Teacher-forced targets of one sample, on the CPU, as they are stored.

    P prompt rows, T generated frames, L = P + T, H hidden size, S semantic band width,
    N = 10 codes per frame, V codebook head width. The dtypes are the teacher's (bf16 on the
    GPU, fp32 in the tests); nothing is converted.
    """

    hidden: Tensor  # [L, H]: row r is the backbone's post-norm output for row r
    main_logits: Tensor  # [T + 1, 1 + S]: columns follow main_ids; row k predicts frame k's main token
    main_ids: Tensor  # [1 + S] long: vocabulary id of each main_logits column (eos, then the band)
    codebook_logits: Tensor | None  # [T, N - 1, V]: [k, j] predicts code j + 1 of frame k; None if codebooks=False
    frame_rows: Tensor  # [T] long: row of frame k (= P + k)
    main_rows: Tensor  # [T + 1] long: hidden row of each main_logits row (= P - 1 + k)
    codebook_rows: Tensor  # [T] long: hidden row of each codebook_logits row (= P - 1 + k)
    prompt_rows: int
    frames: int


def _targets_from(model, hidden: Tensor, index: RowIndex, prompt: Tensor, codes: Tensor, *, chunk: int, codebooks: bool) -> Targets:
    """The heads on one sample's hidden, packed on the CPU. The heads run under no_grad, so they take the cached path."""
    with torch.no_grad():
        if codebooks:
            main_logits, codebook_logits = heads_from_hidden(model, hidden, prompt, codes, chunk=chunk)
        else:
            main_logits, codebook_logits = _main_logits(model, hidden, index, chunk), None
    return Targets(
        hidden=hidden.cpu(),
        main_logits=main_logits.cpu(),
        main_ids=main_candidate_ids(model.config, audio_separator_id(model)),
        codebook_logits=None if codebook_logits is None else codebook_logits.cpu(),
        frame_rows=index.frame_rows(),
        main_rows=index.main_rows(),
        codebook_rows=index.codebook_rows(),
        prompt_rows=index.prompt_rows,
        frames=index.frames,
    )


def forward_targets(
    model, prompt: Tensor, codes: Tensor, *, chunk: int = DEFAULT_CHUNK, codebooks: bool = True
) -> Targets:
    """backbone_hidden, then the heads on its output, then everything to the CPU. The heads run
    under no_grad, so they take the cached path.

    codebooks=False leaves the audio decoder (the tower, which produces the codebook heads) out
    entirely: codebook_logits is None, and only hidden and main_logits are computed. Offline
    extraction uses it, since the codebook logits are most of the bytes.
    """
    hidden, index = backbone_hidden(model, prompt, codes, chunk=chunk)
    return _targets_from(model, hidden, index, prompt, codes, chunk=chunk, codebooks=codebooks)


BATCH_MAX_LENGTH = DEFAULT_CHUNK  # backbone_hidden_batch takes samples up to this many rows, unchunked


BATCH_MAX_SAMPLES = 16  # batch caches: KV 20 KiB per position per row (10 attention layers) + 61 MiB GDN state per row
# -> 16 x 2048 positions is about 1.6 GiB, allocated once and reused by every batch


def _batch_caches(model, batch: int, samples: int = BATCH_MAX_SAMPLES) -> None:
    """Backbone caches for batched forwards: `samples` rows (BATCH_MAX_SAMPLES unless a smaller card asks for
    fewer) x BATCH_MAX_LENGTH positions, allocated once. The batch-1 caches of ensure_drama3_caches are given up for them: cache_capacity goes to 0, so the
    next batch-1 user (backbone_hidden, a synthesize) reallocates both the backbone and the tower caches, and
    the engine's decode graphs, which captured the old buffers, are dropped now and are seen as stale then
    (they check the tower cache)."""
    if not 1 <= samples <= BATCH_MAX_SAMPLES:
        raise ValueError(f"batch caches hold 1 to {BATCH_MAX_SAMPLES} samples; got {samples}")
    if batch > samples:
        raise ValueError(f"a batch holds at most {samples} samples; got {batch}")
    backbone = model.backbone
    length = min(BATCH_MAX_LENGTH, backbone.config.max_position_embeddings)
    if backbone.max_batch_size == samples and backbone.max_seq_len == length and model.cache_capacity == 0:
        return
    if model.decode_graphs is not None:
        model.decode_graphs = None
    torch.cuda.empty_cache()
    backbone.setup_caches(max_batch_size=samples, max_seq_len=length)
    model.cache_capacity = 0


def backbone_hidden_batch(
    model, items: list[tuple[Tensor, Tensor]], *, max_samples: int = BATCH_MAX_SAMPLES
) -> list[tuple[Tensor, RowIndex]]:
    """backbone_hidden for several samples in one backbone forward: a list, in the order of items, of
    (hidden [P + T, H], RowIndex) as backbone_hidden returns them.

    The rows of each sample are right-padded to the longest sample, L_max. The pad rows are main
    token eos with zero codes: the backbone is causal, and every pad row comes after every real row
    of its sample, so no real row reads a pad. Every sample starts at position 0 with the attention
    caches written by this call and the linear-attention state at zero, as in backbone_hidden. Each
    sample must be at most BATCH_MAX_LENGTH rows; there is no chunking on this path. max_samples sizes the
    batch caches (see _batch_caches); items may not outnumber it.
    """
    if not items:
        return []
    config = model.config
    rows, indexes = [], []
    for prompt, codes in items:
        sample = sequence_rows(config, prompt, codes, audio_separator_id(model))
        index = RowIndex(prompt_rows=int(prompt.shape[0]), frames=int(codes.shape[1]))
        if index.length > BATCH_MAX_LENGTH:
            raise ValueError(f"a batched sample has at most {BATCH_MAX_LENGTH} rows; this one has {index.length}")
        rows.append(sample)
        indexes.append(index)
    longest = max(index.length for index in indexes)
    width = 1 + config.audio_decoder.num_codebooks
    _batch_caches(model, len(items), max_samples)
    backbone, tower = model.backbone, model.audio_decoder
    padded = torch.zeros(len(items), longest, width, dtype=torch.long)
    padded[..., 0] = config.eos_token_id
    for position, sample in enumerate(rows):
        padded[position, : sample.shape[0]] = sample
    with torch.inference_mode():
        flat = padded.reshape(-1, width).to(tower.device)
        embeddings = tower.embed_backbone(flat, backbone.embed(flat[:, 0])).reshape(len(items), longest, -1)
        positions = torch.arange(longest, device=tower.device)
        hidden = backbone(inputs_embeds=embeddings, input_pos=positions)
        pieces = [hidden[position, : index.length].to(tower.device) for position, index in enumerate(indexes)]
    return [(piece.clone(), index) for piece, index in zip(pieces, indexes)]


def forward_targets_batch(
    model, items: list[tuple[Tensor, Tensor]], *, codebooks: bool = False, max_samples: int = BATCH_MAX_SAMPLES
) -> list[Targets]:
    """forward_targets for several samples: one backbone forward (backbone_hidden_batch), then each
    sample's heads and packing exactly as forward_targets does them. Returns one Targets per item."""
    results = []
    for (prompt, codes), (hidden, index) in zip(items, backbone_hidden_batch(model, items, max_samples=max_samples)):
        results.append(_targets_from(model, hidden, index, prompt, codes, chunk=DEFAULT_CHUNK, codebooks=codebooks))
    return results


@dataclass
class Agreement:
    """Teacher-forced argmax against the generated frames, per output. 'code0' is the main-token
    prediction (eos and the band; code 0 of a frame is its main token minus semantic_start), and
    'code1'..'code9' are the codebook heads. Each miss records the teacher-forced and the generated
    id, the top1-top2 margin of the teacher-forced logits, and the gap from the top1 logit to the
    generated id's logit (both over the same candidates as the argmax)."""

    compared: dict[str, int]
    matched: dict[str, int]
    mismatches: list[dict]


def _record(agreement: Agreement, name: str, predicted: Tensor, expected: Tensor, logits: Tensor, column: Tensor) -> None:
    same = predicted == expected
    agreement.compared[name] = int(expected.numel())
    agreement.matched[name] = int(same.sum())
    if same.all():
        return
    top2 = logits.topk(2, dim=-1).values
    for k in torch.nonzero(~same).flatten().tolist():
        in_range = 0 <= int(column[k]) < logits.shape[-1]
        agreement.mismatches.append(
            {
                "output": name,
                "frame": k,
                "teacher_forced": int(predicted[k]),
                "generated": int(expected[k]),
                "margin": float(top2[k, 0] - top2[k, 1]),
                "gap": float(top2[k, 0] - logits[k, int(column[k])]) if in_range else None,
            }
        )


def _checked_frames(targets: Targets, frames: Tensor) -> Tensor:
    """frames as int64 on the CPU, checked against the targets: [T, 1 + N]."""
    if targets.codebook_logits is None:
        raise ValueError("this check needs codebook logits; forward_targets was called with codebooks=False")
    width = 2 + targets.codebook_logits.shape[1]  # the main token, then the N codes
    frames = frames.to(device="cpu", dtype=torch.long)
    if tuple(frames.shape) != (targets.frames, width):
        raise ValueError(f"frames must be [{targets.frames}, {width}]; got {tuple(frames.shape)}")
    return frames


def argmax_agreement(
    targets: Targets, frames: Tensor, *, eos_id: int, finished_by_eos: bool, residual_limit: int = RESIDUAL_CODEBOOK_SIZE
) -> Agreement:
    """Compare the teacher-forced argmax with the generated frames.

    frames is [T, 1 + N] as generate_drama3 returns it (main token, then codes 0..N-1). The main
    token is compared at every frame, plus the eos decision after the last frame when the run
    stopped on eos (finished_by_eos). The codebook heads are compared over the legal residual ids
    (below residual_limit), which is what reference sampling draws from. Needs the codebook logits.
    """
    frames = _checked_frames(targets, frames)
    frame_count = targets.frames
    agreement = Agreement(compared={}, matched={}, mismatches=[])

    positions = frame_count + 1 if finished_by_eos else frame_count
    expected = torch.cat((frames[:, 0], torch.tensor([eos_id])))[:positions]
    match = targets.main_ids[None, :] == expected[:, None]
    if not bool(match.any(-1).all()):
        raise ValueError("a generated main token is not one of main_ids")
    logits = targets.main_logits[:positions].float()
    _record(agreement, "code0", targets.main_ids[logits.argmax(-1)], expected, logits, match.long().argmax(-1))

    legal = min(residual_limit, targets.codebook_logits.shape[-1])
    for index in range(targets.codebook_logits.shape[1]):
        logits = targets.codebook_logits[:, index, :legal].float()
        expected = frames[:, 2 + index]
        _record(agreement, f"code{index + 1}", logits.argmax(-1), expected, logits, expected)
    return agreement


def shifted_agreement(
    targets: Targets, frames: Tensor, shift: int, *, residual_limit: int = RESIDUAL_CODEBOOK_SIZE
) -> dict[str, tuple[int, int]]:
    """Control for argmax_agreement: the teacher-forced prediction for frame k compared with the
    generated frame k + shift, for every k where that frame exists. Only the overlapping positions
    count, and there is no eos decision. Returns {output: (matched, compared)} for the outputs
    argmax_agreement reports. A correct alignment matches its own frame far better than a
    neighbouring one, so a high value here means the frames are too alike to tell alignments apart.
    """
    if shift == 0:
        raise ValueError("shift 0 is argmax_agreement itself")
    frames = _checked_frames(targets, frames)
    count = targets.frames
    lo = max(0, -shift)
    hi = max(lo, count - max(0, shift))
    compared = hi - lo
    source = slice(lo + shift, hi + shift)
    main = targets.main_ids[targets.main_logits[lo:hi].float().argmax(-1)]
    counts = {"code0": (int((main == frames[source, 0]).sum()), compared)}
    legal = min(residual_limit, targets.codebook_logits.shape[-1])
    for index in range(targets.codebook_logits.shape[1]):
        predicted = targets.codebook_logits[lo:hi, index, :legal].float().argmax(-1)
        counts[f"code{index + 1}"] = (int((predicted == frames[source, 2 + index]).sum()), compared)
    return counts

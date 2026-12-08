"""Batched decode for the Drama 3 teacher: B slots, one frame per slot per step.

Continuous batching: a slot holds one request at a time. admit() prefills a request into its
slot's cache views with fish's own B=1 prefill; step() decodes one frame for every slot at once,
each row at its own position. Parked slots run in place and their output is ignored.

Only the two attention modules change: their cache write and mask are per row. The GDN layers,
the MoE, the tower layers and the samplers run unchanged, and fish's files are not touched.
学生 backbone 自己做按行的 attention（open_slot_caches），这里只换音频解码器的 attention，缓存是 backbone 的槽项。
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni.layers import (
    FullAttention,
    LayerContext,
    apply_neox_rope,
    grouped_attention,
)
from fish_speech.models.text2semantic.fish_omni import tower as fish_tower
from fish_speech.models.text2semantic.fish_omni.tower import RAS_WINDOW_FRAMES, TowerAttention
from torch import Tensor

from teacher.engine import NO_CAP, SynthesisRequest, _codebook_top_k_cap


@dataclass(frozen=True)
class RowSampling:
    """One request's sampler values, mapped the way Engine.synthesize maps them."""

    temperature: float
    top_p: float
    top_k: int
    epsilon_cutoff: float


@dataclass
class StepTaps:
    """Static buffers that expose device steps to a test harness; a captured graph reads and writes
    them in place. force_mask flags rows whose sampled frame is replaced by force_frame (teacher
    forcing); cand_logits receives the main token's logits over the main candidates, sorted."""

    force_frame: Tensor  # [slots, 1 + N] long
    force_mask: Tensor  # [slots] bool
    cand_logits: Tensor  # [slots, 1 + band] float32


def row_sampling(request: SynthesisRequest, reference_sampling: str | None) -> RowSampling:
    """The values Engine.synthesize passes for this request under the batch's sampler.

    Default sampler: top_k None is no cap (NO_CAP) and there is no epsilon cutoff. Reference
    sampling: top_k None reads as no cap (0), and epsilon None is fish's default cutoff.
    """
    if reference_sampling is None:
        if request.epsilon_cutoff is not None:
            raise ValueError(
                "epsilon_cutoff makes a request reference sampling; this batch decodes the default sampler"
            )
        top_k = NO_CAP if request.top_k is None else request.top_k
        epsilon = 0.0
    else:
        top_k = 0 if request.top_k is None else request.top_k
        epsilon = fish_generate.resolve_epsilon_cutoff(reference_sampling, request.epsilon_cutoff)
    return RowSampling(request.temperature, request.top_p, top_k, epsilon)


def full_attention_rows(attn: FullAttention, x: Tensor, context: LayerContext) -> Tensor:
    """fish's FullAttention.forward for one decode step of B rows, each at its own position.

    x [B, 1, H]; context.input_pos [B]; context.cos and context.sin [B, rotary]; context.kv_len
    is the static cache length the step attends over.
    """
    batch = x.shape[0]
    query, gate = attn.q_proj(x).view(batch, 1, attn.num_heads, 2 * attn.head_dim).chunk(2, dim=-1)
    gate = gate.reshape(batch, 1, attn.num_heads * attn.head_dim)
    query = attn.q_norm(query)
    key = attn.k_norm(attn.k_proj(x).view(batch, 1, attn.num_kv_heads, attn.head_dim))
    value = attn.v_proj(x).view(batch, 1, attn.num_kv_heads, attn.head_dim)
    # apply_neox_rope reads dim 1 as time, so [1, B, heads, D] with cos [B, rot] puts one position
    # on each row.
    query = apply_neox_rope(query.transpose(0, 1), context.cos, context.sin).transpose(0, 1)
    key = apply_neox_rope(key.transpose(0, 1), context.cos, context.sin).transpose(0, 1)
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))  # [B, heads, 1, D]
    rows = torch.arange(batch, device=x.device)
    positions = context.input_pos
    attn.k_cache[rows, :, positions] = key[:, :, 0]
    attn.v_cache[rows, :, positions] = value[:, :, 0]
    keys = attn.k_cache[:batch, :, : context.kv_len]
    values = attn.v_cache[:batch, :, : context.kv_len]
    mask = torch.arange(context.kv_len, device=x.device)[None, :] <= positions[:, None]
    attended = grouped_attention(query, keys, values, mask[:, None, None, :], scale=attn.head_dim**-0.5)
    attended = attended.transpose(1, 2).reshape(batch, 1, attn.num_heads * attn.head_dim)
    return attn.o_proj(attended * torch.sigmoid(gate))


def tower_attention_rows(attn: TowerAttention, x: Tensor, positions: Tensor) -> Tensor:
    """fish's TowerAttention.forward for one frame per row: x [B, dim], positions [B]; the cache
    length is attn.static_kv_len, set by rows_mode."""
    cfg = attn.config
    batch = x.shape[0]
    q_width, kv_width = cfg.n_head * cfg.head_dim, cfg.n_local_heads * cfg.head_dim
    q, gate, k, v = attn.wqkv(x).split((q_width, q_width, kv_width, kv_width), -1)
    q = attn.rotate(attn.q_norm(q.reshape(batch, cfg.n_head, cfg.head_dim)), positions)
    k = attn.rotate(attn.k_norm(k.reshape(batch, cfg.n_local_heads, cfg.head_dim)), positions)
    v = v.reshape(batch, cfg.n_local_heads, cfg.head_dim)
    rows = torch.arange(batch, device=x.device)
    attn.k_cache[rows, :, positions] = k
    attn.v_cache[rows, :, positions] = v
    end = attn.static_kv_len
    keys, values = attn.k_cache[:batch, :, :end], attn.v_cache[:batch, :, :end]
    mask = torch.arange(end, device=x.device)[None, :] <= positions[:, None]
    out = grouped_attention(q[:, :, None, :], keys, values, mask[:, None, None, :])
    return attn.wo(out.reshape(batch, q_width) * gate.sigmoid())


def _is_student(model) -> bool:
    """学生 backbone（student/backbone.py）带 open_slot_caches：按行的 KV 缓存和 attention 都在它里面，没有 GDN 状态。"""
    return hasattr(model.backbone, "open_slot_caches")


def _full_attentions(model) -> list[FullAttention]:
    if _is_student(model):
        return []
    return [layer.self_attn for layer in model.backbone.model.layers if layer.layer_type == "full_attention"]


def _tower_attentions(tower) -> list[TowerAttention]:
    return [layer.transformer_layer.attention for layer in (*tower.shared_layers, *tower.residual_layers)]


MAX_SLOTS = 128  # a sanity bound; the real limit is memory (KV cache per slot), set with --slots


@contextmanager
def _ras_window_rows(slots: int) -> Iterator[None]:
    """fish's decode_step takes the RAS window as history[-RAS_WINDOW_FRAMES:], a cut along dim 0: its own
    history is one sequence's last 16 main tokens, [16]. The batch decoder passes [slots, 16], one window per
    row, so the cut runs over the slots and keeps them all only while slots <= 16. While open, the cut length is
    at least `slots`, so every row is kept; each row's window is still its 16 columns. Only decode_step reads
    the constant (tower.py, the one use)."""
    saved = fish_tower.RAS_WINDOW_FRAMES
    fish_tower.RAS_WINDOW_FRAMES = max(saved, slots)
    try:
        yield
    finally:
        fish_tower.RAS_WINDOW_FRAMES = saved


@contextmanager
def rows_mode(model, kv_len: int) -> Iterator[None]:
    """Route the attention of every layer to the per-row versions, for batched decode steps only."""
    full = _full_attentions(model)
    tower_attn = _tower_attentions(model.audio_decoder)
    for attn in full:
        attn.forward = types.MethodType(full_attention_rows, attn)
    for attn in tower_attn:
        attn.forward = types.MethodType(tower_attention_rows, attn)
        attn.static_kv_len = kv_len
    try:
        yield
    finally:
        for attn in (*full, *tower_attn):
            del attn.forward
        for attn in tower_attn:
            attn.static_kv_len = None


class SlotCaches:
    """The model's caches with one row per slot, and the views that let a B=1 prefill write one
    slot in place."""

    def __init__(self, model, slots: int, capacity: int) -> None:
        backbone, tower = model.backbone, model.audio_decoder
        if _is_student(model):
            # 学生的 KV 是 backbone 的按路缓存项。不调 setup_caches：它会让 backbone 退出按路模式。
            kv_holders, gdn = backbone.open_slot_caches(slots, capacity), []
        else:
            backbone.setup_caches(max_batch_size=slots, max_seq_len=capacity)
            kv_holders = _full_attentions(model)
            gdn = [layer.linear_attn for layer in backbone.model.layers if layer.layer_type != "full_attention"]
        tower_attn = _tower_attentions(tower)
        for attn in tower_attn:
            shape = (slots, attn.config.n_local_heads, capacity, attn.config.head_dim)
            attn.k_cache = attn.wqkv.weight.new_zeros(shape)
            attn.v_cache = attn.wqkv.weight.new_zeros(shape)
        self._pairs = [(m, name) for m in (*kv_holders, *tower_attn) for name in ("k_cache", "v_cache")]
        self._pairs += [(m, name) for m in gdn for name in ("conv_state", "recurrent_state")]
        self._owned = [getattr(module, name) for module, name in self._pairs]
        # The single path (ensure_drama3_caches) skips reallocation when the model says its caches
        # already cover a capacity. These caches are not that, so the next single request must
        # reallocate, and check_owned then refuses this decoder.
        model.cache_capacity = 0
        model.decode_graphs = None

    @contextmanager
    def bound_to(self, slot: int) -> Iterator[None]:
        """Every cache attribute becomes the [slot:slot+1] view, so B=1 code writes that slot."""
        for (module, name), full in zip(self._pairs, self._owned):
            setattr(module, name, full[slot : slot + 1])
        try:
            yield
        finally:
            for (module, name), full in zip(self._pairs, self._owned):
                setattr(module, name, full)

    def nbytes(self) -> int:
        """Bytes of the cache tensors this decoder allocated: the KV and GDN state of every slot."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self._owned)

    def clear_slot(self, slot: int) -> None:
        """Zero one slot's rows of every cache: the KV rows and the GDN state, which every cache tensor
        keeps per slot. Nothing the slot held before is left for the next request to read."""
        for tensor in self._owned:
            tensor[slot].zero_()

    def check_owned(self) -> None:
        """Refuses caches that were reallocated underneath the decoder (ensure_drama3_caches does)."""
        for (module, name), owned in zip(self._pairs, self._owned):
            if getattr(module, name) is not owned:
                raise RuntimeError(
                    f"{type(module).__name__}.{name} was reallocated after the slots were set up; "
                    "build a new BatchDecoder"
                )


class BatchDecoder:
    def __init__(
        self,
        model,
        *,
        slots: int,
        capacity: int,
        kv_buckets=(1024, 2048, 4096),
        reference_sampling: str | None = None,
        prefill_chunk: int = 128,
        taps: bool = False,
        separator_id: int | None = None,
    ) -> None:
        if not 1 <= slots <= MAX_SLOTS:
            raise ValueError(f"slots must be in [1, {MAX_SLOTS}]; got {slots}")
        # The separator is a main token the default sampler draws. Reference sampling would redraw a repeated one,
        # and the separator's row is zeroed in _run, so the id must be neither eos nor a semantic id.
        if separator_id is not None:
            audio = model.audio_decoder
            if (
                reference_sampling is not None
                or separator_id == audio.eos_id
                or audio.semantic_begin <= separator_id <= audio.semantic_end
                or not 0 <= separator_id < model.config.text.vocab_size
            ):
                raise ValueError(
                    f"separator_id {separator_id} needs the default sampler and an id outside eos and the semantic band"
                )
        self.model = model
        self.slots = slots
        self.capacity = capacity
        # The capacity is always the largest bucket, so every position falls in one.
        self.buckets = tuple(sorted({b for b in kv_buckets if b <= capacity} | {capacity}))
        self.reference_sampling = reference_sampling
        self.prefill_chunk = prefill_chunk
        model.audio_decoder.reference_sampling = reference_sampling
        self.separator_id = separator_id
        self._head_width = model.config.audio_decoder.vocab_size
        self.cache = SlotCaches(model, slots, capacity)
        device = model.audio_decoder.device
        width = 1 + model.config.audio_decoder.num_codebooks
        self.hidden = torch.zeros(slots, model.config.text.hidden_size, dtype=model.backbone.dtype, device=device)
        self.position = torch.zeros(slots, dtype=torch.long, device=device)
        self.frame = torch.zeros(slots, width, dtype=torch.long, device=device)
        self.history = torch.full((slots, RAS_WINDOW_FRAMES), -1, dtype=torch.long, device=device)
        self.active = torch.zeros(slots, dtype=torch.bool, device=device)
        self.temperature = torch.ones(slots, 1, device=device)
        self.top_p = torch.ones(slots, 1, device=device)
        self.top_k = torch.ones(slots, 1, dtype=torch.long, device=device)
        self.epsilon = torch.zeros(slots, 1, device=device)
        self.out_sampled = torch.zeros(slots, width, dtype=torch.long, device=device)
        self.out_finite = torch.zeros(slots, dtype=torch.bool, device=device)
        # Host copies of the position and activity, so the bucket never needs a device sync.
        self._position_host = [0] * slots
        self._active_host = [False] * slots
        # The main token's candidates: eos, the semantic band and the separator if any, sorted as the tower
        # sorts them. The tower reads them from the model, so they are set here, before any step.
        eos = torch.tensor([model.audio_decoder.eos_id], device=device)
        band = torch.arange(model.audio_decoder.semantic_begin, model.audio_decoder.semantic_end + 1, device=device)
        extra = [] if separator_id is None else [torch.tensor([separator_id], device=device)]
        self._main_ids: Tensor = torch.cat((eos, band, *extra)).sort().values
        model.audio_decoder.main_candidates = self._main_ids
        # Debug taps (StepTaps): the main token's candidate logits.
        self.taps: StepTaps | None = None
        if taps:
            self.taps = StepTaps(
                force_frame=torch.zeros(slots, width, dtype=torch.long, device=device),
                force_mask=torch.zeros(slots, dtype=torch.bool, device=device),
                cand_logits=torch.zeros(slots, len(self._main_ids), dtype=torch.float32, device=device),
            )

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.slots:
            raise IndexError(f"slot {slot} is out of range for {self.slots} slots")

    @torch.inference_mode()
    def admit(self, slot: int, prompt: Tensor, sampling: RowSampling) -> None:
        """Prefill a request into a free slot, with the B=1 prefill of generate_drama3."""
        self._check_slot(slot)
        self.cache.check_owned()
        if self._active_host[slot]:
            raise ValueError(f"slot {slot} is still decoding a request")
        rows = len(prompt)
        if not 1 <= rows < self.capacity:
            raise ValueError(f"a prompt of {rows} rows leaves no room to decode in capacity {self.capacity}")
        # A masked row still enters the attention product (0 * NaN is NaN), so the rows this request does
        # not write must read as zero, not as what the slot's previous request left in them.
        self.cache.clear_slot(slot)
        backbone, tower = self.model.backbone, self.model.audio_decoder
        frames = prompt.to(tower.device)
        positions = torch.arange(rows, device=tower.device)
        with self.cache.bound_to(slot):
            for start in range(0, rows, self.prefill_chunk):
                end = min(start + self.prefill_chunk, rows)
                chunk = frames[start:end]
                embeddings = tower.embed_backbone(chunk, backbone.embed(chunk[:, 0]))
                hidden = backbone(inputs_embeds=embeddings[None], input_pos=positions[start:end])[0]
                paired_end = min(end, rows - 1)
                if paired_end > start:
                    tower.prefill(
                        hidden[: paired_end - start],
                        positions[start:paired_end],
                        frames[start:paired_end],
                        frames[start + 1 : paired_end + 1],
                    )
        self.hidden[slot] = hidden[-1]
        self.position[slot] = rows - 1
        self.frame[slot] = frames[-1]
        window = frames[-RAS_WINDOW_FRAMES:, 0]
        self.history[slot] = -1
        self.history[slot, RAS_WINDOW_FRAMES - len(window) :] = window
        self.temperature[slot, 0] = sampling.temperature
        self.top_p[slot, 0] = sampling.top_p
        self.top_k[slot, 0] = sampling.top_k
        self.epsilon[slot, 0] = sampling.epsilon_cutoff
        self.active[slot] = True
        self._position_host[slot] = rows - 1
        self._active_host[slot] = True

    @torch.inference_mode()
    def park(self, slot: int) -> None:
        """Stop a slot: it keeps computing in place at position 0 until it is admitted again."""
        self._check_slot(slot)
        self.active[slot] = False
        self.position[slot] = 0
        self.hidden[slot] = 0
        self._position_host[slot] = 0
        self._active_host[slot] = False

    def kv_bucket(self) -> int:
        """The smallest bucket that holds every active row's cache through its next write."""
        need = max((p for p, on in zip(self._position_host, self._active_host) if on), default=0) + 2
        for bucket in self.buckets:
            if bucket >= need:
                return bucket
        raise ValueError(f"a row needs {need} cache rows; the largest bucket is {self.buckets[-1]}")

    @torch.inference_mode()
    def step(self) -> tuple[Tensor, Tensor]:
        """One frame for every slot: (sampled [slots, 1 + N] long, finite [slots] bool), on the CPU."""
        self.device_step(self.kv_bucket())
        self.commit_step()
        return self.out_sampled.to("cpu", copy=True), self.out_finite.to("cpu", copy=True)

    @torch.inference_mode()
    def device_step(self, kv_len: int) -> None:
        """One device step over all slots at kv_len, which must be a bucket: the graphs are captured
        per bucket, and this is the eager call they replay. It moves the device state only; the host
        positions follow in commit_step."""
        if kv_len not in self.buckets:
            raise ValueError(f"kv_len {kv_len} is not one of the buckets {self.buckets}")
        self.cache.check_owned()
        self._run(kv_len)

    @torch.inference_mode()
    def reset(self) -> None:
        """Park every slot and zero the step buffers. Cache rows are left as they are: admit() zeroes a
        slot's caches before the new request's prefill, so no request reads what an earlier one left in
        them. Used after a graph capture, whose warm-up writes garbage."""
        self.hidden.zero_()
        self.position.zero_()
        self.frame.zero_()
        self.history.fill_(-1)
        self.active.zero_()
        self.out_sampled.zero_()
        self.out_finite.zero_()
        if self.taps is not None:
            self.taps.force_mask.zero_()
        self._position_host = [0] * self.slots
        self._active_host = [False] * self.slots

    def commit_step(self) -> None:
        """Host bookkeeping after one device step over all slots: each active slot's position moves
        on by one, as the device's does. A graph step replays _run, then calls this."""
        for slot, on in enumerate(self._active_host):
            if on:
                self._position_host[slot] += 1

    @torch.inference_mode()
    def _run(self, kv_len: int) -> None:
        """One decode step over all slots. Nothing here pulls data to the host, so it can be
        captured as a CUDA graph; eager here, and the same code runs under the sync guard in tests."""
        backbone, tower = self.model.backbone, self.model.audio_decoder
        with rows_mode(self.model, kv_len), _codebook_top_k_cap(self._head_width), _ras_window_rows(self.slots):
            logits = backbone.compute_logits(self.hidden)
            finite = torch.isfinite(logits).all(-1)
            if self.taps is not None:
                self.taps.cand_logits.copy_(logits[:, self._main_ids])
            sampled = tower.decode_step(
                logits,
                self.hidden,
                self.position,
                self.frame,
                self.history,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                epsilon_cutoff=self.epsilon,
                check_finite=False,
            )
            if self.taps is not None:
                sampled = torch.where(self.taps.force_mask[:, None], self.taps.force_frame, sampled)
            if self.separator_id is not None:
                # A separator row has no audio: its codebook columns are zeroed, as a text row's are, and its main
                # id stays. The zeroed row is what is embedded, fed back and kept.
                codes = sampled[:, 1:]
                separator = sampled[:, :1] == self.separator_id
                sampled = torch.cat((sampled[:, :1], torch.where(separator, torch.zeros_like(codes), codes)), dim=1)
            embeddings = tower.embed_backbone(sampled, backbone.embed(sampled[:, 0]))
            nxt = backbone(
                inputs_embeds=embeddings[:, None],
                input_pos=self.position + 1,
                static_kv_len=kv_len,
            )[:, 0]
        active = self.active
        self.hidden.copy_(torch.where(active[:, None], nxt, 0))
        self.position.copy_(torch.where(active, self.position + 1, 0))
        self.history.copy_(torch.cat((self.history[:, 1:], sampled[:, :1]), dim=1))
        self.frame.copy_(sampled)
        self.out_sampled.copy_(sampled)
        self.out_finite.copy_(finite)

"""学生 backbone：顶替 fish-speech 的 FishOmniBackbone，教师的生成代码原样驱动它。

两种学生只差三个部件：输入投影、核心、输出投影。passthrough 的投影是 Identity、核心是教师 backbone，
用来验证接线；gemma 的核心是 Gemma4TextModel。
"""

import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

_NO_STATIC_KV = "学生 backbone 没有 open_slot_caches 时不支持 static_kv_len（CUDA graph 解码）；设 FISH_DRAMA3_CUDA_GRAPH=0"


class InputProjection(nn.Module):
    """教师 hidden -> (Gemma 输入, 每层输入)。to_ple 零初始化，一开始每层输入为零。"""

    def __init__(self, in_dim, hidden_size, num_layers, ple_dim, *, dtype=None, device=None):
        super().__init__()
        self.num_layers = num_layers
        self.ple_dim = ple_dim
        self.to_embed = nn.Linear(in_dim, hidden_size, dtype=dtype, device=device)
        self.to_ple = nn.Linear(in_dim, num_layers * ple_dim, dtype=dtype, device=device)
        nn.init.zeros_(self.to_ple.weight)
        nn.init.zeros_(self.to_ple.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = x.to(self.to_embed.weight.dtype)
        ple = self.to_ple(x).reshape(*x.shape[:-1], self.num_layers, self.ple_dim)
        return self.to_embed(x), ple


class SlotKV:
    """一层的按路缓存项：k_cache、v_cache 形状 [slots, kv_heads, capacity, head_dim]。
    批量解码器会把这两个属性换成 [s:s+1] 视图（单条 prefill 写进第 s 个槽），换回整块；前向每次现读。"""

    def __init__(self, k_cache: Tensor, v_cache: Tensor) -> None:
        self.k_cache = k_cache
        self.v_cache = v_cache


class SlotStep:
    """一次按路前向用的 cache：每层把新的 K/V 写进各行的位置 pos [B, T]，再把前 kv_len 格还给注意力。
    先写后读，所以每行都能看到自己刚写的 K/V。只存引用，不存张量。"""

    def __init__(self, entries: dict, pos: Tensor, kv_len: int) -> None:
        self.entries = entries
        self.pos = pos
        self.kv_len = kv_len

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int, kwargs=None):
        entry = self.entries[layer_idx]
        index = self.pos[:, None, :, None].expand_as(key_states)  # [B, kv_heads, T, head_dim]
        entry.k_cache.scatter_(2, index, key_states)
        entry.v_cache.scatter_(2, index, value_states)
        return entry.k_cache[:, :, : self.kv_len], entry.v_cache[:, :, : self.kv_len]


class GemmaCore(nn.Module):
    """包一个 Gemma4TextModel；自己记已缓存的长度，位置 0 时丢掉上一条请求的 cache。"""

    def __init__(self, decoder: Gemma4TextModel):
        super().__init__()
        self.decoder = decoder
        self.max_batch_size = 0
        self.max_seq_len = 0
        self._cache = None
        self._cached_len = 0
        self._slots = None  # 按路缓存模式：open_slot_caches 之后是 {层号: SlotKV}

    def setup_caches(self, max_batch_size: int, max_seq_len: int) -> None:
        self._close_slots()
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self._reset()

    def _close_slots(self) -> None:
        """退出按路模式：之前返回的各项置 None，拿着旧缓存的批量解码器因此能发现自己过期了。"""
        for item in (self._slots or {}).values():
            item.k_cache = None
            item.v_cache = None
        self._slots = None

    def _reset(self) -> None:
        self._cache = DynamicCache(config=self.decoder.config) if self.max_seq_len else None
        self._cached_len = 0

    def forward(
        self, x: tuple[Tensor, Tensor], input_pos: Tensor | None, static_kv_len: int | None = None
    ) -> Tensor:
        embeds, ple = x
        if static_kv_len is not None and self._slots is None:
            raise NotImplementedError(_NO_STATIC_KV)
        if input_pos is None:  # 训练：整段、不用 cache，也不动 cache 的状态
            return self._run(embeds, ple, torch.arange(embeds.shape[1], device=embeds.device)[None], None)
        if self._slots is not None:  # 按路缓存：只看形状，不读数据
            return self._slot_forward(embeds, ple, input_pos, static_kv_len)
        start, length = int(input_pos[0]), embeds.shape[1]
        if not torch.equal(input_pos, torch.arange(start, start + length, device=input_pos.device)):
            raise ValueError(f"input_pos 必须连续，得到 {input_pos.tolist()}")
        if start == 0:
            self._check_room(embeds.shape[0], length)
            self._reset()
        else:
            if self._cache is None:
                raise ValueError(f"input_pos 从 {start} 开始，但没有 setup_caches")
            if start != self._cached_len:
                raise ValueError(f"input_pos 从 {start} 开始，但缓存里只有 {self._cached_len} 个位置")
            self._check_room(embeds.shape[0], start + length)
        try:
            out = self._run(embeds, ple, input_pos[None], self._cache)
        except BaseException:
            self._cached_len = -1  # cache 可能只写了前几层：续跑一律拒绝，从位置 0 重来
            raise
        if self._cache is not None:
            self._cached_len = start + length
        return out

    def _check_room(self, batch: int, end: int) -> None:
        if self._cache is None:  # 没有 setup_caches，不限长度
            return
        if batch > self.max_batch_size:
            raise ValueError(f"batch {batch} 超过 setup_caches 的 max_batch_size {self.max_batch_size}")
        if end > self.max_seq_len:
            raise ValueError(f"位置 {end} 超过 setup_caches 的 max_seq_len {self.max_seq_len}")

    def _run(self, embeds: Tensor, ple: Tensor, position_ids: Tensor, cache, attention_mask=None) -> Tensor:
        # 每层输入永远由 PLE 投影给出，不让库去查 embedding 表反推 token；进 decoder 前转成它的 dtype
        dtype = self.decoder.norm.weight.dtype  # 跟 final norm 走，嵌入表不加载
        return self.decoder(
            inputs_embeds=embeds.to(dtype),
            per_layer_inputs=ple.to(dtype),
            position_ids=position_ids,  # [B 或 1, T]
            attention_mask=attention_mask,  # 按路缓存传 {层类型: bool 掩码}；其余为 None，库自己算
            cache=cache,
            use_cache=cache is not None,
        ).last_hidden_state

    def open_slot_caches(self, slots: int, capacity: int) -> list:
        """进入按路固定缓存模式：每个存 KV 的层一项（复用层没有），形状 [slots, kv_heads, capacity, head_dim]，初值 0。"""
        if self.decoder.config._attn_implementation != "sdpa":  # 布尔掩码只有 sdpa 认，eager 会静默算错
            raise ValueError("按路缓存的掩码是布尔的，只能用 sdpa 注意力")
        self._close_slots()  # 再开一次：之前返回的各项失效
        ref = self.decoder.norm.weight  # 精度与设备跟 decoder 走
        entries = {}
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.self_attn
            if attn.is_kv_shared_layer:  # 复用层不存 KV，读前面存 KV 的层
                continue
            kv_heads = attn.k_proj.out_features // attn.head_dim
            shape = (slots, kv_heads, capacity, attn.head_dim)
            entries[i] = SlotKV(ref.new_zeros(shape), ref.new_zeros(shape))
        self._slots = entries
        self.max_batch_size, self.max_seq_len = slots, capacity
        return list(entries.values())

    def _slot_forward(self, embeds: Tensor, ple: Tensor, input_pos: Tensor, static_kv_len: int | None) -> Tensor:
        batch, length = embeds.shape[:2]
        cache_rows = next(iter(self._slots.values())).k_cache.shape[0]  # 现读：缓存可能被批量解码器换成了视图
        if batch != cache_rows:
            raise ValueError(f"batch {batch} 与缓存的行数 {cache_rows} 不符")
        if length == 1 and input_pos.shape[0] == batch:  # 解码：每行一个位置
            pos = input_pos.reshape(batch, 1)
        else:  # prefill：连续位置，各行写同一段
            if input_pos.shape[0] != length:
                raise ValueError(f"input_pos 长 {input_pos.shape[0]}，与输入的 {length} 个位置不符")
            pos = input_pos[None].expand(batch, length)
        kv_len = self.max_seq_len if static_kv_len is None else static_kv_len
        if not 0 < kv_len <= self.max_seq_len:
            raise ValueError(f"kv 长 {kv_len} 超出 open_slot_caches 的 capacity {self.max_seq_len}")
        kv = torch.arange(kv_len, device=pos.device)
        full = kv <= pos[..., None]  # 只看位置 <= 自己的
        sliding = full & (kv > pos[..., None] - self.decoder.config.sliding_window)  # 滑动层再限在窗内
        masks = {"full_attention": full[:, None], "sliding_attention": sliding[:, None]}  # [B, 1, T, kv_len]
        return self._run(embeds, ple, pos, SlotStep(self._slots, pos, kv_len), masks)


class TeacherCore(nn.Module):
    """包教师的 FishOmniBackbone；forward 就是它的 forward(inputs_embeds=x, input_pos=...)。"""

    def __init__(self, backbone) -> None:
        super().__init__()
        self.backbone = backbone

    def setup_caches(self, max_batch_size: int, max_seq_len: int) -> None:
        self.backbone.setup_caches(max_batch_size, max_seq_len)

    @property
    def max_batch_size(self) -> int:
        return self.backbone.max_batch_size

    @property
    def max_seq_len(self) -> int:
        return self.backbone.max_seq_len

    def forward(self, x: Tensor, input_pos: Tensor | None, static_kv_len: int | None = None) -> Tensor:
        if static_kv_len is not None:  # 教师 backbone 的 CUDA graph 不经学生这层接线
            raise NotImplementedError(_NO_STATIC_KV)
        return self.backbone(inputs_embeds=x, input_pos=input_pos)


class StudentBackbone(nn.Module):
    """与 FishOmniBackbone 同名同义的接口：embed、forward、compute_logits、setup_caches。"""

    def __init__(
        self, *, embed_tokens, lm_head, input_projection, core, output_projection, config, dtype, output_input_rms=1.0
    ):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.input_projection = input_projection
        self.core = core
        self.output_projection = output_projection
        self.config = config
        self.dtype = dtype
        # 固定标量，不是参数、不训练：Gemma 输出进输出投影前除以它，输出投影的权重因此落在正常尺度（09g）
        self.output_input_rms = float(output_input_rms)

    @classmethod
    def gemma(
        cls,
        *,
        embed_tokens,
        lm_head,
        decoder: Gemma4TextModel,
        config,
        dtype,
        projection_dtype=None,
        output_input_rms=1.0,
    ):
        # 投影的 device 跟着最终 norm；dtype 默认也跟它（嵌入表不加载，不能拿它定），projection_dtype 指定时用指定的
        ref = decoder.norm.weight
        pdt = ref.dtype if projection_dtype is None else projection_dtype
        dec = decoder.config
        return cls(
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            input_projection=InputProjection(
                config.hidden_size,
                dec.hidden_size,
                dec.num_hidden_layers,
                dec.hidden_size_per_layer_input,
                dtype=pdt,
                device=ref.device,
            ),
            core=GemmaCore(decoder),
            output_projection=nn.Linear(dec.hidden_size, config.hidden_size, dtype=pdt, device=ref.device),
            config=config,
            dtype=dtype,
            output_input_rms=output_input_rms,
        )

    @classmethod
    def passthrough(cls, teacher_backbone):
        """接线自检用：两个投影是 Identity，核心是教师 backbone，embed 与 lm_head 用教师的同一对象。"""
        return cls(
            embed_tokens=teacher_backbone.model.embed_tokens,
            lm_head=teacher_backbone.lm_head,
            input_projection=nn.Identity(),
            core=TeacherCore(teacher_backbone),
            output_projection=nn.Identity(),
            config=teacher_backbone.config,
            dtype=teacher_backbone.dtype,
        )

    def embed(self, input_ids: Tensor) -> Tensor:
        if self.embed_tokens is None:
            return input_ids
        return self.embed_tokens(input_ids.to(self.embed_tokens.weight.device))

    def _project_inputs(self, inputs_embeds: Tensor, input_pos: Tensor | None = None, audio_mask: Tensor | None = None):
        from student.input_v2 import V2InputAdapter

        if isinstance(self.input_projection, V2InputAdapter):
            return self.input_projection(inputs_embeds, input_pos, audio_mask)
        if audio_mask is not None:
            raise ValueError("audio_mask needs the V2 input adapter")
        return self.input_projection(inputs_embeds)

    def projected_hidden(
        self,
        inputs_embeds: Tensor,
        input_pos: Tensor | None = None,
        static_kv_len: int | None = None,
        audio_mask: Tensor | None = None,
    ) -> Tensor:
        """输出投影之后、还没转成 self.dtype 的 hidden；训练的 hidden cosine loss 在它上面算。
        audio_mask [B, L] bool（只训练用）：为 True 的行输入嵌入置零（span mask，逼模型读文本）。"""
        hidden = self.core(self._project_inputs(inputs_embeds, input_pos, audio_mask), input_pos, static_kv_len)
        out = self.output_projection
        if isinstance(out, nn.Linear):  # decoder 的输出转成输出投影的 dtype；Identity 不转
            hidden = hidden.to(out.weight.dtype)
        return out(hidden / self.output_input_rms)  # 输出投影的权重落在缩放后的输入上；训练、评测、推理都走这里

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        input_pos: Tensor | None = None,
        static_kv_len: int | None = None,
    ) -> Tensor:
        if input_ids is not None:
            inputs_embeds = self.embed(input_ids)
        return self.projected_hidden(inputs_embeds, input_pos, static_kv_len).to(self.dtype)

    def compute_logits(self, hidden: Tensor) -> Tensor:
        return self.lm_head(hidden.to(self.lm_head.weight.device))

    def setup_caches(self, max_batch_size: int, max_seq_len: int) -> None:
        self.core.setup_caches(max_batch_size, max_seq_len)

    def open_slot_caches(self, slots: int, capacity: int) -> list:
        """进入按路固定缓存模式（批量解码用）：返回每个存 KV 的层一项，各项的 k_cache、v_cache 可换成视图。"""
        return self.core.open_slot_caches(slots, capacity)

    @property
    def max_batch_size(self) -> int:
        return self.core.max_batch_size

    @property
    def max_seq_len(self) -> int:
        return self.core.max_seq_len


def student_model(teacher: FishOmniModel, backbone: StudentBackbone) -> FishOmniModel:
    """同一份 config、audio decoder 与 tokenizer，backbone 换成学生的。"""
    return FishOmniModel(teacher.config, backbone, teacher.audio_decoder, teacher.tokenizer).eval()

"""load_teacher 的外部行为。

小号假 checkpoint 有两种：V1（全量 int4，attention / linear attention 也是 int4）和 V2（experts-only int4）。
加载后的 backbone 与"同样权重解成稠密后装进 fish-speech 原版 backbone"逐值一致；稠密投影加载后是普通 nn.Linear；
缺键、多键、重复、形状 / dtype / 不变式不对，与 config 对不上，都要报错；
加载是逐分片、逐张量读的，同时存活的 checkpoint 张量个数有上限。
"""

import weakref

import pytest
import safetensors.torch as safetensors_torch
import torch
from fish_speech.models.text2semantic.fish_omni import model as fish_model
from torch import nn

import teacher.load as teacher_load
from teacher.int4 import Int4MoEExperts
from teacher.load import CheckpointError, load_teacher, read_quant_spec
from teacher.tests.fake_checkpoint import (
    DENSE_TARGETS,
    VOCAB,
    build_fake_checkpoint,
    dense_backbone,
    tiny_config,
    write_checkpoint,
)

L = "model.language_model.layers"
EMBED = "model.language_model.embed_tokens.weight"
TOWER_KEY = "audio_decoder.codebook_embeddings.weight"


def _ids():
    return torch.randint(0, VOCAB, (2, 7), generator=torch.Generator().manual_seed(5))


@pytest.mark.parametrize("variant", ["v1", "v2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_teacher_backbone_equals_dense_backbone_built_from_same_weights(tmp_path, variant, dtype):
    fake = build_fake_checkpoint(seed=3, dtype=dtype, variant=variant)
    write_checkpoint(tmp_path, fake.tensors, fake.config)
    model = load_teacher(tmp_path, device="cpu", dtype=dtype)
    layers = model.backbone.model.layers

    # 稠密投影都是普通 nn.Linear、没有 int4 buffer；V1 的 attention 在加载时已解包成同样的稠密值
    for layer_index, name in ((1, "self_attn.q_proj"), (0, "linear_attn.in_proj_qkv")):
        proj = layers[layer_index].get_submodule(name)
        assert type(proj) is nn.Linear
        assert dict(proj.named_buffers()) == {}
        assert proj.weight.dtype == dtype
        assert torch.equal(proj.weight, fake.dense[f"{L}.{layer_index}.{name}.weight"].to(dtype))
    assert isinstance(layers[0].mlp.experts, Int4MoEExperts)
    assert type(layers[0].mlp.shared_expert.gate_proj) is nn.Linear

    dense = dense_backbone(fake.dense, dtype)
    ids = _ids()
    with torch.inference_mode():
        got = model.backbone(ids)
        want = dense(ids)
    assert torch.isfinite(got).all() and got.abs().sum() > 0
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("variant", ["v1", "v2"])
def test_sharded_checkpoint_with_index_loads_like_single_file(tmp_path, variant):
    fake = build_fake_checkpoint(seed=4, dtype=torch.float32, variant=variant)
    keys = sorted(fake.tensors)
    write_checkpoint(tmp_path, fake.tensors, fake.config, shards=[keys[0::3], keys[1::3], keys[2::3]])
    model = load_teacher(tmp_path, device="cpu", dtype=torch.float32)
    dense = dense_backbone(fake.dense, torch.float32)
    ids = _ids()
    with torch.inference_mode():
        torch.testing.assert_close(model.backbone(ids), dense(ids))


def test_key_present_in_two_shards_is_rejected(tmp_path):
    fake = build_fake_checkpoint(seed=5, dtype=torch.float32)
    keys = sorted(fake.tensors)
    backbone_key = next(k for k in keys if k.startswith("model.language_model."))
    half = len(keys) // 2
    shards = [keys[:half], keys[half:] + [backbone_key]]
    write_checkpoint(tmp_path, fake.tensors, fake.config, shards=shards)
    with pytest.raises(CheckpointError, match="appears twice"):
        load_teacher(tmp_path, device="cpu", dtype=torch.float32)


def test_dense_pieces_split_across_shards_still_unpack_once(tmp_path):
    """qweight 与 scales 分在不同分片时，先到的那块等着另一块，然后解包一次，结果不变。"""
    fake = build_fake_checkpoint(seed=10, dtype=torch.float32, variant="v1")
    keys = sorted(fake.tensors)
    shards = [keys[0::2], keys[1::2]]  # 交错分片：同一投影的 qweight / scales 几乎都分在两片
    write_checkpoint(tmp_path, fake.tensors, fake.config, shards=shards)
    model = load_teacher(tmp_path, device="cpu", dtype=torch.float32)
    dense = dense_backbone(fake.dense, torch.float32)
    ids = _ids()
    with torch.inference_mode():
        torch.testing.assert_close(model.backbone(ids), dense(ids))


def _tensor_cases():
    """(名字, 适用的变体, 改动)：变体 'both' 表示两种 checkpoint 都要报错。"""
    return [
        ("plain norm dropped", "both", lambda t: t.pop(f"{L}.0.input_layernorm.weight")),
        ("plain norm wrong shape", "both", lambda t: t.update({f"{L}.0.input_layernorm.weight": torch.zeros(128, dtype=torch.bfloat16)})),
        ("embedding stored as fp32", "both", lambda t: t.update({EMBED: t[EMBED].float()})),
        ("expert scales dropped", "both", lambda t: t.pop(f"{L}.0.mlp.experts.3.up_proj.scales")),
        ("expert one gate qweight dropped", "both", lambda t: t.pop(f"{L}.1.mlp.experts.5.gate_proj.qweight")),
        ("expert scales stored as fp32", "both", lambda t: t.update({f"{L}.2.mlp.experts.2.down_proj.scales": t[f"{L}.2.mlp.experts.2.down_proj.scales"].float()})),
        ("expert qweight stored as int64", "both", lambda t: t.update({f"{L}.2.mlp.experts.1.gate_proj.qweight": t[f"{L}.2.mlp.experts.1.gate_proj.qweight"].to(torch.int64)})),
        ("expert qzeros added", "both", lambda t: t.update({f"{L}.0.mlp.experts.0.gate_proj.qzeros": torch.zeros(2, 32, dtype=torch.int32)})),
        ("shared expert quantized", "both", lambda t: t.update({f"{L}.0.mlp.shared_expert.gate_proj.qweight": torch.zeros(16, 256, dtype=torch.int32)})),
        ("tower tensor dropped", "both", lambda t: t.pop(TOWER_KEY)),
        ("unknown key", "both", lambda t: t.update({f"{L}.0.mystery.weight": torch.zeros(3, dtype=torch.bfloat16)})),
        ("qzeros dropped", "v1", lambda t: t.pop(f"{L}.1.self_attn.k_proj.qzeros")),
        ("g_idx dropped", "v1", lambda t: t.pop(f"{L}.3.self_attn.o_proj.g_idx")),
        ("zero points not 8", "v1", lambda t: t.update({f"{L}.1.self_attn.q_proj.qzeros": torch.zeros_like(t[f"{L}.1.self_attn.q_proj.qzeros"])})),
        ("g_idx permuted", "v1", lambda t: t.update({f"{L}.0.linear_attn.out_proj.g_idx": t[f"{L}.0.linear_attn.out_proj.g_idx"].flip(0)})),
        ("scales of a dense projection dropped", "v1", lambda t: t.pop(f"{L}.1.self_attn.q_proj.scales")),
        ("attention qweight dropped, config still quantizes it", "v1", lambda t: t.pop(f"{L}.1.self_attn.q_proj.qweight")),
        ("attention weight beside its qweight", "v1", lambda t: t.update({f"{L}.1.self_attn.q_proj.weight": torch.zeros(512, 256, dtype=torch.bfloat16)})),
        ("attention qweight added, config says experts-only", "v2", lambda t: t.update({f"{L}.1.self_attn.q_proj.qweight": torch.zeros(32, 512, dtype=torch.int32)})),
        ("attention weight dropped", "v2", lambda t: t.pop(f"{L}.1.self_attn.q_proj.weight")),
    ]


def _expanded_tensor_cases():
    cases = []
    for name, which, mutate in _tensor_cases():
        for variant in (("v1", "v2") if which == "both" else (which,)):
            cases.append(pytest.param(variant, mutate, id=f"{variant}-{name}"))
    return cases


@pytest.mark.parametrize("variant,mutate", _expanded_tensor_cases())
def test_checkpoint_with_wrong_tensors_is_rejected(tmp_path, variant, mutate):
    fake = build_fake_checkpoint(seed=6, dtype=torch.float32, variant=variant)
    tensors = dict(fake.tensors)
    mutate(tensors)
    write_checkpoint(tmp_path, tensors, fake.config)
    with pytest.raises(ValueError):
        load_teacher(tmp_path, device="cpu", dtype=torch.float32)


def _config_cases():
    return [
        ("v1 weights, experts-only config", "v1", "v2", None),
        ("v2 weights, full int4 config", "v2", "v1", None),
        ("no quantization_config", "v1", "v1", lambda c: c.pop("quantization_config")),
        ("experts not int4", "v1", "v1", lambda c: c["quantization_config"]["experts"].update(bits=8)),
        ("dense target outside attention", "v1", "v1", lambda c: c["quantization_config"]["dense"]["targets"].append("mlp.shared_expert.gate_proj")),
    ]


@pytest.mark.parametrize("weights,config_variant,mutate", [pytest.param(w, c, m, id=i) for i, w, c, m in _config_cases()])
def test_config_disagreeing_with_weights_is_rejected(tmp_path, weights, config_variant, mutate):
    fake = build_fake_checkpoint(seed=7, dtype=torch.float32, variant=weights)
    config = tiny_config(config_variant)
    if mutate is not None:
        mutate(config)
    write_checkpoint(tmp_path, fake.tensors, config)
    with pytest.raises(ValueError):
        load_teacher(tmp_path, device="cpu", dtype=torch.float32)


def test_quant_spec_lists_attention_targets_only_for_v1():
    assert read_quant_spec(tiny_config("v1")).dense_targets == frozenset(DENSE_TARGETS)
    assert read_quant_spec(tiny_config("v2")).dense_targets == frozenset()


class _ReadMeter:
    """数加载器从 checkpoint 读出、仍然存活的张量：个数峰值与读取次数。"""

    def __init__(self):
        self.alive = self.peak = self.reads = 0

    def track(self, tensor):
        self.reads += 1
        self.alive += 1
        self.peak = max(self.peak, self.alive)
        weakref.finalize(tensor, self._released)

    def _released(self):
        self.alive -= 1


class _MeteredReader:
    def __init__(self, handle, meter):
        self._handle = handle
        self._meter = meter

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self._handle.__exit__(*exc)

    def keys(self):
        return self._handle.keys()

    def get_tensor(self, key):
        tensor = self._handle.get_tensor(key)
        self._meter.track(tensor)
        return tensor


def _meter_checkpoint_reads(monkeypatch):
    """把加载器用的 safe_open 包一层计数；整文件读取直接报错。"""
    meter = _ReadMeter()
    real_safe_open = fish_model.safe_open

    def metered_safe_open(*args, **kwargs):
        return _MeteredReader(real_safe_open(*args, **kwargs), meter)

    def refuse(*args, **kwargs):
        raise AssertionError("the loader must stream tensors, not read whole files")

    monkeypatch.setattr(fish_model, "safe_open", metered_safe_open)
    monkeypatch.setattr(teacher_load, "safe_open", metered_safe_open)
    monkeypatch.setattr(safetensors_torch, "load_file", refuse)
    monkeypatch.setattr(safetensors_torch, "load", refuse)
    return meter


def test_loader_streams_one_tensor_at_a_time(tmp_path, monkeypatch):
    """加载不把整份权重同时留在主机内存里：逐分片、逐张量读，同时存活的 checkpoint 张量不超过 3 个。

    若改成整片或整份读进来，这里的峰值会是几十个，测试变红。
    """
    fake = build_fake_checkpoint(seed=9, dtype=torch.float32, variant="v1")
    keys = sorted(fake.tensors)
    size = -(-len(keys) // 4)
    shards = [keys[i : i + size] for i in range(0, len(keys), size)]  # 4 个连续分片
    assert len(shards) == 4 and size > 3, "fixture must have several tensors per shard"
    write_checkpoint(tmp_path, fake.tensors, fake.config, shards=shards)
    meter = _meter_checkpoint_reads(monkeypatch)

    load_teacher(tmp_path, device="cpu", dtype=torch.float32)

    assert meter.reads == len(fake.tensors), "every checkpoint tensor is read exactly once"
    assert meter.peak <= 3, f"{meter.peak} checkpoint tensors alive at once; the loader should hold at most 3"


def test_an_offloaded_load_gives_the_same_extraction_targets(tmp_path):
    """offload=True keeps lm_head, the token embeddings and the tower's layers on the CPU; on this CPU-only
    test every part is on the CPU anyway, so what is checked is that the offload path loads every weight
    and that teacher-forced targets (codebooks=False, one sample and batched) come out identical."""
    from teacher.teacher_forced import forward_targets, forward_targets_batch

    fake = build_fake_checkpoint(seed=3, dtype=torch.float32, variant="v2")
    write_checkpoint(tmp_path, fake.tensors, fake.config)
    full = load_teacher(tmp_path, device="cpu", dtype=torch.float32)
    lean = load_teacher(tmp_path, device="cpu", dtype=torch.float32, offload=True)
    for (name, a), (_, b) in zip(full.state_dict().items(), lean.state_dict().items()):
        assert torch.equal(a, b), name
    config = full.config
    n = config.audio_decoder.num_codebooks
    g = torch.Generator().manual_seed(7)
    items = []
    for prompt_rows, frames in ((5, 4), (3, 6)):
        prompt = torch.zeros(prompt_rows, 1 + n, dtype=torch.long)
        prompt[:, 0] = torch.randint(0, VOCAB, (prompt_rows,), generator=g)
        codes = torch.randint(0, config.audio_decoder.vocab_size, (n, frames), generator=g)
        items.append((prompt, codes))
    for prompt, codes in items:
        want = forward_targets(full, prompt, codes, codebooks=False)
        got = forward_targets(lean, prompt, codes, codebooks=False)
        assert torch.equal(want.main_logits, got.main_logits)
        assert torch.equal(want.hidden, got.hidden)
    for want, got in zip(forward_targets_batch(full, items, max_samples=2), forward_targets_batch(lean, items, max_samples=2)):
        assert torch.equal(want.main_logits, got.main_logits)
        assert torch.equal(want.hidden, got.hidden)

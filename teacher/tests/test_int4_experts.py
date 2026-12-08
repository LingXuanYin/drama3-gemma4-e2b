"""Int4MoEExperts 与 fish-speech 原版 MoEExperts 的外部行为一致。

原版的稠密权重 = 裁判解包的结果；gathered / grouped 两条路径都测（显式调用，也走 forward 的分派）。
另外守住 decode 路径可进 CUDA graph：gathered 路径全程不把张量拿回 host，也不做按数据定形状的运算
（CPU 上用守卫检查，真正的捕获在 GPU 上）。
"""

import contextlib

import pytest
import torch
from fish_speech.models.text2semantic.fish_omni.moe import GATHERED_EXPERT_MAX_ROWS, MoEExperts

from teacher.int4 import Int4MoEExperts
from teacher.tests.referee import dense_reference, random_packed

DTYPES = [torch.float32, torch.bfloat16]
E = 8  # experts
H = 256  # hidden; K of gate/up is H (2 groups)
I = 384  # moe intermediate (3 groups); 与 H 故意不等，w2 的两个维度写反时形状对不上，测试会变红
# 把数据拿回 Python 的张量方法（CUDA graph 捕获时都不允许）
HOST_SYNC_METHODS = ("item", "tolist", "numpy", "cpu", "__bool__", "__int__", "__float__", "__index__")
# 输出形状由数据决定、因而会同步的运算（张量方法和 torch 顶层函数都守）
DATA_DEPENDENT_OPS = ("nonzero", "argwhere", "unique", "unique_consecutive", "masked_select", "bincount")


def make_packed_experts(seed):
    """Per expert: gate [I, H], up [I, H], down [H, I] as (q, qweight, scales) triples."""
    experts = []
    for e in range(E):
        base = seed * 1000 + 3 * e
        experts.append(
            (
                random_packed(I, H, seed=base),
                random_packed(I, H, seed=base + 1),
                random_packed(H, I, seed=base + 2),
            )
        )
    return experts


def fish_speech_reference(experts, dtype):
    """fish-speech 原版 MoEExperts，稠密权重取自裁判解包。"""
    ref = MoEExperts(E, H, I, fp8=False, dtype=dtype)
    with torch.no_grad():
        for e, (gate, up, down) in enumerate(experts):
            ref.w13_weight[e].copy_(
                torch.cat([dense_reference(gate[1], gate[2], dtype), dense_reference(up[1], up[2], dtype)], dim=0)
            )
            ref.w2_weight[e].copy_(dense_reference(down[1], down[2], dtype))
    return ref.eval()


def int4_experts(experts):
    layer = Int4MoEExperts(E, H, I)
    with torch.no_grad():
        for e, (gate, up, down) in enumerate(experts):
            layer.w13_qweight[e].copy_(torch.cat([gate[1], up[1]], dim=1))  # [H/8, 2I]
            layer.w13_scales[e].copy_(torch.cat([gate[2], up[2]], dim=1))  # [H/128, 2I]
            layer.w2_qweight[e].copy_(down[1])  # [I/8, H]
            layer.w2_scales[e].copy_(down[2])  # [I/128, H]
    return layer


def routing(tokens, top_k, dtype, seed=11):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, H, generator=g).to(dtype)
    probs = torch.softmax(torch.randn(tokens, E, generator=g), dim=-1)
    weights, ids = probs.topk(top_k, dim=-1)
    weights = (weights / weights.sum(-1, keepdim=True)).to(dtype)
    return x, ids, weights


def _refuse(label):
    def _refused(*args, **kwargs):
        raise AssertionError(f"{label} would pull data to the host, or size an output by data, in the decode path")

    return _refused


def _refuse_mask_index(original, label):
    def guarded(self, index, *rest):
        items = index if isinstance(index, tuple) else (index,)
        if any(isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8) for i in items):
            raise AssertionError(f"{label} with a boolean mask calls nonzero (a host sync) in the decode path")
        return original(self, index, *rest)

    return guarded


def _refuse_single_arg_where(original):
    def guarded(*args, **kwargs):
        if len(args) == 1 and not kwargs:
            raise AssertionError("torch.where(condition) is nonzero (a host sync) in the decode path")
        return original(*args, **kwargs)

    return guarded


@contextlib.contextmanager
def host_sync_refused(monkeypatch):
    """守卫：上下文里出现会把数据拿回 host、或按数据定输出形状的调用，直接报错。

    覆盖：张量的标量 / 列表 / numpy 转换；nonzero、unique、masked_select 等（张量方法与 torch 顶层函数）；
    单参数的 torch.where；布尔掩码的读和写（x[mask]、x[mask] = v，内部都是 nonzero）。
    """
    with monkeypatch.context() as patch:
        for name in HOST_SYNC_METHODS:
            patch.setattr(torch.Tensor, name, _refuse(f"Tensor.{name}"))
        for name in DATA_DEPENDENT_OPS:
            patch.setattr(torch.Tensor, name, _refuse(f"Tensor.{name}"))
            patch.setattr(torch, name, _refuse(f"torch.{name}"))
        patch.setattr(torch, "where", _refuse_single_arg_where(torch.where))
        patch.setattr(torch.Tensor, "__getitem__", _refuse_mask_index(torch.Tensor.__getitem__, "Tensor.__getitem__"))
        patch.setattr(torch.Tensor, "__setitem__", _refuse_mask_index(torch.Tensor.__setitem__, "Tensor.__setitem__"))
        yield


@pytest.mark.parametrize(
    "op",
    ["torch.nonzero", "torch.unique", "torch.masked_select", "torch.where(cond)", "bool-mask read", "bool-mask write"],
)
def test_guard_refuses_each_kind_of_host_sync(op, monkeypatch):
    """守卫自己的覆盖：这几种写法插进 decode 路径都必须变红，所以守卫里它们都要直接报错。"""
    x = torch.arange(6)
    cases = {
        "torch.nonzero": lambda: torch.nonzero(x),
        "torch.unique": lambda: torch.unique(x),
        "torch.masked_select": lambda: torch.masked_select(x, x > 2),
        "torch.where(cond)": lambda: torch.where(x > 2),
        "bool-mask read": lambda: x[x > 2],
        "bool-mask write": lambda: x.__setitem__(x > 2, 0),
    }
    with host_sync_refused(monkeypatch):
        with pytest.raises(AssertionError):
            cases[op]()


@pytest.mark.parametrize("dtype", DTYPES)
# 4 tokens x top-2 = 8 (token, expert) 对，走 gathered；40 x top-4 = 160 对，走 grouped
@pytest.mark.parametrize("tokens,top_k", [(4, 2), (40, 4)])
@pytest.mark.parametrize("method", ["forward", "forward_gathered", "forward_grouped"])
def test_int4_experts_match_fish_speech_moe(dtype, tokens, top_k, method):
    experts = make_packed_experts(seed=7)
    ref = fish_speech_reference(experts, dtype)
    layer = int4_experts(experts)
    x, ids, weights = routing(tokens, top_k, dtype)

    expected = getattr(ref, method)(x, ids, weights)
    got = getattr(layer, method)(x, ids, weights)

    assert got.shape == (tokens, H)
    assert got.dtype == dtype
    assert torch.isfinite(got).all()
    assert got.abs().sum() > 0
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_path_takes_gathered_route_and_never_syncs_the_host(dtype, monkeypatch):
    """decode 的 (token, expert) 对数 <= 64：走 forward_gathered，且整条路径不把张量拿回 host，可进 CUDA graph。"""
    experts = make_packed_experts(seed=9)
    ref = fish_speech_reference(experts, dtype)
    layer = int4_experts(experts)
    x, ids, weights = routing(8, 8, dtype, seed=13)  # 8 x top-8 = 64 对，正好到上限
    assert ids.numel() <= GATHERED_EXPERT_MAX_ROWS
    expected = ref.forward(x, ids, weights)  # 参照在守卫之外算

    taken = []
    gathered = layer.forward_gathered

    def spy(*args, **kwargs):
        taken.append("gathered")
        return gathered(*args, **kwargs)

    monkeypatch.setattr(layer, "forward_gathered", spy)
    with host_sync_refused(monkeypatch):
        got = layer.forward(x, ids, weights)

    assert taken == ["gathered"]
    torch.testing.assert_close(got, expected)


def test_unselected_experts_are_never_read():
    """没被选中的专家的数据（这里全填 NaN）不影响输出：只解包被选中的专家。"""
    experts = make_packed_experts(seed=8)
    ref = fish_speech_reference(experts, torch.float32)
    layer = int4_experts(experts)
    x, ids, weights = routing(6, 2, torch.float32, seed=12)
    selected = set(ids.unique().tolist())
    poisoned = [e for e in range(E) if e not in selected]
    assert poisoned, "routing must leave at least one expert unselected"
    with torch.no_grad():
        for e in poisoned:
            layer.w13_scales[e] = float("nan")
            layer.w2_scales[e] = float("nan")
    got = layer.forward(x, ids, weights)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref.forward(x, ids, weights))

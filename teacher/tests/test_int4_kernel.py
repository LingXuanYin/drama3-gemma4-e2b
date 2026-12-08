"""int4_moe_forward（融合 Triton kernel）对照参考路径：每个被选中的专家 unpack_int4 成稠密 bf16，再用 F.linear 算。

参考与 MoEExperts.forward 的语义相同，中间结果同样在 bf16 处舍入。输入的 int4 权重由裁判 referee.pack_gptq 打包，
不是 teacher.int4 的代码，所以 kernel 的解包要和独立的打包对得上。

GPU 测试需要 D3_TEST_GPU=1 与 CUDA_VISIBLE_DEVICES=<A100 的 UUID>，没有 CUDA 或 triton 时整组 skip：
    D3_TEST_GPU=1 CUDA_VISIBLE_DEVICES=GPU-00000000-0000-0000-0000-000000000100 pytest teacher/tests/test_int4_kernel.py

容差依据（见 assert_kernel_close）：kernel 与参考在同样的 bf16 舍入点舍入，但 fp32 累加顺序不同（tl.dot 分块 vs cuBLAS），
个别元素会在某一级上差一个 bf16 ulp，再经 down 与 top-k 求和传播。真实尺寸下输出可到 100 以上，一个 ulp 就是 0.25~0.5，
而输出里大项相消后接近 0 的元素，绝对误差来自大项的舍入，逐元素相对误差没有意义，所以容差按输出的全局尺度定。
nibble 顺序、scale 组、topk 权重这类改坏了的 kernel，误差是输出尺度的量级，远超容差（变异实验见交付说明）。
"""

import pytest
import torch
import torch.nn.functional as F
from fish_speech.models.text2semantic.fish_omni.fp8_moe import moe_align

from teacher.int4 import Int4MoEExperts, unpack_int4
from teacher.int4_kernel import TRITON_AVAILABLE, int4_moe_forward, kernel_config
from teacher.tests.referee import random_packed
from teacher.tests.test_int4_experts import host_sync_refused

CUDA_OK = torch.cuda.is_available() and TRITON_AVAILABLE
needs_gpu = pytest.mark.skipif(
    not CUDA_OK, reason="needs a CUDA device and triton (D3_TEST_GPU=1, CUDA_VISIBLE_DEVICES=<UUID>)"
)

# 容差：|got - expected| <= REL * max|expected|。bf16 一步舍入的相对误差约 2^-8，这里放宽到 2^-6（4 倍）。
# 实测（真实尺寸）：N=8 时最大误差 0.25、max|expected| 为 97.5；N=1024 时 0.5、172。两者都约 2^-8.5 * max|expected|，
# 即一个 ulp 左右；REL 给出的界是 2^-6 * max|expected|，N=8 和 N=1024 的余量约 5 倍（界 1.52、2.69）。
# 16384 对的余量只有约 2.5 倍：bench 里 old 与 kernel 的最大差是 1.0（一个 ulp，量级 128~256），max|old| 为 160，界为 2.5。
REL = 2**-6

SMALL = dict(num_experts=8, hidden=256, inter=384)  # I 与 H 不相等：w2 维度写反时形状对不上，测试会变红
MEDIUM = dict(num_experts=64, hidden=256, inter=384)  # 稀疏路由：top_k=8 只占 64 个专家中的 8 个（SMALL 的 8 个全选）
REAL = dict(num_experts=256, hidden=2048, inter=512)  # 真实尺寸


def make_experts(num_experts, hidden, inter, seed, device="cuda"):
    """随机 int4 专家（referee 打包），布局同 teacher.int4.Int4MoEExperts 的 buffer：w13 列 [:I] 为 gate、[I:] 为 up。"""
    w13_q, w13_s, w2_q, w2_s = [], [], [], []
    for e in range(num_experts):
        base = seed * 100_000 + 3 * e
        _, gate_q, gate_s = random_packed(inter, hidden, seed=base, device=device)
        _, up_q, up_s = random_packed(inter, hidden, seed=base + 1, device=device)
        _, down_q, down_s = random_packed(hidden, inter, seed=base + 2, device=device)
        w13_q.append(torch.cat([gate_q, up_q], dim=1))
        w13_s.append(torch.cat([gate_s, up_s], dim=1))
        w2_q.append(down_q)
        w2_s.append(down_s)
    return torch.stack(w13_q), torch.stack(w13_s), torch.stack(w2_q), torch.stack(w2_s)


def routing(tokens, hidden, top_k, num_experts, seed, pool=None, device="cuda"):
    """x [tokens, H] bf16，topk_ids 取自 pool（默认全部专家），topk_weights 归一化后为 bf16（非均匀，能查出权重错误）。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g).to(torch.bfloat16)
    pool = list(range(num_experts)) if pool is None else list(pool)
    probs = torch.softmax(torch.randn(tokens, len(pool), generator=g), dim=-1)
    weights, idx = probs.topk(top_k, dim=-1)
    ids = torch.tensor(pool)[idx]
    weights = (weights / weights.sum(-1, keepdim=True)).to(torch.bfloat16)
    return x.to(device), ids.to(device), weights.to(device)


def reference(x, topk_ids, topk_weights, w13_q, w13_s, w2_q, w2_s):
    """参考路径：对每个被选中的专家，unpack_int4 成稠密 bf16，再做矩阵乘；只解包被选中的专家（显存省）。"""
    tokens, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    out = torch.zeros(tokens * top_k, x.shape[1], dtype=torch.float32, device=x.device)
    for e in torch.unique(flat_ids).tolist():
        rows = (flat_ids == e).nonzero().squeeze(1)
        w13 = unpack_int4(w13_q[e], w13_s[e], torch.bfloat16)  # [2I, H]
        w2 = unpack_int4(w2_q[e], w2_s[e], torch.bfloat16)  # [H, I]
        gate, up = F.linear(x[rows // top_k], w13).chunk(2, dim=-1)
        down = F.linear(F.silu(gate) * up, w2)  # bf16
        out[rows] = down.float() * flat_w[rows, None]
    return out.view(tokens, top_k, -1).sum(dim=1).to(x.dtype)


def assert_kernel_close(got, expected):
    """|got - expected| <= REL * max|expected|。逐元素相对误差会在相消后接近 0 的元素上误报，见模块文档。"""
    assert got.shape == expected.shape, (tuple(got.shape), tuple(expected.shape))
    assert torch.isfinite(got).all()
    diff = (got.float() - expected.float()).abs().max().item()
    bound = REL * expected.float().abs().max().item()
    assert diff <= bound, f"max |got - expected| = {diff:.4g} > {REL} * max|expected| = {bound:.4g}"


@needs_gpu
@pytest.mark.parametrize("tokens", [1, 2, 8, 64, 129, 1024, 2048])  # 2048 tokens x 4 = 8192 对，走最大的配置
def test_kernel_matches_reference(tokens):
    experts = make_experts(seed=1, **SMALL)
    x, ids, weights = routing(tokens, SMALL["hidden"], top_k=4, num_experts=SMALL["num_experts"], seed=tokens)
    expected = reference(x, ids, weights, *experts)
    got = int4_moe_forward(x, ids, weights, *experts)
    assert got.dtype == torch.bfloat16
    assert_kernel_close(got, expected)


@needs_gpu
def test_one_expert_takes_every_token_and_others_are_empty():
    """所有 token 都选专家 0 和 1：同一个专家被很多 token 选中，其余 6 个专家没人选。"""
    experts = make_experts(seed=2, **SMALL)
    x, ids, weights = routing(
        64, SMALL["hidden"], top_k=2, num_experts=SMALL["num_experts"], seed=5, pool=[0, 1]
    )
    assert_kernel_close(int4_moe_forward(x, ids, weights, *experts), reference(x, ids, weights, *experts))


@needs_gpu
def test_unselected_experts_are_never_read():
    """没被选中的专家的 scale 全填 NaN：输出仍然有限且与参考一致，说明只读被选中的专家。"""
    experts = make_experts(seed=3, **SMALL)
    x, ids, weights = routing(6, SMALL["hidden"], top_k=2, num_experts=SMALL["num_experts"], seed=12)
    expected = reference(x, ids, weights, *experts)
    selected = set(torch.unique(ids).tolist())
    poisoned = [e for e in range(SMALL["num_experts"]) if e not in selected]
    assert poisoned, "routing must leave at least one expert unselected"
    w13_q, w13_s, w2_q, w2_s = experts
    for e in poisoned:
        w13_s[e] = float("nan")
        w2_s[e] = float("nan")
    got = int4_moe_forward(x, ids, weights, w13_q, w13_s, w2_q, w2_s)
    assert_kernel_close(got, expected)


@needs_gpu
@pytest.mark.parametrize("tokens", [8, 32, 128, 1024, 2048])  # 对数 64、256、1024、8192、16384：每个档都有一个真实尺寸用例
def test_real_size_matches_reference(tokens):
    """真实尺寸 H=2048、I=512、E=256，top_k=8。"""
    experts = make_experts(seed=4, **REAL)
    x, ids, weights = routing(tokens, REAL["hidden"], top_k=8, num_experts=REAL["num_experts"], seed=40 + tokens)
    expected = reference(x, ids, weights, *experts)
    assert_kernel_close(int4_moe_forward(x, ids, weights, *experts), expected)


@needs_gpu
def test_cuda_graph_capture_then_replay_with_new_inputs_and_routing():
    """捕获一次，之后只改输入（x、topk_ids、topk_weights 原地覆盖）重放：结果要跟着新输入走，包括路由变了的情况。"""
    experts = make_experts(seed=5, **SMALL)
    tokens, top_k = 8, 4
    x_static = torch.zeros(tokens, SMALL["hidden"], dtype=torch.bfloat16, device="cuda")
    ids_static = torch.zeros(tokens, top_k, dtype=torch.int64, device="cuda")
    w_static = torch.zeros(tokens, top_k, dtype=torch.bfloat16, device="cuda")

    def run():
        return int4_moe_forward(x_static, ids_static, w_static, *experts)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # 预热：Triton 在这里编译，捕获时不编译
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = run()

    for seed, pool in ((51, None), (52, None), (53, [2, 5, 7, 0, 3])):  # 第三组路由只用 5 个专家，1、4、6 空着
        x, ids, weights = routing(tokens, SMALL["hidden"], top_k, SMALL["num_experts"], seed=seed, pool=pool)
        x_static.copy_(x)
        ids_static.copy_(ids)
        w_static.copy_(weights)
        graph.replay()
        torch.cuda.synchronize()
        assert_kernel_close(out_static, reference(x, ids, weights, *experts))


@needs_gpu
def test_dispatch_sends_cuda_bf16_to_kernel_unless_disabled(monkeypatch):
    """Int4MoEExperts.forward：CUDA 上的 bf16 走 kernel；D3_INT4_KERNEL=0 或 fp32 输入走原路径。"""
    import teacher.int4 as int4_module

    calls = []
    real_kernel = int4_module.int4_moe_forward

    def spy(*args, **kwargs):
        calls.append(1)
        return real_kernel(*args, **kwargs)

    monkeypatch.setattr(int4_module, "int4_moe_forward", spy)
    w13_q, w13_s, w2_q, w2_s = make_experts(seed=6, **SMALL)
    layer = Int4MoEExperts(SMALL["num_experts"], SMALL["hidden"], SMALL["inter"], device="cuda")
    with torch.no_grad():
        layer.w13_qweight.copy_(w13_q)
        layer.w13_scales.copy_(w13_s)
        layer.w2_qweight.copy_(w2_q)
        layer.w2_scales.copy_(w2_s)
    x, ids, weights = routing(8, SMALL["hidden"], top_k=4, num_experts=SMALL["num_experts"], seed=7)
    expected = reference(x, ids, weights, w13_q, w13_s, w2_q, w2_s)

    monkeypatch.delenv("D3_INT4_KERNEL", raising=False)
    assert_kernel_close(layer.forward(x, ids, weights), expected)
    assert len(calls) == 1

    monkeypatch.setenv("D3_INT4_KERNEL", "0")
    assert_kernel_close(layer.forward(x, ids, weights), expected)
    assert len(calls) == 1  # 原路径，没有再调用 kernel

    monkeypatch.delenv("D3_INT4_KERNEL", raising=False)
    layer.forward(x.float(), ids, weights)  # fp32 激活不进 kernel
    assert len(calls) == 1


def test_cpu_inputs_never_reach_the_kernel(monkeypatch):
    """CPU 张量走原路径：kernel 不被调用（这条在 CPU 上就能跑）。"""
    import teacher.int4 as int4_module

    def forbidden(*args, **kwargs):
        raise AssertionError("kernel called for CPU inputs")

    monkeypatch.setattr(int4_module, "int4_moe_forward", forbidden)
    experts = make_experts(seed=8, device="cpu", **SMALL)
    layer = Int4MoEExperts(SMALL["num_experts"], SMALL["hidden"], SMALL["inter"])
    with torch.no_grad():
        layer.w13_qweight.copy_(experts[0])
        layer.w13_scales.copy_(experts[1])
        layer.w2_qweight.copy_(experts[2])
        layer.w2_scales.copy_(experts[3])
    x, ids, weights = routing(4, SMALL["hidden"], top_k=2, num_experts=SMALL["num_experts"], seed=9, device="cpu")
    out = layer.forward(x, ids, weights)
    assert torch.isfinite(out.float()).all()


@pytest.mark.skipif(not TRITON_AVAILABLE, reason="moe_align uses triton.cdiv")
@pytest.mark.parametrize(
    "tokens,top_k,pool",
    [
        (1, 8, None),
        (4, 8, None),
        (8, 8, None),
        (16, 8, None),
        (16, 8, list(range(8))),  # 最坏的 decode 集中：每个 token 都选同样的 8 个专家，每个专家 16 对 = 一个块
        (32, 8, list(range(8))),  # pairs = 256，块长 32：每个专家 32 对，仍是一个块
        (100, 2, [0, 1]),  # 两个专家吃掉全部对：每个专家 100 对，超过块长，占多个块（不在 decode 范围内）
    ],
)
def test_alignment_gives_each_expert_ceil_count_blocks(tokens, top_k, pool):
    """moe_align（kernel 的分组）：被选中的专家各占 ceil(对数 / BLOCK_M) 个块，每个块里只有它的对。
    每个专家的对数不超过 token 数；token 数不超过 BLOCK_M 时（decode 的 B <= 16 或 32），每个被选中的专家只占一个块，
    权重只读一次，与路由无关（集中路由的例子也在参数里）。token 数超过 BLOCK_M 时，对数多的专家占多个块，多读几次。"""
    num_experts = 256
    _, ids, _ = routing(tokens, 16, top_k, num_experts, seed=700 + tokens, pool=pool, device="cpu")
    flat = ids.reshape(-1)
    pairs = flat.numel()
    block_m = kernel_config(pairs)[0]
    sorted_ids, expert_ids, num_post_padded = moe_align(ids, num_experts, block_m)
    counts = torch.bincount(flat, minlength=num_experts)
    blocks_per_expert = [0] * num_experts
    for b in range(int(num_post_padded[0]) // block_m):
        rows = sorted_ids[b * block_m : (b + 1) * block_m].long()
        valid = rows[rows < pairs]
        assert valid.numel() > 0, "a block with no valid rows is inside the used range"
        e = int(expert_ids[b])
        assert bool((flat[valid] == e).all()), "a block mixes pairs of different experts"
        blocks_per_expert[e] += 1
    for e in range(num_experts):
        assert blocks_per_expert[e] == -(-int(counts[e]) // block_m), f"expert {e}: wrong block count"
    if int(counts.max()) <= block_m:
        assert max(blocks_per_expert) <= 1, "decode routing should read each selected expert's weights once"


@needs_gpu
@pytest.mark.parametrize("tokens", [1, 16, 32, 128, 2048])  # 8、128、256、1024、16384 对：kernel_config 的四个档都覆盖到
def test_kernel_path_has_no_host_sync(tokens, monkeypatch):
    """任意 N = tokens x 8 都不做 host 同步：守卫下（.item、.tolist、nonzero、布尔掩码、unique 等都拒绝）跑 kernel 路径。
    守卫外先预热一次（Triton 的首次编译），守卫里的调用才是稳态。"""
    experts = make_experts(seed=30, **MEDIUM)
    x, ids, weights = routing(tokens, MEDIUM["hidden"], top_k=8, num_experts=MEDIUM["num_experts"], seed=300 + tokens)
    int4_moe_forward(x, ids, weights, *experts)
    torch.cuda.synchronize()
    with host_sync_refused(monkeypatch):
        got = int4_moe_forward(x, ids, weights, *experts)
    torch.cuda.synchronize()
    assert_kernel_close(got, reference(x, ids, weights, *experts))


@needs_gpu
@pytest.mark.parametrize("batch", [1, 4, 8, 16, 32])  # 批量解码：N = 8B = 8、32、64、128（都进 CUDA graph），再加 B=32（256 对）
def test_cuda_graph_batch_decode_replay_equals_eager(batch):
    """每个 B 捕获一次，之后换三组输入重放：结果与 eager 逐位相同（同一组 kernel、同一输入，不应有任何差别），且与参考一致。"""
    experts = make_experts(seed=40 + batch, **MEDIUM)
    x_s = torch.zeros(batch, MEDIUM["hidden"], dtype=torch.bfloat16, device="cuda")
    ids_s = torch.zeros(batch, 8, dtype=torch.int64, device="cuda")
    w_s = torch.zeros(batch, 8, dtype=torch.bfloat16, device="cuda")

    def run():
        return int4_moe_forward(x_s, ids_s, w_s, *experts)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # 预热：编译放在捕获之外
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = run()

    for seed in (71, 72, 73):
        x, ids, weights = routing(batch, MEDIUM["hidden"], 8, MEDIUM["num_experts"], seed=seed)
        x_s.copy_(x)
        ids_s.copy_(ids)
        w_s.copy_(weights)
        graph.replay()
        torch.cuda.synchronize()
        replayed = out_static.clone()
        eager = run()
        torch.cuda.synchronize()
        assert torch.equal(replayed, eager), "CUDA graph replay differs from eager"
        assert_kernel_close(replayed, reference(x, ids, weights, *experts))


@needs_gpu
def test_compiled_kernels_all_use_tensor_core_mma():
    """kernel_config 的四个档（128、256、1024、16384 对）各跑一遍。编译出来的每个 kernel 变体的 PTX 都要含 mma.sync
    （tensor core），不能有逐对 GEMV 那种不走 tensor core 的版本。"""
    from teacher.int4_kernel import _down_kernel, _gate_up_kernel

    experts = make_experts(seed=50, **MEDIUM)
    for tokens in (16, 32, 128, 2048):
        x, ids, weights = routing(tokens, MEDIUM["hidden"], 8, MEDIUM["num_experts"], seed=500 + tokens)
        int4_moe_forward(x, ids, weights, *experts)
    torch.cuda.synchronize()
    variants = [
        compiled
        for kernel in (_gate_up_kernel, _down_kernel)
        for cache in kernel.device_caches.values()
        for compiled in cache[0].values()
    ]
    assert len(variants) >= 4, f"expected >= 4 compiled variants (2 configs x 2 kernels), found {len(variants)}"
    for compiled in variants:
        assert "mma.sync" in compiled.asm["ptx"], "a compiled kernel variant does not use tensor-core mma"

"""routed experts 的 int4 融合 Triton kernel（W4A16）：gate|up GEMM -> silu(gate) * up -> down GEMM -> 按 topk 权重求和。

语义与 fish-speech MoEExperts.forward 一致，bf16 舍入点也一致：gate、up、silu 的结果、silu*up、down 输出各在 bf16 处舍入，
topk 权重乘与按 token 求和在 fp32 里做。解包数值与 teacher/int4.py 的 unpack_int4 相同（fp32 里乘 scale，再转 bf16）。

出处：
  - 解包与 tile 循环：sglang 0.5.10.post1（清华镜像 wheel，sha256 a854a68b...）
    sglang/srt/layers/moe/fused_moe_triton/fused_moe_triton_kernels.py，fused_moe_kernel 的 use_int4_w4a16 分支：
    b = (b >> shifter) & 0xF；(b - zero_point) * scale 在 fp32 里算完再转 compute 类型；tl.dot 累加到 fp32。
    sglang 的布局是每字节两个 nibble；本文件的 int32 布局（第 k 个值在 qweight[k//8] 的第 4*(k%8) 位起）与之等价，
    见 sglang/srt/layers/quantization/moe_wna16.py 里 GPTQ 的字节视图（低 nibble 对应低 k）。
  - 调度骨架：fish-speech fish_omni/fp8_moe.py（D:/drama3_repo/.tmp/src/fish-speech，commit 0f8a12e）的 fp8_moe_forward
    （按专家分块、超出实际布局的块提前退出、不做 host 同步）。moe_align 直接 import 它，不复制。

打包约定同 teacher/int4.py：qweight int32 [E, K/8, N]，scales fp16 [E, K/128, N]，W = (nibble - 8) * scale。
w13 的 N 轴为 2I（列 [:I] 是 gate，[I:] 是 up）；w2 的 N 轴为 H。
"""

import torch
from torch import Tensor

from fish_speech.models.text2semantic.fish_omni.fp8_moe import moe_align

try:
    import triton
    import triton.language as tl
except ImportError:  # 没有 triton：TRITON_AVAILABLE 为 False，teacher.int4 走原路径
    triton = None

TRITON_AVAILABLE = triton is not None
GROUP = 128  # 量化组长（与 teacher.int4.GROUP 相同）；kernel 的 K 块就是一个量化组


def kernel_config(pairs: int) -> tuple[int, int, int]:
    """(BLOCK_M, BLOCK_N, num_warps)，按 (token, expert) 对数 pairs 选。只看形状：CUDA graph 捕获时选的与重放时一致。

    每个专家的对数不超过 token 数（一个 token 对同一个专家至多选一次）。所以 token 数不超过 BLOCK_M 时，每个被选中的专家
    恰好占一个块，权重只读一次，与路由无关；top_k=8 下即 pairs <= 256（B <= 32）。这个保证只到 256 对为止。

    取值来自真实尺寸上的扫描（(16|32|64, 128, 4|8)、(128, 64, 8) 各测一遍，eager 与 CUDA graph）：
    - pairs <= 128（B <= 16）：16 行。最快，且 token 数不超过 16。
    - 128 < pairs <= 256（B <= 32）：32 行。16 行在这里略快，但 token 数会超过 16，不符合上面的保证。
    - 256 < pairs <= 1024：16 行。平均每个专家 1 到 4 对，32 行的块多数是填充行，白算 MMA。
    - pairs > 1024：32 行。16384 对时 32 行（3.3 ms）快于 16 行（4.6）、64 行 x 8 warps（3.4）和 128x64（4.0）。
    64 行 x 4 warps 在所有规模下都慢 10 倍以上（14~55 ms），不用。
    tl.dot 在所有配置下都走 tensor core（mma），见 test_compiled_kernels_all_use_tensor_core_mma。
    """
    if pairs <= 256:
        return (16 if pairs <= 128 else 32), 128, 4
    if pairs <= 1024:
        return 16, 128, 4
    return 32, 128, 4


if triton is not None:

    @triton.jit
    def _int4_tile(q_ptr, s_ptr, expert, kk, col, stride_qe, stride_qk, stride_se, stride_sk, kb):
        """反量化 W 的一块：K 方向是 kk（一个量化组），N 方向是 col。返回 bf16 [BLOCK_K, BLOCK_N]。

        解包写法移植自 sglang fused_moe_kernel 的 int4 分支：取字 kk // 8，移位 (kk % 8) * 4，& 0xF；
        减 zero point 8；在 fp32 里乘 scale，再转 bf16。
        """
        packed = tl.load(q_ptr + expert * stride_qe + (kk[:, None] // 8) * stride_qk + col[None, :])
        nibble = (packed >> ((kk[:, None] % 8) * 4)) & 0xF
        scale = tl.load(s_ptr + expert * stride_se + kb * stride_sk + col).to(tl.float32)
        return ((nibble.to(tl.float32) - 8.0) * scale[None, :]).to(tl.bfloat16)

    @triton.jit
    def _gate_up_kernel(
        x_ptr,
        w13q_ptr,
        w13s_ptr,
        hidden_ptr,
        sorted_ids_ptr,
        expert_ids_ptr,
        num_post_padded_ptr,
        num_valid,
        hidden_size,
        inter,
        stride_xm,
        stride_qe,
        stride_qk,
        stride_se,
        stride_sk,
        stride_hm,
        TOP_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """hidden[pair, n] = silu(gate[pair, n]) * up[pair, n]，gate = x W_gate^T，up = x W_up^T（bf16 舍入点同参考）。"""
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(inter, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        if pid_m * BLOCK_M >= tl.load(num_post_padded_ptr):  # 超出实际布局的块直接退出
            return
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        pair = tl.load(sorted_ids_ptr + offs_m).to(tl.int64)
        pair_mask = pair < num_valid
        token = tl.where(pair_mask, pair // TOP_K, 0)  # 填充行不能越界读 x
        expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, hidden_size // BLOCK_K):
            kk = kb * BLOCK_K + offs_k
            a = tl.load(x_ptr + token[:, None] * stride_xm + kk[None, :], mask=pair_mask[:, None], other=0.0)
            w_gate = _int4_tile(w13q_ptr, w13s_ptr, expert, kk, offs_n, stride_qe, stride_qk, stride_se, stride_sk, kb)
            w_up = _int4_tile(
                w13q_ptr, w13s_ptr, expert, kk, inter + offs_n, stride_qe, stride_qk, stride_se, stride_sk, kb
            )
            acc_gate = tl.dot(a, w_gate, acc_gate)
            acc_up = tl.dot(a, w_up, acc_up)
        gate = acc_gate.to(tl.bfloat16).to(tl.float32)
        up = acc_up.to(tl.bfloat16).to(tl.float32)
        act = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
        out = (act * up).to(tl.bfloat16)
        tl.store(hidden_ptr + pair[:, None] * stride_hm + offs_n[None, :], out, mask=pair_mask[:, None])

    @triton.jit
    def _down_kernel(
        hidden_ptr,
        w2q_ptr,
        w2s_ptr,
        topk_w_ptr,
        out_ptr,
        sorted_ids_ptr,
        expert_ids_ptr,
        num_post_padded_ptr,
        num_valid,
        inter,
        hidden_size,
        stride_hm,
        stride_qe,
        stride_qk,
        stride_se,
        stride_sk,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """out[pair, n] = bf16(down_proj(hidden[pair]))[n] * topk_weight[pair]，结果为 fp32。"""
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(hidden_size, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        if pid_m * BLOCK_M >= tl.load(num_post_padded_ptr):
            return
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        pair = tl.load(sorted_ids_ptr + offs_m).to(tl.int64)
        pair_mask = pair < num_valid
        expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, inter // BLOCK_K):
            kk = kb * BLOCK_K + offs_k
            h = tl.load(hidden_ptr + pair[:, None] * stride_hm + kk[None, :], mask=pair_mask[:, None], other=0.0)
            w = _int4_tile(w2q_ptr, w2s_ptr, expert, kk, offs_n, stride_qe, stride_qk, stride_se, stride_sk, kb)
            acc = tl.dot(h, w, acc)
        down = acc.to(tl.bfloat16).to(tl.float32)
        weight = tl.load(topk_w_ptr + pair, mask=pair_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + pair[:, None] * stride_om + offs_n[None, :], down * weight[:, None], mask=pair_mask[:, None])


def int4_moe_forward(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    w13_qweight: Tensor,
    w13_scales: Tensor,
    w2_qweight: Tensor,
    w2_scales: Tensor,
    *,
    config: tuple[int, int, int] | None = None,
) -> Tensor:
    """x [N, H] bf16、topk_ids / topk_weights [N, k] -> 按 topk 权重求和的专家输出 [N, H]。

    对任意 N >= 1 正确。除了 Triton 的首次编译，全程不做 host 同步，形状只由输入形状决定，可进 CUDA graph。
    config = (BLOCK_M, BLOCK_N, num_warps) 只给调参用；默认按 kernel_config(N * k) 选。
    """
    if triton is None:
        raise RuntimeError("int4_moe_forward needs triton; check TRITON_AVAILABLE first")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"int4 kernel takes bf16 activations, got {x.dtype}")
    tokens, hidden_size = x.shape
    top_k = topk_ids.shape[-1]
    num_experts = w13_qweight.shape[0]
    inter = w13_qweight.shape[2] // 2
    if hidden_size % GROUP or inter % GROUP:
        raise ValueError(f"hidden {hidden_size} and intermediate {inter} must be divisible by {GROUP}")
    if tokens == 0:
        return torch.zeros_like(x)

    pairs = tokens * top_k
    block_m, block_n, num_warps = config or kernel_config(pairs)
    x = x.contiguous()
    flat_weights = topk_weights.reshape(-1).contiguous()
    # Triton 在当前设备上启动；层可能不在 cuda:0 上
    with torch.cuda.device(x.device):
        sorted_ids, expert_ids, num_post_padded = moe_align(topk_ids, num_experts, block_m)
        blocks = sorted_ids.numel() // block_m
        hidden = torch.empty((pairs, inter), dtype=x.dtype, device=x.device)
        _gate_up_kernel[(blocks * triton.cdiv(inter, block_n),)](
            x,
            w13_qweight,
            w13_scales,
            hidden,
            sorted_ids,
            expert_ids,
            num_post_padded,
            pairs,
            hidden_size,
            inter,
            x.stride(0),
            w13_qweight.stride(0),
            w13_qweight.stride(1),
            w13_scales.stride(0),
            w13_scales.stride(1),
            hidden.stride(0),
            TOP_K=top_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=GROUP,
            num_warps=num_warps,
            num_stages=1,  # 不做软件流水：3 级流水要把 int32 权重块整块放进 shared memory（A100 上 335872 B > 166912 B 上限）
        )
        out = torch.empty((pairs, hidden_size), dtype=torch.float32, device=x.device)
        _down_kernel[(blocks * triton.cdiv(hidden_size, block_n),)](
            hidden,
            w2_qweight,
            w2_scales,
            flat_weights,
            out,
            sorted_ids,
            expert_ids,
            num_post_padded,
            pairs,
            inter,
            hidden_size,
            hidden.stride(0),
            w2_qweight.stride(0),
            w2_qweight.stride(1),
            w2_scales.stride(0),
            w2_scales.stride(1),
            out.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=GROUP,
            num_warps=num_warps,
            num_stages=1,
        )
    return out.view(tokens, top_k, hidden_size).sum(dim=1).to(x.dtype)

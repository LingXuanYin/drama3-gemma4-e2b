"""裁判：quantize.py 的打包与解包逻辑，原样抄在这里。

本文件不 import teacher.int4，测试拿它当独立来源来对照被测代码。
约定：W[N, K]（N 输出通道，K 输入通道），qweight int32 [K/8, N]，
第 k 个值在 qweight[k//8, n] 的第 4*(k%8) 位起 4 bit，scales fp16 [K/128, N]，
W = (nibble - 8) * scales[k//128, n]。
"""

import torch

GROUP = 128


def pack_gptq(q):
    """q uint8/int64 [N, K] (0..15) -> qweight int32 [K/8, N]."""
    N, K = q.shape
    qt = q.t().contiguous().view(K // 8, 8, N).to(torch.int64)
    word = torch.zeros(K // 8, N, dtype=torch.int64, device=q.device)
    for j in range(8):
        word |= qt[:, j, :] << (4 * j)
    return (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def unpack_gptq(qweight):
    """qweight int32 [K/8, N] -> q uint8 [N, K] (0..15)."""
    K8, N = qweight.shape
    w = qweight.t().contiguous().to(torch.int64) & 0xFFFFFFFF
    q = torch.zeros(N, K8 * 8, dtype=torch.int64, device=qweight.device)
    for j in range(8):
        q[:, j::8] = (w >> (4 * j)) & 0xF
    return q.to(torch.uint8)


def dense_reference(qweight, scales, dtype):
    """qweight [K/8, N], scales fp16 [K/128, N] -> dense W [N, K] in dtype."""
    q = unpack_gptq(qweight).to(torch.float32)
    s = scales.t().to(torch.float32).repeat_interleave(GROUP, dim=1)
    return ((q - 8.0) * s).to(dtype)


PACKED_EIGHTS = -2004318072  # 0x88888888 as int32: every zero point is 8


def qzeros_for(k_in, n_out):
    """GPTQ sym zero points: qzeros int32 [K/128, N/8], all packed 8s."""
    return torch.full((k_in // GROUP, n_out // 8), PACKED_EIGHTS, dtype=torch.int32)


def g_idx_for(k_in):
    """g_idx int32 [K] = arange(K) // 128 (ascending groups, desc_act False)."""
    return torch.arange(k_in, dtype=torch.int32) // GROUP


def random_packed(n_out, k_in, seed, device="cpu"):
    """Random 4-bit codes and fp16 group scales on device; returns (q, qweight, scales)."""
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randint(0, 16, (n_out, k_in), generator=g, dtype=torch.int64, device=device)
    qweight = pack_gptq(q)
    scales = (torch.rand(k_in // GROUP, n_out, generator=g, device=device) * 0.04 + 0.002).to(torch.float16)
    return q, qweight, scales

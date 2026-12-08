"""int4 打包格式的解包，以及 routed experts 的 int4 层。

打包约定（权重 W[N, K]，N 输出通道、K 输入通道）：
  qweight  int32 [K/8, N]    第 k 个值在 qweight[k//8, n] 的第 4*(k%8) 位起 4 bit
  scales   fp16  [K/128, N]  W = (nibble - 8) * scales[k//128, n]

用法：
  - 稠密投影（attention / linear attention）：load.py 加载时 unpack_int4 一次，写进普通 nn.Linear，运行时不再解包；
  - routed experts：CUDA 上（bf16、triton 可用）forward 走融合 kernel（teacher/int4_kernel.py），直接读 int4，不解包。
    其余情况（CPU、D3_INT4_KERNEL=0）走原路径：Int4MoEExperts.expert_weights 每次 forward 只解包被选中的专家；
    decode 走的 forward_gathered 全程不把张量拿回 host（没有 .item() / .tolist() / nonzero，也没有按张量值分支），
    所以也能进 CUDA graph。
原路径和测试参考用的解包只有 unpack_int4 一个函数。
"""

import os

import torch
import torch.nn as nn

from fish_speech.models.text2semantic.fish_omni.moe import MoEExperts
from teacher.int4_kernel import TRITON_AVAILABLE, int4_moe_forward

GROUP = 128


def unpack_int4(qweight: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """qweight [..., K/8, N] int32, scales [..., K/128, N] fp16 -> dense W [..., N, K] in dtype.

    (nibble - 8) * scale 在 fp32 里算（这个积本身精确），只在最后转一次 dtype。
    全部是设备上的张量运算：形状只由 shape 决定，不看数值，没有 host 同步。
    """
    *lead, k8, n = qweight.shape
    k = k8 * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    nibbles = (qweight.transpose(-1, -2).unsqueeze(-1) >> shifts) & 0xF  # [..., N, K/8, 8]
    q = nibbles.reshape(*lead, n, k // GROUP, GROUP).to(torch.float32) - 8.0
    s = scales.transpose(-1, -2).to(torch.float32).unsqueeze(-1)  # [..., N, K/128, 1]
    return (q * s).reshape(*lead, n, k).to(dtype)


class Int4MoEExperts(MoEExperts):
    """MoEExperts 的 int4 版。forward 在 CUDA 上走融合 kernel（覆盖）；其余情况、以及 forward_gathered / forward_grouped
    原样继承，只替换取稠密权重的 expert_weights。

    buffer 布局（专家在前，输出通道 N 在最后；gate 与 up 拼在 N 上）：
      w13_qweight int32 [E, H/8, 2I]   列 [:I] 是 gate，[I:] 是 up
      w13_scales  fp16  [E, H/128, 2I]
      w2_qweight  int32 [E, I/8, H]
      w2_scales   fp16  [E, I/128, H]
    """

    def __init__(self, num_experts: int, hidden: int, intermediate: int, *, device=None) -> None:
        nn.Module.__init__(self)  # 不走 MoEExperts.__init__：那里会建稠密参数
        if hidden % GROUP or intermediate % GROUP:
            raise ValueError(
                f"int4 experts need hidden and intermediate divisible by {GROUP}; "
                f"got {hidden} and {intermediate}"
            )
        self.num_experts = num_experts
        self.hidden = hidden
        self.intermediate = intermediate
        self.fp8 = False  # MoEExperts.forward 据此不走 FP8 内核
        self.register_buffer(
            "w13_qweight",
            torch.empty(num_experts, hidden // 8, 2 * intermediate, dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "w13_scales",
            torch.empty(num_experts, hidden // GROUP, 2 * intermediate, dtype=torch.float16, device=device),
        )
        self.register_buffer(
            "w2_qweight",
            torch.empty(num_experts, intermediate // 8, hidden, dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "w2_scales",
            torch.empty(num_experts, intermediate // GROUP, hidden, dtype=torch.float16, device=device),
        )

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """CUDA 上、bf16 激活、triton 可用时走融合 kernel：不解包，decode 与 prefill 都走它，不做 host 同步。
        D3_INT4_KERNEL=0 强制走原路径（MoEExperts.forward，先把被选中的专家解包成 bf16）。"""
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and TRITON_AVAILABLE
            and os.environ.get("D3_INT4_KERNEL", "1") != "0"
        ):
            return int4_moe_forward(
                x, topk_ids, topk_weights, self.w13_qweight, self.w13_scales, self.w2_qweight, self.w2_scales
            )
        return super().forward(x, topk_ids, topk_weights)

    def expert_weights(self, index, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Gate-up [..., 2I, H] and down [..., H, I] of the experts index selects, in dtype.

        index 是张量（gathered 路径）或 Python int（grouped 路径）。这里不做任何 host 同步。
        """
        return (
            unpack_int4(self.w13_qweight[index], self.w13_scales[index], dtype),
            unpack_int4(self.w2_qweight[index], self.w2_scales[index], dtype),
        )

"""unpack_int4 的外部行为：和裁判解包出来的稠密矩阵逐元素一致（稠密投影加载时用，experts 的 forward 也用）。"""

import pytest
import torch

from teacher.int4 import unpack_int4
from teacher.tests.referee import dense_reference, random_packed

DTYPES = [torch.float32, torch.bfloat16]
K_IN = 1280  # 10 个 128 通道分组，满足 "8 个以上分组"
N_OUT = 48


@pytest.mark.parametrize("dtype", DTYPES)
def test_unpack_matches_referee_dense_matrix(dtype):
    _, qweight, scales = random_packed(N_OUT, K_IN, seed=1)
    got = unpack_int4(qweight, scales, dtype)
    assert got.shape == (N_OUT, K_IN)
    assert got.dtype == dtype
    assert torch.equal(got, dense_reference(qweight, scales, dtype))


def test_unpack_handles_leading_expert_axis():
    """专家在前的 [E, K/8, N] 也解得对：expert_weights 正是这样调用的。"""
    packs = [random_packed(N_OUT, K_IN, seed=s) for s in (2, 3)]
    qweight = torch.stack([p[1] for p in packs])
    scales = torch.stack([p[2] for p in packs])
    got = unpack_int4(qweight, scales, torch.bfloat16)
    assert got.shape == (2, N_OUT, K_IN)
    for e, (_, q, s) in enumerate(packs):
        assert torch.equal(got[e], dense_reference(q, s, torch.bfloat16))

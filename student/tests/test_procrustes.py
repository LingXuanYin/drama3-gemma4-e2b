"""旋转 + 全局缩放的初始化（--method procrustes）。"""

import torch

from student.init_projection import _Stats


def test_procrustes_recovers_a_scaled_rotation_into_a_wider_space_with_its_offset():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(500, 6, generator=gen, dtype=torch.float64) * torch.linspace(0.5, 2.0, 6, dtype=torch.float64) + 4.0
    rotation = torch.linalg.qr(torch.randn(10, 6, generator=gen, dtype=torch.float64)).Q  # 10×6，列正交
    offset = torch.randn(10, generator=gen, dtype=torch.float64) * 5
    y = x @ (3.0 * rotation).T + offset  # 缩放写反的话会解出 1/3
    stats = _Stats(6, {"y": 10})
    for start in range(0, len(x), 128):
        stats.add(x[start : start + 128], {"y": y[start : start + 128]})
    weight, bias = stats.procrustes("y")
    torch.testing.assert_close(weight, 3.0 * rotation, rtol=0, atol=1e-9)
    torch.testing.assert_close(bias, offset, rtol=0, atol=1e-8)


def test_the_scale_matches_the_target_spread_even_when_the_target_is_noisy():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(400, 5, generator=gen, dtype=torch.float64)
    rotation = torch.linalg.qr(torch.randn(8, 5, generator=gen, dtype=torch.float64)).Q
    y = x @ rotation.T + 2.0 * torch.randn(400, 8, generator=gen, dtype=torch.float64)  # 噪声比信号大
    stats = _Stats(5, {"y": 8})
    stats.add(x, {"y": y})
    weight, bias = stats.procrustes("y")
    mapped = x @ weight.T + bias

    def spread(m):
        return ((m - m.mean(0)) ** 2).sum()

    # 最小二乘缩放在有噪声时只会给出小得多的离散度
    torch.testing.assert_close(spread(mapped), spread(y), rtol=1e-9, atol=0)


def test_a_constant_target_gives_a_zero_weight_instead_of_nan():
    gen = torch.Generator().manual_seed(2)
    for _ in range(20):  # Σ|y|² − n·|ȳ|² 在舍入下可能略小于 0
        x = torch.randn(300, 4, generator=gen, dtype=torch.float64)
        y = (torch.randn(1, 6, generator=gen, dtype=torch.float64) * 10).repeat(300, 1)
        stats = _Stats(4, {"y": 6})
        stats.add(x, {"y": y})
        weight, bias = stats.procrustes("y")
        assert torch.isfinite(weight).all() and float(weight.abs().max()) < 1e-5
        torch.testing.assert_close(bias, y[0], rtol=0, atol=1e-4)

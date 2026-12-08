"""第 3 级（全量训练 decoder）：主权重优化器的外部行为，以及训练器和命令行的第 3 级。

优化器部分用合成张量（不装模型）；训练器和命令行部分用 load_model 装出来的学生（decoder 是 bf16，与 GPU 上一致）。
"""

import pytest
import torch
from torch import nn

from student.full_finetune import MasterWeightAdamW


def _bf16_param(value: float, shape=(1,)) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.full(shape, value, dtype=torch.bfloat16))


def test_an_update_far_below_the_bf16_spacing_still_moves_the_working_weight_over_many_steps():
    # bf16 在 1.0 附近的间距是 1/128：每步 1e-4 的更新，直接在 bf16 上做会被舍入掉
    direct = _bf16_param(1.0)
    direct_optimizer = torch.optim.AdamW([direct], lr=1e-4, weight_decay=0.0)
    work = _bf16_param(1.0)
    master = MasterWeightAdamW([work], lr=1e-4, weight_decay=0.0)
    for _ in range(100):
        direct.grad = torch.ones_like(direct)
        direct_optimizer.step()
        work.grad = torch.ones_like(work)
        master.step()
    assert direct.item() == 1.0  # 对照：直接在 bf16 上更新，一步都没动
    assert work.item() != 1.0  # 主权重累积了约 0.01，抄回后是 bf16 能表示的最近的值
    assert work.item() == torch.tensor(0.99, dtype=torch.float32).to(torch.bfloat16).item()


def test_the_block_size_does_not_change_the_working_weights():
    generator = torch.Generator().manual_seed(0)
    shapes = [(4, 3), (7,), (2, 9)]  # 块上限 5 时：第一个张量自成一块（12 > 5），后两个各一块
    starts = [torch.randn(shape, generator=generator).to(torch.bfloat16) for shape in shapes]
    grads = [[torch.randn(shape, generator=generator).to(torch.bfloat16) for shape in shapes] for _ in range(3)]

    def run(block_elements: int):
        params = [torch.nn.Parameter(start.clone()) for start in starts]
        optimizer = MasterWeightAdamW(params, lr=1e-2, weight_decay=0.1, block_elements=block_elements)
        for step_grads in grads:
            for param, grad in zip(params, step_grads):
                param.grad = grad.clone()
            optimizer.step(grad_scale=0.5)
        return [param.detach().clone() for param in params]

    small, whole = run(block_elements=5), run(block_elements=10**9)
    for got, want in zip(small, whole):
        assert torch.equal(got, want)


def test_a_working_weight_without_a_gradient_is_left_alone_and_the_others_move():
    still, moving = _bf16_param(0.5), _bf16_param(0.5)
    master = MasterWeightAdamW([still, moving], lr=1e-2, weight_decay=0.0)
    moving.grad = torch.ones_like(moving)
    master.step()
    assert still.item() == 0.5
    assert moving.item() != 0.5
    assert still.grad is None and moving.grad is None  # 步之后梯度都放掉了


def test_cpu_masters_for_cpu_weights_are_the_plain_path():
    """master_device equal to the working weights' device is the ordinary path (no fused optimizer)."""
    torch.manual_seed(0)
    a = [nn.Parameter(torch.randn(8, 4).bfloat16()) for _ in range(3)]
    b = [nn.Parameter(p.detach().clone()) for p in a]
    plain, cpu = MasterWeightAdamW(a, lr=1e-2, weight_decay=0.1), MasterWeightAdamW(b, lr=1e-2, weight_decay=0.1, master_device="cpu")
    for _ in range(3):
        for x, y in zip(a, b):
            x.grad = torch.ones_like(x)
            y.grad = torch.ones_like(y)
        plain.step(grad_scale=0.5)
        cpu.step(grad_scale=0.5)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_the_fused_cpu_adamw_used_for_offloaded_masters_matches_the_plain_one():
    torch.manual_seed(0)
    a = [nn.Parameter(torch.randn(1000)) for _ in range(2)]
    b = [nn.Parameter(p.detach().clone()) for p in a]
    plain = torch.optim.AdamW(a, lr=1e-3, weight_decay=0.01)
    fused = torch.optim.AdamW(b, lr=1e-3, weight_decay=0.01, fused=True)
    for step in range(5):
        for x, y in zip(a, b):
            grad = torch.randn(1000, generator=torch.Generator().manual_seed(step))
            x.grad, y.grad = grad.clone(), grad.clone()
        plain.step()
        fused.step()
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_offloaded_masters_update_card_weights_like_masters_kept_on_the_cpu():
    torch.manual_seed(0)
    host = [nn.Parameter(torch.randn(64, 32).bfloat16()) for _ in range(3)]
    card = [nn.Parameter(p.detach().clone().cuda()) for p in host]
    reference = MasterWeightAdamW(host, lr=1e-2, weight_decay=0.1, block_elements=2048)
    reference.blocks = [(g, m, torch.optim.AdamW(m, lr=1e-2, weight_decay=0.1, fused=True)) for g, m, _ in reference.blocks]
    offloaded = MasterWeightAdamW(card, lr=1e-2, weight_decay=0.1, block_elements=2048, master_device="cpu")
    assert all(m.device.type == "cpu" for _, masters, _ in offloaded.blocks for m in masters)
    for _ in range(3):
        for x, y in zip(host, card):
            grad = torch.randn(x.shape).bfloat16()
            x.grad, y.grad = grad.clone(), grad.cuda()
        reference.step(grad_scale=0.5)
        offloaded.step(grad_scale=0.5)
    for x, y in zip(host, card):
        assert y.device.type == "cuda" and y.dtype == torch.bfloat16
        assert torch.equal(x, y.cpu())


def test_batched_copies_match_per_tensor_copies_bit_for_bit_and_their_states_load_into_each_other():
    """_step_flat（成批拷贝）和 _step_tensors（逐个张量）：多块、多步、不同裁剪系数、有的权重没梯度、一块里混了 fp32 权重
    （退回逐个张量），工作权重、主权重和优化器状态逐位相同；state_dict 格式一样，可以互相装。"""
    def params():
        generator = torch.Generator().manual_seed(3)
        shapes = [(7, 5), (11,), (3, 3, 4), (13, 2), (6,), (5, 5)]
        out = [nn.Parameter(torch.randn(shape, generator=generator).to(torch.bfloat16)) for shape in shapes]
        out[4] = nn.Parameter(out[4].detach().float())  # 和别的 bf16 在同一块
        return out

    def grads(step, ps):
        generator = torch.Generator().manual_seed(100 + step)
        for k, p in enumerate(ps):
            p.grad = None if (k + step) % 5 == 0 else torch.randn(p.shape, generator=generator).to(p.dtype)

    a, b = params(), params()
    fa = MasterWeightAdamW(a, lr=1e-2, weight_decay=0.01, block_elements=40, master_device="cpu", flat=True)
    fb = MasterWeightAdamW(b, lr=1e-2, weight_decay=0.01, block_elements=40, master_device="cpu", flat=False)
    assert len(fa.blocks) >= 4
    for step in range(6):
        grads(step, a), grads(step, b)
        fa.set_lr(1e-2 / (step + 1)), fb.set_lr(1e-2 / (step + 1))
        fa.step(grad_scale=0.5 + 0.1 * step), fb.step(grad_scale=0.5 + 0.1 * step)
        assert all(p.grad is None for p in a)
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    sa, sb = fa.state_dict(), fb.state_dict()
    for x, y in zip(sa["blocks"], sb["blocks"]):
        assert all(torch.equal(m, n) for m, n in zip(x["masters"], y["masters"]))
        assert x["optimizer"]["state"].keys() == y["optimizer"]["state"].keys()
        for key in x["optimizer"]["state"]:
            for name, value in x["optimizer"]["state"][key].items():
                assert torch.equal(value, y["optimizer"]["state"][key][name])
    # 交换着装回去，再走两步，仍然逐位相同
    c, d = params(), params()
    fc = MasterWeightAdamW(c, lr=1e-2, weight_decay=0.01, block_elements=40, master_device="cpu", flat=True)
    fd = MasterWeightAdamW(d, lr=1e-2, weight_decay=0.01, block_elements=40, master_device="cpu", flat=False)
    import copy  # 同存盘再读：装回的状态不和原优化器共用张量

    fc.load_state_dict(copy.deepcopy(sb)), fd.load_state_dict(copy.deepcopy(sa))
    for step in range(6, 8):
        for ps, opt in ((a, fa), (c, fc), (d, fd)):
            grads(step, ps)
            opt.set_lr(1e-3)
            opt.step(grad_scale=0.9)
        for x, y, z in zip(a, c, d):
            assert torch.equal(x, y) and torch.equal(x, z)

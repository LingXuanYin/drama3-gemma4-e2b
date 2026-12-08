"""第 3 级：全量训练 Gemma decoder 的主权重优化器。

工作权重是模型里的 bf16：前向、反向都用它，梯度也是 bf16。更新在 fp32 主权重上做（bf16 上直接更新，学习率小时增量大多被舍入掉），
更新完抄回工作权重。fp32 主权重按顺序分块，每块一个优化器；每个优化步一块一块地把 bf16 梯度转成 fp32、更新、抄回，
全部梯度同时转成 fp32 装不下。CUDA 上内层优化器是 bitsandbytes 的 AdamW8bit（用到时才 import），CPU 上是 torch 的 AdamW。

master_device="cpu"（显存小的卡，L4）：工作权重和梯度还在卡上，fp32 主权重和优化器状态放主机内存，内层优化器是 torch 的
fused AdamW（CPU 版，状态 fp32，比 AdamW8bit 精确）。每块的 bf16 梯度拷到主机、更新、转回 bf16 拷回卡上。
省下的显存：主权重 4 字节/参数 + AdamW8bit 状态 2 字节/参数；代价是主机内存 12 字节/参数和每步一来一回的拷贝。
这一来一回按块成批做（_step_flat）：一块的梯度在卡上拼成一段，一次拷进锁页内存；更新完的主权重转 bf16 拼成一段，一次拷回卡上
再分给各个工作权重。拷贝在单独的 CUDA stream 上，和 CPU 上别的块的 AdamW 重叠（下一块的梯度先拷下来，上一块的权重边算边拷回）。
数值和逐个张量拷贝完全一样：bf16 字节原样搬运，fp32 和 bf16 之间的转换照旧在 CPU 上做。
"""

import os

import torch
from torch import Tensor, nn

BLOCK_ELEMENTS = 64 * 2**20  # 每块主权重的元素数上限（单个超过上限的张量自成一块）
DECODER_PREFIX = "core.decoder."  # backbone 里 Gemma decoder 的参数名前缀
PLE = "per_layer"  # 名字里含它的是 PLE 相关参数：保持冻结


def is_trained_decoder_key(name: str) -> bool:
    """第 3 级训练的 decoder 参数：decoder 里除 PLE 相关以外的全部（final norm 也训）。"""
    return name.startswith(DECODER_PREFIX) and PLE not in name


def split_blocks(params, limit: int) -> list[list[nn.Parameter]]:
    """按顺序分块：每块的元素数不超过 limit；单个超过 limit 的张量自成一块。"""
    blocks, current, size = [], [], 0
    for param in params:
        count = param.numel()
        if current and size + count > limit:
            blocks.append(current)
            current, size = [], 0
        current.append(param)
        size += count
        if count > limit:
            blocks.append(current)
            current, size = [], 0
    if current:
        blocks.append(current)
    return blocks


def grad_norm(params) -> float:
    """梯度的总范数，每个张量单独升到 fp32 再算（bf16 的梯度不在 bf16 里求范数）。没有梯度时是 0。"""
    grads = [param.grad for param in params if param.grad is not None]
    if not grads:
        return 0.0
    norms = []
    by_device: dict = {}
    for grad in grads:  # _foreach_norm wants one device per call
        by_device.setdefault((grad.device, grad.dtype), []).append(grad)
    for group in by_device.values():
        norms += torch._foreach_norm(group, 2, dtype=torch.float32)  # one launch per group, each norm in fp32
    return float(torch.linalg.vector_norm(torch.stack([n.to(norms[0].device) for n in norms])))


def _inner_optimizer(params: list[nn.Parameter], *, lr: float, weight_decay: float, fused: bool = False):
    if params[0].is_cuda:
        from bitsandbytes.optim import AdamW8bit  # 只在 CUDA 上用到时才 import

        return AdamW8bit(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=fused or None)


class MasterWeightAdamW:
    """params 是工作权重（模型里的，可以是 bf16）。每块有一份 fp32 主权重和一个优化器；step 时更新主权重，再抄回工作权重。"""

    def __init__(
        self, params, *, lr: float, weight_decay: float, block_elements: int = BLOCK_ELEMENTS, master_device=None,
        flat: bool | None = None,
    ) -> None:
        """master_device：主权重和优化器状态放哪；None 是和工作权重同一个 device。
        flat：成批拷贝（_step_flat）；None 时主权重和工作权重不在同一个 device 就用它。"""
        self.params = list(params)
        self.blocks = []  # [(工作权重列表, 主权重列表, 优化器)]
        offloaded = master_device is not None and any(param.device != torch.device(master_device) for param in self.params)
        for group in split_blocks(self.params, block_elements):
            if master_device is None:
                masters = [nn.Parameter(param.detach().float().clone()) for param in group]
            else:
                masters = [nn.Parameter(param.detach().to(device=master_device, dtype=torch.float32, copy=True)) for param in group]
            self.blocks.append((group, masters, _inner_optimizer(masters, lr=lr, weight_decay=weight_decay, fused=offloaded)))
        # 环境变量 D3_MASTER_FLAT=0 退回逐个张量拷贝（成批路径只在 CPU 上逐位核过，CUDA 上出问题时不改代码就能关）
        self.flat = (offloaded and os.environ.get("D3_MASTER_FLAT", "1") != "0") if flat is None else flat
        self._host: dict = {}  # (用途, 槽) -> 主机缓冲（CUDA 时锁页），按最大的块分配一次，之后复用
        self._stream = None

    def set_lr(self, lr: float) -> None:
        for _, _, optimizer in self.blocks:
            for group in optimizer.param_groups:
                group["lr"] = lr

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None

    def step(self, grad_scale: float = 1.0) -> None:
        if self.flat:
            self._step_flat(grad_scale)
        else:
            self._step_tensors(grad_scale)

    def _buffer(self, name: str, slot: int, dtype, count: int, pin: bool) -> Tensor:
        key = (name, slot)
        have = self._host.get(key)
        if have is None or have.dtype != dtype or have.numel() < count:
            size = max(count, max(sum(p.numel() for p in group) for group, _, _ in self.blocks))
            have = torch.empty(size, dtype=dtype, pin_memory=pin)
            self._host[key] = have
        return have[:count]

    def _step_flat(self, grad_scale: float) -> None:
        """同 _step_tensors，拷贝成批：见模块说明。一块里梯度 dtype 不一致时这块退回逐个张量。"""
        cuda = self.params[0].is_cuda
        if cuda and self._stream is None:
            self._stream = torch.cuda.Stream(self.params[0].device)
        side, main = (self._stream, torch.cuda.current_stream(self.params[0].device)) if cuda else (None, None)

        def fetch(k: int):
            """第 k 块：有梯度的工作权重下标、它们的梯度（工作 dtype，一段，在主机上）、拷完的事件；梯度 dtype 不一致时 None。"""
            group = self.blocks[k][0]
            live = [i for i, work in enumerate(group) if work.grad is not None]
            if not live:
                return live, None, None
            dtypes = {group[i].grad.dtype for i in live}
            if len(dtypes) != 1:
                return live, None, None
            flat = torch.cat([group[i].grad.reshape(-1) for i in live])  # 卡上拼成一段（当前 stream）
            for i in live:
                group[i].grad = None
            host = self._buffer("grad", k % 2, flat.dtype, flat.numel(), cuda)
            if not cuda:
                host.copy_(flat)
                return live, host, None
            side.wait_stream(main)
            with torch.cuda.stream(side):
                host.copy_(flat, non_blocking=True)
                done = torch.cuda.Event()
                done.record(side)
            flat.record_stream(side)
            return live, host, done

        pending_out = [None, None]  # 每个输出槽上一次拷回卡上的事件：复用槽之前等它
        ahead = fetch(0) if self.blocks else None
        for k, (group, masters, optimizer) in enumerate(self.blocks):
            live, host, done = ahead
            if host is None and live:  # dtype 不一致：这块逐个张量（梯度还挂在工作权重上）
                ahead = fetch(k + 1) if k + 1 < len(self.blocks) else None
                self._step_block(group, masters, optimizer, grad_scale)
                continue
            ahead = fetch(k + 1) if k + 1 < len(self.blocks) else None  # 下一块的梯度先拷下来，和这一块的 CPU 更新重叠
            if not live:
                continue
            if done is not None:
                done.synchronize()
            grads = host.to(device=masters[0].device, dtype=torch.float32).mul_(grad_scale)
            offset = 0
            for i in live:
                count = masters[i].numel()
                masters[i].grad = grads[offset : offset + count].view(masters[i].shape)
                offset += count
            optimizer.step()
            for master in masters:
                master.grad = None
            del grads
            with torch.no_grad():
                updated = torch.cat([masters[i].detach().reshape(-1) for i in live])  # fp32，在主权重那边
                if not cuda:
                    out = updated.to(group[live[0]].dtype).to(group[live[0]].device)
                    for i, piece in zip(live, out.split([group[i].numel() for i in live])):
                        group[i].copy_(piece.view(group[i].shape))
                    continue
                slot = k % 2
                if pending_out[slot] is not None:
                    pending_out[slot].synchronize()
                out = self._buffer("out", slot, group[live[0]].dtype, updated.numel(), True)
                out.copy_(updated)  # fp32 -> 工作 dtype，在 CPU 上转（同 master.to(work.dtype)）
                del updated
                with torch.cuda.stream(side):
                    staged = out.to(group[live[0]].device, non_blocking=True)
                    for i, piece in zip(live, staged.split([group[i].numel() for i in live])):
                        group[i].copy_(piece.view(group[i].shape))
                    event = torch.cuda.Event()
                    event.record(side)
                pending_out[slot] = event
        if cuda:
            main.wait_stream(side)  # 下一次前向在工作权重都抄回之后

    def _step_block(self, group, masters, optimizer, grad_scale: float) -> None:
        for work, master in zip(group, masters):
            master.grad = None if work.grad is None else work.grad.to(master.device).float().mul_(grad_scale)
            work.grad = None
        optimizer.step()
        with torch.no_grad():
            for work, master in zip(group, masters):
                work.copy_(master if master.device == work.device else master.to(work.dtype))
        for master in masters:
            master.grad = None

    def _step_tensors(self, grad_scale: float = 1.0) -> None:
        """每块：bf16 梯度转 fp32 挂到主权重的 .grad（乘 grad_scale，即梯度裁剪的系数），放掉工作权重的梯度，step，
        抄回工作权重，放掉主权重的梯度。工作权重没有梯度的，主权重也没有，优化器跳过它。"""
        for group, masters, optimizer in self.blocks:
            for work, master in zip(group, masters):
                master.grad = None if work.grad is None else work.grad.to(master.device).float().mul_(grad_scale)
                work.grad = None
            optimizer.step()
            with torch.no_grad():
                for work, master in zip(group, masters):
                    # 跨 device 时先在主权重那边转成工作权重的 dtype，拷过去的字节少一半；同 device 时和原来一样直接 copy_
                    work.copy_(master if master.device == work.device else master.to(work.dtype))
            for master in masters:
                master.grad = None

    def state_dict(self) -> dict:
        """续训要的全部状态，按块的顺序：每块的 fp32 主权重，和内层优化器的 state_dict（动量和步数；CUDA 上是 AdamW8bit 的
        8-bit 动量，CPU 上是 fp32）。学习率每步由 set_lr 给，不靠这里。CUDA 上约 6 字节/参数。"""
        return {
            "blocks": [
                {"masters": [master.detach() for master in masters], "optimizer": optimizer.state_dict()}
                for _, masters, optimizer in self.blocks
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        """装回 state_dict 的结果：主权重逐个抄回（工作权重跟着主权重重抄一遍），内层优化器装回动量和步数。
        块数或形状对不上就报错，什么都不动。"""
        saved = state["blocks"]
        shapes = [[tuple(master.shape) for master in masters] for _, masters, _ in self.blocks]
        if [[tuple(tensor.shape) for tensor in block["masters"]] for block in saved] != shapes:
            raise ValueError("the saved decoder optimizer state does not match this model's decoder parameters")
        for (group, masters, optimizer), block in zip(self.blocks, saved):
            with torch.no_grad():
                for work, master, tensor in zip(group, masters, block["masters"]):
                    master.copy_(tensor)
                    work.copy_(master if master.device == work.device else master.to(work.dtype))
            optimizer.load_state_dict(block["optimizer"])

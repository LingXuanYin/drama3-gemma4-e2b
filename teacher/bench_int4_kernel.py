"""int4 routed experts 单层耗时：旧路径（D3_INT4_KERNEL=0：先把被选中的专家解包成 bf16，再 bmm / 按专家循环）对比融合 kernel。

真实尺寸 H=2048、I=512、E=256、top_k=8。规模按 (token, expert) 对数：8、32、64、128、256（decode，B=1、4、8、16、32 个 token），
1024（128 token 的 prefill）、16384（2048 token 的 prefill）。kernel 的 CUDA graph 重放还与 eager 的输出逐位比较（输出行的 "graph replay == eager"）。
每个规模都测 eager；CUDA graph 重放：kernel 全部规模都测，旧路径只测对数 <= GATHERED_EXPERT_MAX_ROWS 的（gathered 分支能捕获，
grouped 分支有 host sync，捕获不了，那些规模的旧路径只有 eager 行）。
权重用随机 int32 字（任何 32 位字都是合法的 8 个 nibble），scale 为小的正数，计时不依赖权重取值；
开始前用两条路径的输出互相对一遍，确认数据通路一致。

只在 A100 上跑（先拿 locks/a100.lock，跑完删）：
    D3_TEST_GPU=1 CUDA_VISIBLE_DEVICES=GPU-00000000-0000-0000-0000-000000000100 python -I teacher/bench_int4_kernel.py
"""

import os
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python -I 不把脚本目录和 cwd 放进 sys.path，仓库根要自己加

from fish_speech.models.text2semantic.fish_omni.fp8_moe import moe_align  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.moe import GATHERED_EXPERT_MAX_ROWS  # noqa: E402

from teacher.int4 import Int4MoEExperts  # noqa: E402
from teacher.int4_kernel import TRITON_AVAILABLE, kernel_config  # noqa: E402

H, I, E, TOP_K = 2048, 512, 256, 8
# (标签, token 数)；对数 = token 数 x TOP_K
SIZES = [
    ("8 pairs (B=1 decode)", 1),
    ("32 pairs (B=4 decode)", 4),
    ("64 pairs (B=8 decode)", 8),
    ("128 pairs (B=16 decode)", 16),
    ("256 pairs (B=32 decode)", 32),
    ("1024 pairs (128 tokens prefill)", 128),
    ("16384 pairs (2048 tokens prefill)", 2048),
]
ITERS, WARMUP = 50, 10


def make_layer(device="cuda"):
    layer = Int4MoEExperts(E, H, I, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        layer.w13_qweight.random_(-(2**31), 2**31 - 1, generator=gen)
        layer.w2_qweight.random_(-(2**31), 2**31 - 1, generator=gen)
        layer.w13_scales.copy_(torch.rand(layer.w13_scales.shape, generator=gen, device=device) * 0.04 + 0.002)
        layer.w2_scales.copy_(torch.rand(layer.w2_scales.shape, generator=gen, device=device) * 0.04 + 0.002)
    return layer


def make_routing(tokens, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(tokens)
    x = torch.randn(tokens, H, generator=gen, device=device).to(torch.bfloat16)
    probs = torch.softmax(torch.randn(tokens, E, generator=gen, device=device), dim=-1)
    weights, ids = probs.topk(TOP_K, dim=-1)
    weights = (weights / weights.sum(-1, keepdim=True)).to(torch.bfloat16)
    return x, ids, weights


def median_ms(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def run_path(layer, x, ids, weights, kernel: bool):
    os.environ["D3_INT4_KERNEL"] = "1" if kernel else "0"
    return layer.forward(x, ids, weights)


def capture(layer, x, ids, weights, kernel: bool):
    """静态输入上捕获一次 forward，返回 (graph, 输出)。"""
    x_s, ids_s, w_s = x.clone(), ids.clone(), weights.clone()

    def step():
        return run_path(layer, x_s, ids_s, w_s, kernel)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    return graph, out, (x_s, ids_s, w_s)


def main():
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        raise SystemExit("bench needs a CUDA device and triton (set CUDA_VISIBLE_DEVICES to the A100 UUID)")
    print("device:", torch.cuda.get_device_name(0), flush=True)
    layer = make_layer()
    rows = []
    for label, tokens in SIZES:
        pairs = tokens * TOP_K
        x, ids, weights = make_routing(tokens)
        old = run_path(layer, x, ids, weights, kernel=False)
        new = run_path(layer, x, ids, weights, kernel=True)
        torch.cuda.synchronize()
        diff = (old.float() - new.float()).abs().max().item()
        scale = old.float().abs().max().item()
        print(f"[{label}] max|old-new| = {diff:.3e} (max|old| = {scale:.3e})", flush=True)
        # 权重读取次数：kernel 每个 M 块把它的专家权重读一遍，所以每个被选中的专家的读取次数 = 它占的块数
        block_m = kernel_config(pairs)[0]
        _, _, num_post_padded = moe_align(ids, E, block_m)
        blocks = int(num_post_padded[0]) // block_m
        hit = int(torch.unique(ids).numel())
        print(f"    M-blocks {blocks} for {hit} hit experts (block_m={block_m}): {blocks / hit:.2f} weight reads per expert", flush=True)

        rows.append((label, "eager", "old (unpack bf16)", median_ms(lambda: run_path(layer, x, ids, weights, kernel=False))))
        rows.append((label, "eager", "kernel", median_ms(lambda: run_path(layer, x, ids, weights, kernel=True))))

        g_new, g_out, _ = capture(layer, x, ids, weights, kernel=True)
        g_new.replay()
        torch.cuda.synchronize()
        print(f"    graph replay == eager (bitwise): {torch.equal(g_out, new)}", flush=True)
        rows.append((label, "graph", "kernel", median_ms(g_new.replay)))
        del g_new, g_out
        if pairs <= GATHERED_EXPERT_MAX_ROWS:  # 旧路径只有 gathered 分支能捕获
            g_old, _, _ = capture(layer, x, ids, weights, kernel=False)
            rows.append((label, "graph", "old (unpack bf16)", median_ms(g_old.replay)))
            del g_old
        torch.cuda.empty_cache()
    os.environ["D3_INT4_KERNEL"] = "1"

    print()
    print(f"{'size':34} {'mode':6} {'path':20} {'ms / layer':>10}")
    for label, mode, path, ms in rows:
        print(f"{label:34} {mode:6} {path:20} {ms:10.4f}")
    print(f"(median of {ITERS} runs after {WARMUP} warmup; H={H} I={I} E={E} top_k={TOP_K})")


if __name__ == "__main__":
    main()

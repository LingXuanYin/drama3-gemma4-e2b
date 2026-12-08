"""输入投影的最小二乘初始化：用教师和 Gemma 两边共有的字串，拟合两个线性映射。

学生的文字位置输入是教师 embed(t)。Gemma 库查表时会乘 √hidden（嵌入表）和 √ple_dim（PLE 表），
所以拟合目标取库实际用的值：
  to_embed：教师 embed(t) -> Gemma embed(t') × √hidden
  to_ple：  教师 embed(t) -> Gemma PLE 表第 t' 行 × √ple_dim（按层排开，35×256 维）
配对按字串：教师 token t 单独解码成字串 s，Gemma 把 s 编成恰好一个不加特殊 token 的 id t'，且它解码回 s。
带偏置的岭回归，留出 10% 配对不参与拟合，报告留出集上的平均余弦和相对误差。只用 CPU。
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from student.frozen import _shard
from student.gemma import LM_PREFIX, load_text_config
from student.runtime import WEIGHTS, _torch_dtype, _write, read_meta

TEACHER_EMBED = "model.language_model.embed_tokens.weight"
GEMMA_EMBED = LM_PREFIX + "embed_tokens.weight"
GEMMA_PLE = LM_PREFIX + "embed_tokens_per_layer.weight"
REPLACEMENT = "�"
HOLDOUT = 0.1
SPLIT_SEED = 0
CHUNK = 4096
THREADS = 8
DTYPES = ("bfloat16", "float32")
DEFAULT_RIDGE = 1e-3  # 相对于中心化 Gram 对角的均值，与数据尺度无关
METHODS = ("ridge", "procrustes")


def _special_ids(tokenizer: Tokenizer) -> set[int]:
    return {i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special}


def pair_tokens(teacher: Tokenizer, gemma: Tokenizer, *, semantic: range = range(0)) -> list[tuple[int, int]]:
    """(教师 id, Gemma id) 配对。特殊 token 两边都不算；semantic 是教师侧要跳过的 id 范围（语义 token）。"""
    skip_teacher = _special_ids(teacher) | set(semantic)
    skip_gemma = _special_ids(gemma)
    pairs = []
    for t in range(teacher.get_vocab_size(with_added_tokens=True)):
        if t in skip_teacher:
            continue
        s = teacher.decode([t], skip_special_tokens=False)
        if not s or REPLACEMENT in s:
            continue
        ids = gemma.encode(s, add_special_tokens=False).ids
        if len(ids) != 1 or ids[0] in skip_gemma:
            continue
        if gemma.decode(ids, skip_special_tokens=False) != s:
            continue
        pairs.append((t, ids[0]))
    return pairs


def _rows(path: Path, key: str, rows: list[int]) -> torch.Tensor:
    """只读这些行覆盖的一段（safetensors 的 get_slice）再挑出来，float64，形状 [len(rows), 维度]。
    成段读是顺序读盘；逐行随机读十几万行在机械盘上要几十分钟。越界切片会静默返回空，所以先查行数。"""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        view = f.get_slice(key)
        count = view.get_shape()[0]
        if min(rows) < 0 or max(rows) >= count:
            raise ValueError(f"{key} 只有 {count} 行，要读的行超出了范围")
        low = min(rows)
        block = view[low : max(rows) + 1]
        return block.index_select(0, torch.tensor(rows) - low).to(torch.float64)


def _semantic(teacher_dir: Path) -> range:
    """教师 config 里的语义 token 范围（两端都含），这些 id 不参与配对。"""
    data = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    return range(data["semantic_start_token_id"], data["semantic_end_token_id"] + 1)


class _Stats:
    """正规方程的累加量（float64）：输入的 Σx、ΣxᵀX，每个映射的 Σy、Σxᵀy、Σ|y|²。逐块加，目标不整个留在内存里。"""

    def __init__(self, dim_in: int, dims_out: dict[str, int]) -> None:
        self.n = 0
        self.sx = torch.zeros(dim_in, dtype=torch.float64)
        self.gram = torch.zeros(dim_in, dim_in, dtype=torch.float64)
        self.sy = {k: torch.zeros(d, dtype=torch.float64) for k, d in dims_out.items()}
        self.xy = {k: torch.zeros(dim_in, d, dtype=torch.float64) for k, d in dims_out.items()}
        self.yy = {k: 0.0 for k in dims_out}

    def add(self, x: torch.Tensor, ys: dict[str, torch.Tensor]) -> None:
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.gram += x.T @ x
        for k, y in ys.items():
            self.sy[k] += y.sum(0)
            self.xy[k] += x.T @ y
            self.yy[k] += float((y * y).sum())

    def solve(self, k: str, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
        """带偏置的岭回归：先去均值，解 (Cxx + λI) W = Cxy，λ = ridge × Cxx 的对角均值。返回 nn.Linear 形式的 (weight, bias)。"""
        mx = self.sx / self.n
        my = self.sy[k] / self.n
        cxx = self.gram - self.n * torch.outer(mx, mx)
        cxy = self.xy[k] - self.n * torch.outer(mx, my)
        lam = ridge * cxx.diagonal().mean()
        w = torch.linalg.solve(cxx + lam * torch.eye(len(mx), dtype=cxx.dtype), cxy)
        return w.T.contiguous(), my - mx @ w

    def procrustes(self, k: str) -> tuple[torch.Tensor, torch.Tensor]:
        """中心化 + 半正交旋转 R + 一个全局缩放 s：y ≈ μ_y + s·R(x − μ_x)（Hazy Research「Plato's Key」）。
        R = UVᵀ，U、V 来自 Ỹ X̃ᵀ 的 thin SVD；s = ‖Ỹ‖_F / ‖X̃‖_F，让输出的整体离散度跟目标一致
        （原文印的是倒数，和它写的映射方向对不上）。输出维度比输入小时（现在只有 to_embed 2048→1536），旋转会丢掉一部分输入，
        离散度小于目标：真实嵌入表上量到的方差是目标的 87%（范数 93%）；其余两个映射是升维，和目标相等。"""
        mx = self.sx / self.n
        my = self.sy[k] / self.n
        cxy = self.xy[k] - self.n * torch.outer(mx, my)
        u, _, vh = torch.linalg.svd(cxy.T, full_matrices=False)
        spread_x = self.gram.diagonal().sum() - self.n * mx.dot(mx)
        spread_y = (self.yy[k] - self.n * my.dot(my)).clamp(min=0)  # 目标是常数时，舍入能让它略小于 0
        weight = torch.sqrt(spread_y / spread_x) * (u @ vh)
        return weight.contiguous(), my - weight @ mx

    def fit_map(self, k: str, method: str, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
        if method not in METHODS:
            raise ValueError(f"unknown init method {method!r}; this code knows {METHODS}")
        return self.solve(k, ridge) if method == "ridge" else self.procrustes(k)


def fit(teacher_dir, gemma_dir, *, ridge: float = DEFAULT_RIDGE, method: str = "ridge") -> tuple[dict[str, torch.Tensor], dict]:
    """拟合两个映射。返回 ({"to_embed.weight": …, "to_embed.bias": …, "to_ple.weight": …, "to_ple.bias": …}, 报告)。"""
    teacher_dir, gemma_dir = Path(teacher_dir), Path(gemma_dir)
    pairs = pair_tokens(
        Tokenizer.from_file(str(teacher_dir / "tokenizer.json")),
        Tokenizer.from_file(str(gemma_dir / "tokenizer.json")),
        semantic=_semantic(teacher_dir),
    )
    order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    held = [pairs[i] for i in order[: round(HOLDOUT * len(pairs))]]
    train = [pairs[i] for i in order[len(held) :]]
    # 两组各按 Gemma id 排：一块配对只读 Gemma 大表里连续的一段
    held.sort(key=lambda pair: pair[1])
    train.sort(key=lambda pair: pair[1])

    config = load_text_config(gemma_dir)
    scale = {"to_embed": math.sqrt(config.hidden_size), "to_ple": math.sqrt(config.hidden_size_per_layer_input)}
    teacher_file, gemma_file = _shard(teacher_dir, TEACHER_EMBED), gemma_dir / "model.safetensors"

    def targets(chunk):
        """一块配对：教师 embed 的行，和两个映射的目标（Gemma 表的行乘上库的 √scale）。只读这些行。"""
        x = _rows(teacher_file, TEACHER_EMBED, [t for t, _ in chunk])
        g = [g for _, g in chunk]
        return x, {
            "to_embed": _rows(gemma_file, GEMMA_EMBED, g) * scale["to_embed"],
            "to_ple": _rows(gemma_file, GEMMA_PLE, g) * scale["to_ple"],
        }

    stats = None
    for start in range(0, len(train), CHUNK):
        x, ys = targets(train[start : start + CHUNK])
        if stats is None:
            stats = _Stats(x.shape[1], {k: y.shape[1] for k, y in ys.items()})
        stats.add(x, ys)
    fitted = {k: stats.fit_map(k, method, ridge) for k in scale}

    cos = {k: 0.0 for k in scale}
    base_cos = {k: 0.0 for k in scale}
    base_err = {k: 0.0 for k in scale}
    mean = {k: stats.sy[k] / stats.n for k in scale}
    err = {k: 0.0 for k in scale}
    tgt = {k: 0.0 for k in scale}
    for start in range(0, len(held), CHUNK):
        x, ys = targets(held[start : start + CHUNK])
        for k, (weight, bias) in fitted.items():
            pred = x @ weight.T + bias
            cos[k] += torch.nn.functional.cosine_similarity(pred, ys[k], dim=1).sum().item()
            err[k] += ((pred - ys[k]) ** 2).sum().item()
            tgt[k] += (ys[k] ** 2).sum().item()
            guess = mean[k].expand_as(ys[k])
            base_cos[k] += torch.nn.functional.cosine_similarity(guess, ys[k], dim=1).sum().item()
            base_err[k] += ((guess - ys[k]) ** 2).sum().item()
    report = {
        "method": method,
        "pairs": len(pairs),
        "fit_pairs": len(train),
        "held_out_pairs": len(held),
        "ridge": ridge,
        **{
            k: {
                "cosine": cos[k] / len(held),
                "relative_error": math.sqrt(err[k] / tgt[k]),
                "mean_only_cosine": base_cos[k] / len(held),
                "mean_only_relative_error": math.sqrt(base_err[k] / tgt[k]),
            }
            for k in scale
        },
    }
    params = {
        f"{k}.{name}": tensor
        for k, (weight, bias) in fitted.items()
        for name, tensor in (("weight", weight), ("bias", bias))
    }
    return params, report


def init_from(
    source,
    out,
    *,
    ridge: float = DEFAULT_RIDGE,
    method: str = "ridge",
    decoder_dtype: str | None = None,
    projection_dtype: str | None = None,
) -> dict:
    """读 source 的元数据拟合，写出 out：input_projection 换成拟合值，output_projection 原样照抄；报告写到 out/init_report.json。
    精度默认取 source 的 student.json（旧格式没有字段时按 bfloat16，同 runtime.load_engine），两个参数可覆盖。"""
    source, out = Path(source), Path(out)
    meta = read_meta(source)
    if "lora" in meta:  # 只写两个投影：来源的 LoRA 会丢掉，所以拒绝
        raise ValueError(f"{source} has LoRA; this init writes only the two projections and would drop it")
    decoder = decoder_dtype or meta.get("decoder_dtype", "bfloat16")
    projection = projection_dtype or meta.get("projection_dtype", "bfloat16")
    for name in (decoder, projection):  # 名字不认识，拟合之前就报错
        _torch_dtype(name)
    params, report = fit(meta["teacher_checkpoint"], meta["gemma_checkpoint"], ridge=ridge, method=method)
    pdt = _torch_dtype(projection)
    tensors = {f"input_projection.{name}": tensor.to(pdt) for name, tensor in params.items()}
    with safe_open(str(source / WEIGHTS), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("output_projection."):
                tensors[key] = f.get_tensor(key)  # 原样照抄：同一精度、同样的字节
    directory = _write(
        out,
        tensors,
        teacher_checkpoint=meta["teacher_checkpoint"],
        gemma_checkpoint=meta["gemma_checkpoint"],
        level=0,
        step=0,
        seed=meta["seed"],
        decoder_dtype=decoder,
        projection_dtype=projection,
        output_input_rms=meta.get("output_input_rms", 1.0),  # 与原样照抄的 output_projection 一起带过去
    )
    report["source"] = str(source)
    (directory / "init_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m student.init_projection", description="用两边共有的字串，最小二乘初始化输入投影（只用 CPU）。"
    )
    parser.add_argument("--from", dest="source", required=True, help="源学生目录：读教师、Gemma 路径、精度和 seed")
    parser.add_argument("--out", required=True, help="新学生目录（level 0、step 0）")
    parser.add_argument(
        "--ridge", type=float, default=DEFAULT_RIDGE, help="岭系数，相对于中心化 Gram 对角的均值（与数据尺度无关）"
    )
    parser.add_argument("--method", choices=METHODS, default="ridge", help="procrustes：旋转 + 全局缩放（不用 --ridge）")
    parser.add_argument("--decoder-dtype", choices=DTYPES, help="覆盖源的 decoder_dtype（旧格式缺字段时源按 bfloat16）")
    parser.add_argument(
        "--projection-dtype", choices=DTYPES, help="覆盖源的 projection_dtype（旧格式缺字段时源按 bfloat16）"
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    torch.set_num_threads(THREADS)
    try:
        report = init_from(
            args.source,
            args.out,
            ridge=args.ridge,
            method=args.method,
            decoder_dtype=args.decoder_dtype,
            projection_dtype=args.projection_dtype,
        )
    except ValueError as error:  # 来源不合格（例如带 LoRA）：拒绝，什么都不写
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

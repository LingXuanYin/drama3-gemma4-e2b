"""给学生目录加额外的控制 id（FIM 三个特殊 token 等）：ctrl_embed、ctrl_ple 各追加一行，初值取该 token 在冻结文本表里的行，
所以加之前和加之后的嵌入完全一样；之后这些行走可训的 ctrl 分支、有梯度。不重建表目录：重建会丢掉已训的控制行。

    python -m student.add_ctrl_ids --checkpoint 学生目录 --out 新目录 --ids 248060,248061,248062

新目录是复制（除 trainer.pt 以外的文件）加上改过的 student.safetensors 和 student.json（input_v2.extra_ctrl_ids 追加这些 id）。
trainer.pt 不带过去：参数形状变了，优化器状态对不上，所以新目录用 --init 开新的 RUN_DIR，不能续训。
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from student.input_v2 import TABLE_META, TABLE_WEIGHTS
from student.runtime import META, WEIGHTS, read_meta

CTRL_EMBED = "input_projection.ctrl_embed"
CTRL_PLE = "input_projection.ctrl_ple"
SKIP = {WEIGHTS, META, "trainer.pt"}  # 这三个不照抄：前两个改写，trainer.pt 对不上新形状


def _text_rows(table_dir: Path, rows: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """表里 text_embed 与 text_ple 的指定行（compact 下标），只读这些行。
    text_ple 可能按行分片存成 text_ple_0, text_ple_1, ...（Windows 单张量 2 GiB 限制，见 student/input_v2.py）。"""
    with safe_open(str(table_dir / TABLE_WEIGHTS), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if "text_ple" in keys:
            shards = [("text_ple", 0, f.get_slice("text_ple").get_shape()[0])]
        else:
            shards, offset, i = [], 0, 0
            while f"text_ple_{i}" in keys:
                n = f.get_slice(f"text_ple_{i}").get_shape()[0]
                shards.append((f"text_ple_{i}", offset, n))
                offset += n
                i += 1
            if not shards:
                raise ValueError(f"{TABLE_WEIGHTS} has neither text_ple nor text_ple_N")
        embed = torch.cat([f.get_slice("text_embed")[r : r + 1] for r in rows])
        ple_parts = []
        for r in rows:
            name, start, _ = next(s for s in shards if s[1] <= r < s[1] + s[2])
            ple_parts.append(f.get_slice(name)[r - start : r - start + 1])
    return embed, torch.cat(ple_parts)


def add_ctrl_ids(checkpoint, out, ids) -> Path:
    """读 checkpoint，把 ids 加成额外的控制 id 写进新目录 out；返回 out。任何一项不合法都在写文件之前报错。"""
    checkpoint, out = Path(checkpoint), Path(out)
    ids = [int(i) for i in ids]
    if not ids:
        raise ValueError("no ids given")
    if len(set(ids)) != len(ids):
        raise ValueError(f"ids repeat: {ids}")
    meta = read_meta(checkpoint)
    v2 = meta.get("input_v2")
    if v2 is None:
        raise ValueError(f"{checkpoint} is not a V2 input student (student.json has no input_v2)")
    table_dir = Path(v2["table_dir"])
    tmeta = json.loads((table_dir / TABLE_META).read_text(encoding="utf-8"))
    existing = list(v2.get("extra_ctrl_ids", []))
    control = set(tmeta["ctrl_ids"]) | set(existing)
    with safe_open(str(table_dir / TABLE_WEIGHTS), framework="pt", device="cpu") as f:
        text_map = f.get_tensor("text_id_map")
    for tid in ids:
        if not 0 <= tid < int(tmeta["vocab_size"]):
            raise ValueError(f"id {tid} is outside the vocab of {tmeta['vocab_size']}")
        if tid in control:
            raise ValueError(f"id {tid} is already a control id")
        if int(text_map[tid]) < 0:
            raise ValueError(f"id {tid} is not a text token in the table (semantic or special): no text row to start from")
    if out.exists():
        raise ValueError(f"{out} already exists")

    tensors = load_file(str(checkpoint / WEIGHTS))
    base = int(v2["num_ctrl"]) + len(existing)
    for name in (CTRL_EMBED, CTRL_PLE):
        if tensors[name].shape[0] != base:
            raise ValueError(f"{name} has {tensors[name].shape[0]} rows; student.json says {base} control ids")
    embed, ple = _text_rows(table_dir, [int(text_map[tid]) for tid in ids])
    tensors[CTRL_EMBED] = torch.cat([tensors[CTRL_EMBED], embed.to(tensors[CTRL_EMBED].dtype)])
    tensors[CTRL_PLE] = torch.cat([tensors[CTRL_PLE], ple.to(tensors[CTRL_PLE].dtype)])

    out.mkdir(parents=True)
    for path in checkpoint.iterdir():
        if path.is_file() and path.name not in SKIP:
            shutil.copyfile(path, out / path.name)
    save_file(tensors, str(out / WEIGHTS), metadata={"format": "pt"})
    new_meta = {**meta, "input_v2": {**v2, "extra_ctrl_ids": existing + ids}}
    (out / META).write_text(json.dumps(new_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m student.add_ctrl_ids", description="给学生目录加额外的控制 id（新目录，不改原目录）。")
    parser.add_argument("--checkpoint", required=True, help="学生目录（只读）")
    parser.add_argument("--out", required=True, help="新学生目录，不能已存在")
    parser.add_argument("--ids", required=True, help="逗号分隔的 token id，如 248060,248061,248062")
    args = parser.parse_args(argv)
    try:
        out = add_ctrl_ids(args.checkpoint, args.out, [p for p in args.ids.split(",") if p.strip()])
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

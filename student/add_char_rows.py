"""给学生目录加逐字行扩展（student/char_rows.py）：Gemma 有而 Qwen 没有的汉字拿到 Gemma 的原生行，拆字改成逐字行模式
（system 段、历史轮、当前 user 轮一样拆，见 student/char_split.py）。不重建表目录，不改权重。

    python -m student.add_char_rows --checkpoint 学生目录 --out 新目录 --rows 扩展目录

扩展目录里已经有 char_rows.json 就直接用（多个学生共用一份），没有就现建（纯 CPU，读 Gemma 的约 4600 行）。
新目录是复制（除 trainer.pt 以外的文件）加上改过的 student.json：input_v2 多 char_rows（扩展目录）和 char_split。
trainer.pt 不带过去：输入变了，新目录用 --init 开新的 RUN_DIR。原目录不动，没有 char_rows 的目录照旧按原来的方式拆字。
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from student.char_rows import ROWS_META, CharRows, build_char_rows
from student.input_v2 import TABLE_META
from student.runtime import META, read_meta

SKIP = {META, "trainer.pt"}  # student.json 改写；trainer.pt 不带


def add_char_rows(checkpoint, out, rows) -> Path:
    """读 checkpoint，写带扩展的新目录 out；rows 是扩展目录（没有就建）。返回 out。不合法的在写学生目录之前报错。"""
    checkpoint, out = Path(checkpoint), Path(out)
    rows = Path(os.path.abspath(rows))  # 记绝对路径；不用 resolve（它会把 O 盘的目录链接换成 A 盘的真实路径）
    meta = read_meta(checkpoint)
    v2 = meta.get("input_v2")
    if v2 is None:
        raise ValueError(f"{checkpoint} is not a V2 input student (student.json has no input_v2)")
    if v2.get("char_rows"):
        raise ValueError(f"{checkpoint} already has char rows: {v2['char_rows']}")
    if out.exists():
        raise ValueError(f"{out} already exists")
    table = json.loads((Path(v2["table_dir"]) / TABLE_META).read_text(encoding="utf-8"))
    if (rows / ROWS_META).is_file():
        extension = CharRows.read(rows)
    else:
        extension = build_char_rows(teacher_dir=meta["teacher_checkpoint"], gemma_dir=meta["gemma_checkpoint"], out_dir=rows)
    if extension.id_base != int(table["vocab_size"]):
        raise ValueError(f"{rows}: ids start at {extension.id_base}, but the table's vocab_size is {table['vocab_size']}")
    for name in ("gemma_hidden", "num_layers", "ple_dim"):
        if name in table and int(table[name]) != getattr(extension, name):
            raise ValueError(f"{rows}: {name} is {getattr(extension, name)}, but the table has {table[name]}")

    out.mkdir(parents=True)
    for path in checkpoint.iterdir():
        if path.is_file() and path.name not in SKIP:
            shutil.copyfile(path, out / path.name)
    new_meta = {**meta, "input_v2": {**v2, "char_split": True, "char_rows": str(rows)}}
    (out / META).write_text(json.dumps(new_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m student.add_char_rows", description="给学生目录加逐字行扩展（新目录，不改原目录）。")
    parser.add_argument("--checkpoint", required=True, help="学生目录（只读）")
    parser.add_argument("--out", required=True, help="新学生目录，不能已存在")
    parser.add_argument("--rows", required=True, help="扩展目录：已有 char_rows.json 就用它，没有就建在这里")
    args = parser.parse_args(argv)
    try:
        out = add_char_rows(args.checkpoint, args.out, args.rows)
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

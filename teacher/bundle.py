"""Collect what a set of runs needs off this machine (Colab) into one directory, keeping the O:/ and A:/ layout.

    python -m teacher.bundle --out BUNDLE [--requests REQ.jsonl ...] [--dir DIR ...] [--file FILE ...] [--skip NAME ...]

Every file a requests.jsonl names (references[].audio_path, previous_takes[].audio_path/codes_path, infill.source)
and the requests files themselves are copied, as is every --dir in full (a student checkpoint, its table_dir);
--skip leaves out files by name (trainer.pt, which only a resume needs). A path under one of ROOTS lands at
BUNDLE/<key>/<rest>; anything else is refused. BUNDLE/MANIFEST.sha256 lists every file, and BUNDLE/path_map.txt
holds the D3_PATH_MAP value to use once BUNDLE sits at /content/bundle (edit the prefix if it lands elsewhere).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOTS = {"O": "D:/drama3_data", "A": "D:/drama3_data"}
REMOTE = "/content/bundle"


def _key(path: Path) -> tuple[str, str]:
    text = str(path).replace("\\", "/")
    for key, root in ROOTS.items():
        if text.lower().startswith(root.lower() + "/"):
            return key, text[len(root) + 1:]
    raise SystemExit(f"{path} is under none of {list(ROOTS.values())}; move it there or extend ROOTS")


def _referenced(requests: Path) -> list[Path]:
    out = []
    for line in requests.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for take in item.get("references") or []:
            out.append(take["audio_path"])
        for take in item.get("previous_takes") or []:
            out.append(take.get("codes_path") or take["audio_path"])
        source = (item.get("infill") or {}).get("source") or {}
        out += [v for k, v in source.items() if k in ("codes_path", "audio_path")]
    return [Path(p) for p in out]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m teacher.bundle")
    p.add_argument("--out", required=True)
    p.add_argument("--requests", nargs="*", default=[])
    p.add_argument("--dir", nargs="*", default=[])
    p.add_argument("--file", nargs="*", default=[])
    p.add_argument("--skip", nargs="*", default=["trainer.pt"])
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    files: set[Path] = set()
    for req in map(Path, args.requests):
        files.add(req)
        files.update(_referenced(req))
    files.update(map(Path, args.file))
    for d in map(Path, args.dir):
        files.update(f for f in d.rglob("*") if f.is_file() and f.name not in args.skip)
    missing = sorted(str(f) for f in files if not f.is_file())
    if missing:
        raise SystemExit(f"{len(missing)} referenced files are missing, e.g. {missing[:3]}")
    lines, total = [], 0
    for f in sorted(files):
        key, rest = _key(f)
        dst = out / key / rest
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        total += dst.stat().st_size
        lines.append(f"{_sha(dst)}  {key}/{rest}")
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "path_map.txt").write_text(";".join(f"{root}={REMOTE}/{key}" for key, root in ROOTS.items()) + "\n", encoding="utf-8")
    print(f"{len(lines)} files, {total / 2**30:.2f} GiB -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""sha256 of every tensor's raw bytes in a checkpoint's safetensors shards, header metadata left out.

    python -m teacher.tensor_digest --checkpoint DIR --out DIGEST.json [--against OTHER.json]

Two quantizations of the same source are the same weights when every tensor digest matches, even if the shard
headers differ (quantize_v2 later added a source fingerprint to them). --against compares and exits 1 on any
difference, listing the first ones. CPU only; reads each shard once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


def digest(checkpoint: Path) -> dict[str, dict]:
    out = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with open(shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            base = 8 + n
            for name, spec in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
                if name == "__metadata__":
                    continue
                start, end = spec["data_offsets"]
                f.seek(base + start)
                h = hashlib.sha256()
                left = end - start
                while left:
                    block = f.read(min(left, 1 << 24))
                    h.update(block)
                    left -= len(block)
                out[name] = {"dtype": spec["dtype"], "shape": spec["shape"], "sha256": h.hexdigest()}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m teacher.tensor_digest")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--against")
    args = p.parse_args(argv)
    mine = digest(Path(args.checkpoint))
    for extra in ("codec.pth", "tokenizer.json", "config.json"):
        path = Path(args.checkpoint) / extra
        if path.is_file():
            mine[f"file:{extra}"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    Path(args.out).write_text(json.dumps(mine, indent=0, sort_keys=True), encoding="utf-8")
    print(f"{len(mine)} entries -> {args.out}")
    if not args.against:
        return 0
    other = json.loads(Path(args.against).read_text(encoding="utf-8"))
    diff = sorted(k for k in set(mine) | set(other) if mine.get(k) != other.get(k))
    print(f"{len(diff)} of {len(set(mine) | set(other))} differ" + (f", e.g. {diff[:8]}" if diff else ": same weights"))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())

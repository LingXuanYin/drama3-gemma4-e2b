"""Speaker embedding of every reference in a Genshin ref pool, and the similarity threshold that redraw_refs.py uses.

    python datagen/tools/embed_ref_pool.py --ref-pool <pool.jsonl> --out <dir> [--device cpu|cuda] [--threads 8]

Writes <dir>/embeddings.npz (ref_ids: a str array; embeddings: float32, one row per reference, in the order
load_genshin_refs returns them) and <dir>/meta.json:

    pool           absolute path of pool.jsonl
    pool_sha256    sha256 of pool.jsonl
    fingerprint    the embedder's model fingerprint
    count          number of references embedded
    threshold      median cosine similarity over every pair of references of two different characters
    pairs          number of such pairs (the ones the median is taken over)

The embedder is d3eval.speaker.embedder.open_embedder (the official ECAPA-WavLM, the same model as the SIM score).
If it cannot be opened, or fails on a clip, the tool exits with 5 and writes nothing. --device cuda is passed to
open_embedder and nothing else: the GPU lock belongs to the caller, who takes it before running this tool with
--device cuda. The tool does not take a lock itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # datagen/: refs.py
sys.path.insert(0, str(HERE.parents[1] / "eval"))  # d3eval

from d3eval.speaker.audio import read_mono  # noqa: E402
from d3eval.speaker.embedder import SpeakerUnavailable, UnavailableEmbedder, cosine, open_embedder  # noqa: E402
from refs import load_genshin_refs  # noqa: E402

EXIT_ERROR = 1
EXIT_UNAVAILABLE = 5  # open_embedder's callers exit 5 when the speaker model cannot be used


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed_pool(pool: Path, out: Path, *, device: str, threads: int) -> int:
    refs, _report = load_genshin_refs(pool)
    embedder = open_embedder(device=device, threads=threads)
    if isinstance(embedder, UnavailableEmbedder):
        print(f"error: speaker embedder unavailable: {embedder.reason}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    try:
        vectors = [np.asarray(embedder.embed(*read_mono(ref.audio_path)), dtype=np.float32).reshape(-1)
                   for ref in refs]
    except SpeakerUnavailable as exc:
        print(f"error: speaker embedder failed: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    sims = [cosine(vectors[i], vectors[j])
            for i in range(len(refs)) for j in range(i + 1, len(refs))
            if refs[i].speaker != refs[j].speaker]
    if not sims:
        print("error: the pool needs references from at least two characters to set a threshold", file=sys.stderr)
        return EXIT_ERROR
    meta = {
        "pool": pool.resolve().as_posix(),
        "pool_sha256": sha256_file(pool),
        "fingerprint": embedder.fingerprint,
        "count": len(refs),
        "threshold": float(np.median(sims)),
        "pairs": len(sims),
    }
    out.mkdir(parents=True, exist_ok=True)
    npz_tmp = out / f"embeddings.npz.part-{os.getpid()}"
    with open(npz_tmp, "wb") as f:  # a file object: np.savez would add its own .npz to a plain name
        np.savez(f, ref_ids=np.array([ref.ref_id for ref in refs]), embeddings=np.stack(vectors))
    os.replace(npz_tmp, out / "embeddings.npz")
    meta_tmp = out / f"meta.json.part-{os.getpid()}"
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(meta_tmp, out / "meta.json")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Speaker embeddings of a genshin ref pool, with the redraw threshold.")
    parser.add_argument("--ref-pool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    return embed_pool(Path(args.ref_pool), Path(args.out), device=args.device, threads=args.threads)


if __name__ == "__main__":
    sys.exit(main())

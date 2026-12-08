"""Fetch the Chinese part of Ming-Freeform-Audio-Edit: README, the six zh metadata CSVs and their source wavs.

Source: ModelScope (modelscope.cn), dataset inclusionAI/Ming-Freeform-Audio-Edit-Benchmark. The same files are on
Hugging Face (inclusionAI/Ming-Freeform-Audio-Edit-Benchmark, apache-2.0, not gated, commit
c87ba1437e7ed3404db8705eda5f4f7ac6b5b129 when checked). hf-mirror's resolve URLs redirect to a CDN outside the
allowed domains, so ModelScope is the source. Its tree listing gives the size and sha256 of every wav; each
download is checked against them.

Writes under BENCH_ROOT (the benchmarks dir): README.md, meta/..., wavs/<zh wavs>, SHA256SUMS (sha256sum format
for every file fetched here) and fetch_info.json (source, counts, byte total). Metadata-only mode skips the wavs.

    python -m d3eval.ming_fetch [--root <dir>] [--metadata-only] [--jobs 8]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from d3eval.fetch import curl_download, sha256_file
from d3eval.ming_items import BENCH_ROOT, SPLIT_CSV, load_items

MS_REPO = "inclusionAI/Ming-Freeform-Audio-Edit-Benchmark"
MS_REVISION = "master"
MS_BASE = f"https://modelscope.cn/api/v1/datasets/{MS_REPO}/repo"
HF_REFERENCE_COMMIT = "c87ba1437e7ed3404db8705eda5f4f7ac6b5b129"
TMP_DIR = Path("D:/drama3_data/tmp/ming")


def file_url(path: str) -> str:
    return f"{MS_BASE}?Revision={MS_REVISION}&FilePath={quote(path)}"


def tree_url(root: str) -> str:
    return f"{MS_BASE}/tree?Revision={MS_REVISION}&Root={quote(root)}&Recursive=False&PageSize=5000"


def wav_index(bench_root: Path) -> dict[str, dict]:
    """ModelScope's {path: {Size, Sha256}} for every file under wavs/. A short or wrong listing is refused."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    listing = curl_download(tree_url("wavs"), TMP_DIR / "ms_wav_tree.json")
    files = json.loads(Path(listing).read_text(encoding="utf-8"))["Data"]["Files"]
    index = {f["Path"]: {"size": f["Size"], "sha256": f["Sha256"]} for f in files if f.get("Type") == "blob"}
    if len(index) != 2277:
        raise RuntimeError(f"ModelScope lists {len(index)} wavs, expected the benchmark's 2277")
    return index


def fetch_metadata(bench_root: Path) -> list[str]:
    """README and the six zh CSVs. Returns the relative paths fetched."""
    rels = ["README.md"] + [rel for split in SPLIT_CSV for rel in SPLIT_CSV[split].values()]
    for rel in rels:
        curl_download(file_url(rel), bench_root / rel)
    return rels


def fetch_wav(rel: str, expected: dict, bench_root: Path) -> str:
    dst = bench_root / rel
    if dst.is_file() and dst.stat().st_size == expected["size"] and sha256_file(dst) == expected["sha256"]:
        return "present"
    curl_download(file_url(rel), dst)
    if dst.stat().st_size != expected["size"] or sha256_file(dst) != expected["sha256"]:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"{rel}: size or sha256 differs from ModelScope's listing")
    return "fetched"


def fetch(bench_root: Path = BENCH_ROOT, *, metadata_only: bool = False, jobs: int = 8) -> dict:
    started = time.time()
    rels = fetch_metadata(bench_root)
    items = load_items(bench_root)
    wavs = sorted({item.wav.relative_to(bench_root).as_posix() for item in items})
    index = wav_index(bench_root)
    missing = [rel for rel in wavs if rel not in index]
    if missing:
        raise RuntimeError(f"zh wavs not on ModelScope: {missing[:5]}")
    statuses: dict[str, int] = {}
    if not metadata_only:
        (bench_root / "wavs").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for status in pool.map(lambda rel: fetch_wav(rel, index[rel], bench_root), wavs):
                statuses[status] = statuses.get(status, 0) + 1
    fetched = rels + ([] if metadata_only else wavs)
    lines = [f"{sha256_file(bench_root / rel)}  {rel}" for rel in fetched]
    (bench_root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    info = {
        "source": f"modelscope.cn datasets/{MS_REPO} (revision {MS_REVISION} at fetch time)",
        "hf_reference_commit": HF_REFERENCE_COMMIT,
        "license": "apache-2.0",
        "zh_source_wavs": len(wavs),
        "zh_bytes": sum(index[rel]["size"] for rel in wavs),
        "files": len(fetched),
        "wav_status": statuses,
        "metadata_only": metadata_only,
        "elapsed_s": round(time.time() - started, 1),
    }
    (bench_root / "fetch_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m d3eval.ming_fetch", description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    print(json.dumps(fetch(args.root, metadata_only=args.metadata_only, jobs=args.jobs), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

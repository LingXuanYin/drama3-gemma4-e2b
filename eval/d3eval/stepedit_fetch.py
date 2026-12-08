"""Fetch the Step-Audio-Edit benchmark (Chinese subset) from GitHub into BENCH_DIR. Re-runnable.

python -m d3eval.stepedit_fetch [--dest DIR]

Steps: resolve main to a commit sha; read that commit's recursive tree from the GitHub API; download the data
jsonl files, the judge prompt and the scripts, and the reference audio the zh rows point to, from
raw.githubusercontent.com at that commit. Every file is checked against its git blob sha1 from the tree (a file
that already matches is not downloaded again). Writes manifest.json (sha256, sizes, source URLs, commit) and
SHA256SUMS. The repo has no LICENSE file; its README says Apache 2.0, and the manifest records that.

Only public GitHub URLs are requested. No personal data goes into a request.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from d3eval.stepedit import BENCH_DIR, LANG, TASK_FILES, zh_rows
from d3eval.fetch import git_blob_sha1, sha256_file

REPO = "stepfun-ai/Step-Audio-Edit-Benchmark"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}/{{commit}}/{{path}}"
FIXED_FILES = (
    "README.md",
    "data/emotion.jsonl",
    "data/style.jsonl",
    "data/paralingustic.jsonl",
    "script/gemini_prompt.json",
    "script/get_gemini_emotion_style_acc.py",
    "script/get_gemini_paralingustic_score.py",
    "script/gemini_infer.py",
)


def _get_json(session: requests.Session, url: str) -> object:
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def _download(session: requests.Session, url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(4):
        try:
            with session.get(url, timeout=120, stream=True) as resp:
                resp.raise_for_status()
                with open(part, "wb") as f:
                    for block in resp.iter_content(1 << 16):
                        f.write(block)
            part.replace(dst)
            return
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def fetch(dest: Path = BENCH_DIR) -> dict:
    dest = Path(dest)
    session = requests.Session()  # default: honours the proxy variables, which GitHub needs here
    commit = _get_json(session, f"{API}/commits/main")["sha"]
    tree = _get_json(session, f"{API}/git/trees/{commit}?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("GitHub truncated the tree listing; fetch the files by path instead")
    entries = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}

    def want(path: str) -> None:
        entry = entries.get(path)
        if entry is None:
            raise FileNotFoundError(f"{path} is not in {REPO} at {commit}")
        local = dest / path
        if local.is_file() and local.stat().st_size == entry["size"] and git_blob_sha1(local) == entry["sha"]:
            return
        _download(session, RAW.format(commit=commit, path=path), local)
        if git_blob_sha1(local) != entry["sha"]:
            raise IOError(f"{path}: blob sha1 does not match the tree at {commit}")

    for path in FIXED_FILES:
        want(path)
    # zh rows decide which reference audio is needed; en rows are not fetched.
    audio = sorted({row["prompt_audio"] for task in TASK_FILES for row in zh_rows(dest, task)})
    for path in audio:
        want(path)

    files = {}
    for path in (*FIXED_FILES, *audio):
        local = dest / path
        files[path] = {
            "bytes": local.stat().st_size,
            "sha256": sha256_file(local),
            "git_blob_sha1": entries[path]["sha"],
            "url": RAW.format(commit=commit, path=path),
        }
    manifest = {
        "repo": f"https://github.com/{REPO}",
        "commit": commit,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license": "README.md says Apache 2.0 and links a LICENSE file; the repo tree at this commit has no LICENSE file",
        "lang": LANG,
        "files": files,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "SHA256SUMS").write_text(
        "".join(f"{info['sha256']}  {path}\n" for path, info in sorted(files.items())), encoding="utf-8")
    print(f"{len(files)} files at commit {commit[:12]} in {dest}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=BENCH_DIR)
    args = parser.parse_args(argv)
    fetch(args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

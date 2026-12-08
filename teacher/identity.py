"""教师 checkpoint 目录的身份文件 teacher_identity.json。

身份文件记下这个目录从哪个源 revision 来、用哪一版量化脚本、权重在哪一刻生成的，以及目录里每个普通文件的
sha256。revision 由源 revision 加上权重、config 等文件的哈希算出：改文档（README.md、LICENSE、quant_stats.json）
不换身份，改了分片或 config 就换。

只用标准库：服务、批量生成、rounds 都会 import 它，不能把 torch 拖进来。

CLI：
  python -m teacher.identity --checkpoint DIR --quantize-commit SHA [--note TEXT] [--force]
      写身份文件（先写临时文件再原子替换），打印 revision。已存在就拒绝，除非 --force。
  python -m teacher.identity --checkpoint DIR --check
      重新哈希，和身份文件比对：一致打印 revision、退出 0；不一致列出改了、缺了、多出来的文件，退出 1。

read_revision(DIR)：有身份文件就返回它的 revision，身份文件坏了报错而不回退；没有身份文件时沿用旧行为，
返回源目录 download_manifest.json 的 hf_revision，再没有就 None。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

IDENTITY_NAME = "teacher_identity.json"
FORMAT_VERSION = 1
QUANTIZE_SCRIPT = "teacher/quantize_v2.py"
SOURCE_MANIFEST = "source_download_manifest.json"
LEGACY_MANIFEST = "download_manifest.json"  # the source directory's name for it, before quantize_v2 renames it
UNDIGESTED = frozenset({"README.md", "LICENSE", "quant_stats.json"})  # docs and stats: not part of the revision
CHUNK = 8 << 20


class IdentityError(ValueError):
    """A refusal, or an identity file that cannot be read. A ValueError, so the CLIs that already report
    ValueError as a usage error (exit 2) report it the same way."""


def _hash_file(path: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def _inventory(directory: Path) -> dict:
    """Every regular file at the top of the directory except the identity file, in name order."""
    files = {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if path.name != IDENTITY_NAME and ".part" not in path.suffix and path.is_file():
            files[path.name] = _hash_file(path)
    return files


def _revision(source_hf_revision: str, files: dict) -> str:
    lines = "".join(f"{name}:{files[name]['sha256']}\n" for name in sorted(files) if name not in UNDIGESTED)
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    return f"{source_hf_revision[:12]}-int4-{digest[:12]}"


def _source(directory: Path) -> tuple[str, str]:
    path = directory / SOURCE_MANIFEST
    if not path.is_file():
        raise IdentityError(f"{SOURCE_MANIFEST} is missing from {directory}; the source revision cannot be recorded")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise IdentityError(f"{path} cannot be read as JSON: {error}") from None
    source = doc.get("source") if isinstance(doc, dict) else None
    hf_revision = doc.get("hf_revision") if isinstance(doc, dict) else None
    if not (isinstance(source, str) and source and isinstance(hf_revision, str) and hf_revision):
        raise IdentityError(f"{path} needs a non-empty string source and hf_revision")
    return source, hf_revision


def build_identity(directory: Path, *, quantize_commit: str, note: str | None = None) -> dict:
    """The identity document for the directory as it is now. Writes nothing."""
    source, hf_revision = _source(directory)
    shards = [path for path in directory.glob("model-*.safetensors") if path.is_file()]
    if not shards:
        raise IdentityError(f"no model-*.safetensors shards in {directory}; there are no weights to identify")
    files = _inventory(directory)  # hashed before anything is written, so the new file never lands in it
    newest = max(path.stat().st_mtime for path in shards)
    return {
        "format_version": FORMAT_VERSION,
        "revision": _revision(hf_revision, files),
        "source": source,
        "source_hf_revision": hf_revision,
        "quantize_script": QUANTIZE_SCRIPT,
        "quantize_commit": quantize_commit,
        "note": note,
        "generated_at": datetime.fromtimestamp(newest, tz=timezone.utc).isoformat(timespec="seconds"),
        "files": files,
    }


def write_identity(directory: Path, *, quantize_commit: str, note: str | None = None, force: bool = False) -> dict:
    target = directory / IDENTITY_NAME
    if target.exists() and not force:
        raise IdentityError(f"{target} already exists; pass --force to replace it")
    doc = build_identity(directory, quantize_commit=quantize_commit, note=note)
    part = target.with_name(f"{target.name}.part-{os.getpid()}")
    try:
        with open(part, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return doc


def _identity_doc(directory: Path) -> dict:
    path = directory / IDENTITY_NAME
    if not path.exists():
        raise IdentityError(f"no {IDENTITY_NAME} in {directory}; write it first")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise IdentityError(f"{path} cannot be read: {error}") from None
    if not isinstance(doc, dict):
        raise IdentityError(f"{path} is not a JSON object")
    return doc


def read_revision(checkpoint_dir) -> str | None:
    """The checkpoint's revision: the identity file's if it has one, else the hf_revision of a source directory's
    download_manifest.json, else None. A broken identity file is an error, never a reason to fall back."""
    directory = Path(checkpoint_dir)
    if (directory / IDENTITY_NAME).exists():
        revision = _identity_doc(directory).get("revision")
        if not isinstance(revision, str) or not revision:
            raise IdentityError(f"{directory / IDENTITY_NAME} has no revision")
        return revision
    manifest = directory / LEGACY_MANIFEST
    if not manifest.is_file():
        return None
    with open(manifest, encoding="utf-8") as handle:
        return json.load(handle).get("hf_revision")


def check_identity(directory: Path) -> list[str]:
    """What differs between the directory and its identity file: changed, missing and extra files.
    Empty when they agree."""
    recorded = _identity_doc(directory).get("files")
    if not isinstance(recorded, dict):
        raise IdentityError(f"{directory / IDENTITY_NAME} has no files; it cannot be checked")
    actual = _inventory(directory)
    problems = []
    for name in sorted(set(recorded) | set(actual)):
        if name not in actual:
            problems.append(f"missing: {name}")
        elif name not in recorded:
            problems.append(f"extra: {name}")
        elif actual[name] != recorded[name]:
            problems.append(f"changed: {name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m teacher.identity",
        description="Write or check the teacher_identity.json of a checkpoint directory.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint directory")
    parser.add_argument("--quantize-commit", help="commit of teacher/quantize_v2.py that produced the directory (required to write)")
    parser.add_argument("--note", help="free text kept in the identity file")
    parser.add_argument("--force", action="store_true", help="replace an existing identity file")
    parser.add_argument("--check", action="store_true", help="re-hash the directory and compare it with the identity file")
    args = parser.parse_args(argv)
    if args.check:
        if args.quantize_commit is not None or args.note is not None or args.force:
            parser.error("--check takes only --checkpoint")
        try:
            problems = check_identity(args.checkpoint)
            revision = read_revision(args.checkpoint)
        except IdentityError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if problems:
            print("\n".join(problems))
            print(f"error: {len(problems)} file(s) differ from {IDENTITY_NAME}", file=sys.stderr)
            return 1
        print(revision)
        return 0
    if not args.quantize_commit:
        parser.error("--quantize-commit is required to write the identity file")
    try:
        doc = write_identity(args.checkpoint, quantize_commit=args.quantize_commit, note=args.note, force=args.force)
    except IdentityError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(doc["revision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

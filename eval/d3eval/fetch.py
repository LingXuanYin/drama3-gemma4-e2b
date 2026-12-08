"""Downloads, integrity checks and archive handling for the asset fetcher.

Mirror-only. Sessions ignore HTTP(S)_PROXY and NO_PROXY (trust_env=False). direct_env() and
apply_direct_env() remove the proxy variables and set NO_PROXY=*, so child processes and libraries
connect directly too. git_env() is the one place that sets the proxy: git operations on the official repo.

Pinned files: ensure_pinned_file() and fetch_pinned_hf_file() check a file against d3eval.pins. An existing
file that does not match is never replaced; the caller gets PinMismatch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable, Mapping
from urllib.parse import quote, urljoin

import requests

from d3eval.paths import OFFICIAL_CLONE_PROXY
from d3eval.pins import FilePin, PinMismatch, require_equal

_CHUNK = 1 << 20  # hashing block size
_READ = 1 << 16  # download read size: on a slow link the file grows steadily, not in 1 MiB jumps
_REPORT_EVERY = 64 << 20  # progress callback interval, bytes
_PROXY_NAMES = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}

Progress = Callable[[int, "int | None"], None]


class UnsafeArchive(ValueError):
    """An archive member would land outside the destination directory."""


class MissingOnMirror(RuntimeError):
    """The mirror does not have the item at the pinned revision. Nothing else is tried."""


def strip_proxy_env(environ: dict | None = None) -> list[str]:
    """Remove proxy variables (any case) from environ, default os.environ. Returns the names removed."""
    env = os.environ if environ is None else environ
    removed = [key for key in list(env) if key.upper() in _PROXY_NAMES]
    for key in removed:
        del env[key]
    return removed


def direct_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment for a process that must connect directly.

    No proxy variables (any case), and NO_PROXY=* as well: without it, libraries that read the environment
    fall back to the Windows registry proxy. base defaults to os.environ and is not modified.
    """
    env = dict(os.environ if base is None else base)
    for key in [key for key in env if key.upper() in _PROXY_NAMES]:
        del env[key]
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    return env


def apply_direct_env(environ: dict | None = None) -> list[str]:
    """direct_env() in place on environ (default os.environ). Returns the proxy names removed."""
    env = os.environ if environ is None else environ
    removed = strip_proxy_env(env)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    return removed


def git_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment for git operations on the official repo: through the proxy.

    The proxy variables are set to OFFICIAL_CLONE_PROXY, and NO_PROXY (any case) is removed, because
    NO_PROXY=* would make git bypass the proxy. base defaults to os.environ and is not modified.
    """
    env = dict(os.environ if base is None else base)
    for key in [key for key in env if key.upper() in _PROXY_NAMES or key.upper() == "NO_PROXY"]:
        del env[key]
    env["HTTP_PROXY"] = OFFICIAL_CLONE_PROXY
    env["HTTPS_PROXY"] = OFFICIAL_CLONE_PROXY
    return env


def make_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # no proxy variables and no NO_PROXY: connect directly
    return session


def is_permanent(exc: BaseException) -> bool:
    """A 4xx answer other than 429 will not change on retry, so fail at once."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return isinstance(exc, requests.HTTPError) and status is not None and 400 <= status < 500 and status != 429


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_dir(model_dir: Path) -> dict[str, tuple[int, str]]:
    """{相对路径（正斜杠）: (字节数, sha256)}，目录里每个文件一项。pins.paraformer_problems 的输入。"""
    return {p.relative_to(model_dir).as_posix(): (p.stat().st_size, sha256_file(p))
            for p in sorted(model_dir.rglob("*")) if p.is_file()}


def git_blob_sha1(path: Path) -> str:
    """The object id git (and the Hugging Face tree API) gives a non-LFS file."""
    size = Path(path).stat().st_size
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_entry(path: Path, entry: Mapping) -> bool:
    """True if the local file matches a Hugging Face tree entry (LFS sha256, else git blob sha1)."""
    path = Path(path)
    if not path.is_file():
        return False
    lfs = entry.get("lfs")
    if lfs:
        return path.stat().st_size == lfs["size"] and sha256_file(path) == lfs["oid"]
    return path.stat().st_size == entry["size"] and git_blob_sha1(path) == entry["oid"]


def download_resumable(
    url: str,
    dst: Path,
    *,
    session: requests.Session | None = None,
    timeout: tuple[float, float] = (30.0, 300.0),
    attempts: int = 3,
    progress: Progress | None = None,
) -> Path:
    """Fetch url into dst.

    Bytes go to dst + ".part" and are renamed only after the advertised length has arrived, so a
    half-written file is never mistaken for a finished one. A leftover .part is resumed with an
    HTTP Range request when the server supports it. progress(done, total) is called about every 64 MB.
    """
    dst = Path(dst)
    session = session or make_session()
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return _download_once(url, dst, session, timeout, progress)
        except (requests.RequestException, IOError) as exc:
            if is_permanent(exc):
                raise
            last = exc
            time.sleep(2 * (attempt + 1))
    raise IOError(f"giving up on {url} after {attempts} attempts: {last!r}")


def _download_once(url: str, dst: Path, session: requests.Session, timeout, progress: Progress | None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"

    with session.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code == 416 and start:
            # The .part already holds everything the server has.
            os.replace(part, dst)
            return dst
        resp.raise_for_status()
        length = resp.headers.get("Content-Length")
        if resp.status_code == 206 and start:
            mode = "ab"
            total = start + int(length) if length is not None else None
        else:
            # The server ignored Range (or there was nothing to resume): start over.
            mode = "wb"
            start = 0
            total = int(length) if length is not None else None

        written = 0
        last_report = 0
        with open(part, mode) as handle:
            for chunk in resp.iter_content(chunk_size=_READ):
                if chunk:
                    handle.write(chunk)
                    written += len(chunk)
                    if progress and written - last_report >= _REPORT_EVERY:
                        last_report = written
                        progress(start + written, total)

    final_size = start + written
    if total is not None and final_size != total:
        raise IOError(f"{url}: got {final_size} bytes, expected {total}; kept {part} for resume")
    os.replace(part, dst)
    return dst


# --- Hugging Face (through the mirror) ----------------------------------------------------------

def hf_resolve_url(endpoint: str, repo_type: str, repo_id: str, path: str, revision: str = "main") -> str:
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"{endpoint}/{prefix}{repo_id}/resolve/{revision}/{quote(path)}"


def _get_json(session: requests.Session, url: str, attempts: int = 6) -> tuple[object, str]:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = session.get(url, timeout=(30, 120))
            resp.raise_for_status()
            return resp.json(), resp.headers.get("Link", "")
        except (requests.RequestException, ValueError) as exc:
            if is_permanent(exc):
                raise
            last = exc
            time.sleep(3 * (attempt + 1))
    raise IOError(f"GET {url} failed after {attempts} attempts: {last!r}")


def hf_repo_commit(endpoint: str, repo_type: str, repo_id: str, session: requests.Session) -> str:
    data, _ = _get_json(session, f"{endpoint}/api/{repo_type}s/{repo_id}")
    return data["sha"]


def hf_list_tree(endpoint: str, repo_type: str, repo_id: str, session: requests.Session,
                 revision: str = "main") -> list[dict]:
    """Every entry of the repo tree at revision, following the Link header across pages (1000 per page)."""
    url = f"{endpoint}/api/{repo_type}s/{repo_id}/tree/{revision}?recursive=true"
    entries: list[dict] = []
    while url:
        page, link = _get_json(session, url)
        entries.extend(page)
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return entries


def find_entry(entries: Iterable[dict], path: str) -> dict | None:
    for entry in entries:
        if entry.get("type") == "file" and entry.get("path") == path:
            return entry
    return None


# --- ModelScope (through the direct connection) --------------------------------------------------

def modelscope_resolve_url(repo_id: str, revision: str, path: str) -> str:
    """A file of a ModelScope model at a revision (a commit id or a branch name)."""
    return f"https://www.modelscope.cn/models/{repo_id}/resolve/{revision}/{quote(path)}"


# --- PyPI (through the Tsinghua mirror) ---------------------------------------------------------

def pypi_sdist(index_url: str, project: str, version: str, session: requests.Session) -> tuple[str, str]:
    """(download url, sha256) of a project's sdist, read from the mirror's simple index."""
    resp = session.get(f"{index_url}/{project}/", timeout=(30, 120))
    resp.raise_for_status()
    name = re.escape(project.replace("-", "_"))
    pattern = rf'href="([^"]*{name}-{re.escape(version)}\.tar\.gz)#sha256=([0-9a-f]{{64}})"'
    match = re.search(pattern, resp.text, flags=re.IGNORECASE) or re.search(
        rf'href="([^"]*{re.escape(project)}-{re.escape(version)}\.tar\.gz)#sha256=([0-9a-f]{{64}})"', resp.text
    )
    if not match:
        raise RuntimeError(f"no sdist for {project}=={version} on {index_url}")
    return urljoin(f"{index_url}/{project}/", match.group(1)), match.group(2)


# --- archives -----------------------------------------------------------------------------------

def validate_members(names: Iterable[str]) -> list[str]:
    """Reject absolute paths, drive letters and '..' before anything is written to disk."""
    checked: list[str] = []
    for raw in names:
        posix = PurePosixPath(raw.replace("\\", "/"))
        windows = PureWindowsPath(raw)
        if posix.is_absolute() or windows.drive or windows.anchor or ".." in posix.parts:
            raise UnsafeArchive(f"refusing archive member {raw!r}")
        checked.append(raw)
    return checked


def archive_members(archive: Path) -> list[str]:
    archive = Path(archive)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            return [info.filename for info in zf.infolist()]
    with tarfile.open(archive, "r:*") as tf:
        return [member.name for member in tf.getmembers()]


def safe_extract(archive: Path, dest: Path) -> list[str]:
    """Extract a zip or tar archive into dest after validating every member name.

    dest must not already contain files; the caller decides what counts as fresh.
    """
    archive = Path(archive)
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    names = validate_members(archive_members(archive))
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise UnsafeArchive(f"refusing link member {member.name!r}")
            tf.extractall(dest, filter="data")
    return names


# Windows' own curl. requests stalled at zero bytes on the threaded HF transfers here, while a fresh
# curl run streamed; curl also resumes, retries, and aborts stalled connections (speed limit below).
CURL_EXE = r"C:\Windows\System32\curl.exe" if os.path.exists(r"C:\Windows\System32\curl.exe") else "curl"


def curl_download(url: str, dst: Path, *, attempts: int = 6) -> Path:
    """Fetch url into dst with curl, resuming from dst + ".part". Renamed into place only on exit 0.

    --noproxy '*' keeps the proxy out. A connection slower than 1 KB/s for 120 s is aborted, and the
    next attempt resumes from the .part file. A 4xx answer (curl exit 22) is not retried.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    last = ""
    for attempt in range(attempts):
        cmd = [
            CURL_EXE, "--noproxy", "*", "--location", "--fail", "--silent", "--show-error",
            "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "120",
            "--retry", "3", "--retry-delay", "5", "--retry-connrefused",
            "--continue-at", "-", "--output", str(part), url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0:
            os.replace(part, dst)
            return dst
        last = f"curl exit {proc.returncode}: {proc.stderr.strip()[:300]}"
        if proc.returncode == 22 and "416" in proc.stderr and part.exists():
            # The range starts past the end: the .part already holds everything the server has.
            os.replace(part, dst)
            return dst
        if proc.returncode == 22:  # other HTTP error with --fail: the mirror's answer will not change
            raise IOError(f"{url}: {last}")
        if proc.returncode == 33:  # server ignored the Range header: the .part cannot be resumed
            part.unlink(missing_ok=True)
        if attempt < attempts - 1:
            time.sleep(3 * (attempt + 1))
    raise IOError(f"giving up on {url} after {attempts} attempts: {last}")


def file_problems(path: Path, pin: FilePin) -> list[str]:
    """Why the local file is not the pinned one, as short reasons. Empty when it is."""
    size = Path(path).stat().st_size
    problems: list[str] = []
    if pin.size is not None and size != pin.size:
        problems.append(f"{size} bytes, pinned {pin.size}")
    if pin.sha256 is not None and not problems:  # a file of the wrong size is not worth hashing
        got = sha256_file(path)
        if got != pin.sha256:
            problems.append(f"sha256 {got[:12]}..., pinned {pin.sha256[:12]}...")
    return problems


def ensure_pinned_file(url: str, dst: Path, pin: FilePin) -> str:
    """Make dst the pinned file. Returns "verified" (already there and matching) or "downloaded".

    An existing file is only checked: a mismatch raises PinMismatch and the file stays where it is.
    A new download that does not match is removed and raises PinMismatch.
    """
    dst = Path(dst)
    if dst.exists():
        problems = file_problems(dst, pin)
        if problems:
            raise PinMismatch(f"{dst} exists and is not the pinned file ({'; '.join(problems)}); "
                              f"left as it is. Move it aside to fetch the pinned file again")
        return "verified"
    curl_download(url, dst)
    problems = file_problems(dst, pin)
    if problems:
        dst.unlink(missing_ok=True)
        raise PinMismatch(f"{url} gave a different file ({'; '.join(problems)}); removed")
    return "downloaded"


def fetch_pinned_hf_file(endpoint: str, repo_type: str, repo_id: str, filename: str, dst: Path,
                         pin: FilePin, session: requests.Session | None = None) -> str:
    """Put one LFS file of a Hugging Face repo at dst, at the commit and digest in pin.

    An existing file is checked locally with no request. Otherwise the tree at pin.commit must list the
    pinned sha256 and size before anything is downloaded. Returns "verified" or "downloaded".
    """
    dst = Path(dst)
    if dst.exists():
        return ensure_pinned_file("", dst, pin)
    session = session or make_session()
    where = f"{repo_type} {repo_id} at {pin.commit[:10]} on {endpoint}"
    try:
        entries = hf_list_tree(endpoint, repo_type, repo_id, session, revision=pin.commit)
    except requests.HTTPError as exc:
        raise MissingOnMirror(f"{where} is not served ({exc})") from exc
    entry = find_entry(entries, filename)
    if entry is None:
        raise MissingOnMirror(f"{filename} is not in {where} (its tree has {len(entries)} entries)")
    lfs = entry.get("lfs")
    require_equal(f"{filename} sha256 in {where}", lfs["oid"] if lfs else None, pin.sha256)
    require_equal(f"{filename} size in {where}", entry["size"], pin.size)
    url = hf_resolve_url(endpoint, repo_type, repo_id, filename, revision=pin.commit)
    return ensure_pinned_file(url, dst, pin)


# --- the official repo's checkout ----------------------------------------------------------------

def git_text(repo: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    """stdout of one git command run in repo, trailing whitespace removed. Raises if git fails."""
    result = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                            text=True, encoding="utf-8", errors="replace",
                            env=None if env is None else dict(env))
    return result.stdout.rstrip()


def checkout_pinned(repo: Path, commit: str) -> None:
    git_text(repo, "checkout", "--detach", "--quiet", commit)


def submodule_problems(status: str) -> list[str]:
    """Lines of `git submodule status`. A leading space is at the recorded commit. A + (another commit is
    checked out), a - (not initialized) and a U (conflict) are problems."""
    return [f"submodule not at its pinned commit: {line.strip()}"
            for line in status.splitlines() if line[:1] in ("+", "-", "U")]


def checkout_problems(repo: Path, commit: str) -> list[str]:
    """Why the checkout is not the pinned one: HEAD, tracked edits, submodules. Empty when it is."""
    problems: list[str] = []
    head = git_text(repo, "rev-parse", "HEAD").strip()
    if head != commit:
        problems.append(f"HEAD is {head}, pinned {commit}")
    changed = git_text(repo, "status", "--porcelain", "--untracked-files=no")
    if changed:
        problems.append("tracked files changed: " + "; ".join(line.strip() for line in changed.splitlines()[:5]))
    problems += submodule_problems(git_text(repo, "submodule", "status"))
    return problems


def dump_json(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

"""运行目录的读写。生成端和打分端共用这一个模块。

<run_dir>/
  run.json          {backend, backend_url, model_tag, dataset, sampling, created_at, git_commit}
  requests.jsonl    每行一个请求（request_row 的形状）
  results.jsonl     每行一次尝试的结果：{id, status: ok|error, wav, finish_reason, completion_tokens,
                    sample_rate, duration_s, elapsed_s, error_kind, attempts, error}。
                    同一 id 以最后一行为准；attempts 是这个 id 累计发出去的请求次数（续跑累加）。
                    error_kind：rejected（4xx）| not_started（确定没开始生成）| server_or_unknown
  wavs/<id>.wav
  run.lock          生成进程持有的独占锁（内容是持有者的 pid）。正常结束和异常退出时删除；
                    进程被杀时会留下，要确认没有别的进程在跑后手动删。
  scores/*.jsonl, summary.json   （打分端写）

写入约定（进程可能被直接杀掉，Windows 上不会跑任何收尾代码）：
- 整文件的 JSON（run.json、summary.json）和 wav：先写临时文件，再 os.replace。
- jsonl 追加：一次 write 写完整的若干行（每行以换行结尾），然后 flush + fsync。
- 打开追加前，如果文件末尾没有换行：能解析成 JSON 对象的保留并补上换行；否则截掉这段残行。
- 读 jsonl 时，最后一行没有换行且不是合法 JSON 的视为写到一半的残行忽略；中间的坏行报错。

所有文件 utf-8，JSON 不转义中文（ensure_ascii=False）。路径写进 jsonl 时用 as_posix()。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from d3eval.tts import EvalItem

RUN_JSON = "run.json"
REQUESTS_JSONL = "requests.jsonl"
RESULTS_JSONL = "results.jsonl"
WAVS_DIR = "wavs"
SCORES_DIR = "scores"
SUMMARY_JSON = "summary.json"
LOCK_FILE = "run.lock"

_TAIL_CHUNK = 64 * 1024


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def write_json_atomic(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(_dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_bytes_atomic(path: str | os.PathLike, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part-{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _tail_start(f, size: int) -> int:
    """返回最后一个换行之后的位置（没有换行就是 0）。"""
    pos = size
    while pos > 0:
        step = min(_TAIL_CHUNK, pos)
        f.seek(pos - step)
        chunk = f.read(step)
        idx = chunk.rfind(b"\n")
        if idx != -1:
            return pos - step + idx + 1
        pos -= step
    return 0


def _is_json_object(raw: bytes) -> bool:
    try:
        return isinstance(json.loads(raw.decode("utf-8")), dict)
    except (UnicodeDecodeError, ValueError):
        return False


def _repair_tail(f) -> None:
    f.seek(0, os.SEEK_END)
    size = f.tell()
    if size == 0:
        return
    f.seek(size - 1)
    if f.read(1) == b"\n":
        return
    start = _tail_start(f, size)
    f.seek(start)
    tail = f.read(size - start)
    if _is_json_object(tail):
        f.write(b"\n")  # 完整的一条，只是没写换行：保留
    else:
        f.truncate(start)  # 写到一半的残行：丢掉，对应的 id 下次会重跑


def append_jsonl_many(path: str | os.PathLike, rows: list[dict]) -> None:
    """一次打开、一次写入、一次 fsync 追加多行。没有新行时什么都不做。"""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(_dumps(row) + "\n" for row in rows).encode("utf-8")
    with open(path, "a+b") as f:
        _repair_tail(f)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def append_jsonl(path: str | os.PathLike, row: dict) -> None:
    append_jsonl_many(path, [row])


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    rows: list[dict] = []
    for index, raw in enumerate(lines):
        if not raw.strip():
            continue
        is_last = index == len(lines) - 1
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            if is_last:
                continue  # 写到一半的残行（还没补换行）
            raise ValueError(f"{path}: line {index + 1} is not valid JSON")
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {index + 1} is not a JSON object")
        rows.append(row)
    return rows


def request_row(item: EvalItem) -> dict[str, Any]:
    req = item.request
    return {
        "id": req.id,
        "text": req.text,
        "references": [
            {"audio_path": Path(c.audio_path).as_posix(), "text": c.text} for c in req.references
        ],
        "previous_takes": [
            {"audio_path": Path(c.audio_path).as_posix(), "text": c.text}
            for c in req.previous_takes
        ],
        "sampling": asdict(req.sampling),
        "meta": dict(item.meta),
    }


class RunLockedError(RuntimeError):
    """运行目录已经被另一个生成进程占着（或者上次被杀后留下了锁）。"""


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


class RunLock:
    """运行目录的独占锁：O_CREAT|O_EXCL 创建，写入持有者的 pid。用作 with 上下文。

    只有自己创建成功的锁才会在退出时删除；创建失败（别人占着）不碰对方的锁。
    """

    def __init__(self, run_dir: str | os.PathLike) -> None:
        self.path = Path(run_dir) / LOCK_FILE
        self._held = False

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RunLockedError(
                f"运行目录已被锁住：{self.path.parent}（锁文件内容：{self._holder()}）。"
                f"确认没有别的进程在跑后，手动删除 {self.path} 再重试。"
            ) from None
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            _remove_quietly(self.path)
            raise
        try:
            with handle:
                handle.write(f"pid={os.getpid()} started={started}\n")
        except BaseException:
            _remove_quietly(self.path)  # 内容没写进去：不留下残缺的锁，删掉再抛出
            raise
        self._held = True
        return self

    def __exit__(self, *exc_info) -> None:
        if self._held:
            self._held = False
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def _holder(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8").strip() or "unknown"
        except OSError:
            return "unknown"


class RunDir:
    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)

    @property
    def run_json(self) -> Path:
        return self.path / RUN_JSON

    @property
    def requests_path(self) -> Path:
        return self.path / REQUESTS_JSONL

    @property
    def results_path(self) -> Path:
        return self.path / RESULTS_JSONL

    @property
    def wavs_dir(self) -> Path:
        return self.path / WAVS_DIR

    @property
    def scores_dir(self) -> Path:
        return self.path / SCORES_DIR

    @property
    def summary_path(self) -> Path:
        return self.path / SUMMARY_JSON

    def wav_relpath(self, item_id: str) -> str:
        """results.jsonl 的 wav 字段：相对运行目录，正斜杠。"""
        return f"{WAVS_DIR}/{item_id}.wav"

    def wav_path(self, item_id: str) -> Path:
        return self.path / WAVS_DIR / f"{item_id}.wav"

    def read_run(self) -> dict[str, Any] | None:
        if not self.run_json.exists():
            return None
        return json.loads(self.run_json.read_text(encoding="utf-8"))

    def write_run(self, run: dict[str, Any]) -> None:
        write_json_atomic(self.run_json, run)

    def read_requests(self) -> list[dict]:
        return read_jsonl(self.requests_path)

    def append_requests(self, rows: list[dict]) -> None:
        append_jsonl_many(self.requests_path, rows)

    def read_results(self) -> list[dict]:
        return read_jsonl(self.results_path)

    def latest_results(self) -> dict[str, dict]:
        """每个 id 的最后一行。"""
        latest: dict[str, dict] = {}
        for row in self.read_results():
            latest[row["id"]] = row
        return latest

    def append_result(self, row: dict) -> None:
        append_jsonl(self.results_path, row)

    def write_wav(self, item_id: str, data: bytes) -> str:
        write_bytes_atomic(self.wav_path(item_id), data)
        return self.wav_relpath(item_id)


def parse_shard(text: str) -> tuple[int, int]:
    """「i/N」（0 <= i < N）。给 argparse 用：不合法就抛 ValueError。"""
    head, sep, tail = text.partition("/")
    if not sep or not head.isdigit() or not tail.isdigit() or int(tail) < 1 or int(head) >= int(tail):
        raise ValueError(f"--shard must be i/N with 0 <= i < N; got {text!r}")
    return int(head), int(tail)


def in_shard(request_id: str, shard: tuple[int, int]) -> bool:
    """id 属于分片 (i, N)：int(sha256(id) 的十六进制, 16) % N == i。各分片互不相交，合起来覆盖全部 id。"""
    i, n = shard
    return int(hashlib.sha256(request_id.encode("utf-8")).hexdigest(), 16) % n == i


def shard_rows(rows: list[dict], shard: tuple[int, int] | None) -> list[dict]:
    """shard 为 None 时原样返回；否则只留属于该分片的请求行。"""
    if shard is None:
        return rows
    return [row for row in rows if in_shard(row["id"], shard)]

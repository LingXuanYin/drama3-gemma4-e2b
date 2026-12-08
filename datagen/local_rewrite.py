#!/usr/bin/env python3
"""Rewrite the tasks of a request set with the local model, and check every rewrite with the apply rules.

  python datagen/local_rewrite.py run    --dir D:/drama3_data/datagen/stats-local
  python datagen/local_rewrite.py report --dir D:/drama3_data/datagen/stats-local
  python datagen/local_rewrite.py prompt --dir <dir> --task-id stats-pt-0007

run reads rewrite_tasks.jsonl and runs the types in --types (default point_tag,continuation_edit; multi_speaker only
when named). For each task not yet in rewrites.jsonl it asks the model; a rewrite that fails the checks of
datagen/rewrite.py is sent back with the reason, up to --max-retries times. rewrites.jsonl gets one row per task (the
last text, accepted or not; a reply cut off at the token limit is an empty text); attempts.jsonl gets one line per
finished task with every attempt and its verdict. Once every task has its row, the apply and retry steps of
build_requests.py run on rewrites.jsonl and on any rewrites_retry*.jsonl beside it (a hand retry wins over the first
pass), when the directory holds a plan. local_report.json summarises the first try and the retries by type. An
interrupted run resumes: the tasks already in rewrites.jsonl are skipped, and a torn last line is dropped.

The model is llama-server on one card: the A100 by default, or the V100 when --gpu-uuid (or D3_GPU_UUID) names it. A
run checks the card first: it must be named for the card (the A100 is NVIDIA DRIVE-PG199-PROD on this box), be readable,
and have the memory the model loads into with 2 GiB free on top. A card that fails this refuses the run and writes
nothing. Then the run takes the card's lock file
(a100.lock or v100.lock: one line, who, what, until when, and the tool's PID, so a leftover lock can be judged) and
refuses to start if the lock is held or another process is on the card. With --lock-held LINE the caller already holds
the lock: the run only checks that the lock file holds exactly LINE (surrounding whitespace ignored), and it neither
takes nor removes the lock. The server is pinned to the card and runs in a job object that is killed when this process
ends, so a killed run leaves no server on the card. It must compute on the card: a server that does not is refused,
since there is no CPU fallback. The run stops, keeping what it wrote, if another process shows up on the card, or on a
worker error or Ctrl+C, and it stops its own server only. A stopped run applies nothing: the rerun applies once every
task is done. A server that never comes up writes nothing.

Exit codes: 0 done, 2 refused (bad input or files, an unknown card, a CUDA_VISIBLE_DEVICES for another card, or apply
failed), 3 lock held or card busy, 4 card or model service error (unreadable, misnamed, not computing on the card, or a
server that never came up), 130 interrupted (Ctrl+C).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))

import build_requests as br  # noqa: E402
import rewrite as rw  # noqa: E402
from corpus import count_chars  # noqa: E402

EXIT_OK, EXIT_REFUSED, EXIT_BUSY, EXIT_SERVICE, EXIT_INTERRUPTED = 0, 2, 3, 4, 130

A100_UUID = "GPU-00000000-0000-0000-0000-000000000100"
V100_UUID = "GPU-00000000-0000-0000-0000-000000000200"
DEFAULT_GPU_UUID = A100_UUID  # unless --gpu-uuid or D3_GPU_UUID names the V100
DATA_ROOT = Path("D:/drama3_data")
DEFAULT_MODEL = DATA_ROOT / "models" / "rewriter" / "Qwen3-14B-Q4_K_M.gguf"
DEFAULT_LLAMA = Path("O:/Qwen3.8-27B-Deploy/bin/llama-cuda12.4/llama-server.exe")
DEFAULT_TMP = DATA_ROOT / "cache" / "tmp"
DEFAULT_LOG_DIR = Path("D:/drama3_repo/.tmp/d3-eval/rewriter")
INSTRUCTIONS = HERE / "REWRITE_INSTRUCTIONS.md"
DEFAULT_PORT = 8411
DEFAULT_MAX_RETRIES = 3
DEFAULT_TYPES = "point_tag,continuation_edit"  # multi_speaker runs only when named with --types
LONG_TEXT = 60  # characters: a longer point-tag text gets 2 to 3 tags
MODEL_LOAD_MIB = 11 * 1024  # Qwen3-14B Q4_K_M loads at about 11 GiB
MIN_HEADROOM_MIB = 2048  # 2 GiB: must stay free on top of the model load, and during the run
IDLE_USED_MIB = 512
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen3's recommended non-thinking settings
MODEL_NAME = "qwen3-14b"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
REASON_CUT = re.compile(r"; | \(|: |\(")

SECTION_OF = {"point_tag": "3.", "multi_speaker": "4.", "continuation_edit": "5."}
HEAD = ("你是中文朗读训练数据的改写员。下面的规则是唯一的标准（来自 datagen/REWRITE_INSTRUCTIONS.md）。"
        "改写结果会被程序逐条校验，不合格的会被拒收，并告诉你原因让你重写。"
        "只输出改写结果本身：一行，不加引号、解释、编号或 Markdown。")
REMINDER = {
    "point_tag": ("容易出错的地方：标签放在句中的停顿处（逗号之后、词与词之间），放在它影响的那几个字之前，不插进一个词"
                  "的中间。最后一个标签后面必须还有要念的字：不能落在句末，也不能只剩标点。原文超过 60 个字的，放 2 到 3 个，"
                  "分散在不同的停顿处。种类按这句话的语境从词表里选（笑、叹气、停顿、倒吸气、清嗓子、犹豫、咳嗽），"
                  "不要总是用 pause 或 sighs。原文的字和标点一个都不改。"),
    "multi_speaker": ("容易出错的地方：分角色只能在原文的逗号、分号、句号处断开，不能把一个词或一句话切在中间；"
                      "每个角色的台词都是完整的一句，以句末标点结束；不要在末尾追加原文没有的新话题或新句子。"),
    "continuation_edit": ("容易出错的地方：改动要读得出来：整句的读音（不计声调）必须和原文不同，所以不要只换同音字，"
                          "不要只差声调，不要只换「的地得」，也不要只改标点或繁简字形；只改一处；"
                          "不要在句末追加原文没有的新内容。"),
}


class ServiceError(RuntimeError):
    """The model service failed in a way a retry did not fix."""


class Stopped(RuntimeError):
    """The run was asked to stop before this task finished; the task is not recorded."""


@dataclass
class Reply:
    raw: str
    finish: str
    prompt_tokens: int | None
    completion_tokens: int | None
    elapsed_s: float


@dataclass
class TaskRecord:
    task_id: str
    type: str
    final_ok: bool
    text: str
    attempts: list
    elapsed_s: float


@dataclass
class GpuState:
    used_mib: int
    total_mib: int
    apps: list = field(default_factory=list)  # (pid, process name, MiB or None)
    name: str = ""  # the card's name as nvidia-smi gives it, e.g. "NVIDIA A100-SXM2-32GB"


# ---- prompts -------------------------------------------------------------------------------------------------------


def _doc() -> str:
    return INSTRUCTIONS.read_text(encoding="utf-8")


def _section(doc: str, number: str) -> str:
    for part in re.split(r"(?m)^(?=## )", doc):
        if part.startswith(f"## {number} "):
            return part
    raise ValueError(f"no section {number} in {INSTRUCTIONS}")


def _accepted_examples_only(section: str) -> str:
    """The document's examples marked reject are for the checker's tests, not for the model: drop them."""
    return "".join(line for line in section.splitlines(keepends=True)
                   if not (line.lstrip().startswith("{") and '"expect": "reject"' in line))


@lru_cache(maxsize=None)
def system_prompt(kind: str) -> str:
    """The rules of one task type, copied from REWRITE_INSTRUCTIONS.md (section 2 and the type's section)."""
    doc = _doc()
    parts = [HEAD, _section(doc, "2.").strip(),
             _accepted_examples_only(_section(doc, SECTION_OF[kind])).strip(), REMINDER[kind]]
    return "\n\n".join(parts)


def task_message(task: dict) -> str:
    c = task["constraints"]
    kind = task["type"]
    lines = [f"原文：{task['source_text']}"]
    if kind == "point_tag":
        low = max(c["tags_min"], 2) if count_chars(task["source_text"]) > LONG_TEXT else c["tags_min"]
        lines.append(f"在原文里插入 {low} 到 {c['tags_max']} 个标签，只能从这些标签里选："
                     f"{' '.join(c['allowed_tags'])}。原文的字一个都不能改、不能删、不能加。")
    elif kind == "multi_speaker":
        k = c["speakers"]
        lines.append(f"改写成 {k} 个角色的对话：角色编号从 0 到 {k - 1}，每个编号都要用到，"
                     "格式是 <|speaker:0|> 台词 <|speaker:1|> 台词 ……")
        lines.append(f"去掉角色标签后的总字数在 {c['min_chars']} 到 {c['max_chars']} 字之间（标点计入）。")
    elif kind == "continuation_edit":
        lines.append(f"只改动一处：替换、增加或删除一个短语。改动的字不超过 {c['max_edit_chars']} 个，"
                     "并且不超过原文字数的一半，其余的字一个都不动。")
    else:
        raise ValueError(f"unknown task type {kind!r}")
    lines.append("只输出改写结果，一行，不要解释。")
    return "\n".join(lines)


def build_messages(task: dict, history=()) -> list[dict]:
    return [{"role": "system", "content": system_prompt(task["type"])},
            {"role": "user", "content": task_message(task)}, *history]


def retry_turns(previous: str, reason: str) -> list[dict]:
    return [{"role": "assistant", "content": previous},
            {"role": "user", "content": f"这个结果没有通过校验：{reason}。"
                                        "请按上面的规则重新改写同一段原文，只输出一行改写结果。"}]


# ---- one task: ask, check, retry --------------------------------------------------------------------------------


def clean_output(raw: str) -> str:
    """Transport only: drop a thinking block and surrounding whitespace. Nothing else is repaired, so the checks
    see what the model wrote."""
    text = THINK_BLOCK.sub("", raw or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


POINT_TAG_ANY = rw._BRACKET  # the validator's own point-tag pattern


def _end_marks(text: str) -> str:
    """The run of punctuation at the end of a text (spaces aside): its sentence-final marks and closing quotes.
    For text without point tags only: a tag's brackets are punctuation too."""
    core = text.rstrip()
    i = len(core)
    while i > 0 and unicodedata.category(core[i - 1]).startswith("P"):
        i -= 1
    return core[i:]


def settle_end_marks(source: str, text: str) -> str:
    """Point tags only, before the checks. The speech is the text with its point tags left out, and its end marks are
    the run of punctuation at its end. They are made the source's: a mark the model added to a source with none is
    removed, and a different mark (or none) is put back to the source's. Only those marks move; the tags stay where
    they are, so a tag after the last word is still the checks' to reject."""
    want = _end_marks(source)
    tagged = {i for m in POINT_TAG_ANY.finditer(text) for i in range(m.start(), m.end())}
    spoken = [i for i in range(len(text)) if i not in tagged]
    while spoken and text[spoken[-1]].isspace():  # spaces after the speech's last character are not part of it
        spoken.pop()
    if not spoken:
        return text
    have = _end_marks("".join(text[i] for i in spoken))
    if have == want:
        return text
    first = len(spoken) - len(have)  # the model's marks are spoken[first:]
    start = spoken[first] if have else spoken[-1] + 1  # where the source's marks go
    stop = spoken[-1] + 1
    gone = set(spoken[first:])  # the model's marks are dropped; the tags between them stay
    middle = "".join(text[i] for i in range(start, stop) if i not in gone)
    return text[:start] + want + middle + text[stop:]


def judge(task: dict, reply: Reply) -> rw.Outcome:
    text = clean_output(reply.raw)
    if reply.finish == "length":
        # cut off mid-sentence: no text is kept (apply rejects an empty row); the raw reply stays in attempts
        return rw.Outcome(task["task_id"], task["type"], False, "", "output cut off at the token limit")
    if task["type"] == "point_tag":
        text = settle_end_marks(task["source_text"], text)
    return rw.validate(task, text)


def run_task(task: dict, client: "ModelClient", *, max_retries: int, max_tokens: int, seed: int,
             stop: threading.Event) -> TaskRecord:
    started = time.monotonic()
    history: list[dict] = []
    attempts: list[dict] = []
    outcome = None
    for n in range(max_retries + 1):
        if stop.is_set():
            raise Stopped()
        reply = client.chat(build_messages(task, history), seed + n, max_tokens, stop=stop)
        outcome = judge(task, reply)
        raw = clean_output(reply.raw)
        attempts.append({"n": n, "seed": seed + n, "ok": outcome.accepted, "reason": outcome.reason,
                         "text": outcome.text, "raw": raw, "finish": reply.finish,
                         "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
                         "elapsed_s": reply.elapsed_s})
        if outcome.accepted:
            break
        history = history + retry_turns(outcome.text or raw, outcome.reason)  # the text the checks saw
    return TaskRecord(task_id=task["task_id"], type=task["type"], final_ok=outcome.accepted,
                      text=outcome.text or "", attempts=attempts,
                      elapsed_s=round(time.monotonic() - started, 3))


# ---- the model service ------------------------------------------------------------------------------------------


class ModelClient:
    """OpenAI-compatible chat client for llama-server. No proxy: the server is on 127.0.0.1."""

    def __init__(self, base_url: str, *, http_retries: int = 3, backoff: float = 5.0,
                 timeout: tuple = (10, 900)) -> None:
        import requests

        self.base = base_url.rstrip("/")
        self.http_retries = http_retries
        self.backoff = backoff
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    def wait_ready(self, timeout: float, alive=lambda: True) -> None:
        import requests

        deadline = time.monotonic() + timeout
        while True:
            if not alive():
                raise ServiceError("the server process exited before it was ready")
            try:
                if self.session.get(self.base + "/health", timeout=(5, 10)).status_code == 200:
                    return
            except requests.RequestException:
                pass
            if time.monotonic() > deadline:
                raise ServiceError(f"the server was not ready within {timeout:.0f} s")
            time.sleep(2)

    def chat(self, messages: list[dict], seed: int, max_tokens: int, stop: threading.Event | None = None) -> Reply:
        import requests

        payload = {
            "model": MODEL_NAME, "messages": messages, "stream": False, "max_tokens": max_tokens,
            "seed": seed, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True,
            **SAMPLING,
        }
        last = "no attempt"
        for attempt in range(self.http_retries + 1):
            if stop is not None and stop.is_set():
                raise Stopped()
            t0 = time.monotonic()
            try:
                response = self.session.post(self.base + "/v1/chat/completions", json=payload,
                                             timeout=self.timeout)
            except requests.RequestException as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    return parse_reply(response.json(), time.monotonic() - t0)
                if response.status_code < 500:
                    raise ServiceError(f"HTTP {response.status_code}: {response.text[:300]}")
                last = f"HTTP {response.status_code}: {response.text[:300]}"
            if stop is not None and stop.is_set():
                raise Stopped()
            if attempt < self.http_retries:
                time.sleep(self.backoff * (attempt + 1))
        raise ServiceError(last)


def parse_reply(data: dict, elapsed: float) -> Reply:
    try:
        choice = data["choices"][0]
        content = (choice.get("message") or {}).get("content") or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ServiceError(f"malformed chat response: {exc}") from exc
    usage = data.get("usage") or {}
    return Reply(raw=content, finish=choice.get("finish_reason") or "",
                 prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                 elapsed_s=round(elapsed, 3))


def build_server_cmd(exe, model, port: int, ctx: int, parallel: int, threads: int) -> list[str]:
    return [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
            "-c", str(ctx), "-np", str(parallel), "-t", str(threads), "--jinja", "--reasoning-format", "none"]


def server_env(uuid: str) -> dict:
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = uuid  # the server is pinned to the card the run chose
    tmp = str(DEFAULT_TMP)
    env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
    return env


# ---- the server's job object: the server dies with this process, even if this process is killed outright -----------

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class KillOnCloseJob:
    """A Windows job object whose processes are killed when its last handle closes. This process holds the only
    handle, so when it dies, however it dies (no cleanup runs), the server it started is killed too."""

    def __init__(self) -> None:
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.CreateJobObjectW.restype = ctypes.c_void_p
        self.k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        self.k.OpenProcess.restype = ctypes.c_void_p
        self.k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        self.k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.k.CloseHandle.argtypes = [ctypes.c_void_p]
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ServiceError(f"cannot create a job object (Windows error {ctypes.get_last_error()})")
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k.SetInformationJobObject(self.handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                              ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            self.close()
            raise ServiceError(f"cannot set kill-on-close on the job object (Windows error {error})")

    def assign(self, pid: int) -> None:
        process = self.k.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid)
        if not process:
            raise ServiceError(f"cannot open process {pid} (Windows error {ctypes.get_last_error()})")
        try:
            if not self.k.AssignProcessToJobObject(self.handle, process):
                raise ServiceError(f"cannot put process {pid} in the job (Windows error {ctypes.get_last_error()})")
        finally:
            self.k.CloseHandle(process)

    def close(self) -> None:
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle = None


class Server:
    """A llama-server this run started. stop() ends this process only."""

    def __init__(self, cmd: list[str], log_path: Path, env: dict, cwd: Path) -> None:
        self.cmd, self.log_path, self.env, self.cwd = cmd, log_path, env, cwd
        self.proc: subprocess.Popen | None = None
        self.job: KillOnCloseJob | None = None
        self.log_offset = 0  # where this start's lines begin in the log (set by start)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_offset = self.log_path.stat().st_size if self.log_path.exists() else 0  # this start's lines begin here
        if os.name == "nt":
            self.job = KillOnCloseJob()  # raises ServiceError: no server starts without its kill switch
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(self.cmd, cwd=str(self.cwd), env=self.env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
        if self.job is not None:
            try:
                self.job.assign(self.proc.pid)
            except ServiceError:
                self.proc.kill()
                self.proc.wait(timeout=30)
                self.job.close()
                self.job = None
                raise

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def log_tail(self, lines: int = 12) -> str:
        """The last lines this start wrote to the server log. The log is appended to, so the lines of earlier starts
        are left out."""
        try:
            with open(self.log_path, "rb") as log:
                log.seek(self.log_offset)
                text = log.read().decode("utf-8", errors="replace")
        except OSError as exc:
            return f"(cannot read the log: {exc})"
        return "\n".join(text.splitlines()[-lines:]) or "(this start wrote nothing to the log)"

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        if self.job is not None:
            self.job.close()
            self.job = None


def process_tree(pid: int) -> set[int]:
    """pid and its descendants. A Windows launcher (a venv's python.exe, or a stub like llama-server.exe) may run
    the real program as a child, and the child is the one nvidia-smi lists as the compute process."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | ForEach-Object { '{0},{1}' -f $_.ProcessId, $_.ParentProcessId }"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return {pid}
    parent: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            parent[int(parts[0])] = int(parts[1])
    tree = {pid}
    grown = True
    while grown:
        grown = False
        for child, par in parent.items():
            if par in tree and child not in tree:
                tree.add(child)
                grown = True
    return tree


def pick_port(preferred: int, tries: int = 20) -> int:
    for port in range(preferred, preferred + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port from {preferred} to {preferred + tries - 1}")


# ---- the card: its lock and the nvidia-smi probe ---------------------------------------------------------------------


@dataclass(frozen=True)
class Card:
    label: str  # "A100" or "V100": the word the messages use
    uuid: str
    lock: Path
    names: tuple[str, ...]  # fragments of the card's nvidia-smi name, one of which it must contain


CARDS = {
    A100_UUID: Card("A100", A100_UUID, DATA_ROOT / "locks" / "a100.lock", ("A100", "PG199")),  # this box: DRIVE-PG199
    V100_UUID: Card("V100", V100_UUID, DATA_ROOT / "locks" / "v100.lock", ("V100",)),
}


class ConfigError(Exception):
    """A setting this tool cannot run with. Raised before anything is taken or written; the run exits 2."""


def resolve_card(gpu_uuid: str | None) -> Card:
    """The card to run on: --gpu-uuid, else D3_GPU_UUID, else the A100. Only the A100 and the V100 are known. A
    CUDA_VISIBLE_DEVICES the caller set to another value is refused, since this tool pins the server to the card."""
    chosen = (gpu_uuid or os.environ.get("D3_GPU_UUID") or "").strip() or DEFAULT_GPU_UUID
    card = CARDS.get(chosen)
    if card is None:
        raise ConfigError(f"unknown GPU {chosen!r}: this tool runs on the A100 ({A100_UUID}) or the V100 ({V100_UUID})")
    caller = os.environ.get("CUDA_VISIBLE_DEVICES")
    if caller is not None and caller != card.uuid:
        raise ConfigError(f"CUDA_VISIBLE_DEVICES is set to {caller!r}; this tool pins the server to the {card.label} "
                          f"({card.uuid}): unset it, or set it to that UUID")
    return card


def _smi(query: list[str]) -> str:
    proc = subprocess.run(["nvidia-smi", *query], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"nvidia-smi exit {proc.returncode}")
    return proc.stdout


def _int_or_none(text: str) -> int | None:
    try:
        return int(text.strip())
    except ValueError:
        return None


def parse_gpu_state(gpu_csv: str, apps_csv: str, uuid: str) -> GpuState:
    row = next((r for r in csv.reader(io.StringIO(gpu_csv)) if r and r[0].strip() == uuid), None)
    if row is None:
        raise RuntimeError(f"nvidia-smi does not list {uuid}")
    apps = []
    for r in csv.reader(io.StringIO(apps_csv)):
        if len(r) >= 4 and r[3].strip() == uuid:
            apps.append((int(r[0]), r[1].strip(), _int_or_none(r[2])))
    name = row[3].strip() if len(row) > 3 else ""  # no name: card_problem refuses the card
    return GpuState(used_mib=int(row[1]), total_mib=int(row[2]), apps=apps, name=name)


def query_gpu(uuid: str = DEFAULT_GPU_UUID) -> GpuState:
    gpu = _smi(["--query-gpu=uuid,memory.used,memory.total,name", "--format=csv,noheader,nounits"])
    apps = _smi(["--query-compute-apps=pid,process_name,used_memory,gpu_uuid", "--format=csv,noheader,nounits"])
    return parse_gpu_state(gpu, apps, uuid)


def card_problem(state: GpuState, card: Card) -> tuple[int, str] | None:
    """Refuses the card itself, before anything is taken or written: a card not named for the chosen one, or one
    without the memory the model loads into, with MIN_HEADROOM_MIB kept free on top."""
    if not any(fragment in state.name for fragment in card.names):
        return EXIT_SERVICE, f"the GPU {card.uuid} is named {state.name!r}, not the {card.label}"
    free = state.total_mib - state.used_mib
    need = MODEL_LOAD_MIB + MIN_HEADROOM_MIB
    if free < need:
        return EXIT_BUSY, (f"the {card.label} has {free} MiB free; the model needs {MODEL_LOAD_MIB} MiB and "
                           f"{MIN_HEADROOM_MIB} MiB stay free on top: {need} MiB")
    return None


def idle_problem(state: GpuState) -> str | None:
    if state.apps:
        return f"the card has compute processes: {state.apps}"
    if state.used_mib > IDLE_USED_MIB:
        return f"the card has {state.used_mib} MiB in use with no process listed"
    return None


def busy_problem(state: GpuState, own_pids: set) -> str | None:
    others = [a for a in state.apps if a[0] not in own_pids]
    if others:
        return f"another process on the card: {others}"
    free = state.total_mib - state.used_mib
    if free < MIN_HEADROOM_MIB:
        return f"the card has {free} MiB free, under {MIN_HEADROOM_MIB}"
    return None


def _probe(card: Card, own_pids: set) -> str | None:
    try:
        state = query_gpu(card.uuid)
    except Exception as exc:  # an unreadable card counts as busy: stop rather than guess
        return f"cannot read the {card.label} state: {exc}"
    return busy_problem(state, own_pids)


def on_gpu(card: Card, own_pids: set) -> str | None:
    """The server computes on the card only if one of its own processes is a compute process there. A server that
    does not is on the CPU or elsewhere, and the run is refused: there is no CPU fallback."""
    try:
        state = query_gpu(card.uuid)
    except Exception as exc:
        return f"cannot read the {card.label} state: {exc}"
    if not any(a[0] in own_pids for a in state.apps):
        return (f"the server ({sorted(own_pids)}) is not a compute process on the {card.label}; "
                f"processes there: {state.apps}")
    return None


class Lock:
    """The card's lock file, created exclusively. Released only if it still holds the line this run wrote."""

    def __init__(self, path: Path, line: str) -> None:
        self.path, self.line, self.held = path, " ".join(line.split()), False  # one line, no stray whitespace

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.line + "\n")
        self.held = True
        return True

    def holder(self) -> str | None:
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        if self.holder() == self.line:
            self.path.unlink()
        else:
            print(f"warning: {self.path} no longer holds this run's line; left in place", file=sys.stderr)


# ---- the run directory -------------------------------------------------------------------------------------------


def _read_rows(path: Path, tolerant: bool = False) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8-sig").split("\n")  # not splitlines(): it also breaks on U+2028 and U+0085
    rows = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if tolerant and number == len(lines):
                break
            raise ValueError(f"{path}:{number}: not JSON ({exc})") from exc
    return rows


def _drop_torn_tail(path: Path) -> None:
    """A run killed mid-write leaves a last line without its newline: drop it, that task is simply redone."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


_LINE_BREAKS = {" ": "\\u2028", " ": "\\u2029", "\u0085": "\\u0085"}


def _append(path: Path, obj: dict) -> None:
    """One JSON object per line. json.dumps leaves U+2028, U+2029 and U+0085 raw, and str.splitlines() (and some
    editors) treat them as line breaks, so they are written as escapes: the file reads back the same text."""
    line = json.dumps(obj, ensure_ascii=False)
    for char, escape in _LINE_BREAKS.items():
        line = line.replace(char, escape)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


class Ledger:
    def __init__(self, out: Path) -> None:
        self.rewrites = out / "rewrites.jsonl"
        self.attempts = out / "attempts.jsonl"

    def repair(self) -> None:
        _drop_torn_tail(self.rewrites)
        _drop_torn_tail(self.attempts)

    def done_ids(self) -> set[str]:
        return {row["task_id"] for row in _read_rows(self.rewrites)}

    def write(self, rec: TaskRecord) -> None:
        _append(self.attempts, {"task_id": rec.task_id, "type": rec.type, "final_ok": rec.final_ok,
                                "text": rec.text, "elapsed_s": rec.elapsed_s, "attempts": rec.attempts})
        _append(self.rewrites, {"task_id": rec.task_id, "text": rec.text})


def load_tasks(out: Path, only: set[str] | None = None, types: set[str] | None = None) -> list[dict]:
    """The tasks to run: of the given types, and of the given ids. An id that is not in the file, or whose type
    --types leaves out, is an error: a typo must not pass as nothing to do."""
    tasks = br.read_jsonl(out / "rewrite_tasks.jsonl")
    if only is not None:
        known = {t["task_id"]: t for t in tasks}
        unknown = sorted(only - set(known))
        if unknown:
            raise ValueError(f"--ids-file names tasks not in rewrite_tasks.jsonl: {unknown[:10]}")
        if types is not None:
            outside = sorted(i for i in only if known[i]["type"] not in types)
            if outside:
                raise ValueError(f"--ids-file names tasks of a type that --types leaves out: {outside[:10]}")
        tasks = [t for t in tasks if t["task_id"] in only]
    if types is not None:
        tasks = [t for t in tasks if t["type"] in types]
    # grouped by type, so consecutive requests share the system prompt (the server reuses its cache)
    return sorted(tasks, key=lambda t: (t["type"], t["task_id"]))


def parse_types(text: str) -> set[str]:
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in SECTION_OF]
    if not names or unknown:
        raise ValueError(f"--types: {', '.join(unknown) or 'nothing named'}; choose from {', '.join(SECTION_OF)}")
    return set(names)


def check_held_lock(path: Path, line: str):
    """--lock-held LINE: the caller holds the card's lock, and LINE is the whole line it wrote. The lock file must hold
    exactly that line (surrounding whitespace ignored), or the run does not start: a prefix is not enough, since
    another job's lock may begin the same way. Nothing is taken or removed. Returns (exit code, reason) when the run
    must not start, else None."""
    if not line.strip():  # an empty lock file holds "", which a blank line would match
        return EXIT_REFUSED, "--lock-held: the line is blank; pass the whole line the lock file holds"
    holder = Lock(path, "").holder()
    if holder is None:
        return EXIT_REFUSED, f"--lock-held: there is no lock file at {path}"
    if holder != line.strip():
        return EXIT_BUSY, f"--lock-held: {path} does not hold that line; it holds: {holder}"
    return None


# ---- the run -----------------------------------------------------------------------------------------------------


def drive(pending: list[dict], client: ModelClient, ledger: Ledger, *, parallel: int, max_retries: int,
          max_tokens: int, seed: int, guard, guard_interval: float, stop_server) -> tuple[int, str, int]:
    """Run the pending tasks on parallel workers, writing each finished task at once. A worker error, a busy card
    or a Ctrl+C stops the run: the queued tasks are cancelled, the server is closed, and the finished tasks stay
    in the ledger. No worker is left calling the model when this returns."""
    stop = threading.Event()
    problem = None
    failure = None
    interrupted = False
    finished = 0
    next_check = time.monotonic() + guard_interval
    pool = ThreadPoolExecutor(max_workers=parallel)
    try:
        futures = {pool.submit(run_task, task, client, max_retries=max_retries, max_tokens=max_tokens,
                               seed=seed, stop=stop): task["task_id"] for task in pending}
        while futures:
            done_now, _ = wait(list(futures), timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done_now:
                task_id = futures.pop(fut)
                try:
                    rec = fut.result()
                except Stopped:
                    continue
                except ServiceError as exc:
                    failure = failure or str(exc)
                    stop.set()
                    continue
                except Exception as exc:  # a bug in one task: stop the run, keep what is written
                    traceback.print_exception(exc)
                    failure = failure or f"worker failed on {task_id}: {type(exc).__name__}: {exc}"
                    stop.set()
                    continue
                ledger.write(rec)
                finished += 1
                print(f"{finished}/{len(pending)} {rec.task_id} final_ok={rec.final_ok} "
                      f"tries={len(rec.attempts)} {rec.elapsed_s:.1f}s", flush=True)
            if stop.is_set():
                for fut in list(futures):
                    if fut.cancel():
                        futures.pop(fut)
            elif time.monotonic() >= next_check:
                next_check = time.monotonic() + guard_interval
                problem = guard()
                if problem:
                    stop.set()
                    stop_server()
    except KeyboardInterrupt:
        interrupted = True
        stop.set()
    finally:
        if stop.is_set():
            stop_server()  # in-flight calls now fail at once, so the workers stop at their next check
        pool.shutdown(wait=True, cancel_futures=True)
    if interrupted:
        return EXIT_INTERRUPTED, "interrupted (Ctrl+C): stopped and the server is closed. Rerun to resume.", finished
    if problem:
        return EXIT_BUSY, f"stopped: {problem}. Rerun to resume: the finished tasks are kept.", finished
    if failure:
        return EXIT_SERVICE, f"model service error: {failure}. Rerun to resume.", finished
    return EXIT_OK, "done", finished


def post_apply(out: Path, ledger: Ledger) -> int:
    """Apply the ledger, then the retry files beside it (rewrites_retry*.jsonl, read after the ledger so a hand
    retry overrides the first pass and is never overwritten), then the retry step. Returns the exit code."""
    if not ((out / "manifest.json").is_file() and (out / "plan.jsonl").is_file()):
        print("no plan (manifest.json, plan.jsonl) in this directory: apply and retry skipped", file=sys.stderr)
        return EXIT_OK
    rewrites = [ledger.rewrites, *sorted(out.glob("rewrites_retry*.jsonl"))]
    try:
        code = br.cmd_apply(argparse.Namespace(out=out, rewrites=rewrites))
        if code == EXIT_OK:
            code = br.cmd_retry(argparse.Namespace(out=out))
    except (OSError, ValueError) as exc:
        print(f"error: apply failed: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    return code


def _ids_file(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def _unusable(box: dict, code: int, message: str) -> tuple[int, str, int, float]:
    """The card, or the server meant for it, is not usable: the run writes nothing (cmd_run reads box["unusable"])."""
    box["unusable"] = True
    return code, message, 0, 0.0


def _server_down(box: dict, server: "Server", reason: str) -> tuple[int, str, int, float]:
    """The server never came up (it did not start, exited while loading, or was not ready in time). The end of its log
    for this start is shown, since that is where the reason is."""
    return _unusable(box, EXIT_SERVICE, f"{reason}\nthe end of {server.log_path}:\n{server.log_tail()}")


def _execute(args, out: Path, ledger: Ledger, pending: list[dict], box: dict,
             card: Card) -> tuple[int, str, int, float]:
    """Start the server, check the card around it, and drive the pending tasks. The server is recorded in box before
    it starts, so the caller can always stop it. A card that is not usable is refused (see _unusable)."""
    try:
        state = query_gpu(card.uuid)
    except Exception as exc:
        return _unusable(box, EXIT_SERVICE, f"cannot read the {card.label} state: {exc}")
    problem = card_problem(state, card)
    if problem:
        return _unusable(box, *problem)
    problem = idle_problem(state)
    if problem:
        return EXIT_BUSY, problem, 0, 0.0
    port = pick_port(args.port)
    cmd = build_server_cmd(args.llama_server, args.model, port, args.ctx, args.parallel, args.threads)
    server = Server(cmd, args.log_dir / f"llama-server-{port}.log", server_env(card.uuid), args.log_dir)
    box["server"] = server
    try:
        server.start()
    except (OSError, ServiceError) as exc:
        return _server_down(box, server, f"cannot start llama-server: {exc}")
    client = ModelClient(f"http://127.0.0.1:{port}", http_retries=args.http_retries, backoff=args.http_backoff)
    try:
        client.wait_ready(args.ready_timeout, server.alive)
    except ServiceError as exc:
        return _server_down(box, server, str(exc))
    own = process_tree(server.pid)  # the server's own processes, known once it is up (launcher children included)
    problem = on_gpu(card, own)
    if problem:
        return _unusable(box, EXIT_SERVICE, problem)
    problem = _probe(card, own)
    if problem:
        return EXIT_BUSY, problem, 0, 0.0
    started = time.monotonic()
    code, message, finished = drive(
        pending, client, ledger, parallel=args.parallel, max_retries=args.max_retries,
        max_tokens=args.max_tokens, seed=args.seed,
        guard=lambda: _probe(card, own), guard_interval=args.guard_interval,
        stop_server=server.stop)
    return code, message, finished, time.monotonic() - started


def cmd_run(args) -> int:
    """Check the card (a card that is not usable writes nothing), lock it (or check the caller's lock), then
    repair the ledger and read it once, then run the pending tasks. Nothing pending means no server. The lock is
    released before apply and report, which need no GPU."""
    out = Path(args.dir)
    try:
        card = resolve_card(args.gpu_uuid)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    lock_path = Path(args.lock_path) if args.lock_path else card.lock
    try:
        tasks = load_tasks(out, _ids_file(args.ids_file) if args.ids_file else None, parse_types(args.types))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if not Path(args.model).is_file():
        print(f"error: model file not found: {args.model}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        state = query_gpu(card.uuid)
    except Exception as exc:
        print(f"error: cannot read the {card.label} state: {exc}", file=sys.stderr)
        return EXIT_SERVICE
    problem = card_problem(state, card)
    if problem:
        print(f"error: {problem[1]}", file=sys.stderr)
        return problem[0]
    lock = None
    if args.lock_held is not None:
        refusal = check_held_lock(lock_path, args.lock_held)
        if refusal is not None:
            code, reason = refusal
            print(f"error: {reason}", file=sys.stderr)
            return code
    else:
        eta = args.eta or (dt.datetime.now() + dt.timedelta(hours=args.eta_hours)).strftime("%Y-%m-%d %H:%M")
        purpose = args.purpose or f"改写 {len(tasks)} 条（{out.name}）"
        owner = os.environ.get("D3_SESSION") or "session-unset"  # the tool is shared: name whoever runs it
        lock = Lock(lock_path, f"{owner} / rewrite / {purpose} / {eta} / tool pid {os.getpid()}")
        if not lock.acquire():
            print(f"{card.label} lock is held, not starting: {lock.holder()}", file=sys.stderr)
            return EXIT_BUSY
    started_at = dt.datetime.now().isoformat(timespec="seconds")
    ledger = Ledger(out)
    box: dict = {}
    code, message, finished, wall, pending = EXIT_OK, "done", 0, 0.0, []
    try:
        try:
            ledger.repair()
            done = ledger.done_ids()  # read once for this round, under the lock
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        pending = [t for t in tasks if t["task_id"] not in done]
        if pending:
            code, message, finished, wall = _execute(args, out, ledger, pending, box, card)
        else:
            message = "nothing pending: every task already has a rewrite"
    except KeyboardInterrupt:
        code, message = EXIT_INTERRUPTED, "interrupted (Ctrl+C) before the run started; the ledger is unchanged"
    finally:
        if box.get("server") is not None:
            box["server"].stop()
        if lock is not None:
            lock.release()
    if box.get("unusable"):  # the card or its server was not usable: nothing is applied, reported or recorded
        print(message)
        return code
    apply_code = EXIT_OK
    if code == EXIT_OK and not args.no_apply:  # apply only a finished run: a stopped one waits for its rerun
        apply_code = post_apply(out, ledger)
    write_report(out, parallel=args.parallel)
    if code == EXIT_OK and apply_code != EXIT_OK:
        code, message = apply_code, "not done: apply or retry failed (see the messages above); rerun after fixing it"
    if pending:
        _append(out / "local_runs.jsonl", {
            "started_at": started_at, "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
            "exit": code, "message": message, "tasks_pending": len(pending), "tasks_finished": finished,
            "wall_s": round(wall, 1), "parallel": args.parallel, "ctx": args.ctx, "seed": args.seed,
            "max_retries": args.max_retries, "model": str(args.model), "tool_pid": os.getpid(),
            "lock_held_by_caller": args.lock_held,
        })
    print(message)
    return code


# ---- the report ---------------------------------------------------------------------------------------------------


def reason_category(reason: str | None) -> str:
    """Rejection reasons with their numbers and names taken out, so the same rule counts as one kind."""
    if not reason:
        return "none"
    if "is not in the allowed list" in reason:
        return "point tag not in allowed list"
    head = REASON_CUT.split(reason, maxsplit=1)[0]
    return re.sub(r"\d+", "N", head).strip()[:80]


def _aggregate(rows: list[dict], parallel: int | None) -> dict:
    n = len(rows)
    k_max = max((len(r["attempts"]) for r in rows), default=0)
    first = [r["attempts"][0] for r in rows if r["attempts"]]
    all_attempts = [a for r in rows for a in r["attempts"]]
    mean_task = sum(r["elapsed_s"] for r in rows) / n if n else None
    group = {
        "tasks": n,
        "first_try_accepted": sum(1 for a in first if a["ok"]),
        "first_try_reject_rate": round(sum(1 for a in first if not a["ok"]) / n, 4) if n else None,
        "final_accepted": sum(1 for r in rows if r["final_ok"]),
        "final_reject_rate": round(sum(1 for r in rows if not r["final_ok"]) / n, 4) if n else None,
        "accepted_within": {str(k): sum(1 for r in rows if any(a["ok"] for a in r["attempts"][:k]))
                            for k in range(1, k_max + 1)},
        "reasons_first": dict(Counter(reason_category(a["reason"]) for a in first if not a["ok"])),
        "reasons_final": dict(Counter(reason_category(r["attempts"][-1]["reason"]) for r in rows
                                      if not r["final_ok"] and r["attempts"])),
        "mean_attempts": round(len(all_attempts) / n, 3) if n else None,
        "mean_task_s": round(mean_task, 2) if n else None,
        "mean_attempt_s": (round(sum(a["elapsed_s"] for a in all_attempts) / len(all_attempts), 2)
                           if all_attempts else None),
        "mean_completion_tokens": (round(sum(a["completion_tokens"] or 0 for a in all_attempts)
                                         / len(all_attempts), 1) if all_attempts else None),
    }
    if parallel and mean_task:
        # slot-seconds per task spread over the parallel slots: the wall time per 1,000 tasks if the GPU stays full
        group["est_hours_per_1000"] = round(mean_task * 1000 / parallel / 3600, 2)
    return group


def summarize(out: Path, parallel: int | None = None) -> dict:
    latest: dict[str, dict] = {}
    for row in _read_rows(out / "attempts.jsonl", tolerant=True):
        latest[row["task_id"]] = row
    rows = list(latest.values())
    runs = _read_rows(out / "local_runs.jsonl", tolerant=True)
    if parallel is None and runs:
        parallel = runs[-1].get("parallel")
    report = {
        "overall": _aggregate(rows, parallel),
        "by_type": {t: _aggregate([r for r in rows if r["type"] == t], parallel)
                    for t in sorted({r["type"] for r in rows})},
        "last_run": runs[-1] if runs else None,
    }
    if runs and runs[-1].get("wall_s") and runs[-1].get("tasks_finished"):
        last = runs[-1]
        report["last_run_tasks_per_hour"] = round(last["tasks_finished"] / last["wall_s"] * 3600, 1)
    return report


def write_report(out: Path, parallel: int | None = None) -> dict:
    report = summarize(out, parallel)
    (out / "local_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
    return report


def cmd_report(args) -> int:
    print(json.dumps(write_report(Path(args.dir)), ensure_ascii=False, indent=2, sort_keys=True))
    return EXIT_OK


def cmd_prompt(args) -> int:
    tasks = load_tasks(Path(args.dir))
    match = [t for t in tasks if t["task_id"] == args.task_id]
    if not match:
        print(f"error: no task {args.task_id}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(build_messages(match[0]), ensure_ascii=False, indent=2))
    return EXIT_OK


# ---- command line -------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python datagen/local_rewrite.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="rewrite the tasks with the local model; apply when all are done, then report")
    run.add_argument("--dir", type=Path, required=True)
    run.add_argument("--ids-file", type=Path, default=None, help="only these task ids (an unknown id is an error)")
    run.add_argument("--types", default=DEFAULT_TYPES,
                     help="task types to run, comma-separated: point_tag, continuation_edit, multi_speaker")
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA)
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--ctx", type=int, default=20480, help="total context of the server (split across slots)")
    run.add_argument("--parallel", type=int, default=4, help="server slots and concurrent tasks")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--max-tokens", type=int, default=384)
    run.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    run.add_argument("--http-retries", type=int, default=3)
    run.add_argument("--http-backoff", type=float, default=5.0)
    run.add_argument("--ready-timeout", type=float, default=900.0)
    run.add_argument("--guard-interval", type=float, default=30.0, help="seconds between checks of the card")
    run.add_argument("--gpu-uuid", default=None,
                     help=f"the card to run on: the A100 ({A100_UUID}, the default) or the V100 ({V100_UUID}); "
                          "D3_GPU_UUID sets it too, and this option wins")
    run.add_argument("--lock-path", type=Path, default=None,
                     help=argparse.SUPPRESS)  # tests only: without it the card's own lock is used
    run.add_argument("--lock-held", default=None, metavar="LINE",
                     help="the caller already holds the card's lock: LINE is the whole line it wrote; the run only "
                          "checks that the lock file holds exactly that line (surrounding whitespace ignored), and "
                          "neither takes nor removes the lock")
    run.add_argument("--purpose", default=None)
    run.add_argument("--eta", default=None, help="until when, for the lock line (default: now + --eta-hours)")
    run.add_argument("--eta-hours", type=float, default=4.0)
    run.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    run.add_argument("--no-apply", action="store_true")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="summarise attempts.jsonl by type")
    rep.add_argument("--dir", type=Path, required=True)
    rep.set_defaults(func=cmd_report)

    pr = sub.add_parser("prompt", help="print the messages sent for one task")
    pr.add_argument("--dir", type=Path, required=True)
    pr.add_argument("--task-id", required=True)
    pr.set_defaults(func=cmd_prompt)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())

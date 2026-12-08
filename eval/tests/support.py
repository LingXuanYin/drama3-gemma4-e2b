"""测试支架：合成 wav，和用 stdlib http.server 起的假教师（POST /v1/audio/speech、GET /health）。"""

from __future__ import annotations

import io
import json
import socket
import sys
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# 和 d3-teacher 的 GET /health 同形（teacher/server.py 的 TeacherService.health）
DEFAULT_READY_HEALTH: dict = {
    "status": "ready",
    "pid": 1,
    "engine": {
        "checkpoint": "fake",
        "checkpoint_revision": None,
        "fish_speech_commit": None,
        "torch": "fake",
        "device": "cpu",
    },
    "reference_sampling": {},
    "lock": None,
}


def make_wav_bytes(tag: int = 1, n_samples: int = 1600, sample_rate: int = 16000) -> bytes:
    """16 bit 单声道 wav。tag 决定内容，不同 tag 得到不同字节。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes([tag % 256, 0]) * n_samples)
    return buf.getvalue()


def make_empty_wav_bytes(sample_rate: int = 16000) -> bytes:
    """合法的 wav 头，0 个采样（教师一开头就 EOS 返回的就是这样的音频）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.setnframes(0)
    return buf.getvalue()


def free_port() -> int:
    """一个刚刚关掉、现在没人听的本机端口。"""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


dead_port = free_port


@dataclass
class Reply:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    # 设了就照这个长度写 Content-Length，而 body 可以更短：用来模拟读到一半断开
    declared_length: int | None = None
    # True：读完请求后直接断开，不回任何响应
    abort: bool = False


def _default_policy(index: int, body: dict) -> Reply:
    wav = make_wav_bytes(tag=len(body["input"]))
    return Reply(
        200,
        {"X-Finish-Reason": "stop", "X-Sample-Rate": "16000", "X-Completion-Tokens": "42"},
        wav,
    )


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        # 客户端超时后断开，服务端写回时的连接错误不是我们要看的东西
        if isinstance(sys.exc_info()[1], (ConnectionError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class FakeTeacher:
    """假的 d3-teacher 服务。bodies / paths 记录收到的 POST；policy(第几次 POST, body) 决定回复。

    health 是 GET /health 的状态码；health 为 200 时，回复的 JSON 是 health_body（不给就是就绪的文档）。
    health_body 可以是 dict（发 JSON）或 bytes（原样发，用来模拟非 JSON 的回答）。用作 with 上下文。
    """

    def __init__(
        self,
        policy: Callable[[int, dict], Reply] | None = None,
        *,
        health: int = 200,
        health_body: dict | bytes | None = None,
        port: int = 0,
    ) -> None:
        self.policy = policy or _default_policy
        self.health = health
        self.health_body = health_body
        self.bodies: list[dict] = []
        self.paths: list[str] = []
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send(fake._health_reply())
                else:
                    self._send(Reply(404, {}, b"not found"))

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with fake._lock:
                    index = len(fake.bodies)
                    fake.bodies.append(body)
                    fake.paths.append(self.path)
                self._send(fake.policy(index, body))

            def _send(self, reply: Reply) -> None:
                if reply.abort:
                    return
                self.send_response(reply.status)
                for name, value in reply.headers.items():
                    self.send_header(name, value)
                length_out = (
                    reply.declared_length
                    if reply.declared_length is not None
                    else len(reply.body)
                )
                self.send_header("Content-Length", str(length_out))
                self.end_headers()
                self.wfile.write(reply.body)

            def log_message(self, format, *args) -> None:  # noqa: A002
                return

        self._server = _Server(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _health_reply(self) -> Reply:
        if self.health != 200:
            return Reply(self.health, {}, b"loading")
        body = DEFAULT_READY_HEALTH if self.health_body is None else self.health_body
        if isinstance(body, bytes):
            return Reply(200, {"Content-Type": "text/plain"}, body)
        return Reply(200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8"))

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def inputs(self) -> list[str]:
        with self._lock:
            return [body["input"] for body in self.bodies]

    def __enter__(self) -> "FakeTeacher":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._server.shutdown()
        self._server.server_close()

"""Drama 3 teacher HTTP service. Standard library only; listens on 127.0.0.1.

  GET  /health            200 when ready; 503 while the engine loads or while stopping.
                          Body: status (loading | ready | stopping), pid, engine, reference_sampling, lock.
  POST /v1/audio/speech   JSON in (Content-Type application/json), 16-bit PCM mono WAV out (the
                          engine's sample rate). Headers: X-Finish-Reason (eos | length),
                          X-Completion-Tokens (frames).
  POST /shutdown          needs header X-D3-Shutdown: 1; answers 202, then stops gracefully.

Every request must carry Host 127.0.0.1:PORT or localhost:PORT, and no Origin header.
Errors: 400 bad request, 403 wrong Host/Origin or missing shutdown header, 413 body over 64 MiB,
415 wrong Content-Type, 500 engine failure, 503 loading or stopping.

Start:  python -m teacher.server --checkpoint DIR [--port 8300] [--eta-minutes 240] [--state-file FILE]
        Test only: --fake-engine --lock-path FILE [--fake-load-seconds S]. The fake flags go together,
        so a fake run can never take the shared A100 lock.

Order: GPU lock, then bind the port, then write --state-file (server_pid, port, lock), then load the
engine on another thread while /health already answers 503. The lock and the state file are released
on every exit path (normal return, Ctrl-C, SIGBREAK, /shutdown, exception). Inference runs one at a
time (requests queue on TeacherService._infer); /health and /shutdown never wait on it.
Exit codes: 0 stopped; 1 not started, or the engine failed to load; 3 fatal CUDA error (the answer is
500, then the process exits, so the lock and the GPU are released).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import signal
import socket
import socketserver
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

HOST = "127.0.0.1"
DEFAULT_PORT = 8300
DEFAULT_ETA_MINUTES = 240
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_REFERENCE_SECONDS = 60
MAX_PREVIOUS_TAKE_SECONDS = 100  # the service's own longest output is 2048 frames = 95.1 s
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
IDLE_TIMEOUT_SECONDS = 5  # a connection that goes quiet cannot hold up shutdown for longer
NUM_CODEBOOKS = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 2048
SPEECH_PATH = "/v1/audio/speech"
SHUTDOWN_PATH = "/shutdown"
SHUTDOWN_HEADER = "X-D3-Shutdown"
FATAL_CUDA_MARKERS = (
    "cuda error",
    "device-side assert",
    "illegal memory access",
    "unspecified launch failure",
    "cublas_status_",
    "cudnn_status_",
)
REFERENCE_SAMPLING = (
    "epsilon_cutoff 给了值: fish reference sampling, codebook 头 top_k 跟请求值 (None = 不设上限), "
    "fallback argmax. 不给: 默认采样器, 主 token 用请求的 temperature/top_p/top_k, "
    "其余 codebook 头 top_k = min(top_k, 30) (top_k 为 None 时为 30)."
)
TOP_FIELDS = frozenset(
    {"input", "references", "previous_takes", "temperature", "top_p", "top_k", "epsilon_cutoff", "max_new_tokens"}
)
TAKE_FIELDS = frozenset({"text", "audio_path", "data", "vq_codes"})
SOURCE_FIELDS = ("audio_path", "data", "vq_codes")

log = logging.getLogger("teacher.server")


class BadRequest(Exception):
    """The request is wrong: answered 400, and it never reaches the engine."""


class Unavailable(Exception):
    """The engine is loading or the service is stopping: answered 503."""


# ---------------------------------------------------------------- module loading
#
# The real modules are teacher.engine and teacher.gpu_lock. In fake mode only, if one of them is
# not on disk yet, a same-shape stand-in is used instead, so the server and its tests run on this
# branch before the engine work is merged. Real mode never falls back: a missing module fails
# before the GPU lock is taken.

A100_UUID = "GPU-00000000-0000-0000-0000-000000000100"
A100_LOCK = Path("D:/drama3_data/locks/a100.lock")


@dataclass
class _StandinTake:
    text: str
    codes: object


@dataclass
class _StandinRequest:
    text: str
    references: list = field(default_factory=list)
    previous_takes: list = field(default_factory=list)
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int | None = None
    epsilon_cutoff: float | None = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS


@dataclass
class _StandinResult:
    audio: object
    sample_rate: int
    codes: object
    finish_reason: str
    completion_tokens: int
    timings: dict


class _StandinInvalidRequest(ValueError):
    pass


_STANDIN_ENGINE = SimpleNamespace(
    InvalidRequestError=_StandinInvalidRequest,
    Take=_StandinTake,
    SynthesisRequest=_StandinRequest,
    SynthesisResult=_StandinResult,
    Engine=None,
)


class _StandinGpuBusy(RuntimeError):
    pass


@contextlib.contextmanager
def _standin_gpu_lock(purpose, eta_minutes, *, path, owner="d3-teacher", ticket="01"):
    """Same contract as teacher.gpu_lock.gpu_lock: exclusive create, release only our own file.
    No default path on purpose: a fake run must never be able to pick up the shared A100 lock."""
    path = Path(path)
    eta = (datetime.now() + timedelta(minutes=eta_minutes)).strftime("%Y-%m-%d %H:%M")
    text = f"{owner} / {ticket} / {purpose} / {eta}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = open(path, "x", encoding="utf-8")
    except FileExistsError:
        held = path.read_text(encoding="utf-8")
        raise _StandinGpuBusy(f"GPU lock is held by another run: {path}\n{held}") from None
    with handle:
        handle.write(text)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            if path.read_text(encoding="utf-8") == text:
                path.unlink()


_STANDIN_GPU_LOCK = SimpleNamespace(
    A100_UUID=A100_UUID,
    A100_LOCK=A100_LOCK,
    GpuBusyError=_StandinGpuBusy,
    gpu_lock=_standin_gpu_lock,
)


def load_engine_types(fake: bool):
    """The teacher.engine module (or the fake-mode stand-in while that module is absent)."""
    if fake and importlib.util.find_spec("teacher.engine") is None:
        return _STANDIN_ENGINE
    from teacher import engine

    return engine


def load_gpu_lock(fake: bool):
    """The teacher.gpu_lock module (or the fake-mode stand-in while that module is absent)."""
    if fake and importlib.util.find_spec("teacher.gpu_lock") is None:
        return _STANDIN_GPU_LOCK
    from teacher import gpu_lock

    return gpu_lock


# ---------------------------------------------------------------- test engine


class FakeEngine:
    """Test-only engine for fake mode: CPU, no weights, deterministic.

    synthesize() records the request, runs hook(request) if one is set (tests use it to block or
    to raise), then returns min(FRAMES, max_new_tokens) frames, with finish_reason "length" when
    the cap is what stopped it and "eos" otherwise. Input texts containing __OOM__ or
    __FATAL_CUDA__ raise the two CUDA failures the real engine can raise, so that the 500 paths can
    be reached from a separate process. encode_audio() returns [10, n] with row k filled with k,
    where n = max(1, samples // 1000).
    """

    SAMPLE_RATE = 24000
    FRAMES = 30
    SAMPLES_PER_FRAME = 480

    def __init__(self, engine_mod, hook=None):
        self._mod = engine_mod
        self.hook = hook
        self.calls = []
        self.encoded = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def info(self):
        import torch

        return {
            "checkpoint": "fake",
            "checkpoint_revision": None,
            "fish_speech_commit": None,
            "torch": torch.__version__,
            "device": "cpu",
        }

    def encode_audio(self, wav, sample_rate):
        import torch

        with self._guard:
            self.encoded.append((len(wav), int(sample_rate)))
        n = max(1, len(wav) // 1000)
        return torch.arange(NUM_CODEBOOKS).unsqueeze(1).repeat(1, n).long()

    def synthesize(self, request):
        import numpy as np
        import torch

        with self._guard:
            self.calls.append(request)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.hook is not None:
                self.hook(request)
            if "__OOM__" in request.text:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated by the fake engine)")
            if "__FATAL_CUDA__" in request.text:
                raise RuntimeError("CUDA error: an illegal memory access was encountered (simulated by the fake engine)")
            frames = min(self.FRAMES, request.max_new_tokens)
            finish = "length" if frames == request.max_new_tokens else "eos"
            audio = np.linspace(-0.5, 0.5, frames * self.SAMPLES_PER_FRAME, dtype=np.float32)
            return self._mod.SynthesisResult(
                audio=audio,
                sample_rate=self.SAMPLE_RATE,
                codes=torch.zeros((NUM_CODEBOOKS, frames), dtype=torch.long),
                finish_reason=finish,
                completion_tokens=frames,
                timings={"prefill_s": 0.0, "generate_s": 0.0, "decode_audio_s": 0.0, "prompt_rows": 0, "graph": False},
            )
        finally:
            with self._guard:
                self.active -= 1


# ---------------------------------------------------------------- request parsing


@dataclass
class TakeSpec:
    text: str
    kind: str  # "audio_path" | "data" | "vq_codes"
    value: object  # path str | decoded bytes | nested list of ints


@dataclass
class SpeechSpec:
    text: str
    references: list
    previous_takes: list
    temperature: float
    top_p: float
    top_k: int | None
    epsilon_cutoff: float | None
    max_new_tokens: int


def _reject_constant(name):
    raise BadRequest(f"{name} is not allowed in JSON")


def load_json(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:  # JSONDecodeError is a ValueError
        raise BadRequest("request body must be UTF-8 JSON") from exc


def _reject_unknown(obj, allowed, where):
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise BadRequest(f"unknown field(s) in {where}: {', '.join(unknown)}")


def _check_text(value: str, where: str) -> str:
    """A lone surrogate (JSON \\ud800) is valid JSON but not valid UTF-8; refuse it here."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise BadRequest(f"{where} contains a character that is not valid Unicode") from None
    return value


def _number(value, name, default):
    if value is None:
        return default
    # bool is an int subclass in Python, so it has to be excluded by hand.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:  # a huge JSON integer
        raise BadRequest(f"{name} is out of range") from None
    if not math.isfinite(number):
        raise BadRequest(f"{name} must be a finite number")
    return number


def _int(value, name, default, minimum):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= INT64_MAX:
        raise BadRequest(f"{name} must be an integer from {minimum} to {INT64_MAX}")
    return value


def _check_codes(value, where):
    if not isinstance(value, list) or len(value) != NUM_CODEBOOKS:
        raise BadRequest(f"{where} must be a list of {NUM_CODEBOOKS} rows")
    width = None
    for row in value:
        if not isinstance(row, list) or not row:
            raise BadRequest(f"{where} rows must be non-empty lists")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise BadRequest(f"{where} rows must all have the same length")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, int) or not INT64_MIN <= v <= INT64_MAX:
                raise BadRequest(f"{where} must contain integers that fit in 64 bits")


def _parse_take(item, where) -> TakeSpec:
    if not isinstance(item, dict):
        raise BadRequest(f"{where} must be an object")
    _reject_unknown(item, TAKE_FIELDS, where)
    text = item.get("text")
    if not isinstance(text, str):
        raise BadRequest(f"{where}.text must be a string")
    _check_text(text, f"{where}.text")
    given = [k for k in SOURCE_FIELDS if item.get(k) is not None]
    if len(given) != 1:
        raise BadRequest(f"{where} needs exactly one of audio_path, data, vq_codes")
    kind = given[0]
    value = item[kind]
    if kind == "audio_path":
        if not isinstance(value, str) or not value:
            raise BadRequest(f"{where}.audio_path must be a non-empty string")
        _check_text(value, f"{where}.audio_path")
        # Windows reads / and \ alike as separators, so normalise before looking for the UNC prefix.
        if value.replace("/", "\\").startswith("\\\\"):
            raise BadRequest(f"{where}.audio_path must be a local path; UNC (network) paths are refused")
    elif kind == "data":
        if not isinstance(value, str):
            raise BadRequest(f"{where}.data must be a base64 string")
        # MIME-style base64 wraps lines; whitespace is not part of the encoding.
        try:
            value = base64.b64decode("".join(value.split()), validate=True)
        except (binascii.Error, ValueError):
            raise BadRequest(f"{where}.data is not valid base64") from None
    else:
        _check_codes(value, f"{where}.vq_codes")
    return TakeSpec(text=text, kind=kind, value=value)


def _parse_takes(value, where):
    if value is None:
        return []
    if not isinstance(value, list):
        raise BadRequest(f"{where} must be a list")
    return [_parse_take(item, f"{where}[{i}]") for i, item in enumerate(value)]


def parse_speech(payload) -> SpeechSpec:
    """Validate the request body. Pure: no engine, no GPU, no file access."""
    if not isinstance(payload, dict):
        raise BadRequest("request body must be a JSON object")
    _reject_unknown(payload, TOP_FIELDS, "request")
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip():
        raise BadRequest("input is required and must be a non-empty string")
    _check_text(text, "input")
    epsilon = _number(payload.get("epsilon_cutoff"), "epsilon_cutoff", None)
    if epsilon is not None and not 0.0 <= epsilon < 1.0:
        raise BadRequest("epsilon_cutoff must be in [0, 1)")
    return SpeechSpec(
        text=text,
        references=_parse_takes(payload.get("references"), "references"),
        previous_takes=_parse_takes(payload.get("previous_takes"), "previous_takes"),
        temperature=_number(payload.get("temperature"), "temperature", DEFAULT_TEMPERATURE),
        top_p=_number(payload.get("top_p"), "top_p", DEFAULT_TOP_P),
        top_k=_int(payload.get("top_k"), "top_k", None, minimum=1),
        epsilon_cutoff=epsilon,
        max_new_tokens=_int(payload.get("max_new_tokens"), "max_new_tokens", DEFAULT_MAX_NEW_TOKENS, minimum=1),
    )


def _read_audio(spec: TakeSpec, limit_seconds: float):
    """Decode a reference clip. Length is checked from the header before any samples are read."""
    import soundfile as sf

    if spec.kind == "audio_path" and not os.path.isfile(spec.value):
        raise BadRequest("reference audio_path is not a readable file")

    def open_source():  # a fresh source for each call: sf.info moves the read position
        return spec.value if spec.kind == "audio_path" else io.BytesIO(spec.value)

    try:
        info = sf.info(open_source())
    except Exception as exc:  # soundfile raises RuntimeError, and TypeError for RAW files
        raise BadRequest("reference audio could not be decoded") from exc
    if info.frames <= 0:
        raise BadRequest("reference audio is empty")
    seconds = info.frames / info.samplerate
    if seconds > limit_seconds:
        raise BadRequest(f"audio is {seconds:.1f} s long; the limit is {limit_seconds} s")
    try:
        wav, rate = sf.read(open_source(), dtype="float32")
    except Exception as exc:
        raise BadRequest("reference audio could not be decoded") from exc
    return wav, int(rate)


def _encode_wav(audio, sample_rate) -> bytes:
    import numpy as np
    import soundfile as sf

    data = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, data, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------- service


@dataclass
class Speech:
    wav: bytes
    result: object
    infer_s: float


class TeacherService:
    """Everything except the HTTP plumbing: the inference lock, the engine call, health.

    The engine is attached once it has loaded. Until then /health says loading and speech gets 503.
    """

    def __init__(self, engine_mod, *, lock_path=None, stop_event=None):
        self.mod = engine_mod
        self.engine = None
        self.lock_path = lock_path
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.stopping = False
        self.fatal = False
        self._info = None
        self._infer = threading.Lock()

    def attach_engine(self, engine):
        self._info = engine.info()
        self.engine = engine

    def health(self):
        if self.stopping:
            status = "stopping"
        elif self.engine is None:
            status = "loading"
        else:
            status = "ready"
        doc = {
            "status": status,
            "pid": os.getpid(),
            "engine": self._info,
            "reference_sampling": REFERENCE_SAMPLING,
            "lock": self.lock_path,
        }
        return (200 if status == "ready" else 503), doc

    def request_stop(self):
        self.stopping = True
        self.stop_event.set()

    def speak(self, payload) -> Speech:
        spec = parse_speech(payload)
        with self._infer:
            if self.stopping:
                raise Unavailable("server is shutting down")
            if self.engine is None:
                raise Unavailable("engine is loading")
            t0 = time.monotonic()
            try:
                # Reference audio is encoded on the GPU, so it runs under the same lock as synthesis.
                references = [self._take(t, MAX_REFERENCE_SECONDS) for t in spec.references]
                previous = [self._take(t, MAX_PREVIOUS_TAKE_SECONDS) for t in spec.previous_takes]
                request = self.mod.SynthesisRequest(
                    text=spec.text,
                    references=references,
                    previous_takes=previous,
                    temperature=spec.temperature,
                    top_p=spec.top_p,
                    top_k=spec.top_k,
                    epsilon_cutoff=spec.epsilon_cutoff,
                    max_new_tokens=spec.max_new_tokens,
                )
                result = self.engine.synthesize(request)
                infer_s = time.monotonic() - t0
                wav = _encode_wav(result.audio, result.sample_rate)
            except Exception as exc:
                if _failure_kind(exc) == "oom":
                    _empty_cuda_cache()  # before the next request gets the lock
                raise
        return Speech(wav=wav, result=result, infer_s=infer_s)

    def _take(self, spec: TakeSpec, limit_seconds: float):
        if spec.kind == "vq_codes":
            import torch

            codes = torch.tensor(spec.value, dtype=torch.long)
        else:
            wav, rate = _read_audio(spec, limit_seconds)
            codes = self.engine.encode_audio(wav, rate)
        return self.mod.Take(text=spec.text, codes=codes)


def _failure_kind(exc) -> str:
    """'oom': empty the cache and keep serving. 'fatal': the CUDA context is unusable, so the process
    must exit. 'error': anything else. The message is only searched, never logged."""
    import torch

    text = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text:
        return "oom"
    if isinstance(exc, RuntimeError) and any(marker in text for marker in FATAL_CUDA_MARKERS):
        return "fatal"
    return "error"


def _empty_cuda_cache():
    import torch

    try:
        torch.cuda.empty_cache()
    except Exception as exc:
        log.error("torch.cuda.empty_cache failed: %s", type(exc).__name__)


# ---------------------------------------------------------------- HTTP


def _media_type(value) -> str:
    return (value or "").split(";", 1)[0].strip().lower()


class _Handler(BaseHTTPRequestHandler):
    server_version = "d3-teacher"
    sys_version = ""
    timeout = IDLE_TIMEOUT_SECONDS  # socket timeout for reads

    def log_message(self, format, *args):  # one line per request is written by _done()
        pass

    @property
    def service(self) -> TeacherService:
        return self.server.service

    def do_GET(self):
        t0 = time.monotonic()
        if why := self._refusal():
            return self._send_error(403, why, t0, "Forbidden")
        if self.path == "/health":
            code, doc = self.service.health()
            return self._send_json(code, doc, t0)
        return self._send_error(404, "not found", t0, "NotFound")

    def do_POST(self):
        t0 = time.monotonic()
        if why := self._refusal():
            return self._send_error(403, why, t0, "Forbidden", drain=True)
        if self.path == SHUTDOWN_PATH:
            return self._shutdown(t0)
        if self.path != SPEECH_PATH:
            return self._send_error(404, "not found", t0, "NotFound", drain=True)
        if _media_type(self.headers.get("Content-Type")) != "application/json":
            return self._send_error(
                415, "Content-Type must be application/json", t0, "UnsupportedMediaType", drain=True
            )
        try:
            length = _content_length(self.headers.get("Content-Length"))
        except BadRequest as exc:
            return self._send_error(400, str(exc), t0, "BadRequest", drain=True)
        if length > MAX_BODY_BYTES:  # decided from the header; the body is never read
            return self._send_error(413, f"request body is over {MAX_BODY_BYTES} bytes", t0, "TooLarge", drain=True)
        try:
            speech = self.service.speak(load_json(self.rfile.read(length)))
        except (BadRequest, self.service.mod.InvalidRequestError) as exc:
            return self._send_error(400, str(exc), t0, type(exc).__name__)
        except Unavailable as exc:
            return self._send_error(503, str(exc), t0, "Unavailable")
        except Exception as exc:
            return self._engine_failed(exc, t0)
        self._send_speech(speech, t0)

    def _refusal(self):
        """Why this request is refused, or None. Loopback only, and never from a web page."""
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"{HOST}:{port}", f"localhost:{port}"):
            return f"Host must be {HOST}:{port} or localhost:{port}"
        if self.headers.get("Origin") is not None:
            return "requests with an Origin header are refused"
        return None

    def _engine_failed(self, exc, t0):
        kind = _failure_kind(exc)
        # Exception type and stack only: the message can carry request text or paths.
        frames = "".join(traceback.format_tb(exc.__traceback__)).rstrip()
        log.error("speech request failed (%s): %s\n%s", kind, type(exc).__name__, frames)
        if kind == "fatal":
            self.service.fatal = True
        try:
            self._send_error(500, "internal error", t0, "InternalError")
        finally:  # also when the client has gone and the 500 cannot be written
            if kind == "fatal":
                self.service.request_stop()

    def _shutdown(self, t0):
        if self.headers.get(SHUTDOWN_HEADER) != "1":
            # A browser cannot add this header cross-origin without a preflight, which we refuse.
            return self._send_error(403, f"{SHUTDOWN_HEADER}: 1 header required", t0, "Forbidden", drain=True)
        self._send_json(202, {"status": "stopping"}, t0)
        self.service.request_stop()

    def _send_speech(self, speech: Speech, t0):
        result = speech.result
        frames = int(result.completion_tokens)
        audio_s = len(result.audio) / result.sample_rate if result.sample_rate else 0.0
        extra = f" frames={frames} finish_reason={result.finish_reason} audio_s={audio_s:.2f} infer_s={speech.infer_s:.3f}"
        if audio_s > 0:
            extra += f" rtf={speech.infer_s / audio_s:.3f}"
        self._send(
            200,
            speech.wav,
            "audio/wav",
            {"X-Finish-Reason": result.finish_reason, "X-Completion-Tokens": str(frames)},
        )
        self._done(200, t0, extra)

    def _send_json(self, status, obj, t0):
        body = json.dumps(obj).encode("utf-8")  # ASCII only, so any string (lone surrogates too) can be sent
        self._send(status, body, "application/json; charset=utf-8")
        self._done(status, t0)

    def _send_error(self, status, message, t0, kind, drain=False):
        body = json.dumps({"error": {"message": message}}).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")
        if drain:
            self._drain_unread_body()
        self._done(status, t0, f" error={kind}")

    def _send(self, status, body, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _done(self, status, t0, extra=""):
        log.info("%s %s status=%d elapsed=%.3fs%s", self.command, self.path, status, time.monotonic() - t0, extra)

    def _drain_unread_body(self):
        """Close cleanly when the request body was not read. On Windows, closing with unread bytes
        sends a reset, which can discard the reply before the client reads it. Send FIN, then
        read briefly so the close is clean."""
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.5)
            for _ in range(16):  # at most 1 MiB
                if not self.connection.recv(65536):
                    break
        except OSError:
            pass


def _content_length(value) -> int:
    if value is None:
        raise BadRequest("Content-Length header is required")
    try:
        n = int(value)
    except ValueError:
        raise BadRequest("Content-Length must be an integer") from None
    if n < 0:
        raise BadRequest("Content-Length must not be negative")
    return n


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = False  # server_close() waits for requests that are still running
    allow_reuse_address = False  # HTTPServer defaults to True; on Windows that lets two processes share a port
    service = None

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # skip HTTPServer's getfqdn() lookup
        self.server_name = HOST
        self.server_port = self.server_address[1]


def bind_server(port: int) -> _HTTPServer:
    """Bind 127.0.0.1:port without listening yet, so a busy port fails before the engine loads."""
    httpd = _HTTPServer((HOST, port), _Handler, bind_and_activate=False)
    try:
        httpd.server_bind()
    except OSError:
        httpd.server_close()
        raise
    return httpd


def serve_until_stopped(service: TeacherService, httpd: _HTTPServer):
    """Listen, then serve until service.request_stop(). Then drain in-flight requests and return."""
    httpd.service = service
    httpd.server_activate()
    serving = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.25}, name="http-serve", daemon=True
    )
    serving.start()
    try:
        while not service.stop_event.wait(0.5) and serving.is_alive():
            pass
    finally:
        service.stopping = True
        if serving.is_alive():
            httpd.shutdown()
        serving.join()
        httpd.server_close()  # waits for running requests; queued ones answer 503 quickly


# ---------------------------------------------------------------- entry point


def write_state(path: Path, server_pid: int, port: int, lock: str) -> None:
    """Replace the state file atomically, so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(f"server_pid={server_pid}\nport={port}\nlock={lock}\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_engine(service, args, port, failure, stop):
    """Runs on its own thread, so /health answers while the engine loads. A real load cannot be
    interrupted; a fake load gives up early when stop is set."""
    try:
        if args.fake_engine and stop.wait(args.fake_load_seconds):
            log.info("stop requested while the engine was loading; the load was abandoned")
            return
        if args.engine:
            module, _, function = args.engine.partition(":")
            device = "cpu" if args.fake_engine else "cuda:0"  # test mode holds only a test lock
            engine = getattr(importlib.import_module(module), function)(args.checkpoint, device)
        elif args.fake_engine:
            engine = FakeEngine(service.mod)
        else:
            engine = service.mod.Engine.load(args.checkpoint, device="cuda:0")
        if stop.is_set():
            log.info("stop requested while the engine was loading; not serving it")
            return
        service.attach_engine(engine)  # reads engine.info(), which a foreign engine may get wrong
    except Exception as exc:
        failure.append(exc)
        stop.set()
        return
    log.info("engine loaded; serving on http://%s:%d", HOST, port)


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m teacher.server", description="Drama 3 teacher HTTP service.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}; 0 = any free port")
    parser.add_argument("--eta-minutes", type=int, default=DEFAULT_ETA_MINUTES, help="ETA written to the GPU lock")
    parser.add_argument(
        "--state-file", help="written once the port is bound (server_pid, port, lock); removed on exit"
    )
    parser.add_argument(
        "--engine", metavar="MODULE:FUNCTION",
        help="build the engine with FUNCTION(checkpoint, device) instead of the teacher's Engine.load",
    )
    parser.add_argument("--lock-owner", help="session named in the GPU lock")
    parser.add_argument("--lock-ticket", help="ticket named in the GPU lock")
    parser.add_argument("--fake-engine", action="store_true", help="test only: CPU fake engine, no weights")
    parser.add_argument("--lock-path", help="test only: lock file to use; required with --fake-engine")
    parser.add_argument("--fake-load-seconds", type=float, default=0.0, help="test only: fake engine load time")
    args = parser.parse_args(argv)
    if args.engine is not None and not all(args.engine.partition(":")[::2]):
        parser.error("--engine must be MODULE:FUNCTION")
    if args.fake_engine != (args.lock_path is not None):
        parser.error("--fake-engine and --lock-path must be given together (test only)")
    if args.fake_load_seconds and not args.fake_engine:
        parser.error("--fake-load-seconds is test only and needs --fake-engine")
    if args.fake_load_seconds < 0:
        parser.error("--fake-load-seconds must not be negative")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in 0..65535")
    if args.eta_minutes < 1:
        parser.error("--eta-minutes must be at least 1")
    return args


def _configure_logging():
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)


def main(argv=None) -> int:
    args = _parse_args(argv)
    _configure_logging()
    gpu = load_gpu_lock(fake=args.fake_engine)
    # Must happen before torch is imported anywhere in this process.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu.A100_UUID)
    engine_mod = load_engine_types(fake=args.fake_engine)
    lock_path = Path(args.lock_path) if args.fake_engine else gpu.A100_LOCK
    stop = threading.Event()
    failure = []

    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                gpu.gpu_lock(
                    f"teacher HTTP server 127.0.0.1:{args.port}", args.eta_minutes, path=lock_path,
                    **{key: value for key, value in (("owner", args.lock_owner), ("ticket", args.lock_ticket)) if value},
                )
            )
        except gpu.GpuBusyError as exc:
            log.error("%s", exc)
            log.error("not starting: the GPU lock is held; the engine was not loaded")
            return 1
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, lambda *_: stop.set())
        try:
            httpd = bind_server(args.port)
        except OSError as exc:
            log.error("not starting: cannot bind %s:%d: %s", HOST, args.port, exc)
            return 1
        stack.callback(httpd.server_close)
        port = httpd.server_address[1]
        if args.state_file:
            state = Path(args.state_file)
            write_state(state, os.getpid(), port, lock_path.as_posix())
            stack.callback(lambda: state.unlink(missing_ok=True))
        service = TeacherService(engine_mod, lock_path=lock_path.as_posix(), stop_event=stop)
        log.info("bound http://%s:%d; loading engine", HOST, port)
        loader = threading.Thread(
            target=_load_engine, args=(service, args, port, failure, stop), name="engine-load", daemon=True
        )
        loader.start()
        try:
            serve_until_stopped(service, httpd)
        except KeyboardInterrupt:
            log.info("interrupted; stopping")
        finally:
            stop.set()
            if loader.is_alive():
                log.info("waiting for the engine load to finish before releasing the GPU lock")
            loader.join()  # the GPU is released before the lock is
        if failure:
            log.error("engine failed to load", exc_info=failure[0])
            return 1
        if service.fatal:
            log.error("exiting after a fatal CUDA error; the GPU lock is released")
            return 3
        log.info("stopped; releasing the GPU lock")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Behaviour of teacher/server.py, observed over real HTTP and real processes.

Seams (fixed by the ticket): the HTTP interface, and the process lifecycle (GPU lock, state file,
exit codes, start/stop scripts). Most tests run the real HTTP server on a random port in this
process with FakeEngine; the lifecycle tests start real server processes; the script tests run
teacher/start_server.sh and stop_server.sh under Git Bash against a temporary state directory.

Request types come from teacher.engine once that module exists; until then server.py supplies
same-shape stand-ins (fake mode only). Nothing here touches the GPU, real weights, or the shared
lock file.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import logging
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from teacher import server

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT = 10.0
# Never go through HTTP_PROXY: the shell sets it, and it would break loopback requests.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SHUTDOWN = {"X-D3-Shutdown": "1"}
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")


def call(base, method, path, body=None, headers=None, timeout=TIMEOUT):
    """Return (status, headers, body). Error statuses are returned, not raised."""
    data = None
    req_headers = dict(headers or {})
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(base + path, data=data, method=method, headers=req_headers)
    try:
        with DIRECT.open(req, timeout=timeout) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def speak(base, payload, **kwargs):
    return call(base, "POST", "/v1/audio/speech", payload, **kwargs)


def error_message(body):
    return json.loads(body)["error"]["message"]


def wav_info(body):
    with wave.open(io.BytesIO(body), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def wav_bytes(samples, sample_rate):
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def codes(cols, base=0):
    """A valid 10 x cols vq_codes matrix whose values encode their own position."""
    return [[base + 100 * k + j for j in range(cols)] for k in range(10)]


def only(items):
    assert len(items) == 1, items
    return items[0]


def read_state(path):
    fields = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        fields[key] = value
    return fields


@pytest.fixture
def engine_mod():
    return server.load_engine_types(fake=True)


def make_harness(engine_mod, *, ready=True):
    """A real HTTP server on a random port in this process. ready=False leaves it loading."""
    engine = server.FakeEngine(engine_mod)
    service = server.TeacherService(engine_mod)
    if ready:
        service.attach_engine(engine)
    httpd = server.bind_server(0)
    thread = threading.Thread(
        target=server.serve_until_stopped, args=(service, httpd), name="test-server", daemon=True
    )
    thread.start()
    port = httpd.server_address[1]
    return SimpleNamespace(base=f"http://127.0.0.1:{port}", port=port, engine=engine, service=service, thread=thread)


def stop_harness(h):
    h.service.request_stop()
    h.thread.join(TIMEOUT)
    assert not h.thread.is_alive(), "server did not stop"


@pytest.fixture
def harness(engine_mod):
    h = make_harness(engine_mod)
    yield h
    stop_harness(h)


# ---------------------------------------------------------------- health, loading, shutdown


def test_health_is_200_when_ready_with_engine_info_sampling_note_and_pid(harness):
    status, _, body = call(harness.base, "GET", "/health")
    assert status == 200
    doc = json.loads(body)
    assert doc["status"] == "ready"
    assert doc["engine"] == harness.engine.info()
    assert isinstance(doc["reference_sampling"], str) and doc["reference_sampling"]
    assert doc["pid"] == os.getpid()


def test_health_is_503_while_loading_and_speech_waits_for_the_engine(engine_mod):
    h = make_harness(engine_mod, ready=False)
    try:
        status, _, body = call(h.base, "GET", "/health")
        doc = json.loads(body)
        assert status == 503
        assert doc["status"] == "loading"
        assert doc["pid"] == os.getpid()
        status, _, body = speak(h.base, {"input": "x"})
        assert status == 503
        assert "loading" in error_message(body)
        assert h.engine.calls == []
        h.service.attach_engine(h.engine)
        assert call(h.base, "GET", "/health")[0] == 200
        assert speak(h.base, {"input": "x"})[0] == 200
    finally:
        stop_harness(h)


def test_shutdown_during_loading_ends_the_serve_loop(engine_mod):
    h = make_harness(engine_mod, ready=False)
    status, _, _ = call(h.base, "POST", "/shutdown", headers=SHUTDOWN)
    assert status == 202
    h.thread.join(TIMEOUT)
    assert not h.thread.is_alive()


def test_shutdown_needs_the_guard_header_and_then_stops_the_service(harness):
    status, _, _ = call(harness.base, "POST", "/shutdown")
    assert status == 403
    assert call(harness.base, "GET", "/health")[0] == 200

    status, _, _ = call(harness.base, "POST", "/shutdown", headers=SHUTDOWN)
    assert status == 202
    harness.thread.join(TIMEOUT)
    assert not harness.thread.is_alive()
    with pytest.raises(urllib.error.URLError):
        call(harness.base, "GET", "/health", timeout=2)


def test_idle_connection_that_sends_nothing_does_not_hold_up_shutdown(harness):
    idle = socket.create_connection(("127.0.0.1", harness.port))
    try:
        status, _, _ = call(harness.base, "POST", "/shutdown", headers=SHUTDOWN)
        assert status == 202
        harness.thread.join(TIMEOUT + 6)  # the idle socket times out after a few seconds
        assert not harness.thread.is_alive()
    finally:
        idle.close()


def test_foreign_host_and_origin_are_refused_on_every_route(harness):
    port = harness.port
    foreign = {"Host": f"evil.example:{port}"}
    assert call(harness.base, "GET", "/health", headers=foreign)[0] == 403
    assert speak(harness.base, {"input": "x"}, headers=foreign)[0] == 403
    assert call(harness.base, "POST", "/shutdown", headers={**foreign, **SHUTDOWN})[0] == 403
    assert call(harness.base, "GET", "/health", headers={"Origin": "http://evil.example"})[0] == 403
    assert speak(harness.base, {"input": "x"}, headers={"Origin": "http://evil.example"})[0] == 403
    assert harness.engine.calls == []
    # Positive controls: the loopback names are accepted.
    assert call(harness.base, "GET", "/health", headers={"Host": f"localhost:{port}"})[0] == 200
    assert call(harness.base, "GET", "/health")[0] == 200


def test_speech_accepts_only_application_json(harness):
    status, _, body = speak(harness.base, {"input": "x"}, headers={"Content-Type": "text/plain"})
    assert status == 415
    assert error_message(body)
    status, _, _ = speak(harness.base, {"input": "x"}, headers={"Content-Type": "application/json; charset=utf-8"})
    assert status == 200
    assert harness.engine.calls and len(harness.engine.calls) == 1


# ---------------------------------------------------------------- field mapping


def test_minimal_request_uses_documented_defaults_and_returns_wav(harness):
    status, headers, body = speak(harness.base, {"input": "你好"})
    assert status == 200
    assert headers["Content-Type"] == "audio/wav"
    req = only(harness.engine.calls)
    assert req.text == "你好"
    assert req.references == [] and req.previous_takes == []
    assert req.temperature == 1.0
    assert req.top_p == 0.9
    assert req.top_k is None
    assert req.epsilon_cutoff is None
    assert req.max_new_tokens == 2048
    # FakeEngine produces 30 frames of 480 samples at 24 kHz, stopping at eos.
    assert headers["X-Finish-Reason"] == "eos"
    assert headers["X-Completion-Tokens"] == "30"
    assert wav_info(body) == (1, 2, 24000, 30 * 480)


def test_every_field_maps_onto_the_synthesis_request(harness):
    payload = {
        "input": "一二三",
        "references": [{"text": "参考文本", "vq_codes": codes(4)}],
        "previous_takes": [{"text": "上一轮", "vq_codes": codes(2, base=7)}],
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 40,
        "epsilon_cutoff": 0.05,
        "max_new_tokens": 100,
    }
    status, _, _ = speak(harness.base, payload)
    assert status == 200
    req = only(harness.engine.calls)
    assert req.text == "一二三"
    assert [(t.text, t.codes.tolist()) for t in req.references] == [("参考文本", codes(4))]
    assert [(t.text, t.codes.tolist()) for t in req.previous_takes] == [("上一轮", codes(2, base=7))]
    assert req.references[0].codes.dtype == torch.long
    assert (req.temperature, req.top_p, req.top_k, req.epsilon_cutoff, req.max_new_tokens) == (
        0.7,
        0.8,
        40,
        0.05,
        100,
    )


def test_length_finish_reason_when_max_new_tokens_caps_generation(harness):
    status, headers, body = speak(harness.base, {"input": "x", "max_new_tokens": 10})
    assert status == 200
    assert headers["X-Finish-Reason"] == "length"
    assert headers["X-Completion-Tokens"] == "10"
    assert wav_info(body)[3] == 10 * 480


def test_reference_audio_from_path_and_from_base64_is_encoded_by_the_engine(harness, tmp_path):
    samples = np.linspace(-0.1, 0.1, 3000, dtype=np.float32)
    path = tmp_path / "ref.wav"
    sf.write(path, samples, 24000, subtype="PCM_16")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    # FakeEngine.encode_audio returns [10, n] with row k filled with k, n = samples // 1000.
    expected = [[k, k, k] for k in range(10)]

    status, _, _ = speak(harness.base, {"input": "a", "references": [{"text": "p", "audio_path": str(path)}]})
    assert status == 200
    status, _, _ = speak(
        harness.base,
        {
            "input": "b",
            "references": [{"text": "d", "data": b64}],
            "previous_takes": [{"text": "prev", "data": b64}],
        },
    )
    assert status == 200

    by_path, by_data = harness.engine.calls
    assert by_path.references[0].codes.tolist() == expected
    assert by_data.references[0].codes.tolist() == expected
    assert by_data.previous_takes[0].codes.tolist() == expected
    assert harness.engine.encoded == [(3000, 24000)] * 3


def test_base64_with_line_breaks_is_decoded(harness):
    raw = wav_bytes(np.zeros(3000, dtype=np.float32), 24000)
    b64 = base64.encodebytes(raw).decode("ascii")  # MIME style: a newline every 76 characters
    assert "\n" in b64
    status, _, _ = speak(harness.base, {"input": "b", "references": [{"text": "d", "data": b64}]})
    assert status == 200
    assert harness.engine.encoded == [(3000, 24000)]


@pytest.mark.parametrize("seconds, status", [(61, 400), (60, 200)])
def test_reference_audio_is_limited_to_60_seconds_and_checked_before_encoding(harness, tmp_path, seconds, status):
    path = tmp_path / f"ref-{seconds}.wav"
    sf.write(path, np.zeros(seconds * 8000, dtype=np.float32), 8000, subtype="PCM_16")
    st, _, body = speak(harness.base, {"input": "x", "references": [{"text": "r", "audio_path": str(path)}]})
    assert st == status
    if status == 400:
        assert "60" in error_message(body)
        assert harness.engine.encoded == []
        assert harness.engine.calls == []


@pytest.mark.parametrize("seconds, status", [(96, 200), (101, 400)])
def test_previous_take_audio_may_be_as_long_as_the_service_output(harness, seconds, status):
    long_wav = base64.b64encode(wav_bytes(np.zeros(seconds * 8000, dtype=np.float32), 8000)).decode("ascii")
    st, _, _ = speak(harness.base, {"input": "x", "previous_takes": [{"text": "p", "data": long_wav}]})
    assert st == status
    assert len(harness.engine.encoded) == (1 if status == 200 else 0)


# ---------------------------------------------------------------- request validation


def _empty_wav_b64():
    return base64.b64encode(wav_bytes(np.zeros(0, dtype=np.float32), 24000)).decode("ascii")


INVALID_REQUESTS = [
    ("missing-input", {}),
    ("empty-input", {"input": ""}),
    ("blank-input", {"input": "   "}),
    ("non-string-input", {"input": 5}),
    ("lone-surrogate-input", {"input": "bad \ud800 text"}),
    ("lone-surrogate-field-name", {"input": "x", "\ud800": 1}),
    ("unknown-top-level", {"input": "x", "seed": 1}),
    ("unknown-response-format", {"input": "x", "response_format": "wav"}),
    ("unknown-reference-field", {"input": "x", "references": [{"text": "r", "vq_codes": codes(2), "speaker": "a"}]}),
    ("unknown-previous-field", {"input": "x", "previous_takes": [{"text": "p", "vq_codes": codes(2), "x": 1}]}),
    ("bool-temperature", {"input": "x", "temperature": True}),
    ("string-top-p", {"input": "x", "top_p": "0.9"}),
    ("nan-epsilon", {"input": "x", "epsilon_cutoff": float("nan")}),
    ("epsilon-at-one", {"input": "x", "epsilon_cutoff": 1.0}),
    ("negative-epsilon", {"input": "x", "epsilon_cutoff": -0.1}),
    ("infinite-temperature", {"input": "x", "temperature": float("inf")}),
    ("huge-int-temperature", {"input": "x", "temperature": 10**400}),
    ("huge-int-top-p", {"input": "x", "top_p": 10**400}),
    ("huge-int-epsilon", {"input": "x", "epsilon_cutoff": 10**400}),
    ("zero-top-k", {"input": "x", "top_k": 0}),
    ("float-top-k", {"input": "x", "top_k": 40.0}),
    ("bool-top-k", {"input": "x", "top_k": True}),
    ("top-k-beyond-int64", {"input": "x", "top_k": 2**70}),
    ("zero-max-new-tokens", {"input": "x", "max_new_tokens": 0}),
    ("max-new-tokens-beyond-int64", {"input": "x", "max_new_tokens": 2**70}),
    ("references-not-a-list", {"input": "x", "references": {"text": "r", "vq_codes": codes(2)}}),
    ("take-without-source", {"input": "x", "references": [{"text": "r"}]}),
    ("take-with-two-sources", {"input": "x", "references": [{"text": "r", "vq_codes": codes(2), "audio_path": "a.wav"}]}),
    ("take-without-text", {"input": "x", "references": [{"vq_codes": codes(2)}]}),
    ("lone-surrogate-take-text", {"input": "x", "references": [{"text": "\ud800", "vq_codes": codes(2)}]}),
    ("ragged-codes", {"input": "x", "references": [{"text": "r", "vq_codes": [[1, 2]] + [[1]] * 9}]}),
    ("nine-rows", {"input": "x", "references": [{"text": "r", "vq_codes": codes(2)[:9]}]}),
    ("bool-inside-codes", {"input": "x", "references": [{"text": "r", "vq_codes": [[True, 1]] + codes(2)[1:]}]}),
    ("float-inside-codes", {"input": "x", "references": [{"text": "r", "vq_codes": [[1.5, 1]] + codes(2)[1:]}]}),
    ("code-2-pow-63", {"input": "x", "references": [{"text": "r", "vq_codes": [[2**63, 1]] + codes(2)[1:]}]}),
    ("code-below-int64", {"input": "x", "references": [{"text": "r", "vq_codes": [[-(2**63) - 1, 1]] + codes(2)[1:]}]}),
    ("bad-base64", {"input": "x", "references": [{"text": "r", "data": "%%%not-base64%%%"}]}),
    (
        "undecodable-audio",
        {"input": "x", "references": [{"text": "r", "data": base64.b64encode(b"not audio").decode("ascii")}]},
    ),
    ("empty-audio", {"input": "x", "references": [{"text": "r", "data": _empty_wav_b64()}]}),
    ("missing-audio-file", {"input": "x", "references": [{"text": "r", "audio_path": "no-such-reference.wav"}]}),
]


@pytest.mark.parametrize(
    "path",
    ["\\\\server\\share\\a.wav", "//server/share/a.wav", "/\\server\\share\\a.wav", "\\/server/share/a.wav"],
    ids=["backslashes", "slashes", "slash-then-backslash", "backslash-then-slash"],
)
def test_unc_audio_path_is_refused_before_the_filesystem_is_touched(harness, monkeypatch, path):
    touched = []
    monkeypatch.setattr(os.path, "isfile", lambda p: touched.append(p) or False)
    status, _, body = speak(harness.base, {"input": "x", "references": [{"text": "r", "audio_path": path}]})
    assert status == 400
    assert "UNC" in error_message(body)
    assert touched == [], "a UNC path must not reach the file system (it can leak credentials)"
    assert harness.engine.calls == []


@pytest.mark.parametrize("payload", [p for _, p in INVALID_REQUESTS], ids=[i for i, _ in INVALID_REQUESTS])
def test_invalid_requests_are_400_with_json_error_and_never_reach_the_engine(harness, payload):
    status, headers, body = speak(harness.base, payload)
    assert status == 400
    assert headers["Content-Type"].startswith("application/json")
    assert error_message(body)
    assert harness.engine.calls == []
    assert harness.engine.encoded == []


def test_undecodable_raw_file_is_400_not_500(harness, tmp_path):
    path = tmp_path / "ref.raw"  # soundfile raises TypeError (no samplerate) for RAW files
    path.write_bytes(bytes(range(256)) * 16)
    status, _, body = speak(harness.base, {"input": "x", "references": [{"text": "r", "audio_path": str(path)}]})
    assert status == 400
    assert error_message(body)
    assert harness.engine.encoded == []


def test_deeply_nested_json_is_400_not_500(harness):
    body = b'{"input": "x", "x": ' + b"[" * 200000 + b"]" * 200000 + b"}"
    status, _, msg = speak(harness.base, body)
    assert status == 400
    assert error_message(msg)
    assert harness.engine.calls == []


# ---------------------------------------------------------------- engine errors and limits


def test_engine_invalid_request_error_is_400_with_its_message(harness, engine_mod):
    def reject(request):
        raise engine_mod.InvalidRequestError("prompt too long: 5000 > 4096")

    harness.engine.hook = reject
    status, _, body = speak(harness.base, {"input": "x"})
    assert status == 400
    assert error_message(body) == "prompt too long: 5000 > 4096"


def test_engine_crash_is_500_and_the_service_keeps_serving(harness):
    def boom(request):
        raise RuntimeError("simulated failure")

    harness.engine.hook = boom
    status, _, body = speak(harness.base, {"input": "x"})
    assert status == 500
    assert error_message(body)

    harness.engine.hook = None
    assert call(harness.base, "GET", "/health")[0] == 200
    status, _, _ = speak(harness.base, {"input": "y"})
    assert status == 200


def test_engine_crash_is_logged_by_type_and_stack_but_never_by_its_message(harness, caplog):
    caplog.set_level(logging.INFO, logger="teacher.server")

    def boom(request):
        raise RuntimeError(f"failed on {request.text}")  # the message carries request text

    harness.engine.hook = boom
    status, _, _ = speak(harness.base, {"input": "secret text 机密"})
    assert status == 500
    text = "\n".join(r.getMessage() for r in caplog.records if r.name == "teacher.server")
    assert "RuntimeError" in text
    assert "in boom" in text, "the stack frames must be logged"
    assert "secret" not in text and "机密" not in text


def test_out_of_memory_empties_the_cache_answers_500_and_keeps_serving(harness, monkeypatch):
    cleared = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    status, _, body = speak(harness.base, {"input": "__OOM__ x"})
    assert status == 500
    assert error_message(body)
    assert cleared == [True]
    assert call(harness.base, "GET", "/health")[0] == 200
    assert speak(harness.base, {"input": "y"})[0] == 200


def test_fatal_cuda_error_stops_the_service_even_when_the_client_has_gone(harness):
    entered, release = threading.Event(), threading.Event()

    def fail_after_client_leaves(request):
        entered.set()
        release.wait(TIMEOUT)
        time.sleep(0.2)  # let the reset reach the server before the reply is written
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    harness.engine.hook = fail_after_client_leaves
    body = json.dumps({"input": "x"}).encode("utf-8")
    sock = socket.create_connection(("127.0.0.1", harness.port), timeout=TIMEOUT)
    head = b"POST /v1/audio/speech HTTP/1.0\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
    sock.sendall(head % (harness.port, len(body)) + body)
    assert entered.wait(TIMEOUT)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()  # a reset: the 500 cannot be delivered
    release.set()
    harness.thread.join(TIMEOUT)
    assert not harness.thread.is_alive(), "a dead CUDA context must stop the service even if the reply fails"
    assert harness.service.fatal is True


def test_engine_load_failure_exits_1_and_releases_the_lock(tmp_path, monkeypatch):
    lock = tmp_path / "a100.lock"

    class BrokenEngine:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("simulated: checkpoint shard is missing")

    monkeypatch.setattr(server, "FakeEngine", BrokenEngine)
    code = server.main(["--checkpoint", "fake", "--fake-engine", "--lock-path", str(lock), "--port", "0"])
    assert code == 1
    assert not lock.exists()


def test_engine_flag_builds_the_engine_and_the_lock_names_its_user(tmp_path, monkeypatch):
    lock = tmp_path / "a100.lock"
    seen = []

    def build(checkpoint, device):
        seen.append((checkpoint, device, lock.read_text(encoding="utf-8")))
        raise RuntimeError("stop after recording the call")

    monkeypatch.setitem(sys.modules, "other_engine", SimpleNamespace(build=build))
    code = server.main(["--checkpoint", "ckpt-dir", "--fake-engine", "--lock-path", str(lock), "--port", "0",
                        "--engine", "other_engine:build", "--lock-owner", "d3-student", "--lock-ticket", "08"])

    assert code == 1 and not lock.exists()
    [(checkpoint, device, held)] = seen
    assert (checkpoint, device) == ("ckpt-dir", "cpu")
    assert held.startswith("d3-student / 08 / ")


def test_an_engine_that_cannot_be_served_stops_the_server(monkeypatch, tmp_path):
    # The load runs on its own thread: an error that escapes it would leave the server loading
    # for good, with the GPU lock held.
    monkeypatch.setitem(sys.modules, "other_engine", SimpleNamespace(build=lambda checkpoint, device: object()))
    args = server._parse_args(["--checkpoint", "c", "--fake-engine", "--lock-path", str(tmp_path / "lock"),
                               "--engine", "other_engine:build"])
    stop, failure = threading.Event(), []
    service = server.TeacherService(server.load_engine_types(fake=True), lock_path="lock", stop_event=stop)

    server._load_engine(service, args, 0, failure, stop)

    assert stop.is_set() and len(failure) == 1
    assert service.engine is None


@pytest.mark.parametrize("spec", ["other_engine", "other_engine:", ":build"])
def test_engine_flag_must_name_a_module_and_a_function(spec):
    with pytest.raises(SystemExit):
        server.main(["--checkpoint", "ckpt-dir", "--engine", spec])


def test_fatal_cuda_error_answers_500_and_stops_the_service(harness):
    status, _, body = speak(harness.base, {"input": "__FATAL_CUDA__ x"})
    assert status == 500
    assert error_message(body)
    harness.thread.join(TIMEOUT)
    assert not harness.thread.is_alive()
    assert harness.service.fatal is True
    with pytest.raises(urllib.error.URLError):
        call(harness.base, "GET", "/health", timeout=2)


def test_body_over_64mb_is_413_and_the_body_is_not_read(harness):
    port = harness.port
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        conn.putrequest("POST", "/v1/audio/speech")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(64 * 1024 * 1024 + 1))
        conn.endheaders()
        conn.send(b'{"input": "')  # the rest of the declared body never comes
        resp = conn.getresponse()
        assert resp.status == 413
        assert error_message(resp.read())
    finally:
        conn.close()
    assert harness.engine.calls == []
    assert call(harness.base, "GET", "/health")[0] == 200


# ---------------------------------------------------------------- concurrency and logging


def test_health_answers_and_a_second_request_waits_while_an_inference_runs(harness):
    entered, release = threading.Event(), threading.Event()

    def hold_first(request):
        if request.text == "first":
            entered.set()
            release.wait(TIMEOUT)

    harness.engine.hook = hold_first
    results = {}

    def run(name):
        results[name] = speak(harness.base, {"input": name})

    first = threading.Thread(target=run, args=("first",))
    first.start()
    assert entered.wait(TIMEOUT)

    second = threading.Thread(target=run, args=("second",))
    second.start()
    # A blocked /health would hit the 5 s socket timeout and raise here.
    assert call(harness.base, "GET", "/health", timeout=5)[0] == 200
    time.sleep(0.3)  # give the second request time to reach the server
    assert [r.text for r in harness.engine.calls] == ["first"]

    release.set()
    first.join(TIMEOUT)
    second.join(TIMEOUT)
    assert results["first"][0] == 200
    assert results["second"][0] == 200
    assert [r.text for r in harness.engine.calls] == ["first", "second"]
    assert harness.engine.max_active == 1


def test_each_request_logs_one_line_with_timing_frames_and_finish_reason_only(harness, caplog):
    caplog.set_level(logging.INFO, logger="teacher.server")
    status, _, _ = speak(harness.base, {"input": "secret sentence 机密"})
    assert status == 200
    lines = [r.getMessage() for r in caplog.records if r.name == "teacher.server"]
    speech = [ln for ln in lines if "/v1/audio/speech" in ln]
    assert len(speech) == 1
    assert "status=200" in speech[0]
    assert "elapsed=" in speech[0]
    assert "frames=30" in speech[0]
    assert "finish_reason=eos" in speech[0]
    assert not any("secret" in ln or "机密" in ln for ln in lines)


# ---------------------------------------------------------------- argument handling


@pytest.mark.parametrize(
    "argv",
    [
        ["--checkpoint", "x", "--lock-path", "p.lock"],
        ["--checkpoint", "x", "--fake-engine"],
        ["--checkpoint", "x", "--fake-load-seconds", "5"],
        ["--checkpoint", "x", "--port", "70000", "--fake-engine", "--lock-path", "p.lock"],
    ],
)
def test_fake_engine_and_lock_path_are_only_accepted_together_on_a_valid_port(argv):
    with pytest.raises(SystemExit) as exc:
        server.main(argv)
    assert exc.value.code == 2


# ---------------------------------------------------------------- real server processes


def _server_argv(*extra):
    return [sys.executable, "-m", "teacher.server", "--checkpoint", "fake-checkpoint", "--fake-engine", "--port", "0", *extra]


def _server_env():
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def _read(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True).stdout
    return f'"{pid}"'.encode() in out


def _wait_until_gone(pid, timeout=60):
    deadline = time.monotonic() + timeout
    while _pid_alive(pid):
        assert time.monotonic() < deadline, f"pid {pid} did not exit"
        time.sleep(0.2)


def _kill_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # By PID, never by image name: other sessions run python too.
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
    else:
        proc.kill()
    proc.wait(timeout=30)


def _wait_for_log_line(proc, log_path, pattern, what, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        m = re.search(pattern, _read(log_path))
        if m:
            return m.group(1)
        if proc.poll() is not None or time.monotonic() > deadline:
            raise AssertionError(f"{what} (rc={proc.poll()}):\n{_read(log_path)}")
        time.sleep(0.1)


def _wait_for_health(proc, log_path, base, want, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        with contextlib.suppress(urllib.error.URLError, OSError):
            if call(base, "GET", "/health", timeout=2)[0] == want:
                return
        if proc.poll() is not None or time.monotonic() > deadline:
            raise AssertionError(f"health never returned {want} (rc={proc.poll()}):\n{_read(log_path)}")
        time.sleep(0.2)


@contextlib.contextmanager
def fake_server_process(tmp_path, lock_path, *, extra=(), creationflags=0, want=200):
    log_path = tmp_path / "server.log"
    kwargs = {"creationflags": creationflags} if creationflags else {}
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            _server_argv("--lock-path", str(lock_path), *extra),
            cwd=REPO_ROOT,
            env=_server_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            **kwargs,
        )
    try:
        base = _wait_for_log_line(proc, log_path, r"bound (http://127\.0\.0\.1:\d+)", "server did not bind")
        _wait_for_health(proc, log_path, base, want)
        yield SimpleNamespace(proc=proc, base=base, port=int(base.rsplit(":", 1)[1]), log=log_path)
    finally:
        _kill_tree(proc)


def test_stop_request_exits_cleanly_and_releases_the_lock(tmp_path):
    lock = tmp_path / "a100.lock"
    with fake_server_process(tmp_path, lock) as srv:
        assert lock.exists(), "the lock must be held while serving"
        status, _, _ = call(srv.base, "POST", "/shutdown", headers=SHUTDOWN)
        assert status == 202
        assert srv.proc.wait(timeout=60) == 0
    assert not lock.exists()


@pytest.mark.skipif(os.name != "nt", reason="CTRL_BREAK_EVENT is a Windows console event")
def test_ctrl_break_stops_the_server_and_releases_the_lock(tmp_path):
    lock = tmp_path / "a100.lock"
    with fake_server_process(tmp_path, lock, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) as srv:
        assert lock.exists()
        server_pid = json.loads(call(srv.base, "GET", "/health")[2])["pid"]
        # The launcher and the server share this process group, so both receive the break.
        os.kill(srv.proc.pid, signal.CTRL_BREAK_EVENT)
        _wait_until_gone(server_pid)
    assert not lock.exists()


def test_stop_during_engine_load_releases_the_lock_and_exits(tmp_path):
    lock = tmp_path / "a100.lock"
    state = tmp_path / "server.pid"
    extra = ["--fake-load-seconds", "600", "--state-file", str(state)]
    with fake_server_process(tmp_path, lock, extra=extra, want=503) as srv:
        assert lock.exists()
        fields = read_state(state)
        assert int(fields["port"]) == srv.port
        status, _, _ = call(srv.base, "POST", "/shutdown", headers=SHUTDOWN)
        assert status == 202
        assert srv.proc.wait(timeout=30) == 0
    assert not lock.exists()
    assert not state.exists()


def test_state_file_records_the_server_pid_port_and_lock_and_is_removed_on_exit(tmp_path):
    lock = tmp_path / "a100.lock"
    state = tmp_path / "server.pid"
    with fake_server_process(tmp_path, lock, extra=["--state-file", str(state)]) as srv:
        fields = read_state(state)
        answered_pid = json.loads(call(srv.base, "GET", "/health")[2])["pid"]
        assert int(fields["server_pid"]) == answered_pid
        assert int(fields["port"]) == srv.port
        assert fields["lock"] == lock.as_posix()
        assert call(srv.base, "POST", "/shutdown", headers=SHUTDOWN)[0] == 202
        assert srv.proc.wait(timeout=60) == 0
    assert not state.exists()


def test_fatal_cuda_error_exits_with_code_3_and_releases_the_lock(tmp_path):
    lock = tmp_path / "a100.lock"
    with fake_server_process(tmp_path, lock) as srv:
        status, _, body = speak(srv.base, {"input": "__FATAL_CUDA__ x"})
        assert status == 500
        assert srv.proc.wait(timeout=60) == 3
    assert not lock.exists()


def test_lock_held_by_someone_else_refuses_to_start_and_leaves_the_lock_alone(tmp_path):
    lock = tmp_path / "a100.lock"
    held = "someone / ticket 99 / training run / 2026-11-26 18:00\n"
    lock.write_text(held, encoding="utf-8")
    log_path = tmp_path / "server.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            _server_argv("--lock-path", str(lock)),
            cwd=REPO_ROOT,
            env=_server_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        code = proc.wait(timeout=60)
    finally:
        _kill_tree(proc)
    out = _read(log_path)
    assert code != 0
    assert "someone / ticket 99 / training run" in out, "the lock text must be printed"
    assert "bound http" not in out, "the port must not be bound and the engine must not be loaded"
    assert lock.read_text(encoding="utf-8") == held


# ---------------------------------------------------------------- start and stop scripts


def _script_env(state_dir, **extra):
    env = _server_env()
    env["D3_TEACHER_PY"] = Path(sys.executable).as_posix()
    env["D3_TEACHER_STATE"] = Path(state_dir).as_posix()
    env.update(extra)
    return env


def _script(name):
    return (REPO_ROOT / "teacher" / name).as_posix()


def _run_script(name, args, env, timeout=120):
    """Run a script under Git Bash. Output goes to a temporary file, not a pipe: a server the script
    started can hold a pipe open, and then a timed-out run would never return. A script that overruns
    is killed with its whole process tree, so the server it started does not outlive the test."""
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(
            [GIT_BASH.as_posix(), _script(name), *args],
            cwd=REPO_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            out.seek(0)
            text = out.read().decode("utf-8", errors="replace")
            raise AssertionError(f"{name} did not finish within {timeout} s:\n{text}") from None
        out.seek(0)
        return SimpleNamespace(returncode=code, text=out.read().decode("utf-8", errors="replace"))


def _text(completed):
    return completed.text


def _cleanup_state(state_dir):
    pidfile = Path(state_dir) / "server.pid"
    if pidfile.exists():
        pid = read_state(pidfile).get("server_pid", "")
        if pid.isdigit() and _pid_alive(pid):
            subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True, timeout=30)


needs_git_bash = pytest.mark.skipif(not GIT_BASH.is_file(), reason="Git Bash not installed")


@needs_git_bash
def test_start_script_gives_up_at_its_cap_stops_the_server_and_leaves_no_lock(tmp_path):
    lock = tmp_path / "a100.lock"
    state_dir = tmp_path / "state"
    env = _script_env(state_dir, D3_START_TIMEOUT="4")
    try:
        done = _run_script(
            "start_server.sh",
            ["--checkpoint", "fake", "--fake-engine", "--lock-path", lock.as_posix(), "--port", "0", "--fake-load-seconds", "600"],
            env,
        )
        assert done.returncode != 0, _text(done)
        assert "not ready" in _text(done)
        assert not lock.exists()
        assert not (state_dir / "server.pid").exists()
    finally:
        _cleanup_state(state_dir)


@needs_git_bash
def test_start_and_stop_scripts_work_with_port_zero(tmp_path):
    lock = tmp_path / "a100.lock"
    state_dir = tmp_path / "state"
    env = _script_env(state_dir)
    try:
        up = _run_script("start_server.sh", ["--checkpoint", "fake", "--fake-engine", "--lock-path", lock.as_posix(), "--port", "0"], env)
        assert up.returncode == 0, _text(up)
        fields = read_state(state_dir / "server.pid")
        assert int(fields["port"]) > 0
        assert lock.exists()
        down = _run_script("stop_server.sh", [], env)
        assert down.returncode == 0, _text(down)
        assert not lock.exists()
        assert not (state_dir / "server.pid").exists()
    finally:
        _cleanup_state(state_dir)


@needs_git_bash
def test_killing_the_start_script_leaves_the_loading_server_running_and_stop_still_finds_it(tmp_path):
    lock = tmp_path / "a100.lock"
    state_dir = tmp_path / "state"
    env = _script_env(state_dir, D3_START_TIMEOUT="600")
    out = (tmp_path / "start.out").open("wb")
    proc = subprocess.Popen(
        [GIT_BASH.as_posix(), _script("start_server.sh"), "--checkpoint", "fake", "--fake-engine", "--lock-path", lock.as_posix(), "--port", "0", "--fake-load-seconds", "600"],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 90
        while not (state_dir / "server.pid").exists():
            assert time.monotonic() < deadline, _read(tmp_path / "start.out")
            time.sleep(0.2)
        fields = read_state(state_dir / "server.pid")
        proc.kill()
        proc.wait(timeout=30)
        out.close()
        assert _pid_alive(fields["server_pid"]), "the server must outlive its start script"
        probe = _run_script("stop_server.sh", [], env)
        assert probe.returncode == 0, _text(probe)
        assert not lock.exists()
    finally:
        if not out.closed:
            out.close()
        _cleanup_state(state_dir)

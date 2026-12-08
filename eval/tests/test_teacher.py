"""教师 HTTP 适配器：只测外部行为（请求 JSON、返回字节和头、错误分类、重试、就绪检查），用假服务器。"""

from __future__ import annotations

import base64
import time

import pytest
import requests

from d3eval.teacher import TeacherHTTPSynthesizer
from d3eval.tts import (
    BackendNotReadyError,
    Clip,
    NotStartedError,
    RejectedRequestError,
    SamplingParams,
    SynthesisError,
    TTSRequest,
)
from tests.support import FakeTeacher, Reply, dead_port, make_wav_bytes


def synth_for(url: str, sleeps: list[float], *, retries: int = 0, timeout: float = 5.0):
    return TeacherHTTPSynthesizer(
        url, timeout=timeout, retries=retries, backoff_s=1.0, sleep=sleeps.append
    )


def test_body_has_only_the_documented_keys():
    with FakeTeacher() as teacher:
        synth_for(teacher.url, []).synthesize(TTSRequest(id="a", text="你好"))
    assert teacher.paths == ["/v1/audio/speech"]
    assert teacher.bodies == [{"input": "你好", "temperature": 0.7, "top_p": 0.7, "top_k": 30}]


def test_none_fields_are_omitted_and_set_fields_are_sent():
    request = TTSRequest(
        id="a", text="x", sampling=SamplingParams(top_k=None, max_new_tokens=512)
    )
    with FakeTeacher() as teacher:
        synth_for(teacher.url, []).synthesize(request)
    assert teacher.bodies[0] == {
        "input": "x",
        "temperature": 0.7,
        "top_p": 0.7,
        "max_new_tokens": 512,
    }


def test_epsilon_cutoff_is_sent_only_when_set():
    request = TTSRequest(
        id="a",
        text="x",
        sampling=SamplingParams(temperature=1.0, top_p=1.0, top_k=None, epsilon_cutoff=1e-3),
    )
    with FakeTeacher() as teacher:
        synth_for(teacher.url, []).synthesize(request)
    assert teacher.bodies[0] == {"input": "x", "temperature": 1.0, "top_p": 1.0, "epsilon_cutoff": 0.001}


def test_references_are_bare_base64_with_text_and_data_only(tmp_path):
    ref_wav = make_wav_bytes(tag=7)
    ref_path = tmp_path / "prompt.wav"
    ref_path.write_bytes(ref_wav)
    request = TTSRequest(
        id="a", text="目标文字", references=(Clip(audio_path=ref_path, text="<|speaker:0|>提示"),)
    )
    with FakeTeacher() as teacher:
        synth_for(teacher.url, []).synthesize(request)
    body = teacher.bodies[0]
    assert set(body) == {"input", "temperature", "top_p", "top_k", "references"}
    (ref,) = body["references"]
    assert set(ref) == {"text", "data"}
    assert ref["text"] == "<|speaker:0|>提示"
    # validate=True 会拒掉 data:audio/wav;base64, 这类前缀，所以这里同时确认是裸 base64
    assert base64.b64decode(ref["data"], validate=True) == ref_wav


def test_previous_takes_are_sent_oldest_first_with_text_and_data_only(tmp_path):
    first, second = make_wav_bytes(tag=1), make_wav_bytes(tag=2)
    p1, p2 = tmp_path / "t1.wav", tmp_path / "t2.wav"
    p1.write_bytes(first)
    p2.write_bytes(second)
    request = TTSRequest(
        id="a",
        text="新版",
        previous_takes=(Clip(audio_path=p1, text="旧版一"), Clip(audio_path=p2, text="旧版二")),
    )
    with FakeTeacher() as teacher:
        synth_for(teacher.url, []).synthesize(request)
    body = teacher.bodies[0]
    assert "references" not in body
    takes = body["previous_takes"]
    assert [t["text"] for t in takes] == ["旧版一", "旧版二"]
    assert all(set(t) == {"text", "data"} for t in takes)
    assert [base64.b64decode(t["data"], validate=True) for t in takes] == [first, second]


def test_wav_bytes_are_returned_verbatim_with_headers():
    wav = make_wav_bytes(tag=9, sample_rate=24000)

    def policy(index, body):
        return Reply(
            200,
            {"X-Finish-Reason": "stop", "X-Sample-Rate": "24000", "X-Completion-Tokens": "123"},
            wav,
        )

    with FakeTeacher(policy) as teacher:
        result = synth_for(teacher.url, []).synthesize(TTSRequest(id="a", text="x"))
    assert result.wav_bytes == wav
    assert (result.sample_rate, result.finish_reason, result.completion_tokens) == (
        24000,
        "stop",
        123,
    )
    assert result.attempts == 1


def test_missing_headers_become_none_and_rate_comes_from_the_wav_header():
    wav = make_wav_bytes(tag=9, sample_rate=22050)
    with FakeTeacher(lambda i, b: Reply(200, {}, wav)) as teacher:
        result = synth_for(teacher.url, []).synthesize(TTSRequest(id="a", text="x"))
    assert (result.sample_rate, result.finish_reason, result.completion_tokens) == (
        22050,
        None,
        None,
    )


def test_4xx_is_rejected_at_once_without_retry():
    reply = Reply(400, {"Content-Type": "application/json"}, b'{"error": "unknown field"}')
    with FakeTeacher(lambda i, b: reply) as teacher:
        with pytest.raises(RejectedRequestError, match="unknown field") as info:
            synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "rejected"
    assert info.value.attempts == 1
    assert len(teacher.bodies) == 1


def test_503_is_retried_as_not_started_until_success():
    wav = make_wav_bytes(tag=3)

    def policy(index, body):
        if index < 2:
            return Reply(503, {}, b"busy")
        return Reply(200, {"X-Sample-Rate": "16000"}, wav)

    sleeps: list[float] = []
    with FakeTeacher(policy) as teacher:
        result = synth_for(teacher.url, sleeps, retries=3).synthesize(
            TTSRequest(id="a", text="x")
        )
    assert result.wav_bytes == wav
    assert result.attempts == 3
    assert len(teacher.bodies) == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]


def test_503_that_never_recovers_is_not_started_after_retries():
    with FakeTeacher(lambda i, b: Reply(503, {}, b"busy")) as teacher:
        with pytest.raises(NotStartedError) as info:
            synth_for(teacher.url, [], retries=2).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "not_started"
    assert info.value.attempts == 3
    assert len(teacher.bodies) == 3


def test_connection_refused_is_not_started_and_retried():
    sleeps: list[float] = []
    with pytest.raises(NotStartedError) as info:
        synth_for(f"http://127.0.0.1:{dead_port()}", sleeps, retries=2).synthesize(
            TTSRequest(id="a", text="x")
        )
    assert info.value.attempts == 3
    assert len(sleeps) == 2


def test_connect_timeout_is_retried_as_not_started(monkeypatch):
    wav = make_wav_bytes(tag=8)
    real_post = requests.Session.post
    calls = {"n": 0}

    def flaky_post(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise requests.exceptions.ConnectTimeout("connect timed out (test)")
        return real_post(self, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "post", flaky_post)
    with FakeTeacher(lambda i, b: Reply(200, {"X-Sample-Rate": "16000"}, wav)) as teacher:
        result = synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert result.wav_bytes == wav
    assert result.attempts == 3
    assert len(teacher.bodies) == 1  # 前两次根本没连上，服务端只收到一次


def test_read_timeout_is_not_retried_because_the_server_may_be_generating():
    wav = make_wav_bytes(tag=4)

    def policy(index, body):
        if index == 0:
            time.sleep(0.8)
        return Reply(200, {"X-Sample-Rate": "16000"}, wav)

    with FakeTeacher(policy) as teacher:
        with pytest.raises(SynthesisError) as info:
            synth_for(teacher.url, [], retries=3, timeout=0.2).synthesize(
                TTSRequest(id="a", text="x")
            )
    assert info.value.error_kind == "server_or_unknown"
    assert info.value.attempts == 1
    assert len(teacher.bodies) == 1


def test_500_is_not_retried():
    with FakeTeacher(lambda i, b: Reply(500, {}, b"boom")) as teacher:
        with pytest.raises(SynthesisError) as info:
            synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "server_or_unknown"
    assert len(teacher.bodies) == 1


def test_body_cut_short_mid_read_is_not_retried():
    wav = make_wav_bytes(tag=5)

    def policy(index, body):
        return Reply(200, {"X-Sample-Rate": "16000"}, wav[:40], declared_length=len(wav))

    with FakeTeacher(policy) as teacher:
        with pytest.raises(SynthesisError) as info:
            synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "server_or_unknown"
    assert len(teacher.bodies) == 1


def test_connection_closed_after_send_is_not_retried():
    with FakeTeacher(lambda i, b: Reply(abort=True)) as teacher:
        with pytest.raises(SynthesisError) as info:
            synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "server_or_unknown"
    assert len(teacher.bodies) == 1


def test_200_with_undecodable_body_is_an_error_and_not_retried():
    with FakeTeacher(lambda i, b: Reply(200, {}, b"<html>oops</html>")) as teacher:
        with pytest.raises(SynthesisError) as info:
            synth_for(teacher.url, [], retries=3).synthesize(TTSRequest(id="a", text="x"))
    assert info.value.error_kind == "server_or_unknown"
    assert len(teacher.bodies) == 1


def test_system_proxy_variables_are_ignored(monkeypatch):
    proxy = f"http://127.0.0.1:{dead_port()}"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    wav = make_wav_bytes(tag=6)
    with FakeTeacher(lambda i, b: Reply(200, {"X-Sample-Rate": "16000"}, wav)) as teacher:
        result = synth_for(teacher.url, [], retries=0).synthesize(TTSRequest(id="a", text="x"))
    assert result.wav_bytes == wav


READY_HEALTH = {
    "status": "ready",
    "pid": 4242,
    "engine": {
        "checkpoint": "ckpt-v2",
        "checkpoint_revision": "abc123",
        "fish_speech_commit": "f00d",
        "torch": "2.0.0",
        "device": "cuda:0",
    },
    "reference_sampling": {"epsilon_cutoff": 0.001},
    "lock": "D:/x.lock",
}


def test_check_ready_accepts_status_ready_without_posting_and_returns_the_model_identity():
    with FakeTeacher(health_body=READY_HEALTH) as teacher:
        identity = synth_for(teacher.url, []).check_ready()
    assert teacher.bodies == []
    # 环境字段（torch、device）不是模型身份，不记进 run.json
    assert identity == {
        "checkpoint": "ckpt-v2",
        "checkpoint_revision": "abc123",
        "fish_speech_commit": "f00d",
    }


def test_check_ready_refuses_a_service_that_answers_200_while_stopping():
    with FakeTeacher(health_body=dict(READY_HEALTH, status="stopping")) as teacher:
        with pytest.raises(BackendNotReadyError, match="stopping"):
            synth_for(teacher.url, []).check_ready()


def test_check_ready_refuses_a_200_answer_that_is_not_a_status_document():
    with FakeTeacher(health_body=b"ok") as teacher:
        with pytest.raises(BackendNotReadyError, match="JSON"):
            synth_for(teacher.url, []).check_ready()


def test_check_ready_refuses_a_service_that_is_not_ready():
    with FakeTeacher(health=503) as teacher:
        with pytest.raises(BackendNotReadyError, match="503"):
            synth_for(teacher.url, []).check_ready()


def test_check_ready_refuses_an_unreachable_service():
    with pytest.raises(BackendNotReadyError):
        TeacherHTTPSynthesizer(f"http://127.0.0.1:{dead_port()}").check_ready()


def test_identity_is_empty_when_the_service_reports_no_engine_block():
    with FakeTeacher(health_body={"status": "ready"}) as teacher:
        assert synth_for(teacher.url, []).check_ready() == {}


def test_defaults_match_the_service_contract():
    synth = TeacherHTTPSynthesizer("http://127.0.0.1:8300")
    assert synth.timeout == 1800

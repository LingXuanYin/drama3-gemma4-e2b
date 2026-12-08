"""教师 HTTP 适配器：d3-teacher 的包装服务（POST /v1/audio/speech，GET /health）。

服务端不认识的字段一律 400，所以请求体只带它认识的：input、references、previous_takes、
temperature、top_p，以及非 None 的 top_k、epsilon_cutoff、max_new_tokens。
references / previous_takes 每条只有 text 和 data（裸 base64 wav）。
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from d3eval.tts import (
    BackendNotReadyError,
    Clip,
    NotStartedError,
    RejectedRequestError,
    SynthesisError,
    TTSRequest,
    TTSResult,
    wav_info,
)

DEFAULT_TEACHER_URL = "http://127.0.0.1:8300"
_CONNECT_TIMEOUT_S = 10.0
_HEALTH_TIMEOUT_S = 10.0
# /health 的 engine 块里，决定模型身份的字段（续跑时不一致就拒绝）
IDENTITY_KEYS = ("checkpoint", "checkpoint_revision", "fish_speech_commit")


def _clip_json(clip: Clip) -> dict[str, str]:
    data = Path(clip.audio_path).read_bytes()
    return {"text": clip.text, "data": base64.b64encode(data).decode("ascii")}


def build_speech_body(request: TTSRequest) -> dict[str, Any]:
    s = request.sampling
    body: dict[str, Any] = {"input": request.text, "temperature": s.temperature, "top_p": s.top_p}
    if s.top_k is not None:
        body["top_k"] = s.top_k
    if s.epsilon_cutoff is not None:
        body["epsilon_cutoff"] = s.epsilon_cutoff
    if s.max_new_tokens is not None:
        body["max_new_tokens"] = s.max_new_tokens
    if request.references:
        body["references"] = [_clip_json(c) for c in request.references]
    if request.previous_takes:
        body["previous_takes"] = [_clip_json(c) for c in request.previous_takes]
    return body


def _never_connected(exc: requests.RequestException) -> bool:
    """TCP 连接还没建立（被拒、连接超时）：请求肯定没有到服务端。"""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    if isinstance(exc, requests.exceptions.ConnectionError) and exc.args:
        reason = getattr(exc.args[0], "reason", None)
        return isinstance(reason, (NewConnectionError, ConnectTimeoutError))
    return False


def _int_or_none(value: str | None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


class TeacherHTTPSynthesizer:
    """timeout 是读超时（秒，默认 1800：服务一次处理一条，单条可能要几分钟）。

    retries 只用于「确定没开始生成」的失败（连接被拒、连接超时、503）：第一次之后最多再试 retries 次，
    第 k 次重试前等 backoff_s * 2**(k-1) 秒。其他失败（读超时、连接中断、500、4xx、坏响应）一律不重试，
    因为服务端可能已经在生成。不对生成内容做任何挑选。
    sleep 可注入，方便测试。
    """

    name = "teacher"

    def __init__(
        self,
        base_url: str,
        timeout: float = 1800.0,
        retries: int = 3,
        *,
        connect_timeout: float = _CONNECT_TIMEOUT_S,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.connect_timeout = connect_timeout
        self.backoff_s = backoff_s
        self._sleep = sleep

    def check_ready(self) -> dict[str, Any]:
        """GET /health：HTTP 200 且 JSON 的 status == "ready"，否则抛 BackendNotReadyError。不发生成请求。

        停机中的服务也回 200，所以只看状态码不够。返回模型身份（/health 的 engine 块里有哪个
        IDENTITY_KEYS 就带哪个；环境字段 torch、device 不算），调用方记进 run.json。
        """
        url = f"{self.base_url}/health"
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=(self.connect_timeout, _HEALTH_TIMEOUT_S))
        except requests.RequestException as exc:
            raise BackendNotReadyError(
                f"teacher at {self.base_url} is not reachable ({type(exc).__name__}); "
                "start the service and try again"
            ) from exc
        if response.status_code != 200:
            raise BackendNotReadyError(
                f"teacher at {self.base_url} is not ready (GET /health -> HTTP {response.status_code}); "
                "wait for the service or start it, then try again"
            )
        try:
            document = response.json()
        except ValueError:
            document = None
        if not isinstance(document, dict):
            raise BackendNotReadyError(
                f"teacher at {self.base_url} did not answer GET /health with a JSON status document"
            )
        if document.get("status") != "ready":
            raise BackendNotReadyError(
                f"teacher at {self.base_url} is not ready (GET /health -> status={document.get('status')!r}); "
                "wait for it to come back, then try again"
            )
        engine = document.get("engine")
        if not isinstance(engine, dict):
            return {}
        return {key: engine[key] for key in IDENTITY_KEYS if key in engine}

    def synthesize(self, request: TTSRequest) -> TTSResult:
        try:
            body = build_speech_body(request)
        except OSError as exc:  # 参考音频读不出来：请求还没发出去
            raise NotStartedError(f"cannot read a reference audio file: {exc}", attempts=0) from exc
        content, headers, attempts = self._post(body)
        try:
            wav_rate, _ = wav_info(content)
        except ValueError as exc:
            raise SynthesisError(
                f"response is not a decodable WAV: {exc}", attempts=attempts
            ) from exc
        return TTSResult(
            wav_bytes=content,
            sample_rate=_int_or_none(headers.get("X-Sample-Rate")) or wav_rate,
            finish_reason=headers.get("X-Finish-Reason") or None,
            completion_tokens=_int_or_none(headers.get("X-Completion-Tokens")),
            attempts=attempts,
        )

    def _post(self, body: dict[str, Any]):
        """返回 (响应体, 响应头, 发出去的次数)。"""
        url = f"{self.base_url}/v1/audio/speech"
        attempts = 0
        last = "no attempt"
        for retry in range(self.retries + 1):
            if retry:
                self._sleep(self.backoff_s * 2 ** (retry - 1))
            attempts += 1
            try:
                with requests.Session() as session:
                    session.trust_env = False  # 不读环境里的代理（HTTP(S)_PROXY）
                    response = session.post(
                        url, json=body, timeout=(self.connect_timeout, self.timeout)
                    )
            except requests.RequestException as exc:
                if _never_connected(exc):
                    last = f"could not connect ({type(exc).__name__})"
                    continue
                raise SynthesisError(
                    f"request was sent but failed: {type(exc).__name__}: {exc}", attempts=attempts
                ) from exc
            status = response.status_code
            if status == 503:
                last = "HTTP 503"  # 服务端没有开始生成，可以重试
                continue
            if 400 <= status < 500:
                raise RejectedRequestError(f"HTTP {status}: {response.text[:500]}", attempts=attempts)
            if 200 <= status < 300:
                return response.content, response.headers, attempts
            raise SynthesisError(f"HTTP {status}: {response.text[:200]}", attempts=attempts)
        raise NotStartedError(
            f"no connection after {attempts} attempt(s); last: {last}", attempts=attempts
        )

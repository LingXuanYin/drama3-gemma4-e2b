"""统一推理接口：教师和学生都实现「请求 → wav」。

数据类型照工单原文，字段和含义不要改（学生适配器和打分端照这里写）。
后来加的：SamplingParams.epsilon_cutoff、SAMPLING_PRESETS、TTSResult.attempts、错误类型的 error_kind。
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Clip:            # 一段音频及其文字稿
    audio_path: Path
    text: str          # 可带 <|speaker:N|>


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.7
    top_p: float = 0.7
    top_k: int | None = 30            # None = 请求里不带（不设上限）
    max_new_tokens: int | None = None # None = 请求里不带
    epsilon_cutoff: float | None = None  # None = 请求里不带；有值 = reference sampling


# 三个预设（--sampling 用）。单独给的参数覆盖预设。
SAMPLING_PRESETS: dict[str, SamplingParams] = {
    "report": SamplingParams(temperature=0.7, top_p=0.7, top_k=30),
    "nocap": SamplingParams(temperature=1.0, top_p=0.9, top_k=None),
    "reference": SamplingParams(temperature=1.0, top_p=1.0, top_k=None, epsilon_cutoff=1e-3),
}


@dataclass(frozen=True)
class TTSRequest:
    id: str
    text: str                                 # 可带 <|speaker:N|> 和 [laughs] 这类 point tag
    references: tuple[Clip, ...] = ()         # 空 = 无参考模式
    previous_takes: tuple[Clip, ...] = ()     # 续写编辑的上一版（文字稿 + 音频），旧的在前
    sampling: SamplingParams = SamplingParams()


@dataclass(frozen=True)
class TTSResult:
    wav_bytes: bytes
    sample_rate: int
    finish_reason: str | None       # 后端不报就是 None
    completion_tokens: int | None
    attempts: int = 1               # 这一条实际发给后端的次数（自动重试计入）


class Synthesizer(Protocol):
    name: str

    def synthesize(self, request: TTSRequest) -> TTSResult: ...


class SynthesisError(Exception):
    """合成失败。默认 error_kind = server_or_unknown：请求可能已经到了服务端，不自动重试。

    attempts：这一次调用里实际发出去的请求次数（没发出去就是 0）。
    """

    error_kind = "server_or_unknown"

    def __init__(self, message: str, *, attempts: int = 1) -> None:
        super().__init__(message)
        self.attempts = attempts


class RejectedRequestError(SynthesisError):
    """请求本身被拒（4xx），或者这条请求无法满足（例如没有真人录音）。不重试。"""

    error_kind = "rejected"


class NotStartedError(SynthesisError):
    """确定服务端没有开始生成（连接被拒、连接超时、503）。这是唯一会自动重试的一类。"""

    error_kind = "not_started"


class BackendNotReadyError(RuntimeError):
    """后端没有就绪（例如教师的 /health 不是 200）。开跑前抛出，什么都不写。"""


@dataclass(frozen=True)
class EvalItem:
    """一条评测输入：统一请求 + 数据集元信息（meta 原样写进 requests.jsonl）。"""

    request: TTSRequest
    meta: Mapping[str, Any]


def wav_info(data: bytes) -> tuple[int, float | None]:
    """从 RIFF/WAVE 头读 (采样率, 时长秒)。不是可解码的 WAV 就抛 ValueError。"""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos = 12
    sample_rate = byte_rate = data_size = None
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        body = pos + 8
        if chunk_id == b"fmt ":
            if size < 16 or body + 16 > len(data):
                raise ValueError("truncated fmt chunk")
            _, _, sample_rate, byte_rate, _, _ = struct.unpack("<HHIIHH", data[body:body + 16])
        elif chunk_id == b"data":
            data_size = min(size, len(data) - body)  # 流式写出的头可能写着 0xFFFFFFFF
            break
        pos = body + size + (size & 1)
    if sample_rate is None or data_size is None:
        raise ValueError("missing fmt or data chunk")
    if sample_rate <= 0:
        raise ValueError("non-positive sample rate")
    return sample_rate, (data_size / byte_rate if byte_rate else None)


class GroundTruthSynthesizer:
    """真人录音直通：返回这一条的 gt_wav 字节（不是模型输出）。用来跑通整条链路和管线自检。

    gt_wavs 是 请求 id -> 真人录音路径（没有录音就是 None）。
    """

    name = "ground-truth"

    def __init__(self, gt_wavs: Mapping[str, Path | None]) -> None:
        self._gt_wavs = dict(gt_wavs)

    def synthesize(self, request: TTSRequest) -> TTSResult:
        if request.id not in self._gt_wavs:
            raise RejectedRequestError(f"no ground-truth registered for {request.id}", attempts=1)
        path = self._gt_wavs[request.id]
        if path is None:
            raise RejectedRequestError(f"no ground-truth recording for {request.id}", attempts=1)
        path = Path(path)
        if not path.is_file():
            raise RejectedRequestError(f"ground-truth wav missing: {path}", attempts=1)
        data = path.read_bytes()
        try:
            sample_rate, _ = wav_info(data)
        except ValueError as exc:
            raise RejectedRequestError(
                f"ground-truth file is not a decodable WAV: {path}: {exc}", attempts=1
            ) from exc
        return TTSResult(
            wav_bytes=data, sample_rate=sample_rate, finish_reason=None, completion_tokens=None
        )

"""Helpers for the seedtts tests: synthetic audio and fake run dirs. No models, no GPU, no real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from d3eval.runfiles import RunDir

SR = 16000
TEXT = "今天天气很好我们出去走走吧"  # 13 spoken characters
SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}


def speech_like(seconds: float) -> np.ndarray:
    """Two tones gated into 0.2 s voiced and 0.05 s silent syllables: energy changes, so no steady run."""
    t = np.arange(int(round(seconds * SR))) / SR
    tone = 0.6 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
    voiced = (t % 0.25) < 0.20
    return 0.3 * tone * voiced


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(round(seconds * SR)))


def white_noise(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.1 * rng.standard_normal(int(round(seconds * SR)))


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, SR, subtype="PCM_16")


def make_run(root: Path, takes: list[dict], *, name: str = "run", dataset: str = "test-zh") -> Path:
    """A fake run dir (the layout of d3eval/runfiles.py) from take specs:

    id, text (default TEXT), audio (np array | bytes | None), status ok|error (default ok),
    finish_reason (default "stop"), cer_text (default text).
    Every request gets a prompt wav under root/prompts (SIM needs it). None audio with status ok = wav missing.
    """
    rd = RunDir(root / name)
    rd.write_run({
        "backend": "teacher-batch", "backend_url": None, "model_tag": "fake", "dataset": dataset,
        "sampling": SAMPLING, "created_at": "2026-12-02T00:00:00+00:00", "git_commit": None,
    })
    requests, results = [], []
    for spec in takes:
        uid = spec["id"]
        text = spec.get("text", TEXT)
        prompt = root / "prompts" / f"{uid}.wav"
        if not prompt.exists():
            write_wav(prompt, speech_like(2.0))
        requests.append({
            "id": uid, "text": text,
            "references": [{"audio_path": prompt.as_posix(), "text": "参考文字"}],
            "previous_takes": [], "sampling": SAMPLING,
            "meta": {"dataset": dataset, "ability": "voice_cloning", "gt_wav": None,
                     "cer_text": spec.get("cer_text", text), "ref_source": "zh"},
        })
        status = spec.get("status", "ok")
        audio = spec.get("audio")
        if status == "ok":
            if isinstance(audio, bytes):
                rd.wav_path(uid).parent.mkdir(parents=True, exist_ok=True)
                rd.wav_path(uid).write_bytes(audio)
            elif audio is not None:
                write_wav(rd.wav_path(uid), audio)
            results.append({
                "id": uid, "status": "ok", "wav": rd.wav_relpath(uid),
                "finish_reason": spec.get("finish_reason", "stop"), "completion_tokens": 10, "sample_rate": SR,
                "duration_s": None, "elapsed_s": 0.1, "error_kind": None, "attempts": 1, "error": None,
            })
        else:
            results.append({
                "id": uid, "status": "error", "wav": None, "finish_reason": None, "completion_tokens": None,
                "sample_rate": None, "duration_s": None, "elapsed_s": 0.1, "error_kind": "server_or_unknown",
                "attempts": 1, "error": "boom",
            })
    rd.append_requests(requests)
    for row in results:
        rd.append_result(row)
    return rd.path


def write_scores(run: Path, metric: str, values: dict[str, float]) -> None:
    """scores/<metric>.jsonl rows in the scorer's shape (only the fields the report reads, plus an id)."""
    path = RunDir(run).scores_dir / f"{metric}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for uid, value in values.items():
            f.write(json.dumps({"id": uid, metric: value}, ensure_ascii=False) + "\n")

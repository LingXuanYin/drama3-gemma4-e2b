"""Seed-TTS-eval 测试集读取（官方 README 的 meta 行格式）。

每行：文件名|prompt 的文字|prompt 音频|要合成的文字|对应真人录音（可能没有）
音频路径相对 meta 文件所在目录。test-zh = zh/meta.lst，test-hard = zh/hardcase.lst。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from d3eval.tts import Clip, EvalItem, SamplingParams, TTSRequest

# 默认数据根目录（本机约定：大体积数据放 O 盘）。可用参数或环境变量覆盖。
DEFAULT_SEEDTTS_ROOT = Path(r"D:\drama3_data\eval\seed-tts-eval")
ENV_SEEDTTS_ROOT = "D3EVAL_SEEDTTS_ROOT"

DATASET_META = {
    "test-zh": "zh/meta.lst",
    "test-hard": "zh/hardcase.lst",
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")  # id 会变成 wavs/<id>.wav 文件名


class DatasetError(ValueError):
    """meta 文件格式不对、引用的 prompt 音频缺失、id 重复等。"""


def resolve_seedtts_root(root: str | os.PathLike | None = None) -> Path:
    """参数 > 环境变量 D3EVAL_SEEDTTS_ROOT > 默认路径。"""
    if root is not None:
        return Path(root)
    env = os.environ.get(ENV_SEEDTTS_ROOT)
    return Path(env) if env else DEFAULT_SEEDTTS_ROOT


def _clips(rows, where: str, key: str) -> tuple[Clip, ...]:
    out = []
    for i, c in enumerate(rows):
        if not isinstance(c, dict) or not isinstance(c.get("audio_path"), str) or not isinstance(c.get("text"), str):
            raise DatasetError(f"{where}: {key}[{i}] needs a string audio_path and text")
        out.append(Clip(audio_path=Path(c["audio_path"]), text=c["text"]))
    return tuple(out)


def load_request_file(
    path: str | os.PathLike,
    sampling: SamplingParams,
) -> list[EvalItem]:
    """Read a requests.jsonl (the run-dir request format; the request builder writes this format).

    Each row: {id, text, references, previous_takes, sampling, meta}. The row's sampling is ignored:
    every item gets `sampling`, the one the command line asks for. meta is carried as-is; its
    `dataset` must be a non-empty string, the same in every row, and becomes the run's dataset label.
    A missing reference or previous-take audio file is an error (listed, up to 20).
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"request file not found: {path}")
    items: list[EvalItem] = []
    seen: set[str] = set()
    datasets: set[str] = set()
    missing: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            row = json.loads(raw)
        except ValueError as exc:
            raise DatasetError(f"{where}: not JSON ({exc})") from None
        if not isinstance(row, dict):
            raise DatasetError(f"{where}: not a JSON object")
        utt_id = row.get("id")
        if not isinstance(utt_id, str) or not _ID_RE.match(utt_id):
            raise DatasetError(f"{where}: id {utt_id!r} has characters outside [A-Za-z0-9_.-]")
        if utt_id in seen:
            raise DatasetError(f"{where}: duplicate id {utt_id!r}")
        seen.add(utt_id)
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetError(f"{where}: text must be a non-empty string")
        meta = row.get("meta")
        if not isinstance(meta, dict):
            raise DatasetError(f"{where}: meta must be an object")
        dataset = meta.get("dataset")
        if not isinstance(dataset, str) or not dataset:
            raise DatasetError(f"{where}: meta.dataset must be a non-empty string")
        datasets.add(dataset)
        references = _clips(row.get("references", []), where, "references")
        previous = _clips(row.get("previous_takes", []), where, "previous_takes")
        for clip in (*references, *previous):
            if not clip.audio_path.is_file():
                missing.append(f"{utt_id}: {clip.audio_path}")
        items.append(
            EvalItem(
                request=TTSRequest(
                    id=utt_id,
                    text=text,
                    references=references,
                    previous_takes=previous,
                    sampling=sampling,
                ),
                meta=dict(meta),
            )
        )
    if missing:
        shown = "; ".join(missing[:20])
        more = len(missing) - 20
        suffix = f" (and {more} more)" if more > 0 else ""
        raise DatasetError(f"{len(missing)} audio file(s) referenced by {path} are missing: {shown}{suffix}")
    if not items:
        raise DatasetError(f"{path} has no requests")
    if len(datasets) != 1:
        raise DatasetError(f"{path} mixes meta.dataset values {sorted(datasets)}; one run has one dataset")
    return items


def load_dataset(
    name: str,
    root: str | os.PathLike | None = None,
    sampling: SamplingParams | None = None,
) -> list[EvalItem]:
    """读一个测试集，每条一个 EvalItem：一个 reference（prompt 音频 + 文字）+ meta。

    真人录音缺失不算错误（gt_wav 为 None 或指向不存在的文件），由 ground-truth 后端在合成时报错。
    prompt 音频缺失在这里直接报错。
    """
    if name not in DATASET_META:
        raise DatasetError(f"unknown dataset {name!r}; choose from {sorted(DATASET_META)}")
    meta_path = resolve_seedtts_root(root) / DATASET_META[name]
    if not meta_path.is_file():
        raise DatasetError(f"meta file not found: {meta_path}")
    base = meta_path.parent
    sampling = sampling or SamplingParams()

    items: list[EvalItem] = []
    seen: set[str] = set()
    missing_prompts: list[str] = []
    text = meta_path.read_text(encoding="utf-8-sig")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        fields = [f.strip() for f in raw.split("|")]
        if len(fields) not in (4, 5):
            raise DatasetError(
                f"{meta_path}:{lineno}: expected 4 or 5 '|'-separated fields, got {len(fields)}"
            )
        utt_id, prompt_text, prompt_rel, infer_text = fields[:4]
        gt_rel = fields[4] if len(fields) == 5 else ""
        if not _ID_RE.match(utt_id):
            raise DatasetError(f"{meta_path}:{lineno}: id {utt_id!r} has characters outside [A-Za-z0-9_.-]")
        if utt_id in seen:
            raise DatasetError(f"{meta_path}:{lineno}: duplicate id {utt_id!r}")
        seen.add(utt_id)

        prompt = (base / prompt_rel).resolve()
        if not prompt.is_file():
            missing_prompts.append(f"{utt_id}: {prompt}")
        if gt_rel:
            gt = (base / gt_rel).resolve().as_posix()
        elif name == "test-zh":
            # 真实的 zh/meta.lst 是 4 段，没有第 5 列；真人录音按 id 放在 wavs/ 下，存在才用。
            # 只对 test-zh：hardcase.lst 复用了 meta.lst 的 id 但换了文字，wavs/<id>.wav 是别的句子
            by_id = base / "wavs" / f"{utt_id}.wav"
            gt = by_id.resolve().as_posix() if by_id.is_file() else None
        else:
            gt = None

        items.append(
            EvalItem(
                request=TTSRequest(
                    id=utt_id,
                    text=infer_text,
                    references=(Clip(audio_path=prompt, text=prompt_text),),
                    sampling=sampling,
                ),
                meta={
                    "dataset": name,
                    "ability": "voice_cloning",
                    "gt_wav": gt,
                    "cer_text": infer_text,
                    "ref_source": "zh",
                },
            )
        )

    if missing_prompts:
        shown = "; ".join(missing_prompts[:20])
        more = len(missing_prompts) - 20
        suffix = f" (and {more} more)" if more > 0 else ""
        raise DatasetError(
            f"{len(missing_prompts)} prompt audio file(s) referenced by {meta_path} are missing: {shown}{suffix}"
        )
    return items

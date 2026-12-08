"""Check the scoring environment without touching the GPU.

Asserts the CUDA 12.6 build of torch and that its arch list contains sm_80 (the A100, the default card), then
imports every library the scoring path needs. Exits non-zero on the first failure.

The matrix-multiply check on the GPU is in smoke_assets.py, because it needs the GPU lock.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d3eval.paths import layout  # noqa: E402

# s3prl takes its download dir from Path.home() at import time. Point home at O: before the s3prl
# import below, or the import can create a .cache directory on C:.
os.environ.update(layout().sim_env())

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    status = "ok  " if ok else "FAIL"
    print(f"[{status}] {label}" + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def dist_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "missing"


print(f"python {sys.version.split()[0]} at {sys.executable}")

try:
    import torch

    check("torch is the +cu126 build", torch.__version__.endswith("+cu126"), torch.__version__)
    check("torch built against CUDA 12.6", torch.version.cuda == "12.6", str(torch.version.cuda))
    arch_list = torch.cuda.get_arch_list()
    check("arch list contains sm_80 (A100, the default card)", "sm_80" in arch_list, " ".join(arch_list))
except Exception as exc:  # noqa: BLE001 - report and keep going so every problem shows
    check("torch import", False, repr(exc))

for module in [
    "torchaudio",
    "funasr",
    "modelscope",
    "zhconv",
    "zhon.hanzi",
    "jiwer",
    "fire",
    "librosa",
    "soundfile",
    "scipy",
    "transformers",
    "gdown",
    "huggingface_hub",
    "tqdm",
    "requests",
    "s3prl",
]:
    try:
        importlib.import_module(module)
        check(f"import {module}", True)
    except Exception as exc:  # noqa: BLE001
        check(f"import {module}", False, repr(exc))

try:
    from jiwer import compute_measures  # noqa: F401 - official run_wer.py needs this name

    check("jiwer.compute_measures exists", True, f"jiwer {dist_version('jiwer')}")
except Exception as exc:  # noqa: BLE001
    check("jiwer.compute_measures exists", False, repr(exc))

for name in ["torch", "torchaudio", "funasr", "modelscope", "jiwer", "transformers", "numpy", "s3prl"]:
    print(f"  {name}=={dist_version(name)}")

if failures:
    print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
    raise SystemExit(1)
print("environment checks passed")

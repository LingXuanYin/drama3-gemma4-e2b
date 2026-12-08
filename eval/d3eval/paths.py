"""Where the d3-eval assets and caches live. Stdlib only.

Everything sits on D:, nothing on C:.

  D:\\drama3_data\\eval\\     assets: test set, official repo, SIM weights, downloads, manifest
  D:\\drama3_data\\cache\\    caches and temp: uv, pip, HF, ModelScope, torch hub, s3prl, UTMOS
  D:\\drama3_data\\envs\\     venvs, and the uv-managed Python they are built from

D3EVAL_ROOT, D3EVAL_CACHE_ROOT and the per-asset variables below move things. Library cache
variables (HF_HOME and friends) are not read from the caller's environment: a stray C: path there
would send downloads back to C:. cache_env() sets them instead.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DATA_ROOT = Path(r"D:\drama3_data")
DEFAULT_ROOT = DATA_ROOT / "eval"
DEFAULT_CACHE_ROOT = DATA_ROOT / "cache"
PYTHON_INSTALL_DIR = DATA_ROOT / "envs" / "python"  # uv-managed interpreters; the venvs are built from here

# Mirror-only sources. Hugging Face comes from hf-mirror.com, wheels and sdists from the Tsinghua
# PyPI mirror, paraformer from ModelScope. The official repo is the one git clone that uses the proxy.
HF_MIRROR = "https://hf-mirror.com"
TESTSET_HF_REPO = "zhaochenyang20/seed-tts-eval"  # dataset
WAVLM_HF_REPO = "s3prl/converted_ckpts"  # model: wavlm_large.pt
UTMOS_HF_REPO = "balacoon/utmos"  # model: utmos.jit
SIM_CKPT_MODELSCOPE_REPO = "rookie6667/wavlm_large_finetune"  # ModelScope model: wavlm_large_finetune.pth
# Kept under its old name so existing imports still resolve. Not used for downloads: the SIM weights come
# from ModelScope, pinned in d3eval/pins.py.
SIM_CKPT_HF_REPO = "popsoda2002/seedtts-wavlm-sim"  # model: wavlm_large_finetune.pth
# Hashed, never fetched: s3prl names its cache file sha256(this URL) + ".wavlm_large.pt".
WAVLM_BASE_URL = "https://huggingface.co/s3prl/converted_ckpts/resolve/main/wavlm_large.pt"
OFFICIAL_REPO_URL = "https://github.com/BytedanceSpeech/seed-tts-eval.git"
OFFICIAL_CLONE_PROXY = "http://127.0.0.1:7890"  # git for the official repo only; see fetch.git_env()
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
S3PRL_VERSION = "0.4.18"
PARAFORMER_ZH_ALIAS = "paraformer-zh"


@dataclass(frozen=True)
class Layout:
    root: Path
    cache_root: Path
    testset_dir: Path
    official_dir: Path
    sim_ckpt: Path
    utmos_jit: Path
    s3prl_home: Path
    manifest: Path

    @property
    def hf_home(self) -> Path:
        return self.cache_root / "hf"

    @property
    def torch_home(self) -> Path:
        return self.cache_root / "torch"

    @property
    def modelscope_cache(self) -> Path:
        return self.cache_root / "modelscope"

    @property
    def uv_cache(self) -> Path:
        return self.cache_root / "uv-cache"

    @property
    def pip_cache(self) -> Path:
        return self.cache_root / "pip-cache"

    @property
    def tmp_dir(self) -> Path:
        return self.cache_root / "tmp"

    @property
    def xdg_cache(self) -> Path:
        return self.cache_root / "xdg"

    @property
    def python_install_dir(self) -> Path:
        return PYTHON_INSTALL_DIR

    @property
    def s3prl_download_dir(self) -> Path:
        return self.s3prl_home / ".cache" / "s3prl" / "download"

    @property
    def wavlm_base_ckpt(self) -> Path:
        """Where s3prl's hub looks for the WavLM-large base checkpoint (a cache hit, so no download)."""
        digest = hashlib.sha256(WAVLM_BASE_URL.encode("utf-8")).hexdigest()
        return self.s3prl_download_dir / f"{digest}.wavlm_large.pt"

    @property
    def torch_hub_dir(self) -> Path:
        return self.torch_home / "hub"

    def cache_dirs(self) -> list[Path]:
        return [self.hf_home, self.torch_home, self.modelscope_cache, self.uv_cache, self.pip_cache,
                self.tmp_dir, self.xdg_cache, self.s3prl_download_dir]

    def ensure_dirs(self) -> None:
        for path in self.cache_dirs():
            path.mkdir(parents=True, exist_ok=True)
        (self.root / "downloads").mkdir(parents=True, exist_ok=True)

    def cache_env(self) -> dict[str, str]:
        """Environment for every child process: all caches and temp under D:."""
        tmp = str(self.tmp_dir)
        env = {
            "HF_HOME": str(self.hf_home),
            "HF_ENDPOINT": HF_MIRROR,
            "MODELSCOPE_CACHE": str(self.modelscope_cache),
            "TORCH_HOME": str(self.torch_home),
            "UV_CACHE_DIR": str(self.uv_cache),
            "PIP_CACHE_DIR": str(self.pip_cache),
            "UV_PYTHON_INSTALL_DIR": str(PYTHON_INSTALL_DIR),
            "XDG_CACHE_HOME": str(self.xdg_cache),
            "TEMP": tmp,
            "TMP": tmp,
            "TMPDIR": tmp,
        }
        if os.environ.get("D3_GPU_LOCAL", "1") == "0":  # a rented machine (Colab) reaches Hugging Face directly
            del env["HF_ENDPOINT"]
        return env

    def sim_env(self) -> dict[str, str]:
        """cache_env plus a home directory on D:. s3prl takes its download dir from Path.home() at
        import time, and on Windows that reads HOME or USERPROFILE depending on which is set, so both
        point at s3prl_home."""
        env = self.cache_env()
        env["HOME"] = str(self.s3prl_home)
        env["USERPROFILE"] = str(self.s3prl_home)
        return env


def _path(environ: Mapping[str, str], name: str, default: Path) -> Path:
    value = environ.get(name)
    return Path(value) if value else default


def layout(environ: Mapping[str, str] | None = None) -> Layout:
    env = os.environ if environ is None else environ
    root = _path(env, "D3EVAL_ROOT", DEFAULT_ROOT)
    cache_root = _path(env, "D3EVAL_CACHE_ROOT", DEFAULT_CACHE_ROOT)
    return Layout(
        root=root,
        cache_root=cache_root,
        testset_dir=_path(env, "D3EVAL_TESTSET_DIR", root / "seed-tts-eval"),
        official_dir=_path(env, "D3EVAL_OFFICIAL_DIR", root / "official" / "seed-tts-eval"),
        sim_ckpt=_path(env, "D3EVAL_SIM_CKPT", root / "weights" / "wavlm_large_finetune.pth"),
        utmos_jit=_path(env, "D3EVAL_UTMOS_JIT", cache_root / "utmos" / "utmos.jit"),
        s3prl_home=_path(env, "D3EVAL_S3PRL_HOME", cache_root / "s3prl_home"),
        manifest=_path(env, "D3EVAL_MANIFEST", root / "assets-manifest.json"),
    )

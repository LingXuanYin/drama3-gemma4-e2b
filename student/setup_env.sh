#!/usr/bin/env bash
# 学生模型（Gemma-4-E2B 文本 decoder + Drama 3 的其余部分）在 Windows 原生下的运行环境，与教师环境（teacher/setup_env.sh）分开。
# Git Bash 里执行：bash student/setup_env.sh
# 幂等：Python、venv、torch、fish-speech 副本都已就位时跳过；重跑只补装缺的包并自检，不升级、不卸载已装的包。
#
#   venv          D:/drama3_data/envs/student（uv 托管的 Python 3.12）
#   torch         2.8.0+cu128 / torchaudio 2.8.0+cu128，阿里云 pytorch 镜像直连（与教师环境同版本）；已装同版本则跳过
#   其余依赖      清华 PyPI；版本约束取 fish-speech uv.lock 的导出，去掉 transformers 那一行
#   transformers  5.24.1（Gemma-4 需要）；fish uv.lock 钉的是 5.19.0，不能用于学生环境
#   triton        triton-windows==3.4.0.post21，--no-deps 装（同教师环境）
#   fish-speech   D:/drama3_data/src/fish-speech（0f8a12e 的本机副本），经 .pth 加入 venv，不 pip install 整包
#   下载          不走代理：清掉所有大小写的代理变量，只走镜像（清华、阿里云、npmmirror）
#   缓存/临时     全部在 D:/drama3_data/cache/ 下（同教师环境）
#   C 盘          装前装后各看一次余量，低于 3 GiB 立即停止
set -euo pipefail

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

D3="D:/drama3_data"
CACHE="$D3/cache"
UV="$D3/envs/uvtool/Scripts/uv.exe"
VENV="$D3/envs/student"
VPY="$VENV/Scripts/python.exe"
PTH="$VENV/Lib/site-packages/fish_speech_src.pth"
FS_SRC="D:/drama3_repo/.tmp/src/fish-speech"
FS_DST="$D3/src/fish-speech"
FS_COMMIT="0f8a12e"
WORK="$CACHE/tmp/d3-student-env"
TORCH_INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
PYPI="https://pypi.tuna.tsinghua.edu.cn/simple"
TRANSFORMERS="5.24.1"

export TEMP="$CACHE/tmp" TMP="$CACHE/tmp" TMPDIR="$CACHE/tmp"
export UV_CACHE_DIR="$CACHE/uv"
export UV_PYTHON_INSTALL_DIR="$D3/envs/python"
export UV_PYTHON_BIN_DIR="$D3/envs/uv-bin"
# uv 下载托管 Python 走 npmmirror 的 python-build-standalone 镜像（同教师环境）
export UV_PYTHON_INSTALL_MIRROR="https://registry.npmmirror.com/-/binary/python-build-standalone"
export PIP_CACHE_DIR="$CACHE/pip"
export HF_HOME="$CACHE/hf"
export MODELSCOPE_CACHE="$CACHE/modelscope"
export TORCH_HOME="$CACHE/torch"
export XDG_CACHE_HOME="$CACHE/xdg"
export MPLCONFIGDIR="$CACHE/mplconfig"
export NUMBA_CACHE_DIR="$CACHE/numba"
export PYTHONPYCACHEPREFIX="$CACHE/pycache"
export TRITON_CACHE_DIR="$CACHE/triton"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}mirrors.aliyun.com,pypi.tuna.tsinghua.edu.cn,registry.npmmirror.com"
export no_proxy="$NO_PROXY"

c_free_gb() { df -P -k /c | awk 'NR==2 { printf "%.2f", $4 / 1048576 }'; }
check_c() {  # C 盘余量低于 3 GiB 立即停止
  local free
  free=$(c_free_gb)
  echo "[C 盘] 余量 ${free} GiB（$1）"
  if awk -v f="$free" 'BEGIN { exit !(f < 3) }'; then
    echo "[C 盘] 余量低于 3 GiB，全部停止。"
    exit 3
  fi
}

mkdir -p "$WORK" "$CACHE/tmp" "$CACHE/uv" "$CACHE/pip" "$CACHE/hf" "$CACHE/modelscope" "$CACHE/torch" \
  "$CACHE/xdg" "$CACHE/mplconfig" "$CACHE/numba" "$CACHE/pycache" "$CACHE/triton" "$D3/envs" "$D3/src"
check_c "装前"

# 1. Python 3.12.16，uv 托管，装在 O: 下（已装则不下载）
"$UV" python install 3.12.16

# 2. venv（已存在则跳过）
if [ ! -f "$VENV/pyvenv.cfg" ]; then
  "$UV" venv --python 3.12.16 --managed-python "$VENV"
fi

# 3. torch / torchaudio，CUDA 12.8 构建，阿里云 wheel（依赖从清华装）。已是同版本则跳过，不让 uv 重装整包。
if ! "$VPY" -I -c "import importlib.metadata as m, sys; sys.exit(0 if m.version('torch') == '2.8.0+cu128' and m.version('torchaudio') == '2.8.0+cu128' else 1)" 2>/dev/null; then
  "$UV" pip install --python "$VPY" --index-url "$PYPI" \
    "$TORCH_INDEX/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" \
    "$TORCH_INDEX/torchaudio-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl"
fi

# 4. fish-speech 本机副本：必须是 0f8a12e 且工作区干净
if [ ! -d "$FS_DST/.git" ]; then
  cp -r "$FS_SRC" "$FS_DST"
fi
sha=$(git -C "$FS_DST" rev-parse --short=7 HEAD)
if [ "$sha" != "$FS_COMMIT" ]; then
  echo "fish-speech HEAD 是 $sha，应为 $FS_COMMIT，停止。"
  exit 1
fi
if [ -n "$(git -C "$FS_DST" status --porcelain)" ]; then
  echo "fish-speech 副本工作区有改动，停止。"
  exit 1
fi
printf '%s\n' "$FS_DST" > "$PTH"

# 5. 其余依赖：版本约束 = fish-speech uv.lock 的导出，去掉 transformers（下一步单独装 5.24.1）
CON="$WORK/constraints.txt"
OVR="$WORK/overrides.txt"
printf 'protobuf>=3.20.0,<6.0.0\n' > "$OVR"   # 与 fish-speech pyproject [tool.uv] override-dependencies 一致
"$UV" export --frozen --no-hashes --no-emit-project --project "$FS_DST" \
  | grep -v -E '^(#|-e |\.|transformers==)' > "$CON"
# 包列表同教师环境：modded_dac 链、codec 加载器的依赖（hydra-core、omegaconf、pyrootutils、click、soundfile）、natsort
"$UV" pip install --python "$VPY" --index-url "$PYPI" -c "$CON" --override "$OVR" \
  numpy loguru safetensors tokenizers tqdm descript-audio-codec pytest hydra-core omegaconf pyrootutils click soundfile natsort

# 6. transformers 5.24.1（Gemma-4 需要），约束同上
"$UV" pip install --python "$VPY" --index-url "$PYPI" -c "$CON" --override "$OVR" "transformers==$TRANSFORMERS"

# 7. triton-windows：--no-deps，不碰 torch。对应 torch 2.8；编译器是 triton 自带的 TinyCC。
"$UV" pip install --python "$VPY" --index-url "$PYPI" --no-deps "triton-windows==3.4.0.post21"

check_c "装后"

# 8. 自检：torch 构建版本、transformers 版本、Gemma-4 模块、fish_omni 链、codec、triton 与它的 C 编译器。
#    CUDA_VISIBLE_DEVICES=-1：只看构建信息，不碰 GPU。
CUDA_VISIBLE_DEVICES=-1 "$VPY" -I - <<'PY'
import sys
import torch
import transformers
import triton
from triton.runtime.build import get_cc
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel  # noqa: F401
import fish_speech.models.text2semantic.fish_omni.backbone  # noqa: F401
import fish_speech.models.text2semantic.fish_omni.tower  # noqa: F401
import fish_speech.models.text2semantic.fish_omni.generate  # noqa: F401
import fish_speech.models.text2semantic.fish_omni.model  # noqa: F401
import fish_speech.models.dac.modded_dac  # noqa: F401
import fish_speech.models.dac.inference  # noqa: F401

print("python", sys.version.split()[0])
print("torch", torch.__version__, "| torch CUDA build", torch.version.cuda,
      "| cuda available", torch.cuda.is_available())
print("transformers", transformers.__version__, "from", transformers.__file__)
print("fish_speech from", list(sys.modules["fish_speech"].__path__))
print("triton", triton.__version__, "| C compiler", get_cc())
assert torch.version.cuda is not None and torch.version.cuda.startswith("12.8"), torch.version.cuda
assert transformers.__version__ == "5.24.1", transformers.__version__
print("import self-check OK: transformers gemma4, fish_omni (backbone, tower, generate, model), modded_dac, dac.inference, triton")
PY

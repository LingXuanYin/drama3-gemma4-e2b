#!/usr/bin/env bash
# Re-runnable build of the d3-eval scoring environment (Windows, Git Bash). Mirror-only.
#
#   bash eval/setup_env.sh                                                  # shared venv
#   EVAL_VENV=D:/drama3_data/envs/eval-verify bash eval/setup_env.sh  # clean-room check
#
# Everything lands on D:. Caches and temp go to D:\drama3_data\cache; the uv-managed Python
# stays in envs\python, where the venvs are built from. The run stops if C: has under 3 GB free.
set -euo pipefail

# Package downloads go to the Tsinghua and Aliyun mirrors. No proxy variable reaches uv or pip.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W 2>/dev/null || pwd)"
DATA_POSIX=/o/drama3_train_data       # for bash's own file operations
DATA="D:/drama3_data"           # for Windows programs (uv.exe, python.exe)
CACHE="$DATA/cache"
UV="${UV:-$DATA/envs/uvtool/Scripts/uv.exe}"
EVAL_VENV="${EVAL_VENV:-$DATA/envs/eval}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

C_FREE_KB="$(df -P /c | awk 'NR==2 {print $4}')"
if [ "${C_FREE_KB:-0}" -lt $((3 * 1024 * 1024)) ]; then
  echo "C: has under 3 GB free (${C_FREE_KB:-unknown} KB); stopping" >&2
  exit 1
fi
echo "C: free: $((C_FREE_KB / 1024 / 1024)) GB"

export UV_CACHE_DIR="$CACHE/uv-cache"
export PIP_CACHE_DIR="$CACHE/pip-cache"
export UV_PYTHON_INSTALL_DIR="$DATA/envs/python"
# The 3.11 build is already in envs\python. uv must not fetch Python from GitHub: fail instead.
export UV_PYTHON_DOWNLOADS=never
export HF_HOME="$CACHE/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export MODELSCOPE_CACHE="$CACHE/modelscope"
export TORCH_HOME="$CACHE/torch"
export XDG_CACHE_HOME="$CACHE/xdg"
export TEMP="$CACHE/tmp" TMP="$CACHE/tmp" TMPDIR="$CACHE/tmp"
mkdir -p "$DATA_POSIX/cache/uv-cache" "$DATA_POSIX/cache/pip-cache" "$DATA_POSIX/cache/hf" \
         "$DATA_POSIX/cache/modelscope" "$DATA_POSIX/cache/torch" "$DATA_POSIX/cache/xdg" \
         "$DATA_POSIX/cache/tmp" "$DATA_POSIX/envs/python"

PY="$EVAL_VENV/Scripts/python.exe"
if [ ! -x "$PY" ]; then
  "$UV" venv --python 3.11 "$EVAL_VENV"
fi

# requirements.txt carries the torch cu126 find-links line, so one resolution covers everything.
"$UV" pip install --python "$PY" --index-url "$PYPI_INDEX" -r "$HERE/requirements.txt"

# Import and version checks only; no GPU use here.
"$PY" -X utf8 "$HERE/tools/check_env.py"

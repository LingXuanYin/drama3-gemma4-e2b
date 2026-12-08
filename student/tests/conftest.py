"""测试环境：默认只在 CPU 上跑（不让 torch 看见 CUDA 设备），线程数不超过 8。
D3_TEST_GPU=1 时保留调用方设定的 CUDA_VISIBLE_DEVICES（GPU 测试用，设 UUID，不要用编号）。
"""

import os
import sys
from pathlib import Path

if os.environ.get("D3_TEST_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

torch.set_num_threads(8)

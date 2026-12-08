"""python -m d3eval.speaker <run_dir> [--thresholds f.json] [--threads N]"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 只用 CPU：在 import torch 之前设（同 d3eval.score）

from d3eval.speaker.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

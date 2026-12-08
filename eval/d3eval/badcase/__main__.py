"""python -m d3eval.badcase <run_dir> [--thresholds f.json] [--relabel-only] [--exclude-tier hard|soft]"""

import sys

from d3eval.badcase.cli import main

if __name__ == "__main__":
    sys.exit(main())

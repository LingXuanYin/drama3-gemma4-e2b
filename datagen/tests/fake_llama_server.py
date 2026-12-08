"""Stand-in for llama-server.exe in the launcher tests: serves the FakeLM answers on --port and writes its pid and
CUDA_VISIBLE_DEVICES to --record. The real log names no devices, so this one prints nothing of the kind."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_fixtures  # noqa: E402,F401  (puts datagen/ and eval/ on sys.path, as plan.py needs)
from rewrite_support import FakeLM  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--record")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds each reply takes")
    args, _unknown = parser.parse_known_args()
    if args.record:
        Path(args.record).write_text(json.dumps({"pid": os.getpid(),
                                                 "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}),
                                     encoding="utf-8")
    lm = FakeLM(default=lambda source: source.replace("，", "，[laughs]", 1))
    lm.delay = args.delay
    lm.serve_forever(args.port)


if __name__ == "__main__":
    main()

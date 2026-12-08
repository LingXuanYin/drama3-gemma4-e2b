"""D3_PATH_MAP: rewrite the machine-specific path prefixes that requests and checkpoints record (O:/..., A:/...)
to where the same files sit on this machine, e.g. on Colab. Unset, every path comes back unchanged.

    D3_PATH_MAP="D:/drama3_data=/content/d3/O;D:/drama3_data=/content/d3/A"

Prefixes compare with forward slashes and without case, and match whole path components; the first match wins.
"""
from __future__ import annotations

import os


def local(path) -> str:
    raw = os.environ.get("D3_PATH_MAP")
    if not raw:
        return str(path)
    text = str(path).replace("\\", "/")
    for pair in raw.split(";"):
        if "=" not in pair:
            continue
        src, dst = pair.split("=", 1)
        src = src.replace("\\", "/").rstrip("/")
        if text.lower().startswith(src.lower()) and (len(text) == len(src) or text[len(src)] == "/"):
            return dst.rstrip("/") + text[len(src):]
    return str(path)

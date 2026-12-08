import os

# triton 的编译缓存放 O 盘（默认在 C 盘，C 盘不许写）。必须在任何 import triton 之前设置；fish-speech 的 fp8_moe 也会 import triton，
# 所以放在包的 __init__ 里：import teacher.* 时最先执行。
os.environ.setdefault("TRITON_CACHE_DIR", "D:/drama3_data/cache/triton")

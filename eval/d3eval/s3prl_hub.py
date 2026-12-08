"""torch.hub 对 s3prl 的重定向（SIM 用，从 tools/smoke_assets.py 挪进库里）。

官方 ecapa_tdnn.py 里有 torch.hub.load('s3prl/s3prl', feat_type)。torch.hub 会先去 GitHub 查默认分支，
而镜像规则不允许访问 GitHub。这里把这一个调用改到本地副本（download_assets.py 从 PyPI sdist 建好的），
用 source="local"。官方代码不改，重定向只作用于 's3prl/s3prl' 这一个名字。

torch 不在模块顶层 import：smoke_assets.py 要先设好 CUDA_VISIBLE_DEVICES 再 import torch。
"""

from __future__ import annotations

from d3eval.paths import Layout

S3PRL_REPO = "s3prl/s3prl"
_MARKER = "_d3eval_s3prl_local_redirect"


def use_local_s3prl_hub(lay: Layout) -> None:
    """把 torch.hub.load('s3prl/s3prl', ...) 改去 lay.torch_hub_dir 下的本地副本。重复调用无害。"""
    import torch.hub

    if getattr(torch.hub.load, _MARKER, False):
        return
    local_dir = str(lay.torch_hub_dir / "s3prl_s3prl_main")
    original = torch.hub.load

    def load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == S3PRL_REPO:
            kwargs.pop("source", None)
            return original(local_dir, model, *args, source="local", **kwargs)
        return original(repo_or_dir, model, *args, **kwargs)

    setattr(load, _MARKER, True)
    torch.hub.load = load

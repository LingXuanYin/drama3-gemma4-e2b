"""Child-process and library environment: direct for the mirrors, through the proxy for the official git clone."""

import os

import requests

from d3eval.fetch import apply_direct_env, direct_env, git_env
from d3eval.paths import OFFICIAL_CLONE_PROXY

BASE = {
    "HTTPS_PROXY": "http://127.0.0.1:7890",
    "http_proxy": "http://127.0.0.1:7890",
    "All_Proxy": "socks5://127.0.0.1:10808",
    "NO_PROXY": "localhost,.example.com",
    "no_proxy": "localhost",
    "PATH": "C:/bin",
    "HF_HOME": "D:/drama3_data/cache/hf",
}


def _proxy_keys(env):
    return [key for key in env if key.upper() in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}]


def _no_proxy_keys(env):
    return [key for key in env if key.upper() == "NO_PROXY"]


def test_direct_env_removes_every_proxy_spelling_and_sets_no_proxy_to_star():
    env = direct_env(BASE)
    assert _proxy_keys(env) == []
    assert env["NO_PROXY"] == "*" and env["no_proxy"] == "*"
    assert env["PATH"] == "C:/bin"
    assert env["HF_HOME"] == BASE["HF_HOME"]


def test_direct_env_leaves_the_base_mapping_alone():
    base = dict(BASE)
    direct_env(base)
    assert base == BASE


def test_apply_direct_env_edits_the_mapping_in_place_and_reports_the_removed_names():
    env = dict(BASE)
    removed = apply_direct_env(env)
    assert sorted(removed) == sorted(["HTTPS_PROXY", "http_proxy", "All_Proxy"])
    assert _proxy_keys(env) == []
    assert env["NO_PROXY"] == "*" and env["no_proxy"] == "*"


def test_git_env_keeps_the_official_proxy_and_drops_no_proxy_in_any_case():
    # what the git subprocess receives after main() has applied direct_env to the process
    env = git_env(direct_env(BASE))
    upper = {key.upper(): value for key, value in env.items()}
    assert upper["HTTP_PROXY"] == OFFICIAL_CLONE_PROXY
    assert upper["HTTPS_PROXY"] == OFFICIAL_CLONE_PROXY
    assert _no_proxy_keys(env) == []
    assert env["PATH"] == "C:/bin"


def test_git_env_on_a_plain_mapping_removes_every_no_proxy_spelling():
    env = git_env({"NO_PROXY": "*", "no_proxy": "*", "PATH": "C:/bin"})
    assert _no_proxy_keys(env) == []
    assert env["HTTPS_PROXY"] == OFFICIAL_CLONE_PROXY


def test_direct_env_makes_requests_skip_the_proxy_lookup(monkeypatch):
    # requests and urllib read os.environ at call time; a plain dict stands in so the real environment is untouched
    monkeypatch.setattr(os, "environ", dict(BASE))
    url = "https://www.modelscope.cn/api/v1/models"
    assert requests.utils.get_environ_proxies(url) != {}  # the proxy is picked up before the change
    apply_direct_env()
    assert requests.utils.get_environ_proxies(url) == {}

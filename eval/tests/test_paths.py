from dataclasses import fields
from pathlib import Path, PureWindowsPath

from d3eval.paths import HF_MIRROR, layout

PATH_FIELDS = [f.name for f in fields(layout({}))]
DERIVED_PATHS = [
    "hf_home",
    "torch_home",
    "modelscope_cache",
    "uv_cache",
    "pip_cache",
    "tmp_dir",
    "xdg_cache",
    "python_install_dir",
    "s3prl_download_dir",
    "wavlm_base_ckpt",
    "torch_hub_dir",
]
CACHE_ENV_KEYS = [
    "HF_HOME",
    "MODELSCOPE_CACHE",
    "TORCH_HOME",
    "UV_CACHE_DIR",
    "PIP_CACHE_DIR",
    "XDG_CACHE_HOME",
    "TEMP",
    "TMP",
    "TMPDIR",
]


def _drive(value) -> str:
    return PureWindowsPath(str(value)).drive.upper()


def test_defaults_all_live_on_the_o_drive():
    lay = layout({})
    for name in PATH_FIELDS + DERIVED_PATHS:
        assert _drive(getattr(lay, name)) == "D:", f"{name} defaults to {getattr(lay, name)}"


def test_every_cache_env_value_is_on_o_and_python_dir_stays_put():
    env = layout({}).cache_env()
    for key in CACHE_ENV_KEYS:
        assert _drive(env[key]) == "D:", f"{key}={env[key]}"
    assert env["UV_PYTHON_INSTALL_DIR"] == str(Path(r"D:\drama3_data\envs\python"))
    assert env["HF_ENDPOINT"] == HF_MIRROR == "https://hf-mirror.com"


def test_caller_environment_cannot_send_caches_to_c():
    lay = layout({"HF_HOME": r"C:\Users\x\.cache\huggingface", "TEMP": r"C:\Temp", "MODELSCOPE_CACHE": r"C:\m"})
    assert _drive(lay.hf_home) == "D:"
    assert _drive(lay.cache_env()["MODELSCOPE_CACHE"]) == "D:"
    assert _drive(lay.cache_env()["TEMP"]) == "D:"


def test_python_install_dir_does_not_follow_the_root_override():
    lay = layout({"D3EVAL_ROOT": r"E:\evalroot"})
    assert lay.python_install_dir == Path(r"D:\drama3_data\envs\python")


def test_environment_variable_overrides_one_asset():
    lay = layout({"D3EVAL_SIM_CKPT": r"X:\weights\sim.pth"})
    assert lay.sim_ckpt == Path(r"X:\weights\sim.pth")
    assert lay.utmos_jit == layout({}).utmos_jit


def test_root_override_moves_derived_asset_dirs():
    lay = layout({"D3EVAL_ROOT": r"E:\evalroot"})
    assert lay.testset_dir == Path(r"E:\evalroot\seed-tts-eval")
    assert lay.official_dir == Path(r"E:\evalroot\official\seed-tts-eval")


def test_cache_root_override_moves_every_cache():
    lay = layout({"D3EVAL_CACHE_ROOT": r"E:\cache"})
    assert lay.torch_home == Path(r"E:\cache\torch")
    assert lay.s3prl_home == Path(r"E:\cache\s3prl_home")
    assert lay.utmos_jit == Path(r"E:\cache\utmos\utmos.jit")


def test_wavlm_base_checkpoint_sits_where_s3prl_looks():
    lay = layout({})
    assert lay.wavlm_base_ckpt.parent == lay.s3prl_download_dir
    assert lay.s3prl_download_dir == lay.s3prl_home / ".cache" / "s3prl" / "download"
    name = lay.wavlm_base_ckpt.name
    assert name.endswith(".wavlm_large.pt")
    assert len(name.split(".")[0]) == 64  # sha256 hex prefix


def test_sim_environment_points_home_at_o_so_s3prl_cache_stays_on_o():
    lay = layout({})
    env = lay.sim_env()
    assert env["HOME"] == str(lay.s3prl_home)
    assert env["USERPROFILE"] == str(lay.s3prl_home)
    assert _drive(env["HOME"]) == "D:"
    assert _drive(env["USERPROFILE"]) == "D:"



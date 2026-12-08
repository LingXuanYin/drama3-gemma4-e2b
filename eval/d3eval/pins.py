"""Pinned versions of the d3-eval assets: commits, file digests and sizes, and the test-set counts.

The values are the ones the assets were fetched and checked against (the run records under
D:/drama3_data/eval/downloads/step-records.json and D:/drama3_data/eval/assets-manifest.json,
2026-11-27). A download or a check that finds anything else raises PinMismatch. Nothing is overwritten
to make it match: a file on disk that does not match stays where it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class PinMismatch(RuntimeError):
    """Something is not the pinned version. The offending file or manifest is left as it is."""


@dataclass(frozen=True)
class FilePin:
    """What a file must be: its sha256 (LFS sha256 or a plain file digest), its size, and the repo commit."""

    sha256: str | None = None
    size: int | None = None
    commit: str | None = None


def require_equal(label: str, got, want) -> None:
    if got != want:
        raise PinMismatch(f"{label}: got {got!r}, pinned {want!r}")


# Official repo: BytedanceSpeech/seed-tts-eval on GitHub, cloned through the proxy and checked out here.
OFFICIAL_COMMIT = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"

# Test set: hf-mirror dataset zhaochenyang20/seed-tts-eval, zh/ only.
TESTSET_COMMIT = "8f5e1aa2a35d42f42e940074c1983358b9491f89"
ZH_TREE_FILES = 3033
ZH_TREE_BYTES = 780069232
META_ZH_ROWS = 2020  # test-zh: zh/meta.lst
META_ZH_SHA256 = "86b14ae63229615dee73583887a7452a3e68ab3959b1eb5adae132bcddb89d28"
HARDCASE_ROWS = 400  # test-hard: zh/hardcase.lst
HARDCASE_SHA256 = "ebae4e77fb558f3e0e2123c33a6420301438138e65fe4b271677527cbdbec07e"
NON_PARA_ROWS = 2018  # zh/non_para_reconstruct_meta.lst: the evidence for the ground-truth rule
NON_PARA_SHA256 = "cf7c9127648d6cfc86a550454951bc1a5f5c26d8c79c2d747c6f76102c3e8b67"

# hf-mirror model s3prl/converted_ckpts: wavlm_large.pt, the WavLM-large base checkpoint.
WAVLM = FilePin(
    sha256="6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f",
    size=1261965425,
    commit="8cad0b370e7e35f8d56951d95d2be036ea85510c",
)
# hf-mirror model balacoon/utmos: utmos.jit.
UTMOS = FilePin(
    sha256="3080923f49ee69eb81ad875491eef94e533bf329d70e0cc37fa23745c464669d",
    size=413019495,
    commit="b44d848644aa5d89a6e4f180ea50452d8c162db2",
)
# ModelScope rookie6667/wavlm_large_finetune: the SIM weights (wavlm_large_finetune.pth), master head.
SIM = FilePin(
    sha256="51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    size=1301926579,
    commit="6d5bcc1a66fa61fcf589638aa8567414c47d6dcc",
)
# PyPI s3prl 0.4.18 sdist, from the Tsinghua mirror.
S3PRL_SDIST_SHA256 = "b59dcb12c434edc969b0b0290d4059c3a5c661adecc31db81ed9c510cd7f405e"

# ModelScope iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch, master head.
# funasr always resolves "master" and the official run_wer.py does not pass a revision, so the commit is
# recorded, and the 13 file digests below are what is enforced.
PARAFORMER_COMMIT = "0141367fdc9b6ba58b0442ef34bceb56a6c1789c"
PARAFORMER_FILES = {  # relative name: (size, sha256)
    ".gitattributes": (1506, "250c7e711fdc0cb21d71417b4dd84fe42790c67f6e34003b9e53795b2655983b"),
    "am.mvn": (11203, "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"),
    "asr_example_hotword.wav": (253642, "51792bc95be33075c1a8abb9afb76ad9f72943e84cd723cc8825b2678799b004"),
    "config.yaml": (3477, "6602efa95e4c7248e1d1030f7ff454a3c9af0f57c335ed87f35260cd7faec35d"),
    "configuration.json": (478, "1acac324430b5a4680ef5ee2947575443ab2039a92c8a0551665f6bc9a606b41"),
    "example/asr_example.wav": (144770, "2ffa478de2cd570dd54e8762008cd6bbde9871fd79757f1cdbbec7d6b7b49274"),
    "example/hotword.txt": (7, "c16dbde81120bb4be3a3a0838ec692da0ab4f0b6503aea9348bf318186e5a452"),
    "fig/res.png": (196655, "1f59ebc6a86733896b2b84110e2aae5625754382762bf1324e017d89a152c2fb"),
    "fig/seaco.png": (170780, "6886864eb6bcc6487a17111b5e3353bd72e7c78fda98c27cf47faa35eafbdcaf"),
    "model.pt": (989763045, "3d491689244ec5dfbf9170ef3827c358aa10f1f20e42a7c59e15e688647946d1"),
    "README.md": (13677, "c92fa06ad63cc9962b9515eb23872f8ed8052fecb4f2df90ec7d0cdbaf916b9f"),
    "seg_dict": (8287834, "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022"),
    "tokens.json": (93676, "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"),
}


PARAFORMER_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
PARAFORMER_CACHE_DIR = "iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
PARAFORMER_SNAPSHOT = "master"  # funasr's snapshot folder is named after the branch, not the commit


def paraformer_snapshot_dir(modelscope_cache: Path) -> Path:
    """Where funasr leaves the ModelScope snapshot: models/<owner>--<name>/snapshots/<branch>/."""
    return modelscope_cache / "models" / PARAFORMER_CACHE_DIR / "snapshots" / PARAFORMER_SNAPSHOT


def paraformer_problems(found: dict) -> list[str]:
    """found: {relative name: (size, sha256)} for the files in the snapshot directory."""
    problems: list[str] = []
    for name in sorted(set(PARAFORMER_FILES) - set(found)):
        problems.append(f"paraformer: {name} is missing")
    for name in sorted(set(found) - set(PARAFORMER_FILES)):
        problems.append(f"paraformer: {name} is not one of the pinned files")
    for name in sorted(set(PARAFORMER_FILES) & set(found)):
        want_size, want_sha = PARAFORMER_FILES[name]
        size, sha = found[name]
        if size != want_size:
            problems.append(f"paraformer: {name} is {size} bytes, pinned {want_size}")
        if sha != want_sha:
            problems.append(f"paraformer: {name} sha256 differs from the pin")
    return problems


def _row_pin(key: str, row: dict, field: str, want) -> list[str]:
    got = row.get(field)
    return [] if got == want else [f"{key}: {field} is {got!r}, pinned {want!r}"]


def _file_row(key: str, row: dict, pin: FilePin) -> list[str]:
    return (_row_pin(key, row, "commit", pin.commit)
            + _row_pin(key, row, "sha256_local", pin.sha256)
            + _row_pin(key, row, "size_bytes", pin.size))


def manifest_problems(rows: list[dict]) -> list[str]:
    """Compare the present manifest rows with their pins. Each row carries the asset key (download_assets)."""
    problems: list[str] = []
    for row in rows:
        if not row.get("present"):
            continue
        key = row.get("key")
        if key == "sim":
            problems += _file_row(key, row, SIM)
        elif key == "wavlm":
            problems += _file_row(key, row, WAVLM)
        elif key == "utmos":
            problems += _file_row(key, row, UTMOS)
        elif key == "s3prl":
            problems += _row_pin(key, row, "sdist_sha256", S3PRL_SDIST_SHA256)
        elif key == "testset":
            problems += _row_pin(key, row, "commit", TESTSET_COMMIT)
            problems += _row_pin(key, row, "files", ZH_TREE_FILES)
            problems += _row_pin(key, row, "bytes", ZH_TREE_BYTES)
        elif key == "official":
            problems += _row_pin(key, row, "commit", OFFICIAL_COMMIT)
        elif key == "paraformer":
            problems += _row_pin(key, row, "commit", PARAFORMER_COMMIT)
            digests = {d["name"]: (d["size"], d["sha256"]) for d in row.get("file_digests") or []}
            problems += paraformer_problems(digests)
    return problems


def testset_problems(lists: dict, zh_tree_files) -> list[str]:
    """lists: {"zh/meta.lst": {"lines": n, "sha256": s} or {"missing": True}, ...}.
    zh_tree_files: the zh/ file count of the saved tree listing, or None when there is no listing."""
    wanted = {
        "zh/meta.lst": (META_ZH_ROWS, META_ZH_SHA256),
        "zh/hardcase.lst": (HARDCASE_ROWS, HARDCASE_SHA256),
        "zh/non_para_reconstruct_meta.lst": (NON_PARA_ROWS, NON_PARA_SHA256),
    }
    problems: list[str] = []
    for rel, (rows, sha) in wanted.items():
        entry = lists.get(rel) or {}
        if "lines" not in entry:
            problems.append(f"{rel} is missing")
            continue
        if entry["lines"] != rows:
            problems.append(f"{rel}: {entry['lines']} rows, pinned {rows}")
        if entry.get("sha256") != sha:
            problems.append(f"{rel}: sha256 differs from the pin")
    if zh_tree_files is None:
        problems.append("no tree listing to count the zh/ files")
    elif zh_tree_files != ZH_TREE_FILES:
        problems.append(f"zh/ tree has {zh_tree_files} files, pinned {ZH_TREE_FILES}")
    return problems

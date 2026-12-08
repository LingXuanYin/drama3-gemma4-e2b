"""teacher/identity.py 的外部行为：身份文件的写入、校验（CLI），以及 read_revision。

假目录只放小文件（分片的内容不被解析），mtime 由测试指定。
"""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

import teacher.identity as identity_module
from teacher.identity import IdentityError, main, read_revision

REPO = Path(__file__).resolve().parents[2]
SHARD_ONE = "model-00001-of-00002.safetensors"
SHARD_TWO = "model-00002-of-00002.safetensors"
SOURCE_HF_REVISION = "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"
FIXTURE = {
    SHARD_ONE: b"weights of shard one\n",
    SHARD_TWO: b"weights of shard two\n",
    "config.json": b'{"model_type": "fish_omni"}\n',
    "tokenizer.json": b"{}\n",
    "codec.pth": b"codec bytes\n",
    "README.md": b"# readme\n",
    "LICENSE": b"license text\n",
    "quant_stats.json": b'{"layers": 3}\n',
    "source_download_manifest.json": (
        b'{"source": "https://example.invalid/drama-3/resolve/master/", '
        b'"hf_revision": "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"}\n'
    ),
}
# The newest shard's mtime is what generated_at reports.
SHARD_TIMES = {SHARD_ONE: 1_700_000_000, SHARD_TWO: 1_800_000_000}


def make_checkpoint(directory: Path) -> Path:
    directory.mkdir(parents=True)
    for name, data in FIXTURE.items():
        (directory / name).write_bytes(data)
    for name, when in SHARD_TIMES.items():
        os.utime(directory / name, (when, when))
    return directory


def test_the_identity_file_records_where_the_checkpoint_came_from(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")

    assert main(["--checkpoint", str(ckpt), "--quantize-commit", "abc1234", "--note", "first cut"]) == 0

    doc = json.loads((ckpt / "teacher_identity.json").read_text(encoding="utf-8"))
    assert set(doc) == {
        "format_version", "revision", "source", "source_hf_revision", "quantize_script",
        "quantize_commit", "note", "generated_at", "files",
    }
    assert doc["source"] == "https://example.invalid/drama-3/resolve/master/"
    assert doc["source_hf_revision"] == SOURCE_HF_REVISION
    assert doc["quantize_script"] == "teacher/quantize_v2.py"
    assert doc["quantize_commit"] == "abc1234"
    assert doc["note"] == "first cut"
    generated = datetime.fromisoformat(doc["generated_at"])
    assert generated.utcoffset() is not None  # carries its timezone
    assert generated == datetime.fromtimestamp(1_800_000_000, tz=timezone.utc)  # the newest shard, not "now"
    assert capsys.readouterr().out.strip() == doc["revision"]


def identity_doc(ckpt: Path) -> dict:
    return json.loads((ckpt / "teacher_identity.json").read_text(encoding="utf-8"))


def write_identity_cli(ckpt: Path, *extra: str) -> int:
    return main(["--checkpoint", str(ckpt), "--quantize-commit", "abc1234", *extra])


def test_the_revision_is_the_source_revision_and_a_digest_of_the_weights_and_config(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")

    assert write_identity_cli(ckpt) == 0

    # Literal from sha256sum over the "name:sha256" lines of codec.pth, config.json, both shards,
    # source_download_manifest.json and tokenizer.json, in that order (docs and quant_stats.json left out).
    assert identity_doc(ckpt)["revision"] == "78e5ab79e49a-int4-5ab19166a85e"


def test_editing_docs_or_stats_keeps_the_revision_and_editing_a_shard_changes_it(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt) == 0
    first = identity_doc(ckpt)["revision"]

    (ckpt / "README.md").write_bytes(b"# edited readme\n")
    (ckpt / "LICENSE").write_bytes(b"edited license\n")
    (ckpt / "quant_stats.json").write_bytes(b'{"layers": 4}\n')
    assert write_identity_cli(ckpt, "--force") == 0
    assert identity_doc(ckpt)["revision"] == first

    (ckpt / SHARD_ONE).write_bytes(b"weights of shard one, retrained\n")
    assert write_identity_cli(ckpt, "--force") == 0
    assert identity_doc(ckpt)["revision"] != first


def test_files_lists_every_regular_file_but_the_identity_file_with_its_sha256_and_size(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")

    assert write_identity_cli(ckpt) == 0

    files = identity_doc(ckpt)["files"]
    assert set(files) == set(FIXTURE)
    for name, data in FIXTURE.items():
        assert files[name] == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def test_a_file_larger_than_one_read_is_hashed_in_full(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")
    big = bytes(range(256)) * (20 * 4096)  # 20 MiB
    (ckpt / "codec.pth").write_bytes(big)

    assert write_identity_cli(ckpt) == 0

    assert identity_doc(ckpt)["files"]["codec.pth"] == {"sha256": hashlib.sha256(big).hexdigest(), "bytes": len(big)}


def test_an_existing_identity_file_is_kept_unless_forced(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt, "--note", "first") == 0
    kept = (ckpt / "teacher_identity.json").read_bytes()
    capsys.readouterr()

    assert write_identity_cli(ckpt, "--note", "second") == 1
    assert "already exists" in capsys.readouterr().err
    assert (ckpt / "teacher_identity.json").read_bytes() == kept

    assert write_identity_cli(ckpt, "--note", "second", "--force") == 0
    assert identity_doc(ckpt)["note"] == "second"


def test_a_missing_source_manifest_is_refused_and_writes_nothing(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")
    (ckpt / "source_download_manifest.json").unlink()

    assert write_identity_cli(ckpt) == 1
    assert "source_download_manifest.json" in capsys.readouterr().err
    assert sorted(path.name for path in ckpt.iterdir()) == sorted(set(FIXTURE) - {"source_download_manifest.json"})


def test_a_directory_without_shards_is_refused_and_writes_nothing(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")
    (ckpt / SHARD_ONE).unlink()
    (ckpt / SHARD_TWO).unlink()

    assert write_identity_cli(ckpt) == 1
    assert "shards" in capsys.readouterr().err
    assert not (ckpt / "teacher_identity.json").exists()


def test_writing_needs_a_quantize_commit_but_checking_does_not(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")
    with pytest.raises(SystemExit) as refused:
        main(["--checkpoint", str(ckpt)])
    assert refused.value.code == 2
    assert not (ckpt / "teacher_identity.json").exists()

    assert write_identity_cli(ckpt) == 0
    assert main(["--checkpoint", str(ckpt), "--check"]) == 0


def test_check_passes_on_the_untouched_directory_and_prints_its_revision(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt) == 0
    revision = identity_doc(ckpt)["revision"]
    capsys.readouterr()

    assert main(["--checkpoint", str(ckpt), "--check"]) == 0
    assert capsys.readouterr().out.strip() == revision


def test_check_lists_the_changed_missing_and_extra_files_and_exits_1(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt) == 0
    capsys.readouterr()

    (ckpt / SHARD_ONE).write_bytes(b"tampered\n")
    (ckpt / "tokenizer.json").unlink()
    (ckpt / "stray.txt").write_bytes(b"new\n")

    assert main(["--checkpoint", str(ckpt), "--check"]) == 1
    out = capsys.readouterr().out
    assert f"changed: {SHARD_ONE}" in out
    assert "missing: tokenizer.json" in out
    assert "extra: stray.txt" in out
    assert "config.json" not in out  # files that still agree are not listed


def test_check_without_an_identity_file_is_an_error(tmp_path, capsys):
    ckpt = make_checkpoint(tmp_path / "int4")

    assert main(["--checkpoint", str(ckpt), "--check"]) == 1
    assert "teacher_identity.json" in capsys.readouterr().err


def test_read_revision_is_the_identity_files_even_where_a_download_manifest_disagrees(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt) == 0
    (ckpt / "download_manifest.json").write_text('{"hf_revision": "0000000000000000"}', encoding="utf-8")

    assert read_revision(ckpt) == "78e5ab79e49a-int4-5ab19166a85e"


def test_without_an_identity_file_read_revision_is_the_old_manifests_hf_revision_or_none(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    assert read_revision(source) is None

    (source / "download_manifest.json").write_text('{"hf_revision": "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"}', encoding="utf-8")
    assert read_revision(source) == SOURCE_HF_REVISION


def test_a_write_leaves_no_temporary_file_behind(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")

    assert write_identity_cli(ckpt) == 0
    assert sorted(path.name for path in ckpt.iterdir() if ".part" in path.name) == []


def test_a_failed_replace_keeps_the_old_identity_file_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    ckpt = make_checkpoint(tmp_path / "int4")
    assert write_identity_cli(ckpt, "--note", "old") == 0
    kept = (ckpt / "teacher_identity.json").read_bytes()

    def replace_fails(source, destination):
        raise OSError("replace refused")

    monkeypatch.setattr(identity_module.os, "replace", replace_fails)
    with pytest.raises(OSError, match="replace refused"):
        write_identity_cli(ckpt, "--note", "new", "--force")

    assert (ckpt / "teacher_identity.json").read_bytes() == kept
    assert sorted(path.name for path in ckpt.iterdir() if ".part" in path.name) == []


def test_the_module_imports_without_torch_and_runs_as_a_script(tmp_path):
    ckpt = make_checkpoint(tmp_path / "int4")
    probe = subprocess.run(
        [sys.executable, "-c", "import sys, teacher.identity; print('torch' in sys.modules)"],
        cwd=REPO, capture_output=True, text=True, timeout=120, check=True,
    )
    assert probe.stdout.strip() == "False"

    run = subprocess.run(
        [sys.executable, "-m", "teacher.identity", "--checkpoint", str(ckpt), "--quantize-commit", "abc1234"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0
    assert run.stdout.strip() == identity_doc(ckpt)["revision"]


def test_read_revision_of_a_directory_that_does_not_exist_is_none(tmp_path):
    assert read_revision(tmp_path / "no-such-checkpoint") is None


def test_a_broken_identity_file_is_an_error_and_never_falls_back_to_the_manifest(tmp_path):
    ckpt = tmp_path / "int4"
    ckpt.mkdir()
    (ckpt / "download_manifest.json").write_text('{"hf_revision": "78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"}', encoding="utf-8")
    (ckpt / "teacher_identity.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(IdentityError):
        read_revision(ckpt)


def test_an_identity_file_without_a_revision_is_an_error(tmp_path):
    ckpt = tmp_path / "int4"
    ckpt.mkdir()
    (ckpt / "teacher_identity.json").write_text('{"format_version": 1}', encoding="utf-8")

    with pytest.raises(IdentityError):
        read_revision(ckpt)


def test_a_requantization_into_the_same_directory_removes_the_old_identity_file():
    # Otherwise the service and batch generation would report the new weights as the old teacher.
    from teacher import quantize_v2

    assert identity_module.IDENTITY_NAME in quantize_v2.STALE


def test_a_leftover_partial_file_is_not_part_of_the_identity(tmp_path):
    ckpt = make_checkpoint(tmp_path / "ckpt")
    assert write_identity_cli(ckpt) == 0
    first = identity_doc(ckpt)
    (ckpt / (identity_module.IDENTITY_NAME + ".part-123")).write_text("half", encoding="utf-8")
    (ckpt / "model-00001-of-00001.safetensors.part").write_bytes(b"half")
    assert write_identity_cli(ckpt, "--force") == 0
    assert identity_doc(ckpt)["revision"] == first["revision"]
    assert sorted(identity_doc(ckpt)["files"]) == sorted(first["files"])

"""Pinned values, the comparisons made against them, and the gate that keeps a mismatching manifest from being written."""

import re
import sys
from pathlib import Path

import pytest

from d3eval import pins
from d3eval.fetch import modelscope_resolve_url
from d3eval.paths import SIM_CKPT_MODELSCOPE_REPO, layout
from d3eval.pins import PinMismatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import download_assets  # noqa: E402

SHA40 = re.compile(r"[0-9a-f]{40}\Z")
SHA64 = re.compile(r"[0-9a-f]{64}\Z")

COMMIT_PINS = {
    "OFFICIAL_COMMIT": pins.OFFICIAL_COMMIT,
    "TESTSET_COMMIT": pins.TESTSET_COMMIT,
    "WAVLM.commit": pins.WAVLM.commit,
    "UTMOS.commit": pins.UTMOS.commit,
    "SIM.commit": pins.SIM.commit,
    "PARAFORMER_COMMIT": pins.PARAFORMER_COMMIT,
}
DIGEST_PINS = {
    "WAVLM.sha256": pins.WAVLM.sha256,
    "UTMOS.sha256": pins.UTMOS.sha256,
    "SIM.sha256": pins.SIM.sha256,
    "S3PRL_SDIST_SHA256": pins.S3PRL_SDIST_SHA256,
    "META_ZH_SHA256": pins.META_ZH_SHA256,
    "HARDCASE_SHA256": pins.HARDCASE_SHA256,
    "NON_PARA_SHA256": pins.NON_PARA_SHA256,
}


@pytest.mark.parametrize("label,value", list(COMMIT_PINS.items()))
def test_commit_pins_are_full_git_shas(label, value):
    assert SHA40.match(value), label


@pytest.mark.parametrize("label,value", list(DIGEST_PINS.items()))
def test_digest_pins_are_sha256_hex(label, value):
    assert SHA64.match(value), label


def test_paraformer_pins_are_thirteen_named_files_with_sha256():
    assert len(pins.PARAFORMER_FILES) == 13
    for name, (size, sha) in pins.PARAFORMER_FILES.items():
        assert size > 0 and SHA64.match(sha), name
    assert pins.PARAFORMER_FILES["model.pt"][0] == 989763045


def test_test_set_counts_are_the_numbers_the_lists_hold():
    assert (pins.META_ZH_ROWS, pins.HARDCASE_ROWS, pins.NON_PARA_ROWS) == (2020, 400, 2018)
    assert pins.ZH_TREE_FILES == 3033


def test_require_equal_raises_pin_mismatch_naming_both_values():
    with pytest.raises(PinMismatch, match="aaa.*bbb"):
        pins.require_equal("thing", "aaa", "bbb")
    pins.require_equal("thing", "same", "same")


def test_paraformer_problems_is_empty_for_the_pinned_set():
    assert pins.paraformer_problems(dict(pins.PARAFORMER_FILES)) == []


def test_paraformer_problems_flags_a_changed_extra_and_a_missing_file():
    found = dict(pins.PARAFORMER_FILES)
    found["model.pt"] = (found["model.pt"][0], "0" * 64)
    found["stray.bin"] = (1, "1" * 64)
    del found["config.yaml"]
    problems = pins.paraformer_problems(found)
    assert any("model.pt" in problem for problem in problems)
    assert any("stray.bin" in problem for problem in problems)
    assert any("config.yaml" in problem for problem in problems)


def test_sim_source_url_is_pinned_to_the_commit_not_master():
    url = modelscope_resolve_url(SIM_CKPT_MODELSCOPE_REPO, pins.SIM.commit, "wavlm_large_finetune.pth")
    assert url == ("https://www.modelscope.cn/models/rookie6667/wavlm_large_finetune/resolve/"
                   f"{pins.SIM.commit}/wavlm_large_finetune.pth")
    assert "master" not in url


def test_manifest_problems_accepts_rows_that_match_the_pins():
    rows = [
        {"key": "sim", "present": True, "sha256_local": pins.SIM.sha256, "size_bytes": pins.SIM.size,
         "commit": pins.SIM.commit},
        {"key": "testset", "present": True, "commit": pins.TESTSET_COMMIT, "files": pins.ZH_TREE_FILES,
         "bytes": pins.ZH_TREE_BYTES},
        {"key": "official", "present": True, "commit": pins.OFFICIAL_COMMIT},
    ]
    assert pins.manifest_problems(rows) == []


def test_manifest_problems_flags_a_sim_file_with_the_wrong_digest():
    row = {"key": "sim", "present": True, "sha256_local": "0" * 64, "size_bytes": pins.SIM.size,
           "commit": pins.SIM.commit}
    problems = pins.manifest_problems([row])
    assert problems and "sim" in problems[0]


def test_manifest_problems_flags_a_test_set_recorded_at_another_commit():
    row = {"key": "testset", "present": True, "commit": "f" * 40, "files": pins.ZH_TREE_FILES,
           "bytes": pins.ZH_TREE_BYTES}
    assert pins.manifest_problems([row])


def test_manifest_problems_ignores_assets_that_are_not_present():
    row = {"key": "wavlm", "present": False, "sha256_local": None, "size_bytes": None, "commit": None}
    assert pins.manifest_problems([row]) == []


def _good_lists():
    return {
        "zh/meta.lst": {"lines": pins.META_ZH_ROWS, "sha256": pins.META_ZH_SHA256},
        "zh/hardcase.lst": {"lines": pins.HARDCASE_ROWS, "sha256": pins.HARDCASE_SHA256},
        "zh/non_para_reconstruct_meta.lst": {"lines": pins.NON_PARA_ROWS, "sha256": pins.NON_PARA_SHA256},
    }


def test_testset_problems_is_empty_for_the_pinned_counts_and_digests():
    assert pins.testset_problems(_good_lists(), zh_tree_files=pins.ZH_TREE_FILES) == []


def test_testset_problems_names_a_row_count_that_is_off():
    lists = _good_lists()
    lists["zh/meta.lst"] = {"lines": 2019, "sha256": pins.META_ZH_SHA256}
    problems = pins.testset_problems(lists, zh_tree_files=pins.ZH_TREE_FILES)
    assert any("2019" in problem and "2020" in problem for problem in problems)


def test_testset_problems_flags_a_changed_digest_a_missing_list_and_the_tree_count():
    lists = _good_lists()
    lists["zh/meta.lst"] = {"lines": 2020, "sha256": "0" * 64}
    lists["zh/hardcase.lst"] = {"missing": True}
    problems = pins.testset_problems(lists, zh_tree_files=3032)
    assert any("meta.lst" in problem and "sha256" in problem for problem in problems)
    assert any("hardcase" in problem for problem in problems)
    assert any("3032" in problem for problem in problems)


def test_testset_problems_requires_a_tree_listing_to_count_the_zh_files():
    assert pins.testset_problems(_good_lists(), zh_tree_files=None)


def test_manifest_is_only_written_from_a_complete_passing_run():
    everything = list(download_assets.STEPS)
    assert download_assets.manifest_block_reason(everything, []) is None
    assert download_assets.manifest_block_reason(["manifest"], []) is not None
    assert download_assets.manifest_block_reason(everything, ["sim"]) is not None


def test_manifest_is_left_as_it_was_when_a_pin_fails(tmp_path):
    lay = layout({"D3EVAL_ROOT": str(tmp_path / "eval"), "D3EVAL_CACHE_ROOT": str(tmp_path / "cache")})
    lay.manifest.parent.mkdir(parents=True, exist_ok=True)
    lay.manifest.write_bytes(b"previous manifest")
    lay.sim_ckpt.parent.mkdir(parents=True, exist_ok=True)
    lay.sim_ckpt.write_bytes(b"not the pinned weights")
    records = {"sim": {"status": "ok", "commit": pins.SIM.commit}}
    with pytest.raises(PinMismatch):
        download_assets.step_manifest(lay, records)
    assert lay.manifest.read_bytes() == b"previous manifest"

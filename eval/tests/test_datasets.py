"""Seed-TTS-eval meta 读取：只测外部行为（meta 文件 → 请求和 meta），用造的小 meta。"""

from __future__ import annotations

from pathlib import Path

import pytest

from d3eval.datasets import (
    DEFAULT_SEEDTTS_ROOT,
    ENV_SEEDTTS_ROOT,
    DatasetError,
    load_dataset,
    resolve_seedtts_root,
)
from d3eval.tts import SamplingParams
from tests.support import make_wav_bytes


def make_root(root: Path, meta_rel: str, lines: list[str], prompts: list[str]) -> Path:
    for rel in prompts:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(make_wav_bytes(tag=len(rel)))
    meta = root / meta_rel
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_five_and_four_field_lines_become_requests(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        [
            "u1|提示文字一|prompt-wavs/p1.wav|要合成的一|wavs/u1.wav",
            "u2|提示文字二|prompt-wavs/p2.wav|要合成的二|",
            "u3|提示文字三|prompt-wavs/p2.wav|要合成的三",
        ],
        ["zh/prompt-wavs/p1.wav", "zh/prompt-wavs/p2.wav", "zh/wavs/u1.wav"],
    )
    items = load_dataset("test-zh", root=root, sampling=SamplingParams(top_k=None))
    assert [it.request.id for it in items] == ["u1", "u2", "u3"]

    first = items[0]
    assert first.request.text == "要合成的一"
    assert first.request.previous_takes == ()
    assert first.request.sampling == SamplingParams(top_k=None)
    (ref,) = first.request.references
    assert ref.text == "提示文字一"
    assert Path(ref.audio_path).is_absolute()
    assert Path(ref.audio_path).name == "p1.wav" and Path(ref.audio_path).is_file()

    assert first.meta["dataset"] == "test-zh"
    assert first.meta["ability"] == "voice_cloning"
    assert first.meta["cer_text"] == "要合成的一"
    assert Path(first.meta["gt_wav"]).name == "u1.wav"

    assert items[1].meta["gt_wav"] is None
    assert items[2].meta["gt_wav"] is None


def test_test_hard_reads_hardcase_lst(tmp_path):
    root = make_root(
        tmp_path,
        "zh/hardcase.lst",
        ["h1|提示|prompt-wavs/p.wav|很难的句子|"],
        ["zh/prompt-wavs/p.wav"],
    )
    items = load_dataset("test-hard", root=root)
    assert [it.request.id for it in items] == ["h1"]
    assert items[0].meta["dataset"] == "test-hard"


def test_items_carry_ref_source_zh_for_both_test_sets(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/p1.wav|要合成的一|"],
        ["zh/prompt-wavs/p1.wav"],
    )
    (item,) = load_dataset("test-zh", root=root)
    assert item.meta["ref_source"] == "zh"

    hard_root = make_root(
        tmp_path / "hard",
        "zh/hardcase.lst",
        ["h1|提示|prompt-wavs/p.wav|很难的句子|"],
        ["zh/prompt-wavs/p.wav"],
    )
    (hard,) = load_dataset("test-hard", root=hard_root)
    assert hard.meta["ref_source"] == "zh"


def test_missing_prompt_audio_fails_at_load_and_names_the_file(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/gone.wav|要合成|"],
        [],
    )
    with pytest.raises(DatasetError, match="gone.wav"):
        load_dataset("test-zh", root=root)


def test_missing_ground_truth_is_not_a_load_error(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/p.wav|要合成|wavs/not-there.wav"],
        ["zh/prompt-wavs/p.wav"],
    )
    (item,) = load_dataset("test-zh", root=root)
    assert Path(item.meta["gt_wav"]).name == "not-there.wav"


def test_a_four_field_line_takes_the_recording_named_by_its_id_from_wavs(tmp_path):
    # 真实的 zh/meta.lst 是 4 段，没有第 5 列；真人录音在 wavs/<id>.wav
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/p.wav|要合成的一", "u2|提示|prompt-wavs/p.wav|要合成的二"],
        ["zh/prompt-wavs/p.wav", "zh/wavs/u1.wav"],
    )
    first, second = load_dataset("test-zh", root=root)
    assert Path(first.meta["gt_wav"]).name == "u1.wav" and Path(first.meta["gt_wav"]).is_file()
    assert second.meta["gt_wav"] is None  # wavs/u2.wav 不存在：没有对应录音


def test_test_hard_does_not_borrow_the_recording_of_a_reused_id(tmp_path):
    # hardcase.lst 复用 meta.lst 的 id 但文字不同：wavs/<id>.wav 是 test-zh 那句的录音，不能当它的
    root = make_root(
        tmp_path,
        "zh/hardcase.lst",
        ["u1|提示|prompt-wavs/p.wav|换过的难句子"],
        ["zh/prompt-wavs/p.wav", "zh/wavs/u1.wav"],
    )
    (only,) = load_dataset("test-hard", root=root)
    assert only.meta["gt_wav"] is None


def test_an_explicit_fifth_field_wins_over_the_wavs_folder(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/p.wav|要合成|elsewhere/x.wav"],
        ["zh/prompt-wavs/p.wav", "zh/wavs/u1.wav"],
    )
    (item,) = load_dataset("test-zh", root=root)
    assert Path(item.meta["gt_wav"]).name == "x.wav"


@pytest.mark.parametrize("line", ["u1|提示|prompt-wavs/p.wav", "u1|a|b|c|d|e"])
def test_lines_with_other_than_four_or_five_fields_fail_loudly(tmp_path, line):
    root = make_root(tmp_path, "zh/meta.lst", [line], ["zh/prompt-wavs/p.wav"])
    with pytest.raises(DatasetError, match="meta.lst:1"):
        load_dataset("test-zh", root=root)


def test_duplicate_ids_fail(tmp_path):
    root = make_root(
        tmp_path,
        "zh/meta.lst",
        ["u1|提示|prompt-wavs/p.wav|一|", "u1|提示|prompt-wavs/p.wav|二|"],
        ["zh/prompt-wavs/p.wav"],
    )
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset("test-zh", root=root)


def test_unknown_dataset_name_fails(tmp_path):
    with pytest.raises(DatasetError, match="test-en"):
        load_dataset("test-en", root=tmp_path)


def test_root_precedence_is_parameter_then_env_then_default(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_SEEDTTS_ROOT, raising=False)
    assert resolve_seedtts_root() == DEFAULT_SEEDTTS_ROOT
    assert str(DEFAULT_SEEDTTS_ROOT).startswith("D:")

    monkeypatch.setenv(ENV_SEEDTTS_ROOT, str(tmp_path / "from-env"))
    assert resolve_seedtts_root() == tmp_path / "from-env"
    assert resolve_seedtts_root(tmp_path / "from-param") == tmp_path / "from-param"

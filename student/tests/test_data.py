"""student/data.py：读 07 写出的离线 target。

OUT_DIR 用 07 的真代码（teacher/tests/test_extract_targets.py 的 make_engine / write_run / extract）在假教师上写出，
不手抄格式。变体都从共享的那份 copytree 出来再改，共享的目录不动。
"""

import json
import random
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from student.data import BatchPlan, TargetDataError, TargetSet, is_val, pad_right, val_bucket
from student.inputs import training_inputs
from teacher.batch_generate import Clips, prompt_for
from teacher.check_teacher_forced import StandInCodec, build_tiny_model
from teacher.engine import Engine
from teacher.teacher_forced import main_candidate_ids, sequence_rows
from teacher.tests.test_extract_targets import HEAD_WIDTH, SEED, extract, item, make_engine, write_run

TEXTS = {"a1": "hao", "a3": "夜深了，窗外的风慢慢停下来。"}  # a1 短、a3 长，两条都以 eos 结束


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """一个 engine、一次 run（两条样本），和用 07 的 extract 写出的 OUT_DIR。"""
    engine = make_engine()
    root = tmp_path_factory.mktemp("data")
    run = write_run(
        root / "run",
        engine,
        [item("a1", TEXTS["a1"], ability="voice_cloning"), item("a3", TEXTS["a3"], ability="editing")],
    )
    out = root / "out"
    assert extract(run, out, engine) == 0
    return engine, run, out


def main_ids_of(engine) -> list[int]:
    return main_candidate_ids(engine.model.config).tolist()


def manifest_rows(directory) -> list[dict]:
    text = (directory / "manifest.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def copy_of(out, dest):
    """共享的 OUT_DIR 的副本：改变体时只动副本，共享的那份不动。"""
    shutil.copytree(out, dest)
    return dest


def rewrite_manifest(directory, rows) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (directory / "manifest.jsonl").write_text(text, encoding="utf-8")


def test_entries_list_every_stored_sample_by_id_with_its_ability_rows_and_frames(world):
    engine, run, out = world
    targets = TargetSet([out], main_ids_of(engine))
    assert [entry.id for entry in targets.entries] == ["a1", "a3"]
    assert len(targets) == 2
    rows = {row["id"]: row for row in manifest_rows(out)}
    for entry in targets.entries:
        frames = np.load(run / "codes" / f"{entry.id}.npy").shape[1]  # T，取自 run 自己的 codes 文件
        assert entry.frames == frames
        assert entry.rows == rows[entry.id]["rows_prompt"] + frames
    assert {entry.id: entry.ability for entry in targets.entries} == {"a1": "voice_cloning", "a3": "editing"}


def test_a_sample_reads_prompt_codes_hidden_and_main_logits_as_the_run_and_the_stored_target_have_them(world):
    engine, run, out = world
    targets = TargetSet([out], main_ids_of(engine))
    sample = targets[[entry.id for entry in targets.entries].index("a1")]
    stored = load_file(out / "targets" / "a1.safetensors")
    prompt = prompt_for(item("a1", TEXTS["a1"]), engine, Clips(engine))  # batch_generate 自己拼的 prompt
    assert sample.prompt.dtype == torch.int64 and torch.equal(sample.prompt, prompt.long())
    codes = torch.as_tensor(np.load(run / "codes" / "a1.npy").astype(np.int64))
    assert sample.codes.dtype == torch.int64 and torch.equal(sample.codes, codes)
    assert sample.hidden.dtype == stored["hidden"].dtype and torch.equal(sample.hidden, stored["hidden"])
    assert sample.main_logits.dtype == stored["main_logits"].dtype and torch.equal(sample.main_logits, stored["main_logits"])


def test_a_row_whose_file_is_missing_or_has_another_size_is_skipped_and_counted(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    (dest / "targets" / "a3.safetensors").unlink()  # 文件缺失
    target = dest / "targets" / "a1.safetensors"
    target.write_bytes(target.read_bytes()[:-1])  # 大小与清单的 bytes 不符
    targets = TargetSet([dest], main_ids_of(engine))
    assert len(targets) == 0
    assert targets.skipped == {"file": 2, "rows": 0}


def test_a_sample_over_max_rows_is_skipped_and_counted_and_one_at_the_limit_is_kept(world):
    engine, _, out = world
    rows = {row["id"]: row["rows_prompt"] + row["frames"] for row in manifest_rows(out)}
    at_most_largest = TargetSet([out], main_ids_of(engine), max_rows=max(rows.values()))
    assert [entry.id for entry in at_most_largest.entries] == ["a1", "a3"]  # 正好等于上限的保留
    assert at_most_largest.skipped == {"file": 0, "rows": 0}
    smallest = min(rows.values())
    limited = TargetSet([out], main_ids_of(engine), max_rows=smallest)
    kept = sorted(sample_id for sample_id, count in rows.items() if count <= smallest)
    assert [entry.id for entry in limited.entries] == kept
    assert limited.skipped == {"file": 0, "rows": len(rows) - len(kept)}


def test_a_later_manifest_row_for_an_id_replaces_the_earlier_one(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    rows = manifest_rows(dest)
    first = next(row for row in rows if row["id"] == "a1")
    rewrite_manifest(dest, [*rows, {**first, "ability": "replaced"}])
    targets = TargetSet([dest], main_ids_of(engine))
    assert [entry.id for entry in targets.entries] == ["a1", "a3"]
    assert {entry.id: entry.ability for entry in targets.entries}["a1"] == "replaced"
    assert targets.skipped == {"file": 0, "rows": 0}


def test_a_later_row_with_a_bad_size_leaves_its_id_out_because_the_earlier_good_row_is_overridden(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    rows = manifest_rows(dest)
    first = next(row for row in rows if row["id"] == "a1")
    rewrite_manifest(dest, [*rows, {**first, "bytes": 0}])  # 后面的那行才算数，同 extract_targets
    targets = TargetSet([dest], main_ids_of(engine))
    assert [entry.id for entry in targets.entries] == ["a3"]
    assert targets.skipped == {"file": 1, "rows": 0}


def test_the_order_of_the_manifest_rows_does_not_change_the_entries(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    rewrite_manifest(dest, list(reversed(manifest_rows(dest))))
    assert [entry.id for entry in TargetSet([dest], main_ids_of(engine)).entries] == ["a1", "a3"]


def test_a_torn_last_manifest_line_without_a_newline_is_ignored(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    with (dest / "manifest.jsonl").open("ab") as manifest:
        manifest.write(b'{"id": "torn", "fi')  # 写到一半被截断
    targets = TargetSet([dest], main_ids_of(engine))
    assert [entry.id for entry in targets.entries] == ["a1", "a3"]


def test_a_bad_json_line_before_the_last_line_of_the_manifest_is_refused(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    rows = manifest_rows(dest)
    (dest / "manifest.jsonl").write_text(json.dumps(rows[0]) + "\n{not json\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    with pytest.raises(TargetDataError, match="line 2 is not valid JSON"):
        TargetSet([dest], main_ids_of(engine))


def edit_meta(directory, **changes) -> None:
    path = directory / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**meta, **changes}), encoding="utf-8")


def test_a_directory_with_another_format_version_is_refused_and_the_error_names_the_file(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    edit_meta(dest, format_version=2)
    with pytest.raises(TargetDataError, match="format_version") as error:
        TargetSet([dest], main_ids_of(engine))
    assert str(dest / "meta.json") in str(error.value)


def test_a_directory_whose_main_ids_differ_from_the_ones_given_is_refused(world):
    engine, _, out = world
    with pytest.raises(TargetDataError, match="main_ids"):
        TargetSet([out], main_ids_of(engine)[:-1])


def test_a_directory_without_a_meta_file_is_refused_and_named(tmp_path, world):
    engine, _, _ = world
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(TargetDataError, match="has no meta.json"):
        TargetSet([empty], main_ids_of(engine))


def extract_from_teacher(root, run, **info):
    """用改过 teacher 身份字段（版本或 commit）的 engine 跑 extract，写出另一个 teacher 的 OUT_DIR。"""
    engine = make_engine()
    original = engine.info
    engine.info = lambda: {**original(), **info}
    out = root / "out"
    assert extract(run, out, engine) == 0
    return out


def test_a_given_teacher_revision_that_the_directory_does_not_have_is_refused(world):
    engine, _, out = world
    with pytest.raises(TargetDataError, match="checkpoint_revision"):
        TargetSet([out], main_ids_of(engine), teacher_revision="rev-other")


def test_a_given_teacher_revision_the_directory_has_is_accepted(tmp_path, world):
    engine, run, _ = world
    rev = extract_from_teacher(tmp_path / "rev", run, checkpoint_revision="rev-1")
    assert len(TargetSet([rev], main_ids_of(engine), teacher_revision="rev-1")) == 2
    with pytest.raises(TargetDataError, match="checkpoint_revision"):
        TargetSet([rev], main_ids_of(engine), teacher_revision="rev-2")


def test_directories_from_two_teacher_revisions_are_refused_and_the_error_names_the_field(tmp_path, world):
    engine, run, out = world
    other = extract_from_teacher(tmp_path / "other", run, checkpoint_revision="rev-1")
    with pytest.raises(TargetDataError, match="checkpoint_revision") as error:
        TargetSet([out, other], main_ids_of(engine))
    assert str(other / "meta.json") in str(error.value)


def test_directories_from_two_fish_speech_commits_are_refused(tmp_path, world):
    engine, run, out = world
    other = extract_from_teacher(tmp_path / "other", run, fish_speech_commit="abc1234")
    with pytest.raises(TargetDataError, match="fish_speech_commit"):
        TargetSet([out, other], main_ids_of(engine))


def only_ids(root, run, engine, *ids):
    """只含这几个 id 的 OUT_DIR，走 extract 的 --ids-file 写出。"""
    root.mkdir(parents=True, exist_ok=True)
    ids_file = root / "ids.txt"
    ids_file.write_text("".join(f"{sample_id}\n" for sample_id in ids), encoding="utf-8")
    out = root / "out"
    assert extract(run, out, engine, "--ids-file", str(ids_file)) == 0
    return out


def test_an_id_stored_in_two_directories_is_refused_and_the_error_names_it(tmp_path, world):
    engine, run, out = world
    dup = only_ids(tmp_path / "dup", run, engine, "a1")
    with pytest.raises(TargetDataError, match="'a1'"):
        TargetSet([out, dup], main_ids_of(engine))


def test_the_entries_do_not_depend_on_the_order_of_the_directories(tmp_path, world):
    engine, run, _ = world
    first = only_ids(tmp_path / "first", run, engine, "a3")
    second = only_ids(tmp_path / "second", run, engine, "a1")
    forward = TargetSet([first, second], main_ids_of(engine))
    backward = TargetSet([second, first], main_ids_of(engine))
    assert [entry.id for entry in forward.entries] == ["a1", "a3"]
    assert [entry.path for entry in forward.entries] == [entry.path for entry in backward.entries]


def test_a_duplicate_whose_copy_is_skipped_is_not_an_error_because_a_skipped_row_is_no_sample(tmp_path, world):
    engine, run, out = world
    dup = only_ids(tmp_path / "dup", run, engine, "a1")
    (dup / "targets" / "a1.safetensors").unlink()
    targets = TargetSet([out, dup], main_ids_of(engine))
    assert [entry.id for entry in targets.entries] == ["a1", "a3"]
    assert all(entry.path.parent.parent == out for entry in targets.entries)
    assert targets.skipped == {"file": 1, "rows": 0}


def test_a_garbage_target_of_the_right_size_is_listed_and_fails_only_when_it_is_read(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    target = dest / "targets" / "a1.safetensors"
    target.write_bytes(b"\x00" * target.stat().st_size)  # 大小与清单相同，但不是 safetensors 文件
    targets = TargetSet([dest], main_ids_of(engine))  # 构造时不读张量
    assert [entry.id for entry in targets.entries] == ["a1", "a3"]
    with pytest.raises(TargetDataError, match="'a1'"):
        targets[0]


def test_is_val_gives_about_the_given_share_of_ids_and_the_edges_are_exact():
    ids = [f"s{index:05d}" for index in range(20000)]
    share = sum(is_val(sample_id, 10) for sample_id in ids) / len(ids)
    assert 0.09 < share < 0.11
    assert not any(is_val(sample_id, 0) for sample_id in ids)
    assert all(is_val(sample_id, 100) for sample_id in ids)


def test_the_val_bucket_of_an_id_is_pinned_so_no_code_change_can_move_a_sample_between_train_and_val():
    # 用 sha256sum 手算：sha256(id) 的前 8 字节（大端）对 10000 取模
    assert [val_bucket(sample_id) for sample_id in ("a1", "a3", "a4")] == [480, 6383, 914]


def test_is_val_rejects_a_percent_outside_zero_to_hundred():
    with pytest.raises(ValueError):
        is_val("a1", 101)
    with pytest.raises(ValueError):
        is_val("a1", -1)


def test_split_sends_each_sample_to_the_side_its_id_decides_and_adding_samples_moves_none(tmp_path, world):
    engine, run, out = world
    more_run = write_run(
        tmp_path / "more-run", engine,
        [item("a1", TEXTS["a1"], ability="voice_cloning"), item("a3", TEXTS["a3"], ability="editing"), item("a4", "ni hao")],
    )
    more = tmp_path / "more"
    assert extract(more_run, more, engine) == 0
    ids = main_ids_of(engine)
    before, after = TargetSet([out], ids), TargetSet([more], ids)

    def sides(targets, percent):
        train, val = targets.split(percent)
        return {targets.entries[i].id: "val" for i in val} | {targets.entries[i].id: "train" for i in train}

    before_sides = sides(before, 50)
    assert before_sides == {sample_id: ("val" if is_val(sample_id, 50) else "train") for sample_id in ["a1", "a3"]}
    after_sides = sides(after, 50)
    assert set(after_sides) == {"a1", "a3", "a4"}
    assert {sample_id: after_sides[sample_id] for sample_id in before_sides} == before_sides
    assert before.split(0) == ([0, 1], []) and before.split(100) == ([], [0, 1])


BUDGET = 4096  # 批次测试用的 max_batch_rows


def budget_lengths() -> list[int]:
    """400 条 300 到 600 行的样本，外加一条 5000 行的（它自己就超过预算）。"""
    rng = random.Random(1)
    return [rng.randint(300, 600) for _ in range(400)] + [5000]


def test_every_sample_is_in_exactly_one_batch_per_epoch_and_a_batch_is_within_budget_unless_it_is_alone():
    lengths = budget_lengths()
    plan = BatchPlan(lengths, BUDGET, seed=3)
    for epoch in range(3):
        batches = plan.batches(epoch)
        assert sorted(index for batch in batches for index in batch) == list(range(len(lengths)))
        for batch in batches:
            assert max(lengths[index] for index in batch) * len(batch) <= BUDGET or len(batch) == 1
        assert [len(lengths) - 1] in batches  # 超限的样本自成一批


def test_the_batches_come_in_a_shuffled_order_not_from_short_to_long():
    lengths = budget_lengths()
    longest = [max(lengths[index] for index in batch) for batch in BatchPlan(lengths, BUDGET, seed=3).batches(0)]
    assert longest != sorted(longest) and longest != sorted(longest, reverse=True)


def test_a_new_plan_gives_the_same_batch_at_the_same_epoch_and_index_so_training_resumes_in_place():
    lengths = budget_lengths()
    whole = BatchPlan(lengths, BUDGET, seed=3).batches(1)
    resumed = BatchPlan(lengths, BUDGET, seed=3)  # 相当于重启之后：没有之前那个对象的状态
    assert [resumed.batch(1, index) for index in range(5, len(whole))] == whole[5:]
    assert [resumed.batch(1, index) for index in range(len(whole))] == whole


def test_each_epoch_and_each_seed_has_its_own_order():
    lengths = budget_lengths()
    plan = BatchPlan(lengths, BUDGET, seed=3)
    assert plan.batches(1) == plan.batches(1)
    assert plan.batches(1) != plan.batches(2)
    assert plan.batches(1) != BatchPlan(lengths, BUDGET, seed=4).batches(1)


def test_batch_members_change_between_epochs_and_pooling_keeps_the_budget():
    lengths = budget_lengths()
    plan = BatchPlan(lengths, BUDGET, seed=3, pool=64)
    first, second = ({frozenset(batch) for batch in plan.batches(epoch)} for epoch in (0, 1))
    assert len(first & second) < len(first) // 4
    for batches in (plan.batches(0), plan.batches(1)):
        assert sorted(index for batch in batches for index in batch) == list(range(len(lengths)))
        assert all(max(lengths[i] for i in batch) * len(batch) <= BUDGET or len(batch) == 1 for batch in batches)


def test_the_batches_of_a_seed_are_pinned_so_a_restarted_process_resumes_on_the_same_batches():
    # 字面值：换随机源或分批规则会让续训悄悄接到别的批上（只比同进程两个对象抓不到）
    lengths = [10, 50, 30, 20, 40, 60, 15, 25, 35, 45, 55, 12]
    plan = BatchPlan(lengths, 100, seed=0, pool=5)
    assert plan.batches(0) == [[8, 4], [5], [0, 3, 7], [2], [10], [1], [9], [11, 6]]
    assert plan.batches(1) == [[2], [9, 1], [0, 6, 7], [5], [10], [8, 4], [11, 3]]


def test_a_batch_budget_below_one_row_is_refused():
    with pytest.raises(ValueError, match="max_batch_rows"):
        BatchPlan([1, 2], 0, seed=0)


def test_an_empty_set_has_no_batches():
    assert BatchPlan([], BUDGET, seed=0).batches(0) == []


def test_pad_right_stacks_to_the_longest_and_masks_only_the_real_rows():
    first = torch.arange(6.0).reshape(2, 3)
    second = torch.arange(12.0).reshape(4, 3) + 100
    batch, mask = pad_right([first, second])
    assert tuple(batch.shape) == (2, 4, 3) and mask.dtype == torch.bool
    assert mask.tolist() == [[True, True, False, False], [True, True, True, True]]
    assert torch.equal(batch[0, :2], first) and torch.equal(batch[1], second)
    assert torch.equal(batch[0, 2:], torch.zeros(2, 3))  # 右侧补的是零


def test_similar_lengths_share_a_batch_so_the_padding_stays_under_five_percent():
    rng = random.Random(2)
    lengths = [rng.randint(300, 600) for _ in range(400)]
    batches = BatchPlan(lengths, BUDGET, seed=0).batches(0)
    padded = sum(max(lengths[index] for index in batch) * len(batch) for batch in batches)
    assert padded < 1.05 * sum(lengths)


def test_a_sample_feeds_training_inputs_with_one_row_per_hidden_row_and_the_rows_of_the_run(world):
    engine, run, out = world
    config = engine.model.config
    targets = TargetSet([out], main_ids_of(engine))
    for index, entry in enumerate(targets.entries):
        sample = targets[index]
        assert training_inputs(engine.model, sample.prompt, sample.codes).shape[0] == sample.hidden.shape[0]
        # 存下的样本的行，等于 run 自己的 prompt 与 codes 按教师的方式拼出的行
        prompt = prompt_for(item(entry.id, TEXTS[entry.id]), engine, Clips(engine))
        codes = torch.as_tensor(np.load(run / "codes" / f"{entry.id}.npy").astype(np.int64))
        assert torch.equal(sequence_rows(config, sample.prompt, sample.codes), sequence_rows(config, prompt, codes))


def test_bf16_targets_are_read_back_in_bf16_without_a_conversion(tmp_path):
    """GPU 上的教师存 bf16。读出来要保持这个 dtype：转成 float32 会让内存翻倍。"""
    model = build_tiny_model(SEED, HEAD_WIDTH, dtype=torch.bfloat16)
    engine = Engine.from_parts(model, model.tokenizer, StandInCodec(), {"checkpoint": "bf16-fake", "device": "cpu"})
    run = write_run(tmp_path / "run", engine, [item("b1", TEXTS["a1"])], overrides={"b1": {"finish": "eos"}})
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    sample = TargetSet([out], main_ids_of(engine))[0]
    assert sample.hidden.dtype == torch.bfloat16 and sample.main_logits.dtype == torch.bfloat16
    assert sample.prompt.dtype == torch.int64 and sample.codes.dtype == torch.int64


def test_a_first_step_eos_target_with_no_frames_reads_back_with_empty_codes(tmp_path, world):
    engine, _, _ = world
    run = write_run(
        tmp_path / "run", engine, [item("z1", TEXTS["a1"])],
        overrides={"z1": {"codes": np.zeros((10, 0), dtype=np.int16), "finish": "eos"}},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    sample = TargetSet([out], main_ids_of(engine))[0]
    rows_prompt = manifest_rows(out)[0]["rows_prompt"]
    assert tuple(sample.codes.shape) == (10, 0)
    assert tuple(sample.hidden.shape) == (rows_prompt, engine.model.config.text.hidden_size)
    assert tuple(sample.main_logits.shape) == (1, 1 + HEAD_WIDTH)  # 只有 eos 那一行


def test_a_target_whose_tensors_do_not_match_its_manifest_row_is_an_error_that_names_the_sample(tmp_path, world):
    engine, _, out = world
    dest = copy_of(out, tmp_path / "out")
    rows = manifest_rows(dest)
    for row in rows:
        if row["id"] == "a1":
            row["frames"] += 1  # 文件大小不变，所以仍然列出；但 codes 比清单少一帧
    rewrite_manifest(dest, rows)
    with pytest.raises(TargetDataError, match="'a1'"):
        TargetSet([dest], main_ids_of(engine))[0]
    for row in rows:
        if row["id"] == "a1":
            row["frames"] -= 1
            row["rows_prompt"] += 1  # codes、main_logits 对得上，prompt 和 hidden 的行数对不上
    rewrite_manifest(dest, rows)
    with pytest.raises(TargetDataError, match="prompt"):
        TargetSet([dest], main_ids_of(engine))[0]

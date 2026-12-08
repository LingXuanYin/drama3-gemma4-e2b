"""Offline target extraction (teacher/extract_targets.py), tested through main() on the tiny fake teacher.

Run directories here are written by greedy generation on the fake model, from the prompt the batch
generator builds, so the stored codes are the model's own argmax frames. Nothing is mocked inside
the extraction itself: a test that needs a failure injects it at the model or the loader.
"""

import json
import shutil
import os
from datetime import datetime

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from teacher.batch_generate import Clips, prompt_for
from teacher.check_teacher_forced import fake_engine
from teacher.teacher_forced import forward_targets
from teacher.tests.test_teacher_forced import greedy

from d3eval.runfiles import RunDir, read_jsonl  # noqa: E402  (teacher.batch_generate put eval/ on sys.path)
from teacher.extract_targets import main  # noqa: E402

SEED = 2  # fake teacher seed whose greedy frames end on eos for "hao" (frame 57) and the long line (frame 30)
HEAD_WIDTH = 64  # the semantic band width; top-30 is half of it, so random codes fail the gate here but a one-frame shift does not
SCALE = 50.0  # lm_head scale: no bias, so the argmax is unchanged, but teacher-forced rows become confident
CHECKPOINT = "teacher-under-test"  # the --checkpoint string; the injected loader ignores it


def make_engine():
    engine = fake_engine(SEED, HEAD_WIDTH)
    with torch.no_grad():
        engine.model.backbone.lm_head.weight.mul_(SCALE)
    return engine


def item(request_id, text, *, max_new=80, previous=(), references=(), ability="voice_cloning", ref_source="zh"):
    return {
        "id": request_id,
        "text": text,
        "references": list(references),
        "previous_takes": list(previous),
        "sampling": {"temperature": None, "top_p": None, "top_k": None, "max_new_tokens": max_new, "epsilon_cutoff": None},
        "meta": {"dataset": "unit", "ability": ability, "ref_source": ref_source},
    }


def write_run(root, engine, items, *, checkpoint=CHECKPOINT, overrides=None, backend_identity=None, capacity=2048):
    """A run directory as batch_generate writes it: requests, one result per item and its codes file.
    By default the codes and finish reason come from greedy generation on the prompt the extraction
    will build. overrides maps an id to {"codes": array, "finish": str, "status": str, "codes_file": bool}."""
    overrides = overrides or {}
    run = RunDir(root)
    info = {
        "backend": "teacher-batch", "backend_url": None, "model_tag": "unit", "checkpoint": checkpoint,
        "dataset": "unit", "sampling": {"sampler": "argmax", "max_new_tokens": 80},
        "created_at": "2026-11-27T00:00:00+00:00", "git_commit": None,
    }
    if capacity is not None:
        info["capacity"] = capacity
    if backend_identity is not None:
        info["backend_identity"] = backend_identity
    run.write_run(info)
    run.append_requests(items)
    for row in items:
        spec = overrides.get(row["id"], {})
        if "codes" in spec:
            codes, finish = spec["codes"], "eos"
        else:
            prompt = prompt_for(row, engine, Clips(engine))
            frames, finish = greedy(engine.model, prompt, row["sampling"]["max_new_tokens"])
            codes = frames[:, 1:].T.numpy().astype(np.int16)
        finish = spec.get("finish", finish)
        if spec.get("codes_file", True):
            (root / "codes").mkdir(parents=True, exist_ok=True)
            np.save(root / "codes" / f"{row['id']}.npy", codes)
        run.append_result({"id": row["id"], "status": spec.get("status", "ok"), "finish_reason": finish,
                           "error_kind": None, "attempts": 1, "error": None})
    return root


def extract(run, out, engine, *extra, checkpoint=CHECKPOINT):
    argv = ["--run", str(run), "--out", str(out), "--checkpoint", checkpoint, "--device", "cpu", *extra]
    return main(argv, load_engine=lambda name, device: engine)


def checkpoint_dir(tmp_path, revision):
    """A checkpoint directory whose identity file names revision; revision None leaves the file out."""
    from teacher.identity import IDENTITY_NAME

    directory = tmp_path / "ckpt"
    directory.mkdir()
    if revision is not None:
        (directory / IDENTITY_NAME).write_text(json.dumps({"revision": revision}), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Two samples that end on eos: the short line (frame 57) and the long one (frame 30)."""
    engine = make_engine()
    run = write_run(
        tmp_path_factory.mktemp("base") / "run",
        engine,
        [item("a1", "hao"), item("a3", "夜深了，窗外的风慢慢停下来。")],
    )
    return engine, run


def test_a_finished_sample_becomes_one_target_file_and_one_manifest_row(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0

    rows = read_jsonl(out / "manifest.jsonl")
    assert [row["id"] for row in rows] == ["a1", "a3"]
    row = rows[0]
    assert row["file"] == "targets/a1.safetensors"
    assert row["finish_reason"] == "eos"
    assert row["ability"] == "voice_cloning" and row["ref_source"] == "zh"
    assert row["bytes"] == (out / row["file"]).stat().st_size

    tensors = load_file(out / row["file"])
    assert set(tensors) == {"prompt", "codes", "hidden", "main_logits"}
    frames = np.load(run / "codes" / "a1.npy").shape[1]  # T, from the run, not from the extraction
    prompt_rows = prompt_for(item("a1", "hao"), engine, Clips(engine)).shape[0]  # P, the batch generator's prompt
    assert row["frames"] == frames and row["rows_prompt"] == prompt_rows
    assert tensors["prompt"].dtype == torch.int32 and tuple(tensors["prompt"].shape) == (prompt_rows, 11)
    assert tensors["codes"].dtype == torch.int16 and tuple(tensors["codes"].shape) == (10, frames)
    assert tuple(tensors["hidden"].shape) == (prompt_rows + frames, engine.model.config.text.hidden_size)
    assert tuple(tensors["main_logits"].shape) == (frames + 1, 1 + HEAD_WIDTH)
    assert tensors["hidden"].dtype == torch.float32 and tensors["main_logits"].dtype == torch.float32


def test_meta_records_the_format_teacher_chunk_main_ids_and_the_source_run(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert set(meta) == {"format_version", "main_ids", "teacher", "chunk", "source_runs", "created_at"}
    config = engine.model.config
    band = list(range(config.semantic_start_token_id, config.semantic_end_token_id + 1))
    assert meta["format_version"] == 1
    assert meta["main_ids"] == [config.eos_token_id, *band]  # column 0 is eos, then the semantic band
    assert meta["teacher"] == {"checkpoint": "fake", "checkpoint_revision": None, "fish_speech_commit": None}
    assert meta["chunk"] == 2048
    assert meta["source_runs"] == [run.resolve().as_posix()]
    datetime.fromisoformat(meta["created_at"])


def test_the_stored_prompt_is_the_one_batch_generate_builds_for_the_same_request(tmp_path, base):
    engine, run = base
    previous = {"text": "之前", "codes_path": (run / "codes" / "a1.npy").as_posix()}
    request = item("p1", "夜深了，窗外的风慢慢停下来。", previous=[previous])
    prompted = write_run(tmp_path / "run", engine, [request])
    out = tmp_path / "out"
    assert extract(prompted, out, engine) == 0

    row = read_jsonl(out / "manifest.jsonl")[0]
    stored = load_file(out / row["file"])["prompt"]
    expected = prompt_for(request, engine, Clips(engine))
    without_previous = prompt_for(item("p1", "夜深了，窗外的风慢慢停下来。"), engine, Clips(engine))
    assert torch.equal(stored.long(), expected.long())
    assert expected.shape[0] > without_previous.shape[0]  # the previous take is really in the prompt
    assert row["rows_prompt"] == expected.shape[0]


def test_the_stored_targets_are_forward_targets_of_that_prompt_and_those_codes(tmp_path, base):
    # the one-sample path (--batch-rows 0): it patches forward_targets, which a batch of two does not call
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine, "--batch-rows", "0") == 0

    stored = load_file(out / "targets" / "a1.safetensors")
    codes = torch.as_tensor(np.load(run / "codes" / "a1.npy").astype(np.int64))
    direct = forward_targets(engine.model, prompt_for(item("a1", "hao"), engine, Clips(engine)), codes, codebooks=False)
    assert torch.equal(stored["hidden"], direct.hidden)
    assert torch.equal(stored["main_logits"], direct.main_logits)


def test_an_eos_on_the_first_step_gives_a_target_with_no_frames(tmp_path, base):
    """batch_generate records an eos on the first step as an ok row with codes of no frames. The fake
    model does not emit one, so this run row is written by hand; the target is still the teacher's."""
    engine, _ = base
    run = write_run(
        tmp_path / "run", engine, [item("z1", "hao")],
        overrides={"z1": {"codes": np.zeros((10, 0), dtype=np.int16), "finish": "eos"}},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0

    row = read_jsonl(out / "manifest.jsonl")[0]
    assert row["id"] == "z1" and row["frames"] == 0 and row["finish_reason"] == "eos"
    stored = load_file(out / row["file"])
    assert tuple(stored["codes"].shape) == (10, 0)
    assert tuple(stored["main_logits"].shape) == (1, 1 + HEAD_WIDTH)  # the eos row alone
    assert tuple(stored["hidden"].shape) == (row["rows_prompt"], engine.model.config.text.hidden_size)
    direct = forward_targets(
        engine.model, prompt_for(item("z1", "hao"), engine, Clips(engine)), torch.zeros(10, 0, dtype=torch.long),
        codebooks=False,
    )
    assert torch.equal(stored["main_logits"], direct.main_logits)


def test_a_sample_that_did_not_end_on_eos_is_not_extracted_and_is_recorded_as_an_error(tmp_path, base):
    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("l1", "hao", max_new=6)])  # the budget ends it: length
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1

    assert read_jsonl(out / "manifest.jsonl") == []
    assert not (out / "targets" / "l1.safetensors").exists()
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["l1"] and "length" in errors[0]["error"]


def test_a_result_that_is_not_ok_or_has_no_codes_is_skipped_and_is_not_an_error(tmp_path, base):
    engine, _ = base
    run = write_run(
        tmp_path / "run", engine, [item("e1", "hao", max_new=6), item("e2", "hao", max_new=6)],
        overrides={"e1": {"status": "error", "finish": None, "codes_file": False},
                   "e2": {"codes_file": False}},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    assert read_jsonl(out / "manifest.jsonl") == [] and read_jsonl(out / "errors.jsonl") == []


def test_codes_outside_the_head_width_are_an_error_row_and_do_not_stop_the_run(tmp_path, base):
    engine, _ = base
    run = write_run(
        tmp_path / "run", engine, [item("bad", "hao"), item("a1", "hao")],
        overrides={"bad": {"codes": np.full((10, 3), HEAD_WIDTH + 5, dtype=np.int16)}},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["bad"] and "codes must be in" in errors[0]["error"]


def test_a_request_whose_previous_take_cannot_be_read_is_an_error_row_and_the_rest_still_extract(tmp_path, base):
    engine, _ = base
    missing = (tmp_path / "nowhere" / "gone.npy").as_posix()
    request = item("p-bad", "hao", previous=[{"text": "之前", "codes_path": missing}])
    run = write_run(tmp_path / "run", engine, [request, item("a1", "hao")], overrides={"p-bad": {"codes": np.zeros((10, 2), np.int16)}})
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["p-bad"] and "cannot be read" in errors[0]["error"]


def snapshot(root: Path) -> dict:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_a_rerun_with_nothing_to_extract_writes_nothing_new_and_does_not_load_the_model(tmp_path, base, monkeypatch):
    from teacher import extract_targets

    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    before = snapshot(out)

    calls = []
    real_forward = extract_targets.forward_targets

    def counting_forward(*args, **kwargs):
        calls.append(1)
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(extract_targets, "forward_targets", counting_forward)
    loads = []
    code = main(
        ["--run", str(run), "--out", str(out), "--checkpoint", CHECKPOINT, "--device", "cpu"],
        load_engine=lambda checkpoint, device: loads.append(checkpoint) or engine,
    )
    assert code == 0 and calls == [] and loads == []
    assert snapshot(out) == before


def test_a_run_joined_later_extracts_only_its_new_samples_and_records_itself_as_a_source(tmp_path, base, monkeypatch):
    from teacher import extract_targets

    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    a1_before = (out / "targets" / "a1.safetensors").read_bytes()

    joined = write_run(tmp_path / "joined", engine, [item("a1", "hao"), item("a3", "夜深了，窗外的风慢慢停下来。"), item("a4", "ni hao")])
    calls = []
    real_forward = extract_targets.forward_targets

    def counting_forward(*args, **kwargs):
        calls.append(1)
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(extract_targets, "forward_targets", counting_forward)
    assert extract(joined, out, engine) == 0
    assert len(calls) == 1  # only a4 is new
    ids = [row["id"] for row in read_jsonl(out / "manifest.jsonl")]
    assert ids.count("a1") == 1 and ids.count("a3") == 1
    assert (out / "targets" / "a1.safetensors").read_bytes() == a1_before
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["source_runs"] == [run.resolve().as_posix(), joined.resolve().as_posix()]


def test_a_truncated_target_a_torn_manifest_line_and_a_leftover_temp_file_are_recovered_on_rerun(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    a1_bytes = (out / "targets" / "a1.safetensors").read_bytes()
    a3_rows = [row for row in read_jsonl(out / "manifest.jsonl") if row["id"] == "a3"]

    truncated = out / "targets" / "a3.safetensors"
    truncated.write_bytes(truncated.read_bytes()[:100])  # its size no longer matches the manifest row
    with (out / "manifest.jsonl").open("ab") as manifest:
        manifest.write(b'{"id": "torn", "fi')  # a torn last line, no newline
    leftover = out / "targets" / "a1.safetensors.part-4242"
    leftover.write_bytes(b"half a write")

    assert extract(run, out, engine) == 0
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1", "a3"]  # one row per id
    assert b"torn" not in (out / "manifest.jsonl").read_bytes()
    assert truncated.stat().st_size == a3_rows[0]["bytes"]
    assert (out / "targets" / "a1.safetensors").read_bytes() == a1_bytes
    assert not leftover.exists()


def test_a_device_fault_stops_the_run_with_the_finished_samples_kept_and_a_rerun_completes_the_rest(tmp_path, base, monkeypatch, capsys):
    # the one-sample path (--batch-rows 0): it patches forward_targets, which a batch of two does not call
    from teacher import extract_targets

    engine, run = base
    out = tmp_path / "out"
    real_forward = extract_targets.forward_targets
    calls = []

    def faulty_forward(model, prompt, codes, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("CUDA error: simulated device fault")
        return real_forward(model, prompt, codes, **kwargs)

    monkeypatch.setattr(extract_targets, "forward_targets", faulty_forward)
    assert extract(run, out, engine, "--batch-rows", "0") == 1  # the run stops; the exit code says it did not finish
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    assert read_jsonl(out / "errors.jsonl") == []  # a device fault is not a sample's error
    assert "simulated device fault" in capsys.readouterr().err

    monkeypatch.setattr(extract_targets, "forward_targets", real_forward)
    assert extract(run, out, engine, "--batch-rows", "0") == 0
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1", "a3"]


def test_an_id_stored_from_another_run_with_other_codes_is_refused_and_nothing_changes(tmp_path, base, capsys):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    before = snapshot(out)

    codes = np.load(run / "codes" / "a1.npy")
    other = write_run(
        tmp_path / "other", engine, [item("a1", "hao")],
        overrides={"a1": {"codes": np.roll(codes, 1, axis=1)}},  # valid codes, but not the ones stored
    )
    assert extract(other, out, engine) == 2
    assert snapshot(out) == before
    assert "a1" in capsys.readouterr().err


def written(root: Path) -> dict:
    return snapshot(root) if root.exists() else {}


def copy_with_one_sample_to_extract(base_out: Path, dest: Path) -> Path:
    """A copy of a finished OUT_DIR in which a3 is missing, so that a call has a sample to extract."""
    shutil.copytree(base_out, dest)
    rows = [row for row in read_jsonl(dest / "manifest.jsonl") if row["id"] != "a3"]
    (dest / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (dest / "targets" / "a3.safetensors").unlink()
    return dest


@pytest.mark.parametrize("key", ["teacher", "chunk", "main_ids"])
def test_a_meta_that_names_another_teacher_chunk_or_main_layout_is_refused_and_nothing_changes(tmp_path, base, key):
    engine, run = base
    finished = tmp_path / "finished"
    assert extract(run, finished, engine) == 0
    meta = json.loads((finished / "meta.json").read_text(encoding="utf-8"))
    changed = {
        "teacher": {**meta["teacher"], "checkpoint_revision": "another-revision"},
        "chunk": 1024,
        "main_ids": meta["main_ids"][:-1],
    }[key]
    out = copy_with_one_sample_to_extract(finished, tmp_path / "out")
    (out / "meta.json").write_text(json.dumps({**meta, key: changed}), encoding="utf-8")
    before = snapshot(out)

    assert extract(run, out, engine) == 2
    assert snapshot(out) == before


def test_targets_without_a_meta_file_are_refused_and_nothing_changes(tmp_path, base):
    engine, run = base
    finished = tmp_path / "finished"
    assert extract(run, finished, engine) == 0
    out = copy_with_one_sample_to_extract(finished, tmp_path / "out")
    (out / "meta.json").unlink()
    before = snapshot(out)

    assert extract(run, out, engine) == 2
    assert snapshot(out) == before


def test_a_run_made_by_another_checkpoint_is_refused_and_nothing_is_written(tmp_path, base):
    engine, _ = base
    other = write_run(tmp_path / "other", engine, [item("x1", "hao")], checkpoint="some-other-checkpoint")
    out = tmp_path / "out"

    assert extract(other, out, engine) == 2
    assert written(out) == {}


def test_a_busy_gpu_lock_refuses_before_the_model_loads_and_writes_nothing_and_the_run_is_pinned_to_the_a100(tmp_path, base, monkeypatch):
    from teacher import extract_targets
    from teacher.gpu_lock import A100_UUID, GpuBusyError

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # restored after the test; the run sets it

    def busy(purpose, eta_minutes, **kwargs):
        raise GpuBusyError("GPU lock is held: someone else / 01 / teacher / 2026-11-27 18:00")

    monkeypatch.setattr(extract_targets, "gpu_lock", busy)
    engine, run = base
    out = tmp_path / "out"
    loads = []
    code = main(
        ["--run", str(run), "--out", str(out), "--checkpoint", CHECKPOINT, "--device", "cuda:0"],
        load_engine=lambda checkpoint, device: loads.append(checkpoint) or engine,
    )
    assert code == 2 and loads == []
    assert written(out) == {}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == A100_UUID


def test_on_cuda_the_gpu_lock_spans_the_card_check_the_load_and_the_run(tmp_path, base, monkeypatch):
    from contextlib import contextmanager

    from teacher import extract_targets

    events = []

    @contextmanager
    def recording(purpose, eta_minutes, **kwargs):
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    monkeypatch.setattr(extract_targets, "gpu_lock", recording)
    monkeypatch.setattr(extract_targets, "_assert_one_card_visible", lambda device: events.append("one card"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    engine, run = base
    code = main(
        ["--run", str(run), "--out", str(tmp_path / "out"), "--checkpoint", CHECKPOINT, "--device", "cuda:0"],
        load_engine=lambda checkpoint, device: (events.append("load"), engine)[1],
    )
    assert code == 0
    assert events == ["lock", "one card", "load", "unlock"]


def test_an_out_dir_held_by_another_process_is_refused_and_its_lock_is_left_alone(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.lock").write_bytes(b"pid=1 started=elsewhere\n")

    assert extract(run, out, engine) == 2
    assert snapshot(out) == {"run.lock": b"pid=1 started=elsewhere\n"}


def read_verify(out: Path) -> dict:
    return json.loads((out / "verify.json").read_text(encoding="utf-8"))


def test_verify_passes_on_the_stored_targets_and_writes_verify_json(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine, "--verify", "2") == 0

    report = read_verify(out)
    assert report["passed"] is True and report["reason"] is None
    assert len(report["samples"]) == 2 and report["k"] == 2
    assert report["code0_in_top30"] >= 0.98  # on the true frames the argmax is among the top 30 every time
    assert report["code0_in_top30"] == 1.0
    confident = report["confident_argmax_agreement"]
    assert confident["positions"] > 0 and confident["agreement"] == 1.0
    control = report["control_one_frame_shift"]
    assert control["code0_in_top30"] < 0.9  # the same logits against the frame one later do not line up


def test_verify_fails_on_codes_that_do_not_belong_to_the_frames(tmp_path, base, capsys):
    """Codes that are not the frames the logits were computed from. On this toy model a one-frame shift of
    the true codes stays in the top 30 almost everywhere, so the gate needs unrelated codes to fail; the
    one-frame control and the confident-argmax numbers in verify.json are the other signals."""
    engine, run = base
    codes = np.load(run / "codes" / "a1.npy")
    wrong = np.random.default_rng(5).integers(0, HEAD_WIDTH, size=codes.shape).astype(np.int16)
    assert not np.array_equal(wrong, codes)
    misaligned = write_run(tmp_path / "misaligned", engine, [item("a1", "hao")], overrides={"a1": {"codes": wrong}})
    out = tmp_path / "out"
    assert extract(misaligned, out, engine, "--verify", "1") == 1

    report = read_verify(out)
    assert report["passed"] is False and report["code0_in_top30"] < 0.98
    assert "do not line up" in report["reason"]
    assert "verify failed" in capsys.readouterr().err


def test_verify_alone_on_a_finished_out_dir_loads_no_model_and_takes_no_gpu_lock(tmp_path, base, monkeypatch):
    from teacher import extract_targets

    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    monkeypatch.setattr(extract_targets, "gpu_lock", lambda *a, **k: pytest.fail("the GPU lock was taken"))

    def no_model(checkpoint, device):
        pytest.fail("the model was loaded")

    code = main(
        ["--run", str(run), "--out", str(out), "--checkpoint", CHECKPOINT, "--device", "cuda:0", "--verify", "2"],
        load_engine=no_model,
    )
    assert code == 0
    assert read_verify(out)["passed"] is True


def test_limit_and_ids_file_pick_the_samples_and_an_unknown_id_is_refused(tmp_path, base):
    engine, run = base
    first = tmp_path / "first"
    assert extract(run, first, engine, "--limit", "1") == 0
    assert [row["id"] for row in read_jsonl(first / "manifest.jsonl")] == ["a1"]

    ids = tmp_path / "ids.txt"
    ids.write_text("a3\n", encoding="utf-8")
    named = tmp_path / "named"
    assert extract(run, named, engine, "--ids-file", str(ids)) == 0
    assert [row["id"] for row in read_jsonl(named / "manifest.jsonl")] == ["a3"]

    ids.write_text("a3\nnot-in-the-run\n", encoding="utf-8")
    refused = tmp_path / "refused"
    assert extract(run, refused, engine, "--ids-file", str(ids)) == 2
    assert written(refused) == {}


def test_errors_do_not_repeat_on_a_rerun_and_leave_when_their_sample_is_extracted(tmp_path, base):
    engine, _ = base
    out = tmp_path / "out"
    bad = write_run(
        tmp_path / "bad", engine, [item("bad", "hao"), item("a1", "hao")],
        overrides={"bad": {"codes": np.full((10, 3), HEAD_WIDTH + 5, dtype=np.int16)}},
    )
    assert extract(bad, out, engine) == 1
    assert extract(bad, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "errors.jsonl")] == ["bad"]

    fixed = write_run(tmp_path / "fixed", engine, [item("bad", "hao")])
    assert extract(fixed, out, engine) == 0
    assert read_jsonl(out / "errors.jsonl") == []
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1", "bad"]


def test_an_engine_whose_eos_is_not_column_0_of_the_main_ids_is_refused(tmp_path, base):
    engine, run = base
    odd = make_engine()
    odd.model.config.eos_token_id = 999  # sorted after the band, so main_ids would not start with eos
    out = tmp_path / "out"
    assert extract(run, out, odd) == 2
    assert written(out) == {}


def test_targets_without_a_meta_file_are_refused_even_when_nothing_is_to_extract(tmp_path, base):
    engine, run = base
    finished = tmp_path / "finished"
    assert extract(run, finished, engine) == 0
    (finished / "meta.json").unlink()
    before = snapshot(finished)

    assert extract(run, finished, engine) == 2
    assert snapshot(finished) == before


def test_progress_lines_and_the_closing_summary_report_the_stored_targets(tmp_path, base, monkeypatch, capsys):
    from teacher import extract_targets

    monkeypatch.setattr(extract_targets, "PROGRESS_EVERY", 1)
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0

    err = capsys.readouterr().err
    assert "progress: 1/2 done (1 stored, 0 errors)" in err and "progress: 2/2 done (2 stored, 0 errors)" in err
    assert "n/a (cpu)" in err
    rows = read_jsonl(out / "manifest.jsonl")
    total = sum(row["bytes"] for row in rows)
    assert "done: 2 stored now, 0 already stored, 0 errors, 0 skipped" in err
    assert f"manifest {len(rows)} rows, {total} bytes, {total / len(rows):.0f} bytes per row on average" in err


def test_a_progress_line_comes_every_sixty_seconds_while_the_run_goes(tmp_path, base, monkeypatch, capsys):
    from teacher import extract_targets

    clock = iter(range(0, 10**6, 61))  # each reading of the clock is a minute after the last
    monkeypatch.setattr(extract_targets, "CLOCK", lambda: float(next(clock)))
    engine, run = base
    assert extract(run, tmp_path / "out", engine) == 0
    assert capsys.readouterr().err.count("progress: ") == 2


@pytest.mark.parametrize("flags", [["--verify", "0"], ["--eta-minutes", "0"], ["--device", "cuda:1"], ["--limit", "0"]])
def test_out_of_range_arguments_are_refused_before_anything_is_written(tmp_path, base, flags):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine, *flags) == 2
    assert written(out) == {}


def test_a_directory_without_run_json_is_refused_and_nothing_is_written(tmp_path, base):
    engine, _ = base
    not_a_run = tmp_path / "not-a-run"
    not_a_run.mkdir()
    out = tmp_path / "out"
    assert extract(not_a_run, out, engine) == 2
    assert written(out) == {}


def test_python_m_runs_the_cli_and_a_usage_error_exits_2_with_its_message(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "teacher.extract_targets", "--run", str(tmp_path / "missing"),
         "--out", str(tmp_path / "out"), "--checkpoint", "x", "--device", "cpu", "--verify", "0"],
        cwd=root, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 2
    assert "--verify must be at least 1" in result.stderr


def test_bf16_targets_are_stored_as_bf16_and_verify_reads_them_back(tmp_path):
    """The bf16 fake model does not reach eos within 80 frames, so its run row is written as eos by hand.
    What this checks is the storage dtype and that verify reads the file back, not the ending."""
    from teacher.check_teacher_forced import StandInCodec, build_tiny_model
    from teacher.engine import Engine

    model = build_tiny_model(SEED, HEAD_WIDTH, dtype=torch.bfloat16)
    with torch.no_grad():
        model.backbone.lm_head.weight.mul_(SCALE)
    engine = Engine.from_parts(model, model.tokenizer, StandInCodec(), {"checkpoint": "bf16-fake", "device": "cpu"})
    run = write_run(tmp_path / "run", engine, [item("b1", "hao")], overrides={"b1": {"finish": "eos"}})
    out = tmp_path / "out"
    assert extract(run, out, engine, "--verify", "1") == 0

    stored = load_file(out / "targets" / "b1.safetensors")
    assert stored["hidden"].dtype == torch.bfloat16 and stored["main_logits"].dtype == torch.bfloat16  # nothing converted
    assert read_verify(out)["passed"] is True


def test_the_manifest_rows_have_exactly_the_agreed_fields(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    for row in read_jsonl(out / "manifest.jsonl"):
        assert set(row) == {"id", "file", "rows_prompt", "frames", "finish_reason", "ability", "ref_source", "bytes"}


def test_a_codes_file_that_cannot_be_read_is_an_error_row_and_the_rest_still_extract(tmp_path, base):
    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("c1", "hao"), item("a1", "hao")], overrides={"c1": {"codes": np.zeros((10, 3), np.int16)}})
    (run / "codes" / "c1.npy").write_bytes(b"not a npy file")
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["c1"] and "cannot be read" in errors[0]["error"]


def test_a_stored_target_that_cannot_be_read_is_refused_and_nothing_changes(tmp_path, base):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    target = out / "targets" / "a1.safetensors"
    target.write_bytes(b"\x00" * target.stat().st_size)  # same size as its row, not a safetensors file
    before = snapshot(out)

    assert extract(run, out, engine) == 2
    assert snapshot(out) == before


def test_a_run_made_from_another_checkpoint_revision_is_refused(tmp_path, base):
    engine, _ = base
    ckpt = checkpoint_dir(tmp_path, "rev-new")
    run = write_run(
        tmp_path / "run", engine, [item("a1", "hao")], checkpoint=str(ckpt),
        backend_identity={"checkpoint": str(ckpt), "checkpoint_revision": "rev-old", "fish_speech_commit": None},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine, checkpoint=str(ckpt)) == 2
    assert written(out) == {}


def test_a_run_made_from_the_same_checkpoint_revision_extracts(tmp_path, base):
    engine, _ = base
    ckpt = checkpoint_dir(tmp_path, "rev-1")
    run = write_run(
        tmp_path / "run", engine, [item("a1", "hao")], checkpoint=str(ckpt),
        backend_identity={"checkpoint": str(ckpt), "checkpoint_revision": "rev-1", "fish_speech_commit": None},
    )
    assert extract(run, tmp_path / "out", engine, checkpoint=str(ckpt)) == 0


def test_a_checkpoint_whose_identity_file_cannot_be_read_is_refused(tmp_path, base):
    from teacher.identity import IDENTITY_NAME

    engine, _ = base
    ckpt = checkpoint_dir(tmp_path, None)
    (ckpt / IDENTITY_NAME).write_text("{not json", encoding="utf-8")
    run = write_run(
        tmp_path / "run", engine, [item("a1", "hao")], checkpoint=str(ckpt),
        backend_identity={"checkpoint": str(ckpt), "checkpoint_revision": "rev-1", "fish_speech_commit": None},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine, checkpoint=str(ckpt)) == 2
    assert written(out) == {}


def test_a_zero_byte_codes_file_is_an_error_row_and_the_rest_still_extract(tmp_path, base):
    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("c1", "hao"), item("a1", "hao")])
    (run / "codes" / "c1.npy").write_bytes(b"")  # an empty file: np.load raises EOFError on it
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["c1"] and "cannot be read" in errors[0]["error"]


def test_a_zero_byte_codes_file_of_a_stored_sample_is_a_refusal_that_names_the_sample(tmp_path, base, capsys):
    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("a1", "hao")])
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    (run / "codes" / "a1.npy").write_bytes(b"")
    before = snapshot(out)
    capsys.readouterr()
    assert extract(run, out, engine) == 2
    assert snapshot(out) == before
    assert "'a1'" in capsys.readouterr().err


def test_a_stored_target_that_cannot_be_read_names_its_sample(tmp_path, base, capsys):
    engine, run = base
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0
    target = out / "targets" / "a1.safetensors"
    target.write_bytes(b"\x00" * target.stat().st_size)
    capsys.readouterr()
    assert extract(run, out, engine) == 2
    assert "sample 'a1'" in capsys.readouterr().err


def test_a_device_fault_names_the_sample_the_run_stopped_at(tmp_path, base, monkeypatch, capsys):
    # the one-sample path (--batch-rows 0): it patches forward_targets, which a batch of two does not call
    from teacher import extract_targets

    engine, run = base
    real_forward = extract_targets.forward_targets
    calls = []

    def faulty_forward(model, prompt, codes, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("CUDA error: simulated device fault")
        return real_forward(model, prompt, codes, **kwargs)

    monkeypatch.setattr(extract_targets, "forward_targets", faulty_forward)
    assert extract(run, tmp_path / "out", engine, "--batch-rows", "0") == 1
    assert "stopped at sample 'a3'" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["hidden", "main_logits"])
def test_a_non_finite_target_is_an_error_row_and_is_never_stored(tmp_path, base, monkeypatch, name):
    # the one-sample path (--batch-rows 0): it patches forward_targets, which a batch of two does not call
    from teacher import extract_targets

    engine, run = base
    real_forward = extract_targets.forward_targets
    calls = []

    def poisoned_forward(model, prompt, codes, **kwargs):
        targets = real_forward(model, prompt, codes, **kwargs)
        calls.append(1)
        if len(calls) == 1:  # the first sample (a1) gets a NaN; the next one is left alone
            poisoned = getattr(targets, name).clone()
            poisoned[0, 0] = float("nan")
            setattr(targets, name, poisoned)
        return targets

    monkeypatch.setattr(extract_targets, "forward_targets", poisoned_forward)
    out = tmp_path / "out"
    assert extract(run, out, engine, "--batch-rows", "0") == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a3"]
    assert not (out / "targets" / "a1.safetensors").exists()
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["a1"] and "non-finite" in errors[0]["error"]


def test_p_plus_t_over_the_runs_capacity_is_an_error_row_and_exactly_at_capacity_is_extracted(tmp_path, base):
    engine, base_run = base
    frames = np.load(base_run / "codes" / "a1.npy").shape[1]
    need = prompt_for(item("a1", "hao"), engine, Clips(engine)).shape[0] + frames  # P + T for a1
    over = write_run(tmp_path / "over", engine, [item("a1", "hao")], capacity=need - 1)
    out = tmp_path / "out"
    assert extract(over, out, engine) == 1
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["a1"] and "capacity" in errors[0]["error"]
    assert read_jsonl(out / "manifest.jsonl") == []

    exact = write_run(tmp_path / "exact", engine, [item("a1", "hao")], capacity=need)
    assert extract(exact, tmp_path / "out-exact", engine) == 0


def test_a_run_without_a_capacity_key_has_no_length_check(tmp_path, base):
    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("a1", "hao")], capacity=None)
    assert extract(run, tmp_path / "out", engine) == 0


def test_a_fish_speech_commit_that_differs_from_the_runs_warns_and_still_extracts(tmp_path, base, monkeypatch, capsys):
    engine, _ = base
    original_info = engine.info
    monkeypatch.setattr(engine, "info", lambda: {**original_info(), "fish_speech_commit": "def5678"})
    run = write_run(
        tmp_path / "run", engine, [item("a1", "hao")],
        backend_identity={"checkpoint": CHECKPOINT, "checkpoint_revision": None, "fish_speech_commit": "abc1234"},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0  # a warning, not a refusal
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    err = capsys.readouterr().err
    assert "warning" in err and "abc1234" in err and "def5678" in err


def test_a_matching_fish_speech_commit_gives_no_warning(tmp_path, base, monkeypatch, capsys):
    engine, _ = base
    original_info = engine.info
    monkeypatch.setattr(engine, "info", lambda: {**original_info(), "fish_speech_commit": "abc1234"})
    run = write_run(
        tmp_path / "run", engine, [item("a1", "hao")],
        backend_identity={"checkpoint": CHECKPOINT, "checkpoint_revision": None, "fish_speech_commit": "abc1234"},
    )
    assert extract(run, tmp_path / "out", engine) == 0
    assert "warning" not in capsys.readouterr().err


def test_every_sample_bad_with_verify_exits_1_keeps_the_error_rows_and_the_out_dir(tmp_path, base):
    engine, _ = base
    run = write_run(
        tmp_path / "bad", engine, [item("b1", "hao"), item("b2", "hao")],
        overrides={"b1": {"finish": "length"}, "b2": {"finish": "length"}},
    )
    out = tmp_path / "out"
    assert extract(run, out, engine, "--verify", "1") == 1  # errors recorded: 1, not a refusal
    assert out.is_dir()
    assert [row["id"] for row in read_jsonl(out / "errors.jsonl")] == ["b1", "b2"]


def test_a_verify_that_cannot_run_keeps_the_error_rows_and_exits_1(tmp_path, base, monkeypatch, capsys):
    from teacher import extract_targets

    engine, _ = base
    run = write_run(tmp_path / "run", engine, [item("a1", "hao"), item("b2", "hao")], overrides={"b2": {"finish": "length"}})
    out = tmp_path / "out"

    def broken(out_dir, k):
        raise RuntimeError("verify exploded")

    monkeypatch.setattr(extract_targets, "_verify", broken)
    assert extract(run, out, engine, "--verify", "1") == 1
    assert [row["id"] for row in read_jsonl(out / "errors.jsonl")] == ["b2"]
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    assert "verify exploded" in capsys.readouterr().err


def test_batched_extraction_stores_what_one_at_a_time_stores_and_an_unreadable_sample_is_an_error_row(tmp_path, monkeypatch):
    """--batch-rows puts a1 and a3 (different lengths) in one teacher forward; the sample with unreadable
    codes is an error row that leaves the batch. The stored targets match the --batch-rows 0 run."""
    from teacher import extract_targets

    engine = make_engine()
    run = write_run(
        tmp_path / "run",
        engine,
        [item("a1", "hao"), item("bad", "hao again"), item("a3", "夜深了，窗外的风慢慢停下来。")],
    )
    (run / "codes" / "bad.npy").write_bytes(b"")  # a zero-byte codes file: cannot be read as an array
    batch_sizes = []
    real_batch = extract_targets.forward_targets_batch

    def recording(model, items, **kwargs):
        batch_sizes.append(len(items))
        return real_batch(model, items, **kwargs)

    monkeypatch.setattr(extract_targets, "forward_targets_batch", recording)
    one, batched = tmp_path / "one", tmp_path / "batched"
    assert extract(run, one, engine, "--batch-rows", "0") == 1
    assert batch_sizes == []  # the one-at-a-time run never batches
    assert extract(run, batched, engine, "--batch-rows", "100000", "--verify", "2") == 1
    assert batch_sizes == [2]  # a1 and a3 share one forward

    assert [row["id"] for row in read_jsonl(batched / "manifest.jsonl")] == ["a1", "a3"]
    assert read_jsonl(batched / "manifest.jsonl") == read_jsonl(one / "manifest.jsonl")  # same rows, same file sizes
    assert [row["id"] for row in read_jsonl(batched / "errors.jsonl")] == ["bad"]
    assert read_jsonl(batched / "errors.jsonl") == read_jsonl(one / "errors.jsonl")
    assert read_verify(batched)["passed"] is True
    for sample in ("a1", "a3"):
        expected = load_file(one / "targets" / f"{sample}.safetensors")
        actual = load_file(batched / "targets" / f"{sample}.safetensors")
        assert set(actual) == set(expected)
        assert torch.equal(actual["prompt"], expected["prompt"]) and torch.equal(actual["codes"], expected["codes"])
        torch.testing.assert_close(actual["hidden"], expected["hidden"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual["main_logits"], expected["main_logits"], rtol=1e-5, atol=1e-5)


def test_a_failed_write_on_the_writer_thread_stops_the_batched_run_and_names_its_sample(tmp_path, base, monkeypatch, capsys):
    from teacher import extract_targets

    engine, run = base
    real_store = extract_targets._store

    def failing_store(out, sample, targets):
        if sample.item["id"] == "a3":
            raise OSError("simulated write failure")
        return real_store(out, sample, targets)

    monkeypatch.setattr(extract_targets, "_store", failing_store)
    out = tmp_path / "out"
    assert extract(run, out, engine, "--batch-rows", "100000") == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a1"]
    assert "stopped at sample 'a3': OSError: simulated write failure" in capsys.readouterr().err


@pytest.mark.parametrize("batch_rows", ["1", "100000"])
def test_one_pending_write_at_a_time_still_stores_every_sample(tmp_path, base, monkeypatch, batch_rows):
    """Batches run in order of length, so with one sample per batch the manifest follows that order, not the
    request order; the set of stored samples is what must hold."""
    from teacher import extract_targets

    engine, run = base
    monkeypatch.setattr(extract_targets, "MAX_PENDING_WRITES", 1)
    out = tmp_path / "out"
    assert extract(run, out, engine, "--batch-rows", batch_rows) == 0
    assert sorted(row["id"] for row in read_jsonl(out / "manifest.jsonl")) == ["a1", "a3"]


def test_a_device_fault_in_a_batch_stops_the_run_names_its_samples_and_a_rerun_completes(tmp_path, base, monkeypatch, capsys):
    from teacher import extract_targets

    engine, run = base
    out = tmp_path / "out"
    real_batch = extract_targets.forward_targets_batch

    def faulty_batch(model, items, **kwargs):
        raise RuntimeError("CUDA error: simulated device fault")

    monkeypatch.setattr(extract_targets, "forward_targets_batch", faulty_batch)
    assert extract(run, out, engine) == 1
    err = capsys.readouterr().err
    assert "simulated device fault" in err and "batch of 2: a1, a3" in err
    assert read_jsonl(out / "errors.jsonl") == []  # a device fault is not a sample's error
    monkeypatch.setattr(extract_targets, "forward_targets_batch", real_batch)
    assert extract(run, out, engine) == 0
    assert sorted(row["id"] for row in read_jsonl(out / "manifest.jsonl")) == ["a1", "a3"]


@pytest.mark.parametrize("name", ["hidden", "main_logits"])
def test_a_non_finite_target_in_a_batch_is_that_samples_error_row_only(tmp_path, base, monkeypatch, name):
    from teacher import extract_targets

    engine, run = base
    real_batch = extract_targets.forward_targets_batch

    def poisoned_batch(model, items, **kwargs):
        results = real_batch(model, items, **kwargs)
        poisoned = getattr(results[0], name).clone()  # items are in plan order: a1 first
        poisoned[0, 0] = float("nan")
        setattr(results[0], name, poisoned)
        return results

    monkeypatch.setattr(extract_targets, "forward_targets_batch", poisoned_batch)
    out = tmp_path / "out"
    assert extract(run, out, engine) == 1
    assert [row["id"] for row in read_jsonl(out / "manifest.jsonl")] == ["a3"]
    assert not (out / "targets" / "a1.safetensors").exists()
    errors = read_jsonl(out / "errors.jsonl")
    assert [row["id"] for row in errors] == ["a1"] and "non-finite" in errors[0]["error"]


def test_a_batch_holds_at_most_batch_samples_samples():
    from teacher.extract_targets import _batches, _Prepared

    samples = [
        _Prepared(item={"id": f"s{i}"}, prompt=torch.zeros(4, 11, dtype=torch.long), codes=np.zeros((10, 6), dtype=np.int64), order=i)
        for i in range(10)
    ]
    assert [len(batch) for batch in _batches(samples, 8192)] == [10]
    assert [len(batch) for batch in _batches(samples, 8192, 4)] == [4, 4, 2]
    assert [len(batch) for batch in _batches(samples, 30, 4)] == [3, 3, 3, 1]  # rows bind before samples


@pytest.mark.parametrize("value", ["0", "17"])
def test_batch_samples_outside_1_to_16_is_refused(tmp_path, value, capsys):
    from teacher.extract_targets import main

    code = main(["--run", str(tmp_path / "run"), "--out", str(tmp_path / "out"), "--checkpoint", str(tmp_path), "--batch-samples", value])
    assert code == 2
    assert "--batch-samples" in capsys.readouterr().err


def test_no_main_logits_leaves_them_out_and_the_hidden_recomputes_them(tmp_path, base, monkeypatch):
    from teacher import extract_targets as et
    from teacher.teacher_forced import teacher_main_logits

    engine, run = base
    full, lean = tmp_path / "full", tmp_path / "lean"
    assert extract(run, full, engine) == 0
    weight = engine.model.backbone.lm_head.weight
    monkeypatch.setattr(et, "candidate_lm_head", lambda checkpoint, ids: weight.index_select(0, torch.tensor(ids)).float())
    assert extract(run, lean, engine, "--no-main-logits", "--verify", "2") == 0
    assert read_verify(lean)["passed"] is True and read_verify(lean)["code0_in_top30"] == 1.0
    assert json.loads((lean / "meta.json").read_text(encoding="utf-8"))["main_logits"] == et.MAIN_RECOMPUTE
    for row in read_jsonl(lean / "manifest.jsonl"):
        stored, kept = load_file(full / row["file"]), load_file(lean / row["file"])
        assert set(kept) == {"prompt", "codes", "hidden"}
        assert torch.equal(kept["hidden"], stored["hidden"])
        again = teacher_main_logits(engine.model, kept["hidden"], int(kept["prompt"].shape[0]))
        torch.testing.assert_close(again, stored["main_logits"].float(), rtol=1e-5, atol=1e-5)
    # one OUT_DIR, one format: extracting into it with the other format is refused before anything is written
    with pytest.raises(et.Refusal):
        et._check_meta(engine, full, keep_main=False)
    with pytest.raises(et.Refusal):
        et._check_meta(engine, lean)
    et._check_meta(engine, lean, keep_main=False)


def test_a_separators_run_stores_the_separator_frames_and_column(tmp_path):
    """segments in the result row put the <|audio_separator|> frames back between the audio frames; main_logits get
    the separator column; a rerun confirms the stored codes against the run's (with the separators put back)."""
    from teacher import teacher_forced as tf

    engine = make_engine()  # band 32..95, vocabulary 104: 97 sits after the band, as 252196 does
    lookup = engine.model.tokenizer.token_to_id
    engine.model.tokenizer.token_to_id = lambda token: 97 if token == tf.AUDIO_SEPARATOR else lookup(token)
    audio = (np.arange(50).reshape(10, 5) % 8).astype(np.int16)
    run = write_run(tmp_path / "run", engine, [item("d1", "hao")], overrides={"d1": {"codes": audio}})
    RunDir(run).append_result({"id": "d1", "status": "ok", "finish_reason": "eos", "segments": [2, 3], "separators": 1,
                               "error_kind": None, "attempts": 1, "error": None})
    out = tmp_path / "out"
    assert extract(run, out, engine) == 0  # no --verify: these codes are not the tiny teacher's own predictions
    stored = load_file(out / "targets" / "d1.safetensors")
    assert stored["codes"].tolist() == tf.with_separators(torch.as_tensor(audio), [2, 3]).tolist()
    assert stored["main_logits"].shape == (6 + 1, 1 + HEAD_WIDTH + 1)
    assert json.loads((out / "meta.json").read_text(encoding="utf-8"))["main_ids"][-1] == 97
    assert extract(run, out, engine) == 0  # nothing to redo, and no refusal over the codes

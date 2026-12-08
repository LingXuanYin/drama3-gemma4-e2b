"""The eval04 test set through the request builder's CLI: multi-speaker and continuation editing in halves, on the
eval split, with the train planner's rules (role floor, topic filter, two speakers at most in the short bucket),
and Chinese prompts only where the acoustic screen (datagen/tools/screen_zh_refs.py) passed them.

Everything runs under tmp_path on a synthetic pool; nothing reads the D: drive.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLI = HERE.parent / "build_requests.py"
TOOL = HERE.parent / "tools" / "screen_zh_refs.py"

from build_fixtures import _cn, make_genshin_pool, synthetic_pool, wav  # noqa: E402

import corpus  # noqa: E402
import topicfilter  # noqa: E402

ZH_IDS = [f"zh-100{i:04d}-000001" for i in range(6)]  # make_seed_tts names prompt i 100{i:04d}-000001


def cli(*args, hash_seed="0", timeout=300):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONHASHSEED=hash_seed)
    return subprocess.run([sys.executable, str(CLI), *map(str, args)], env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=timeout)


def make_seed_tts(root: Path, prompts: int = 6) -> Path:
    zh = root / "zh"
    (zh / "prompt-wavs").mkdir(parents=True)
    rows = []
    for i in range(prompts):
        rel = f"prompt-wavs/100{i:04d}-000001.wav"
        (zh / rel).write_bytes(wav(2.0))
        rows.append(f"u{i}|中文提示{i}。|{rel}|这是测试集里的一句话{i}。")
    (zh / "meta.lst").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (zh / "hardcase.lst").write_text("h0|提示。|prompt-wavs/100000-000001.wav|这是困难集里的一句话。\n", encoding="utf-8")
    (zh / "non_para_reconstruct_meta.lst").write_text(
        "n0|提示。|prompt-wavs/100000-000001.wav|这是非并行集里的一句话。|wavs/n0.wav\n", encoding="utf-8")
    return root


@pytest.fixture
def setup(tmp_path):
    pool_path = tmp_path / "pool.jsonl"
    corpus.write_pool(pool_path, corpus.Pool(records=synthetic_pool()))
    return {"pool": pool_path, "ref_pool": make_genshin_pool(tmp_path),
            "seed": make_seed_tts(tmp_path / "seed-tts-eval"), "root": tmp_path}


def screen_of(setup, *, bad=(), only=None) -> Path:
    """The screen the tool writes for the zh prompts (all of them unless only says otherwise). The ids in bad
    score a noise SNR far below its hard line."""
    rows = []
    for ref_id in ZH_IDS if only is None else only:
        row = {"ref_id": ref_id, "audio_path": f"/fake/{ref_id}.wav", "duration_s": 2.0, "c50_mean_db": 40.0,
               "c50_min_db": 39.0, "snr_db": 5.0 if ref_id in bad else 35.0, "dnsmos_bak": 3.9,
               "dnsmos_sig": 3.5, "dnsmos_ovrl": 3.2, "speech_s": 1.8}
        rows.append(json.dumps(row))
    scores = setup["root"] / "zh-scores.jsonl"
    scores.write_text("".join(line + "\n" for line in rows), encoding="utf-8")
    out = setup["root"] / "zh_refs_excluded.json"
    proc = subprocess.run([sys.executable, str(TOOL), "--scores", str(scores), "--out", str(out)],
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert proc.returncode == 0, proc.stderr
    return out


def plan_args(setup, out, *extra, config="eval04", total=40, screen=None):
    args = ["plan", "--config", config, "--total", total, "--seed", 1, "--out", out,
            "--pool", setup["pool"], "--ref-pool", setup["ref_pool"], "--seed-tts-root", setup["seed"]]
    if screen is not None:
        args += ["--zh-screen", screen]
    return [*args, *extra]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_eval04_plans_multi_speaker_and_continuation_editing_in_halves(setup):
    out = setup["root"] / "eval04"
    proc = cli(*plan_args(setup, out, screen=screen_of(setup)))
    assert proc.returncode == 0, proc.stderr
    items = jsonl(out / "plan.jsonl")
    assert len(items) == 40
    assert Counter(item["ability"] for item in items) == {"multi_speaker": 20, "continuation_edit": 20}
    assert Counter(item["length_bucket"] for item in items) == {"le20": 16, "21-60": 16, "gt60": 8}
    assert {item["ref_source"] for item in items} == {"zh"}
    multi = [item for item in items if item["ability"] == "multi_speaker"]
    assert {item["speakers"] for item in multi} == {2}  # three or more referenced voices are out of scope (spec 38)
    assert all(item["speakers"] == 2 for item in multi if item["length_bucket"] == "le20")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "eval04" and manifest["split"] == "eval"


def test_eval04_references_come_only_from_the_prompts_that_passed_the_screen(setup):
    bad = ZH_IDS[:2]
    out = setup["root"] / "eval04"
    proc = cli(*plan_args(setup, out, screen=screen_of(setup, bad=bad)))
    assert proc.returncode == 0, proc.stderr
    used = {ref["ref_id"] for item in jsonl(out / "plan.jsonl") for ref in item["refs"]}
    assert used and used <= set(ZH_IDS) - set(bad)


def test_eval04_refuses_without_the_screen_file(setup):
    out = setup["root"] / "eval04"
    proc = cli(*plan_args(setup, out, screen=setup["root"] / "missing.json"))
    assert proc.returncode == 2
    assert "missing.json" in proc.stderr and "screen" in proc.stderr
    assert not (out / "plan.jsonl").exists()


@pytest.mark.parametrize("text", ["[1, 2]", '{"passed": ["zh-a"]}'])
def test_eval04_refuses_a_malformed_screen_file(setup, text):
    screen = setup["root"] / "malformed.json"  # not an object, or no excluded list
    screen.write_text(text, encoding="utf-8")
    out = setup["root"] / "eval04"
    proc = cli(*plan_args(setup, out, screen=screen))
    assert proc.returncode == 2, proc.stderr
    assert "not a zh reference screen" in proc.stderr
    assert not (out / "plan.jsonl").exists()


def test_eval04_refuses_a_pool_reference_the_screen_never_reached(setup):
    out = setup["root"] / "eval04"
    proc = cli(*plan_args(setup, out, screen=screen_of(setup, only=ZH_IDS[:5])))
    assert proc.returncode == 2
    assert "no acoustic screen result" in proc.stderr
    assert not (out / "plan.jsonl").exists()


def test_the_manifest_and_refs_report_say_which_screen_was_used(setup):
    screen = screen_of(setup, bad=ZH_IDS[:1])
    out = setup["root"] / "eval04"
    assert cli(*plan_args(setup, out, screen=screen)).returncode == 0
    expected = {"path": screen.as_posix(), "sha256": corpus.file_sha256(screen), "kept": 5, "dropped": 1}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"]["zh_screen"] == expected
    refs = json.loads((out / "refs_report.json").read_text(encoding="utf-8"))
    assert refs["zh"]["usable"] == 5 and refs["zh"]["screen"] == expected


def test_eval04_rewrite_tasks_carry_the_train_addendum_and_the_role_floor(setup):
    out = setup["root"] / "eval04"
    assert cli(*plan_args(setup, out, screen=screen_of(setup))).returncode == 0
    tasks = jsonl(out / "rewrite_tasks.jsonl")
    assert len(tasks) == 40  # every multi-speaker and continuation item needs a rewrite
    assert {t["instructions"] for t in tasks} == {"datagen/REWRITE_INSTRUCTIONS_TRAIN.md"}
    assert all(t["topic_filter"] is True for t in tasks)
    multi = [t for t in tasks if t["type"] == "multi_speaker"]
    assert len(multi) == 20 and all(t["constraints"]["min_role_chars"] == 7 for t in multi)
    assert all(t["constraints"]["speakers"] <= 2 for t in multi if t["length_bucket"] == "le20")


def test_eval04_each_role_has_seven_characters_of_source_text(setup):
    out = setup["root"] / "eval04"
    assert cli(*plan_args(setup, out, screen=screen_of(setup))).returncode == 0
    for item in jsonl(out / "plan.jsonl"):
        if item["ability"] != "multi_speaker":
            continue
        chars = corpus.count_chars(item["source"]["text"])
        assert chars >= (12 if item["length_bucket"] == "le20" else 7 * item["speakers"]), item["id"]


def test_eval04_sources_leave_out_politics_sex_and_violence(setup):
    flagged = [f"习近平主持第{_cn(i)}次会议，讨论工作。" for i in range(150)]
    records = synthetic_pool() + corpus.build_pool(
        cv_lines=flagged, wiki_paragraphs=[], excluded=set(), shares=corpus.DEFAULT_SHARES).records
    # without flagged eval-split records the check below would pass for nothing
    assert any(r["split"] == "eval" and topicfilter.is_flagged(r["text"]) for r in records)
    corpus.write_pool(setup["pool"], corpus.Pool(records=records))
    out = setup["root"] / "eval04"
    assert cli(*plan_args(setup, out, screen=screen_of(setup))).returncode == 0
    sources = [item["source"]["text"] for item in jsonl(out / "plan.jsonl")]
    assert sources and not any(topicfilter.is_flagged(text) for text in sources)


def _speaker_lines(task) -> str:
    """A rewrite that keeps every character of the source: k contiguous pieces, each a whole line."""
    src = task["source_text"]
    k = task["constraints"]["speakers"]
    n = len(src)
    cuts = [round(i * n / k) for i in range(k + 1)]
    lines = []
    for i in range(k):
        piece = src[cuts[i]:cuts[i + 1]]
        if piece.endswith("，"):
            piece = piece[:-1] + "。"
        elif piece[-1] not in "。！？":
            piece += "。"
        lines.append(f"<|speaker:{i}|> {piece}")
    return " ".join(lines)


def _edit(task) -> str:
    src = task["source_text"]
    return ("好" if src[0] != "好" else "对") + src[1:]


def test_eval04_applies_speaker_tagged_rows_with_distinct_voices(setup):
    out = setup["root"] / "eval04"
    assert cli(*plan_args(setup, out, screen=screen_of(setup))).returncode == 0
    tasks = jsonl(out / "rewrite_tasks.jsonl")
    rewrites = [{"task_id": t["task_id"], "text": _speaker_lines(t) if t["type"] == "multi_speaker" else _edit(t)}
                for t in tasks]
    (out / "rewrites.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rewrites),
                                        encoding="utf-8")
    proc = cli("apply", "--out", out, "--rewrites", out / "rewrites.jsonl")
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "apply_report.json").read_text(encoding="utf-8"))
    assert report["rejected"] == {} and report["missing"] == 0, report

    rows = jsonl(out / "requests.jsonl")
    multi_rows = [r for r in rows if r["meta"]["ability"] == "multi_speaker"]
    assert len(multi_rows) == 20
    for row in multi_rows:
        k = len(row["references"])
        assert [ref["text"].split(" ", 1)[0] for ref in row["references"]] == [f"<|speaker:{n}|>" for n in range(k)]
        assert len(set(row["meta"]["ref_ids"])) == k, row["id"]  # each role has its own prompt
        assert all(f"<|speaker:{n}|> " in row["text"] for n in range(k)), row["id"]
    stage_one = [r for r in rows if r["meta"].get("stage") == 1]
    assert len(stage_one) == 20 and all(r["id"].endswith("-s1") for r in stage_one)


def test_eval04_plan_is_byte_identical_across_processes(setup):
    screen = screen_of(setup)
    first, second = setup["root"] / "a", setup["root"] / "b"
    assert cli(*plan_args(setup, first, screen=screen), hash_seed="1").returncode == 0
    assert cli(*plan_args(setup, second, screen=screen), hash_seed="2").returncode == 0
    for name in ["plan.jsonl", "requests.jsonl", "rewrite_tasks.jsonl", "manifest.json", "refs_report.json",
                 "paired-ids.txt"]:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_the_stats_plan_does_not_read_the_screen(setup):
    out = setup["root"] / "stats"
    proc = cli(*plan_args(setup, out, config="stats", total=40, screen=setup["root"] / "missing.json"))
    assert proc.returncode == 0, proc.stderr

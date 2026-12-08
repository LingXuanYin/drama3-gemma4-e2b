"""Tests for datagen/tools/embed_ref_pool.py and datagen/redraw_refs.py, through their command-line entry points
(main(argv)) on a small reference pool written under tmp_path, with hand-made embeddings.

Nothing here loads the speaker model or reads the D: drive. The speaker model is replaced by FakeEmbedder.
"""

import hashlib
import io
import json
import math
import subprocess
import sys
import wave
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
DATAGEN = HERE.parent
sys.path.insert(0, str(DATAGEN))
sys.path.insert(0, str(DATAGEN.parent / "eval"))
sys.path.insert(0, str(DATAGEN / "tools"))
sys.path.insert(0, str(DATAGEN.parent))  # the repo root: teacher.rounds holds the retry rule the tool has to follow

import embed_ref_pool  # noqa: E402
import redraw_refs  # noqa: E402
from d3eval.datasets import load_request_file  # noqa: E402
from d3eval.speaker.embedder import SpeakerUnavailable, UnavailableEmbedder  # noqa: E402
from d3eval.tts import SAMPLING_PRESETS  # noqa: E402
from plan import ability_meta, dialogue_row, make_request_row  # noqa: E402
from refs import load_genshin_refs  # noqa: E402
from teacher import rounds  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav_bytes(code: int, seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    """A mono 16-bit wav whose every sample is `code`, so the audio itself says which clip it is."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(np.full(int(seconds * sample_rate), code, dtype="<i2").tobytes())
    return buf.getvalue()


def write_pool(root: Path, clips) -> Path:
    """A pool-v1 folder under root. clips are (file, speaker, text, seconds); clip i is wav code i + 1."""
    pool_dir = root / "genshin" / "pool-v1"
    (pool_dir / "audio").mkdir(parents=True)
    lines = []
    for i, (file, speaker, text, seconds) in enumerate(clips):
        (pool_dir / "audio" / file).write_bytes(wav_bytes(i + 1))
        lines.append(json.dumps({"file": file, "speaker": speaker, "text": text, "dur": seconds},
                                ensure_ascii=False))
    pool = pool_dir / "pool.jsonl"
    pool.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pool


def vec(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    return np.array([math.cos(radians), math.sin(radians)], dtype=np.float32)


class FakeEmbedder:
    """Stands in for the speaker model. The wav code of a clip picks its direction, in degrees, from `degrees`."""

    fingerprint = "fake-ecapa"

    def __init__(self, degrees, *, fail=None):
        self.degrees = degrees
        self.fail = fail

    def embed(self, x, sr):
        if self.fail is not None:
            raise self.fail
        code = int(round(float(x[0]) * 32768))
        return vec(self.degrees[code - 1])


EMBED_CLIPS = [  # file, character, transcript, seconds; wav code = position + 1
    ("Alice_0001.wav", "Alice", "你好，旅行者，今天天气真好。", 3.0),
    ("Alice_0002.wav", "Alice", "今天的风很舒服，我们去看海。", 3.0),
    ("Bob_0001.wav", "Bob", "这里真安静，我们走吧。", 3.0),
    ("Carol_0001.wav", "Carol", "欢迎回来，一起出发吧。", 3.0),
]
EMBED_DEGREES = [0, 10, 60, 120]  # by wav code


def run_embed(monkeypatch, embedder_factory, pool, out, *extra):
    monkeypatch.setattr(embed_ref_pool, "open_embedder", embedder_factory)
    return embed_ref_pool.main(["--ref-pool", str(pool), "--out", str(out), *extra])


def test_writes_one_embedding_per_ref_and_a_meta_file(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, EMBED_CLIPS)
    out = tmp_path / "embeddings"
    code = run_embed(monkeypatch, lambda **_: FakeEmbedder(EMBED_DEGREES), pool, out)
    assert code == 0

    with np.load(out / "embeddings.npz", allow_pickle=False) as data:
        ids = [str(i) for i in data["ref_ids"]]
        vectors = data["embeddings"]
    assert ids == ["genshin-Alice_0001", "genshin-Alice_0002", "genshin-Bob_0001", "genshin-Carol_0001"]
    assert np.allclose(vectors, np.stack([vec(d) for d in EMBED_DEGREES]), atol=1e-6)

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["pool"] == pool.resolve().as_posix()
    assert meta["pool_sha256"] == sha256(pool)
    assert meta["fingerprint"] == "fake-ecapa"
    assert meta["count"] == 4
    assert meta["pairs"] == 5


def test_threshold_is_the_median_similarity_of_pairs_from_different_characters(tmp_path, monkeypatch):
    # Cross-character pairs, worked by hand from the directions: 0 vs 60 deg 0.5, 0 vs 120 -0.5,
    # 10 vs 60 deg cos 50 = 0.6428, 10 vs 120 cos 110 = -0.3420, 60 vs 120 0.5. The two Alice clips are one
    # character, so their pair is not counted. Sorted: -0.5, -0.3420, 0.5, 0.5, 0.6428; the median is 0.5.
    pool = write_pool(tmp_path, EMBED_CLIPS)
    out = tmp_path / "embeddings"
    assert run_embed(monkeypatch, lambda **_: FakeEmbedder(EMBED_DEGREES), pool, out) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["threshold"] == pytest.approx(0.5, abs=1e-6)


def test_an_embedder_that_cannot_open_exits_5_and_writes_nothing(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, EMBED_CLIPS)
    out = tmp_path / "embeddings"
    assert run_embed(monkeypatch, lambda **_: UnavailableEmbedder("weights missing"), pool, out) == 5
    assert not out.exists()


def test_an_embedder_that_fails_on_a_clip_exits_5_and_writes_nothing(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, EMBED_CLIPS)
    out = tmp_path / "embeddings"
    failing = FakeEmbedder(EMBED_DEGREES, fail=SpeakerUnavailable("cuda out of memory"))
    assert run_embed(monkeypatch, lambda **_: failing, pool, out) == 5
    assert not out.exists()


def test_a_pool_with_one_character_has_no_pair_so_nothing_is_written(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, EMBED_CLIPS[:2])  # two clips, both Alice
    out = tmp_path / "embeddings"
    assert run_embed(monkeypatch, lambda **_: FakeEmbedder([0, 10]), pool, out) == 1
    assert not out.exists()


def test_device_and_threads_are_handed_to_open_embedder(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, EMBED_CLIPS)
    seen = {}

    def fake_open(**kwargs):
        seen.update(kwargs)
        return FakeEmbedder(EMBED_DEGREES)

    code = run_embed(monkeypatch, fake_open, pool, tmp_path / "embeddings", "--device", "cuda", "--threads", "3")
    assert code == 0
    assert seen == {"device": "cuda", "threads": 3}


# ---- redraw_refs.py ----------------------------------------------------------------------------------

CHAR_DEGREES = {"Alice": 0, "Bob": 10, "Carol": 120, "Dan": 130, "Eve": 240, "Fay": 250}
# Characters 10 degrees apart are one cluster: cosine 0.985, over the threshold. Characters in different clusters
# are at least 110 degrees apart: cosine -0.342 or lower, under it. So a group is fine exactly when no two of its
# characters share a cluster.
CLUSTER = {"Alice": "X", "Bob": "X", "Carol": "Y", "Dan": "Y", "Eve": "Z", "Fay": "Z"}
THRESHOLD = 0.5
REDRAW_CLIPS = [(f"{c}_{k:04d}.wav", c, f"{c}的台词{k}号，今天天气很好。", 3.0)
                for c in CHAR_DEGREES for k in (1, 2)]
MOVED = {"ref_ids", "ref_speakers", "speakers", "tried_ref_sets", "ref_redraw_round"}
PLAN = SimpleNamespace(dataset="datagen-stats", config=SimpleNamespace(split="stats"))


def write_embeddings(directory: Path, pool: Path, refs, *, threshold: float = THRESHOLD, degrees=None,
                     skip=()) -> None:
    """Hand-made embeddings in the shape embed_ref_pool.py writes: the direction of each character's voice."""
    directory.mkdir(parents=True, exist_ok=True)
    degrees = CHAR_DEGREES if degrees is None else degrees
    kept = [ref for ref in refs if ref.ref_id not in skip]
    vectors = np.stack([vec(degrees[ref.speaker]) for ref in kept])
    with open(directory / "embeddings.npz", "wb") as f:
        np.savez(f, ref_ids=np.array([ref.ref_id for ref in kept]), embeddings=vectors)
    meta = {"pool": pool.resolve().as_posix(), "pool_sha256": sha256(pool), "fingerprint": "fake-ecapa",
            "count": len(refs), "threshold": threshold, "pairs": 0}
    (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


class World:
    def __init__(self, root: Path):
        self.pool = write_pool(root, REDRAW_CLIPS)
        self.refs, _ = load_genshin_refs(self.pool)
        self.by_id = {ref.ref_id: ref for ref in self.refs}
        self.embeddings = root / "embeddings"
        write_embeddings(self.embeddings, self.pool, self.refs)

    def ref(self, ref_id):
        return self.by_id[ref_id]


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def multi_row(rid, refs, *, speakers=None, canonical=None):
    """A multi-role row as plan.dialogue_row writes it: the writer behind the plan's dialogue items."""
    n = len(refs) if speakers is None else speakers
    segments = [{"speaker": i, "text": f"第{i}句。"} for i in range(n)]
    item = {
        "id": rid, "ability": "multi_speaker", "ref_source": "genshin", "length_bucket": "short",
        "source": {"source": "cv", "kind": "line", "text": "原文一句。"},
        "speakers": n,
        "refs": [asdict(ref) for ref in refs],
        "dialogue": {"segments": segments,
                     "canonical": canonical or " ".join(f"<|speaker:{s['speaker']}|> {s['text']}" for s in segments)},
    }
    return dialogue_row(PLAN, item)


def write_requests(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))
    return path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]


def run_redraw(world, requests, *extra, seed=1):
    return redraw_refs.main(["--requests", str(requests), "--ref-pool", str(world.pool),
                             "--embeddings", str(world.embeddings), "--seed", str(seed), *extra])


def test_a_group_with_a_collapsed_pair_becomes_a_group_with_no_collapsed_pair(world, tmp_path):
    original = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Bob_0001")])  # one cluster
    requests = write_requests(tmp_path / "requests.jsonl", [original])

    assert run_redraw(world, requests) == 0

    (row,) = read_rows(requests)
    new_ids = row["meta"]["ref_ids"]
    assert len(new_ids) == 2
    assert len({CLUSTER[world.ref(i).speaker] for i in new_ids}) == 2  # two clusters: the pair is no longer collapsed
    assert row["meta"]["tried_ref_sets"] == [["genshin-Alice_0001", "genshin-Bob_0001"]]
    assert row["meta"]["ref_speakers"] == [world.ref(i).speaker for i in new_ids]
    assert row["meta"]["speakers"] == [{"speaker": n, "ref_id": i} for n, i in enumerate(new_ids)]
    assert row["references"] == [
        {"audio_path": Path(world.ref(i).audio_path).as_posix(), "text": f"<|speaker:{n}|> {world.ref(i).text}"}
        for n, i in enumerate(new_ids)
    ]
    assert row["id"] == "ms-1" and row["text"] == original["text"]
    assert row["sampling"] == original["sampling"] and row["previous_takes"] == original["previous_takes"]
    assert {k: v for k, v in row["meta"].items() if k not in MOVED} == \
        {k: v for k, v in original["meta"].items() if k not in MOVED}


def plain_row(rid, ability, text, ref, *, request_id=None, **extra):
    """A row with one reference and no role tags (point tag, continuation stage 1), built by the plan's own helpers."""
    item = {"id": rid, "ability": ability, "ref_source": "genshin", "length_bucket": "short",
            "source": {"source": "cv", "kind": "line", "text": text}, "refs": [asdict(ref)]}
    meta = ability_meta(PLAN, item, cer_text=text, **extra)
    return make_request_row(request_id or rid, text, [asdict(ref)], meta)


def test_a_file_with_nothing_collapsed_comes_back_byte_for_byte(world, tmp_path):
    rows = [
        multi_row("fine", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),  # two clusters
        multi_row("one-role", [world.ref("genshin-Bob_0001")], speakers=1),
        multi_row("no-refs", [], speakers=2),
        plain_row("tag", "point_tag", "我们去[laughs]公园吧。", world.ref("genshin-Dan_0001")),
        plain_row("cont", "continuation_edit", "明天早上七点出发。", world.ref("genshin-Eve_0001"),
                  stage=1, request_id="cont-s1"),
        multi_row("odd", [world.ref("genshin-Fay_0001")], speakers=1,
                  canonical="<|speaker:0|> 第一行" + chr(0x2028) + "第二行" + chr(0x85) + "第三行。"),  # raw separators: U+2028 and U+0085
    ]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    before = requests.read_bytes()

    assert run_redraw(world, requests) == 0

    assert requests.read_bytes() == before


def test_only_the_collapsed_row_changes_and_every_other_line_keeps_its_bytes(world, tmp_path):
    rows = [
        multi_row("fine", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
        multi_row("collapsed", [world.ref("genshin-Alice_0002"), world.ref("genshin-Bob_0002")]),
        plain_row("tag", "point_tag", "我们去[laughs]公园吧。", world.ref("genshin-Dan_0001")),
    ]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    before = requests.read_bytes().split(b"\n")

    assert run_redraw(world, requests) == 0

    after = requests.read_bytes().split(b"\n")
    assert len(after) == len(before)
    assert after[0] == before[0] and after[2] == before[2] and after[3] == before[3]
    assert after[1] != before[1]


def test_a_second_first_round_changes_nothing(world, tmp_path):
    rows = [
        multi_row("collapsed", [world.ref("genshin-Alice_0001"), world.ref("genshin-Bob_0001")]),
        multi_row("fine", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
    ]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    assert run_redraw(world, requests) == 0
    once = requests.read_bytes()

    assert run_redraw(world, requests) == 0

    assert requests.read_bytes() == once


def test_the_summary_line_counts_the_rows_it_saw_and_the_one_it_redrew(world, tmp_path, capsys):
    rows = [
        multi_row("collapsed", [world.ref("genshin-Alice_0001"), world.ref("genshin-Bob_0001")]),
        multi_row("fine", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
        multi_row("one-role", [world.ref("genshin-Dan_0001")], speakers=1),
        multi_row("no-refs", [], speakers=2),
        plain_row("tag", "point_tag", "我们去[laughs]公园吧。", world.ref("genshin-Eve_0001")),
    ]
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    capsys.readouterr()

    assert run_redraw(world, requests) == 0

    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary == {"rows": 5, "multi_ref_rows": 2, "redrawn": 1, "speaker_mix_without_refs": None,
                       "threshold": 0.5}


def test_the_writer_rebuilds_the_row_plan_dialogue_row_writes_from_the_same_references(world):
    group = [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]
    other = [world.ref("genshin-Dan_0002"), world.ref("genshin-Fay_0002")]
    original = multi_row("ms-2", group)
    rebuilt = redraw_refs.with_refs(multi_row("ms-2", other), group)

    assert rebuilt == original
    assert json.dumps(rebuilt, ensure_ascii=False) == json.dumps(original, ensure_ascii=False)


def test_a_rows_new_group_does_not_depend_on_the_other_rows_in_the_file(world, tmp_path):
    rows = [
        multi_row("ms-a", [world.ref("genshin-Alice_0001"), world.ref("genshin-Bob_0001")]),
        multi_row("ms-b", [world.ref("genshin-Alice_0002"), world.ref("genshin-Bob_0002")]),
        multi_row("ms-c", [world.ref("genshin-Carol_0001"), world.ref("genshin-Dan_0001")]),
    ]
    forward = write_requests(tmp_path / "forward.jsonl", rows)
    backward = write_requests(tmp_path / "backward.jsonl", list(reversed(rows)))
    assert run_redraw(world, forward) == 0
    assert run_redraw(world, backward) == 0

    by_id_forward = {row["id"]: row for row in read_rows(forward)}
    by_id_backward = {row["id"]: row for row in read_rows(backward)}
    assert by_id_forward == by_id_backward


REF_ALICE, REF_BOB = "genshin-Alice_0001", "genshin-Bob_0001"  # one cluster


def collapsed_row(world, rid="ms-1"):
    return multi_row(rid, [world.ref(REF_ALICE), world.ref(REF_BOB)])


def dir_names(path: Path):
    return sorted(p.name for p in path.iterdir())


def test_embeddings_made_from_another_pool_stop_the_run_and_change_nothing(world, tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [collapsed_row(world)])
    before, names = requests.read_bytes(), dir_names(tmp_path)
    world.pool.write_bytes(world.pool.read_bytes() + b"\n")  # same clips, different file: a new sha256

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before and dir_names(tmp_path) == names


def test_a_pool_reference_without_an_embedding_stops_the_run(world, tmp_path, capsys):
    write_embeddings(world.embeddings, world.pool, world.refs, skip={"genshin-Fay_0002"})
    requests = write_requests(tmp_path / "requests.jsonl", [collapsed_row(world)])
    before = requests.read_bytes()

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before
    assert "genshin-Fay_0002" in capsys.readouterr().err


def test_a_collapsed_row_with_no_group_under_the_threshold_stops_the_run(world, tmp_path, capsys):
    write_embeddings(world.embeddings, world.pool, world.refs, degrees={c: 0 for c in CHAR_DEGREES})  # all one voice
    requests = write_requests(tmp_path / "requests.jsonl", [collapsed_row(world)])
    before, names = requests.read_bytes(), dir_names(tmp_path)

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before and dir_names(tmp_path) == names
    assert "ms-1" in capsys.readouterr().err


def test_a_row_naming_a_reference_outside_the_pool_stops_the_run(world, tmp_path, capsys):
    row = collapsed_row(world)
    row["meta"]["ref_ids"][1] = "zh-10002287-00000094"  # a Seed-TTS zh prompt, not in the genshin pool
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    before = requests.read_bytes()

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before
    assert "zh-10002287-00000094" in capsys.readouterr().err


def test_a_line_that_is_not_json_stops_the_run(world, tmp_path):
    good = write_requests(tmp_path / "good.jsonl", [collapsed_row(world)]).read_bytes()
    requests = tmp_path / "requests.jsonl"
    requests.write_bytes(good + b"{not json\n")
    before = requests.read_bytes()

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before


def test_out_writes_a_new_file_and_leaves_the_input_alone(world, tmp_path):
    requests = write_requests(tmp_path / "in" / "requests.jsonl", [collapsed_row(world)])
    before = requests.read_bytes()
    out = tmp_path / "elsewhere" / "requests.jsonl"

    assert run_redraw(world, requests, "--out", str(out)) == 0

    assert requests.read_bytes() == before
    (row,) = read_rows(out)
    assert row["meta"]["tried_ref_sets"] == [[REF_ALICE, REF_BOB]]


def write_badcase(run_dir: Path, records) -> Path:
    scores = run_dir / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    (scores / "badcase.jsonl").write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))
    return run_dir


def badcase_record(rid, *labels):
    return {"id": rid, "status": "analyzed", "excluded": bool(labels), "labels": [
        {"name": name, "tier": "soft"} for name in labels]}


def speaker_mix(rid):
    return badcase_record(rid, "speaker_mix")


def write_round(run_dir: Path, rows, records, results=()) -> Path:
    """A round directory as rounds.py reads it: its requests, its last badcase lines and, if given, its results."""
    write_requests(run_dir / "requests.jsonl", rows)
    write_badcase(run_dir, records)
    if results:
        write_requests(run_dir / "results.jsonl", results)
    return run_dir


def run_retry(world, requests, run_dir, *, seed=1):
    return run_redraw(world, requests, "--mixed-from", str(run_dir), seed=seed)


def rounds_of(*run_dirs):
    """The runs as teacher/rounds.py loads them, in round order: the first one is round 1."""
    return [rounds._load_round(number, str(path)) for number, path in enumerate(run_dirs, start=1)]


def rounds_retry_set(*run_dirs, max_takes=6):
    return set(rounds._retry_ids(rounds_of(*run_dirs), max_takes))


def rounds_next_rows(*run_dirs, max_takes=6):
    rows, _stats = rounds._plan_next(rounds_of(*run_dirs), max_takes)
    return rows


def test_a_speaker_mix_row_gets_a_group_of_characters_it_has_not_tried(world, tmp_path):
    # Alice and Carol are two clusters, so the group is fine, but the row has been speaker_mix anyway and must be
    # redrawn. It tried Bob with Eve before, so only Dan and Fay are free, and they are in two clusters.
    row = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    row["meta"]["tried_ref_sets"] = [["genshin-Bob_0001", "genshin-Eve_0001"]]
    run_dir = write_round(tmp_path / "round2", [row], [speaker_mix("ms-1")])
    requests = write_requests(tmp_path / "requests.jsonl", [row])

    assert run_retry(world, requests, run_dir) == 0

    (out,) = read_rows(requests)
    assert sorted(world.ref(i).speaker for i in out["meta"]["ref_ids"]) == ["Dan", "Fay"]
    assert out["meta"]["tried_ref_sets"] == [["genshin-Bob_0001", "genshin-Eve_0001"],
                                             ["genshin-Alice_0001", "genshin-Carol_0001"]]
    assert out["meta"]["ref_redraw_round"] == run_dir.resolve().as_posix()


def test_the_last_badcase_line_for_an_id_decides_whether_it_is_retried(world, tmp_path):
    flagged_then_clean = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    clean_then_flagged = multi_row("ms-2", [world.ref("genshin-Alice_0002"), world.ref("genshin-Carol_0002")])
    run_dir = write_round(tmp_path / "round2", [flagged_then_clean, clean_then_flagged], [
        speaker_mix("ms-1"), badcase_record("ms-1"),  # ms-1 was flagged, then re-analysed clean: not retried
        badcase_record("ms-2"), speaker_mix("ms-2"),  # ms-2 was clean, then flagged: retried
    ])
    requests = write_requests(tmp_path / "requests.jsonl", [clean_then_flagged])

    assert run_retry(world, requests, run_dir) == 0

    (row,) = read_rows(requests)
    assert row["id"] == "ms-2" and row["meta"]["ref_redraw_round"] == run_dir.resolve().as_posix()


def test_a_retry_leaves_a_collapsed_row_alone_unless_it_has_speaker_mix(world, tmp_path):
    row = collapsed_row(world)
    run_dir = write_round(tmp_path / "round2", [row], [badcase_record("ms-1", "cer_high")])
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    before = requests.read_bytes()

    assert run_retry(world, requests, run_dir) == 0

    assert requests.read_bytes() == before


def test_a_speaker_mix_row_without_references_is_counted_and_kept(world, tmp_path, capsys):
    no_refs = multi_row("noref", [], speakers=2)
    flagged = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    run_dir = write_round(tmp_path / "round2", [no_refs, flagged], [speaker_mix("noref"), speaker_mix("ms-1")])
    requests = write_requests(tmp_path / "requests.jsonl", [no_refs, flagged])
    capsys.readouterr()

    assert run_retry(world, requests, run_dir) == 0

    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary == {"rows": 2, "multi_ref_rows": 1, "redrawn": 1, "speaker_mix_without_refs": 1,
                       "threshold": 0.5}
    rows = {row["id"]: row for row in read_rows(requests)}
    assert rows["noref"] == no_refs


def test_running_the_same_retry_twice_changes_nothing_the_second_time(world, tmp_path):
    rows = [
        multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
        collapsed_row(world, rid="ms-2"),
    ]
    run_dir = write_round(tmp_path / "round2", rows, [speaker_mix("ms-1"), speaker_mix("ms-2")])
    requests = write_requests(tmp_path / "requests.jsonl", rows)
    before = requests.read_bytes()
    assert run_retry(world, requests, run_dir) == 0
    once = requests.read_bytes()
    assert once != before  # the first run did redraw something, so the second one has a result to leave alone

    assert run_retry(world, requests, run_dir) == 0

    assert requests.read_bytes() == once


def test_a_row_redrawn_for_an_earlier_round_is_redrawn_again_for_a_later_one(world, tmp_path):
    round1 = tmp_path / "round1"
    row = multi_row("ms-1", [world.ref("genshin-Dan_0001"), world.ref("genshin-Fay_0001")])
    row["meta"]["tried_ref_sets"] = [["genshin-Alice_0001", "genshin-Carol_0001"]]
    row["meta"]["ref_redraw_round"] = round1.resolve().as_posix()
    round2 = write_round(tmp_path / "round2", [row], [speaker_mix("ms-1")])
    requests = write_requests(tmp_path / "requests.jsonl", [row])

    assert run_retry(world, requests, round2) == 0

    (out,) = read_rows(requests)
    # Alice, Carol, Dan and Fay have been tried or are in the row, so only Bob and Eve are left.
    assert sorted(world.ref(i).speaker for i in out["meta"]["ref_ids"]) == ["Bob", "Eve"]
    assert len(out["meta"]["tried_ref_sets"]) == 2
    assert out["meta"]["ref_redraw_round"] == round2.resolve().as_posix()


def test_a_retry_round_without_a_badcase_file_stops_the_run(world, tmp_path):
    requests = write_requests(tmp_path / "requests.jsonl", [collapsed_row(world)])
    before = requests.read_bytes()
    empty_round = tmp_path / "round2"
    empty_round.mkdir()

    assert run_retry(world, requests, empty_round) == 1

    assert requests.read_bytes() == before


def test_a_retry_with_no_free_characters_left_stops_the_run(world, tmp_path):
    row = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    row["meta"]["tried_ref_sets"] = [["genshin-Bob_0001", "genshin-Dan_0001"], ["genshin-Eve_0001", "genshin-Fay_0001"]]
    run_dir = write_round(tmp_path / "round2", [row], [speaker_mix("ms-1")])
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    before = requests.read_bytes()

    assert run_retry(world, requests, run_dir) == 1

    assert requests.read_bytes() == before


def rows_with(rows, ids):
    return [row for row in rows if row["id"] in ids]


def chain_rounds(world, tmp_path):
    """Rounds 1 and 2 of one chain, written the way the teacher runs leave them. In round 1, ms-1, ms-3 and cer-1 are
    excluded, ms-2 was excluded and then passed, rej-1 was refused by the teacher and pass-1 passed, so round 1's retry
    set is ms-1, ms-3 and cer-1. Round 2 is that set again: ms-3 passes this time, ms-1 and cer-1 are excluded."""
    round1 = write_round(tmp_path / "round1", [
        multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
        plain_row("ms-2", "point_tag", "第一句。", world.ref("genshin-Dan_0001")),
        multi_row("ms-3", [world.ref("genshin-Eve_0001"), world.ref("genshin-Fay_0001")]),
        plain_row("cer-1", "point_tag", "第二句。", world.ref("genshin-Bob_0001")),
        plain_row("rej-1", "point_tag", "第三句。", world.ref("genshin-Alice_0002")),
        plain_row("pass-1", "point_tag", "第四句。", world.ref("genshin-Carol_0002")),
    ], [
        speaker_mix("ms-1"),
        speaker_mix("ms-2"), badcase_record("ms-2"),  # excluded, then passed on its last analysis
        speaker_mix("ms-3"),
        badcase_record("cer-1", "cer_high"),
        speaker_mix("rej-1"),
        badcase_record("pass-1"),
    ], results=[{"id": "rej-1", "error_kind": "rejected"}])
    round2 = write_round(tmp_path / "round2", rounds_next_rows(round1), [
        speaker_mix("ms-1"),
        badcase_record("ms-3"),
        badcase_record("cer-1", "cer_high"),
    ])
    return round1, round2


def test_the_requests_file_holds_exactly_the_retry_set_rounds_py_gives_for_the_previous_round(world, tmp_path):
    round1, round2 = chain_rounds(world, tmp_path)
    assert rounds_retry_set(round1, round2) == {"ms-1", "cer-1"}  # worked out by hand from the records above
    requests = write_requests(tmp_path / "next" / "requests.jsonl", rounds_next_rows(round1, round2))

    assert run_retry(world, requests, round2) == 0

    rows = {row["id"]: row for row in read_rows(requests)}
    assert set(rows) == {"ms-1", "cer-1"}
    assert rows["ms-1"]["meta"]["ref_redraw_round"] == round2.resolve().as_posix()


def test_a_requests_file_missing_an_id_of_the_retry_set_is_refused_and_nothing_is_written(world, tmp_path, capsys):
    round1, round2 = chain_rounds(world, tmp_path)
    requests = write_requests(tmp_path / "next" / "requests.jsonl",
                              rows_with(rounds_next_rows(round1, round2), {"ms-1"}))
    before = requests.read_bytes()
    capsys.readouterr()

    assert run_retry(world, requests, round2) == 1

    assert requests.read_bytes() == before
    assert "cer-1" in capsys.readouterr().err


def test_a_requests_file_with_an_id_outside_the_retry_set_is_refused_and_nothing_is_written(world, tmp_path, capsys):
    round1, round2 = chain_rounds(world, tmp_path)
    passed_this_time = rows_with(read_rows(round2 / "requests.jsonl"), {"ms-3"})
    requests = write_requests(tmp_path / "next" / "requests.jsonl",
                              rounds_next_rows(round1, round2) + passed_this_time)
    before = requests.read_bytes()
    capsys.readouterr()

    assert run_retry(world, requests, round2) == 1

    assert requests.read_bytes() == before
    assert "ms-3" in capsys.readouterr().err


def test_an_empty_requests_file_is_left_alone(world, tmp_path):
    round1, round2 = chain_rounds(world, tmp_path)
    requests = write_requests(tmp_path / "next" / "requests.jsonl", [])
    before = requests.read_bytes()

    assert run_retry(world, requests, round2) == 0

    assert requests.read_bytes() == before


def test_the_mixed_from_round_must_be_the_round_the_requests_were_made_from(world, tmp_path):
    round1, round2 = chain_rounds(world, tmp_path)
    requests = write_requests(tmp_path / "next" / "requests.jsonl", rounds_next_rows(round1, round2))
    before = requests.read_bytes()

    assert run_retry(world, requests, round1) == 1  # round 1's own retry set also holds ms-3

    assert requests.read_bytes() == before


def test_an_unrelated_round_is_refused_rather_than_passing_with_nothing_redrawn(world, tmp_path):
    unrelated = write_round(tmp_path / "unrelated", [
        plain_row("x-1", "point_tag", "第五句。", world.ref("genshin-Dan_0001")),
    ], [badcase_record("x-1")])
    requests = write_requests(tmp_path / "next" / "requests.jsonl", [
        multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")]),
    ])
    before = requests.read_bytes()

    assert run_retry(world, requests, unrelated) == 1

    assert requests.read_bytes() == before


@pytest.mark.parametrize("refusal", ["results", "badcase"])
def test_a_flagged_row_the_teacher_refused_is_not_in_the_retry_set(world, tmp_path, refusal):
    row = multi_row("rej-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    record = speaker_mix("rej-1")
    results = [{"id": "rej-1", "error_kind": "rejected"}]  # the teacher's own row for the request
    if refusal == "badcase":
        record["reason"] = "error:rejected"  # the same refusal, written on the badcase record instead
        results = []
    run_dir = write_round(tmp_path / "round1", [row], [record], results=results)
    requests = write_requests(tmp_path / "next" / "requests.jsonl", [row])
    before = requests.read_bytes()

    assert rounds_retry_set(run_dir) == set()  # rounds.py refuses it the same way
    assert run_retry(world, requests, run_dir) == 1

    assert requests.read_bytes() == before


def test_a_row_whose_last_badcase_line_is_clean_is_not_retried_even_if_an_earlier_line_flagged_it(world, tmp_path):
    row = multi_row("ms-1", [world.ref("genshin-Alice_0001"), world.ref("genshin-Carol_0001")])
    run_dir = write_round(tmp_path / "round1", [row], [speaker_mix("ms-1"), badcase_record("ms-1")])
    requests = write_requests(tmp_path / "next" / "requests.jsonl", [row])
    before = requests.read_bytes()

    assert rounds_retry_set(run_dir) == set()  # rounds.py does not retry it either
    assert run_retry(world, requests, run_dir) == 1

    assert requests.read_bytes() == before


@pytest.mark.parametrize("generated", ["results.jsonl", "run.json"])
def test_a_round_that_was_already_generated_is_not_rewritten_in_place(world, tmp_path, generated):
    requests = write_requests(tmp_path / "round" / "requests.jsonl", [collapsed_row(world)])
    (tmp_path / "round" / generated).write_text("{}\n", encoding="utf-8")
    before = requests.read_bytes()

    assert run_redraw(world, requests) == 1

    assert requests.read_bytes() == before


@pytest.mark.parametrize("generated", ["results.jsonl", "run.json"])
def test_out_beside_an_already_generated_round_is_refused_and_not_created(world, tmp_path, generated):
    requests = write_requests(tmp_path / "round" / "requests.jsonl", [collapsed_row(world)])
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / generated).write_text("{}\n", encoding="utf-8")
    out = tmp_path / "generated" / "requests.jsonl"
    before = requests.read_bytes()

    assert run_redraw(world, requests, "--out", str(out)) == 1

    assert requests.read_bytes() == before
    assert not out.exists()


def test_the_embedding_tool_output_is_what_the_redraw_tool_reads(tmp_path, monkeypatch, capsys):
    pool = write_pool(tmp_path, EMBED_CLIPS)
    embeddings = tmp_path / "embeddings"
    assert run_embed(monkeypatch, lambda **_: FakeEmbedder(EMBED_DEGREES), pool, embeddings) == 0
    refs, _ = load_genshin_refs(pool)
    row = multi_row("fine", [refs[0], refs[3]])  # Alice and Carol: 120 degrees apart, under the 0.5 threshold
    requests = write_requests(tmp_path / "requests.jsonl", [row])
    before = requests.read_bytes()
    capsys.readouterr()

    code = redraw_refs.main(["--requests", str(requests), "--ref-pool", str(pool),
                             "--embeddings", str(embeddings), "--seed", "1"])

    assert code == 0 and requests.read_bytes() == before
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["threshold"] == pytest.approx(0.5, abs=1e-6) and summary["redrawn"] == 0


def test_both_scripts_start_from_any_directory(tmp_path):
    for script in (DATAGEN / "redraw_refs.py", DATAGEN / "tools" / "embed_ref_pool.py"):
        done = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, capture_output=True,
                              text=True, encoding="utf-8")
        assert done.returncode == 0, done.stderr
        assert "usage" in done.stdout


def test_a_collapsed_three_role_row_gets_one_character_from_each_cluster(world, tmp_path):
    row = multi_row("ms-3", [world.ref("genshin-Alice_0001"), world.ref("genshin-Bob_0001"),
                             world.ref("genshin-Carol_0001")])  # Alice and Bob share a cluster
    requests = write_requests(tmp_path / "requests.jsonl", [row])

    assert run_redraw(world, requests) == 0

    (out,) = read_rows(requests)
    new_ids = out["meta"]["ref_ids"]
    assert sorted(CLUSTER[world.ref(i).speaker] for i in new_ids) == ["X", "Y", "Z"]
    assert [ref["text"].split(" ", 1)[0] for ref in out["references"]] == [
        "<|speaker:0|>", "<|speaker:1|>", "<|speaker:2|>"]
    assert out["meta"]["speakers"] == [{"speaker": n, "ref_id": i} for n, i in enumerate(new_ids)]


def test_a_redrawn_row_with_a_line_separator_is_written_escaped_and_the_reader_loads_it(world, tmp_path):
    separator = chr(0x2028)
    row = multi_row("ms-sep", [world.ref(REF_ALICE), world.ref(REF_BOB)],
                    canonical="<|speaker:0|> 第一行" + separator + "第二行。 <|speaker:1|> 第三句。")
    requests = write_requests(tmp_path / "requests.jsonl", [row])

    assert run_redraw(world, requests) == 0

    assert separator.encode("utf-8") not in requests.read_bytes()
    (item,) = load_request_file(requests, SAMPLING_PRESETS["report"])
    assert item.request.text == row["text"]
    assert [clip.text for clip in item.request.references] == [
        f"<|speaker:{n}|> {world.ref(i).text}" for n, i in enumerate(item.meta["ref_ids"])]

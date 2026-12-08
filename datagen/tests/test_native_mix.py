import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from datagen import native_mix as nm
from d3eval.runfiles import RunDir


def _source(root: Path, speakers=("S1", "S2", "S3"), per=5, rejected=("S1-0",)) -> Path:
    run = RunDir(root)
    (run.path / "wavs").mkdir(parents=True)
    (run.path / "codes").mkdir()
    run.write_run({"backend": "teacher-batch", "checkpoint": "T"})
    requests = []
    for s in speakers:
        for k in range(per):
            uid = f"{s}-{k}"
            requests.append({"id": uid, "text": f"{s}说第{k}句", "references": [], "meta": {"speaker": s}})
            frames = 5 + k
            np.save(run.path / "codes" / f"{uid}.npy", np.full((10, frames), k, dtype=np.int16))
            sf.write(run.path / "wavs" / f"{uid}.wav", np.full(16000 // 10 * (k + 1), 0.1, np.float32), 16000)
            run.append_result({"id": uid, "status": "ok", "wav": f"wavs/{uid}.wav", "finish_reason": "eos"})
    run.append_requests(requests)
    for uid in rejected:
        run.append_result({"id": uid, "status": "rejected", "error": "qc"})
    return root


def test_real_clips_drop_rejected_ids(tmp_path):
    by = nm.real_clips([_source(tmp_path / "src")])
    assert sorted(by) == ["S1", "S2", "S3"]
    assert "S1-0" not in [c.id for c in by["S1"]] and len(by["S1"]) == 4


def test_dialogue_halves_formats_references_and_segments(tmp_path):
    pytest.importorskip("fish_speech")
    from teacher.batch_generate import _check_request_shape

    by = nm.real_clips([_source(tmp_path / "src")])
    inline, separated = nm.build_dialogue(by, 10, seed=1)
    assert len(inline) == len(separated) == 5
    for (request, lines), sep in [(i, False) for i in inline] + [(s, True) for s in separated]:
        _check_request_shape(request)
        assert (nm.SEP in request["text"]) == sep and request.get("separators", False) == sep
        ref_ids = request["meta"]["references"]
        assert not set(ref_ids) & {c.id for c in lines}  # a reference is never one of the lines
        assert "S1-0" not in ref_ids + [c.id for c in lines]
        tags = [int(t.split("|>")[0]) for t in request["text"].split("<|speaker:")[1:]]
        speakers = request["meta"]["speakers"]
        assert [speakers[t] for t in tags] == [c.speaker for c in lines]  # tag N is the speaker of reference N
        assert all(r["text"].startswith(f"<|speaker:{n}|> ") for n, r in enumerate(request["references"]))
    out_i, out_s = tmp_path / "inline", tmp_path / "sep"
    nm._write_real_run(out_i, inline, separated=False)
    nm._write_real_run(out_s, separated, separated=True)
    run = RunDir(out_s)
    for request, lines in separated:
        row = run.latest_results()[request["id"]]
        codes = np.load(out_s / "codes" / f"{request['id']}.npy")
        assert row["segments"] == [c.frames for c in lines] and sum(row["segments"]) == codes.shape[1]
        assert row["separators"] == len(lines) - 1
    assert "segments" not in RunDir(out_i).latest_results()[inline[0][0]["id"]]


def test_long_form_is_one_speaker_with_separators(tmp_path):
    by = nm.real_clips([_source(tmp_path / "src")])
    items = nm.build_long_form(by, 4, seed=0)
    assert len(items) == 4
    for request, lines in items:
        assert len({c.speaker for c in lines}) == 1 and request["meta"]["references"][0] not in [c.id for c in lines]
        assert request["text"].count(nm.SEP) == len(lines) - 1 and request["separators"] is True


BANK = {
    "multi_turn_directing": [{"id": "dir-1", "category": "happy", "line": "我们走吧。", "turn1_direction": "[warm]",
                              "turn2_relative": "[happier versus previous]",
                              "turn3_director_block": "Direction: brighter.\nLine: 我们走吧。"}],
    "paralinguistic_and_scoped": [{"id": "para-1", "tag": "[breath]", "kind": "point", "clean_text": "好的。",
                                   "tagged_text": "[breath] 好的。"}],
    "scenes_fig13": [{"id": "scene-1", "scene": "雨夜。", "characters": [{"name": "甲", "description": "男声"},
                                                                       {"name": "乙", "description": "女声"}],
                      "lines": [{"speaker": "甲", "direction": "[叹气]", "text": "下雨了。"},
                                {"speaker": "乙", "direction": "", "text": "等等吧。"}]}],
}


def test_director_rounds_chain_on_the_previous_ok_takes(tmp_path):
    by = nm.real_clips([_source(tmp_path / "src")])
    round1 = nm.director_round1(BANK, by, per_line=2)
    assert [r["text"] for r in round1] == ["[warm] 我们走吧。"] * 2
    assert len({r["meta"]["speaker"] for r in round1}) == 2
    prev = RunDir(tmp_path / "r1")
    (prev.path / "wavs").mkdir(parents=True)
    prev.write_run({"backend": "teacher-batch"})
    prev.append_requests(round1)
    prev.append_result({"id": round1[0]["id"], "status": "ok", "wav": "wavs/a.wav"})
    prev.append_result({"id": round1[1]["id"], "status": "rejected"})
    round2 = nm.director_next(BANK, prev.path, 2)
    assert len(round2) == 1 and round2[0]["text"] == "[happier versus previous] 我们走吧。"
    assert round2[0]["previous_takes"][0]["text"] == "[warm] 我们走吧。" and round2[0]["meta"]["round"] == 2
    assert round2[0]["references"] == round1[0]["references"] and "-r2-" in round2[0]["id"]


def test_tags_and_scenes(tmp_path):
    pytest.importorskip("fish_speech")
    from teacher.batch_generate import _check_request_shape

    by = nm.real_clips([_source(tmp_path / "src")])
    tags = nm.tag_requests(BANK, by, per_line=1)
    assert tags[0]["text"] == "[breath] 好的。" and tags[0]["meta"]["cer_text"] == "好的。"
    scenes = nm.scene_requests(BANK)
    scenes_inline = nm.scene_requests(BANK, separators=False)
    assert scenes[0]["text"] == f"甲：[叹气] 下雨了。\n{nm.SEP}\n乙：等等吧。"
    assert scenes[0]["separators"] is True and "- 甲: 男声" in scenes[0]["system"] and scenes[0]["references"] == []
    for row in tags + scenes + scenes_inline:
        _check_request_shape(row)
    nm._write_requests(tmp_path / "s", scenes)
    with pytest.raises(SystemExit):
        nm._write_requests(tmp_path / "s", scenes)
    assert json.loads((tmp_path / "s" / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0])["id"] == "scene-scene-1-0"


def test_scenes_no_separators(tmp_path):
    default_row = nm.scene_requests(BANK)[0]
    inline_rows = nm.scene_requests(BANK, separators=False)
    assert len(inline_rows) == 1
    row = inline_rows[0]
    assert nm.SEP not in row["system"]
    assert row["system"].endswith("Voice every line of the script in order.")
    assert nm.SEP not in row["text"]
    assert row["text"] == "甲：[叹气] 下雨了。\n乙：等等吧。"
    assert "separators" not in row
    assert row["meta"]["format"] == "fig13-inline"
    assert row["meta"]["cer_text"] == default_row["meta"]["cer_text"] == "下雨了。等等吧。"

    bank_path = tmp_path / "bank.json"
    bank_path.write_text(json.dumps(BANK, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "scenes-inline"
    assert nm.main(["scenes", "--bank", str(bank_path), "--out", str(out_dir), "--no-separators"]) == 0
    written = [json.loads(line) for line in (out_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert written == inline_rows

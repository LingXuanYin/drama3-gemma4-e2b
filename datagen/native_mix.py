"""Tier-1 原生能力的训练请求：真人音频直接拼成的对话、分句长音频，以及教师合成用的导演多轮、点/域标签、群像配音请求清单。

真人部分（不经教师合成，输出带 codes 的运行目录，直接给 teacher.extract_targets）：
    python -m datagen.native_mix dialogue --from RUN [--from RUN2 ...] --out-inline RUN_A --out-separated RUN_B --count N
    python -m datagen.native_mix long-form --from RUN [...] --out RUN_C --count N
教师合成的请求清单（只写 requests.jsonl，之后 teacher.batch_generate 生成、QC，再抽 target）：
    python -m datagen.native_mix director --bank BANK.json --from RUN [...] --out DIR --round 1 [--per-line 3]
    python -m datagen.native_mix director --bank BANK.json --round 2 --prev-run ROUND1_RUN [--prev-run ...] --out DIR
        （第 3 轮同理，--prev-run 第 2 轮；分片生成的每个分片目录各给一次）
生成可以分片：python -m teacher.batch_generate ... --shard i/N，每个分片一个 --out。
    python -m datagen.native_mix tags --bank BANK.json --from RUN [...] --out DIR [--per-line 1]
    python -m datagen.native_mix scenes --bank BANK.json --out DIR [--per-scene 4]

真人来源：datagen.real_speech 做好的运行目录（QC、reject、encode 之后）。只用每个 id 最新一行是 ok、且有 codes/<id>.npy 的条目；
被 reject 的条目（最新一行不是 ok）在任何一个来源里出现过，就哪里都不用。说话人取 request meta.speaker。

格式（Drama 3 报告附录 B；仓库里 .tmp/d3-eval/upstream-multispeaker.md 核过原文）：
- 对话（Fig. 11）：每个说话人一条参考，Text 写 "<|speaker:S|> 转写"。行内式（Table 10）：目标文本 "<|speaker:0|> 甲 <|speaker:1|> 乙"
  空格相接，codes 直接拼；分隔式：各行之间 "\n<|audio_separator|>\n"，separators=true，结果行记 segments（每段音频帧数），
  codes 只存音频帧，extract_targets 按 segments 把分隔符帧插回去。batch_generate 要求一个运行目录里的请求 separators 全开或全关，
  所以两种写进两个目录。
- 分句长音频（Fig. 9）：同一说话人的几句，句间分隔符，一条同人参考。
- 导演多轮（Fig. 12）：第 1 轮 "[批注] 台词"；第 2 轮 "[相对批注 versus previous] 台词"，previous_takes 是上一轮这条的成品；
  第 3 轮 "Direction: ...\nLine: ..."。第 k 轮只能在第 k-1 轮生成并 QC 之后构造（--prev-run）。
- 群像配音（Fig. 13）：没有参考，system 写场景和角色设定，每行 "角色名：[指示] 台词"，行间分隔符。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

SEP = "<|audio_separator|>"
SAMPLING = {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": None, "epsilon_cutoff": None}
MAX_FRAMES = 1400  # 目标音频帧上限（约 65 s）：参考和文本行还要占 prompt，总行数要在运行容量 2048 以内
LINES = (2, 6)  # 对话、长音频每条的句数


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str
    text: str
    wav: Path
    codes: Path
    frames: int


def real_clips(runs: list[Path]) -> dict[str, list[Clip]]:
    """speaker -> 可用的真人条目（按 id 排序）。只取最新一行 ok、有 codes 的；在任何来源里被 reject 过的 id 一律不用。"""
    from d3eval.runfiles import RunDir

    rejected: set[str] = set()
    found: dict[str, Clip] = {}
    for path in runs:
        run = RunDir(path)
        latest = run.latest_results()
        for request in run.read_requests():
            uid = request["id"]
            row = latest.get(uid)
            codes = run.path / "codes" / f"{uid}.npy"
            if row is None or row.get("status") != "ok" or not codes.is_file():
                if row is not None and row.get("status") != "ok":
                    rejected.add(uid)
                continue
            speaker = (request.get("meta") or {}).get("speaker")
            if not speaker or not row.get("wav"):
                continue
            frames = int(np.load(codes, mmap_mode="r").shape[1])
            found[uid] = Clip(uid, speaker, request["text"], (run.path / row["wav"]).resolve(), codes.resolve(), frames)
    by_speaker: dict[str, list[Clip]] = {}
    for uid in sorted(found):
        if uid not in rejected:
            by_speaker.setdefault(found[uid].speaker, []).append(found[uid])
    return by_speaker


def _reference(clip: Clip, tag: int | None = None) -> dict:
    text = clip.text if tag is None else f"<|speaker:{tag}|> {clip.text}"
    return {"audio_path": clip.wav.as_posix(), "text": text}


def _concat_wavs(clips: list[Clip]):
    import soundfile as sf

    parts, rate = [], None
    for clip in clips:
        x, sr = sf.read(str(clip.wav), dtype="float32", always_2d=False)
        if x.ndim == 2:
            x = x.mean(1)
        if rate is None:
            rate = sr
        elif sr != rate:
            import torch
            import torchaudio

            x = torchaudio.functional.resample(torch.from_numpy(x), sr, rate).numpy()
        parts.append(x)
    return np.concatenate(parts), rate


def _write_real_run(out: Path, items: list[tuple[dict, list[Clip]]], *, separated: bool) -> int:
    """items: (request, 依次拼起来的真人条目)。写 run.json、requests、wavs、codes（音频帧依次拼接）、results（ok、eos；
    分隔式另记 segments、separators）。"""
    import soundfile as sf

    from d3eval.runfiles import RunDir

    run = RunDir(out)
    if run.path.exists() and any(run.path.iterdir()):
        raise SystemExit(f"{run.path} is not empty")
    (run.path / "wavs").mkdir(parents=True)
    (run.path / "codes").mkdir()
    run.write_run({"backend": "teacher-batch", "backend_url": None, "model_tag": "real-mix", "checkpoint": None,
                   "dataset": "native-mix", "capacity": 2048,
                   "note": "real recordings concatenated; codes are the teacher codec's encodings of the source clips"})
    run.append_requests([request for request, _ in items])
    for request, clips in items:
        codes = np.concatenate([np.load(clip.codes) for clip in clips], axis=1)
        np.save(run.path / "codes" / f"{request['id']}.npy", codes)
        wav, rate = _concat_wavs(clips)
        sf.write(run.path / "wavs" / f"{request['id']}.wav", wav, rate)
        row = {"id": request["id"], "status": "ok", "wav": f"wavs/{request['id']}.wav", "finish_reason": "eos",
               "completion_tokens": int(codes.shape[1]), "sample_rate": rate, "duration_s": round(len(wav) / rate, 3),
               "elapsed_s": None, "error_kind": None, "attempts": 1, "error": None}
        if separated:
            row["segments"] = [clip.frames for clip in clips]
            row["separators"] = len(clips) - 1
        run.append_result(row)
    return len(items)


def _pick_lines(rng: random.Random, pools: list[list[Clip]], order: list[int]) -> list[Clip] | None:
    """按说话人顺序 order 各取一条，不重复，总帧数不超过 MAX_FRAMES。"""
    used: set[str] = set()
    lines = []
    for speaker in order:
        choices = [c for c in pools[speaker] if c.id not in used]
        if not choices:
            return None
        clip = rng.choice(choices)
        used.add(clip.id)
        lines.append(clip)
    return lines if sum(c.frames for c in lines) <= MAX_FRAMES else None


def build_dialogue(by_speaker: dict[str, list[Clip]], count: int, seed: int = 0):
    """count 条两三人对话，一半行内式、一半分隔式。返回 (行内式 items, 分隔式 items)。每个说话人一条参考（不在台词里）。"""
    rng = random.Random(seed)
    speakers = [s for s, clips in sorted(by_speaker.items()) if len(clips) >= 2]
    if len(speakers) < 2:
        raise SystemExit("dialogue needs at least two speakers with two clips each")
    inline, separated = [], []
    tries = 0
    while len(inline) + len(separated) < count and tries < 20 * count:
        tries += 1
        cast = rng.sample(speakers, rng.choice((2, 2, 3)) if len(speakers) >= 3 else 2)
        refs = [rng.choice(by_speaker[s]) for s in cast]
        pools = [[c for c in by_speaker[s] if c.id != ref.id] for s, ref in zip(cast, refs)]
        n = rng.randint(*LINES)
        order = [k % len(cast) for k in range(n)]
        if n >= 3 and rng.random() < 1 / 3:  # 同一个人连说两句（行间也有分隔符）
            at = rng.randrange(1, n)
            order[at] = order[at - 1]
        lines = _pick_lines(rng, pools, order)
        if lines is None:
            continue
        sep = len(separated) < len(inline)  # 交替：一半一半
        number = len(inline) + len(separated)
        uid = f"dialogue-{'sep' if sep else 'inline'}-{number:06d}"
        parts = [f"<|speaker:{order[k]}|> {clip.text}" for k, clip in enumerate(lines)]
        request = {
            "id": uid,
            "text": f"\n{SEP}\n".join(parts) if sep else " ".join(parts),
            "references": [_reference(ref, tag) for tag, ref in enumerate(refs)],
            "previous_takes": [],
            "sampling": SAMPLING,
            "meta": {"ability": "multi_speaker", "format": "fig11-separated" if sep else "inline", "dataset": "native-mix",
                     "speakers": cast, "lines": [c.id for c in lines], "references": [r.id for r in refs],
                     "cer_text": "".join(c.text for c in lines)},
        }
        if sep:
            request["separators"] = True
        (separated if sep else inline).append((request, lines))
    return inline, separated


def build_long_form(by_speaker: dict[str, list[Clip]], count: int, seed: int = 0):
    """count 条同一说话人的分句长音频（句间分隔符，Fig. 9），一条同人参考（不在句子里）。"""
    rng = random.Random(seed)
    speakers = [s for s, clips in sorted(by_speaker.items()) if len(clips) >= LINES[0] + 1]
    items = []
    tries = 0
    while len(items) < count and tries < 20 * count and speakers:
        tries += 1
        speaker = rng.choice(speakers)
        ref = rng.choice(by_speaker[speaker])
        pool = [c for c in by_speaker[speaker] if c.id != ref.id]
        n = rng.randint(LINES[0], min(LINES[1], len(pool)))
        lines = _pick_lines(rng, [pool], [0] * n)
        if lines is None:
            continue
        uid = f"longform-sep-{len(items):06d}"
        items.append(({
            "id": uid, "text": f"\n{SEP}\n".join(c.text for c in lines), "references": [_reference(ref)],
            "previous_takes": [], "separators": True, "sampling": SAMPLING,
            "meta": {"ability": "long_form", "format": "fig9-separated", "dataset": "native-mix", "speaker": speaker,
                     "lines": [c.id for c in lines], "references": [ref.id], "cer_text": "".join(c.text for c in lines)},
        }, lines))
    return items


# ---- 教师合成的请求清单 ----


def _bank(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _voices(by_speaker: dict[str, list[Clip]], rng: random.Random, k: int) -> list[Clip]:
    """k 个不同说话人的参考条目。"""
    speakers = rng.sample(sorted(by_speaker), min(k, len(by_speaker)))
    return [rng.choice(by_speaker[s]) for s in speakers]


def _request(uid: str, text: str, meta: dict, references=(), previous=(), **extra) -> dict:
    return {"id": uid, "text": text, "references": list(references), "previous_takes": list(previous),
            "sampling": SAMPLING, "meta": {"dataset": "native-mix", **meta}, **extra}


def director_round1(bank: dict, by_speaker: dict[str, list[Clip]], per_line: int, seed: int = 0) -> list[dict]:
    """第 1 轮：每句台词配 per_line 个不同的真人参考音色，"[批注] 台词"。"""
    rng = random.Random(seed)
    rows = []
    for entry in bank["multi_turn_directing"]:
        for k, ref in enumerate(_voices(by_speaker, rng, per_line)):
            rows.append(_request(
                f"director-r1-{entry['id']}-{k}", f"{entry['turn1_direction']} {entry['line']}",
                {"ability": "directing", "format": "fig12", "round": 1, "bank_id": entry["id"], "category": entry["category"],
                 "speaker": ref.speaker, "cer_text": entry["line"]},
                references=[_reference(ref)]))
    return rows


def director_next(bank: dict, prev_runs, round_no: int) -> list[dict]:
    """第 round_no 轮（2 或 3）：上一轮每条 ok 的成品做 previous_takes，参考不变；第 2 轮用相对批注，第 3 轮用 Direction/Line 块。
    上一轮被 reject（最新一行不是 ok）或没有 wav 的不续。prev_runs：上一轮的运行目录（分片生成时是几个）。"""
    from d3eval.runfiles import RunDir

    if round_no not in (2, 3):
        raise SystemExit("--round must be 1, 2 or 3")
    entries = {e["id"]: e for e in bank["multi_turn_directing"]}
    rows = []
    for prev_run in ([prev_runs] if isinstance(prev_runs, (str, Path)) else prev_runs):
        rows += _next_round(entries, RunDir(prev_run), round_no)
    return rows


def _next_round(entries: dict, run, round_no: int) -> list[dict]:
    latest = run.latest_results()
    rows = []
    for request in run.read_requests():
        meta = request.get("meta") or {}
        row = latest.get(request["id"])
        if meta.get("round") != round_no - 1 or row is None or row.get("status") != "ok" or not row.get("wav"):
            continue
        entry = entries[meta["bank_id"]]
        text = f"{entry['turn2_relative']} {entry['line']}" if round_no == 2 else entry["turn3_director_block"]
        take = {"audio_path": (run.path / row["wav"]).resolve().as_posix(), "text": request["text"]}
        uid = request["id"].replace(f"-r{round_no - 1}-", f"-r{round_no}-", 1)
        rows.append(_request(uid, text, {**meta, "round": round_no, "previous": request["id"]},
                             references=request["references"], previous=[take]))
    return rows


def tag_requests(bank: dict, by_speaker: dict[str, list[Clip]], per_line: int, seed: int = 0) -> list[dict]:
    """点标签、域标签：tagged_text 原样，配真人参考；cer_text 是去掉标签的 clean_text。"""
    rng = random.Random(seed)
    rows = []
    for entry in bank["paralinguistic_and_scoped"]:
        for k, ref in enumerate(_voices(by_speaker, rng, per_line)):
            rows.append(_request(
                f"tags-{entry['id']}-{k}", entry["tagged_text"],
                {"ability": "point_tag" if entry["kind"] == "point" else "scoped_tag", "tag": entry["tag"],
                 "bank_id": entry["id"], "speaker": ref.speaker, "cer_text": entry["clean_text"]},
                references=[_reference(ref)]))
    return rows


def scene_requests(bank: dict, per_scene: int = 1, seed: int = 0, *, separators: bool = True) -> list[dict]:
    """群像配音（Fig. 13）：没有参考；system 写场景和角色，每行 "角色名：[指示] 台词"。separators=True 时行间带分隔符；
    separators=False 时行间只换行、不带分隔符。per_scene > 1 时换 seed 打乱角色描述的顺序；默认每个场景一条。"""
    rng = random.Random(seed)
    rows = []
    tail = (
        f"Voice every line of the script in order, with {SEP} between consecutive lines."
        if separators
        else "Voice every line of the script in order."
    )
    joiner = f"\n{SEP}\n" if separators else "\n"
    fmt = "fig13" if separators else "fig13-inline"
    extra = {"separators": True} if separators else {}
    for entry in bank["scenes_fig13"]:
        for k in range(per_scene):
            cast = list(entry["characters"])
            if k:
                rng.shuffle(cast)
            system = (
                f"Scene: {entry['scene']}\nCharacters:\n"
                + "".join(f"- {c['name']}: {c['description']}\n" for c in cast)
                + tail
            )
            lines = [f"{line['speaker']}：{line.get('direction', '')} {line['text']}".replace("： ", "：")
                     for line in entry["lines"]]
            rows.append(_request(
                f"scene-{entry['id']}-{k}", joiner.join(lines),
                {"ability": "multi_speaker", "format": fmt, "bank_id": entry["id"], "n_lines": len(lines),
                 "cer_text": "".join(line["text"] for line in entry["lines"])},
                system=system, **extra))
    return rows


def _write_requests(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "requests.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} requests -> {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.native_mix", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dialogue")
    d.add_argument("--from", dest="runs", action="append", required=True, type=Path)
    d.add_argument("--out-inline", required=True, type=Path)
    d.add_argument("--out-separated", required=True, type=Path)
    d.add_argument("--count", type=int, required=True)
    d.add_argument("--seed", type=int, default=0)
    lf = sub.add_parser("long-form")
    lf.add_argument("--from", dest="runs", action="append", required=True, type=Path)
    lf.add_argument("--out", required=True, type=Path)
    lf.add_argument("--count", type=int, required=True)
    lf.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("director")
    r.add_argument("--bank", required=True, type=Path)
    r.add_argument("--round", type=int, default=1)
    r.add_argument("--from", dest="runs", action="append", type=Path, help="round 1: the real reference pool")
    r.add_argument("--prev-run", type=Path, action="append",
                   help="rounds 2 and 3: the previous round's generated (and QC'd) run; repeat for its shards")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--per-line", type=int, default=3)
    r.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("tags")
    t.add_argument("--bank", required=True, type=Path)
    t.add_argument("--from", dest="runs", action="append", required=True, type=Path)
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--per-line", type=int, default=1)
    t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("scenes")
    s.add_argument("--bank", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--per-scene", type=int, default=1)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-separators", dest="separators", action="store_false")
    args = parser.parse_args(argv)
    if args.command == "dialogue":
        inline, separated = build_dialogue(real_clips(args.runs), args.count, args.seed)
        print(f"{_write_real_run(args.out_inline, inline, separated=False)} inline -> {args.out_inline}")
        print(f"{_write_real_run(args.out_separated, separated, separated=True)} separated -> {args.out_separated}")
    elif args.command == "long-form":
        items = build_long_form(real_clips(args.runs), args.count, args.seed)
        print(f"{_write_real_run(args.out, items, separated=True)} long-form -> {args.out}")
    elif args.command == "director":
        if args.round == 1:
            if not args.runs:
                raise SystemExit("round 1 needs --from (the reference pool)")
            rows = director_round1(_bank(args.bank), real_clips(args.runs), args.per_line, args.seed)
        else:
            if args.prev_run is None:
                raise SystemExit(f"round {args.round} needs --prev-run")
            rows = director_next(_bank(args.bank), args.prev_run, args.round)
        _write_requests(args.out, rows)
    elif args.command == "tags":
        _write_requests(args.out, tag_requests(_bank(args.bank), real_clips(args.runs), args.per_line, args.seed))
    else:
        _write_requests(
            args.out, scene_requests(_bank(args.bank), args.per_scene, args.seed, separators=args.separators)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

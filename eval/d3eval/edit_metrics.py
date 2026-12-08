"""续写编辑打分：每个 edit request 一行，写 <run>/scores/edit.jsonl（整个文件覆盖写）。

  python -m d3eval.edit_metrics --edit-requests <带 previous_takes 的阶段二 requests.jsonl> \
      --stage1-run <阶段一运行目录> --run <阶段二运行目录>

上一版音频 = edit request 的 previous_takes[0].audio_path；它的 ASR 在 stage1-run/scores/cer.jsonl（id = meta.stage1_id），
原文 = meta.original_text。新版音频和 ASR 在 run 里（results.jsonl、scores/cer.jsonl），改后文 = meta.edited_text。
--run 可以是不带 previous_takes 生成的对照运行（id 相同）：它的一致性就是「无视上一版」的地板。

(a) 一致性 mfcc_sim。算法照抄 D:/drama3_repo/.tmp/d3-eval/explore_consistency.py 的 char_times 和 compare 的 mfcc 部分，
    参数一字不改：
    - 未改动字 = 两版 spoken_chars 的 difflib 相同块里、两版 ASR 都逐字精确对上的字；只取连续成段的字对。
      未改动对齐字少于 MIN_UNCHANGED 个记为判不了。
    - 音频 librosa 16 kHz 单声道；MFCC n_mfcc=20 去掉第 0 维，hop 160，n_fft 512；整条音频逐维归一化。
    - 每段做 cosine DTW，取路径上的余弦相似度，按路径长度加权平均（所有段合起来）。
(b) 改动处窗口 CER。改动范围用两版 spoken_chars 的 difflib 算（非相同块首到末；删除时 s == e，是接缝），在改后文上取
    改动字前后各 WINDOW 个字。用 d3eval.badcase.transcript 的 _align/_same_char 把改后文和 ASR 文字对齐。
    错误 = 窗口内参考字的替换和漏字，加上落在窗口内的多出字：多出字所在的间隙 g（它前面第 g 个参考字之后）满足
    w0 < g < w1，或 s <= g <= e（删除在句首、句末时接缝正好在文字边上，靠第二条算进来）。
    窗口 CER = 错误数 / 窗口参考字数；window_exact = 错误数为 0。

生成失败（没有结果行，或 status 不是 ok）两项都判不了。缺 ASR 行、缺音频，或 ASR 行记的 wav 指纹（input.wav 的 size 和
sha256）和盘上的文件对不上，只让对应的一项判不了。判不了的项写 null 加 *_reason，不中断。每行还记上一版和新版 wav 的指纹
（prev_wav、new_wav，没有文件就是 null），表格据此核对这些分数是不是这两段音频的。
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import librosa
import numpy as np

from d3eval.badcase.transcript import _align, _same_char, spoken_chars
from d3eval.fetch import sha256_file
from d3eval.runfiles import read_jsonl

SR, HOP = 16000, 160  # 与 explore_consistency.py 相同
WINDOW = 2  # 改动字前后各取几个字
MIN_UNCHANGED = 5  # 未改动对齐字少于这个数，一致性判不了


def _latest(path: Path) -> dict[str, dict]:
    """jsonl 按 id 取最后一行（同 score.py 的口径）。文件不在就是空。"""
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        latest[row["id"]] = row
    return latest


def _generation_reason(result: dict | None) -> str | None:
    if result is None:
        return "not generated (no result line in results.jsonl)"
    if result.get("status") != "ok":
        return f"generation failed ({result.get('error_kind')}): {result.get('error')}"
    return None


def _wav_fingerprint(path: Path) -> dict:
    """大小和 sha256，和 score.py、scores/cer.jsonl 的 input.wav 同口径。"""
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def _file_fingerprint(path: Path | None) -> dict | None:
    return _wav_fingerprint(path) if path is not None and path.is_file() else None


def _asr_wav_problem(asr_row: dict, wav: Path | None, label: str) -> str | None:
    """ASR 行记的 wav 指纹和盘上的文件对得上，才是这段音频的转写。对不上时返回判不了的原因，对得上返回 None。"""
    if wav is None or not wav.is_file():
        return f"{label} wav missing: {wav}"
    inputs = asr_row.get("input")
    recorded = inputs.get("wav") if isinstance(inputs, dict) else None
    if not isinstance(recorded, dict):
        return f"{label} ASR row records no wav fingerprint"
    if recorded != _wav_fingerprint(wav):
        return f"{label} ASR row's wav fingerprint does not match {wav}"
    return None


# ---------------------------------------------------------------- (b) 改动处窗口


def _change_span(original: str, edited: str) -> tuple[int, int] | None:
    """改后文（spoken_chars）上的改动范围 [s, e)：两版 difflib 非相同块首到末。删除时 s == e。没有改动为 None。"""
    a, b = spoken_chars(original), spoken_chars(edited)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    spans = [(j1, j2) for tag, _i1, _i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]
    if not spans:
        return None
    return min(j1 for j1, _ in spans), max(j2 for _, j2 in spans)


def _window_errors(ref: str, hyp: str, s: int, e: int) -> tuple[int, int]:
    """窗口里的错误数和窗口参考字数。窗口 = 改后文 [s - WINDOW, e + WINDOW) 截到文字两端。"""
    w0, w1 = max(0, s - WINDOW), min(len(ref), e + WINDOW)
    ref_ops, hyp_ops = _align(list(ref), list(hyp), _same_char)
    errors = sum(1 for i in range(w0, w1) if ref_ops[i] in ("S", "D"))
    # 对齐最优时，两个对上的字之间的间隙里只会有多出的字，或只会有漏的字，所以多出字的间隙就是它前面对上的字之后
    anchors = [i for i, op in enumerate(ref_ops) if op in ("M", "S")]
    seen = 0
    for op in hyp_ops:
        if op in ("M", "S"):
            seen += 1
        elif op == "I":
            gap = anchors[seen - 1] + 1 if seen else 0
            if w0 < gap < w1 or s <= gap <= e:
                errors += 1
    return errors, w1 - w0


def _window_fields(original: str, edited: str, asr_row: dict | None, wav: Path | None, gen_reason: str | None) -> dict:
    fields = {"window_cer": None, "window_errors": None, "window_ref_chars": None, "window_exact": None}
    if gen_reason:
        return {**fields, "window_reason": gen_reason}
    if asr_row is None:
        return {**fields, "window_reason": "no ASR row (scores/cer.jsonl)"}
    problem = _asr_wav_problem(asr_row, wav, "run")
    if problem:
        return {**fields, "window_reason": problem}
    span = _change_span(original, edited)
    if span is None:
        return {**fields, "window_reason": "no spoken change between original and edited"}
    hyp_text = asr_row.get("hyp_text")
    if not isinstance(hyp_text, str):
        return {**fields, "window_reason": "no hyp_text in the ASR row"}
    errors, n_ref = _window_errors(spoken_chars(edited), spoken_chars(hyp_text), *span)
    if n_ref == 0:
        return {**fields, "window_reason": "no reference characters in the window"}
    return {
        "window_cer": errors / n_ref,
        "window_errors": errors,
        "window_ref_chars": n_ref,
        "window_exact": errors == 0,
        "window_reason": None,
    }


# ---------------------------------------------------------------- (a) 一致性（explore_consistency.py 照抄）


def char_times(target: str, asr: dict):
    """目标文字的每个可说字 → (开始秒, 结束秒) 或 None（没逐字对上）。"""
    stamps = asr["timestamps"]
    stamps = json.loads(stamps) if isinstance(stamps, str) else stamps
    words = asr["hyp_text"].split()
    if len(words) != len(stamps):
        return None
    hyp, times = [], []
    for word, (a, b) in zip(words, stamps):
        for ch in spoken_chars(word):
            hyp.append(ch)
            times.append((a / 1000.0, b / 1000.0))
    ref = list(spoken_chars(target))
    ref_ops, hyp_ops = _align(ref, hyp, _same_char)
    ref_hits = [i for i, op in enumerate(ref_ops) if op in ("M", "S")]
    hyp_hits = [j for j, op in enumerate(hyp_ops) if op in ("M", "S")]
    pair = dict(zip(ref_hits, hyp_hits))
    return [times[pair[i]] if i in pair and ref_ops[i] == "M" else None for i in range(len(ref))]


def frames(span):
    return int(span[0] * SR / HOP), max(int(span[0] * SR / HOP) + 1, int(span[1] * SR / HOP))


def unchanged_runs(text_a: str, text_b: str, ta, tb) -> list[list[tuple]]:
    """连续的未改动字对（spanA, spanB）组成的段。"""
    blocks = difflib.SequenceMatcher(a=spoken_chars(text_a), b=spoken_chars(text_b), autojunk=False).get_matching_blocks()
    runs = []
    for block in blocks:
        run = []
        for k in range(block.size):
            sa, sb = ta[block.a + k], tb[block.b + k]
            if sa and sb:
                run.append((sa, sb))
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
    return runs


def mfcc_of(path: Path):
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP, n_fft=512)[1:]
    return (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)


def mfcc_similarity(runs, ma, mb):
    total, weight = 0.0, 0
    for run in runs:
        i, j = frames((run[0][0][0], run[-1][0][1]))
        k, m = frames((run[0][1][0], run[-1][1][1]))
        a, b = ma[:, i:j], mb[:, k:m]
        if a.shape[1] < 3 or b.shape[1] < 3:
            continue
        _, path = librosa.sequence.dtw(X=a, Y=b, metric="cosine")
        x, y = a[:, path[:, 0]], b[:, path[:, 1]]
        sims = (x * y).sum(0) / (np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0) + 1e-8)
        total += float(sims.sum())
        weight += len(sims)
    return total / weight if weight else None


def _consistency_fields(req: dict, stage1_row: dict | None, run_row: dict | None, prev_wav: Path | None,
                        new_wav: Path | None, gen_reason: str | None) -> dict:
    fields = {"n_unchanged": None, "mfcc_sim": None, "mfcc_reason": None}
    meta = req["meta"]

    def undecided(reason: str) -> dict:
        return {**fields, "mfcc_reason": reason}

    if gen_reason:
        return undecided(gen_reason)
    if prev_wav is None:
        return undecided("no previous take in the edit request")
    if stage1_row is None:
        return undecided(f"no ASR row for stage1 id {meta['stage1_id']} (stage1-run/scores/cer.jsonl)")
    if run_row is None:
        return undecided("no ASR row (scores/cer.jsonl)")
    if not prev_wav.is_file():
        return undecided(f"previous take audio missing: {prev_wav}")
    if new_wav is None or not new_wav.is_file():
        return undecided(f"wav missing: {new_wav}")
    for label, row, wav in (("stage1", stage1_row, prev_wav), ("run", run_row, new_wav)):
        problem = _asr_wav_problem(row, wav, label)
        if problem:
            return undecided(problem)
    for name, row in (("stage1", stage1_row), ("run", run_row)):
        if row.get("timestamps") is None:
            return undecided(f"no timestamps in the {name} ASR row")
        if not isinstance(row.get("hyp_text"), str):
            return undecided(f"no hyp_text in the {name} ASR row")
    ta = char_times(meta["original_text"], stage1_row)
    tb = char_times(meta["edited_text"], run_row)
    if ta is None or tb is None:
        return undecided("timestamps do not match hyp_text word for word")
    runs = unchanged_runs(meta["original_text"], meta["edited_text"], ta, tb)
    n_unchanged = sum(len(run) for run in runs)
    fields["n_unchanged"] = n_unchanged
    if n_unchanged < MIN_UNCHANGED:
        return undecided(f"only {n_unchanged} unchanged aligned characters (< {MIN_UNCHANGED})")
    value = mfcc_similarity(runs, mfcc_of(prev_wav), mfcc_of(new_wav))
    if value is None:
        return undecided("no unchanged run long enough for DTW (>= 3 frames)")
    return {**fields, "mfcc_sim": value}


# ---------------------------------------------------------------- CLI


def score_rows(requests: list[dict], stage1_asr: dict[str, dict], run_dir: Path) -> list[dict]:
    results = _latest(run_dir / "results.jsonl")
    run_asr = _latest(run_dir / "scores" / "cer.jsonl")
    rows = []
    for req in requests:
        rid = req["id"]
        meta = req["meta"]
        result = results.get(rid)
        gen_reason = _generation_reason(result)
        takes = req.get("previous_takes") or []
        prev_wav = Path(takes[0]["audio_path"]) if takes else None
        new_wav = run_dir / result["wav"] if gen_reason is None and result.get("wav") else None
        run_row = run_asr.get(rid)
        consistency = _consistency_fields(req, stage1_asr.get(meta["stage1_id"]), run_row, prev_wav, new_wav, gen_reason)
        window = _window_fields(meta["original_text"], meta["edited_text"], run_row, new_wav, gen_reason)
        rows.append({"id": rid, **consistency, **window,
                     "prev_wav": _file_fingerprint(prev_wav), "new_wav": _file_fingerprint(new_wav)})
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m d3eval.edit_metrics", description="Edit consistency and window CER.")
    parser.add_argument("--edit-requests", type=Path, required=True)
    parser.add_argument("--stage1-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    requests = read_jsonl(args.edit_requests)
    stage1_asr = _latest(args.stage1_run / "scores" / "cer.jsonl")
    rows = score_rows(requests, stage1_asr, args.run)
    out = args.run / "scores" / "edit.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    scored = sum(1 for row in rows if row["mfcc_sim"] is not None)
    windowed = sum(1 for row in rows if row["window_cer"] is not None)
    print(f"edit: {len(rows)} requests, mfcc_sim {scored}, window_cer {windowed} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

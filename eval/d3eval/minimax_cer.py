"""MiniMax Multilingual Testset（中文 100 句）的 CER：OmniVoice 公开评测脚本的协议。

Drama 3 报告 §5.3.2 / Table 6 的中文 CER（0.63）就是用这套脚本算的（report d3.txt 第 913-915 行）。
协议来源（只读了这些文件，原文照抄过来的部分逐字对照过）：
- OmniVoice 仓库 https://github.com/k2-fsa/OmniVoice
  - examples/run_eval.sh 第 240 行起：minimax 一段调 omnivoice.eval.wer.minimax，测试表是 minimax_multilingual_24.jsonl。
  - omnivoice/eval/wer/minimax.py：post_process(text, "zh") 的 zh 分支；zh 用 Paraformer（funasr AutoModel，
    generate 传文件列表）；process_one 用 jiwer.compute_measures；汇总见 main() 的 log_metrics。
  - omnivoice/eval/wer/common.py：process_one、log_metrics（汇总 = (S+D+I) / 总词数，不是逐条平均）。
  - omnivoice/eval/wer/text_norm_omni.py、norm_config_module.py：cmn 没有单独的配置，落到 "*"。
  - omnivoice/eval/wer/punctuations.lst：本目录 omnivoice_punctuations.lst 逐字节照抄（文件本身没有版权头；
    同仓库 minimax.py 的头部是 Apache-2.0，Xiaomi）。
  - docs/lang_id_name_map.tsv：zh -> cmn。
- 数据：HF MiniMaxAI/TTS-Multilingual-Test-Set（cc-by-sa-4.0）。README 说明 text 每行是
  「参考音频文件名|要合成的文本」，speaker/prompt_text.txt 给出每个参考音频的文字稿。

打分对象：目标句（text/chinese.txt 的第二段，即 run 的 meta.cer_text），不是参考音频的文字稿。
OmniVoice 的 minimax.py 打分时不读 ref_text；参考文字稿只在生成（克隆提示）时用到。

与本仓库 d3eval.cer（官方 seed-tts run_wer 协议，逐条平均）的差别，全部在这里实现、不改 cer.py：
1. 归一化：先 NFKC、再小写、删含数字的括号、引号映射、标点（punctuations.lst 加 CJK 标点）换空格、删零宽等字符、
   合并空白；之后参考和识别结果都做 zhconv 转 zh-cn（官方 post_process 两边都转；cer.py 只转识别结果）。
   不去标签：[laughs] 之类的字母会被计入（官方就是这样；本数据集没有标签，不影响）。数字保留。
2. 汇总：主数字是合并口径 cer_pooled_pct = 100 * Σ(S+D+I) / Σ(参考字数)，和官方 log_metrics 一样。
   逐条平均只作为诊断值 cer_item_mean_pct 写出来，不能和 Table 6 比。
3. 空识别结果：官方会把空音频也送进模型；这里沿用 cer.py 的约定，空音频（0 帧或太短）不送模型，文本记为空，整条全删。
4. 缺失的生成结果（status 不是 ok，或 wav 不在）：不打分，计入 n_not_scored。官方脚本是跳过、只打印 warning。
   n_scored < n_total 时 comparable_to_table6 为 False，不要和 0.63 比。

用法（CPU 或 GPU；GPU 走 eval 的卡锁，和 score.py 一样）：
  python -m d3eval.minimax_cer --run-dir <run_dir> --device cpu
  python -m d3eval.minimax_cer --run-dir <run_dir> --device cuda [--gpu-uuid <UUID>]
输出：<run_dir>/scores/minimax_zh_cer.jsonl（每条一行）和 <run_dir>/minimax_zh_cer_summary.json。
不写 summary.json、scores/cer.jsonl（score.py 的文件）。
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import zhconv

from d3eval import gpu
from d3eval.audio import is_empty_audio
from d3eval.cer import edit_counts, open_paraformer, transcribe_batch
from d3eval.runfiles import RunDir, write_bytes_atomic, write_json_atomic

PROTOCOL = "omnivoice-minimax-zh"
DATASET = "minimax-zh"
SCORES_JSONL = "scores/minimax_zh_cer.jsonl"
SUMMARY_JSON = "minimax_zh_cer_summary.json"
PUNCT_LST = Path(__file__).with_name("omnivoice_punctuations.lst")

# 官方 shared_punc_list 的各段（norm_config_module.py），按原顺序拼成一个字符类的内容。
# basic_punc 里的 exclamation_mark 在官方代码里是 ASCII "!"（后面的 Armenian 定义在它之后才覆盖这个名字）。
_BASIC_PUNC = r"\.\?,:!{}"
_QUOTES = r"“”«»‹›„‚‟‛’‘"
_CHINESE_PUNC = (
    r"。，！？；：（）「-』ａ-ｄ〈-》"
    r"﹏⋯、‧／～─＿"
)
_OTHER_PUNC = (
    r"<>"  # lesser / greater sign
    r"¿。;"  # inverted question mark, full stop, semicolon
    r"՚՛՜՝՞՟։"  # armenian_punc
    r"¡،、।"  # inverted exclamation, arabic comma, enumeration comma, hindi danda
    '"'  # quotation_mark
    r"؛؟"  # arabic semicolon, arabic question mark
)
# 官方 shared_deletion_list：整段删除（不换成空格）。
_DELETE = r"‎‌ٖ-ٗ​ً-ْ‬‏‪"
# 官方 shared_mappping（dict 顺序即应用顺序）。
_MAPPING: tuple[tuple[str, str], ...] = (
    ("&lt;", ""),
    ("&gt;", ""),
    ("&nbsp", ""),
    (r"(\S+)[‛’‘](\S+)", r"\1'\2"),
)


def _punct_class() -> str:
    """官方 norm_config_module：读 punctuations.lst，逐行、跳过空行和 # 行，取 tab 前的第一段（不 strip），re.escape 后拼接。
    open(..., 'r') 按行切（readlines），不用 str.splitlines（后者还会在 \\x1c、\\u2028 等处切行）。"""
    parts: list[str] = []
    with open(PUNCT_LST, "r", encoding="utf-8") as f:
        for line in f.readlines():
            if line.strip() and not line.strip().startswith("#"):
                parts.append(re.escape(line.split("\t")[0]))
    return "".join(parts)


_PUNC_RE = re.compile("[" + _BASIC_PUNC + _QUOTES + _OTHER_PUNC + _CHINESE_PUNC + _punct_class() + "]")
_DELETE_RE = re.compile("[" + _DELETE + "]")
_BRACKET_WITH_DIGIT_RE = re.compile(r"\([^\)]*\d[^\)]*\)")
_SPACES_RE = re.compile(r"\s+")


def _text_normalize_cmn(text: str) -> str:
    """官方 text_normalize(text, 'cmn', lower_case=True, remove_numbers=False, remove_brackets=False)，cmn 落到 "*" 配置。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = _BRACKET_WITH_DIGIT_RE.sub(" ", text)
    for old, new in _MAPPING:
        text = re.sub(old, new, text)
    text = _PUNC_RE.sub(" ", text)
    text = _DELETE_RE.sub("", text)
    return _SPACES_RE.sub(" ", text).strip()


def normalize_omnivoice_zh(text: str) -> str:
    """官方 minimax.py 的 post_process(text, "zh")：参考和识别结果都用这个。返回按字切开的文本（字之间一个空格）。"""
    text = _text_normalize_cmn(text)
    text = zhconv.convert(text, "zh-cn")
    text = text.replace(" ", "")
    text = " ".join(list(text))
    return text.lower().strip()


def score_text(hyp_text: str, ref_text: str) -> dict[str, Any]:
    """一条：识别结果（原始文本）和目标句 -> 计数。参考为空时 edit_counts 报错。"""
    ref_norm = normalize_omnivoice_zh(ref_text)
    hyp_norm = normalize_omnivoice_zh(hyp_text)
    counts = edit_counts(ref_norm, hyp_norm)
    return {
        "cer": counts.cer,
        "sub": counts.sub,
        "del": counts.dele,
        "ins": counts.ins,
        "ref_len": counts.ref_len,
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
    }


def pooled_cer_pct(rows: Iterable[Mapping[str, Any]]) -> float | None:
    """官方 log_metrics：100 * Σ(S+D+I) / Σ(参考字数)，保留 3 位。没有参考字数时为 None。"""
    rows = list(rows)
    words = sum(row["ref_len"] for row in rows)
    if words == 0:
        return None
    errors = sum(row["sub"] + row["del"] + row["ins"] for row in rows)
    return round(errors / words * 100, 3)


def mean_item_cer_pct(rows: Iterable[Mapping[str, Any]]) -> float | None:
    """逐条 CER 的平均（诊断用，不是 OmniVoice 的主数字）。"""
    values = [row["cer"] for row in rows]
    if not values:
        return None
    return round(sum(values) / len(values) * 100, 3)


Transcribe = Callable[[list[Path]], Mapping[str, Mapping[str, Any]]]


def score_run(run_dir: str | Path, transcribe: Transcribe, *, dataset: str = DATASET) -> dict[str, Any]:
    """给运行目录里的 ok 条目打分，写 scores/minimax_zh_cer.jsonl 和 minimax_zh_cer_summary.json，返回 summary。

    transcribe(wavs) 收一批 wav，返回 {wav 文件名去扩展名: {"text": ...}}（cer.transcribe_batch 的形状）。
    空音频不送 transcribe。开跑前先删旧的 summary（中途出错不留过期汇总）。
    """
    rd = RunDir(run_dir)
    (rd.path / SUMMARY_JSON).unlink(missing_ok=True)
    requests = rd.read_requests()
    if not requests:
        raise ValueError(f"{rd.requests_path} has no requests")
    for req in requests:
        meta = req.get("meta") or {}
        if meta.get("dataset") != dataset:
            raise ValueError(f"request {req.get('id')!r} is dataset {meta.get('dataset')!r}, expected {dataset!r}")
        if not isinstance(meta.get("cer_text"), str):
            raise ValueError(f"request {req.get('id')!r} has no meta.cer_text")

    latest = rd.latest_results()
    items: list[tuple[dict, Path]] = []
    not_scored: list[str] = []
    for req in requests:
        row = latest.get(req["id"]) or {}
        wav = rd.path / row["wav"] if row.get("status") == "ok" and row.get("wav") else None
        if wav is None or not wav.is_file():
            not_scored.append(req["id"])
            continue
        items.append((req, wav))

    empty = {wav.stem: is_empty_audio(wav) for _, wav in items}
    to_run = [wav for _, wav in items if not empty[wav.stem]]
    hyps = transcribe(to_run) if to_run else {}

    scored: list[dict[str, Any]] = []
    for req, wav in items:
        hyp = "" if empty[wav.stem] else ((hyps.get(wav.stem) or {}).get("text") or "")
        counts = score_text(hyp, req["meta"]["cer_text"])
        scored.append({
            "id": req["id"],
            "wav": wav.relative_to(rd.path).as_posix(),
            "cer": counts["cer"],
            "sub": counts["sub"],
            "del": counts["del"],
            "ins": counts["ins"],
            "ref_len": counts["ref_len"],
            "ref_norm": counts["ref_norm"],
            "hyp_text": hyp,
            "hyp_norm": counts["hyp_norm"],
            "empty_audio": empty[wav.stem],
        })

    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored).encode("utf-8")
    write_bytes_atomic(rd.path / SCORES_JSONL, body)
    summary: dict[str, Any] = {
        "protocol": PROTOCOL,
        "dataset": dataset,
        "run_dir": rd.path.as_posix(),
        "n_total": len(requests),
        "n_scored": len(scored),
        "n_not_scored": len(not_scored),
        "not_scored_ids": not_scored[:50],
        "n_empty_audio": sum(1 for row in scored if row["empty_audio"]),
        "comparable_to_table6": len(scored) == len(requests),
        "cer_pooled_pct": pooled_cer_pct(scored),
        "cer_item_mean_pct": mean_item_cer_pct(scored),
        "sub": sum(row["sub"] for row in scored),
        "del": sum(row["del"] for row in scored),
        "ins": sum(row["ins"] for row in scored),
        "ref_chars": sum(row["ref_len"] for row in scored),
        "asr": "paraformer-zh (pinned snapshot, d3eval.cer.open_paraformer)",
        "scores_file": SCORES_JSONL,
    }
    write_json_atomic(rd.path / SUMMARY_JSON, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m d3eval.minimax_cer", description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-uuid", default=None, help="cuda only: the card's UUID, passed to d3eval.gpu.resolve")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16, help="funasr generate batch size (OmniVoice default 16)")
    return parser


def _score_with_model(args: argparse.Namespace, device: str) -> int:
    model = open_paraformer(device, args.threads)

    def transcribe(wavs: list[Path]) -> Mapping[str, Mapping[str, Any]]:
        return transcribe_batch(model, wavs, args.batch_size)

    summary = score_run(args.run_dir, transcribe)
    print(
        f"minimax-zh CER ({PROTOCOL}): pooled {summary['cer_pooled_pct']}% "
        f"[scored {summary['n_scored']} / total {summary['n_total']}, "
        f"empty audio {summary['n_empty_audio']}, comparable to Table 6: {summary['comparable_to_table6']}]"
    )
    return 0 if summary["n_scored"] == summary["n_total"] else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (args.run_dir / "run.json").is_file():
        print(f"not a run directory (no run.json): {args.run_dir}")
        return 2
    if args.device == "cpu":
        return _score_with_model(args, "cpu")
    card = gpu.resolve(args.gpu_uuid)
    line = gpu.lock_line("score", f"{args.run_dir.as_posix()} --metrics minimax_zh_cer", card, eta="未估计")
    with gpu.device_lock(card, line, log=print):
        gpu.pin_visible(card)  # 在 import torch 之前钉住，open_paraformer 才会看到这一张卡
        return _score_with_model(args, "cuda:0")


if __name__ == "__main__":
    raise SystemExit(main())

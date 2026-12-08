import os
"""学生推理入口：一句文本（可选参考音和它的文字、上一版）-> 一个 wav。

    python -m student.say --checkpoint <学生目录> --text "要读的话" --ref-wav 参考.wav --ref-text "参考音的文字" --out 输出.wav

多角色在文本里写 <|speaker:0|>、<|speaker:1|>，--ref-wav/--ref-text 按角色顺序各给一次；point tag 直接写进文本（如 [laughs]）；
续写编辑用 --prev-wav/--prev-text 给上一版。采样缺省和评测一致（0.7/0.7/top-k 30）。走的是 teacher.batch_generate，
所以拆字、tower LoRA、长度上限、GPU 锁都和评测同一条路；中间运行目录放在输出旁边的 <out>.run/。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m student.say")
    p.add_argument("--checkpoint", required=True, help="Local student dir or HF repo id (e.g. NCYG/drama3-gemma4-e2b-v4)")
    p.add_argument("--teacher", default=None, help="Optional local path or HF repo id overriding teacher_checkpoint")
    p.add_argument("--gemma", default=None, help="Optional local path or HF repo id overriding gemma_checkpoint")
    p.add_argument("--text", required=True)
    p.add_argument("--ref-wav", action="append", default=[])
    p.add_argument("--ref-text", action="append", default=[])
    p.add_argument("--prev-wav")
    p.add_argument("--prev-text")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    if args.teacher:
        os.environ["D3_TEACHER_DIR"] = args.teacher
    if args.gemma:
        os.environ["D3_GEMMA_DIR"] = args.gemma
    from student.runtime import resolve_checkpoint_ref
    args.checkpoint = resolve_checkpoint_ref(args.checkpoint, role="student")
    if len(args.ref_wav) != len(args.ref_text):
        p.error("--ref-wav and --ref-text come in pairs")
    if bool(args.prev_wav) != bool(args.prev_text):
        p.error("--prev-wav and --prev-text come together")
    from teacher import batch_generate

    run = args.out.with_name(args.out.name + ".run")
    if run.exists():
        shutil.rmtree(run)  # 自己的中间目录：每次重来
    run.mkdir(parents=True)
    request = {
        "id": args.out.stem,
        "text": args.text,
        "references": [{"audio_path": str(Path(w).resolve()), "text": t} for w, t in zip(args.ref_wav, args.ref_text)],
        "previous_takes": [{"audio_path": str(Path(args.prev_wav).resolve()), "text": args.prev_text}] if args.prev_wav else [],
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                     "max_new_tokens": None, "epsilon_cutoff": None},
        "meta": {"dataset": "say", "cer_text": args.text},  # 留着 cer_text：输出目录能直接 d3eval.score
    }
    (run / "input.jsonl").write_text(json.dumps(request, ensure_ascii=False) + "\n", encoding="utf-8")
    argv2 = ["--requests", str(run / "input.jsonl"), "--out", str(run), "--checkpoint", args.checkpoint]
    if args.seed is not None:
        argv2 += ["--seed", str(args.seed)]
    code = batch_generate.main(argv2)
    wav = run / "wavs" / f"{args.out.stem}.wav"
    if code != 0 or not wav.is_file():
        print(f"generation failed (exit {code}); see {run}", file=sys.stderr)
        return code or 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(wav, args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

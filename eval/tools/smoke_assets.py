"""Smoke test for the d3-eval assets on one GPU (default A100; --gpu-uuid picks the card). Takes that card's GPU lock; run it explicitly.

Steps (default: all, in this order):
  matmul  CUDA matmul on the card, checked against the CPU result; the card's arch (sm_80 on the A100) must be in the arch list
  asr     the unmodified official run_wer.py (paraformer-zh, zh) on one test-zh ground-truth wav
  utmos   UTMOS utmos.jit on the same wav, following the model card (16 kHz, int16, shape (1, T))
  sim     the official ECAPA-over-WavLM SIM model built and loaded from wavlm_large_finetune.pth,
          with a state-dict key audit, then one official verification() call on the same wav

The lock is the chosen card's own file (A100: D:\\drama3_data\\locks\\a100.lock). It is created
exclusively, never taken from another holder, and removed on exit (only our own line), including on
failure. A lock whose holder pid is gone stops the wait at once and must be removed by hand.

Usage: python -X utf8 eval/tools/smoke_assets.py [--steps matmul,asr,utmos,sim] [--gpu-uuid UUID] [--lock-minutes 40]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d3eval.fetch import apply_direct_env, direct_env  # noqa: E402
from d3eval import gpu  # noqa: E402
from d3eval.paths import layout  # noqa: E402
from d3eval.s3prl_hub import use_local_s3prl_hub  # noqa: E402  (no torch import at module level)

# torch is imported inside the steps, and main() pins the card (gpu.pin_visible) before the first step runs.
WORK = Path("D:/drama3_repo/.tmp/d3-eval/assets/smoke")
STEPS = ["matmul", "asr", "utmos", "sim"]
# 每一步按哪个指标的显存门槛算（门槛表在 d3eval/gpu.py）。matmul 最小，按 cer 的门槛算。
SMOKE_METRIC_OF_STEP = {"matmul": "cer", "asr": "cer", "utmos": "utmos", "sim": "sim"}


def require_card(card: gpu.GpuDevice, need_bytes: int) -> None:
    """pin 之后 import torch，核对卡在、名字对、空闲显存够（所需＋2 GiB）。不对就抛 GpuError，main 里转成退出，一步都不跑。"""
    import torch

    gpu.check_card(torch, card, need_bytes)


def first_test_line(testset: Path) -> tuple[str, str, Path]:
    """First zh/meta.lst line whose ground-truth wav exists: (utt, infer text, gt wav).

    Lines are utt|prompt_text|prompt_wav|infer_text. The ground truth is the optional fifth field, or else
    zh/wavs/<utt>.wav. That second rule is inferred from zh/non_para_reconstruct_meta.lst, whose explicit
    fifth fields all point at zh/wavs/<X>.wav for a meta.lst utt X with the same text (see check_testset.py).
    """
    meta = testset / "zh" / "meta.lst"
    for raw in meta.read_text(encoding="utf-8").splitlines():
        fields = raw.strip().split("|")
        if len(fields) < 4 or not fields[0]:
            continue
        if len(fields) == 5:
            gt = Path(fields[4]) if os.path.isabs(fields[4]) else testset / "zh" / fields[4]
        else:
            gt = testset / "zh" / "wavs" / f"{fields[0]}.wav"
        if gt.is_file():
            return fields[0], fields[3], gt
    raise RuntimeError(f"no line in {meta} with an existing ground-truth wav")


def step_matmul(results: dict, card: gpu.GpuDevice) -> None:
    import torch

    count = torch.cuda.device_count()
    assert count == 1, f"expected exactly one visible device, saw {count}"
    name = torch.cuda.get_device_name(0)
    assert card.matches(name), f"visible device is {name!r}, not the {card.name}"
    arch = torch.cuda.get_arch_list()
    assert card.arch in arch, f"{card.arch} missing from arch list {arch}"
    torch.manual_seed(0)
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    on_gpu = (a.cuda() @ b.cuda()).cpu()
    cpu = a @ b
    torch.cuda.synchronize()
    diff = (on_gpu - cpu).abs().max().item()
    assert diff < 1e-2, f"GPU matmul disagrees with CPU by {diff}"
    results["matmul"] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "arch": card.arch,
        "arch_in_arch_list": True,
        "max_abs_diff_vs_cpu": diff,
    }


def step_asr(lay, results: dict, utt: str, text: str, gt: Path) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    in_file = WORK / "asr_in.txt"
    out_file = WORK / "asr_out.tsv"
    if out_file.exists():
        out_file.unlink()
    in_file.write_text(f"{gt}|{text}\n", encoding="utf-8")
    # direct: the ASR subprocess (funasr, ModelScope) must not reach for the proxy either.
    # PYTHONDONTWRITEBYTECODE keeps __pycache__ out of the official repo.
    env = {**direct_env(), **lay.cache_env(), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "run_wer.py", str(in_file), str(out_file), "zh"],
        cwd=str(lay.official_dir), env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    )
    (WORK / "asr_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (WORK / "asr_stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"official run_wer.py failed with {proc.returncode}: {proc.stderr[-800:]}")
    fields = out_file.read_text(encoding="utf-8").strip().split("\t")
    results["asr"] = {
        "utt": utt,
        "reference_text": fields[2],
        "hypothesis_text": fields[3],
        "wer": float(fields[1]),
        "stderr_bytes": len(proc.stderr),
    }


def step_utmos(lay, results: dict, gt: Path) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(gt), dtype="int16")
    if wav.ndim == 2:
        wav = wav[:, 0]
    if sr != 16000:
        wav = np.clip(resample_poly(wav.astype(np.float32), 16000, sr), -32768, 32767).astype(np.int16)
        sr = 16000
    model = torch.jit.load(str(lay.utmos_jit)).to(torch.device("cuda"))
    x = torch.tensor(wav).unsqueeze(0).cuda()
    with torch.no_grad():
        mos = model(x).item()
    results["utmos"] = {"mos": mos, "input_samples": int(wav.shape[0]), "sample_rate": sr}


def audit_state_dict(model, state_dict: dict) -> dict:
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    return {
        "model_keys": len(model_keys),
        "ckpt_keys": len(ckpt_keys),
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "missing_first": missing[:5],
        "unexpected_first": unexpected[:5],
    }


def prompt_pair(testset: Path, utt: str) -> tuple[Path, Path]:
    """Prompts for the discrimination check: one from utt's own speaker, one from a different speaker.

    Speaker = the part of a name before the first '-' (10002287 in 10002287-00000095). The same-speaker
    prompt is the one zh/meta.lst gives utt; the other-speaker prompt is the first prompt in that list
    whose name belongs to another speaker.
    """
    meta = testset / "zh" / "meta.lst"
    rows = [raw.strip().split("|") for raw in meta.read_text(encoding="utf-8").splitlines() if raw.strip()]
    speaker = utt.split("-")[0]
    same = next(r[2] for r in rows if len(r) >= 3 and r[0] == utt)
    other = next(r[2] for r in rows if len(r) >= 3 and Path(r[2]).name.split("-")[0] != speaker)
    if Path(same).name.split("-")[0] != speaker:
        raise RuntimeError(f"prompt {same} for {utt} is not from the same speaker")
    paths = (testset / "zh" / same, testset / "zh" / other)
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"prompt wav missing: {path}")
    return paths


def step_sim(lay, results: dict, utt: str, gt: Path) -> None:
    import torch

    # s3prl reads Path.home() when it is imported, so USERPROFILE must point at O: first.
    for key, value in lay.sim_env().items():
        os.environ[key] = value
    official_sv = lay.official_dir / "thirdparty" / "UniSpeech" / "downstreams" / "speaker_verification"
    sys.dont_write_bytecode = True  # the official imports below must not leave __pycache__ in the official repo
    # speaker_verification/ contains select.py, which shadows the stdlib select module. torch (imported at the
    # top of this function) has already loaded socket and select, so inserting the path here is safe.
    sys.path.insert(0, str(official_sv))
    use_local_s3prl_hub(lay)
    from models.ecapa_tdnn import ECAPA_TDNN_SMALL  # official code, unmodified

    model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
    import s3prl  # the hub copy, loaded by torch.hub inside the call above

    state = torch.load(str(lay.sim_ckpt), map_location="cpu")
    audit = audit_state_dict(model, state["model"])
    # Same call the official init_model makes; strict=False, so the audit above is the real check.
    load = model.load_state_dict(state["model"], strict=False)
    audit["load_state_dict_missing"] = len(load.missing_keys)
    audit["load_state_dict_unexpected"] = len(load.unexpected_keys)

    import verification as official_verification  # noqa: E402 - official file, unmodified

    def pair_sim(wav_a: Path, wav_b: Path) -> float:
        value, _ = official_verification.verification(
            "wavlm_large", str(wav_a), str(wav_b), use_gpu=True, checkpoint=None, model=model, device="cuda:0"
        )
        return float(value.cpu().item())

    same_prompt, other_prompt = prompt_pair(lay.testset_dir, utt)
    results["sim"] = {
        "self_similarity": pair_sim(gt, gt),  # pipeline check only: an embedding is always 1.0 against itself
        "same_speaker": {"prompt": str(same_prompt), "sim": pair_sim(gt, same_prompt)},
        "other_speaker": {"prompt": str(other_prompt), "sim": pair_sim(gt, other_prompt)},
        "s3prl_file": s3prl.__file__,
        "torch_hub_s3prl": "redirected to the local hub copy (source='local'); GitHub not used",
        "state_dict_audit": audit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", default=",".join(STEPS))
    parser.add_argument(
        "--gpu-uuid",
        metavar="UUID",
        help=f"which card (default the A100, {gpu.A100_UUID}); the environment variable {gpu.GPU_UUID_ENV} works too",
    )
    parser.add_argument("--lock-minutes", type=int, default=40, help="ETA written into the lock line")
    parser.add_argument("--lock-wait-minutes", type=int, default=60,
                        help="how long to wait for someone else's lock before giving up")
    args = parser.parse_args(argv)
    wanted = [s.strip() for s in args.steps.split(",") if s.strip()]
    if set(wanted) - set(STEPS):
        parser.error(f"unknown steps {sorted(set(wanted) - set(STEPS))}")
    try:
        card = gpu.resolve(args.gpu_uuid)
    except gpu.UnknownGpu as exc:
        parser.error(str(exc))

    lay = layout()
    apply_direct_env()  # nothing this script starts may use the proxy: NO_PROXY=* for libraries too
    os.environ.update(lay.cache_env())  # every cache and temp dir on D:, before any library import
    results: dict = {}
    eta = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + args.lock_minutes * 60))
    line = gpu.lock_line("工单A assets", "冒烟：matmul + 官方 run_wer ASR + UTMOS + 官方 SIM 加载", card, eta=eta)
    try:
        with gpu.device_lock(card, line, timeout_s=args.lock_wait_minutes * 60, log=print):
            gpu.pin_visible(card)  # before any torch import: the steps below import it
            if wanted:
                require_card(card, gpu.metric_need_bytes([SMOKE_METRIC_OF_STEP[step] for step in wanted]))  # 不够就在第一步之前退出
            if "matmul" in wanted:
                step_matmul(results, card)
            if {"asr", "utmos", "sim"} & set(wanted):
                utt, text, gt = first_test_line(lay.testset_dir)
                results["sample"] = {"utt": utt, "gt_wav": str(gt)}
            if "asr" in wanted:
                step_asr(lay, results, utt, text, gt)
            if "utmos" in wanted:
                step_utmos(lay, results, gt)
            if "sim" in wanted:
                step_sim(lay, results, utt, gt)
    except (gpu.LockTimeout, gpu.LockStale, gpu.LockMismatch, gpu.GpuError) as exc:
        raise SystemExit(str(exc)) from exc
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "smoke-result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

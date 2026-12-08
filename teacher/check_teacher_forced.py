"""Teacher-forced check of the int4 teacher (ticket 02). Run on the A100 by the coordinator.

Greedy-generates three takes with Engine.synthesize, then runs forward_targets on each
(prompt + the generated codes) and compares the teacher-forced argmax with the generated frame
at every position. Every case also gets a one-frame control: the same argmax compared with the
generated frames shifted one frame up and down. report.json holds, per case, the argmax agreement
per output, the control, the number of distinct main tokens, every mismatch with its margin and
gap (and their spreads over all misses), shapes, dtypes, bytes, forward time and a verdict. It is
rewritten after every case. sample.pt holds the first case's tensors.

    python teacher/check_teacher_forced.py --checkpoint <teacher dir> --out <dir>
    python teacher/check_teacher_forced.py --checkpoint fake --out <dir>
    python -m teacher.check_teacher_forced --checkpoint fake --out <dir>

Verdict per case: "pass" only when all three hold, otherwise "inconclusive" with the first
condition that failed in verdict_reason:
  - the aligned agreement, pooled over the ten outputs, is at least ALIGNED_MIN (0.95);
  - the main-token agreement is at least CONTROL_GAP (0.5) above its one-frame control;
  - the generated frames use at least MIN_DISTINCT_MAIN (8) distinct main tokens.
The report's verdict is "pass" only if every case passed and all cases ran.

The real run takes the A100 lock (teacher/gpu_lock.py) and loads the teacher with Engine.load.
"fake" builds a random tiny model in the fish_omni layout with a stand-in codec and runs on CPU;
the tests use the same builder.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a file (python -I too): the repo root is not on sys.path yet

from fish_speech.models.text2semantic.fish_omni import generate as fish_generate  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.config import (  # noqa: E402
    AudioDecoderConfig,
    FishOmniConfig,
    FishOmniTextConfig,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder  # noqa: E402

from teacher import teacher_forced as tf  # noqa: E402
from teacher.engine import CODEC_POSITIONS_PER_FRAME, MAX_CODEC_FRAMES, Engine, SynthesisRequest, Take  # noqa: E402
from teacher.gpu_lock import A100_UUID, gpu_lock  # noqa: E402

NUM_CODEBOOKS = 10
TINY_SEMANTIC_START = 32
TINY_EOS = 2
TINY_HOP = 160  # samples per frame of the stand-in codec
TINY_RATE = 16000

VOICE_MANIFEST = Path("D:/drama3_data/voices/preset/platform/manifest.json")
TICKET = "02"
FAKE_MAX_FRAMES = 40
REFERENCE_SAMPLE_RATE = 16000
MISMATCH_LIMIT = 50  # mismatches written per case; the counts and spreads are always over all of them
ALIGNED_MIN = 0.95  # pooled over the ten outputs: share of positions where the argmax equals the generated frame
CONTROL_GAP = 0.5  # main-token agreement minus its one-frame control must reach this
MIN_DISTINCT_MAIN = 8  # generated frames must use this many distinct main tokens for the control to count

CASE_TEXTS = (
    ("short", "今天天气很好，我们去公园散步吧。", False),
    ("clone", "这一段用参考音色来读，我们听听它像不像原来的声音。", True),
    (
        "long",
        "夜深了，窗外的风慢慢停下来。她把书合上，想起白天那封没有回信的信。"
        "明天还要早起，可她还是忍不住又看了一眼手机，屏幕上什么也没有。",
        False,
    ),
)


def tiny_config(head_width: int = 8) -> FishOmniConfig:
    """A fish_omni config small enough for CPU tests. The semantic band has head_width ids,
    as the real one has as many ids as the codebook heads are wide (4096)."""
    semantic_end = TINY_SEMANTIC_START + head_width - 1
    text = FishOmniTextConfig(
        vocab_size=semantic_end + 9,  # the backbone embeds the band ids too
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        rms_norm_eps=1e-6,
        max_position_embeddings=1024,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
    )
    audio = AudioDecoderConfig(
        dim=16,
        intermediate_size=32,
        n_head=2,
        n_local_heads=1,
        head_dim=8,
        norm_eps=1e-6,
        rope_base=10000.0,
        rotary_percent=0.5,
        vocab_size=head_width,
        num_codebooks=NUM_CODEBOOKS,
        shared_enrichment_layers=2,
        vq_backbone_codebooks=1,
    )
    return FishOmniConfig(
        text=text,
        audio_decoder=audio,
        semantic_start_token_id=TINY_SEMANTIC_START,
        semantic_end_token_id=semantic_end,
        eos_token_id=TINY_EOS,
    )


def build_tiny_model(seed: int = 0, head_width: int = 8, *, dtype=torch.float32) -> FishOmniModel:
    """Random weights (normal, std 0.1) in the fish_omni layout; fp32 unless told otherwise."""
    torch.manual_seed(seed)
    config = tiny_config(head_width)
    backbone = FishOmniBackbone(config.text, dtype=dtype)
    audio_decoder = FishOmniAudioDecoder(config, dtype=dtype)
    with torch.no_grad():
        for parameter in [*backbone.parameters(), *audio_decoder.parameters()]:
            parameter.normal_(0, 0.1)
    tokenizer = CharTokenizer(config)
    return FishOmniModel(config, backbone, audio_decoder, tokenizer).eval()


class CharTokenizer:
    """One id per character (ids 3..29, clear of eos and the band), plus the three special
    tokens build_drama3_prompt checks."""

    def __init__(self, config: FishOmniConfig) -> None:
        head_width = config.audio_decoder.vocab_size
        self.special = {
            "<|semantic:0|>": config.semantic_start_token_id,
            f"<|semantic:{head_width - 1}|>": config.semantic_end_token_id,
            "<|im_end|>": config.eos_token_id,
        }

    def token_to_id(self, token: str) -> int | None:
        return self.special.get(token)

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=[3 + ord(char) % 27 for char in text])


class _StandInQuantizer:
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return indices[:, :1].float().repeat_interleave(CODEC_POSITIONS_PER_FRAME, dim=-1)


class _StandInDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.gain * latents.repeat_interleave(TINY_HOP // CODEC_POSITIONS_PER_FRAME, dim=-1)


class StandInCodec(nn.Module):
    """Stands in for the DAC codec: T frames of codes decode to T * TINY_HOP samples, and
    reference audio encodes to zero codes with one frame per TINY_HOP samples."""

    sample_rate = TINY_RATE

    def __init__(self) -> None:
        super().__init__()
        self.quantizer = _StandInQuantizer()
        self.decoder = _StandInDecoder()

    def encode(self, audio: torch.Tensor, lengths: torch.Tensor):
        frames = -(-audio.shape[-1] // TINY_HOP)
        return torch.zeros(1, NUM_CODEBOOKS, frames, dtype=torch.long), lengths


def fake_engine(seed: int = 0, head_width: int = 8) -> Engine:
    model = build_tiny_model(seed, head_width)
    info = {"checkpoint": "fake", "device": "cpu", "torch": torch.__version__}
    return Engine.from_parts(model, model.tokenizer, StandInCodec(), info)


@dataclass(frozen=True)
class Case:
    name: str
    text: str
    references: tuple = ()  # Take objects; empty for a plain request


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def judge(
    *, frames: int, distinct_main: int, aligned_rate: float | None, main_rate: float | None, control_rate: float | None
) -> tuple[str, str]:
    """(verdict, reason) of one case: "pass" only if the aligned rate, the gap over the one-frame
    control and the diversity all hold; otherwise "inconclusive", with the first condition that
    failed. Pure: the thresholds are the module constants."""
    if frames < 2 or main_rate is None or control_rate is None:
        return "inconclusive", f"{frames} generated frame(s): the one-frame control has no overlapping positions"
    if aligned_rate is None or aligned_rate < ALIGNED_MIN:
        return "inconclusive", f"aligned agreement {aligned_rate} is below {ALIGNED_MIN}"
    if distinct_main < MIN_DISTINCT_MAIN:
        return "inconclusive", f"{distinct_main} distinct main tokens; the control needs {MIN_DISTINCT_MAIN}"
    if main_rate - control_rate < CONTROL_GAP:
        return (
            "inconclusive",
            f"main-token agreement {main_rate:.4f} is not {CONTROL_GAP} above the one-frame control {control_rate:.4f}",
        )
    return (
        "pass",
        f"aligned {aligned_rate:.4f}; main {main_rate:.4f} against one-frame control {control_rate:.4f}; "
        f"{distinct_main} distinct main tokens",
    )


def one_frame_control(targets: tf.Targets, frames: torch.Tensor) -> dict[str, dict]:
    """Per output, the better of the two one-frame shifts (frame k against frame k - 1 or k + 1).
    A target that is one frame off would look like this, so the aligned rate has to beat it."""
    shifts = (-1, 1)
    counts = {shift: tf.shifted_agreement(targets, frames, shift) for shift in shifts}
    control = {}
    for name in counts[-1]:
        shift = max(shifts, key=lambda candidate: counts[candidate][name][0])
        matched, compared = counts[shift][name]
        control[name] = {
            "matched": matched,
            "compared": compared,
            "rate": matched / compared if compared else None,
            "shift": shift,
        }
    return control


def _spread(values: list[float]) -> dict | None:
    return {"max": max(values), "median": statistics.median(values)} if values else None


def mismatch_summary(mismatches: list[dict]) -> dict:
    """Over every miss, not only the ones written out: the count per output, and the spread of the
    gap (top choice's logit minus the generated id's logit) and of the margin (top1 minus top2)."""
    return {
        "by_output": dict(Counter(miss["output"] for miss in mismatches)),
        "gap": _spread([miss["gap"] for miss in mismatches if miss["gap"] is not None]),
        "margin": _spread([miss["margin"] for miss in mismatches]),
    }


def stored_tensors(targets: tf.Targets) -> dict[str, torch.Tensor]:
    return {
        "hidden": targets.hidden,
        "main_logits": targets.main_logits,
        "main_ids": targets.main_ids,
        "codebook_logits": targets.codebook_logits,
        "frame_rows": targets.frame_rows,
        "main_rows": targets.main_rows,
        "codebook_rows": targets.codebook_rows,
    }


def _case_report(
    case: Case,
    result,
    targets: tf.Targets,
    frames: torch.Tensor,
    agreement: tf.Agreement,
    control: dict,
    *,
    stored: dict,
    generate_s: float,
    forward_s: float,
) -> dict:
    rows, width = targets.hidden.shape
    # the ticket's estimate: hidden and main logits at two bytes each
    estimate = (rows * width + (targets.frames + 1) * targets.main_logits.shape[1]) * 2
    matched = sum(agreement.matched.values())
    compared = sum(agreement.compared.values())
    aligned_rate = matched / compared if compared else None
    main_compared = agreement.compared["code0"]
    main_rate = agreement.matched["code0"] / main_compared if main_compared else None
    distinct = int(torch.unique(frames[:, 0]).numel()) if frames.shape[0] else 0
    verdict, reason = judge(
        frames=targets.frames,
        distinct_main=distinct,
        aligned_rate=aligned_rate,
        main_rate=main_rate,
        control_rate=control["code0"]["rate"],
    )
    return {
        "name": case.name,
        "text": case.text,
        "references": len(case.references),
        "prompt_rows": targets.prompt_rows,
        "frames": targets.frames,
        "finish_reason": result.finish_reason,
        "generate_s": round(generate_s, 3),
        "forward_s": round(forward_s, 3),
        "tensors": {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "bytes": tensor_bytes(tensor)}
            for name, tensor in stored.items()
        },
        "bytes": {
            "measured": sum(tensor_bytes(tensor) for tensor in stored.values()),
            "measured_hidden_and_main": tensor_bytes(targets.hidden) + tensor_bytes(targets.main_logits),
            "estimate_hidden_and_main_bf16": estimate,
        },
        "agreement": {
            name: {
                "compared": agreement.compared[name],
                "matched": agreement.matched[name],
                "rate": agreement.matched[name] / agreement.compared[name] if agreement.compared[name] else None,
            }
            for name in agreement.compared
        },
        "aligned": {"matched": matched, "compared": compared, "rate": aligned_rate},
        "distinct_main_tokens": distinct,
        "control": control,
        "mismatch_count": len(agreement.mismatches),
        "mismatch_summary": mismatch_summary(agreement.mismatches),
        "mismatches": agreement.mismatches[:MISMATCH_LIMIT],
        "verdict": verdict,
        "verdict_reason": reason,
    }


def _write_report(
    out_dir: Path, reports: list[dict], total: int, *, engine: Engine, voice: dict | None, max_new_tokens: int
) -> dict:
    totals: dict[str, list[int]] = {}
    for case in reports:
        for name, counts in case["agreement"].items():
            totals.setdefault(name, [0, 0])
            totals[name][0] += counts["matched"]
            totals[name][1] += counts["compared"]
    complete = len(reports) == total
    passed = bool(reports) and complete and all(case["verdict"] == "pass" for case in reports)
    report = {
        "ticket": TICKET,
        "engine": engine.info(),
        "voice": voice,
        "max_new_tokens": max_new_tokens,
        "criteria": {
            "aligned_min": ALIGNED_MIN,
            "main_gap_over_one_frame_control_min": CONTROL_GAP,
            "min_distinct_main_tokens": MIN_DISTINCT_MAIN,
        },
        "cases_total": total,
        "cases_done": len(reports),
        "complete": complete,
        "verdict": "pass" if passed else "inconclusive",
        "cases": reports,
        "agreement_total": {
            name: {"matched": matched, "compared": compared} for name, (matched, compared) in totals.items()
        },
        "sample": "sample.pt" if reports else None,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_checks(engine: Engine, cases: list[Case], out_dir: Path, *, voice: dict | None, max_new_tokens: int) -> dict:
    """Greedy-generate each case, run the teacher-forced forward on what it wrote, compare and judge
    it. report.json is written before the first case and again after every case, and sample.pt
    after the first, so a failing later case keeps the earlier ones. Returns the final report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    config = engine.model.config
    device = engine.model.device
    reports: list[dict] = []

    def write_report() -> dict:
        return _write_report(out_dir, reports, len(cases), engine=engine, voice=voice, max_new_tokens=max_new_tokens)

    report = write_report()
    for case in cases:
        request = SynthesisRequest(
            text=case.text,
            references=list(case.references),
            temperature=1.0,
            top_p=1.0,
            top_k=1,
            epsilon_cutoff=0.0,  # reference sampling with the argmax fallback: greedy
            max_new_tokens=max_new_tokens,
        )
        started = time.perf_counter()
        result = engine.synthesize(request)
        generate_s = time.perf_counter() - started

        prompt = fish_generate.build_drama3_prompt(
            case.text,
            engine.tokenizer,
            config,
            [take.text for take in case.references],
            [take.codes for take in case.references],
            (),
        )
        codes = result.codes  # [N, T] long, CPU
        # the generated rows as generate_drama3 wrote them: main token, then codes 0..N-1
        frames = torch.cat((codes[:1] + config.semantic_start_token_id, codes)).T
        _sync(device)
        started = time.perf_counter()
        targets = tf.forward_targets(engine.model, prompt, codes, codebooks=True)
        _sync(device)
        forward_s = time.perf_counter() - started
        agreement = tf.argmax_agreement(
            targets, frames, eos_id=config.eos_token_id, finished_by_eos=result.finish_reason == "eos"
        )
        control = one_frame_control(targets, frames)
        stored = stored_tensors(targets)
        if not reports:
            sample = {"name": case.name, "text": case.text, "prompt": prompt, "codes": codes, **stored}
            torch.save(sample, out_dir / "sample.pt")
        reports.append(
            _case_report(
                case,
                result,
                targets,
                frames,
                agreement,
                control,
                stored=stored,
                generate_s=generate_s,
                forward_s=forward_s,
            )
        )
        report = write_report()
    return report


def fake_cases(engine: Engine) -> list[Case]:
    seconds = np.arange(REFERENCE_SAMPLE_RATE) / REFERENCE_SAMPLE_RATE
    wave = (0.1 * np.sin(2 * np.pi * 220 * seconds)).astype(np.float32)
    reference = Take(text="参考", codes=engine.encode_audio(wave, REFERENCE_SAMPLE_RATE))
    return [Case(name, text, (reference,) if clone else ()) for name, text, clone in CASE_TEXTS]


def pick_voice(manifest: Path) -> dict:
    """The usable voice with the smallest id: not silent, with a transcript, 3 to 12 seconds long."""
    voices = json.loads(manifest.read_text(encoding="utf-8"))["voices"]
    usable = [
        voice
        for voice in voices
        if not voice.get("silent")
        and voice.get("ref_text")
        and 3.0 <= float(voice.get("duration_sec") or 0) <= 12.0
        and Path(voice["audio_path"]).is_file()
    ]
    if not usable:
        raise RuntimeError(f"no usable voice in {manifest}")
    voice = min(usable, key=lambda item: item["id"])
    return {key: voice[key] for key in ("id", "name", "languageCode", "audio_path", "duration_sec", "ref_text")}


def real_cases(engine: Engine, voice: dict) -> list[Case]:
    audio, rate = sf.read(voice["audio_path"], dtype="float32")
    reference = Take(text=voice["ref_text"], codes=engine.encode_audio(audio, rate))
    return [Case(name, text, (reference,) if clone else ()) for name, text, clone in CASE_TEXTS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Teacher-forced check of the int4 teacher (ticket 02).")
    parser.add_argument("--checkpoint", required=True, help="teacher directory, or 'fake' for the CPU stand-in")
    parser.add_argument("--out", required=True, type=Path, help="directory for report.json and sample.pt")
    parser.add_argument("--manifest", type=Path, default=VOICE_MANIFEST, help="voice manifest for the clone case")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.checkpoint == "fake":
        engine = fake_engine()
        report = run_checks(engine, fake_cases(engine), args.out, voice=None, max_new_tokens=FAKE_MAX_FRAMES)
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", A100_UUID)  # by UUID: nvidia-smi and CUDA order differ
        with gpu_lock(f"ticket {TICKET} teacher-forced check", eta_minutes=60, ticket=TICKET):
            engine = Engine.load(args.checkpoint, device="cuda:0")
            voice = pick_voice(args.manifest)
            report = run_checks(
                engine, real_cases(engine, voice), args.out, voice=voice, max_new_tokens=MAX_CODEC_FRAMES
            )
    summary = {name: f"{v['matched']}/{v['compared']}" for name, v in report["agreement_total"].items()}
    print(json.dumps({"out": str(args.out), "verdict": report["verdict"], "agreement": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""接线自检：学生 passthrough（教师 backbone，投影恒等）与教师在四项能力的请求上逐位置比较。

每条请求：
- 教师生成帧；学生用同一种子生成的帧须完全相同（判定）；
- 推理路径：学生的 forward_targets 与教师的 forward_targets 逐位置一致（判定）；
- 训练路径（整段、input_pos=None、不带 cache，autograd 开、关各一次）：学生与教师自己的无 cache 整段前向
  + heads_from_hidden 逐位置一致（判定）；
- 输入拼装：student/inputs.py 的 training_inputs 与按公式手算的结果在 1e-6 内一致（判定）；
- 反例（输入错开一行、去掉 final norm）必须抓住：至少一项出现 argmax 不一致（只超 tol 不算）；
- 只记不判：教师无 cache 与 forward_targets 的差（int4 的数值本底）。
判定的 tol 默认 1e-3：argmax 全部一致且最大绝对差不超过 tol。

    python -m student.wiring_check --checkpoint <教师目录> --requests <requests.json> --out <目录> [--device cuda:0]
"""

import argparse
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

from teacher.gpu_lock import A100_UUID


def _device_arg(argv: list[str]) -> str:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--device", default="cuda:0")
    return pre.parse_known_args(argv)[0].device


# import torch 之前设好（照 teacher 的 CLI 约定）：CUDA 按 UUID 指定，nvidia-smi 与 CUDA 的编号不同
os.environ.setdefault("TRITON_CACHE_DIR", "D:/drama3_data/cache/triton")
if _device_arg(sys.argv[1:]).startswith("cuda"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", A100_UUID)

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from torch import nn  # noqa: E402

from fish_speech.models.text2semantic.fish_omni import generate as fish_generate  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import RESIDUAL_CODEBOOK_SIZE  # noqa: E402
from student.backbone import StudentBackbone, student_model  # noqa: E402
from student.inputs import formula_inputs, training_inputs  # noqa: E402
from teacher.engine import (  # noqa: E402
    Engine,
    SynthesisRequest,
    Take,
    _fish_commit,
    cap_device_memory,
    gpu_headroom_gib,
    load_codec,
)
from teacher.gpu_lock import gpu_lock  # noqa: E402
from teacher.identity import read_revision  # noqa: E402
from teacher.load import load_teacher  # noqa: E402
from teacher.teacher_forced import forward_targets, heads_from_hidden  # noqa: E402

ABILITIES = ("voice_cloning", "multi_speaker", "point_tag", "continuation_editing")
NAMES = ("hidden", "main", "codebook")
PATHS = (("推理 cache", "inference"), ("训练 autograd", "training_autograd"), ("训练 no_grad", "training_no_grad"))
CONTROLS = (("反例 输入错位", "shifted_input"), ("反例 去 final norm", "no_final_norm"))
SEED = 1234  # 教师生成与学生生成用同一个种子
INPUT_TOL = 1e-6  # 输入拼装与手算公式的容差（bf16 下要求逐位相等）
LOCK_ETA_MINUTES = 45


def load_requests(path) -> list[dict]:
    """读请求列表；缺任何一项能力就报错（在加载教师之前）。"""
    requests = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [ability for ability in ABILITIES if not any(item["ability"] == ability for item in requests)]
    if missing:
        raise ValueError(f"请求缺少能力：{', '.join(missing)}")
    return requests


def _takes(engine, items) -> list[Take]:
    """参考音频 -> Take，codes 由教师的 codec 编码。"""
    takes = []
    for item in items:
        wav, rate = sf.read(str(item["audio_path"]), dtype="float32")
        takes.append(Take(text=item["text"], codes=engine.encode_audio(wav, rate)))
    return takes


def _outputs(hidden, main, codebook) -> tuple:
    """比较用的三项输出：float、CPU；码本只取合法的前 RESIDUAL_CODEBOOK_SIZE 列。"""
    codebook = codebook.detach().float().cpu()
    legal = min(RESIDUAL_CODEBOOK_SIZE, codebook.shape[-1])
    return hidden.detach().float().cpu(), main.detach().float().cpu(), codebook[..., :legal]


def _compare(reference: tuple, candidate: tuple, tol: float) -> dict:
    """逐项记最大绝对差和 argmax 不一致的位置数；通过 = 全部 argmax 一致且最大绝对差不超过 tol。"""
    result = {}
    for name, ref, got in zip(NAMES, reference, candidate):
        if ref.shape != got.shape:
            raise ValueError(f"{name} 形状不同：{tuple(ref.shape)} 对 {tuple(got.shape)}")
        positions = ref.argmax(-1)
        result[name] = {
            "max_abs_diff": float((ref - got).abs().max()) if ref.numel() else 0.0,
            "argmax_mismatch": int((positions != got.argmax(-1)).sum()),
            "positions": int(positions.numel()),
        }
    result["pass"] = all(result[n]["argmax_mismatch"] == 0 and result[n]["max_abs_diff"] <= tol for n in NAMES)
    return result


def _control(reference: tuple, candidate: tuple, tol: float) -> dict:
    """反例的结果：抓住 = 至少一项出现 argmax 不一致（只超 tol 不算）。"""
    result = _compare(reference, candidate, tol)
    result["caught"] = any(result[name]["argmax_mismatch"] > 0 for name in NAMES)
    return result


@contextmanager
def _without_backbone_cache(backbone):
    """训练时的学生没有 cache。fish 的 backbone 只要 max_seq_len > 0 就写 cache（input_pos=None 也一样），
    这里临时置 0，让整段前向和训练时一样不带 cache。"""
    saved = backbone.max_seq_len
    backbone.max_seq_len = 0
    try:
        yield
    finally:
        backbone.max_seq_len = saved


class _Unnormalized(nn.Module):
    """反例用的 final norm：恒等映射，只保留 weight（backbone 的 run_layers 用它查设备）。"""

    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.weight = norm.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@contextmanager
def _without_final_norm(backbone):
    norm = backbone.model.norm
    backbone.model.norm = _Unnormalized(norm)
    try:
        yield
    finally:
        backbone.model.norm = norm


def _prepare_caches(model, length: int) -> None:
    """换模型前先重新分配 cache（学生与教师共用 backbone 和 tower），让 cache_capacity 与缓冲区一致。"""
    model.cache_capacity = 0
    fish_generate.ensure_drama3_caches(model, length)


def _forward_outputs(model, prompt, codes) -> tuple:
    """推理路径：forward_targets（带 cache、分块）。"""
    model.cache_capacity = 0
    targets = forward_targets(model, prompt, codes)
    return _outputs(targets.hidden, targets.main_logits, targets.codebook_logits)


def _nocache_outputs(model, backbone, prompt, codes, *, grad: bool, shift: bool = False) -> tuple:
    """训练路径：整段、input_pos=None、不带 cache，再过 heads_from_hidden。教师与学生都走这一段。
    shift=True 是反例：输入错开一行。"""
    _prepare_caches(model, prompt.shape[0] + codes.shape[1])
    with torch.set_grad_enabled(grad), _without_backbone_cache(backbone):
        embeds = training_inputs(model, prompt, codes)
        if shift:
            embeds = torch.cat([embeds[:1], embeds[:-1]])
        hidden = model.backbone(inputs_embeds=embeds[None], input_pos=None)[0]
        main, codebook = heads_from_hidden(model, hidden, prompt, codes)
    return _outputs(hidden, main, codebook)


def _unnormalized(model, backbone, prompt, codes) -> tuple:
    """反例：去掉 final norm 后的训练路径（无 cache、不开 autograd）。"""
    with _without_final_norm(backbone):
        return _nocache_outputs(model, backbone, prompt, codes, grad=False)


def check_inputs(model, prompt, codes, *, codebook_row=None, tol: float = INPUT_TOL) -> dict:
    """training_inputs 与按公式手算的 formula_inputs 比最大绝对差。"""
    got = training_inputs(model, prompt, codes).detach().float().cpu()
    want = formula_inputs(model, prompt, codes, codebook_row=codebook_row).detach().float().cpu()
    if got.shape != want.shape:
        raise ValueError(f"输入形状不同：{tuple(got.shape)} 对 {tuple(want.shape)}")
    diff = float((got - want).abs().max()) if got.numel() else 0.0
    return {"max_abs_diff": diff, "tol": tol, "pass": diff <= tol}


def _generate(engine, synthesis: SynthesisRequest):
    engine.model.cache_capacity = 0  # 同上：先重新分配，再按种子生成
    torch.manual_seed(SEED)
    return engine.synthesize(synthesis)


def _prompt(engine, text: str, references: list[Take], previous: list[Take]):
    return fish_generate.build_drama3_prompt(
        text,
        engine.tokenizer,
        engine.model.config,
        [take.text for take in references],
        [take.codes for take in references],
        [(take.text, take.codes) for take in previous],
    )


def _check_request(teacher, student, teacher_engine, student_engine, item: dict, tol: float) -> dict:
    references = _takes(teacher_engine, item["references"])
    previous = _takes(teacher_engine, item["previous_takes"])
    synthesis = SynthesisRequest(
        text=item["text"],
        references=references,
        previous_takes=previous,
        max_new_tokens=item["max_new_tokens"],
    )
    codes = _generate(teacher_engine, synthesis).codes
    prompt = _prompt(teacher_engine, item["text"], references, previous)
    backbone = teacher.backbone
    forward = _forward_outputs(teacher, prompt, codes)
    ref_grad = _nocache_outputs(teacher, backbone, prompt, codes, grad=True)
    ref_nograd = _nocache_outputs(teacher, backbone, prompt, codes, grad=False)
    record = {
        "id": item["id"],
        "ability": item["ability"],
        "frames": int(codes.shape[1]),
        "prompt_rows": int(prompt.shape[0]),
        "inference": _compare(forward, _forward_outputs(student, prompt, codes), tol),
        "training_autograd": _compare(ref_grad, _nocache_outputs(student, backbone, prompt, codes, grad=True), tol),
        "training_no_grad": _compare(ref_nograd, _nocache_outputs(student, backbone, prompt, codes, grad=False), tol),
        "inputs": check_inputs(student, prompt, codes),
        "teacher_nocache_vs_forward": _compare(forward, ref_nograd, tol),  # 只记不判：int4 的数值本底
    }
    record["controls"] = {
        "shifted_input": _control(
            ref_nograd, _nocache_outputs(student, backbone, prompt, codes, grad=False, shift=True), tol
        ),
        "no_final_norm": _control(ref_nograd, _unnormalized(student, backbone, prompt, codes), tol),
    }
    record["frames_equal"] = bool(torch.equal(_generate(student_engine, synthesis).codes, codes))
    record["pass"] = record["frames_equal"] and record["inputs"]["pass"] and all(record[key]["pass"] for _, key in PATHS)
    record["controls_caught"] = all(result["caught"] for result in record["controls"].values())
    return record


def _cells(result: dict) -> str:
    return "  ".join(f"{result[n]['max_abs_diff']:.3e}/{result[n]['argmax_mismatch']}" for n in NAMES)


def _record_lines(record: dict) -> list[str]:
    rid = record["id"]
    lines = []
    for label, key in PATHS:
        result = record[key]
        lines.append(f"{rid:<8}{label:<18}{_cells(result)}  {'过' if result['pass'] else '不过'}")
    lines.append(f"{rid:<8}{'教师无cache对比':<18}{_cells(record['teacher_nocache_vs_forward'])}  只记")
    inputs = record["inputs"]
    lines.append(f"{rid:<8}{'输入拼装 vs 公式':<18}最大差 {inputs['max_abs_diff']:.3e}  {'过' if inputs['pass'] else '不过'}")
    for label, key in CONTROLS:
        result = record["controls"][key]
        lines.append(f"{rid:<8}{label:<18}{_cells(result)}  {'抓住' if result['caught'] else '没抓住'}")
    lines.append(f"{rid:<8}帧与教师相同：{'是' if record['frames_equal'] else '否'}")
    return lines


def _record_ok(record: dict) -> bool:
    return record["pass"] and record["controls_caught"]


def _write_result(out: Path, settings: dict, records: list[dict], *, complete: bool, passed: bool = False) -> None:
    result = {**settings, "complete": complete, "pass": passed and complete, "requests": records}
    (out / "wiring_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def run_check(checkpoint, requests: list[dict], out, *, device: str, tol: float) -> bool:
    os.environ["FISH_DRAMA3_CUDA_GRAPH"] = "0"  # 学生 backbone 不支持 CUDA graph 解码
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    teacher = load_teacher(checkpoint, device, dtype=dtype)
    teacher.requires_grad_(False)  # 只比数值、不反传；autograd 开关照常决定走训练时的路径
    codec = load_codec(Path(checkpoint) / "codec.pth", device, teacher.dtype)
    versions = {
        "checkpoint": str(checkpoint),
        "checkpoint_revision": read_revision(Path(checkpoint)),
        "fish_speech_commit": _fish_commit(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    student = student_model(teacher, StudentBackbone.passthrough(teacher.backbone))
    teacher_engine = Engine.from_parts(teacher, teacher.tokenizer, codec, versions)
    student_engine = Engine.from_parts(student, teacher.tokenizer, codec, versions)
    settings = {
        "tol": tol,
        "input_tol": INPUT_TOL,
        "device": device,
        "dtype": str(dtype),
        "seed": SEED,
        "versions": versions,
    }
    records: list[dict] = []
    for item in requests:
        records.append(_check_request(teacher, student, teacher_engine, student_engine, item, tol))
        _write_result(out, settings, records, complete=False)  # 先落盘，打印出错也不丢数值
        print("\n".join(_record_lines(records[-1])), flush=True)
    passed = len(records) == len(requests) and all(_record_ok(record) for record in records)
    _write_result(out, settings, records, complete=True, passed=passed)
    print(f"总结论：{'过' if passed else '不过'}")
    return passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="学生 passthrough 与教师的接线自检")
    parser.add_argument("--checkpoint", required=True, help="教师 checkpoint 目录")
    parser.add_argument("--requests", required=True, help="请求列表 JSON")
    parser.add_argument("--out", required=True, help="输出目录，写 wiring_check.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    requests = load_requests(args.requests)
    device = torch.device(args.device)
    if device.type == "cuda":
        lock = gpu_lock("接线自检 08d", LOCK_ETA_MINUTES, owner="d3-student", ticket="08")
    else:
        lock = nullcontext()
    with lock:
        if device.type == "cuda":  # 拿到锁之后才在卡上建 context、封顶
            cap_device_memory(device, gpu_headroom_gib())
        passed = run_check(args.checkpoint, requests, args.out, device=args.device, tol=args.tol)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

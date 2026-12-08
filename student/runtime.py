"""学生权重目录，以及把学生接到教师 HTTP 服务上的引擎。

学生目录：
  student.json         元数据，format 1
  student.safetensors  可训练的部分；键名是 StudentBackbone.state_dict() 里的名字

本模块顶层不 import torch（同 teacher/bench.py）：report 要在 torch 加载前设 CUDA_VISIBLE_DEVICES。
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from teacher import gpu_lock
from teacher.localpath import local

FORMAT = 1
META = "student.json"
WEIGHTS = "student.safetensors"
TOWER_WEIGHTS = "tower_lora.safetensors"  # 音频解码器的 LoRA（student.json 有 tower_lora 项时才有）
PROJECTION_PREFIXES = ("input_projection.", "output_projection.")
DEFAULT_TEACHER = Path("D:/drama3_data/models/drama-3-v2-experts-int4")
GIB = 2**30
REPORT_SEED = 0
REPORT_TEXT = "今天天气很好，我们去公园散散步吧。"
REPORT_ETA_MINUTES = 30


class StudentFormatError(ValueError):
    """学生权重目录与模型对不上：缺投影键、多出未知键、形状不符，或 format 不认识。"""


def resolve_checkpoint_ref(ref: str, *, role: str = "student") -> str:
    """Local directory passthrough; for known Hugging Face Hub IDs (fishaudio/*, google/*, NCYG/*),
    download via huggingface_hub (for fishaudio/drama-3, fetch only non-backbone shards + codec.pth)."""
    mapped = local(ref)
    if Path(mapped).exists() or not mapped.startswith(("fishaudio/", "google/", "NCYG/")):
        return mapped
    from huggingface_hub import hf_hub_download, snapshot_download

    if role == "teacher" and mapped == "fishaudio/drama-3":
        idx_file = Path(hf_hub_download(repo_id=mapped, filename="model.safetensors.index.json"))
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        needed_shards = sorted({sh for k, sh in wmap.items() if not k.startswith("model.language_model.layers.")})
        allow = ["config.json", "tokenizer.json", "tokenizer_config.json", "codec.pth", "model.safetensors.index.json"] + needed_shards
        return snapshot_download(repo_id=mapped, allow_patterns=allow)
    return snapshot_download(repo_id=mapped)


def read_meta(directory) -> dict:
    directory = resolve_checkpoint_ref(str(directory), role="student")
    data = json.loads((Path(directory) / META).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise StudentFormatError(f"{META}: format {data.get('format')!r}; this code reads format {FORMAT}")
    env_overrides = {"teacher_checkpoint": os.environ.get("D3_TEACHER_DIR"), "gemma_checkpoint": os.environ.get("D3_GEMMA_DIR")}
    for key in ("teacher_checkpoint", "gemma_checkpoint"):
        if env_overrides.get(key):
            data[key] = env_overrides[key]
        elif data.get(key):
            role = "teacher" if key == "teacher_checkpoint" else "gemma"
            data[key] = resolve_checkpoint_ref(data[key], role=role)
    for key in ("table_dir", "char_rows"):  # char_rows：逐字行扩展目录（student/char_rows.py），没有这一项就是没有扩展
        if (data.get("input_v2") or {}).get(key):
            data["input_v2"][key] = local(data["input_v2"][key])
    return data


def _torch_dtype(name: str):
    """student.json 里的精度名 -> torch dtype；只认 bfloat16 和 float32。"""
    import torch

    if name not in ("bfloat16", "float32"):
        raise StudentFormatError(f"{META}: dtype {name!r}; this code reads bfloat16 or float32")
    return getattr(torch, name)


def save_student(directory, backbone, *, teacher_checkpoint, gemma_checkpoint, level, step, seed, extra=(), audio_decoder=None) -> Path:
    """写投影和 LoRA 参数（总是写，有 LoRA 时）以及 extra 指明的参数；两段的精度取 backbone 现有参数的 dtype 记下，
    固定标量 output_input_rms 也记下；LoRA 的配置记进 student.json（没有 LoRA 就不写这一项）。"""
    from student.input_v2 import V2InputAdapter
    from student.lora import is_lora_key, lora_config, tower_lora_state

    state = backbone.state_dict()
    tower_lora = getattr(audio_decoder, "lora", None) if audio_decoder is not None else None
    wanted = [name for name in state if name.startswith(PROJECTION_PREFIXES) or is_lora_key(name)]
    names = dict.fromkeys(wanted + list(extra))
    v2_meta = None
    if isinstance(backbone.input_projection, V2InputAdapter):
        v2 = backbone.input_projection
        # num_ctrl 记表里的控制 id 数（不含 extra_ctrl_ids），装载时再加 extra 的行
        v2_meta = {"table_dir": v2.table_path, "num_text": v2.num_text, "num_ctrl": v2.num_ctrl - len(v2.extra_ctrl_ids)}
        if v2.extra_ctrl_ids:
            v2_meta["extra_ctrl_ids"] = list(v2.extra_ctrl_ids)
        if v2.char_split:
            v2_meta["char_split"] = True
        if v2.char_rows_path:
            v2_meta["char_rows"] = v2.char_rows_path
        if getattr(v2, "gemma_text", False):  # V3：表就是 Gemma checkpoint，控制 id 记全；没有拆字、扩展和额外控制 id
            v2_meta = {"text": "gemma", "num_text": v2.num_text, "num_ctrl": v2.num_ctrl, "ctrl_ids": list(v2.ctrl_ids)}
            if getattr(v2, "atomic", False):
                v2_meta["atomic"] = True
            if getattr(v2, "latin_words", False):
                v2_meta["latin"] = "word"
    return _write(
        directory,
        {name: state[name] for name in names},
        teacher_checkpoint=teacher_checkpoint,
        gemma_checkpoint=gemma_checkpoint,
        level=level,
        step=step,
        seed=seed,
        decoder_dtype=str(backbone.core.decoder.norm.weight.dtype).removeprefix("torch."),
        projection_dtype=str(backbone.output_projection.weight.dtype).removeprefix("torch."),
        output_input_rms=backbone.output_input_rms,
        sliding_window=int(backbone.core.decoder.config.sliding_window),
        lora=lora_config(backbone),
        input_v2=v2_meta,
        tower_lora=tower_lora,
        tower_tensors=tower_lora_state(audio_decoder) if tower_lora is not None else None,
    )


def _write(
    directory,
    tensors,
    *,
    teacher_checkpoint,
    gemma_checkpoint,
    level,
    step,
    seed,
    decoder_dtype,
    projection_dtype,
    output_input_rms,
    sliding_window=None,
    lora=None,
    input_v2=None,
    tower_lora=None,
    tower_tensors=None,
) -> Path:
    from safetensors.torch import save_file

    for name in (decoder_dtype, projection_dtype):  # 名字不认识，在写任何文件之前报错
        _torch_dtype(name)
    if not (math.isfinite(output_input_rms) and output_input_rms > 0):  # 0、负数或非有限值：同样在写任何文件之前报错
        raise ValueError(f"output_input_rms must be a positive finite number; got {output_input_rms}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()},
        str(directory / WEIGHTS),
        metadata={"format": "pt"},
    )
    if tower_lora is not None:
        save_file(
            {name: tensor.detach().cpu().contiguous() for name, tensor in tower_tensors.items()},
            str(directory / TOWER_WEIGHTS),
            metadata={"format": "pt"},
        )
    meta = {
        "format": FORMAT,
        "teacher_checkpoint": str(teacher_checkpoint),
        "gemma_checkpoint": str(gemma_checkpoint),
        "level": level,
        "step": step,
        "seed": seed,
        "decoder_dtype": decoder_dtype,
        "projection_dtype": projection_dtype,
        "output_input_rms": output_input_rms,
    }
    if sliding_window is not None:
        meta["sliding_window"] = int(sliding_window)
    if lora is not None:
        meta["lora"] = lora
    if input_v2 is not None:
        meta["input_v2"] = input_v2
    if tower_lora is not None:
        meta["tower_lora"] = tower_lora
    (directory / META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return directory


def load_student_weights(backbone, directory) -> None:
    """文件里的每个键都要在 backbone 里找到且形状相同；投影和 LoRA 的键一个都不能缺。"""
    import torch
    from safetensors import safe_open

    from student.lora import is_lora_key

    with safe_open(str(Path(directory) / WEIGHTS), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        targets = backbone.state_dict(keep_vars=True)
        unknown = sorted(keys - targets.keys())
        if unknown:
            raise StudentFormatError(f"{WEIGHTS} has keys the backbone does not have: {unknown[:6]}")
        missing = sorted(
            name for name in targets if (name.startswith(PROJECTION_PREFIXES) or is_lora_key(name)) and name not in keys
        )
        if missing:
            raise StudentFormatError(f"{WEIGHTS} is missing projection or LoRA keys: {missing}")
        for key in sorted(keys):
            tensor = f.get_tensor(key)
            target = targets[key]
            if tuple(tensor.shape) != tuple(target.shape):
                raise StudentFormatError(f"{key}: shape {tuple(tensor.shape)} != {tuple(target.shape)}")
            with torch.no_grad():
                target.copy_(tensor)  # copy_ 会转 dtype；形状已经比过


def _load_tower_lora(audio_decoder, directory, config) -> None:
    import torch
    from safetensors.torch import load_file

    from student.lora import apply_tower_lora, tower_lora_state

    apply_tower_lora(audio_decoder, rank=config["rank"], alpha=config["alpha"], seed=0)
    tensors = load_file(str(Path(directory) / TOWER_WEIGHTS))
    targets = tower_lora_state(audio_decoder)
    if set(tensors) != set(targets):
        raise StudentFormatError(f"{TOWER_WEIGHTS}: keys differ from the tower LoRA: {sorted(set(tensors) ^ set(targets))[:6]}")
    with torch.no_grad():
        for name, target in targets.items():
            if tuple(tensors[name].shape) != tuple(target.shape):
                raise StudentFormatError(f"{TOWER_WEIGHTS} {name}: shape {tuple(tensors[name].shape)} != {tuple(target.shape)}")
            target.copy_(tensors[name])


def checkpoint_revision(directory) -> str:
    """step<N>-<权重文件和精度字段的 sha256 前 12 位>：评测续跑靠它拒绝混权重、混精度。output_input_rms 不是 1 时也记上；
    有 LoRA 时 LoRA 的配置也记上（权重文件里已经有 LoRA 的值，这里再记 rank、alpha、层号）。"""
    meta = read_meta(directory)
    digest = hashlib.sha256()
    with open(Path(directory) / WEIGHTS, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    digest.update(f"{meta.get('decoder_dtype', 'bfloat16')}/{meta.get('projection_dtype', 'bfloat16')}".encode())
    rms = float(meta.get("output_input_rms", 1.0))
    if rms != 1.0:  # 1.0 不进 revision：加这一项之前的目录 revision 不变，评测续跑不会因此被拒
        digest.update(f"/output_input_rms={rms!r}".encode())
    if "lora" in meta:  # 没有 LoRA 的目录不进这一项：revision 和加 LoRA 之前一样
        digest.update(f"/lora={json.dumps(meta['lora'], sort_keys=True)}".encode())
    if "input_v2" in meta:
        digest.update(f"/input_v2={json.dumps(meta['input_v2'], sort_keys=True)}".encode())
    if "tower_lora" in meta:
        digest.update(f"/tower_lora={json.dumps(meta['tower_lora'], sort_keys=True)}".encode())
        with open(Path(directory) / TOWER_WEIGHTS, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return f"step{meta['step']}-{digest.hexdigest()[:12]}"


def init_student(
    directory, *, teacher_checkpoint, gemma_checkpoint, seed=0, decoder_dtype="bfloat16", projection_dtype="float32"
) -> Path:
    """固定种子的未训练学生（level 0）。只用两份 config.json 的形状，投影随机初始化，不读任何权重。
    投影先按 float32 随机（同一种子在哪种精度下都是同一组数），存盘前转成 projection_dtype。"""
    import torch
    from torch import nn

    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from student.backbone import InputProjection
    from student.gemma import load_text_config
    from teacher.load import plain_config

    teacher_data = json.loads((Path(teacher_checkpoint) / "config.json").read_text(encoding="utf-8"))
    hidden = FishOmniConfig.from_dict(plain_config(teacher_data)).text.hidden_size
    gemma = load_text_config(gemma_checkpoint)
    torch.manual_seed(seed)
    # 尺寸与 StudentBackbone.gemma 的投影相同
    projections = {
        "input_projection": InputProjection(
            hidden, gemma.hidden_size, gemma.num_hidden_layers, gemma.hidden_size_per_layer_input, dtype=torch.float32
        ),
        "output_projection": nn.Linear(gemma.hidden_size, hidden, dtype=torch.float32),
    }
    pdt = _torch_dtype(projection_dtype)
    tensors = {
        f"{prefix}.{name}": tensor.to(pdt)
        for prefix, module in projections.items()
        for name, tensor in module.state_dict().items()
    }
    return _write(
        directory,
        tensors,
        teacher_checkpoint=teacher_checkpoint,
        gemma_checkpoint=gemma_checkpoint,
        level=0,
        step=0,
        seed=seed,
        decoder_dtype=decoder_dtype,
        projection_dtype=projection_dtype,
        output_input_rms=1.0,  # 新初始化的学生没有缩放
    )


def load_model(directory, device, *, tower_lora: bool = True, sliding_window: int | None = None):
    """学生目录和设备 -> (FishOmniModel, 元数据)：backbone 是 StudentBackbone，投影从 student.safetensors 读；
    student.json 有 lora 项时先在 Gemma 上加 LoRA，再读 LoRA 的权重。
    tower_lora=False：目录里有音频解码器的 LoRA 也不加、不读（音频解码器就是教师的原样），返回的元数据里没有 tower_lora 项。
    sliding_window：Gemma 滑动层的窗宽，缺省取 student.json 的 sliding_window，没有这一项按 Gemma 原生值（512）；
    返回的元数据里 sliding_window 是实际用的值。

    教师冻结部分（embed_tokens、lm_head、音频解码器）按 student.json 的 teacher_checkpoint 装，Gemma decoder 按
    gemma_checkpoint 装（student/frozen.py、student/gemma.py）。返回的元数据是 student.json 的内容，两个精度字段和
    output_input_rms 缺省时补成 bfloat16 和 1.0（旧目录当时的行为）。模型处于 eval 模式。
    """
    import torch

    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
    from student.backbone import StudentBackbone
    from student.frozen import load_teacher_frozen
    from student.gemma import load_gemma_decoder
    from student.lora import apply_lora

    meta = read_meta(directory)
    dev = torch.device(device)
    dtype = torch.bfloat16  # 教师冻结部分和 backbone 的输出精度
    # 旧目录没有精度字段：按 bf16 装（当时的行为）
    decoder_name, projection_name = meta.get("decoder_dtype", "bfloat16"), meta.get("projection_dtype", "bfloat16")
    decoder_dtype, projection_dtype = _torch_dtype(decoder_name), _torch_dtype(projection_name)
    rms = float(meta.get("output_input_rms", 1.0))  # 旧目录没有这一项：按 1.0（当时的行为）
    frozen = load_teacher_frozen(Path(meta["teacher_checkpoint"]), dev, dtype)
    window = sliding_window if sliding_window is not None else meta.get("sliding_window")
    decoder = load_gemma_decoder(Path(meta["gemma_checkpoint"]), device=dev, dtype=decoder_dtype, sliding_window=window)
    if "input_v2" in meta:
        from torch import nn
        from student.backbone import GemmaCore
        from student.input_v2 import V2InputAdapter, v2_embed_backbone_passthrough

        v2_cfg = meta["input_v2"]
        extra_ids = list(v2_cfg.get("extra_ctrl_ids", []))  # 表之外加的控制 id：各占 ctrl 表末尾一行
        char_rows = None  # 逐字行扩展：id 从 vocab_size 起，行接在文本表后面
        if v2_cfg.get("char_rows"):
            from student.char_rows import CharRows

            char_rows = CharRows.read(v2_cfg["char_rows"])
        dec = decoder.config
        sem_s, sem_e = frozen.config.semantic_start_token_id, frozen.config.semantic_end_token_id
        cb_vocab = frozen.config.audio_decoder.vocab_size
        v3 = v2_cfg.get("text") == "gemma"  # V3：Gemma 原生文本（student/input_v3.py）
        if v3:
            from student.input_v3 import TEXT_ID_OFFSET, load_gemma_tables
        adapter = V2InputAdapter(
            vocab_size=TEXT_ID_OFFSET + v2_cfg["num_text"] if v3 else frozen.config.text.vocab_size,
            num_text=v2_cfg["num_text"],
            num_ctrl=v2_cfg["num_ctrl"] + len(extra_ids),  # v2_cfg["num_ctrl"] 就是表 ctrl_ids 的个数
            semantic_start=sem_s,
            semantic_end=sem_e,
            cb1_vocab=cb_vocab,
            teacher_dim=frozen.config.text.hidden_size,
            gemma_hidden=dec.hidden_size,
            num_layers=dec.num_hidden_layers,
            ple_dim=dec.hidden_size_per_layer_input,
            table_path=v2_cfg.get("table_dir"),
            num_ext=char_rows.num_rows if char_rows is not None else 0,
            dtype=projection_dtype,
            buffer_dtype=decoder_dtype,
            device=dev,
        )
        sem_prior = frozen.embed_tokens.weight[sem_s : sem_e + 1].detach().clone()
        cb1_prior = frozen.audio_decoder.codebook_embeddings.weight[cb_vocab : 2 * cb_vocab].detach().clone()
        if v3:
            load_gemma_tables(adapter, meta["gemma_checkpoint"], v2_cfg["ctrl_ids"], sem_prior=sem_prior, cb1_prior=cb1_prior)
            adapter.atomic = bool(v2_cfg.get("atomic"))
            adapter.latin_words = v2_cfg.get("latin") == "word"
        else:
            adapter.load_frozen_tables(v2_cfg["table_dir"], sem_prior=sem_prior, cb1_prior=cb1_prior)
            adapter.set_extra_ctrl_ids(extra_ids)
        if char_rows is not None:
            adapter.load_char_rows(v2_cfg["char_rows"])
        del sem_prior, cb1_prior
        # V2 文本与音频均走 adapter，立即释放教师 1 GiB embed_tokens 显存
        frozen.embed_tokens = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        backbone = StudentBackbone(
            embed_tokens=None,
            lm_head=frozen.lm_head,
            input_projection=adapter,
            core=GemmaCore(decoder),
            output_projection=nn.Linear(dec.hidden_size, frozen.config.text.hidden_size, dtype=projection_dtype, device=dev),
            config=frozen.config.text,
            dtype=dtype,
            output_input_rms=rms,
        )
        frozen.audio_decoder.embed_backbone = v2_embed_backbone_passthrough
    else:
        backbone = StudentBackbone.gemma(
            embed_tokens=frozen.embed_tokens,
            lm_head=frozen.lm_head,
            decoder=decoder,
            config=frozen.config.text,
            dtype=dtype,
            projection_dtype=projection_dtype,
            output_input_rms=rms,
        )
    if "lora" in meta:  # 先加 LoRA，权重才有地方装；初始化的随机数马上被文件里的值覆盖
        lora = meta["lora"]
        apply_lora(
            backbone,
            rank=lora["rank"],
            alpha=lora["alpha"],
            layers=lora["layers"],
            seed=0,
            targets=lora.get("targets"),
        )
    load_student_weights(backbone, directory)
    if not tower_lora:
        meta.pop("tower_lora", None)
    if "tower_lora" in meta:  # 音频解码器的 LoRA：先加再读，键要和文件一一对上
        _load_tower_lora(frozen.audio_decoder, directory, meta["tower_lora"])
    model = FishOmniModel(frozen.config, backbone, frozen.audio_decoder, frozen.tokenizer).eval()
    from student.char_split import splitter_for

    splitter = splitter_for(meta.get("input_v2"), frozen.tokenizer, meta["gemma_checkpoint"])  # 和训练用同一个入口：有 char_rows 是逐字行模式
    if splitter is not None:  # 拆字版：解码入口（batch_generate、Engine）拼好 prompt 后过它
        backbone.input_projection.char_split = True
        model.prompt_transform = splitter.prompt
    return model, {**meta, "decoder_dtype": decoder_name, "projection_dtype": projection_name, "output_input_rms": rms,
                   "sliding_window": int(decoder.config.sliding_window)}


def load_engine(checkpoint_dir, device: str = "cuda:0"):
    """teacher/server.py 的 --engine 入口：学生目录和设备 -> teacher.engine.Engine。

    装载见 load_model；这里另外做 revision、显存封顶、codec 和 info。
    """
    import torch

    from teacher.engine import Engine, cap_device_memory, gpu_headroom_gib, load_codec

    # StudentBackbone 不接受 static_kv_len（CUDA graph 解码），整个进程关掉
    os.environ["FISH_DRAMA3_CUDA_GRAPH"] = "0"
    directory = Path(checkpoint_dir).resolve()  # info 里的 checkpoint 要能唯一指到权重目录
    # 装载要几分钟：先算 revision，装载期间目录被训练覆写也不会报成新权重的
    revision = checkpoint_revision(directory)
    dev = torch.device(device)
    headroom = memory_fraction = None
    if dev.type == "cuda":
        headroom = gpu_headroom_gib()
        memory_fraction = cap_device_memory(dev, headroom)  # 权重装进来之前先封顶
    model, meta = load_model(directory, device)
    teacher_dir = Path(meta["teacher_checkpoint"])
    gemma_dir = Path(meta["gemma_checkpoint"])
    codec = load_codec(teacher_dir / "codec.pth", dev, torch.bfloat16)  # 与 backbone 同一个精度
    info = {
        "checkpoint": str(directory),
        "checkpoint_revision": revision,
        "student": True,
        "level": meta["level"],
        "step": meta["step"],
        "decoder_dtype": meta["decoder_dtype"],
        "projection_dtype": meta["projection_dtype"],
        "teacher_checkpoint": str(teacher_dir),
        "gemma_checkpoint": str(gemma_dir),
        "torch": torch.__version__,
        "device": str(dev),
        "gpu_headroom_gib": headroom,
        "memory_fraction": memory_fraction,
    }
    return Engine.from_parts(model, model.tokenizer, codec, info)


def report(directory, *, device: str, text: str) -> None:
    """装载、打印各部分参数量、合成一条短请求；cuda 时另外打印显存。两种设备走同一条路径，锁由调用方拿。"""
    import torch

    from teacher.engine import SynthesisRequest

    dev = torch.device(device)
    engine = load_engine(directory, device)
    backbone = engine.model.backbone
    parts = [
        ("embed_tokens", backbone.embed_tokens),
        ("lm_head", backbone.lm_head),
        ("音频解码器", engine.model.audio_decoder),
        ("codec", engine.codec),
        ("Gemma decoder", backbone.core.decoder),
        ("输入投影", backbone.input_projection),
        ("输出投影", backbone.output_projection),
    ]
    counts = [(name, sum(p.numel() for p in module.parameters())) for name, module in parts]
    for name, count in counts:
        print(f"{name}: {count:,}")
    print(f"合计: {sum(count for _, count in counts):,}")
    if dev.type == "cuda":
        print(f"装载后显存: {torch.cuda.memory_allocated(dev) / GIB:.2f} GiB")
    torch.manual_seed(REPORT_SEED)
    result = engine.synthesize(SynthesisRequest(text=text, max_new_tokens=64))
    print(f"合成 {result.completion_tokens} 帧（{result.finish_reason}）")
    if dev.type == "cuda":
        print(f"峰值显存: {torch.cuda.max_memory_allocated(dev) / GIB:.2f} GiB")


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m student.runtime", description="学生权重目录的初始化和报告。")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="写一个未训练的 level 0 学生（只用 config 的形状，不读权重）")
    init.add_argument("directory")
    init.add_argument("--seed", type=int, default=0)
    init.add_argument("--teacher", default=str(DEFAULT_TEACHER), help="教师 checkpoint 目录")
    init.add_argument("--gemma", default=None, help="默认 student.gemma.GEMMA_DIR")
    rep = commands.add_parser("report", help="参数量；cuda 时拿锁、合成一条短请求并打印峰值显存")
    rep.add_argument("directory")
    rep.add_argument("--device", default="cuda:0")
    rep.add_argument("--text", default=REPORT_TEXT)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.command == "init":
        from student.gemma import GEMMA_DIR

        init_student(
            args.directory,
            teacher_checkpoint=args.teacher,
            gemma_checkpoint=args.gemma or GEMMA_DIR,
            seed=args.seed,
        )
        print(f"wrote {args.directory}")
        return 0
    if not args.device.startswith("cuda"):
        report(args.directory, device=args.device, text=args.text)
        return 0
    # 同 teacher/server.py 的 main：按 UUID 指定 A100（nvidia-smi 和 CUDA 的编号不一致），且在 torch 加载之前
    if gpu_lock.gpu_local():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_lock.A100_UUID)
    try:
        with gpu_lock.gpu_lock(
            f"student report {Path(args.directory).name}", REPORT_ETA_MINUTES, owner="d3-student", ticket="08"
        ):
            report(args.directory, device=args.device, text=args.text)
    except gpu_lock.GpuBusyError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

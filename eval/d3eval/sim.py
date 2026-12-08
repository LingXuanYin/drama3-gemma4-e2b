"""SIM 打分：官方 SIM（WavLM-large + ECAPA，wavlm_large_finetune.pth）的 cosine。

直接 import 官方仓库的 models.ecapa_tdnn 和 verification.py（不改官方仓库）：init_model、verification 照官方调用。
s3prl 的 torch.hub 调用重定向到本地副本（d3eval.s3prl_hub）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from d3eval.audio import require_audio
from d3eval.paths import Layout
from d3eval.s3prl_hub import use_local_s3prl_hub


class SimScorer:
    """similarity(gen_wav, prompt_wav) -> float。模型构造一次，单条调用。

    顺序不能换：官方 verification() 的两路音频取声道的方式不同，生成音频放第一个。
    两段音频都不能是空音频（0 帧或短于 MIN_SCORABLE_SECONDS，EmptyAudio），也要读得出（UnreadableAudio），
    否则不交给模型：探测中 960 个采样以下的音频会让 WavLM 的卷积层直接报错。
    """

    def __init__(self, similarity: Callable[[Path, Path], float]):
        self._similarity = similarity

    def score(self, gen_wav: str | Path, prompt_wav: str | Path) -> float:
        gen, prompt = Path(gen_wav), Path(prompt_wav)
        require_audio(gen)
        require_audio(prompt)
        return float(self._similarity(gen, prompt))

    def close(self) -> None:
        self._similarity = None


def speaker_verification_dir(lay: Layout) -> Path:
    return lay.official_dir / "thirdparty" / "UniSpeech" / "downstreams" / "speaker_verification"


class OfficialSim:
    """官方 ECAPA-WavLM 的一个模型实例。一个进程只加载一份：SimScorer（官方 verification）和 embed（取向量）共用它。

    verification_similarity：官方 verification() 原样调用，打分端用它。
    embed + cosine：同一套预处理（官方 verification 对 wav1 的做法：librosa.load 的 float32、Resample 到 16 kHz、
    eval 模式、no_grad、单条前向），取 embedding，给分段和拼接用：每段只前向一次，再和任意参考做 cosine。
    tests/test_sim_embedding.py 用真模型核对两条路径的 cosine 一致。
    """

    SAMPLE_RATE = 16000
    fingerprint = "official-ecapa-wavlm-large"  # badcase 的声纹指纹：模型或预处理变了就改这里

    def __init__(self, official, model, device: str):
        self.official = official  # 官方 verification 模块，未修改
        self.model = model.eval()  # 推理模式：BatchNorm 用统计量，不能靠 verification() 顺带切换
        self.device = device
        self.use_gpu = device.startswith("cuda")
        self._resamplers: dict[int, object] = {}

    def verification_similarity(self, gen: Path, prompt: Path) -> float:
        value, _ = self.official.verification(
            "wavlm_large",
            str(gen),
            str(prompt),
            use_gpu=self.use_gpu,
            checkpoint=None,
            model=self.model,
            device=self.device if self.use_gpu else "cpu",
        )
        return float(value.cpu().item())

    def embed(self, x, sr: int) -> np.ndarray:
        """单声道 float 信号（采样率 sr）→ 一维 embedding。预处理与官方 verification() 的 wav1 相同。
        输入送到模型所在的设备：cpu，或者 open_embedder 装好的卡（模型不在构造时装，由调用方装）。"""
        import torch
        from torchaudio.transforms import Resample

        wav = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)
        if sr not in self._resamplers:
            self._resamplers[sr] = Resample(orig_freq=sr, new_freq=self.SAMPLE_RATE)
        wav = self._resamplers[sr](wav).to(self.device if self.use_gpu else "cpu")
        with torch.no_grad():
            emb = self.model(wav)
        return emb.reshape(-1).cpu().numpy().astype(np.float64)

    def embed_fixed_batch(self, x: np.ndarray) -> np.ndarray:
        """[B, T] 同长的 16 kHz 单声道 float32 -> [B, D]：一次前向整批（eval、no_grad）。调用方先转到 16 kHz 并统一长度
        （d3eval.speaker.embedder.embed_fixed）。embed 保持原样，给其他调用方用。"""
        import torch

        wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device if self.use_gpu else "cpu")
        with torch.no_grad():
            emb = self.model(wav)
        return emb.reshape(x.shape[0], -1).cpu().numpy().astype(np.float64)

    def load_pair_audio(self, path: str | Path, *, first: bool):
        """official verification() 对一路音频的预处理，原样照抄：librosa.load(sr=None, mono=False)；多声道时 wav1 取
        [:, 0]、wav2 取 [0, :]（官方两路的取法不同）；float32、Resample 到 16 kHz。返回 CPU 上的 [1, T]。可在线程里调。"""
        import librosa
        import torch
        from torchaudio.transforms import Resample

        wav, sr = librosa.load(str(path), sr=None, mono=False)
        if len(wav.shape) == 2:
            wav = wav[:, 0] if first else wav[0, :]
        return Resample(orig_freq=sr, new_freq=self.SAMPLE_RATE)(torch.from_numpy(wav).unsqueeze(0).float())

    def embed_audio(self, wav):
        """load_pair_audio 的结果 -> 模型所在设备上的 embedding 张量（官方 verification 的 model(wav)）。"""
        import torch

        with torch.no_grad():
            return self.model(wav.to(self.device if self.use_gpu else "cpu"))

    @staticmethod
    def cosine_of(emb1, emb2) -> float:
        """官方 verification 的 F.cosine_similarity(emb1, emb2)，取出 float。"""
        import torch.nn.functional as F

        return float(F.cosine_similarity(emb1, emb2).cpu().item())

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        """与官方 F.cosine_similarity 相同的定义（分母下限 1e-8）。"""
        denom = max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-8)
        return float(np.dot(a, b)) / denom


def load_official_model(
    lay: Layout, device: str = "cpu", threads: int = 8, log: Callable[[str], None] = print
) -> OfficialSim:
    """加载官方 SIM 模型并核对 checkpoint 的键。device 为 cpu，或 cuda:N（此时 CUDA_VISIBLE_DEVICES 由调用方设好）。"""
    # s3prl 在 import 时读 Path.home()：HOME 和 USERPROFILE 要先指到 O:（sim_env）。
    os.environ.update(lay.sim_env())
    # 官方仓库里不能留下 __pycache__。
    sys.dont_write_bytecode = True
    import torch

    torch.set_num_threads(threads)
    # speaker_verification/ 里的 select.py 会遮住标准库的 select。先把 select 载入，再把目录插到最前面。
    import select  # noqa: F401

    sv_dir = speaker_verification_dir(lay)
    sys.path.insert(0, str(sv_dir))
    try:
        use_local_s3prl_hub(lay)
        import verification as official  # 官方文件，未修改

        model = official.init_model("wavlm_large", checkpoint=None)
        state = torch.load(str(lay.sim_ckpt), map_location="cpu")
        # 和官方 init_model 里的 load_state_dict 一样（strict=False），但要核对缺失的键。
        loaded = model.load_state_dict(state["model"], strict=False)
        if loaded.missing_keys:
            raise RuntimeError(
                f"SIM checkpoint misses {len(loaded.missing_keys)} model keys, e.g. {loaded.missing_keys[:3]}"
            )
    finally:
        sys.path.remove(str(sv_dir))  # 不留着：别的代码里的 utils、models 会被它遮住

    log(
        f"[sim] official ECAPA-WavLM-large loaded: device={device} torch_threads={torch.get_num_threads()} "
        f"cuda_available={torch.cuda.is_available()} unexpected_ckpt_keys={len(loaded.unexpected_keys)}"
    )
    return OfficialSim(official, model, device)


class CachedSim:
    """和 SimScorer 同样的 score(gen, prompt) 与检查，数值和官方 verification() 一样（同一套预处理、同一个模型前向、同一个
    F.cosine_similarity），但参考音的 embedding 每条只算一次（Seed-TTS、Ming 的参考音大量重复），音频由后台线程预读：
    prefetch(pairs) 给出接下来要打的 (gen, prompt) 顺序，读盘和重采样在 workers 个线程里提前 lookahead 条做。
    不调 prefetch 也能用（当场读）。tests/test_sim_embedding.py 用真模型核对它和 verification_similarity 一致。"""

    def __init__(self, official: OfficialSim, *, workers: int = 4, lookahead: int = 64):
        from concurrent.futures import ThreadPoolExecutor

        self.official = official
        self._pool = ThreadPoolExecutor(workers)
        self._lookahead = lookahead
        self._futures: dict = {}
        self._prompts: dict[str, object] = {}  # 参考音路径 -> embedding（设备上的张量）
        self._queued_prompts: set[str] = set()
        self._plan: list[tuple[str, str]] = []
        self._next = 0
        self._scored = 0

    def prefetch(self, pairs) -> None:
        self._plan = [(str(gen), str(prompt)) for gen, prompt in pairs]
        self._next = self._scored = 0
        self._fill()

    def _submit(self, path: str, first: bool) -> None:
        if (path, first) not in self._futures:
            self._futures[(path, first)] = self._pool.submit(self.official.load_pair_audio, path, first=first)

    def _fill(self) -> None:
        while self._next < len(self._plan) and self._next < self._scored + self._lookahead:
            gen, prompt = self._plan[self._next]
            self._submit(gen, True)
            if prompt not in self._prompts and prompt not in self._queued_prompts:
                self._queued_prompts.add(prompt)
                self._submit(prompt, False)
            self._next += 1

    def _audio(self, path: str, first: bool):
        future = self._futures.pop((path, first), None)
        return future.result() if future is not None else self.official.load_pair_audio(path, first=first)

    def score(self, gen_wav: str | Path, prompt_wav: str | Path) -> float:
        gen, prompt = Path(gen_wav), Path(prompt_wav)
        require_audio(gen)
        require_audio(prompt)
        self._scored += 1
        self._fill()
        key = str(prompt_wav)
        if key not in self._prompts:
            self._prompts[key] = self.official.embed_audio(self._audio(key, False))
        emb1 = self.official.embed_audio(self._audio(str(gen_wav), True))
        return self.official.cosine_of(emb1, self._prompts[key])

    __call__ = score

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._futures.clear()
        self._prompts.clear()


def load_official_sim(
    lay: Layout, device: str = "cpu", threads: int = 8, log: Callable[[str], None] = print
) -> CachedSim:
    """加载官方 SIM 模型，返回打分端用的 CachedSim（数值同官方 verification，参考音 embedding 缓存、音频后台预读）。"""
    official = load_official_model(lay, device, threads, log)
    if official.use_gpu:
        official.model.to(official.device)
    return CachedSim(official)

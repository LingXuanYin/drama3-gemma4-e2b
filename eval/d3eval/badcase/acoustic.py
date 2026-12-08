"""声学检测：混响（Brouhaha 的 C50）和底噪（Brouhaha 的 SNR，DNSMOS P.835 的 BAK / SIG / OVRL）。

AcousticScorer 构造一次（加载 Brouhaha 权重和两个 DNSMOS session），对每条音频调用 score()。
CPU 推理，线程上限 threads（默认 8）。ORT 的线程数要在它自己的 session 里设，OMP_NUM_THREADS 管不到它。

依赖只在 refqc 环境里（eval/requirements-acoustic.txt）：torch、pyannote.audio==3.2.0、brouhaha（作者仓库
9132cbe，--no-deps 装）、speechmos、onnxruntime、librosa、scipy。本模块在任何环境都能 import。依赖缺、权重缺或
校验不过、加载失败时，AcousticScorer() 抛 AcousticUnavailable；open_scorer() 则返回 UnavailableScorer，它的
score() 每次都抛 AcousticUnavailable。调用方据此记成未评（fail closed），不能当作通过。

分数（只在 VAD 语音帧上平均；没有语音帧时对应分数为 None）：
  c50_mean_db  C50 的平均（dB）。越低越混响。
  c50_min_db   C50 的最低值：每个 1 s 窗（其中至少半数帧是语音）内的平均值取最小；没有这样的窗时退回整体平均。
  snr_db       SNR 的平均（dB）。越低底噪越重。
  dnsmos_bak   DNSMOS P.835 背景噪声（1–5，越高越干净）；dnsmos_sig 语音质量；dnsmos_ovrl 总体。
  speech_s     VAD 判为语音的时长（秒）。
"""

from __future__ import annotations

import hashlib
import os
import warnings
from math import gcd
from pathlib import Path

import numpy as np

from d3eval import gpu
from d3eval.badcase.waveform import read_wav

DEFAULT_THREADS = 8
SAMPLE_RATE = 16000
SPEECH_VAD = 0.78  # Brouhaha 流水线的默认 onset / offset（brouhaha/pipeline.py 的 default_parameters）
# 权重校验：作者仓库 models/best/checkpoints/best.ckpt 的 git blob sha1。ModelScope pyannote/brouhaha 的 pytorch_model.bin 与之逐字节相同。
CKPT_BLOB_SHA1 = "32bc3378e5e592c410d09d4667a786a2663d1da6"
CKPT_ENV = "D3_BROUHAHA_CKPT"
DEFAULT_CKPT = "D:/drama3_data/models/brouhaha/best.ckpt"
ACOUSTIC_CHECKS = ("reverb", "noise")
SCORE_KEYS = ("c50_mean_db", "c50_min_db", "snr_db", "dnsmos_bak", "dnsmos_sig", "dnsmos_ovrl", "speech_s")
SCORER_TAG = "brouhaha-9132cbe+pyannote3.2.0+dnsmos-speechmos0.0.1.1"
DEVICES = ("cpu", "cuda")
# 声学检测在卡上要的显存（沿用旧的 3.5 GiB 门槛推出：1.5 GiB 加 2 GiB 余量；没有重新量过）。卡的选择和余量在 d3eval/gpu.py
ACOUSTIC_GPU_NEED_BYTES = int(1.5 * 2**30)
DNSMOS_CUDA_OPTIONS = {"device_id": 0, "gpu_mem_limit": 1 << 30, "arena_extend_strategy": "kSameAsRequested"}


class AcousticUnavailable(RuntimeError):
    """声学检测器不可用：依赖缺、权重缺或 sha1 不符、加载失败。"""


def default_ckpt() -> Path:
    return Path(os.environ.get(CKPT_ENV) or DEFAULT_CKPT)


def _blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _resample_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return np.clip(x, -1.0, 1.0).astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(SAMPLE_RATE, sr)
    y = resample_poly(x, SAMPLE_RATE // g, sr // g)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _min_window_mean(values: np.ndarray, speech: np.ndarray, step_s: float) -> float:
    """1 s 窗内（至少半数帧是语音）语音帧平均值的最小；没有这样的窗时退回整体语音帧平均。"""
    width = max(1, int(round(1.0 / step_s)))
    if values.size < width:
        return float(values[speech].mean())
    vals = np.where(speech, values, 0.0)
    counts = speech.astype(np.float64)
    csum_v = np.concatenate(([0.0], np.cumsum(vals)))
    csum_n = np.concatenate(([0.0], np.cumsum(counts)))
    sums = csum_v[width:] - csum_v[:-width]
    nums = csum_n[width:] - csum_n[:-width]
    ok = nums >= width / 2
    if not ok.any():
        return float(values[speech].mean())
    return float((sums[ok] / nums[ok]).min())


def _load_brouhaha(ckpt: Path, device: str = "cpu"):
    import torch

    import brouhaha.models  # noqa: F401  注册 CustomPyanNetModel（权重里的类）
    from brouhaha.inference import BrouhahaInference
    from pyannote.audio import Model

    model = Model.from_pretrained(ckpt, strict=False)
    model.eval()
    # 设备要显式传：pyannote 默认用 model.device（from_pretrained 之后是 CPU）
    return BrouhahaInference(model, device=torch.device(device))


def _load_dnsmos(threads: int, device: str = "cpu"):
    import onnxruntime as ort
    from speechmos import dnsmos as dn

    base = Path(dn.__file__).parent / "dnsmos_models"
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    # intra-op 线程默认在两次推理之间自旋等待。和 KMP_BLOCKTIME=0 一起关掉后（见 AcousticScorer），打分期间的忙碌核数
    # 由 8.6–9.0 降到约 5.7（实测，64 核机器，单进程）。
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if device == "cuda":
        providers = [("CUDAExecutionProvider", DNSMOS_CUDA_OPTIONS), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    # 不调 DNSMOS.__init__：它的 session 用 ORT 默认线程数（这台机器 64 核），这里改成 threads。
    # 其余推理逻辑（melspec、多段平均、多项式校正）照用 speechmos 的 __call__。
    obj = dn.DNSMOS.__new__(dn.DNSMOS)
    obj.primary_model_path = str(base / "sig_bak_ovr.onnx")
    obj.onnx_sess = ort.InferenceSession(obj.primary_model_path, sess_options=so, providers=providers)
    obj.p808_onnx_sess = ort.InferenceSession(str(base / "model_v8.onnx"), sess_options=so, providers=providers)
    # ORT 的 run() 遇到执行提供者失败，会自己换成 CPU 再跑一次（InferenceSession 的 fallback）。两个会话都关掉：
    # 设备出错就抛出来，整轮停下，不许运行中悄悄换成 CPU。
    obj.onnx_sess.disable_fallback()
    obj.p808_onnx_sess.disable_fallback()
    if device == "cuda":
        for sess in (obj.onnx_sess, obj.p808_onnx_sess):
            if sess.get_providers()[0] != "CUDAExecutionProvider":  # 没有静默回退到 CPU：DNSMOS 不在 GPU 上就不算
                raise AcousticUnavailable(f"device cuda: DNSMOS session is on {sess.get_providers()[0]}")
    return obj


class AcousticScorer:
    """构造一次，对每条音频调用 score()。构造失败抛 AcousticUnavailable（权重 sha1 不符同样）。"""

    fingerprint = SCORER_TAG

    def __init__(self, ckpt=None, *, threads: int = DEFAULT_THREADS, device: str = "cpu", gpu_uuid: str | None = None):
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        path = Path(ckpt) if ckpt is not None else default_ckpt()
        if not path.is_file():
            raise AcousticUnavailable(f"Brouhaha checkpoint not found: {path}")
        digest = _blob_sha1(path)
        if digest != CKPT_BLOB_SHA1:
            raise AcousticUnavailable(f"Brouhaha checkpoint sha1 {digest} != {CKPT_BLOB_SHA1}: {path}")
        card = None
        if device == "cuda":  # 先选卡、钉住 CUDA_VISIBLE_DEVICES，再 import torch
            try:
                card = gpu.resolve(gpu_uuid)
                gpu.pin_visible(card)
            except gpu.GpuError as exc:
                raise AcousticUnavailable(str(exc)) from exc
        try:
            # torch 在 Windows 上用 Intel OpenMP（libiomp5md），默认 KMP_BLOCKTIME=200ms：并行区结束后线程空转 200ms。
            # 要在 import torch 之前设。
            os.environ.setdefault("KMP_BLOCKTIME", "0")
            import torch
            from threadpoolctl import threadpool_limits

            if card is not None:
                try:
                    gpu.check_card(torch, card, ACOUSTIC_GPU_NEED_BYTES)
                except gpu.GpuError as exc:
                    raise AcousticUnavailable(str(exc)) from exc
            torch.set_num_threads(threads)
            # numpy 导入时 OpenBLAS 就按核数建线程池；CLI 先 import numpy，环境变量来不及，所以运行时压到 threads。
            # 对象要留着，限制才一直有效。
            self._pool_limits = threadpool_limits(limits=threads)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._brouhaha = _load_brouhaha(path, device)
                self._dnsmos = _load_dnsmos(threads, device)
        except ImportError as exc:
            raise AcousticUnavailable(f"missing dependency: {exc}") from exc
        except AcousticUnavailable:
            raise
        except Exception as exc:  # 权重或 session 加载失败：照实记未评，不当通过
            raise AcousticUnavailable(f"model load failed: {type(exc).__name__}: {exc}") from exc
        self.threads = threads
        self.device = device
        self.ckpt = path
        if card is not None:
            self.fingerprint = SCORER_TAG + gpu.cuda_tag(card)  # GPU 的分数和 CPU 不逐位相同：指纹分开，续跑不会把两种混在一起

    def score(self, wav_path) -> dict:
        """单条音频 → 声学分数。读不了的音频抛 BadWav；0 帧的音频返回全 None。"""
        x, sr = read_wav(wav_path)
        return self.score_signal(x, sr)

    def score_signal(self, x: np.ndarray, sr: int) -> dict:
        """单声道 float 信号 → 声学分数（标定和合成样本用，不经过文件）。"""
        import torch

        out: dict = {key: None for key in SCORE_KEYS}
        out["speech_s"] = 0.0
        if x.size == 0:
            return out
        x16 = _resample_16k(np.asarray(x, dtype=np.float64), sr)
        with torch.inference_mode():
            seg = self._brouhaha({"waveform": torch.from_numpy(x16)[None, :], "sample_rate": SAMPLE_RATE})
        data = np.asarray(seg.data, dtype=np.float64)
        step = float(seg.sliding_window.step)
        vad, snr, c50 = data[:, 0], data[:, 1], data[:, 2]
        speech = vad >= SPEECH_VAD
        out["speech_s"] = float(speech.sum()) * step
        if speech.any():
            out["c50_mean_db"] = float(c50[speech].mean())
            out["c50_min_db"] = _min_window_mean(c50, speech, step)
            out["snr_db"] = float(snr[speech].mean())
        mos = self._dnsmos(x16, SAMPLE_RATE, False)
        out["dnsmos_bak"] = float(mos["bak_mos"])
        out["dnsmos_sig"] = float(mos["sig_mos"])
        out["dnsmos_ovrl"] = float(mos["ovrl_mos"])
        return out


class UnavailableScorer:
    """检测器不可用时 open_scorer() 返回它：每次 score() 都抛 AcousticUnavailable，调用方据此记未评。"""

    fingerprint = "unavailable"

    def __init__(self, reason: str):
        self.reason = reason

    def score(self, wav_path) -> dict:
        raise AcousticUnavailable(self.reason)


def open_scorer(ckpt=None, *, threads: int = DEFAULT_THREADS, device: str = "cpu", gpu_uuid: str | None = None):
    """AcousticScorer，或者（不可用时）UnavailableScorer。不会抛 AcousticUnavailable（device 不合法除外）。"""
    try:
        return AcousticScorer(ckpt, threads=threads, device=device, gpu_uuid=gpu_uuid)
    except AcousticUnavailable as exc:
        return UnavailableScorer(str(exc))

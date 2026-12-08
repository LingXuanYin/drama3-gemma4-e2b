"""标签的截断值（软、硬两档）。只用于「分数 → 标签」这一步：改了用 --relabel-only 重算，不读音频。

注释里的出处：「§6」「§7.2」指 .scratch/gemma-backbone-distill/research/badcases.md 的章节；
「推断」指社区和规范都没有给数字，是这里定的起点，等人试听和真人录音实测后再调。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Thresholds:
    # 静音时长（秒）。分数分 abs / rel 两套，任一越线即标签。
    silence_lead_soft_s: float = 2.0       # 推断：与 audio.cpp 的 2 s 同量级
    silence_lead_hard_s: float = 4.0       # §6：Space 的 stall 为 4.0 s
    silence_tail_soft_s: float = 2.0       # §6：audio.cpp 尾部静音 ≥2 s
    silence_tail_hard_s: float = 4.0       # §6：Space 的 stall 为 4.0 s
    silence_internal_soft_s: float = 2.0   # §7.2：内部静音 2–4 s 软标
    silence_internal_hard_s: float = 4.0   # §7.2：内部静音 ≥4 s 硬失败
    long_pause_relax_s: float = 3.0        # 推断：文本含 [long pause] 时，内部静音和字间隔两档各加这么多；文本以 [long pause] 开头时，前导静音和首字时间也加
    silence_ratio_soft: float = 0.6        # 推断
    silence_ratio_hard: float = 0.9        # 推断：接近全静音
    # 平稳段（嗡声、风扇、底噪）：1 s 窗内 50 ms 帧电平的标准差 < 1 dB 的连续时长。窗口和 1 dB 是分数定义，在 waveform.py
    stationary_soft_s: float = 2.0         # 推断：2020 条真人录音在 1 dB 下没有平稳段；放宽到 2 dB 仍无 ≥2 s 的段
    stationary_hard_s: float = 4.0         # 推断：2020 条里 ≥4 s 的误报为 0，放宽到 2.5 dB 仍为 0
    # 时间戳（秒）：只在有字级时间戳时判
    nonspeech_tail_soft_s: float = 2.0     # 推断：最后一字之后的非语音
    nonspeech_tail_hard_s: float = 4.0     # 推断
    char_gap_soft_s: float = 2.0           # 推断：相邻字之间的最大间隔
    char_gap_hard_s: float = 4.0           # 推断
    first_char_soft_s: float = 2.0         # 推断：首字（首词）开始时间，有时间戳时判；真人 337 条最大 0.51 s
    first_char_hard_s: float = 4.0         # 推断
    # 时长：期望时长 = sec_per_char_baseline × 字数 + duration_margin_s；慢的一侧超过 duration_ratio_high 倍才判，
    # 快的一侧看比值 sec_per_char / sec_per_char_baseline 是否低于 duration_ratio_low
    sec_per_char_baseline: float = 0.26    # 真人录音（zh 测试集，波形类，2018 条）sec_per_char 中位数 0.265（1%：0.197，99%：0.453），取 0.26；教师数据标定后替换。只用于纯中文目标，英文和混语种不判时长
    duration_margin_s: float = 1.5         # 推断：固定开销（句首、句末停顿），短句靠它不误标
    duration_ratio_low: float = 0.35       # §7.2：时长比区间 0.35×–2.3×
    duration_ratio_high: float = 2.3       # §7.2：超过期望时长的倍数（只判硬）
    finish_length_hard: float = 0.5        # finish_reason == "length" 的布尔分数，≥ 此值即触顶（§7.2 硬）
    empty_audio_hard: float = 0.5          # 0 帧的音频，布尔分数 ≥ 此值即硬
    # 削波：|x| ≥ 0.999 的样本
    clip_ratio_soft: float = 1e-4          # 推断
    clip_ratio_hard: float = 1e-3          # 推断
    clip_run_soft: float = 3.0             # 推断：最长连续段（样本数）
    clip_run_hard: float = 10.0            # 推断
    # 响度（整条 RMS，dBFS）
    loudness_low_soft_db: float = -40.0    # 推断：§6 MarkSight 的静音线为 -45；Space 的 0.003 约 -50
    loudness_low_hard_db: float = -50.0    # §6：0.003 ≈ -50 dBFS
    loudness_high_soft_db: float = -10.0   # 推断，待试听
    loudness_high_hard_db: float = -6.0    # 推断，待试听
    onset_overshoot_soft_db: float = 6.0   # 推断：开头 100 ms 比语音电平高出的 dB
    onset_overshoot_hard_db: float = 12.0  # 推断
    tail_click_soft_db: float = 6.0        # 推断：结尾 50 ms 最大一阶差分，比语音段 p99.9 差分高出的 dB
    tail_click_hard_db: float = 12.0       # 推断
    # 声学（acoustic.py）：只在开了 --acoustic 时有分数。定线见 eval/tools/calibrate_acoustic.py 的 summary.json
    # （D:/drama3_data/eval/acoustic-calibration/）：软档 = 真人干净录音（300 条）上的 1% 分位，硬档 = 0.1% 分位。
    # 阈值只由这批标定录音定出，preset 参考不参与定线。
    reverb_c50_soft_db: float = 18.083     # 标定：干净 C50 均值 p1（1% 的干净录音会被标）
    reverb_c50_hard_db: float = 11.810     # 标定：p0.1
    noise_snr_soft_db: float = 21.211      # 标定：干净 SNR 均值 p1
    noise_snr_hard_db: float = 11.457      # 标定：p0.1
    noise_bak_soft: float = 2.684          # 标定：干净 DNSMOS BAK p1
    noise_bak_hard: float = 2.574          # 标定：p0.1
    # 说话人（speaker/analysis.py、drift.py）：分数是 SIM（cosine）。标定：eval/tools/calibrate_speaker.py，结果在
    # D:/drama3_data/eval/speaker-calibration/summary.json。阈值只在 A 半（100 人）的干净样本上定；B 半（另 100 人）留出，
    # 下面注释里的计数（hit/n）都是 B 上的。同说话人的片段多半同场录制，SIM 偏乐观：教师分布上要复核。
    speaker_margin_soft: float = 0.0       # 定义：某段「与其它参考的 SIM − 与自己参考的 SIM」≥ 0 即归给别的角色。B：干净对话 0/120，塌缩 60/60，互换 60/60
    speaker_margin_hard: float = 0.05      # 推断：200 人的干净单段（2–3 s）margin 最大值 0.0497（embed.json），取整到 0.05。B：干净 0/120
    speaker_cross_soft: float = 0.55       # 标定：A 干净对话的 cross（不同角色段两两 SIM 均值）p99，向上取到 0.01。B：干净 0/120，塌缩 60/60
    speaker_cross_hard: float = 0.58       # 标定：p99.9，向上取到 0.01。B：干净 0/120
    speaker_gap_soft: float = 0.22         # 标定：A 干净对话 gap（同角色均值 − 异角色均值）的 p1，向下取到 0.01。B：干净 2/120（两例都是 gap 触发），部分混入 58/58
    speaker_gap_hard: float = 0.18         # 标定：p0.1，向下取到 0.01。B：干净 0/120，部分混入 58/58（无参考时 gap 单独 58/58）
    # 单角色漂移（drift.py）：窗的 SIM 最低值与整条的落差。A 干净 100 条：p99 = 0.235，最大 0.317。
    # B：干净 soft 4/100、hard 1/100（100 条，soft 的 95% 区间约 1–10%）；换人音频 soft 84/100、hard 66/100。
    drift_soft: float = 0.235              # 标定：A 干净单角色 drift_gap 的 p99，向上取到 0.001
    drift_hard: float = 0.317              # 标定：p99.9（100 条里即最大值）
    # 语种开关（分数键 lang_ref_*，0 或 1，按参考的文字）：门槛字段 ≤ 1 即开，设为 2 即关（不判，也不进分母）。
    # 标定：eval/tools/calibrate_speaker.py，结果在 D:/drama3_data/eval/speaker-calibration/summary.json（drift_window、voice）。
    # 阈值只在 A 半上定，下面的计数是 B 上的（检出 = 换人 / 别人的参考；误报 = 干净 / 自己的参考）。
    drift_gap_gate_zh: float = 1.0         # drift_gap（参考版）只判 zh 参考。定线不变：regression 400 条与 v1 逐条相同
    # 窗间落差 drift_window_gap：真人 zh 分得开（B 上 soft 0.42：误报 1/100，检出 98/100），但教师 zh 的干净误报测不了（round-1 里几乎每个音色只有一条输出）；
    # 教师 en 分不开（B 上：用真人 zh 的 0.42 时误报 2/20、检出 34/45；用它自己 A 定的 0.522 时误报 2/20、检出 24/45）。
    # 所以先关（gate 2.0），阈值留着：要开就把 drift_window_gate_zh 设为 1.0。
    drift_window_soft_zh: float = 0.42     # 标定：真人 zh 干净 A 的窗间落差 p99，向上取到 0.001
    drift_window_hard_zh: float = 0.437    # 标定：p99.9
    drift_window_gate_zh: float = 2.0      # 关：见上。教师 zh 同音色两条输出的 B 误报没有数
    drift_window_soft_en: float = 0.522    # 标定（不启用）：教师 en 干净 A（15 对）的 p99。B：误报 2/20，检出 24/45
    drift_window_hard_en: float = 0.55
    drift_window_gate_en: float = 2.0      # 关：英文参考的窗间落差分不开
    # 整条音色 voice_sim（语音帧拼起来对参考的 SIM，低即不像）：阈值由「随机别的参考」的 A 半定（软 = p95，硬 = p50），自己的参考那列不用来定线
    voice_sim_soft_zh: float = 0.46        # 标定：真人 zh A 的 p95（向上取到 0.01）。B：别人的参考 185/200 检出，自己的参考 1/200 误报（AUC 0.998）。教师 zh 对照：检出 28/30，误报 0/30
    voice_sim_hard_zh: float = 0.23        # 标定：真人 zh A 的 p50（向下取到 0.01）。B：检出 98/200，误报 0/200
    voice_gate_zh: float = 1.0             # 开
    voice_sim_soft_en: float = 0.13        # 标定（不启用）：教师 en A 的 p95。B：别人的参考 50/51 检出，自己的参考 3/51 误报 = 5.9%，超过 5% 的启用线（这一列是上界，混着真的音色不像）
    voice_sim_hard_en: float = 0.03        # 标定：教师 en A 的 p50。B：检出 30/51，误报 1/51
    voice_gate_en: float = 2.0             # 关：B 误报 5.9% > 5%，按定好的规则不启用
    # 转写（按字对齐）
    cer_soft: float = 0.15                 # §7.2：15%–50% 软标
    cer_hard: float = 0.5                  # §7.2：>50% 硬标
    early_stop_soft_chars: float = 3.0     # 推断：最后一段连续匹配（≥2 字）之后，目标里剩下的字数
    early_stop_hard_chars: float = 6.0     # 推断
    early_stop_soft_ratio: float = 0.15    # 推断：占比类规则只在目标 ≥ ratio_min_chars 字时生效
    early_stop_hard_ratio: float = 0.5     # 推断
    missing_run_soft_chars: float = 3.0    # 推断：最长连续漏字
    missing_run_hard_chars: float = 6.0    # 推断
    missing_soft_ratio: float = 0.15       # 推断
    missing_hard_ratio: float = 0.4        # 推断
    insert_run_soft_chars: float = 3.0     # 推断：最长连续多字
    insert_run_hard_chars: float = 6.0     # 推断
    insert_soft_ratio: float = 0.15        # 推断
    insert_hard_ratio: float = 0.4         # 推断
    ratio_min_chars: float = 10.0          # 推断：占比类规则的最短目标长度，防短句误标
    repeat_soft_chars: float = 2.0         # 推断：识别结果里多出来的复读字数（单元字数 × 目标里没有的次数）；2 = 2 字词多说一遍即软标，真人 337 条实测只多中 1 条
    repeat_hard_chars: float = 8.0         # 推断：整句说两遍（目标里没有）即为 硬
    ref_leak_soft_chars: float = 5.0       # 推断：识别结果里来自参考文字稿、目标里没有的公共子串长度
    ref_leak_hard_chars: float = 8.0       # 推断
    latin_words_soft: float = 1.0          # 推断：纯中文目标里的拉丁词数，初步信号，只有软档


def _refuse_constant(name: str):
    raise ValueError(f"threshold JSON may not contain {name}")


def load_thresholds(source=None) -> Thresholds:
    """None 为默认值；路径或 dict 则覆盖给出的键。未知键、非数字、NaN / Inf 直接报错（防止拼错或坏值被静默吞掉）。"""
    if source is None:
        return Thresholds()
    if isinstance(source, Mapping):
        data = dict(source)
    else:
        text = Path(source).read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_refuse_constant)
    if not isinstance(data, dict):
        raise ValueError("thresholds must be a JSON object")
    known = {f.name for f in fields(Thresholds)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown threshold keys: {', '.join(unknown)}")
    values: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"threshold {key} must be a number, got {value!r}")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"threshold {key} is out of range: {value!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"threshold {key} must be finite, got {value!r}")
        values[key] = number
    return Thresholds(**values)

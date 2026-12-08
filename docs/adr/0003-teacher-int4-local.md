# 教师模型用 int4（W4A16）量化权重，在本机 A100 上用 Windows 原生 PyTorch 跑

原版 Drama 3 的 FP8 权重约 37GB，放不进本机 32GB 的 A100（NVIDIA DRIVE-PG199-PROD，sm80）。社区已有 W4A16 量化（`fishaudio/drama-3-int4`，模型卡自称 unofficial，22.1GB），在 Seed-TTS 英文 1,088 条上 WER 1.63%，FP8 为 1.99%，差距在同一 checkpoint 两次运行的波动之内（V1 权重、不设 top-k 采样下的数字；见下方修订）。因此教师模型（生成训练数据、提取对齐 target、测评测基线）统一用这份 int4 权重在本机跑，不租云 GPU。GGUF（`ggml-org/drama-3-GGUF`）没选，因为 llama.cpp 目前不支持声音克隆。

运行方式原定 WSL2/容器里的 sglang-omni，实测走不通：本机两张卡都是 TCC 驱动模式，WSL2 和 Docker 看不到 GPU；切 WDDM 要管理员权限并重启整机，没有做。改为 Windows 原生：fish-speech 参考实现 + 自写 int4 加载层（权重格式为 `(nibble − 8) × 每 128 输入通道一个 fp16 scale`，不依赖 Marlin 内核即可解出），外面包一层与 sglang-omni 字段一致的 HTTP 服务。附带好处：参考实现本身支持多角色和续写历史（sglang-omni 主分支两者都不支持），生成数据与提取 target 用同一份实现。

## 修订（2026-11-26）：权重换成 V2，只量化 routed experts

社区调研（`.scratch/gemma-backbone-distill/research/badcases.md`）发现两件事：一是官方 2026-10-29 重传了权重（HF `256faf5`→`78e5ab7`，社区称 V2），社区测量里长静音、早停类失败在 V2 上基本清零；`fishaudio/drama-3-int4`（`a6f5886`，10-14）是从 V1 量化的。二是这份 int4 连 attention 投影（含 linear attention）也量化成了 int4，vLLM#9844 里它在两个输入上泄漏参考文本 40/60，FP8 为 0/60，原因未隔离。因此教师改为：从 V2 FP8 权重出发，用同一份 `quantize.py` 的 RTN 方法（无需校准数据）只把 routed experts 量化为 int4，attention、shared expert、音频解码器、embedding、`lm_head` 保持 bf16；权重约 24GB，32GB 卡放得下（显存以实测为准）。社区已有的 V2 重量化（`mwalol/drama-3-int4-2910-update`）来历和质量未验证，不用。

## Consequences

- 学生蒸馏的对象和评测门槛的基线都是 int4 教师，不是原版 FP8；中文上 int4 和 FP8 的差距没有公开数据，用本机测得的 test-zh first-take CER 和报告里的 1.00 对照，作为 sanity check。
- 吞吐未知，是 06（20k × best-of-N）的主要风险；慢的话要写 int4 GEMM 核或做批量解码。切 WDDM 不是选项：两张都是计算卡，且机器上有很多会话在跑、不能重启；任何驱动、显卡模式的改动都不做。
- 主 token 采样有一处与 sglang-omni 不同（越过 top-p 的那个 token，sglang 保留、fish-speech 丢弃）；评测和数据生成统一以本机服务为准。

# drama3_train

把 Fish Audio Drama 3 的文本 backbone 换成小模型（Gemma-4-E2B）、其余部分保留，用蒸馏把小模型接上，得到能在本机和端侧跑的中文 TTS。

## 模型角色

**教师模型（Teacher）**:
`fishaudio/drama-3`，蒸馏目标的来源；本项目实际运行的是它的 int4（W4A16）量化版（见 ADR-0003）。
_Avoid_: 基座、原模型、大模型

**学生模型（Student）**:
用 Gemma-4-E2B 替换教师 backbone 后得到的模型；它保留教师的 tokenizer、embedding 表、`lm_head`、音频解码器和 codec，因此属于教师的 Derivative Work。
_Avoid_: 小模型、新模型、Gemma 版

**Backbone**:
Drama 3 里自回归读入文本和音频 token、输出 semantic token 与 hidden 的那部分 LLM；教师里是 Qwen3.5-35B-A3B 结构，学生里是 Gemma-4-E2B。
_Avoid_: 基座、文本编码器、text encoder

**音频解码器（Audio decoder）**:
Drama 3 中接在 backbone 后面、从 backbone hidden 预测其余 codebook 的 codebook-MTP 模块。
_Avoid_: MTP head、声学头

**Codec**:
Drama 3 自带的音频编解码器（`codec.pth`），在波形和多 codebook 离散帧之间转换。
_Avoid_: vocoder、tokenizer

## 项目阶段

**可行性阶段（Phase 1）**:
只做中文、少量说话人，验证学生模型能否接上教师的音频解码器并达到约定门槛的阶段。
_Avoid_: 原型、demo、MVP

**扩展阶段（Phase 2）**:
可行性阶段过门槛后，扩到更多数据和能力的阶段。

## 能力

学生模型在中文上要覆盖教师的全部四项能力，每项单独设门槛。

**声音克隆（Voice cloning）**:
给一段参考音频及其文本，用该音色朗读目标文本。

**多角色（Multi-speaker）**:
同一段文本里用 `<|speaker:0|>`…`<|speaker:15|>` 标出最多 16 个角色，各用各的音色。
_Avoid_: 多说话人对话、dialogue

**Point tag**:
写在文本中某个位置的事件标记（如 `[laughs]`、`[sighs]`），在该位置生成对应的副语言声音。
_Avoid_: 情感标签、指令

**续写编辑（Continuation editing）**:
把先前生成的版本作为 `previous_takes` 放进上下文，只改动文本差异处、其余保持一致地重新生成。
_Avoid_: inpainting、局部重生成

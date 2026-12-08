# 学生模型保留 Drama 3 的 codec、音频解码器和音频 token embedding，只替换 backbone

Drama 3 的 Fish Audio Community License 第 IV(b) 条禁止用其输出去训练或蒸馏任何语音模型，例外是 Derivative Work（定义见第 V 节：用 Drama 3 全部或部分权重初始化的模型）。因此学生模型不能是「纯 Gemma + 用 Drama 3 输出训练」，必须保留 Drama 3 的部分权重；我们选择保留 tokenizer、embedding 表（含音频 token 与 codebook embedding）、`lm_head`、codebook-MTP 音频解码器和 codec，只把 backbone 换成 Gemma-4-E2B 并加输入/输出投影。这与参照方法（Alissonerdx 的 Qwen3.5-9B → MiniMax-H3：保留下游模型、只换上游 LLM）的思路一致。用途限定为研究和个人使用，不提供对外 TTS API（Hosted Service 需单独授权）。

## Consequences

- 以后若想「彻底脱离 Drama 3 权重」重训学生，就不能再用 Drama 3 的输出做训练数据。
- 学生模型及其分发同样受 Fish Audio Community License 约束。
- 训练语料不用 NaturalConv（腾讯 AI Lab）。原因：它的许可第 4(b) 条禁止从腾讯以外的来源下载，而我们的副本是从 hf-mirror.com 下的，字面不符；协调方转达官方下载地址也已不可用（未复核）。口语改用 LCCC-base（MIT）和 KdConv（Apache-2.0）。本机的 NaturalConv 原件保留，不删（协调方确认）；原因和条款原文记在 `D:/drama3_data/datagen/corpus/dialogues/manifest.json` 的 `not_used` 字段里（见 `datagen/README.md`「许可证」）。
- V3 学生（ADR-0004）的文本 token 改由 Gemma 自己的 tokenizer 和 embedding 处理；音频 token embedding、`lm_head`、音频解码器和 codec 仍是 Drama 3 的，本条结论不变。

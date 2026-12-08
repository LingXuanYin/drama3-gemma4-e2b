# V3 学生：文本走 Gemma 原生分词，滑窗放宽到 4096，hidden 只对齐生成行，两阶段训练

Stage-2 成品试听查出几类问题：多人场景音色串、语言标签不生效、中途乱音、方言不自动识别、情感平。审计（2026-12-06，leader 与 AGY 两边独立核对）找到的结构性原因是三条：

1. **滑窗挡住参考音**。Gemma-4-E2B 的 35 层里有 28 层是 512 行滑窗，后 20 层复用前面层的 KV。scene3 的多人条目 24/24 总行数超过 512（prompt 均值 652–853 行，加上约 370 行生成），出错的正是要跨 512 行去取参考或历史的那几类。transformers 在构造注意力层时就把 `config.sliding_window` 存进层里，所以窗宽要在建模型之前定。
2. **文本表示是历史补丁叠出来的**。V2 用 Qwen id 去查冻结的 Gemma 表，Qwen 有而 Gemma 没有的多字词用子词均值，占 43.7%。在这之上又叠了拆字（char_split）、逐字行扩展（char_rows）和字节行；第 3600 步的初始化是在只拆 user 轮的旧拆法下训的，之后改成全段拆再续训，这一步没有量过影响。
3. **蒸馏目标和输入不一致**。span_mask 把生成帧的输入置零，hidden 目标却是教师在没置零的输入上算出来的。var_mse_split 还要求学生 prompt 行的 hidden 去贴教师，而两边的 prompt 行网格本来就不同，只能靠下标映射对上。

## 决定

- **文本用 Gemma 自己的 tokenizer 切**（`student/input_v3.py`）。教师 prompt 里连续的普通文本 token 按原始字节拼回字符串，交给 Gemma 重新切，id 记为 `252288 + Gemma id`；控制 token（教师全部非语义的 added token）和音频帧原样保留。文本行就是 Gemma 原生的 `embed * sqrt(H)` 与 `PLE * sqrt(P)`，冻结，直接从 Gemma checkpoint 装入，没有离线表。不拆字，不留扩展行。
- **滑窗写进 `student.json` 的 `sliding_window`**，在建 decoder 之前替换。V3 取 4096，等于 max_rows，对这些行数就是全局注意力。KV 共享是结构本身，保留。
- **hidden 只监督尾部 T+1 个生成行**（`--hidden-loss var_mse`）。code0 继续对教师 logits 做 KL。不用 span_mask，音频输入抖动取 0.05。
- **控制行正交初始化，每行 RMS 为 1**。音频侧参数和输出投影从一个 V2 学生拷过来（建议用 L0 拟合过输出投影的那个目录），Gemma decoder 用原生权重。
- **两阶段训练**。Phase-1 冻住底模，只训适配器、控制行、音频投影和输出投影。Phase-2 在 0–34 全层加 LoRA，r=128，挂 q/k/v/o 和 mlp；per_layer 门控、投影以及音频解码器（tower）都冻住，不开 grad checkpointing。

## Consequences

- 学生的 id 空间变成两段：教师 id 在 252288 以下，Gemma 文本在它之上。解码入口用 `prompt_transform`（`splitter_for` 读 `input_v2.text == "gemma"`）把拼好的 prompt 转成学生网格，训练和解码走同一个入口。
- 文本行的 hidden 不再和教师对齐，学生的文本表示完全由 Gemma 自己决定。
- ADR-0001 的许可结论不变：学生仍然保留 Drama 3 的音频 token embedding（作为音频投影的先验）、lm_head、codebook-MTP 音频解码器和 codec，所以仍是 Derivative Work。变化只在于文本 token 改由 Gemma 的 tokenizer 和 embedding 处理。
- 旧的 V2、char_split、char_rows 代码保留，旧 checkpoint 照常可以加载。V3 学生不接受 `--char-split`。

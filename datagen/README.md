# datagen：请求构造器

产出评测线运行目录的请求格式（`requests.jsonl`，格式见 `eval/d3eval/runfiles.py`），三处用：
13 的教师 badcase 统计（stats，1,000 条）、04 的中文测试集（eval，1,000 条）、06 的训练数据（train，能放大到 2 万条）。
train 另含两份对话语料（LCCC-base、KdConv），口语条目从它们来，见「对话（train 专用）」。
构造器本身不调用任何语言模型，也不碰 GPU 或付费接口。

## 文件

| 文件 | 作用 |
| --- | --- |
| `corpus.py` | 句子池：字符白名单、句末标点、模板空位、清洗与长度分档、按内容哈希切分、跨份去重叠、排除 Seed-TTS-eval 的文本 |
| `refs.py` | 参考音色池：原神中文配音（pool-v1）、Seed-TTS-eval 中文 prompt |
| `plan.py` | 一套请求的计划：能力、参考来源、长度档、原文（含短原文的下限）、参考、配对子集、改写任务 |
| `rewrite.py` | 改写结果的校验（三类任务的规则、标点与新增字的规则）、阶段二请求的构造 |
| `build_requests.py` | 命令行：`plan`、`apply`、`retry`、`edit-stage2` |
| `dialogues.py` | train 专用：读取 LCCC-base 与 KdConv，清洗、补句末标点、与 stats/eval 重叠守卫，写 `dialogues.jsonl` 和 `manifest.json`（钉住的版本、许可证、计数、不用的来源及原因） |
| `topicfilter.py` | train 专用：话题过滤（政治、性、血腥与战争）的词表和匹配 |
| `plan_train.py` | train 专用的计划：口语占总量约三成（KdConv 窗口与 LCCC 约各半，实际 46:54），剩下的由 CV 与维基补齐；其余分配沿用 `plan.py` |
| `REWRITE_INSTRUCTIONS_TRAIN.md` | train 改写的附加说明（每个角色至少 7 字、话题规则、3–4 人），只给带 `topic_filter` 的任务用 |
| `REWRITE_INSTRUCTIONS.md` | 给改写者的说明（任务格式、三类规则、示例、常见错误） |
| `requirements.txt` | 语料步骤的依赖（pyarrow、zhconv，钉版本） |
| `fetch_preset_voices.py` | 下载 preset 参考音色（既有；构造器已不再读它的输出） |
| `tests/` | 单元测试与端到端测试（不碰 O 盘，用手写小样例） |

## 流程

0. **对话**（train 专用，一次性）：`python datagen/dialogues.py build --lccc-dir D:/drama3_data/datagen/corpus/lccc --kdconv-dir D:/drama3_data/datagen/corpus/kdconv --pool D:/drama3_data/datagen/corpus/pool.jsonl --seed-tts-root D:/drama3_data/eval/seed-tts-eval --out D:/drama3_data/datagen/corpus/dialogues --lccc-sample-mod 4`
   产出 `dialogues.jsonl` 和 `manifest.json`。LCCC 与 KdConv 的文件 sha256 在读取前核对，不对就停下。
1. **语料**（一次性）：`python datagen/corpus.py --cv-dir … --cv-repo … --wiki-parquet … --wiki-sha256 … --wiki-hf-commit … --seed-tts-root … --out D:/drama3_data/datagen/corpus`
   产出 `pool.jsonl`（每行一句，按 key 排序）和 `manifest.json`（来源、钉住的版本与 HF commit、许可证、输入文件的 sha256、切分比例、各档计数、跨份重叠丢掉的条数）。
2. **计划**：`python datagen/build_requests.py plan --config stats --total 1000 --seed 1 --out D:/drama3_data/datagen/stats`
   产出 `plan.jsonl`（每条的完整计划）、`requests.jsonl`（不需改写的：声音克隆和续写阶段一，600 行）、
   `rewrite_tasks.jsonl`（多角色、point tag、续写编辑的改写任务，600 条）、`paired-ids.txt`（计划里标出的配对子集，100 个 id）、
   `refs_report.json`（参考排除名单与原因）、`manifest.json`（每类、每档、每参考来源的条数）。
   train 的计划是 `plan --config train --total 20000 --seed 1 --out <目录>`，另读 `--dialogues`（默认 `D:/drama3_data/datagen/corpus/dialogues/dialogues.jsonl`）和 `--ref-pool`（默认原神池）。
   其余输出一样，改写任务的 `instructions` 字段指向 `datagen/REWRITE_INSTRUCTIONS_TRAIN.md`。stats 和 eval 不读对话，但参考来源改为原神池后它们的输出变了：`tests/test_pinned_outputs.py` 的摘要在 `46e2ad4` 重钉（见「已知的偏离」第 31 条）。**现行的 train 计划是 `D:/drama3_data/cache/tmp/train-20k-plan-v7/`**（`--seed 1`；对话 rules_version 6，共 1,508,127 段，`dialogues.jsonl` 的 sha256 与计划 manifest 的 `inputs.dialogues` 一致）。
3. **改写**：由协调方另派人按 `REWRITE_INSTRUCTIONS.md` 写出 `rewrites.jsonl`。
4. **合并校验**：`python datagen/build_requests.py apply --out <目录> --rewrites <目录>/rewrites.jsonl`
   逐条校验，通过的写入完整的 `requests.jsonl`，拒收的写入 `rejected.jsonl`（带原因），另有 `rewrites_accepted.jsonl` 和 `apply_report.json`。
   `requests.jsonl` 每次 apply 都整个重写，结果只取决于计划和通过的改写。
   apply 之后 `requests.jsonl` 是 1000 行（声音克隆 400、多角色 200、point tag 200、续写阶段一 200），续写阶段二另存。
   这是改写全部通过时的数。build10 用的 stand-in（`apply_check.py`，机械改写，不在仓库里）只通过了 934 行：多角色 134 条，拒收 66 条（40 条句末标点、24 条总长超出 1–20 字、2 条「X：」开头，见第 13 条）；配对 100 条全部应用。
   `paired-ids-applied.txt` 是配对子集里真正进了 `requests.jsonl` 的 id；`apply_report.json` 的 `paired` 写明 listed / applied / missing。
   `generate --ids-file` 遇到不在数据集里的 id 会整批拒绝，所以跑配对子集用的是这个文件，不是 `paired-ids.txt`。
5. **重出被拒的**：`build_requests.py retry --out <目录>` 写 `rewrite_tasks_retry.jsonl`（被拒收的，加上没有写出结果的）；
   重写结果写成 `rewrites_retry.jsonl`，再 `apply --rewrites rewrites.jsonl --rewrites rewrites_retry.jsonl`。
6. **生成**：`python -m d3eval.generate --requests <目录>/requests.jsonl --backend teacher --model-tag <tag> --out <运行目录>`
   （见 `eval/README-generate.md` 的「请求文件」一节）。只跑配对子集：加 `--ids-file <目录>/paired-ids-applied.txt`。
7. **续写阶段二**：阶段一跑完后，`build_requests.py edit-stage2 --out <目录> --run-dir <阶段一运行目录>`
   用阶段一里生成成功（且 wav 存在）的条目造阶段二请求（`requests_stage2.jsonl`，前文是阶段一的 wav 和原文，
   文字是改过一处的文本）。`--ids-file` 按阶段一 id 或条目 id 过滤。阶段一里 `finish_reason` 为 `length`（撞到生成长度上限）的条目
   默认不用，加 `--allow-length` 才放行。

## 文本来源与清洗

- **Common Voice zh-CN**（句子按仓库文档要求为 CC0，`docs/submitting-bulk-sentences.md`）：
  仓库 `common-voice/common-voice` 的 `server/data/zh-CN/cn.txt` 和 `sentence-collector.txt`，
  钉在 commit `a60d9ae9e4f8324f9222f05b6ae2c2ab3993fe70`，稀疏克隆（git 走代理）。仓库代码是 MPL-2.0，这里用的句子按 CC0 处理。
  `wiki.zh-cn.txt` 和 `singleword-benchmark.txt` 没用（见下面「已知的偏离」第 1 条）。
- **中文维基百科**（CC BY-SA 4.0）：`wikimedia/wikipedia` `20231101.zh` 的 `train-00002-of-00006.parquet`，
  hf-mirror，HF commit `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`，sha256 `ec8f6c0dd1418b8fcd454278fb4f2bc7cd0ce8312f29c80b672533942601338f`
  （与镜像的 LFS oid 一致）。读取用单线程（机器的 CPU 限制是 8 线程）。
- **排除**：Seed-TTS-eval 中文的三份列表 `meta.lst`（test-zh）、`hardcase.lst`（test-hard）、
  `non_para_reconstruct_meta.lst` 的全部文本（按规范化后的 key 比对）。三份都排除，不只 test-zh 和 test-hard。
- **清洗**（都在 `corpus.py` 的 `clean_sentence` 里）：
  - 字符：只留汉字（含〇）和中文标点（`，。、；：？！“”‘’《》「」『』…—·`）。ASCII 的 `, . ? ! : ;` 写成对应的中文标点。
    假名、谚文、希腊字母、西里尔字母、拉丁字母、阿拉伯数字、其他符号、表情、空白、零宽字符和私用区字符一律丢。
    繁体用 zhconv 转简体。
  - **数字和拉丁字母的句子整条不进池子**：打分端按字面比对，数字写法（1980 对 一九八〇）与 ASR 不一致就误判，拉丁字母则让整条判成非纯中文、不测 CER。判断在 NFKC 之后，全角也算。
  - 去掉链接、公式符号、方括号和圆括号（与点标签语法冲突）、列表残渣、控制字符、重复标点（省略号不算）。
  - 维基的句子和段落必须以句末标点（`。！？`，后面可接闭引号和闭书名号）结束。
  - 模板空位丢掉：空的《》“”‘’「」『』；标点挨着句号（“：。”“，。”）或挨着另一个标点（“、，”）；
    `由` 后面直接跟标点（“是由、”），但以「由」结尾的常用词保留（自由、理由、缘由、事由、以…为由、路由、源由、之由、所由、无由）；
    “由执导”“由担任”“由主演”“由出演”“由饰演”（链接的人名被去掉后留下的）。
  - 模板的值丢了的句子丢掉（`_STRIPPED_VALUE`）：句末或逗号前的「为」「于」（「万库尔所属的省级选区为。」「主场位于。」
    「隶属于，管理，」「总面积为，」「对于，」），「由其所属的」后直接接「负责」（「由其所属的负责。」），「于处」后接「进行」（「皆于处进行」），
    「人口数量为人。」（数字被去掉，只剩「为人」；build10 新加的这一条，去掉 5,029 条）。
    整词不丢：行为、认为、作为、妄为、非为（胡作非为）、为所欲为、无所不为、尽力而为、单于、淳于、在于，、终于，、走向，、由其所属的公共社区负责。
    CV 句子一条都不丢（CV 句子没有句末标点，规则碰不到）。
  - 以逗号、冒号等悬空标点结尾的句子，以标点开头的句子（切句留下的尾巴），引号和书名号不成对的句子，汉字占比不足 60% 的丢掉。
  - 长度：CV 句子 4–60 字；维基段落 61–160 字（上限是因为服务不分块，2048 token 上限）；维基句子是段落切出的单句，4–60 字。
  - 去重按规范化后的内容。
  - **跨份重叠**：8 个字以上的核心文字（去掉标点）完整出现在另一份的某条里，这条就丢掉（按前 8 字建索引，线性扫）。
- **清洗后**（当前池子，`manifest.json` 的 `counts`）：CV 3,594 句；维基段落 24,443 段；维基句子 365,479 句；合计 393,516。
  模板挖空丢掉 11,875 条（句子 11,705、段落 170）；跨份重叠丢掉 CV 32、维基段落 11、维基句子 1,523，合计 1,566。
- **切分**：按规范化内容的 sha256 固定分成 eval 20% / stats 30% / train 50%。维基段落的句子跟着段落走，
  同一段落的所有片段在同一份里，并且一个段落在一套请求里只用一次。
  各份各档的池子（CV 与维基合计，句子数）：eval ≤20 字 25,132、21–60 字 48,115、>60 字 4,908；
  stats 38,019 / 72,108 / 7,323；train 64,052 / 121,647 / 12,212。

## 对话（train 专用）

train 的口语来自两份对话语料：LCCC-base 和 KdConv。它们只进 train 的计划；stats 和 eval 不读。NaturalConv 不用，见「许可证」。读取、清洗和版本钉住都在 `dialogues.py`，
结果写进 `D:/drama3_data/datagen/corpus/dialogues/`（`dialogues.jsonl` 和 `manifest.json`）。

- **LCCC-base**（`silver/lccc`，`lccc_base_{train,valid,test}.jsonl.gz`）：HF commit `5bd582fa28cd7143f2f9c852e08e23089d677c44`，
  三个文件和 README 的 sha256 写进 manifest。许可 MIT（dataset card 标注）。每行是一段对话：分词的话语列表，词间有空格。
  只读数据，不运行仓库里的 `lccc.py`（下载内容当不可信数据）。
  取 1/4 样本：每行原始字节的 sha256 前 8 位模 4 为 0 才读（按内容决定，不按顺序）。全量约 6.85M 段，取样后 1,713,734 段。
  取 1/4 是为了体量：train 的 LCCC 口语只需约 3,200 条（见「配比」），1/4 已有 150 万段可用对话。
- **KdConv**（`thu-coai/kdconv`，经 hf-mirror.com 下载，HF commit `460c94a39c1498241b3c7e94a22be25e1489601e`）：film、music、travel 各 train、dev、test 共 9 个 JSON，
  以及 README 的 sha256 写进代码与 manifest。4,500 段（10–32 轮，平均 19 轮），全部读取。许可 Apache-2.0（见「许可证」）。
  没有说话人字段，按位置交替（0、1、0……）是假设，不是从数据里读出来的。文件里的 `name`（影片、歌曲或地名）和 `attrs`（知识库的指向）不是台词，不读。

### 清洗

按轮次，顺序如下。丢掉的轮次记一个原因（manifest 的 `counts` 里是 `reason:<来源>:<原因>`）。

1. **LCCC 专用**：去掉所有空白（词间空格）；空的丢（`empty`）；网络笑声（两个以上的「哈呵嘿嘻嘤呜」）和 233、2333 丢（`netspeak`）；
   同一个字连续 4 次以上丢（`repeat`，如「圈圈圈圈」「啊啊啊啊」，3 次保留，如「啊啊啊」）；两个以上连续的点或句号合成一个「…」。
2. **两个来源都用池子的句子规则**（`corpus.clean_sentence`，长度 1–160 字）：只留汉字和中文标点（简繁转换）；丢掉数字、拉丁字母、
   表情、@、链接、括号、列表残渣、重复标点、模板残留、引号或书名号不成对、汉字不足 4 个或占比不足 60%、以逗号等悬空标点结尾或以标点开头的（`rule`）。
3. **话题**（`topic:<类别>`）：`topicfilter.flags` 命中政治、性、血腥与战争的词就丢。子串匹配，词表故意偏宽（协调方接受过度丢弃）。词表按类补全过（领导人与党派、异见人士、领土与事件、杀戮与自杀、性的词；现行版本是 `RULES_VERSION` 6）。政治人物只用带国名的「国政治人物」「国政治家」，不用裸词，所以清朝、明朝等古代官员的传记不丢（见「已知的偏离」第 26 条）。
4. **排除**：与 Seed-TTS-eval 文本相同的丢（`excluded_eval_text`）。
5. **去重**：与句子池的 393,516 个 key 相同，或本次运行中先出现过的，丢（`duplicate`）。
6. **重叠**：与 stats 或 eval 文本的核心文字（去掉标点）有 8 字以上的子串包含关系（任一方向），只丢这一条训练轮次（`overlap`）。stats 和 eval 的记录不动。

**句末标点**（`fill_final_mark`，在 1–3 之后、4–6 之前）：轮次不以 。！？ 结束的（闭引号可以在标点之后），补一个：以 吗、么、呢 结尾补「？」，其余补「。」。闭引号（”’」』）之前补，书名号（》）之后补，所以「我们看《中国女排》」补成「我们看《中国女排》。」。查 4–6 时补标点前和补标点后两种写法都比对：与 stats、eval 或池子里的句子相同的都丢。补完超过 160 字的丢（`rule`）。以省略号结尾的按同一规则补「。」（「好吧…」→「好吧…。」）。

最终构建的计数（`manifest.json`，rules_version 6，共 1,508,127 段；词表最后一次改动后重建）：

| 原因 | LCCC | KdConv |
| --- | ---: | ---: |
| 原始轮次 | 5,046,049 | 85,596 |
| 可用轮次 | 3,123,046（62%） | 52,383（61%） |
| `netspeak` | 311,839 | — |
| `repeat` | 39,852 | — |
| `rule` | 1,134,449 | 26,168 |
| `duplicate` | 432,000 | 6,698 |
| `topic` 政治 / 性 / 暴力 | 761 / 436 / 3,580 | 81 / 18 / 232 |
| `overlap` / `excluded_eval_text` | 85 / 1 | 16 / 0 |
| 有可用轮次的对话段数 | 1,503,628 | 4,499 |

`rule` 的分项（LCCC 的是改动前跑的诊断，逐条复现 `clean_sentence` 的检查顺序，占原始轮次，前 4 万段 154,058 轮；`clean_sentence` 这次没改，仍适用）：
LCCC：汉字不足 4 个 10.4%，数字、拉丁字母、符号或表情 8.7%，重复标点 2.4%，悬空结尾 0.4%，以标点开头 0.3%。
KdConv：没有逐条诊断。85,596 轮里 24.1% 含数字，4.2% 含拉丁字母（两者可重叠，合计 27.2%）；`rule` 丢弃 26,168 轮（30.6%），量级接近，但没有逐条核对是不是同一批轮次。
汉字不足 4 个的，多是「好的」「是啊」「拜拜」这类短回应，它们没进训练（见「已知的偏离」第 24 条）。

### 单元、窗口与角色

一段对话是一个单元，一次计划里它的轮次只用一次（单元 `unit` 是 `lccc:<原始行 sha256 前 16 位>` 或 `kdconv:<domain>-<split>-<序号>`）。一段最多给一个条目，所以 KdConv 的供给上限是 4,499 段。`plan_train.py` 里：

- **双人多角色**：从对话里取连续 2–4 条可用轮次（中间不能有丢掉的轮次），说话人按位置交替（0、1、0……）；
  每个角色的台词合计至少 7 字（标点计入）；总字数落在该长度档。三人、四人不从对话来（对话按两人交替处理）。
  来源：先取 KdConv，上限是口语总量的一半，即 3,000 条（实际 2,770 条，差 230 条；原因没有逐条查，可能是每段只用一次的供给，也可能是两人窗口的字数下限）；其余的双人槽位由 LCCC 窗口补（969 条，都在 ≤20 档）。
- **三人、四人多角色**：是改写任务，原文来自 CV 或维基，角色下限同样是 7 字，所以 3 人的原文至少 21 字、4 人至少 28 字。
- **单句能力的口语**：口语总量（train 的 30%）减去对话窗口后的余数，由 LCCC 轮次补，按三个能力的条数分配（各占该能力条数的 14.7%，合计 2,261 条：声音克隆 881、point tag 675、续写 705）。
  point tag 和续写的口语原文仍要改写（插标签、改一处）；声音克隆不改写。
- 台词补句末标点（规则见「清洗」）：以 吗、么、呢 结尾补「？」，其余补「。」。这是确定性的规则，个别会补错，见「已知的偏离」第 22 条。

### 抽样（清洗后，读过）

- **LCCC，50 段**（改动前读过，均匀抽样，seed 20261127；本版没有重读。可用轮次从 3,136,211 减到 3,125,670，原因是去重现在也比对补标点后的写法，以及 KdConv 先读、共用同一个去重集合；两者没有分开统计）。多数是自然口语，例如「羡慕这种有追求的人」「唉我丧了好久了…」「想搭讪骗你信任的吧？」「别把谁都想的那么坏了我啥也没有骗我什么呀」「你们教官还不错，我们教官太爱跟女的说话了，颜值还不高」。
  坏的类型：（1）原语料的错字或乱序，约 5 段有明显问题，如「今好静书 / 天天开心微」（拆字）、「那真心不是我得」，清洗不纠错；（2）无标点的长串粘连，如「对呀对呀已经送人了这是翻出来送之前的照片太想念了周五出去玩吧」；
  （3）语境依赖，如「这你都能听说」「是因为无聊…」「其实，我才是捡的。」，单独放进单句能力时会悬空。规则挡不住（3），这里也没去掉。
- **NaturalConv，50 段**：改动前（规则版本 2，含 NaturalConv）读过，现在不用，这一段不再适用（见「许可证」）。
- **话题丢弃，20 条**（改动前抽的，均匀抽样，取自 LCCC 1/4 样本和当时的 NaturalConv 全量里被话题过滤丢掉的轮次；其余结论不变）：
  - 真命中约 6 条：「不能用少部分的血腥抹杀掉整个维族的荣耀！」「……我觉得这归根结底还是民进党的原因啊。」「莫雷涉嫌港独言论事件都还没有解决呢。」「埃马纽埃尔·马克龙这个总统也是很牛的啊」「啧啧啧你说的这么血腥」。
  - 边界约 5 条：影视作品的战争或谋杀情节（「高分级别的战争片啊！」「该片以一桩双重谋杀案为背景」），选举广告的政策，「如果你是党员，请问你是哪个政党？」。
  - 误伤约 9 条：比喻或夸张（「来，我保护你，绝对不会被杀」「叔，大千已经为了作业阵亡了」「围观一场战争！」「晚了，人已被杀了」「两个女人的战争演得很好」），体育用语（「还有一场还是国内选手对战争夺四强」），剧中角色（「夏天演的书记很有挑战性」），玩笑（「我们的选举是有标准的」），子串（「防止了一些模仿性行为」里的「性行为」指模仿犯罪；「我国会去提高」里的「国会」）。
  粗估误伤约一半（样本只有 20 条）。误伤主要是夸张和比喻的用法，减少它们的办法见「已知的偏离」第 26 条。
- **终版词表的计划抽样**：从 v4 计划里被终版词表丢掉的 678 条（3.4%）随机抽 30 条（`random.Random(20261202)`，逐条读过，记录在 `D:/drama3_repo/.tmp/d3-eval/corpus/control2/final/read_filtered_plan_30_r6.txt`）：明显误杀 6 条（战斗 2 条：游戏和动画角色的战斗力、战力；作战 1 条：游戏里的召唤；大跃进 1 条：围棋比喻，同条还有战斗；议会 1 条：在评议会里，子串；当局 1 条：平常的地方官员安排），边界 5 条（抗日纪念馆的地名，毛主席纪念堂的景点提及，小说里的作战和围攻，「啪啪」有歧义），在类内 19 条。
  v7 的 100 条抽读（`random.Random(20261204)`，逐条读过，记录在 `D:/drama3_repo/.tmp/d3-eval/corpus/control2/final/read_plan_v7_100.txt`）：类内但词表没覆盖的 5 条（尸身与蛆、消灭敌人、俘虏、中箭身亡、小说里的剑刺致死），边界 2 条（《好色客》杂志名，枪支弹药的购置），另有 1 条残句「产生神经毒素脂多糖与。」（悬空连词，规则没拦）。
- **KdConv，30 段**（上一版计划（v5）的 KdConv 窗口里用 `random.Random(20261127)` 抽 30 段，带角色标签，逐段读过，v7 没有重读：`D:/drama3_repo/.tmp/d3-eval/corpus/samples/kdconv_30_runs.txt`）。
  30 段里每段都是一来一往：问了就答，答了就接，两人的轮次逐段交替。话题是电影、音乐、旅游，人名、片名、地名多（「《一个好人》」「洪金宝」「大觉寺」），样本里没有数字和拉丁字母。
  原样的例子：「你知道陶喆吗？」「知道一些，他是美国国籍。」；「你看过《可可西里》吗？」「看过啊，它可是由著名导演陆川新自编剧，执导的电影呢。」
  问题：（1）问答式的知识闲聊，口语感比 LCCC 弱（我的读法）；（2）第 3、11、19 段各有一轮是百科条目式的陈述（如第 11 段「北京古观象台是世界上现存最古老的天文台之一……」），第 24 段的一轮偏向罗列，读起来像文本；（3）错字原样保留（「情楚」「你指定想不到」，像是录入笔误）。
  结论：KdConv 可以当干净的多轮对话用，但语气偏书面，口语语气主要靠 LCCC，两者各占一半是按这个读法定的（我的读法）。百科轮次没有去掉，见「已知的偏离」第 29 条。论文没读；交替是假设，这 30 段里没有看到错位。

### 许可证

- **LCCC-base**：MIT（dataset card 标注）。
- **KdConv**：Apache-2.0（HF 数据卡的 `license: apache-2.0`，README 的 sha256 在 manifest 的 `sources.kdconv.readme_sha256`）。论文 Zhou et al., ACL 2020（arXiv:2004.04100）。
- **NaturalConv**：不用。腾讯 AI Lab 的条款（`LICENSE`，sha256 `b51724699c7602950328471609ef586995eb7ecb870a93bc45eea79cd1a9946e`）第 4(b) 条禁止从腾讯以外的来源下载数据集；我们的副本是从 hf-mirror.com 下的，字面不符；官方下载地址现在也拿不到（协调方转达，未复核）。第 3 条只许个人非商业的科研与学术发表。第 4(b) 条原文记在 manifest 的 `not_used.naturalconv.clause_4b`，原因是 `not_used.naturalconv.reason`。

  本机的 NaturalConv 原件和派生文件已删除（2026-11-29，协调方定：条款不许第三方来源，留着没有用处；见「已知的偏离」第 27 条）。

## 配比

下面 stats、eval 的计数是 preset 版（build10）的旧数；换成原神池后 stats 和 eval 还没重出，重出以后要重量。
train 的 200 条小批次已按原神池出（`D:/drama3_data/datagen/train-200-genshin/`）：声音克隆 60（原神 45、无参考 15）、
多角色 46（35 / 11）、point tag 46（35 / 11）、续写编辑 48（36 / 12）；文本来源是 CV 160 句、维基段落 40 段（选文时 CV 排在前面）。
先就绪的请求行是声音克隆 60 条加续写阶段一 48 条，共 108 行；多角色和 point tag 的 92 条要改写，续写阶段二的 48 条要改写，并且要等阶段一的生成结果。

stats（默认 1,000 条）：声音克隆 400、多角色 200、point tag 200、续写编辑 200（阶段二；阶段一的原文请求另 200 条，
在 `requests.jsonl` 里，`meta.stage` 为 1）。

- 参考来源：每个能力内原神中文配音（来源名 `genshin`）约一半、中文约三成、无参考约两成（按比例分配，取整后精确相等）。
- 长度档（字数不算空白和标签）：≤20 / 21–60 / >60（61–160）＝ 4:4:2。短原文的下限（只在 ≤20 档）：
  多角色 2 人对话的原文至少 12 字，3 人至少 18 字（每个角色一整句）；续写编辑的原文至少 12 字。
  stats 的多角色 ≤20 档 80 条（2 人 47、3 人 33；3 人的原文来自 CV 句子 10 条、维基句子 23 条，3 人最短 18 字、2 人最短 12 字，没有移档）。两档的中位数是 19 和 13 字（合计 80 条的中位数 16）。
  3 人的 33 条里，20 条不删字就能写进 20 字（每句加句末标点），13 条要删 1–3 个修饰字（`REWRITE_INSTRUCTIONS.md` §4 有例子）；2 人的 47 条都不用删。
- 配对子集（在 1000 条之内；计划里的 id 写在 `paired-ids.txt`，每条的 `meta.paired` 标记）：
  - `long-multi-sentence`，60 条：声音克隆里 >60 字的条目（63–160 字），原文 3–14 句，来自维基段落。
  - `multi-speaker`，40 条：多角色条目，各角色都有参考音色，且原文多于 20 字（最短 22 字）。
    无参考的不配对（判不了串声）；20 字及以下的不配对（太短，串声判不出）。
  - 配对只决定哪些槽位和哪些文本被配对；能力、长度档、参考来源的联合计数和不配对时完全一致。

eval（04 的中文测试集）：比例同 stats；1000 条能规划（CV 335 句、维基段落 200 段、维基句子 465 句）。最终条数由 04 定。

train（`--config train --total N`）：声音克隆 30%、多角色 23%、point tag 23%、续写编辑 24%；
参考只用原神中文配音 75% 和无参考 25%（中文参考是评测集的音频，train 不用）；长度档同 stats。
现行计划（v7，20,000 条）的能力：声音克隆 6,000、多角色 4,600（双人对话 3,739、改写 861）、point tag 4,600、续写编辑 4,800；参考：原神 15,000、无参考 5,000。文本来源：口语 6,000（30.00%：KdConv 窗口 2,770、LCCC 窗口 969、LCCC 单句 2,261），维基段落 2,929、维基句子 9,235（合计约 61%，CC BY-SA），CV 句子 1,836（约 9%）。

每条的 `meta` 有：`dataset`（`datagen-stats` 等，成为运行目录的 dataset）、`ability`、`ref_source`、`cer_text`、
`text_source`（如 `common-voice/line`、`wikipedia/sentence`）、`length_bucket`、`split`、`item_id`、`ref_ids`；
配对的条目另有 `paired`；多角色另有 `speakers`（角色号与参考 id）和 `segments`（每段的角色号与文字）；
续写的阶段二另有 `stage`、`stage1_id`、`original_text`、`edited_text`、`edit`（op、start、end、before、after）。

## 参考音色

- **原神中文配音**：`D:/drama3_data/voices/game/genshin/pool-v1/pool.jsonl` 的 571 行（每行 file、speaker、text、dur），
  音频在同目录的 `audio/`（48 kHz wav）。来源是 ModelScope 上 `simono/genshin-voice` 的中文配音（`datagen/tools/build_genshin_pool.py` 里的 base）；
  许可没有查（没查）。池子由那个脚本筛过：5–12 秒、故事和友情类台词、峰值和突变都在范围内、人声分离的残留足够低。
  构造器读池子时丢掉三类：转写里有 `{ } < > #` 或反斜杠的（游戏的模板占位，或一段里两个角色的对话；pool-v1 里 19 条）；
  每秒实字少于 1.5 的（整段基本是喘气、笑、哭喊或长停顿；pool-v1 里 7 条）；超过 60 秒的（pool-v1 里没有）。
  另按声学扫描点名剔掉 4 条带噪或判不了噪声的（`refs.py` 的 `NOISY_CLIPS`：Qiqi、Mountain Shaper、Sara、Nechca 各一条；扫描在 `D:/drama3_data/eval/ref-pool-acoustic/`）：教师会把参考音的噪声带进生成结果。只到 soft 线的 9 条保留。
  同一个角色在池里用了两个名字的有 7 组（`refs.py` 的 `SPEAKER_ALIASES`），按一个角色算。
  留下 541 条、220 个角色，每条的音频文件都要存在，缺一个就报错停下。池子文件只读。2026-11-29 用 paraformer-zh 核过
  池里文字和音频：552 条（未按语速筛前）CER 中位 2.9%、均值 5.1%，偏高的是游戏专名的同音误听和非语音片段。
  多角色的每个角色取不同的角色（在留下的角色里均匀抽）；一个角色的条目按文件名顺序轮流用，计数器在每个计划里新建一次。v7 计划（20,000 条）的用量：原神参考 19,311 次，221 个角色全部用到（每个角色 63–109 次，中位数 87），545 条参考全部用到（每条 16–101 次，中位数 30）。
  丢掉的条目（id、speaker、reason）写进 `refs_report.json` 的 `genshin` 段和 `manifest.json` 的 `references_excluded`；
  池子的路径和 sha256 写进 `manifest.json` 的 `inputs.ref_pool`。
  计划条目的 `refs[].speaker` 是角色名；请求行的 `meta.ref_ids` 和 `meta.ref_speakers` 同序对齐，没有角色名的来源（中文、无参考）是 null。
  改写后生成的请求行（apply）和续写阶段二的请求行都带着 `ref_speakers`（阶段二照阶段一的 meta 复制）。
- **中文**：`D:/drama3_data/eval/seed-tts-eval/zh/meta.lst` 的 prompt 音频和转写。meta.lst 有 2020 行，
  不同的 prompt 音频 1010 个，每个来自不同的说话人（说话人号是文件名前缀，如 `10002287-00000094.wav` 的 `10002287`，已核对）。
  只给 stats、eval 和 eval04 用（train 不用；eval04 只用声学扫描合格的，见「eval04」一节）。多角色的各角色取不同 prompt，也就是不同说话人。stats 用到 385 次（323 个 prompt，最多 3 次）。
- **无参考**：`references` 为空。

多角色的参考：每个角色一条参考，参考的 text 前面加 `<|speaker:N|> `，角色号从 0 连续。

## 多角色参考重抽

教师常把多角色对话里的几个角色说成同一个声音，同一组参考重新采样基本救不回来。所以多角色请求只用两两说话人相似度低于池内中位数的参考组合；说话人质检判串声（badcase 记录的 labels 里有 `speaker_mix`）的行，下一轮整组换一套新参考。两条命令只改 `requests.jsonl` 里的参考字段（`references`、`meta.ref_ids`、`meta.ref_speakers`、`meta.speakers`）；换下来的那组记进 `meta.tried_ref_sets`，其余字段原样。

- **嵌入**（池子变了就重跑）：`python datagen/tools/embed_ref_pool.py --ref-pool D:/drama3_data/voices/game/genshin/pool-v1/pool.jsonl --out <嵌入目录> [--device cpu|cuda] [--threads 8]`。写出 `<嵌入目录>/embeddings.npz` 和 `meta.json`（池的 sha256、阈值 = 不同角色参考对余弦相似度的中位数、对数）。嵌入器打不开就退出码 5、什么都不写。`--device cuda` 用的是 A100（教师的卡，一次只跑一个任务），要先拿 `teacher/gpu_lock.py` 的锁；拿不到就用 `--device cpu`。
- **重画**：`python datagen/redraw_refs.py --requests <requests.jsonl> --ref-pool <pool.jsonl> --embeddings <嵌入目录> --seed <整数> [--mixed-from <上一轮运行目录>] [--out <路径>]`。不给 `--out` 就原地改写。结束时打印一行 JSON 汇总：总行数、带参考的多角色行数、换了几行、重试时带 speaker_mix 却没有参考可换的行数（只在重试时有数，首轮为 `null`）、阈值。输出所在目录（`--out` 的目录，原地改写时是 `--requests` 的目录）里有 `results.jsonl` 或 `run.json` 就拒绝、不写：这一轮已经生成过，改了参考会把旧音频配上新参考。

什么时候跑：

- **首轮**：`build_requests.py apply` 写出 `requests.jsonl` 之后、生成之前，不给 `--mixed-from`，原地跑。参考组合里任一对相似度达到阈值的行换成合格组合，合格的不动，跑两次结果一样。`local_rewrite.py run` 不带 `--no-apply` 时，跑完（没被中断）会自动 apply，整个重写 `requests.jsonl`，没有待改任务时重跑也一样；所以首轮重抽要等改写进程退出、改写出的行已经在 `requests.jsonl` 里之后再跑。`apply` 每次都整个重写 `requests.jsonl`，所以每次 apply 之后都要重跑首轮。
- **重试轮**：`python -m teacher.rounds next --rounds <各轮运行目录> --out <新一轮运行目录>/requests.jsonl --max-takes 6` 写出下一轮的请求文件之后、教师生成之前，对它原地跑（这个文件放进新一轮的运行目录，不放上一轮的：上一轮的目录里有 results.jsonl 和 run.json，守卫会拒绝），`--mixed-from` 指上一轮的运行目录。文件里的 id 必须正好是上一轮的重试集（末条 badcase 记录为剔除、没被教师拒绝），对不上就报错、什么都不写（指错目录或指到更早的轮次会在这里拦下）；空文件原样放过。带 `speaker_mix` 的行整组换新，新组的角色不和这一行以前试过的任何一组重合；别的行不动（因别的原因重试的照旧参考）。同一个 `--mixed-from` 跑第二次不再换；换过的行在 `meta.ref_redraw_round` 里记下是哪一轮换的。汇总里 `speaker_mix_without_refs` 是 `null`，说明忘带了 `--mixed-from`。
- **总次数含第一次共 6 次**：`teacher.rounds next` 和 `collect` 都传 `--max-takes 6`，两边必须是同一个值（默认是 5，要显式传）。
- 没有参考的多角色行（`references` 为空）换不了，按原样重新采样。

## eval04：多角色与续写编辑的中文测试集

两套各规划 280 条（`--total 560`），目标是拒收后各 ≥200。多出的条数是给改写拒收留的余量：每套要保住 200 条，通过率至少要 71.4%。06 的 train 改写（同一个 `local_rewrite.py`）一轮通过率是多角色 74%、续写 88%，但 train 的多角色改写全是 3～4 人、超过 20 字的任务，eval04 的多角色大多是 2 人，套不过来；实际通过率改写一轮才知道，不够 200 就用 `build_requests.py retry` 补一轮。
为什么要 200 条：CER 门槛是「学生 ≤ 教师 + 0.7 个百分点」。单角色 test-zh 上 50 条配对比较能分辨约 0.4 个百分点（95% 区间半宽），按条数开方外推，200 条约 0.2。这是外推：多角色的 CER 逐条波动更大，它的实际分辨力没有量过，教师基线出来后复算。

- **能力**：多角色和续写编辑各一半。多角色**只有 2 个角色**：带参考的 3 角色及以上教师自身做不干净（06 首批 3/3、4/4 参考 53 条没有一条通过说话人质检，换成同角色真人录音检测器能归对，见 spec 38），在教师做不成的项上比「学生 ≥ 教师 90%」没有意义。长度档沿用 stats 的 4:4:2（≤20 / 21–60 / >60）。
- **文本**：eval 切分（和 `eval` 配置同一份池子）。话题过滤和训练数据一样（去掉词表命中的句子），每个角色至少 7 字（标点计入），≤20 字的原文至少 12 字。
- **参考**：两套都只用中文 prompt（Seed-TTS-eval zh，1010 条里的合格的 967 条）。多角色的每个角色取不同的 prompt，也就是不同说话人。不用原神参考；`refs_report.json` 里的 `genshin` 段仍是原神池的报告，请求里没有它。
- **改写说明**：任务带 `topic_filter: true`，所以用 `REWRITE_INSTRUCTIONS_TRAIN.md`，和训练数据的规则一致。

命令：

```
# 1. 合格名单（已生成，提交为 datagen/zh_refs_excluded.json）
python datagen/tools/screen_zh_refs.py --scores D:/drama3_data/eval/zh-ref-acoustic/scores.jsonl --out datagen/zh_refs_excluded.json
# 2. 计划：默认读上面的名单；名单缺失，或没有覆盖池子里每条中文 prompt，就报错停下
python datagen/build_requests.py plan --config eval04 --total 560 --seed 1 --out <目录>
# 3. 改写与合并（改写由协调方按 REWRITE_INSTRUCTIONS.md 和 REWRITE_INSTRUCTIONS_TRAIN.md 写出）
python datagen/build_requests.py apply --out <目录> --rewrites <目录>/rewrites.jsonl
# 4. 续写阶段二与地板（阶段一是 requests.jsonl 里 meta.stage 为 1 的 280 条，教师跑一次，运行目录记为 <阶段一运行目录>）
python datagen/build_requests.py edit-stage2 --out <目录> --run-dir <阶段一运行目录> --floor
```

合格名单（`datagen/zh_refs_excluded.json`）：扫描的 1010 行里，SNR、DNSMOS BAK、C50 任一项到 soft 或 hard 线（用 `<=`，阈值取 `eval/d3eval/badcase/thresholds.py`），或任一项判不了（缺失、空或非数），或打分出错的，剔除（共 43 条）。文件里记每条的原因、所用阈值和扫描文件的 sha256。阈值或扫描变了，就重跑工具、重新提交这个文件。

阶段二和地板：

- 阶段一只由教师跑一次，它的音频就是教师和学生共用的固定上一版。阶段二的 `previous_takes` 用这份音频和它的原文，两边看的上一版是同一个。
- `--floor` 另写 `requests_stage2_floor.jsonl`（名字跟着阶段二的输出文件走，`--output X.jsonl` 时是 `X_floor.jsonl`）：和阶段二逐条相同（id、文字、参考、采样设置都一样），只是没有 `previous_takes`，meta 里 `control` 为 `floor`。评测用它让教师「不看上一版」生成一次。不加 `--floor` 时只写阶段二文件，和以前逐字节一样。

已知差距：

- 多角色的原文全是改写出的书面文字（从 CV 句子和维基句子改成对话），没有真实对话语料，也没有 3 人以上。
- 话题过滤是子串词表，挡不住词表之外的口号式句子。例如 seed 1 的计划里 `eval04-ms-0001`（「……走好新时代的长征路」）没有命中，我的读法是时政口号句，要靠改写者按 `REWRITE_INSTRUCTIONS_TRAIN.md` 第 2 节换成中性的说法。
- `local_rewrite.py`（读代码，没跑）：计划目录它能读（manifest、plan、rewrite_tasks 都在），但提示只读 `REWRITE_INSTRUCTIONS.md`，不读任务的 `instructions`，提示里没有 7 字的角色下限和话题规则（校验器照样拦，要多轮重试）；重试校验用 `rw.validate`，话题拒收只在 `apply` 时出现；默认不跑多角色，要加 `--types multi_speaker,continuation_edit`。
- eval04 没有配对子集（`paired-ids.txt` 为空）。

## 已知的偏离与待定

1. **中句（21–60 字）CV 不够，且没用 CV 仓库里的 `wiki.zh-cn.txt`**：CV zh-CN 的 21–60 字句子只有 178 句（三份合计），
   stats 只能拿到 50 句。所以中句的池子补了维基句子（同一段落的各句共用一个单元，不跨份，不重复）。
   stats 实际用到：CV 句子 378 条（≤20 字 328、21–60 字 50）、维基段落 200 条（>60 字）、维基句子 422 条（21–60 字 350、≤20 字 72）。
   `wiki.zh-cn.txt` 是 CV 仓库里从维基抽的句子（49,981 行，2,513,130 字节），工单把短、中句定为 CV（CC0），它不在工单的来源表里，
   这里没用。它是现成的中句来源，能补上这里的缺口；许可证按维基（CC BY-SA）算，未核实 CV 的标注。要不要纳入需要定。
   如果要严格只用 CV，stats 的 21–60 字档装不下。
2. **训练集的文本来源（需确认）**：20,000 条里 CV 只有 1,836 句（约 9%），维基文本约 61%（CC BY-SA），口语约 30%（LCCC-base 与 KdConv，MIT 与 Apache-2.0）。
   训练数据能不能用 CC BY-SA 的文本需要确认。若不能，维基部分要换；CV 句子只有 1,836 句（每句只用一次），远达不到 2 万条。
3. **原神参考的许可没有查（没查）**：参考是游戏角色的配音，来源是 ModelScope 上 `simono/genshin-voice`，许可和用于训练的条件要她定。
   preset 的英文参考已停用（试听发现混入他人人声、混响），所以参考和原文现在都是中文，不再跨语言。
4. **原神参考池 571 行，留下 541 条、220 个角色**：train 用 75% 的原神参考（v7 计划里 15,000 条），角色均匀抽、每个角色的条目轮流用。剔掉带噪参考后重建的 v8 计划（`D:/drama3_data/cache/tmp/train-20k-plan-v8/`）541 条全部用到，每个角色 65–110 次；上面带 v7 的用量数字是剔除前的。早先 200 条小批次的数（151 条用原神参考，108 行里用到 72 个角色）是旧计划的，不再适用。
5. 续写编辑的 `requests.jsonl` 里含阶段一原文请求 200 条（不需改写），与声音克隆一起生成。
6. 配对子集的 60 条长文本全部来自维基段落（CC BY-SA）：CV 没有 61 字以上的句子。
7. 数字和拉丁字母的句子整条不进池子，维基段落因此从 101,714 段降到 28,107 段（早先的数字，未重测），之后的末标点、模板空位、跨份重叠等规则把它降到 24,613 段，模板挖空规则（build9）之后是 24,443 段（build10 的池子数，与 manifest 一致）。
   这是为了 CER 能按字面比对，代价是长文本的量；
   如果打分端改成数字和英文都做归一化，这条规则可以放开（需要改 `eval/d3eval/badcase/transcript.py` 的 `spoken_chars`，不在本工单里）。
8. （原第 8 条「维基文本的残留」已并入第 16 条，用的是 build10 的 100 条样本。）
9. **误伤（已知的损失，不影响配比）**：以「由」结尾的人名（真由、茉由、仲由、许由）约 60 段（早先在原始分片上扫的数，未重测）被当作模板空位丢掉；
   「由」后面直接接动词、而动词之后接的是人的合法句子（「由担任过…的人」「由执导过《…》的」「由主演此剧的人」）也被丢掉。
   扫描原始分片时，这几个动词触发了 35 段，其中合法句有多少没有逐条核对。
   要放开需要区分「由 + 动词 + 停顿」和「由 + 动词 + 名词短语」，这里没有改。
10. **模板套话**：「由其所属的公共社区负责」一类（法国公社文章的套话）在池子里 575 条（train 287、stats 177、eval 111；build9 与 build10 相同）。
    句子通顺，所以保留；但同一句式反复出现。三份的请求里，stats 有 1 条、eval 有 0 条、train 有 33 条。要去掉，加一条规则即可。
    「由其所属的负责」那一族是挖空，build9 起已拒掉（池子里 0 条），不再是这一条的问题。（早先写的 1,244 条是更早池子的数，不再适用。）
11. **池子里的残留重叠**：跨份重叠的检测按 8 个汉字（去掉标点）算。池子里还有 16 个不同的句子（22 处，都是 6–7 个汉字，如「位于新宿区东部。」）整句出现在另一份的段落里，它们带上标点才够 8 个字。reviewer 的 poolleak 按份对分开计数，合计 17，其中一句算了两次。计划里（三份请求）的交叉包含为 0；这 16 句也都不在三份计划里（三份都查过）。
    要彻底去掉这 16 句：只对段落内完全相同的句子用 6 字阈值，池子丢 16 条，计划里 0 条受影响；但池子变了，计划要重出（抽样的序列会变，没有重测）。
    全局把阈值降到 6：池子多丢 598 条，大多是 6 字的常见短语（如「一座国家公园」「一直到了前两天」），计划里 eval 丢 5 条、train 丢 49 条（stats 0 条）。两种都没有实施。
12. **续写编辑的一处改动**按公共前缀和后缀确定：改动是中间那一段。段内如果有两个字及以上原文不变的字，就是两处，拒收
    （「明天早上七点」改成「今天早上八点」被拒，「天早上」不变）；共一个字（「高兴」改成「兴奋」）仍算一处。
    这一条是在审查之后加的：审查要求按公共前后缀判，没有说明两处近邻改动的情况，所以这里是我的理解，请协调方确认。
13. **多角色原文里的「X：」**：以「X：」标签开头的原文，stats 里 0 条（正则查出的 stats-ms-0131，冒号在书名《蝙蝠侠：黑暗骑士崛起》里，不是标签）。
    stand-in 切句后，两条台词开头是「《蝙蝠侠：」（stats-ms-0131，书名）和「包括：」（stats-ms-0165，原文句中的列举），都被「不能以人名开头」的规则拒收。
    前者是误判（规则把书名的冒号当成人名后的冒号）；后者判对，台词被切在了列举的冒号处。两条都不在配对子集里。
    规则误判书名号里的冒号，这一点没修（属于标签冒号的范围，留着）。真正的改写者可以去掉标签、改成正常的句子；改写说明 §4 已写明：去掉冒号，写成一句完整的话。要事先避开，可以在计划里跳过这类原文（没有实施）。
14. **罕用汉字**：字符白名单允许 CJK 扩展 A 区（U+3400–U+4DBF），所以罕用字能进池子。训练集有 12 条（9 个不同的字，如 㭴 出现 3 次、䓕），stats 和 eval 各 0 条。
    ASR 可能认不出这些字，CER 会算成错误。要排除，把 `FOREIGN_CHAR` 的区间改成只留 U+4E00–U+9FFF（没有实施）。
15. **我定的数字和探针的判断**（审查的原文没有给这些数字，也没有给探针的期望结果）：新增字占比上限 40%；多角色短原文的相似度下限 0.5（20 字及以下）和 0.6；
    续写编辑的改动上限 8 字，且不超过原文一半。探针里放行的三条：`今天开会。`→`今天。`（删 2 字，源只有 5 字；续写的源至少 12 字，正式计划里不会出现）；
    `天[laughs]气`（标签插进词中间：改写说明 §3 已要求不这样放，校验器不分词，所以没有拦）；角色先出现 1 号（0 到 k−1 都出现即可，顺序不影响运行）。
16. **抽样读后仍能看到的坏类型**（stats 的维基条目 622 条，`random.Random(20261127)` 抽 100 条：67 句、33 段，人工全部读过；样本在 `D:\drama3_repo\.tmp\d3-eval\requests\sample100-build10.txt`，ID 都在 `D:\drama3_data\datagen\stats\plan.jsonl` 里）：
    - 句首悬空（指代或连接词，前文不在本条）12 条：stats-ce-0063（同时）、stats-ms-0145（但是）、stats-ms-0171（他）、stats-vc-0276（它们）、stats-ce-0141（该词组）、stats-ms-0152（此后……他）、stats-pt-0021（该体育场）、stats-vc-0181（而）、stats-ce-0134（而且）、stats-pt-0038（段落，而且）、stats-ce-0130（与……一样）、stats-ms-0120（则）。
    - 无主语或只剩定语的残句 7 条：stats-ce-0090（此后……）、stats-vc-0363、stats-pt-0015（只有定语）、stats-pt-0049、stats-ms-0110、stats-ms-0107（段落）、stats-vc-0351（段落）。
    - 著 的残留（aspect 用法，zhconv 不转）3 条：stats-ce-0047（同时有「甚么」）、stats-ce-0113、stats-ce-0172。
    - 原文语病或错字 4 条：stats-ms-0139（「决定了决定了」）、stats-vc-0372（「感关注」）、stats-ms-0089（段落，句式不通）、stats-ms-0135（「形像」）。
    以上合计 26 条有毛病。标签冒号 3 条（stats-ce-0087、stats-ce-0190、stats-ce-0085）是百科或设定的「X：定义」，不算毛病；中点 4 条（stats-ce-0182、stats-vc-0363、stats-ms-0006、stats-ms-0084）都是人名或店名的分隔，也不算。这 100 条里没看到挖空残留，也没看到句中被挖掉的名字。
    全部 622 条维基条目（脚本计数，`D:\drama3_repo\.tmp\d3-eval\requests\measure12.py`，不在仓库里）：著 26 条（另有 11 条是「著名、著作、著有、编著、著力」等合法用法）；台湾用语「甚么」2 条、「程式」1 条、「软体」1 条；挖空残留 1 条（stats-vc-0206「生活在海面下以上的。」，数字被去掉；没有规则拦它）。
    这些都没修：著→着、甚么→什么、程式→程序需要映射，没有实施。句首悬空和无主语是句级抽样的固有问题（前文不在句内），不影响能不能读，但会拉低打分的干净度；句首规则和映射要不要做，需要定。
17. **中点「·」**：stats 的 1000 条里 25 条（29 处），eval 28 条（42 处），train 530 条（773 处）。stats 的 25 条里，23 条是人名的分隔（外国人名，以及藏族人名如「聂达·次旺」），1 条是店名（stats-vc-0363「魔法商店·雷昂王都店」），1 条是书目（stats-vc-0102「《扎囊县文物志·扎塘寺》」）。书名号里的中点（如「《史记·五帝本纪》」「《沁园春·雪》」）是书目的常见写法，池子里有 317 条，三份计划里 train 17 条、stats 1 条、eval 0 条。
    规则没有挡它，人名的中点也不该挡；要挡书目的中点，要改清洗规则并重出池子（没有实施）。CER 的打分端是否计入中点，没有查。
18. **CV 句没有句末标点**：stats 的 378 条 CV 句里有 319 条没有句末标点，这是 Common Voice 原句的样子。规则只要求维基句子带句末标点，所以审查脚本 `sample.py` 报的 319 不是违规。

19. **口语占比已按工单定为约三成（已解决）。** train 的口语占总量的 30.00%（6,000 条）。KdConv 2,770 条、LCCC 3,230 条（单句 2,261，窗口 969）。单句能力的口语各占该能力条数的 14.7%（取余数），不再各 30%。原先的 41.9% 是各条硬做的结果，已去掉。
20. **KdConv 与 LCCC 是 46:54，不是对半。** KdConv 只给 2,770 条（目标 3,000，差 230 条）：每段只用一次（共 4,499 段），两人窗口的字数下限和轮次长度挡掉一部分（差额的具体原因没有逐条查）。缺的部分由 LCCC 窗口补（969 条），口语总量仍是 30%。要更接近对半，只能让一段 KdConv 给多条不相交的窗口，那要改「一段只用一次」的规则，定。
21. **≤20 档的双人对话（已按工单的 7 字下限解决）。** 1,840 条 ≤20 档的双人对话长 14–20 字（14 字 62 条、15 字 112、16 字 175、17 字 230、18 字 345、19 字 407、20 字 509），中位数 18 字，不再全是 20 字。
22. **台词补句末标点（已按工单定，确定性规则）。** 以 吗、么、呢 结尾补「？」，其余补「。」（闭引号之前补，书名号之后补）。全部 6,000 条口语都有句末标点（脚本核对，0 条缺）。规则会补错的地方没有修：以省略号结尾的补成「…。」；问句没有吗、么、呢的（如「你怎么不去」）补成「。」。要改，得加语义判断，不在这个规则里。
23. **LCCC 只用 1/4 样本**（按内容哈希，见「对话」）。全量是 4 倍，train 不需要。
24. **短回应被丢。** 池子的句子规则要求至少 4 个汉字，两个来源各约 10% 的轮次因此被丢（「好的」「是啊」「拜拜」），而这些恰是口语里最典型的。工单要求沿用池子规则，所以没放宽。放宽要给 `clean_sentence` 加一个参数（池子的行为不变），定。
25. **残留噪声。** LCCC 的错字、乱序和无标点粘连（抽样 50 段里约 5 段有明显问题）原样保留，清洗不纠错。
26. **话题过滤：误杀与漏网（终版，RULES_VERSION 6）。** 词表是子串匹配，故意偏宽（协调方接受过度丢弃）。终版在训练池（197,911 条）上丢掉 20,409 条（10.3%）；f6d3bef 的旧表丢 11,929 条（6.0%），终版新增 8,497 条，几乎都是维基句子。计划抽样见「话题丢弃」。误杀的主要来源：
  - 「战斗」：池子里只靠它丢的有 860 条。读过 25 条：游戏和小说里的 12 条，战争与军事史 8 条，边界 5 条。
  - 「作战」：只靠它丢的有 386 条；「议会」在「评议会」里 11 条（司法合议，不是议会）；「大跃进」的比喻用法、「抗日」在纪念馆名字里、「当局」在平常的官员安排里。
  - 裸词「政治家」「政治人物」原先丢古代官员传记（池子里约 1,100 条），已改成「国政治人物」「国政治家」（RULES_VERSION 6）。现在 v7 计划里含这两词的 88 条是保留下来的传记（多为清朝、明朝官员）；协调方定：保留（朗读用没问题）；要丢掉它们，把裸词加回 `topicfilter.py` 并重建一次计划。
  漏网：见「话题丢弃」，100 条抽读里类内漏了约 5 条。补词（尸身、俘虏、消灭敌人等），或去掉「战斗」「作战」（去掉会放过约三分之一的战争句），由协调方定；本版没有再改词表。
27. **NaturalConv 不用（协调方定：整条删掉，不留开关）。** 代码、开关和 train 数据都已去掉；README 和 ADR 0001 已改。本机副本 2026-11-29 已删除：
  `D:/drama3_data/datagen/corpus/naturalconv/`（原件）；`D:/drama3_data/cache/tmp/` 下的 `dialogues-trial/`、`train-20k-plan/`、`train-20k-plan-final/`、`train-20k-plan-v3/`；
  `D:/drama3_repo/.tmp/d3-eval/corpus/samples/` 下的 `cleaned_naturalconv_50.txt`、`topic_dropped_20.txt`。「对话」一节里引用这两个抽样文件的记录随之只剩文字结论。
  留下的只有不含对话的元数据（数据卡、仓库文件清单）：`D:/drama3_repo/.tmp/d3-eval/corpus/xywang1_NaturalConv.*.json`、`D:/drama3_repo/.tmp/d3-eval/corpus-survey/downloads/nc_readme.md`。`O:` 其余顶层目录没有扫过。
28. **改写说明另起一个文件。** 工单写的是「REWRITE_INSTRUCTIONS.md 的 train 附加」。我另写了 `REWRITE_INSTRUCTIONS_TRAIN.md`，stats 与 eval 用的 `REWRITE_INSTRUCTIONS.md` 没有改动。
29. **KdConv 的百科式轮次。** 抽读的 30 段里，第 3、11、19 段各有一轮是百科条目式的陈述，第 24 段的一轮偏向罗列，读起来像文本（样本见「对话」）。协调方定（2026-11-29）：不单独去掉，不值得再加一道过滤（训练池本来大部分就是维基类文本）。
30. **对照与 stats、eval 的变化。** 有效的对照是 `e38f2ef`（含本次改动、合并原神参考之前的 HEAD）加旧的 manual-exclude：重出的 stats 计划（10 个文件）和 eval 计划（6 个文件）与改动前的基线 `1a97c2c` 逐字节一致（只有 `manifest.json` 和 `refs_report.json` 的路径不同，路径规范化后一致；比对结果 IDENTICAL，输出在 `D:/drama3_data/cache/tmp/corpus-control2/`，基线在 `D:/drama3_data/cache/tmp/corpus-baseline/`）。`3dad943` 已含本次改动，不能作为改动前的对照。`reference-qc/manual-exclude.json` 在 2026-11-27 18:02 被更新，preset 可用音色从 67 变 63，那之后 stats 与 eval 的计划就变了。合并 `integration`（`62c8dd4`）后参考来源换成原神池，这个对照不再成立，按设计如此；合并后的 stats 与 eval 输出见第 31 条。
31. **参考音色改了以后，stats 与 eval 的输出也变了（共享随机流）。** 原神参考让每个条目多抽一次角色，而抽样用的是同一条随机流，所以角色的抽取改变了后面条目的其他字段：固定的 200 条样本里，111 条的长度档、来源或角色变了（`D:/drama3_repo/.tmp/d3-eval/corpus/control2/refs_proof/compare.py` 把 `ref*` 字段抹掉后仍有差异，差在长度档、来源和角色上）。`tests/test_pinned_outputs.py` 的摘要因此在 `46e2ad4` 重钉，docstring 写了这件事。把参考抽取改成单独的随机流并不能让文本回到旧输出（相对旧代码仍有 stats 108/200、eval 109/200 条不同；只有新旧两边都用单独的流时才没有差别），好处只是以后换参考池时不再连带改文本。协调方定：不改。
32. **没加的词（按数据定）。** 裸「政府」会多丢 2,473 条训练池的句子，多是「各级政府」「联邦政府」这类行政描述；裸「政治」丢 1,049 条（多是「政治学」「政治部」）；裸「部长」会丢「一部长篇」（339 条），是误伤。v7 计划里含「政府」的 189 条，抽 30 条（`D:/drama3_repo/.tmp/d3-eval/corpus/control2/final/gov_v7_30.txt`）：15 条是行政或模板句（「XX 市政府提供多媒体中心」），15 条涉及政治、政策或时政（「香港政府提议」「焚烧立法会」）。不加的代价是这 15 条时政句只因「政府」才进计划、也会漏过；要加「政府表示」之类的复合词，由协调方定。
## 测试

在仓库根目录：`python -m pytest eval/tests datagen/tests -q`（包括 `datagen/tests/test_rewrite_doc.py`，
它把 `REWRITE_INSTRUCTIONS.md` 里的示例逐条过校验器）。
字节级确定性用两个子进程（不同的 `PYTHONHASHSEED`）比对输出。
train 相关的测试：`test_dialogues.py`（LCCC 与 KdConv 的读取和清洗、句末标点、重叠守卫与去重（补标点前后都查）、构建、源的读取顺序、NaturalConv 不用的记录）、`test_topicfilter.py`、
`test_plan_train.py`（双人窗口与角色下限 7、口语占总量 30%、KdConv 先于 LCCC、单句口语为余数、改写任务、守卫、eval 文本不出现）、`test_rewrite_train.py`（角色下限 7 与说明文件）。
`test_pinned_outputs.py` 把 stats 与 eval 的计划和应用输出的 sha256 钉在 HEAD 的值上。`test_build_cli.py` 的 train 用例用 tmp_path 里的对话文件，不读 O 盘。

2026-11-29 跑过的相关测试：`test_topicfilter.py`、`test_rewrite_train.py`、`test_rewrite_doc.py`、`test_dialogues.py`、`test_plan_train.py`、`test_build_cli.py`、`test_pinned_outputs.py`、`test_plan.py`、`test_refs.py`，共 172 passed。

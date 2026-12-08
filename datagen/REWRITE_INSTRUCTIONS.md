# 改写说明（给改写者）

请求构造器（`datagen/build_requests.py`）不调用任何语言模型。它只导出任务，由你（或派来的改写者）
写出改写结果，再由构造器逐条校验、拒收不合格的。本文件写清楚三类任务怎么改、怎么交。

## 1. 文件

- 输入：`rewrite_tasks.jsonl`，每行一条任务：

  ```json
  {"task_id": "stats-pt-0007", "type": "point_tag", "source_text": "今天天气很好，我们去公园散步吧。",
   "length_bucket": "le20", "constraints": {...}, "instructions": "datagen/REWRITE_INSTRUCTIONS.md"}
  ```

  `type` 是 `point_tag`、`multi_speaker`、`continuation_edit` 之一。`source_text` 是原文，改写基于它。
  `constraints` 写明这条任务的硬约束（标签个数、角色数 `constraints.speakers`、长度档、改动上限），以任务为准。

- 输出：`rewrites.jsonl`，每行一条改写结果，只有两个字段：

  ```json
  {"task_id": "stats-pt-0007", "text": "今天天气很好，[laughs]我们去公园散步吧。"}
  ```

  `task_id` 必须和任务一致；一条任务只写一个 `text`；不要增删任务，不要改 `task_id`。

- 文件是 UTF-8，一行一个 JSON 对象，不要用 Markdown 包裹，不要加注释。

## 2. 通用规则

- `text` 只放要朗读的内容（加上本类要求的标签）。不要加引号、解释、编号、Markdown，不要换行。
- 只用中文字和中文标点：`，。、；：？！“”‘’《》「」『』…—·`。英文标点（`, . ? ! : ;`）、括号（`（）()【】`）、
  符号、表情、Markdown 记号（`* # _ ~ |` 等）都不能用。原文里有的字符可以照用。
- 原文用简体中文，改写也用简体中文，不要夹英文单词（原文里有的除外）。
- 不要写阿拉伯数字（如 7、2025）和原文里没有的英文字母：数字写成汉字（「七点」「一九八〇年」）。
  打分端按字面比对，数字写法和识别结果对不上就会判错。点标签和角色标签里的字母不算。
- 标点原样照抄：除本类允许的改动外，原文的标点照抄。
- 改动要读得出来：只改繁简字形、或只改标点、或只改空格的，不算改动，会被拒收。
- 新增的字（原文里没有的）不超过改写结果的四成。新增话题、整段重编都会被拒收。
- 不要用 `<|im_start|>`、`<|voice|>` 这类结构标记；多角色任务只允许 `<|speaker:N|>`。
- 文字长度要留在任务的长度档里（`length_bucket`：`le20` 为 20 字以内，`21-60` 为 21–60 字，`gt60` 为 61–160 字；
  字数不算空白和标签，标点计入）。
- 不合格的会被拒收，并在 `rejected.jsonl` 里写明原因。拒收的任务可以单独重写（见第 6 节）。

## 3. point_tag：插入点标签

做法：在原文的某个位置插入 1–3 个方括号标签，表示那里发出的声音（笑、叹气、停顿等）。标签放在停顿处（逗号前后、词与词之间），不要插进一个词的中间。
标签只能从下面的词表里选，原文的字一个都不能改、不能删、不能加。

词表：`[laughs]` `[sighs]` `[pause]` `[gasps]` `[clears throat]` `[hesitates]` `[coughs]`

标签两侧的空格：比对时忽略标签旁边的空格，所以标签前后直接接字即可（`好[sighs]吧`），
也可以在英文单词之间加一个空格（`Well [sighs] fine`）。中文字之间不能有空格。

正确示例（每条都能通过校验）：

```jsonl
{"type": "point_tag", "source_text": "今天天气很好，我们去公园散步吧。", "length_bucket": "le20", "text": "今天天气很好，[laughs]我们去公园散步吧。", "expect": "accept"}
{"type": "point_tag", "source_text": "我没想到你会来，真的很意外。", "length_bucket": "le20", "text": "我没想到你会来，[gasps]真的很意外。", "expect": "accept"}
{"type": "point_tag", "source_text": "好吧，这件事我们再商量一下。", "length_bucket": "le20", "text": "[sighs]好吧，这件事我们再商量一下。", "expect": "accept"}
{"type": "point_tag", "source_text": "我们去公园吧。", "length_bucket": "le20", "text": "我们去公园（笑）吧。", "expect": "reject"}
```

常见错误（会被拒收）：

- 改了原文的字。`今天天气很好，[laughs]我们去公园玩吧。` 去掉标签后是「玩吧」，原文是「散步吧」。
  原因：`differs`（去掉标签后与原文不同）。
- 用了词表以外的标签，比如 `[yawns]`、`[约会]`。原因：`not in the allowed list`。
- 标签数不对：一个都没有，或者超过 3 个。原因：`point tags; need 1-3`。
- 方括号没配对，比如 `我们去[laughs公园吧。`。原因：`unbalanced square brackets`。
- 把 `<|speaker:0|>` 之类的标记写进来。原因：`contains <|...|> markup`。
- 括号里的舞台说明（`（笑）`）。原因：`characters outside Chinese text and Chinese punctuation`。

## 4. multi_speaker：多角色对话

做法：把原文改写成 k 个角色（任务的 `constraints.speakers` 给出 k，是 2 或 3）的对话。每一段台词以
`<|speaker:N|>` 开头，后面接一个空格和台词。N 从 0 开始连续编号，每个角色号都要用到。
原文是一句完整的话时，可以在逗号处断开，把逗号改成句号，分给几个角色（标点可以按对话改），
字句要保留；也可以改成口语、加少量语气词和称呼。

规则：

- 角色号必须正好是 0 到 k-1；只出现 0 和 2、或者只有 0，都会被拒收。
- 每个角色都要有一整句话：每段台词都以句末标点（。！？）结束。只有半句（以逗号结束）的台词会被拒收。
- 台词前面不写角色名（如「甲：」「小明：」），只写台词本身。台词开头不能是「字 + 冒号」（最多 6 个字），原文里本来就有的也要改：
  去掉冒号，写成一句完整的话（如原文「魏佑任：幕僚，曾任…」写成「魏佑任是幕僚。」，「他说：今天很冷。」写成「他说今天很冷。」）。
- 不写舞台说明（括号）、Markdown 记号、换行。
- 不用方括号标签（多角色任务里没有点标签）。
- 去掉角色标签后的总字数在长度档里（标点计入）。
- 内容要和原文相近：校验器比对字符，相似度不足 0.6 会被拒（原文 20 字及以下时为 0.5）。
- 新增的字不超过对话的四成。
- 原文很短时（长度档 `le20`），2 人对话的原文至少 12 字，3 人至少 18 字，由任务保证，你不用再找原文。
  3 人对话要在 20 字以内写出三句完整的话，所以原文最好有逗号可以断开。
  原文没有逗号可以断开、或者每句加上句末标点后超过 20 字的，可以删掉几个修饰字把总长压到 20 字以内，内容保持原样。
  例：原文「明天早上七点我们在火车站门口集合别迟到了」（20 字）可以写成三句「明天七点。」「我们在火车站集合。」「别迟到了。」（19 字），删掉的是「早上」「门口」。

正确示例：

```jsonl
{"type": "multi_speaker", "speakers": 2, "source_text": "我们明天早上七点出发去火车站，别迟到了，火车可不等人。", "length_bucket": "21-60", "text": "<|speaker:0|> 我们明天早上七点出发去火车站。 <|speaker:1|> 好的，别迟到了，火车可不等人。", "expect": "accept"}
{"type": "multi_speaker", "speakers": 2, "source_text": "明天早上七点出发，别迟到。", "length_bucket": "le20", "text": "<|speaker:0|> 明天早上七点出发。 <|speaker:1|> 好，别迟到。", "expect": "accept"}
{"type": "multi_speaker", "speakers": 3, "source_text": "明天开会，大家都要准时到场，不要迟到。", "length_bucket": "le20", "text": "<|speaker:0|> 明天开会。 <|speaker:1|> 大家都要准时到场。 <|speaker:2|> 不要迟到。", "expect": "accept"}
{"type": "multi_speaker", "speakers": 2, "source_text": "明天早上七点出发，别迟到。", "length_bucket": "le20", "text": "<|speaker:0|> 甲：明天早上七点出发。 <|speaker:1|> 好，别迟到。", "expect": "reject"}
```

常见错误（会被拒收）：

- 角色号跳号：k=2 时用了 0 和 2。原因：`speakers used [0, 2]`。
- 只写了一个角色，或者写了 3 个角色但任务只要 2 个。原因：`speakers used [0]` 或 `speakers used [0, 1, 2]`。
- 台词前面没有角色标签。原因：`the text must start with a <|speaker:N|> tag`。
- 角色号超过 15，比如 `<|speaker:16|>`。原因：`not canonical 0-15`。
- 总字数超出长度档，比如 `le20` 的任务写了 40 字。原因：`total length N outside ...`。
- 内容和原文不相干（重新编了一段话）。原因：`content drifts from the source`。
- 新增的话题太多，比如在对话末尾接上一段无关的内容。原因：`new characters are N% of the dialogue`。
- 用了方括号标签。原因：`multi-speaker texts carry no bracket tags`。
- 某个角色只说了半句（以逗号或没有标点结束）。原因：`does not end in a sentence-final mark`。
- 台词前面写了角色名（`甲：`）。原因：`starts with a speaker name`。
- 台词以「字 + 冒号」开头，哪怕原文里有（如 `魏佑任：幕僚`、`题下注云：`、`他说：今天很冷`、`注意：门口有车`）。原因同上。改法：去掉冒号，写成一句完整的话。
- 换行，或者舞台说明括号。原因：`a rewrite is one line` 或 `characters outside Chinese text and Chinese punctuation`。

## 5. continuation_edit：续写编辑（只改一处）

做法：把原文改成一个版本，只改动一处：替换一个词，或者增加一个短语，或者删除一个短语。
改动的字数不超过 8 个，并且不超过原文字数的一半（删掉的和加上的各自都要满足）。
其余的字一个都不动。原文至少 12 字，由任务保证。

改动的位置：从原文和改写结果第一个不同的字，到最后一个不同的字，中间这一段就是改动（前面和后面相同的字不算）。
所以「高兴」改成「兴奋」是一处改动，两个词共用的「兴」也算在里面。
两处改动之间如果隔着两个字及以上原文不变的字，就是两处，会被拒收（「明天早上七点」改成「今天早上八点」，中间的「天早上」不变）。
两处相隔较远的改动合起来就超出长度限制。

正确示例：

```jsonl
{"type": "continuation_edit", "source_text": "他今天很高兴地回家了，还吃了晚饭。", "length_bucket": "le20", "text": "他今天很兴奋地回家了，还吃了晚饭。", "expect": "accept"}
{"type": "continuation_edit", "source_text": "今天下午三点在三楼会议室开会。", "length_bucket": "le20", "text": "今天下午三点在三楼会议室准时开会。", "expect": "accept"}
{"type": "continuation_edit", "source_text": "请你今天把文件发给我一下。", "length_bucket": "le20", "text": "请你今天把文件发给我。", "expect": "accept"}
{"type": "continuation_edit", "source_text": "我们去公园散步吧。", "length_bucket": "le20", "text": "我们去公園散步吧。", "expect": "reject"}
```

常见错误（会被拒收）：

- 改了两处，而且两处之间隔着不变的字。`周三的会议改到周四下午三点。` 改成 `周四的会议改到周五下午三点。`，中间一段太长。原因：`changed span too long`。
- 改了两处，中间隔着两个字及以上不变的字。`我们明天早上七点在公司门口集合出发。` 改成 `我们今天早上八点在公司门口集合出发。`。原因：`two places changed, with kept characters between them: only one changed span`。
- 没有改动。原因：`no change`。
- 改动太长：删掉或加上超过 8 个字，或者超过原文的一半。原因：`changed span too long`。
- 只改了标点。`周三的会议改到周四下午三点！` 原因：`only punctuation or spacing changed`。
- 只改了繁简字形（`园` 换成 `園`）。原因：`only traditional and simplified forms changed`。
- 文本里带了标签、方括号、换行或符号。原因：`the edited text carries markup`、`a rewrite is one line` 或
  `characters outside Chinese text and Chinese punctuation`。

注意：续写编辑的第二阶段是用改过的文本再合成一次（用第一阶段生成的音频作为前文），所以改动要自然、
能听得出来，但不要改得面目全非。

## 6. 拒收与重写

- 构造器对每条改写结果用上面的规则校验。通过的写入 `requests.jsonl`，不通过的写入 `rejected.jsonl`，
  并带上原因。
- 只重写没有通过的任务：`python datagen/build_requests.py retry --out <目录>` 会生成
  `rewrite_tasks_retry.jsonl`，包括被拒收的任务和没有写出结果的任务。重写结果写成新的 `rewrites_retry.jsonl`，
  再用 `apply --rewrites rewrites.jsonl --rewrites rewrites_retry.jsonl` 合并（后出现的覆盖前面的）。
- 构造器不会替你修改结果。改写结果本身不对，就重写，不要试图绕过校验。

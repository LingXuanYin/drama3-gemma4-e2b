# 生成端：统一推理接口 → 运行目录

代码在 `eval/d3eval/`：`tts.py`（接口数据类型、采样预设、错误类型）、`teacher.py`（教师 HTTP 适配器）、`datasets.py`（Seed-TTS-eval 读取）、`runfiles.py`（运行目录读写、锁）、`runner.py`、`generate.py`（CLI）。

## 测试

```
cd eval
D:\drama3_data\envs\eval\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

## 数据

- 默认根目录 `D:\drama3_data\eval\seed-tts-eval`，可用 `--data-root` 或环境变量 `D3EVAL_SEEDTTS_ROOT` 覆盖（参数优先）。
- `test-zh` 读 `zh/meta.lst`，`test-hard` 读 `zh/hardcase.lst`。每行 `文件名|prompt 文字|prompt 音频|要合成的文字|真人录音`，最后一段可以没有（4 段或 5 段，其他段数直接报错）。
- 音频路径相对 meta 文件所在目录。prompt 音频缺失在读取时报错；真人录音缺失不报错，ground-truth 后端对那一条记 error。
- 真人录音：有第 5 列就用第 5 列。没有第 5 列（真实的 `zh/meta.lst` 和 `zh/hardcase.lst` 都是 4 段）就用 `zh/wavs/<id>.wav`，存在才用。
- 真实测试集在 `D:\drama3_data\eval\seed-tts-eval\`（官方说明见同目录的 README.md）。下载未完成时 prompt 音频不全，读取会报错并列出缺的文件。

## 教师

服务是 d3-teacher 的包装（sglang-omni 之上），地址默认 `http://127.0.0.1:8300`。

```
D:\drama3_data\envs\eval\Scripts\python.exe -m d3eval.generate --dataset test-zh --backend teacher --model-tag v2-experts-int4 --out <run_dir>
```

- 有要跑的条目时，开跑前先 `GET /health`：必须是 HTTP 200，且 JSON 的 `status` 是 `ready`（停机中的服务也回 200，所以只看状态码不够）。不满足就退出码 3：运行目录里不写出任何文件（目录可能已经建好，是空的），不会把整批记成失败。
- `/health` 的 `engine` 块里的 `checkpoint`、`checkpoint_revision`、`fish_speech_commit` 记进 run.json 的 `backend_identity`。续跑时身份不同就拒绝（退出码 2，什么都不写）。没有要跑的条目时不去问后端，也就不比对身份。
- `--model-tag` 必填，写进 run.json，续跑时必须一致。
- 请求体只带服务端认识的字段：`input`、`temperature`、`top_p`，以及非 None 的 `top_k`、`epsilon_cutoff`、`max_new_tokens`。参考音频放在 `references`，每条是 `text` 加裸 base64 的 `data`，不带 `media_type`，也不发 `response_format`。服务端对未知字段返回 400。
- 服务一次处理一条，单条可能要几分钟，读超时默认 1800 s。
- `previous_takes` 的形状同 `references`（`text` 加音频）。续写编辑的第二阶段请求用它：前一版的文字稿和第一阶段生成的 wav（见 `datagen/README.md`）。Seed-TTS-eval 的测试集没有续写编辑条目。

## 采样

`--sampling report|nocap|reference`，默认 report：

- report：temperature 0.7，top_p 0.7，top_k 30。
- nocap：temperature 1.0，top_p 0.9，不带 top_k。
- reference：temperature 1.0，top_p 1.0，不带 top_k，epsilon_cutoff 1e-3。

单独给的参数覆盖预设：`--temperature`、`--top-p`、`--top-k N|none`、`--epsilon-cutoff X|none`、`--max-new-tokens N`（不给就用服务端默认，教师服务是 2048）。`none` 表示不带这个字段。

## 真人录音直通

```
python -m d3eval.generate --dataset test-zh --backend ground-truth --out <run_dir>
```

用真人录音当作模型输出，用于跑通整条链路和评测管线自检。不需要 `--model-tag`。

## 请求文件（--requests）

`--requests <requests.jsonl>` 代替 `--dataset`（二者必须给一个）。文件是运行目录的请求格式
（`{id, text, references, previous_takes, sampling, meta}`，每行一条）；请求构造器（`datagen/build_requests.py`）
写的就是这个格式。

- 请求文件里的 `sampling` 被忽略：每条都用命令行的采样（默认 `--sampling report`，要别的就在命令行给）。
- `meta` 原样写进运行目录的 requests.jsonl。`meta.dataset` 必须是非空字符串，同一个文件里所有行相同；
  它成为运行目录 run.json 的 `dataset`。两个不同的值混在一个文件里，退出码 2。
- 参考和前文的音频文件必须存在，缺一个就退出码 2，列出缺的路径（最多 20 个）。
- id 只能用 `[A-Za-z0-9_.-]`，因为它命名 `wavs/<id>.wav`。
- 只能用 teacher 后端：构造的请求没有真人录音，`--backend ground-truth` 直接拒绝（退出码 2）。
- `--limit`、`--ids-file` 照常可用。

## 常用参数

- `--limit N`：只取前 N 条，N 必须是正整数。
- `--ids-file f`：只跑文件里列出的 id（一行一个，都必须在数据集里）。计数仍按运行目录的整个计划算。
- `--concurrency N`：默认 1。
- `--retry-errors`：续跑时也重跑已经记过错误的条目（见下）。

## 续跑

同一条命令再跑一次即可。

- 续跑前比对：run.json 里的 backend、backend_url、model_tag、dataset、sampling 任一不同就拒绝。已存的请求行逐条比对，同一 id 内容不同也拒绝。拒绝时什么都不写，退出码 2。
- 要跑的：没有结果行的，以及最后一行是 `not_started` 或 `local_io` 的。`ok` 的跳过。其余错误（`rejected`、`server_or_unknown`）默认保留并计入 `n_failed`，加 `--retry-errors` 才重跑。熔断停下时没提交的条目没有结果行，所以续跑会跑它们。
- requests.jsonl 只追加这次新出现的 id。
- 重跑时 `attempts` 在上次的基础上累加。
- 在途时进程被强杀（Ctrl+Break、任务管理器、断电）：那一条没有结果行，续跑会重发它；被杀掉的那次尝试没有记下来，所以续跑后它的 `attempts` 不计入那次（attempts 不累计）。这是已知并接受的行为：要避免重发，只能不强杀进程。

## 运行目录的锁

运行目录里有 `run.lock`（内容是持有者的 pid）。同一个目录同时只允许一个生成进程写：另一个进程会退出码 2，并提示锁的位置。正常结束、异常退出（包括写锁内容失败，比如磁盘满）时锁都会删除；进程被强杀时锁会留下，要确认没有别的进程在跑后手动删除，再重试。

## 计数与退出码

打印 `n_total=… n_ok=… n_failed=…`，并逐条打印失败原因（最多 50 条）。

- `n_total` 是运行目录 requests.jsonl 里的全部 id（计划），不是这次选中的条数。
- `n_failed` = n_total − 最后一行是 ok 的 id 数，所以没跑到的也算在内。

退出码：

- 0：全部 ok。
- 1：有失败或没跑到的。熔断停下也是 1（打印 `stopped early:` 和原因）。写运行目录失败也是 1：已经写下的结果保留，再跑一次即可续跑。
- 2：参数或数据错误（包括 `--ids-file` 找不到、meta 文件读不出来、prompt 音频缺失），或续跑被拒（设置或请求不同、运行目录被锁）。
- 3：后端没有就绪（教师 /health 不是 200，或连不上）。没有写任何东西。
- 130：被中断。已完成的结果已落盘，再跑同一条命令即可续跑。

## 错误分类（error_kind）与重试

| error_kind | 含义 | 自动重试 | 续跑时默认 |
|---|---|---|---|
| `not_started` | 确定服务端没有开始生成：连接被拒、连接超时、503；或参考音频读不出来 | 是，最多 `retries` 次（默认 3，退避 1、2、4 s） | 重跑 |
| `rejected` | 4xx：请求被拒，或这条没有真人录音 | 否 | 不重跑 |
| `server_or_unknown` | 请求已经发出去但没有成功：读超时、连接中断、500、其他 5xx、2xx 但不是可解码的 wav | 否（服务端可能已经在生成） | 不重跑 |
| `local_io` | 生成成功了，但写 wav 失败（短暂重试两次后仍失败）：本地磁盘或文件问题，不是服务端的错 | 写文件重试两次，不重新生成 | 重跑（会重新生成一次） |

- `attempts`：这个 id 累计发出去的请求次数，含自动重试，续跑时累加。连不上的尝试也计入。
- 不对生成内容做重试或挑选（评测取 first-take）。
- 请求不走环境变量里的 HTTP(S) 代理（`trust_env=False`）。

## 熔断

连续 5 条失败（不论 `error_kind`）就停下整次运行：不再提交新的条目，在途的等它们返回并写下结果；没提交的条目没有结果行（计入 `n_failed`，续跑会跑它们）。打印 `stopped early: …`（含最后一条的原因），退出码 1。停下前记下的 `rejected` / `server_or_unknown` 行默认续跑不重跑，修好后端后要重跑它们加 `--retry-errors`（或用 `--ids-file` 挑着跑）。

- 按结果的完成顺序计数，任何一条成功都会重新计数。
- 并发按 `--concurrency` 逐条提交，不一次性全部提交。

## 写入失败与中断

- 单行结果写入失败会短暂重试两次。仍失败时，不再提交新的条目，在途的那些结果尽量写下，然后退出（退出码 1）。
- Ctrl+C：不再提交新的条目；正在跑的那一条等它返回（单条可能几分钟，最长到读超时 1800 s），结果写下后退出码 130。进程要等这条返回才能退出，这样它的结果不会丢。并发为 1 时，按一次 Ctrl+C 之后不会再发下一条。
- 再按一次 Ctrl+C：那一条的结果不再写入，它没有结果行，下次续跑会重跑它。但进程仍要等线程返回才能退出（线程池的限制），按一次不会让它立刻结束；要立刻结束只能强杀进程，之后手动删 `run.lock`。

## 运行目录（打分端复用）

```
run_dir/
  run.json          {backend, backend_url, model_tag, dataset, sampling, backend_identity, created_at, git_commit}
  requests.jsonl    每行 {id, text, references:[{audio_path, text}], previous_takes:[...], sampling:{...}, meta:{dataset, ability, gt_wav, cer_text}}
  results.jsonl     每行一次尝试：{id, status: ok|error, wav, finish_reason, completion_tokens, sample_rate, duration_s, elapsed_s, error_kind（ok 为 null；error 为 rejected|not_started|server_or_unknown|local_io）, attempts, error}
  wavs/<id>.wav
  run.lock          运行中存在；进程被强杀后残留，手动删
```

读写用 `d3eval.runfiles`：`RunDir(run_dir)` 的 `read_run()`、`read_requests()`、`latest_results()`（每个 id 的最后一行）、`wav_path(id)`。`append_jsonl`、`read_jsonl`、`write_json_atomic` 给打分端写 `scores/*.jsonl` 和 `summary.json`，同样的崩溃安全约定。

## 崩溃安全

- wav 先写临时文件再替换；jsonl 每次追加完整的若干行并 fsync。
- 进程被杀时，已完整写下的行保留；写到一半的残行在下次打开时丢弃，对应的 id 会重跑。
- 残留的 `run.lock` 不会自动删，要确认没有别的进程在跑后手动删。

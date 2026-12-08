# d3-eval：评测环境与资产

Seed-TTS-eval（zh）的打分环境、测试集、权重和官方仓库。这里只有代码和文档，大文件都在 O 盘。打分逻辑不在这里，下一张工单做。

## 布局（全部在 O 盘，C 盘不写）

| 内容 | 默认位置 | 覆盖方式 |
|---|---|---|
| 评测 venv | `D:\drama3_data\envs\eval` | `EVAL_VENV`（仅 setup_env.sh） |
| uv 托管的 CPython 3.11 | `D:\drama3_data\envs\python` | 不改（venv 从这里建） |
| 测试集 | `D:\drama3_data\eval\seed-tts-eval\` | `D3EVAL_TESTSET_DIR` |
| 官方仓库 | `D:\drama3_data\eval\official\seed-tts-eval\` | `D3EVAL_OFFICIAL_DIR` |
| SIM 权重 | `D:\drama3_data\eval\weights\wavlm_large_finetune.pth` | `D3EVAL_SIM_CKPT` |
| UTMOS | `D:\drama3_data\cache\utmos\utmos.jit` | `D3EVAL_UTMOS_JIT` |
| s3prl home（WavLM 基座） | `D:\drama3_data\cache\s3prl_home\` | `D3EVAL_S3PRL_HOME` |
| torch hub（s3prl 副本） | `D:\drama3_data\cache\torch\hub\s3prl_s3prl_main\` | 随 `TORCH_HOME` |
| paraformer（ModelScope） | `D:\drama3_data\cache\modelscope\` | 随 `MODELSCOPE_CACHE` |
| HF、uv、pip、临时目录 | `D:\drama3_data\cache\{hf,uv-cache,pip-cache,tmp,xdg}` | `D3EVAL_CACHE_ROOT` |
| 资产清单 | `D:\drama3_data\eval\assets-manifest.json` | `D3EVAL_MANIFEST` |
| 资产根 | `D:\drama3_data\eval\` | `D3EVAL_ROOT` |

`Layout.cache_env()` 把 HF_HOME、HF_ENDPOINT、MODELSCOPE_CACHE、TORCH_HOME、UV_CACHE_DIR、PIP_CACHE_DIR、UV_PYTHON_INSTALL_DIR、XDG_CACHE_HOME 和 TEMP/TMP/TMPDIR 都指到 O 盘。HF_HOME 这类库变量不从调用者的环境里读，免得残留的 C 盘路径把下载拉回 C 盘。

`Layout.sim_env()` 在 cache_env 的基础上把 HOME 和 USERPROFILE 指到 s3prl_home。s3prl 在 import 时用 `Path.home()` 定下载目录，Windows 上它读的是 HOME 或 USERPROFILE，两个都要设。

## 下载只走镜像

| 内容 | 来源（钉住的版本） |
|---|---|
| 官方仓库 | GitHub `BytedanceSpeech/seed-tts-eval`，commit `752f4297…`。唯一走代理的请求（git clone 和子模块），clone 后 checkout 到钉住的 commit |
| 测试集 | hf-mirror.com 数据集 `zhaochenyang20/seed-tts-eval`，commit `8f5e1aa2…`，只取 `zh/` 下 3033 个文件（780,069,232 字节）；每个文件按树列表的 LFS sha256 或 git blob sha1 校验 |
| SIM 权重 | ModelScope `rookie6667/wavlm_large_finetune`，commit `6d5bcc1a…`，`wavlm_large_finetune.pth`，1,301,926,579 字节，sha256 `51f07e3b…`。协调方下载到位，脚本校验后跳过 |
| WavLM 基座 | hf-mirror.com 模型 `s3prl/converted_ckpts`，commit `8cad0b37…`，`wavlm_large.pt`（1,261,965,425 字节） |
| UTMOS | hf-mirror.com 模型 `balacoon/utmos`，commit `b44d8486…`，`utmos.jit`（413,019,495 字节） |
| s3prl | 清华 PyPI 镜像的 `s3prl==0.4.18` sdist，sha256 与镜像索引比对，并与钉住的值比对 |
| paraformer-zh | ModelScope `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`，master 头 `0141367f…`，13 个文件（998,940,750 字节）逐个钉 sha256 |
| pip 包、uv 包 | 清华 PyPI 镜像；torch cu126 轮子走阿里云 PyTorch 镜像 |

规则：`d3eval/fetch.py` 的 `direct_env()` 去掉 HTTP(S)_PROXY、ALL_PROXY（各种大小写）并设 NO_PROXY=*。脚本开始时用 `apply_direct_env()` 套用它，ASR 子进程也用它。NO_PROXY=* 是必要的：没有它，funasr、ModelScope 这类直接读环境的库会回落到 Windows 注册表里的代理。官方仓库的 git 子进程相反，`git_env()` 保留代理（`OFFICIAL_CLONE_PROXY`）并去掉 NO_PROXY。镜像里没有的项记为 `missing`，报告里写明查过哪些镜像，然后停下，不切到代理。

大文件用 Windows 自带的 `curl.exe` 下（`--noproxy "*"`，断点续传，速度低于 1 KB/s 持续 120 s 就中断重试）。多线程 requests 在这台机器上卡在 0 字节，单开的 curl 正常，所以改用 curl。

## 钉住的版本（`eval/d3eval/pins.py`）

每个资产的期望值写在 `d3eval/pins.py`：commit、sha256、字节数，测试集的行数和文件数。下载、校验和清单写入都和它比对。

- 不符时步骤记为 `mismatch`，报告里写明哪一项不符。
- 磁盘上已有的文件不符时，它留在原处，不被替换；要重新取，先把它挪开。
- 下载到的文件不符时，删掉它，步骤失败。
- 清单不符时不写，保留上一份清单。

要换一个版本，先改 `pins.py`（连同它的 sha256 和字节数），再重跑。

## 安装

```
bash eval/setup_env.sh
```

脚本依次做这些事：检查 C 盘剩余空间 >= 3 GB；设置上面的缓存变量；`uv venv --python 3.11`，只用 `envs\python` 里已有的 3.11（`UV_PYTHON_DOWNLOADS=never`，找不到就失败，不去 GitHub 拉）；`uv pip install -r requirements.txt`（torch 从阿里云 find-links，其余从清华）；最后跑 `tools/check_env.py`，做无 GPU 的 import 和版本检查。

全新机器上需要先把 uv 托管的 CPython 3.11.18 放进 `envs\python`。这台机器已经有。uv 本身在 `D:\drama3_data\envs\uvtool\`。

干净环境复核（用完删掉）：

```
EVAL_VENV=D:/drama3_data/envs/eval-verify bash eval/setup_env.sh
```

## 拿资产

```
"$PY" -X utf8 eval/tools/download_assets.py                 # 全部步骤
"$PY" -X utf8 eval/tools/download_assets.py --steps sim,wavlm
```

步骤顺序：official、wavlm、utmos、s3prl、testset、sim、paraformer，最后是 manifest。

- official：clone 后 checkout 到钉住的 commit，子模块也要在钉住的 commit 上，否则失败。
- testset：树列表的 zh/ 文件数和字节数要等于钉住的值。
- paraformer：13 个文件齐全且相符时不调用 funasr，ModelScope 不被联系。
- 可重跑：校验通过的跳过；未完成的文件留着 `.part`，下次续传；文件先写成 `.part`，完整后才改名。
- 每步的状态写进 `downloads\step-records.json`。
- 清单写进 `assets-manifest.json`，每项有路径、存在与否、大小、sha256、来源、传输方式、状态。清单只在本次运行覆盖了全部步骤、全部通过、并且每一项都和钉住的值一致时才写。`--steps` 只跑一部分时不写，保留上一份清单。
- 退出码 1 表示有步骤没完成，具体看 status。

清单有 7 行：SIM、WavLM、UTMOS、s3prl 副本、测试集 zh/、官方仓库、paraformer。磁盘上还有 `en/` 和顶层两个文件，不是清单行，见「和工单字面不同的地方」第 4 条。

## 测试集另有检查

```
"$PY" -X utf8 eval/tools/check_testset.py
```

- 三份清单：`zh/meta.lst`（test-zh，2020 行）、`zh/hardcase.lst`（test-hard，400 行），以及 `zh/non_para_reconstruct_meta.lst`（2018 行，工单之外，顺带检查）。行数、两个 meta 和 non_para 的 sha256，以及树列表里 zh/ 的文件数（3033），都和 `pins.py` 比对。任何一项不符，退出码 1，输出的 `pin_problems` 里写明。
- 行格式是官方 README 的 `utt|prompt_text|prompt_wav|infer_text`，可选第五字段是 gt wav。prompt wav 必须存在，缺一个就退出 1。
- gt wav：有第五字段的，它指的文件必须存在。没有第五字段的，test-zh（meta.lst）找 `wavs/<utt>.wav`，找不到只计数。这条规则是推断的，官方 README 没有写。证据是 `non_para_reconstruct_meta.lst` 的每一行第五字段都指向 `wavs/<X>.wav`，X 是 meta.lst 里的 utt，而且文本相同。test-hard（hardcase.lst）没有 gt：它的行复用了 meta.lst 的 utt 但改了文本，`wavs/<utt>.wav` 不是它的参考，这些行记为 not referenced。
- 每份清单记行数、字段数分布和 sha256；并用下载时保存的树列表（`downloads\testset-tree.json`）校验 zh/ 下的全部文件。

## 冒烟（默认 A100，需要 GPU 锁）

```
"$PY" -X utf8 eval/tools/smoke_assets.py [--steps matmul,asr,utmos,sim] [--gpu-uuid UUID]
```

卡默认是 A100（`GPU-00000000-0000-0000-0000-000000000100`），`--gpu-uuid` 或环境变量 `D3_GPU_UUID` 换卡，表外的 UUID 直接退出。脚本先独占创建所选卡的锁：A100 是 `D:\drama3_data\locks\a100.lock`，V100 是 `v100.lock`。锁被别人持有就轮询等待（最多 60 分钟），到时还被占着就退出，不抢；退出时只删掉自己写的那一行。CUDA_VISIBLE_DEVICES 没设就设成所选卡的 UUID，设了别的值就退出，不用编号，因为 nvidia-smi 和 CUDA 的编号不一致。脚本开始时用 `apply_direct_env()` 清掉代理变量，ASR 子进程用 `direct_env()` 加缓存变量。

- matmul：确认所选卡的架构（A100 是 sm_80）在 arch list 里，做一次 GPU 矩阵乘，和 CPU 结果对比。
- asr：官方 `run_wer.py`（paraformer-zh，zh），对一条 test-zh gt wav 转写。运行时 ModelScope 会核对 paraformer 缓存，不走代理。
- utmos：按 model card（`balacoon/utmos`）的写法，`sf.read(..., dtype="int16")`，16 kHz，形状 (1, T)，给同一条 wav 打分。
- sim：构建官方的 ECAPA_TDNN_SMALL，加载 `wavlm_large_finetune.pth`，做 state dict 键审计。官方 ecapa_tdnn.py 里的 `torch.hub.load('s3prl/s3prl', ...)` 在脚本里被重定向到本地副本（`source="local"`），官方代码不改；torch.hub 原本会先去 GitHub 查默认分支，这里不允许。然后用官方 `verification()` 算三对：gt 自比（只说明能跑）、gt 与同一说话人的 prompt（`same_speaker`）、gt 与另一位说话人的 prompt（`other_speaker`）。同说话人的分数应明显高于不同说话人。

结果写到 `D:\drama3_repo\.tmp\d3-eval\assets\smoke\smoke-result.json`（每次运行覆盖）。A100 和教师分时用：教师服务和批量生成自己写 `a100.lock`，显存常占 28 GB 左右。所以 A100 忙的时候脚本会等锁，拿到锁后 matmul 也可能报 `CUDA out of memory`，脚本直接失败，不写结果文件，结果文件仍是上一次成功运行的。

上一次通过的冒烟（smoke-run6，V100，卡已掉）用的是改动前的代码。2026-11-27 的环境改动（`apply_direct_env`、ASR 子进程的 `direct_env`）只有单元测试覆盖，GPU 冒烟没有重跑。

## 打分（CER / SIM / UTMOS）

代码在 `eval/d3eval/`：`cer.py`（paraformer-zh、官方的归一化、jiwer 逐条）、`sim.py`（直接用官方仓库的 ECAPA-WavLM 和 `verification()`，官方仓库不改）、`utmos.py`（`utmos.jit`）、`score.py`（CLI）、`s3prl_hub.py`（s3prl 的 torch.hub 本地重定向，smoke 和打分共用）。

```
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.score <run_dir> [--metrics cer,sim,utmos] [--limit N] [--device cpu|cuda] [--threads 1..8] [--gpu-uuid UUID] [--lock-held LINE] [--lock-timeout SECONDS]
```

- 默认 `--device cpu`，`--threads` 默认 8（上限 8）。CPU 时入口在 import torch 之前把 `CUDA_VISIBLE_DEVICES` 设成 `-1`，任何卡都不可见。不能设成空串：Windows 上空串会把变量删掉。
- `--device cuda` 默认用 A100，`--gpu-uuid` 或环境变量 `D3_GPU_UUID` 换卡（表外的 UUID 退出码 2）。先按这张卡的锁排队，不抢，`--lock-timeout` 默认 3600 秒，超时退出码 4；调用方自己持着锁时用 `--lock-held "<它写下的那一整行>"`，只核对不取不删。`CUDA_VISIBLE_DEVICES` 没设就钉成所选卡的 UUID，设了别的值就拒绝。所选卡不可用，或空闲显存不够「所需＋2 GiB」，退出码 5、什么都不写，不回退到 CPU。所需显存按所选指标：cer、utmos 4 GiB，含 sim 为 8 GiB。依据是 teacher-baseline test-hard 的 `peak_cuda_mb`：cer 1199.5、sim 7397.9、utmos 2505.9 MiB；三个模型逐个加载、打完即释放，取所选指标的最大值（sim 的 7.2 GiB 上取整到 8）。运行中设备出错（CUDA 错误、显存不够、掉卡）退出码 6，已写的行保留，没有汇总。
- 写 `scores/cer.jsonl`（含 `hyp_text`、`ref_norm`、`hyp_norm`、`ins`/`del`/`sub` 计数、`ref_len`、`timestamps`、`empty_audio`）、`scores/sim.jsonl`、`scores/utmos.jsonl`，每行带 `elapsed_s`，再写 `summary.json`（`scoring_version`、`n_scored`、`n_empty_audio`、`n_unreadable_audio`、`cer_mean`（%）、`cer_n`、`cer_missing`、`cer_mean_failed_as_100`（%）、`cer_mean_failed_as_100_n`、`cer_failed_as_100_failures`、`cer_failed_as_100_excluded_empty_reference`、`cer_failed_as_100_excluded_not_reached`、`cer_n_over_50pct`、`sim_mean`、`sim_n`、`sim_missing`、`utmos_mean`、`utmos_n`、`utmos_missing`、`skipped`、`peak_cuda_mb`）。
- 分母同生成端：每个 id 以 results.jsonl 最后一行为准，status ok 且 wav 在盘上才算 ok，其余计入 `n_failed` 并逐条打印。最后打印 `scored N / total M`（后面带空音频、读不出的计数），全部打完退出码 0，否则 1。
- 续跑按指纹：每条分数行记下 wav 与参考音频的大小和 sha256、`cer_text`、`scoring_version`（`SCORING_VERSION`）。任一不符就重打；旧行留在文件里，同一 id 以最后一行为准。换了 wav、参考或文本，或者改了打分版本，旧分都不再沿用。没有待打分的条目不加载模型；三个模型逐个加载、打完释放。
- 开跑前先删掉旧的 `summary.json`，中途出错就不会留下过期汇总。summary 只收指纹相符、当前可打分的行。
- 分母：`cer_mean`、`sim_mean`、`utmos_mean` 只除以已打分的条数（`*_n`），没有分数的请求数写在 `*_missing`（`sim`、`utmos` 的缺失数包括 `--limit` 没轮到的）。`cer_mean_failed_as_100`（分母 `cer_mean_failed_as_100_n`）是已打分的条数加上生成失败、缺 wav、读不出，这些各按 100% 计，条数在 `cer_failed_as_100_failures`。归一化后参考为空的（先于其余判断，不论生成如何）和 `--limit` 没轮到的（能读、参考非空、又没有旧分）从分母里去掉，分别计在 `cer_failed_as_100_excluded_empty_reference` 和 `cer_failed_as_100_excluded_not_reached`。没请求 `cer` 时这些字段为 `null`。
- `timestamps`：paraformer-zh 默认输出就带逐字时间戳，格式 `[[start_ms, end_ms], ...]`，一对对应一个字，数量等于参考字数。原样存下；没有时间戳时为 null。
- UTMOS：balacoon 的 `utmos.jit` 在图里写死了 `torch.device("cuda:0")`，CPU 上直接加载会在第一步报错。CPU 时自动在同目录生成 `utmos.cpu.jit`：只把 code/ 里的这个设备字面量换成 cpu，权重不动，原文件不改。原文件更新后自动重做。
- 音频（只读文件头，不解码）：0 帧，或短于 `MIN_SCORABLE_SECONDS`（0.1 s）的音频按空音频处理（教师一开头就 EOS 时是 0 帧。探测（CPU，真实模型）：SIM 在 40 ms 以下报错，UTMOS 在 20 ms 以下报错，CER 只在 1 个采样时报错）。CER 按识别结果为空记全删（`cer` = 1.0），SIM 和 UTMOS 不打分，计入 `skipped` 的 `sim_empty_audio` / `utmos_empty_audio`，同时计入 `n_empty_audio`。读不出来的 wav（损坏、截断、不是音频）三个指标都不打分，单独计入 `n_unreadable_audio`，不算 `n_failed`（生成本身是成功的）。
- 本次要打的指标里只要有一个没打分，这条就不计入 `n_items_scored`，退出码为 1。所以空音频只有在要打 SIM 或 UTMOS 时才会让退出码为 1（只打 CER 时它照常计分），读不出来的 wav 在任何指标下都会。
- 参考音频没有（`sim_no_reference`）、不在盘上（`sim_reference_missing`）、0 帧（`sim_reference_empty`）、读不出来（`sim_reference_unreadable`）时 SIM 跳过；CER 参考文本（`meta.cer_text`）归一化后为空（`cer_empty_reference`）时 CER 跳过。
- CER 参考文本先去掉 `<|...|>`（多角色标签）和 `[...]`（point tag，如 `[laughs]`、`[long pause]`），圆括号里的内容照念，保留。test-zh 和 test-hard 的 meta 里没有这类标签，数字不受影响。

## badcase 声学与说话人检测：CPU 与 GPU（`--device cuda`，默认 A100）

`python -m d3eval.badcase <run_dir> --acoustic` 里的 reverb、noise 用 Brouhaha（pyannote 3.2.0）和 DNSMOS（speechmos，onnxruntime）打分，这是 badcase 里最慢的部分。不加 `--device` 时是单进程 CPU，和以前一样。在 `eval\` 目录下运行（或设 `PYTHONPATH`）。

```
# CPU（默认）
D:\drama3_data\envs\refqc\Scripts\python.exe -X utf8 -m d3eval.badcase <run_dir> --acoustic

# GPU（默认 A100）：先按 D:\drama3_data\locks\a100.lock 排队，拿到了才开检测器，结束时删掉自己写的那一行；--gpu-uuid 换卡（V100 的锁是 v100.lock）
D:\drama3_data\envs\refqc-gpu\Scripts\python.exe -X utf8 -m d3eval.badcase <run_dir> --acoustic --device cuda [--gpu-uuid UUID] [--lock-timeout 秒]

# 调用方自己持着这把锁（LINE 是它写下的那一整行）：只核对，不取不删
D:\drama3_data\envs\refqc-gpu\Scripts\python.exe -X utf8 -m d3eval.badcase <run_dir> --acoustic --device cuda --lock-held "<锁文件里那一整行>"

# 说话人在 GPU 上（--speaker 单独用）：eval 环境（torch cu126 + s3prl），同样先按所选卡的锁排队
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.badcase <run_dir> --speaker --device cuda [--gpu-uuid UUID] [--lock-timeout 秒]
```

**训练数据质检要两个开关一起开，用 `refqc-gpu` 环境，一趟跑完**（`teacher/rounds.py` 默认两样都要）：

```
D:\drama3_data\envs\refqc-gpu\Scripts\python.exe -X utf8 -m d3eval.badcase <run_dir> --acoustic --speaker --device cuda
```

分两趟各开一个开关拼不起来：记录的指纹同时含两个开关，第二趟会整条重算，没开的那项记成 `off`。在 CPU 上一起跑同样用 `refqc-gpu`（不加 `--device`）；`refqc`、`eval` 各缺一边，在里面同时开两个开关退出码 5。`refqc-gpu` 为此补了说话人模型要的几个包（见 `requirements-acoustic-gpu.txt`）；模型走本地那份 s3prl hub，不用装 s3prl 的 pip 包。

`--device cuda`（只能和 `--acoustic`、`--speaker` 一起用，两个都不开退出码 2）：

- 默认 A100（UUID `GPU-00000000-0000-0000-0000-000000000100`），`--gpu-uuid` 或环境变量 `D3_GPU_UUID` 换卡（V100 是 `GPU-00000000-0000-0000-0000-000000000200`，已掉卡）；表外的 UUID 退出码 2。`CUDA_VISIBLE_DEVICES` 没设就设成所选卡，设了却不是恰好这一张就拒绝。设备名对不上（A100 认 `A100` 或 `PG199` 两种写法：CLAUDE.md 和 ADR 0003 写的是 `NVIDIA DRIVE-PG199-PROD`），或空闲显存不足「所需＋2 GiB」也拒绝。声学检测的所需是 1.5 GiB，沿用旧的 3.5 GiB 门槛推出，没有重新量过。开跑前（拿着锁、开检测器之前）核对一次：两个检测器整轮驻留，所需相加。只开 `--speaker` 是 sim 的 8 GiB，`--acoustic --speaker` 是 9.5 GiB，只开声学是 1.5 GiB，都再加 2 GiB 余量；核对不过退出码 5、什么都不写。说话人模型装到所选卡上是在 open 时做的，装不上同样退出码 5。
- DNSMOS 的 ORT 会话如果不在 CUDAExecutionProvider 上就报错，不静默回退到 CPU。
- 排队（不抢）：拿到锁时写一行「d3-eval / qcspeed / badcase … / A100 / (pid N) / 预计结束 时间」。锁被别人占着就等；`--lock-timeout` 秒（默认 3600，即 60 分钟）后超时，退出码 4，错误信息里写明谁持锁，什么都不写。持锁行里的 pid 已经不在运行时，立刻退出码 4，不等、不删，提示里说明让人处理。结束时只删自己写的那一行（在 finally 里放，收尾出错也放），别人动过就不删。
- `--lock-held "<整行>"`：调用方已持锁时用，传它自己写进锁文件的那一整行。只核对锁文件存在、内容整行相同（不按前缀放行）、持有者 pid 还在；不取、不删、不改。对不上（不存在、内容不同、pid 已不在）退出码 4，不会无限等。
- `d3eval.score --device cuda` 和 badcase 的 `--device cuda` 约定相同：默认自己拿所选卡的锁，协调方已经拿着就用 `--lock-held`。测试用 `D3_A100_LOCK` / `D3_V100_LOCK` 换锁文件路径。
- 指纹带卡的名字：V100 是 `+cuda-v100`，A100 是 `+cuda-a100`，声学和说话人都带（说话人的指纹是 `official-ecapa-wavlm-large+cuda-a100`）。GPU 的分数和 CPU 不逐位相同（见下面），每张卡的记录分开，续跑时不会混在一起；指纹一变就重算。
- 环境：`eval\requirements-acoustic-gpu.txt`。和 `requirements-acoustic.txt` 逐行相同，只有 torch、torchaudio 是 `+cu121`，onnxruntime 换成 `onnxruntime-gpu==1.20.0`，另有 pypinyin。装在独立的 `D:\drama3_data\envs\refqc-gpu`，不动 `envs\refqc`（CPU）。CUDA 12 和 cuDNN 9 的 DLL 在 torch 的 lib 目录里，`acoustic.py` 先 import torch，再建 ORT 会话。

退出码（CPU 和 GPU 相同）：0 成功；2 用法或输入错误，什么都没写；4 GPU 锁（超时、被别人持有、`--lock-held` 对不上、持有者已不在）；5 检测器起不来（权重缺或 sha1 不符、加载失败、所选卡不可用或显存不够），什么都没写，已有的分数原样留着；6 设备在运行中出错（CUDA 错误、显存不够、掉卡、ORT 设备失败，说话人模型在卡上出错同样），整轮不落盘，本轮追加的行回滚，旧记录原样（单条音频自己的错误照旧记在那一条上）。

检测器起不来时一个字都不写，所以已有的好分数不会被覆盖成 unavailable。原先 CPU 路径在这种情况下是退出 0、把 reverb、noise 记为不完整剔除，现在改成退出 5。续跑时，老版本写下的 `detector unavailable` 记录和检测器出错（`detector error`）的记录都会重算。

### 实测（2026-11-27）

下表的 GPU 数字是在 V100 上测的，那张卡已经掉了，A100 上还没有测过。

bench 是 130 条（50 条 sampling-compare + 80 条 teacher-baseline test-zh）；`bench_x3` 是同样 130 条重复 3 次（390 条）。每条墙钟 =（390 条总时间 − 130 条总时间）/ 260，这样启动时间不计入。本机是 EPYC 7V13 虚拟机，和别的会话共用，同一配置前后相差 1.5 到 2 倍，下表的数字是各自时段测的，比较请在同一时段成对测。

| 配置 | 130 条总时间 | 390 条总时间 | 每条（稳态） |
|---|---|---|---|
| CPU 单进程 8 线程（安静时） | 88.6 s | 185.9 s（再测 196.6 s） | 0.37 s（再测约 0.42 s） |
| `--device cuda`（V100，单进程 CLI） | 48.8 s（未等锁） | 95 s（取锁后；另等了 251 s 别人的锁） | 评分器稳态 0.093 s，加上 CPU 侧分析估计 0.12 s |

结论：

- CPU 每条约 0.37 到 0.42 s，20000 条约 2.1 到 2.3 小时。V100 每条约 0.12 s，20000 条约 0.7 小时。两条路径都在 1 s/条 的工单目标之内。

精度（GPU 对比 CPU，130 条）：

- c50_mean 最大差 2.0e-3 dB，c50_min 1.9e-3 dB，SNR 2.2e-3 dB，DNSMOS bak 9.5e-6、sig 2.1e-5、ovrl 1.1e-5；0 个阈值翻转，0 个标签改变，逐位相同 0 条。注意两边的 onnxruntime 版本不同（GPU 1.20.0，CPU 1.20.1），这一项也在差异里。两次 GPU 运行（130 条与 390 条）逐位相同。

CER（`d3eval.score`，paraformer）不在 badcase 的墙钟里，单独算：130 条 77.7 s（早先的记录，本次没有重测）。

## 盲听 A/B 页（`d3eval/abpage/`）

只用标准库。`select.py` 配对和抽样，`page.py` 出页面，`summary.py` 汇总，`static/` 是页面的 HTML、CSS、JS（构建时内联进 `index.html`）。

```
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.abpage build --a <运行目录> --b <运行目录> --out <目录> [--per-ability 10] [--worst 3] [--seed 20261127] [--no-cer] [--force]
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.abpage summarize <导出的 json>...
```

- 配对按请求 id，两边都要生成成功（results 最后一行 ok 且 wav 在盘上），原文、参考、上一版完全一致（同 id 换了文字的不算）。续写编辑的两边必须是同一份上一版（盲听要求同一输入，spec 45），上一版不同的不配对。续写编辑的阶段一原文合成（`meta.stage == 1`，就是普通声音克隆）排除在外，报告里写出条数。配不上的按能力、按原因计数并打印。
- 某个能力在两边的请求里出现过、却一条都没配上（整项丢光）：不写页面，退出码 2。报告照常打印，每项的「未配对」写着原因。
- 每项能力（`meta.ability`，缺省算声音克隆）抽 `--per-ability` 条：先取两边任一 CER 最差的 `--worst` 条（平局按 id），其余用 `--seed` 随机。CER 取 `scores/cer.jsonl` 里最新的一行，且行里 wav 指纹和现在的 wav 一致；缺了就报错、列出条目（先给运行目录打分），`--no-cer` 则不按 CER 抽样。
- `--out` 不能放在运行目录里面。输出 `index.html`（单文件，双击即用，不联网）和 `audio/`（音频按内容哈希命名，文件名看不出是哪一边）。`--out` 里已经是另一版页面（build_id 不同：换了 seed、对调、换了音频）时拒绝覆盖，什么都不写：旧页里的评分只在旧页的浏览器里，新页看不到。先在旧页点「导出结果」保存，再加 `--force`。
- 每条显示能力、送给模型的原文（原样，含标签）、参考音频和转写（转写里的 `<|speaker:N|>` 标成「角色 N」）、续写编辑的上一版。A、B 左右由哈希决定：输入是 seed、条目 id、两个运行的路径（排序后）和这一条两边音频的内容哈希，所以对调 `--a`/`--b` 得到同一页，换一对运行、换 seed 规律都会变。选了一个才揭晓 A、B 各是哪个（名字 = model_tag 加采样参数，显示名撞了就加上能区分的最短路径段，如 `[rep1/stats]`）；揭晓后仍可改备注，改选择会记下。结果存在浏览器的 localStorage（按 build_id 分开），同一个页面开两个标签页时各自写入不互相覆盖，另一个标签页的变化会刷新出来。「导出结果」下载 JSON，每条记着所选的运行目录（`chosen_run`）。
- 揭晓对应关系写在页面的数据块里，看源码能看到。这是盲听的约定，不是安全措施。
- summarize 按（运行目录路径, model_tag）分组，不按显示名：同一个目录被重跑成另一个模型就不是同一组，显示名撞了也不会合并。同一对运行里的同一条只算一次：评过多次时取 `updated_at` 最晚的一次，并报出重复数和选择不一样的条数。缺条（所有导出里都没评过）不进分母，只列出 id。每行的「已评」就是比例的分母。只写了备注、没选的条目也列在「备注」里（标「没选」）。

## 给下一张工单（打分）

- 环境：子进程用 `from d3eval.fetch import direct_env` 得到的环境，进程内用 `apply_direct_env()`。官方仓库的 git 操作用 `git_env()`（保留代理、去掉 NO_PROXY）。不要直接传 `os.environ`，它可能带着代理。
- s3prl 的 torch.hub 重定向在 `d3eval/s3prl_hub.py`，smoke 和打分共用。
- `Layout.sim_env()` 必须在 import s3prl 之前用上，HOME 和 USERPROFILE 都指到 O:。
- 先 import torch，再把 `speaker_verification/` 放进 `sys.path`。那个目录里的 `select.py` 会遮住标准库的 `select`，顺序反了就会在 matplotlib 上失败。
- paraformer：官方 `run_wer.py` 只用别名 `paraformer-zh`，不传修订。钉的是 13 个文件的 sha256，不是修订；文件不齐或不符时 funasr 会去 ModelScope 解析 `master`，之后再核对。`load_paraformer` 传 `disable_update=True`（funasr 不再访问 pypi.org 查版本），AutoModel 返回后用 `pins.paraformer_problems` 核对快照，不符就失败并列出文件。
- 代理：打分进程用 `apply_direct_env()`（去掉代理变量、设 NO_PROXY=*），不是只去掉代理变量：没有 NO_PROXY=*，funasr 和 ModelScope 会回落到注册表里的代理。
- funasr 的 `AutoModel` 默认 `device="cuda"`，所以 cpu 时必须显式传 device（`cer.py` 已经传了）。

## 说话人（speaker_mix、voice_drift、voice_mismatch）

代码在 `eval/d3eval/speaker/`：`analysis.py`（多角色归属和音色分数）、`drift.py`（单角色漂移和整条音色）、`segments.py`（目标文字按 `<|speaker:N|>` 切段，段的时间由 cer 的逐字时间戳定）、`embedder.py`（官方 ECAPA-WavLM，CPU）、`cli.py`（运行目录的入口）。SIM 的预处理和官方 `verification()` 一致，`tests/test_sim_embedding.py` 核对过。

```
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.speaker <run_dir> [--thresholds f.json] [--threads 1..8]
```

- 要先有 `scores/cer.jsonl`（`--metrics cer` 出的逐字时间戳）。写 `scores/speaker.jsonl`（每条请求一行：analyzed、incomplete、not_generated 三种状态）和 `speaker_summary.json`。
- badcase 用 `python -m d3eval.badcase <run_dir> --speaker` 开启三条规则：`speaker_mix`（多角色）、`voice_drift`（单角色漂移）、`voice_mismatch`（单角色整条音色不像参考）。不开则记为未评、不剔除；开了但模型加载不起来则退出码 5、什么都不写，已有的分数原样留着（同 `--acoustic`）；模型在某一条上出错才把那一条记为不完整、剔除（fail closed）；`--device cuda` 时，说话人模型在卡上出的设备错误则整轮停下、退出码 6（和声学一样）。`--device cuda` 时模型装到所选卡上，显存核对和声学共用一次（见上面 badcase 一节）。`--relabel-only` 遇到存的记录是「未开」的会拒绝（退出码 2，什么都不写），提示里带 `--speaker`。
- 检查名：`speaker`（归属、cross、gap、margin）；`speaker_attribution`（没有参考时归属没跑，只剩 cross、gap，不把 speaker_mix 整条踢出分母）；`drift`（drift_gap、drift_window_gap）；`voice`（voice_sim）。每条规则的分母只算「它的检查真的跑了」的记录：`label()` 和汇总用的是同一个 `Rule.applies`。
- 多角色（speaker_mix）：每段对每条参考算 SIM，归到最像的那条，归属正确率按角色算。段的语音跨度 ≥ `MIN_SEGMENT_S`（2 s）的独立判；短于它的同角色段拼起来合计判；1–2 s 的段只看 margin，不看 cross、gap。某角色合计不到 `ROLE_MIN_S`（1 s）记为不完整。`spk_seg_margin` 是各段「与其它参考的最大 SIM − 与自己参考的 SIM」的最大值（> 0 即有段归错）；`spk_cross_mean` 是不同角色段两两 SIM 的均值（高 = 塌成一个音色）；`spk_gap` 是同角色均值减异角色均值（低 = 分不开）。未判的短段计入 `spk_n_short_unjudged`。
- 单角色（voice_drift、voice_mismatch）：切窗约 4 s（窗数 = round(总长 / 4)，切点吸到 0.75 s 内的停顿），语音帧不到一半的窗跳过（`drift_n_skipped_silent` 记数）。
  - `drift_gap` = 整条与参考的 SIM − 窗的最低 SIM（要参考）。
  - `drift_window_gap` = 1 − min_i cos(ê_i, 其余窗的中心)（不要参考）。
  - `voice_sim` = 去掉静音的语音帧对参考的 SIM（要参考；语音不到 1 s 不判）。
- 语种门槛：语种标记 `lang_ref_zh` / `lang_ref_en` 按参考的文字判，按占多数的脚本：一个汉字算一个单位，一段拉丁字母（一个词）算一个单位，哪边多判哪边（所以中文里夹一个 `OK` 或 `{NICKNAME}` 不会改判）；`<|…|>` 标签和方括号标注（如 `[laugh]`）不算字。一样多、或没有字，判不了：两个标记都是 0，drift 和 voice 记未评，原因写 `reference transcript language undetermined …`（教师输出的目标文字都是中文，按目标判分不开）。门槛字段 ≤ 1 即开，设为 2 即关（不判，不进分母）。

| 开关（`badcase/thresholds.py`） | 当前 | 依据 |
|---|---|---|
| `drift_gap_gate_zh` | 1.0 开 | drift_gap 只判 zh 参考；英文参考上分不开（教师 en 干净中位 0.096、换人中位 0.135） |
| `drift_window_gate_zh` | 2.0 关 | 真人 zh 分得开（B 误报 1%、检出 98%）；但教师 zh 没有干净对照，同阈值在教师 en 上误报 10%，先关 |
| `drift_window_gate_en` | 2.0 关 | 英文参考分不开（B 误报 10%、检出 53%） |
| `voice_gate_zh` | 1.0 开 | 真人 zh B 误报 0.5%、检出 92.5%；教师 zh B 误报 0/30、检出 28/30 |
| `voice_gate_en` | 2.0 关 | 教师 en B 误报 5.9%，超过 5% 的启用线 |

不完整（incomplete）的原因清单，整条剔除（fail closed）。按要做的事分三类：**重跑检测**，检测器或 cer 没出结果，输入没问题；**重跑（修输入）**，参考音色或说话人标签缺了、坏了、对不上，补好输入再重跑；**重生成**，音频或目标文字本身不行，或输出和目标对不上，重跑也一样。teacher 的 `next` 的提示按缺口的步骤给（生成、cer、声学、说话人），说话人的前两类共用一条提示（`--acoustic --speaker` 重跑 badcase）。

- 重跑检测：`model unavailable: …`；`detector error: <类型>: …`（说话人和声学都是；声学的还有 `detector unavailable: …`）；`no ASR row (scores/cer.jsonl)`；`no hyp_text in the ASR row`；`no hyp_text to count the timestamps against`；`malformed hyp_text: not a string`；`malformed ASR row: hyp_norm must be a string`；`malformed timestamps`。
- 重跑（修输入）：`reference for speaker R is missing or unreadable: …`；`reference for speaker R has no samples`；`reference is missing or unreadable: …`；`reference has no samples`；`reference without a speaker tag: cannot tell which role it belongs to`；`two references carry the speaker tag R`；`no reference for speaker [R, …]`；`no request text and references for the speaker check`。
- 重生成：`unreadable audio: …`；`missing_wav`；`unreadable_wav`；`no speech frames (VAD)`；`missing finish_reason from a backend that reports it`；`empty target text`；`text before the first speaker tag`；`speaker R has no speakable characters`；`target text has no parsable speaker structure`；`segment I (speaker R) not found in the ASR text`；`alignment too poor in segment I (speaker R): …`；`boundary between segments I and I+1 is not matched on both sides`；`speaker R: X s of speech in total (< 1 s), cannot attribute`；`no timestamps`（说话人来源：cer 没给时间戳，是空音频或后端不给这个可选能力，重跑 cer 出的还是这样）；`N timestamps for M words in hyp_text`（输出自己前后对不上，重跑也一样）。`ref_leak` 的 `transcript incomplete: …` 跟着它前面的原因分类。

未评（not_evaluated，不剔除、不进分母）的原因不在这张清单里，见 `analysis.py`、`drift.py`。没有参考音频时 drift 和 voice 各写一条 `no reference audio: …`（drift 说明为什么 drift_gap 不判，voice 是整条音色比对没跑）；参考文字判不出语种时写 `reference transcript language undetermined …`。

### 标定（真人 seed-tts zh、教师 round-1）

`eval/tools/calibrate_speaker.py`：`--stage embed` 算段长（只跑一次）；`--stage all` 跑 voice、teacher、drift、dialogue、report（不含 embed）；各阶段也可单独跑，`--only <组名>` 只跑部分对话组。输出在 `D:\drama3_data\eval\speaker-calibration\`：`embed.json`、`voice.json`、`teacher.json`、`drift.json`、`dialogues.json`、`summary.json`、`runs/`；教师输出的副本在 `teacher-round1/`，拼好的教师 wav 在 `teacher-drift/`。

真人 200 人，随机分成 A、B 两半（各 100 人）。阈值只在 A 上定，下表是留出的 B 上的计数。教师输出按参考音色分半，单独报，不并进真人的阈值。

| 对象（B，留出） | soft | hard |
|---|---|---|
| 干净对话误报（真人，120 条） | 2/120（两例都是 gap） | 0/120 |
| 塌缩：两角色是同一人（60 条）检出 | 60/60 | 60/60 |
| 互换参考（60 条）检出 | 60/60 | 60/60 |
| 部分混入：角色 0 里一句是另一人（58 条可判）检出 | 58/58（margin 58、cross 17、gap 58） | 58/58 |
| 同上，无参考（只剩 cross、gap）检出 | 58/58（gap 58、cross 17） | 58/58 |
| 单角色干净误报（真人，100 条） | 4/100 | 1/100 |
| 单角色换人检出（100 条） | 84/100 | 66/100 |

| 对象（B，留出） | soft | hard |
|---|---|---|
| drift_window_gap，真人 zh 干净误报（软 0.42、硬 0.437） | 1/100 | 1/100 |
| drift_window_gap，真人 zh 换人检出 | 98/100 | 98/100 |
| drift_window_gap，教师 en 干净误报（软 0.522、硬 0.55） | 2/20 | 1/20 |
| drift_window_gap，教师 en 换人检出 | 24/45 | 20/45 |
| voice_sim，真人 zh 自己的参考误报（软 0.46、硬 0.23） | 1/200 | 0/200 |
| voice_sim，真人 zh 别人的参考检出 | 185/200 | 98/200 |
| voice_sim，教师 zh 自己的参考误报 / 别人的参考检出（自己 A 定的 0.47、0.22） | 0/30 / 28/30 | 0/30 / 19/30 |
| voice_sim，教师 en 自己的参考误报（软 0.13、硬 0.03） | 3/51（5.9%） | 1/51 |
| voice_sim，教师 en 别人的参考检出 | 50/51 | 30/51 |

- 阈值（A 上定，与 `thresholds.py` 一致；speaker 和 drift_gap 的八项由 `shipped_consistency` 核对）：speaker_cross 0.55 / 0.58、speaker_gap 0.22 / 0.18、speaker_margin 0 / 0.05、drift_gap 0.235 / 0.317；drift_window_gap zh 0.42 / 0.437（关）、en 0.522 / 0.55（关）；voice_sim zh 0.46 / 0.23（开）、en 0.13 / 0.03（关）。
- 段长下限 `MIN_SEGMENT_S = 2.0`：200 人的 2 s 中心裁剪，同说话人 / 异说话人 SIM 的 AUC 0.993（1 s 为 0.978，3 s 为 0.997），2 s 上归错的比例 0.5%。AUC 用的是全部 200 人，没有留出。对话校准集的整句段最短 4.0 s，所以对话标定没有触发这个下限。
- 短段只看 margin（embed 阶段的干净单段，不是 B）：1 s 段 margin ≥ 0 归错 3/200、≥ 0.05 归错 1/200；2 s 段 ≥ 0 归错 1/200、≥ 0.05 归错 0/200。
- 角色级正确率：correct_A、correct_B 100%，collapse_B 50%，swapped_B 0%，mixed_B 71%（82/116 个角色单元）。mixed_B 每条都有段被归错（58/58），角色级的正确率会掩盖这种混入，检出要看段级的 margin 和 gap。mixed_B 有 2 条不完整（`boundary between segments 0 and 1 is not matched on both sides`），剔除。
- 无参考的一致性核对：20 条对话去掉参考重算，cross 和 gap 与带参考时完全相同（最大差 0）。
- 校准集的长度范围：对话的整句段 4.0–10.9 s（中位 5.5 s，文件时长含首尾静音）；单角色的拼接音频 8.4–20.7 s，切成 2–5 窗（多数 3 窗）。`spk_seg_margin` 是各段的最大值，`drift_gap` 是各窗的最小值，段数和窗数越多，误报率越高。这些数字只对上面这个范围有效。
- train-pilot 短段估计：200 条里 46 条是多角色（29 两角色、17 三角色）；某角色合计不到 1 s 的：中心 13 条，阈值 ±1 字时 9–16 条。按字数换算，没听音频；结果写在 `D:\drama3_data\datagen\train-pilot\speaker_short_role_estimate.json`。
- 局限：B 只有 100 人，单角色 4/100 的误报区间很宽（约 1–10%）；对话 120 条只用了 100 人，有重复。真人是 seed-tts zh 的 gt 音频。教师 zh 的 voice 只有 30 对；窗间落差的 zh 干净对照是 0 对（round-1 里几乎每个音色只有一条输出），所以 zh 的窗间落差先关。教师分布上的阈值要按同一流程复核。

## 续写编辑打分和能力表（`d3eval/edit_metrics.py`、`d3eval/table.py`）

```
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.edit_metrics --edit-requests <带 previous_takes 的阶段二 requests.jsonl> --stage1-run <阶段一运行目录> --run <阶段二运行目录>
D:\drama3_data\envs\eval\Scripts\python.exe -X utf8 -m d3eval.table [--voice 名字=教师目录,学生目录]... [--multi 教师目录,学生目录] [--edit 教师目录,学生目录,地板目录]... [--multi-groups JSON] [--test-hard-margin N] [--md 文件] [--json 文件]
```

- `edit_metrics` 写 `<run>/scores/edit.jsonl`，每个 edit request 一行，整个文件覆盖写。`--run` 可以是不带 `previous_takes` 生成的对照运行（id 相同），它的一致性就是「无视上一版」的地板。上一版音频是 `previous_takes[0].audio_path`，它的 ASR 行在阶段一运行目录的 `scores/cer.jsonl`（id = `meta.stage1_id`）。每行记上一版和新版 wav 的指纹（`prev_wav`、`new_wav`：大小和 sha256，没有文件就是 `null`）；两条 ASR 行的 `input.wav` 指纹要和盘上的文件对得上，对不上的那一项判不了。判不了的项写 `null` 加 `*_reason`，不中断。
- 一致性 `mfcc_sim`：未改动字 = 两版 `spoken_chars` 的 difflib 相同块里、两版 ASR 都逐字精确对上的字（按 `hyp_text` 的词和时间戳）；只取连续成段的字对；未改动对齐字少于 5 个判不了。音频 librosa 16 kHz 单声道，MFCC `n_mfcc=20` 去掉第 0 维，hop 160，n_fft 512，整条音频逐维归一化。每段做 cosine DTW，取路径上的余弦相似度，按路径长度加权平均（所有段合起来）。
- 改动处窗口 CER：改动范围用两版 `spoken_chars` 的 difflib 算（非相同块首到末；删除时是接缝），在改后文上取改动字前后各 2 个字。用 `d3eval.badcase.transcript` 的 `_align` / `_same_char` 把改后文和 ASR 的 `hyp_text` 对齐。错误 = 窗口内参考字的替换和漏字，加上落在窗口内的多出字：多出字所在的间隙在窗口两字之间，或在改动范围内（删除在句首、句末时接缝在文字边上，靠这一条算进来）。窗口 CER = 错误数 / 窗口参考字数；`window_exact` = 错误数为 0。
- 能力表只认当前的分数。`cer`、`sim`、`utmos` 用 `score.py` 的 `_plan` / `_current_values`（指纹和 `SCORING_VERSION` 相符、能打分）；`badcase.jsonl` 的行用 `badcase` 的 `_relabel_mismatch`（输入指纹和 analyzer 版本都对得上），且最新结果 ok、wav 在盘上；`edit.jsonl` 的行要求最新结果 ok、新版 wav 在盘上，记的 `prev_wav`、`new_wav` 和盘上的文件相符。不当前的值等于没有。总数取各目录 `requests.jsonl` 里该能力的条数（失败的条目不在 `scores` 里，只数 `scores` 会漏掉它们）。
- 同一批核对，不一致就列出位置、退出码 1、不出表：两边的 id 集合一样；每条的 dataset、文字、参考音频（路径和文字）、采样设置一样。续写编辑还要求学生的 `previous_takes` 和教师的一样，地板的请求里没有 `previous_takes`，地板 `run.json` 的 `model_tag` 和教师一样。表和 json 里每边都写出目录、`backend`、`model_tag`。
- 判定：以教师有值的 id 为一组，学生缺值的按最差值补（CER 100%、SIM 和各角色 SIM 0、UTMOS 1.0、窗口 CER 100%、一致性按地板）。交集的结果不过就不过；交集过、补后也过才过；交集过、补后不过判不了，并写出学生缺的条数。一致性的地板缺值的条目三边去掉、写出条数，超过教师有值条数的 10% 判不了。
- 教师缺值也有门（打分中断、`--limit`、生成失败都会缺）：CER、SIM、UTMOS、窗口 CER、一致性、test-hard 和多角色的失败条数与配对 CER，教师缺值超过一成就判不了。失败条数这一项在缺值不超过一成时，教师缺的条目在“补最差”那一遍里当教师没失败，学生在这些条目上的失败照算。多角色各角色 SIM 常给不出值，不套一成，改为要求：教师没生成成功的不超过一成，且教师每条生成成功的结果都有当前的 badcase 行、行里的说话人检查跑成了（正常给不出值只认：某个角色语音太短、某段对齐太差或在 ASR 里找不到、段间切点没对上；无参考条目本来就没有这个值）。声音克隆的 SIM 只按带参考的条目算有值和缺值。一个 `--voice` 里 `test-hard` 和别的数据集混着时不出表。
- 多角色的 CER 和 test-hard 一样换成两项（定义见下面 test-hard 那一条），区别是失败条数的余量写死：常数 `MULTI_FAIL_MARGIN` = 6。另列一行整段 CER 均值，只展示（失败条目错得多重不进那两项）。6 和归属率的 3.8 都是在 eval04 的 212 条整套上定的；多角色题数不是 212（`MARGIN_ITEMS`）时，失败条数和归属率两行记判不了，只看数字。
- 多角色的主判据是角色归属正确率：学生 ≥ 教师 − 余量（百分点，常数 `ATTR_MARGIN_PP` = 3.8，在 eval04 的 212 条题上量的，量法见 spec 第 42 条；缺值规则同各角色 SIM）。各角色自参考 SIM ≥ 教师×0.9 并列判。`--multi-groups <{id: 组名} 的 json>` 让这两项另按组各展示一行，要盖住全部多角色题（eval04 按两条参考的相似度分两档）。
- test-hard（请求的 `meta.dataset` 全是 `test-hard`，与 `--voice` 的名字无关）：CER 那一行换成两项（`.scratch/gemma-backbone-distill/spec.md` 第 42 条）。失败 = `finish_reason` 为 `length`，或 CER > 50%（含空音频）。① 失败条数学生 − 教师 ≤ `--test-hard-margin`；没给余量就判不了（余量未定），数字照样打出来。② 两边都没失败的条目按条配对，学生 − 教师的 CER 均值 ≤ +0.7 pp。
- 续写编辑的一致性只在带参考的条目上判；无参考的条目另列一行，只展示三边的均值。
- 能力按 `meta.ability` 分，缺省算声音克隆。阈值和判定细节在 `d3eval/table.py` 的模块文档里。

## 环境变量覆盖

`D3EVAL_ROOT`、`D3EVAL_CACHE_ROOT`、`D3EVAL_TESTSET_DIR`、`D3EVAL_OFFICIAL_DIR`、`D3EVAL_SIM_CKPT`、`D3EVAL_UTMOS_JIT`、`D3EVAL_S3PRL_HOME`、`D3EVAL_MANIFEST`。`EVAL_VENV`、`UV`、`PYPI_INDEX` 只给 setup_env.sh 用。

## 和工单字面不同的地方

1. jiwer 钉 2.6.0，funasr 钉 1.3.10。官方 `run_wer.py` 用 `jiwer.compute_measures`。jiwer 3.0.5 和 3.1.0 的源码里仍定义着它（标了 deprecated，会警告并指向 `process_words`）；这只是读源码的结论，没有在 3.x 上运行过。没有升级，因为现在的钉法能装、能跑（冒烟跑过）。钉 2.6.0 而不是 2.3.0：2.3.0 依赖 python-Levenshtein==0.12.2，这台 Windows 上它要 MSVC 才能编（装机时遇到）。2.5.2 和 2.6.0 依赖 rapidfuzz==2.13.7，而 funasr 1.4.29 依赖 rapidfuzz>=3.0.0，两者不能同装，所以 funasr 留在 1.3.10（它不声明 rapidfuzz 依赖）。
2. s3prl 的 torch.hub 副本不从 GitHub 拿（镜像规则）。取 PyPI 0.4.18 sdist 里的 `s3prl/` 包，再补一个根目录 `hubconf.py`（三行，遍历 `hub.options()` 注册入口）。sdist 里没有上游的根 hubconf。
3. SIM 权重不是 Drive 原件。工单写的是 Drive，协调方指定 ModelScope `rookie6667/wavlm_large_finetune`，commit `6d5bcc1a…`（git ls-remote 和文件列表都指向它）。协调方下载到 `weights\`，脚本校验大小和 sha256 后跳过。早先走 hf-mirror 的 popsoda2002 仓库拉过一次，一直是 0 字节、超时，那个 `.part` 已删，磁盘上没有它的权重。popsoda2002 的 LFS oid 和大小只从树列表里读来做交叉核对，没有下载。
4. 测试集用 hf-mirror 的 `zhaochenyang20/seed-tts-eval`，不是 Drive，只取 `zh/`。磁盘上还有第一轮（未限定范围）下载留下的 `en/`（20 个文件，含两个清单）和顶层两个文件（`.gitattributes`、`README.md`），共 22 个。2026-11-27 逐个和 `8f5e1aa2…` 的树列表核对，22 个全部一致。它们不是清单行，也不在 check_testset 的范围内，没删。
5. paraformer 取 ModelScope 的 `master`，master 头是 `0141367f…`（git ls-remote 核对）。funasr 解析的是分支名 `master`，官方 `run_wer.py` 不传修订，所以不能让 funasr 固定到提交。强制的是 `pins.py` 里 13 个文件的大小和 sha256。本地 13 个文件与 ModelScope 的 master 文件列表逐个比对（大小和列表给的 sha256）全部一致，其中 model.pt 是唯一的 LFS 文件。funasr 只在文件不齐或不符时才调用。
6. gdown 和 huggingface-hub 已装（工单列出），但下载脚本不用它们。
7. test-hard（hardcase.lst，400 行）没有 gt。其中 200 行的 `wavs/<utt>.wav` 存在，但那是同名 test-zh 句子的录音；只有 40 行的文本和 hardcase 的文本一致，所以一律不当作 gt。
8. badcase 的 GPU 环境装 onnxruntime-gpu 1.20.0，不是 CPU 环境（refqc）的 onnxruntime 1.20.1：清华镜像上没有 1.20.1 的 onnxruntime-gpu 轮子。badcase 声学检测一节里 GPU 和 CPU 的分数对比，两边的 onnxruntime 版本因此不同。

## 历史代理下载（一次性披露）

下面两个文件是在"只走镜像"规则生效前，用 curl 经代理 `127.0.0.1:7890` 从 hf-mirror 下的。之后下载脚本用镜像树里的 LFS sha256 重新校验，两个都通过：

| 文件 | 字节数 | sha256 | 来源 |
|---|---|---|---|
| `D:\drama3_data\cache\s3prl_home\.cache\s3prl\download\f2d5200177fd6a33b278b7b76b454f25cd8ee866d55c122e69fccf6c7467d37d.wavlm_large.pt` | 1,261,965,425 | 6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f | https://hf-mirror.com/s3prl/converted_ckpts/resolve/main/wavlm_large.pt |
| `D:\drama3_data\cache\utmos\utmos.jit` | 413,019,495 | 3080923f49ee69eb81ad875491eef94e533bf329d70e0cc37fa23745c464669d | https://hf-mirror.com/balacoon/utmos/resolve/main/utmos.jit |

另外，11-26 21:59 起用 gdown 从 Google Drive 下过测试集的一个半截文件（约 116 MB）。下载日志 `D:\drama3_repo\.tmp\d3-eval\assets\download1.log` 停在 116M，`D:\drama3_repo\.tmp\d3-eval\report-03-progress.md` 第 17 行记作已删。日志没有写它是否经过代理，按经过代理记。

早先为了查 s3prl 和 UTMOS 的上游文件，用代理探测过 GitHub 原始文件（4 个 s3prl 文件）和 UTMOS 的 README，都已删除，没有进入资产。

官方仓库的 git clone 也走了代理，这是允许的例外。

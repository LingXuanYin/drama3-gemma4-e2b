# 学生 backbone 只用 Gemma-4-E2B，不用 Inkling-2-Mini

Inkling-2-Mini 名为 Mini，实际是 128 专家的 MoE（NVFP4 存储，按 safetensors 元素数估算总参数约 45B，大于 Drama 3 的 36B），每 token 激活约 3–4B，与教师相当；NVFP4 需要 Blackwell 原生支持，在本机 A100 上只能解成 bf16（约 90GB）。它在显存和速度上都不比教师省，达不到缩小模型的目的，因此只做 Gemma-4-E2B（总参数约 5.1B、有效约 2B、hidden 1536、Apache-2.0）。

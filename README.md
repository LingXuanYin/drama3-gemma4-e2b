# Drama3-Gemma4-E2B

Distillation, runtime inference, data synthesis, and multi-capability evaluation codebase for replacing **Fish Audio Drama 3**'s `Qwen3.5-35B-A3B` MoE backbone with **[Gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B)**.

- **Hugging Face Weights (`V4`, `step-3000`, `w512`)**: [`NCYG/drama3-gemma4-e2b-v4`](https://huggingface.co/NCYG/drama3-gemma4-e2b-v4)

---

## Highlights

- **Backbone Swap (`35B MoE -> Gemma-4-E2B`)**: Replaces the 40-layer Qwen3.5-35B-A3B backbone with Gemma-4-E2B's 35-layer text decoder (`1536`-dim, native `sliding_window=512` + 7 full-attention layers), bridged via lightweight input/output projections and a rank-32 LoRA (`tower_lora`) on Drama 3's codebook-MTP `audio_decoder`.
- **Gemma-Native Character & Control Grid (`student/input_v3.py`)**: Preserves Drama 3 control tokens (`<|speaker:0|>`..`<|speaker:15|>`, acting cues, phoneme tags) and audio frames while routing text runs through Gemma's native frozen embeddings (`embed_tokens` + `embed_tokens_per_layer`).
- **Selective Upstream Loading (`student/frozen.py`, `student/runtime.py`)**: Loads frozen `lm_head`, `audio_decoder`, semantic/codebook priors, and `codec.pth` directly from upstream [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) (downloading only the 3 required non-backbone shards out of 15, ~8.0 GB instead of 39.6 GB) alongside [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B).

---

## Benchmark Summary (`NCYG/drama3-gemma4-e2b-v4`)

| Benchmark | Items | Drama-3 INT4 Teacher | **Drama3-Gemma4-E2B-V4** |
|---|---:|---:|---:|
| **Seed-TTS `test-zh`** (CER / SIM / UTMOS) | 2,020 | `0.83%` / — / — | **`1.12%`** (`0` items `>50%`) / **`0.717`** / **`3.592`** |
| **Seed-TTS `test-hard`** (CER / SIM / UTMOS) | 400 | — | **`24.19%`** / **`0.662`** / **`3.379`** |
| **MiniMax-ZH** (CER / SIM / UTMOS) | 100 | `0.73%` / `0.784` / — | **`1.21%`** (`0` items `>50%`) / **`0.782`** / **`3.885`** |
| **Ming-Freeform `basic`** (micro CER / SIM) | 500 | `8.11%` / — | **`4.79%`** / **`0.877`** |
| **Ming-Freeform `open`** (micro CER / SIM) | 895 | `7.64%` / — | **`4.06%`** / **`0.885`** |
| **`scene3` 9-Category Suite** (overall CER / SIM) | 264 | — | **`4.45%`** / **`0.619`** |

---

## Repository Layout

- [`student/`](student/) — Student model (`StudentBackbone`, `V2InputAdapter`, Gemma-native `input_v3.py`, selective frozen loader `frozen.py`, online/cached distillation trainer `train.py` & `online.py`, batched inference CLI `say.py`).
- [`teacher/`](teacher/) — Drama 3 continuous batched decoding engine (`batch_generate.py`, `batch_decode.py`), INT4 W4A16 expert quantization (`quantize_v2.py`, `int4_kernel.py`), and HTTP inference server.
- [`datagen/`](datagen/) — Multi-capability request synthesis (`scene3_synth.py`, `scene3_gaps.py`, `v4_requests.py`, `banks_v4/`) and acoustic/transcript QC gates (`v4_qc.py`).
- [`eval/`](eval/) — Evaluation harness (`d3eval`) for `Seed-TTS`, `MiniMax-ZH`, `Ming-Freeform`, `scene3` per-turn speaker confusion & prosody probes (`scene3_probe.py`), and blind A/B HTML listening page generator (`d3eval/abpage/`).
- [`docs/adr/`](docs/adr/) & [`GLOSSARY.md`](GLOSSARY.md) — Architecture Decision Records and domain terminology.

---

## Environment Setup & Inference

Requires Python 3.12, PyTorch 2.8+ (CUDA 12.8), `transformers==5.24.1` (for `Gemma4TextModel`), `huggingface_hub`, and [`fishaudio/fish-speech`](https://github.com/fishaudio/fish-speech) at commit `0f8a12e` on `PYTHONPATH`.

```bash
# Single-speaker voice cloning (auto-downloads NCYG/drama3-gemma4-e2b-v4, google/gemma-4-E2B, and the 3 non-backbone shards of fishaudio/drama-3)
python -m student.say \
  --checkpoint NCYG/drama3-gemma4-e2b-v4 \
  --ref-wav ref.wav \
  --ref-text "参考音频对应的文本。" \
  --text "今天天气真不错，[laughs] 我们出去散散步吧。" \
  --out out.wav

# Multi-speaker dialogue with inline acting tags
python -m student.say \
  --checkpoint NCYG/drama3-gemma4-e2b-v4 \
  --ref-wav spk0.wav --ref-text "第一位角色的参考台词。" \
  --ref-wav spk1.wav --ref-text "第二位角色的参考台词。" \
  --text "<|speaker:0|>这么晚了还没睡？<|speaker:1|><whisper>在等你回来呀。</whisper>" \
  --out dialogue.wav
```

If you already have local copies of `fishaudio/drama-3` (or an INT4 checkpoint) and `google/gemma-4-E2B`, pass `--teacher /path/to/drama-3 --gemma /path/to/gemma-4-E2B` (or set `D3_TEACHER_DIR` and `D3_GEMMA_DIR`).

---

## License

- Source code in this repository is released under **Apache-2.0** (see [`LICENSE`](LICENSE)).
- Distilled weights ([`NCYG/drama3-gemma4-e2b-v4`](https://huggingface.co/NCYG/drama3-gemma4-e2b-v4)) are a Derivative Work of [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) and are distributed under the **Fish Audio Community License** (with Gemma-4-E2B components under **Apache-2.0**).

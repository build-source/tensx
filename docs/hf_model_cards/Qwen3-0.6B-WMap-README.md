---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
tags:
  - wmap
  - wxe1
  - bf16
  - lossless
  - rust
  - cuda
  - qwen3
language:
  - en
  - pt
  - zh
pipeline_tag: text-generation
---

# Qwen3-0.6B · WMap BF16 Lossless (`.wmap` / WXE1)

**100% lossless, bit-exact reversible** `.wmap` single-file compilation of [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) using the **WXE1** exponent-packing codec — **zero lossy quantization**, **43.14% smaller on disk**, ultra-fast resident execution on any NVIDIA GPU via fused Rust + CUDA kernels.

## Highlights

| Metric | Original BF16 (`safetensors`) | WMap `.wmap` (`wmap` Rust + CUDA) |
|---|---:|---:|
| **Disk size** | 1,433.66 MiB (~1.40 GiB) | **815.20 MiB (-43.14%)** |
| **Package layout** | Multi-file directory | **Single self-contained `qwen3-0.6b-wmap.wmap` file** (311 tensors + 7 resources) |
| **Precision** | BF16 | **100% BF16 Lossless (0 bit diffs)** |
| **Bit-exact restoration** | — | **100% SHA-256 identical `.safetensors`** |

## Quick Start with `wmap` (Zero Python Runtime)

Download the prebuilt **`wmap`** binary (Linux & Windows) from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (source code: [build-source/wmap](https://github.com/build-source/wmap)):

```bash
# 1. Download the single-file .wmap bundle from Hugging Face
hf download buildsource/Qwen3-0.6B-WMap qwen3-0.6b-wmap.wmap --local-dir ./models

# 2. Verify 100% SHA-256 bit-exact integrity
wmap verify ./models/qwen3-0.6b-wmap.wmap

# 3. Serve with WMap Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
wmap serve ./models/qwen3-0.6b-wmap.wmap --port 11434 --max-seq 4096 --name qwen3-0.6b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./models/qwen3-0.6b-wmap.wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-0.6B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.

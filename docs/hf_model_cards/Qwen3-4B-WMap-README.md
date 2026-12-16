---
license: apache-2.0
base_model: Qwen/Qwen3-4B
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

# Qwen3-4B · WMap BF16 Lossless (`.wmap` / WXE1)

**100% lossless, bit-exact reversible** `.wmap` compilation of [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) using the **WXE1** exponent-packing codec — **zero lossy quantization**, **29.53% smaller on disk and VRAM**, and **faster than native BF16 PyTorch / cuBLAS** via fused Rust + CUDA kernels.

## Highlights (Measured on RTX 4070 12 GiB)

| Metric | Original BF16 (`safetensors`) | WMap `.wmap` (`wmap` Rust + CUDA) |
|---|---:|---:|
| **Disk size** | 7.51 GiB | **5.29 GiB (-29.53%)** |
| **Resident VRAM (`L=512`)** | ~7.67 GiB | **5.33 GiB (-28.8%)** |
| **Decode (`L=512`, greedy)** | 40.73 tok/s (PyTorch) | **63.11 tok/s (+55.0%)** |
| **Decode (`L=2048`, `spec-k=0`)** | OOM in BF16 | **60.34 tok/s** (3.23 GiB VRAM free) |
| **Decode (Rust code, `spec-k=7`)** | 40.73 tok/s | **97.47 tok/s (2.39×, 160/160 exact IDs)** |
| **Numerical fidelity** | Reference | **0 bit diffs across 774,192 fused calls** |
| **Bit-exact restoration** | — | **100% SHA-256 identical `.safetensors`** |

## Quick Start with `wmap` (Zero Python Runtime)

Download the prebuilt **`wmap`** binary (Linux & Windows) from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (source code: [build-source/wmap](https://github.com/build-source/wmap)):

```bash
# 1. Download the .wmap bundle from Hugging Face
hf download buildsource/Qwen3-4B-WMap --local-dir ./qwen3-4b-wmap

# 2. Verify 100% SHA-256 bit-exact integrity
wmap verify ./qwen3-4b-wmap

# 3. Serve with WMap Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
wmap serve ./qwen3-4b-wmap --port 11434 --max-seq 4096 --spec-k 4 --name qwen3-4b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./qwen3-4b-wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-4B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.

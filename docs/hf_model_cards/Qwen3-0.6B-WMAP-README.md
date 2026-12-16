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

**Up to 3.1× faster than PyTorch BF16 and 43.14% smaller in a single self-contained `.wmap` file — zero lossy quantization.**

**100% lossless, bit-exact reversible** `.wmap` compilation of [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) using the **WXE1** exponent-packing codec and fused Rust + CUDA kernels. Loads via zero-copy `mmap` in **0.58 s** and runs at nearly **300 tok/s** in pure BF16.

> **100% Official Accuracy Preserved:** Across `602,832` fused kernel calls, WMap produces **0 bit divergence** from PyTorch BF16. The benchmark below directly compares **Original Qwen3-0.6B BF16 (PyTorch)** vs **Qwen3-0.6B-WMAP (Rust + CUDA)**.

## Benchmark: Original Qwen3-0.6B (PyTorch BF16) vs WMap BF16 Lossless

![Benchmark: Original Qwen3-0.6B BF16 vs Qwen3-0.6B-WMAP](https://huggingface.co/buildsource/Qwen3-0.6B-WMAP/resolve/main/benchmark_qwen3_06b_wmap.svg)

| Metric | Original `Qwen3-0.6B` BF16 (PyTorch) | **WMap `.wmap` (`wmap` Rust + CUDA)** |
|---|---:|---:|
| **Disk size** | 1,433.66 MiB (~1.40 GiB) | **815.20 MiB (-43.14%, single file)** |
| **Resident Weight VRAM** | 1,136.89 MiB | **808.80 MiB (-28.86%, mmap load in 0.58 s)** |
| **Decode speed (pure BF16)** | ~95 tok/s (Eager) · 149.70 (Graph) | **296.87 tok/s (~3.1× Eager · ~2.0× Graph)** |
| **`lm_head` projection (151936×1024)** | 665.54 µs (cuBLAS BF16) | **573.44 µs (+16.1% faster, Tensor Core MMA)** |
| **Numerical fidelity & restore** | Reference | **0 bit diffs (602,832 calls)** · **100% SHA-256** |

## Quick Start with `wmap` (Zero Python, Zero Compilation)

Install **`wmap`** from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (`.deb` desktop app for Ubuntu/Debian, `.exe` graphical installer for Windows, `.tar.gz`/`.zip`, or 1-line CLI):

```bash
# Linux (1 line)
curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh

# Windows (PowerShell 1 line)
irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
```

Then download with 1 click inside **WMap Studio** (`wmap studio` → **Modelos**) or via CLI:

```bash
# 1. Download the single-file .wmap bundle from Hugging Face
hf download buildsource/Qwen3-0.6B-WMAP qwen3-0.6b-wmap.wmap --local-dir ./models

# 2. Verify 100% SHA-256 bit-exact integrity
wmap verify ./models/qwen3-0.6b-wmap.wmap

# 3. Serve with WMap Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
wmap serve ./models/qwen3-0.6b-wmap.wmap --port 11434 --max-seq 4096 --name qwen3-0.6b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./models/qwen3-0.6b-wmap.wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-0.6B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.

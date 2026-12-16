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

**100% lossless, bit-exact reversible** `.wmap` single-file compilation of [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) using the **WXE1** exponent-packing codec — **zero lossy quantization**, **43.14% smaller on disk**, and **up to 3.1× faster than PyTorch BF16 Eager** via fused Rust + CUDA kernels.

> Because WMap alters **0 weight bits** (`602,832` fused calls with **0 bit diffs**), **100% of the official quality benchmarks of `Qwen/Qwen3-0.6B` are preserved**. The benchmark below directly compares **Original Qwen3-0.6B BF16 (PyTorch)** vs **Qwen3-0.6B-WMAP (Rust + CUDA)**.

## Benchmark: Original Qwen3-0.6B (PyTorch BF16) vs WMap BF16 Lossless

![Benchmark: Original Qwen3-0.6B BF16 vs Qwen3-0.6B-WMAP](https://huggingface.co/buildsource/Qwen3-0.6B-WMAP/resolve/main/benchmark_qwen3_06b_wmap.svg)

| Metric (Measured on NVIDIA RTX 4070) | Original `Qwen3-0.6B` BF16 (PyTorch) | **WMap `.wmap` (`wmap` Rust + CUDA)** |
|---|---:|---:|
| **Disk size** | 1,433.66 MiB (~1.40 GiB) | **815.20 MiB (-43.14%, single file)** |
| **Resident Weight VRAM** | 1,136.89 MiB | **808.80 MiB (-28.86%, mmap load in 0.58 s)** |
| **Decode speed (`L=12`, pure BF16)** | ~95 tok/s (Eager) · 149.70 (Graph) | **296.87 tok/s (~3.1× Eager · ~2.0× Graph)** |
| **`lm_head` projection (151936×1024)** | 665.54 µs (cuBLAS BF16) | **573.44 µs (+16.1% faster, Tensor Core MMA)** |
| **Numerical fidelity & restore** | Reference | **0 bit diffs (602,832 calls)** · **100% SHA-256** |

## Quick Start with `wmap` (Zero Python, Zero Compilation)

Install **`wmap`** from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (`.deb` for Ubuntu/Debian, `.exe` graphical installer for Windows, `.tar.gz`/`.zip`, or 1-line CLI):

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

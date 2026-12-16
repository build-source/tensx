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

**Up to 2.39× faster than PyTorch BF16 and ~30% smaller on disk & VRAM — with zero lossy quantization.**

**100% lossless, bit-exact reversible** `.wmap` compilation of [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) using the **WXE1** exponent-packing codec and fused Rust + CUDA kernels that outperform cuBLAS BF16 on all 7/7 projections per layer with **0 bit diffs**.

> **100% Official Accuracy Preserved:** Across `774,192` fused kernel calls, WMap produces **0 bit divergence** from PyTorch BF16. The benchmark below directly compares **Original Qwen3-4B BF16 (PyTorch/cuBLAS)** vs **Qwen3-4B-WMAP (Rust + CUDA)**.

## Benchmark: Original Qwen3-4B (PyTorch BF16) vs WMap BF16 Lossless

![Benchmark: Original Qwen3-4B BF16 vs Qwen3-4B-WMAP](https://huggingface.co/buildsource/Qwen3-4B-WMAP/resolve/main/benchmark_qwen3_4b_wmap.svg)

| Metric | Original `Qwen3-4B` BF16 (PyTorch) | **WMap `.wmap` (`wmap` Rust + CUDA)** |
|---|---:|---:|
| **Disk size** | 7.51 GiB | **5.29 GiB (-29.53%)** |
| **Resident Weight VRAM** | 7.67 GiB | **5.33 GiB (-28.81% / 2.21 GiB freed)** |
| **Decode (`L=512`, greedy)** | 40.73 tok/s (Eager) · 42.65 (Graph) | **63.11 tok/s (+55.0% vs Eager)** |
| **p95 token latency (`L=512`)** | 25.46 ms (Eager) · 23.97 ms (Graph) | **16.12 ms (-32.7% vs Graph)** |
| **Long context (`L=2048`, `spec-k=0`)** | OOM on 12 GB GPU | **60.34 tok/s** (3.23 GiB VRAM free) |
| **Code refactoring (`spec-k=7`)** | 40.73 tok/s | **97.47 tok/s (2.39×, 160/160 exact IDs)** |
| **All 7 layer projections (cold L2)** | 437.74 µs (cuBLAS BF16) | **363.53 µs (+20.4% faster than cuBLAS)** |
| **Numerical fidelity & restore** | Reference | **0 bit diffs (774,192 calls)** · **100% SHA-256** |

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
# 1. Download the .wmap bundle from Hugging Face
hf download buildsource/Qwen3-4B-WMAP --local-dir ./qwen3-4b-wmap

# 2. Verify 100% SHA-256 bit-exact integrity
wmap verify ./qwen3-4b-wmap

# 3. Serve with WMap Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
wmap serve ./qwen3-4b-wmap --port 11434 --max-seq 4096 --spec-k 4 --name qwen3-4b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./qwen3-4b-wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-4B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.

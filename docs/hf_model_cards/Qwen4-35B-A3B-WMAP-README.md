---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - wmap
  - wxe1
  - bf16
  - lossless
  - moe
  - multimodal
  - vision
  - rust
  - cuda
  - qwen4
language:
  - en
  - pt
  - zh
pipeline_tag: image-text-to-text
---

# Qwen4-35B-A3B · WMap BF16 Lossless (`.wmap` / WXE1)

**Run full, unquantized `Qwen/Qwen4-35B-A3B` in pure BF16 with ~30% less disk & VRAM — zero quality loss.**

This package is a **100% lossless, bit-exact reversible** `.wmap` compilation of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE A3B + 20B N-gram PLE + 2B MTP + 27-block ViT Vision Encoder). Unlike GGUF / AWQ / GPTQ quantization, **not a single weight bit is altered** (`33/33` shards SHA-256 identical on restore) — **31.54 GiB saved (-29.80%)** while running natively on consumer NVIDIA GPUs via the zero-Python **WMap Rust + CUDA** engine.

> **100% Official Accuracy Preserved:** Every benchmark score of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) carries over identically with zero quantization degradation. The comparison below measures **Original Qwen4-35B-A3B BF16** directly against **Qwen4-35B-A3B-WMAP**.

## Benchmark: Original Qwen4-35B-A3B (BF16) vs WMap BF16 Lossless

![Benchmark: Original Qwen4-35B-A3B BF16 vs Qwen4-35B-A3B-WMAP](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/benchmark_qwen4_wmap.svg)

| Metric | Original `Qwen4-35B-A3B` BF16 (`safetensors`) | **WMap `.wmap` (`wmap` Rust + CUDA)** |
|---|---:|---:|
| **Disk size (33 shards, 1,466 tensors)** | 105.84 GiB | **74.30 GiB (-29.80% / -31.54 GiB saved)** |
| **Pure BF16 on a single consumer GPU** | OOM (requires >106 GiB VRAM) | **3.06 GiB dense + dynamic MoE LRU cache** |
| **Sustained decode (`--prewarm --spec-k 1`)** | Cannot run in pure BF16 | **Up to 27.2 tok/s** (2-stream PCIe DMA + native MTP) |
| **First-token latency (warm prefill)** | — | **558.6 ms** (**59× faster** than cold streaming) |
| **Multi-conversation Prefix Cache (4× RAM)** | 18.39 s cold prefill | **0.86 s TTFT (21.5× faster, 0 extra VRAM)** |
| **Long Context (8k QSA Indexer on GPU)** | — | Validated at 2,782+ tokens (`max-seq 8192`) |
| **Native Multimodal Vision (ViT + 3D M-RoPE)** | — | **0 permanent VRAM** (0.20 s lazy-load, 280 ms encode) |
| **Numerical & weight fidelity** | Reference BF16 | **0 bit diffs** · **33/33 shards SHA-256 identical** |

## Live Demo — WMap Studio (Multimodal Vision + Streaming + SQLite)

<video controls muted playsinline width="100%" src="https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/demo_wmap_studio.mp4"></video>

*[Direct link to video (`demo_wmap_studio.mp4`, 1440×900 H.264)](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/demo_wmap_studio.mp4)*

## Quick Start with `wmap` (Zero Python, Zero Compilation)

Install **`wmap`** from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (`.deb` desktop app for Ubuntu/Debian, `.exe` graphical installer for Windows, `.tar.gz`/`.zip`, or 1-line CLI):

```bash
# Linux (1 line)
curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh

# Windows (PowerShell 1 line — or download wmap-setup-*-x86_64.exe from GitHub Releases)
irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
```

Then open **WMap Studio** (`wmap studio` or `http://127.0.0.1:11434/`) and click **Modelos → Baixar do Hugging Face** for 1-click installation — or run directly via CLI:

```bash
# 1. Download the .wmap bundle from Hugging Face
hf download buildsource/Qwen4-35B-A3B-WMAP --local-dir ./qwen4-35b-a3b-wmap

# 2. Verify 100% SHA-256 bit-exact integrity of all 33 shards
wmap verify ./qwen4-35b-a3b-wmap

# 3. Launch WMap Server (WMap Studio Web UI + Ollama + OpenAI + MCP + SQLite)
wmap serve ./qwen4-35b-a3b-wmap \
  --port 11434 --max-seq 4096 --expert-cache 1220 --prewarm --spec-k 1 --name qwen4-35b-a3b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./qwen4-35b-a3b-wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen4-35B-A3B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.


## WMap Studio 2.5.0

This BF16 bundle remains compatible with engine 2.5.0. The published shard hashes match the validated local manifest. See the [engine benchmark](https://github.com/build-source/wmap/blob/main/reports/BENCHMARK_WMAP_2_5_0.md) for measurements and test conditions.

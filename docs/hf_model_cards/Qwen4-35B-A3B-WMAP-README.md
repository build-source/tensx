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

**100% lossless, bit-exact reversible** `.wmap` compilation of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE A3B + 20B N-gram PLE + 2B MTP + 27-block ViT Vision Encoder) — **zero lossy quantization**, **31.54 GiB saved on disk (-29.80%)**, running natively in **pure BF16 on a single 12 GiB GPU (RTX 4070) + DDR5 RAM** via the Rust + CUDA `wmap` engine.

> Because WMap alters **0 weight bits** (`33/33` shards SHA-256 bit-identical on restore), **100% of the official accuracy benchmarks of `Qwen/Qwen4-35B-A3B` are preserved** — with zero quantization degradation. The benchmark below directly compares **Original Qwen4-35B-A3B BF16** vs **Qwen4-35B-A3B-WMAP**.

## Benchmark: Original Qwen4-35B-A3B (BF16) vs WMap BF16 Lossless

![Benchmark: Original Qwen4-35B-A3B BF16 vs Qwen4-35B-A3B-WMAP](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/benchmark_qwen4_wmap.svg)

| Metric (RTX 4070 12 GiB + i9-13900KS + 125 GiB RAM) | Original `Qwen4-35B-A3B` BF16 (`safetensors`) | **WMap `.wmap` (`wmap` Rust + CUDA)** |
|---|---:|---:|
| **Disk size (33 shards, 1,466 tensors)** | 105.84 GiB | **74.30 GiB (-29.80% / -31.54 GiB)** |
| **Pure BF16 on single 12 GiB GPU** | OOM (requires >106 GiB VRAM) | **3.06 GiB dense + 1,220 MoE LRU slots** |
| **Decode speed (`--prewarm --spec-k 1`)** | Does not run in pure BF16 | **26.13–27.22 tok/s** (2-stream DMA + native MTP) |
| **Cold TTFT (`--prewarm`)** | — | **558.6 ms** (down from 33.3 s in v1, **59× faster**) |
| **Multi-conversation Prefix Cache (4× RAM LRU)** | 18.39 s cold prefill | **0.86 s TTFT (21.5× faster, 0 extra VRAM)** |
| **Long Context (8k QSA Indexer 100% GPU)** | — | Validated at 2,782+ tokens (`max-seq 8192`) |
| **Native Multimodal Vision (ViT + 3D M-RoPE)** | — | **0 permanent VRAM** (0.20 s load, 280 ms encode) |
| **Numerical & weight fidelity** | Reference BF16 | **0 bit diffs** · **33/33 shards SHA-256 identical** |

## Live Demo — WMap Studio on a Single RTX 4070 (12 GiB VRAM)

<video controls muted playsinline width="100%" src="https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/demo_wmap_studio.mp4"></video>

*[Direct link to video (`demo_wmap_studio.mp4`, 1440×900 H.264)](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP/resolve/main/demo_wmap_studio.mp4)*

## Quick Start with `wmap` (Zero Python, Zero Compilation)

Install **`wmap`** from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (`.deb` for Ubuntu/Debian, `.exe` graphical installer for Windows, `.tar.gz`/`.zip`, or 1-line CLI):

```bash
# Linux (1 line)
curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh

# Windows (PowerShell 1 line — or download wmap-setup-*-x86_64.exe from GitHub Releases)
irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
```

Then either click **Modelos → Baixar do Hugging Face** inside **WMap Studio** (`wmap studio` or `http://127.0.0.1:11434/`), or run directly via CLI:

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

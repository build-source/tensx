---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags:
  - tensx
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

# Qwen3-8B · TensX BF16 Lossless (`.tensx` / WXE1)

**Run full, unquantized `Qwen/Qwen3-8B` in pure BF16 with 29.13% less disk space and 34.5% less GPU weight VRAM — zero quality loss.**

**100% lossless, bit-exact reversible** `.tensx` compilation of [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) using the **WXE1** exponent-packing codec and fused Rust + CUDA kernels. Saves **4.45 GiB on disk**, keeps untied `embed_tokens` in zero-copy RAM (`mmap`), and runs **100% resident with CUDA Graph** on 16+ GB GPUs or in **automatic hybrid VRAM + Pinned RAM mode** on 12 GB desktop GPUs where native BF16 crashes with OOM.

> Weight preservation is verified by SHA-256. The kernel comparisons and performance measurements below cover the tested inputs. They do not establish identical accuracy on every benchmark.

## Benchmark: Original Qwen3-8B (BF16) vs TensX BF16 Lossless

![Benchmark: Original Qwen3-8B BF16 vs Qwen3-8B-WMAP](https://huggingface.co/buildsource/Qwen3-8B-WMAP/resolve/main/benchmark_qwen3_8b_wmap.svg)

| Metric | Original `Qwen3-8B` BF16 (`safetensors`) | **TensX `.tensx` (`tensx` Rust + CUDA)** |
|---|---:|---:|
| **Disk size (5 shards, 399 tensors)** | 15.26 GiB (15,622.6 MiB) | **10.81 GiB (-29.13% / 4.45 GiB saved)** |
| **GPU Weight VRAM (untied `embed_tokens` in RAM)** | 15.26 GiB | **~9.99 GiB (-34.5%)** |
| **12 GB Desktop GPU Execution (pure BF16)** | OOM (requires >16 GiB VRAM) | **Runs smoothly via Automatic Hybrid DMA** |
| **16+ GB GPU Execution (pure BF16)** | Standard BF16 | **100% Resident in VRAM + CUDA Graph** |
| **Load time (`mmap`, zero restore)** | — | **2.82 s** |
| **Prefill throughput (`L=512`, BF16)** | — | **1,402.7 tok/s** (`TTFT 365.0 ms`) |
| **Hybrid Decode (12 GB shared desktop GPU)** | OOM | **6.16 tok/s** (27/36 VRAM + 9 Pinned RAM) |
| **Bit-exact SHA-256 verification** | Reference | **5/5 shards verified bit-for-bit (0.77 GiB/s)** |

## Quick Start with `tensx` (Zero Python, Zero Compilation)

Install **`tensx`** from **[GitHub Releases](https://github.com/build-source/tensx/releases)** (`.deb` desktop app for Ubuntu/Debian, `.exe` graphical installer for Windows, `.tar.gz`/`.zip`, or 1-line CLI):

```bash
# Linux (1 line)
curl -fsSL https://raw.githubusercontent.com/build-source/tensx/main/scripts/install-release.sh | sh

# Windows (PowerShell 1 line)
irm https://raw.githubusercontent.com/build-source/tensx/main/scripts/install-release.ps1 | iex
```

Then download with 1 click inside **TensX Studio** (`tensx studio` → **Modelos**) or via CLI:

```bash
# 1. Download the .tensx bundle from Hugging Face
hf download buildsource/Qwen3-8B-WMAP --local-dir ./qwen3-8b-tensx

# 2. Verify 100% SHA-256 bit-exact integrity of all 5 shards
tensx verify ./qwen3-8b-tensx

# 3. Serve with TensX Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
tensx serve ./qwen3-8b-tensx --port 11434 --max-seq 4096 --spec-k 4 --name qwen3-8b-tensx

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
tensx restore ./qwen3-8b-tensx ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-8B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.tensx` format without modifying any weight values.

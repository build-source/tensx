---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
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

# Qwen3-0.6B · TensX BF16 Lossless (`.tensx` / WXE1)

**Up to 3.1× faster than PyTorch BF16 and 43.14% smaller in a single self-contained `.tensx` file — zero lossy quantization.**

**100% lossless, bit-exact reversible** `.tensx` compilation of [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) using the **WXE1** exponent-packing codec and fused Rust + CUDA kernels. Loads via zero-copy `mmap` in **0.58 s** and runs at nearly **300 tok/s** in pure BF16.

> Weight preservation is verified by SHA-256. The kernel comparisons and performance measurements below cover the tested inputs. They do not establish identical accuracy on every benchmark.

## Benchmark: Original Qwen3-0.6B (PyTorch BF16) vs TensX BF16 Lossless

![Benchmark: Original Qwen3-0.6B BF16 vs Qwen3-0.6B-WMAP](https://huggingface.co/buildsource/Qwen3-0.6B-WMAP/resolve/main/benchmark_qwen3_06b_wmap.svg)

| Metric | Original `Qwen3-0.6B` BF16 (PyTorch) | **TensX `.tensx` (`tensx` Rust + CUDA)** |
|---|---:|---:|
| **Disk size** | 1,433.66 MiB (~1.40 GiB) | **815.20 MiB (-43.14%, single file)** |
| **Resident Weight VRAM** | 1,136.89 MiB | **808.80 MiB (-28.86%, mmap load in 0.58 s)** |
| **Decode speed (pure BF16)** | ~95 tok/s (Eager) · 149.70 (Graph) | **296.87 tok/s (~3.1× Eager · ~2.0× Graph)** |
| **`lm_head` projection (151936×1024)** | 665.54 µs (cuBLAS BF16) | **573.44 µs (+16.1% faster, Tensor Core MMA)** |
| **Numerical fidelity & restore** | Reference | **0 bit diffs (602,832 calls)** · **100% SHA-256** |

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
# 1. Download the single-file .tensx bundle from Hugging Face
hf download buildsource/Qwen3-0.6B-WMAP qwen3-0.6b-tensx.tensx --local-dir ./models

# 2. Verify 100% SHA-256 bit-exact integrity
tensx verify ./models/qwen3-0.6b-tensx.tensx

# 3. Serve with TensX Studio Web UI + Ollama + OpenAI APIs on http://127.0.0.1:11434/
tensx serve ./models/qwen3-0.6b-tensx.tensx --port 11434 --max-seq 4096 --name qwen3-0.6b-tensx

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
tensx restore ./models/qwen3-0.6b-tensx.tensx ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen3-0.6B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.tensx` format without modifying any weight values.

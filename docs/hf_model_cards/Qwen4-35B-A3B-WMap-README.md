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

## Live Demo — WMap Studio on a Single RTX 4070 (12 GiB VRAM)

<video controls muted playsinline width="100%" src="https://huggingface.co/buildsource/Qwen4-35B-A3B-WMap/resolve/main/demo_wmap_studio.mp4"></video>

*[Direct link to video (`demo_wmap_studio.mp4`, 1440×900 H.264)](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMap/resolve/main/demo_wmap_studio.mp4)*

## Highlights (Measured on RTX 4070 12 GiB + i9-13900KS + 125 GiB RAM)

| Metric | Original BF16 (`safetensors`) | WMap `.wmap` (`wmap` Rust + CUDA v6) |
|---|---:|---:|
| **Disk size (33 shards, 1,466 tensors)** | 105.84 GiB | **74.30 GiB (-29.80% / -31.54 GiB)** |
| **Dense VRAM + MoE LRU Slab** | Does not fit in 12 GiB | **3.06 GiB dense + 1,220 LRU slots (~8.5 GiB)** |
| **Decode speed (`--prewarm --spec-k 1`)** | — | **26.13–27.22 tok/s** (2-stream DMA + native MTP) |
| **Multi-conversation Prefix Cache (4× RAM LRU)** | — | **18.4 s → 855 ms TTFT (21.5× faster)** |
| **Long Context (8k QSA Indexer 100% GPU)** | — | Validated at 2,782+ tokens (`max-seq 8192`) |
| **Native Multimodal Vision (ViT + 3D M-RoPE)** | — | **0 permanent VRAM** (lazy-load 0.20 s, 280 ms encode) |
| **Bit-exact SHA-256 verification** | Reference | **33/33 shards verified bit-for-bit (0.77 GiB/s)** |

## Quick Start with `wmap` (Zero Python Runtime)

Download the prebuilt **`wmap`** binary (Linux & Windows) from **[GitHub Releases](https://github.com/build-source/wmap/releases)** (source code: [build-source/wmap](https://github.com/build-source/wmap)):

```bash
# 1. Download the .wmap bundle from Hugging Face
hf download buildsource/Qwen4-35B-A3B-WMap --local-dir ./qwen4-35b-a3b-wmap

# 2. Verify 100% SHA-256 bit-exact integrity of all 33 shards
wmap verify ./qwen4-35b-a3b-wmap

# 3. Launch WMap Server (WMap Studio Web UI + Ollama + OpenAI + MCP + /health + /metrics)
wmap serve ./qwen4-35b-a3b-wmap \
  --port 11434 --max-seq 4096 --expert-cache 1220 --prewarm --spec-k 1 --name qwen4-35b-a3b-wmap

# 4. Restore back to exact original Safetensors anytime (100% SHA-256)
wmap restore ./qwen4-35b-a3b-wmap ./restored-safetensors
```

## License & Attribution

Original weights by Alibaba Cloud / Qwen Team (`Qwen/Qwen4-35B-A3B`), distributed under the **Apache-2.0** license (included in `LICENSE`). This repository only repackages the original BF16 weights into the reversible lossless `.wmap` format without modifying any weight values.

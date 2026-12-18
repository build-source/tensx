# Benchmark Oficial · Motor Nativo WMap em Rust + CUDA (Qwen3-4B e Qwen3-0.6B)

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


**Data:** 16 de dezembro de 2026  
**Hardware:** NVIDIA GeForce RTX 4070 (12 GiB VRAM, SM 8.9, driver `620.73.04`, CUDA `12.9`), Intel i9-13900KS, 125 GiB RAM.  
**Binário:** `engine/target/release/wmap` (Rust 1.100.1 + NVRTC + `libcuda.so.1` + `libcublas.so.12`, zero Python e zero PyTorch em tempo de execução).

---

## 1. Fidelidade e VRAM residente do Qwen3-4B

- **Validação profunda P0 (`fused_opt_tied` em PyTorch):** [validate-deep-4b-fused-opt-tied.json](validate-deep-4b-fused-opt-tied.json) — **774.192 chamadas fundidas exatas**, **0 fallbacks**, **0 bits divergentes** em 6 prompts diversos × (255 passos forçados + 256 livres), logits, camadas e cache KV integral.
- **Paridade do motor Rust + CUDA:** **64 / 64 tokens idênticos** ao PyTorch BF16 nativo no Qwen3-4B no prompt de teste (`first_diff=None`).
- **VRAM residente isolada do Qwen3-4B ([cuda-resident-4b-p2.json](cuda-resident-4b-p2.json)):**
  - `native` BF16: **7.672,27 MiB** (8.044.955.136 bytes)
  - `fused_opt`: **5.710,28 MiB** (-25,57% bruto / -25,99% líquido sem workspace cuBLAS)
  - `fused_opt_tied` (PyTorch): **5.493,68 MiB** (-28,40% bruto / -28,81% líquido)
  - **WMap Rust + CUDA (`wmap`):** **5.461,5 MiB** de pesos em VRAM (**-28,81%**, **2,21 GiB economizados**), carregando direto via `mmap` do `.wmap` em **1,35 s** (sem restaurar `.safetensors` no disco!).

---

## 2. Comparação direta na RTX 4070 · Qwen3-4B (256 tokens gerados, BF16 sem perdas)

Fontes: [bench-rust-4b-512-v2.json](bench-rust-4b-512-v2.json) e [bench-rust-4b-2048-v2.json](bench-rust-4b-2048-v2.json).

| Executor · Qwen3-4B | Entrada | Carga | Decode mediana (tok/s) | Ganho vs PyTorch BF16 | TTFT mediana (ms) | p95/token (ms) | VRAM usada / Livre |
|---|---:|---:|---:|---|---:|---:|---|
| **PyTorch BF16 nativo (Eager)** | 512 | ~2 s | 40,73 | 1,00× (ref) | 108,7 | 25,46 | 7.876,5 MiB pico |
| **PyTorch BF16 nativo (CUDA Graph)** | 512 | ~2 s | 42,65 | 1,05× | 125,7 | 23,97 | 7.989,6 MiB pico |
| **WMap Rust + CUDA (CUDA Graph nativo)** | **512** | **1,84 s** | **60,57** | **1,487× (+48,7% vs Eager) · 1,420× (+42,0% vs Graph)** | **122,4** (-2,6% vs Graph) | **16,83** (-29,8% vs Graph) | **5.572 MiB (-30,3%) · 3,45 GiB livres** |
| **PyTorch BF16 nativo (Eager)** | 2.048 | ~2 s | **OOM** | — | OOM | OOM | Estourou 12 GiB (atenção FP32) |
| **WMap Rust + CUDA (CUDA Graph nativo)** | **2.048** | **1,35 s** | **49,98** | **Roda com 3,21 GiB livres!** | **692,3** | **20,62** | **5.788 MiB · 3,21 GiB livres** |
| **WMap Rust + CUDA (prompt curto `L=12`)** | **12** | **1,33 s** | **64,09** | — | **97,0** | — | **5.462 MiB pesos + 576 MiB KV (4k)** |

### Qwen3-0.6B no motor Rust + CUDA (prompt `L=12`, 64 tokens, BF16 sem perdas)
- **Carga via `mmap`:** **0,58 s** · **Pesos em VRAM:** **808,8 MiB** (-28,86%) · **Decode:** **296,87 tok/s** (**~2,0×** mais rápido que PyTorch CUDA Graph de 149,70 tok/s e **~3,1×** mais rápido que PyTorch Eager de 95 tok/s!).

---

## 2.1. Evolução v3: GQA Split-KV FlashDecoding + `fused_opt_w32_batch` + Especulação Lossless (N-grama)

Fontes: [bench-rust-4b-512-v3.json](bench-rust-4b-512-v3.json), [bench-rust-4b-2048-v3.json](bench-rust-4b-2048-v3.json) e [bench-rust-4b-2048-spec.json](bench-rust-4b-2048-spec.json).

Melhorias implementadas em `engine/`:
1. **GQA Split-KV FlashDecoding (`gqa_flash_decode_split_bf16` + `reduce`):** compartilha cada leitura de KV entre as 4 cabeças Q do grupo GQA e divide o contexto em 8 splits paralelos na RTX 4070 (46 SMs).
2. **Kernel `fused_opt_w32_batch` (`2 <= T <= 8`):** lê os pesos compactados WXE1 **uma única vez da VRAM** (inclusive `lm_head`), sem descompactar e sem cuBLAS, para verificar até 8 tokens especulativos por passo mantendo exatamente a mesma ordem de redução FP32/BF16.
3. **Especulação sem perdas por n-grama (`--spec-k`, `n ∈ {5, 4}`):** **0 bits/tokens divergentes** em todos os testes (`64/64` IDs em prosa, `160/160` IDs em refatoração de código Rust, `32/32` amostra em `L=512` e `L=2048`).

| Cenário · Qwen3-4B (RTX 4070, BF16 sem perdas) | v2 (tok/s) | v3 Split-KV `--spec-k 0` | v3 + `--spec-k 4` | v3 + `--spec-k 7` | p95/token (ms) | Paridade de IDs |
|---|---:|---:|---:|---:|---:|---|
| **Benchmark `L=512` (256 tok, 10 reps)** | 60,57 | **63,11** (+4,2% vs v2 · **+55,0%** vs PyTorch Eager) | — | — | **16,12** | **32/32 idênticos** |
| **Benchmark `L=2048` (256 tok, 10 reps)** | 49,98 | **60,34** (**+20,7%** vs v2) | 63,63 *(pré-batch)* | **116,24** (**+92,7%** vs v3 · **+132,6%** vs v2) | **16,90** (k=0) · **9,13** (k=7) | **32/32 idênticos** |
| **Prosa curta `L=12` (64 tok)** | 64,09 | **64,81** | **64,82** (0 regressão) | — | — | **64/64 idênticos** |
| **Refatoração de código Rust (`L=182`, 160 tok)** | — | **64,00** | **87,01** (+36,0%) | **97,47** (**+52,3%** vs v3 · **2,39×** vs PyTorch Eager) | — | **160/160 idênticos** |

---

## 3. Servidor HTTP compatível com Ollama, OpenAI e MCP/IDE (`wmap serve`)

Validado ao vivo com Qwen3-4B na porta `11435` (`--spec-k 4`):
- `GET /api/tags` e `GET /api/ps` (Ollama): lista `qwen3-4b-wmap` com formato `wmap-v1`, `BF16-lossless-WXE1` e `size_vram` real (`5.726.778.959` bytes).
- `OPTIONS /v1/chat/completions`: CORS completo (`access-control-allow-origin: *`, `GET, POST, OPTIONS`, `access-control-allow-headers: *`).
- `POST /v1/chat/completions` (OpenAI / Cursor / Cline / Continue / MCP): suporte a `tools` + parsing automático de `<tool_call>` para `message.tool_calls` estruturado com `finish_reason: "tool_calls"` e streaming SSE.
- `POST /api/chat` (Ollama): suporte a `tools` + `message.tool_calls` estruturado a **~64,9 tok/s**.

---

## 4. Como usar e próximos passos rumo ao `Qwen4-35B-A3B`

```bash
# Compilar o motor Rust + CUDA
cd engine && cargo build --release

# Inspecionar pacote .wmap
./engine/target/release/wmap inspect data/artifacts/qwen3-4b-wmap

# Rodar inferência direta no terminal (com especulação sem perdas opcional)
./engine/target/release/wmap run data/artifacts/qwen3-4b-wmap --prompt "Explique como funciona a memória de um computador." --tokens 128 --spec-k 4

# Benchmark oficial
./engine/target/release/wmap bench data/artifacts/qwen3-4b-wmap --length 2048 --tokens 256 --warmups 3 --repeats 10

# Subir servidor compatível com Ollama + OpenAI + MCP/IDE
./engine/target/release/wmap serve data/artifacts/qwen3-4b-wmap --port 11434 --name qwen3-4b-wmap --spec-k 4
```

### Próxima fase: `Qwen/Qwen4-35B-A3B` (BF16 integral sem quantização)
1. **Baixar o modelo integral em BF16** (`Qwen/Qwen4-35B-A3B`: 105,84 GiB, 33 shards, `qwen4_moe`) — sem partir de GGUF quantizado.
2. **Compilador `.wmap` v2 em Rust** para MoE 3D/experts + tabela N-gram + blocos `Gated DeltaNet` + cabeças MTP (~105,8 GiB → ~75–80 GiB lossless, cabendo 100% nos 125 GiB de RAM do sistema).
3. **Motor MoE híbrido RAM↔VRAM em Rust + CUDA:** camadas compartilhadas, atenção (`num_key_value_heads=2`), roteadores e cache quente de especialistas na RTX 4070 (12 GiB) + especialistas frios e N-gram em RAM (125 GiB) com streaming DMA assíncrono e especulação MTP nativa.

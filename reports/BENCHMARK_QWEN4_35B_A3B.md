# Benchmark Oficial · `Qwen/Qwen4-35B-A3B` em BF16 Sem Perdas no Motor Nativo WMap (Rust + CUDA)

**Data:** 16 de dezembro de 2026  
**Modelo:** `Qwen/Qwen4-35B-A3B` integral em BF16 (**35B MoE A3B + 20B N-gram PLE + 2B MTP**, 40 camadas híbridas: 30× Gated DeltaNet + 10× Qwen Sparse Attention + 256 especialistas top-8 + 4-stream Hyper-Connections).  
**Hardware:** NVIDIA GeForce RTX 4070 (12 GiB VRAM, SM 8.9), Intel i9-13900KS, 125 GiB RAM DDR5, NVMe.  
**Binário:** `engine/target/release/wmap` (Rust + NVRTC + `libcuda.so.1` + `libcublas.so.12`, zero Python/PyTorch em runtime, **zero quantização lossy**).

> **Atualização 2.5.0:** consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) para os resultados atuais, o protocolo e as limitações. As seções abaixo preservam medições históricas.

---

## 1. Compilação Nativa em Rust (`wmap compile` + `rayon`)

- **Checkpoint original BF16:** 33 shards, 1.466 tensores, **108.381,96 MiB (105,84 GiB)** em disco.
- **Pacote compilado `.wmap` (`data/artifacts/qwen4-35b-a3b-wmap`):** **76.082,77 MiB (74,30 GiB)** — **29,80% de redução exata sem perdas** (**31,54 GiB economizados**), com **1.351 / 1.466 tensores** compactados em WXE1 (incluindo todos os 256 especialistas MoE e os 128 shards da tabela N-gram de 20B parâmetros!).
- **Tempo de compilação:** **286,96 s (4m47s)** em Rust + `rayon` (`0,37 GiB/s` incluindo escrita NVMe + SHA-256 de todos os 33 shards e 1.466 tensores).
- **Reversibilidade:** formato `wmap-model-v1` 100% validado bit a bit por `wmap verify data/artifacts/qwen4-35b-a3b-wmap`: **`VERIFICAÇÃO SHA-256 OK: 33 shard(s), 108.381,96 MiB validados bit a bit em 137,48s (0,77 GiB/s)`**.

---

## 2. Arquitetura de Memória Híbrida (12 GiB VRAM + 125 GiB RAM)

| Componente do `Qwen4-35B-A3B` | Onde reside | Memória real medida | Observação |
|---|---|---:|---|
| **Pesos densos compartilhados + estados + KV (2k)** (DeltaNet 30×, QSA 10×, HC 4-stream, Shared Experts, Roteadores, PLE proj, `lm_head`) | **RTX 4070 VRAM (WXE1)** | **3.136,7 MiB** (3,06 GiB) | 100% residente, execução fundida direta sobre WXE1 |
| **Cache LRU de Especialistas MoE (Slab Pool contíguo)** | **RTX 4070 VRAM (WXE1)** | **~5.468 MiB** (1.220 slots × 4,48 MiB) | **Zero `cuMemAlloc`/`cuMemFree`** em inferência; 816 MiB livres |
| **Tabela N-gram PLE (20B params, 128 shards) + `embed_tokens`** | **RAM via `mmap`/WXE1** | **0 MiB VRAM** | Lookup O(1) em ~20 µs na CPU |
| **Cache L2 de Especialistas MoE (`PinnedBuf`)** | **RAM DDR5 (125 GiB)** | Até ~26 GiB page-locked (6.000 slots) | **DMA zero-copy PCIe 4.0** direto RAM → VRAM |

---

## 3. Validação Numérica dos 13 Novos Kernels CUDA Qwen4 (RTX 4070 vs PyTorch Oficial)

| Kernel CUDA (`wmap_kernels.cu`) | Diferença máxima vs PyTorch | Status |
|---|---:|---|
| `rmsnorm_qwen4_bf16` (zero-centered `1 + w` com grupos) | `0.000000` | Exato (0 bit diff) |
| `causal_conv1d_step_bf16` (dilatação 1 e 3 + state update) | `0.000000` (saída e estado) | Exato (0 bit diff) |
| `gated_delta_rule_step_f32` (Gated DeltaNet recorrente fundido) | `0.000004` (`S_diff = 0.000000`) | Exato no estado FP32 |
| `hc_mix_bf16` & `hc_inject_bf16` (Hyper-Connections 4-stream) | `0.000000` / `0.000000` | Exato (0 bit diff) |
| `ple_gate_bf16` (Per-Layer Embedding / N-gram gate) | `0.000000` | Exato (0 bit diff) |
| `qsa_qk_norm_partial_rope_kv_bf16` + `qsa_attn_gated_bf16` | `0.003906` (1 ULP BF16) | Validado |
| `moe_router_topk_bf16` (256 experts top-8 + norm) | `idx_match=True`, `w_diff=0.000000` | Exato (0 bit diff) |

---

## 4. Evolução de Desempenho Medida na RTX 4070 (`Qwen4-35B-A3B`, BF16 Sem Perdas)

| Iteração do Motor `wmap` (RTX 4070 12 GiB) | Carga / Prewarm | TTFT | Decode (tok/s) | Ganho vs v1 | Hit-rate MoE VRAM | Custo DMA staging |
|---|---:|---:|---:|---:|---:|---:|
| **v1 — Protótipo (`cuMemAlloc`/miss, FIFO, 1.000 slots)** | 7,00 s | 33.318 ms | 2,70 | 1,00× | 64,7% | — |
| **v2 — Slab Pool zero-alloc + LRU real + `rayon` (1.100 slots)** | 1,41 s | 4.568 ms | 9,48 (96 tok) / 12,19 (128 tok) | 4,51× | 74,7% | 4.702 ms (memcpy CPU) |
| **v3 — Cache L2 Pinned zero-copy DMA + 1.220 slots (256 tok)** | 1,42 s | 5.803 ms | 14,98 | 5,55× | 76,5% | 97 ms |
| **v4 — `--prewarm` 100% Pinned (10.496/10.496) + 1.350 slots + Prefill Batch-4 (`--spec-k 0`)** | 1,45 s + 17,6 s RAM | **1.322 ms** (**25× menor!**) | **25,05** | **9,28×** | **76,6%** | **58 ms** (`cold=0ms`) |
| **v4 — `--prewarm` + MTP nativo (`--spec-k 1`, `fused_opt_w16_b2`, 73,5% aceitação `108/147`)** | 1,43 s + 17,7 s RAM | **1.319 ms** | **25,47** | **9,43×** | 70,2% | **59 ms** (`cold=0ms`) |
| **v4 — `--prewarm` + MTP nativo (`--spec-k 2`, `fused_opt_w16_b3`, `135/237` aceitos)** | 1,45 s + 17,5 s RAM | 1.321 ms | 23,72 | 8,79× | 68,1% | 65 ms (`cold=0ms`) |
| **v5 — 2-Stream DMA overlap (sem barreira) + MTP KV prefill + partição 24 slots (`--spec-k 1`, 1.220 slots)** | **1,59 s** + 19,3 s RAM | **558,6 ms** (**59× menor!**) | **26,13** | **9,68×** | 71,2% | 124 ms (`cold=0ms`) |
| **v5 — 2-Stream DMA + MTP (`--spec-k 2`, 1.220 slots)** | 1,50 s + 20,2 s RAM | **539,6 ms** | 21,93 | 8,12× | 65,3% | 160 ms (`cold=0ms`) |

> **Análise física do teto atingido (v5):** Com **2 CUDA Streams** (`compute_stream` + `dma_stream` sobrepondo PCIe 4.0 DMA dos misses com computação GPU dos hits), **100% dos 10.496 especialistas MoE em `PinnedBuf`**, **partição dedicada de 24 slots para MTP** e **prefill do KV da camada MTP**, o motor atinge **26,13 tok/s** e **TTFT de 558,6 ms** mesmo usando apenas **1.220 slots VRAM** (130 slots a menos que a v4, preservando folga para Prefix Cache, contexto 8k e Visão Multimodal!).

---

## 5. Validações Adicionais da Versão v5 (RTX 4070)

1. **Prefix Cache Multi-Turno (KV + estados DeltaNet/PLE/Indexer):**
   - Documento técnico (~200 tokens) Turno 1 frio: `TTFT ≈ 9.074 ms`.
   - Mesmo prefixo repetido (**Prefix HIT**): **`TTFT ≈ 218,4 ms`** (**41,5× mais rápido!**).
   - Turno 2 multi-turno natural (reaproveita 100% do documento + Turno 1): **`TTFT ≈ 2.310,8 ms`** (**3,9× mais rápido**), respondendo com precisão fatos específicos do documento (`Marcos Tavares`, `Mercúrio-7`).
2. **Contexto Longo 8k com QSA Indexer 100% GPU (`qsa_indexer_update_gpu_bf16`):**
   - Prompt de **2.782 tokens** (`--max-seq 8192 --expert-cache 1100`, ultrapassando o limiar esparso de 2.048 tokens sem roundtrip CPU até 2.048): recuperou exatamente o código oculto no início do documento (**`ORION-9472`**) com **83,3% de aceitação MTP (`10/12`)** e **1.495,8 MiB de VRAM livres**.
3. **Visão Multimodal Nativa (`Qwen4VisionWeightsRam`, ViT 27 blocos + Axial 2D RoPE + PatchMerger → 2048):**
   - Carregamento sob demanda (*lazy-load*): **0 bytes de VRAM permanente** em modo somente-texto; primeira imagem carrega os 333 tensores `model.visual.*` em **0,20 s** para RAM e transmite bloco a bloco (~65 MiB de pico de VRAM).
   - Codificação medida (256×256 → grid 16×16 → 64 tokens visuais): **280,3 ms**.
   - Validada via `/v1/chat/completions` (`image_url` base64): descreveu com 100% de precisão as formas, cores e posições espaciais (*quadrado vermelho no centro, círculo amarelo no canto superior esquerdo, fundo azul*).
4. **Amostragem Completa (`SamplingParams`):**
   - Suporte a `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` e `seed` em `/api/chat`, `/api/generate`, `/v1/chat/completions`, CLI e Chat Web (mantendo caminho greedy + MTP de zero overhead quando `temperature = 0`).

---

## 6. Validações de Produção v6 (RTX 4070 · `systemd --user` ativo na porta 11434)

Todos os 3 blocos de endurecimento de produção foram validados ponta a ponta contra o serviço `wmap.service`:

1. **Prefill em Lote de 16 Tokens (`MAX_BATCH = 16`, `last_logit_only`):**
   - Documentos de ~550 tokens processados em **~18,0–18,4 s** (`~33 ms/tok`, ~27% mais rápido por token no prefill frio que a v5) e decode sustentado de **25,63–27,22 tok/s** com `--spec-k 1`.
2. **Prefix Cache Multi-Conversa em RAM (LRU de 4 conversas, 0 bytes de VRAM extra):**
   - Intercalando duas conversas distintas de ~550 tokens (**Chat A → Chat B → Chat A → Chat B**):
     - Chat A Turno 1 (frio): **`18.388,3 ms`** (`Carlos Mendes`)
     - Chat B Turno 1 (frio): **`18.007,5 ms`** (`Helena Costa`)
     - Chat A Turno 2 (**RAM HIT após trocar B → A**): **`855,7 ms`** (**21,5× mais rápido!** — resposta exata `Carlos Mendes`)
     - Chat B Turno 2 (**RAM HIT após trocar A → B**): **`1.020,3 ms`** (**17,6× mais rápido!** — resposta exata `Helena Costa`)
   - Total contabilizado no `/metrics`: `wmap_prefix_cache_hits_total 2`, `wmap_prefix_cache_tokens_saved_total 1033`.
3. **3D M-RoPE Oficial (`qsa_qk_norm_mrope_kv_bf16`, `mrope_section = [11, 11, 10]`):**
   - Validado em imagem retangular **576×224** (`H ≠ W`, grade pós-merge 18×7 = 126 tokens visuais) via `/v1/chat/completions`: leitura OCR **100% exata** (`"WMAP 2026"` + faixa inferior vermelha).
4. **Hardening HTTP, Cancelamento Instantâneo, Multi-Modelo e Observabilidade:**
   - **Cancelamento instantâneo:** stream de 400 tokens abortado após 6 chunks liberou a GPU imediatamente (próxima requisição respondeu `"OK"` em `954,9 ms`, `wmap_cancelled_total = 1`).
   - **`stop` sequences & `max_completion_tokens`:** `"stop": ["5"]` cortou cirurgicamente em `'1, 2, 3, 4,'`.
   - **Estouro de contexto:** prompts `>= max_seq` retornam HTTP **`400 Bad Request`** limpo em `stream: false` e `stream: true`.
   - **Multi-Modelo (`--models-dir`):** `/health`, `/api/tags` e `/v1/models` descobrem e listam automaticamente `["qwen3-0.6b-bundle", "qwen3-4b-wmap", "qwen4-35b-a3b-wmap"]` com troca sob demanda e dropdown na UI Web.
   - **Empacotamento:** `Dockerfile` multi-stage CUDA 12.6 + pacote portátil `dist/wmap-linux-x86_64-cuda12.tar.gz` (`wmap` + 4 libs CUDA, zero Python).

---

## 7. Servidor HTTP em Produção (`wmap serve` + `systemd --user`)

Validado ao vivo com `Qwen4-35B-A3B` na porta `11434` (`wmap.service` **enabled & active**):
- **`GET /`:** abre o **Chat Web WMap** embutido no navegador (streaming em tempo real, botão **Parar**, seletor multi-modelo, toggle de `<think>`, controle de **Temperatura**, botão de **anexar imagem** multimodal e contador de `tok/s`) e responde `"Ollama is running"` para clientes CLI/Ollama.
- **`GET /health` & `GET /metrics`:** saúde em JSON (VRAM livre/total real, fila, modelos) e telemetria **Prometheus**.
- **Compatibilidade total sem header obrigatório:** aceita `curl -d '{...}'` mesmo sem `-H "Content-Type: application/json"`.
- **Separação de raciocínio, Tool-calling MCP/IDE & Visão 3D M-RoPE:** separa `thinking` / `reasoning_content`, parser unificado Qwen3 JSON + Qwen4 XML (`finish_reason: "tool_calls"`), `stop`, `max_completion_tokens`, `response_format`, `image_url` (OpenAI) e `images` (Ollama).

### Como rodar (comando global instalado em `~/.local/bin/wmap` ou `systemd --user`)
```bash
# Instalação única do comando global + serviço systemd multi-modelo
./install.sh

# Gerenciar o serviço permanente (sobe automático no login):
systemctl --user status wmap
systemctl --user restart wmap

# Opcional (manter rodando mesmo sem login ativo):
# sudo loginctl enable-linger "$USER"
```

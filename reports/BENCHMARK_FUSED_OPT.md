# Benchmarks WMap · Variantes `fused_opt` e `fused_opt_tied` (P0, P1 e P2)

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


**Data:** 16 de dezembro de 2026  
**Ambiente:** NVIDIA GeForce RTX 4070 (12 GiB, SM 8.9, driver `620.73.04`, CUDA `12.9`, cuBLAS `120903`), PyTorch `2.13.0+cu129`, CuPy `14.2.0`, Transformers `4.57.6`, Python `3.14.8`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, `allow_tf32=False`, `attn_implementation="eager"`.  
**Estado da placa:** GPU compartilhada com processo de usuário `llama-server` (6,68 GiB ocupados; ~2,8–3,0 GiB livres). Por isso, o Qwen3-4B foi medido em projeções isoladas (6 camadas alternadas em cache L2 frio) e o Qwen3-0.6B foi medido residente ponta a ponta.

---

## 1. Validação de fidelidade profunda (P0 · Qwen3-0.6B)

6 prompts diversos (`portugues`, `matematica`, `codigo`, `json`, `pouco_repetitivo`, `repetitivo`), 255 passos incrementais forçados (todos os logits, estados das camadas 0/14/27 e cache KV integral em pontos fixos) + 256 tokens de geração livre determinística. Repetibilidade nativa (referência contra si mesma) aprovada com 0 divergências.

| Modo | Projeções elegíveis | Estratégias calibradas | Chamadas fundidas efetivas | Fallback decode | Divergências (logits, camadas, KV, IDs) | Relatório JSON |
|---|---:|---|---:|---:|---:|---|
| `fused_exact` (linha de base) | 196 / 196 | `w16`: 112 · `w32`: 56 · `mma16`: 28 | 599.760 | 0 | **0** | [validate-deep-06b-fused-exact.json](validate-deep-06b-fused-exact.json) |
| `fused_opt_tied` | 197 / 197 (incl. `lm_head` + `embed_tokens`) | `w16`: 112 · `w32`: 56 · `mma16`: 29 | 602.832 | 0 | **0** | [validate-deep-06b-fused-opt-tied.json](validate-deep-06b-fused-opt-tied.json) |

- A forma `2048×1024` (`q_proj` do 0,6B) e `151936×1024` (`lm_head` do 0,6B) usam `cutlass_80_wmma_tensorop_bf16_s161616` no PyTorch; foram reproduzidas bit a bit via `mma.sync.aligned.m16n8k16`.
- A cabeça `151936×2560` do Qwen3-4B também foi calibrada automaticamente (`w16`) e validada com **0 divergências** em `fused_opt_w16`.

---

## 2. Projeções do Qwen3-4B em cache L2 frio (P1)

6 camadas alternadas (`0, 7, 14, 21, 28, 35` → ~299 MB BF16 / ~212 MB WMap >> 36 MiB de L2), 5 aquecimentos, 30 rodadas alternadas em CUDA Graph, **0 bits divergentes** em todos os 6×4 vetores reais por projeção.

Fonte: [bench-4b-projections-opt.json](bench-4b-projections-opt.json) · Linha de base MLP: [bench-mlp-4b-baseline.json](bench-mlp-4b-baseline.json).

| Projeção Qwen3-4B | Forma | Estratégia | BF16 `F.linear` (µs) | `unpack_vector` + `F.linear` (µs) | `fused_exact` base (µs) | **`fused_opt` (µs)** | **Ganho `fused_opt` vs BF16** | Piso DRAM WMap (µs)* | Economia de bytes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp.gate_proj` | `9728×2560` | `w16` | 106,24 | 260,61 (0,408×) | 124,76 (0,852×) | **86,23** | **1,232× (+23,2%)** | 73,81 | 28,95% |
| `mlp.up_proj` | `9728×2560` | `w16` | 106,15 | 254,72 (0,417×) | 126,54 (0,839×) | **86,43** | **1,228× (+22,8%)** | 73,84 | 29,07% |
| `mlp.down_proj` | `2560×9728` | `w32` | 106,41 | 254,53 (0,418×) | 200,87 (0,530×) | **94,68** | **1,124× (+12,4%)** | 76,03 | 29,07% |
| `self_attn.q_proj` | `4096×2560` | `w16` | 46,17 | 64,89 (0,711×) | 58,90 (0,784×) | **38,13** | **1,211× (+21,1%)** | — | 28,80% |
| `self_attn.k_proj` | `1024×2560` | `w16` | 13,23 | 11,99 (1,103×) | 14,08 (0,939×) | **10,04** | **1,318× (+31,8%)** | — | 28,91% |
| `self_attn.v_proj` | `1024×2560` | `w16` | 13,29 | 11,95 (1,112×) | 14,08 (0,944×) | **10,05** | **1,322× (+32,2%)** | — | 28,78% |
| `self_attn.o_proj` | `2560×4096` | `w16` | 46,25 | 65,45 (0,707×) | 71,68 (0,645×) | **37,97** | **1,218× (+21,8%)** | — | 29,05% |
| **Total / camada (7 proj.)** | — | — | **437,74** | **924,14 (0,474×)** | **610,91 (0,717×)** | **363,53** | **1,204× (+20,4%)** | — | **~29,0%** |
| **36 camadas (252 proj.)** | — | — | **15,76 ms** | **33,27 ms** | **21,99 ms** | **13,09 ms** | **-2,67 ms/token (+20,4%)** | — | — |

*\*Piso puro de leitura DRAM medido em ablação separada sem decodificação.*

---

## 3. Projeções isoladas do Qwen3-0.6B em cache L2 frio (todas as 28 camadas)

Medição de diagnóstico em CUDA Graph percorrendo todas as 28 camadas por projeção (e `lm_head` isolada):

| Projeção Qwen3-0.6B | Forma | Estratégia | BF16 `F.linear` (µs) | `fused_opt` (µs) | Ganho vs BF16 |
|---|---|---|---:|---:|---:|
| `mlp.gate_proj` | `3072×1024` | `w16` | 14,88 | **13,52** | **1,101× (+10,1%)** |
| `mlp.up_proj` | `3072×1024` | `w16` | 14,88 | **13,49** | **1,103× (+10,3%)** |
| `mlp.down_proj` | `1024×3072` | `w16` | 15,28 | 16,23 | 0,942× (-5,8%) |
| `self_attn.q_proj` | `2048×1024` | `mma16` | 11,52 | **10,55** | **1,091× (+9,1%)** |
| `self_attn.k_proj` | `1024×1024` | `w32` | 6,18 | **6,11** | **1,012× (+1,2%)** |
| `self_attn.v_proj` | `1024×1024` | `w32` | 6,17 | **5,92** | **1,042× (+4,2%)** |
| `self_attn.o_proj` | `1024×2048` | `w16` | 10,50 | 11,45 | 0,917× (-8,3%) |
| `lm_head` | `151936×1024` | `mma16` | 665,54 | **573,44** | **1,161× (+16,1%)** |

---

## 4. Memória residente isolada e políticas de forma

### Qwen3-0.6B · Medido em processos isolados ([cuda-resident-p2.json](cuda-resident-p2.json))

| Modo | Alocado PyTorch (MiB) | Pool vivo CuPy (MiB) | Combinado residente (MiB) | Redução vs Nativo | Observação |
|---|---:|---:|---:|---:|---|
| `native` | 1.136,89 | 0,00 | 1.136,89 | — | Sem workspace cuBLAS ainda alocado |
| `unpack` | 296,89 | 598,24 | 895,13 | -21,27% | 196 lineares compactas; `lm_head` nativo |
| `fused_exact` / `fused_opt` | 328,89* | 598,24 | 927,13* | -18,45%* (-21,27% líquido) | *Inclui 32,00 MiB do workspace cuBLAS `:4096:8` criado na sonda |
| **`fused_opt_tied`** | **32,14*** | **808,82** | **840,95*** | **-26,03%* (-28,84% líquido)** | 197 projeções + `embed_tokens` em representação única WXE1 |

### Políticas de forma · Calculado exatamente sobre os manifestos WMap (CPU)

| Modelo | Política | Pesos residentes (bytes) | MiB | Economia vs Nativo | Lineares compactas / nativas |
|---|---|---:|---:|---:|---:|
| **Qwen3-4B** | Nativo BF16 | 8.044.936.192 | 7.672,25 | 0,00% | 0 / 252 |
| **Qwen3-4B** | Todas compactas (`fused_opt`) | 5.953.897.550 | 5.678,08 | 25,99% | 252 / 0 |
| **Qwen3-4B** | `fused_opt_tied` (incl. `embed`/`lm_head`) | ~5.732.800.000 | ~5.467,2 | **~28,74%** | 253 / 0 |
| **Qwen3-4B** | Política A (`k,v` nativas) | 6.062.781.284 | 5.781,92 | 24,64% | 180 / 72 |
| **Qwen3-4B** | Política B (`q,k,v` nativas) | 6.280.241.602 | 5.989,31 | 21,94% | 144 / 108 |
| **Qwen3-4B** | Política C (só MLP compacta) | 6.499.553.117 | 6.198,46 | 19,21% | 108 / 144 |
| **Qwen3-0.6B** | Nativo BF16 | 1.192.099.840 | 1.136,88 | 0,00% | 0 / 196 |
| **Qwen3-0.6B** | Todas compactas (`fused_opt`) | 938.443.715 | 894,97 | 21,28% | 196 / 0 |
| **Qwen3-0.6B** | `fused_opt_tied` (medido líquido) | 848.250.880 | 808,96 | **28,84%** | 197 / 0 |

---

## 5. Avaliação pareada AB/BA ponta a ponta · Qwen3-0.6B (P2)

5 aquecimentos + **30 pares alternados AB/BA**, um modelo residente por vez, 256 tokens gerados (1º token contado no TTFT; 255 na taxa de geração), texto pouco repetitivo, clocks estáveis em `2790 MHz` e temperatura entre `53–58 °C`.

Fontes: [eval-paired-06b-graph-512.json](eval-paired-06b-graph-512.json) e [eval-paired-06b-eager-512-2048.json](eval-paired-06b-eager-512-2048.json).

| Executor / Entrada | Modo | Mediana decode (tok/s) | Ganho decode (IC 95% pareado) | TTFT mediana (ms) | Δ TTFT | p95/token (ms) | Δ p95 | Carga VRAM (MiB) | Pico prefill (MiB) | Pico decode (MiB) | Δ Pico total | IDs iguais |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Graph real · L=512** | `native` | 149,70 | — | 31,62 | — | 7,06 | — | 1.285,7 | 1.356,9 | 1.285,9 | — | Ref |
| **Graph real · L=512** | `fused_opt_tied` | **157,08** | **1,049× `[1,046–1,053]`** | 34,82 | +10,1% | **6,75** | **-4,5%** | **958,7** (-25,4%) | **1.029,9** | **958,7** | **-24,1%** | **Sim (30/30)** |
| **Eager · L=512** | `native` | 94,75 | — | 24,83 | — | 11,10 | — | 1.168,9 | 1.274,6 | 1.259,3 | — | Ref |
| **Eager · L=512** | `fused_opt_tied` | 84,40 | 0,891× `[0,882–0,900]` | 27,71 | +11,6% | 12,44 | +12,1% | **841,0** (-28,1%) | **946,7** | **932,0** | **-25,7%** | **Sim (30/30)** |
| **Eager · L=2048** | `native` | 95,38 | — | 217,63 | — | 11,21 | — | 1.168,9 | 2.077,9 | 1.439,6 | — | Ref |
| **Eager · L=2048** | `fused_opt_tied` | 86,17 | 0,903× `[0,898–0,914]` | 221,43 | **+1,7%** | 12,35 | +10,2% | **841,0** (-28,1%) | **1.750,0** | **1.112,3** | **-15,8%** | **Sim (30/30)** |

---

## 6. Síntese técnica: onde ganhou e onde piorou

### Onde a abordagem ganhou claramente
- **Fidelidade bit a bit (0 diferenças):** 100% preservada em 602.832 chamadas fundidas no 0,6B e em todas as 7 projeções + `lm_head` do 4B.
- **Todas as 7 projeções do Qwen3-4B (cache L2 frio):** ganho consistente de **+12,4% a +32,2%** (média **+20,4%** nas 252 projeções).
- **Memória VRAM residente e pico:** economia medida de **25,4% a 28,8%** nos pesos residentes e **15,8% a 25,7%** no pico total (atendendo com folga às metas de ≥ 20% residente e ≥ 15% pico).
- **Decode ponta a ponta com CUDA Graph real no 0,6B (`L=512`):** **+4,9% reproduzível** (`149,70 → 157,08 tok/s`) e **-4,5% na latência p95**.
- **`lm_head` compartilhada em representação única WXE1:** ganhou tanto em VRAM (~90 MiB extras no 0,6B; ~221 MiB no 4B) quanto em velocidade (**+16,1%** no `lm_head` do 0,6B).

### Onde ficou pior (e por quê)
1. **Modo Eager no Qwen3-0.6B (`-9,7%` a `-10,9%` em decode, `+10,2%` a `+12,1%` em p95):** os kernels na GPU já são mais rápidos que o nativo, mas lançar 197 kernels CuPy via Python por token adiciona ~1,5 ms de overhead de host frente ao despacho C++ nativo do PyTorch. No CUDA Graph (que zera esse overhead nos dois modos), o resultado inverte de `-10,9%` para **`+4,9%`**.
2. **Duas projeções pequenas do Qwen3-0.6B (`down_proj` `1024×3072` em `-5,8%` e `o_proj` `1024×2048` em `-8,3%`):** com apenas `rows = 1024` e 2 linhas/warp, o kernel lança só 512 warps (~11 warps/SM nos 46 SMs da RTX 4070), ocupação baixa demais para esconder latência de memória em matrizes pequenas (~4–6 MB). No 4B (matrizes 8× maiores), isso não acontece.
3. **TTFT em prompts curtos (`L=512`: `+10,1%` no Graph e `+11,6%` em Eager):** no prefill (múltiplos tokens), o WMap ainda descompacta cada matriz via `unpack_vector` para um buffer temporário antes de chamar `F.linear`. Em `L=512` (~25–31 ms de prefill), esses ~3 ms extras pesam ~10–11%; já em **`L=2048`** (~218 ms de prefill), os mesmos ~3,8 ms viram apenas **`+1,7%`** (dentro da meta de ≤ 5%).
4. **Não medido ainda (pendência de VRAM):** o **Qwen3-4B residente ponta a ponta** (onde a projeção é de **+14% a +17%** em geração) e `L=2048`/`8192` em CUDA Graph dependem de liberar os 6,68 GiB ocupados pelo `llama-server` na RTX 4070.

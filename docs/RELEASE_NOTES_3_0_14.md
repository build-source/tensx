# TensX 3.0.14

## Kimi K2.6 e DeepSeek V4.1 Flash promovidos para produção

Os executores nativos Rust + CUDA para **Kimi K2.6** (`kimi_k25`) e **DeepSeek V4.1 Flash** (`deepseek_v41`) foram promovidos para **`experimental: false`** após validação ponta a ponta nos checkpoints oficiais completos (**1,1 TB somados**, sem re-quantização) em uma **NVIDIA GeForce RTX 4070 (12 GiB)**. Apenas o executor textual Ministral 3 BF16 permanece experimental.

## Streaming em baixíssima VRAM e correções

- **Streaming fatiado de 64 MiB (`kimi.rs` e `deepseek.rs`)**: pesos densos em RAM pinned (`KimiDenseWeight::gemm`, `LinearWeight::matvec` para `PinnedBf16` e `PinnedFp8`, e fallback pinned de `wo_a_groups`) agora são processados em faixas de até 64 MiB, permitindo executar modelos de 510–595 GB em menos de **1–1,3 GiB de VRAM**.
- **Reserva explícita do cache MoE (`kimi.rs` e `deepseek.rs`)**: a reserva de `stage_slab`/`stream_w`/`stream_s`, `expert_cache` e margem do driver (896 MiB no Kimi, 640 MiB no DeepSeek) ocorre antes de alocar pesos densos em VRAM, evitando OOM com centenas de slots em GPUs dedicadas.
- **Visão DeepSeek em streaming (`deepseek_vision.rs`)**: carga sob demanda com pesos do ViT e do Aligner mantidos em RAM do host (**0 MiB de VRAM ociosa**), liberando os buffers do ViT antes da fase do Aligner.
- **Wrapper multimodal automático em `tensx run --image` (`tensx-cli/src/main.rs`)**: formatação automática dos templates de chat/mídia de Kimi K2.6 (`<|media_begin|>image<|media_content|>...<|media_end|>`) e DeepSeek V4.1 Flash (`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜></think>`).
- **Correção de `p95_token_ms` (`deepseek.rs`)**: a latência por token agora mede corretamente `forward_token` em vez da etapa de amostragem.
- **Novos testes CUDA**: `chunked_pinned_matvec_matches_unchunked` (DeepSeek) e `chunked_pinned_gemm_matches_unchunked` (Kimi), com skip limpo em runners CI sem GPU.

## Validação nos checkpoints oficiais reais (RTX 4070)

- **Compilação e layout (`tensx model-plan: accepted`)**:
  - `kimi-k2.6.tensx`: 64 shards, 208.550 tensores (70.250 WXE1), **541,87 GiB** (−4,53% sem perda).
  - `deepseek-v4.1-flash-1214.tensx`: 48 shards, 96.085 tensores (516 WXE1), **474,19 GiB**.
- **10/10 testes reais de inferência aprovados** (5/5 por família): matemática (`17 * 3 = 51`), explicação em português, modo thinking (`19 * 7 = 133`), tool calling (nativo Kimi e DSML DeepSeek acima de `sliding_window=128`) e visão real (`MoonVision3d` e `DeepSeek ViT` identificando quadrado vermelho).
- **Benchmarks `tensx bench` (`length=32`, `tokens=12`, `--no-graph`)**:
  - `docs/validation/kimi-k26-real-bench-12slots.json`: **830 MiB** VRAM, TTFT **78,54 s**, decode **0,21 tok/s**, `p95` **5.639 ms**, cache MoE **29,0%**.
  - `docs/validation/kimi-k26-real-bench-dedicated.json`: **7,68 GiB** VRAM (256 slots), TTFT **73,62 s**, decode **0,19 tok/s**, `p95` **6.420 ms**, cache MoE **46,9%**.
  - `docs/validation/deepseek-v41-real-bench-16slots.json`: **1,23 GiB** VRAM, TTFT **39,66 s**, decode **0,82 tok/s**, `p95` **1.242 ms**, cache MoE **0,0%**.
  - `docs/validation/deepseek-v41-real-bench-dedicated.json`: **3,31 GiB** base (+ ~4,5 GiB cache sob demanda, 256 slots), TTFT **34,62 s**, decode **1,14 tok/s**, `p95` **948 ms**, cache MoE **40,8%**.

> **Nota sobre paridade completa**: os benchmarks acima foram medidos em uma única RTX 4070 (12 GiB) com streaming do NVMe Kingston4TB. A paridade numérica sintética CPU vs CUDA passou em todos os componentes; a comparação logit a logit contra PyTorch oficial nos checkpoints inteiros de 510–595 GB exige hardware multi-GPU e pode ser executada com `scripts/compare_kimi.py` e `scripts/compare_deepseek.py`.

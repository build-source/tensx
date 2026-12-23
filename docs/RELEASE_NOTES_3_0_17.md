# TensX 3.0.17

## Estabilidade de VRAM em modelos MoE, leitura paralela `pread`, prefill agrupado e troca imediata no Studio

Esta versão corrige erros de falta de memória (`cuMemAlloc`) em **Mistral 5 Nano**, **DeepSeek V4.1 Flash**, **Kimi K2.6** e **Qwen4-35B-A3B**, elimina gargalos de `mmap`/swap durante inferência MoE com leitura paralela direta via `pread` em buffers *pinned* e prefill em lote com especialistas agrupados, e adiciona carregamento imediato de modelo ao alternar no TensX Studio.

## Principais alterações

- **Orçamento dinâmico de VRAM e correções CUDA (`mistral5.rs`, `deepseek.rs`, `kimi.rs`, `qwen4.rs`, `tensx-cuda/src/mistral5.rs`)**:
  - `plan_expert_cache_slots` passa a dimensionar os caches LRU de especialistas estritamente pela VRAM livre (`eng.mem_info()`), reservando `896 MiB` de folga e reduzindo o número de slots pela metade em fallback de OOM.
  - Pesos fixos e workspaces (`MoeBatchWorkspace`, `MoeDecodeWorkspace`, `Mistral5Scratch`) são alocados antes do cache de especialistas; `lm_head`/`head.weight` são carregados por último com recálculo de `vram_budget` em tempo real.
  - Corrige o argumento ausente `w_is_f32` na chamada de `ds_rmsnorm_bf16` no executor Mistral 5 Nano (evitando erro CUDA 700).
  - Corrige o guard `half_bytes >= row_bytes` no double-buffering ping-pong de `Bf16Weight::matvec_f32` (`mistral5.rs`).
- **Aceleração de inferência MoE sem swap thrashing (`tensx-format`, `mistral5.rs`, `deepseek.rs`, `kimi.rs`)**:
  - Adiciona `TensxBundle::read_raw_into` e `TensxBundle::read_tensor_into` em `tensx-format` usando `FileExt::read_exact_at` (`pread`) paralelo no Unix e fallback via `mmap` em plataformas não-Unix.
  - Elimina o cache heap anônimo (`ExpertRamLru`) que empurrava processos grandes para swap, mantendo a RAM livre para o page cache do sistema operacional.
  - Amplia e unifica o prefill em lote com MoE agrupado por especialista (`PREFILL_CHUNK = 128` no Mistral 5 Nano e `256` no DeepSeek V4.1 Flash e Kimi K2.6) e anéis de staging *pinned* (`12`–`16` slots).
- **Troca imediata e descarregamento de modelo no TensX Studio (`server.rs`, `sidebar.html`, `03_sidebar_models.js`, `04_media_telemetry.js`)**:
  - Adiciona o endpoint `POST /api/studio/models/load` (com proteção `409 Conflict` se houver geração ativa na GPU) e dispara `preloadSelectedModel()` ao selecionar um modelo no dropdown ou clicar em **Usar**.
  - Adiciona o endpoint `POST /api/studio/models/unload`, o campo `loaded` em `/health` e o botão **Descarregar da memória** no card de VRAM da barra lateral e no seletor de modelos para liberar VRAM/RAM sob demanda.
  - Corrige `ensure_model_loaded` para logar falhas, limpar `slot.name` e atualizar `active_snapshot` quando um carregamento falha (evitando `VRAM --` com nome obsoleto).
- **Testes adicionados**:
  - `read_into_tests::read_raw_into_and_read_tensor_into_match_read_raw_bytes` (`tensx-format`).
  - `synthetic_deepseek_chunked_prefill_matches_single_token` (`deepseek.rs`).
  - `plan_expert_cache_slots_caps_to_free_vram` em `qwen4.rs`, `mistral5.rs`, `deepseek.rs` e `kimi.rs`.

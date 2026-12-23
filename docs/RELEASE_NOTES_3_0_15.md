# TensX 3.0.15

## Ministral 3 promovido para produção com visão Pixtral em streaming + novo executor nativo Mistral 5 Nano (`mistral_large5`)

O executor nativo Rust + CUDA para **Ministral 3 BF16** (`mistral3`) foi promovido para **`experimental: false`** com suporte completo a **visão Pixtral (`vision_tower.*` + `multi_modal_projector.*`)** em streaming sob demanda (**0 MiB de VRAM ociosa** em modo texto). Além disso, esta versão adiciona o executor nativo **Mistral 5 Nano / NemoChonk** (`mistral_large5`). Todos os **6 executores** registrados no TensX (`qwen3`, `qwen4_moe`, `mistral3`, `mistral_large5`, `kimi_k25` e `deepseek_v41`) agora estão em produção.

## Principais novidades

- **Kernel CUDA 2D RoPE (`vit_qk_rope_bf16`)**: rotação `rotate_half` exata sobre `Q`/`K` separados para Pixtral (`tensx_kernels.cu` + `tensx-cuda/src/lib.rs`).
- **Codificador visual Pixtral em streaming (`engine/crates/tensx-model/src/ministral_vision.rs`)**:
  - Pré-processamento fiel ao `PixtralImageProcessor` (composição de transparência em fundo branco, redimensionamento múltiplo de `patch_size * spatial_merge_size = 28`, normalização CLIP).
  - 2D RoPE (`PixtralRotaryEmbedding`), atenção bidirecional (`vit_mha_bidir_bf16`), SwiGLU MLP, `Mistral3PatchMerger` na ordem exata de `F.unfold` e projetor `linear_1 -> GELU(erf) -> linear_2`.
  - Expansão 2D de tokens especiais `[IMG]` (10), `[IMG_BREAK]` (12) e `[IMG_END]` (13).
  - Lazy-load na primeira imagem com transmissão camada a camada e liberação imediata dos buffers temporários na GPU.
  - Novo teste sintético CPU vs CUDA (`synthetic_ministral_vision_cuda_matches_cpu_reference`, com skip limpo sem GPU).
- **Integração completa na CLI, servidor e catálogo**:
  - `tensx run --image` suporta Ministral 3 com formatação automática `<s>[INST]...[/INST]` e embeddings visuais em prefill chunked (`prefill_cancelable_with_progress_embeds`).
  - APIs OpenAI (`/v1/chat/completions` com `image_url`) e Ollama (`/api/chat` com `images`) emitem os marcadores de imagem antes do texto no template oficial.
  - Registro `tensx-architectures`, `model_plan` e catálogo `hub.rs` atualizados para `experimental: false` e `vision: true` (com detecção baseada na presença de `vision_tower.patch_conv.weight`).
- **Documentação**:
  - Corrigida nota obsoleta sobre roteamento `auto` em `docs/HEADLESS_STUDIO.md` (Qwen3, Qwen4 MoE, Ministral 3, Kimi K2.6 e DeepSeek V4.1 Flash participam quando instalados).

## Validação nos 4 pacotes reais Ministral 3 (RTX 4070)

Relatório completo em [`docs/validation/ministral-3-vision-production.json`](validation/ministral-3-vision-production.json) — **10/10 testes CLI + 2/2 testes de API aprovados**:

| Pacote | Modo GPU | Texto / Reasoning | Visão real (`red_square.png` / `blue_circle.png`) |
| --- | --- | --- | --- |
| `ministral-3-3b-instruct.tensx` | Residente (4,53 GiB pesos, CUDA Graph) | `17 * 3 = 51`, explicação PT-BR (`77,55 tok/s`) | Vermelho/quadrado (`39,82 ms` TTFT, `71,61 tok/s`) e azul/circular (`39,35 ms` TTFT, `70,02 tok/s`) |
| `ministral-3-3b-reasoning.tensx` | Residente (4,53 GiB pesos, CUDA Graph) | Raciocínio `19 * 7 = 133` (`77,72 tok/s`) | Quadrado vermelho (`39,79 ms` TTFT, `74,59 tok/s`) |
| `ministral-3-8b-instruct.tensx` | Híbrido auto (20/34 VRAM + 14 Pinned RAM) | `17 * 3 = 51` | Quadrado vermelho (`346,97 ms` TTFT) |
| `ministral-3-14b-reasoning.tensx` | Híbrido auto (13/40 VRAM + 27 Pinned RAM, 538,6 MiB livres) | `19 * 7 = 133` | Quadrado vermelho (`777,21 ms` TTFT) |

- **Smoke test HTTP isolado (`127.0.0.1:19479`)**: `/v1/chat/completions` (OpenAI `image_url`) e `/api/chat` (Ollama `images`) identificaram corretamente o quadrado vermelho; `/api/tags` anunciou `vision: true` e `experimental: false`.
- **Paridade sintética CUDA**: `synthetic_ministral_vision_cuda_matches_cpu_reference` aprovado na RTX 4070.

## Novo executor nativo: Mistral 5 Nano (`mistral_large5` / NemoChonk)

Adicionado suporte nativo completo para **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`model_type: "mistral_large5"`, `experimental: false`, `text`, `vision`, `tools`, `thinking`, `moe`):

- **Formato, compilador e descoberta**: suporte nativo a `params.json` (detecção automática sem `model_type`), `tekken.json` (Tekken v15), `consolidated.safetensors.index.json`, `consolidated.safetensors` e `LICENSE.md` em `tensx-format`, `tensx model-plan`, `tensx compile --require-supported`, `hub_discovery` e `hf_install`.
- **Tokenizer Tekken v15 (`bundle_tokenizer.rs`)**: `tokenizer_from_tekken` com `model.vocab` denso em `[0..num_special + num_base)` preservando exatamente os tokens especiais v15.
- **Kernels CUDA nativos (`tensx-cuda/cuda/mistral5_kernels.cu` + `src/mistral5.rs`)**:
  - Wide Residual FP32 (3 streams, `write`/`retention`/`read` logits).
  - Atenção linear **Gated DeltaProduct (GDP)** com 3 atualizações Householder, `causal_conv1d` e `RMSNormGated` com `norm_before_gate=False`.
  - Atenção **Sparse MQA (NoPE)** + **Indexer DSA** (LayerNorm + ReLU dot-product).
  - Ativação Clamped Squared-ReLU e **Shortcut Latent MoE MXFP4** (`U8` + UE8M0 bloco-32) lido diretamente sem re-quantização com cache LRU de especialistas (`Mistral5ExpertCache`).
  - **Visão Pixtral em streaming (`mistral5_vision.rs`)**: `vision_encoder.*`, `pre_mm_projector_norm`, `patch_merger.merging_layer` e `vision_language_adapter.{w_in,w_out}` com GELU tanh (**0 MiB de VRAM ociosa**).
- **Protocolo Mistral v15 (`mistral5_tools.rs`)**: suporte a `[MODEL_SETTINGS]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]...[CALL_ID]...[ARGS]...[/ARGS]` e `[TOOL_RESULTS]...[TOOL_CONTENT]...[/TOOL_RESULTS]` na CLI e APIs OpenAI/Ollama.
- **Validação**:
  - Checkpoint oficial `mistralai/NemoChonk-Nano-95B-A7B-Preview` (rev `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, 4 shards, 60.861 tensores) compilado com `--require-supported`: `60.358,60 MiB → 56.590,13 MiB` (**−6,24%**, 1.001 tensores WXE1 sem perdas), `validate_package` (`accepted: true`) e `tekken.json` real (33,5 MB / 262.144 tokens) aprovados.
  - Paridade sintética CPU vs CUDA (`synthetic_mistral5_cuda_matches_cpu_reference`) e visão Pixtral em streaming (`synthetic_mistral5_vision_cuda_encodes_image`) aprovadas na RTX 4070.
  - A inferência ponta a ponta no checkpoint real de 56,6 GiB permanece pendente de validação adicional em GPU.

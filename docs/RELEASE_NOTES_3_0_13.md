# TensX 3.0.13

## Executores nativos experimentais: Kimi K2.6 e DeepSeek V4.1 Flash

- **Kimi K2.6 (`kimi_k25`)**: executor nativo Rust + CUDA com atenção MLA absorvida, RoPE YaRN (incluindo `mscale_all_dim²` no `attention_scale`), MoE INT4 `compressed-tensors` lido diretamente sem re-quantização, cache LRU de especialistas, carregador em memória de `tiktoken.model` + `tokenizer_config.json`, visão MoonVision3d (`PatchMergerMLP` com GELU exata) e protocolo de chat/ferramentas/thinking.
- **DeepSeek V4.1 Flash (`deepseek_v41`)**: executor nativo Rust + CUDA com pesos FP8 E4M3FN e especialistas FP4 E2M1 com escalas UE8M0 lidos diretamente sem re-quantização, Hyper-Connections (Sinkhorn), atenção esparsa com janela deslizante e KV comprimido (`compress_ratio=1` e `>1`), Indexer e Candidate Blocks, Engram determinístico compatível com NumPy PCG64/Lemire, visão DeepSeek ViT + Aligner e protocolo DSML com suporte a `last_user` e reordenação de `<tool_result>`.
- **Compatibilidade preservada**: `qwen3`, `qwen4_moe` e `mistral3` mantêm a exigência estrita de pesos originalmente BF16.
- **Status experimental**: ambos os novos executores permanecem marcados como `experimental: true` até a validação de paridade completa contra os checkpoints oficiais multi-shard (64 shards Kimi / 48 shards DeepSeek).

## Hardening, validação e ferramentas de paridade

- Correção de deduplicação de escalas FP4/FP8 (incluindo `wo_a.scale`) no carregamento de pacotes `.tensx`.
- Scripts de paridade prontos para checkpoints reais: `scripts/compare_kimi.py` e `scripts/compare_deepseek.py`.
- Script de validação ponta a ponta (CLI + servidor OpenAI/Ollama + visão + ferramentas): `scripts/validate_kimi_deepseek_e2e.py`.
- Relatórios gerados em RTX 4070:
  - `docs/validation/kimi-k26-deepseek-v41-e2e.json`: 20/20 verificações aprovadas para cada família (texto, visão CLI/API, streaming, determinismo, concorrência, thinking e ferramentas).
  - `docs/validation/kimi-k26-deepseek-v41-benchmarks.json`: micro-benchmarks CUDA sintéticos de 1 camada em dimensões reais (`kimi_k25`: 3,19 ms/camada; `deepseek_v41`: 3,13 ms/camada).

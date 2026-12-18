# Comparação rápida com llama.cpp

Medições WMap de 18/12/2026 na RTX 4070, comparadas aos resultados históricos de llama-bench BF16 na mesma GPU. A referência é llama.cpp, base do ecossistema Ollama. O serviço Ollama não foi medido diretamente.

| Modelo | Geração llama.cpp | Geração WMap | Variação | Prefill llama.cpp | Prefill WMap | Variação |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 302,19 tok/s | 314,72 tok/s | +4,15% | 29.224,30 tok/s | 20.088,45 tok/s | −31,26% |
| Qwen3 4B | 55,43 tok/s | 65,08 tok/s | +17,41% | 6.134,38 tok/s | 4.310,96 tok/s | −29,72% |
| Qwen3 8B | 6,46 tok/s | 7,50 tok/s | +16,09% | 830,72 tok/s | 944,95 tok/s | +13,75% |

O prefill usa 512 tokens. Na geração, llama-bench usa 128 tokens sem prompt e WMap usa um token de entrada e 128 de saída, com a taxa calculada sobre os 127 intervalos após o primeiro token. As rotinas de medição e os prompts diferem. Os resultados históricos foram obtidos em outro dia, sem controle da carga atual. A comparação é indicativa. Não comprova equivalência de qualidade entre os motores.

## Origem e reprodução

Os arquivos `*-llama-bf16-historical.json` foram copiados sem alteração do snapshot Git `eafacb08f5729e1e460b96647fc9190994085f83`, em `reports/benchmark_engines_market/raw/trilha_a_qwen3_{0.6b,4b,8b}_llama_bf16.json`. O llama-bench registrou build `2dbf557c4`, CUDA e offload solicitado na GPU. No 8B, foi usado ajuste automático de memória.

Os arquivos WMap foram gerados com `wmap bench`, 128 tokens, CUDA Graph solicitado e decodificação especulativa desativada. O 0.6B e o 4B usaram um aquecimento e três repetições. O 8B usou uma repetição sem aquecimento e executou em modo híbrido com 7 de 36 camadas na RAM. O comportamento de offload do llama.cpp dependeu de ajuste automático de memória. Os resultados de 64 e 1024 tokens de entrada do 4B são medições adicionais, sem referência llama.cpp equivalente neste conjunto.

```bash
python3 scripts/compare_llama_wmap.py \
  --llama reports/quick_original_comparison/qwen3-4b-llama-bf16-historical.json \
  --wmap-decode reports/quick_original_comparison/qwen3-4b-wmap-tg.json \
  --wmap-prefill reports/quick_original_comparison/qwen3-4b-wmap.json
```

Para novas comparações, registrar a revisão e precisão do checkpoint, versões dos motores, GPU, offload, contexto e carga da máquina. Usar o original BF16 em llama.cpp como referência quando disponível. Referências quantizadas devem ser identificadas separadamente. Para medir a latência de uma conversa, usar o mesmo prompt e comprimento de geração nos dois motores.

## Qwen4 35B-A3B MoE

Foi convertido o checkpoint local BF16 para GGUF sem quantização, com MTP desativado. O GGUF de texto ocupa aproximadamente 111 GB. O teste CUDA usa CPU e GPU porque a RTX 4070 tem 12 GB de VRAM.

| Configuração | Geração |
|---|---:|
| llama.cpp BF16, 40 camadas de especialistas na CPU | 9,93 tok/s |
| llama.cpp BF16, 38 camadas de especialistas na CPU | 15,30 tok/s |
| WMap BF16, cache de 1.050 slots | 8,80 tok/s |

O WMap mediu 8,63 e 8,96 tok/s em duas execuções de 32 tokens. Cada configuração llama.cpp teve uma repetição. O melhor resultado observado foi o llama.cpp com 38 camadas de especialistas na CPU. O WMap ficou aproximadamente 42,5% abaixo nessa medição.

### Condições e limites

O llama-bench 13304 usou `-ngl 99 -ncmoe 38` ou `40`, `-ot '.*ple.*=CPU'`, CUDA, 16 threads e 32 tokens de geração. O WMap usou cache de 1.050 slots, 10 tokens de entrada, 32 de saída e MTP desativado. O teste de geração do llama-bench começa sem prompt. A distribuição de pesos entre CPU e GPU difere, assim como a rotina de medição. A revisão exata do artefato WMap não está registrada. Os resultados são uma comparação inicial de desempenho com pesos BF16, sem validação de equivalência das respostas.

Os resultados completos estão nos arquivos `qwen4-35b-a3b-llama-bf16-moe{38,40}.json` e `qwen4-35b-a3b-wmap-bf16-current.json`. O histórico Q4_K_M está preservado separadamente e não entra nesta comparação BF16.

A conversão temporária usou o conversor local em `.git/local-backups/llama_cpp_conv/convert_hf_to_gguf.py`, com `--outtype bf16 --no-mtp --split-max-size 20G`. Como havia pouco espaço em disco, os arquivos temporários foram distribuídos entre RAM e disco e removidos após os testes. Para reproduzir com arquivos persistentes, reserve mais de 111 GB de espaço e use o primeiro shard GGUF no comando

```bash
llama-bench -m qwen4-bf16-00001-of-00006.gguf \
  -p 10 -n 32 -r 1 -t 16 -ngl 99 -ncmoe 38 \
  -ot '.*ple.*=CPU' -fa on -o json
```

# Projeções reais do Qwen3 e leitura vetorizada

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


**Decisão.** Manter a multiplicação de referência do PyTorch para uso exato. A variante vetorizada é experimental. A meta de acelerar a geração em 10% continua aberta.

## Origem da divergência

Capturei a entrada e a saída BF16 de cada uma das 252 projeções do Qwen3-4B na primeira passagem após o prompt, em quatro sequências. As camadas passaram pela RTX 4070 uma de cada vez. Cada projeção recebeu sua ativação original, evitando que o erro de uma camada contaminasse o diagnóstico da seguinte.

- A repetição de `F.linear` reproduziu todas as saídas capturadas.
- Com os pesos BF16 originais, `native_mv` seguido da conversão para BF16 divergiu em 501 das 4.423.680 palavras de saída. Houve pelo menos uma diferença em 153 das 252 projeções. As primeiras divergências apareceram na camada zero, em V nos dois primeiros prompts e em `up_proj` nos outros dois.
- Nas 21 projeções das camadas 0, 17 e 35, os pesos reconstruídos coincidiram integralmente com os originais. A saída FP32 do kernel fundido coincidiu com a de `native_mv`. Essas observações localizam a diferença no caminho aritmético da projeção. A ordem exata das reduções internas do PyTorch ainda precisa ser identificada.

## Tempos de uma projeção em microssegundos

O novo kernel lê oito palavras por thread, calcula os deslocamentos dos escapes por soma prefixada e escreve 16 bytes de uma vez. Ambos os modos WMap abaixo descompactam para uma matriz temporária e chamam a mesma operação `F.linear`.

| Projeção | BF16 original | WMap anterior | WMap vetorizado |
|---|---:|---:|---:|
| gate | 106,45 | 311,13 | 259,52 |
| up | 106,24 | 307,49 | 258,00 |
| down | 106,68 | 313,31 | 254,85 |
| **Soma das medianas** | **319,38** | **931,93** | **772,37** |

A soma caiu 17,12% frente ao WMap anterior. Ainda custa 2,42 vezes o tempo BF16. Foram 5 aquecimentos dos grafos e 30 rodadas com ordem alternada, 8 repetições por rodada, 3 camadas diferentes por grafo. Os pesos já estavam na GPU. O tempo exclui transferências e o restante do modelo. A validação cobriu as sete projeções em cada camada, com os quatro vetores reais. A cronometragem usou o primeiro vetor de cada projeção. As matrizes menores podem se beneficiar do cache.

## Teste do modelo completo de 0,6B

As 196 projeções vetorizadas preservaram os hashes de logits do prompt e de oito posições verificadas por sequência, além de todos os 256 IDs gerados nos quatro prompts da referência anterior. Com 2.048 tokens de entrada, os três ensaios adicionais produziram os mesmos IDs da referência longa. Mediana de 67,61 tokens/s em 255 passos posteriores ao primeiro token. Houve um aquecimento. Os 90,80 tokens/s nativos vêm de uma execução anterior, sem pareamento. O teste curto serve para triagem.

**Próxima decisão.** Investigar a ordem de redução em pesos brutos, começando pelas ativações divergentes da camada zero. Exigir igualdade com `F.linear` antes de testar uma nova multiplicação fundida. Evitar gastar mais tempo apenas na descompactação separada, que ainda escreve e relê a matriz. O 4B integralmente residente e a medição pareada continuam pendentes.

[Resumo](probe-summary.json) · [Comparação por projeção](probe-4b.json) · [Amostras de tempo](probe-speed-4b.json)

## Reprodução

Com os checkpoints e ambientes do README, a partir da raiz do projeto, usar os comandos abaixo. A última linha também usa a referência original salva em `data/benchmarks/cuda-full/native.json`.

```bash
export PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv-cuda/bin/python -m wmap.probe data/Qwen3-4B data/artifacts/qwen3-4b-wmap --capture
.venv-cuda/bin/python -m wmap.probe data/Qwen3-4B data/artifacts/qwen3-4b-wmap
.venv-cuda/bin/python -m wmap.probe_speed data/artifacts/qwen3-4b-wmap
mkdir -p data/benchmarks/vector
.venv-cuda/bin/python -m wmap.dense_cuda data/Qwen3-0.6B data/artifacts/qwen3-0.6b-bundle.wmap --worker vector --tokens 256 --warmups 1 --repeats 3 --lengths 2048 --workdir data/benchmarks/vector
.venv/bin/python scripts/summarize_probe.py
```

# Etapa 3 — resultados da projeção CUDA

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


O protótipo fundido reconstrói pesos BF16 na GPU e acumula em FP32. As três disposições testadas restauraram os pesos integralmente. Os resultados fundidos foram idênticos bit a bit ao kernel nativo com a mesma ordem de soma nos casos reais testados.

A aprovação de velocidade permanece pendente. Nas projeções pequenas, a reconstrução custou mais tempo. Na fatia de 64 MiB da cabeça de saída, a variante de três bits ficou próxima da velocidade nativa.

## Medições

A tabela apresenta a mediana das medianas de três execuções com CUDA Graphs, em microssegundos. Cada execução usa 30 rodadas de 16 operações por grafo.

| Matriz | BF16 nativo | Fundido 3 bits | Fundido 4 bits | Planos de 3 bits | cuBLAS |
|---|---:|---:|---:|---:|---:|
| MLP gate, 3072 × 1024 | 5,70 | 12,48 | 12,32 | 15,81 | 7,42 |
| Atenção q, 2048 × 1024 | 4,35 | 9,13 | 8,63 | 12,03 | 7,10 |
| Cabeça, 32768 × 1024 | 143,94 | 139,81 | 229,31 | 253,08 | 142,14 |

Na cabeça, a mediana das razões pareadas do fundido de três bits contra o nativo ficou entre 1,027× e 1,028× nas três execuções. A placa estava compartilhada com outros processos. Os resultados incluem reutilização de pesos no cache. As duas projeções menores cabem no cache L2. A cabeça é uma fatia do tensor real.

## Memória

O pool CUDA independente registrou os seguintes bytes vivos, incluindo entrada e saída.

| Matriz | Nativo | Fundido 3 bits | Redução |
|---|---:|---:|---:|
| MLP gate | 6.305.792 | 4.476.928 | 29,00% |
| Cabeça parcial | 67.241.984 | 47.691.264 | 29,08% |

O pool exclui contexto CUDA, módulos e outros processos. O executor fundido medido mantém a representação compacta e os índices de escapes. A medição global de memória da placa variou com a atividade externa.

## Fidelidade

O kernel BF16 nativo e os kernels fundidos usam a mesma sequência de operações FMA e redução por warp. Os testes CUDA também restauraram todos os 65.536 padrões BF16 individuais e verificaram blocos sem escapes.

A cuBLAS pode usar uma ordem de redução diferente. Foram observadas diferenças em bits nas saídas FP32 da cuBLAS. A equivalência com o executor de referência do modelo permanece pendente.

## Decisão

Manter o codec de três bits como candidato. As variantes de quatro bits e de planos não ofereceram ganho consistente. Investigar vetorização das leituras e organização dos grupos antes de integrar o modelo completo. A etapa exige comparação reproduzível com o executor nativo e igualdade na aritmética de referência.

Os relatórios brutos estão em `cuda-graphs-layouts.json`, `cuda-graphs-repeat2.json`, `cuda-graphs-repeat3.json` e `cuda-memory.json`.

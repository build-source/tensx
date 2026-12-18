# Análise CUDA densa

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


Modelo `data/Qwen3-0.6B`.

## Fidelidade

- unpack: aprovada nos casos medidos
- hybrid: não comprovada

## Desempenho

| Modo | Entrada | Ganho decode | IC 95% | Δ TTFT | Δ p95 | Economia pico |
|---|---:|---:|---|---:|---:|---:|
| unpack | 512 | 0.878× | 0.838–0.891 | -2.7% | 7.5% | 19.0% |
| unpack | 2048 | 0.733× | 0.724–0.764 | 1.7% | 24.9% | 11.6% |
| hybrid | 512 | 0.912× | 0.872–0.927 | -1.9% | 0.3% | 19.0% |
| hybrid | 2048 | 0.759× | 0.750–0.792 | 1.8% | 16.3% | 11.6% |

## Limites

- Processos separados sem alternância entre modos.
- GPU compartilhada e contexto CUDA excluído do pico combinado.
- Prefill híbrido usa descompactação temporária.
- A aprovação do Qwen3-4B requer medição própria.

O intervalo usa bootstrap independente das amostras de cada processo. A aprovação integral exige também tamanho do pacote e VRAM residente dos pesos.

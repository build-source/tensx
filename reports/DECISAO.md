# Decisão inicial

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


A codificação de expoentes com três bits é a candidata prioritária para a etapa 2. Os resultados são estimativas amostrais e ainda não incluem a estrutura final do contêiner.

| Método | Qwen3-0.6B | Qwen3-30B-A3B |
|---|---:|---:|
| Expoentes de 3 bits | 29,62% | 29,24% |
| Expoentes de 4 bits | 24,98% | 24,96% |
| Intervalos com passos | 24,21% | 23,49% |
| Intervalos com passo zero | 21,87% | 21,20% |
| XOR por coluna | 0,24% | 0,80% |
| Dicionários de blocos | 0% | 0% |

Os percentuais representam redução projetada em relação aos bytes nativos dos tensores. Nos dicionários, a política de retorno ao nativo elimina a expansão estimada. Os métodos de dicionário testados usam até 16 padrões por tabela.

Nos especialistas amostrados, a economia estimada com expoentes de três bits foi de 29,33% em down, 29,10% em gate e 29,25% em up. Nenhum bloco idêntico de 16 ou 256 palavras foi encontrado entre os conjuntos amostrados de especialistas da mesma camada e projeção. Isso não estabelece ausência em todo o modelo.

O codec de expoentes restaurou integralmente uma matriz de projeção real com SHA-256 idêntico. Os testes unitários cobrem os 65.536 padrões BF16 individuais, blocos aleatórios e correções esparsas. A referência CPU repetiu logits e geração nos três casos registrados.

Antes de avançar à GPU, validar o codec em todos os tensores, cobrar os custos finais de índice e alinhamento e testar integridade e restauração do arquivo original. A decodificação de expoentes pode exigir acessos irregulares aos escapes. Medir esse custo na etapa 3. Nenhuma conclusão de velocidade ou VRAM foi obtida.

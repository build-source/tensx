# Etapa 4 — estado da validação

> Relatório histórico de pesquisa. Para os resultados atuais, consulte o [benchmark de lançamento](BENCHMARK_WMAP_2_5_0.md) e o [guia de uso](../docs/GUIA_DE_USO.md).


A validação inicial de fidelidade foi concluída em CPU para os modelos de 0,6B e 4B. Os pesos foram restaurados dos pacotes WMap e carregados pelo Transformers em BF16.

No Qwen3-0.6B, seis casos cobriram português, código, matemática, JSON e entradas de 512 e 2.048 tokens. No Qwen3-4B, dois casos curtos verificaram logits completos e geração determinística. Todos os hashes de logits e os IDs gerados coincidiram.

O Qwen3-4B foi compilado em três shards WMap. O tamanho total foi de 5.680.125.378 bytes frente a 8.060.908.199 bytes originais, incluindo recursos. A restauração conferiu os hashes de todos os arquivos.

## Pendências

A inferência medida usa pesos restaurados integralmente. A execução fundida dentro do modelo ainda precisa ser integrada e comparada à aritmética do executor de referência. A validação curta do 4B precisa ser ampliada aos contextos e cargas do protocolo.

A VRAM livre observada era de aproximadamente 3 GiB. A execução integral do 4B em BF16 na GPU depende de capacidade disponível suficiente. A comparação de desempenho requer medições pareadas com o mesmo orçamento e a mesma carga.

Os tempos de uma passagem registrados nos relatórios CPU são diagnósticos. A aprovação simultânea de velocidade, VRAM e fidelidade continua pendente.

## Resultados CUDA

O modelo 0,6B executou integralmente na RTX 4070 em três modos. O benchmark usou 5 aquecimentos e 30 medições por cenário, com 256 tokens gerados e entradas de 512 e 2.048 tokens.

- A memória residente alocada caiu de 1.192.114.688 para 938.611.200 bytes, uma redução de 21,27%. A medição soma alocações vivas do PyTorch e do pool CuPy e exclui o contexto CUDA.
- A descompactação seguida de operação PyTorch preservou os logits e tokens nos quatro prompts e nos passos de decodificação testados.
- O kernel fundido alterou os logits nos quatro prompts durante a decodificação e alterou tokens no caso de código.
- Em 2.048 tokens de entrada, a geração nativa atingiu 90,80 tokens/s, a descompactação 66,54 e o modo híbrido 68,93. A economia do pico combinado foi de 11,6%.
- O experimento adicional de CUDA Graphs com cache estático preservou os logits do caminho exato. Sua razão de velocidade foi 0,684× para a descompactação frente ao nativo. Esse ensaio mede um slot fixo e exclui os custos de lançamento Python.

Os processos foram medidos separadamente em uma GPU compartilhada. O protocolo não alternou os modos entre rodadas. A aprovação simultânea de fidelidade, memória e velocidade permanece pendente.

Relatórios em [dense-cuda-full.json](dense-cuda-full.json), [decisao-dense-cuda.md](decisao-dense-cuda.md), [cuda-resident.json](cuda-resident.json) e [static-decode.json](static-decode.json).

## Qwen3-4B

A execução integral na GPU exigiria aproximadamente 8,04 GB de pesos nativos ou 5,95 GB no protótipo compacto. Havia aproximadamente 3,08 GB livres na verificação. Cache KV e temporários exigiriam espaço adicional.

Um diagnóstico com streaming por camada executou o modelo completo na GPU com pesos transferidos da RAM. Em quatro passos, a descompactação preservou os hashes de logits e os tokens. O kernel fundido preservou os tokens desse exemplo, mas apresentou diferenças nos três passos de decodificação.

O streaming serve como diagnóstico funcional. A comparação principal com os pesos integralmente residentes continua pendente por capacidade de VRAM.

Relatórios em [cuda-capacity-4b.json](cuda-capacity-4b.json) e [cuda-4b-stream-decision.json](cuda-4b-stream-decision.json).

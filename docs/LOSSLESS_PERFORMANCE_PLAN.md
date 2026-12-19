# Plano de desempenho do TensX sem perdas

## Objetivo

Preservar todos os bits dos pesos originais, sem quantização. Executar diretamente a representação TensX na GPU, evitando expandir o modelo inteiro. A mesma qualidade deve ser demonstrada com testes de pesos e de inferência.

## Ponto de partida

O TensX v1 usa quadros WXE1 para tensores BF16 quando há economia. O caminho de geração já possui kernels que interpretam os pesos compactados durante o cálculo. Na pré-carga de sequências maiores, o caminho existente pode expandir uma matriz em memória temporária antes do cuBLAS. Esse é o primeiro ponto a medir e otimizar.

## Etapas

1. Medir TensX v1 e o modelo BF16 original na mesma GPU, com os mesmos tokens, contexto e precisão. Separar tempo de carregamento, prefill e geração. Registrar tokens/s, latência e pico de VRAM.
2. Criar um kernel de prefill em blocos que interprete WXE1 em registradores ou memória compartilhada e use Tensor Cores BF16. Manter o caminho atual como referência e alternativa para formatos não atendidos.
3. Medir a geração por token. Ajustar acesso coalescido, tamanho dos blocos e lançamentos de kernels conforme o perfil da GPU. Avaliar CUDA Graphs para sequências de operações repetidas.
4. Para modelos MoE, medir roteamento e movimentação dos especialistas. Carregar apenas os especialistas necessários quando isso melhorar o tempo e a memória.
5. Validar cada alteração com restauração bit a bit, comparação de logits e geração determinística. Medir qualidade em um conjunto fixo de tarefas. Diferenças numéricas de acumulação exigem tolerâncias explícitas e investigação.

## Critério de decisão

Comparar geração e prefill separadamente em vários comprimentos e tamanhos de lote, após aquecimento e com repetições. Promover uma otimização somente quando o ganho for reproduzível e os testes de qualidade passarem. A redução de tamanho depende dos pesos. Ganhos de velocidade dependem da GPU, dos kernels e da carga.

## Implementação experimental de geração MoE

O caminho de um token pode agrupar as projeções dos oito especialistas, aplicar SwiGLU e combinar as saídas na GPU. A soma agrupada segue a ordem dos IDs dos especialistas para não depender da residência no cache. Os pesos continuam WXE1/BF16. O caminho de referência permanece ativo por padrão.

- `TENSX_MOE_FUSED=1` habilita o caminho agrupado.
- `TENSX_MOE_GRAPH=1` captura as operações agrupadas em um CUDA Graph reutilizável. Requer o caminho agrupado.
- `TENSX_MOE_CACHE=1` habilita a política experimental de frequência com envelhecimento no cache DMA. Sem a opção, a política continua LRU.

Quando todos os especialistas de uma camada estão na VRAM, a GPU seleciona os descritores sem leitura dos IDs pela CPU. Com especialistas na RAM, a CPU ainda recebe os IDs para administrar as transferências. O grafo cobre as operações agrupadas e usa buffers estáveis.

## Verificação

Execute o teste CUDA com as bibliotecas CUDA disponíveis.

```bash
cargo test --manifest-path engine/Cargo.toml -p tensx-cuda --test moe_group -- --ignored
```

Para medir a geração completa, use o mesmo pacote, prompt e orçamento de cache em todos os modos.

```bash
python3 scripts/bench_moe_decode.py data/artifacts/qwen4-35b-a3b-tensx --output /tmp/moe-bench.json
```

O teste compara IDs gerados e tokens/s. Para uma decisão de produção, repita com vários prompts, contextos e tamanhos de cache. Diferenças de arredondamento podem alterar a geração e exigem investigação.

A tabela de sigmoide BF16 reproduz o cálculo f32 usado pela referência na CPU. Os uploads assíncronos de slices Rust usam memória pinned com eventos CUDA para manter a origem válida até a cópia terminar. O teste de integração cobre reutilização dos buffers e replay do grafo.

A opção `--require-match` do benchmark retorna erro se algum resultado divergir dos IDs da primeira execução de referência. Compare também as próprias repetições da referência antes de interpretar o resultado.

### Diagnóstico

`TENSX_MOE_VERIFY=1`, junto de `TENSX_MOE_FUSED=1`, compara cada camada agrupada com a execução sequencial sobre as mesmas entradas. Esse modo sincroniza a GPU e serve apenas para diagnóstico.

`TENSX_QWEN4_SERIAL_PREFILL=1` processa o prompt token a token para investigar diferenças de pré-carga. A opção aumenta o tempo até o primeiro token.

Foram adicionadas barreiras nos kernels DeltaNet, roteador MoE e atenção QSA para impedir a reutilização prematura de memória compartilhada. Os testes CUDA cobrem repetibilidade do DeltaNet e seleção dos especialistas.

## Medições locais

A RTX 4070 foi testada com Qwen4-35B-A3B em duas repetições por modo. Os arquivos em `reports/moe_decode/` registram os IDs e as taxas de cada execução.

| Cache | Referência | Agrupado | Grafo | Grafo + frequência |
| --- | ---: | ---: | ---: | ---: |
| 64 slots, 10 tokens | 4,82 tok/s | 4,92 tok/s | 4,94 tok/s | 4,99 tok/s |
| 1.050 slots, 32 tokens | 5,32 tok/s | — | 5,25 tok/s | 5,17 tok/s |

Os IDs coincidiram nas execuções registradas. Os ganhos foram pequenos e variaram com o orçamento de cache. Os modos experimentais permanecem desligados por padrão. A avaliação ainda precisa cobrir mais prompts, contextos e uma comparação de qualidade com o modelo original.

## Prioridades após a comparação BF16 com llama.cpp

Na RTX 4070, o Qwen4 MoE mediu 8,80 tok/s no TensX e 15,30 tok/s no melhor teste llama.cpp BF16 observado. A comparação é inicial, com 32 tokens, contextos de entrada e offload diferentes. Para atingir 15,30 tok/s a partir de 8,80, o TensX precisa de cerca de 74% de aumento na taxa de geração. Consulte `reports/quick_original_comparison/` para as condições.

1. Instrumentar cada camada com eventos CUDA e relógio da CPU. Separar roteamento, espera pela GPU, busca no cache, cópia PCIe, PLE e kernels densos. Registrar os bytes transferidos e a taxa de acerto. Usar as medições para escolher o primeiro alvo.
2. Reduzir as sincronizações do roteador MoE. O caminho atual ainda sincroniza com a CPU quando a camada tem especialistas fora da VRAM. Avaliar uma tabela de residência na GPU e transferência assíncrona com buffers reutilizados. Medir o custo de faltas e preservar a seleção exata dos especialistas.
3. Melhorar a residência dos especialistas dentro do orçamento real de VRAM. Comparar LRU, frequência e pré-busca de especialistas frequentes. A pré-busca deve permitir faltas sem alterar o resultado.
4. Agrupar operações e reduzir lançamentos no caminho de geração. Os experimentos existentes com kernels agrupados e CUDA Graph tiveram ganho pequeno ou variável. Medir cada mudança junto com o custo de seleção e transferência.
5. Investigar o acesso ao PLE e os kernels densos WXE1 após a medição inicial. Evitar reconstrução integral dos pesos. Para prefill, testar operações em blocos com Tensor Cores quando a precisão puder ser preservada.

Comparar cada mudança com o TensX anterior e com llama.cpp BF16, registrando contexto, offload e memória. Repetir após aquecimento e validar logits e respostas determinísticas. Manter as opções experimentais desligadas por padrão até confirmar ganhos reproduzíveis.

## Resultado inicial do pré-aquecimento

O teste Qwen4 BF16 com `--prewarm` alcançou 26,57 tok/s na geração de 32 tokens, com 1.050 slots de cache na GPU. Os IDs gerados coincidiram com a referência TensX nesse prompt. O resultado llama.cpp BF16 salvo foi 15,30 tok/s. A comparação ainda tem diferenças de offload e de contexto.

O pré-aquecimento preparou 10.496 especialistas em RAM e levou cerca de 70 segundos. O tempo total do processo foi 79,6 segundos. A geração medida exclui esse custo. O caminho sem pré-aquecimento ficou perto de 9 tok/s no mesmo prompt. Os arquivos estão em `reports/moe_decode/qwen4-prewarm.json` e `qwen4-lru-routing-ab.json`.

O índice LRU experimental ficou praticamente empatado com a varredura. O caminho agrupado teve os IDs corrigidos para respeitar a ordem de acumulação da referência em lote. No A/B posterior, os IDs coincidiram, mas a geração agrupada ficou mais lenta neste teste. Por isso essas opções continuam experimentais.

Para avaliar o pré-aquecimento em produção, repetir a geração no mesmo processo e registrar o tempo de preparação, RAM, prefill e geração. A referência BF16 está em `reports/baselines/llama_cpp/`.

## Implementação e validação atual

O cache de especialistas agora pode usar slabs pinned de 32 slots, reduzindo a quantidade de alocações CUDA durante a preparação. Cada slot é escrito uma vez e permanece válido enquanto o cache existir. O caminho alternativo individual continua disponível se a alocação do slab falhar.

A geração de um token passou a acumular os especialistas em ordem crescente de ID, independentemente dos hits de cache. Isso evita variações de arredondamento BF16 entre repetições. O caminho agrupado experimental usa a mesma ordem.

Na RTX 4070, o benchmark Qwen4 BF16 com 10 tokens de entrada, 32 de saída, um aquecimento e três repetições mediu

| Configuração | Geração mediana | Preparação |
|---|---:|---:|
| TensX com aquecimento normal | 26,65 tok/s | Sem pré-aquecimento integral |
| TensX com `--prewarm` | 27,41 tok/s | 16,42 s |
| llama.cpp BF16 salvo | 15,30 tok/s | Offload diferente |

O TensX com pré-aquecimento ficou cerca de 79% acima da referência nessa medição. As repetições TensX produziram os mesmos IDs e os dois modos coincidiram nesse prompt. A referência llama.cpp usa geração sem prompt e apenas uma repetição. Os resultados não comprovam equivalência de qualidade entre motores.

O pré-aquecimento integral preparou 10.496 especialistas em RAM pinned. Seu consumo pode chegar a dezenas de GiB. O tempo de preparação fica fora da taxa de geração. O benchmark repetido sem `--prewarm` também aquece o cache durante o primeiro passe.

Para reproduzir, com CUDA configurado

```bash
engine/target/release/tensx bench data/artifacts/qwen4-35b-a3b-tensx \
  --length 10 --tokens 32 --warmups 1 --repeats 3 \
  --expert-cache 1050 --prewarm \
  --output reports/moe_decode/qwen4-bench-local.json
```

Os resultados estão em `reports/moe_decode/qwen4-stable-repeated.json` e `qwen4-stable-prewarm.json`. O cache de prefixos pode afetar a medição de prefill entre repetições. Para avaliar qualidade, ainda é necessário comparar logits e respostas com o modelo original em vários prompts.

O teste adicional `qwen4-stable-routing-ab.json` confirmou os mesmos 32 IDs nos modos de referência, agrupado e pinned para o prompt testado. O MTP com `spec-k=1` divergiu no quinto token e ficou mais lento nessa execução. Mantenha `spec-k=0` para a comparação validada. A equivalência do MTP exige investigação adicional.

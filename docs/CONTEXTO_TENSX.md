# TensX · resumo histórico de pesquisa

Para o estado atual do produto, consulte o [README](../README.md), o [guia de uso](GUIA_DE_USO.md) e o [benchmark de lançamento](../reports/BENCHMARK_WMAP_2_5_0.md). As etapas abaixo preservam o histórico experimental.

**Etapa 4 aberta.** Preservar BF16, pesos, logits, cache KV e IDs de tokens bit a bit. O [plano original](../TensX_Plano_de_Arquitetura.md) exige simultaneamente pelo menos 20% de economia no pacote e nos pesos residentes, 15% no pico de VRAM, 10% a mais em tokens/s e até 5% de regressão no tempo até o primeiro token e na latência p95.

## O que já sabemos

- O [Qwen3-4B](../reports/dense-4b-validation.json) passou de 8,06 GB para 5,68 GB em disco (−29,53%). A restauração conferiu todos os hashes.
- No [0,6B na RTX 4070](../reports/dense-cuda-full.json), com 2.048 tokens de entrada e 256 gerados, o BF16 atingiu 90,80 tokens/s. O modo exato `unpack` atingiu 66,54, com [21,27% menos memória residente](../reports/cuda-resident.json) e 11,6% menos pico de alocações. O modo `hybrid` atingiu 68,93 e falhou em fidelidade. Os logits divergiram no primeiro passo após o prompt nos quatro casos. Em código, o primeiro token diferente foi o 178º.
- Se a referência se mantiver, a meta do 0,6B é **99,88 tokens/s**. O modo exato precisa cair de 15,03 para 10,01 ms por passo. A referência variou 12,4% entre os cinco primeiros e os cinco últimos ensaios. Os modos rodaram em sequência na GPU compartilhada. Os resultados servem para diagnóstico.
- No [4B por camada](../reports/cuda-4b-stream-decision.json), o modo exato preservou os logits nos quatro passos e transferiu 28,77% menos bytes. A [última verificação](../reports/cuda-capacity-4b.json) indicou 3,08 GB livres. Somente os pesos nativos exigem cerca de 8,04 GB. Não houve autorização para interromper o `llama-server`.

## Próximo experimento

1. **Isolar a divergência.** Capturar ativações reais do 4B por camada. Comparar a saída BF16 de `F.linear`, `native_mv` e `fused_mv` com a mesma entrada. Se o kernel com pesos brutos já divergir, corrigir a ordem de acumulação e arredondamento antes de mudar a compressão. Manter `unpack` como controle exato.
2. **Concentrar a otimização nas matrizes grandes.** As 108 projeções MLP do 4B somam 66,86% dos bytes de pesos. Testar `gate`, `up` e `down` isoladamente com camadas alternadas para reduzir o efeito de cache. Medir tempo de reconstrução, multiplicação, tráfego e esperas. Testar leitura vetorizada dos códigos e reconstrução em registradores. Só avançar com saída idêntica e redução de tempo reproduzível frente a `F.linear`.
3. **Escolher a representação por matriz.** No 4B, manter K e V nativas evita 72 reconstruções por token e ainda projeta 24,64% de economia residente. Manter Q, K e V nativas evita 108 e projeta 21,94%. São estimativas dos manifestos, sem cache e temporários. Medir o tempo ganho por byte adicional. No 0,6B a margem residente é de apenas 14,38 MiB.
4. **Validar a decisão.** Verificar os logits dos 255 passos após o primeiro token com entradas fixas e os 256 IDs em geração livre. Incluir código e texto pouco repetitivo. Medir 30 pares alternados após 5 aquecimentos, com as mesmas otimizações nos dois lados. Separar picos do prompt e da geração. Se as projeções não economizarem pelo menos 9,09% do tempo total nativo, elas sozinhas não atingirão +10% em tokens/s.

Com pouca VRAM, testar em paralelo na preparação dos dados o agrupamento das cópias por camada e a antecipação da próxima camada em dois buffers, também no BF16. Medir a GPU sem concorrência entre ensaios. Registrar esse cenário de transferência separadamente do 4B residente.

**Ambiente.** Usar `.venv-cuda/bin/python` com `PYTHONPATH=src`. Ver [integração](../src/tensx/torch_cuda.py), [kernels](../src/tensx/cuda/projection.cu), [medição](../src/tensx/dense_cuda.py) e [comandos](../README.md). Usar agentes para análises independentes e testes de CPU.

## Atualização da etapa 4

O [diagnóstico das projeções](../reports/DIAGNOSTICO_PROJECOES.md) encontrou divergências mesmo com os pesos originais em 153 projeções do 4B. O novo modo experimental `vector` preservou a fidelidade na triagem e reduziu em 17,12% a soma dos tempos medianos de três projeções MLP frente ao TensX anterior. O BF16 segue mais rápido. A prioridade é reproduzir a aritmética de `F.linear` na camada zero antes de fundir a multiplicação.

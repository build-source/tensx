# WMap Studio 2.5.0 — benchmark de lançamento

## Qwen4 35B A3B em BF16

Hardware local com RTX 4070 de 12 GiB, 125 GiB de RAM e i9-13900KS. Os pesos foram compilados sem quantização.

| Medição | Resultado |
|---|---:|
| Checkpoint original | 105,84 GiB |
| Bundle WMap | 74,30 GiB |
| Redução em disco | 29,80% |
| WMap, serviço com pré-aquecimento, três prompts | 23,52–25,59 tokens/s |
| WMap 2.5.0, benchmark de 32 tokens com pré-aquecimento | 26,74 tokens/s |
| llama.cpp BF16, referência com 38 camadas MoE na CPU | 15,30 tokens/s |
| llama.cpp BF16, referência com 40 camadas MoE na CPU | 9,93 tokens/s |

O teste do serviço usa três prompts curtos, geração greedy de 16 tokens e duas repetições. O pré-aquecimento fixa especialistas em RAM e pode consumir dezenas de GiB. O serviço iniciou em 22,06 s. O benchmark de 32 tokens preparou o cache em 17,55 s, fora da taxa de decodificação.

O benchmark WMap de 32 tokens usou 10 tokens de entrada, um aquecimento e três repetições. O llama-bench iniciou a geração sem prompt, com uma repetição e offload diferente. As taxas são referências locais e não sustentam uma conclusão de ganho controlado entre motores.

## Integridade e testes

- Os 33 shards originais e os 7 recursos locais foram conferidos por SHA-256. O tokenizer utiliza o recurso de compatibilidade local.
- A restauração lógica do bundle foi verificada contra os hashes de origem.
- Os 17 controles de execução e integridade passaram. Os testes Rust e CUDA também passaram.
- A geração greedy foi repetível nos prompts testados. Equivalência numérica geral e qualidade em uma suíte ampla exigem avaliação adicional.
- Na comparação BF16 com llama.cpp, 3 de 4 respostas curtas foram idênticas. A quarta divergiu no final e manteve o resultado correto do cálculo. A conclusão sobre a capital foi igualmente inadequada nos dois motores. O teste não garante equivalência geral.

## Dados e reprodução

- [Validação do serviço](release_candidate/qwen4-rc.json)
- [Verificação da origem](release_candidate/qwen4-source.json)
- [Comparação de respostas](release_candidate/qwen4-quality.json)
- [Benchmark WMap 2.5.0 aquecido](moe_decode/qwen4-2.5.0-prewarm.json)
- [Referências llama.cpp](baselines/llama_cpp/README.md)
- [Procedimento de validação](../docs/RELEASE_CANDIDATE.md)

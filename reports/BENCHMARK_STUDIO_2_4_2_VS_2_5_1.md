# WMap Studio 2.4.2 e 2.5.1

Comparação local em 18/12/2026 com o modelo instalado Qwen4-35B-A3B WMap, RTX 4070 e os mesmos parâmetros de serviço. As versões foram executadas sequencialmente. O teste usa a API de chat, temperatura zero e limites de 96 tokens, ou 64 no seguimento. Cada linha representa uma execução.

| Caso | 2.4.2 tok/s | 2.5.1 corrigido tok/s | Primeiro token 2.4.2 | Primeiro token 2.5.1 |
|---|---:|---:|---:|---:|
| Normal | 27,63 | 26,26 | 1.459 ms | 1.636 ms |
| Repetido | 27,71 | 27,76 | 179 ms | 187 ms |
| Thinking | 21,19 | 20,69 | 1.367 ms | 1.356 ms |
| Seguimento | 26,68 | 26,45 | 925 ms | 964 ms |

A versão 2.5.1 anterior às correções registrou 25,39 tok/s no caso normal e 27,14 tok/s na repetição. A diferença entre as versões corrigida e 2.4.2 é pequena neste ensaio. Uma execução por caso não permite concluir uma vantagem consistente.

Nos dois testes Thinking, os 96 tokens foram consumidos no raciocínio antes de surgir a resposta final. O contador da API inclui os tokens de raciocínio. Em um teste pela interface com outro prompt, o modo normal gerou 183 tokens e Thinking gerou 258. A duração depende do prompt e do cache.

O ensaio da API não inclui a preparação da conversa pela interface. Na interface foram observados tempos maiores até o primeiro token, inclusive 18,6 s em uma consulta com imagem e documento. A latência de ponta a ponta ainda merece acompanhamento.

## Reprodução

Com o serviço de cada versão ativo e o mesmo modelo carregado, execute `python3 tests/studio_inference_compare.py --url http://127.0.0.1:11434 --label VERSAO`. O script registra tempo até o primeiro token, duração, tokens, taxa de geração e uso de cache. Para uma conclusão estatística, repita os ensaios alternando a ordem das versões.

# Contexto e roteamento de chat

O servidor prepara o contexto de `/api/chat` e `/v1/chat/completions` antes de aplicar o template oficial da família do modelo. O Studio e `tensx chat` usam esse mesmo caminho. `tensx run` e `/api/generate` continuam disponíveis para prompts brutos.

## Contexto do agente

O limite `max_seq` do servidor inclui instruções, ferramentas, histórico e resposta. Quando a API informa que o prompt excedeu esse limite, o agente tenta reduzir os esquemas e selecionar ferramentas relevantes. Se necessário, omite turnos anteriores e limita saídas de ferramentas na cópia enviada ao modelo. O histórico armazenado permanece intacto. Se a tarefa ainda não couber, o agente informa como reduzir o contexto ou ajustar o servidor.

O indicador do Studio estima os tokens das mensagens visíveis e usa o limite informado por `/health` quando disponível. As instruções e ferramentas também consomem espaço.

No `/api/chat` com streaming, a resposta NDJSON começa enquanto o modelo aguarda a vez ou é preparado. Eventos com `stage` e `heartbeat` indicam atividade sem acrescentar texto à resposta. Após o início do stream, falhas de preparação ou geração são enviadas como eventos `error` com `done: true`. Clientes devem verificar esse campo e considerar uma conexão encerrada sem `done` como incompleta. Com `stream: false`, os erros continuam usando o status HTTP correspondente.

## Data e hora

O relógio é consultado a cada pedido. O contexto inclui data, dia da semana, hora local e período do dia quando a pergunta parece depender de tempo ou é uma saudação curta. O histórico salvo não recebe esse relógio novo. Prefixos temporais antigos do Studio são removidos ao preparar o pedido.

O Studio informa o deslocamento de fuso do navegador. Sem essa informação, o servidor usa seu fuso local. Clientes podem desativar o relógio com `"tensx_context":{"clock":false}` ou informar `"tensx_context":{"timezone_offset_minutes":-180}`. O valor aceito vai de -840 a 840 minutos a leste de UTC. O relógio do servidor precisa estar sincronizado.

## Localização regional

Quando o usuário autoriza a localização, perguntas regionais recebem uma referência geográfica próxima calculada localmente. A referência é aproximada e não confirma limites municipais. Consulte [Referência geográfica local](GEOGRAPHIC_REFERENCE.md) para a origem dos dados e as limitações.

## Seleção de modelo

Com `model: "auto"`, o servidor considera a tarefa, o histórico e os recursos necessários. O raciocínio automático em tarefas complexas é opcional. Para habilitá-lo, adicione `"quality_thinking": true` ao `auto-routing.json` na pasta de modelos. Por padrão, essa opção fica desativada. `think: true` e `think: false` são escolhas explícitas na API Ollama. Na API OpenAI, use `enable_thinking` ou `reasoning_effort`. Um checkpoint com raciocínio obrigatório continua usando seu template oficial.

O seletor usa heurísticas e tamanho do pacote como aproximação de custo. Para definir preferências, configure `auto-routing.json` na pasta de modelos conforme [modelos extensíveis](EXTENSIBLE_MODELS.md). O resultado ainda depende dos modelos instalados.

## CLI

```bash
tensx chat --url http://127.0.0.1:19473 --model auto --prompt "Que dia é hoje?"
printf '%s\n' 'Explique memória RAM' | tensx chat --url http://127.0.0.1:19473 --no-think
tensx chat --url http://127.0.0.1:19473 --prompt "Oi" --json
```

Sem `--prompt`, o comando lê stdin até EOF. `--json` imprime os eventos NDJSON. Use `TENSX_API_KEY` no ambiente se o servidor exigir autenticação. URLs remotas exigem HTTPS.

## Avaliação

```bash
python3 scripts/benchmark_harness.py --url http://127.0.0.1:19473 \
  --model ministral-3-3b-instruct --repeats 2 --output /tmp/harness.json
```

O teste compara relógio desligado e ligado no servidor com harness v1, registrando respostas, verificações heurísticas, tokens, TTFT e tempo total. `--tools` acrescenta uma chamada de ferramenta para modelos compatíveis. `--think` solicita raciocínio para comparar com outra execução sem essa opção. `--simulate-legacy` compara aproximações dos prompts antigo e novo em servidores anteriores. Essa simulação não substitui um teste integrado do servidor novo.

Os resultados são específicos ao modelo, aos prompts e ao limite de tokens. Para avaliar qualidade geral, amplie a suíte e revise as respostas manualmente.

## Resultados locais

Na RTX 4070, a suíte integrada comparou o relógio desligado e ligado.

| Modelo | Sem relógio | Com relógio | Relatório |
| --- | --- | --- | --- |
| Ministral 3B Instruct | 4/8 | 8/8 | [Resultados](../reports/release_candidate/harness-ministral3-integrated.json) |
| Qwen4 35B A3B | 3/5 | 5/5 | [Resultados](../reports/release_candidate/harness-qwen4-integrated.json) |

O Qwen incluiu uma chamada de ferramenta. As verificações cobrem saudação, data, cálculo e histórico. Os relatórios incluem respostas, tokens e latências. A amostra é pequena e não estabelece ganho geral de qualidade ou velocidade. O relatório do Ministral foi reavaliado com critérios de saudação mais estritos.

A [comparação aproximada com o prompt do Studio anterior](../reports/release_candidate/harness-ministral3-simulation.json) foi executada no servidor 3.0.1. Ela simula os prompts e não substitui uma comparação entre versões completas.

## Avaliação ampliada

`scripts/evaluate_harness.py` compara respostas de duas versões com os mesmos parâmetros. A suíte cobre tempo, cálculo, lógica, JSON, extração, formato, resumo, código, histórico, prioridade de instruções e ferramentas. A avaliação de código interpreta uma pequena expressão aritmética permitida, sem executar código gerado pelo modelo.

```bash
python3 scripts/evaluate_harness.py capture --url http://127.0.0.1:19474 \
  --model modelo --label candidato --repeats 2 --output /tmp/candidato.json
python3 scripts/evaluate_harness.py compare /tmp/original.json /tmp/candidato.json
```

Use o mesmo checkpoint, hardware, limite de tokens e parâmetros nas duas versões. `TENSX_API_KEY` fornece a chave de um servidor autenticado. `--cases json,extracao --structured` solicita o modo JSON. `--reasoning-suite` seleciona problemas adicionais de raciocínio. Para comparar thinking, capture a mesma suíte com e sem `--think` e use `compare --compare-thinking`.

`scripts/smoke_harness.py` verifica autenticação, erros de entrada, chat Ollama e OpenAI, streaming, JSON e CLI em servidor local autenticado. Execute com `TENSX_API_KEY` definido e `--binary` apontando para o executável correspondente.

### Modo JSON

Em `/api/chat`, `"format":"json"` solicita JSON e valida a sintaxe da resposta. Um único bloco Markdown contendo apenas JSON é desembrulhado antes da validação. Se o modelo gerar conteúdo inválido, o endpoint retorna erro 422 no modo não streaming ou um evento de erro no streaming. O conteúdo JSON é enviado após validação. O raciocínio pode continuar chegando durante a geração. O endpoint rejeita schemas JSON e a combinação de `format=json` com ferramentas. A validação cobre sintaxe, sem garantir os valores ou o cumprimento de um schema.

### Limites da avaliação

As verificações são automáticas e específicas aos prompts. Elas não substituem revisão humana de respostas abertas, testes com documentos reais e avaliação de segurança contínua. O resultado de um modelo não se aplica automaticamente aos demais. Os relatórios pareados ficam em [reports/harness-evaluation](../reports/harness-evaluation/README.md).

## Integrações do agente

O agente CLI usa as regras de projeto e os hooks `pre_tool`, `post_tool` e `on_stop` compartilhados com o Studio. Um hook `pre_tool` com falha bloqueia a ferramenta. O limite de passos retorna erro quando a tarefa não foi concluída.

Para testar a integração da CLI com um modelo HTTP controlado, MCP stdio e Chrome local, compile o binário e execute

```bash
TENSX_TEST_BINARY="$PWD/engine/target/release/tensx" \
TENSX_TEST_CHROME=/usr/bin/google-chrome PYTHONPATH=src \
.venv/bin/python -m unittest discover -s tests -p test_agent_harness_integration.py -v
```

Os testes com modelo real usam `scripts/smoke_agent_harness.py` para a CLI e `scripts/smoke_studio_agent.py` para o agente Studio em ambiente temporário. O segundo inicia um servidor local próprio e exige memória disponível para o modelo. Consulte `--help` para os argumentos. Os testes reais podem levar alguns minutos.

Subagentes do Studio respeitam os hooks de ferramentas e a política de aprovação. Como não têm uma aprovação interativa própria, ações que exigiriam confirmação são bloqueadas e podem ser encaminhadas ao agente principal. O limite de passos sinaliza erro quando a tarefa permanece incompleta. O teste `smoke_studio_agent.py --subagent` verifica delegação e bloqueio de escrita no modo `ask`.


## Validação do contexto e das ferramentas

Em 19/12/2026, a validação local usou o Qwen ativo com limite de 2.048 tokens. O Chat foi verificado com streaming, raciocínio, histórico sem mensagem de sistema e pesquisa web. No Agente, a solicitação de criar um programa Python passou com escrita em diretório temporário. Também foram exercitados cálculo, leitura, edição, busca de código, terminal, pesquisa web e uma sequência combinada.

A consulta repetida da mesma URL chegou a exceder o contexto. O runtime agora reduz saídas antigas e reutiliza a consulta repetida, solicitando uma resposta final. A repetição com o modelo real terminou em 136 s. Esse tempo não é uma medida comparativa de desempenho.

A suíte Rust do projeto passou com 123 testes e 3 ignorados por padrão. Uma cópia temporária passou com 128 testes, incluindo cinco testes adicionais e o ciclo multiagente com inferência simulada. O tokenizer real do Qwen mediu 2.656 tokens no prompt inicial e 858 no primeiro nível de redução. A delegação real ao subagente também concluiu um pedido simples com o Qwen ativo. O teste de delegação real foi executado na cópia temporária. A suíte JavaScript passou com 33 testes. A integração isolada passou com Chrome e MCP stdio reais e inferência simulada. Uma matriz separada na CLI passou com 100 pares ordenados de dez ferramentas locais. A matriz não cobre todas as combinações de navegador e MCP. Os testes reais de cada modelo e das demais integrações continuam necessários antes de uma release.

# Contexto e roteamento de chat

O servidor prepara o contexto de `/api/chat` e `/v1/chat/completions` antes de aplicar o template oficial da família do modelo. O Studio e `tensx chat` usam esse mesmo caminho. `tensx run` e `/api/generate` continuam disponíveis para prompts brutos.

## Data e hora

O relógio é consultado a cada pedido. O contexto inclui data, dia da semana, hora local e período do dia quando a pergunta parece depender de tempo ou é uma saudação curta. O histórico salvo não recebe esse relógio novo. Prefixos temporais antigos do Studio são removidos ao preparar o pedido.

O Studio informa o deslocamento de fuso do navegador. Sem essa informação, o servidor usa seu fuso local. Clientes podem desativar o relógio com `"tensx_context":{"clock":false}` ou informar `"tensx_context":{"timezone_offset_minutes":-180}`. O valor aceito vai de -840 a 840 minutos a leste de UTC. O relógio do servidor precisa estar sincronizado.

## Seleção de modelo

Com `model: "auto"`, o servidor considera a tarefa, o histórico e os recursos necessários. Se a tarefa for classificada como complexa e houver modelo compatível, o servidor pode habilitar raciocínio. `think: true` e `think: false` são escolhas explícitas na API Ollama. Na API OpenAI, use `enable_thinking` ou `reasoning_effort`. Um checkpoint com raciocínio obrigatório continua usando seu template oficial.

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

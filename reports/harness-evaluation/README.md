# Avaliação do harness

Execuções locais em RTX 4070, Linux, BF16, sequência máxima 2048 para a comparação ampla. Os modelos e os hashes dos manifestos estão em [checkpoints.json](checkpoints.json). Os hashes identificam os manifestos, cujos campos incluem hashes dos arquivos. As revisões de origem não estavam registradas nos manifestos.

## Comparação ampla

A versão instalada 3.0.1 foi comparada ao primeiro candidato com harness, usando o mesmo pacote, temperatura 0, seed 42 e limite de 96 tokens. Os hashes dos executáveis estão em [binaries.sha256](binaries.sha256). O nome da API foi `harness-eval` nos dois lados.

| Modelo | Instalado | Candidato | Observações |
| --- | --- | --- | --- |
| Ministral 3B Instruct | 24/40 | 28/40 | 20 casos, duas repetições. Dois erros de ferramentas em cada versão, pois o executor Ministral daquela versão ainda não suportava chamadas de ferramentas. |
| Qwen4 35B A3B | 15/20 | 18/20 | 20 casos, uma repetição. |

[Ministral](ministral-3-3b-instruct-comparison.json) · [Qwen](qwen4-35b-a3b-comparison.json)

A suíte verifica tempo, cálculo, lógica, JSON, extração, formato, resumo, código, histórico, instruções e ferramentas. Não houve regressões nos critérios dessa amostra. Os ganhos mais consistentes foram em tempo e saudação. JSON sem modo estruturado e outros erros permaneceram. O comparativo entre executáveis não isola cada mudança. Os resultados de latência incluem carregamento e cache conforme ocorreram durante a execução, e uma compilação concorrente durante parte do teste Ministral. Evite inferir ganho geral de velocidade.

O ensaio ampliado do Ministral 8B foi interrompido durante a versão instalada por causa da execução híbrida lenta. Não há comparação concluída para 8B ou 14B.

## Ajustes e validações

- O modo explícito `format=json` no chat Ollama passou a validar a sintaxe, removendo um único bloco Markdown quando necessário. A comparação direcionada teve 0/4 na versão instalada e 4/4 no candidato para duas solicitações repetidas. [Resultados](ministral-structured-comparison.json). O modo não valida schemas nem garante o conteúdo semântico.
- A verificação inicial de JSON rejeitou blocos Markdown e produziu erros. [Falhas anteriores](ministral-structured-before-normalization.json). A verificação de contrato também exigia indevidamente ausência de campos extras. A versão atual verifica sintaxe e o campo solicitado, conforme o contrato do endpoint.
- No Qwen, thinking desligado e ligado acertaram 4/5 questões cada. Foram 23 e 292 tokens, com medianas de 2,40 s e 4,36 s. [Comparação](qwen-reasoning-comparison.json). Por isso, thinking automático em tarefas complexas passou a ser opt-in por `quality_thinking`. A amostra não permite concluir que thinking nunca ajuda.
- [API e roteamento automático](auto-smoke-final.json) passaram 15/15 no Ministral, incluindo seleção com thinking explícito e com a preferência automática habilitada. [API e CLI do Qwen](qwen-smoke-integrated.json) passaram 12/12.
- [Agente Studio com Qwen real](qwen-studio-agent-smoke.json) passou 8/8, incluindo aprovação, hooks, checkpoint e descoberta de skills. A descoberta não comprova a aplicação de uma skill.
- [Subagente Studio com Qwen real](qwen-subagent-smoke.json) passou 7/7. A delegação autorizada leu o arquivo e tentou escrever. A política bloqueou a escrita no modo `ask`, preservando o arquivo.
- [Agente CLI com Qwen real](qwen-agent-smoke.json) passou 5/5. O ciclo leu, gravou e releu um arquivo temporário, com hooks de encerramento. A execução levou cerca de 99 s.
- Os testes de integração da CLI usam um modelo HTTP controlado, MCP stdio real e Chrome CDP headless isolado. Cobrem aprovação negada, hook bloqueante, regras do projeto, checkpoint, limite de passos e navegação/captura local.

Os hashes dos executáveis intermediários estão nos arquivos `binary-*.sha256`. Os testes de comparação ampla e thinking precedem os últimos ajustes de hooks da CLI. `binary-integrated.sha256` identifica o executável dos testes integrados de CLI e Studio anteriores à correção de subagentes. `binary-subagent.sha256` identifica o executável do teste final de subagentes.

## Verificação final

- Rust `tensx-cli` 112/112 testes aprovados. A compilação sem interface gráfica também passou.
- Python 56 testes executados, com 12 ignorados por dependências do ambiente. JavaScript 21/21 aprovados.
- A verificação `cargo fmt --check` já falhava na revisão de origem, com divergências de formatação em toda a árvore. A árvore atual também falha nessa verificação. `git diff --check` passou.
- Um teste inicial herdou a configuração de acesso remoto e foi interrompido. As execuções seguintes usaram configurações isoladas e listeners locais. Não foi feita auditoria de acessos durante o intervalo inicial. O serviço existente foi reiniciado e respondeu ao endpoint de saúde.

## Limites

Os critérios são estreitos e automáticos. Não cobrem qualidade geral, toda a superfície de ferramentas, todas as arquiteturas, uso prolongado ou todas as condições de rede. Os resultados históricos acima antecedem o adaptador nativo de ferramentas do Ministral. O teste com Chrome usa uma página local. A descoberta de skills e os testes unitários de checkpoints, hooks e compactação ajudam a verificar componentes, mas não substituem avaliação humana e testes reais de carga.

## Adaptador nativo Ministral

O Ministral 3B Instruct BF16 foi testado em CUDA com o novo adaptador. As APIs OpenAI e Ollama passaram 4/4 verificações de chamada e retorno, incluindo streaming. [Resultado](ministral-native-tools-smoke.json). A suíte Rust passou 115/115.

Os agentes conseguiram ler e escrever usando as ferramentas. A tarefa de soma permaneceu incompleta ou incorreta. A CLI passou 3/5 e atingiu o limite de passos. O Studio passou 7/8 e gravou `e e` em vez de `42`. Isso limita a confiança em tarefas autônomas com esse checkpoint. [CLI](ministral-native-cli-agent.json) · [Studio](ministral-native-studio-agent.json).

# TensX 3.0.7

## Correções

- Corrige a disputa pela porta no reinício do servidor após atualização no Linux.
- Prioriza ferramentas solicitadas, inclusive leitura do navegador e descoberta MCP, quando o agente reduz o contexto.
- Corrige a apresentação das respostas do agente e a persistência de conversas fixadas ou favoritas antes da primeira mensagem.
- Prepara automaticamente os modelos em volumes configurados e melhora a seleção inicial de modelos instalados.

## Validação

A suíte automatizada passou nas 11 áreas. O agente 8B navegou, leu uma página
e consultou dois servidores MCP externos reais. O teste de estabilidade executou
42 solicitações em cerca de cinco minutos sem erros.

Três respostas do Ministral 3B coincidiram com a referência BF16 no mesmo GPU.
A amostra é pequena e não comprova equivalência geral de qualidade ou desempenho.

Consulte o [roteiro e as limitações](TEST_PLAN.md) e o
[resumo de validação](../reports/tensx-extended-validation-2026-12-20.json).
A execução em Windows nativo e a montagem de um disco físico inicialmente
desmontado ainda precisam de validação.

# TensX 3.0.8

## Melhorias

- Seleção automática de Skills por tarefa, com prioridade para correspondências locais e comandos explícitos.
- Roteamento semântico opcional com validação de permissões, cache, limite de espera e retorno à seleção local em caso de falha.
- Grupos de ferramentas sob demanda no agente, com descoberta adicional pelo runtime.
- Classificação local aprimorada para escolha do nível de modelo.

## Validação

As 11 suítes automatizadas passaram, incluindo testes de Studio, contratos e combinações de navegador e MCP. Em 15 pedidos sintéticos, a seleção local acertou os conjuntos de Skills em 14 casos e os níveis em 15. As regras foram ajustadas com esses casos e os números não representam uma avaliação independente.

O seletor semântico bruto com Ministral 3 8B teve 14 respostas válidas em 15, com mediana de 7,25 s. A medição não inclui troca de modelo nem a resposta final. A validação ponta a ponta em tarefas inéditas permanece pendente. Windows nativo não foi validado nesta entrega.

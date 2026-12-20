# TensX 3.0.5

## Correções

- Valida argumentos de ferramentas com o esquema JSON antes da execução.
- Vincula evidências de execução às respostas do agente e limita correções sem repetir ações.
- Trata respostas encerradas por limite de tokens no Studio e oferece nova tentativa para raciocínio sem resposta final.
- Ajusta o histórico e as opções do chat no Studio.

## Validação

- Suíte Rust e testes do Studio e da CLI.
- Matriz de 100 pares ordenados de ferramentas de navegador e MCP locais.
- Inferência com Qwen3-0.6B e Qwen3-4B BF16 na RTX 4070, com servidores MCP externos por stdio e HTTP via adaptador.
- O comportamento de seleção de ferramentas ainda depende do modelo. HTTP MCP nativo e OAuth público não foram validados.

## Distribuição

Pacotes Linux x86_64 Studio e Headless com SHA-256. Os pesos dos modelos não foram alterados.

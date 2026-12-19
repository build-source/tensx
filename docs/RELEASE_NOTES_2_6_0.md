# TensX 2.6.0

Release dos perfis Headless e Studio.

## Novidades

- Instalação Headless com componente Studio opcional.
- CLI administrativa, serviço por usuário e servidor MCP stdio.
- Descoberta offline com `tensx capabilities --json`, `tensx admin describe NOME` e `tensx admin openapi`.
- Referência para agentes em `AGENTS.md`, `llms.txt` e `docs/COMMAND_REFERENCE.md`.
- Instalação, atualização e rollback por perfil.
- Escuta fora de loopback exige uma chave de API forte.
- Ajuste do tamanho da pilha do executável Windows para builds de desenvolvimento.
- Geração local dos pacotes Studio e Headless.

## Validação e limitações

Os testes automatizados cobrem os perfis, CLI, MCP, autenticação e rollback. A inferência real e o desempenho na GPU precisam de validação no hardware de destino. O console móvel administrativo e permissões granulares continuam planejados. A validação de perfis Windows passou no CI. Os binários Windows publicados foram compilados com GNU e requerem validação de execução nativa.

# WMap 2.6.0-rc.1

Candidato de lançamento dos perfis Headless e Studio.

## Novidades

- Instalação Headless com componente Studio opcional.
- CLI administrativa, serviço por usuário e servidor MCP stdio.
- Descoberta offline com `wmap capabilities --json`, `wmap admin describe NOME` e `wmap admin openapi`.
- Referência para agentes em `AGENTS.md`, `llms.txt` e `docs/COMMAND_REFERENCE.md`.
- Instalação, atualização e rollback por perfil.
- Escuta fora de loopback exige uma chave de API forte.

## Validação e limitações

Os testes automatizados cobrem os perfis, CLI, MCP, autenticação e rollback. A inferência real e o desempenho na GPU precisam de validação no hardware de destino. O console móvel administrativo e permissões granulares continuam planejados. O Windows é validado pela rotina de CI de perfis quando a release é construída.

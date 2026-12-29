# TensX 3.0.18

## Agente local com chamadas programáticas e execução isolada

- Adiciona `execute_program` com JavaScript em QuickJS para encadear ferramentas e `batch` para leituras independentes em paralelo. As chamadas passam pelas permissões e pela auditoria do agente.
- Isola comandos do agente com Bubblewrap no Linux e AppContainer no Windows. No Windows, o shell isolado usa CMD. Consulte o guia para configurar o acesso às ferramentas locais.
- Permite aplicar patches, consultar servidores LSP configurados e retomar sessões locais pelo CLI e pelo Studio.
- Preserva worktrees com alterações para revisão e permite enviar comentários de revisão ao agente pelo Studio.
- Adiciona uma adaptação parcial da Responses API com streaming e continuidade por identificador de resposta.
- Inclui um script de comparação de tarefas com e sem chamadas programáticas.

Consulte [Agente local](AGENTE_LOCAL.md) para configuração, limites e detalhes de segurança.

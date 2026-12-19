# Validação dos perfis Headless e Studio

## Ambiente e resultados

Linux x86_64, Rust estável, SQLite embutido. Os testes de integração usaram diretórios e portas temporários, sem alterar o serviço instalado.

| Verificação | Resultado |
| --- | --- |
| `cargo test --locked --workspace` | 92 testes passaram, 5 testes CUDA ignorados |
| `cargo test --locked -p wmap-cli --no-default-features` | 84 testes passaram |
| Builds Linux `--release` com e sem Studio | Ambos concluídos |
| Testes isolados com binários release | 4 passaram |
| Cobertura do catálogo CLI sobre rotas HTTP do Studio | 1 teste passou |
| Testes JavaScript de sincronização e atualização | 12 passaram |
| Sintaxe Bash e JavaScript, JSON, TOML e YAML | Válidos |

Os testes isolados verificaram instalação dos perfis, exportação e instalação posterior do componente, remoção, rollback nos dois sentidos, autenticação, APIs Ollama e OpenAI com catálogo vazio, MCP, terminal PTY e reinicialização em primeiro plano. O ciclo de gerenciamento systemd foi verificado com um substituto de `systemctl`. O streaming de cliente foi verificado com um servidor HTTP de teste.

## Limitações

A GPU estava ocupada pelo serviço existente. Não foi carregada uma segunda cópia do modelo. A qualidade e o desempenho de inferência com os novos binários precisam ser medidos em uma janela de GPU disponível. Os pesos não foram alterados.

O instalador PowerShell e o serviço agendado precisam de execução em Windows. Há uma rotina de CI para os perfis Windows e Linux. A criação de um serviço systemd real também precisa ser validada no ambiente de destino.

O console administrativo móvel e as permissões granulares por dispositivo permanecem planejados em [MOBILE_CONSOLE_PLAN.md](../docs/MOBILE_CONSOLE_PLAN.md).

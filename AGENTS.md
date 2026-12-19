# TensX para agentes

O TensX oferece inferência Rust/CUDA, CLI, APIs Ollama/OpenAI e administração por MCP. A referência principal está em [docs/COMMAND_REFERENCE.md](docs/COMMAND_REFERENCE.md).

Para descobrir a versão instalada, execute `tensx capabilities --json`. Consulte `tensx admin describe NOME` antes de chamar `tensx admin call NOME --input -`. O JSON de entrada usa `path`, `query` e `body`. A lista completa está em `tensx admin list`.

Verifique o servidor com `tensx admin call health`. Para MCP stdio, use `tensx mcp serve`. Consulte [docs/HEADLESS_STUDIO.md](docs/HEADLESS_STUDIO.md) para instalação e integração.

Peça autorização para operações destrutivas, execução de comandos e mudanças de acesso remoto. Não exponha chaves de API, tokens ou conteúdo privado. Passe a chave do cliente pela variável `TENSX_API_KEY`.

Ao alterar rotas ou tipos de entrada, execute `python3 scripts/generate_command_reference.py` e confira com `--check`. Os handlers HTTP e o parser CLI são as fontes de comportamento.

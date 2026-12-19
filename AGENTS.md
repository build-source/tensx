# WMap para agentes

O WMap oferece inferência Rust/CUDA, CLI, APIs Ollama/OpenAI e administração por MCP. A referência principal está em [docs/COMMAND_REFERENCE.md](docs/COMMAND_REFERENCE.md).

Para descobrir a versão instalada, execute `wmap capabilities --json`. Consulte `wmap admin describe NOME` antes de chamar `wmap admin call NOME --input -`. O JSON de entrada usa `path`, `query` e `body`. A lista completa está em `wmap admin list`.

Verifique o servidor com `wmap admin call health`. Para MCP stdio, use `wmap mcp serve`. Consulte [docs/HEADLESS_STUDIO.md](docs/HEADLESS_STUDIO.md) para instalação e integração.

Peça autorização para operações destrutivas, execução de comandos e mudanças de acesso remoto. Não exponha chaves de API, tokens ou conteúdo privado. Passe a chave do cliente pela variável `WMAP_API_KEY`.

Ao alterar rotas ou tipos de entrada, execute `python3 scripts/generate_command_reference.py` e confira com `--check`. Os handlers HTTP e o parser CLI são as fontes de comportamento.

# Referência de comandos WMap

Este é o ponto de partida para pessoas e agentes que operam o WMap. O produto oferece CLI, administração HTTP, APIs de inferência e MCP. Os comandos abaixo funcionam sem abrir o Studio.

## Descoberta da versão instalada

```bash
wmap --help
wmap capabilities --json
wmap admin list
wmap admin describe web_search
wmap admin openapi
wmap service --help
```

`capabilities` retorna JSON com a árvore da CLI, argumentos, valores padrão e o catálogo de 125 operações administrativas e de inferência. A consulta é local e não exige servidor em execução. `admin describe` mostra método, caminho e schema de entrada de uma operação. A ajuda de cada comando mostra suas opções completas, por exemplo `wmap serve --help`.

A referência versionada está na [CLI completa](reference/CLI.md), em [operações administrativas](reference/ADMIN_OPERATIONS.md) e [schemas JSON](reference/admin-operations.json) e [OpenAPI 3.1](reference/openapi.json). A árvore da CLI vem diretamente do parser do executável. O catálogo de schemas é gerado a partir dos tipos Rust e validado nos testes. Restrições adicionais dos handlers HTTP podem se aplicar.

## Fluxo para um agente

1. Verifique `wmap --version` e consulte `wmap capabilities --json`.
2. Consulte `wmap admin describe NOME` antes de construir uma chamada.
3. Verifique `wmap admin call health` e `wmap admin call ollama_tags`.
4. Use `--input -` para passar JSON por stdin. Leia stdout e o código de saída.
5. Solicite autorização do usuário antes de ações destrutivas, execução de comandos, mudanças de acesso remoto ou envio de dados a serviços externos.

A especificação OpenAPI contém apenas a descrição dos contratos. O servidor escuta em loopback por padrão. Para acesso fora de loopback, defina uma chave forte em `WMAP_API_KEY` e use HTTPS por um proxy confiável. A API administrativa concede acesso amplo a quem possui a chave.

Não inclua chaves em logs ou argumentos compartilhados. Para autenticação, forneça `WMAP_API_KEY` no ambiente do cliente. O servidor pode estar em outra porta usando `--url`. O cliente administrativo aceita HTTP em loopback e HTTPS para outros hosts.

## Exemplos de operação

### Iniciar e consultar

```bash
wmap serve --headless --models-dir /caminho/modelos
wmap admin call health
wmap admin call ollama_tags
wmap admin call openai_models
```

Execute o servidor em outro terminal ou use `wmap service` para gerenciamento em segundo plano. Veja [instalação e serviço](HEADLESS_STUDIO.md).

### Conversar com o modelo

```bash
printf '%s\\n' '{"body":{"messages":[{"role":"user","content":"Olá"}],"stream":true}}' |
  wmap admin call ollama_chat --input -
```

A saída é o NDJSON retornado pela API Ollama. Para uma resposta JSON única, use `"stream":false` no corpo. `openai_chat` usa o contrato de `/v1/chat/completions`.

### Pesquisar na web

```bash
wmap admin describe web_search
wmap admin call web_search --input '{"body":{"query":"previsão do tempo em São Paulo hoje","limit":3}}'
```

Essa operação consulta serviços externos e requer acesso à internet no servidor.

### Usar o terminal pelo agente

```bash
wmap agent --approval ask --cwd /caminho/projeto
```

O agente CLI e o Studio oferecem a ferramenta nativa `run_command`. Ela executa no Bash em Linux e no PowerShell em Windows, com diretório de trabalho, stdout, stderr, código de saída e timeout de até 300 segundos. O servidor de inferência precisa estar disponível e o modelo precisa emitir chamadas de ferramentas.

No modo `ask`, o agente pede aprovação para comandos. O modo `workspace` permite comandos classificados como seguros no projeto. O modo `full` permite execução ampla sem pedir aprovação e deve ser usado com cuidado. O processo herda as permissões do usuário do sistema. Instalar Git ou outro programa depende do gerenciador de pacotes, da rede e das permissões do sistema operacional. A ferramenta não concede privilégios administrativos.

O MCP expõe consultas por padrão. Para um terminal interativo remoto, `pty_create` cria uma sessão e `wmap admin terminal ID` conecta pelo WebSocket. Autorizar `pty_create` permite abrir um shell com as permissões do servidor. Restrinja essa operação a clientes confiáveis e encerre a sessão com `pty_kill` quando terminar.

### Consultar um recurso

```bash
wmap admin call list_conversations --input '{"query":{"limit":10}}'
wmap admin call get_conversation --input '{"path":{"id":"ID_DA_CONVERSA"}}'
```

`path` contém os identificadores do caminho, `query` contém parâmetros de URL e `body` contém o objeto enviado ao servidor. Operações que alteram dados podem exigir campos adicionais. Consulte o schema antes de executá-las.

### Gerenciar componentes e serviço

```bash
wmap component list
wmap component install studio --source studio.html
wmap component remove studio
wmap service show
wmap service status
wmap service logs --lines 50
```

### Conectar uma IA por MCP

```bash
wmap mcp serve
wmap mcp serve --no-default-tools --allow health --allow ollama_tags
```

O servidor MCP descobre ferramentas autorizadas por `tools/list` e executa por `tools/call`. A IDE inicia o processo stdio. Configure o servidor WMap HTTP antes. Exemplos de integração em [VS Code](integrations/vscode-mcp.json), [Codex](integrations/codex-mcp.toml) e [guia dos perfis](HEADLESS_STUDIO.md). Para Antigravity e outras ferramentas compatíveis com MCP stdio, use o executável `wmap` com os argumentos `mcp` e `serve` no formato aceito pela IDE.

Por padrão, o MCP expõe uma seleção de consultas. Use `--allow NOME` para autorizar operações adicionais. Revise permissões e aprovações da IDE, principalmente para ferramentas de execução, arquivos e acesso remoto.

## Códigos de saída

A CLI retorna 0 em sucesso, 1 em erro operacional e 2 em erro de argumentos. `admin call` encaminha o corpo HTTP para stdout inclusive em falhas. O MCP reserva stdout para JSON-RPC. Use stderr e o código de saída para diagnóstico.

## Manutenção da referência

```bash
python3 scripts/generate_command_reference.py
python3 scripts/generate_command_reference.py --check
python3 scripts/generate_cli_reference.py --binary ./engine/target/debug/wmap
python3 scripts/generate_cli_reference.py --binary ./engine/target/debug/wmap --check
```

A referência é incluída no executável. Após alterar handlers ou tipos Rust, regenere os arquivos e execute os testes de catálogo.

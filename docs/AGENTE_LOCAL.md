# Agente local do TensX

O CLI e o Studio usam o modelo configurado no servidor TensX. As ferramentas são executadas na máquina local.

## Chamadas programáticas

O agente pode chamar `execute_program` com um corpo JavaScript. O runtime QuickJS é criado para cada execução e não fornece acesso direto a arquivos, rede ou processos.

```javascript
const r = tool("read_file", {path: "Cargo.toml"});
if (!r.ok) return {error: r.output};
return {matches: r.output.split("\n").filter(l => l.includes("version"))};
```

`tool(nome, argumentos)` é síncrona e devolve `{ok, output}`. A saída é uma string. O programa pode usar condições e laços. As ferramentas disponíveis dependem da sessão e incluem arquivos, cálculo, patch, comandos e MCP quando habilitados. Cada chamada passa pelas aprovações, hooks e auditoria normais. Chamadas recursivas ao runtime são bloqueadas.

Para leituras independentes, use `batch([{name:"read_file",args:{path:"a.txt"}},{name:"read_file",args:{path:"b.txt"}}])`. O resultado mantém a ordem da lista. Leituras locais autorizadas executam em paralelo no CLI e no Studio. Caminhos que exigem confirmação seguem o fluxo sequencial.

Os limites são 32 KiB de código, 32 chamadas, 32 MiB de memória JavaScript, 64 KiB por resultado e 120 segundos por programa. Uma ferramenta já iniciada pode terminar depois de um cancelamento ou do limite do programa. Comandos de shell têm seu próprio timeout. Chamadas feitas com `tool` são sequenciais. Cada lote aceita até 8 leituras.

## Comandos isolados

No Linux, `run_command` exige Bubblewrap em `/usr/bin/bwrap` por padrão. A rede é isolada, o workspace é gravável e os diretórios de sistema montados são somente leitura. O ambiente do processo é reduzido. Toolchains Rust locais são montadas somente para leitura quando disponíveis. Dependências ausentes podem exigir preparação prévia do ambiente.

No Windows, `run_command` usa um AppContainer por comando, sem capacidades de rede solicitadas, e um Job Object para encerrar processos descendentes. O TensX concede ao SID temporário acesso ao workspace por ACL e tenta removê-lo ao terminar. A alteração de ACL pode levar tempo em árvores grandes. Diretórios protegidos por ACLs próprias podem continuar inacessíveis. Uma interrupção abrupta do TensX pode deixar um perfil ou uma permissão temporária para limpeza manual.

O shell do Windows é o CMD do sistema. O PowerShell pode falhar na inicialização dentro de AppContainer. Ferramentas instaladas no perfil do usuário podem não estar acessíveis ao AppContainer. O ambiente do processo é reduzido e não recebe chaves de API do processo pai.

Para disponibilizar ferramentas locais no Windows, configure `TENSX_SANDBOX_READ_PATHS` com diretórios separados por ponto e vírgula. O TensX concede leitura e execução ao SID temporário e inclui no PATH apenas entradas do host contidas nesses diretórios. Exemplo no PowerShell

```powershell
$env:TENSX_SANDBOX_READ_PATHS = "$HOME\.cargo\bin;$HOME\.rustup"
```

Quando o diretório Rustup está autorizado, `RUSTUP_HOME` é repassado. O cache Cargo usa `.tensx-cargo` no workspace. O isolamento não disponibiliza rede para baixar dependências. A concessão recursiva de ACL pode ser demorada e requer permissão para alterar a ACL dos diretórios escolhidos.

O modo padrão é `TENSX_COMMAND_SANDBOX=required`. Se o isolamento não estiver disponível, a execução falha. Em plataformas sem isolamento implementado, configure `TENSX_COMMAND_SANDBOX=off` somente se aceitar executar comandos sem esse isolamento. A opção também existe no Linux. Configure a variável no processo do CLI ou do servidor antes de iniciá-lo.

O isolamento se aplica aos comandos do agente e à verificação do Goal Mode. Hooks, servidores MCP, LSP configurado, terminal interativo e outras integrações têm seus próprios processos e permissões.

## Patches e revisão

`apply_patch` aceita diffs unificados de texto no workspace e valida o patch com Git antes de aplicá-lo. O Studio permite comentar linhas e blocos em `/review-ui` e enviar o comentário ao agente.

Subagentes com `workspace_mode=worktree` usam um worktree Git. Se a criação falhar, a execução é recusada. Worktrees do Swarm com alterações são preservados para revisão. A integração das alterações ao branch principal continua sendo uma operação explícita do usuário.

## Sessões

O CLI grava snapshots em `agent-sessions` ao lado de `studio.db` no diretório de dados do TensX. O caminho é exibido ao iniciar.

```bash
tensx agent --cwd /caminho/do/projeto --resume /caminho/da/sessao.json
```

No Studio, use **Retomar tarefa** após interrupção ou erro. A API também aceita `POST /api/studio/agent/resume/{run_id}` com `prompt` e `approval_mode` opcionais. A retomada usa novas aprovações e o mesmo workspace. Chamadas sem resultado registrado são marcadas como desconhecidas e não são repetidas automaticamente.

Os snapshots podem conter código e dados sensíveis. No Unix, novos arquivos são criados com permissão 0600. A exclusão dos arquivos pode ser feita pelo proprietário quando não forem mais necessários. O limite por snapshot é 16 MiB.

## LSP

Configure os servidores disponíveis antes de iniciar o TensX. Por exemplo

```bash
export TENSX_LSP_SERVERS='{"rs":{"command":"rust-analyzer"},"py":{"command":"pyright-langserver","args":["--stdio"]}}'
```

A ferramenta `lsp_query` oferece definição, referências, hover, símbolos e diagnósticos por solicitação LSP. Linha e coluna são baseadas em zero e a coluna usa UTF-16. Diagnósticos por solicitação dependem do suporte do servidor. A ferramenta pede aprovação para iniciar o processo configurado.

## Responses API

`POST /v1/responses` adapta entradas de texto, mensagens, imagens e ferramentas de função ao motor de chat. Há streaming SSE, `previous_response_id`, recuperação e exclusão por `GET` e `DELETE /v1/responses/{id}`.

O armazenamento de respostas é limitado a 32 entradas em memória, com até 4 MiB de histórico por entrada. Reiniciar o servidor apaga esse armazenamento. Use `store:false` para não guardar uma resposta. A API implementa um subconjunto da Responses API. Recursos hospedados e paridade completa com clientes Codex externos ainda exigem validação específica.

## Verificação

```bash
cd engine
cargo test -p tensx-cli --locked
cd ..
TENSX_TEST_BINARY="$PWD/engine/target/debug/tensx" \
  python3 -m unittest discover -s tests -p test_agent_harness_integration.py -v
```

## Comparação por modelo

A suíte abaixo executa três tarefas pequenas com e sem a ferramenta programática. Os testes de código rodam em Bubblewrap no Linux. O relatório registra sucesso, tempo e chamadas auditadas. A disponibilidade de PTC não obriga o modelo a usá-lo.

```bash
python3 scripts/benchmark_agent_programmatic.py \
  --binary engine/target/debug/tensx --model NOME_DO_MODELO --output /tmp/agent-bench.json
```

Essa amostra serve como verificação inicial. Avaliações de qualidade em repositórios reais exigem tarefas e testes adicionais.

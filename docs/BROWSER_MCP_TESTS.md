# Testes de navegador e MCP

A matriz local exercita as seis ferramentas de navegador e quatro rotas MCP
em todos os 100 pares ordenados, inclusive repetições. Usa Chrome/Chromium
via CDP, uma página HTTP local e dois servidores MCP stdio de teste.
Também verifica erros controlados e os quatro estados dos controles do Studio.
O teste do Studio usa uma resposta de modelo simulada.

## Executar

Em Linux, escolha um executável Chrome/Chromium instalado e use um diretório
temporário isolado. O exemplo abaixo não modifica a configuração do usuário.

```bash
test_root=$(mktemp -d)
export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}" RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
mkdir -p "$test_root"/{home,tmp}
mkdir -p "$test_root/tmp"/{config,data,cache}
cat > "$test_root/chrome-headless" <<'SH'
#!/bin/sh
exec "${TENSX_TEST_CHROME:?}" --headless=new --disable-gpu --disable-background-networking --disable-default-apps "$@"
SH
chmod +x "$test_root/chrome-headless"
export TENSX_TEST_CHROME="$(command -v google-chrome || command -v chromium)"
export TENSX_CHROME_BIN="$test_root/chrome-headless" TENSX_TEST_BROWSER_MCP=1
export HOME="$test_root/home" TMPDIR="$test_root/tmp"
export XDG_CONFIG_HOME="$test_root/tmp/config" XDG_DATA_HOME="$test_root/tmp/data" XDG_CACHE_HOME="$test_root/tmp/cache"
cargo test --locked --release --manifest-path engine/Cargo.toml -p tensx-cli --bin tensx browser_mcp_matrix_tests -- --ignored --nocapture --test-threads=1
```

Python 3 precisa estar no PATH. Para escolher outro interpretador, defina
`TENSX_TEST_PYTHON`. Os testes ignorados exigem Chrome e não fazem parte da
suíte padrão. Os arquivos temporários permanecem em `$test_root` para inspeção.

A matriz não cobre combinações arbitrariamente longas, serviços MCP externos
ou a qualidade de um modelo real.

## Resultado em 19 de dezembro de 2026

- 100 pares ordenados e 9 erros esperados passaram com Chrome e MCP locais.
- Os quatro estados dos controles do Studio passaram, incluindo catálogo e bloqueio de chamadas desativadas.
- A suíte Rust passou em 125 testes. Cinco estavam marcados como ignorados, dos quais os dois desta matriz foram executados separadamente.
- A integração da CLI passou em 6 testes e a suíte JavaScript relacionada passou em 8.

## Validação com inferência e servidores externos

Em 19 de dezembro de 2026, foi usado Qwen3-0.6B BF16 na RTX 4070. O pacote
TensX foi compilado do checkpoint local e a verificação SHA-256 passou.
Foram usados os servidores npm `@modelcontextprotocol/server-filesystem@2.5.0`
e `@modelcontextprotocol/server-memory@2.2.4` por stdio, instalados em pasta
temporária. O filesystem ficou restrito a arquivos de teste e o grafo de
memória ficou isolado nessa pasta.

- Os dois servidores inicializaram e listaram 18 e 9 ferramentas, respectivamente.
  Leituras e buscas passaram. A leitura fora da pasta permitida foi recusada.
- A CLI com o modelo real navegou, leu a página local e consultou ambos os
  servidores em uma tarefa. Uma execução separada com chamadas determinísticas
  confirmou os resultados recebidos pelo cliente TensX.
- Os quatro estados do Studio terminaram com inferência real. Houve chamadas
  inválidas ou recusadas. Em uma execução, o modelo afirmou que a leitura
  falhou apesar de as ferramentas terem retornado sucesso. A saída do modelo
  exige avaliação adicional para tarefas com ferramentas.
- A API OpenAI em streaming terminou com `[DONE]` e a API Ollama respondeu.
  Com thinking, 128 tokens encerraram por limite antes da resposta final.
  Com 512 e 1024 disponíveis, a geração terminou em 215 tokens.

Essa validação inicial cobriu servidores externos executados localmente por
stdio. A validação posterior abaixo inclui um modelo maior e HTTP via adaptador.

### Repetir uma consulta real

O exemplo pressupõe um checkpoint Qwen3-0.6B local e um binário TensX com CUDA.
Use um terminal dedicado. O servidor escuta apenas em loopback e os MCPs recebem
somente arquivos temporários.

```bash
(
set -e
test_dir=$(mktemp -d)
TENSX_BIN="$(command -v tensx)"
MODEL_SOURCE=/caminho/para/Qwen3-0.6B
npm install --prefix "$test_dir/npm" --ignore-scripts --no-audit --no-fund --save-exact \
  @modelcontextprotocol/server-filesystem@2.5.0 @modelcontextprotocol/server-memory@2.2.4
mkdir "$test_dir/files"
mkdir -p "$test_dir/home" "$test_dir/config" "$test_dir/data" "$test_dir/cache"
printf 'MCP_EXTERNAL_FIXTURE_42\n' > "$test_dir/files/marker.txt"
export test_dir
python3 - <<'PY'
import json, os, pathlib, shutil
root = pathlib.Path(os.environ["test_dir"])
packages = root / "npm/node_modules/@modelcontextprotocol"
servers = {
    "filesystem": {"command": shutil.which("node"), "args": [
        str(packages / "server-filesystem/dist/index.js"), str(root / "files")]},
    "memory": {"command": shutil.which("node"), "args": [
        str(packages / "server-memory/dist/index.js")],
        "env": {"MEMORY_FILE_PATH": str(root / "files/memory.json")}},
}
(root / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
PY
"$TENSX_BIN" compile "$MODEL_SOURCE" "$test_dir/model.tensx" --require-supported
export HOME="$test_dir/home" XDG_CONFIG_HOME="$test_dir/config"
export XDG_DATA_HOME="$test_dir/data" XDG_CACHE_HOME="$test_dir/cache"
unset TENSX_API_KEY OPENAI_API_KEY
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
"$TENSX_BIN" serve "$test_dir/model.tensx" --host 127.0.0.1 --port "$port" --max-seq 4096 \
  --db-path "$test_dir/studio.db" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 90); do
  kill -0 "$server_pid" 2>/dev/null || exit 1
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
test "$ready" = 1
kill -0 "$server_pid" 2>/dev/null
"$TENSX_BIN" agent --url "http://127.0.0.1:$port" --mcp-config "$test_dir/mcp.json" \
  --tools mcp__filesystem__read_text_file,mcp__memory__read_graph --approval ask \
  --no-think --prompt "Leia $test_dir/files/marker.txt e consulte o grafo de memória."
echo "Arquivos temporários em $test_dir"
)
```

Confira os resultados individuais das ferramentas e a resposta final. O
diretório temporário permanece disponível para inspeção.

## Correções e nova validação

- O cliente valida argumentos MCP contra o JSON Schema antes da chamada.
  Schemas inválidos ou referências externas indisponíveis bloqueiam a execução.
- Os resultados enviados ao agente identificam ferramenta e estado. Quando a
  resposta afirma explicitamente que uma leitura bem-sucedida falhou, o agente
  tenta uma correção sem repetir ferramentas. Se a contradição persistir, exibe
  os resultados das ferramentas.
- O Studio tenta novamente uma vez com até 4096 tokens quando apenas o
  raciocínio consumiu o orçamento. A CLI respeita `--max-tokens` e informa
  como aumentar o limite. As APIs respeitam o limite solicitado e informam
  `length` quando aplicável.
- Foram testados Qwen3-0.6B e Qwen3-4B BF16 na RTX 4070. A verificação SHA-256
  dos três shards do 4B passou. O 4B leu o arquivo de teste por MCP HTTP
  e respondeu com o marcador esperado.

O transporte HTTP foi validado com `supergateway@4.5.0` e `mcp-remote@0.19.0`, em
loopback. O cliente nativo do TensX continua usando stdio. Para um servidor
HTTP autorizado, configure o adaptador como um servidor stdio, por exemplo

```json
{
  "mcpServers": {
    "remoto": {
      "command": "node",
      "args": [
        "/caminho/para/mcp-remote/dist/proxy.js",
        "https://servidor.exemplo/mcp",
        "--transport",
        "http-only"
      ]
    }
  }
}
```

Instale e revise o adaptador antes de usar. Autenticação OAuth e serviços
HTTP públicos não foram validados. A validação reduz erros conhecidos de
ferramentas e respostas, mas modelos pequenos ainda podem produzir afirmações
incorretas fora dos padrões reconhecidos.

A nova suíte executou 127 testes Rust, 10 testes de integração da CLI e 8
testes JavaScript. A matriz optativa de navegador e MCP é executada separadamente.
No Studio, o Qwen3-0.6B ainda pode concluir sem chamar as ferramentas solicitadas.

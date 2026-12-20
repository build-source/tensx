# Roteiro de validação do TensX

O roteiro combina testes unitários, contratos de API, instalação isolada e
navegação real no Chrome. Os testes padrão não baixam modelos, não alteram o
serviço instalado e não habilitam acesso remoto.

## Execução

Na raiz do projeto, com Python 3.11+, dependências de `requirements.txt`,
Node.js 22+, Rust e Chrome instalados conforme a suíte escolhida.

```bash
python3 scripts/test_suite.py
python3 scripts/test_suite.py --suite rust
python3 scripts/test_suite.py --suite studio-api
```

Sem opções, o comando executa Python, JavaScript, referência de comandos e
verificação de sintaxe shell. O ambiente `.venv` é utilizado automaticamente
se existir e não houver outro ambiente virtual ativo. Instale as dependências
Python no ambiente escolhido.

Para a execução completa, compile os dois perfis e configure os caminhos.
O exemplo usa diretórios temporários para evitar gravar builds grandes no disco
do projeto. Reserve espaço suficiente no diretório temporário.

Os dois builds usam o mesmo caminho de saída. Copie cada executável para
um caminho distinto imediatamente após o respectivo build.

```bash
test_root=$(mktemp -d)
export CARGO_TARGET_DIR="$test_root/target"
cargo build --locked --manifest-path engine/Cargo.toml -p tensx-cli
cp "$CARGO_TARGET_DIR/debug/tensx" "$test_root/studio"
cargo build --locked --manifest-path engine/Cargo.toml -p tensx-cli --no-default-features
cp "$CARGO_TARGET_DIR/debug/tensx" "$test_root/headless"
export TENSX_TEST_STUDIO="$test_root/studio" TENSX_TEST_HEADLESS="$test_root/headless"
export TENSX_BINARY="$TENSX_TEST_STUDIO" TENSX_TEST_BIN="$TENSX_TEST_STUDIO"
export CHROME_BIN="$(command -v google-chrome || command -v chromium)"
npm install --prefix "$test_root/npm" --ignore-scripts playwright
export PLAYWRIGHT_MODULE="$test_root/npm/node_modules/playwright"
python3 scripts/test_suite.py --all --report "$test_root/resultados.json"
```

O navegador pode precisar de rede para os recursos externos da interface.
O código de saída é 0 para sucesso, 1 para falha e 2 quando alguma suíte
solicitada não pôde ser executada por falta de configuração. Os testes
unitários também podem conter casos ignorados por requisitos opcionais.

## Cobertura

| Área | Verificação automatizada |
| --- | --- |
| Studio | Chat/agente, menus, filtros, busca, compositor, opções Web/thinking, sincronização, atualização e modais |
| Painéis | Navegador, terminal, arquivos, artefatos, revisão, fluxos, equipe e agenda |
| Responsividade | Cabeçalho, drawer, composição e atualização em telas de 280 a 1440 px |
| Administração | CLI, autenticação, origem, descoberta e chamadas MCP, respostas de erro HTTP |
| APIs | OpenAI, Ollama, saúde, métricas, recursos administrativos e sincronização SSE com conflito de revisão |
| Instalação | Headless e Studio, instalação posterior, remoção do componente, rollback, reinício e proteção do instalador |
| Modelos | Metadados, contêiner, armazenamento, links e seleção; testes de formato e execução Rust/Python |
| Referência | Consistência das operações e tipos gerados a partir das rotas e do parser |

Os testes de interface verificam navegação e estados em servidor descartável.
Os testes de API exercitam operações de escrita somente no banco temporário.
Comandos de terminal, remoção de componentes e rollback são exercitados em
ambientes isolados. A matriz de navegador e MCP está descrita em
[BROWSER_MCP_TESTS.md](BROWSER_MCP_TESTS.md).

A suíte `browser-mcp` usa Chrome local e servidores MCP de teste. Pode ser
executada separadamente com `CHROME_BIN=/caminho/chrome python3 scripts/test_suite.py --suite browser-mcp`.

## Inferência e recursos opcionais

Com um servidor autorizado e um modelo já carregado, valide streaming real.
Se a API exigir autenticação, forneça a chave por `TENSX_API_KEY`.

```bash
python3 scripts/test_inference_smoke.py --url http://127.0.0.1:19474 --model NOME_DO_MODELO
python3 scripts/smoke_agent_harness.py --url http://127.0.0.1:19474 \
  --model NOME_DO_MODELO --binary "$TENSX_BINARY"
```

Use `--thinking` no primeiro comando apenas quando o modelo suportar
pensamento. Os testes de inferência consomem capacidade do servidor e podem
trocar o modelo carregado. O segundo comando usa arquivos temporários e
restringe ferramentas por hook. O teste completo de agente do Studio com
modelo isolado está em `scripts/smoke_studio_agent.py`.

CUDA, montagem física de volumes, Windows nativo, serviços MCP externos,
publicação de releases e acesso remoto exigem ambientes específicos. A suíte
padrão não comprova esses cenários. Consulte os testes ignorados do Rust com
`cargo test --manifest-path engine/Cargo.toml --workspace -- --ignored --list`.

## Resultado local em 20 de dezembro de 2026

Relatórios [das suítes](../reports/tensx-test-suite-2026-12-20.json) e
[do agente real](../reports/tensx-agent-smoke-2026-12-20.json).

- Rust padrão teve 172 aprovações e 12 casos ignorados.
- Python teve 56 aprovações e 18 casos ignorados. JavaScript teve 33 aprovações.
- Os perfis Headless e Studio passaram nos quatro testes isolados de instalação,
  serviço e integração. Os quatro contratos CLI/MCP também passaram.
- Os 23 endpoints de leitura e o teste de sincronização com escrita isolada
  passaram. O Studio passou em dez grupos de interação e nas larguras de 280 a
  1440 px.
- A matriz local passou em 100 pares de navegador/MCP, nove erros esperados e
  quatro combinações de habilitação no Studio.
- Ministral 3 8B já carregado respondeu corretamente às APIs OpenAI e Ollama.
  O agente CLI leu, calculou, gravou e verificou o resultado em pasta temporária.
- A fixação de conversas recém-criadas foi corrigida após falhar no teste de
  interação. O teste agora verifica também a persistência de favoritos.
- Os testes ignorados incluem diagnósticos CUDA, tokenizer, consulta pública de
  release e cenários de inferência que exigem configuração específica. Não houve
  validação de montagem física, Windows nativo ou publicação remota.

## Validação ampliada em 20 de dezembro de 2026

O [resumo ampliado](../reports/tensx-extended-validation-2026-12-20.json) registra os resultados e limites.

A suíte completa passou nas 11 áreas. O Rust registrou 174 testes aprovados e
12 ignorados no conjunto padrão. A matriz de navegador e MCP passou em 100
pares ordenados, nove erros esperados e quatro combinações de habilitação.

- [Agente Studio real](../reports/tensx-studio-agent-live-2026-12-20.json)
  concluiu leitura, cálculo, escrita autorizada e verificação em pasta temporária.
- [Integrações reais](../reports/tensx-studio-integrations-2026-12-20.json)
  descobriram 18 ferramentas do MCP Filesystem e 9 do Memory. O navegador
  abriu a página local e capturou a tela. A execução composta do agente 3B
  [não concluiu todas as etapas](../reports/tensx-studio-agent-integrations-3b-2026-12-20.json).
- O pareamento HTTP real passou em uma rede Linux isolada, incluindo token de
  uso único, origem, cookie, SSE, sincronização, conflito e revogação.
  O domínio público respondeu e rejeitou chamadas administrativas sem sessão.
  Não foi usado um telefone físico.
- Cinco testes CUDA de agrupamento e roteamento passaram. O tokenizer real
  passou nos quatro níveis de contexto. O diagnóstico BF16 foi executado com
  e sem CUDA Graph sobre uma captura sintética. Isso não reproduz a trajetória
  numérica original do empate anteriormente observado.
- O Linux montou e vinculou um volume ext4 de teste em loop somente leitura.
  O volume físico existente foi identificado já montado em modo somente leitura.
  A montagem automática de um disco físico inicialmente desmontado continua
  sem validação.
- Os scripts PowerShell passaram na análise sintática e nos perfis e rollback
  executados em Linux. O executável Windows foi compilado e vinculado por
  compilação cruzada. A execução em Windows nativo continua pendente.
- A atualização real da release pública 3.0.5 falhou no reinício por disputa
  da porta. O reinício Unix foi corrigido com substituição do processo.
  Um binário de teste 3.0.5 com a correção atualizou para a release pública
  3.0.6 e o rollback passou em instalação temporária. A correção integra a versão 3.0.7. Instalações antigas precisam atualizar para recebê-la.

## Modelos e comparação BF16

A [amostra rápida](../reports/tensx-installed-models-quick-2026-12-20.json)
cobriu os cinco modelos instalados. A [repetição com orçamento maior](../reports/tensx-installed-models-followup-2026-12-20.json)
concluiu cálculo, tradução e código nos dois modelos 3B. No 14B, o cálculo
passou e as outras duas respostas atingiram 192 tokens antes de entregar a
resposta final. Isso limita o teste de qualidade desses casos.

A [comparação GPU](../reports/tensx-bf16-gpu-comparison-2026-12-20.json)
verificou os SHA-256 dos pesos originais do Ministral 3B e obteve três respostas
idênticas ao Transformers/PyTorch BF16 na RTX 4070. Foram feitas três
repetições após aquecimento, com geração gulosa e limite de 64 tokens.
A latência inclui preparação e, no TensX, a chamada HTTP. As duas respostas
curtas tiveram maior latência no TensX. Na resposta de 64 tokens, a mediana
foi menor no TensX. O resultado é limitado a três prompts e não demonstra
equivalência geral de qualidade ou desempenho. A [comparação CPU](../reports/tensx-bf16-cpu-reference-2026-12-20.json)
também obteve três respostas idênticas com limite de 16 tokens.

## Repetição dos testes opcionais

Os comandos abaixo requerem um servidor local autorizado e modelos disponíveis.
A seleção de modelo pode ocupar a GPU e interromper temporariamente o uso de
outro modelo.

```bash
python3 scripts/test_installed_models.py --help
python3 scripts/test_studio_agent_live.py --help
python3 scripts/test_remote_pairing.py --help
python3 scripts/test_release_update.py --help
python3 scripts/test_studio_external_mcp.py --help
python3 scripts/test_transformers_parity.py --help
python3 scripts/soak_inference.py --help
```

Para o teste BF16, use `--mode reference --device cuda` com a GPU livre e
depois `--mode candidate --reference ARQUIVO` com o servidor TensX ativo.
O checkpoint original deve ter os mesmos hashes do manifesto. A comparação
de desempenho exige condições equivalentes e amostras maiores.

A [execução final com 8B](../reports/tensx-studio-agent-integrations-fixed-2026-12-20.json)
navegou, leu a página e consultou os dois MCPs reais. A seleção de ferramentas
em contexto reduzido foi ajustada para preservar ferramentas explicitamente
citadas e priorizar navegação, leitura e descoberta MCP. O teste de regressão
cobre os níveis de contexto 1 e 2. A [execução anterior](../reports/tensx-studio-agent-integrations-8b-2026-12-20.json)
registrou a falha antes da correção.

## Estabilidade

O [teste de estabilidade](../reports/tensx-soak-2026-12-20.json) executou
42 solicitações em aproximadamente 308 segundos com Ministral 8B. Incluiu
streaming, cancelamentos e pares concorrentes. Não registrou erros. A mediana
foi 9,04 s e o percentil 95 foi 9,40 s. Cinco minutos não comprovam ausência
de vazamentos em uso prolongado.

A referência BF16 foi obtida de
`mistralai/Ministral-3-3B-Instruct-2512-BF16`, revisão
`ef287ce8b4b5f858eaf679e9d6402265beb8624f`. A medição GPU usou
Transformers 5.27.1 e PyTorch 2.11.0 com CUDA. Os hashes dos dois shards
corresponderam ao manifesto instalado. Os pesos temporários foram removidos
após o teste.

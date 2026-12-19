# Validação de equivalência do Ministral 3B Instruct

## Alinhamento dos templates

O servidor passou a preservar a ordem dos campos JSON e a usar a serialização com espaços do Transformers nos esquemas de ferramentas. Argumentos enviados como string mantêm sua representação original. Os pesos e o executor de inferência permanecem intactos.

Os seis pedidos da nova execução do agente produziram texto e tokens idênticos aos do template oficial. Os três pedidos anteriores também coincidiram após a correção. A comparação inclui conversas com mensagem de sistema explícita. O prompt padrão de conversas sem mensagem de sistema e a agregação de mensagens consecutivas ainda podem diferir.

- [Pedidos do agente](aligned-agent-templates.json) e [pedidos anteriores](aligned-previous-requests.json)
- [Exemplos sintéticos](aligned-synthetic-templates.json)
- [Teste isolado do agente](aligned-agent-smoke.json) passou nos cinco critérios e gravou e verificou o resultado esperado. Uma execução não garante a escolha correta de ferramentas em todas as tarefas.
- A suíte Rust do workspace passou em 154 casos, com 6 ignorados. A suíte Python passou em 34 casos, com 27 ignorados.
- Na comparação BF16, 93 de 94 tokens coincidiram estritamente em cada variante. No pedido 003, o token 12 divergiu da escolha de `argmax` do PyTorch. Os dois candidatos tinham logit 13,0625 na referência CPU. As variantes com e sem CUDA Graph emitiram os mesmos tokens. A comparação estrita retornou código 1. [Resultado](aligned-token-parity.json).

A comparação usa os prefixos gerados pelo TensX. Ela não demonstra equivalência de todos os logits ou de todas as respostas. O empate foi observado na referência CPU, sem medição dos logits internos da GPU.

O binário final reproduziu integralmente as três trajetórias capturadas para a comparação numérica, com e sem CUDA Graph. [Verificação do binário final](final-capture-check.json).

Para repetir a comparação de templates com exemplos versionados, compile o executável de testes Rust e defina `RENDERER` com o caminho informado pelo Cargo.

```bash
cargo test --locked --release --manifest-path engine/Cargo.toml -p tensx-cli --no-run
python3 scripts/validate_ministral_parity.py check-templates \
  --source "$SOURCE" --renderer "$RENDERER" \
  --fixture-dir tests/fixtures/ministral-templates --output /tmp/ministral-templates.json
```

## Resultado local

Os resultados abaixo registram a validação anterior ao alinhamento dos templates.

- O comando `tensx verify` validou os dois shards, 7.341,61 MiB. Os SHA-256 dos dois arquivos originais e dos sete recursos coincidiram com o manifesto. [Registro](weight-verification.txt).
- Com entradas idênticas e geração gulosa, o TensX e o Transformers 5.0.0 escolheram os mesmos tokens em cinco casos sintéticos de cálculo, JSON e ferramentas. Foram 81 posições por variante. [Captura](synthetic-capture.json) · [Comparação](synthetic-report.json).
- Em três pedidos capturados de uma execução real do agente CLI, houve concordância em 158 posições por variante. Foram 30, 64 e 64 posições. [Comparação](agent-report.json). Os pedidos brutos ficam fora do repositório porque podem conter caminhos e contexto local.
- As variantes TensX com e sem CUDA Graph concordaram nesses testes. A referência rodou em CPU BF16 e o TensX na RTX 4070. A comparação usa logits de uma passagem causal completa, condicionados aos tokens do TensX. A análise considera o primeiro EOS.
- Os testes Rust do CLI passaram em 115 casos, com um teste de diagnóstico ignorado por padrão. A suíte Python executou 61 casos, com 27 ignorados e nenhuma falha.

## Formatação de ferramentas

O template oficial e o TensX apresentaram os mesmos esquemas de ferramentas na amostra, com serialização diferente do JSON. Nos três pedidos, a primeira diferença de entrada ocorreu no token 415. [Comparação de logits com o template oficial](official-template-probe.json).

Na geração original de um pedido após a leitura de `17 e 25`, o template oficial produziu uma tentativa de `run_command`. O TensX, com seu próprio template, tentou `edit_file`. Ambos se afastaram da ferramenta de escrita solicitada nessa execução. [Geração oficial](official-generation.json).

O teste do agente também mostrou uma execução em que o TensX gravou `42` no destino e sobrescreveu o arquivo de entrada. O limite de passos foi atingido. A seleção e a autorização das ações merecem validação separada.

## Alcance

A concordância de tokens não demonstra igualdade de todos os logits nem equivalência para todo contexto. O template pode alterar a geração. Ainda falta isolar a causa do erro anterior em mais execuções com o mesmo template, histórico e política de ferramentas. A revisão de origem do checkpoint não consta no manifesto.

## Repetição

Prepare um ambiente Python isolado com PyTorch, `tokenizers` e Transformers compatível com Ministral 3, como a versão 5.0.0 usada aqui. Os pesos originais e o pacote TensX devem corresponder ao mesmo checkpoint. Os comandos abaixo usam caminhos locais definidos pelo operador.

```bash
tensx verify "$BUNDLE"
python3 scripts/validate_ministral_parity.py capture \
  --source "$SOURCE" --bundle "$BUNDLE" --tensx "$TENSX" \
  --tokens 32 --graph --output /tmp/ministral-capture.json
python3 scripts/validate_ministral_parity.py compare \
  --source "$SOURCE" --capture /tmp/ministral-capture.json \
  --device cpu --output /tmp/ministral-report.json
```

A captura exige GPU disponível. A comparação CPU pode levar vários minutos. O código de saída 1 indica divergência de tokens.

Para avaliar pedidos do agente, use um servidor de teste local com o mesmo modelo. A captura guarda mensagens e esquemas de ferramentas em um diretório privado. Revise os arquivos antes de compartilhá-los.

O teste do agente pode retornar código 1 se a tarefa falhar. Nesse caso, os pedidos já capturados continuam disponíveis para análise.

```bash
python3 scripts/capture_ministral_agent_fixture.py \
  --url http://127.0.0.1:19474 --model "$MODEL" \
  --binary "$TENSX" --output-dir /tmp/ministral-agent-fixture
cargo test --locked --release --manifest-path engine/Cargo.toml \
  -p tensx-cli --no-run
```

O comando Rust informa o caminho do executável de testes. Use-o como `RENDERER` para renderizar os pedidos com o formatador real do servidor.

```bash
python3 scripts/validate_ministral_parity.py capture \
  --source "$SOURCE" --bundle "$BUNDLE" --tensx "$TENSX" --graph \
  --fixture-dir /tmp/ministral-agent-fixture --renderer "$RENDERER" \
  --max-fixtures 3 --tokens 64 --output /tmp/ministral-agent-capture.json
python3 scripts/validate_ministral_parity.py compare \
  --source "$SOURCE" --capture /tmp/ministral-agent-capture.json \
  --case request-002 --probe-official --output /tmp/ministral-template.json
python3 scripts/validate_ministral_parity.py generate-official \
  --source "$SOURCE" --capture /tmp/ministral-agent-capture.json \
  --case request-002 --tokens 96 --output /tmp/ministral-generation.json
```

## Validação ampliada 3.0.2

A formatação agrupa mensagens consecutivas de usuário e assistente. Nos quatro exemplos de conversa, os dois com sistema explícito coincidiram com o template oficial. Nos dois sem sistema, o TensX omitiu a mensagem padrão adicionada pelo checkpoint. Essa diferença permanece intencional para não inserir instruções de identidade e de navegação do checkpoint sobre o contexto do produto.

- [Templates de conversa](conversation-templates.json)
- [Suíte Rust](workspace-tests-3.0.2.txt)
- [Referência CPU BF16 e FP32](reference-tie.json)
- [Logits GPU com e sem CUDA Graph](gpu-tie.json)
- [Tarefas do agente antes da versão 3.0.2](expanded-agent-tasks.json)
- [Tarefas do agente na versão 3.0.2](expanded-agent-tasks-3.0.2.json)

A referência FP32 foi obtida pela conversão dos pesos BF16 originais para análise em CPU. A diferença observada não identifica, por si só, a operação responsável pelo desvio. As tarefas usam arquivos sintéticos em diretórios temporários, com ferramentas restritas a leitura da entrada e da saída e escrita da saída.

Para repetir a suíte do agente com um servidor Ministral de teste ativo, execute
```bash
python3 scripts/validate_ministral_agent_tasks.py --url "$TEST_URL" \
  --model "$MODEL" --binary "$TENSX" --repeats 2 --output /tmp/agent-tasks.json
```

## Validação 3.0.3

O sistema padrão do checkpoint passou a ser renderizado em conversas sem sistema explícito. Os quatro exemplos coincidiram em texto e tokens.
O CLI relê escritas locais por meio de hooks e auditoria. A suíte com calculadora exige uma chamada bem-sucedida antes de gravar.

- [Templates](conversation-templates-3.0.3.json)
- [Tarefas originais, 8 execuções](agent-original-3.0.3.json)
- [Tarefas com calculadora, 12 execuções](agent-calculator-3.0.3.json)

Para repetir as tarefas originais com oito passos máximos e a rodada com calculadora, use
```bash
python3 scripts/validate_ministral_agent_tasks.py --url "$TEST_URL" --model "$MODEL" --binary "$TENSX" --repeats 2 --max-steps 8 --output /tmp/original.json
python3 scripts/validate_ministral_agent_tasks.py --url "$TEST_URL" --model "$MODEL" --binary "$TENSX" --repeats 3 --with-calculator --output /tmp/calculator.json
```

A releitura automática conta como uma chamada real a `read_file` no registro de hooks. Os testes de tarefas usam o CLI, e a diferença numérica BF16 documentada anteriormente permanece aberta.

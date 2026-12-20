# Testes do TensX Studio

## Verificações automatizadas

Na raiz do projeto, execute os testes JavaScript sem navegador.

```bash
node --test tests/*.test.cjs
```

Eles cobrem seleção automática de modelos e Skills, limites de contexto, capacidades de pensamento, pesquisa, streaming, sincronização e atualização.

Para testar a interface em Chrome, use um binário TensX compilado. Os testes iniciam um servidor temporário em uma porta livre, com banco, diretório de modelos e diretórios de configuração próprios. Não alteram o Studio em execução. Requerem Node.js 22 ou superior e Chrome.

```bash
TENSX_BINARY=/caminho/para/tensx CHROME_BIN=/usr/bin/google-chrome \
  node tests/studio_responsive.mjs
```

A suíte de interação também requer Playwright. Para mantê-lo fora do repositório, instale em um diretório temporário.

```bash
npm install --prefix /tmp/tensx-test-deps playwright
PLAYWRIGHT_MODULE=/tmp/tensx-test-deps/node_modules/playwright \
  TENSX_BINARY=/caminho/para/tensx CHROME_BIN=/usr/bin/google-chrome \
  node tests/studio_interactions.mjs
```

Se o ambiente exigir Chrome sem sandbox, defina `CHROME_NO_SANDBOX=1` somente no ambiente de teste. As fontes e o CSS externos usados pelo Studio podem exigir acesso à rede.

## Roteiro e limites

- Responsividade em larguras de 280 a 1440 pixels, cabeçalho, composição, drawer e atualização.
- Navegação entre chat e agente, menu, filtros e busca rápida.
- Parâmetros, persona, sequências de parada e envio de chat com resposta simulada.
- Criação, fixação, favoritos, persistência e exclusão de uma conversa de teste.
- Painéis de navegador, terminal, arquivos, artefatos, revisão, fluxos, equipe e agendamentos.
- Abertura e fechamento dos gerenciadores de modelos, MCPs, central, remoto, skills e guia.
- Instalação e edição de Skills em ambiente isolado, seleção automática e manual e conteúdo enviado ao chat e ao agente com inferência simulada.
- Campo de busca e alternância de origem no gerenciador de modelos.
- Parâmetros, sequências de parada e persona.
- Criação, fixação, favoritos e exclusão de conversa de teste isolada.
- Chat com resposta simulada, parâmetros enviados e persistência de metadados.
- Navegação móvel e erros JavaScript não tratados.

Esses testes usam um banco temporário e verificam navegação e controles sem
executar comandos de terminal, instalar modelos, habilitar acesso remoto ou
aplicar atualizações. Para validar inferência real e ferramentas externas,
consulte o [roteiro de validação](TEST_PLAN.md).
# Benchmark local do roteamento semântico

O teste opcional usa pedidos sintéticos e o modelo já carregado no servidor local. Ele verifica o modelo ativo antes de cada caso e interrompe se houver troca. Execute quando o servidor estiver disponível para testes de inferência.

```bash
export TENSX_ROUTER_BENCH_URL=http://127.0.0.1:19474
export TENSX_ROUTER_BENCH_MODEL=nome-do-modelo-ja-carregado
export TENSX_ROUTER_BENCH_REPORT=/tmp/tensx-routing.jsonl
# Se houver autenticação, forneça TENSX_API_KEY pelo ambiente.
cargo test --locked --manifest-path engine/Cargo.toml -p tensx-cli --bin tensx \
  semantic_routing::tests::live_semantic_router_benchmark -- --ignored --exact --nocapture --test-threads=1
python3 scripts/report_semantic_routing.py "$TENSX_ROUTER_BENCH_REPORT"
```

Os rótulos em `tests/fixtures/semantic_routing_cases.json` são expectativas de referência revisáveis. O relatório mostra validade, acurácia do nível, precisão e cobertura das seleções, latência p50/p95 e tempo de reutilização do cache. A medição não inclui geração da resposta final nem troca de modelo.

## Medição de referência em 20/12/2026

Em uma RTX 4070 de 12 GiB, com Ministral 3 8B já carregado, o seletor semântico bruto teve 14 decisões válidas em 15 pedidos sintéticos. A latência p50 foi 7,25 s e p95 foi 25,00 s. A classificação de nível coincidiu com 5 dos 15 rótulos. A precisão das Skills foi 75% e a dos grupos de ferramentas 38,9%, com cobertura de 100% em ambos. Houve seleções excedentes.

Na mesma coleção, as regras locais acertaram os 15 níveis e a seleção local de Skills acertou exatamente 14 dos 15 conjuntos, com média de 0,021 ms por pedido no teste JavaScript. Esses tempos medem apenas a seleção local. As regras foram ajustadas usando essa coleção, portanto os resultados não estimam a precisão em pedidos inéditos.

A política híbrida atual limita a espera do seletor a 15 s e usa regras locais quando possível. Ainda é necessária uma avaliação ponta a ponta com um conjunto independente de tarefas e medição da troca de modelos para validar desempenho em produção.

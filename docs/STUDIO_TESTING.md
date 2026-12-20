# Testes do TensX Studio

## Verificações automatizadas

Na raiz do projeto, execute os testes JavaScript sem navegador.

```bash
node --test tests/*.test.cjs
```

Eles cobrem seleção automática, limites de contexto, capacidades de pensamento, pesquisa, streaming, sincronização e atualização.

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
- Campo de busca e alternância de origem no gerenciador de modelos.
- Parâmetros, sequências de parada e persona.
- Criação, fixação, favoritos e exclusão de conversa de teste isolada.
- Chat com resposta simulada, parâmetros enviados e persistência de metadados.
- Navegação móvel e erros JavaScript não tratados.

Esses testes usam um banco temporário e verificam navegação e controles sem
executar comandos de terminal, instalar modelos, habilitar acesso remoto ou
aplicar atualizações. Para validar inferência real e ferramentas externas,
consulte o [roteiro de validação](TEST_PLAN.md).

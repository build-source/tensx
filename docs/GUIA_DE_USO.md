# Guia Completo do TensX Studio (`v2.5.1`)

Para servir um único modelo com autenticação obrigatória, consulte o [guia de operação e rollback](RELEASE_CANDIDATE.md). No Linux, o pacote inclui o comando `tensx-inference`. Os resultados atuais estão no [benchmark 2.5.1](../reports/BENCHMARK_WMAP_2_5_0.md).

O **TensX** é uma plataforma local e privada de inferência e engenharia assistida por IA composta por três camadas integradas em um **binário único em Rust + CUDA**:

1. **Formato `.tensx` (BF16 100% Sem Perdas):** compactação reversível bit a bit de pesos HuggingFace (`safetensors`) com verificação SHA-256.
2. **Motor Nativo Rust + CUDA:** servidor HTTP/WebSocket de alta performance compatível com as APIs **OpenAI (`/v1`)** e **Ollama (`/api`)**, com **Prefix Cache (VRAM + RAM LRU)** e **MTP experimental (`spec-k`)**.
3. **TensX Studio (Interface Web & PWA):** ambiente completo de **Chat com Internet**, **Projetos**, **Skills (`SKILL.md`)**, **Modo Agente**, **Terminal PTY**, **Navegador Chrome CDP**, **Review Git** e **Controle Remoto Mobile**.

---

## 1. Como o TensX Funciona (Arquitetura)

### Modelo Offline × Orquestrador Studio
- Um modelo de linguagem local (`.tensx`) processa apenas tokens na GPU — ele não possui placa de rede nem relógio próprio.
- Quem fornece **acesso à internet**, **data/hora atual**, **leitura de arquivos**, **terminal**, **Chrome** e **MCPs** é o **TensX Studio** (orquestrador em Rust), injetando contexto verificado ou executando ferramentas em tempo real.

### Prefix Cache (VRAM + RAM LRU) e o Selo `RAM`
- Nas conversas do **Chat**, o sistema mantém as instruções estáticas (Persona + Regras + Skills) no topo. O contexto dinâmico de cada turno é preservado no histórico enviado ao modelo para permitir a reutilização do prefixo.
- Isso preserva o **Prefix Cache**: as 4 conversas mais recentes elegíveis ficam com o selo **`RAM`** na barra lateral, reduzindo drasticamente o tempo até o primeiro token (TTFT) ao alternar entre conversas.

### Persistência Local 100% Privada
- **Conversas, anexos, histórico e busca FTS5:** `~/.local/share/tensx/studio.db` (SQLite com modo WAL e indexação textual tolerante a acentos).
- **Cache inteligente de contexto e compactação:** `~/.local/share/tensx/context_cache.db`.
- **Regras, Skills, Hooks, MCPs e Workspaces:** `~/.config/tensx/` (ou `%APPDATA%\tensx\` no Windows).

---

## 2. Primeiros Passos

1. **Inicie o servidor** (ou verifique se o serviço está ativo):
   ```bash
   tensx serve --models-dir ~/.local/share/tensx/models --port 11434 --max-seq 16384 --prewarm --spec-k 0
   ```
2. **Abra o TensX Studio** no navegador em `http://127.0.0.1:11434/` (ou clique em **Guia do TensX** na barra lateral a qualquer momento).
3. **Baixe ou selecione um modelo `.tensx`:**
   - Clique em **Modelos** na barra lateral para baixar pacotes direto do Hugging Face e alternar entre modelos sob demanda pelo seletor no topo.
4. **Escolha um Projeto (opcional):**
   - No topo da barra lateral esquerda, clique no botão de pasta (**Abrir pasta do PC**) ou em **Projetos** para navegar pelas pastas do computador e ativar seu repositório.

---

## 3. Modo Chat (Conversa + Internet + Ferramentas Visuais)

O modo **Chat** é otimizado para conversa direta, análise multimodal e pesquisa web rápida:

No campo de mensagem, abra **Ferramentas** para acessar anexos, comandos,
raciocínio, localização, pesquisa web e Skills. O microfone e o envio continuam
visíveis. No celular, as sugestões iniciais ficam recolhidas em **Sugestões rápidas**.

- **Acesso à Internet (`Web` / `/web`):** o botão habilita ou desabilita a pesquisa no Chat e salva a preferência no navegador. Com Web ativa, pedidos de pesquisa, informações atuais e links podem acionar a busca. `/web pergunta` ativa a busca e força a pesquisa naquele envio. As citações ficam disponíveis no bloco recolhível **Fontes Web**.
- **Data e Hora Local Automáticas:** o Studio informa a data e hora exata do dispositivo em cada turno para perguntas temporais sem custo de busca.
- **Raciocínio Interno (`<think>`):** ativa/desativa a cadeia de raciocínio em bloco expansível separado da resposta final.
- **Anexos Multimodais & Documentos:**
  - **Imagem:** arraste, cole (`Ctrl+V`) ou anexe PNG/JPEG/WebP (alterna automaticamente para modelo com Visão).
  - **Doc / Áudio:** extraia texto de PDFs (`lopdf`), código-fonte e envie arquivos de texto/áudio por **Ferramentas → Documento**.
  - **`@arquivos` e `@conversa`:** digite `@` no compositor para anexar arquivos do projeto atual ou resumos de outras conversas.
- **Fila (`Queue`) & Redirecionamento ao Vivo (`Steer`):** você pode enviar novas mensagens enquanto o modelo gera; elas entram na fila e podem ser enviadas imediatamente para corrigir/redirecionar a resposta em andamento.
- **Editar & Ramificar (`Fork`):** passe o mouse sobre mensagens para **Editar** uma pergunta e reenviar daquele ponto, ou **Ramificar** criando uma nova conversa paralela.
- **Visualização Rica:**
  - **Preview HTML / SVG (`Visualizar`):** blocos `html`/`svg`/`html-widget` possuem iframe sandbox interativo com opção **Expandir**.
  - **Diagramas Mermaid:** blocos ```` ```mermaid ```` são renderizados como SVG automaticamente.
  - **Fórmulas Matemáticas (LaTeX / KaTeX):** renderiza `$$...$$`, `\[...\]`, `\(...\)` e `$...$` em alta definição.
- **Leitura em Voz Alta (TTS) & Ditado por Voz:** clique no ícone de alto-falante nas respostas para ouvir (Web Speech API) ou no microfone do compositor para ditar por voz.
- **Medidor da Janela de Contexto & `/compact`:** acompanha o uso estimado de tokens acima do campo de texto e sugere **Compactar** automaticamente acima de 70% (gerando foco automático se você não informar um).
- **Personas por Conversa:** abra **Parâmetros** (canto superior direito) para definir instruções específicas para a conversa atual ou aplicar presets (*Engenheiro Rust*, *Revisor*, *Tradutor PT/EN*, *Professor*, *Executivo*).
- **Organização & Exportação:** fixe conversas no topo, favorite, organize por pastas/tags, pesquise em todo o histórico via `Ctrl+K` (FTS5) e exporte em Markdown ou JSON (`/export md|json`).

---

## 4. Projetos & Navegador Visual de Pastas

O seletor de **Projetos** no topo da barra lateral conecta todo o TensX Studio à pasta do seu código:

- **Navegador de Pastas do PC (`/project`):** navegue pelas pastas reais do computador, suba diretórios (`..`), use atalhos rápidos (`Home`, `Documentos`, `Projetos`), filtre subpastas, veja indicadores **`Git`** e **`Skills`** e crie novas pastas sem digitar caminhos manualmente.
- **Sincronização Global:** ao abrir um projeto, `@arquivos`, `Ctrl+Shift+F` (busca global no código), Explorador, Editor Inline, Review Git, Terminal PTY, Regras (`AGENTS.md` / `CLAUDE.md` / `.cursorrules`) e Skills do Projeto passam a apontar automaticamente para essa pasta.

---

## 5. Skills em 3 Níveis (`SKILL.md`), Regras & Bundles

Compatível com o padrão **`SKILL.md`** de frontmatter YAML:

| Nível | Onde fica | Como funciona |
| :--- | :--- | :--- |
| **Global** | `~/.config/tensx/skills/<nome>/SKILL.md` *(ou `%APPDATA%\tensx\skills\`)* | Disponível em qualquer projeto e conversa |
| **Projeto** | `.tensx/skills/`, `.agents/skills/` ou `.claude/skills/` | Descoberta automática quando o projeto está aberto; tem prioridade sobre a Global |
| **Conversa** | Salva no SQLite por conversa | Abra **Ferramentas → Skills** (`/skills`) para ativar ou desativar nesta conversa |

Exemplo de arquivo `SKILL.md`:
```markdown
---
name: "Engenheiro Rust"
description: "Foco em segurança de memória, zero-copy e testes."
trigger: "/rust"
---

## Diretrizes
- Evite `unwrap()` fora de testes e extraia helpers reutilizáveis.
- Valide sempre com `cargo test`.
```

- **Templates Prontos:** abra **Skills → Templates Prontos** para instalar skills em 1 clique no escopo Global ou no Projeto atual.
- **Regras Persistentes (`/learn`) e Memória Fixa (`/remember`):** registre preferências aplicadas automaticamente e fatos fixados no Cache FTS5.
- **Bundles:** exporte ou importe regras, skills, hooks e MCPs em JSON pela **Central IA → Bundles & Projeto**.

---

## 6. Modo Agente, Painel Lateral & Automação

Alterne para **Agente** no cabeçalho para liberar execução autônoma local com auditoria no SQLite:

- **Níveis de Permissão:**
  - `ask`: pede confirmação para alterações externas/arriscadas;
  - `workspace`: edições dentro do projeto liberadas automaticamente com **Auto-Checkpoint** (`/undo` para reverter em 1 clique);
  - `full`: execução autônoma completa.
- **Planejamento, Perguntas e Artifacts:** ferramentas `update_steps`, `update_focus`, `ask_question` (cartões interativos no chat) e `create_artifact` (planos versionados com **Aprovar & Executar** e **Diff**).
- **Modos Especiais:** `/goal <objetivo> --verify "<comando>"` (iteração até passar na verificação), `/grill-me <ideia>` (entrevista requisitos antes de codar) e `/swarm <objetivo>` (equipe Multi-Agente com suporte a `git worktree` isolado).
- **Painel Lateral (`Painel`):**
  - **Navegador (Chrome CDP):** visualize e controle o navegador em tempo real (`/browser`).
  - **Terminal PTY:** shell interativo real via WebSocket (`/terminal`).
  - **Arquivos & Editor + `Ctrl+Shift+F`:** navegue no código, pesquise texto globalmente e edite arquivos com Auto-Checkpoint automático.
  - **Review Git Hunk-a-Hunk (`/review-ui`):** faça Stage, Unstage ou Reverta cada bloco de alteração ou arquivo inteiro.
  - **Workflows (`/workflows`), Artifacts (`/artifacts`) e Agendamentos (`/schedule`):** pipelines multi-etapas e tarefas automáticas com **Cron de 5 campos** (ex.: `0 9 * * 1-5`).
- **MCPs & Hooks:** adicione servidores MCP na UI (com otimização automática de pool) e configure Hooks (`pre_tool`, `post_tool`, `pre_commit`, `on_stop`).

---

## 7. Controle Remoto Mobile, PWA & Notificações

1. Clique em **Remoto** na barra lateral (ou `/remote`) e ative o acesso remoto. O QR Code é de uso único e expira em 10 minutos. Use **Novo QR Code** para parear outro dispositivo.
2. Acesse pelo celular na rede Wi-Fi local, Tailscale ou **Túnel HTTPS (Cloudflare)** com sincronização em tempo real entre computador e telefone (SSE). Para acesso pela internet, use HTTPS. O Wi-Fi local por HTTP não criptografa o tráfego; prefira uma rede confiável ou Tailscale.
3. Em **Dispositivos conectados**, atualize a lista e use **Desconectar** para revogar uma sessão. No celular, a opção **Encerrar sessão** também revoga seu acesso. Desativar o remoto revoga todas as sessões. Após a atualização para este sistema de pareamento, será necessário parear novamente.
   Os dois dispositivos precisam acessar a mesma instância do servidor. A sincronização reconcilia o histórico periodicamente se o fluxo de eventos estiver indisponível. Alterações concorrentes são verificadas por revisão para evitar sobrescritas silenciosas.
4. Instale o TensX Studio como aplicativo (**PWA**) no desktop ou celular e ative o sino de **Notificações** na barra lateral para ser avisado quando agentes longos terminarem ou aguardarem aprovação.

---

## 8. APIs Compatíveis (OpenAI & Ollama), IDEs & CLI

O TensX expõe simultaneamente endpoints **OpenAI-compatible** e **Ollama-compatible** na porta `11434`:

- **OpenAI Base URL (Cursor, Cline, Continue, Roo Code, SDKs):** `http://127.0.0.1:11434/v1`
- **Ollama URL (Open WebUI, Continue, scripts Ollama):** `http://127.0.0.1:11434`

```bash
# Exemplo OpenAI (/v1/chat/completions)
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "seu-modelo-tensx",
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Explique Prefix Cache em 3 linhas."}]
  }'

# Saúde e Métricas Prometheus
curl http://127.0.0.1:11434/health
curl http://127.0.0.1:11434/metrics
```

### Comandos CLI Principais (`tensx`)
```bash
tensx compile ./modelo-hf ./modelo-tensx   # Compila .safetensors -> .tensx (BF16 sem perdas)
tensx inspect ./modelo-tensx               # Lista metadados e tensores
tensx verify ./modelo-tensx                # Valida checksums SHA-256 bit a bit
tensx restore ./modelo-tensx ./restaurado  # Restaura .safetensors originais bit a bit
tensx bench ./modelo-tensx                 # Benchmark de TTFT, tok/s e VRAM
tensx serve --models-dir ./models         # Sobe servidor HTTP + TensX Studio
```

### Variáveis de Ambiente Úteis
- `TENSX_SEARCH_URL`: URL do seu SearXNG privado (ex.: `http://127.0.0.1:8888`) para priorizá-lo na busca web.
- `TENSX_BRAVE_API_KEY` / `BRAVE_API_KEY`: chave opcional da Brave Search API.
- `TENSX_TAVILY_API_KEY` / `TAVILY_API_KEY`: chave opcional da Tavily Search API.
- `TENSX_REMOTE_TUNNEL_HOST` / `TENSX_CLOUDFLARED_TUNNEL`: hostname/túnel nomeado Cloudflare para acesso remoto HTTPS fixo.

---

## 9. Comandos `/` e Atalhos Rápidos

| Comando / Atalho | Ação |
| :--- | :--- |
| `/guia` ou `/help` | Abre este Guia interativo dentro do TensX Studio |
| `/web [consulta]` | Alterna Web no Chat ou força pesquisa imediata na internet |
| `/project` | Abre o Seletor de Projetos e Navegador Visual de Pastas |
| `/skills` | Abre o Gerenciador de Skills (Conversa, Projeto e Global) |
| `/compact [foco]` | Resume a conversa para liberar contexto (cria foco automático se vazio) |
| `/agent` / `/mode <ask\|workspace\|full>` | Liga/desliga Modo Agente e ajusta nível de aprovação |
| `/goal <objetivo> --verify "<cmd>"` | Executa agente autônomo até o comando de verificação passar |
| `/grill-me <ideia>` | Entrevista interativa antes de gerar plano ou código |
| `/swarm <objetivo>` | Aciona equipe Multi-Agente (com opção de `git worktree`) |
| `/plan <tarefa>` | Gera plano estruturado / Artifact aprovável antes de editar |
| `/browser [url]` · `/terminal [cmd]` · `/files` | Abre Navegador CDP, Terminal PTY ou Explorador de Arquivos |
| `/review` · `/review-ui` · `/artifacts` · `/workflows` | Auditoria Git, Artifacts versionados e Workflows |
| `/learn <regra>` · `/remember <fato>` · `/undo` | Regras globais, memória FTS5 fixada e Checkpoints |
| `/schedule` · `/mcps` · `/hooks` · `/cache` · `/remote` | Automações Cron, MCPs, Hooks, Cache e Controle Remoto |
| `/export [md\|json]` · `/clear` | Exporta ou limpa a conversa atual |
| **`Ctrl+K`** / **`Ctrl+Shift+F`** / **`Esc`** | Busca rápida global · Busca no código do projeto · Fechar modais |

---

## 10. Boas Práticas e Dicas de Produção

- **Temperatura `0.0` vs Criativa:** use `0.0` para código, ferramentas do Agente e respostas determinísticas com geração greedy; use `0.6–0.8` para escrita criativa.
- **Mantenha o Prefix Cache ativo:** evite editar a Persona ou Regras globais no meio de conversas longas quando quiser TTFT mínimo; use **Ramificar** para testar ideias alternativas a partir de um ponto intermediário.
- **Busca Web Privada:** se quiser total controle dos resultados de busca, suba uma instância local de SearXNG e defina `TENSX_SEARCH_URL=http://127.0.0.1:8888`.
- **Segurança no Modo Agente:** prefira o modo `workspace` no dia a dia — todas as edições criam **Checkpoints** restauráveis em 1 clique.

# WMap · Compilador Reversível BF16 Sem Perdas + Motor Nativo Rust & CUDA

**Referência para pessoas e IAs** — [Todos os comandos e exemplos](docs/COMMAND_REFERENCE.md) · [Operações e schemas](docs/reference/ADMIN_OPERATIONS.md) · `wmap capabilities --json`

**Perfis de instalação** — [WMap Headless e Studio](docs/HEADLESS_STUDIO.md) · [Console móvel](docs/MOBILE_CONSOLE_PLAN.md)

**WMap** é um compilador de pesos **100% reversível sem perdas** (`.wmap` / codec **WXE1**) e um **motor de inferência nativo em Rust + CUDA C++** (`engine/target/release/wmap`) que executa LLMs modernos diretamente sobre pesos compactados na GPU — **sem quantização lossy, sem Python/PyTorch em runtime e sem restaurar `.safetensors` em disco**.

Compatível nativamente com as APIs do **Ollama**, **OpenAI**, **MCP / IDEs** (`tools` / `tool_calls` + `thinking` / `reasoning_content`) e com um **Chat Web embutido** em `GET /`.

---

## Destaques de Desempenho (100% BF16 Sem Perdas em GPU NVIDIA)

**Zero quantização lossy · até 3,1× mais rápido que PyTorch BF16 · até 43% menor em disco e VRAM · restauração SHA-256 byte a byte dos checkpoints originais:**

| Modelo | Tamanho BF16 → `.wmap` | Redução em disco | VRAM residente | Velocidade medida (`wmap` Rust+CUDA) | Comparação / Destaque |
|---|---:|---:|---:|---:|---|
| **Qwen3-0.6B** | 1,40 GiB → **0,80 GiB** | **-43,14%** *(arquivo único)* | **808,8 MiB** (-28,9%) | **296,87 tok/s** (`L=12`) | **~2,0×** vs PyTorch Graph · **~3,1×** vs PyTorch Eager |
| **Qwen3-4B** (`L=512`) | 7,51 GiB → **5,29 GiB** | **-29,53%** | **5.461,5 MiB** (-28,8%) | **63,11 tok/s** (p95: 16,12 ms) | **+55,0%** vs PyTorch Eager (40,73) · **+48,0%** vs Graph (42,65) |
| **Qwen3-4B** (`L=2048`) | 7,51 GiB → **5,29 GiB** | **-29,53%** | **5.788 MiB** | **60,34 tok/s** (`k=0`) · **116,24 tok/s** (`k=7`) | PyTorch BF16 nativo dá **OOM** em GPUs de 12 GiB |
| **Qwen3-4B** (código Rust) | 7,51 GiB → **5,29 GiB** | **-29,53%** | **5.461,5 MiB** | **87,01 tok/s** (`k=4`) · **97,47 tok/s** (`k=7`) | **2,39×** vs PyTorch Eager · **160/160 IDs idênticos** |
| **Qwen3-8B** | 15,26 GiB → **10,81 GiB** | **-29,13%** *(4,45 GiB salvos)* | **~9,99 GiB** (-34,5% c/ `embed` em RAM) | **1.402,7 tok/s** prefill (`365 ms` TTFT) · híbrido auto em 12 GiB | Roda em BF16 puro em GPUs de 12+ GiB (onde BF16 nativo dá OOM) |
| **Qwen4-35B-A3B** · BF16 | 105,84 GiB → **74,30 GiB** | **−29,80%** | **3,06 GiB denso** + cache LRU MoE | **23,52–25,59 tok/s** (serviço, pré-aquecido, RTX 4070) | [Protocolo e resultados v2.5.0](reports/BENCHMARK_WMAP_2_5_0.md) |

### WMap Studio 2.5.1

O motor Qwen4 mantém os pesos BF16 sem quantização e usa acumulação MoE em ordem estável. O perfil de inferência restrito exige chave de API e desativa automações do Studio. O pré-aquecimento reduz latência de cache frio e pode fixar dezenas de GiB de RAM.

- [Benchmark e limites da comparação](reports/BENCHMARK_WMAP_2_5_0.md)
- [Comparação local do Studio 2.4.2 e 2.5.1](reports/BENCHMARK_STUDIO_2_4_2_VS_2_5_1.md)
- [Guia de operação e rollback](docs/RELEASE_CANDIDATE.md)
- [Validação local do candidato](reports/release_candidate/qwen4-rc.json)

Relatórios detalhados, guias, releases, modelos publicados e vídeo demo:
- **Releases (Instaladores Linux `.deb`/`.tar.gz` & Windows `.exe`/`.zip`):** [github.com/build-source/wmap/releases](https://github.com/build-source/wmap/releases)
- **Modelos no Hugging Face (BF16 100% sem perdas):** [buildsource/Qwen4-35B-A3B-WMAP](https://huggingface.co/buildsource/Qwen4-35B-A3B-WMAP) · [buildsource/Qwen3-8B-WMAP](https://huggingface.co/buildsource/Qwen3-8B-WMAP) · [buildsource/Qwen3-4B-WMAP](https://huggingface.co/buildsource/Qwen3-4B-WMAP) · [buildsource/Qwen3-0.6B-WMAP](https://huggingface.co/buildsource/Qwen3-0.6B-WMAP)
- **Vídeo Demo do WMap Studio (1440×900 MP4):** [demo_wmap_studio.mp4](reports/demo_wmap_studio.mp4)
- [Guia de Uso Completo (Chat Web, IDEs/MCP, curl/Python, CLI `wmap`, systemd e Docker)](docs/GUIA_DE_USO.md)
- [Benchmark Oficial · Qwen4-35B-A3B (Rust + CUDA)](reports/BENCHMARK_QWEN4_35B_A3B.md)
- [Benchmark Oficial · Qwen3-4B & Qwen3-0.6B (Rust + CUDA v2/v3)](reports/BENCHMARK_RUST_CUDA_4B.md)
- [Benchmark · Kernels CUDA Otimizados `fused_opt` vs cuBLAS BF16](reports/BENCHMARK_FUSED_OPT.md)
- [Especificação do formato `.wmap` v1](docs/FORMATO_WMAP_V1.md)
- [Roadmap Futuro · Rede, Equipe, Nuvem & SaaS](docs/ROADMAP_PRODUCAO_REDE_SAAS.md)

---

## Como Funciona a Arquitetura

### 1. Formato `.wmap` e Codec WXE1 (100% Reversível Sem Perdas)
- Os pesos BF16 têm expoentes fortemente concentrados em ~7 valores dominantes. O codec **WXE1** separa sinal + mantissa (8 bits contíguos em `common`), codifica os 7 expoentes mais frequentes em **3 bits empacotados** (`codes`) e guarda os expoentes raros literalmente em `escapes`, organizados em **tiles de 256 pesos**.
- Reduz checkpoints BF16 em **~29,5% a 29,8%** (densos 2D, especialistas MoE 3D e tabelas N-gram), com restauração integral verificada por **SHA-256 byte a byte** (`wmap verify` / `wmap restore`).
- O compilador nativo em Rust (`wmap compile` com `rayon`) compila **7,5 GiB em 9,08 s** (`0,83 GiB/s`) e os **105,84 GiB do Qwen4-35B-A3B em 4m47s**.

### 2. Kernels CUDA Fundidos em Tempo Real (NVRTC `sm_89`)
Todos os kernels em [wmap_kernels.cu](engine/crates/wmap-cuda/cuda/wmap_kernels.cu) são compilados via NVRTC diretamente para a arquitetura da GPU ativa (com cache PTX em `/tmp/wmap-ptx-cache`):
- **Projeções WXE1 exatas:** `fused_opt_w16` (2 linhas/warp, `tbl64` em registradores, ≤ 40 regs, 100% ocupância), `fused_opt_w32` (grid-stride) e `fused_opt_mma16` (Tensor Core `mma.sync.aligned.m16n8k16`). Em L2 frio, vencem `F.linear`/cuBLAS BF16 em **todas as 7 projeções do Qwen3-4B (+20,4% no total da camada)** com **0 bits divergentes**.
- **Projeções WXE1 multi-token sem descompactação:** `fused_opt_w16_b2/b3/b4` e `fused_opt_w32_batch` leem os pesos WXE1 **uma única vez da VRAM** para verificar 2 a 8 tokens especulativos em paralelo (incluindo `lm_head`).
- **Atenção otimizada:** `gqa_flash_decode_split_bf16` + `reduce` (compartilha cada leitura KV entre as cabeças Q do grupo GQA com 8 splits paralelos nos SMs — **+20,7%** em `L=2048`) e **CUDA Graph nativo** com avanço de `pos`/`seq_len`/`token_id` 100% na GPU.
- **23 kernels nativos do `Qwen4-35B-A3B` (Texto + Contexto Longo + Visão 3D M-RoPE):** `rmsnorm_qwen4_bf16` (`1 + w` com grupos), `rmsnorm_gated_bf16`, `causal_conv1d_step_bf16`, `gated_delta_rule_step_f32` (**Gated DeltaNet** com estado FP32), `hc_mix_bf16` / `hc_inject_bf16` (**Hyper-Connections 4-stream**), `ple_gate_bf16`, `qsa_qk_norm_partial_rope_kv_bf16`, `qsa_qk_norm_mrope_kv_bf16` (**3D M-RoPE oficial `[11, 11, 10]`** T/H/W para OCR/tabelas/telas), `qsa_attn_gated_bf16`, `qsa_indexer_update_gpu_bf16` + `qsa_indexer_score_bf16` + `qsa_attn_sparse_gated_bf16` (**QSA Indexer 100% GPU** para contexto > 2.048 até 8k+), `moe_router_topk_bf16`, `moe_gate_up_swiglu_bf16`, `mtp_fuse_streams_bf16` e os **5 kernels ViT** (`vit_layernorm_bf16`, `vit_add_bias_bf16`, `vit_gelu_bf16`, `vit_qkv_split_rope_bf16` com Axial 2D RoPE e `vit_mha_bidir_bf16`).

### 3. Motor Híbrido RAM ↔ VRAM para Modelos Grandes em GPU Doméstica
- **Camada de VRAM (GPU NVIDIA CUDA):**
  - **3,06 GiB** para todos os pesos densos compartilhados do Qwen4 (30× DeltaNet, 10× QSA, Hyper-Connections, Shared Experts, Roteadores, PLE proj, `lm_head`, camada MTP `mtp.layers.0`, estados recorrentes e cache KV) e **streaming híbrido automático** para modelos densos grandes como `Qwen3-8B`.
  - **2-Stream DMA Overlap + Prefill 16× + Slab Pool contíguo (LRU dinâmico + partição dedicada para MTP):** um `dma_stream` dedicado com 128 CUDA Events transfere misses PCIe em paralelo com a computação dos hits, agrupando especialistas em lotes de até **16 tokens** no prefill (**26,13–27,22 tok/s**, **TTFT 558 ms**, zero `cuMemAlloc`/`cuMemFree`).
  - **Prefix Cache Multi-Turno (VRAM) + Multi-Conversa (RAM LRU 4 conversas, 0 VRAM extra):** mantém 1 slot ativo na VRAM (`0,12 ms` DtoD) e até **4 conversas completas na RAM do sistema** (estados DeltaNet/PLE/Indexer + fatias KV usadas). Mesmo alternando entre duas conversas distintas de ~550 tokens (A → B → A → B), o TTFT cai de **18,4 s → 855 ms** (**21,5× mais rápido!**).
  - **Visão Multimodal Sob Demanda (*lazy-load*) + 3D M-RoPE oficial (`[11, 11, 10]`):** **0 bytes de VRAM permanente** em modo texto; quando chega uma imagem (`image_url` OpenAI, `images` Ollama, CLI `--image` ou botão 📎 do Chat Web), carrega os 27 blocos ViT em **0,20 s** para RAM, transmite bloco a bloco (~65 MiB de pico de VRAM) e aplica **3D M-RoPE** nas camadas QSA.
  - **Produção Hardened + WMap Studio:** cancelamento instantâneo de geração (`CancelOnDropStream` + botão **Parar** na UI Web), banco **SQLite local** (histórico e imagens sem limite), gerenciador de modelos do Hugging Face, auto-updater com validação SHA-256, `stop` sequences, `max_completion_tokens`, `response_format: json_object`, fila limitada (`--max-queue`, HTTP `503`), autenticação opcional (`--api-key`), `GET /health`, `GET /metrics` (Prometheus) e **multi-modelo sob demanda** (`--models-dir`).
  - **Amostragem Completa (`SamplingParams`):** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` e `seed` em todas as APIs, CLI e Chat Web (mantendo caminho greedy + MTP de zero overhead quando `temperature = 0`).
- **RAM do Sistema (Zero-Copy `mmap` + `PinnedBuf`):**
  - **Tabela N-gram PLE (20B parâmetros, 128 shards) + `embed_tokens`:** **0 bytes de VRAM**, acesso O(1) por linha direto do `.wmap` mapeado via `mmap` (~20 µs na CPU).
  - **Pré-aquecimento `--prewarm`:** empacota e pina **100% dos especialistas MoE** em `PinnedBuf` page-locked em paralelo via `rayon`, habilitando **DMA zero-copy PCIe** direto RAM → VRAM.
- **Especulação:**
  - **Qwen3:** especulação por n-grama de contexto (`--spec-k 4..7`, até **97,5 tok/s** em código e **116,2 tok/s** em contexto longo com **0 tokens divergentes**).
  - **Qwen4:** MTP experimental, desativado no perfil validado. O **MTP nativo (`mtp.layers.0`)** (`--spec-k 1..2`, experimental) com agrupamento de especialistas compartilhados entre tokens do lote e **snapshot/rollback DtoD assíncrono** (~0,12 ms) dos estados DeltaNet/PLE.

---

## Estrutura do Repositório

```text
engine/                       # Motor nativo e compilador em Rust + CUDA C++
├── Cargo.toml                # Workspace Rust
└── crates/
    ├── wmap-format/          # Leitor zero-copy mmap, WXE1 por fatia/linha e compilador rayon
    │   └── src/{lib.rs,compiler.rs}
    ├── wmap-cuda/            # Driver API (libcuda), NVRTC, cuBLAS, PinnedBuf e kernels CUDA
    │   ├── cuda/wmap_kernels.cu
    │   └── src/lib.rs
    ├── wmap-model/           # Executores Qwen3 + Qwen4-35B-A3B (MoE LRU, DeltaNet, MTP, QSA, Vision, Sampling)
    │   └── src/{lib.rs,qwen4.rs,qwen4_mtp.rs,qwen4_vision.rs,sampling.rs}
    └── wmap-cli/             # Binário único `wmap` (compile, verify, restore, inspect, run, bench, serve, studio, agent, ide-config)
        └── src/{main.rs,server.rs,storage.rs,hub.rs,updater.rs,agent_tools.rs,agent_cli.rs,agent_runtime.rs,browser_ctrl.rs,cdp_bridge.mjs,mcp_client.rs,chat_ui.html}
install.sh                    # Instalador global a partir do código-fonte (+ systemd user)
scripts/install-release.sh    # Instalador 1-linha Linux x86_64 direto das Releases (`curl | sh`, suporta `--autostart`)
scripts/install-release.ps1   # Instalador 1-linha Windows x86_64 direto das Releases (`irm | iex`, suporta início automático)
Dockerfile                    # Container multi-stage CUDA 12.6 standalone (zero Python)
scripts/package_release.sh    # Empacotador portátil Linux x86_64 (`dist/wmap-linux-x86_64-cuda12.tar.gz`)
src/wmap/                     # Ferramentas Python/PyTorch de pesquisa, sonda de redução e validação P0/P2
tests/                        # 24 testes unitários exatos (CPU + CUDA)
reports/                      # Relatórios oficiais em Markdown e JSONs de benchmark/validação
docs/                         # Especificação técnica do formato `.wmap` v1
```

---

## Instalação Rápida (Linux & Windows — Sem Baixar o Código)

Não precisa clonar o repositório, nem instalar Rust ou Python. O binário único **`wmap`** já vem com o **motor Rust + CUDA**, o **WMap Studio** (interface web), o banco **SQLite local** e o **Gerenciador de Modelos do Hugging Face** embutidos.

> **Pré-requisito de GPU:** placa NVIDIA com driver atualizado + bibliotecas CUDA 12 (`libcublas.so.12` / `libnvrtc.so.12` no Linux ou `cublas64_12.dll` / `nvrtc64_120_0.dll` no Windows).

### 1. Instalar no Linux

**Opção A — Comando único (qualquer distro Linux x86\_64, estilo Ollama):**
```bash
curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh
```

**Opção B — Pacote `.deb` (Ubuntu, Debian, Linux Mint, Pop!\_OS — inclui ícone e janela desktop `WMap Studio` no menu de aplicativos):**
```bash
curl -fLO https://github.com/build-source/wmap/releases/latest/download/wmap_2.1.0_amd64.deb
sudo apt install ./wmap_2.1.0_amd64.deb
wmap --version
```
*(Depois de instalar o `.deb`, basta clicar em **WMap Studio** no menu de aplicativos do Linux — ou rodar `wmap-studio` — para abrir em uma janela dedicada! E o endereço `http://127.0.0.1:11434/` continua acessível simultaneamente no navegador e nas APIs Ollama/OpenAI.)*

**Opção C — Download manual (`.tar.gz`):** baixe `wmap-linux-x86_64.tar.gz` nas [GitHub Releases](https://github.com/build-source/wmap/releases), extraia e execute `./wmap serve`.

---

### 2. Instalar no Windows (x86\_64)

**Opção A — Instalador gráfico `.exe` (Next → Next → Instalar, cria atalho `WMap Studio` + opção de iniciar com o Windows):**
- Baixe **`wmap-setup-2.1.0-x86_64.exe`** nas [GitHub Releases](https://github.com/build-source/wmap/releases) e dê duplo clique!
- Já inclui opção de adicionar `wmap` ao `PATH`, criar atalho **WMap Studio** no Menu Iniciar / Área de Trabalho e iniciar automaticamente com o Windows.

**Opção B — Comando único no PowerShell (instala, adiciona ao `PATH` e cria o atalho `WMap Studio`):**
```powershell
irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
```

**Opção C — Download portátil (`.zip`):** baixe `wmap-windows-x86_64.zip` nas [GitHub Releases](https://github.com/build-source/wmap/releases), extraia e rode `wmap.exe studio` (janela) ou `wmap.exe serve` (terminal).

---

### 3. Como Iniciar e Usar — Janela Desktop, Terminal ou Navegador (Linux & Windows)

Você escolhe como abrir — todos compartilham o mesmo servidor, GPU e banco SQLite local:
1. **Como Janela Desktop (sem barra de endereço):**
   - **Ícone do sistema:** clique em **WMap Studio** no Menu de Aplicativos (Linux `.deb`) ou Menu Iniciar / Área de Trabalho (Windows `.exe` / PowerShell);
   - **Ou pela linha de comando (Linux e Windows):**
     ```bash
     wmap studio
     ```
     *(Se o servidor ainda não estiver ativo, `wmap studio` sobe o motor em segundo plano automaticamente e abre a janela!)*
2. **Pelo Terminal / PowerShell (modo servidor):**
   ```bash
   wmap serve
   ```
   *(Opcional: para usar uma pasta específica de modelos, rode `wmap serve --models-dir ./meus-modelos --port 11434`.)*
3. **Pelo Navegador (quando quiser):**
   - Abra **http://127.0.0.1:11434/** em qualquer navegador.
4. **Baixe seus modelos com 1 clique:**
   - Clique no botão **Modelos** no topo da tela para ver o catálogo do Hugging Face (`qwen3-0.6b-wmap`, `qwen3-4b-wmap`, `qwen3-8b-wmap`, `qwen4-35b-a3b-wmap`), acompanhar o download em tempo real ou excluir modelos locais com confirmação segura.
   - Assim que o download termina, o modelo já aparece automaticamente no seletor e nas APIs Ollama/OpenAI sem reiniciar o servidor!

---

### 3.5. Usar em IDEs, Modo Agente Local (estilo Codex), Controle de Chrome & Gerenciador de MCPs

A partir da **v2.0.0**, o WMap inclui **tool-calling multi-turn completo**, **contexto padrão de 16k tokens**, **Agente Local estilo Codex** (no terminal e direto no WMap Studio), **controle visual do navegador Chrome (CDP + Visão)** e **Gerenciador Visual de servidores MCP**:

#### A) Conectar o WMap à sua IDE (VS Code, Cline, Roo Code, Continue.dev, Antigravity)
Gere as configurações prontas para copiar (ou grave `~/.continue/config.yaml` automaticamente com `--write`):
```bash
wmap ide-config --ide all
wmap ide-config --ide continue --write
```
Ou configure manualmente qualquer extensão compatível com OpenAI:
- **Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:11434/v1`
- **API Key:** `wmap-local`
- **Model ID:** `qwen4-35b-a3b-wmap` *(ou `qwen3-8b-wmap` / `qwen3-4b-wmap`)*

#### B) Agente Local estilo Codex no Terminal (`wmap agent`) — funciona dentro do terminal de qualquer IDE
Três níveis de permissão com auditoria completa em SQLite:
- **`ask`** *(padrão — Mediador)*: lê arquivos livremente no projeto e pede confirmação interativa (`[s] Permitir / [t] Sempre esta ferramenta / [a] Tudo na sessão / [n] Negar`) antes de editar arquivos, rodar comandos, abrir o Chrome ou chamar MCPs;
- **`workspace`** *(Projeto)*: lê, edita arquivos e roda testes dentro da pasta do projeto automaticamente; pede confirmação para ações externas ou comandos destrutivos;
- **`full`** *(Autônomo Total)*: executa tarefas na máquina, terminal, Chrome e MCPs de ponta a ponta sem interrupções.

```bash
# Modo mediador (interativo no diretório atual — ótimo no terminal integrado da IDE)
wmap agent

# Modo projeto com controle do Chrome visível ativado
wmap agent --approval workspace --browser

# Modo autônomo em tarefa única (--prompt)
wmap agent --approval full --browser --prompt "Crie um script de teste, execute e valide o resultado"
```

#### C) Estação Completa no WMap Studio (v2.1.0)
- **Modo Agente Local (`Modo Agente`)**: ferramentas nativas (arquivos, terminal, Chrome CDP + Visão, MCPs), 3 níveis de permissão (`Mediador` / `Projeto` / `Autônomo`), cards com diffs coloridos, aprovações ao vivo e histórico de **Auditoria SQLite**.
- **Painel Lateral Multi-Abas (`Painel`)**:
  - **Navegador Interno ao Vivo**: controle interativo (URL, cliques, scroll, teclado, screenshot → Visão Qwen4) compartilhado em tempo real com o agente;
  - **Terminal & Tarefas em Segundo Plano**: execute processos longos, acompanhe logs ao vivo, envie `stdin` ou pare em 1 clique;
  - **Explorador de Arquivos**: navegue pelo projeto, visualize código e anexe qualquer arquivo ao chat como `@arquivo`;
  - **Orquestrador Multi-Agente (`Swarm`)**: equipe visual coordenada (*Planejador → Implementador → Revisor → QA Navegador*) com quadro compartilhado e aprovações ao vivo.
- **Comandos Nativos (`/`), Menções `@arquivo`, Ditado por Voz (🎤), Diagramas Mermaid & Widgets Interativos**: digite `/` no chat (`/compact`, `/browser`, `/swarm`, `/plan`, `/review`, `/learn`, `/remember`, `/undo`, `/terminal`, `/remote`, `/schedule`, `/cache`, `/mcps`) ou `@` para buscar e anexar arquivos instantaneamente.
- **Central Inteligente (`Central`)**:
  - **Cache Semântico de Contexto (SQLite WAL + FTS5 BM25)**: deduplicação SHA-256 de `/compact`, recall automático entre conversas respeitando orçamento de tokens e fatos fixados;
  - **Regras & Skills Persistentes (`/learn`)**, **Checkpoints com 1 clique para Desfazer edições**, **Automações Agendadas (`/schedule`)** e **Perfis de Workspace**.
- **Controle Remoto pelo Celular (`📱`)**: ative o servidor remoto autenticado (sem reiniciar a GPU!), escaneie o **QR Code SVG nativo** para pareamento automático (Wi-Fi LAN, Tailscale ou túnel HTTPS via `cloudflared`), aprove ações do agente e controle o PC direto do smartphone.
- **Gerenciador Visual de MCPs (`MCPs`)**: gerencie `~/.config/wmap/mcp.json` com **12 templates em 1 clique**, formulário customizado, importação JSON e teste de conexão ao vivo.

---

### 4. Iniciar Automaticamente junto com o Sistema (Opcional)

#### No Linux (`systemd --user` — 1 comando)
- **Se ainda vai instalar** (instala o `wmap` e já ativa o serviço automático):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh -s -- --autostart
  ```
- **Se já instalou via `.deb`** (apenas cria e ativa o serviço `wmap.service`):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh -s -- --only-autostart
  ```
- **Comandos úteis no Linux:**
  ```bash
  systemctl --user status wmap          # ver status
  journalctl --user -u wmap -f          # ver logs ao vivo
  systemctl --user restart wmap         # reiniciar
  systemctl --user disable --now wmap   # desativar início automático
  ```
  *(Opcional para manter ativo antes mesmo do login gráfico: `sudo loginctl enable-linger "$USER"`.)*

#### No Windows (Agendador de Tarefas via PowerShell — 1 comando)
- **Instalar já com início automático ao fazer login no Windows** (roda em segundo plano, sem janela preta aberta):
  ```powershell
  $env:WMAP_AUTOSTART=1; irm https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.ps1 | iex
  ```
- **Comandos úteis no Windows (PowerShell):**
  ```powershell
  Get-ScheduledTask -TaskName WMapServer                         # ver status
  Stop-ScheduledTask -TaskName WMapServer                        # parar agora
  Start-ScheduledTask -TaskName WMapServer                       # iniciar agora
  Unregister-ScheduledTask -TaskName WMapServer -Confirm:$false  # desativar início automático
  ```

---

## Guia para Desenvolvedores (Compilar do Código-Fonte)

### 1. Compilar do código-fonte e instalar `wmap` + serviço `systemd`
Requisitos: Rust (`cargo`), driver NVIDIA CUDA e bibliotecas `libnvrtc.so.12` / `libcublas.so.12` (detectadas automaticamente em `.venv-cuda` ou no sistema).

```bash
git clone https://github.com/build-source/wmap.git
cd wmap
cd engine && cargo build --release && cd ..

# Instala ~/.local/bin/wmap (funciona de qualquer pasta!) e ~/.config/systemd/user/wmap.service
./install.sh
```

### 2. Compilar, verificar e restaurar qualquer modelo Safetensors
```bash
# Compilar um checkpoint HuggingFace (único ou sharded, denso ou MoE) para .wmap
./engine/target/release/wmap compile data/Qwen4-35B-A3B data/artifacts/qwen4-35b-a3b-wmap \
  --model-id Qwen/Qwen4-35B-A3B --license Apache-2.0

# Inspecionar pacote .wmap
./engine/target/release/wmap inspect data/artifacts/qwen4-35b-a3b-wmap

# Validar 100% SHA-256 bit a bit de todos os shards, tensores e recursos
./engine/target/release/wmap verify data/artifacts/qwen4-35b-a3b-wmap

# Restaurar de volta aos .safetensors originais byte a byte
./engine/target/release/wmap restore data/artifacts/qwen4-35b-a3b-wmap /tmp/restored-model
```

### 3. Inferência direta no terminal (`wmap run`) e benchmark (`wmap bench`)
```bash
# Qwen4-35B-A3B (BF16 sem perdas, pré-aquecimento, geração sem MTP)
./engine/target/release/wmap run data/artifacts/qwen4-35b-a3b-wmap \
  --prompt "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nExplique como funciona a memória RAM.<|im_end|>\n<|im_start|>assistant\n<think></think>" \
  --tokens 256 --max-seq 2048 --expert-cache 1350 --prewarm --spec-k 0

# Qwen3-4B (BF16 sem perdas com especulação n-grama)
./engine/target/release/wmap run data/artifacts/qwen3-4b-wmap \
  --prompt "Explique como funciona a memória de um computador." \
  --tokens 128 --spec-k 4

# Benchmark oficial Qwen3-4B (L=512 ou L=2048)
./engine/target/release/wmap bench data/artifacts/qwen3-4b-wmap \
  --length 2048 --tokens 256 --warmups 3 --repeats 10
```

### 4. Servidor HTTP (`wmap serve`) · Chat Web Multimodal + Ollama + OpenAI + MCP/IDEs
Após rodar `./install.sh`, você pode chamar `wmap` de **qualquer diretório** (ou gerenciar pelo `systemd --user`):

```bash
# Servidor multi-modelo com Qwen4-35B-A3B carregado na largada + troca sob demanda (--models-dir, contexto 16k)
wmap serve ./models/qwen4-35b-a3b-wmap \
  --models-dir ./models \
  --port 11434 --max-seq 16384 --expert-cache 1050 --prewarm --spec-k 0 --max-queue 8 --name qwen4-35b-a3b-wmap

# Ou com autenticação obrigatória (Bearer / X-API-Key):
wmap serve ... --api-key "sua-chave-secreta"

# Gerenciar o serviço permanente systemd --user (já habilitado pelo ./install.sh):
systemctl --user status|restart|stop wmap

# Empacotar release portátil Linux (binário + libs CUDA, zero Python) ou Docker:
./scripts/package_release.sh
docker build -t wmap-server .
```

#### Endpoints disponíveis
- **Navegador (Chat Web embutido):** abra `http://127.0.0.1:11434/` (streaming em tempo real, botão **Parar** com cancelamento instantâneo na GPU, seletor multi-modelo, toggle de `<think>`, slider de **Temperatura**, botão 📎 para **anexar imagens** e contador de `tok/s`).
- **Observabilidade:** `GET /health` (JSON com modelo ativo, modelos disponíveis, fila, VRAM livre/total e uptime) e `GET /metrics` (formato **Prometheus** com requisições, tokens gerados, cancelamentos, fila, VRAM, MoE hit-rate e Prefix Cache hits/tokens poupados).
- **API Ollama:** `GET /` (`"Ollama is running"`), `GET /api/tags`, `GET /api/ps`, `POST /api/show` (`["completion", "tools", "thinking", "vision"]`), `POST /api/chat`, `POST /api/generate` (aceita JSON sem header obrigatório, `images` em base64, `options.stop`, amostragem completa, `message.thinking` separado e `tools`/`tool_calls`).
- **API OpenAI / MCP / IDEs (Cursor, Cline, Continue, Roo Code, Open WebUI):**
  - Base URL: `http://127.0.0.1:11434/v1` · API Key: qualquer string (ou o valor de `--api-key`)
  - `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming com cancelamento no drop, CORS `*`, `stop`, `max_completion_tokens`, `response_format`, erro `400` em estouro de `max_seq`, erro `503` em fila cheia, `image_url` multimodal com 3D M-RoPE, amostragem completa, `reasoning_content`, `tools` e `finish_reason: "tool_calls"`).

#### Teste rápido via `curl`
```bash
# Resposta direta (think=false)
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen4-35b-a3b-wmap",
  "stream": false,
  "think": false,
  "messages": [{"role": "user", "content": "Olá! Quem é você?"}]
}'

# Com raciocínio separado em message.thinking (think=true)
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen4-35b-a3b-wmap",
  "stream": false,
  "think": true,
  "messages": [{"role": "user", "content": "Quanto é 17 * 23?"}]
}'
```

---

## Validação de Fidelidade e Testes

- **Testes unitários Rust (`wmap-model` / `wmap-format` / `wmap-cuda`):**
  ```bash
  cd engine && cargo test --release
  ```
- **Testes unitários Python + CUDA (24/24 passando sem warnings):**
  ```bash
  PYTHONPATH=src WMAP_TEST_CUDA=1 .venv-cuda/bin/python -W error::DeprecationWarning -m unittest discover -s tests -v
  ```
- **Validação profunda de 0 bits divergentes (PyTorch CUDA vs WMap fundido):**
  - Qwen3-0.6B: [validate-deep-06b-fused-opt-tied.json](reports/validate-deep-06b-fused-opt-tied.json) — 602.832 chamadas fundidas, 0 fallbacks, **0 diffs** em 6 prompts diversos × (255 forçados + 256 livres).
  - Qwen3-4B: [validate-deep-4b-fused-opt-tied.json](reports/validate-deep-4b-fused-opt-tied.json) — **774.192 chamadas fundidas**, 0 fallbacks, **0 diffs** em logits, camadas e KV cache.
  - Motor Rust + CUDA Qwen3-4B: **64/64 IDs idênticos** ao PyTorch BF16 nativo (`--spec-k 0` e `--spec-k 4`) e **160/160 IDs idênticos** em refatoração de código (`--spec-k 0`, `4`, `7`).
  - Kernels CUDA do Qwen4-35B-A3B: todos os 8 blocos (`rmsnorm_qwen4`, `rmsnorm_gated`, `causal_conv1d`, `gated_delta_rule`, `hc_mix/inject`, `ple_gate`, `qsa_rope+attn`, `moe_router_topk`) validados contra a implementação oficial em PyTorch (`0.000000` de diferença no estado FP32 do Gated DeltaNet, Hyper-Connections, PLE, Conv1d e Roteador MoE).

---

## Histórico de Pesquisa (Etapas 0–4 em Python/PyTorch)

As ferramentas originais de pesquisa, sonda de redução cuBLAS/CUTLASS, empacotador Python e benchmark pareado AB/BA permanecem disponíveis em `src/wmap/` e `scripts/`:
- Plano original: [WMap_Plano_de_Arquitetura.md](WMap_Plano_de_Arquitetura.md)
- Revisões e proveniência de fontes: [manifests/sources.json](manifests/sources.json)
- Relatórios históricos preservados em [reports/](reports/) (incluindo `DECISAO_CUDA.md`, `DECISAO_DENSO.md`, `DIAGNOSTICO_PROJECOES.md`, `eval-paired-06b-graph-512.json`, `bench-4b-projections-opt.json`).

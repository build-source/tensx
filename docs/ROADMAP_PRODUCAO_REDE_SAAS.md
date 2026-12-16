# Roadmap Futuro · WMap em Rede, Equipe, Nuvem & SaaS

> **Estado atual (v6 — Produção Local):** o motor nativo **WMap** (Rust + CUDA, BF16 100% sem perdas) já está completo e em produção local via `systemd --user` (`Linger=yes`) na porta `11434`, substituindo o Ollama de forma drop-in para Chat Web, IDEs, MCP e scripts na própria máquina.
>
> Este documento registra o plano de evolução caso o WMap passe a atender **múltiplos usuários em rede local, equipe, VM GPU na nuvem ou operação SaaS**.

---

## Como o WMap se compara ao Ollama (Local vs. Nuvem)

- **Substituto drop-in local:** o WMap **não depende do Ollama**. Ele expõe a mesma porta (`11434`) e os mesmos endpoints (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show` e `/v1/chat/completions`), permitindo que qualquer cliente configurado para Ollama ou OpenAI funcione diretamente sobre o motor nativo WMap.
- **Uso na nuvem (Self-Hosted GPU):** tanto o Ollama quanto o WMap podem rodar em servidores/VMs com GPU na nuvem (AWS, GCP, Azure, RunPod, Vast.ai, Lambda Labs). O WMap já possui [Dockerfile](../Dockerfile) multi-stage CUDA 12.6 (zero Python) e empacotador portátil ([scripts/package_release.sh](../scripts/package_release.sh)) prontos para esse salto.

---

## Fase 1 · Acesso Seguro em Rede / VM na Nuvem (1–5 usuários)

Objetivo: expor a instância com segurança fora de `127.0.0.1` mantendo a arquitetura atual (`--max-queue`, `--api-key`, RAM Prefix Cache).

- [ ] **Reverse Proxy com HTTPS/TLS automático (Caddy ou Nginx):**
  - Manter o `wmap serve` escutando apenas em `127.0.0.1:11434`.
  - Terminar TLS no Caddy/Nginx com certificado Let's Encrypt, timeout alto para streaming SSE/NDJSON (`flush_interval -1` / `proxy_buffering off`) e limite de tamanho de corpo (para uploads de imagens multimodais).
- [ ] **Autenticação e CORS restrito:**
  - Ativar `--api-key` no `wmap.service` (ou via `EnvironmentFile=` com permissão `600`).
  - Adicionar flag `--cors-origin <url>` no `wmap serve` para restringir o `Access-Control-Allow-Origin` (hoje `*`) aos domínios autorizados.
- [ ] **Rate Limiting por IP / Chave de API:**
  - Proteção contra abuso de requisições simultâneas e prompts gigantes no proxy (ou middleware Tower no Axum).
- [ ] **Validação em Container e Segunda Máquina:**
  - Executar `docker build -t wmap-server .` e `docker run --gpus all -p 11434:11434 -v /caminho/modelos:/models wmap-server`.
  - Validar o tarball `dist/wmap-linux-x86_64-cuda12.tar.gz` em máquina Linux limpa e GPUs distintas (ex.: RTX 3090, RTX 4090, L4, A100, H100), ajustando o auto-tuning de `--expert-cache` conforme a VRAM detectada.

---

## Fase 2 · Confiabilidade Operacional & Observabilidade (Produção 24/7)

Objetivo: garantir operação ininterrupta por semanas/meses com detecção precoce de falhas.

- [ ] **Soak Test (Teste de Estresse Prolongado):**
  - Script automatizado de 12–24 horas misturando:
    - trocas de modelo (`--models-dir`),
    - prompts longos de 4k–8k (QSA Indexer GPU),
    - conversas intercaladas (RAM Prefix Cache),
    - imagens multimodais com 3D M-RoPE,
    - cancelamentos abruptos de streaming.
  - Verificar estabilidade de RSS (RAM), VRAM livre e latência p95 sem vazamentos.
- [ ] **Logs Estruturados (JSON) + Request ID:**
  - Emitir logs por requisição em JSON (`request_id`, `model`, `prompt_tokens`, `completion_tokens`, `ttft_ms`, `decode_tps`, `prefix_cache_hit`, `cancelled`, `status_code`) compatíveis com Loki / Datadog / CloudWatch.
- [ ] **Dashboards e Alertas (Prometheus + Grafana):**
  - Conectar o endpoint `GET /metrics` já existente a um stack Prometheus + Grafana.
  - Alertas recomendados:
    - `wmap_queue_rejected_total` subindo (sinal de saturação),
    - `wmap_vram_free_bytes < 300 MiB`,
    - `/health` indisponível por > 30 s.
- [ ] **CI Automatizado:**
  - Pipeline para rodar `cargo fmt --check`, `cargo clippy`, `cargo test --release` e build do container a cada commit.

---

## Fase 3 · Escala Multi-Usuário & SaaS (10+ usuários simultâneos)

Objetivo: multiplicar o throughput agregado quando dezenas de pessoas/agentes chamam a API ao mesmo tempo.

- [ ] **Continuous Batching Real (Decode em Paralelo):**
  - Hoje a GPU processa 1 geração por vez (com fila `--max-queue` e alternância de contexto via RAM Prefix Cache em ~4 ms).
  - Evoluir `Qwen4RuntimeState` para suportar `N` slots ativos simultâneos de KV Cache + estados DeltaNet/PLE na GPU (ou *paged KV cache*), agrupando tokens de múltiplos usuários na mesma passada dos kernels `fused_opt_w32_batch` e dos especialistas MoE!
  - Em modelos MoE como o `Qwen4-35B-A3B`, o batching multi-usuário reduz drasticamente o custo por token porque a leitura dos especialistas WXE1 e das projeções densas é amortizada entre todos os usuários ativos.
- [ ] **Multi-GPU (Tensor Parallel / Pipeline Parallel ou Réplicas):**
  - Em máquinas com 2+ GPUs: opção mais simples é 1 instância `wmap` por GPU atrás de um load balancer *prefix-aware* (roteando a mesma conversa sempre para o mesmo nó para maximizar hits no Prefix Cache).
  - Para modelos > 100B em BF16 puro com 100% residente em VRAM: sharding Tensor Parallel (NCCL) entre GPUs.
- [ ] **Gestão Multi-Tenant (SaaS):**
  - Múltiplas chaves de API com cotas de tokens/minuto e requisições/minuto.
  - Contabilização de uso (`prompt_tokens`, `completion_tokens`, `image_tokens`, `cached_tokens`) por tenant para auditoria ou faturamento.
  - Descoberta dinâmica (*hot-reload*) de novos pacotes `.wmap` em `--models-dir` sem reiniciar o servidor.

---

## Checklist Rápido de Decisão

| Cenário de uso | O que usar |
|---|---|
| **Uso local pessoal (1 PC, IDEs, MCP, Chat Web)** | **Configuração atual (v6)** já é ideal e completa. |
| **Pequena equipe / acesso remoto em VPS GPU** | Implementar **Fase 1** (Caddy HTTPS + `--api-key` + Docker). |
| **Produção crítica 24/7 para empresa** | Implementar **Fases 1 + 2** (Soak test + Grafana + Logs JSON). |
| **Produto SaaS com muitos usuários simultâneos** | Implementar **Fases 1 + 2 + 3** (Continuous Batching + réplicas *prefix-aware*). |

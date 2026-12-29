//! Binário único TensX em Rust + CUDA (`inspect`, `run`, `bench`, `serve`).

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod components;
mod capabilities;
mod local_auth;
mod control;
mod service;
mod command_sandbox;
mod lsp_tools;
mod programmatic_runtime;
mod session_journal;
#[cfg(windows)]
mod windows_sandbox;
mod agent_cli;
mod agent_runtime;
mod agent_tools;
mod tool_evidence;
mod browser_ctrl;
#[cfg(test)]
mod browser_mcp_matrix_tests;
mod context_cache;
mod auto_routing;
mod semantic_routing;
mod harness;
mod geographic_reference;
mod chat_cli;
mod hub;
mod hub_discovery;
mod hf_install;
mod supported_compile;
#[cfg(test)]
mod hf_test_fixture;
mod deepseek_tools;
mod kimi_tools;
mod mcp_client;
mod mistral5_tools;
mod mistral_tools;
mod model_plan;
mod remote_access;
mod server;
mod storage;
mod model_storage;
mod studio_features;
#[cfg(feature = "bundled-studio")]
mod studio_ui;
mod updater;
mod workspace_ops;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::io::{self, Write};
use std::path::PathBuf;
use tensx_format::TensxBundle;
use tensx_model::Qwen3TensxModel;

#[derive(Parser)]
#[command(name = "tensx", version, about = "Motor nativo TensX em Rust + CUDA (BF16 reversível sem perdas)")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Conversa pela API compartilhada do servidor TensX.
    Chat {
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
        #[arg(long, default_value = "auto")]
        model: String,
        /// Pergunta. Sem esta opção, lê a entrada padrão.
        #[arg(long)]
        prompt: Option<String>,
        /// Solicita raciocínio quando suportado.
        #[arg(long, conflicts_with = "no_think")]
        think: bool,
        #[arg(long)]
        no_think: bool,
        /// Emite os eventos JSON recebidos.
        #[arg(long)]
        json: bool,
    },
    /// Descreve comandos e operações administrativas em JSON para automação.
    Capabilities {
        /// Emite a referência em JSON, formato padrão deste comando.
        #[arg(long)]
        json: bool,
    },
    /// Lista arquiteturas nativas ou verifica o model_type de um config.json.
    Architectures {
        /// Configuração de origem para avaliar a compatibilidade.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Emite JSON, formato padrão deste comando.
        #[arg(long)]
        json: bool,
    },
    /// Inspeciona um checkpoint local e informa requisitos de integração.
    ModelPlan {
        /// Checkpoint Safetensors local ou pacote TensX.
        source: PathBuf,
        /// Lê também os cabeçalhos dos shards para contar tipos numéricos.
        #[arg(long)]
        headers: bool,
    },
    /// Gerencia componentes opcionais do produto.
    Component {
        #[command(subcommand)]
        action: components::ComponentCommand,
    },
    /// Administração do servidor por operações compartilhadas com o Studio.
    Admin {
        #[command(subcommand)]
        action: control::AdminCommand,
    },
    /// Servidor MCP nativo via stdin/stdout (JSON-RPC).
    Mcp {
        #[command(subcommand)]
        action: control::McpCommand,
    },
    /// Gerencia o serviço de inferência e administração em segundo plano.
    Service {
        #[command(subcommand)]
        action: service::ServiceCommand,
    },
    /// Diagnóstico local do executável e dos componentes.
    Doctor {
        /// Emite o diagnóstico em JSON, formato padrão deste comando.
        #[arg(long)]
        json: bool,
    },
    /// Compila um checkpoint Safetensors (único ou sharded, denso ou MoE) para .tensx v1 em paralelo (Rust + rayon)
    Compile {
        /// Diretório ou arquivo Safetensors de origem.
        source: PathBuf,
        /// Destino do pacote .tensx.
        dest: PathBuf,
        /// Identificador do modelo no manifesto.
        #[arg(long)]
        model_id: Option<String>,
        /// Revisão da origem registrada no manifesto.
        #[arg(long)]
        revision: Option<String>,
        /// Licença registrada no manifesto.
        #[arg(long)]
        license: Option<String>,
        /// Exige arquitetura registrada antes de compilar. Requer diretório com config.json.
        #[arg(long)]
        require_supported: bool,
    },
    /// Verifica integridade SHA-256 (100% byte-a-byte) de todos os shards, tensores e recursos de um .tensx
    Verify {
        /// Pacote .tensx a verificar.
        bundle: PathBuf,
    },
    /// Restaura um pacote .tensx de volta para os arquivos Safetensors originais (100% SHA-256)
    Restore {
        /// Pacote .tensx de origem.
        bundle: PathBuf,
        /// Diretório de destino dos Safetensors.
        dest: PathBuf,
    },
    /// Inspeciona manifesto, tensores e taxa de compressão de um pacote .tensx
    Inspect {
        /// Pacote .tensx a inspecionar.
        bundle: PathBuf,
    },
    /// Executa geração de texto em streaming direto na GPU via Rust + CUDA
    Run {
        /// Pacote .tensx para inferência.
        bundle: PathBuf,
        /// Texto de entrada para geração.
        #[arg(long, default_value = "Explique como funciona a memória de um computador.")]
        prompt: String,
        /// Limite de tokens gerados.
        #[arg(long, default_value_t = 128)]
        tokens: usize,
        /// Limite de sequência do modelo.
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        /// Verifica a integridade do pacote ao carregar.
        #[arg(long)]
        verify: bool,
        /// Desativa o uso de CUDA Graph.
        #[arg(long)]
        no_graph: bool,
        /// Continua a geração após o token de fim.
        #[arg(long)]
        no_stop_eos: bool,
        /// Exibe os IDs dos tokens gerados.
        #[arg(long)]
        print_ids: bool,
        /// Quantidade de tokens propostos por etapa especulativa.
        #[arg(long, default_value_t = 0)]
        spec_k: usize,
        /// Número de slots do cache de especialistas na GPU.
        #[arg(long, default_value_t = 1200)]
        expert_cache: usize,
        /// Pré-aquece o cache de especialistas na RAM. Pode consumir muita memória.
        #[arg(long)]
        prewarm: bool,
        /// Temperatura de amostragem. Zero usa geração gulosa.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Limite de probabilidade acumulada da amostragem.
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Limite de candidatos da amostragem. Zero desativa o limite.
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        /// Probabilidade mínima relativa ao candidato mais provável.
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        /// Penalidade por tokens já presentes.
        #[arg(long, default_value_t = 0.0)]
        presence_penalty: f32,
        /// Fator de penalidade de repetição.
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        /// Semente da amostragem.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Caminho da imagem de entrada para modelos com visão.
        #[arg(long)]
        image: Option<PathBuf>,
    },
    /// Mede velocidade (TTFT, tok/s, p95) e VRAM real no motor Rust + CUDA
    Bench {
        /// Pacote .tensx usado no benchmark.
        bundle: PathBuf,
        /// Comprimento do contexto de entrada.
        #[arg(long, default_value_t = 2048)]
        length: usize,
        /// Quantidade de tokens por medição.
        #[arg(long, default_value_t = 256)]
        tokens: usize,
        /// Número de execuções de aquecimento.
        #[arg(long, default_value_t = 3)]
        warmups: usize,
        /// Número de repetições medidas.
        #[arg(long, default_value_t = 10)]
        repeats: usize,
        /// Verifica a integridade do pacote ao carregar.
        #[arg(long)]
        verify: bool,
        /// Desativa CUDA Graph nas medições.
        #[arg(long)]
        no_graph: bool,
        /// Quantidade de tokens especulativos por etapa.
        #[arg(long, default_value_t = 0)]
        spec_k: usize,
        /// Número de slots de especialistas no cache GPU do Qwen4.
        #[arg(long, default_value_t = 1200)]
        expert_cache: usize,
        /// Prepara o cache de especialistas na RAM antes das medições do Qwen4.
        #[arg(long)]
        prewarm: bool,
        /// Arquivo JSON de saída do relatório.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Inicia servidor HTTP compatível com Ollama (/api/chat, /api/generate, /api/tags) e OpenAI (/v1/chat/completions)
    Serve {
        /// Caminho do pacote .tensx (opcional se `--models-dir` for informado)
        bundle: Option<PathBuf>,
        /// Diretório contendo múltiplos pacotes `.tensx` para servir sob demanda (troca automática pelo campo `model`)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Endereço de escuta. Fora de loopback exige chave de API.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Porta HTTP do servidor.
        #[arg(long, default_value_t = 11434)]
        port: u16,
        /// Limite de sequência do modelo.
        #[arg(long, default_value_t = 16384)]
        max_seq: usize,
        /// Nome do modelo anunciado pela API.
        #[arg(long)]
        name: Option<String>,
        /// Verifica a integridade do pacote ao carregar.
        #[arg(long)]
        verify: bool,
        /// Quantidade de tokens especulativos por etapa.
        #[arg(long, default_value_t = 0)]
        spec_k: usize,
        /// Número de slots do cache de especialistas na GPU.
        #[arg(long, default_value_t = 1050)]
        expert_cache: usize,
        /// Pré-aquece o cache de especialistas na RAM. Pode consumir muita memória.
        #[arg(long)]
        prewarm: bool,
        /// Chave de API opcional (exige `Authorization: Bearer <chave>` ou `X-API-Key` em `/api/*` e `/v1/*`)
        #[arg(long)]
        api_key: Option<String>,
        /// Desativa a interface visual, preservando a administração e as APIs.
        #[arg(long)]
        headless: bool,
        /// Expõe somente endpoints de inferência e desativa automações do Studio.
        #[arg(long)]
        inference_only: bool,
        /// Limite máximo de requisições simultâneas na fila antes de retornar HTTP 503
        #[arg(long, default_value_t = 8)]
        max_queue: usize,
        /// Caminho do banco SQLite local para histórico e imagens do TensX Studio (padrão: ~/.local/share/tensx/studio.db)
        #[arg(long)]
        db_path: Option<PathBuf>,
    },
    /// Abre o TensX Studio como janela desktop dedicada (inicia o servidor em segundo plano se necessário)
    Studio {
        /// Diretório contendo pacotes `.tensx`
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Porta do servidor usado pelo Studio.
        #[arg(long, default_value_t = 11434)]
        port: u16,
        /// Limite de sequência ao iniciar o servidor.
        #[arg(long, default_value_t = 16384)]
        max_seq: usize,
        /// Quantidade de tokens especulativos por etapa.
        #[arg(long, default_value_t = 1)]
        spec_k: usize,
        /// Número de slots do cache de especialistas na GPU.
        #[arg(long, default_value_t = 1050)]
        expert_cache: usize,
        /// Apenas abre no navegador padrão em vez de janela dedicada (--app)
        #[arg(long)]
        browser: bool,
    },
    /// Agente local estilo Codex com ferramentas de código, terminal, Chrome CDP e MCPs (interativo ou --prompt)
    Agent {
        /// Nome do modelo TensX (padrão: modelo ativo no servidor, ex: qwen4-35b-a3b-tensx)
        #[arg(long)]
        model: Option<String>,
        /// URL do servidor TensX local
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
        /// Chave de API opcional (ou defina TENSX_API_KEY / OPENAI_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        /// Modo de aprovação: ask (mediador), workspace (auto-edita projeto) ou full (autônomo total)
        #[arg(long, default_value = "ask")]
        approval: String,
        /// Diretório raiz do workspace (padrão: diretório atual)
        #[arg(long)]
        cwd: Option<PathBuf>,
        /// Habilita ferramentas de controle do navegador Chrome visível (CDP + screenshots para Visão)
        #[arg(long)]
        browser: bool,
        /// Caminho customizado do arquivo mcp.json (padrão: ~/.config/tensx/mcp.json)
        #[arg(long)]
        mcp_config: Option<PathBuf>,
        /// Executa uma única tarefa em modo não-interativo (omita para abrir REPL interativo)
        #[arg(long, short = 'p')]
        prompt: Option<String>,
        /// Retoma uma sessão local salva pelo agente.
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Máximo de passos (turnos de ferramentas) por tarefa
        #[arg(long, default_value_t = 25)]
        max_steps: usize,
        /// Exige uma chamada bem-sucedida desta ferramenta antes de gravar arquivos
        #[arg(long)]
        require_tool: Option<String>,
        /// Limita as ferramentas oferecidas ao agente, separadas por vírgula
        #[arg(long, value_delimiter = ',')]
        tools: Vec<String>,
        /// Ativa raciocínio interno (<think>) durante o planejamento
        #[arg(long, default_value_t = true)]
        think: bool,
        /// Desativa raciocínio interno (<think>)
        #[arg(long)]
        no_think: bool,
        /// Temperatura de geração
        #[arg(long, default_value_t = 0.2)]
        temperature: f32,
        /// Limite de tokens por turno do modelo
        #[arg(long, default_value_t = 2048)]
        max_tokens: usize,
    },
    /// Gera configurações prontas para conectar o TensX em IDEs (VS Code Cline/Roo/Continue, Antigravity e MCPs)
    IdeConfig {
        /// IDE alvo: all, cline, roo, continue, codex, antigravity ou mcp
        #[arg(long, default_value = "all")]
        ide: String,
        /// URL do servidor TensX local
        #[arg(long, default_value = "http://127.0.0.1:11434")]
        url: String,
        /// Nome do modelo padrão na configuração
        #[arg(long)]
        model: Option<String>,
        /// Grava automaticamente a configuração suportada (ex: ~/.continue/config.yaml com backup)
        #[arg(long)]
        write: bool,
    },
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn percentile(mut xs: Vec<f64>, p: f64) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((p / 100.0) * (xs.len().saturating_sub(1) as f64)).round() as usize;
    xs[idx.min(xs.len() - 1)]
}

fn emit_bench_report(report: serde_json::Value, output: Option<PathBuf>) -> Result<()> {
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{}", pretty);
    if let Some(path) = output {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, pretty + "\n")?;
    }
    Ok(())
}

fn bench_qwen4(
    bundle: &std::path::Path,
    length: usize,
    tokens: usize,
    warmups: usize,
    repeats: usize,
    verify: bool,
    spec_k: usize,
    expert_cache: usize,
    prewarm: bool,
) -> Result<serde_json::Value> {
    let max_seq = length.checked_add(tokens).and_then(|n| n.checked_add(16))
        .ok_or_else(|| anyhow!("Contexto excede o limite"))?;
    let model = tensx_model::qwen4::Qwen4TensxModel::load(bundle, max_seq, expert_cache, verify)?;
    let prep_start = std::time::Instant::now();
    let prewarm_stats = if prewarm { Some(model.prewarm_ram()?) } else { None };
    let preparation_seconds = prep_start.elapsed().as_secs_f64();
    let (free, total) = model.eng.mem_info()?;
    let rich = "A engenharia de compiladores para redes neurais busca explorar padrões estruturais dos pesos sem alterar a semântica numérica da inferência. Em GPUs modernas, o gargalo durante a decodificação unitária está na largura de banda entre DRAM e multiprocessadores. ";
    let base = model.tokenizer.encode(rich, false).map_err(|e| anyhow!("{}", e))?.get_ids().to_vec();
    if base.is_empty() { return Err(anyhow!("Tokenizer retornou prompt vazio")); }
    let mut ids = Vec::with_capacity(length);
    while ids.len() < length { ids.extend_from_slice(&base); }
    ids.truncate(length);

    for _ in 0..warmups {
        model.generate_mtp_greedy(&ids, tokens, false, spec_k, |_| {})?;
    }
    let mut pre_ms = Vec::with_capacity(repeats);
    let mut dec_s = Vec::with_capacity(repeats);
    let mut lats = Vec::new();
    let mut last_ids = Vec::new();
    let mut first_ids: Option<Vec<u32>> = None;
    let mut all_generated_match = true;
    let mut proposed = 0usize;
    let mut accepted = 0usize;
    let mut generated_counts = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let r = model.generate_mtp_greedy(&ids, tokens, false, spec_k, |_| {})?;
        pre_ms.push(r.prefill_seconds * 1000.0);
        dec_s.push(r.decode_seconds);
        lats.extend_from_slice(&r.token_latencies_ms);
        proposed += r.spec_proposed;
        accepted += r.spec_accepted;
        generated_counts.push(r.generated_ids.len());
        if let Some(first) = &first_ids {
            all_generated_match &= *first == r.generated_ids;
        } else {
            first_ids = Some(r.generated_ids.clone());
        }
        last_ids = r.generated_ids;
    }
    let ttft = median(pre_ms);
    let decode_seconds = median(dec_s);
    let generated = generated_counts.iter().copied().min().unwrap_or(0);
    let decode_tps = generated.saturating_sub(1) as f64 / decode_seconds.max(f64::MIN_POSITIVE);
    let p95 = if lats.is_empty() { 0.0 } else { percentile(lats, 95.0) };
    let (hits, misses, hit_rate, ram_hits, cold_ms, dma_ms) = model.expert_cache_stats();
    Ok(json!({
        "engine": "tensx-rust-cuda", "family": "qwen4_moe", "bundle": bundle.display().to_string(),
        "gpu": model.eng.device_name, "cc": [model.eng.cc.0, model.eng.cc.1],
        "spec_k": spec_k, "spec_accepted": accepted, "spec_proposed": proposed,
        "load_seconds": model.load_seconds, "prewarm": prewarm, "preparation_seconds": preparation_seconds,
        "prewarm_stats": prewarm_stats, "expert_cache_slots": expert_cache,
        "dense_vram_bytes": model.dense_vram_bytes, "free_vram_bytes": free, "total_vram_bytes": total,
        "length": length, "tokens": tokens, "generated_counts": generated_counts, "warmups": warmups, "repeats": repeats,
        "generated_ids_match_across_repeats": all_generated_match,
        "prefill_may_use_prefix_cache": true,
        "ttft_median_ms": ttft, "prefill_tokens_per_second": length as f64 / (ttft / 1000.0),
        "decode_tokens_per_second": decode_tps, "token_p95_ms": p95,
        "cache_hits": hits, "cache_misses": misses, "cache_hit_rate": hit_rate,
        "ram_hits": ram_hits, "cold_extract_ms": cold_ms, "dma_copy_ms": dma_ms,
        "generated_ids_sample": &last_ids[..last_ids.len().min(32)]
    }))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Chat { url, model, prompt, think, no_think, json } => {
            chat_cli::run(&url, &model, prompt, if think { Some(true) } else if no_think { Some(false) } else { None }, json).await?;
        }
        Command::Capabilities { json: _ } => capabilities::print_all()?,
        Command::Architectures { config, json: _ } => {
            let result = if let Some(path) = config {
                let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
                serde_json::to_value(tensx_architectures::inspect_config(&config)?)?
            } else {
                serde_json::to_value(tensx_architectures::all())?
            };
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::ModelPlan { source, headers } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&model_plan::inspect(&source, headers)?)?
            );
        }
        Command::Component { action } => components::run(action)?,
        Command::Admin { action } => control::run_admin(action).await?,
        Command::Mcp { action } => control::run_mcp(action).await?,
        Command::Service { action } => service::run(action)?,
        Command::Doctor { json: _ } => {
            println!("{}", serde_json::to_string_pretty(&components::diagnostics())?);
        }
        Command::Compile {
            source,
            dest,
            model_id,
            revision,
            license,
            require_supported,
        } => {
            if require_supported {
                if !source.is_dir() {
                    return Err(anyhow!(
                        "--require-supported exige um diretório com config.json ou params.json"
                    ));
                }
                let cfg_path = {
                    let std_cfg = source.join("config.json");
                    if std_cfg.is_file() {
                        std_cfg
                    } else {
                        source.join("params.json")
                    }
                };
                if !cfg_path.is_file() {
                    return Err(anyhow!(
                        "--require-supported exige config.json ou params.json em {}",
                        source.display()
                    ));
                }
                let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)?;
                tensx_model::validation::validate_config(&config)?;
            }
            let stats = if require_supported {
                supported_compile::compile(&source, &dest, model_id.as_deref(), revision.as_deref(), license.as_deref())?
            } else {
                tensx_format::compiler::compile_model(
                    &source, &dest, model_id.as_deref(), revision.as_deref(), license.as_deref(),
                )?
            };
            let red = 100.0 * (1.0 - stats.stored_bytes as f64 / stats.original_bytes.max(1) as f64);
            let gbps = (stats.original_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / stats.elapsed_seconds.max(1e-6);
            println!("Compilação TensX concluída com sucesso:");
            println!("  destino   : {}", dest.display());
            println!("  shards    : {}", stats.shards);
            println!("  tensores  : {} ({} comprimidos WXE1)", stats.tensors, stats.compressed_tensors);
            println!(
                "  tamanho   : {:.2} MiB (original {:.2} MiB, redução {:.2}%)",
                stats.stored_bytes as f64 / (1024.0 * 1024.0),
                stats.original_bytes as f64 / (1024.0 * 1024.0),
                red
            );
            println!("  tempo     : {:.2}s ({:.2} GiB/s)", stats.elapsed_seconds, gbps);
        }
        Command::Verify { bundle } => {
            let (shards, bytes, secs) = tensx_format::compiler::verify_or_restore(&bundle, None)?;
            let gbps = (bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / secs.max(1e-6);
            println!(
                "VERIFICAÇÃO SHA-256 OK: {} shard(s), {:.2} MiB validados bit a bit em {:.2}s ({:.2} GiB/s)",
                shards,
                bytes as f64 / (1024.0 * 1024.0),
                secs,
                gbps
            );
        }
        Command::Restore { bundle, dest } => {
            let (shards, bytes, secs) = tensx_format::compiler::verify_or_restore(&bundle, Some(&dest))?;
            println!(
                "RESTAURAÇÃO SHA-256 OK: {} shard(s), {:.2} MiB restaurados em {} ({:.2}s)",
                shards,
                bytes as f64 / (1024.0 * 1024.0),
                dest.display(),
                secs
            );
        }
        Command::Inspect { bundle } => {
            let b = TensxBundle::open(&bundle)?;
            let orig = b.total_original_bytes();
            let stored = b.total_stored_bytes();
            let red = 100.0 * (1.0 - stored as f64 / orig.max(1) as f64);
            println!("Pacote: {}", bundle.display());
            println!("  model_id : {:?}", b.model_id);
            println!("  revision : {:?}", b.revision);
            println!("  shards   : {}", b.shards.len());
            println!("  tensores : {}", b.tensors.len());
            println!("  recursos : {}", b.resources.len());
            println!(
                "  tamanho  : {:.2} MiB (original {:.2} MiB, redução {:.2}%)",
                stored as f64 / (1024.0 * 1024.0),
                orig as f64 / (1024.0 * 1024.0),
                red
            );
            if let Ok(bytes) = b.read_config_resource() {
                match serde_json::from_slice::<serde_json::Value>(&bytes)
                    .ok()
                    .and_then(|config| {
                        tensx_architectures::model_type(&config)
                            .ok()
                            .map(str::to_owned)
                    }) {
                    Some(family) => println!(
                        "  arquitetura: {} ({})",
                        family,
                        if tensx_architectures::find(&family).is_some() {
                            "executor disponível"
                        } else {
                            "sem executor"
                        }
                    ),
                    None => println!("  arquitetura: não identificada"),
                }
            }
        }
        Command::Run {
            bundle,
            prompt,
            tokens,
            max_seq,
            verify,
            no_graph,
            no_stop_eos,
            print_ids,
            spec_k,
            expert_cache,
            prewarm,
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            repetition_penalty,
            seed,
            image,
        } => {
            let sampling = tensx_model::SamplingParams {
                temperature,
                top_p,
                top_k,
                min_p,
                presence_penalty,
                repetition_penalty,
                seed,
            };
            let architecture = tensx_model::require_supported_model_type(&bundle)?;
            if architecture.executor == tensx_architectures::Executor::Qwen4Moe {
                let model = tensx_model::qwen4::Qwen4TensxModel::load(&bundle, max_seq, expert_cache, verify)?;
                if prewarm {
                    let _ = model.prewarm_ram()?;
                }
                let (free, total) = model.eng.mem_info()?;
                eprintln!(
                    "[tensx-qwen4] GPU: {} (sm_{}{}) | carga: {:.2}s | denso VRAM: {:.1} MiB | cache MoE: {} slots | mtp_k={} | temp={} | livre: {:.1}/{:.1} MiB",
                    model.eng.device_name,
                    model.eng.cc.0,
                    model.eng.cc.1,
                    model.load_seconds,
                    model.dense_vram_bytes as f64 / (1024.0 * 1024.0),
                    expert_cache,
                    spec_k,
                    temperature,
                    free as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0),
                );
                let mut prompt_ids: Vec<u32> = Vec::new();
                let mut vis_embeds: Vec<Vec<u16>> = Vec::new();
                let mut img_grids: Vec<(usize, usize)> = Vec::new();
                if let Some(img_path) = &image {
                    let raw = std::fs::read(img_path)?;
                    let (embeds, gh, gw) = model.encode_image_bytes_with_grid(&raw)?;
                    let prefix_enc = model
                        .tokenizer
                        .encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(prefix_enc.get_ids());
                    prompt_ids.push(tensx_model::qwen4_vision::VISION_START_TOKEN_ID);
                    prompt_ids.extend(std::iter::repeat(tensx_model::qwen4_vision::IMAGE_PAD_TOKEN_ID).take(embeds.len()));
                    prompt_ids.push(tensx_model::qwen4_vision::VISION_END_TOKEN_ID);
                    let suffix_str = format!("{}<|im_end|>\n<|im_start|>assistant\n<think></think>", prompt);
                    let suffix_enc = model
                        .tokenizer
                        .encode(suffix_str.as_str(), false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(suffix_enc.get_ids());
                    vis_embeds = embeds;
                    img_grids.push((gh, gw));
                } else {
                    let enc = model
                        .tokenizer
                        .encode(prompt.as_str(), false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(enc.get_ids());
                }
                let mut acc: Vec<u32> = Vec::new();
                let mut printed = 0usize;
                let ve = if vis_embeds.is_empty() { None } else { Some(vis_embeds.as_slice()) };
                let res = model.generate_mtp_controlled(
                    &prompt_ids,
                    ve,
                    &img_grids,
                    tokens,
                    !no_stop_eos,
                    spec_k,
                    &sampling,
                    None,
                    |tid| {
                        acc.push(tid);
                        if let Ok(s) = model.tokenizer.decode(&acc, true) {
                            let mut end = s.find('\u{FFFD}').unwrap_or(s.len());
                            while end > 0 && !s.is_char_boundary(end) {
                                end -= 1;
                            }
                            if end > printed && s.is_char_boundary(printed) {
                                print!("{}", &s[printed..end]);
                                let _ = io::stdout().flush();
                                printed = end;
                            }
                        }
                        true
                    },
                )?;
                println!();
                let dec_toks = res.generated_ids.len().saturating_sub(1);
                let tps = if res.decode_seconds > 0.0 {
                    dec_toks as f64 / res.decode_seconds
                } else {
                    0.0
                };
                let (hits, misses, hr, ram_hits, cold_ms, dma_ms) = model.expert_cache_stats();
                eprintln!(
                    "[tensx-qwen4] prompt={} tok | gerados={} tok | TTFT={:.2} ms | decode={:.2} tok/s | mtp={}/{} | MoE cache={}/{} ({:.1}% hit, ram_hits={}, cold={:.0}ms, dma={:.0}ms)",
                    prompt_ids.len(),
                    res.generated_ids.len(),
                    res.prefill_seconds * 1000.0,
                    tps,
                    res.spec_accepted,
                    res.spec_proposed,
                    hits,
                    hits + misses,
                    hr * 100.0,
                    ram_hits,
                    cold_ms,
                    dma_ms,
                );
                if print_ids {
                    println!("IDS={:?}", res.generated_ids);
                }
                return Ok(());
            }
            if matches!(
                architecture.executor,
                tensx_architectures::Executor::Mistral5
                    | tensx_architectures::Executor::KimiK25
                    | tensx_architectures::Executor::DeepseekV41
            ) {
                let model = tensx_model::AnyTensxModel::load(
                    &bundle,
                    max_seq,
                    verify,
                    !no_graph,
                    expert_cache,
                    prewarm,
                )?;
                let mut prompt_ids: Vec<u32> = Vec::new();
                let mut vis_embeds: Vec<Vec<u16>> = Vec::new();
                let mut img_grids: Vec<(usize, usize)> = Vec::new();
                if let Some(img_path) = &image {
                    let raw = std::fs::read(img_path)?;
                    let (embeds, gh, gw) = model.encode_image_bytes_with_grid(&raw)?;
                    let has_chat_markers = match architecture.executor {
                        tensx_architectures::Executor::Mistral5 => {
                            prompt.contains("[INST]") || prompt.contains("[/INST]")
                        }
                        tensx_architectures::Executor::KimiK25 => {
                            prompt.contains("<|im_user|>") || prompt.contains("<|im_assistant|>")
                        }
                        tensx_architectures::Executor::DeepseekV41 => {
                            prompt.contains("<｜User｜>") || prompt.contains("<｜Assistant｜>")
                        }
                        _ => true,
                    };
                    if matches!(architecture.executor, tensx_architectures::Executor::Mistral5) {
                        if !has_chat_markers {
                            let pre = model.tokenizer().encode("<s>[INST]", false).map_err(|e| anyhow!("{}", e))?;
                            prompt_ids.extend_from_slice(pre.get_ids());
                            prompt_ids.extend(model.expand_image_placeholder_ids(embeds.len(), gh, gw));
                            let suf = model.tokenizer().encode(format!("{prompt}[/INST]"), false).map_err(|e| anyhow!("{}", e))?;
                            prompt_ids.extend_from_slice(suf.get_ids());
                        } else {
                            prompt_ids.extend(model.expand_image_placeholder_ids(embeds.len(), gh, gw));
                            let enc = model.tokenizer().encode(prompt.as_str(), false).map_err(|e| anyhow!("{}", e))?;
                            prompt_ids.extend_from_slice(enc.get_ids());
                        }
                    } else if has_chat_markers {
                        if let Some((start_id, pad_id, end_id)) = model.vision_token_layout() {
                            if let Some(sid) = start_id {
                                prompt_ids.push(sid);
                            }
                            prompt_ids.extend(std::iter::repeat(pad_id).take(embeds.len()));
                            if let Some(eid) = end_id {
                                prompt_ids.push(eid);
                            }
                        }
                        let enc = model
                            .tokenizer()
                            .encode(prompt.as_str(), false)
                            .map_err(|e| anyhow!("{}", e))?;
                        prompt_ids.extend_from_slice(enc.get_ids());
                    } else if let Some((start_id, pad_id, end_id)) = model.vision_token_layout() {
                        let (prefix, mid_suffix, tail) = match architecture.executor {
                            tensx_architectures::Executor::KimiK25 => (
                                "<|im_user|>user<|im_middle|><|media_begin|>image<|media_content|>",
                                format!("<|media_end|>{prompt}<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>"),
                                "",
                            ),
                            tensx_architectures::Executor::DeepseekV41 => (
                                "<｜begin▁of▁sentence｜><｜User｜>",
                                format!("{prompt}<｜Assistant｜></think>"),
                                "",
                            ),
                            _ => ("", prompt.clone(), ""),
                        };
                        if !prefix.is_empty() {
                            let pre_enc = model
                                .tokenizer()
                                .encode(prefix, false)
                                .map_err(|e| anyhow!("{}", e))?;
                            prompt_ids.extend_from_slice(pre_enc.get_ids());
                        }
                        if let Some(sid) = start_id {
                            prompt_ids.push(sid);
                        }
                        prompt_ids.extend(std::iter::repeat(pad_id).take(embeds.len()));
                        if let Some(eid) = end_id {
                            prompt_ids.push(eid);
                        }
                        let suf_enc = model
                            .tokenizer()
                            .encode(mid_suffix.as_str(), false)
                            .map_err(|e| anyhow!("{}", e))?;
                        prompt_ids.extend_from_slice(suf_enc.get_ids());
                        if !tail.is_empty() {
                            let tail_enc = model
                                .tokenizer()
                                .encode(tail, false)
                                .map_err(|e| anyhow!("{}", e))?;
                            prompt_ids.extend_from_slice(tail_enc.get_ids());
                        }
                    } else {
                        let enc = model
                            .tokenizer()
                            .encode(prompt.as_str(), false)
                            .map_err(|e| anyhow!("{}", e))?;
                        prompt_ids.extend_from_slice(enc.get_ids());
                    }
                    vis_embeds = embeds;
                    img_grids.push((gh, gw));
                } else {
                    let enc = model
                        .tokenizer()
                        .encode(prompt.as_str(), false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(enc.get_ids());
                }
                let mut acc: Vec<u32> = Vec::new();
                let mut printed = 0usize;
                let ve = if vis_embeds.is_empty() { None } else { Some(vis_embeds.as_slice()) };
                let res = model.generate_controlled_with_progress(
                    &prompt_ids,
                    ve,
                    &img_grids,
                    tokens,
                    !no_stop_eos,
                    spec_k,
                    &sampling,
                    None,
                    None,
                    |tid| {
                        acc.push(tid);
                        if let Ok(s) = model.tokenizer().decode(&acc, true) {
                            let mut end = s.find('\u{FFFD}').unwrap_or(s.len());
                            while end > 0 && !s.is_char_boundary(end) {
                                end -= 1;
                            }
                            if end > printed && s.is_char_boundary(printed) {
                                print!("{}", &s[printed..end]);
                                let _ = io::stdout().flush();
                                printed = end;
                            }
                        }
                        true
                    },
                )?;
                println!();
                let dec_toks = res.generated_ids.len().saturating_sub(1);
                let tps = if res.decode_seconds > 0.0 {
                    dec_toks as f64 / res.decode_seconds
                } else {
                    0.0
                };
                let metrics = model.metrics_snapshot();
                eprintln!(
                    "[tensx-{}] GPU: {} | prompt={} tok | gerados={} tok | TTFT={:.2} ms | decode={:.2} tok/s | MoE cache={}/{}",
                    model.family(),
                    model.gpu_name(),
                    prompt_ids.len(),
                    res.generated_ids.len(),
                    res.prefill_seconds * 1000.0,
                    tps,
                    metrics.moe_hits,
                    metrics.moe_hits + metrics.moe_misses,
                );
                if print_ids {
                    println!("IDS={:?}", res.generated_ids);
                }
                return Ok(());
            }
            let model = match architecture.executor {
                tensx_architectures::Executor::Qwen3 => {
                    Qwen3TensxModel::load(&bundle, max_seq, verify, !no_graph)?
                }
                tensx_architectures::Executor::Mistral3Text => {
                    Qwen3TensxModel::load_ministral(&bundle, max_seq, verify, !no_graph)?
                }
                _ => return Err(anyhow!("Executor sem rota de execução CLI")),
            };
            let (free, total) = model.eng.mem_info()?;
            eprintln!(
                "[tensx-rust] GPU: {} (sm_{}{}) | carga: {:.2}s | pesos VRAM: {:.1} MiB | KV: {:.1} MiB | livre: {:.1}/{:.1} MiB | graph={} | spec_k={}",
                model.eng.device_name,
                model.eng.cc.0,
                model.eng.cc.1,
                model.load_seconds,
                model.weight_vram_bytes as f64 / (1024.0 * 1024.0),
                model.kv.nbytes() as f64 / (1024.0 * 1024.0),
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
                !no_graph,
                spec_k
            );
            let mut prompt_ids: Vec<u32> = Vec::new();
            let mut vis_embeds: Vec<Vec<u16>> = Vec::new();
            if let (tensx_architectures::Executor::Mistral3Text, Some(img_path)) =
                (architecture.executor, &image)
            {
                let raw = std::fs::read(img_path)?;
                let (embeds, mh, mw) = model.encode_image_bytes_with_grid(&raw)?;
                let img_tok_id = model
                    .image_token_id()
                    .unwrap_or(tensx_model::ministral_vision::IMAGE_TOKEN_ID);
                let img_tokens =
                    tensx_model::ministral_vision::expand_image_tokens(img_tok_id, mh, mw);
                if prompt.contains("[INST]") {
                    prompt_ids.extend_from_slice(&img_tokens);
                    let enc = model
                        .tokenizer
                        .encode(prompt.as_str(), false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(enc.get_ids());
                } else {
                    let prefix_enc = model
                        .tokenizer
                        .encode("<s>[INST]", false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(prefix_enc.get_ids());
                    prompt_ids.extend_from_slice(&img_tokens);
                    let suffix = format!("{prompt}[/INST]");
                    let suffix_enc = model
                        .tokenizer
                        .encode(suffix.as_str(), false)
                        .map_err(|e| anyhow!("{}", e))?;
                    prompt_ids.extend_from_slice(suffix_enc.get_ids());
                }
                vis_embeds = embeds;
            } else {
                let enc = model
                    .tokenizer
                    .encode(prompt.as_str(), false)
                    .map_err(|e| anyhow!("{}", e))?;
                prompt_ids.extend_from_slice(enc.get_ids());
            }
            let ve = if vis_embeds.is_empty() {
                None
            } else {
                Some(vis_embeds.as_slice())
            };
            let mut acc: Vec<u32> = Vec::new();
            let mut printed = 0usize;
            let res = model.generate_controlled_with_progress(
                &prompt_ids,
                ve,
                tokens,
                !no_stop_eos,
                spec_k,
                &sampling,
                None,
                None,
                |tid| {
                    acc.push(tid);
                    if let Ok(s) = model.tokenizer.decode(&acc, true) {
                        let mut end = s.find('\u{FFFD}').unwrap_or(s.len());
                        while end > 0 && !s.is_char_boundary(end) {
                            end -= 1;
                        }
                        if end > printed && s.is_char_boundary(printed) {
                            print!("{}", &s[printed..end]);
                            let _ = io::stdout().flush();
                            printed = end;
                        }
                    }
                    true
                },
            )?;
            println!();
            let dec_toks = res.generated_ids.len().saturating_sub(1);
            let tps = if res.decode_seconds > 0.0 {
                dec_toks as f64 / res.decode_seconds
            } else {
                0.0
            };
            eprintln!(
                "[tensx-rust] prompt={} tok | gerados={} tok | TTFT={:.2} ms | decode={:.2} tok/s | spec={}/{}",
                prompt_ids.len(),
                res.generated_ids.len(),
                res.prefill_seconds * 1000.0,
                tps,
                res.spec_accepted,
                res.spec_proposed
            );
            if print_ids {
                println!("IDS={:?}", res.generated_ids);
            }
        }
        Command::Bench {
            bundle,
            length,
            tokens,
            warmups,
            repeats,
            verify,
            no_graph,
            spec_k,
            expert_cache,
            prewarm,
            output,
        } => {
            if length == 0 || tokens < 2 || repeats == 0 {
                return Err(anyhow!("length e repeats devem ser positivos e tokens deve ser pelo menos 2"));
            }
            let architecture = tensx_model::require_supported_model_type(&bundle)?;
            if architecture.executor == tensx_architectures::Executor::Qwen4Moe {
                if no_graph {
                    return Err(anyhow!("--no-graph se aplica ao Qwen3; no Qwen4 o grafo experimental é controlado por TENSX_MOE_GRAPH"));
                }
                let report = bench_qwen4(&bundle, length, tokens, warmups, repeats, verify, spec_k, expert_cache, prewarm)?;
                emit_bench_report(report, output)?;
                return Ok(());
            }
            if prewarm {
                return Err(anyhow!("--prewarm se aplica ao Qwen4 MoE"));
            }
            let max_seq = length + tokens + 16;
            if matches!(
                architecture.executor,
                tensx_architectures::Executor::Mistral5
                    | tensx_architectures::Executor::KimiK25
                    | tensx_architectures::Executor::DeepseekV41
            ) {
                let model = tensx_model::AnyTensxModel::load(
                    &bundle,
                    max_seq,
                    verify,
                    !no_graph,
                    expert_cache,
                    prewarm,
                )?;
                let rich = "A engenharia de compiladores para redes neurais busca explorar padrões estruturais dos pesos sem alterar a semântica numérica da inferência. ";
                let base = model
                    .tokenizer()
                    .encode(rich, false)
                    .map_err(|e| anyhow!("{}", e))?
                    .get_ids()
                    .to_vec();
                let mut ids = Vec::with_capacity(length);
                while ids.len() < length {
                    ids.extend_from_slice(&base);
                }
                ids.truncate(length);
                for _ in 0..warmups {
                    let _ = model.generate_speculative_greedy(&ids, tokens, false, spec_k, |_| {})?;
                }
                let mut pre_ms = Vec::with_capacity(repeats);
                let mut dec_s = Vec::with_capacity(repeats);
                let mut all_lats = Vec::with_capacity(repeats * (tokens - 1));
                let mut last_ids = Vec::new();
                for _ in 0..repeats {
                    let r = model.generate_speculative_greedy(&ids, tokens, false, spec_k, |_| {})?;
                    pre_ms.push(r.prefill_seconds * 1000.0);
                    dec_s.push(r.decode_seconds);
                    all_lats.extend_from_slice(&r.token_latencies_ms);
                    last_ids = r.generated_ids;
                }
                let ttft_med = median(pre_ms);
                let dec_med_s = median(dec_s);
                let metrics = model.metrics_snapshot();
                let report = json!({
                    "engine": "tensx-rust-cuda",
                    "family": model.family(),
                    "bundle": bundle.display().to_string(),
                    "gpu": model.gpu_name(),
                    "prompt_tokens": length,
                    "generated_tokens": last_ids.len(),
                    "ttft_ms_median": ttft_med,
                    "decode_tok_s_median": (tokens - 1) as f64 / dec_med_s,
                    "prefill_tok_s_median": length as f64 / (ttft_med / 1000.0),
                    "p95_token_ms": percentile(all_lats, 95.0),
                    "moe_hits": metrics.moe_hits,
                    "moe_misses": metrics.moe_misses,
                    "vram_bytes": model.vram_bytes(),
                });
                emit_bench_report(report, output)?;
                return Ok(());
            }
            let model = match architecture.executor {
                tensx_architectures::Executor::Qwen3 => {
                    Qwen3TensxModel::load(&bundle, max_seq, verify, !no_graph)?
                }
                tensx_architectures::Executor::Mistral3Text => {
                    Qwen3TensxModel::load_ministral(&bundle, max_seq, verify, !no_graph)?
                }
                _ => return Err(anyhow!("Executor sem rota de execução CLI")),
            };
            let (free, total) = model.eng.mem_info()?;
            let rich = "A engenharia de compiladores para redes neurais busca explorar padrões estruturais dos pesos sem alterar a semântica numérica da inferência. Em GPUs modernas, o gargalo durante a decodificação unitária está na largura de banda entre DRAM e multiprocessadores. ";
            let base = model
                .tokenizer
                .encode(rich, false)
                .map_err(|e| anyhow!("{}", e))?
                .get_ids()
                .to_vec();
            let mut ids = Vec::with_capacity(length);
            while ids.len() < length {
                ids.extend_from_slice(&base);
            }
            ids.truncate(length);

            for _ in 0..warmups {
                let _ = model.generate_speculative_greedy(&ids, tokens, false, spec_k, |_| {})?;
            }
            let mut pre_ms = Vec::with_capacity(repeats);
            let mut dec_s = Vec::with_capacity(repeats);
            let mut all_lats = Vec::with_capacity(repeats * (tokens - 1));
            let mut last_ids = Vec::new();
            let mut tot_prop = 0usize;
            let mut tot_acc = 0usize;
            for _ in 0..repeats {
                let r = model.generate_speculative_greedy(&ids, tokens, false, spec_k, |_| {})?;
                pre_ms.push(r.prefill_seconds * 1000.0);
                dec_s.push(r.decode_seconds);
                all_lats.extend_from_slice(&r.token_latencies_ms);
                tot_prop += r.spec_proposed;
                tot_acc += r.spec_accepted;
                last_ids = r.generated_ids;
            }
            let ttft_med = median(pre_ms);
            let dec_med_s = median(dec_s);
            let decode_tps = (tokens - 1) as f64 / dec_med_s;
            let prefill_tps = length as f64 / (ttft_med / 1000.0);
            let p95_ms = percentile(all_lats, 95.0);

            let report = json!({
                "engine": "tensx-rust-cuda",
                "bundle": bundle.display().to_string(),
                "gpu": model.eng.device_name,
                "cc": [model.eng.cc.0, model.eng.cc.1],
                "cuda_graph": !no_graph,
                "spec_k": spec_k,
                "spec_accepted": tot_acc,
                "spec_proposed": tot_prop,
                "load_seconds": model.load_seconds,
                "weight_vram_bytes": model.weight_vram_bytes,
                "kv_cache_vram_bytes": model.kv.nbytes(),
                "free_vram_bytes": free,
                "total_vram_bytes": total,
                "length": length,
                "tokens": tokens,
                "warmups": warmups,
                "repeats": repeats,
                "ttft_median_ms": ttft_med,
                "prefill_tokens_per_second": prefill_tps,
                "decode_tokens_per_second": decode_tps,
                "token_p95_ms": p95_ms,
                "generated_ids_sample": &last_ids[..last_ids.len().min(32)],
            });
            let pretty = serde_json::to_string_pretty(&report)?;
            println!("{}", pretty);
            if let Some(out_path) = output {
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(out_path, pretty + "\n")?;
            }
        }
        Command::Serve {
            bundle,
            models_dir,
            host,
            port,
            max_seq,
            name,
            verify,
            spec_k,
            expert_cache,
            prewarm,
            inference_only,
            headless,
            api_key,
            max_queue,
            db_path,
        } => {
            let api_key = api_key.or_else(|| std::env::var("TENSX_API_KEY").ok())
                .filter(|key| !key.trim().is_empty());
            if host != "localhost"
                && !host.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
                && !api_key.as_ref().is_some_and(|key| key.len() >= 24 && !key.chars().any(char::is_whitespace)) {
                return Err(anyhow!("Escuta fora de loopback exige TENSX_API_KEY com pelo menos 24 caracteres"));
            }
            if inference_only && api_key.is_none() {
                return Err(anyhow!("--inference-only exige TENSX_API_KEY ou --api-key"));
            }
            if inference_only && spec_k != 0 {
                return Err(anyhow!("--inference-only exige --spec-k 0 nesta versão"));
            }
            if inference_only && (bundle.is_none() || models_dir.is_some() || max_seq < 2) {
                return Err(anyhow!("--inference-only exige um bundle explícito, sem --models-dir, e --max-seq >= 2"));
            }
            let effective_models_dir = models_dir
                .clone()
                .or_else(|| bundle.as_ref().and_then(|p| p.parent().map(|d| d.to_path_buf())))
                .unwrap_or_else(|| {
                    storage::default_db_path()
                        .parent()
                        .map(|p| p.join("models"))
                        .unwrap_or_else(|| PathBuf::from("models"))
                });
            let _ = std::fs::create_dir_all(&effective_models_dir);
            if !inference_only && (models_dir.is_some() || bundle.is_none()) {
                model_storage::prepare(&effective_models_dir).await;
            }
            let srv_cfg = server::ServerConfig {
                host,
                port,
                spec_k,
                max_seq,
                expert_cache,
                prewarm,
                inference_only,
                headless,
                verify,
                api_key,
                max_queue,
                db_path,
                models_dir: effective_models_dir.clone(),
            };
            let mut catalog: Vec<server::DiscoveredModel> = Vec::new();
            if !inference_only {
                if let Ok(found) = server::discover_models_in_dir(&effective_models_dir) {
                    catalog.extend(found);
                }
            }
            let initial_model = if let Some(b_path) = bundle {
                let model_name = name.unwrap_or_else(|| {
                    b_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("tensx-model")
                        .to_string()
                });
                let model = tensx_model::AnyTensxModel::load(&b_path, max_seq, verify, true, expert_cache, prewarm)?;
                let size_bytes = TensxBundle::open(&b_path).map(|b| b.total_stored_bytes()).unwrap_or(0);
                let family = model.family().to_string();
                if !catalog.iter().any(|c| c.name == model_name) {
                    catalog.insert(
                        0,
                        server::DiscoveredModel {
                            name: model_name.clone(),
                            path: b_path,
                            size_bytes,
                            family,
                            supported: true,
                            vision: model.has_vision(),
                            reasoning: model.mistral_reasoning_system().is_some(),
                        },
                    );
                }
                Some((model_name, model))
            } else if let Some(first) = catalog.iter().filter(|m| m.supported)
                .min_by(|a, b| a.size_bytes.cmp(&b.size_bytes)
                    .then_with(|| a.reasoning.cmp(&b.reasoning))
                    .then_with(|| a.name.cmp(&b.name))).cloned() {
                let model = tensx_model::AnyTensxModel::load(&first.path, max_seq, verify, true, expert_cache, prewarm)?;
                Some((first.name, model))
            } else {
                eprintln!(
                    "[tensx-server] Nenhum modelo .tensx encontrado em {} — abra o TensX Studio para baixar do Hugging Face.",
                    effective_models_dir.display()
                );
                None
            };
            server::serve_http(initial_model, catalog, srv_cfg).await?;
        }
        Command::Studio {
            models_dir,
            port,
            max_seq,
            spec_k,
            expert_cache,
            browser,
        } => {
            if !components::studio_available() {
                return Err(anyhow!("Studio indisponível. Execute tensx component install studio."));
            }
            launch_studio_window(models_dir, port, max_seq, spec_k, expert_cache, browser).await?;
        }
        Command::Agent {
            model,
            url,
            api_key,
            approval,
            cwd,
            browser,
            mcp_config,
            prompt,
            resume,
            max_steps,
            require_tool,
            tools,
            think,
            no_think,
            temperature,
            max_tokens,
        } => {
            let cwd_path = match cwd {
                Some(p) => p,
                None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            };
            let opts = agent_cli::AgentCliOptions {
                model,
                url,
                api_key,
                approval: agent_tools::ApprovalMode::from_str_lossy(&approval),
                cwd: cwd_path,
                enable_browser: browser,
                mcp_config,
                prompt,
                resume,
                max_steps,
                require_tool,
                tools,
                enable_thinking: think && !no_think,
                temperature,
                max_tokens,
            };
            agent_cli::run_agent_cli(opts).await?;
        }
        Command::IdeConfig {
            ide,
            url,
            model,
            write,
        } => {
            agent_cli::run_ide_config(&ide, &url, model.as_deref(), write)?;
        }
    }
    Ok(())
}

async fn is_server_healthy(port: u16) -> bool {
    let url = format!("http://127.0.0.1:{}/health", port);
    let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(900))
        .build()
    else {
        return false;
    };
    matches!(client.get(&url).send().await, Ok(r) if r.status().is_success())
}

async fn launch_studio_window(
    models_dir: Option<PathBuf>,
    port: u16,
    max_seq: usize,
    spec_k: usize,
    expert_cache: usize,
    prefer_browser: bool,
) -> Result<()> {
    let storage_models_dir = models_dir.clone().unwrap_or_else(|| {
        storage::default_db_path()
            .parent()
            .map(|p| p.join("models"))
            .unwrap_or_else(|| PathBuf::from("models"))
    });
    model_storage::prepare(&storage_models_dir).await;
    let url = format!("http://127.0.0.1:{}/", port);
    if !is_server_healthy(port).await {
        let effective_models_dir = models_dir.unwrap_or_else(|| {
            storage::default_db_path()
                .parent()
                .map(|p| p.join("models"))
                .unwrap_or_else(|| PathBuf::from("models"))
        });
        let _ = std::fs::create_dir_all(&effective_models_dir);

        let log_path = storage::default_db_path()
            .parent()
            .map(|p| p.join("tensx-studio.log"))
            .unwrap_or_else(|| PathBuf::from("tensx-studio.log"));
        if let Some(parent) = log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        let mut started_via_systemd = false;
        #[cfg(target_os = "linux")]
        {
            if let Ok(out) = std::process::Command::new("systemctl")
                .args(["--user", "list-unit-files", "tensx.service"])
                .output()
            {
                if String::from_utf8_lossy(&out.stdout).contains("tensx.service") {
                    if let Ok(st) = std::process::Command::new("systemctl")
                        .args(["--user", "start", "tensx.service"])
                        .status()
                    {
                        started_via_systemd = st.success();
                    }
                }
            }
        }

        if !started_via_systemd {
            let exe = std::env::current_exe()?;
            let log_out = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)
                .ok();
            let log_err = log_out.as_ref().and_then(|f| f.try_clone().ok());

            let mut cmd = std::process::Command::new(exe);
            cmd.args([
                "serve",
                "--models-dir",
                &effective_models_dir.display().to_string(),
                "--port",
                &port.to_string(),
                "--max-seq",
                &max_seq.to_string(),
                "--expert-cache",
                &expert_cache.to_string(),
                "--prewarm",
                "--spec-k",
                &spec_k.to_string(),
                "--max-queue",
                "8",
            ])
            .stdin(std::process::Stdio::null());

            if let Some(f) = log_out {
                cmd.stdout(std::process::Stdio::from(f));
            } else {
                cmd.stdout(std::process::Stdio::null());
            }
            if let Some(f) = log_err {
                cmd.stderr(std::process::Stdio::from(f));
            } else {
                cmd.stderr(std::process::Stdio::null());
            }

            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                const DETACHED_PROCESS: u32 = 0x0000_0008;
                cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
            }

            let _ = cmd.spawn()?;
        }

        // Aguarda o servidor responder (até ~25s)
        for _ in 0..50 {
            if is_server_healthy(port).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }

    open_studio_ui(&url, prefer_browser);
    println!("TensX Studio aberto em {}", url);
    Ok(())
}

fn open_studio_ui(url: &str, prefer_browser: bool) {
    let app_arg = format!("--app={}", url);
    let profile_dir = storage::default_db_path()
        .parent()
        .map(|p| p.join("studio-profile"))
        .unwrap_or_else(|| PathBuf::from("studio-profile"));
    let _ = std::fs::create_dir_all(&profile_dir);
    let profile_arg = format!("--user-data-dir={}", profile_dir.display());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        if !prefer_browser {
            let mut candidates: Vec<PathBuf> = vec![
                PathBuf::from(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                PathBuf::from(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
                PathBuf::from(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                PathBuf::from(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
                PathBuf::from(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
            ];
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                candidates.push(PathBuf::from(&local).join(r"Google\Chrome\Application\chrome.exe"));
                candidates.push(PathBuf::from(&local).join(r"BraveSoftware\Brave-Browser\Application\brave.exe"));
            }
            for bin in &candidates {
                if bin.is_file() {
                    if std::process::Command::new(bin)
                        .args([
                            app_arg.as_str(),
                            profile_arg.as_str(),
                            "--window-size=1360,860",
                            "--no-first-run",
                            "--no-default-browser-check",
                        ])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                        .is_ok()
                    {
                        return;
                    }
                }
            }
            for bin in ["msedge.exe", "chrome.exe", "brave.exe"] {
                if std::process::Command::new(bin)
                    .args([
                        app_arg.as_str(),
                        profile_arg.as_str(),
                        "--window-size=1360,860",
                        "--no-first-run",
                        "--no-default-browser-check",
                    ])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .is_ok()
                {
                    return;
                }
            }
        }
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }

    #[cfg(not(windows))]
    {
        if !prefer_browser {
            for bin in [
                "google-chrome",
                "google-chrome-stable",
                "chromium",
                "chromium-browser",
                "brave-browser",
                "microsoft-edge",
                "microsoft-edge-stable",
                "vivaldi",
                "vivaldi-stable",
            ] {
                if std::process::Command::new(bin)
                    .args([
                        app_arg.as_str(),
                        profile_arg.as_str(),
                        "--class=tensx-studio",
                        "--name=tensx-studio",
                        "--window-size=1360,860",
                        "--no-first-run",
                        "--no-default-browser-check",
                    ])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .is_ok()
                {
                    return;
                }
            }
        }
        let _ = std::process::Command::new("xdg-open")
            .arg(url)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
}

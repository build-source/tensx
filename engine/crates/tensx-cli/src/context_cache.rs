//! Intelligent Context Cache & Semantic Memory Engine (SQLite WAL + FTS5 BM25).
//!
//! Armazenado em `~/.local/share/tensx/context_cache.db` (banco WAL dedicado ao lado
//! de `studio.db` para zero contenção de lock com escritas de mensagens do chat).
//!
//! Recursos principais:
//! - Cache de compactação de conversas deduplicado por SHA-256 (`compaction_cache`)
//! - Memória semântica cross-conversa e por escopo de projeto (`memory_chunks`)
//! - Índice FTS5 com `unicode61 remove_diacritics 2` e ranking BM25 + boost por pin/recência/escopo
//! - Fallback automático para busca `LIKE` caso o ambiente não disponha de FTS5
//! - Métricas cumulativas de hits e tokens economizados (`cache_stats`)

use anyhow::{anyhow, bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_UNPINNED_CHUNKS: i64 = 2_000;
const MAX_FTS_QUERY_TERMS: usize = 16;
const MAX_PINNED_INJECTED: usize = 2;
const AUTO_EXTRACT_MIN_CHARS: usize = 120;
const AUTO_EXTRACT_MAX_EXCERPT_CHARS: usize = 600;
const AUTO_EXTRACT_MAX_TITLE_CHARS: usize = 96;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Caminho padrão do banco SQLite de cache de contexto e memória semântica.
///
/// - Unix: `~/.local/share/tensx/context_cache.db` (respeitando `XDG_DATA_HOME` se definido)
/// - Windows: `%LOCALAPPDATA%\tensx\context_cache.db`
pub fn default_context_cache_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("tensx").join("context_cache.db");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("context_cache.db");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("tensx")
                    .join("context_cache.db");
            }
        }
    }
    PathBuf::from("tensx-context-cache.db")
}

/// Estimativa rápida de tokens: `(chars + 3) / 4`, mínimo 1 para textos não vazios.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    ((text.chars().count() + 3) / 4).max(1)
}

/// Calcula o hash SHA-256 em hexadecimal (lowercase) de um texto.
pub fn hash_text(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn extract_message_plain_text(msg: &serde_json::Value) -> String {
    match msg.get("content") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|item| {
                item.get("text")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| item.get("content").and_then(serde_json::Value::as_str))
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn clean_user_snippet_for_focus(raw: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut in_injected_block = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("--- Arquivo @") || t.starts_with("[Memórias relevantes") || t.starts_with("<contexto_") {
            in_injected_block = true;
            continue;
        }
        if in_injected_block {
            if t.starts_with("--- Fim") || t.starts_with("</contexto_") {
                in_injected_block = false;
            }
            continue;
        }
        if t.is_empty()
            || t.starts_with("[Contexto compactado]")
            || t.starts_with("### Contexto Compactado")
            || t.starts_with("/compact")
        {
            continue;
        }
        lines.push(t);
    }
    lines
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_trivial_ack(text: &str) -> bool {
    let folded = strip_diacritics_pt(text)
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .trim()
        .to_string();
    if folded.chars().count() < 16 {
        return matches!(
            folded.as_str(),
            "" | "s"
                | "n"
                | "ok"
                | "oi"
                | "ola"
                | "alo"
                | "opa"
                | "eai"
                | "e ai"
                | "hi"
                | "hey"
                | "hello"
                | "sim"
                | "nao"
                | "faca"
                | "pode"
                | "beleza"
                | "blz"
                | "valeu"
                | "vlw"
                | "obrigado"
                | "obrigada"
                | "continue"
                | "continua"
                | "vai"
                | "bora"
                | "perfeito"
                | "certo"
                | "show"
                | "top"
                | "teste"
                | "test"
                | "bom dia"
                | "boa tarde"
                | "boa noite"
                | "tudo bem"
        );
    }
    false
}

fn looks_like_file_or_route(token: &str) -> Option<String> {
    let cleaned = token
        .trim_matches(|c: char| matches!(c, '`' | '\'' | '"' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ':' | '!' | '?'))
        .trim_start_matches('@');
    if cleaned.len() < 4 || cleaned.len() > 80 {
        return None;
    }
    if cleaned.starts_with("http://") || cleaned.starts_with("https://") {
        return None;
    }
    if cleaned.starts_with("/api/") || cleaned.starts_with("/v1/") {
        return Some(cleaned.to_string());
    }
    let lower = cleaned.to_ascii_lowercase();
    let exts = [
        ".rs", ".cu", ".c", ".cpp", ".h", ".hpp", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".py",
        ".go", ".java", ".html", ".css", ".scss", ".json", ".toml", ".yaml", ".yml", ".sql",
        ".md", ".sh", ".ps1", ".deb", ".tensx", ".env",
    ];
    if exts.iter().any(|ext| lower.ends_with(ext)) && cleaned.chars().any(|c| c.is_alphabetic()) {
        // Prefere o basename + último diretório para manter conciso
        let normalized = cleaned.replace('\\', "/");
        let short = if let Some((parent, name)) = normalized.rsplit_once('/') {
            if let Some((_, dir)) = parent.rsplit_once('/') {
                format!("{}/{}", dir, name)
            } else if !parent.is_empty() && parent != "." {
                format!("{}/{}", parent, name)
            } else {
                name.to_string()
            }
        } else {
            normalized
        };
        return Some(short);
    }
    None
}

/// Analisa automaticamente o histórico da conversa em Rust (< 1 ms, sem chamada extra à GPU)
/// e sintetiza um foco conciso e relevante quando o usuário executa `/compact` sem informar `[foco]`.
pub fn infer_auto_compaction_focus(messages: &[serde_json::Value]) -> String {
    let mut non_system: Vec<(&str, String)> = Vec::new();
    for msg in messages {
        let role = msg
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("user");
        if role == "system" {
            continue;
        }
        let text = extract_message_plain_text(msg);
        if !text.trim().is_empty() {
            non_system.push((role, text));
        }
    }

    if non_system.is_empty() {
        return "estado atual da conversa, decisões e próximos passos".to_string();
    }

    let total = non_system.len();
    let recent_start = total.saturating_sub(4);

    // 1. Última solicitação substancial do usuário (ignora "sim", "ok", "/compact", etc.)
    let mut recent_user_intent: Option<String> = None;
    for (role, text) in non_system.iter().rev() {
        if *role != "user" {
            continue;
        }
        let cleaned = clean_user_snippet_for_focus(text);
        if cleaned.is_empty() || is_trivial_ack(&cleaned) {
            continue;
        }
        recent_user_intent = Some(truncate_chars(&cleaned, 78));
        break;
    }

    // 2. Arquivos/rotas citados, domínio técnico e termos-chave ponderados por recência e papel
    let mut file_scores: HashMap<String, f64> = HashMap::new();
    let mut term_scores: HashMap<String, (f64, String)> = HashMap::new();
    let mut domain_scores: [(&str, f64); 5] = [
        ("correção de erros", 0.0),
        ("otimização de performance", 0.0),
        ("implementação e código", 0.0),
        ("configuração e deploy", 0.0),
        ("arquitetura e planejamento", 0.0),
    ];

    for (idx, (role, text)) in non_system.iter().enumerate() {
        let recency_w = if idx >= recent_start { 2.2 } else { 1.0 };
        let role_w = match *role {
            "user" => 2.4,
            "assistant" => 1.0,
            _ => 0.7,
        };
        let weight = recency_w * role_w;
        let sample: String = text.chars().take(1800).collect();

        for raw_tok in sample.split_whitespace() {
            if let Some(path_or_route) = looks_like_file_or_route(raw_tok) {
                *file_scores.entry(path_or_route).or_insert(0.0) += weight;
            }
        }

        let folded_sample = strip_diacritics_pt(&sample);
        for (di, keywords) in [
            (0usize, &["erro", "error", "bug", "falha", "travar", "travou", "timeout", "502", "404", "panic", "corrig", "fix"][..]),
            (1usize, &["otimiz", "perform", "veloc", "latenc", "cache", "prefill", "rapido", "lento", "vram", "cuda", "rust", "binario"][..]),
            (2usize, &["implement", "criar", "crie", "adicion", "botao", "modal", "funcao", "endpoint", "componente", "ui", "pwa"][..]),
            (3usize, &["deploy", "release", "git", "github", "cloudflare", "tunel", "tunnel", "systemd", "servico", "dominio", "docker", "instalar"][..]),
            (4usize, &["planej", "arquitet", "estrateg", "design", "plano", "compar", "benchmark", "roadmap"][..]),
        ] {
            let mut hits = 0usize;
            for kw in keywords {
                if folded_sample.contains(kw) {
                    hits += 1;
                }
            }
            if hits > 0 {
                domain_scores[di].1 += weight * (hits.min(3) as f64);
            }
        }

        let clean_for_terms = if *role == "user" {
            clean_user_snippet_for_focus(&sample)
        } else {
            sample
        };
        for raw in clean_for_terms.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
            let trimmed = raw.trim_matches(|c: char| c == '_' || c == '-');
            if trimmed.chars().count() < 4 || trimmed.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let lowered = trimmed.to_lowercase();
            let folded = strip_diacritics_pt(&lowered);
            if is_stopword(&folded)
                || matches!(
                    folded.as_str(),
                    "quero"
                        | "preciso"
                        | "fazer"
                        | "agora"
                        | "aqui"
                        | "isso"
                        | "esse"
                        | "essa"
                        | "pode"
                        | "melhor"
                        | "sobre"
                        | "forma"
                        | "coisa"
                        | "coisas"
                        | "contexto"
                        | "conversa"
                        | "resumo"
                        | "compactar"
                        | "compact"
                        | "usuario"
                        | "assistente"
                )
            {
                continue;
            }
            let entry = term_scores.entry(folded).or_insert((0.0, lowered));
            entry.0 += weight;
        }
    }

    let mut top_files: Vec<(String, f64)> = file_scores.into_iter().collect();
    top_files.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    let files_list: Vec<String> = top_files.into_iter().take(3).map(|(f, _)| f).collect();

    domain_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_domain = (domain_scores[0].1 >= 3.0).then_some(domain_scores[0].0);

    let mut top_terms: Vec<(f64, String)> = term_scores.into_values().collect();
    top_terms.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    let keywords: Vec<String> = top_terms
        .into_iter()
        .map(|(_, word)| word)
        .filter(|w| !files_list.iter().any(|f| f.to_ascii_lowercase().contains(w)))
        .take(4)
        .collect();

    let mut parts: Vec<String> = Vec::new();
    match (top_domain, files_list.is_empty()) {
        (Some(dom), false) => parts.push(format!("{} em {}", dom, files_list.join(", "))),
        (Some(dom), true) => parts.push(dom.to_string()),
        (None, false) => parts.push(format!("arquivos/rotas {}", files_list.join(", "))),
        (None, true) => {}
    }
    if let Some(intent) = recent_user_intent {
        parts.push(format!("foco recente: {}", intent));
    }
    if !keywords.is_empty() && parts.len() < 2 {
        parts.push(format!("temas: {}", keywords.join(", ")));
    } else if !keywords.is_empty() && files_list.is_empty() && top_domain.is_none() {
        parts.push(format!("temas: {}", keywords.join(", ")));
    }

    let assembled = if parts.is_empty() {
        "estado atual da conversa, decisões e próximos passos".to_string()
    } else {
        parts.join(" · ")
    };

    truncate_chars(&assembled, 160)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryChunk {
    pub id: i64,
    pub scope: String,
    pub kind: String,
    pub title: String,
    pub content: String,
    pub tokens_est: usize,
    pub pinned: bool,
    pub hit_count: i64,
    pub last_used_at: i64,
    pub created_at: i64,
    pub score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub conversation_id: String,
    pub source_hash: String,
    pub summary: String,
    pub original_messages: usize,
    pub original_tokens_est: usize,
    pub compacted_tokens_est: usize,
    pub tokens_saved: usize,
    pub hit_count: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextCacheStats {
    pub db_path: String,
    pub db_size_bytes: u64,
    pub memory_chunks_count: i64,
    pub pinned_count: i64,
    pub compactions_count: i64,
    pub recall_queries: i64,
    pub recall_hits: i64,
    pub compaction_hits: i64,
    pub tokens_saved_total: i64,
}

pub struct ContextCacheDb {
    path: PathBuf,
    conn: Mutex<Connection>,
    fts_enabled: bool,
}

fn normalize_scope(scope: &str) -> String {
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        "global".to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_kind(kind: &str) -> String {
    let trimmed = kind.trim().to_lowercase();
    if trimmed.is_empty() {
        "fact".to_string()
    } else {
        trimmed
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    if max_chars <= 3 {
        return trimmed.chars().take(max_chars).collect();
    }
    let prefix: String = trimmed.chars().take(max_chars - 3).collect();
    format!("{}...", prefix.trim_end())
}

fn strip_diacritics_pt(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'Á' | 'À' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ç' | 'Ç' => 'c',
            'ñ' | 'Ñ' => 'n',
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
                continue;
            }
        };
        out.push(mapped);
    }
    out
}

fn is_stopword(folded_token: &str) -> bool {
    matches!(
        folded_token,
        // pt-BR stopwords (>= 3 chars)
        "que"
            | "com"
            | "por"
            | "para"
            | "uma"
            | "uns"
            | "umas"
            | "dos"
            | "das"
            | "nos"
            | "nas"
            | "pelo"
            | "pela"
            | "pelos"
            | "pelas"
            | "mais"
            | "menos"
            | "como"
            | "mas"
            | "nao"
            | "sim"
            | "seu"
            | "sua"
            | "seus"
            | "suas"
            | "este"
            | "esta"
            | "isto"
            | "esse"
            | "essa"
            | "isso"
            | "aquele"
            | "aquela"
            | "aquilo"
            | "tem"
            | "ter"
            | "foi"
            | "ser"
            | "sao"
            | "era"
            | "estao"
            | "aqui"
            | "ali"
            | "onde"
            | "quando"
            | "qual"
            | "quais"
            | "quem"
            | "sobre"
            | "entre"
            | "ate"
            | "apos"
            | "sem"
            | "sob"
            | "tambem"
            | "muito"
            | "pode"
            | "podem"
            | "fazer"
            | "feito"
            // English stopwords (>= 3 chars)
            | "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "you"
            | "your"
            | "can"
            | "will"
            | "would"
            | "could"
            | "should"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "how"
            | "why"
            | "into"
            | "onto"
            | "about"
            | "over"
            | "under"
            | "then"
            | "than"
            | "also"
            | "just"
            | "very"
            | "some"
            | "any"
            | "all"
            | "our"
            | "out"
            | "use"
            | "using"
            | "near"
    )
}

/// Tokeniza a consulta de forma segura para FTS5, removendo operadores sintáticos,
/// termos curtos (< 3 chars) e stopwords comuns em pt-BR/en.
fn extract_query_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut seen = HashSet::new();

    for raw in query.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let lowered = raw.to_lowercase();
        if lowered.chars().count() < 3 {
            continue;
        }
        let folded = strip_diacritics_pt(&lowered);
        if is_stopword(&folded) {
            continue;
        }
        if seen.insert(folded) {
            terms.push(lowered);
            if terms.len() >= MAX_FTS_QUERY_TERMS {
                break;
            }
        }
    }

    terms
}

/// Constrói uma expressão FTS5 segura (`"termo1"* OR "termo2"*`) sem risco de erro de sintaxe.
fn build_fts5_or_query(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let parts: Vec<String> = terms
        .iter()
        .map(|term| {
            let clean: String = term.chars().filter(|c| c.is_alphanumeric()).collect();
            if clean.chars().count() >= 4 {
                format!("\"{}\"*", clean)
            } else {
                format!("\"{}\"", clean)
            }
        })
        .filter(|p| p != "\"\"" && p != "\"\"*")
        .collect();

    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" OR "))
    }
}

fn compute_boost(
    pinned: bool,
    row_scope: &str,
    target_scope: Option<&str>,
    last_used_at: i64,
    now: i64,
) -> f64 {
    let pinned_boost = if pinned { 2.0 } else { 0.0 };
    let scope_boost = match target_scope {
        Some(s) if row_scope == s => 1.75,
        Some(_) if row_scope == "global" => 0.5,
        _ => 0.0,
    };
    let age_secs = ((now - last_used_at).max(0) as f64) / 1000.0;
    let age_days = age_secs / 86_400.0;
    let recency_boost = 1.0 / (1.0 + age_days / 7.0);
    pinned_boost + scope_boost + recency_boost
}

fn row_to_memory_chunk(row: &rusqlite::Row<'_>, score: Option<f64>) -> rusqlite::Result<MemoryChunk> {
    Ok(MemoryChunk {
        id: row.get(0)?,
        scope: row.get(1)?,
        kind: row.get(2)?,
        title: row.get(3)?,
        content: row.get(4)?,
        tokens_est: row.get::<_, i64>(5)?.max(0) as usize,
        pinned: row.get::<_, i64>(6)? != 0,
        hit_count: row.get(7)?,
        last_used_at: row.get(8)?,
        created_at: row.get(9)?,
        score,
    })
}

fn inc_stat(conn: &Connection, key: &str, delta: i64) -> Result<()> {
    if delta == 0 {
        return Ok(());
    }
    conn.execute(
        "INSERT INTO cache_stats (key, val) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET val = val + excluded.val",
        params![key, delta],
    )?;
    Ok(())
}

fn get_stat(conn: &Connection, key: &str) -> Result<i64> {
    let val: Option<i64> = conn
        .query_row(
            "SELECT val FROM cache_stats WHERE key = ?1",
            params![key],
            |row| row.get(0),
        )
        .optional()?;
    Ok(val.unwrap_or(0))
}

fn prune_unpinned_inner(conn: &Connection) -> Result<usize> {
    let deleted = conn.execute(
        "DELETE FROM memory_chunks
         WHERE pinned = 0
           AND id NOT IN (
               SELECT id FROM memory_chunks
               WHERE pinned = 0
               ORDER BY last_used_at DESC, id DESC
               LIMIT ?1
           )",
        params![MAX_UNPINNED_CHUNKS],
    )?;
    Ok(deleted)
}

fn store_memory_inner(
    conn: &Connection,
    scope: &str,
    kind: &str,
    title: &str,
    content: &str,
    pinned: bool,
) -> Result<(MemoryChunk, bool)> {
    let content_clean = content.trim();
    if content_clean.is_empty() {
        bail!("Conteúdo da memória não pode ser vazio");
    }

    let scope_clean = normalize_scope(scope);
    let kind_clean = normalize_kind(kind);
    let title_clean = title.trim();
    let content_hash = hash_text(content_clean);
    let tokens_est = estimate_tokens(content_clean);
    let now = now_ms();

    let existing: Option<MemoryChunk> = conn
        .query_row(
            "SELECT id, scope, kind, title, content, tokens_est, pinned, hit_count, last_used_at, created_at
             FROM memory_chunks
             WHERE content_hash = ?1",
            params![content_hash],
            |row| row_to_memory_chunk(row, None),
        )
        .optional()?;

    if let Some(mut chunk) = existing {
        let next_pinned = chunk.pinned || pinned;
        let next_title = if chunk.title.is_empty() && !title_clean.is_empty() {
            title_clean.to_string()
        } else {
            chunk.title.clone()
        };

        conn.execute(
            "UPDATE memory_chunks
             SET last_used_at = ?1, pinned = ?2, title = ?3
             WHERE id = ?4",
            params![now, if next_pinned { 1 } else { 0 }, next_title, chunk.id],
        )?;

        chunk.last_used_at = now;
        chunk.pinned = next_pinned;
        chunk.title = next_title;
        return Ok((chunk, false));
    }

    conn.execute(
        "INSERT INTO memory_chunks
         (scope, kind, title, content, content_hash, tokens_est, pinned, hit_count, last_used_at, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8, ?8)",
        params![
            scope_clean,
            kind_clean,
            title_clean,
            content_clean,
            content_hash,
            tokens_est as i64,
            if pinned { 1 } else { 0 },
            now
        ],
    )?;
    let id = conn.last_insert_rowid();

    if !pinned {
        let _ = prune_unpinned_inner(conn)?;
    }

    Ok((
        MemoryChunk {
            id,
            scope: scope_clean,
            kind: kind_clean,
            title: title_clean.to_string(),
            content: content_clean.to_string(),
            tokens_est,
            pinned,
            hit_count: 0,
            last_used_at: now,
            created_at: now,
            score: None,
        },
        true,
    ))
}

fn looks_like_error_reply(reply: &str) -> bool {
    let lowered = strip_diacritics_pt(reply.trim());
    let error_prefixes = [
        "erro:",
        "error:",
        "falha ao",
        "falha na",
        "falha no",
        "failed to",
        "nao foi possivel",
        "exception:",
        "traceback",
        "panic:",
        "timeout",
        "internal server error",
        "http 5",
        "http 4",
        "desculpe, ocorreu um erro",
        "sorry, an error",
    ];
    if error_prefixes.iter().any(|p| lowered.starts_with(p)) {
        return true;
    }
    let first_line = lowered.lines().next().unwrap_or("");
    first_line.contains("error 500")
        || first_line.contains("status 500")
        || first_line.contains("connection refused")
        || first_line.contains("timed out")
}

fn infer_chunk_kind(user_prompt: &str, assistant_reply: &str) -> &'static str {
    if assistant_reply.contains("```")
        || assistant_reply.contains("pub fn ")
        || assistant_reply.contains("async fn ")
        || assistant_reply.contains("struct ")
        || assistant_reply.contains("SELECT ")
        || assistant_reply.contains("CREATE TABLE")
        || assistant_reply.contains("function ")
    {
        return "code";
    }
    let combined = strip_diacritics_pt(&format!("{} {}", user_prompt, assistant_reply));
    if combined.contains("decisao")
        || combined.contains("arquitetura")
        || combined.contains("escolhemos")
        || combined.contains("adotamos")
        || combined.contains("decision")
        || combined.contains("architecture")
    {
        return "decision";
    }
    "fact"
}

fn extract_title(user_prompt: &str, assistant_reply: &str) -> String {
    let source_line = user_prompt
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .or_else(|| assistant_reply.lines().map(str::trim).find(|l| !l.is_empty()))
        .unwrap_or("Contexto técnico");

    let cleaned = source_line
        .trim_start_matches('#')
        .trim_start_matches('-')
        .trim_start_matches('*')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    truncate_chars(&cleaned, AUTO_EXTRACT_MAX_TITLE_CHARS)
}

fn compact_excerpt(reply: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = false;
    for line in reply.trim().lines() {
        let trimmed_end = line.trim_end();
        if trimmed_end.trim().is_empty() {
            if !prev_blank {
                lines.push("");
                prev_blank = true;
            }
        } else {
            lines.push(trimmed_end);
            prev_blank = false;
        }
    }
    let joined = lines.join("\n");
    truncate_chars(&joined, max_chars)
}

impl ContextCacheDb {
    /// Abre (ou cria) o banco SQLite WAL de cache de contexto e inicializa schema + FTS5.
    pub fn open(path: &Path) -> Result<Self> {
        let is_memory = path.to_str().map(|s| s == ":memory:").unwrap_or(false);
        if !is_memory {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!(
                            "Falha ao criar diretório do banco context_cache: {}",
                            parent.display()
                        )
                    })?;
                }
            }
        }

        let conn = Connection::open(path).with_context(|| {
            format!(
                "Falha ao abrir banco SQLite context_cache em {}",
                path.display()
            )
        })?;

        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA temp_store = MEMORY;
            PRAGMA cache_size = -16000;
            PRAGMA mmap_size = 67108864;

            CREATE TABLE IF NOT EXISTS compaction_cache (
                conversation_id TEXT PRIMARY KEY,
                source_hash TEXT NOT NULL,
                summary TEXT NOT NULL,
                original_messages INTEGER NOT NULL,
                original_tokens_est INTEGER NOT NULL,
                compacted_tokens_est INTEGER NOT NULL,
                tokens_saved INTEGER NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memory_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL DEFAULT 'global',
                kind TEXT NOT NULL DEFAULT 'fact',
                title TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                tokens_est INTEGER NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_used_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memory_chunks_scope
                ON memory_chunks(scope);
            CREATE INDEX IF NOT EXISTS idx_memory_chunks_pinned_used
                ON memory_chunks(pinned DESC, last_used_at DESC, id DESC);

            CREATE TABLE IF NOT EXISTS cache_stats (
                key TEXT PRIMARY KEY,
                val INTEGER NOT NULL DEFAULT 0
            );

            INSERT OR IGNORE INTO cache_stats (key, val) VALUES ('recall_hits', 0);
            INSERT OR IGNORE INTO cache_stats (key, val) VALUES ('recall_queries', 0);
            INSERT OR IGNORE INTO cache_stats (key, val) VALUES ('compaction_hits', 0);
            INSERT OR IGNORE INTO cache_stats (key, val) VALUES ('tokens_saved_total', 0);
            ",
        )
        .context("Falha ao inicializar schema base do context_cache.db")?;

        let fts_result = conn.execute_batch(
            "
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts USING fts5(
                title,
                content,
                scope,
                content='memory_chunks',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );

            CREATE TRIGGER IF NOT EXISTS memory_chunks_ai AFTER INSERT ON memory_chunks BEGIN
                INSERT INTO memory_chunks_fts(rowid, title, content, scope)
                VALUES (new.id, new.title, new.content, new.scope);
            END;

            CREATE TRIGGER IF NOT EXISTS memory_chunks_ad AFTER DELETE ON memory_chunks BEGIN
                INSERT INTO memory_chunks_fts(memory_chunks_fts, rowid, title, content, scope)
                VALUES ('delete', old.id, old.title, old.content, old.scope);
            END;

            CREATE TRIGGER IF NOT EXISTS memory_chunks_au AFTER UPDATE OF title, content, scope ON memory_chunks BEGIN
                INSERT INTO memory_chunks_fts(memory_chunks_fts, rowid, title, content, scope)
                VALUES ('delete', old.id, old.title, old.content, old.scope);
                INSERT INTO memory_chunks_fts(rowid, title, content, scope)
                VALUES (new.id, new.title, new.content, new.scope);
            END;
            ",
        );

        let fts_enabled = fts_result.is_ok();

        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
            fts_enabled,
        })
    }

    fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow!("Lock do banco context_cache envenenado"))
    }

    /// Busca resumo em cache para uma conversa se o `source_hash` (SHA-256) coincidir.
    /// Em caso de hit, incrementa `hit_count`, `compaction_hits` e `tokens_saved_total`.
    pub fn get_compaction(
        &self,
        conversation_id: &str,
        source_hash: &str,
    ) -> Result<Option<CompactionRecord>> {
        let conn = self.lock_conn()?;
        let found: Option<CompactionRecord> = conn
            .query_row(
                "SELECT conversation_id, source_hash, summary, original_messages,
                        original_tokens_est, compacted_tokens_est, tokens_saved,
                        hit_count, updated_at
                 FROM compaction_cache
                 WHERE conversation_id = ?1 AND source_hash = ?2",
                params![conversation_id, source_hash],
                |row| {
                    Ok(CompactionRecord {
                        conversation_id: row.get(0)?,
                        source_hash: row.get(1)?,
                        summary: row.get(2)?,
                        original_messages: row.get::<_, i64>(3)?.max(0) as usize,
                        original_tokens_est: row.get::<_, i64>(4)?.max(0) as usize,
                        compacted_tokens_est: row.get::<_, i64>(5)?.max(0) as usize,
                        tokens_saved: row.get::<_, i64>(6)?.max(0) as usize,
                        hit_count: row.get(7)?,
                        updated_at: row.get(8)?,
                    })
                },
            )
            .optional()?;

        if let Some(mut rec) = found {
            let now = now_ms();
            conn.execute(
                "UPDATE compaction_cache
                 SET hit_count = hit_count + 1, updated_at = ?1
                 WHERE conversation_id = ?2",
                params![now, conversation_id],
            )?;
            inc_stat(&conn, "compaction_hits", 1)?;
            inc_stat(&conn, "tokens_saved_total", rec.tokens_saved as i64)?;
            rec.hit_count += 1;
            rec.updated_at = now;
            return Ok(Some(rec));
        }

        Ok(None)
    }

    /// Armazena/atualiza um resumo compactado no cache e indexa automaticamente o resumo
    /// em `memory_chunks` com `kind = "summary"`.
    pub fn put_compaction(
        &self,
        conversation_id: &str,
        source_hash: &str,
        summary: &str,
        original_messages: usize,
        original_tokens_est: usize,
    ) -> Result<CompactionRecord> {
        let conn = self.lock_conn()?;
        let summary_clean = summary.trim();
        let compacted_tokens_est = estimate_tokens(summary_clean);
        let tokens_saved = original_tokens_est.saturating_sub(compacted_tokens_est);
        let now = now_ms();

        let existing_hit_count: i64 = conn
            .query_row(
                "SELECT CASE WHEN source_hash = ?2 THEN hit_count ELSE 0 END
                 FROM compaction_cache
                 WHERE conversation_id = ?1",
                params![conversation_id, source_hash],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or(0);

        conn.execute(
            "INSERT INTO compaction_cache (
                conversation_id, source_hash, summary, original_messages,
                original_tokens_est, compacted_tokens_est, tokens_saved,
                hit_count, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(conversation_id) DO UPDATE SET
                source_hash = excluded.source_hash,
                summary = excluded.summary,
                original_messages = excluded.original_messages,
                original_tokens_est = excluded.original_tokens_est,
                compacted_tokens_est = excluded.compacted_tokens_est,
                tokens_saved = excluded.tokens_saved,
                hit_count = excluded.hit_count,
                updated_at = excluded.updated_at",
            params![
                conversation_id,
                source_hash,
                summary_clean,
                original_messages as i64,
                original_tokens_est as i64,
                compacted_tokens_est as i64,
                tokens_saved as i64,
                existing_hit_count,
                now
            ],
        )?;

        inc_stat(&conn, "tokens_saved_total", tokens_saved as i64)?;

        if !summary_clean.is_empty() {
            let conv_scope = normalize_scope(conversation_id);
            let title = format!("Resumo da conversa {}", conv_scope);
            let _ = store_memory_inner(&conn, &conv_scope, "summary", &title, summary_clean, false)?;
        }

        Ok(CompactionRecord {
            conversation_id: conversation_id.to_string(),
            source_hash: source_hash.to_string(),
            summary: summary_clean.to_string(),
            original_messages,
            original_tokens_est,
            compacted_tokens_est,
            tokens_saved,
            hit_count: existing_hit_count,
            updated_at: now,
        })
    }

    /// Armazena um fragmento de memória deduplicado por SHA-256.
    /// Se já existir, atualiza `last_used_at` (e preserva/eleva `pinned`).
    /// Remove automaticamente excedentes não fixados acima de 2.000 entradas (LRU).
    pub fn store_memory(
        &self,
        scope: &str,
        kind: &str,
        title: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryChunk> {
        let conn = self.lock_conn()?;
        let (chunk, _) = store_memory_inner(&conn, scope, kind, title, content, pinned)?;
        Ok(chunk)
    }

    fn search_candidates_fts(
        conn: &Connection,
        fts_query: &str,
        scope_norm: Option<&str>,
        candidate_limit: usize,
        now: i64,
    ) -> Result<Vec<MemoryChunk>> {
        let mut stmt = conn.prepare(
            "SELECT m.id, m.scope, m.kind, m.title, m.content, m.tokens_est,
                    m.pinned, m.hit_count, m.last_used_at, m.created_at,
                    bm25(memory_chunks_fts, 2.0, 1.0, 0.5) AS bm25_rank
             FROM memory_chunks_fts f
             JOIN memory_chunks m ON m.id = f.rowid
             WHERE memory_chunks_fts MATCH ?1
             ORDER BY bm25_rank ASC
             LIMIT ?2",
        )?;

        let rows = stmt.query_map(params![fts_query, candidate_limit as i64], |row| {
            let bm25_raw: f64 = row.get(10)?;
            let mut chunk = row_to_memory_chunk(row, None)?;
            let base_rel = (-bm25_raw).max(0.0);
            let boost = compute_boost(chunk.pinned, &chunk.scope, scope_norm, chunk.last_used_at, now);
            chunk.score = Some(base_rel + boost);
            Ok(chunk)
        })?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }

    fn search_candidates_like(
        conn: &Connection,
        terms: &[String],
        scope_norm: Option<&str>,
        candidate_limit: usize,
        now: i64,
    ) -> Result<Vec<MemoryChunk>> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let folded_terms: Vec<String> = terms.iter().map(|t| strip_diacritics_pt(t)).collect();

        // Carrega os registros mais relevantes/recentes para pontuação segura com normalização de acentos.
        let mut stmt = conn.prepare(
            "SELECT id, scope, kind, title, content, tokens_est,
                    pinned, hit_count, last_used_at, created_at
             FROM memory_chunks
             ORDER BY pinned DESC, last_used_at DESC, id DESC
             LIMIT 1000",
        )?;

        let rows = stmt.query_map([], |row| row_to_memory_chunk(row, None))?;
        let mut matched = Vec::new();

        for item in rows {
            let mut chunk = item?;
            let title_folded = strip_diacritics_pt(&chunk.title);
            let content_folded = strip_diacritics_pt(&chunk.content);
            let scope_folded = strip_diacritics_pt(&chunk.scope);

            let mut term_hits = 0.0_f64;
            for term in &folded_terms {
                if title_folded.contains(term) {
                    term_hits += 2.0;
                } else if content_folded.contains(term) {
                    term_hits += 1.0;
                } else if scope_folded.contains(term) {
                    term_hits += 0.5;
                }
            }

            if term_hits > 0.0 {
                let boost = compute_boost(
                    chunk.pinned,
                    &chunk.scope,
                    scope_norm,
                    chunk.last_used_at,
                    now,
                );
                chunk.score = Some(term_hits + boost);
                matched.push(chunk);
            }
        }

        matched.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.last_used_at.cmp(&a.last_used_at))
                .then_with(|| b.id.cmp(&a.id))
        });
        matched.truncate(candidate_limit);
        Ok(matched)
    }

    fn fetch_pinned_for_scope(
        conn: &Connection,
        scope_norm: Option<&str>,
        now: i64,
    ) -> Result<Vec<MemoryChunk>> {
        let mut out = Vec::new();
        if let Some(s) = scope_norm {
            let mut stmt = conn.prepare(
                "SELECT id, scope, kind, title, content, tokens_est,
                        pinned, hit_count, last_used_at, created_at
                 FROM memory_chunks
                 WHERE pinned = 1 AND (scope = ?1 OR scope = 'global')
                 ORDER BY CASE WHEN scope = ?1 THEN 0 ELSE 1 END, last_used_at DESC, id DESC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![s, MAX_PINNED_INJECTED as i64], |row| {
                let mut chunk = row_to_memory_chunk(row, None)?;
                chunk.score = Some(compute_boost(true, &chunk.scope, Some(s), chunk.last_used_at, now));
                Ok(chunk)
            })?;
            for item in rows {
                out.push(item?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, scope, kind, title, content, tokens_est,
                        pinned, hit_count, last_used_at, created_at
                 FROM memory_chunks
                 WHERE pinned = 1
                 ORDER BY last_used_at DESC, id DESC
                 LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![MAX_PINNED_INJECTED as i64], |row| {
                let mut chunk = row_to_memory_chunk(row, None)?;
                chunk.score = Some(compute_boost(true, &chunk.scope, None, chunk.last_used_at, now));
                Ok(chunk)
            })?;
            for item in rows {
                out.push(item?);
            }
        }
        Ok(out)
    }

    /// Recupera memórias relevantes via FTS5 BM25 (com fallback LIKE), respeitando
    /// rigorosamente `limit` e `max_tokens_budget` e priorizando fatos fixados (`pinned`).
    pub fn recall(
        &self,
        query: &str,
        scope: Option<&str>,
        limit: usize,
        max_tokens_budget: usize,
    ) -> Result<Vec<MemoryChunk>> {
        let conn = self.lock_conn()?;
        inc_stat(&conn, "recall_queries", 1)?;

        if limit == 0 || max_tokens_budget == 0 {
            return Ok(Vec::new());
        }

        let now = now_ms();
        let scope_norm = scope.map(str::trim).filter(|s| !s.is_empty());
        let terms = extract_query_terms(query);
        let candidate_limit = (limit.saturating_mul(4)).clamp(16, 64);

        let mut ranked = if let Some(fts_query) = build_fts5_or_query(&terms) {
            if self.fts_enabled {
                match Self::search_candidates_fts(&conn, &fts_query, scope_norm, candidate_limit, now)
                {
                    Ok(items) => items,
                    Err(_) => {
                        Self::search_candidates_like(&conn, &terms, scope_norm, candidate_limit, now)?
                    }
                }
            } else {
                Self::search_candidates_like(&conn, &terms, scope_norm, candidate_limit, now)?
            }
        } else {
            Vec::new()
        };

        ranked.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.last_used_at.cmp(&a.last_used_at))
                .then_with(|| b.id.cmp(&a.id))
        });

        let score_by_id: HashMap<i64, f64> = ranked
            .iter()
            .filter_map(|c| c.score.map(|s| (c.id, s)))
            .collect();

        let pinned_candidates = Self::fetch_pinned_for_scope(&conn, scope_norm, now)?;

        let mut selected = Vec::new();
        let mut seen_ids = HashSet::new();
        let mut used_tokens = 0usize;

        // 1) Prioriza até 2 fatos fixados do escopo/global se couberem no orçamento de tokens.
        for mut pin in pinned_candidates {
            if selected.len() >= limit {
                break;
            }
            if used_tokens.saturating_add(pin.tokens_est) <= max_tokens_budget {
                if let Some(&bm25_score) = score_by_id.get(&pin.id) {
                    pin.score = Some(bm25_score);
                }
                used_tokens += pin.tokens_est;
                seen_ids.insert(pin.id);
                selected.push(pin);
            }
        }

        // 2) Preenche o restante com os melhores matches BM25 respeitando o teto de tokens.
        for candidate in ranked {
            if selected.len() >= limit {
                break;
            }
            if seen_ids.contains(&candidate.id) {
                continue;
            }
            if used_tokens.saturating_add(candidate.tokens_est) <= max_tokens_budget {
                used_tokens += candidate.tokens_est;
                seen_ids.insert(candidate.id);
                selected.push(candidate);
            }
        }

        if !selected.is_empty() {
            for chunk in &mut selected {
                conn.execute(
                    "UPDATE memory_chunks
                     SET hit_count = hit_count + 1, last_used_at = ?1
                     WHERE id = ?2",
                    params![now, chunk.id],
                )?;
                chunk.hit_count += 1;
                chunk.last_used_at = now;
            }
            inc_stat(&conn, "recall_hits", 1)?;
        }

        Ok(selected)
    }

    /// Executa `recall` e formata um bloco conciso em pt-BR pronto para injeção no prompt.
    pub fn build_recalled_context_block(
        &self,
        query: &str,
        scope: Option<&str>,
        max_tokens_budget: usize,
    ) -> String {
        let chunks = match self.recall(query, scope, 8, max_tokens_budget) {
            Ok(list) if !list.is_empty() => list,
            _ => return String::new(),
        };

        let mut out = String::from("## Memória & Cache de Contexto Relevante\n");
        for chunk in chunks {
            let clean_content = chunk
                .content
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if chunk.title.trim().is_empty() {
                out.push_str(&format!("- [{}] {}\n", chunk.kind, clean_content));
            } else {
                out.push_str(&format!(
                    "- [{}] {}: {}\n",
                    chunk.kind,
                    chunk.title.trim(),
                    clean_content
                ));
            }
        }
        out
    }

    /// Lista memórias armazenadas, opcionalmente filtradas por consulta FTS5/LIKE.
    pub fn list_memories(&self, query: Option<&str>, limit: usize) -> Result<Vec<MemoryChunk>> {
        let conn = self.lock_conn()?;
        if limit == 0 {
            return Ok(Vec::new());
        }

        if let Some(q) = query.map(str::trim).filter(|s| !s.is_empty()) {
            let now = now_ms();
            let terms = extract_query_terms(q);
            if self.fts_enabled {
                if let Some(fts_query) = build_fts5_or_query(&terms) {
                    if let Ok(mut items) =
                        Self::search_candidates_fts(&conn, &fts_query, None, limit, now)
                    {
                        if !items.is_empty() {
                            items.sort_by(|a, b| {
                                b.score
                                    .unwrap_or(0.0)
                                    .partial_cmp(&a.score.unwrap_or(0.0))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| b.last_used_at.cmp(&a.last_used_at))
                            });
                            items.truncate(limit);
                            return Ok(items);
                        }
                    }
                }
            }

            // Fallback LIKE para consultas curtas (1-2 chars) ou substrings exatas na UI.
            let q_folded = strip_diacritics_pt(q);
            let mut stmt = conn.prepare(
                "SELECT id, scope, kind, title, content, tokens_est,
                        pinned, hit_count, last_used_at, created_at
                 FROM memory_chunks
                 ORDER BY pinned DESC, last_used_at DESC, id DESC
                 LIMIT 1000",
            )?;
            let rows = stmt.query_map([], |row| row_to_memory_chunk(row, None))?;
            let mut filtered = Vec::new();
            for item in rows {
                let chunk = item?;
                if strip_diacritics_pt(&chunk.title).contains(&q_folded)
                    || strip_diacritics_pt(&chunk.content).contains(&q_folded)
                    || strip_diacritics_pt(&chunk.scope).contains(&q_folded)
                    || strip_diacritics_pt(&chunk.kind).contains(&q_folded)
                {
                    filtered.push(chunk);
                    if filtered.len() >= limit {
                        break;
                    }
                }
            }
            return Ok(filtered);
        }

        let mut stmt = conn.prepare(
            "SELECT id, scope, kind, title, content, tokens_est,
                    pinned, hit_count, last_used_at, created_at
             FROM memory_chunks
             ORDER BY pinned DESC, last_used_at DESC, id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| row_to_memory_chunk(row, None))?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }

    /// Remove uma memória pelo `id`. Retorna `true` se o registro existia.
    pub fn delete_memory(&self, id: i64) -> Result<bool> {
        let conn = self.lock_conn()?;
        let affected = conn.execute("DELETE FROM memory_chunks WHERE id = ?1", params![id])?;
        Ok(affected > 0)
    }

    /// Fixa ou desfixa uma memória pelo `id`. Retorna `true` se o registro existia.
    pub fn toggle_pin(&self, id: i64, pinned: bool) -> Result<bool> {
        let conn = self.lock_conn()?;
        let now = now_ms();
        let affected = conn.execute(
            "UPDATE memory_chunks SET pinned = ?1, last_used_at = ?2 WHERE id = ?3",
            params![if pinned { 1 } else { 0 }, now, id],
        )?;
        Ok(affected > 0)
    }

    /// Limpa todas as memórias não fixadas e o cache de compactação, preservando fatos `pinned`.
    pub fn clear_unpinned(&self) -> Result<usize> {
        let conn = self.lock_conn()?;
        let deleted_memories = conn.execute("DELETE FROM memory_chunks WHERE pinned = 0", [])?;
        let deleted_compactions = conn.execute("DELETE FROM compaction_cache", [])?;
        Ok(deleted_memories + deleted_compactions)
    }

    /// Retorna estatísticas consolidadas do banco de cache de contexto.
    pub fn stats(&self) -> Result<ContextCacheStats> {
        let conn = self.lock_conn()?;
        let memory_chunks_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM memory_chunks", [], |row| row.get(0))?;
        let pinned_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memory_chunks WHERE pinned = 1",
            [],
            |row| row.get(0),
        )?;
        let compactions_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM compaction_cache", [], |row| row.get(0))?;

        let recall_queries = get_stat(&conn, "recall_queries")?;
        let recall_hits = get_stat(&conn, "recall_hits")?;
        let compaction_hits = get_stat(&conn, "compaction_hits")?;
        let tokens_saved_total = get_stat(&conn, "tokens_saved_total")?;
        let db_size_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);

        Ok(ContextCacheStats {
            db_path: self.path.display().to_string(),
            db_size_bytes,
            memory_chunks_count,
            pinned_count,
            compactions_count,
            recall_queries,
            recall_hits,
            compaction_hits,
            tokens_saved_total,
        })
    }

    /// Indexador heurístico leve (zero-LLM): quando a resposta técnica tem conteúdo substantivo
    /// (>= 120 chars e não é mensagem de erro), armazena um excerto compacto (máx. 600 chars)
    /// indexado pelo tópico do usuário para recall futuro via BM25 em < 1ms.
    pub fn auto_extract_and_index(
        &self,
        scope: &str,
        user_prompt: &str,
        assistant_reply: &str,
    ) -> Result<usize> {
        let reply_trimmed = assistant_reply.trim();
        if reply_trimmed.chars().count() < AUTO_EXTRACT_MIN_CHARS {
            return Ok(0);
        }
        if looks_like_error_reply(reply_trimmed) {
            return Ok(0);
        }

        let kind = infer_chunk_kind(user_prompt, reply_trimmed);
        let title = extract_title(user_prompt, reply_trimmed);
        let excerpt = compact_excerpt(reply_trimmed, AUTO_EXTRACT_MAX_EXCERPT_CHARS);
        if excerpt.chars().count() < AUTO_EXTRACT_MIN_CHARS / 2 {
            return Ok(0);
        }

        let conn = self.lock_conn()?;
        let (_, inserted) = store_memory_inner(&conn, scope, kind, &title, &excerpt, false)?;
        Ok(if inserted { 1 } else { 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDb {
        path: PathBuf,
        db: ContextCacheDb,
    }

    impl TempDb {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir()
                .join(format!("tensx_context_cache_test_{}_{}_{}.db", label, pid, seq));
            let _ = std::fs::remove_file(&path);
            let db = ContextCacheDb::open(&path).expect("failed to open temp ContextCacheDb");
            Self { path, db }
        }
    }

    impl Drop for TempDb {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
            let wal = PathBuf::from(format!("{}-wal", self.path.display()));
            let shm = PathBuf::from(format!("{}-shm", self.path.display()));
            let _ = std::fs::remove_file(wal);
            let _ = std::fs::remove_file(shm);
        }
    }

    #[test]
    fn test_fts5_bm25_recall_portuguese_diacritics() {
        let tmp = TempDb::new("fts5_pt");
        assert!(tmp.db.fts_enabled, "rusqlite bundled should enable FTS5");

        tmp.db
            .store_memory(
                "/workspace/tensx",
                "decision",
                "Configuração do servidor CUDA",
                "A configuração padrão do servidor CUDA usa porta 8080 com janela de 16k tokens e precisão BF16.",
                false,
            )
            .unwrap();

        tmp.db
            .store_memory(
                "/workspace/outro",
                "fact",
                "Receita de café",
                "Moagem média com água a 92 graus Celsius para extração equilibrada.",
                false,
            )
            .unwrap();

        // Consulta SEM acento ("configuracao") deve casar com "configuração" via remove_diacritics 2
        let hits = tmp
            .db
            .recall(
                "Qual a configuracao da porta do servidor?",
                Some("/workspace/tensx"),
                5,
                1500,
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "Configuração do servidor CUDA");
        assert_eq!(hits[0].hit_count, 1);
        assert!(hits[0].score.unwrap_or(0.0) > 0.0);

        // Consulta COM acento e caracteres especiais de sintaxe FTS5 não deve falhar
        let safe_hits = tmp
            .db
            .recall(
                "\"configuração\": (servidor) -erro +bf16* ^2",
                Some("/workspace/tensx"),
                5,
                1500,
            )
            .unwrap();
        assert_eq!(safe_hits.len(), 1);
        assert_eq!(safe_hits[0].hit_count, 2);

        let block = tmp.db.build_recalled_context_block(
            "configuracao servidor cuda",
            Some("/workspace/tensx"),
            1500,
        );
        assert!(block.starts_with("## Memória & Cache de Contexto Relevante\n"));
        assert!(block.contains("[decision] Configuração do servidor CUDA:"));

        let stats = tmp.db.stats().unwrap();
        assert_eq!(stats.recall_queries, 3);
        assert_eq!(stats.recall_hits, 3);
        assert!(stats.db_size_bytes > 0);
    }

    #[test]
    fn test_compaction_cache_sha256_hit_and_token_savings() {
        let tmp = TempDb::new("compaction");
        let source_payload = "user: explique o compilador .tensx\nassistant: detalhes extensos...";
        let source_hash = hash_text(source_payload);
        assert_eq!(source_hash.len(), 64);

        // Cache miss inicial
        let miss = tmp.db.get_compaction("conv-42", &source_hash).unwrap();
        assert!(miss.is_none());

        let summary = "Conversa sobre compilação reversível BF16 para formato binário .tensx v1.";
        let original_tokens = 1200;
        let stored = tmp
            .db
            .put_compaction("conv-42", &source_hash, summary, 18, original_tokens)
            .unwrap();

        assert_eq!(stored.conversation_id, "conv-42");
        assert_eq!(stored.source_hash, source_hash);
        assert_eq!(stored.compacted_tokens_est, estimate_tokens(summary));
        assert_eq!(stored.tokens_saved, original_tokens - stored.compacted_tokens_est);
        assert_eq!(stored.hit_count, 0);

        // Resumo deve ter sido indexado automaticamente em memory_chunks com kind="summary"
        let recalled = tmp
            .db
            .recall("compilacao reversivel formato binario", Some("conv-42"), 5, 1000)
            .unwrap();
        assert_eq!(recalled.len(), 1);
        assert_eq!(recalled[0].kind, "summary");
        assert!(recalled[0].content.contains(".tensx v1"));

        // Cache hit instantâneo com mesmo source_hash
        let hit = tmp
            .db
            .get_compaction("conv-42", &source_hash)
            .unwrap()
            .expect("expected compaction cache hit");
        assert_eq!(hit.hit_count, 1);
        assert_eq!(hit.summary, summary);

        // Hash diferente resulta em cache miss
        let other_hash = hash_text("outra sequência de mensagens");
        assert!(tmp.db.get_compaction("conv-42", &other_hash).unwrap().is_none());

        let stats = tmp.db.stats().unwrap();
        assert_eq!(stats.compactions_count, 1);
        assert_eq!(stats.compaction_hits, 1);
        assert_eq!(stats.tokens_saved_total, (stored.tokens_saved * 2) as i64);
    }

    #[test]
    fn test_deduplication_and_pinned_protection_on_clear_unpinned() {
        let tmp = TempDb::new("dedup_pin");

        let first = tmp
            .db
            .store_memory(
                "global",
                "fact",
                "Regra de idioma",
                "Sempre responder em português do Brasil com exemplos concisos.",
                true,
            )
            .unwrap();

        // Inserção duplicada (mesmo conteúdo) deve deduplicar mantendo o mesmo ID
        let dup = tmp
            .db
            .store_memory(
                "global",
                "fact",
                "Outro título",
                "Sempre responder em português do Brasil com exemplos concisos.",
                false,
            )
            .unwrap();
        assert_eq!(first.id, dup.id);
        assert!(dup.pinned, "pinned flag must be preserved on deduplication");

        let temp_fact = tmp
            .db
            .store_memory(
                "proj-a",
                "code",
                "Endpoint temporário",
                "Rota temporária de depuração /api/debug/ping retorna status 200.",
                false,
            )
            .unwrap();

        let toggled = tmp
            .db
            .store_memory(
                "proj-a",
                "fact",
                "Fato para alternar pin",
                "Banco SQLite dedicado em modo WAL evita contenção entre threads.",
                false,
            )
            .unwrap();
        assert!(tmp.db.toggle_pin(toggled.id, true).unwrap());
        assert!(tmp.db.toggle_pin(toggled.id, false).unwrap());

        tmp.db
            .put_compaction("conv-1", &hash_text("src"), "Resumo temporário da sessão.", 6, 400)
            .unwrap();

        // Limpa entradas não fixadas + cache de compactação
        let cleared = tmp.db.clear_unpinned().unwrap();
        assert!(cleared >= 3);

        let stats = tmp.db.stats().unwrap();
        assert_eq!(stats.memory_chunks_count, 1);
        assert_eq!(stats.pinned_count, 1);
        assert_eq!(stats.compactions_count, 0);

        // Verifica que o índice FTS5 foi sincronizado via trigger AFTER DELETE
        let gone = tmp
            .db
            .recall("depuracao endpoint ping", Some("proj-a"), 5, 1000)
            .unwrap();
        assert!(gone.iter().all(|c| c.id != temp_fact.id));
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].id, first.id);

        // Deleção explícita do item fixado funciona
        assert!(tmp.db.delete_memory(first.id).unwrap());
        assert!(!tmp.db.delete_memory(first.id).unwrap());
        assert_eq!(tmp.db.stats().unwrap().memory_chunks_count, 0);
    }

    #[test]
    fn test_recall_token_budget_enforcement() {
        let tmp = TempDb::new("budget");

        // Fato fixado compacto (~15 tokens)
        let pinned = tmp
            .db
            .store_memory(
                "ws-1",
                "fact",
                "Restrição fixa",
                "Sempre manter compatibilidade com Rust 2021 e SQLite WAL.",
                true,
            )
            .unwrap();

        // 3 chunks relevantes grandes (~100 tokens cada = ~400 chars)
        let body_a = format!(
            "Otimização de compilador CUDA kernel atenção flash: {}",
            "detalhe técnico de alocação de memória compartilhada ".repeat(7)
        );
        let body_b = format!(
            "Otimização de compilador CUDA quantization BF16: {}",
            "estrutura de blocos e pesos mapeados em memória mmap ".repeat(7)
        );
        let body_c = format!(
            "Otimização de compilador CUDA cache KV paginado: {}",
            "gerenciamento de páginas de contexto para janela 16k ".repeat(7)
        );

        let c_a = tmp
            .db
            .store_memory("ws-1", "code", "Kernel CUDA A", &body_a, false)
            .unwrap();
        let c_b = tmp
            .db
            .store_memory("ws-1", "code", "Kernel CUDA B", &body_b, false)
            .unwrap();
        let c_c = tmp
            .db
            .store_memory("ws-1", "code", "Kernel CUDA C", &body_c, false)
            .unwrap();

        assert!(c_a.tokens_est >= 80 && c_b.tokens_est >= 80 && c_c.tokens_est >= 80);

        // Orçamento permite o fato fixado + no máximo 1 dos chunks grandes
        let tight_budget = pinned.tokens_est + c_a.tokens_est + 10;
        let recalled = tmp
            .db
            .recall("otimizacao compilador cuda", Some("ws-1"), 10, tight_budget)
            .unwrap();

        let total_tokens: usize = recalled.iter().map(|c| c.tokens_est).sum();
        assert!(
            total_tokens <= tight_budget,
            "total tokens {} exceeded budget {}",
            total_tokens,
            tight_budget
        );
        assert_eq!(recalled.len(), 2);
        assert_eq!(recalled[0].id, pinned.id);

        // Orçamento zero retorna vazio
        let empty = tmp
            .db
            .recall("otimizacao compilador cuda", Some("ws-1"), 10, 0)
            .unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn test_auto_extract_and_index_and_like_fallback() {
        let mut tmp = TempDb::new("auto_extract");

        // Resposta curta ignorada
        assert_eq!(
            tmp.db
                .auto_extract_and_index("proj", "oi", "Olá, tudo bem!")
                .unwrap(),
            0
        );

        // Resposta de erro ignorada
        let err_reply = "Erro: falha ao conectar no banco de dados remoto após múltiplas tentativas de reconexão com timeout excedido em 30 segundos.";
        assert_eq!(
            tmp.db
                .auto_extract_and_index("proj", "conectar banco", err_reply)
                .unwrap(),
            0
        );

        // Resposta técnica substantiva (> 600 chars com acentuação UTF-8)
        let long_reply = format!(
            "```rust\npub fn configurar_cache() -> usize {{ 16384 }}\n```\n\nExplicação técnica da indexação semântica: {}",
            "A arquitetura de memória híbrida combina SQLite WAL com FTS5 BM25 para recuperação instantânea sem sobrecarregar a janela de contexto. ".repeat(6)
        );
        assert!(long_reply.chars().count() > AUTO_EXTRACT_MAX_EXCERPT_CHARS);

        let indexed = tmp
            .db
            .auto_extract_and_index("proj", "## Como configurar o cache semântico?", &long_reply)
            .unwrap();
        assert_eq!(indexed, 1);

        // Chamada repetida deduplica
        let indexed_again = tmp
            .db
            .auto_extract_and_index("proj", "## Como configurar o cache semântico?", &long_reply)
            .unwrap();
        assert_eq!(indexed_again, 0);

        let listed = tmp.db.list_memories(None, 10).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].kind, "code");
        assert_eq!(listed[0].title, "Como configurar o cache semântico?");
        assert!(listed[0].content.chars().count() <= AUTO_EXTRACT_MAX_EXCERPT_CHARS);

        // Testa fallback LIKE explicitamente desativando fts_enabled
        tmp.db.fts_enabled = false;
        let fallback_hits = tmp
            .db
            .recall("indexacao semantica hibrida", Some("proj"), 5, 1500)
            .unwrap();
        assert_eq!(fallback_hits.len(), 1);
        assert_eq!(fallback_hits[0].id, listed[0].id);

        // Testa list_memories com filtro curto
        let short_filter = tmp.db.list_memories(Some("BM25"), 10).unwrap();
        assert_eq!(short_filter.len(), 1);
    }

    #[test]
    fn test_infer_auto_compaction_focus_code_and_general() {
        let code_msgs = vec![
            serde_json::json!({"role": "system", "content": "Você é um assistente."}),
            serde_json::json!({"role": "user", "content": "O prefill em engine/crates/tensx-model/src/qwen4_mtp.rs está lento com erro de timeout."}),
            serde_json::json!({"role": "assistant", "content": "Vou analisar qwen4_mtp.rs e server.rs para otimizar o prefill."}),
            serde_json::json!({"role": "user", "content": "Otimize o cache LRU e o endpoint /api/studio/cache/compact em server.rs"}),
            serde_json::json!({"role": "user", "content": "sim"}),
        ];
        let focus = infer_auto_compaction_focus(&code_msgs);
        assert!(
            focus.contains("qwen4_mtp.rs") || focus.contains("server.rs"),
            "deveria detectar arquivos citados no foco automático: {}",
            focus
        );
        assert!(
            focus.contains("Otimize o cache LRU") || focus.contains("foco recente"),
            "deveria ignorar 'sim' trivial e usar o último pedido substancial: {}",
            focus
        );

        let general_msgs = vec![
            serde_json::json!({"role": "user", "content": "Quero montar uma estratégia comercial para lançamento SaaS de bancos de dados."}),
            serde_json::json!({"role": "assistant", "content": "Podemos focar em posicionamento, precificação e funil de aquisição."}),
            serde_json::json!({"role": "user", "content": "Defina os planos de assinatura mensal e metas do primeiro trimestre."}),
            serde_json::json!({"role": "user", "content": "oi"}),
        ];
        let gen_focus = infer_auto_compaction_focus(&general_msgs);
        assert!(!gen_focus.is_empty());
        assert!(gen_focus.contains("Defina os planos de assinatura"));
        assert!(!gen_focus.ends_with("foco recente: oi"));
    }
}

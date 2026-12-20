//! Recursos avançados de produtividade do TensX Studio (estilo Antigravity):
//! 1. Busca e leitura de arquivos/pastas do workspace para menções `@arquivo` / `@pasta`
//! 2. Armazenamento persistente de Regras e Skills (`~/.config/tensx/rules.json`)
//! 3. Checkpoints de edição de arquivos com Undo em 1 clique (`~/.local/share/tensx/checkpoints.json`)
//! 4. Automações agendadas locais (`/schedule`, `~/.config/tensx/schedules.json`)
//! 5. Coleta de diff Git do workspace para `/review`

#![allow(dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_WALK_DEPTH: usize = 5;
const MAX_WALK_ENTRIES: usize = 20_000;
const DEFAULT_SNIPPET_CHARS: usize = 12_000;
const MAX_READ_BYTES_CAP: usize = 4 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: u64 = 512 * 1024; // 512 KiB
const MAX_CHECKPOINTS: usize = 50;
const MAX_SCHEDULE_OUTPUT_CHARS: usize = 16_000;
const DEFAULT_GIT_DIFF_CHARS: usize = 24_000;
const MAX_PROJECT_RULE_CHARS: usize = 12_000;
const MAX_HOOK_OUTPUT_CHARS: usize = 8_000;
const MAX_WORKFLOW_RUNS: usize = 50;
const DEFAULT_WORKFLOW_STEP_TIMEOUT_SECS: u64 = 120;

static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static RULES_LOCK: Mutex<()> = Mutex::new(());
static CHECKPOINTS_LOCK: Mutex<()> = Mutex::new(());
static SCHEDULES_LOCK: Mutex<()> = Mutex::new(());
static HOOKS_LOCK: Mutex<()> = Mutex::new(());
static WORKFLOWS_LOCK: Mutex<()> = Mutex::new(());
static WORKFLOW_RUNS_LOCK: Mutex<()> = Mutex::new(());

fn default_true() -> bool {
    true
}

fn default_hook_timeout() -> u64 {
    15
}

fn default_workflow_source() -> String {
    "global".to_string()
}

fn default_approval_mode() -> String {
    "workspace".to_string()
}

fn default_schedule_status() -> String {
    "idle".to_string()
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_seq() -> u64 {
    SEQ_COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn config_file_path(filename: &str) -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("tensx").join(filename);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join(filename);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("tensx")
                    .join(filename);
            }
        }
    }
    PathBuf::from(filename)
}

fn data_file_path(filename: &str) -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("tensx").join(filename);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join(filename);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("tensx")
                    .join(filename);
            }
        }
    }
    PathBuf::from(filename)
}

pub(crate) fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Falha ao criar diretório '{}'", parent.display()))?;
        }
    }

    let seq = next_seq();
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tensx");
    let tmp_name = format!(".{}.tmp.{}.{}", file_name, pid, seq);
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    {
        let mut f = fs::File::create(&tmp_path).with_context(|| {
            format!("Falha ao criar arquivo temporário '{}'", tmp_path.display())
        })?;
        f.write_all(content.as_bytes()).with_context(|| {
            format!("Falha ao gravar arquivo temporário '{}'", tmp_path.display())
        })?;
        let _ = f.sync_all();
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        #[cfg(windows)]
        {
            let _ = fs::remove_file(path);
            if fs::rename(&tmp_path, path).is_ok() {
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "Falha ao mover '{}' para '{}'",
                tmp_path.display(),
                path.display()
            )
        });
    }

    Ok(())
}

fn truncate_chars(s: &str, max_chars: usize) -> (String, bool) {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    let truncated = chars.next().is_some();
    (prefix, truncated)
}

fn normalize_path_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn to_slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn is_valid_slug(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn is_ignored_dir_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        ".git" | "node_modules" | "target" | "__pycache__" | "dist" | "build"
    ) || lower.starts_with(".venv")
}

fn is_binary_extension(path: &Path) -> bool {
    let ext = match path.extension().and_then(|e| e.to_str()) {
        Some(e) => e.to_ascii_lowercase(),
        None => return false,
    };
    matches!(
        ext.as_str(),
        "tensx"
            | "safetensors"
            | "bin"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "ico"
            | "mp4"
            | "mov"
            | "avi"
            | "mkv"
            | "mp3"
            | "wav"
            | "flac"
            | "zip"
            | "tar"
            | "gz"
            | "bz2"
            | "xz"
            | "7z"
            | "rar"
            | "deb"
            | "rpm"
            | "exe"
            | "dll"
            | "so"
            | "dylib"
            | "o"
            | "a"
            | "wasm"
            | "pdf"
            | "pyc"
            | "pt"
            | "pth"
            | "gguf"
            | "onnx"
    )
}

fn trim_incomplete_utf8_tail(bytes: &[u8]) -> &[u8] {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes,
        Err(e) => {
            if e.error_len().is_none() {
                &bytes[..e.valid_up_to()]
            } else {
                bytes
            }
        }
    }
}

fn looks_like_binary(sample: &[u8]) -> bool {
    if sample.is_empty() {
        return false;
    }
    if sample.contains(&0) {
        return true;
    }
    let clean = trim_incomplete_utf8_tail(sample);
    if clean.is_empty() {
        return false;
    }
    let mut bad_ctrl = 0usize;
    for &b in clean {
        if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r' | 0x0c | 0x08 | 0x1b) {
            bad_ctrl += 1;
        }
    }
    if bad_ctrl * 100 / clean.len() > 10 {
        return true;
    }
    if std::str::from_utf8(clean).is_err() {
        let lossy = String::from_utf8_lossy(clean);
        let total_chars = lossy.chars().count().max(1);
        let replacements = lossy.chars().filter(|&c| c == '\u{FFFD}').count();
        if replacements * 100 / total_chars > 20 {
            return true;
        }
    }
    false
}

// ============================================================================
// 1. @arquivo / @pasta Mention Search & Reader
// ============================================================================

struct WalkItem {
    rel_path: String,
    rel_lower: String,
    base_lower: String,
    is_dir: bool,
    size_bytes: u64,
    depth: usize,
}

fn walk_workspace_recursive(
    root: &Path,
    current: &Path,
    depth: usize,
    out: &mut Vec<WalkItem>,
) {
    if depth > MAX_WALK_DEPTH || out.len() >= MAX_WALK_ENTRIES {
        return;
    }
    let read_dir = match fs::read_dir(current) {
        Ok(rd) => rd,
        Err(_) => return,
    };

    for entry_res in read_dir {
        if out.len() >= MAX_WALK_ENTRIES {
            break;
        }
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let file_name_os = entry.file_name();
        let file_name = file_name_os.to_string_lossy();
        let path = entry.path();

        // Use file_type() (does not follow symlinks) to avoid symlink cycles.
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        if ft.is_symlink() {
            continue;
        }

        let is_dir = ft.is_dir();
        if is_dir {
            if is_ignored_dir_name(&file_name) {
                continue;
            }
        } else if ft.is_file() {
            if is_binary_extension(&path) {
                continue;
            }
        } else {
            continue;
        }

        let rel = match path.strip_prefix(root) {
            Ok(r) => to_slash_path(r),
            Err(_) => continue,
        };
        if rel.is_empty() {
            continue;
        }

        let size_bytes = if is_dir {
            0
        } else {
            entry.metadata().map(|m| m.len()).unwrap_or(0)
        };

        let rel_lower = rel.to_ascii_lowercase();
        let base_lower = file_name.to_ascii_lowercase();

        out.push(WalkItem {
            rel_path: rel,
            rel_lower,
            base_lower,
            is_dir,
            size_bytes,
            depth,
        });

        if is_dir && depth < MAX_WALK_DEPTH {
            walk_workspace_recursive(root, &path, depth + 1, out);
        }
    }
}

/// Busca arquivos e pastas no workspace `cwd` até profundidade 5 para autocompletar `@arquivo` / `@pasta`.
pub fn search_workspace_files(cwd: &Path, query: &str, limit: usize) -> Vec<Value> {
    let clamped_limit = limit.clamp(1, 50);
    if !cwd.exists() || !cwd.is_dir() {
        return Vec::new();
    }

    let mut items = Vec::new();
    walk_workspace_recursive(cwd, cwd, 1, &mut items);

    let q = query.trim().to_ascii_lowercase();

    let mut matched: Vec<(u8, WalkItem)> = items
        .into_iter()
        .filter_map(|item| {
            if q.is_empty() {
                return Some((0, item));
            }
            if !item.rel_lower.contains(&q) {
                return None;
            }
            let rank = if item.base_lower == q {
                0
            } else if item.base_lower.starts_with(&q) {
                1
            } else if item.rel_lower.starts_with(&q) {
                2
            } else if item.base_lower.contains(&q) {
                3
            } else {
                4
            };
            Some((rank, item))
        })
        .collect();

    matched.sort_by(|(ra, a), (rb, b)| {
        ra.cmp(rb)
            .then_with(|| a.depth.cmp(&b.depth))
            .then_with(|| a.rel_path.len().cmp(&b.rel_path.len()))
            .then_with(|| a.rel_lower.cmp(&b.rel_lower))
    });

    matched
        .into_iter()
        .take(clamped_limit)
        .map(|(_, item)| {
            json!({
                "path": item.rel_path,
                "is_dir": item.is_dir,
                "size_bytes": item.size_bytes,
            })
        })
        .collect()
}

/// Lê um trecho seguro de um arquivo ou lista entradas de uma pasta do workspace.
pub fn read_workspace_file_snippet(
    cwd: &Path,
    rel_or_abs: &str,
    max_chars: usize,
) -> Result<Value> {
    let raw = rel_or_abs.trim();
    if raw.is_empty() {
        bail!("Caminho de arquivo/pasta vazio.");
    }
    let char_limit = if max_chars == 0 {
        DEFAULT_SNIPPET_CHARS
    } else {
        max_chars
    };

    let candidate = Path::new(raw);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd.join(candidate)
    };
    let resolved = fs::canonicalize(&joined).unwrap_or_else(|_| normalize_path_lexical(&joined));

    let meta = fs::metadata(&resolved)
        .with_context(|| format!("Caminho não encontrado: '{}'", joined.display()))?;

    let canonical_cwd = fs::canonicalize(cwd).unwrap_or_else(|_| normalize_path_lexical(cwd));
    let display_path = match resolved.strip_prefix(&canonical_cwd) {
        Ok(rel) if !rel.as_os_str().is_empty() => to_slash_path(rel),
        Ok(_) => ".".to_string(),
        Err(_) => to_slash_path(&resolved),
    };

    if meta.is_dir() {
        let mut entries: Vec<(bool, String, u64)> = Vec::new();
        let rd = fs::read_dir(&resolved)
            .with_context(|| format!("Falha ao listar diretório '{}'", resolved.display()))?;
        for entry_res in rd {
            let entry = match entry_res {
                Ok(e) => e,
                Err(_) => continue,
            };
            let name = entry.file_name().to_string_lossy().to_string();
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            let is_dir = ft.is_dir();
            if is_dir && is_ignored_dir_name(&name) {
                continue;
            }
            let size = if is_dir {
                0
            } else {
                entry.metadata().map(|m| m.len()).unwrap_or(0)
            };
            entries.push((is_dir, name, size));
        }

        // Diretórios primeiro, depois arquivos, em ordem alfabética.
        entries.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.to_ascii_lowercase().cmp(&b.1.to_ascii_lowercase()))
        });

        let full_text = entries
            .iter()
            .map(|(is_dir, name, size)| {
                if *is_dir {
                    format!("{}/", name)
                } else {
                    format!("{} ({} bytes)", name, size)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        let (content, truncated) = truncate_chars(&full_text, char_limit);
        let lines = if content.is_empty() {
            0
        } else {
            content.lines().count()
        };

        return Ok(json!({
            "path": display_path,
            "is_dir": true,
            "content": content,
            "truncated": truncated,
            "lines": lines,
        }));
    }

    if !meta.is_file() {
        bail!("Caminho '{}' não é um arquivo regular nem diretório.", display_path);
    }

    if is_binary_extension(&resolved) {
        bail!(
            "Arquivo binário não suportado para leitura textual: '{}'",
            display_path
        );
    }

    let max_bytes = char_limit
        .saturating_mul(4)
        .saturating_add(4096)
        .min(MAX_READ_BYTES_CAP);
    let file = fs::File::open(&resolved)
        .with_context(|| format!("Falha ao abrir arquivo '{}'", resolved.display()))?;
    let mut buf = Vec::new();
    let read_cap = (max_bytes as u64).saturating_add(1);
    file.take(read_cap)
        .read_to_end(&mut buf)
        .with_context(|| format!("Falha ao ler arquivo '{}'", resolved.display()))?;

    let exceeded_bytes = buf.len() > max_bytes;
    if exceeded_bytes {
        buf.truncate(max_bytes);
    }

    let sample_len = buf.len().min(8192);
    if looks_like_binary(&buf[..sample_len]) {
        bail!(
            "Arquivo '{}' parece ser binário e foi bloqueado para leitura textual.",
            display_path
        );
    }

    let clean_bytes = if exceeded_bytes {
        trim_incomplete_utf8_tail(&buf)
    } else {
        &buf
    };
    let text = String::from_utf8_lossy(clean_bytes);
    let (content, chars_truncated) = truncate_chars(&text, char_limit);
    let truncated = exceeded_bytes || chars_truncated;
    let lines = if content.is_empty() {
        0
    } else {
        content.lines().count()
    };

    Ok(json!({
        "path": display_path,
        "is_dir": false,
        "content": content,
        "truncated": truncated,
        "lines": lines,
    }))
}

// ============================================================================
// 2. Persistent Rules & Skills Store (~/.config/tensx/rules.json)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuleSkillEntry {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub description: String,
    pub content: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub trigger: String,
    #[serde(default)]
    pub created_at: i64,
}

/// Caminho padrão do arquivo de regras e skills (`~/.config/tensx/rules.json` ou `%APPDATA%\tensx\rules.json`).
pub fn default_rules_path() -> PathBuf {
    config_file_path("rules.json")
}

fn read_rules_unlocked(path: &Path) -> Result<Vec<RuleSkillEntry>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Falha ao ler arquivo de regras '{}'", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let entries: Vec<RuleSkillEntry> = serde_json::from_str(&raw)
        .with_context(|| format!("JSON inválido em '{}'", path.display()))?;
    Ok(entries)
}

fn write_rules_unlocked(path: &Path, entries: &[RuleSkillEntry]) -> Result<()> {
    let serialized = serde_json::to_string_pretty(entries)
        .context("Falha ao serializar regras/skills em JSON")?;
    atomic_write_string(path, &serialized)
}

pub fn list_rules_at(path: &Path) -> Result<(PathBuf, Vec<RuleSkillEntry>)> {
    let _guard = RULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let entries = read_rules_unlocked(path)?;
    Ok((path.to_path_buf(), entries))
}

pub fn list_rules() -> Result<(PathBuf, Vec<RuleSkillEntry>)> {
    list_rules_at(&default_rules_path())
}

pub fn upsert_rule_at(path: &Path, mut entry: RuleSkillEntry) -> Result<Vec<RuleSkillEntry>> {
    entry.id = entry.id.trim().to_string();
    if !is_valid_slug(&entry.id) {
        bail!(
            "ID '{}' inválido: use apenas [a-z0-9_-] com tamanho entre 1 e 64 caracteres.",
            entry.id
        );
    }

    entry.name = entry.name.trim().to_string();
    if entry.name.is_empty() {
        bail!("O nome da regra/skill não pode ficar vazio.");
    }

    let kind_norm = entry.kind.trim().to_ascii_lowercase();
    if kind_norm != "rule" && kind_norm != "skill" {
        bail!(
            "Tipo '{}' inválido: esperado 'rule' ou 'skill'.",
            entry.kind
        );
    }
    entry.kind = kind_norm;

    entry.description = entry.description.trim().to_string();
    entry.content = entry.content.trim().to_string();
    if entry.content.is_empty() {
        bail!("O conteúdo da regra/skill não pode ficar vazio.");
    }

    entry.trigger = entry.trigger.trim().to_string();
    if !entry.trigger.is_empty() && !entry.trigger.starts_with('/') {
        entry.trigger = format!("/{}", entry.trigger);
    }

    let _guard = RULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = read_rules_unlocked(path)?;

    if let Some(existing) = entries.iter_mut().find(|e| e.id == entry.id) {
        if entry.created_at == 0 {
            entry.created_at = if existing.created_at > 0 {
                existing.created_at
            } else {
                now_ms()
            };
        }
        *existing = entry;
    } else {
        if entry.created_at == 0 {
            entry.created_at = now_ms();
        }
        entries.push(entry);
    }

    write_rules_unlocked(path, &entries)?;
    Ok(entries)
}

pub fn upsert_rule(entry: RuleSkillEntry) -> Result<Vec<RuleSkillEntry>> {
    upsert_rule_at(&default_rules_path(), entry)
}

pub fn delete_rule_at(path: &Path, id: &str) -> Result<Vec<RuleSkillEntry>> {
    let target = id.trim();
    let _guard = RULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = read_rules_unlocked(path)?;
    let before = entries.len();
    entries.retain(|e| e.id != target);
    if entries.len() == before {
        bail!("Regra/skill '{}' não encontrada.", target);
    }
    write_rules_unlocked(path, &entries)?;
    Ok(entries)
}

pub fn delete_rule(id: &str) -> Result<Vec<RuleSkillEntry>> {
    delete_rule_at(&default_rules_path(), id)
}

pub fn toggle_rule_at(path: &Path, id: &str, enabled: bool) -> Result<Vec<RuleSkillEntry>> {
    let target = id.trim();
    let _guard = RULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut entries = read_rules_unlocked(path)?;
    let Some(entry) = entries.iter_mut().find(|e| e.id == target) else {
        bail!("Regra/skill '{}' não encontrada.", target);
    };
    entry.enabled = enabled;
    write_rules_unlocked(path, &entries)?;
    Ok(entries)
}

pub fn toggle_rule(id: &str, enabled: bool) -> Result<Vec<RuleSkillEntry>> {
    toggle_rule_at(&default_rules_path(), id, enabled)
}

/// Concatena todas as entradas `"rule"` habilitadas em um bloco de system prompt,
/// ou retorna string vazia se não houver nenhuma regra ativa.
pub fn build_active_rules_prompt_from(entries: &[RuleSkillEntry]) -> String {
    let active: Vec<&RuleSkillEntry> = entries
        .iter()
        .filter(|e| e.enabled && e.kind == "rule" && !e.content.trim().is_empty())
        .collect();

    if active.is_empty() {
        return String::new();
    }

    let mut out = String::from("## Regras Persistentes do Usuário\n");
    for rule in active {
        out.push_str("\n### ");
        out.push_str(rule.name.trim());
        out.push('\n');
        if !rule.description.trim().is_empty() {
            out.push_str("_");
            out.push_str(rule.description.trim());
            out.push_str("_\n");
        }
        out.push_str(rule.content.trim());
        out.push('\n');
    }
    out
}

pub fn build_active_rules_prompt_at(path: &Path) -> String {
    match list_rules_at(path) {
        Ok((_, entries)) => build_active_rules_prompt_from(&entries),
        Err(_) => String::new(),
    }
}

pub fn build_active_rules_prompt() -> String {
    build_active_rules_prompt_at(&default_rules_path())
}

// ============================================================================
// 2B. Skills Descobertas em SKILL.md (Global · Projeto · Conversa)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiscoveredSkill {
    pub id: String,
    pub name: String,
    pub description: String,
    pub content: String,
    pub trigger: String,
    pub scope: String,
    pub source_path: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillTemplate {
    pub id: String,
    pub name: String,
    pub description: String,
    pub trigger: String,
    pub category: String,
    pub content: String,
}

pub fn default_global_skills_dir() -> PathBuf {
    config_file_path("skills")
}

fn sanitize_skill_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch == ' ') && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
        if out.len() >= 64 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

pub fn parse_skill_md(raw: &str, fallback_id: &str) -> (String, String, String, String) {
    let trimmed = raw.trim();
    let mut name = fallback_id.to_string();
    let mut description = String::new();
    let mut trigger = String::new();
    let mut body = trimmed.to_string();

    let norm = trimmed.replace("\r\n", "\n");
    if let Some(after_open) = norm.strip_prefix("---\n") {
        if let Some(end_idx) = after_open.find("\n---") {
            let fm = &after_open[..end_idx];
            let rest = &after_open[end_idx + 4..];
            body = rest.trim().to_string();
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().trim_matches('"').trim_matches('\'').trim().to_string();
                    match key.as_str() {
                        "name" if !val.is_empty() => name = val,
                        "description" => description = val,
                        "trigger" => {
                            if !val.is_empty() {
                                trigger = if val.starts_with('/') {
                                    val
                                } else {
                                    format!("/{}", val)
                                };
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    (name, description, trigger, body)
}

fn scan_skills_dir(dir: &Path, scope: &str) -> Vec<DiscoveredSkill> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return out;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let skill_file = p.join("SKILL.md");
            if skill_file.is_file() {
                if let Ok(raw) = fs::read_to_string(&skill_file) {
                    let folder_name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let slug = sanitize_skill_slug(&folder_name);
                    if is_valid_slug(&slug) {
                        let (name, description, trigger, content) = parse_skill_md(&raw, &slug);
                        if !content.is_empty() {
                            out.push(DiscoveredSkill {
                                id: slug,
                                name,
                                description,
                                content,
                                trigger,
                                scope: scope.to_string(),
                                source_path: skill_file.to_string_lossy().to_string(),
                                enabled: true,
                            });
                        }
                    }
                }
            }
        } else if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"))
        {
            if let Ok(raw) = fs::read_to_string(&p) {
                let stem = p
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let slug = sanitize_skill_slug(&stem);
                if is_valid_slug(&slug) {
                    let (name, description, trigger, content) = parse_skill_md(&raw, &slug);
                    if !content.is_empty() {
                        out.push(DiscoveredSkill {
                            id: slug,
                            name,
                            description,
                            content,
                            trigger,
                            scope: scope.to_string(),
                            source_path: p.to_string_lossy().to_string(),
                            enabled: true,
                        });
                    }
                }
            }
        }
    }
    out
}

pub fn list_all_skills_with_paths(
    rules_path: &Path,
    global_skills_dir: &Path,
    cwd: Option<&str>,
) -> Vec<DiscoveredSkill> {
    let mut by_id: std::collections::HashMap<String, DiscoveredSkill> =
        std::collections::HashMap::new();

    // 1. Skills globais legadas em rules.json (menor prioridade)
    if let Ok((_, entries)) = list_rules_at(rules_path) {
        for e in entries {
            if e.kind == "skill" && e.enabled && !e.content.trim().is_empty() {
                by_id.insert(
                    e.id.clone(),
                    DiscoveredSkill {
                        id: e.id,
                        name: e.name,
                        description: e.description,
                        content: e.content,
                        trigger: e.trigger,
                        scope: "global".to_string(),
                        source_path: rules_path.to_string_lossy().to_string(),
                        enabled: e.enabled,
                    },
                );
            }
        }
    }

    // 2. Global ~/.config/tensx/skills/*/SKILL.md
    for s in scan_skills_dir(global_skills_dir, "global") {
        by_id.insert(s.id.clone(), s);
    }

    // 3. Do Projeto (.claude/skills -> .agents/skills -> .tensx/skills, maior prioridade)
    if let Some(raw_cwd) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
        let root = PathBuf::from(raw_cwd);
        if root.is_dir() {
            for rel in [
                root.join(".claude").join("skills"),
                root.join(".agents").join("skills"),
                root.join(".tensx").join("skills"),
            ] {
                for s in scan_skills_dir(&rel, "project") {
                    by_id.insert(s.id.clone(), s);
                }
            }
        }
    }

    let mut list: Vec<DiscoveredSkill> = by_id.into_values().collect();
    list.sort_by(|a, b| {
        let sa = if a.scope == "project" { 0 } else { 1 };
        let sb = if b.scope == "project" { 0 } else { 1 };
        sa.cmp(&sb)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    list
}

pub fn list_all_skills(cwd: Option<&str>) -> Vec<DiscoveredSkill> {
    list_all_skills_with_paths(&default_rules_path(), &default_global_skills_dir(), cwd)
}

pub fn save_skill_md_at(
    global_skills_dir: &Path,
    scope: &str,
    cwd: Option<&str>,
    id: &str,
    name: &str,
    description: &str,
    trigger: &str,
    content: &str,
) -> Result<DiscoveredSkill> {
    let scope_norm = scope.trim().to_ascii_lowercase();
    let slug = sanitize_skill_slug(if id.trim().is_empty() { name } else { id });
    if !is_valid_slug(&slug) {
        bail!("ID de skill inválido '{}': use letras, dígitos, '-' ou '_'.", id);
    }
    let clean_name = if name.trim().is_empty() {
        slug.clone()
    } else {
        name.trim().to_string()
    };
    let clean_desc = description.trim().to_string();
    let clean_trigger = {
        let t = trigger.trim();
        if t.is_empty() {
            String::new()
        } else if t.starts_with('/') {
            t.to_string()
        } else {
            format!("/{}", t)
        }
    };
    let clean_content = content.trim().to_string();
    if clean_content.is_empty() {
        bail!("O conteúdo da skill não pode ficar vazio.");
    }

    let (base_dir, final_scope) = if scope_norm == "project" {
        let raw_cwd = cwd
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Selecione um projeto/pasta antes de salvar skill de projeto."))?;
        let root = PathBuf::from(raw_cwd);
        if !root.is_dir() {
            bail!("Pasta do projeto inexistente: '{}'", raw_cwd);
        }
        (root.join(".tensx").join("skills"), "project")
    } else {
        (global_skills_dir.to_path_buf(), "global")
    };

    let skill_dir = base_dir.join(&slug);
    fs::create_dir_all(&skill_dir)
        .with_context(|| format!("Falha ao criar diretório da skill '{}'", skill_dir.display()))?;
    let skill_file = skill_dir.join("SKILL.md");

    let mut md = String::from("---\n");
    md.push_str(&format!("name: \"{}\"\n", clean_name.replace('"', "'")));
    if !clean_desc.is_empty() {
        md.push_str(&format!("description: \"{}\"\n", clean_desc.replace('"', "'")));
    }
    if !clean_trigger.is_empty() {
        md.push_str(&format!("trigger: \"{}\"\n", clean_trigger.replace('"', "'")));
    }
    md.push_str("---\n\n");
    md.push_str(&clean_content);
    md.push('\n');

    atomic_write_string(&skill_file, &md)?;

    Ok(DiscoveredSkill {
        id: slug,
        name: clean_name,
        description: clean_desc,
        content: clean_content,
        trigger: clean_trigger,
        scope: final_scope.to_string(),
        source_path: skill_file.to_string_lossy().to_string(),
        enabled: true,
    })
}

pub fn save_skill_md(
    scope: &str,
    cwd: Option<&str>,
    id: &str,
    name: &str,
    description: &str,
    trigger: &str,
    content: &str,
) -> Result<DiscoveredSkill> {
    save_skill_md_at(
        &default_global_skills_dir(),
        scope,
        cwd,
        id,
        name,
        description,
        trigger,
        content,
    )
}

pub fn delete_skill_by_id_at(
    rules_path: &Path,
    global_skills_dir: &Path,
    scope: &str,
    cwd: Option<&str>,
    id: &str,
) -> Result<bool> {
    let slug = sanitize_skill_slug(id);
    if !is_valid_slug(&slug) {
        bail!("ID de skill inválido: '{}'", id);
    }
    let mut removed = false;
    let scope_norm = scope.trim().to_ascii_lowercase();
    if scope_norm == "project" {
        if let Some(raw_cwd) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(raw_cwd).join(".tensx").join("skills").join(&slug);
            if p.is_dir() {
                fs::remove_dir_all(&p)?;
                removed = true;
            }
            let p_file = PathBuf::from(raw_cwd)
                .join(".tensx")
                .join("skills")
                .join(format!("{}.md", slug));
            if p_file.is_file() {
                fs::remove_file(&p_file)?;
                removed = true;
            }
        }
    } else {
        let g = global_skills_dir.join(&slug);
        if g.is_dir() {
            fs::remove_dir_all(&g)?;
            removed = true;
        }
        let g_file = global_skills_dir.join(format!("{}.md", slug));
        if g_file.is_file() {
            fs::remove_file(&g_file)?;
            removed = true;
        }
        if delete_rule_at(rules_path, &slug).is_ok() {
            removed = true;
        }
    }
    Ok(removed)
}

pub fn delete_skill_by_id(scope: &str, cwd: Option<&str>, id: &str) -> Result<bool> {
    delete_skill_by_id_at(
        &default_rules_path(),
        &default_global_skills_dir(),
        scope,
        cwd,
        id,
    )
}

pub fn curated_skill_templates() -> Vec<SkillTemplate> {
    vec![
        SkillTemplate {
            id: "rust-systems".into(),
            name: "Engenheiro Rust & Performance".into(),
            description: "Foco em Rust idiomático, zero-copy, async seguro e testes unitários completos.".into(),
            trigger: "/rust".into(),
            category: "Código".into(),
            content: "## Diretrizes Rust & Performance\n- Priorize ownership limpo, zero-copy e tipagem forte; evite `unwrap()` fora de testes.\n- Extraia helpers compartilhados em vez de duplicar lógica.\n- Sempre valide mudanças compilando e rodando `cargo test`.".into(),
        },
        SkillTemplate {
            id: "code-review-pro".into(),
            name: "Code Review Rigoroso".into(),
            description: "Checklist de auditoria para bugs, segurança, edge cases e regressões.".into(),
            trigger: "/code-review".into(),
            category: "Qualidade".into(),
            content: "## Code Review Rigoroso\n1. Verifique edge cases (nulos, vazios, concorrência, limites).\n2. Procure vulnerabilidades (injeção, traversal de caminho, XSS).\n3. Liste achados por severidade (Crítico / Alto / Médio) com sugestão objetiva de correção.".into(),
        },
        SkillTemplate {
            id: "sql-api-architect".into(),
            name: "Arquiteto SQL & APIs".into(),
            description: "Modelagem relacional, índices, migrações idempotentes e contratos REST claros.".into(),
            trigger: "/api-sql".into(),
            category: "Backend".into(),
            content: "## Arquitetura SQL & APIs\n- Garanta migrações idempotentes, índices adequados e queries parametrizadas.\n- Valide entrada na borda da API e retorne códigos HTTP e JSON consistentes.\n- Preserve retrocompatibilidade de payloads existentes.".into(),
        },
        SkillTemplate {
            id: "ui-tailwind-pro".into(),
            name: "UI/UX Tailwind & Responsivo".into(),
            description: "Interfaces responsivas mobile-first sem overflow horizontal e acessíveis.".into(),
            trigger: "/ui-pro".into(),
            category: "Frontend".into(),
            content: "## UI/UX & Responsividade\n- Garanta 0px de overflow horizontal em mobile (390px) e desktop usando `min-w-0`, `truncate` e grids adaptáveis.\n- Mantenha hierarquia visual clara, feedback de loading/erro e atalhos intuitivos.".into(),
        },
        SkillTemplate {
            id: "systematic-debug".into(),
            name: "Debug Sistemático".into(),
            description: "Diagnóstico baseado em evidências e causa raiz antes de aplicar correções.".into(),
            trigger: "/debug".into(),
            category: "Qualidade".into(),
            content: "## Debug Sistemático\n1. Reproduza o erro e leia os logs/stacktrace completos antes de editar.\n2. Formule hipótese testável da causa raiz — evite remendos no sintoma.\n3. Corrija e adicione um teste de regressão que garanta que não voltará a falhar.".into(),
        },
        SkillTemplate {
            id: "technical-writer".into(),
            name: "Documentação & Specs".into(),
            description: "Especificações técnicas, READMEs e guias objetivos em Português ou Inglês.".into(),
            trigger: "/docs".into(),
            category: "Docs".into(),
            content: "## Documentação Técnica\n- Escreva de forma clara e acionável: pré-requisitos, comandos reais testados e exemplos completos.\n- Use tabelas, listas e diagramas Mermaid quando esclarecerem o fluxo.".into(),
        },
    ]
}

// ============================================================================
// 3. File Edit Checkpoints / 1-Click Undo (~/.local/share/tensx/checkpoints.json)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileCheckpoint {
    pub id: String,
    pub path: String,
    pub tool_name: String,
    pub existed_before: bool,
    pub previous_content: Option<String>,
    pub created_at: i64,
    pub restored: bool,
}

/// Caminho padrão do store de checkpoints (`~/.local/share/tensx/checkpoints.json` ou `%LOCALAPPDATA%\tensx\checkpoints.json`).
pub fn default_checkpoints_path() -> PathBuf {
    data_file_path("checkpoints.json")
}

fn read_checkpoints_unlocked(path: &Path) -> Vec<FileCheckpoint> {
    if !path.exists() {
        return Vec::new();
    }
    match fs::read_to_string(path) {
        Ok(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn write_checkpoints_unlocked(path: &Path, list: &[FileCheckpoint]) -> Result<()> {
    let serialized = serde_json::to_string_pretty(list)
        .context("Falha ao serializar checkpoints em JSON")?;
    atomic_write_string(path, &serialized)
}

fn to_absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        fs::canonicalize(path).unwrap_or_else(|_| normalize_path_lexical(path))
    } else if let Ok(cwd) = std::env::current_dir() {
        let joined = cwd.join(path);
        fs::canonicalize(&joined).unwrap_or_else(|_| normalize_path_lexical(&joined))
    } else {
        normalize_path_lexical(path)
    }
}

/// Captura o estado atual de `path` ANTES de uma sobrescrita/edição e salva em `store_path`,
/// mantendo no máximo os 50 checkpoints mais recentes.
/// Retorna `None` se `path` for diretório, binário (não-UTF-8) ou exceder 512 KiB.
pub fn capture_file_checkpoint_at(
    store_path: &Path,
    path: &Path,
    tool_name: &str,
) -> Option<FileCheckpoint> {
    let abs_path = to_absolute_path(path);
    let (existed_before, previous_content) = if abs_path.exists() {
        let meta = fs::metadata(&abs_path).ok()?;
        if !meta.is_file() {
            return None;
        }
        if meta.len() > MAX_CHECKPOINT_BYTES {
            // Não truncar conteúdo de backup para nunca corromper arquivo no restore.
            return None;
        }
        let content = fs::read_to_string(&abs_path).ok()?;
        (true, Some(content))
    } else {
        (false, None)
    };

    let ts = now_ms();
    let seq = next_seq();
    let checkpoint = FileCheckpoint {
        id: format!("chk_{}_{}", ts, seq),
        path: abs_path.to_string_lossy().to_string(),
        tool_name: tool_name.trim().to_string(),
        existed_before,
        previous_content,
        created_at: ts,
        restored: false,
    };

    let _guard = CHECKPOINTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read_checkpoints_unlocked(store_path);
    list.insert(0, checkpoint.clone());
    if list.len() > MAX_CHECKPOINTS {
        list.truncate(MAX_CHECKPOINTS);
    }
    write_checkpoints_unlocked(store_path, &list).ok()?;

    Some(checkpoint)
}

pub fn capture_file_checkpoint(path: &Path, tool_name: &str) -> Option<FileCheckpoint> {
    capture_file_checkpoint_at(&default_checkpoints_path(), path, tool_name)
}

pub fn list_checkpoints_at(store_path: &Path, limit: usize) -> Vec<FileCheckpoint> {
    let cap = if limit == 0 {
        MAX_CHECKPOINTS
    } else {
        limit.min(MAX_CHECKPOINTS)
    };
    let _guard = CHECKPOINTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read_checkpoints_unlocked(store_path);
    list.truncate(cap);
    list
}

pub fn list_checkpoints(limit: usize) -> Vec<FileCheckpoint> {
    list_checkpoints_at(&default_checkpoints_path(), limit)
}

pub fn restore_checkpoint_at(store_path: &Path, id: &str) -> Result<Value> {
    let target_id = id.trim();
    let _guard = CHECKPOINTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read_checkpoints_unlocked(store_path);
    let Some(idx) = list.iter().position(|c| c.id == target_id) else {
        bail!("Checkpoint '{}' não encontrado.", target_id);
    };

    let target_path = PathBuf::from(&list[idx].path);
    let action = if list[idx].existed_before {
        let prev = list[idx]
            .previous_content
            .as_deref()
            .ok_or_else(|| anyhow!("Checkpoint '{}' não possui conteúdo anterior.", target_id))?;
        atomic_write_string(&target_path, prev).with_context(|| {
            format!("Falha ao restaurar arquivo '{}'", target_path.display())
        })?;
        "restored"
    } else {
        if target_path.exists() {
            fs::remove_file(&target_path).with_context(|| {
                format!(
                    "Falha ao remover arquivo recém-criado '{}'",
                    target_path.display()
                )
            })?;
        }
        "deleted"
    };

    list[idx].restored = true;
    let restored_path = list[idx].path.clone();
    write_checkpoints_unlocked(store_path, &list)?;

    Ok(json!({
        "ok": true,
        "id": target_id,
        "path": restored_path,
        "action": action,
    }))
}

pub fn restore_checkpoint(id: &str) -> Result<Value> {
    restore_checkpoint_at(&default_checkpoints_path(), id)
}

/// Wrapper gerenciador de checkpoints com suporte a caminho configurável.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    store_path: PathBuf,
}

impl Default for CheckpointManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointManager {
    pub fn new() -> Self {
        Self {
            store_path: default_checkpoints_path(),
        }
    }

    pub fn with_path(store_path: PathBuf) -> Self {
        Self { store_path }
    }

    pub fn capture(&self, path: &Path, tool_name: &str) -> Option<FileCheckpoint> {
        capture_file_checkpoint_at(&self.store_path, path, tool_name)
    }

    pub fn list(&self, limit: usize) -> Vec<FileCheckpoint> {
        list_checkpoints_at(&self.store_path, limit)
    }

    pub fn restore(&self, id: &str) -> Result<Value> {
        restore_checkpoint_at(&self.store_path, id)
    }
}

// ============================================================================
// 4. Local Scheduled Automations (/schedule + background Tokio runner)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduledTask {
    pub id: String,
    pub name: String,
    pub prompt: String,
    pub interval_minutes: u64,
    #[serde(default)]
    pub cron_expr: Option<String>,
    #[serde(default)]
    pub next_run_at: Option<u64>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_approval_mode")]
    pub approval_mode: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub enable_browser: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_at: i64,
    #[serde(default = "default_schedule_status")]
    pub last_status: String,
    #[serde(default)]
    pub last_output: String,
}

// ----------------------------------------------------------------------------
// 5-Field Pure-Rust Cron Expression Parser & Next-Run Calculator (UTC)
// Format: "minute hour day_of_month month day_of_week"
// Supports: *, */n, a, a-b, a,b, a-b/n (and aliases @hourly/@daily/@weekly/@monthly/@yearly)
// ----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParsedCron {
    minutes: [bool; 60],
    hours: [bool; 24],
    doms: [bool; 32],   // 1..=31
    months: [bool; 13], // 1..=12
    dows: [bool; 7],    // 0=Sun..=6=Sat
    dom_restricted: bool,
    dow_restricted: bool,
}

fn parse_cron_field(
    field: &str,
    min: usize,
    max: usize,
    allow_dow_seven: bool,
    out: &mut [bool],
) -> std::result::Result<bool, String> {
    let trimmed = field.trim();
    if trimmed.is_empty() {
        return Err("Campo cron vazio.".to_string());
    }
    let is_wildcard = trimmed == "*";
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("Elemento vazio no campo cron '{}'.", field));
        }
        let (range_part, step) = if let Some((lhs, rhs)) = part.split_once('/') {
            let s: usize = rhs
                .trim()
                .parse()
                .map_err(|_| format!("Step inválido '{}' em '{}'.", rhs, field))?;
            if s == 0 {
                return Err(format!("Step não pode ser 0 em '{}'.", field));
            }
            (lhs.trim(), Some(s))
        } else {
            (part, None)
        };

        let step_val = step.unwrap_or(1);
        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a_s, b_s)) = range_part.split_once('-') {
            let a: usize = a_s
                .trim()
                .parse()
                .map_err(|_| format!("Início de intervalo inválido '{}' em '{}'.", a_s, field))?;
            let b: usize = b_s
                .trim()
                .parse()
                .map_err(|_| format!("Fim de intervalo inválido '{}' em '{}'.", b_s, field))?;
            let max_allowed = if allow_dow_seven { 7 } else { max };
            if a < min || b < min || a > max_allowed || b > max_allowed || a > b {
                return Err(format!(
                    "Intervalo '{}-{}' fora dos limites ({}..={}) em '{}'.",
                    a, b, min, max_allowed, field
                ));
            }
            (a, b)
        } else {
            let v: usize = range_part
                .parse()
                .map_err(|_| format!("Valor inválido '{}' em '{}'.", range_part, field))?;
            let max_allowed = if allow_dow_seven { 7 } else { max };
            if v < min || v > max_allowed {
                return Err(format!(
                    "Valor {} fora dos limites ({}..={}) em '{}'.",
                    v, min, max_allowed, field
                ));
            }
            if step.is_some() {
                (v, max_allowed)
            } else {
                (v, v)
            }
        };

        let mut cur = start;
        while cur <= end {
            let idx = if allow_dow_seven && cur == 7 { 0 } else { cur };
            if idx < out.len() {
                out[idx] = true;
            }
            match cur.checked_add(step_val) {
                Some(next) => cur = next,
                None => break,
            }
        }
    }

    if !out.iter().any(|&v| v) {
        return Err(format!("Campo cron '{}' não seleciona nenhum valor.", field));
    }
    Ok(!is_wildcard)
}

fn parse_cron_expr(expr: &str) -> std::result::Result<ParsedCron, String> {
    let trimmed = expr.trim();
    let expanded = match trimmed.to_ascii_lowercase().as_str() {
        "@hourly" => "0 * * * *",
        "@daily" | "@midnight" => "0 0 * * *",
        "@weekly" => "0 0 * * 0",
        "@monthly" => "0 0 1 * *",
        "@yearly" | "@annually" => "0 0 1 1 *",
        _ => trimmed,
    };

    let fields: Vec<&str> = expanded.split_whitespace().collect();
    if fields.len() != 5 {
        return Err(format!(
            "Expressão cron deve ter exatamente 5 campos (minuto hora dia mês dia_semana), encontrados {}.",
            fields.len()
        ));
    }

    let mut minutes = [false; 60];
    let mut hours = [false; 24];
    let mut doms = [false; 32];
    let mut months = [false; 13];
    let mut dows = [false; 7];

    parse_cron_field(fields[0], 0, 59, false, &mut minutes)?;
    parse_cron_field(fields[1], 0, 23, false, &mut hours)?;
    let dom_restricted = parse_cron_field(fields[2], 1, 31, false, &mut doms)?;
    parse_cron_field(fields[3], 1, 12, false, &mut months)?;
    let dow_restricted = parse_cron_field(fields[4], 0, 6, true, &mut dows)?;

    Ok(ParsedCron {
        minutes,
        hours,
        doms,
        months,
        dows,
        dom_restricted,
        dow_restricted,
    })
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Howard Hinnant's proleptic Gregorian algorithm: days since 1970-01-01 -> (year, month, day).
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32, d as u32)
}

/// Howard Hinnant's proleptic Gregorian algorithm: (year, month, day) -> days since 1970-01-01.
fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = (y as i64) - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Valida uma expressão cron de 5 campos (`minuto hora dia_mes mes dia_semana`).
pub fn validate_cron_expr(expr: &str) -> std::result::Result<(), String> {
    parse_cron_expr(expr).map(|_| ())
}

/// Calcula o próximo timestamp Unix (em segundos UTC) estritamente após `after_unix_secs`
/// que satisfaz a expressão cron de 5 campos `expr`.
pub fn next_cron_timestamp(expr: &str, after_unix_secs: u64) -> std::result::Result<u64, String> {
    let cron = parse_cron_expr(expr)?;
    let start_ts = (after_unix_secs / 60).saturating_add(1).saturating_mul(60);
    let start_days = (start_ts / 86_400) as i64;
    let secs_of_day = start_ts % 86_400;
    let (mut year, mut month, mut day) = civil_from_days(start_days);
    let mut hour = (secs_of_day / 3600) as usize;
    let mut minute = ((secs_of_day % 3600) / 60) as usize;
    let max_year = year + 8;

    while year <= max_year {
        if !cron.months[month as usize] {
            month += 1;
            if month > 12 {
                month = 1;
                year += 1;
            }
            day = 1;
            hour = 0;
            minute = 0;
            continue;
        }

        let dim = days_in_month(year, month);
        if day > dim {
            month += 1;
            if month > 12 {
                month = 1;
                year += 1;
            }
            day = 1;
            hour = 0;
            minute = 0;
            continue;
        }

        let days_since_epoch = days_from_civil(year, month, day);
        let dow = (days_since_epoch + 4).rem_euclid(7) as usize;
        let dom_match = cron.doms[day as usize];
        let dow_match = cron.dows[dow];
        let day_ok = if cron.dom_restricted && cron.dow_restricted {
            dom_match || dow_match
        } else {
            dom_match && dow_match
        };

        if !day_ok {
            day += 1;
            hour = 0;
            minute = 0;
            continue;
        }

        if hour >= 24 {
            day += 1;
            hour = 0;
            minute = 0;
            continue;
        }
        if !cron.hours[hour] {
            hour += 1;
            minute = 0;
            continue;
        }

        if minute >= 60 {
            hour += 1;
            minute = 0;
            continue;
        }
        if !cron.minutes[minute] {
            minute += 1;
            continue;
        }

        let ts = (days_since_epoch as u64)
            .saturating_mul(86_400)
            .saturating_add((hour as u64) * 3600)
            .saturating_add((minute as u64) * 60);
        return Ok(ts);
    }

    Err(format!(
        "Nenhum horário válido encontrado nos próximos 8 anos para cron '{}'.",
        expr
    ))
}

/// Caminho padrão dos agendamentos locais (`~/.config/tensx/schedules.json` ou `%APPDATA%\tensx\schedules.json`).
pub fn default_schedules_path() -> PathBuf {
    config_file_path("schedules.json")
}

fn read_schedules_unlocked(path: &Path) -> Result<Vec<ScheduledTask>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Falha ao ler agendamentos '{}'", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let tasks: Vec<ScheduledTask> = serde_json::from_str(&raw)
        .with_context(|| format!("JSON inválido em '{}'", path.display()))?;
    Ok(tasks)
}

fn write_schedules_unlocked(path: &Path, tasks: &[ScheduledTask]) -> Result<()> {
    let serialized = serde_json::to_string_pretty(tasks)
        .context("Falha ao serializar agendamentos em JSON")?;
    atomic_write_string(path, &serialized)
}

fn normalize_approval_mode(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ask" => "ask".to_string(),
        "full" => "full".to_string(),
        _ => "workspace".to_string(),
    }
}

fn normalize_schedule_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "running" => "running".to_string(),
        "ok" => "ok".to_string(),
        "error" => "error".to_string(),
        _ => "idle".to_string(),
    }
}

pub fn list_schedules_at(path: &Path) -> Result<Vec<ScheduledTask>> {
    let _guard = SCHEDULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read_schedules_unlocked(path)
}

pub fn list_schedules() -> Result<Vec<ScheduledTask>> {
    list_schedules_at(&default_schedules_path())
}

pub fn upsert_schedule_at(path: &Path, mut task: ScheduledTask) -> Result<Vec<ScheduledTask>> {
    task.id = task.id.trim().to_string();
    if task.id.is_empty() {
        task.id = format!("sched_{}_{}", now_ms(), next_seq());
    } else if !is_valid_slug(&task.id) {
        bail!(
            "ID de agendamento '{}' inválido: use apenas [a-z0-9_-] (1..=64).",
            task.id
        );
    }

    task.name = task.name.trim().to_string();
    if task.name.is_empty() {
        bail!("O nome do agendamento não pode ficar vazio.");
    }

    task.prompt = task.prompt.trim().to_string();
    if task.prompt.is_empty() {
        bail!("O prompt do agendamento não pode ficar vazio.");
    }

    if task.interval_minutes < 1 {
        task.interval_minutes = 1;
    }

    task.cron_expr = task
        .cron_expr
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if let Some(ref expr) = task.cron_expr {
        validate_cron_expr(expr).map_err(|e| anyhow!(e))?;
    } else {
        task.next_run_at = None;
    }

    task.approval_mode = normalize_approval_mode(&task.approval_mode);
    task.last_status = normalize_schedule_status(&task.last_status);
    task.model = task
        .model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty());
    task.cwd = task
        .cwd
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty());

    let _guard = SCHEDULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tasks = read_schedules_unlocked(path)?;

    if let Some(existing) = tasks.iter_mut().find(|t| t.id == task.id) {
        let cron_changed = existing.cron_expr != task.cron_expr;
        // Preserva histórico de execução se o caller estiver apenas editando configuração.
        if task.last_run_at == 0
            && task.last_output.is_empty()
            && task.last_status == "idle"
        {
            task.last_run_at = existing.last_run_at;
            task.last_status = existing.last_status.clone();
            task.last_output = existing.last_output.clone();
            if !cron_changed && task.next_run_at.is_none() {
                task.next_run_at = existing.next_run_at;
            }
        }
        if let Some(ref expr) = task.cron_expr {
            if cron_changed || task.next_run_at.is_none() {
                let base_secs = if task.last_run_at > 0 {
                    (task.last_run_at / 1000) as u64
                } else {
                    now_secs()
                };
                task.next_run_at = next_cron_timestamp(expr, base_secs).ok();
            }
        }
        *existing = task;
    } else {
        if let Some(ref expr) = task.cron_expr {
            if task.next_run_at.is_none() {
                let base_secs = if task.last_run_at > 0 {
                    (task.last_run_at / 1000) as u64
                } else {
                    now_secs()
                };
                task.next_run_at = next_cron_timestamp(expr, base_secs).ok();
            }
        }
        tasks.push(task);
    }

    write_schedules_unlocked(path, &tasks)?;
    Ok(tasks)
}

pub fn upsert_schedule(task: ScheduledTask) -> Result<Vec<ScheduledTask>> {
    upsert_schedule_at(&default_schedules_path(), task)
}

pub fn delete_schedule_at(path: &Path, id: &str) -> Result<Vec<ScheduledTask>> {
    let target = id.trim();
    let _guard = SCHEDULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tasks = read_schedules_unlocked(path)?;
    let before = tasks.len();
    tasks.retain(|t| t.id != target);
    if tasks.len() == before {
        bail!("Agendamento '{}' não encontrado.", target);
    }
    write_schedules_unlocked(path, &tasks)?;
    Ok(tasks)
}

pub fn delete_schedule(id: &str) -> Result<Vec<ScheduledTask>> {
    delete_schedule_at(&default_schedules_path(), id)
}

pub fn toggle_schedule_at(path: &Path, id: &str, enabled: bool) -> Result<Vec<ScheduledTask>> {
    let target = id.trim();
    let _guard = SCHEDULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tasks = read_schedules_unlocked(path)?;
    let Some(task) = tasks.iter_mut().find(|t| t.id == target) else {
        bail!("Agendamento '{}' não encontrado.", target);
    };
    task.enabled = enabled;
    write_schedules_unlocked(path, &tasks)?;
    Ok(tasks)
}

pub fn toggle_schedule(id: &str, enabled: bool) -> Result<Vec<ScheduledTask>> {
    toggle_schedule_at(&default_schedules_path(), id, enabled)
}

pub fn mark_schedule_result_at(path: &Path, id: &str, status: &str, output: &str) {
    let target = id.trim();
    let norm_status = normalize_schedule_status(status);
    let (clipped_output, _) = truncate_chars(output, MAX_SCHEDULE_OUTPUT_CHARS);

    let _guard = SCHEDULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mut tasks) = read_schedules_unlocked(path) else {
        return;
    };
    if let Some(task) = tasks.iter_mut().find(|t| t.id == target) {
        task.last_status = norm_status.clone();
        if norm_status != "idle" {
            task.last_run_at = now_ms();
            if let Some(ref expr) = task.cron_expr {
                let base_secs = (task.last_run_at / 1000).max(0) as u64;
                task.next_run_at = next_cron_timestamp(expr, base_secs).ok();
            }
        }
        task.last_output = clipped_output;
        let _ = write_schedules_unlocked(path, &tasks);
    }
}

pub fn mark_schedule_result(id: &str, status: &str, output: &str) {
    mark_schedule_result_at(&default_schedules_path(), id, status, output);
}

pub fn filter_due_schedules(tasks: &[ScheduledTask], current_ms: i64) -> Vec<ScheduledTask> {
    let current_secs = (current_ms / 1000).max(0) as u64;
    tasks
        .iter()
        .filter(|t| {
            if !t.enabled || t.last_status == "running" {
                return false;
            }
            if let Some(ref expr) = t.cron_expr {
                let trimmed = expr.trim();
                if !trimmed.is_empty() {
                    let due_secs = match t.next_run_at {
                        Some(ts) => ts,
                        None => {
                            let after_secs = (t.last_run_at / 1000).max(0) as u64;
                            match next_cron_timestamp(trimmed, after_secs) {
                                Ok(ts) => ts,
                                Err(_) => return false,
                            }
                        }
                    };
                    return current_secs >= due_secs;
                }
            }
            let interval_ms = (t.interval_minutes.max(1) as i64).saturating_mul(60_000);
            current_ms.saturating_sub(t.last_run_at) >= interval_ms
        })
        .cloned()
        .collect()
}

pub fn due_schedules_at(path: &Path, current_ms: i64) -> Vec<ScheduledTask> {
    match list_schedules_at(path) {
        Ok(tasks) => filter_due_schedules(&tasks, current_ms),
        Err(_) => Vec::new(),
    }
}

/// Retorna tarefas habilitadas cujo intervalo já venceu e que não estejam em `"running"`.
pub fn due_schedules() -> Vec<ScheduledTask> {
    due_schedules_at(&default_schedules_path(), now_ms())
}

// ============================================================================
// 5. Git Diff Helper for /review
// ============================================================================

/// Coleta `git status --short` e `git diff HEAD` (ou `git diff` + `--cached` se HEAD ainda não existe) em `cwd`.
pub fn collect_workspace_git_diff(cwd: &Path, max_chars: usize) -> Value {
    let char_limit = if max_chars == 0 {
        DEFAULT_GIT_DIFF_CHARS
    } else {
        max_chars
    };

    let inside_check = Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .current_dir(cwd)
        .output();

    let is_git = match inside_check {
        Ok(out) if out.status.success() => {
            String::from_utf8_lossy(&out.stdout).trim() == "true"
        }
        _ => false,
    };

    if !is_git {
        return json!({
            "is_git": false,
            "status": "",
            "diff": "",
            "truncated": false,
        });
    }

    let status_text = Command::new("git")
        .args(["status", "--short"])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim_end().to_string())
        .unwrap_or_default();

    let diff_head = Command::new("git")
        .args(["diff", "HEAD"])
        .current_dir(cwd)
        .output();

    let raw_diff = match diff_head {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).to_string(),
        _ => {
            // Repositório sem commits (HEAD unborn): combina staged + unstaged.
            let cached = Command::new("git")
                .args(["diff", "--cached"])
                .current_dir(cwd)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            let unstaged = Command::new("git")
                .args(["diff"])
                .current_dir(cwd)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            match (cached.is_empty(), unstaged.is_empty()) {
                (false, false) => format!("{}\n{}", cached.trim_end(), unstaged),
                (false, true) => cached,
                _ => unstaged,
            }
        }
    };

    let (diff, truncated) = truncate_chars(&raw_diff, char_limit);

    json!({
        "is_git": true,
        "status": status_text,
        "diff": diff,
        "truncated": truncated,
    })
}

// ============================================================================
// Shared Shell Runner with Timeout (for Hooks & Workflows)
// ============================================================================

fn run_shell_command_with_timeout(
    command: &str,
    cwd: Option<&str>,
    envs: &[(&str, &str)],
    timeout_secs: u64,
) -> (Option<i32>, bool, String) {
    #[cfg(unix)]
    let mut cmd = {
        let mut c = Command::new("sh");
        c.arg("-c").arg(command);
        c
    };
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", command]);
        c
    };

    if let Some(dir) = cwd {
        let trimmed = dir.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_dir() {
            cmd.current_dir(trimmed);
        }
    }
    cmd.env("PATH", crate::mcp_client::enriched_path_env());
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (None, false, format!("Falha ao executar comando: {}", e)),
    };

    let stdout_handle = child.stdout.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.clamp(1, 600));
    let mut timed_out = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let out_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let err_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let stdout_str = String::from_utf8_lossy(&out_bytes).trim().to_string();
    let stderr_str = String::from_utf8_lossy(&err_bytes).trim().to_string();
    let combined = match (stdout_str.is_empty(), stderr_str.is_empty()) {
        (false, false) => format!("{}\n[stderr]\n{}", stdout_str, stderr_str),
        (false, true) => stdout_str,
        (true, false) => stderr_str,
        (true, true) => String::new(),
    };
    let combined = if timed_out {
        if combined.is_empty() {
            format!("Tempo limite excedido ({}s).", timeout_secs)
        } else {
            format!("{}\n[timeout após {}s]", combined, timeout_secs)
        }
    } else {
        combined
    };

    let (clipped, _) = truncate_chars(&combined, MAX_HOOK_OUTPUT_CHARS);
    (exit_code, timed_out, clipped)
}

// ============================================================================
// 6. Lifecycle Hooks (~/.config/tensx/hooks.json)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StudioHook {
    pub id: String,
    pub name: String,
    pub event: String, // "pre_tool" | "post_tool" | "pre_commit" | "on_stop"
    #[serde(default)]
    pub tool_pattern: String, // "*" or empty = match all, or substring/comma-separated tool names
    pub command: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_hook_timeout")]
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HookRunOutcome {
    pub blocked: bool,
    pub executed: usize,
    pub outputs: Vec<String>,
}

pub fn default_hooks_path() -> PathBuf {
    config_file_path("hooks.json")
}

fn read_hooks_unlocked(path: &Path) -> Vec<StudioHook> {
    if !path.exists() {
        return Vec::new();
    }
    match fs::read_to_string(path) {
        Ok(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn write_hooks_unlocked(path: &Path, hooks: &[StudioHook]) -> std::result::Result<(), String> {
    let serialized = serde_json::to_string_pretty(hooks)
        .map_err(|e| format!("Falha ao serializar hooks: {}", e))?;
    atomic_write_string(path, &serialized).map_err(|e| e.to_string())
}

fn normalize_hook_event(raw: &str) -> std::result::Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pre_tool" => Ok("pre_tool".to_string()),
        "post_tool" => Ok("post_tool".to_string()),
        "pre_commit" => Ok("pre_commit".to_string()),
        "on_stop" => Ok("on_stop".to_string()),
        other => Err(format!(
            "Evento de hook '{}' inválido: use pre_tool, post_tool, pre_commit ou on_stop.",
            other
        )),
    }
}

fn hook_matches_tool(pattern: &str, tool_name: &str) -> bool {
    let trimmed = pattern.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return true;
    }
    let tool_lower = tool_name.trim().to_ascii_lowercase();
    for token in trimmed.split(',') {
        let tok = token.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        if tok == "*" || tok == tool_lower || (!tool_lower.is_empty() && tool_lower.contains(&tok))
        {
            return true;
        }
    }
    false
}

pub fn list_hooks_at(path: &Path) -> Vec<StudioHook> {
    let _guard = HOOKS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read_hooks_unlocked(path)
}

pub fn list_hooks() -> Vec<StudioHook> {
    list_hooks_at(&default_hooks_path())
}

pub fn upsert_hook_at(path: &Path, mut hook: StudioHook) -> std::result::Result<StudioHook, String> {
    hook.id = hook.id.trim().to_string();
    if hook.id.is_empty() {
        hook.id = format!("hook_{}_{}", now_ms(), next_seq());
    } else if !is_valid_slug(&hook.id) {
        return Err(format!(
            "ID de hook '{}' inválido: use apenas [a-z0-9_-] (1..=64).",
            hook.id
        ));
    }

    hook.name = hook.name.trim().to_string();
    if hook.name.is_empty() {
        return Err("O nome do hook não pode ficar vazio.".to_string());
    }

    hook.event = normalize_hook_event(&hook.event)?;
    hook.tool_pattern = hook.tool_pattern.trim().to_string();
    hook.command = hook.command.trim().to_string();
    if hook.command.is_empty() {
        return Err("O comando do hook não pode ficar vazio.".to_string());
    }
    if hook.timeout_secs == 0 {
        hook.timeout_secs = default_hook_timeout();
    } else if hook.timeout_secs > 300 {
        hook.timeout_secs = 300;
    }

    let _guard = HOOKS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut hooks = read_hooks_unlocked(path);
    if let Some(existing) = hooks.iter_mut().find(|h| h.id == hook.id) {
        *existing = hook.clone();
    } else {
        hooks.push(hook.clone());
    }
    write_hooks_unlocked(path, &hooks)?;
    Ok(hook)
}

pub fn upsert_hook(hook: StudioHook) -> std::result::Result<StudioHook, String> {
    upsert_hook_at(&default_hooks_path(), hook)
}

pub fn delete_hook_at(path: &Path, id: &str) -> std::result::Result<bool, String> {
    let target = id.trim();
    let _guard = HOOKS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut hooks = read_hooks_unlocked(path);
    let before = hooks.len();
    hooks.retain(|h| h.id != target);
    if hooks.len() == before {
        return Ok(false);
    }
    write_hooks_unlocked(path, &hooks)?;
    Ok(true)
}

pub fn delete_hook(id: &str) -> std::result::Result<bool, String> {
    delete_hook_at(&default_hooks_path(), id)
}

pub fn run_hooks_for_event_at(
    path: &Path,
    event: &str,
    tool_name: &str,
    cwd: &str,
    payload_json: &str,
) -> HookRunOutcome {
    let event_norm = event.trim().to_ascii_lowercase();
    let hooks = list_hooks_at(path);
    let matching: Vec<StudioHook> = hooks
        .into_iter()
        .filter(|h| {
            h.enabled
                && h.event.eq_ignore_ascii_case(&event_norm)
                && hook_matches_tool(&h.tool_pattern, tool_name)
        })
        .collect();

    let mut outcome = HookRunOutcome {
        blocked: false,
        executed: 0,
        outputs: Vec::new(),
    };
    if matching.is_empty() {
        return outcome;
    }

    let can_block = event_norm == "pre_tool" || event_norm == "pre_commit";
    let envs = [
        ("TENSX_HOOK_EVENT", event_norm.as_str()),
        ("TENSX_HOOK_TOOL", tool_name),
        ("TENSX_HOOK_CWD", cwd),
        ("TENSX_HOOK_PAYLOAD", payload_json),
    ];

    for hook in matching {
        let timeout = if hook.timeout_secs == 0 {
            default_hook_timeout()
        } else {
            hook.timeout_secs
        };
        let (code, timed_out, output) =
            run_shell_command_with_timeout(&hook.command, Some(cwd), &envs, timeout);
        outcome.executed += 1;

        let failed = timed_out || code != Some(0);
        if can_block && failed {
            outcome.blocked = true;
        }

        let code_label = match (code, timed_out) {
            (_, true) => "timeout".to_string(),
            (Some(c), false) => format!("exit={}", c),
            (None, false) => "error".to_string(),
        };
        let entry = if output.is_empty() {
            format!("[{}] ({})", hook.name, code_label)
        } else {
            format!("[{}] ({}): {}", hook.name, code_label, output)
        };
        outcome.outputs.push(entry);
    }

    outcome
}

pub fn run_hooks_for_event(
    event: &str,
    tool_name: &str,
    cwd: &str,
    payload_json: &str,
) -> HookRunOutcome {
    run_hooks_for_event_at(&default_hooks_path(), event, tool_name, cwd, payload_json)
}

// ============================================================================
// 7. Project Rules Auto-Discovery (AGENTS.md / CLAUDE.md / .cursorrules / .tensx/rules)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DetectedProjectRule {
    pub path: String,
    pub filename: String,
    pub chars: usize,
    pub preview: String,
}

fn collect_project_rule_files(cwd: &str) -> Vec<(PathBuf, String)> {
    let trimmed = cwd.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let root = Path::new(trimmed);
    if !root.is_dir() {
        return Vec::new();
    }

    let mut candidates: Vec<(PathBuf, String)> = Vec::new();
    for rel in ["AGENTS.md", "CLAUDE.md", ".cursorrules", ".tensx/rules.md"] {
        let p = root.join(rel);
        if p.is_file() {
            candidates.push((p, rel.to_string()));
        }
    }

    let rules_dir = root.join(".tensx").join("rules");
    if rules_dir.is_dir() {
        if let Ok(rd) = fs::read_dir(&rules_dir) {
            let mut extra: Vec<(PathBuf, String)> = Vec::new();
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("md"))
                        .unwrap_or(false)
                {
                    let name = entry.file_name().to_string_lossy().to_string();
                    extra.push((p, format!(".tensx/rules/{}", name)));
                }
            }
            extra.sort_by(|a, b| a.1.cmp(&b.1));
            candidates.extend(extra);
        }
    }

    candidates
}

pub fn detect_project_rules(cwd: &str) -> Vec<DetectedProjectRule> {
    let mut found = Vec::new();
    for (full_path, filename) in collect_project_rule_files(cwd) {
        let Ok(raw) = fs::read_to_string(&full_path) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let chars = trimmed.chars().count();
        let (preview, _) = truncate_chars(trimmed, 240);
        found.push(DetectedProjectRule {
            path: to_slash_path(&full_path),
            filename,
            chars,
            preview,
        });
    }
    found
}

pub fn build_system_rules_prompt_for_cwd_at(rules_path: &Path, cwd: &str) -> String {
    let mut sections: Vec<String> = Vec::new();

    let global_prompt = build_active_rules_prompt_at(rules_path);
    if !global_prompt.trim().is_empty() {
        sections.push(global_prompt.trim().to_string());
    }

    let mut project_blocks: Vec<String> = Vec::new();
    for (full_path, filename) in collect_project_rule_files(cwd) {
        let Ok(raw) = fs::read_to_string(&full_path) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (clipped, truncated) = truncate_chars(trimmed, MAX_PROJECT_RULE_CHARS);
        let mut block = format!("### {}\n{}", filename, clipped);
        if truncated {
            block.push_str("\n...(truncado)");
        }
        project_blocks.push(block);
    }

    if !project_blocks.is_empty() {
        let mut proj = String::from("## Regras do Projeto (Auto-descobertas)\n\n");
        proj.push_str(&project_blocks.join("\n\n"));
        sections.push(proj);
    }

    sections.join("\n\n")
}

pub fn build_system_rules_prompt_for_cwd(cwd: &str) -> String {
    build_system_rules_prompt_for_cwd_at(&default_rules_path(), cwd)
}

// ============================================================================
// 8. Customization Bundles (Export / Import)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomizationBundle {
    pub version: u32,
    pub exported_at: u64,
    pub rules: Value,
    pub skills: Value,
    pub hooks: Vec<StudioHook>,
    pub mcp_servers: Value,
}

pub fn export_customization_bundle_at(
    rules_path: &Path,
    hooks_path: &Path,
    mcp_path: &Path,
) -> std::result::Result<CustomizationBundle, String> {
    let (_, all_entries) = list_rules_at(rules_path).map_err(|e| e.to_string())?;
    let rules_vec: Vec<RuleSkillEntry> = all_entries
        .iter()
        .filter(|e| e.kind == "rule")
        .cloned()
        .collect();
    let skills_vec: Vec<RuleSkillEntry> = all_entries
        .iter()
        .filter(|e| e.kind == "skill")
        .cloned()
        .collect();

    let hooks = list_hooks_at(hooks_path);

    let mcp_servers = if mcp_path.is_file() {
        match fs::read_to_string(mcp_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        {
            Some(v) => v
                .get("mcpServers")
                .cloned()
                .filter(|m| m.is_object())
                .unwrap_or_else(|| json!({})),
            None => json!({}),
        }
    } else {
        json!({})
    };

    Ok(CustomizationBundle {
        version: 1,
        exported_at: now_secs(),
        rules: serde_json::to_value(rules_vec).map_err(|e| e.to_string())?,
        skills: serde_json::to_value(skills_vec).map_err(|e| e.to_string())?,
        hooks,
        mcp_servers,
    })
}

pub fn export_customization_bundle() -> std::result::Result<CustomizationBundle, String> {
    export_customization_bundle_at(
        &default_rules_path(),
        &default_hooks_path(),
        &crate::mcp_client::default_mcp_config_path(),
    )
}

fn parse_bundle_rule_entries(val: &Value, default_kind: &str) -> std::result::Result<Vec<RuleSkillEntry>, String> {
    let Some(arr) = val.as_array() else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let mut obj = item.clone();
        if let Some(map) = obj.as_object_mut() {
            if !map.contains_key("kind")
                || map
                    .get("kind")
                    .and_then(|k| k.as_str())
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(true)
            {
                map.insert("kind".to_string(), json!(default_kind));
            }
        }
        let mut entry: RuleSkillEntry = serde_json::from_value(obj)
            .map_err(|e| format!("Entrada '{}' inválida no bundle: {}", default_kind, e))?;
        entry.id = entry.id.trim().to_string();
        entry.name = entry.name.trim().to_string();
        entry.kind = default_kind.to_string();
        entry.content = entry.content.trim().to_string();
        entry.description = entry.description.trim().to_string();
        entry.trigger = entry.trigger.trim().to_string();
        if !entry.trigger.is_empty() && !entry.trigger.starts_with('/') {
            entry.trigger = format!("/{}", entry.trigger);
        }
        if !is_valid_slug(&entry.id) {
            return Err(format!("ID de regra/skill '{}' inválido no bundle.", entry.id));
        }
        if entry.name.is_empty() || entry.content.is_empty() {
            return Err(format!(
                "Regra/skill '{}' no bundle precisa de nome e conteúdo.",
                entry.id
            ));
        }
        if entry.created_at == 0 {
            entry.created_at = now_ms();
        }
        out.push(entry);
    }
    Ok(out)
}

pub fn import_customization_bundle_at(
    rules_path: &Path,
    hooks_path: &Path,
    mcp_path: &Path,
    bundle: CustomizationBundle,
    merge: bool,
) -> std::result::Result<Value, String> {
    let incoming_rules = parse_bundle_rule_entries(&bundle.rules, "rule")?;
    let incoming_skills = parse_bundle_rule_entries(&bundle.skills, "skill")?;
    let rules_count = incoming_rules.len();
    let skills_count = incoming_skills.len();

    let mut incoming_hooks = Vec::with_capacity(bundle.hooks.len());
    for mut h in bundle.hooks {
        h.id = h.id.trim().to_string();
        if h.id.is_empty() {
            h.id = format!("hook_{}_{}", now_ms(), next_seq());
        } else if !is_valid_slug(&h.id) {
            return Err(format!("ID de hook '{}' inválido no bundle.", h.id));
        }
        h.name = h.name.trim().to_string();
        h.command = h.command.trim().to_string();
        if h.name.is_empty() || h.command.is_empty() {
            return Err(format!("Hook '{}' no bundle precisa de nome e comando.", h.id));
        }
        h.event = normalize_hook_event(&h.event)?;
        h.tool_pattern = h.tool_pattern.trim().to_string();
        if h.timeout_secs == 0 {
            h.timeout_secs = default_hook_timeout();
        } else if h.timeout_secs > 300 {
            h.timeout_secs = 300;
        }
        incoming_hooks.push(h);
    }
    let hooks_count = incoming_hooks.len();

    // 1. Rules & Skills
    {
        let _guard = RULES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut entries = if merge {
            read_rules_unlocked(rules_path).map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        for entry in incoming_rules.into_iter().chain(incoming_skills.into_iter()) {
            if let Some(existing) = entries.iter_mut().find(|e| e.id == entry.id) {
                *existing = entry;
            } else {
                entries.push(entry);
            }
        }
        write_rules_unlocked(rules_path, &entries).map_err(|e| e.to_string())?;
    }

    // 2. Hooks
    {
        let _guard = HOOKS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut hooks = if merge {
            read_hooks_unlocked(hooks_path)
        } else {
            Vec::new()
        };
        for h in incoming_hooks {
            if let Some(existing) = hooks.iter_mut().find(|x| x.id == h.id) {
                *existing = h;
            } else {
                hooks.push(h);
            }
        }
        write_hooks_unlocked(hooks_path, &hooks)?;
    }

    // 3. MCP Servers
    let incoming_mcp_map = bundle
        .mcp_servers
        .get("mcpServers")
        .and_then(|v| v.as_object())
        .or_else(|| bundle.mcp_servers.as_object())
        .cloned()
        .unwrap_or_default();
    let mcp_count = incoming_mcp_map.len();

    if mcp_count > 0 || !merge {
        let mut root_obj = if merge && mcp_path.is_file() {
            fs::read_to_string(mcp_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default()
        } else {
            serde_json::Map::new()
        };
        let mut servers_map = if merge {
            root_obj
                .get("mcpServers")
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default()
        } else {
            serde_json::Map::new()
        };
        for (k, v) in incoming_mcp_map {
            servers_map.insert(k, v);
        }
        root_obj.insert("mcpServers".to_string(), Value::Object(servers_map));
        let serialized = serde_json::to_string_pretty(&Value::Object(root_obj))
            .map_err(|e| format!("Falha ao serializar mcp.json: {}", e))?;
        atomic_write_string(mcp_path, &serialized).map_err(|e| e.to_string())?;
    }

    Ok(json!({
        "ok": true,
        "merge": merge,
        "rules_imported": rules_count,
        "skills_imported": skills_count,
        "hooks_imported": hooks_count,
        "mcp_servers_imported": mcp_count,
    }))
}

pub fn import_customization_bundle(
    bundle: CustomizationBundle,
    merge: bool,
) -> std::result::Result<Value, String> {
    import_customization_bundle_at(
        &default_rules_path(),
        &default_hooks_path(),
        &crate::mcp_client::default_mcp_config_path(),
        bundle,
        merge,
    )
}

// ============================================================================
// 9. Declarative Multi-Step Workflows (~/.config/tensx/workflows.json + .tensx/workflows/*.json)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkflowStep {
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub kind: String, // "shell" | "prompt" | "approval"
    pub command_or_prompt: String,
    #[serde(default)]
    pub cwd_override: Option<String>,
    #[serde(default)]
    pub continue_on_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkflowDefinition {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub steps: Vec<WorkflowStep>,
    #[serde(default = "default_workflow_source")]
    pub source: String, // "global" | "project"
    #[serde(default)]
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkflowStepRunResult {
    pub step_id: String,
    pub name: String,
    pub kind: String,
    pub status: String, // "done" | "failed" | "skipped" | "pending_prompt"
    pub output: String,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkflowRunReport {
    pub run_id: String,
    pub workflow_id: String,
    pub workflow_name: String,
    pub status: String, // "done" | "failed" | "pending_prompt"
    pub started_at: u64,
    pub finished_at: u64,
    pub steps: Vec<WorkflowStepRunResult>,
}

pub fn default_workflows_path() -> PathBuf {
    config_file_path("workflows.json")
}

pub fn default_workflow_runs_path() -> PathBuf {
    data_file_path("workflow_runs.json")
}

fn read_workflows_unlocked(path: &Path) -> Vec<WorkflowDefinition> {
    if !path.exists() {
        return Vec::new();
    }
    match fs::read_to_string(path) {
        Ok(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn write_workflows_unlocked(
    path: &Path,
    list: &[WorkflowDefinition],
) -> std::result::Result<(), String> {
    let serialized = serde_json::to_string_pretty(list)
        .map_err(|e| format!("Falha ao serializar workflows: {}", e))?;
    atomic_write_string(path, &serialized).map_err(|e| e.to_string())
}

fn read_project_workflows(cwd: &str) -> Vec<WorkflowDefinition> {
    let trimmed = cwd.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let dir = Path::new(trimmed).join(".tensx").join("workflows");
    if !dir.is_dir() {
        return Vec::new();
    }
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("json"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();

    let mut out = Vec::new();
    for file in files {
        let Ok(raw) = fs::read_to_string(&file) else {
            continue;
        };
        let Ok(mut wf) = serde_json::from_str::<WorkflowDefinition>(&raw) else {
            continue;
        };
        if wf.id.trim().is_empty() {
            wf.id = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("project_wf")
                .to_ascii_lowercase();
        }
        wf.source = "project".to_string();
        out.push(wf);
    }
    out
}

pub fn list_workflows_at(global_path: &Path, cwd: Option<&str>) -> Vec<WorkflowDefinition> {
    let mut list = {
        let _guard = WORKFLOWS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        read_workflows_unlocked(global_path)
    };
    for wf in &mut list {
        wf.source = "global".to_string();
    }
    if let Some(dir) = cwd {
        for proj_wf in read_project_workflows(dir) {
            if let Some(existing) = list.iter_mut().find(|w| w.id == proj_wf.id) {
                *existing = proj_wf;
            } else {
                list.push(proj_wf);
            }
        }
    }
    list
}

pub fn list_workflows(cwd: Option<&str>) -> Vec<WorkflowDefinition> {
    list_workflows_at(&default_workflows_path(), cwd)
}

pub fn upsert_workflow_at(
    global_path: &Path,
    mut wf: WorkflowDefinition,
) -> std::result::Result<WorkflowDefinition, String> {
    wf.id = wf.id.trim().to_string();
    if wf.id.is_empty() {
        wf.id = format!("wf_{}_{}", now_ms(), next_seq());
    } else if !is_valid_slug(&wf.id) {
        return Err(format!(
            "ID de workflow '{}' inválido: use apenas [a-z0-9_-] (1..=64).",
            wf.id
        ));
    }

    wf.name = wf.name.trim().to_string();
    if wf.name.is_empty() {
        return Err("O nome do workflow não pode ficar vazio.".to_string());
    }
    wf.description = wf.description.trim().to_string();
    wf.source = "global".to_string();

    for (idx, step) in wf.steps.iter_mut().enumerate() {
        step.id = step.id.trim().to_string();
        if step.id.is_empty() {
            step.id = format!("step_{}", idx + 1);
        }
        step.name = step.name.trim().to_string();
        if step.name.is_empty() {
            step.name = format!("Etapa {}", idx + 1);
        }
        let kind_norm = step.kind.trim().to_ascii_lowercase();
        if !matches!(kind_norm.as_str(), "shell" | "prompt" | "approval") {
            return Err(format!(
                "Tipo de etapa '{}' inválido: use 'shell', 'prompt' ou 'approval'.",
                step.kind
            ));
        }
        step.kind = kind_norm;
        step.command_or_prompt = step.command_or_prompt.trim().to_string();
        if step.command_or_prompt.is_empty() {
            return Err(format!(
                "Etapa '{}' precisa de comando ou prompt.",
                step.name
            ));
        }
        step.cwd_override = step
            .cwd_override
            .take()
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty());
    }

    let _guard = WORKFLOWS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read_workflows_unlocked(global_path);
    if let Some(existing) = list.iter_mut().find(|w| w.id == wf.id) {
        if wf.created_at == 0 {
            wf.created_at = if existing.created_at > 0 {
                existing.created_at
            } else {
                now_secs()
            };
        }
        *existing = wf.clone();
    } else {
        if wf.created_at == 0 {
            wf.created_at = now_secs();
        }
        list.push(wf.clone());
    }

    write_workflows_unlocked(global_path, &list)?;
    Ok(wf)
}

pub fn upsert_workflow(wf: WorkflowDefinition) -> std::result::Result<WorkflowDefinition, String> {
    upsert_workflow_at(&default_workflows_path(), wf)
}

pub fn delete_workflow_at(global_path: &Path, id: &str) -> std::result::Result<bool, String> {
    let target = id.trim();
    let _guard = WORKFLOWS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read_workflows_unlocked(global_path);
    let before = list.len();
    list.retain(|w| w.id != target);
    if list.len() == before {
        return Ok(false);
    }
    write_workflows_unlocked(global_path, &list)?;
    Ok(true)
}

pub fn delete_workflow(id: &str) -> std::result::Result<bool, String> {
    delete_workflow_at(&default_workflows_path(), id)
}

fn record_workflow_run_at(runs_path: &Path, report: &WorkflowRunReport) {
    let _guard = WORKFLOW_RUNS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut history: Vec<WorkflowRunReport> = if runs_path.is_file() {
        fs::read_to_string(runs_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    history.insert(0, report.clone());
    if history.len() > MAX_WORKFLOW_RUNS {
        history.truncate(MAX_WORKFLOW_RUNS);
    }
    if let Ok(serialized) = serde_json::to_string_pretty(&history) {
        let _ = atomic_write_string(runs_path, &serialized);
    }
}

pub fn list_workflow_runs_at(runs_path: &Path, limit: usize) -> Vec<WorkflowRunReport> {
    let cap = if limit == 0 {
        MAX_WORKFLOW_RUNS
    } else {
        limit.min(MAX_WORKFLOW_RUNS)
    };
    let _guard = WORKFLOW_RUNS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut history: Vec<WorkflowRunReport> = if runs_path.is_file() {
        fs::read_to_string(runs_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    history.truncate(cap);
    history
}

pub fn list_workflow_runs(limit: usize) -> Vec<WorkflowRunReport> {
    list_workflow_runs_at(&default_workflow_runs_path(), limit)
}

pub async fn run_workflow_shell_steps_at(
    global_path: &Path,
    runs_path: &Path,
    id: &str,
    cwd: &str,
) -> std::result::Result<WorkflowRunReport, String> {
    let target_id = id.trim();
    let workflows = list_workflows_at(global_path, Some(cwd));
    let wf = workflows
        .into_iter()
        .find(|w| w.id == target_id)
        .ok_or_else(|| format!("Workflow '{}' não encontrado.", target_id))?;

    let started_at = now_secs();
    let run_id = format!("wfrun_{}_{}", now_ms(), next_seq());
    let mut step_results: Vec<WorkflowStepRunResult> = Vec::with_capacity(wf.steps.len());
    let mut aborted = false;
    let mut has_pending_prompt = false;
    let mut prev_output = String::new();

    for step in &wf.steps {
        if aborted {
            step_results.push(WorkflowStepRunResult {
                step_id: step.id.clone(),
                name: step.name.clone(),
                kind: step.kind.clone(),
                status: "skipped".to_string(),
                output: "Ignorada devido a falha em etapa anterior.".to_string(),
                duration_ms: 0,
            });
            continue;
        }

        let step_kind = step.kind.trim().to_ascii_lowercase();
        match step_kind.as_str() {
            "shell" => {
                let effective_cwd = match &step.cwd_override {
                    Some(ov) if !ov.trim().is_empty() => {
                        let ov_path = Path::new(ov.trim());
                        if ov_path.is_absolute() {
                            ov_path.to_string_lossy().to_string()
                        } else {
                            Path::new(cwd).join(ov_path).to_string_lossy().to_string()
                        }
                    }
                    _ => cwd.to_string(),
                };
                let cmd_str = step
                    .command_or_prompt
                    .replace("{{cwd}}", cwd)
                    .replace("{{prev_output}}", &prev_output);
                let step_id_env = step.id.clone();
                let wf_id_env = wf.id.clone();
                let started_step = Instant::now();
                let (code, timed_out, output) = tokio::task::spawn_blocking(move || {
                    let envs = [
                        ("TENSX_WORKFLOW_ID", wf_id_env.as_str()),
                        ("TENSX_WORKFLOW_STEP_ID", step_id_env.as_str()),
                    ];
                    run_shell_command_with_timeout(
                        &cmd_str,
                        Some(&effective_cwd),
                        &envs,
                        DEFAULT_WORKFLOW_STEP_TIMEOUT_SECS,
                    )
                })
                .await
                .map_err(|e| format!("Falha interna ao executar etapa shell: {}", e))?;
                let duration_ms = started_step.elapsed().as_millis() as u64;
                let ok = !timed_out && code == Some(0);
                prev_output = output.clone();
                if !ok && !step.continue_on_error {
                    aborted = true;
                }
                step_results.push(WorkflowStepRunResult {
                    step_id: step.id.clone(),
                    name: step.name.clone(),
                    kind: step_kind,
                    status: if ok {
                        "done".to_string()
                    } else {
                        "failed".to_string()
                    },
                    output,
                    duration_ms,
                });
            }
            "prompt" => {
                let resolved = step
                    .command_or_prompt
                    .replace("{{cwd}}", cwd)
                    .replace("{{prev_output}}", &prev_output);
                has_pending_prompt = true;
                step_results.push(WorkflowStepRunResult {
                    step_id: step.id.clone(),
                    name: step.name.clone(),
                    kind: step_kind,
                    status: "pending_prompt".to_string(),
                    output: resolved,
                    duration_ms: 0,
                });
            }
            "approval" => {
                let resolved = step
                    .command_or_prompt
                    .replace("{{cwd}}", cwd)
                    .replace("{{prev_output}}", &prev_output);
                has_pending_prompt = true;
                step_results.push(WorkflowStepRunResult {
                    step_id: step.id.clone(),
                    name: step.name.clone(),
                    kind: step_kind,
                    status: "pending_prompt".to_string(),
                    output: format!("Aprovação necessária: {}", resolved),
                    duration_ms: 0,
                });
            }
            other => {
                step_results.push(WorkflowStepRunResult {
                    step_id: step.id.clone(),
                    name: step.name.clone(),
                    kind: other.to_string(),
                    status: "skipped".to_string(),
                    output: format!("Tipo de etapa desconhecido: {}", other),
                    duration_ms: 0,
                });
            }
        }
    }

    let finished_at = now_secs();
    let overall_status = if aborted {
        "failed".to_string()
    } else if has_pending_prompt {
        "pending_prompt".to_string()
    } else {
        "done".to_string()
    };

    let report = WorkflowRunReport {
        run_id,
        workflow_id: wf.id,
        workflow_name: wf.name,
        status: overall_status,
        started_at,
        finished_at,
        steps: step_results,
    };
    record_workflow_run_at(runs_path, &report);
    Ok(report)
}

pub async fn run_workflow_shell_steps(
    id: &str,
    cwd: &str,
) -> std::result::Result<WorkflowRunReport, String> {
    run_workflow_shell_steps_at(&default_workflows_path(), &default_workflow_runs_path(), id, cwd)
        .await
}

// ============================================================================
// Unit Tests (com caminhos temporários isolados)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "tensx_studio_feat_test_{}_{}_{}",
                tag,
                std::process::id(),
                next_seq()
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self { path: dir }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_search_and_read_workspace_files() {
        let tmp = TempDir::new("search");
        let root = &tmp.path;

        // Arquivos normais + diretórios ignorados + binários
        fs::create_dir_all(root.join("src/utils")).unwrap();
        fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        fs::create_dir_all(root.join(".git/objects")).unwrap();
        fs::create_dir_all(root.join(".venv-cuda/lib")).unwrap();
        fs::create_dir_all(root.join("target/debug")).unwrap();

        fs::write(root.join("src/main.rs"), "fn main() {\n    println!(\"olá\");\n}\n").unwrap();
        fs::write(root.join("src/utils/main_helper.rs"), "pub fn help() {}\n").unwrap();
        fs::write(root.join("README.md"), "# TensX Studio\n").unwrap();
        fs::write(root.join("model.tensx"), [0u8, 1, 2, 3]).unwrap();
        fs::write(root.join("photo.png"), [0x89, b'P', b'N', b'G', 0, 0]).unwrap();
        fs::write(root.join("raw_binary.dat"), [0u8, 0, 1, 2, 3, 4]).unwrap();
        fs::write(root.join("node_modules/pkg/main.js"), "console.log(1);").unwrap();
        fs::write(root.join(".git/objects/main"), "gitobj").unwrap();
        fs::write(root.join(".venv-cuda/lib/main.py"), "x = 1").unwrap();
        fs::write(root.join("target/debug/main.d"), "dep").unwrap();

        // Busca por "main" deve priorizar basename prefixo e ignorar pastas/binários excluídos
        let results = search_workspace_files(root, "main", 20);
        let paths: Vec<String> = results
            .iter()
            .filter_map(|v| v.get("path").and_then(|p| p.as_str()).map(String::from))
            .collect();

        assert!(paths.contains(&"src/main.rs".to_string()));
        assert!(paths.contains(&"src/utils/main_helper.rs".to_string()));
        assert_eq!(paths[0], "src/main.rs");
        assert!(!paths.iter().any(|p| p.contains("node_modules")));
        assert!(!paths.iter().any(|p| p.contains(".git")));
        assert!(!paths.iter().any(|p| p.contains(".venv")));
        assert!(!paths.iter().any(|p| p.contains("target")));
        assert!(!paths.iter().any(|p| p.ends_with(".tensx") || p.ends_with(".png")));

        // Leitura de arquivo texto com truncamento
        let snippet = read_workspace_file_snippet(root, "src/main.rs", 15).unwrap();
        assert_eq!(snippet["is_dir"], json!(false));
        assert_eq!(snippet["truncated"], json!(true));
        assert_eq!(snippet["content"].as_str().unwrap().chars().count(), 15);

        // Leitura completa
        let full = read_workspace_file_snippet(root, "src/main.rs", 1000).unwrap();
        assert_eq!(full["truncated"], json!(false));
        assert_eq!(full["lines"], json!(3));

        // Leitura de diretório
        let dir_snip = read_workspace_file_snippet(root, "src", 1000).unwrap();
        assert_eq!(dir_snip["is_dir"], json!(true));
        assert!(dir_snip["content"].as_str().unwrap().contains("utils/"));
        assert!(dir_snip["content"].as_str().unwrap().contains("main.rs"));

        // Bloqueio de binário por extensão e por conteúdo NUL
        assert!(read_workspace_file_snippet(root, "model.tensx", 1000).is_err());
        assert!(read_workspace_file_snippet(root, "raw_binary.dat", 1000).is_err());
    }

    #[test]
    fn test_rules_crud_and_prompt_building() {
        let tmp = TempDir::new("rules");
        let rules_path = tmp.path.join("rules.json");

        // Lista vazia inicialmente
        let (_, empty) = list_rules_at(&rules_path).unwrap();
        assert!(empty.is_empty());
        assert_eq!(build_active_rules_prompt_at(&rules_path), "");

        // Rejeita ID inválido
        let bad = RuleSkillEntry {
            id: "bad id!".into(),
            name: "Bad".into(),
            kind: "rule".into(),
            description: String::new(),
            content: "abc".into(),
            enabled: true,
            trigger: String::new(),
            created_at: 0,
        };
        assert!(upsert_rule_at(&rules_path, bad).is_err());

        // Cria regra sempre ativa + skill com slash trigger
        let r1 = RuleSkillEntry {
            id: "pt_br".into(),
            name: "Responder em PT-BR".into(),
            kind: "rule".into(),
            description: "Idioma padrão".into(),
            content: "Sempre responda em português do Brasil.".into(),
            enabled: true,
            trigger: String::new(),
            created_at: 0,
        };
        let s1 = RuleSkillEntry {
            id: "revisar_pr".into(),
            name: "Revisar Código".into(),
            kind: "skill".into(),
            description: "Checklist de revisão".into(),
            content: "Verifique bugs, segurança e testes.".into(),
            enabled: true,
            trigger: "revisar".into(),
            created_at: 0,
        };

        let after_r1 = upsert_rule_at(&rules_path, r1).unwrap();
        assert_eq!(after_r1.len(), 1);
        assert!(after_r1[0].created_at > 0);

        let after_s1 = upsert_rule_at(&rules_path, s1).unwrap();
        assert_eq!(after_s1.len(), 2);
        assert_eq!(after_s1[1].trigger, "/revisar");

        // Prompt deve incluir apenas kind=="rule" habilitada (não incluir "skill")
        let prompt = build_active_rules_prompt_at(&rules_path);
        assert!(prompt.contains("## Regras Persistentes do Usuário"));
        assert!(prompt.contains("Responder em PT-BR"));
        assert!(prompt.contains("Sempre responda em português do Brasil."));
        assert!(!prompt.contains("Revisar Código"));

        // Desabilitar regra -> prompt fica vazio
        toggle_rule_at(&rules_path, "pt_br", false).unwrap();
        assert_eq!(build_active_rules_prompt_at(&rules_path), "");

        // Reabilitar e deletar
        toggle_rule_at(&rules_path, "pt_br", true).unwrap();
        assert!(!build_active_rules_prompt_at(&rules_path).is_empty());

        let remaining = delete_rule_at(&rules_path, "pt_br").unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "revisar_pr");
    }

    #[test]
    fn test_checkpoints_capture_restore_and_delete() {
        let tmp = TempDir::new("checkpoints");
        let store_path = tmp.path.join("checkpoints.json");

        // Caso 1: arquivo já existente -> capturar, modificar, restaurar
        let existing_file = tmp.path.join("app.rs");
        fs::write(&existing_file, "const VERSION: u32 = 1;\n").unwrap();

        let chk1 = capture_file_checkpoint_at(&store_path, &existing_file, "edit_file")
            .expect("checkpoint existing file");
        assert!(chk1.id.starts_with("chk_"));
        assert!(chk1.existed_before);
        assert_eq!(
            chk1.previous_content.as_deref(),
            Some("const VERSION: u32 = 1;\n")
        );
        assert!(!chk1.restored);

        // Simula edição destrutiva
        fs::write(&existing_file, "const VERSION: u32 = 999;\n").unwrap();
        assert_eq!(
            fs::read_to_string(&existing_file).unwrap(),
            "const VERSION: u32 = 999;\n"
        );

        let res1 = restore_checkpoint_at(&store_path, &chk1.id).unwrap();
        assert_eq!(res1["ok"], json!(true));
        assert_eq!(res1["action"], json!("restored"));
        assert_eq!(
            fs::read_to_string(&existing_file).unwrap(),
            "const VERSION: u32 = 1;\n"
        );

        // Caso 2: arquivo ainda não existia -> capturar, criar, desfazer (deletar!)
        let new_file = tmp.path.join("created_by_agent.txt");
        assert!(!new_file.exists());

        let chk2 = capture_file_checkpoint_at(&store_path, &new_file, "write_file")
            .expect("checkpoint non-existing file");
        assert!(!chk2.existed_before);
        assert!(chk2.previous_content.is_none());

        fs::write(&new_file, "conteudo novo").unwrap();
        assert!(new_file.exists());

        let res2 = restore_checkpoint_at(&store_path, &chk2.id).unwrap();
        assert_eq!(res2["ok"], json!(true));
        assert_eq!(res2["action"], json!("deleted"));
        assert!(!new_file.exists());

        // Verifica lista e flag `restored = true`
        let listed = list_checkpoints_at(&store_path, 10);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, chk2.id);
        assert!(listed[0].restored);
        assert_eq!(listed[1].id, chk1.id);
        assert!(listed[1].restored);
    }

    #[test]
    fn test_schedules_crud_and_due_calculation() {
        let tmp = TempDir::new("schedules");
        let sched_path = tmp.path.join("schedules.json");

        let base_ms: i64 = 1_700_000_000_000;
        let t_due = ScheduledTask {
            id: "daily_audit".into(),
            name: "Auditoria Diária".into(),
            prompt: "Verifique erros nos logs.".into(),
            interval_minutes: 60,
            cron_expr: None,
            next_run_at: None,
            model: Some("qwen3".into()),
            approval_mode: "workspace".into(),
            cwd: Some("/tmp".into()),
            enable_browser: false,
            enabled: true,
            last_run_at: base_ms - 61 * 60_000,
            last_status: "ok".into(),
            last_output: "anterior".into(),
        };
        let t_not_due = ScheduledTask {
            id: "recent_job".into(),
            name: "Job Recente".into(),
            prompt: "Checar status.".into(),
            interval_minutes: 30,
            cron_expr: None,
            next_run_at: None,
            model: None,
            approval_mode: "ask".into(),
            cwd: None,
            enable_browser: false,
            enabled: true,
            last_run_at: base_ms - 10 * 60_000,
            last_status: "ok".into(),
            last_output: String::new(),
        };
        let t_running = ScheduledTask {
            id: "busy_job".into(),
            name: "Em Execução".into(),
            prompt: "Rodando.".into(),
            interval_minutes: 5,
            cron_expr: None,
            next_run_at: None,
            model: None,
            approval_mode: "full".into(),
            cwd: None,
            enable_browser: true,
            enabled: true,
            last_run_at: base_ms - 120 * 60_000,
            last_status: "running".into(),
            last_output: String::new(),
        };
        let t_disabled = ScheduledTask {
            id: "paused_job".into(),
            name: "Pausado".into(),
            prompt: "Não rodar.".into(),
            interval_minutes: 1,
            cron_expr: None,
            next_run_at: None,
            model: None,
            approval_mode: "workspace".into(),
            cwd: None,
            enable_browser: false,
            enabled: false,
            last_run_at: 0,
            last_status: "idle".into(),
            last_output: String::new(),
        };

        upsert_schedule_at(&sched_path, t_due).unwrap();
        upsert_schedule_at(&sched_path, t_not_due).unwrap();
        upsert_schedule_at(&sched_path, t_running).unwrap();
        upsert_schedule_at(&sched_path, t_disabled).unwrap();

        let due = due_schedules_at(&sched_path, base_ms);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].id, "daily_audit");

        // Marca resultado e verifica atualização
        mark_schedule_result_at(&sched_path, "daily_audit", "ok", "Tudo certo!");
        let all = list_schedules_at(&sched_path).unwrap();
        let updated = all.iter().find(|t| t.id == "daily_audit").unwrap();
        assert_eq!(updated.last_status, "ok");
        assert_eq!(updated.last_output, "Tudo certo!");
        assert!(updated.last_run_at > base_ms);

        // Toggle e delete
        toggle_schedule_at(&sched_path, "paused_job", true).unwrap();
        let due_after_toggle = due_schedules_at(&sched_path, base_ms);
        assert!(due_after_toggle.iter().any(|t| t.id == "paused_job"));

        let after_del = delete_schedule_at(&sched_path, "paused_job").unwrap();
        assert_eq!(after_del.len(), 3);
    }

    #[test]
    fn test_collect_workspace_git_diff_non_git_and_git() {
        let tmp = TempDir::new("gitdiff");
        let non_git = collect_workspace_git_diff(&tmp.path, 1000);
        assert_eq!(non_git["is_git"], json!(false));
        assert_eq!(non_git["truncated"], json!(false));

        // Testa em repo git temporário se `git` estiver disponível no ambiente
        if Command::new("git")
            .args(["init"])
            .current_dir(&tmp.path)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            fs::write(tmp.path.join("hello.txt"), "linha 1\n").unwrap();
            let _ = Command::new("git")
                .args(["add", "hello.txt"])
                .current_dir(&tmp.path)
                .output();
            let diff = collect_workspace_git_diff(&tmp.path, 4000);
            assert_eq!(diff["is_git"], json!(true));
            assert!(diff["status"].as_str().unwrap().contains("hello.txt"));
            assert!(diff["diff"].as_str().unwrap().contains("+linha 1"));
        }
    }

    #[test]
    fn test_cron_parser_validation_and_next_timestamp() {
        assert!(validate_cron_expr("*/15 * * * *").is_ok());
        assert!(validate_cron_expr("0 9 * * 1-5").is_ok());
        assert!(validate_cron_expr("5,20,35-55/10 8-18 1,15 * 0,7").is_ok());
        assert!(validate_cron_expr("@daily").is_ok());
        assert!(validate_cron_expr("* * * *").is_err());
        assert!(validate_cron_expr("60 * * * *").is_err());
        assert!(validate_cron_expr("*/0 * * * *").is_err());
        assert!(validate_cron_expr("0 25 * * *").is_err());
        assert!(validate_cron_expr("0 0 0 * *").is_err());

        // 2024-02-28 23:55:00 UTC -> next midnight is leap day 2024-02-29 00:00:00 UTC
        let base_leap = (days_from_civil(2024, 2, 28) as u64) * 86_400 + 23 * 3600 + 55 * 60;
        let next_leap = next_cron_timestamp("0 0 29 2 *", base_leap).unwrap();
        let expected_leap = (days_from_civil(2024, 2, 29) as u64) * 86_400;
        assert_eq!(next_leap, expected_leap);

        // Every 15 minutes after 10:07:30 -> 10:15:00
        let base_q = (days_from_civil(2025, 1, 15) as u64) * 86_400 + 10 * 3600 + 7 * 60 + 30;
        let next_q = next_cron_timestamp("*/15 * * * *", base_q).unwrap();
        let expected_q = (days_from_civil(2025, 1, 15) as u64) * 86_400 + 10 * 3600 + 15 * 60;
        assert_eq!(next_q, expected_q);

        // Cron due check on ScheduledTask
        let tmp = TempDir::new("cron_sched");
        let sched_path = tmp.path.join("schedules.json");
        let task = ScheduledTask {
            id: "cron_job".into(),
            name: "Cron 15m".into(),
            prompt: "Rodar check".into(),
            interval_minutes: 60,
            cron_expr: Some("*/15 * * * *".into()),
            next_run_at: None,
            model: None,
            approval_mode: "workspace".into(),
            cwd: None,
            enable_browser: false,
            enabled: true,
            last_run_at: (base_q as i64) * 1000,
            last_status: "ok".into(),
            last_output: String::new(),
        };
        let saved = upsert_schedule_at(&sched_path, task).unwrap();
        assert_eq!(saved[0].next_run_at, Some(expected_q));
        assert!(due_schedules_at(&sched_path, ((expected_q - 1) as i64) * 1000).is_empty());
        assert_eq!(
            due_schedules_at(&sched_path, (expected_q as i64) * 1000).len(),
            1
        );
    }

    #[test]
    fn test_hooks_crud_matching_and_blocking() {
        let tmp = TempDir::new("hooks");
        let hooks_path = tmp.path.join("hooks.json");

        let blocker_cmd = if cfg!(windows) {
            "echo blocked %TENSX_HOOK_EVENT% %TENSX_HOOK_TOOL% && exit /b 2"
        } else {
            "echo \"blocked $TENSX_HOOK_EVENT $TENSX_HOOK_TOOL\" && exit 2"
        };
        let logger_cmd = if cfg!(windows) {
            "echo logged %TENSX_HOOK_TOOL%"
        } else {
            "echo \"logged $TENSX_HOOK_TOOL\""
        };
        let blocker = StudioHook {
            id: "block_rm".into(),
            name: "Bloquear Shell".into(),
            event: "pre_tool".into(),
            tool_pattern: "run_shell,bash".into(),
            command: blocker_cmd.into(),
            enabled: true,
            timeout_secs: 5,
        };
        let logger = StudioHook {
            id: "post_log".into(),
            name: "Log Post".into(),
            event: "post_tool".into(),
            tool_pattern: "*".into(),
            command: logger_cmd.into(),
            enabled: true,
            timeout_secs: 5,
        };
        let disabled = StudioHook {
            id: "off_hook".into(),
            name: "Desabilitado".into(),
            event: "pre_tool".into(),
            tool_pattern: "*".into(),
            command: "exit 1".into(),
            enabled: false,
            timeout_secs: 5,
        };

        upsert_hook_at(&hooks_path, blocker).unwrap();
        upsert_hook_at(&hooks_path, logger).unwrap();
        upsert_hook_at(&hooks_path, disabled).unwrap();
        assert_eq!(list_hooks_at(&hooks_path).len(), 3);

        // Non-matching tool is not blocked
        let ok_res = run_hooks_for_event_at(
            &hooks_path,
            "pre_tool",
            "read_file",
            &tmp.path.to_string_lossy(),
            "{}",
        );
        assert!(!ok_res.blocked);
        assert_eq!(ok_res.executed, 0);

        // Matching tool is blocked by exit 2
        let blk_res = run_hooks_for_event_at(
            &hooks_path,
            "pre_tool",
            "run_shell",
            &tmp.path.to_string_lossy(),
            "{\"cmd\":\"rm -rf /\"}",
        );
        assert!(blk_res.blocked);
        assert_eq!(blk_res.executed, 1);
        assert!(blk_res.outputs[0].contains("blocked pre_tool run_shell"));

        // Post tool executes and does not block
        let post_res = run_hooks_for_event_at(
            &hooks_path,
            "post_tool",
            "write_file",
            &tmp.path.to_string_lossy(),
            "{}",
        );
        assert!(!post_res.blocked);
        assert_eq!(post_res.executed, 1);
        assert!(post_res.outputs[0].contains("logged write_file"));

        assert!(delete_hook_at(&hooks_path, "block_rm").unwrap());
        assert!(!delete_hook_at(&hooks_path, "nonexistent").unwrap());
        assert_eq!(list_hooks_at(&hooks_path).len(), 2);
    }

    #[test]
    fn test_project_rules_auto_discovery_and_prompt() {
        let tmp = TempDir::new("proj_rules");
        let root = &tmp.path;
        let rules_json = root.join("global_rules.json");

        fs::create_dir_all(root.join(".tensx/rules")).unwrap();
        fs::write(root.join("AGENTS.md"), "# Agent Rules\nUse Rust 2021.\n").unwrap();
        fs::write(root.join("CLAUDE.md"), "Keep edits small.\n").unwrap();
        fs::write(root.join(".cursorrules"), "No unwrap in prod.\n").unwrap();
        fs::write(root.join(".tensx/rules.md"), "TensX local rule.\n").unwrap();
        fs::write(root.join(".tensx/rules/security.md"), "Validate paths.\n").unwrap();

        upsert_rule_at(
            &rules_json,
            RuleSkillEntry {
                id: "global_pt".into(),
                name: "Idioma".into(),
                kind: "rule".into(),
                description: String::new(),
                content: "Responda em português.".into(),
                enabled: true,
                trigger: String::new(),
                created_at: 0,
            },
        )
        .unwrap();

        let cwd_str = root.to_string_lossy().to_string();
        let detected = detect_project_rules(&cwd_str);
        let filenames: Vec<&str> = detected.iter().map(|r| r.filename.as_str()).collect();
        assert_eq!(
            filenames,
            vec![
                "AGENTS.md",
                "CLAUDE.md",
                ".cursorrules",
                ".tensx/rules.md",
                ".tensx/rules/security.md",
            ]
        );

        let prompt = build_system_rules_prompt_for_cwd_at(&rules_json, &cwd_str);
        assert!(prompt.contains("Responda em português."));
        assert!(prompt.contains("Use Rust 2021."));
        assert!(prompt.contains("Keep edits small."));
        assert!(prompt.contains("No unwrap in prod."));
        assert!(prompt.contains("Validate paths."));
    }

    #[test]
    fn test_customization_bundle_export_and_import() {
        let tmp = TempDir::new("bundle");
        let r1 = tmp.path.join("rules1.json");
        let h1 = tmp.path.join("hooks1.json");
        let m1 = tmp.path.join("mcp1.json");

        upsert_rule_at(
            &r1,
            RuleSkillEntry {
                id: "rule_a".into(),
                name: "Regra A".into(),
                kind: "rule".into(),
                description: String::new(),
                content: "Conteúdo A".into(),
                enabled: true,
                trigger: String::new(),
                created_at: 0,
            },
        )
        .unwrap();
        upsert_rule_at(
            &r1,
            RuleSkillEntry {
                id: "skill_b".into(),
                name: "Skill B".into(),
                kind: "skill".into(),
                description: String::new(),
                content: "Passos B".into(),
                enabled: true,
                trigger: "/b".into(),
                created_at: 0,
            },
        )
        .unwrap();
        upsert_hook_at(
            &h1,
            StudioHook {
                id: "hook_a".into(),
                name: "Hook A".into(),
                event: "on_stop".into(),
                tool_pattern: "*".into(),
                command: "echo ok".into(),
                enabled: true,
                timeout_secs: 10,
            },
        )
        .unwrap();
        fs::write(
            &m1,
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "fs": { "command": "npx", "args": ["-y", "server-fs"] }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let bundle = export_customization_bundle_at(&r1, &h1, &m1).unwrap();
        assert_eq!(bundle.version, 1);
        assert_eq!(bundle.rules.as_array().unwrap().len(), 1);
        assert_eq!(bundle.skills.as_array().unwrap().len(), 1);
        assert_eq!(bundle.hooks.len(), 1);
        assert!(bundle.mcp_servers.get("fs").is_some());

        // Import into fresh target with existing entry (merge=true)
        let r2 = tmp.path.join("rules2.json");
        let h2 = tmp.path.join("hooks2.json");
        let m2 = tmp.path.join("mcp2.json");
        upsert_rule_at(
            &r2,
            RuleSkillEntry {
                id: "existing_r".into(),
                name: "Existente".into(),
                kind: "rule".into(),
                description: String::new(),
                content: "Manter".into(),
                enabled: true,
                trigger: String::new(),
                created_at: 0,
            },
        )
        .unwrap();

        let summary = import_customization_bundle_at(&r2, &h2, &m2, bundle.clone(), true).unwrap();
        assert_eq!(summary["rules_imported"], json!(1));
        assert_eq!(summary["skills_imported"], json!(1));
        assert_eq!(summary["hooks_imported"], json!(1));
        assert_eq!(summary["mcp_servers_imported"], json!(1));
        assert_eq!(list_rules_at(&r2).unwrap().1.len(), 3);
        assert_eq!(list_hooks_at(&h2).len(), 1);

        // Replace mode (merge=false)
        let _ = import_customization_bundle_at(&r2, &h2, &m2, bundle, false).unwrap();
        assert_eq!(list_rules_at(&r2).unwrap().1.len(), 2);
    }

    #[tokio::test]
    async fn test_workflows_crud_and_shell_execution() {
        let tmp = TempDir::new("workflows");
        let wf_path = tmp.path.join("workflows.json");
        let runs_path = tmp.path.join("workflow_runs.json");
        let cwd = tmp.path.to_string_lossy().to_string();

        let wf = WorkflowDefinition {
            id: "ci_check".into(),
            name: "CI Rápido".into(),
            description: "Roda passo shell e prepara prompt".into(),
            steps: vec![
                WorkflowStep {
                    id: "s1".into(),
                    name: "Eco".into(),
                    kind: "shell".into(),
                    command_or_prompt: "echo WF_STEP_OK".into(),
                    cwd_override: None,
                    continue_on_error: false,
                },
                WorkflowStep {
                    id: "s2".into(),
                    name: "Resumir".into(),
                    kind: "prompt".into(),
                    command_or_prompt: "Analise saída: {{prev_output}}".into(),
                    cwd_override: None,
                    continue_on_error: false,
                },
            ],
            source: "global".into(),
            created_at: 0,
        };

        let saved = upsert_workflow_at(&wf_path, wf).unwrap();
        assert_eq!(saved.id, "ci_check");
        assert_eq!(list_workflows_at(&wf_path, Some(&cwd)).len(), 1);

        let report = run_workflow_shell_steps_at(&wf_path, &runs_path, "ci_check", &cwd)
            .await
            .unwrap();
        assert_eq!(report.status, "pending_prompt");
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].status, "done");
        assert!(report.steps[0].output.contains("WF_STEP_OK"));
        assert_eq!(report.steps[1].status, "pending_prompt");
        assert!(report.steps[1].output.contains("WF_STEP_OK"));
        assert_eq!(list_workflow_runs_at(&runs_path, 5).len(), 1);

        assert!(delete_workflow_at(&wf_path, "ci_check").unwrap());
        assert!(list_workflows_at(&wf_path, Some(&cwd)).is_empty());
    }

    #[test]
    fn test_skills_md_discovery_priority_save_and_delete() {
        let tmp = TempDir::new("skills_md");
        let rules_path = tmp.path.join("rules.json");
        let global_skills = tmp.path.join("global_skills");
        let proj = tmp.path.join("proj");
        std::fs::create_dir_all(&proj).unwrap();

        let g_saved = save_skill_md_at(
            &global_skills,
            "global",
            None,
            "rust-pro",
            "Rust Global",
            "Guia global",
            "rust",
            "Use zero-copy sempre.",
        )
        .expect("save global skill");
        assert_eq!(g_saved.id, "rust-pro");
        assert_eq!(g_saved.scope, "global");
        assert_eq!(g_saved.trigger, "/rust");

        // Skill de projeto com o mesmo ID deve sobrescrever a global quando o projeto está aberto
        let p_saved = save_skill_md_at(
            &global_skills,
            "project",
            Some(&proj.to_string_lossy()),
            "rust-pro",
            "Rust do Projeto",
            "Override local",
            "/rust-local",
            "No projeto use async tokio.",
        )
        .expect("save project skill");
        assert_eq!(p_saved.scope, "project");
        assert_eq!(p_saved.trigger, "/rust-local");

        let only_global = list_all_skills_with_paths(&rules_path, &global_skills, None);
        assert_eq!(only_global.len(), 1);
        assert_eq!(only_global[0].name, "Rust Global");

        let with_proj =
            list_all_skills_with_paths(&rules_path, &global_skills, Some(&proj.to_string_lossy()));
        assert_eq!(with_proj.len(), 1);
        assert_eq!(with_proj[0].name, "Rust do Projeto");
        assert_eq!(with_proj[0].scope, "project");

        assert!(delete_skill_by_id_at(
            &rules_path,
            &global_skills,
            "project",
            Some(&proj.to_string_lossy()),
            "rust-pro",
        )
        .unwrap());
        let after_proj_del =
            list_all_skills_with_paths(&rules_path, &global_skills, Some(&proj.to_string_lossy()));
        assert_eq!(after_proj_del.len(), 1);
        assert_eq!(after_proj_del[0].scope, "global");

        assert!(curated_skill_templates().len() >= 6);
    }
}

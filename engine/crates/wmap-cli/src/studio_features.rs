//! Recursos avançados de produtividade do WMap Studio (estilo Antigravity):
//! 1. Busca e leitura de arquivos/pastas do workspace para menções `@arquivo` / `@pasta`
//! 2. Armazenamento persistente de Regras e Skills (`~/.config/wmap/rules.json`)
//! 3. Checkpoints de edição de arquivos com Undo em 1 clique (`~/.local/share/wmap/checkpoints.json`)
//! 4. Automações agendadas locais (`/schedule`, `~/.config/wmap/schedules.json`)
//! 5. Coleta de diff Git do workspace para `/review`

#![allow(dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_WALK_DEPTH: usize = 5;
const MAX_WALK_ENTRIES: usize = 20_000;
const DEFAULT_SNIPPET_CHARS: usize = 12_000;
const MAX_READ_BYTES_CAP: usize = 4 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: u64 = 512 * 1024; // 512 KiB
const MAX_CHECKPOINTS: usize = 50;
const MAX_SCHEDULE_OUTPUT_CHARS: usize = 16_000;
const DEFAULT_GIT_DIFF_CHARS: usize = 24_000;

static SEQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static RULES_LOCK: Mutex<()> = Mutex::new(());
static CHECKPOINTS_LOCK: Mutex<()> = Mutex::new(());
static SCHEDULES_LOCK: Mutex<()> = Mutex::new(());

fn default_true() -> bool {
    true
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

fn next_seq() -> u64 {
    SEQ_COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn config_file_path(filename: &str) -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("wmap").join(filename);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("wmap").join(filename);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("wmap")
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
                return PathBuf::from(local).join("wmap").join(filename);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("wmap").join(filename);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("wmap")
                    .join(filename);
            }
        }
    }
    PathBuf::from(filename)
}

fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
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
        .unwrap_or("wmap");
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
        "wmap"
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
// 2. Persistent Rules & Skills Store (~/.config/wmap/rules.json)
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

/// Caminho padrão do arquivo de regras e skills (`~/.config/wmap/rules.json` ou `%APPDATA%\wmap\rules.json`).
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
// 3. File Edit Checkpoints / 1-Click Undo (~/.local/share/wmap/checkpoints.json)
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

/// Caminho padrão do store de checkpoints (`~/.local/share/wmap/checkpoints.json` ou `%LOCALAPPDATA%\wmap\checkpoints.json`).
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

/// Caminho padrão dos agendamentos locais (`~/.config/wmap/schedules.json` ou `%APPDATA%\wmap\schedules.json`).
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
        // Preserva histórico de execução se o caller estiver apenas editando configuração.
        if task.last_run_at == 0
            && task.last_output.is_empty()
            && task.last_status == "idle"
        {
            task.last_run_at = existing.last_run_at;
            task.last_status = existing.last_status.clone();
            task.last_output = existing.last_output.clone();
        }
        *existing = task;
    } else {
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
        }
        task.last_output = clipped_output;
        let _ = write_schedules_unlocked(path, &tasks);
    }
}

pub fn mark_schedule_result(id: &str, status: &str, output: &str) {
    mark_schedule_result_at(&default_schedules_path(), id, status, output);
}

pub fn filter_due_schedules(tasks: &[ScheduledTask], current_ms: i64) -> Vec<ScheduledTask> {
    tasks
        .iter()
        .filter(|t| {
            if !t.enabled || t.last_status == "running" {
                return false;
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
                "wmap_studio_feat_test_{}_{}_{}",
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
        fs::write(root.join("README.md"), "# WMap Studio\n").unwrap();
        fs::write(root.join("model.wmap"), [0u8, 1, 2, 3]).unwrap();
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
        assert!(!paths.iter().any(|p| p.ends_with(".wmap") || p.ends_with(".png")));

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
        assert!(read_workspace_file_snippet(root, "model.wmap", 1000).is_err());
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
}

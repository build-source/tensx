//! Persistência local em SQLite (WAL) para conversas, mensagens e anexos (imagens) do TensX Studio.
//! Compilado com `rusqlite` (`bundled`), sem nenhuma dependência externa de sistema no Linux ou Windows.

use anyhow::{Context, Result};
use base64::Engine as _;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static ATT_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct ConversationConflict {
    pub expected: i64,
    pub actual: i64,
}

impl std::fmt::Display for ConversationConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Conversa alterada em outro dispositivo (revisão {} → {})", self.expected, self.actual)
    }
}

impl std::error::Error for ConversationConflict {}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn next_attachment_id() -> String {
    let ts = now_ms();
    let seq = ATT_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("att_{}_{}", ts, seq)
}

/// Caminho padrão do banco SQLite local do TensX Studio (Linux/macOS/Windows).
pub fn default_db_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("tensx").join("studio.db");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("tensx").join("studio.db");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("tensx")
                    .join("studio.db");
            }
        }
    }
    PathBuf::from("tensx-studio.db")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentMeta {
    pub id: String,
    pub filename: String,
    pub mime_type: String,
    pub size_bytes: usize,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub meta: String,
    #[serde(default)]
    pub attachments: Vec<AttachmentMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationSummary {
    pub id: String,
    pub revision: i64,
    pub title: String,
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub message_count: usize,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub starred: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub folder: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub active_skills: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationDetail {
    pub id: String,
    pub revision: i64,
    pub title: String,
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub starred: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub folder: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub active_skills: Vec<String>,
    pub messages: Vec<StoredMessage>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversationMetaUpdate {
    pub title: Option<String>,
    pub pinned: Option<bool>,
    pub starred: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub folder: Option<String>,
    pub system_prompt: Option<String>,
    pub active_skills: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageSearchHit {
    pub conversation_id: String,
    pub title: String,
    pub message_idx: usize,
    pub role: String,
    pub snippet: String,
    pub updated_at: i64,
    pub pinned: bool,
    pub starred: bool,
    pub folder: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertAttachmentInput {
    /// ID de anexo já salvo no SQLite (evita reenvio de bytes em turnos seguintes).
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub mime_type: Option<String>,
    /// Conteúdo base64 puro ou `data:<mime>;base64,<payload>` para novos anexos.
    #[serde(default)]
    pub data_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertMessageInput {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub meta: String,
    #[serde(default)]
    pub attachments: Vec<UpsertAttachmentInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertConversationInput {
    pub title: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub created_at: Option<i64>,
    #[serde(default)]
    pub updated_at: Option<i64>,
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub starred: Option<bool>,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub folder: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub active_skills: Option<Vec<String>>,
    #[serde(default)]
    pub messages: Vec<UpsertMessageInput>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StorageStats {
    pub db_path: String,
    pub db_size_bytes: u64,
    pub conversations_count: i64,
    pub messages_count: i64,
    pub attachments_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentAuditEntry {
    pub id: i64,
    pub session_id: String,
    pub tool_name: String,
    pub approval_mode: String,
    pub decision: String, // "auto" | "approved" | "denied"
    pub args_preview: String,
    pub ok: bool,
    pub output_preview: String,
    pub created_at: i64,
}

pub struct AttachmentBlob {
    pub filename: String,
    pub mime_type: String,
    pub data: Vec<u8>,
}

pub struct StudioDb {
    path: PathBuf,
    conn: Mutex<Connection>,
}

fn parse_base64_and_mime(raw: &str, fallback_mime: Option<&str>) -> Result<(String, Vec<u8>)> {
    let trimmed = raw.trim();
    let (detected_mime, b64_part) = if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some((header, payload)) = rest.split_once(',') {
            let mime = header
                .split(';')
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("application/octet-stream");
            (mime.to_string(), payload.trim())
        } else {
            (
                fallback_mime.unwrap_or("image/png").to_string(),
                trimmed,
            )
        }
    } else {
        (
            fallback_mime.unwrap_or("image/png").to_string(),
            trimmed,
        )
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64_part)
        .context("Falha ao decodificar anexo base64")?;
    Ok((detected_mime, bytes))
}

fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in tags {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn parse_tags_json(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn build_fts5_query(query: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for token in query.split(|c: char| !c.is_alphanumeric()) {
        if token.is_empty() {
            continue;
        }
        let escaped = token.replace('"', "\"\"");
        parts.push(format!("\"{}\"*", escaped));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn escape_like_pattern(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('%');
    for ch in s.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out.push('%');
    out
}

fn build_fallback_snippet(content: &str, query: &str) -> String {
    let orig_chars: Vec<char> = content.chars().collect();
    if orig_chars.is_empty() {
        return String::new();
    }
    let lower_chars: Vec<char> = orig_chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    let needle_chars: Vec<char> = query
        .trim()
        .chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect();

    if !needle_chars.is_empty() && needle_chars.len() <= lower_chars.len() {
        if let Some(pos) = lower_chars
            .windows(needle_chars.len())
            .position(|w| w == needle_chars.as_slice())
        {
            let start = pos.saturating_sub(40);
            let match_end = pos + needle_chars.len();
            let end = (match_end + 60).min(orig_chars.len());
            let mut out = String::new();
            if start > 0 {
                out.push('…');
            }
            for &c in &orig_chars[start..pos] {
                out.push(c);
            }
            out.push('«');
            for &c in &orig_chars[pos..match_end] {
                out.push(c);
            }
            out.push('»');
            for &c in &orig_chars[match_end..end] {
                out.push(c);
            }
            if end < orig_chars.len() {
                out.push('…');
            }
            return out;
        }
    }

    let max_chars = 120;
    if orig_chars.len() > max_chars {
        let mut out: String = orig_chars[..max_chars].iter().collect();
        out.push('…');
        out
    } else {
        content.to_string()
    }
}

fn fold_ascii_char(c: char) -> Option<char> {
    let lower = c.to_lowercase().next().unwrap_or(c);
    let mapped = match lower {
        'a'..='z' | '0'..='9' => lower,
        'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ç' => 'c',
        'ñ' => 'n',
        'ý' | 'ÿ' => 'y',
        _ => return None,
    };
    Some(mapped)
}

fn slugify_segment(raw: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut last_dash = true;
    for ch in raw.chars() {
        if let Some(c) = fold_ascii_char(ch) {
            if out.len() >= max_len {
                break;
            }
            out.push(c);
            last_dash = false;
        } else if !last_dash {
            if out.len() >= max_len {
                break;
            }
            out.push('-');
            last_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn slugify_filename(title: &str, fallback_id: &str) -> String {
    let slug = slugify_segment(title, 64);
    if !slug.is_empty() {
        return slug;
    }
    let id_slug = slugify_segment(fallback_id, 64);
    if !id_slug.is_empty() {
        return id_slug;
    }
    "conversa".to_string()
}

fn format_timestamp_iso(ms: i64) -> String {
    if ms <= 0 {
        return "1970-01-01T00:00:00Z".to_string();
    }
    let total_secs = ms / 1000;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, minute, second
    )
}

impl StudioDb {
    fn migrate_conversations_schema(conn: &Connection) -> Result<()> {
        let mut existing_cols: HashSet<String> = HashSet::new();
        {
            let mut stmt = conn.prepare("PRAGMA table_info(conversations)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            for row in rows {
                existing_cols.insert(row?.to_lowercase());
            }
        }

        let migrations: [(&str, &str); 7] = [
            (
                "revision",
                "ALTER TABLE conversations ADD COLUMN revision INTEGER NOT NULL DEFAULT 1",
            ),
            (
                "pinned",
                "ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "starred",
                "ALTER TABLE conversations ADD COLUMN starred INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "tags_json",
                "ALTER TABLE conversations ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'",
            ),
            (
                "folder",
                "ALTER TABLE conversations ADD COLUMN folder TEXT NOT NULL DEFAULT ''",
            ),
            (
                "system_prompt",
                "ALTER TABLE conversations ADD COLUMN system_prompt TEXT NOT NULL DEFAULT ''",
            ),
            (
                "active_skills_json",
                "ALTER TABLE conversations ADD COLUMN active_skills_json TEXT NOT NULL DEFAULT '[]'",
            ),
        ];

        for (col, ddl) in migrations {
            if !existing_cols.contains(col) {
                conn.execute(ddl, [])
                    .with_context(|| format!("Falha ao migrar coluna conversations.{}", col))?;
            }
        }

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversations_pinned_updated
             ON conversations(pinned DESC, updated_at DESC)",
            [],
        )
        .context("Falha ao criar índice idx_conversations_pinned_updated")?;

        Ok(())
    }

    fn backfill_messages_fts_if_needed(conn: &mut Connection) -> Result<()> {
        let fts_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM messages_fts", [], |r| r.get(0))?;
        if fts_count > 0 {
            return Ok(());
        }
        let conv_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))?;
        if conv_count == 0 {
            return Ok(());
        }
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO messages_fts (conversation_id, message_idx, role, content)
             SELECT conversation_id, seq, role, content
             FROM messages
             WHERE TRIM(content) != ''
             ORDER BY conversation_id, seq ASC",
            [],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Falha ao criar diretório do banco SQLite: {}", parent.display())
                })?;
            }
        }
        let mut conn = Connection::open(path)
            .with_context(|| format!("Falha ao abrir banco SQLite em {}", path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA temp_store = MEMORY;
            PRAGMA cache_size = -16000;
            PRAGMA mmap_size = 67108864;

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                pinned INTEGER NOT NULL DEFAULT 0,
                starred INTEGER NOT NULL DEFAULT 0,
                tags_json TEXT NOT NULL DEFAULT '[]',
                folder TEXT NOT NULL DEFAULT '',
                system_prompt TEXT NOT NULL DEFAULT '',
                active_skills_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations(updated_at DESC);

            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                data BLOB NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_attachments_conv
                ON attachments(conversation_id);

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                thinking TEXT NOT NULL DEFAULT '',
                meta TEXT NOT NULL DEFAULT '',
                attachment_ids TEXT NOT NULL DEFAULT '[]',
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conv_seq
                ON messages(conversation_id, seq);

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                conversation_id UNINDEXED,
                message_idx UNINDEXED,
                role UNINDEXED,
                content,
                tokenize = 'unicode61 remove_diacritics 2'
            );

            CREATE TABLE IF NOT EXISTS agent_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                approval_mode TEXT NOT NULL,
                decision TEXT NOT NULL,
                args_preview TEXT NOT NULL,
                ok INTEGER NOT NULL,
                output_preview TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_agent_audit_created
                ON agent_audit(created_at DESC);
            ",
        )
        .context("Falha ao inicializar schema SQLite do TensX Studio")?;

        Self::migrate_conversations_schema(&conn)?;
        Self::backfill_messages_fts_if_needed(&mut conn)?;

        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn stats(&self) -> Result<StorageStats> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let conversations_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))?;
        let messages_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))?;
        let attachments_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM attachments", [], |r| r.get(0))?;
        let db_size_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        Ok(StorageStats {
            db_path: self.path.display().to_string(),
            db_size_bytes,
            conversations_count,
            messages_count,
            attachments_count,
        })
    }

    pub fn list_conversations(&self) -> Result<Vec<ConversationSummary>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = conn.prepare(
            "SELECT c.id, c.title, c.model, c.created_at, c.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_cnt,
                    c.pinned, c.starred, c.tags_json, c.folder, c.system_prompt, c.active_skills_json, c.revision
             FROM conversations c
             ORDER BY c.pinned DESC, c.updated_at DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            let tags_json: String = r.get(8)?;
            let skills_json: String = r.get(11)?;
            Ok(ConversationSummary {
                id: r.get(0)?,
                revision: r.get(12)?,
                title: r.get(1)?,
                model: r.get(2)?,
                created_at: r.get(3)?,
                updated_at: r.get(4)?,
                message_count: r.get::<_, i64>(5)?.max(0) as usize,
                pinned: r.get::<_, i64>(6)? != 0,
                starred: r.get::<_, i64>(7)? != 0,
                tags: parse_tags_json(&tags_json),
                folder: r.get(9)?,
                system_prompt: r.get(10)?,
                active_skills: parse_tags_json(&skills_json),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    fn load_conversation_locked(conn: &Connection, id: &str) -> Result<Option<ConversationDetail>> {
        let header: Option<(String, String, String, i64, i64, i64, i64, String, String, String, String, i64)> = conn
            .query_row(
                "SELECT id, title, model, created_at, updated_at, pinned, starred, tags_json, folder, system_prompt, active_skills_json, revision
                 FROM conversations WHERE id = ?1",
                params![id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                        r.get(9)?,
                        r.get(10)?,
                        r.get(11)?,
                    ))
                },
            )
            .optional()?;
        let Some((id, title, model, created_at, updated_at, pinned, starred, tags_json, folder, system_prompt, skills_json, revision)) =
            header
        else {
            return Ok(None);
        };

        let mut att_map: HashMap<String, AttachmentMeta> = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT id, filename, mime_type, size_bytes FROM attachments WHERE conversation_id = ?1",
            )?;
            let rows = stmt.query_map(params![&id], |r| {
                let att_id: String = r.get(0)?;
                Ok(AttachmentMeta {
                    url: format!("/api/studio/attachments/{}", att_id),
                    id: att_id,
                    filename: r.get(1)?,
                    mime_type: r.get(2)?,
                    size_bytes: r.get::<_, i64>(3)?.max(0) as usize,
                })
            })?;
            for row in rows {
                let meta = row?;
                att_map.insert(meta.id.clone(), meta);
            }
        }

        let mut messages = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT role, content, thinking, meta, attachment_ids
                 FROM messages
                 WHERE conversation_id = ?1
                 ORDER BY seq ASC",
            )?;
            let rows = stmt.query_map(params![&id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for row in rows {
                let (role, content, thinking, meta, att_ids_json) = row?;
                let att_ids: Vec<String> = serde_json::from_str(&att_ids_json).unwrap_or_default();
                let attachments = att_ids
                    .into_iter()
                    .filter_map(|aid| att_map.get(&aid).cloned())
                    .collect();
                messages.push(StoredMessage {
                    role,
                    content,
                    thinking,
                    meta,
                    attachments,
                });
            }
        }

        Ok(Some(ConversationDetail {
            id,
            revision,
            title,
            model,
            created_at,
            updated_at,
            pinned: pinned != 0,
            starred: starred != 0,
            tags: parse_tags_json(&tags_json),
            folder,
            system_prompt,
            active_skills: parse_tags_json(&skills_json),
            messages,
        }))
    }

    pub fn get_conversation(&self, id: &str) -> Result<Option<ConversationDetail>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        Self::load_conversation_locked(&conn, id)
    }

    pub fn upsert_conversation(
        &self,
        id: &str,
        input: UpsertConversationInput,
    ) -> Result<ConversationDetail> {
        self.upsert_conversation_checked(id, input, None)
    }

    pub fn upsert_conversation_checked(
        &self,
        id: &str,
        input: UpsertConversationInput,
        expected_revision: Option<i64>,
    ) -> Result<ConversationDetail> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        if let Some(expected) = expected_revision {
            let actual: i64 = tx.query_row(
                "SELECT revision FROM conversations WHERE id = ?1", params![id], |r| r.get(0),
            ).optional()?.unwrap_or(0);
            if expected != actual {
                return Err(ConversationConflict { expected, actual }.into());
            }
        }

        let now = now_ms();
        let existing_row: Option<(i64, i64, i64, String, String, String, String)> = tx
            .query_row(
                "SELECT created_at, pinned, starred, tags_json, folder, system_prompt, active_skills_json FROM conversations WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?)),
            )
            .optional()?;
        let (existing_created, existing_pinned, existing_starred, existing_tags_json, existing_folder, existing_system_prompt, existing_skills_json) =
            match existing_row {
                Some((c, p, s, t, f, sp, sk)) => (Some(c), p, s, t, f, sp, sk),
                None => (None, 0i64, 0i64, "[]".to_string(), String::new(), String::new(), "[]".to_string()),
            };
        let created_at = existing_created.or(input.created_at).unwrap_or(now);
        let updated_at = input.updated_at.unwrap_or(now);
        let title = if input.title.trim().is_empty() {
            "Nova conversa".to_string()
        } else {
            input.title.clone()
        };
        let pinned = input
            .pinned
            .map(|b| if b { 1i64 } else { 0i64 })
            .unwrap_or(existing_pinned);
        let starred = input
            .starred
            .map(|b| if b { 1i64 } else { 0i64 })
            .unwrap_or(existing_starred);
        let tags_json = match input.tags {
            Some(tags) => serde_json::to_string(&normalize_tags(tags))?,
            None => existing_tags_json,
        };
        let folder = match input.folder {
            Some(f) => f.trim().to_string(),
            None => existing_folder,
        };
        let system_prompt = match input.system_prompt {
            Some(sp) => sp.trim().to_string(),
            None => existing_system_prompt,
        };
        let active_skills_json = match input.active_skills {
            Some(sk) => serde_json::to_string(&normalize_tags(sk))?,
            None => existing_skills_json,
        };

        tx.execute(
            "INSERT INTO conversations (id, title, model, created_at, updated_at, pinned, starred, tags_json, folder, system_prompt, active_skills_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                model = excluded.model,
                updated_at = excluded.updated_at,
                pinned = excluded.pinned,
                starred = excluded.starred,
                tags_json = excluded.tags_json,
                folder = excluded.folder,
                system_prompt = excluded.system_prompt,
                active_skills_json = excluded.active_skills_json,
                revision = conversations.revision + 1",
            params![
                id,
                &title,
                &input.model,
                created_at,
                updated_at,
                pinned,
                starred,
                &tags_json,
                &folder,
                &system_prompt,
                &active_skills_json
            ],
        )?;

        // Coleta anexos já existentes nesta conversa para preservá-los sem re-upload
        let mut existing_att_ids: HashSet<String> = HashSet::new();
        {
            let mut stmt =
                tx.prepare("SELECT id FROM attachments WHERE conversation_id = ?1")?;
            let rows = stmt.query_map(params![id], |r| r.get::<_, String>(0))?;
            for row in rows {
                existing_att_ids.insert(row?);
            }
        }

        let mut referenced_att_ids: HashSet<String> = HashSet::new();
        let mut resolved_msgs: Vec<(String, String, String, String, Vec<String>)> =
            Vec::with_capacity(input.messages.len());

        for msg in input.messages {
            let mut msg_att_ids = Vec::new();
            for att in msg.attachments {
                if let Some(ref existing_id) = att.id {
                    if existing_att_ids.contains(existing_id) {
                        referenced_att_ids.insert(existing_id.clone());
                        msg_att_ids.push(existing_id.clone());
                        continue;
                    }
                }
                if let Some(ref raw_b64) = att.data_base64 {
                    if !raw_b64.trim().is_empty() {
                        let (mime, bytes) =
                            parse_base64_and_mime(raw_b64, att.mime_type.as_deref())?;
                        let att_id = att
                            .id
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(next_attachment_id);
                        let filename = att
                            .filename
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(|| "imagem.png".to_string());
                        tx.execute(
                            "INSERT OR REPLACE INTO attachments
                                (id, conversation_id, filename, mime_type, size_bytes, data, created_at)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                            params![
                                &att_id,
                                id,
                                &filename,
                                &mime,
                                bytes.len() as i64,
                                &bytes,
                                now
                            ],
                        )?;
                        existing_att_ids.insert(att_id.clone());
                        referenced_att_ids.insert(att_id.clone());
                        msg_att_ids.push(att_id);
                    }
                }
            }
            resolved_msgs.push((msg.role, msg.content, msg.thinking, msg.meta, msg_att_ids));
        }

        // Atualiza as mensagens da conversa e sincroniza o índice FTS5
        tx.execute("DELETE FROM messages WHERE conversation_id = ?1", params![id])?;
        tx.execute(
            "DELETE FROM messages_fts WHERE conversation_id = ?1",
            params![id],
        )?;
        for (seq, (role, content, thinking, meta, att_ids)) in resolved_msgs.into_iter().enumerate() {
            let att_ids_json = serde_json::to_string(&att_ids)?;
            tx.execute(
                "INSERT INTO messages (conversation_id, seq, role, content, thinking, meta, attachment_ids, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![id, seq as i64, &role, &content, &thinking, &meta, &att_ids_json, now],
            )?;
            if !content.trim().is_empty() {
                tx.execute(
                    "INSERT INTO messages_fts (conversation_id, message_idx, role, content)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![id, seq as i64, &role, &content],
                )?;
            }
        }

        // Remove anexos órfãos desta conversa (ex.: após limpar a conversa)
        for old_id in existing_att_ids {
            if !referenced_att_ids.contains(&old_id) {
                tx.execute(
                    "DELETE FROM attachments WHERE id = ?1 AND conversation_id = ?2",
                    params![old_id, id],
                )?;
            }
        }

        let detail = Self::load_conversation_locked(&tx, id)?
            .ok_or_else(|| anyhow::anyhow!("Falha ao recarregar conversa salva {}", id))?;
        tx.commit()?;
        Ok(detail)
    }

    pub fn delete_conversation(&self, id: &str) -> Result<bool> {
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM messages_fts WHERE conversation_id = ?1",
            params![id],
        )?;
        let rows = tx.execute("DELETE FROM conversations WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(rows > 0)
    }

    pub fn update_conversation_meta(
        &self,
        id: &str,
        patch: ConversationMetaUpdate,
    ) -> std::result::Result<bool, String> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let existing: Option<(String, i64, i64, String, String, String, String)> = conn
            .query_row(
                "SELECT title, pinned, starred, tags_json, folder, system_prompt, active_skills_json FROM conversations WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?)),
            )
            .optional()
            .map_err(|e| format!("Falha ao buscar metadados da conversa: {}", e))?;

        let Some((mut title, mut pinned, mut starred, mut tags_json, mut folder, mut system_prompt, mut active_skills_json)) = existing else {
            return Ok(false);
        };

        if let Some(new_title) = patch.title {
            let trimmed = new_title.trim();
            title = if trimmed.is_empty() {
                "Nova conversa".to_string()
            } else {
                trimmed.to_string()
            };
        }
        if let Some(p) = patch.pinned {
            pinned = if p { 1 } else { 0 };
        }
        if let Some(s) = patch.starred {
            starred = if s { 1 } else { 0 };
        }
        if let Some(tags) = patch.tags {
            tags_json = serde_json::to_string(&normalize_tags(tags))
                .map_err(|e| format!("Falha ao serializar tags da conversa: {}", e))?;
        }
        if let Some(f) = patch.folder {
            folder = f.trim().to_string();
        }
        if let Some(sp) = patch.system_prompt {
            system_prompt = sp.trim().to_string();
        }
        if let Some(sk) = patch.active_skills {
            active_skills_json = serde_json::to_string(&normalize_tags(sk))
                .map_err(|e| format!("Falha ao serializar skills da conversa: {}", e))?;
        }

        let rows = conn
            .execute(
                "UPDATE conversations
                 SET title = ?1, pinned = ?2, starred = ?3, tags_json = ?4, folder = ?5, system_prompt = ?6, active_skills_json = ?7,
                     revision = revision + 1
                 WHERE id = ?8",
                params![&title, pinned, starred, &tags_json, &folder, &system_prompt, &active_skills_json, id],
            )
            .map_err(|e| format!("Falha ao atualizar metadados da conversa: {}", e))?;

        Ok(rows > 0)
    }

    pub fn search_messages_fts(
        &self,
        query: &str,
        limit: usize,
    ) -> std::result::Result<Vec<MessageSearchHit>, String> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let lim = limit.min(200) as i64;
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());

        if let Some(fts_query) = build_fts5_query(trimmed) {
            let fts_attempt: rusqlite::Result<Vec<MessageSearchHit>> = (|| {
                let mut stmt = conn.prepare(
                    "SELECT
                         messages_fts.conversation_id,
                         c.title,
                         CAST(messages_fts.message_idx AS INTEGER),
                         messages_fts.role,
                         snippet(messages_fts, 3, '«', '»', '…', 24),
                         c.updated_at,
                         c.pinned,
                         c.starred,
                         c.folder
                     FROM messages_fts
                     INNER JOIN conversations c ON c.id = messages_fts.conversation_id
                     WHERE messages_fts MATCH ?1
                     ORDER BY bm25(messages_fts) ASC, c.pinned DESC, c.updated_at DESC
                     LIMIT ?2",
                )?;
                let rows = stmt.query_map(params![&fts_query, lim], |r| {
                    Ok(MessageSearchHit {
                        conversation_id: r.get(0)?,
                        title: r.get(1)?,
                        message_idx: r.get::<_, i64>(2)?.max(0) as usize,
                        role: r.get(3)?,
                        snippet: r.get(4)?,
                        updated_at: r.get(5)?,
                        pinned: r.get::<_, i64>(6)? != 0,
                        starred: r.get::<_, i64>(7)? != 0,
                        folder: r.get(8)?,
                    })
                })?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row?);
                }
                Ok(out)
            })();

            if let Ok(hits) = fts_attempt {
                if !hits.is_empty() {
                    return Ok(hits);
                }
            }
        }

        // Fallback para busca case-insensitive com LIKE quando FTS5 retorna 0 matches ou pontuação especial
        let like_pattern = escape_like_pattern(&trimmed.to_lowercase());
        let mut stmt = conn
            .prepare(
                "SELECT
                     messages_fts.conversation_id,
                     c.title,
                     CAST(messages_fts.message_idx AS INTEGER),
                     messages_fts.role,
                     messages_fts.content,
                     c.updated_at,
                     c.pinned,
                     c.starred,
                     c.folder
                 FROM messages_fts
                 INNER JOIN conversations c ON c.id = messages_fts.conversation_id
                 WHERE LOWER(messages_fts.content) LIKE ?1 ESCAPE '\\'
                 ORDER BY c.pinned DESC, c.updated_at DESC, CAST(messages_fts.message_idx AS INTEGER) ASC
                 LIMIT ?2",
            )
            .map_err(|e| format!("Falha ao preparar busca LIKE em mensagens: {}", e))?;

        let rows = stmt
            .query_map(params![&like_pattern, lim], |r| {
                let content: String = r.get(4)?;
                Ok(MessageSearchHit {
                    conversation_id: r.get(0)?,
                    title: r.get(1)?,
                    message_idx: r.get::<_, i64>(2)?.max(0) as usize,
                    role: r.get(3)?,
                    snippet: build_fallback_snippet(&content, trimmed),
                    updated_at: r.get(5)?,
                    pinned: r.get::<_, i64>(6)? != 0,
                    starred: r.get::<_, i64>(7)? != 0,
                    folder: r.get(8)?,
                })
            })
            .map_err(|e| format!("Falha ao executar busca LIKE em mensagens: {}", e))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| format!("Falha ao ler resultado de busca: {}", e))?);
        }
        Ok(out)
    }

    pub fn export_conversation_markdown(
        &self,
        id: &str,
    ) -> std::result::Result<Option<(String, String)>, String> {
        let conv = self
            .get_conversation(id)
            .map_err(|e| format!("Falha ao carregar conversa para exportação Markdown: {}", e))?;
        let Some(conv) = conv else {
            return Ok(None);
        };

        let filename = format!("{}.md", slugify_filename(&conv.title, &conv.id));
        let mut md = String::new();

        let _ = writeln!(md, "# {}", conv.title);
        let _ = writeln!(md);
        let _ = writeln!(md, "- **ID:** `{}`", conv.id);
        if !conv.model.trim().is_empty() {
            let _ = writeln!(md, "- **Model:** `{}`", conv.model);
        }
        let _ = writeln!(
            md,
            "- **Created:** {}",
            format_timestamp_iso(conv.created_at)
        );
        let _ = writeln!(
            md,
            "- **Updated:** {}",
            format_timestamp_iso(conv.updated_at)
        );
        if !conv.folder.trim().is_empty() {
            let _ = writeln!(md, "- **Folder:** {}", conv.folder);
        }
        if !conv.tags.is_empty() {
            let formatted_tags: Vec<String> =
                conv.tags.iter().map(|t| format!("`{}`", t)).collect();
            let _ = writeln!(md, "- **Tags:** {}", formatted_tags.join(", "));
        }
        if conv.pinned || conv.starred {
            let mut flags = Vec::new();
            if conv.pinned {
                flags.push("Pinned");
            }
            if conv.starred {
                flags.push("Starred");
            }
            let _ = writeln!(md, "- **Status:** {}", flags.join(", "));
        }
        let _ = writeln!(md, "- **Messages:** {}", conv.messages.len());
        let _ = writeln!(md);
        let _ = writeln!(md, "---");

        for (idx, msg) in conv.messages.iter().enumerate() {
            let role_label = match msg.role.to_lowercase().as_str() {
                "user" => "User".to_string(),
                "assistant" => "Assistant".to_string(),
                "system" => "System".to_string(),
                "tool" => "Tool".to_string(),
                other if !other.is_empty() => {
                    let mut chars = other.chars();
                    match chars.next() {
                        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                        None => "Message".to_string(),
                    }
                }
                _ => "Message".to_string(),
            };

            let _ = writeln!(md);
            let _ = writeln!(md, "### {}. {}", idx + 1, role_label);
            if !msg.meta.trim().is_empty() {
                let _ = writeln!(md);
                let _ = writeln!(md, "*{}*", msg.meta.trim());
            }
            if !msg.thinking.trim().is_empty() {
                let _ = writeln!(md);
                let _ = writeln!(md, "<details>");
                let _ = writeln!(md, "<summary>Reasoning</summary>");
                let _ = writeln!(md);
                let _ = writeln!(md, "{}", msg.thinking.trim());
                let _ = writeln!(md);
                let _ = writeln!(md, "</details>");
            }
            if !msg.content.is_empty() {
                let _ = writeln!(md);
                let _ = writeln!(md, "{}", msg.content);
            }
            if !msg.attachments.is_empty() {
                let _ = writeln!(md);
                let _ = writeln!(md, "**Attachments:**");
                for att in &msg.attachments {
                    let _ = writeln!(
                        md,
                        "- `{}` ({}, {} bytes)",
                        att.filename, att.mime_type, att.size_bytes
                    );
                }
            }
            if idx + 1 < conv.messages.len() {
                let _ = writeln!(md);
                let _ = writeln!(md, "---");
            }
        }

        Ok(Some((filename, md)))
    }

    pub fn export_conversation_json(
        &self,
        id: &str,
    ) -> std::result::Result<Option<(String, String)>, String> {
        let conv = self
            .get_conversation(id)
            .map_err(|e| format!("Falha ao carregar conversa para exportação JSON: {}", e))?;
        let Some(conv) = conv else {
            return Ok(None);
        };
        let filename = format!("{}.json", slugify_filename(&conv.title, &conv.id));
        let pretty = serde_json::to_string_pretty(&conv)
            .map_err(|e| format!("Falha ao serializar conversa em JSON: {}", e))?;
        Ok(Some((filename, pretty)))
    }

    pub fn get_attachment(&self, id: &str) -> Result<Option<AttachmentBlob>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        conn.query_row(
            "SELECT filename, mime_type, data FROM attachments WHERE id = ?1",
            params![id],
            |r| {
                Ok(AttachmentBlob {
                    filename: r.get(0)?,
                    mime_type: r.get(1)?,
                    data: r.get(2)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn log_agent_action(
        &self,
        session_id: &str,
        tool_name: &str,
        approval_mode: &str,
        decision: &str,
        args_preview: &str,
        ok: bool,
        output_preview: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let args_cut: String = args_preview.chars().take(1200).collect();
        let out_cut: String = output_preview.chars().take(2000).collect();
        conn.execute(
            "INSERT INTO agent_audit (session_id, tool_name, approval_mode, decision, args_preview, ok, output_preview, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                session_id,
                tool_name,
                approval_mode,
                decision,
                args_cut,
                if ok { 1i64 } else { 0i64 },
                out_cut,
                now_ms()
            ],
        )?;
        Ok(())
    }

    pub fn list_agent_audit(&self, limit: usize) -> Result<Vec<AgentAuditEntry>> {
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let lim = limit.clamp(1, 200) as i64;
        let mut stmt = conn.prepare(
            "SELECT id, session_id, tool_name, approval_mode, decision, args_preview, ok, output_preview, created_at
             FROM agent_audit
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![lim], |r| {
            Ok(AgentAuditEntry {
                id: r.get(0)?,
                session_id: r.get(1)?,
                tool_name: r.get(2)?,
                approval_mode: r.get(3)?,
                decision: r.get(4)?,
                args_preview: r.get(5)?,
                ok: r.get::<_, i64>(6)? != 0,
                output_preview: r.get(7)?,
                created_at: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db_path(name: &str) -> PathBuf {
        let seq = ATT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tensx_test_{}_{}_{}_{}.db",
            name,
            std::process::id(),
            now_ms(),
            seq
        ));
        cleanup_db(&p);
        p
    }

    fn cleanup_db(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}-wal", path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", path.display()));
    }

    fn simple_input(title: &str, updated_at: i64, content: &str) -> UpsertConversationInput {
        UpsertConversationInput {
            title: title.to_string(),
            model: "qwen4-35b-a3b-tensx".to_string(),
            created_at: Some(updated_at),
            updated_at: Some(updated_at),
            pinned: None,
            starred: None,
            tags: None,
            folder: None,
            system_prompt: None,
            active_skills: None,
            messages: vec![UpsertMessageInput {
                role: "user".to_string(),
                content: content.to_string(),
                thinking: String::new(),
                meta: String::new(),
                attachments: vec![],
            }],
        }
    }

    #[test]
    fn test_conversation_revision_rejects_stale_writes() {
        let path = temp_db_path("revision");
        let db = StudioDb::open(&path).unwrap();
        let first = db.upsert_conversation_checked("sync", simple_input("Teste", 1, "A"), Some(0)).unwrap();
        assert_eq!(first.revision, 1);
        let second = db.upsert_conversation_checked("sync", simple_input("Teste", 2, "B"), Some(1)).unwrap();
        assert_eq!(second.revision, 2);
        let conflict = db.upsert_conversation_checked("sync", simple_input("Teste", 3, "antigo"), Some(1)).unwrap_err();
        assert!(conflict.downcast_ref::<ConversationConflict>().is_some());
        assert_eq!(db.get_conversation("sync").unwrap().unwrap().messages[0].content, "B");
        assert!(db.update_conversation_meta("sync", ConversationMetaUpdate { pinned: Some(true), ..Default::default() }).unwrap());
        assert_eq!(db.get_conversation("sync").unwrap().unwrap().revision, 3);
        drop(db);
        cleanup_db(&path);
    }

    #[test]
    fn test_sqlite_conversation_and_image_roundtrip() {
        let path = temp_db_path("roundtrip");
        let db = StudioDb::open(&path).expect("open db");

        // PNG 1x1 sintético em base64
        let sample_bytes = b"\x89PNG\r\n\x1a\nFAKEIMAGEBYTES123456";
        let sample_b64 = base64::engine::general_purpose::STANDARD.encode(sample_bytes);

        let saved = db
            .upsert_conversation(
                "conv_1",
                UpsertConversationInput {
                    title: "Foto retrato".to_string(),
                    model: "qwen4-35b-a3b-tensx".to_string(),
                    created_at: None,
                    updated_at: Some(1000),
                    pinned: None,
                    starred: None,
                    tags: None,
                    folder: None,
                    system_prompt: None,
                    active_skills: None,
                    messages: vec![
                        UpsertMessageInput {
                            role: "user".to_string(),
                            content: "o que aparece na imagem?".to_string(),
                            thinking: String::new(),
                            meta: String::new(),
                            attachments: vec![UpsertAttachmentInput {
                                id: None,
                                filename: Some("foto.jpg".to_string()),
                                mime_type: Some("image/jpeg".to_string()),
                                data_base64: Some(format!("data:image/jpeg;base64,{}", sample_b64)),
                            }],
                        },
                        UpsertMessageInput {
                            role: "assistant".to_string(),
                            content: "Um retrato profissional.".to_string(),
                            thinking: "Analisando...".to_string(),
                            meta: "25.3 tok/s".to_string(),
                            attachments: vec![],
                        },
                    ],
                },
            )
            .expect("upsert 1");

        assert_eq!(saved.messages.len(), 2);
        assert!(!saved.pinned);
        assert!(!saved.starred);
        assert!(saved.tags.is_empty());
        assert!(saved.folder.is_empty());
        assert_eq!(saved.messages[0].attachments.len(), 1);
        let att_id = saved.messages[0].attachments[0].id.clone();
        assert_eq!(saved.messages[0].attachments[0].filename, "foto.jpg");
        assert_eq!(saved.messages[0].attachments[0].mime_type, "image/jpeg");
        assert_eq!(saved.messages[0].attachments[0].size_bytes, sample_bytes.len());

        // Busca o blob binário salvo
        let blob = db.get_attachment(&att_id).expect("get att").expect("exists");
        assert_eq!(blob.data, sample_bytes);
        assert_eq!(blob.mime_type, "image/jpeg");

        // Novo turno referenciando apenas o `id` do anexo (sem reenviar base64!)
        let saved2 = db
            .upsert_conversation(
                "conv_1",
                UpsertConversationInput {
                    title: "Foto retrato".to_string(),
                    model: "qwen4-35b-a3b-tensx".to_string(),
                    created_at: None,
                    updated_at: Some(2000),
                    pinned: None,
                    starred: None,
                    tags: None,
                    folder: None,
                    system_prompt: None,
                    active_skills: None,
                    messages: vec![
                        UpsertMessageInput {
                            role: "user".to_string(),
                            content: "o que aparece na imagem?".to_string(),
                            thinking: String::new(),
                            meta: String::new(),
                            attachments: vec![UpsertAttachmentInput {
                                id: Some(att_id.clone()),
                                filename: None,
                                mime_type: None,
                                data_base64: None,
                            }],
                        },
                        UpsertMessageInput {
                            role: "assistant".to_string(),
                            content: "Um retrato profissional.".to_string(),
                            thinking: "Analisando...".to_string(),
                            meta: "25.3 tok/s".to_string(),
                            attachments: vec![],
                        },
                        UpsertMessageInput {
                            role: "user".to_string(),
                            content: "Qual a cor do terno?".to_string(),
                            thinking: String::new(),
                            meta: String::new(),
                            attachments: vec![],
                        },
                    ],
                },
            )
            .expect("upsert 2");

        assert_eq!(saved2.messages.len(), 3);
        assert_eq!(saved2.messages[0].attachments.len(), 1);
        assert_eq!(saved2.messages[0].attachments[0].id, att_id);

        // Lista conversas e verifica estatísticas
        let list = db.list_conversations().expect("list");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].message_count, 3);
        let stats = db.stats().expect("stats");
        assert_eq!(stats.conversations_count, 1);
        assert_eq!(stats.messages_count, 3);
        assert_eq!(stats.attachments_count, 1);

        // Deletar conversa deve remover em cascata mensagens e anexos
        assert!(db.delete_conversation("conv_1").expect("delete"));
        assert!(db.get_attachment(&att_id).expect("get deleted").is_none());
        let stats2 = db.stats().expect("stats2");
        assert_eq!(stats2.conversations_count, 0);
        assert_eq!(stats2.attachments_count, 0);

        cleanup_db(&path);
    }

    #[test]
    fn test_schema_migration_idempotent_and_fts_backfill() {
        let path = temp_db_path("migration");

        // Cria manualmente banco no schema legado (sem pinned/starred/tags_json/folder e sem messages_fts)
        {
            let raw = Connection::open(&path).expect("open raw legacy db");
            raw.execute_batch(
                "
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    thinking TEXT NOT NULL DEFAULT '',
                    meta TEXT NOT NULL DEFAULT '',
                    attachment_ids TEXT NOT NULL DEFAULT '[]',
                    created_at INTEGER NOT NULL
                );
                INSERT INTO conversations (id, title, model, created_at, updated_at)
                VALUES ('legacy_1', 'Conversa Legada', 'tensx-legacy', 1000, 2000);
                INSERT INTO messages (conversation_id, seq, role, content, created_at)
                VALUES ('legacy_1', 0, 'user', 'Análise de otimização de memória GPU legada', 1000);
                ",
            )
            .expect("seed legacy db");
        }

        // Primeira abertura: migra colunas e executa backfill do índice FTS5
        {
            let db = StudioDb::open(&path).expect("open migrated db 1");
            let list = db.list_conversations().expect("list after migration");
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].id, "legacy_1");
            assert!(!list[0].pinned);
            assert!(!list[0].starred);
            assert!(list[0].tags.is_empty());
            assert_eq!(list[0].folder, "");

            let hits = db
                .search_messages_fts("otimizacao", 10)
                .expect("fts search after backfill");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].conversation_id, "legacy_1");
            assert_eq!(hits[0].message_idx, 0);
            assert_eq!(hits[0].role, "user");
        }

        // Segunda abertura: migração e backfill devem ser 100% idempotentes
        {
            let db = StudioDb::open(&path).expect("open migrated db 2");
            let hits = db
                .search_messages_fts("otimizacao", 10)
                .expect("fts search after reopen");
            assert_eq!(hits.len(), 1);
        }

        cleanup_db(&path);
    }

    #[test]
    fn test_metadata_pin_star_tags_folder_ordering_and_upsert_preservation() {
        let path = temp_db_path("metadata");
        let db = StudioDb::open(&path).expect("open db");

        db.upsert_conversation("conv_a", simple_input("Alpha", 1000, "Primeira"))
            .expect("upsert a");
        db.upsert_conversation("conv_b", simple_input("Beta", 2000, "Segunda"))
            .expect("upsert b");
        db.upsert_conversation("conv_c", simple_input("Gamma", 3000, "Terceira"))
            .expect("upsert c");

        let initial = db.list_conversations().expect("list initial");
        let ids: Vec<&str> = initial.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["conv_c", "conv_b", "conv_a"]);

        // Atualiza metadados de conv_a (pin + star + tags normalizadas + folder)
        let updated = db
            .update_conversation_meta(
                "conv_a",
                ConversationMetaUpdate {
                    title: Some("  Alpha Renomeada  ".to_string()),
                    pinned: Some(true),
                    starred: Some(true),
                    tags: Some(vec![
                        "Rust".to_string(),
                        "rust".to_string(),
                        "  CUDA ".to_string(),
                        "   ".to_string(),
                    ]),
                    folder: Some("  Engine  ".to_string()),
                    system_prompt: Some("  Seja um engenheiro Rust conciso.  ".to_string()),
                    active_skills: Some(vec!["rust-systems".to_string(), "rust-systems".to_string()]),
                },
            )
            .expect("update meta");
        assert!(updated);
        let detail_a = db.get_conversation("conv_a").expect("get conv_a").expect("exists");
        assert_eq!(detail_a.system_prompt, "Seja um engenheiro Rust conciso.");
        assert_eq!(detail_a.active_skills, vec!["rust-systems".to_string()]);

        // ID inexistente retorna Ok(false)
        let missing = db
            .update_conversation_meta(
                "nao_existe",
                ConversationMetaUpdate {
                    pinned: Some(true),
                    ..Default::default()
                },
            )
            .expect("update missing");
        assert!(!missing);

        // conv_a deve ir para o topo (pinned DESC, updated_at DESC)
        let after_pin = db.list_conversations().expect("list after pin");
        let ids_pinned: Vec<&str> = after_pin.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids_pinned, vec!["conv_a", "conv_c", "conv_b"]);
        assert_eq!(after_pin[0].title, "Alpha Renomeada");
        assert!(after_pin[0].pinned);
        assert!(after_pin[0].starred);
        assert_eq!(after_pin[0].tags, vec!["Rust".to_string(), "CUDA".to_string()]);
        assert_eq!(after_pin[0].folder, "Engine");

        // Payload JSON legado sem campos novos deve preservar pinned/starred/tags/folder existentes
        let legacy_json = r#"{
            "title": "Alpha Atualizada",
            "model": "qwen4-35b-a3b-tensx",
            "updated_at": 1500,
            "messages": [
                { "role": "user", "content": "Mensagem preservada" }
            ]
        }"#;
        let legacy_input: UpsertConversationInput =
            serde_json::from_str(legacy_json).expect("deserialize legacy json");
        let preserved = db
            .upsert_conversation("conv_a", legacy_input)
            .expect("upsert legacy payload");
        assert!(preserved.pinned);
        assert!(preserved.starred);
        assert_eq!(preserved.tags, vec!["Rust".to_string(), "CUDA".to_string()]);
        assert_eq!(preserved.folder, "Engine");
        assert_eq!(preserved.system_prompt, "Seja um engenheiro Rust conciso.");
        assert_eq!(preserved.active_skills, vec!["rust-systems".to_string()]);

        // Desafixar conv_a retorna à ordem cronológica (updated_at DESC)
        assert!(db
            .update_conversation_meta(
                "conv_a",
                ConversationMetaUpdate {
                    pinned: Some(false),
                    ..Default::default()
                },
            )
            .expect("unpin"));
        let after_unpin = db.list_conversations().expect("list after unpin");
        let ids_unpinned: Vec<&str> = after_unpin.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids_unpinned, vec!["conv_c", "conv_b", "conv_a"]);

        cleanup_db(&path);
    }

    #[test]
    fn test_fts5_search_ptbr_accents_punctuation_and_delete_cleanup() {
        let path = temp_db_path("fts5");
        let db = StudioDb::open(&path).expect("open db");

        db.upsert_conversation(
            "conv_fts",
            UpsertConversationInput {
                title: "Notas de Otimização".to_string(),
                model: "qwen4".to_string(),
                created_at: Some(1000),
                updated_at: Some(2000),
                pinned: Some(true),
                starred: Some(true),
                tags: Some(vec!["gpu".to_string()]),
                folder: Some("Kernels".to_string()),
                system_prompt: None,
                active_skills: None,
                messages: vec![
                    UpsertMessageInput {
                        role: "user".to_string(),
                        content: "Como funciona a otimização de KV cache com quantização FP8?"
                            .to_string(),
                        thinking: String::new(),
                        meta: String::new(),
                        attachments: vec![],
                    },
                    UpsertMessageInput {
                        role: "assistant".to_string(),
                        content: "Use -> operator e std::sync::Arc<Mutex<T>> (100% seguro!)"
                            .to_string(),
                        thinking: String::new(),
                        meta: String::new(),
                        attachments: vec![],
                    },
                ],
            },
        )
        .expect("upsert fts");

        // Busca sem acento encontra termo acentuado em PT-BR
        let hits = db
            .search_messages_fts("otimizacao", 10)
            .expect("search pt-br unaccented");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].conversation_id, "conv_fts");
        assert_eq!(hits[0].title, "Notas de Otimização");
        assert_eq!(hits[0].message_idx, 0);
        assert_eq!(hits[0].role, "user");
        assert!(hits[0].pinned);
        assert!(hits[0].starred);
        assert_eq!(hits[0].folder, "Kernels");
        assert!(hits[0].snippet.contains('«') && hits[0].snippet.contains('»'));

        // Busca com acento e maiúsculas também funciona
        let hits_upper = db
            .search_messages_fts("QUANTIZAÇÃO", 10)
            .expect("search accented uppercase");
        assert_eq!(hits_upper.len(), 1);
        assert_eq!(hits_upper[0].message_idx, 0);

        // Queries com pontuação hostil/operadores FTS5 nunca causam erro de sintaxe
        let hostile = db
            .search_messages_fts("\"unclosed (OR NOT * ^ : - +", 10)
            .expect("hostile punctuation must not fail");
        assert!(hostile.is_empty());

        // Pontuação pura cai no fallback LIKE e encontra operador "->"
        let arrow_hits = db
            .search_messages_fts("->", 10)
            .expect("fallback LIKE for punctuation");
        assert_eq!(arrow_hits.len(), 1);
        assert_eq!(arrow_hits[0].message_idx, 1);
        assert_eq!(arrow_hits[0].role, "assistant");
        assert!(arrow_hits[0].snippet.contains("«->»"));

        // Consulta vazia retorna vazio
        assert!(db
            .search_messages_fts("   ", 10)
            .expect("empty query")
            .is_empty());

        // Upsert substitui entradas antigas no FTS5
        db.upsert_conversation(
            "conv_fts",
            simple_input("Notas Atualizadas", 3000, "Conteúdo completamente novo"),
        )
        .expect("upsert replace");
        assert!(db
            .search_messages_fts("otimizacao", 10)
            .expect("old term removed")
            .is_empty());
        let new_hits = db
            .search_messages_fts("completamente", 10)
            .expect("new term indexed");
        assert_eq!(new_hits.len(), 1);

        // Deletar conversa limpa messages_fts
        assert!(db.delete_conversation("conv_fts").expect("delete conv_fts"));
        assert!(db
            .search_messages_fts("completamente", 10)
            .expect("deleted term removed")
            .is_empty());

        cleanup_db(&path);
    }

    #[test]
    fn test_export_markdown_and_json() {
        let path = temp_db_path("export");
        let db = StudioDb::open(&path).expect("open db");

        let sample_b64 = base64::engine::general_purpose::STANDARD.encode(b"PDFDATA123");
        // 2024-02-29T12:34:56Z = 1_709_210_096_000 ms
        db.upsert_conversation(
            "conv_exp",
            UpsertConversationInput {
                title: "Otimização KV Cache (FP8)!".to_string(),
                model: "qwen4-35b-a3b-tensx".to_string(),
                created_at: Some(1_709_210_096_000),
                updated_at: Some(1_709_210_100_000),
                pinned: Some(true),
                starred: Some(true),
                tags: Some(vec!["cuda".to_string(), "fp8".to_string()]),
                folder: Some("Pesquisa".to_string()),
                system_prompt: None,
                active_skills: None,
                messages: vec![
                    UpsertMessageInput {
                        role: "user".to_string(),
                        content: "Analise o relatório.".to_string(),
                        thinking: String::new(),
                        meta: String::new(),
                        attachments: vec![UpsertAttachmentInput {
                            id: None,
                            filename: Some("bench.pdf".to_string()),
                            mime_type: Some("application/pdf".to_string()),
                            data_base64: Some(sample_b64),
                        }],
                    },
                    UpsertMessageInput {
                        role: "assistant".to_string(),
                        content: "O ganho de throughput foi de 1.8x.".to_string(),
                        thinking: "Comparando latência de prefill e decode...".to_string(),
                        meta: "42.0 tok/s".to_string(),
                        attachments: vec![],
                    },
                ],
            },
        )
        .expect("upsert export");

        let (md_name, md_body) = db
            .export_conversation_markdown("conv_exp")
            .expect("export md")
            .expect("md exists");
        assert_eq!(md_name, "otimizacao-kv-cache-fp8.md");
        assert!(md_body.contains("# Otimização KV Cache (FP8)!"));
        assert!(md_body.contains("2024-02-29T12:34:56Z"));
        assert!(md_body.contains("- **Folder:** Pesquisa"));
        assert!(md_body.contains("`cuda`, `fp8`"));
        assert!(md_body.contains("Pinned, Starred"));
        assert!(md_body.contains("### 1. User"));
        assert!(md_body.contains("### 2. Assistant"));
        assert!(md_body.contains("<details>"));
        assert!(md_body.contains("<summary>Reasoning</summary>"));
        assert!(md_body.contains("Comparando latência de prefill e decode..."));
        assert!(md_body.contains("bench.pdf"));

        let (json_name, json_body) = db
            .export_conversation_json("conv_exp")
            .expect("export json")
            .expect("json exists");
        assert_eq!(json_name, "otimizacao-kv-cache-fp8.json");
        let parsed: ConversationDetail =
            serde_json::from_str(&json_body).expect("parse exported json");
        assert_eq!(parsed.id, "conv_exp");
        assert_eq!(parsed.title, "Otimização KV Cache (FP8)!");
        assert!(parsed.pinned);
        assert!(parsed.starred);
        assert_eq!(parsed.tags, vec!["cuda".to_string(), "fp8".to_string()]);
        assert_eq!(parsed.folder, "Pesquisa");
        assert_eq!(parsed.messages.len(), 2);

        // Conversa inexistente retorna Ok(None)
        assert!(db
            .export_conversation_markdown("inexistente")
            .expect("export md missing")
            .is_none());
        assert!(db
            .export_conversation_json("inexistente")
            .expect("export json missing")
            .is_none());

        cleanup_db(&path);
    }
}

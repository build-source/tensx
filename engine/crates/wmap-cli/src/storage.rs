//! Persistência local em SQLite (WAL) para conversas, mensagens e anexos (imagens) do WMap Studio.
//! Compilado com `rusqlite` (`bundled`), sem nenhuma dependência externa de sistema no Linux ou Windows.

use anyhow::{Context, Result};
use base64::Engine as _;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static ATT_COUNTER: AtomicU64 = AtomicU64::new(1);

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

/// Caminho padrão do banco SQLite local do WMap Studio (Linux/macOS/Windows).
pub fn default_db_path() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("wmap").join("studio.db");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("wmap").join("studio.db");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("wmap")
                    .join("studio.db");
            }
        }
    }
    PathBuf::from("wmap-studio.db")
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
    pub title: String,
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub message_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationDetail {
    pub id: String,
    pub title: String,
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: Vec<StoredMessage>,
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

impl StudioDb {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Falha ao criar diretório do banco SQLite: {}", parent.display())
                })?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("Falha ao abrir banco SQLite em {}", path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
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
        .context("Falha ao inicializar schema SQLite do WMap Studio")?;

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
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_cnt
             FROM conversations c
             ORDER BY c.updated_at DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(ConversationSummary {
                id: r.get(0)?,
                title: r.get(1)?,
                model: r.get(2)?,
                created_at: r.get(3)?,
                updated_at: r.get(4)?,
                message_count: r.get::<_, i64>(5)?.max(0) as usize,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    fn load_conversation_locked(conn: &Connection, id: &str) -> Result<Option<ConversationDetail>> {
        let header: Option<(String, String, String, i64, i64)> = conn
            .query_row(
                "SELECT id, title, model, created_at, updated_at FROM conversations WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((id, title, model, created_at, updated_at)) = header else {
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
            title,
            model,
            created_at,
            updated_at,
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
        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = conn.transaction()?;

        let now = now_ms();
        let existing_created: Option<i64> = tx
            .query_row(
                "SELECT created_at FROM conversations WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()?;
        let created_at = existing_created.or(input.created_at).unwrap_or(now);
        let updated_at = input.updated_at.unwrap_or(now);
        let title = if input.title.trim().is_empty() {
            "Nova conversa".to_string()
        } else {
            input.title.clone()
        };

        tx.execute(
            "INSERT INTO conversations (id, title, model, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                model = excluded.model,
                updated_at = excluded.updated_at",
            params![id, &title, &input.model, created_at, updated_at],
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

        // Atualiza as mensagens da conversa
        tx.execute("DELETE FROM messages WHERE conversation_id = ?1", params![id])?;
        for (seq, (role, content, thinking, meta, att_ids)) in resolved_msgs.into_iter().enumerate() {
            let att_ids_json = serde_json::to_string(&att_ids)?;
            tx.execute(
                "INSERT INTO messages (conversation_id, seq, role, content, thinking, meta, attachment_ids, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![id, seq as i64, role, content, thinking, meta, att_ids_json, now],
            )?;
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
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let rows = conn.execute("DELETE FROM conversations WHERE id = ?1", params![id])?;
        Ok(rows > 0)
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
        let p = std::env::temp_dir().join(format!(
            "wmap_test_{}_{}_{}.db",
            name,
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_file(&p);
        p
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
                    model: "qwen4-35b-a3b-wmap".to_string(),
                    created_at: None,
                    updated_at: Some(1000),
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
                    model: "qwen4-35b-a3b-wmap".to_string(),
                    created_at: None,
                    updated_at: Some(2000),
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

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}-wal", path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", path.display()));
    }
}

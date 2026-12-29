//! Snapshots locais de conversas do agente. Chamadas sem resultado nunca são repetidas.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

const MAX_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
pub struct Journal {
    pub version: u32,
    pub cwd: PathBuf,
    pub model: String,
    pub messages: Vec<Value>,
}

pub fn save(path: &Path, cwd: &Path, model: &str, messages: &[Value]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let data = serde_json::to_vec(&Journal {
        version: 1,
        cwd: cwd.to_owned(),
        model: model.to_owned(),
        messages: messages.to_vec(),
    })?;
    ensure!(
        data.len() as u64 <= MAX_BYTES,
        "Sessão excede o limite de 16 MiB"
    );
    let mut random = [0u8; 8];
    getrandom::getrandom(&mut random)
        .map_err(|e| anyhow::anyhow!("Falha ao gerar identificador: {e}"))?;
    let tmp = parent.join(format!(".tensx-session-{}.tmp", hex::encode(random)));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write = (|| -> Result<()> {
        let mut file = opts.open(&tmp)?;
        file.write_all(&data)?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if write.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write.with_context(|| format!("Falha ao salvar sessão {}", path.display()))
}

pub fn studio_path(id: &str) -> Result<PathBuf> {
    ensure!(
        id.starts_with("agent_")
            && id.len() <= 80
            && id[6..].split('_').count() == 2
            && id[6..].chars().all(|c| c.is_ascii_digit() || c == '_'),
        "ID de execução inválido"
    );
    let db = crate::storage::default_db_path();
    Ok(db
        .parent()
        .unwrap_or(Path::new("."))
        .join("agent-sessions")
        .join(format!("studio_{id}.json")))
}

pub fn load_studio(id: &str) -> Result<Journal> {
    let path = studio_path(id)?;
    let meta = std::fs::metadata(&path)?;
    ensure!(meta.len() <= MAX_BYTES, "Sessão excede o limite de 16 MiB");
    let mut journal: Journal = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(journal.version == 1, "Versão de sessão incompatível");
    ensure!(journal.cwd.is_dir(), "Workspace não existe mais");
    repair_pending(&mut journal.messages);
    Ok(journal)
}

pub fn load(path: &Path, cwd: &Path) -> Result<Journal> {
    let meta = std::fs::metadata(path)?;
    ensure!(meta.len() <= MAX_BYTES, "Sessão excede o limite de 16 MiB");
    let mut journal: Journal = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(journal.version == 1, "Versão de sessão incompatível");
    ensure!(
        journal.cwd.canonicalize()? == cwd.canonicalize()?,
        "A sessão pertence a outro workspace"
    );
    repair_pending(&mut journal.messages);
    Ok(journal)
}

pub fn repair_pending(messages: &mut Vec<Value>) {
    let Some(index) = messages.iter().rposition(|m| m["role"] == "assistant") else {
        return;
    };
    let Some(calls) = messages[index].get("tool_calls").and_then(Value::as_array) else {
        return;
    };
    let completed: HashSet<_> = messages[index + 1..]
        .iter()
        .filter_map(|m| m.get("tool_call_id").and_then(Value::as_str))
        .collect();
    let missing: Vec<_> = calls
        .iter()
        .filter_map(|c| {
            let id = c.get("id")?.as_str()?;
            if completed.contains(id) {
                None
            } else {
                Some((
                    id.to_owned(),
                    c.pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                ))
            }
        })
        .collect();
    for (id, name) in missing {
        messages.push(json!({"role":"tool","tool_call_id":id,"name":name,
            "content":"Execução anterior interrompida. Resultado desconhecido. Verifique o estado atual antes de tentar novamente."}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interrupted_calls_are_not_replayed() {
        let mut messages = vec![
            json!({"role":"assistant","tool_calls":[
                {"id":"a","function":{"name":"write_file"}},
                {"id":"b","function":{"name":"run_command"}}]}),
            json!({"role":"tool","tool_call_id":"a","content":"ok"}),
        ];
        repair_pending(&mut messages);
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[2]["tool_call_id"], "b");
        repair_pending(&mut messages);
        assert_eq!(messages.len(), 3);
    }
}

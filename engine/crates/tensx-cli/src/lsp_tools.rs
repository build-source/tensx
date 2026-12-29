//! Consultas LSP locais por servidores explicitamente configurados.
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub fn enabled() -> bool {
    std::env::var_os("TENSX_LSP_SERVERS").is_some()
}

pub fn schema() -> Value {
    json!({"type":"function","function":{"name":"lsp_query",
        "description":"Consulta um servidor LSP local configurado para o arquivo. Operações de leitura para navegar no código. Linha e coluna começam em zero, com coluna UTF-16.",
        "parameters":{"type":"object","properties":{
            "path":{"type":"string"},"operation":{"type":"string","enum":["definition","references","hover","symbols","diagnostics"]},
            "line":{"type":"integer","minimum":0},"character":{"type":"integer","minimum":0}
        },"required":["path","operation"]}}})
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn send(out: &mut impl Write, msg: &Value) -> Result<()> {
    let body = serde_json::to_vec(msg)?;
    write!(out, "Content-Length: {}\r\n\r\n", body.len())?;
    out.write_all(&body)?;
    out.flush()?;
    Ok(())
}

fn read_message(reader: &mut impl BufRead) -> Result<Value> {
    let mut length = None;
    let mut total = 0;
    loop {
        let mut line = String::new();
        let n = reader.take(8192).read_line(&mut line)?;
        ensure!(n > 0, "Servidor LSP encerrou a conexão");
        total += n;
        ensure!(total <= 8192, "Cabeçalho LSP excede o limite");
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((key, val)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("Content-Length") {
                length = Some(val.trim().parse::<usize>()?);
            }
        }
    }
    let len = length.context("Content-Length ausente")?;
    ensure!(len <= 2 * 1024 * 1024, "Mensagem LSP excede o limite");
    let mut data = vec![0; len];
    reader.read_exact(&mut data)?;
    Ok(serde_json::from_slice(&data)?)
}

pub fn query(args: &Value, workspace: &Path) -> Result<String> {
    let root = workspace.canonicalize()?;
    let raw = args["path"].as_str().context("path ausente")?;
    let file = root.join(raw).canonicalize()?;
    ensure!(
        file.starts_with(&root) && file.is_file(),
        "Arquivo fora do workspace"
    );
    let ext = file
        .extension()
        .and_then(|s| s.to_str())
        .context("Extensão ausente")?;
    let config: Value =
        serde_json::from_str(&std::env::var("TENSX_LSP_SERVERS").context("LSP não configurado")?)?;
    let server = config
        .get(ext)
        .context("Servidor LSP não configurado para esta extensão")?;
    let executable = server["command"].as_str().context("command LSP ausente")?;
    let arguments: Vec<&str> = server["args"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| v.as_str().context("Argumento LSP inválido"))
        .collect::<Result<_>>()?;
    ensure!(
        std::fs::metadata(&file)?.len() <= 1024 * 1024,
        "Arquivo excede o limite LSP"
    );
    let content = std::fs::read_to_string(&file)?;
    let uri = url::Url::from_file_path(&file)
        .map_err(|_| anyhow::anyhow!("URI inválida"))?
        .to_string();
    let root_uri = url::Url::from_directory_path(&root)
        .map_err(|_| anyhow::anyhow!("URI inválida"))?
        .to_string();
    let op = args["operation"].as_str().context("operation ausente")?;
    let method = match op {
        "definition" => "textDocument/definition",
        "references" => "textDocument/references",
        "hover" => "textDocument/hover",
        "symbols" => "textDocument/documentSymbol",
        "diagnostics" => "textDocument/diagnostic",
        _ => bail!("Operação LSP inválida"),
    };
    let mut process = Process(
        Command::new(executable)
            .args(arguments)
            .current_dir(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Falha ao iniciar servidor LSP")?,
    );
    let mut stdin = process.0.stdin.take().context("stdin LSP indisponível")?;
    let stdout = process.0.stdout.take().context("stdout LSP indisponível")?;
    let (tx, rx) = mpsc::sync_channel(64);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        while let Ok(msg) = read_message(&mut reader) {
            if tx.send(msg).is_err() {
                break;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(25);
    let receive = |id: i64, stdin: &mut std::process::ChildStdin| -> Result<Value> {
        loop {
            let msg = rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .context("Tempo LSP excedido")?;
            if msg["id"].as_i64() == Some(id) && msg.get("method").is_none() {
                if !msg["error"].is_null() {
                    bail!("Erro LSP: {}", msg["error"]);
                }
                return Ok(msg["result"].clone());
            }
            if msg.get("method").is_some() && msg.get("id").is_some() {
                send(
                    stdin,
                    &json!({"jsonrpc":"2.0","id":msg["id"],"result":null}),
                )?;
            }
        }
    };
    send(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize",
        "params":{"processId":std::process::id(),"rootUri":root_uri,"capabilities":{}}}),
    )?;
    receive(1, &mut stdin)?;
    send(
        &mut stdin,
        &json!({"jsonrpc":"2.0","method":"initialized","params":{}}),
    )?;
    let language = server["language_id"].as_str().unwrap_or(match ext {
        "rs" => "rust",
        "py" => "python",
        "ts" => "typescript",
        "tsx" => "typescriptreact",
        "js" => "javascript",
        _ => ext,
    });
    send(
        &mut stdin,
        &json!({"jsonrpc":"2.0","method":"textDocument/didOpen",
        "params":{"textDocument":{"uri":uri,"languageId":language,"version":1,"text":content}}}),
    )?;
    let mut params = json!({"textDocument":{"uri":uri}});
    if !matches!(op, "symbols" | "diagnostics") {
        let line = args["line"].as_u64().context("line obrigatório")?;
        let character = args["character"]
            .as_u64()
            .context("character obrigatório")?;
        params["position"] = json!({"line":line,"character":character});
    }
    if op == "references" {
        params["context"] = json!({"includeDeclaration":true});
    }
    send(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":2,"method":method,"params":params}),
    )?;
    let result = receive(2, &mut stdin)?.to_string();
    ensure!(result.len() <= 64 * 1024, "Resultado LSP excede o limite");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_framed_message() {
        let mut input = std::io::Cursor::new(b"Content-Length: 7\r\n\r\n{\"a\":1}");
        assert_eq!(read_message(&mut input).unwrap(), json!({"a":1}));
    }
    #[test]
    fn rejects_oversized_message() {
        let mut input = std::io::Cursor::new(b"Content-Length: 99999999\r\n\r\n");
        assert!(read_message(&mut input).is_err());
    }
}

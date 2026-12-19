//! Cliente de chat para a mesma API usada pelo Studio.
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{self, Read, Write};

fn endpoint(base: &str) -> Result<reqwest::Url> {
    let mut url = reqwest::Url::parse(base).context("URL inválida")?;
    let local = matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
    );
    if !(url.scheme() == "https" || (url.scheme() == "http" && local))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/"
    {
        bail!("Use uma URL base HTTPS ou HTTP de loopback, sem credenciais ou caminho");
    }
    url.set_path("/api/chat");
    Ok(url)
}

fn emit(line: &[u8], json_output: bool) -> Result<()> {
    if line.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let event: Value = serde_json::from_slice(line).context("Evento de chat inválido")?;
    if let Some(error) = event.get("error") {
        bail!("Erro do servidor: {error}");
    }
    if json_output {
        println!("{}", serde_json::to_string(&event)?);
    } else if let Some(content) = event.pointer("/message/content").and_then(Value::as_str) {
        print!("{content}");
        io::stdout().flush()?;
    }
    Ok(())
}

pub async fn run(
    base: &str,
    model: &str,
    prompt: Option<String>,
    thinking: Option<bool>,
    json_output: bool,
) -> Result<()> {
    let url = endpoint(base)?;
    let prompt = match prompt {
        Some(p) => p,
        None => {
            let mut p = String::new();
            io::stdin().read_to_string(&mut p)?;
            p
        }
    };
    if prompt.trim().is_empty() {
        bail!("Informe --prompt ou envie uma pergunta pela entrada padrão");
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;
    let mut request = client.post(url).json(&json!({
        "model": model, "messages": [{"role":"user", "content": prompt}],
        "think": thinking, "stream": true
    }));
    if let Ok(key) = std::env::var("TENSX_API_KEY") {
        request = request.bearer_auth(key);
    }
    let mut response = request
        .send()
        .await
        .context("Não foi possível conectar ao TensX")?;
    if !response.status().is_success() {
        bail!("Servidor retornou HTTP {}", response.status());
    }
    let mut pending = Vec::new();
    let mut done = false;
    while let Some(chunk) = response.chunk().await? {
        pending.extend_from_slice(&chunk);
        while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = pending.drain(..=pos).collect();
            if serde_json::from_slice::<Value>(&line)
                .ok()
                .and_then(|v| v.get("done").and_then(Value::as_bool))
                == Some(true)
            {
                done = true;
            }
            emit(&line, json_output)?;
        }
    }
    if !pending.is_empty() {
        emit(&pending, json_output)?;
        done |= serde_json::from_slice::<Value>(&pending)
            .ok()
            .and_then(|v| v.get("done").and_then(Value::as_bool))
            == Some(true);
    }
    if !done {
        bail!("O fluxo de chat terminou antes da confirmação de conclusão");
    }
    if !json_output {
        println!();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_safe_base_urls() {
        assert_eq!(
            endpoint("http://127.0.0.1:11434").unwrap().path(),
            "/api/chat"
        );
        assert!(endpoint("https://example.com").is_ok());
        assert!(endpoint("http://example.com").is_err());
        assert!(endpoint("https://user:pass@example.com").is_err());
        assert!(endpoint("https://example.com/api").is_err());
    }
}

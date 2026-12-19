//! Contexto de execução compartilhado pelos clientes de chat.
use crate::server::ChatMessage;
use anyhow::{bail, Result};
use chrono::{DateTime, Datelike, FixedOffset, Local, Timelike, Utc, Weekday};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextOptions {
    /// Desativa a inclusão do relógio quando false.
    pub clock: Option<bool>,
    /// Deslocamento a leste de UTC, em minutos, informado pelo cliente.
    pub timezone_offset_minutes: Option<i32>,
}

fn clock_line_at(now: DateTime<FixedOffset>) -> String {
    let weekday = match now.weekday() {
        Weekday::Mon => "segunda-feira",
        Weekday::Tue => "terça-feira",
        Weekday::Wed => "quarta-feira",
        Weekday::Thu => "quinta-feira",
        Weekday::Fri => "sexta-feira",
        Weekday::Sat => "sábado",
        Weekday::Sun => "domingo",
    };
    let period = match now.hour() {
        5..=11 => "manhã",
        12..=17 => "tarde",
        18..=23 => "noite",
        _ => "madrugada",
    };
    format!(
        "[Contexto atual do TensX: horário local do usuário, {weekday}, {} às {}, período da {period}. O fuso {} já foi aplicado. Use a hora local informada sem convertê-la.]",
        now.format("%d/%m/%Y"), now.format("%H:%M"), now.format("UTC%:z")
    )
}

/// Evita acrescentar o relógio a pedidos sem relação temporal.
pub fn needs_clock(text: &str) -> bool {
    let lower = text.to_lowercase();
    let words: Vec<_> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let temporal = [
        "hoje",
        "ontem",
        "amanhã",
        "amanha",
        "agora",
        "hora",
        "horas",
        "horário",
        "horario",
        "data",
        "dia",
        "dias",
        "semana",
        "sábado",
        "sabado",
        "domingo",
        "segunda",
        "terça",
        "quarta",
        "quinta",
        "sexta",
        "fuso",
        "today",
        "yesterday",
        "tomorrow",
        "time",
        "date",
        "now",
    ];
    words.iter().any(|word| temporal.contains(word))
        || (words.len() <= 5
            && words.first().is_some_and(|word| {
                ["oi", "olá", "ola", "hello", "hi", "bom", "boa"].contains(word)
            }))
}

pub fn clock_line(options: Option<&ContextOptions>) -> Result<Option<String>> {
    if options.and_then(|o| o.clock) == Some(false) {
        return Ok(None);
    }
    let now = Utc::now();
    let local = match options.and_then(|o| o.timezone_offset_minutes) {
        Some(minutes) => {
            if !(-840..=840).contains(&minutes) {
                bail!("timezone_offset_minutes deve estar entre -840 e 840");
            }
            now.with_timezone(&FixedOffset::east_opt(minutes * 60).unwrap())
        }
        None => now.with_timezone(&Local).fixed_offset(),
    };
    Ok(Some(clock_line_at(local)))
}

/// Remove somente o prefixo temporal gravado por versões anteriores do Studio.
pub fn remove_legacy_clock(text: &str) -> &str {
    if text.starts_with("[Data e hora local atual: ") {
        if let Some((prefix, rest)) = text.split_once("]\n\n") {
            if prefix.len() <= 180 {
                return rest;
            }
        }
    }
    text
}

/// Aceita JSON puro ou um único bloco Markdown contendo somente JSON.
pub fn normalize_json_output(text: &str) -> Option<&str> {
    let text = text.trim();
    if serde_json::from_str::<Value>(text).is_ok() {
        return Some(text);
    }
    let fenced = text.strip_prefix("```")?.strip_suffix("```")?;
    let (label, body) = fenced.split_once('\n')?;
    if !label.trim().is_empty() && !label.trim().eq_ignore_ascii_case("json") {
        return None;
    }
    let body = body.trim();
    serde_json::from_str::<Value>(body).ok().map(|_| body)
}

/// Prepara uma cópia efêmera. O histórico persistido permanece intacto.
pub fn prepare(
    mut messages: Vec<ChatMessage>,
    options: Option<&ContextOptions>,
) -> Result<Vec<ChatMessage>> {
    let clock = clock_line(options)?;
    for m in messages.iter_mut().filter(|m| m.role == "user") {
        if let Some(Value::String(text)) = &mut m.content {
            *text = remove_legacy_clock(text).to_owned();
        }
    }
    if let (Some(line), Some(last)) = (clock, messages.iter_mut().rev().find(|m| m.role == "user"))
    {
        if !needs_clock(&last.content_text()) {
            return Ok(messages);
        }
        match &mut last.content {
            Some(Value::String(text)) => *text = format!("{line}\n\n{text}"),
            Some(Value::Array(parts)) => parts.insert(0, json!({"type":"text", "text":line})),
            None => last.content = Some(json!(line)),
            Some(_) => {}
        }
    }
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn clock_uses_exact_local_period_and_offset() {
        let zone = FixedOffset::west_opt(3 * 3600).unwrap();
        let line = clock_line_at(zone.with_ymd_and_hms(2026, 12, 19, 13, 53, 0).unwrap());
        assert!(line.contains("sábado, 19/12/2026 às 13:53"));
        assert!(line.contains("UTC-03:00") && line.contains("período da tarde"));
    }

    #[test]
    fn refreshes_clock_without_changing_user_text_or_images() {
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"user","content":"[Data e hora local atual: ontem]\n\nOi"},
            {"role":"assistant","content":"Olá"},
            {"role":"user","content":[{"type":"text","text":"Que dia é hoje?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}
        ])).unwrap();
        let prepared = prepare(
            messages,
            Some(&ContextOptions {
                clock: Some(true),
                timezone_offset_minutes: Some(-180),
            }),
        )
        .unwrap();
        assert_eq!(prepared[0].content_text(), "Oi");
        assert_eq!(prepared[2].image_sources().len(), 1);
        assert!(prepared[2]
            .content_text()
            .contains("Contexto atual do TensX"));
    }

    #[test]
    fn invalid_offset_rejected_and_clock_can_be_disabled() {
        assert!(clock_line(Some(&ContextOptions {
            clock: None,
            timezone_offset_minutes: Some(900)
        }))
        .is_err());
        assert!(clock_line(Some(&ContextOptions {
            clock: Some(false),
            timezone_offset_minutes: None
        }))
        .unwrap()
        .is_none());
    }

    #[test]
    fn clock_is_only_added_when_relevant() {
        assert!(needs_clock("Oi!"));
        assert!(needs_clock("Que dia é hoje?"));
        assert!(!needs_clock("Quanto é 17 vezes 23?"));
        assert!(!needs_clock("Implemente uma função que soma dois números"));
    }

    #[test]
    fn json_normalization_accepts_only_complete_json_or_single_fence() {
        assert_eq!(normalize_json_output("  {\"a\": 1}  "), Some("{\"a\": 1}"));
        assert_eq!(normalize_json_output("```json\n[1, 2]\n```"), Some("[1, 2]"));
        assert_eq!(normalize_json_output("```\ntrue\n```"), Some("true"));
        assert!(normalize_json_output("Aqui está: {\"a\": 1}").is_none());
        assert!(normalize_json_output("```json\n{broken}\n```").is_none());
        assert!(normalize_json_output("```python\n1\n```").is_none());
    }
}

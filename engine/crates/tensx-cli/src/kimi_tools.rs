//! Protocolo de chat e ferramentas do template oficial Kimi K2.6 (`chat_template.jinja`).
use serde_json::Value;

pub const CALL_SECTION_BEGIN: &str = "<|tool_calls_section_begin|>";
const CALL_SECTION_END: &str = "<|tool_calls_section_end|>";
const CALL_BEGIN: &str = "<|tool_call_begin|>";
const CALL_ARG_BEGIN: &str = "<|tool_call_argument_begin|>";
const CALL_END: &str = "<|tool_call_end|>";

pub struct KimiMessage<'a> {
    pub role: &'a str,
    pub name: Option<&'a str>,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    pub tool_call_id: Option<&'a str>,
    pub tool_calls: &'a [Value],
    pub image_count: usize,
}

fn push_role_header(out: &mut String, msg: &KimiMessage<'_>) {
    let role_name = msg.name.filter(|s| !s.is_empty()).unwrap_or(msg.role);
    match msg.role {
        "user" => {
            out.push_str("<|im_user|>");
            out.push_str(role_name);
            out.push_str("<|im_middle|>");
        }
        "assistant" => {
            out.push_str("<|im_assistant|>");
            out.push_str(role_name);
            out.push_str("<|im_middle|>");
        }
        _ => {
            out.push_str("<|im_system|>");
            out.push_str(role_name);
            out.push_str("<|im_middle|>");
        }
    }
}

fn push_images(out: &mut String, count: usize, img_idx: &mut usize) {
    for _ in 0..count {
        out.push_str("<|media_begin|>image<|media_content|>\u{E000}TENSX_IMG_");
        out.push_str(&img_idx.to_string());
        out.push_str("\u{E001}<|media_end|>");
        *img_idx += 1;
    }
}

fn push_tool_calls(out: &mut String, tool_calls: &[Value]) {
    out.push_str(CALL_SECTION_BEGIN);
    for tc in tool_calls {
        let id = tc
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let args = tc
            .get("function")
            .and_then(|f| f.get("arguments"))
            .map(|a| match a {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
            })
            .unwrap_or_else(|| "{}".to_string());
        out.push_str(CALL_BEGIN);
        out.push_str(id);
        out.push_str(CALL_ARG_BEGIN);
        out.push_str(&args);
        out.push_str(CALL_END);
    }
    out.push_str(CALL_SECTION_END);
}

/// Formata mensagens seguindo exatamente `chat_template.jinja` de Kimi K2.6.
/// Retorna `(prompt, started_inside_think)`.
pub fn format_chat_prompt(
    messages: &[KimiMessage<'_>],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    json_mode: bool,
) -> (String, bool) {
    let mut out = String::new();

    if let Some(ts) = tools.filter(|t| !t.is_empty()) {
        let compact = serde_json::to_string(ts).unwrap_or_else(|_| "[]".to_string());
        out.push_str("<|im_system|>tool_declare<|im_middle|>");
        out.push_str(&compact);
        out.push_str("<|im_end|>");
    }

    if json_mode {
        out.push_str("<|im_system|>system<|im_middle|>Respond only with valid JSON.<|im_end|>");
    }

    // Divide em histórico e sufixo a partir da última mensagem assistant sem tool_calls.
    let last_non_tool_assistant = messages
        .iter()
        .rposition(|m| m.role == "assistant" && m.tool_calls.is_empty());
    let hist_end = last_non_tool_assistant.map_or(0, |idx| idx + 1);

    let mut img_idx = 0usize;

    for (idx, msg) in messages.iter().enumerate() {
        let in_suffix = idx >= hist_end;
        push_role_header(&mut out, msg);
        match msg.role {
            "assistant" => {
                if in_suffix && enable_thinking {
                    let rc = msg.reasoning.unwrap_or("");
                    out.push_str("<think>");
                    out.push_str(rc);
                    out.push_str("</think>");
                } else {
                    out.push_str("<think></think>");
                }
                push_images(&mut out, msg.image_count, &mut img_idx);
                out.push_str(msg.content);
                if !msg.tool_calls.is_empty() {
                    push_tool_calls(&mut out, msg.tool_calls);
                }
            }
            "tool" => {
                out.push_str("## Return of ");
                out.push_str(msg.tool_call_id.unwrap_or(""));
                out.push('\n');
                push_images(&mut out, msg.image_count, &mut img_idx);
                out.push_str(msg.content);
            }
            _ => {
                push_images(&mut out, msg.image_count, &mut img_idx);
                out.push_str(msg.content);
            }
        }
        out.push_str("<|im_end|>");
    }

    out.push_str("<|im_assistant|>assistant<|im_middle|>");
    if enable_thinking {
        out.push_str("<think>");
        (out, true)
    } else {
        out.push_str("<think></think>");
        (out, false)
    }
}

/// Normaliza IDs de chamada Kimi (`functions.{name}:{idx}`, `{name}:{idx}`, `{name}`) -> `{name}`.
fn normalize_tool_name(raw_id: &str) -> &str {
    let trimmed = raw_id.trim();
    let without_prefix = trimmed.strip_prefix("functions.").unwrap_or(trimmed);
    without_prefix.split(':').next().unwrap_or(without_prefix).trim()
}

/// Interpreta atomicamente chamadas de ferramenta dentro de
/// `<|tool_calls_section_begin|>...<|tool_calls_section_end|>`.
/// Se qualquer chamada for malformada ou não declarada, retorna `(raw.trim(), vec![])`.
pub fn parse<'a>(raw: &'a str, tools: Option<&[Value]>) -> (&'a str, Vec<(String, Value)>) {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return (raw.trim(), vec![]);
    };
    let Some(sec_start) = raw.find(CALL_SECTION_BEGIN) else {
        return (raw.trim(), vec![]);
    };
    let after_begin = &raw[sec_start + CALL_SECTION_BEGIN.len()..];
    let Some(sec_end_rel) = after_begin.find(CALL_SECTION_END) else {
        return (raw.trim(), vec![]);
    };
    let trailing = after_begin[sec_end_rel + CALL_SECTION_END.len()..].trim();
    if !trailing.is_empty() {
        return (raw.trim(), vec![]);
    }

    let mut rest = after_begin[..sec_end_rel].trim();
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let Some(after_call_begin) = rest.strip_prefix(CALL_BEGIN) else {
            return (raw.trim(), vec![]);
        };
        let Some(call_end_rel) = after_call_begin.find(CALL_END) else {
            return (raw.trim(), vec![]);
        };
        let body = &after_call_begin[..call_end_rel];
        let Some((raw_id, args_raw)) = body.split_once(CALL_ARG_BEGIN) else {
            return (raw.trim(), vec![]);
        };
        let name = normalize_tool_name(raw_id);
        let declared = tools.iter().any(|t| {
            t.get("function")
                .unwrap_or(t)
                .get("name")
                .and_then(Value::as_str)
                == Some(name)
        });
        if name.is_empty() || !declared {
            return (raw.trim(), vec![]);
        }
        let Ok(value) = serde_json::from_str::<Value>(args_raw.trim()) else {
            return (raw.trim(), vec![]);
        };
        if !value.is_object() {
            return (raw.trim(), vec![]);
        }
        calls.push((name.to_string(), value));
        rest = after_call_begin[call_end_rel + CALL_END.len()..].trim();
    }
    if calls.is_empty() {
        return (raw.trim(), vec![]);
    }
    (raw[..sec_start].trim(), calls)
}

/// Retém prefixos parciais de `<|tool_calls_section_begin|>` durante o streaming.
pub fn streamable(text: &str, final_chunk: bool) -> &str {
    if let Some(pos) = text.find(CALL_SECTION_BEGIN) {
        return &text[..pos];
    }
    if !final_chunk {
        for len in (1..CALL_SECTION_BEGIN.len()).rev() {
            if CALL_SECTION_BEGIN.is_char_boundary(len)
                && text.ends_with(&CALL_SECTION_BEGIN[..len])
            {
                return &text[..text.len() - len];
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_history_suffix_thinking_and_tools() {
        let tools = [json!({
            "type": "function",
            "function": {"name": "search", "parameters": {"type": "object"}}
        })];
        let tc = [json!({
            "id": "functions.search:0",
            "function": {"arguments": {"q": "rust"}}
        })];
        let msgs = [
            KimiMessage {
                role: "user",
                name: None,
                content: "oi",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 1,
            },
            KimiMessage {
                role: "assistant",
                name: None,
                content: "resposta antiga",
                reasoning: Some("raciocinio antigo"),
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            KimiMessage {
                role: "user",
                name: None,
                content: "busque rust",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            KimiMessage {
                role: "assistant",
                name: None,
                content: "",
                reasoning: Some("vou buscar"),
                tool_call_id: None,
                tool_calls: &tc,
                image_count: 0,
            },
            KimiMessage {
                role: "tool",
                name: None,
                content: "ok",
                reasoning: None,
                tool_call_id: Some("functions.search:0"),
                tool_calls: &[],
                image_count: 0,
            },
        ];

        let (prompt, inside_think) = format_chat_prompt(&msgs, Some(&tools), true, false);
        assert!(inside_think);
        assert!(prompt.starts_with("<|im_system|>tool_declare<|im_middle|>["));
        assert!(prompt.contains("<|media_begin|>image<|media_content|>\u{E000}TENSX_IMG_0\u{E001}<|media_end|>oi<|im_end|>"));
        // Histórico remove reasoning
        assert!(prompt.contains("<think></think>resposta antiga<|im_end|>"));
        assert!(!prompt.contains("raciocinio antigo"));
        // Sufixo preserva reasoning quando enable_thinking = true
        assert!(prompt.contains("<think>vou buscar</think><|tool_calls_section_begin|><|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>{\"q\":\"rust\"}<|tool_call_end|><|tool_calls_section_end|><|im_end|>"));
        assert!(prompt.contains("<|im_system|>tool<|im_middle|>## Return of functions.search:0\nok<|im_end|>"));
        assert!(prompt.ends_with("<|im_assistant|>assistant<|im_middle|><think>"));
    }

    #[test]
    fn thinking_off_and_json_mode() {
        let msgs = [KimiMessage {
            role: "user",
            name: Some("alice"),
            content: "diga oi",
            reasoning: None,
            tool_call_id: None,
            tool_calls: &[],
            image_count: 0,
        }];
        let (prompt, inside_think) = format_chat_prompt(&msgs, None, false, true);
        assert!(!inside_think);
        assert!(prompt.contains("<|im_system|>system<|im_middle|>Respond only with valid JSON.<|im_end|>"));
        assert!(prompt.contains("<|im_user|>alice<|im_middle|>diga oi<|im_end|>"));
        assert!(prompt.ends_with("<|im_assistant|>assistant<|im_middle|><think></think>"));
    }

    #[test]
    fn parses_and_normalizes_kimi_tool_calls() {
        let tools = [
            json!({"type": "function", "function": {"name": "get_weather"}}),
            json!({"type": "function", "function": {"name": "calc"}}),
        ];
        let raw = "Vou verificar.\n<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"SP\"}<|tool_call_end|><|tool_call_begin|>calc:1<|tool_call_argument_begin|>{\"x\":2}<|tool_call_end|><|tool_calls_section_end|>";
        let (text, calls) = parse(raw, Some(&tools));
        assert_eq!(text, "Vou verificar.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1["city"], "SP");
        assert_eq!(calls[1].0, "calc");
        assert_eq!(calls[1].1["x"], 2);

        // Nome simples sem prefixo/sufixo também é aceito
        let simple = "<|tool_calls_section_begin|><|tool_call_begin|>calc<|tool_call_argument_begin|>{\"x\":1}<|tool_call_end|><|tool_calls_section_end|>";
        assert_eq!(parse(simple, Some(&tools)).1.len(), 1);
    }

    #[test]
    fn rejects_undeclared_malformed_and_truncated_calls() {
        let tools = [json!({"type": "function", "function": {"name": "calc"}})];
        for bad in [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.unknown:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
            "<|tool_calls_section_begin|><|tool_call_begin|>calc:0<|tool_call_argument_begin|>{broken<|tool_call_end|><|tool_calls_section_end|>",
            "<|tool_calls_section_begin|><|tool_call_begin|>calc:0<|tool_call_argument_begin|>[1,2]<|tool_call_end|><|tool_calls_section_end|>",
            "<|tool_calls_section_begin|><|tool_call_begin|>calc:0<|tool_call_argument_begin|>{}<|tool_call_end|>",
            "<|tool_calls_section_begin|><|tool_calls_section_end|>",
            "<|tool_calls_section_begin|><|tool_call_begin|>calc:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|> extra",
        ] {
            assert_eq!(parse(bad, Some(&tools)), (bad, vec![]));
        }
        assert!(parse("<|tool_calls_section_begin|><|tool_call_begin|>calc:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>", None).1.is_empty());
    }

    #[test]
    fn streaming_holds_partial_section_marker() {
        assert_eq!(streamable("Olá <|tool_calls_", false), "Olá ");
        assert_eq!(streamable("Olá <|tool_calls_section_begin|>abc", false), "Olá ");
        assert_eq!(streamable("Olá <|tool_calls_", true), "Olá <|tool_calls_");
        assert_eq!(streamable("texto normal 😊", false), "texto normal 😊");
    }
}

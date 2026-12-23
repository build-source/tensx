//! Protocolo de chat, raciocínio (`[THINK]`), `[MODEL_SETTINGS]` e ferramentas v15 para
//! **Mistral 5 (`mistral_large5` / NemoChonk)**.
use serde_json::Value;

pub const CALL: &str = "[TOOL_CALLS]";
const CALL_ID: &str = "[CALL_ID]";
const ARGS: &str = "[ARGS]";
const END_ARGS: &str = "[/ARGS]";

pub struct Mistral5Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    pub tool_call_id: Option<&'a str>,
    pub tool_calls: &'a [Value],
    pub image_count: usize,
}

pub fn available_tools(tools: &[Value]) -> String {
    crate::mistral_tools::available_tools(tools)
}

pub fn format_chat_prompt(
    messages: &[Mistral5Message<'_>],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    json_mode: bool,
) -> (String, bool) {
    let mut prompt = String::from("<s>");
    if enable_thinking {
        prompt.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]");
    }
    if json_mode {
        prompt.push_str("[SYSTEM_PROMPT]Return only valid JSON. Do not include Markdown fences or text outside JSON.[/SYSTEM_PROMPT]");
    }
    let available = tools.map(available_tools).unwrap_or_default();
    let mut tools_emitted = false;
    let mut img_counter = 0usize;

    for msg in messages {
        match msg.role {
            "system" | "developer" => {
                if !msg.content.is_empty() {
                    prompt.push_str("[SYSTEM_PROMPT]");
                    prompt.push_str(msg.content);
                    prompt.push_str("[/SYSTEM_PROMPT]");
                }
            }
            "user" => {
                if !tools_emitted {
                    prompt.push_str(&available);
                    tools_emitted = true;
                }
                prompt.push_str("[INST]");
                for _ in 0..msg.image_count {
                    prompt.push_str(&format!("\u{E000}TENSX_IMG_{img_counter}\u{E001}"));
                    img_counter += 1;
                }
                prompt.push_str(msg.content);
                prompt.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(r) = msg.reasoning.filter(|s| !s.is_empty()) {
                    prompt.push_str("[THINK]");
                    prompt.push_str(r);
                    prompt.push_str("[/THINK]");
                }
                prompt.push_str(msg.content);
                for call in msg.tool_calls {
                    let function = call.get("function").unwrap_or(call);
                    let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                    let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                    prompt.push_str(CALL);
                    prompt.push_str(name);
                    if !id.is_empty() {
                        prompt.push_str(CALL_ID);
                        prompt.push_str(id);
                    }
                    prompt.push_str(ARGS);
                    match function.get("arguments") {
                        Some(Value::String(args)) if !args.is_empty() => prompt.push_str(args),
                        Some(args) if !args.is_null() && !args.is_string() => {
                            prompt.push_str(&crate::mistral_tools::template_json(args));
                        }
                        _ => prompt.push_str("{}"),
                    }
                }
                prompt.push_str("</s>");
            }
            "tool" => {
                prompt.push_str("[TOOL_RESULTS]");
                if let Some(cid) = msg.tool_call_id.filter(|s| !s.is_empty()) {
                    prompt.push_str(cid);
                    prompt.push_str("[TOOL_CONTENT]");
                }
                prompt.push_str(msg.content);
                prompt.push_str("[/TOOL_RESULTS]");
            }
            _ => {}
        }
    }

    let started_inside_think = false;
    (prompt, started_inside_think)
}

/// Aceita chamadas v15 (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}[/ARGS]?`) e legado
/// (`[TOOL_CALLS]name[ARGS]{...}`). Só retorna se todas forem válidas e declaradas.
pub fn parse<'a>(raw: &'a str, tools: Option<&[Value]>) -> (&'a str, Vec<(String, Value)>) {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return (raw.trim(), vec![]);
    };
    let Some(start) = raw.find(CALL) else {
        return (raw.trim(), vec![]);
    };
    let mut rest = &raw[start..];
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let Some(body) = rest.strip_prefix(CALL) else {
            return (raw.trim(), vec![]);
        };
        let Some((name_and_id, args)) = body.split_once(ARGS) else {
            return (raw.trim(), vec![]);
        };
        let name = match name_and_id.split_once(CALL_ID) {
            Some((n, _id)) => n.trim(),
            None => name_and_id.trim(),
        };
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
        let args = args.trim_start();
        let mut stream = serde_json::Deserializer::from_str(args).into_iter::<Value>();
        let Some(Ok(value)) = stream.next() else {
            return (raw.trim(), vec![]);
        };
        if !value.is_object() {
            return (raw.trim(), vec![]);
        }
        calls.push((name.to_string(), value));
        let mut after = args[stream.byte_offset()..].trim_start();
        if let Some(stripped) = after.strip_prefix(END_ARGS) {
            after = stripped.trim_start();
        }
        rest = after;
    }
    (raw[..start].trim(), calls)
}

pub fn streamable(text: &str, final_chunk: bool) -> &str {
    crate::mistral_tools::streamable(text, final_chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_v15_prompt_with_model_settings_thinking_images_and_tools() {
        let tools = [json!({"type":"function","function":{"name":"clima","description":"Clima","parameters":{"type":"object"}}})];
        let msgs = [
            Mistral5Message { role: "system", content: "Seja breve.", reasoning: None, tool_call_id: None, tool_calls: &[], image_count: 0 },
            Mistral5Message { role: "user", content: "Veja e consulte Recife", reasoning: None, tool_call_id: None, tool_calls: &[], image_count: 1 },
            Mistral5Message {
                role: "assistant",
                content: "",
                reasoning: Some("Preciso chamar clima."),
                tool_call_id: None,
                tool_calls: &[json!({"id":"abc123456","function":{"name":"clima","arguments":{"cidade":"Recife"}}})],
                image_count: 0,
            },
            Mistral5Message { role: "tool", content: "28C", reasoning: None, tool_call_id: Some("abc123456"), tool_calls: &[], image_count: 0 },
        ];
        let (p, started_think) = format_chat_prompt(&msgs, Some(&tools), true, false);
        assert!(!started_think);
        assert!(p.starts_with("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"));
        assert!(p.contains("[SYSTEM_PROMPT]Seja breve.[/SYSTEM_PROMPT]"));
        assert!(p.contains("[AVAILABLE_TOOLS]"));
        assert!(p.contains("[INST]\u{E000}TENSX_IMG_0\u{E001}Veja e consulte Recife[/INST]"));
        assert!(p.contains("[THINK]Preciso chamar clima.[/THINK]"));
        assert!(p.contains("[TOOL_CALLS]clima[CALL_ID]abc123456[ARGS]{\"cidade\": \"Recife\"}</s>"));
        assert!(p.contains("[TOOL_RESULTS]abc123456[TOOL_CONTENT]28C[/TOOL_RESULTS]"));
    }

    #[test]
    fn parses_v15_and_legacy_tool_calls_and_holds_stream_prefix() {
        let tools = [json!({"type":"function","function":{"name":"clima"}})];
        let (text, calls) = parse("Ok [TOOL_CALLS]clima[CALL_ID]VvvODy9mT[ARGS]{\"city\":\"Paris\"}[/ARGS]", Some(&tools));
        assert_eq!(text, "Ok");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "clima");
        assert_eq!(calls[0].1["city"], "Paris");

        let (text2, calls2) = parse("[TOOL_CALLS]clima[ARGS]{\"city\":\"Recife\"}", Some(&tools));
        assert_eq!(text2, "");
        assert_eq!(calls2.len(), 1);

        assert_eq!(parse("[TOOL_CALLS]desconhecida[CALL_ID]123[ARGS]{}", Some(&tools)).1.len(), 0);
        assert_eq!(streamable("Olá [TOOL_", false), "Olá ");
    }
}

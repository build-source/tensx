//! Protocolo de ferramentas do template oficial Ministral 3.
use serde_json::Value;

pub const CALL: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

/// Equivalente ao json.dumps(..., ensure_ascii=False) usado pelo template Jinja.
/// A ordem dos objetos é preservada para manter os tokens do template.
pub fn template_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(template_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| format!("{}: {}", serde_json::to_string(key).unwrap(), template_json(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => serde_json::to_string(value).unwrap(),
    }
}

pub fn available_tools(tools: &[Value]) -> String {
    let definitions: Vec<Value> = tools.iter().filter_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        let name = function.get("name")?.as_str()?;
        if name.is_empty() { return None; }
        Some(serde_json::json!({
            "type": tool.get("type").and_then(Value::as_str).unwrap_or("function"),
            "function": {
                "name": name,
                "description": function.get("description").and_then(Value::as_str).unwrap_or(""),
                "parameters": function.get("parameters").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| serde_json::json!({}))
            }
        }))
    }).collect();
    if definitions.is_empty() {
        return String::new();
    }
    format!(
        "[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]",
        template_json(&Value::Array(definitions))
    )
}

/// Só interpreta uma sequência completa de chamadas válidas e declaradas.
/// Uma chamada truncada ou desconhecida permanece como texto sem execução.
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
        let Some((name, args)) = body.split_once(ARGS) else {
            return (raw.trim(), vec![]);
        };
        let name = name.trim();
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
        rest = args[stream.byte_offset()..].trim_start();
    }
    (raw[..start].trim(), calls)
}

/// Retém prefixos parciais do marcador para não vazar o protocolo no streaming.
pub fn streamable(text: &str, final_chunk: bool) -> &str {
    if let Some(pos) = text.find(CALL) {
        return &text[..pos];
    }
    if !final_chunk {
        for len in (1..CALL.len()).rev() {
            if text.ends_with(&CALL[..len]) {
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
    fn definitions_match_transformers_tojson_order_and_spacing() {
        let tools: Vec<Value> = serde_json::from_str(
            r#"[{"function":{"name":"ler","description":"Ação","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"enum":["x","y"]}}}},"type":"function"}]"#,
        )
        .unwrap();
        assert_eq!(
            available_tools(&tools),
            r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "ler", "description": "Ação", "parameters": {"type": "object", "properties": {"z": {"type": "string"}, "a": {"enum": ["x", "y"]}}}}}][/AVAILABLE_TOOLS]"#
        );
    }

    #[test]
    fn native_calls_are_atomic_and_preserve_json() {
        let tools = [json!({"type":"function", "function":{"name":"read"}})];
        let raw = "Olá [TOOL_CALLS]read[ARGS]{\"path\":\"a[TOOL_CALLS]b\"}[TOOL_CALLS]read[ARGS]{\"n\":2}";
        let (text, calls) = parse(raw, Some(&tools));
        assert_eq!(text, "Olá");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].1["path"], "a[TOOL_CALLS]b");
        assert_eq!(calls[1].1["n"], 2);
        for invalid in [
            "[TOOL_CALLS]read[ARGS]{",
            "[TOOL_CALLS]unknown[ARGS]{}",
            "[TOOL_CALLS]read[ARGS]{} trailing",
            "[TOOL_CALLS]read[ARGS][]",
            "[TOOL_CALLS]read[ARGS]{}[TOOL_CALLS]read[ARGS]{",
        ] {
            assert_eq!(parse(invalid, Some(&tools)), (invalid, vec![]));
        }
        assert!(parse(raw, None).1.is_empty());
    }

    #[test]
    fn streaming_holds_partial_markers() {
        assert_eq!(streamable("Olá [TOOL_", false), "Olá ");
        assert_eq!(streamable("Olá [TOOL_CALLS]read", false), "Olá ");
        assert_eq!(streamable("Olá [TOOL_", true), "Olá [TOOL_");
        assert_eq!(streamable("😊 [", false), "😊 ");
    }
}

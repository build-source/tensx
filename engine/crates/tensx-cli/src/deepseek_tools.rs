//! Protocolo de chat e ferramentas DSML do template oficial DeepSeek V4.1 Flash.
use serde_json::Value;

pub const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const DSML_INVOKE_OPEN_PREFIX: &str = "<｜DSML｜ invoke name=\"";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const DSML_PARAM_OPEN_PREFIX: &str = "<｜DSML｜ parameter name=\"";
const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

pub const IMAGE_PLACEHOLDER_PREFIX: &str = "\u{E000}TENSX_IMG_";
pub const IMAGE_PLACEHOLDER_SUFFIX: &str = "\u{E001}";

pub struct DeepseekMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    pub tool_call_id: Option<&'a str>,
    pub tool_calls: &'a [Value],
    pub image_count: usize,
}

fn render_tool_schemas(tools: &[Value]) -> String {
    let mut schemas = Vec::new();
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let mut obj = serde_json::Map::new();
        if let Some(map) = fn_obj.as_object() {
            for (k, v) in map {
                if k != "namespace" {
                    obj.insert(k.clone(), v.clone());
                }
            }
        }
        obj.insert("name".to_string(), Value::String(name.to_string()));
        schemas.push(serde_json::to_string(&Value::Object(obj)).unwrap_or_default());
    }
    if schemas.is_empty() {
        return String::new();
    }
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n{}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        schemas.join("\n")
    )
}

fn render_dsml_tool_calls(tool_calls: &[Value]) -> String {
    let mut invokes = Vec::new();
    for tc in tool_calls {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let args_val = fn_obj.get("arguments");
        let args_map = match args_val {
            Some(Value::Object(m)) => m.clone(),
            Some(Value::String(s)) => serde_json::from_str::<serde_json::Map<String, Value>>(s)
                .unwrap_or_default(),
            _ => serde_json::Map::new(),
        };
        let mut params = Vec::new();
        for (k, v) in args_map {
            match v {
                Value::String(s) => params.push(format!(
                    "<｜DSML｜ parameter name=\"{k}\" string=\"true\">{s}</｜DSML｜ parameter>"
                )),
                other => params.push(format!(
                    "<｜DSML｜ parameter name=\"{k}\" string=\"false\">{}</｜DSML｜ parameter>",
                    serde_json::to_string(&other).unwrap_or_default()
                )),
            }
        }
        invokes.push(format!(
            "<｜DSML｜ invoke name=\"{name}\">\n{}\n</｜DSML｜ invoke>",
            params.join("\n")
        ));
    }
    if invokes.is_empty() {
        return String::new();
    }
    format!(
        "\n\n<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>",
        invokes.join("\n")
    )
}

/// Formata o prompt segundo o template oficial `chat_template.jinja` de DeepSeek V4.1.
/// Retorna `(prompt, started_inside_think)`.
pub fn format_chat_prompt(
    messages: &[DeepseekMessage<'_>],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    json_mode: bool,
) -> (String, bool) {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let mut out = String::from("<｜begin▁of▁sentence｜>");

    // Mescla turnos consecutivos user/tool em blocos, conforme o template oficial.
    enum UserPart {
        Content(String),
        ToolResult { id: String, content: String },
    }
    enum Merged<'a> {
        System {
            content: String,
        },
        User {
            parts: Vec<UserPart>,
            starts_turn: bool,
        },
        Assistant {
            content: &'a str,
            reasoning: Option<&'a str>,
            tool_calls: &'a [Value],
        },
    }

    let mut merged: Vec<Merged<'_>> = Vec::new();
    let mut global_img_idx = 0usize;

    for m in messages {
        match m.role {
            "system" => {
                merged.push(Merged::System {
                    content: m.content.to_string(),
                });
            }
            "tool" => {
                let part = UserPart::ToolResult {
                    id: m.tool_call_id.unwrap_or("").to_string(),
                    content: m.content.to_string(),
                };
                if let Some(Merged::User { parts, .. }) = merged.last_mut() {
                    parts.push(part);
                } else {
                    merged.push(Merged::User {
                        parts: vec![part],
                        starts_turn: false,
                    });
                }
            }
            "user" => {
                let mut new_parts = Vec::new();
                for _ in 0..m.image_count {
                    new_parts.push(UserPart::Content(format!(
                        "{IMAGE_PLACEHOLDER_PREFIX}{global_img_idx}{IMAGE_PLACEHOLDER_SUFFIX}"
                    )));
                    global_img_idx += 1;
                }
                if !m.content.is_empty() || m.image_count == 0 {
                    new_parts.push(UserPart::Content(m.content.to_string()));
                }
                if let Some(Merged::User {
                    parts, starts_turn, ..
                }) = merged.last_mut()
                {
                    parts.extend(new_parts);
                    *starts_turn = true;
                } else {
                    merged.push(Merged::User {
                        parts: new_parts,
                        starts_turn: true,
                    });
                }
            }
            "assistant" => {
                merged.push(Merged::Assistant {
                    content: m.content,
                    reasoning: m.reasoning,
                    tool_calls: m.tool_calls,
                });
            }
            _ => {
                merged.push(Merged::User {
                    parts: vec![UserPart::Content(m.content.to_string())],
                    starts_turn: true,
                });
            }
        }
    }

    // Injeta system vazio inicial se houver tools/json_mode e não começar com system.
    if (has_tools || json_mode) && !matches!(merged.first(), Some(Merged::System { .. })) {
        merged.insert(
            0,
            Merged::System {
                content: String::new(),
            },
        );
    }

    // Reordena tool_result blocks para seguir a ordem de tool_calls do assistant anterior.
    let mut prev_tc_ids: Vec<String> = Vec::new();
    for m in &mut merged {
        match m {
            Merged::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                prev_tc_ids.clear();
                for tc in *tool_calls {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            tc.get("function")
                                .and_then(|f| f.get("id"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("");
                    prev_tc_ids.push(id.to_string());
                }
            }
            Merged::User { parts, .. } => {
                let tr_indices: Vec<usize> = parts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| matches!(p, UserPart::ToolResult { .. }).then_some(i))
                    .collect();
                if tr_indices.len() > 1 && !prev_tc_ids.is_empty() {
                    let mut keyed: Vec<(usize, usize, String, String)> = tr_indices
                        .iter()
                        .enumerate()
                        .map(|(orig_pos, &slot)| match &parts[slot] {
                            UserPart::ToolResult { id, content } => {
                                let mut order = 0usize;
                                for (k, tc_id) in prev_tc_ids.iter().enumerate() {
                                    if !tc_id.is_empty() && tc_id == id {
                                        order = k;
                                    }
                                }
                                (order, orig_pos, id.clone(), content.clone())
                            }
                            UserPart::Content(_) => unreachable!(),
                        })
                        .collect();
                    keyed.sort_by_key(|(order, orig_pos, _, _)| (*order, *orig_pos));
                    for (&slot, (_, _, id, content)) in tr_indices.iter().zip(keyed) {
                        parts[slot] = UserPart::ToolResult { id, content };
                    }
                }
            }
            _ => {}
        }
    }

    // Índice do último turno user (system em idx > 0 conta; user só com tool_result não conta).
    let last_user_idx: isize = merged
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| {
            let starts = match m {
                Merged::System { .. } => idx > 0,
                Merged::User { starts_turn, .. } => *starts_turn,
                Merged::Assistant { .. } => false,
            };
            starts.then_some(idx as isize)
        })
        .next_back()
        .unwrap_or(-1);
    let effective_drop = !has_tools;

    for (idx, m) in merged.iter().enumerate() {
        let is_last = idx + 1 == merged.len();
        let next_is_assistant = matches!(merged.get(idx + 1), Some(Merged::Assistant { .. }));

        if idx == 0 {
            let is_sys = matches!(m, Merged::System { .. });
            if enable_thinking || is_sys {
                out.push_str("<｜System｜>");
            }
            if enable_thinking {
                out.push_str(
                    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                );
            }
        }

        match m {
            Merged::System { content } => {
                if idx > 0 {
                    out.push_str("<｜System｜>");
                }
                out.push_str(content);
                if idx == 0 {
                    if let Some(t) = tools.filter(|t| !t.is_empty()) {
                        out.push_str("\n\n");
                        out.push_str(&render_tool_schemas(t));
                    }
                    if json_mode {
                        out.push_str(
                            "\n\n## Response Format:\n\nYou MUST respond with valid JSON only, without markdown fences or extra commentary.",
                        );
                    }
                }
            }
            Merged::User { parts, .. } => {
                out.push_str("<｜User｜>");
                let rendered: Vec<String> = parts
                    .iter()
                    .map(|p| match p {
                        UserPart::Content(s) => s.clone(),
                        UserPart::ToolResult { content, .. } => {
                            format!("<tool_result>{content}</tool_result>")
                        }
                    })
                    .collect();
                out.push_str(&rendered.join("\n\n"));
            }
            Merged::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                if enable_thinking && (!effective_drop || idx as isize > last_user_idx) {
                    if let Some(r) = reasoning {
                        out.push_str(r);
                    }
                    out.push_str("</think>");
                }
                out.push_str(content);
                if !tool_calls.is_empty() {
                    out.push_str(&render_dsml_tool_calls(tool_calls));
                }
                out.push_str("<｜end▁of▁sentence｜>");
            }
        }

        if (is_last || next_is_assistant)
            && (matches!(m, Merged::User { .. }) || (matches!(m, Merged::System { .. }) && idx > 0))
        {
            out.push_str("<｜Assistant｜>");
            if enable_thinking && (!effective_drop || idx as isize >= last_user_idx) {
                out.push_str("<think>");
            } else {
                out.push_str("</think>");
            }
        }
    }

    if !merged.is_empty()
        && !matches!(merged.last(), Some(Merged::User { .. }))
        && !(merged.len() > 1 && matches!(merged.last(), Some(Merged::System { .. })))
    {
        out.push_str("<｜Assistant｜>");
        out.push_str(if enable_thinking { "<think>" } else { "</think>" });
    }

    (out, enable_thinking)
}

fn is_declared(tools: &[Value], name: &str) -> bool {
    !name.is_empty()
        && tools.iter().any(|t| {
            t.get("function")
                .unwrap_or(t)
                .get("name")
                .and_then(Value::as_str)
                == Some(name)
        })
}

/// Interpreta um bloco completo `<｜DSML｜ calls>...</｜DSML｜ calls>`.
/// Rejeita atomicamente blocos truncados, malformados ou com ferramenta não declarada.
pub fn parse<'a>(raw: &'a str, tools: Option<&[Value]>) -> (&'a str, Vec<(String, Value)>) {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return (raw.trim(), vec![]);
    };
    let Some(start) = raw.find(DSML_CALLS_OPEN) else {
        return (raw.trim(), vec![]);
    };
    let after_open = &raw[start + DSML_CALLS_OPEN.len()..];
    let Some(close_rel) = after_open.find(DSML_CALLS_CLOSE) else {
        return (raw.trim(), vec![]);
    };
    let trailing = after_open[close_rel + DSML_CALLS_CLOSE.len()..].trim();
    if !trailing.is_empty() {
        return (raw.trim(), vec![]);
    }

    let mut body = after_open[..close_rel].trim();
    let mut calls = Vec::new();

    while !body.is_empty() {
        let Some(inv_rest) = body.strip_prefix(DSML_INVOKE_OPEN_PREFIX) else {
            return (raw.trim(), vec![]);
        };
        let Some((name, after_name)) = inv_rest.split_once("\">") else {
            return (raw.trim(), vec![]);
        };
        let name = name.trim();
        if !is_declared(tools, name) {
            return (raw.trim(), vec![]);
        }
        let Some(inv_close_rel) = after_name.find(DSML_INVOKE_CLOSE) else {
            return (raw.trim(), vec![]);
        };
        let mut pbody = after_name[..inv_close_rel].trim();
        let mut args = serde_json::Map::new();

        while !pbody.is_empty() {
            let Some(p_rest) = pbody.strip_prefix(DSML_PARAM_OPEN_PREFIX) else {
                return (raw.trim(), vec![]);
            };
            let Some((pname, after_pname)) = p_rest.split_once("\" string=\"") else {
                return (raw.trim(), vec![]);
            };
            let Some((is_str_flag, after_flag)) = after_pname.split_once("\">") else {
                return (raw.trim(), vec![]);
            };
            let is_str = match is_str_flag {
                "true" => true,
                "false" => false,
                _ => return (raw.trim(), vec![]),
            };
            let Some(p_close_rel) = after_flag.find(DSML_PARAM_CLOSE) else {
                return (raw.trim(), vec![]);
            };
            let val_raw = &after_flag[..p_close_rel];
            let val = if is_str {
                Value::String(val_raw.to_string())
            } else {
                match serde_json::from_str::<Value>(val_raw.trim()) {
                    Ok(v) => v,
                    Err(_) => return (raw.trim(), vec![]),
                }
            };
            args.insert(pname.to_string(), val);
            pbody = after_flag[p_close_rel + DSML_PARAM_CLOSE.len()..].trim();
        }

        calls.push((name.to_string(), Value::Object(args)));
        body = after_name[inv_close_rel + DSML_INVOKE_CLOSE.len()..].trim();
    }

    if calls.is_empty() {
        return (raw.trim(), vec![]);
    }
    (raw[..start].trim(), calls)
}

/// Retém prefixos parciais de `<｜DSML｜ calls>` durante o streaming.
pub fn streamable(text: &str, final_chunk: bool) -> &str {
    if let Some(pos) = text.find(DSML_CALLS_OPEN) {
        return &text[..pos];
    }
    if !final_chunk {
        let marker_bytes = DSML_CALLS_OPEN.as_bytes();
        let text_bytes = text.as_bytes();
        let max_len = (marker_bytes.len() - 1).min(text_bytes.len());
        for len in (1..=max_len).rev() {
            if text_bytes.ends_with(&marker_bytes[..len]) {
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
    fn formats_thinking_chat_json_and_tool_merge() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let msgs = [
            DeepseekMessage {
                role: "user",
                content: "Look at this",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 1,
            },
            DeepseekMessage {
                role: "tool",
                content: "{\"temp\":22}",
                reasoning: None,
                tool_call_id: Some("call_1"),
                tool_calls: &[],
                image_count: 0,
            },
        ];
        let (prompt, inside_think) = format_chat_prompt(&msgs, Some(&tools), true, true);
        assert!(inside_think);
        assert!(prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75"));
        assert!(prompt.contains("## Tools"));
        assert!(prompt.contains(DSML_CALLS_OPEN));
        assert!(prompt.contains("## Response Format:"));
        assert!(prompt.contains("\u{E000}TENSX_IMG_0\u{E001}"));
        assert!(prompt.contains("<tool_result>{\"temp\":22}</tool_result>"));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));

        let (no_think, inside) = format_chat_prompt(&msgs, None, false, false);
        assert!(!inside);
        assert!(!no_think.contains("Reasoning Effort:"));
        assert!(no_think.ends_with("<｜Assistant｜></think>"));
    }

    #[test]
    fn parses_dsml_calls_and_rejects_invalid() {
        let tools = [
            json!({"type": "function", "function": {"name": "search"}}),
            json!({"type": "function", "function": {"name": "sum"}}),
        ];
        let raw = "Sure.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hello world</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"sum\">\n<｜DSML｜ parameter name=\"xs\" string=\"false\">[1,2,3]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (text, calls) = parse(raw, Some(&tools));
        assert_eq!(text, "Sure.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "search");
        assert_eq!(calls[0].1["q"], "hello world");
        assert_eq!(calls[0].1["limit"], 5);
        assert_eq!(calls[1].0, "sum");
        assert_eq!(calls[1].1["xs"], json!([1, 2, 3]));

        // Undeclared tool, malformed JSON, unclosed block, trailing text all rejected.
        for bad in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"evil\"></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"sum\"><｜DSML｜ parameter name=\"x\" string=\"false\">{bad}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"search\">",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"search\"></｜DSML｜ invoke></｜DSML｜ calls> extra",
        ] {
            assert_eq!(parse(bad, Some(&tools)), (bad, vec![]));
        }
        assert!(parse(raw, None).1.is_empty());
    }

    #[test]
    fn streamable_holds_partial_dsml_prefix() {
        assert_eq!(streamable("Hello <｜DSML", false), "Hello ");
        assert_eq!(streamable("Hello <｜DSML｜ calls>x", false), "Hello ");
        assert_eq!(streamable("Hello <｜DSML", true), "Hello <｜DSML");
        assert_eq!(streamable("Normal text <", false), "Normal text ");
    }

    #[test]
    fn mid_system_counts_as_user_turn_without_double_assistant_tag() {
        let msgs = [
            DeepseekMessage {
                role: "system",
                content: "base",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            DeepseekMessage {
                role: "user",
                content: "first",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            DeepseekMessage {
                role: "assistant",
                content: "answer",
                reasoning: Some("old-thought"),
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            DeepseekMessage {
                role: "system",
                content: "mid-update",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
        ];
        let (prompt, inside) = format_chat_prompt(&msgs, None, true, false);
        assert!(inside);
        // Mid-conversation system counts as last_user_idx, so prior assistant thinking is dropped.
        assert!(!prompt.contains("old-thought"));
        assert!(prompt.contains("<｜System｜>mid-update<｜Assistant｜><think>"));
        assert_eq!(prompt.matches("<｜Assistant｜><think>").count(), 1);
    }

    #[test]
    fn tool_only_turn_preserves_thinking_and_reorders_results() {
        let tcs = [
            json!({"id": "c1", "function": {"name": "a", "arguments": {"x": 1}}}),
            json!({"id": "c2", "function": {"name": "b", "arguments": {"y": "hi"}}}),
        ];
        let msgs = [
            DeepseekMessage {
                role: "user",
                content: "go",
                reasoning: None,
                tool_call_id: None,
                tool_calls: &[],
                image_count: 0,
            },
            DeepseekMessage {
                role: "assistant",
                content: "",
                reasoning: Some("keep-me"),
                tool_call_id: None,
                tool_calls: &tcs,
                image_count: 0,
            },
            DeepseekMessage {
                role: "tool",
                content: "second",
                reasoning: None,
                tool_call_id: Some("c2"),
                tool_calls: &[],
                image_count: 0,
            },
            DeepseekMessage {
                role: "tool",
                content: "first",
                reasoning: None,
                tool_call_id: Some("c1"),
                tool_calls: &[],
                image_count: 0,
            },
        ];
        // Even without top-level tools, tool-only user turn does NOT advance last_user_idx.
        let (prompt, inside) = format_chat_prompt(&msgs, None, true, false);
        assert!(inside);
        assert!(prompt.contains("keep-me</think>"));
        let p_first = prompt.find("<tool_result>first</tool_result>").unwrap();
        let p_second = prompt.find("<tool_result>second</tool_result>").unwrap();
        assert!(p_first < p_second);
        assert!(prompt.contains("<｜DSML｜ invoke name=\"a\">"));
        assert!(prompt.contains("<｜DSML｜ parameter name=\"x\" string=\"false\">1</｜DSML｜ parameter>"));
        assert!(prompt.contains("<｜DSML｜ parameter name=\"y\" string=\"true\">hi</｜DSML｜ parameter>"));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
    }
}

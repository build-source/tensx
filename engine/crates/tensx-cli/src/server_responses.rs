//! Adaptador local da Responses API para o motor de chat.
use super::*;
use axum::body::to_bytes;

#[derive(Clone)]
struct Stored {
    response: Value,
    messages: Vec<Value>,
}

fn store() -> &'static Mutex<BTreeMap<String, Stored>> {
    static STORE: OnceLock<Mutex<BTreeMap<String, Stored>>> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

fn error(message: impl ToString, status: StatusCode) -> Response {
    (
        status,
        Json(json!({"error":{"type":"invalid_request_error","message":message.to_string()}})),
    )
        .into_response()
}

fn input_messages(input: Option<&Value>) -> Result<Vec<Value>> {
    let mut messages = Vec::new();
    match input {
        Some(Value::String(s)) => messages.push(json!({"role":"user","content":s})),
        Some(Value::Array(items)) => {
            for item in items {
                match item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message")
                {
                    "message" => {
                        let role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or_else(|| anyhow!("Mensagem sem role"))?;
                        anyhow::ensure!(
                            matches!(role, "user" | "assistant" | "system" | "developer"),
                            "Role inválida"
                        );
                        let content = match item.get("content") {
                            Some(Value::Array(parts)) => {
                                let mut converted = Vec::new();
                                for p in parts {
                                    match p.get("type").and_then(Value::as_str) {
                                    Some("input_text" | "output_text") => converted.push(json!({"type":"text","text":p["text"]})),
                                    Some("input_image") => converted.push(json!({"type":"image_url","image_url":{"url":p["image_url"]}})),
                                    _ => bail!("Tipo de conteúdo não suportado"),
                                }
                                }
                                Value::Array(converted)
                            }
                            Some(v) => v.clone(),
                            None => Value::Null,
                        };
                        messages.push(json!({"role":role,"content":content}));
                    }
                    "function_call_output" => {
                        let id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .ok_or_else(|| anyhow!("call_id ausente"))?;
                        let output = item
                            .get("output")
                            .and_then(Value::as_str)
                            .ok_or_else(|| anyhow!("output deve ser string"))?;
                        messages.push(json!({"role":"tool","tool_call_id":id,"content":output}));
                    }
                    "function_call" => {
                        let id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .ok_or_else(|| anyhow!("call_id ausente"))?;
                        messages.push(json!({"role":"assistant","content":null,"tool_calls":[{
                        "id":id,"type":"function","function":{"name":item["name"],"arguments":item["arguments"]}
                    }]}));
                    }
                    _ => bail!("Tipo de entrada não suportado"),
                }
            }
        }
        _ => bail!("input deve ser string ou lista"),
    }
    Ok(messages)
}

fn output_items(message: &Value, id: &str) -> Vec<Value> {
    let mut items = Vec::new();
    if let Some(text) = message
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        items.push(json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":text,"annotations":[]}]}));
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (i, call) in calls.iter().enumerate() {
            items.push(json!({"id":format!("fc_{id}_{i}"),"type":"function_call","status":"completed",
                "call_id":call["id"],"name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
        }
    }
    items
}

fn response_object(id: &str, model: &Value, message: &Value, usage: &Value, finish: &str) -> Value {
    let status = if finish == "length" {
        "incomplete"
    } else {
        "completed"
    };
    json!({"id":id,"object":"response","created_at":unix_timestamp_secs(),"status":status,"model":model,
        "output":output_items(message,id),"output_text":message["content"].as_str().unwrap_or(""),
        "error":null,"incomplete_details":if finish == "length" { json!({"reason":"max_output_tokens"}) } else { Value::Null },
        "usage":if usage.is_null() { Value::Null } else { json!({
            "input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"],
            "total_tokens":usage["total_tokens"],"input_tokens_details":{"cached_tokens":0},
            "output_tokens_details":{"reasoning_tokens":0}}) }})
}

fn remember(id: &str, response: Value, mut messages: Vec<Value>, assistant: Value, enabled: bool) {
    if !enabled {
        return;
    }
    messages.push(assistant);
    if serde_json::to_vec(&messages).map_or(true, |v| v.len() > 4 * 1024 * 1024) {
        return;
    }
    let mut entries = store().lock().unwrap_or_else(|e| e.into_inner());
    if entries.len() >= 32 {
        if let Some(key) = entries.keys().next().cloned() {
            entries.remove(&key);
        }
    }
    entries.insert(id.to_owned(), Stored { response, messages });
}

pub(super) async fn create(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice::<Value>(&body) {
        Ok(v) if v.is_object() => v,
        _ => return error("JSON inválido", StatusCode::BAD_REQUEST),
    };
    if req
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|ts| ts.iter().any(|t| t["type"] != "function"))
    {
        return error(
            "Apenas ferramentas function são suportadas",
            StatusCode::BAD_REQUEST,
        );
    }
    let mut history = if let Some(id) = req.get("previous_response_id").and_then(Value::as_str) {
        let entries = store().lock().unwrap_or_else(|e| e.into_inner());
        match entries.get(id) {
            Some(s) => s.messages.clone(),
            None => return error("previous_response_id não encontrado", StatusCode::NOT_FOUND),
        }
    } else {
        Vec::new()
    };
    match input_messages(req.get("input")) {
        Ok(items) => history.extend(items),
        Err(e) => return error(e, StatusCode::BAD_REQUEST),
    }
    let mut messages = history.clone();
    if let Some(instructions) = req.get("instructions").and_then(Value::as_str) {
        messages.insert(0, json!({"role":"system","content":instructions}));
    }
    let tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|t| {
            let mut f = t.clone();
            if let Some(o) = f.as_object_mut() {
                o.remove("type");
            }
            json!({"type":"function","function":f})
        })
        .collect();
    let stream = req["stream"].as_bool().unwrap_or(false);
    let mut chat = json!({"messages":messages,"stream":stream,"tools":tools});
    for key in ["model", "temperature", "top_p", "seed", "reasoning_effort"] {
        if let Some(v) = req.get(key) {
            chat[key] = v.clone();
        }
    }
    if let Some(v) = req.get("max_output_tokens") {
        chat["max_completion_tokens"] = v.clone();
    }
    if let Some(v) = req.pointer("/text/format") {
        chat["response_format"] = v.clone();
    }
    if let Some(choice) = req.get("tool_choice") {
        chat["tool_choice"] = if choice["type"] == "function" {
            json!({"type":"function","function":{"name":choice["name"]}})
        } else {
            choice.clone()
        };
    }
    if stream {
        chat["stream_options"] = json!({"include_usage":true});
    }
    let response = v1_chat_completions(State(state), Bytes::from(chat.to_string())).await;
    if !response.status().is_success() {
        return response;
    }
    let id = format!(
        "resp_tensx_{}_{}",
        unix_timestamp_secs(),
        COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let enabled = req["store"].as_bool().unwrap_or(true);
    if !stream {
        let bytes = match to_bytes(response.into_body(), 16 * 1024 * 1024).await {
            Ok(b) => b,
            Err(e) => return error(e, StatusCode::INTERNAL_SERVER_ERROR),
        };
        let chat: Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(e) => return error(e, StatusCode::INTERNAL_SERVER_ERROR),
        };
        let message = chat["choices"][0]["message"].clone();
        let result = response_object(
            &id,
            &chat["model"],
            &message,
            &chat["usage"],
            chat["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or("stop"),
        );
        remember(&id, result.clone(), history, message, enabled);
        return Json(result).into_response();
    }
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let mut seq = 0usize;
        let mut emit = |kind: &str, mut data: Value| {
            data["type"] = json!(kind);
            data["sequence_number"] = json!(seq);
            seq += 1;
            tx.send(Ok(Event::default().event(kind).data(data.to_string())))
                .is_ok()
        };
        let initial = json!({"id":id,"object":"response","status":"in_progress","output":[]});
        if !emit("response.created", json!({"response":initial}))
            || !emit("response.in_progress", json!({"response":initial}))
        {
            return;
        }
        let mut stream = response.into_body().into_data_stream();
        let mut buf = Vec::<u8>::new();
        let mut text = String::new();
        let mut calls = BTreeMap::<usize, Value>::new();
        let mut model = Value::Null;
        let mut usage = Value::Null;
        let mut finish = "stop".to_string();
        let mut started = false;
        let mut done = false;
        while let Some(chunk) = stream.next().await {
            let Ok(chunk) = chunk else { break };
            buf.extend_from_slice(&chunk);
            while let Some(n) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<_> = buf.drain(..=n).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                if data.trim() == "[DONE]" {
                    done = true;
                    break;
                }
                let Ok(chunk) = serde_json::from_str::<Value>(data.trim()) else {
                    continue;
                };
                if !chunk["model"].is_null() {
                    model = chunk["model"].clone();
                }
                if !chunk["usage"].is_null() {
                    usage = chunk["usage"].clone();
                }
                let choice = &chunk["choices"][0];
                if let Some(f) = choice["finish_reason"].as_str() {
                    finish = f.into();
                }
                if let Some(delta) = choice["delta"]["content"].as_str() {
                    if !delta.is_empty() {
                        if !started {
                            started = true;
                            let item = json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","status":"in_progress","content":[]});
                            if !emit(
                                "response.output_item.added",
                                json!({"output_index":0,"item":item}),
                            ) || !emit(
                                "response.content_part.added",
                                json!({"item_id":format!("msg_{id}"),"output_index":0,"content_index":0,
                                "part":{"type":"output_text","text":"","annotations":[]}}),
                            ) {
                                return;
                            }
                        }
                        text.push_str(delta);
                        if !emit(
                            "response.output_text.delta",
                            json!({"item_id":format!("msg_{id}"),"output_index":0,"content_index":0,"delta":delta}),
                        ) {
                            return;
                        }
                    }
                }
                if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
                    for tc in tcs {
                        let i = tc["index"].as_u64().unwrap_or(0) as usize;
                        let call = calls.entry(i).or_insert_with(|| json!({"id":"","type":"function","function":{"name":"","arguments":""}}));
                        if let Some(s) = tc["id"].as_str() {
                            call["id"] = json!(s);
                        }
                        for key in ["name", "arguments"] {
                            if let Some(s) = tc["function"][key].as_str() {
                                let old = call["function"][key].as_str().unwrap_or("").to_owned();
                                call["function"][key] = json!(old + s);
                            }
                        }
                    }
                }
            }
            if done {
                break;
            }
        }
        if !done {
            let _ = emit(
                "response.failed",
                json!({"response":{"id":id,"status":"failed","error":{"message":"Stream interrompido"}}}),
            );
            return;
        }
        let mut message = json!({"role":"assistant","content":if text.is_empty() { Value::Null } else { json!(text) }});
        if !calls.is_empty() {
            message["tool_calls"] = json!(calls.into_values().collect::<Vec<_>>());
        }
        let result = response_object(&id, &model, &message, &usage, &finish);
        for (index, item) in result["output"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if item["type"] == "message" {
                if !emit(
                    "response.output_text.done",
                    json!({"item_id":item["id"],"output_index":index,"content_index":0,"text":text}),
                ) || !emit(
                    "response.content_part.done",
                    json!({"item_id":item["id"],"output_index":index,"content_index":0,"part":item["content"][0]}),
                ) {
                    return;
                }
            } else {
                let mut added = item.clone();
                added["status"] = json!("in_progress");
                added["arguments"] = json!("");
                if !emit(
                    "response.output_item.added",
                    json!({"output_index":index,"item":added}),
                ) || !emit(
                    "response.function_call_arguments.delta",
                    json!({"item_id":item["id"],"output_index":index,"delta":item["arguments"]}),
                ) || !emit(
                    "response.function_call_arguments.done",
                    json!({"item_id":item["id"],"output_index":index,"arguments":item["arguments"]}),
                ) {
                    return;
                }
            }
            if !emit(
                "response.output_item.done",
                json!({"output_index":index,"item":item}),
            ) {
                return;
            }
        }
        remember(&id, result.clone(), history, message, enabled);
        let kind = if finish == "length" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let _ = emit(kind, json!({"response":result}));
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub(super) async fn retrieve(AxumPath(id): AxumPath<String>) -> Response {
    let entries = store().lock().unwrap_or_else(|e| e.into_inner());
    match entries.get(&id) {
        Some(s) => Json(s.response.clone()).into_response(),
        None => error("Resposta não encontrada", StatusCode::NOT_FOUND),
    }
}

pub(super) async fn remove(AxumPath(id): AxumPath<String>) -> Response {
    let removed = store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id)
        .is_some();
    if removed {
        Json(json!({"id":id,"object":"response","deleted":true})).into_response()
    } else {
        error("Resposta não encontrada", StatusCode::NOT_FOUND)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn converts_function_conversation() {
        let input = json!([
            {"role":"user","content":[{"type":"input_text","text":"hello"}]},
            {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":"call_1","output":"found"}
        ]);
        let messages = input_messages(Some(&input)).unwrap();
        assert_eq!(messages[0]["content"][0]["type"], "text");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(messages[2]["role"], "tool");
    }
    #[test]
    fn formats_tool_output_and_incomplete_response() {
        let message = json!({"role":"assistant","content":null,"tool_calls":[
            {"id":"call_1","function":{"name":"lookup","arguments":"{}"}}]});
        let result = response_object(
            "resp_test",
            &json!("local"),
            &message,
            &Value::Null,
            "length",
        );
        assert_eq!(result["status"], "incomplete");
        assert_eq!(result["output"][0]["call_id"], "call_1");
    }
    #[test]
    fn rejects_unknown_input_types() {
        assert!(input_messages(Some(&json!([{"type":"unknown"}]))).is_err());
    }
}

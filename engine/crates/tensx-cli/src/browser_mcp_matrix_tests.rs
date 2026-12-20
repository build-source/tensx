//! Matriz local de operações de navegador e MCP com Chrome e dois servidores stdio reais.
//! Requer TENSX_TEST_BROWSER_MCP=1, TENSX_CHROME_BIN e TMPDIR isolado.
use crate::agent_tools::{
    builtin_tool_schemas, execute_tool_with_context, AgentToolContext, ToolExecResult,
};
use crate::browser_ctrl::BrowserController;
use crate::mcp_client::McpRegistry;
use base64::Engine as _;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const PAGE: &str = r#"<!doctype html><html><head><title>Fixture TensX</title></head>
<body><h1>FIXTURE_BROWSER_42</h1><input id="field" aria-label="Campo">
<button id="button" onclick="document.getElementById('state').textContent='CLICKED_42'">Clicar</button>
<p id="state">READY</p><div style="height:3500px">Fim</div></body></html>"#;

struct LocalPage {
    url: String,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl LocalPage {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            while !stopping.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                            let mut buf = [0; 2048];
                            if stream.read(&mut buf).unwrap_or(0) == 0 {
                                return;
                            }
                            let response = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
                                PAGE.len(), PAGE
                            );
                            let _ = stream.write_all(response.as_bytes());
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10))
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            url,
            stop,
            worker: Some(worker),
        }
    }
}

impl Drop for LocalPage {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn invoke(
    name: &str,
    args: Value,
    root: &Path,
    browser: &mut BrowserController,
    mcp: &mut McpRegistry,
    ctx: &AgentToolContext,
) -> ToolExecResult {
    execute_tool_with_context(name, &args, root, browser, mcp, ctx)
}

fn operation(
    name: &str,
    url: &str,
    root: &Path,
    browser: &mut BrowserController,
    mcp: &mut McpRegistry,
    ctx: &AgentToolContext,
) {
    let args = match name {
        "browser_navigate" => json!({"url":url}),
        "browser_read_page" => json!({"max_chars":6000}),
        "browser_click" => json!({"selector":"#button"}),
        "browser_type" => json!({"selector":"#field","text":"TEXTO_42","submit":false}),
        "browser_scroll" => json!({"delta_y":500}),
        "browser_screenshot" => json!({}),
        "mcp_discover" => json!({"query":"*","limit":20}),
        "mcp_call" => json!({"tool":"mcp__beta__echo","arguments":{"text":"BETA_LAZY_42"}}),
        "mcp__alpha__echo" => json!({"text":"ALPHA_DIRECT_42"}),
        "mcp__beta__echo" => json!({"text":"BETA_DIRECT_42"}),
        _ => unreachable!(),
    };
    let result = invoke(name, args, root, browser, mcp, ctx);
    assert!(result.ok, "{name}: {}", result.output);
    match name {
        "browser_read_page" => assert!(result.output.contains("FIXTURE_BROWSER_42")),
        "browser_screenshot" => {
            let png = base64::engine::general_purpose::STANDARD
                .decode(result.image_base64.expect("screenshot sem imagem"))
                .unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }
        "browser_click" => {
            let value = browser
                .execute(
                    "eval",
                    json!({"js":"document.querySelector('#state').textContent"}),
                )
                .unwrap();
            assert_eq!(value["result"], "CLICKED_42");
        }
        "browser_type" => {
            let value = browser
                .execute(
                    "eval",
                    json!({"js":"document.querySelector('#field').value"}),
                )
                .unwrap();
            assert_eq!(value["result"], "TEXTO_42");
        }
        "browser_scroll" => {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            loop {
                let value = browser
                    .execute("eval", json!({"js":"window.scrollY"}))
                    .unwrap();
                if value["result"].as_f64().unwrap_or(0.0) > 0.0 {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "página não rolou: {value}"
                );
                thread::sleep(Duration::from_millis(40));
            }
        }
        "mcp_discover" => {
            assert!(result.output.contains("mcp__alpha__echo"));
            assert!(result.output.contains("mcp__beta__echo"));
        }
        "mcp_call" => assert!(result.output.contains("BETA_LAZY_42")),
        "mcp__alpha__echo" => assert!(result.output.contains("ALPHA_DIRECT_42")),
        "mcp__beta__echo" => assert!(result.output.contains("BETA_DIRECT_42")),
        _ => {}
    }
}

#[test]
#[ignore = "Requer Chrome CDP e Python locais em TMPDIR isolado"]
fn all_ordered_browser_mcp_pairs() {
    assert_eq!(std::env::var("TENSX_TEST_BROWSER_MCP").as_deref(), Ok("1"));
    let tmp = std::env::var_os("TMPDIR").expect("defina TMPDIR para uma pasta temporária isolada");
    let root = std::path::PathBuf::from(tmp).join(format!("matrix-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/fixtures/mcp_matrix.py")
        .canonicalize()
        .unwrap();
    let python = std::env::var("TENSX_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    let config = root.join("mcp.json");
    std::fs::write(
        &config,
        json!({"mcpServers":{
            "alpha":{"command":python,"args":[fixture]},
            "beta":{"command":python,"args":[fixture]},
            "disabled":{"command":"missing-disabled-fixture","disabled":true},
            "broken":{"command":"missing-tensx-test-fixture"}
        }})
        .to_string(),
    )
    .unwrap();
    let mut mcp = McpRegistry::load_from_path(&config);
    assert_eq!(
        mcp.server_names(),
        vec!["alpha".to_string(), "beta".to_string()]
    );
    let page = LocalPage::start();
    let mut browser = BrowserController::new();
    let ctx = AgentToolContext::new();
    let tools = [
        "browser_navigate",
        "browser_read_page",
        "browser_click",
        "browser_type",
        "browser_scroll",
        "browser_screenshot",
        "mcp_discover",
        "mcp_call",
        "mcp__alpha__echo",
        "mcp__beta__echo",
    ];
    let mut passed = 0;
    for (i, first) in tools.iter().enumerate() {
        for (j, second) in tools.iter().enumerate() {
            let url = format!("{}/?case={}-{}", page.url, i, j);
            let setup = invoke(
                "browser_navigate",
                json!({"url":url}),
                &root,
                &mut browser,
                &mut mcp,
                &ctx,
            );
            assert!(setup.ok, "preparação {first} -> {second}: {}", setup.output);
            operation(first, &url, &root, &mut browser, &mut mcp, &ctx);
            operation(second, &url, &root, &mut browser, &mut mcp, &ctx);
            passed += 1;
        }
    }
    for (name, args) in [
        ("mcp_call", json!({"tool":"echo","arguments":{}})),
        ("mcp_call", json!({"tool":"mcp__missing__echo"})),
        ("mcp_call", json!({})),
        ("mcp__alpha__fail", json!({})),
        ("mcp_call", json!({"tool":"mcp__beta__fail","arguments":{}})),
        ("mcp__alpha__rpc_error", json!({})),
        ("browser_click", json!({"selector":"#missing"})),
        ("browser_type", json!({"selector":"#missing","text":"x"})),
        ("browser_unknown", json!({})),
    ] {
        let result = invoke(name, args, &root, &mut browser, &mut mcp, &ctx);
        assert!(!result.ok, "{name} deveria falhar: {}", result.output);
    }
    operation(
        "mcp__alpha__echo",
        &page.url,
        &root,
        &mut browser,
        &mut mcp,
        &ctx,
    );
    browser.shutdown();
    mcp.shutdown();
    println!("Pares ordenados aprovados: {passed}; erros esperados: 9");
    assert_eq!(passed, 100);
}

#[test]
fn browser_schema_is_opt_in() {
    for enabled in [false, true] {
        let schemas = builtin_tool_schemas(enabled);
        let count = schemas
            .iter()
            .filter(|s| {
                s.pointer("/function/name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| name.starts_with("browser_"))
            })
            .count();
        assert_eq!(count, if enabled { 6 } else { 0 });
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "Requer Chrome e MCP locais em ambiente isolado"]
async fn studio_browser_mcp_switches() {
    use crate::agent_runtime::{AgentRunManager, StartAgentRunReq};
    use axum::{extract::State, http::header, routing::post, Json, Router};

    assert_eq!(std::env::var("TENSX_TEST_BROWSER_MCP").as_deref(), Ok("1"));
    let tmp = std::path::PathBuf::from(std::env::var_os("TMPDIR").expect("TMPDIR isolado"));
    let config_dir = std::path::PathBuf::from(
        std::env::var_os("XDG_CONFIG_HOME").expect("XDG_CONFIG_HOME isolado"),
    );
    assert!(
        config_dir.starts_with(&tmp),
        "configuração deve ficar no ambiente de teste"
    );
    std::fs::create_dir_all(config_dir.join("tensx")).unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/fixtures/mcp_matrix.py")
        .canonicalize()
        .unwrap();
    let python = std::env::var("TENSX_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    std::fs::write(
        config_dir.join("tensx/mcp.json"),
        json!({
            "mcpServers":{"alpha":{"command":python,"args":[fixture]}}
        })
        .to_string(),
    )
    .unwrap();
    let page = LocalPage::start();

    async fn completion(
        State((url, catalogs)): State<(String, Arc<std::sync::Mutex<Vec<Vec<String>>>>)>,
        Json(payload): Json<Value>,
    ) -> ([(header::HeaderName, &'static str); 1], String) {
        let names = payload["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|tool| tool.pointer("/function/name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect();
        catalogs.lock().unwrap().push(names);
        // Simula também chamadas ausentes do catálogo para testar a barreira de execução.
        let index = payload["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .count();
        let call = match index {
            0 => Some(("browser_navigate", json!({"url":url}))),
            1 => Some(("browser_read_page", json!({}))),
            2 => Some((
                "browser_type",
                json!({"selector":"#field","text":"STUDIO_42"}),
            )),
            3 => Some(("browser_click", json!({"selector":"#button"}))),
            4 => Some(("browser_scroll", json!({"delta_y":500}))),
            5 => Some(("browser_screenshot", json!({}))),
            6 => Some(("mcp_discover", json!({"query":"*"}))),
            7 => Some((
                "mcp_call",
                json!({"tool":"mcp__alpha__echo","arguments":{"text":"STUDIO_42"}}),
            )),
            8 => Some(("mcp__alpha__echo", json!({"text":"DIRECT_42"}))),
            _ => None,
        };
        let delta = match call {
            Some((name, args)) => json!({"tool_calls":[{
                "index":0,"id":format!("call_{index}"),"type":"function",
                "function":{"name":name,"arguments":args.to_string()}
            }]}),
            None => json!({"content":"Concluído."}),
        };
        let event = json!({"choices":[{"index":0,"delta":delta}]});
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("data: {event}\n\ndata: [DONE]\n\n"),
        )
    }

    let catalogs = Arc::new(std::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let app = Router::new()
        .route("/v1/chat/completions", post(completion))
        .with_state((format!("{}/?studio=1", page.url), Arc::clone(&catalogs)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let manager = AgentRunManager::new();
    let mut failures = Vec::new();
    for browser_enabled in [false, true] {
        for mcp_enabled in [false, true] {
            catalogs.lock().unwrap().clear();
            let shared_browser = Arc::new(std::sync::Mutex::new(BrowserController::new()));
            let id = manager.start_run(
                base.clone(),
                None,
                Some(Arc::clone(&shared_browser)),
                None,
                StartAgentRunReq {
                    prompt: "Use o navegador e consulte as ferramentas MCP.".into(),
                    cwd: Some(tmp.display().to_string()),
                    approval_mode: Some("full".into()),
                    enable_browser: browser_enabled,
                    enable_mcp: mcp_enabled,
                    enable_thinking: false,
                    max_steps: Some(12),
                    ..Default::default()
                },
                None,
            );
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            let snapshot = loop {
                let s = manager.poll_events(&id, 0).unwrap();
                if matches!(s["status"].as_str(), Some("done" | "error" | "stopped")) {
                    break s;
                }
                assert!(std::time::Instant::now() < deadline, "timeout: {s}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            };
            let results: Vec<_> = snapshot["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|e| e["type"] == "tool_result")
                .map(|e| (e["name"].as_str().unwrap_or("").to_owned(), e["ok"] == true))
                .collect();
            println!(
                "Studio browser={browser_enabled} mcp={mcp_enabled} status={} results={results:?}",
                snapshot["status"]
            );
            let catalog = catalogs
                .lock()
                .unwrap()
                .first()
                .expect("catálogo ausente")
                .clone();
            assert_eq!(
                catalog.iter().any(|n| n.starts_with("browser_")),
                browser_enabled
            );
            assert_eq!(catalog.iter().any(|n| n == "mcp_discover"), mcp_enabled);
            assert_eq!(catalog.iter().any(|n| n == "mcp_call"), mcp_enabled);
            let mut browser = shared_browser.lock().unwrap_or_else(|e| e.into_inner());
            let browser_started = browser.is_running();
            browser.shutdown();
            if browser_started != browser_enabled {
                failures.push((
                    browser_enabled,
                    mcp_enabled,
                    vec![("browser_process".to_owned(), browser_started)],
                ));
            }

            let expected = [
                ("browser_navigate", browser_enabled),
                ("browser_read_page", browser_enabled),
                ("browser_type", browser_enabled),
                ("browser_click", browser_enabled),
                ("browser_scroll", browser_enabled),
                ("browser_screenshot", browser_enabled),
                ("mcp_discover", mcp_enabled),
                ("mcp_call", mcp_enabled),
                ("mcp__alpha__echo", mcp_enabled),
            ]
            .map(|(name, ok)| (name.to_owned(), ok))
            .to_vec();
            if snapshot["status"] != "done" || results != expected {
                failures.push((browser_enabled, mcp_enabled, results));
            }
        }
    }
    server.abort();
    assert!(failures.is_empty(), "combinações divergentes: {failures:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn studio_retries_reasoning_only_at_larger_budget() {
    use crate::agent_runtime::{AgentRunManager, StartAgentRunReq};
    use axum::{extract::State, http::header, routing::post, Json, Router};
    use std::sync::Mutex;

    async fn completion(
        State(budgets): State<Arc<Mutex<Vec<u64>>>>,
        Json(payload): Json<Value>,
    ) -> ([(header::HeaderName, &'static str); 1], String) {
        let mut budgets = budgets.lock().unwrap();
        budgets.push(payload["max_tokens"].as_u64().unwrap());
        let chunk = if budgets.len() == 1 {
            json!({"choices":[{"delta":{"reasoning_content":"Analisando"},"finish_reason":"length"}]})
        } else {
            json!({"choices":[{"delta":{"content":"Resposta concluída."},"finish_reason":"stop"}]})
        };
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("data: {chunk}\n\ndata: [DONE]\n\n"),
        )
    }

    let budgets = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/v1/chat/completions", post(completion))
        .with_state(Arc::clone(&budgets));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let manager = AgentRunManager::new();
    let id = manager.start_run(
        base,
        None,
        None,
        None,
        StartAgentRunReq {
            prompt: "Responda à pergunta de teste.".into(),
            enable_thinking: true,
            enable_mcp: false,
            enable_browser: false,
            max_steps: Some(3),
            ..Default::default()
        },
        None,
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let snapshot = loop {
        let value = manager.poll_events(&id, 0).unwrap();
        if matches!(value["status"].as_str(), Some("done" | "error" | "stopped")) {
            break value;
        }
        assert!(std::time::Instant::now() < deadline, "timeout: {value}");
        tokio::time::sleep(Duration::from_millis(30)).await;
    };
    server.abort();
    assert_eq!(*budgets.lock().unwrap(), vec![2048, 4096]);
    assert_eq!(snapshot["status"], "done");
    assert!(snapshot["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["type"] == "generation_retry"));
    assert!(snapshot["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["final_text"] == "Resposta concluída."));
}

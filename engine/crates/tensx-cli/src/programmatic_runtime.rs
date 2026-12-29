//! JavaScript isolado para coordenar ferramentas autorizadas pelo agente.
use anyhow::{ensure, Result};
use rquickjs::function::Func;
use rquickjs::{Context, Runtime};
use serde_json::{json, Value};
use std::sync::mpsc as blocking;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const MAX_SOURCE: usize = 32 * 1024;
const MAX_RESULT: usize = 64 * 1024;
const MAX_CALLS: usize = 32;
pub const PROGRAM_TIMEOUT: Duration = Duration::from_secs(120);

pub struct ProgramCall {
    pub name: String,
    pub args: Value,
    pub reply: blocking::SyncSender<Value>,
}

pub enum ProgramEvent {
    Call(ProgramCall),
    Batch(Vec<ProgramCall>),
    Finished(Result<Value>),
}

/// Apenas ferramentas que passam pelo executor e pela política normal podem ser chamadas.
/// Operações especiais do ciclo do agente e recursão ficam fora desta lista.
pub fn eligible(name: &str) -> bool {
    matches!(
        name,
        "calculate"
            | "read_file"
            | "list_dir"
            | "search_code"
            | "write_file"
            | "edit_file"
            | "apply_patch"
            | "run_command"
            | "mcp_discover"
            | "mcp_call"
    ) || name.starts_with("mcp__")
}

pub fn schema() -> Value {
    json!({"type":"function","function":{
        "name":"execute_program",
        "description":"Execute JavaScript local isolado para coordenar ferramentas disponíveis. Use return para entregar o resultado. tool(nome, argumentos) é síncrona e retorna {ok, output}. Exemplo: const r = tool('list_dir',{path:'.'}); return r.output. batch([{name:'read_file',args:{path:'a.txt'}}]) agrupa até 8 leituras independentes e retorna resultados na mesma ordem. Cada chamada exige a política normal de aprovação. Sem acesso direto a rede, arquivos ou processos.",
        "parameters":{"type":"object","properties":{"code":{"type":"string","description":"Corpo de uma função JavaScript. Use return para o resultado."}},"required":["code"]}
    }})
}

pub fn start(source: String) -> Result<mpsc::UnboundedReceiver<ProgramEvent>> {
    ensure!(
        source.len() <= MAX_SOURCE,
        "Programa excede o limite de {MAX_SOURCE} bytes"
    );
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::Builder::new()
        .name("tensx-program".into())
        .spawn(move || {
            let result = run(&source, tx.clone());
            let _ = tx.send(ProgramEvent::Finished(result));
        })?;
    Ok(rx)
}

/// Ferramentas que podem ser agrupadas sem alterar o estado do workspace.
pub fn batch_eligible(name: &str) -> bool {
    matches!(name, "calculate" | "read_file" | "list_dir" | "search_code")
}

fn make_call(name: &str, args: Value) -> Option<(ProgramCall, blocking::Receiver<Value>)> {
    if !eligible(name) || !args.is_object() || args.to_string().len() > MAX_SOURCE {
        return None;
    }
    let (reply, rx) = blocking::sync_channel(1);
    Some((
        ProgramCall {
            name: name.to_owned(),
            args,
            reply,
        },
        rx,
    ))
}

fn receive_result(rx: blocking::Receiver<Value>, deadline: Instant) -> Value {
    match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(value) if value.to_string().len() <= MAX_RESULT => value,
        _ => json!({"ok":false,"output":"Tempo excedido ou resultado acima do limite."}),
    }
}

fn run(source: &str, tx: mpsc::UnboundedSender<ProgramEvent>) -> Result<Value> {
    let deadline = Instant::now() + PROGRAM_TIMEOUT;
    let rt = Runtime::new()?;
    rt.set_memory_limit(32 * 1024 * 1024);
    rt.set_max_stack_size(512 * 1024);
    rt.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)));
    let ctx = Context::full(&rt)?;
    let encoded: String = ctx
        .with(|ctx| -> rquickjs::Result<String> {
            let count = std::rc::Rc::new(std::cell::Cell::new(0usize));
            let single_count = count.clone();
            let single_tx = tx.clone();
            let host = move |name: String, args: String| -> String {
                single_count.set(single_count.get() + 1);
                let failure = |msg: &str| json!({"ok":false,"output":msg}).to_string();
                if single_count.get() > MAX_CALLS || args.len() > MAX_SOURCE {
                    return failure("Limite de chamadas ou argumentos atingido.");
                }
                let Ok(args) = serde_json::from_str::<Value>(&args) else {
                    return failure("Argumentos devem ser um objeto JSON.");
                };
                let Some((call, rx)) = make_call(&name, args) else {
                    return failure("Ferramenta ou argumentos não permitidos.");
                };
                if single_tx.send(ProgramEvent::Call(call)).is_err() {
                    return failure("Execução encerrada.");
                }
                receive_result(rx, deadline).to_string()
            };
            let batch = move |input: String| -> String {
                let failure = |msg: &str| json!({"ok":false,"output":msg}).to_string();
                if input.len() > MAX_SOURCE { return failure("Lote excede o limite."); }
                let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&input) else {
                    return failure("Lote deve ser uma lista.");
                };
                if items.is_empty() || items.len() > 8 || count.get() + items.len() > MAX_CALLS {
                    return failure("Lote excede o limite de chamadas.");
                }
                let mut calls = Vec::new();
                let mut receivers = Vec::new();
                for item in items {
                    let name = item["name"].as_str().unwrap_or("");
                    if !batch_eligible(name) { return failure("Lote aceita apenas ferramentas de leitura."); }
                    let Some((call, rx)) = make_call(name, item["args"].clone()) else {
                        return failure("Argumentos inválidos no lote.");
                    };
                    calls.push(call);
                    receivers.push(rx);
                }
                count.set(count.get() + calls.len());
                if tx.send(ProgramEvent::Batch(calls)).is_err() { return failure("Execução encerrada."); }
                let results: Vec<_> = receivers.into_iter().map(|rx| receive_result(rx, deadline)).collect();
                json!(results).to_string()
            };
            ctx.globals()
                .set("__host", Func::from(rquickjs::function::MutFn::from(host)))?;
            ctx.globals().set("__batch", Func::from(batch))?;
            // O host não é exposto ao código do usuário. A função pública valida a serialização.
            ctx.eval::<(), _>(
                r#"
            const tool = ((host, parse, stringify) => (name, args = {}) => {
                if (typeof name !== 'string') throw new TypeError('Nome inválido');
                return parse(host(name, stringify(args)));
            })(__host, JSON.parse, JSON.stringify);
            const batch = ((__batch, parse, stringify) => items => parse(__batch(stringify(items))))(
                __batch, JSON.parse, JSON.stringify);
            delete globalThis.__host;
            delete globalThis.__batch;
        "#,
            )?;
            let script = format!("JSON.stringify((() => {{\n{source}\n}})())");
            ctx.eval(script)
        })
        .map_err(|e| anyhow::anyhow!("Erro no programa JavaScript: {e}"))?;
    ensure!(
        encoded.len() <= MAX_RESULT,
        "Resultado do programa excede o limite"
    );
    Ok(serde_json::from_str(&encoded)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate(code: &str) -> Result<Value> {
        let mut rx = start(code.into())?;
        loop {
            match rx.blocking_recv().expect("program ended") {
                ProgramEvent::Call(call) => {
                    assert_eq!(call.name, "calculate");
                    call.reply.send(json!({"ok":true,"output":"42"})).unwrap();
                }
                ProgramEvent::Batch(calls) => {
                    for call in calls {
                        call.reply
                            .send(json!({"ok":true,"output":call.name}))
                            .unwrap();
                    }
                }
                ProgramEvent::Finished(result) => return result,
            }
        }
    }

    #[test]
    fn calls_and_filters() {
        let value =
            evaluate("const r = tool('calculate',{expression:'6*7'}); return {answer:r.output};")
                .unwrap();
        assert_eq!(value["answer"], "42");
    }

    #[test]
    fn batches_preserve_order_and_reject_writes() {
        let value = evaluate("return batch([{name:'read_file',args:{path:'a'}},{name:'calculate',args:{expression:'2+2'}}]);").unwrap();
        assert_eq!(value[0]["output"], "read_file");
        assert_eq!(value[1]["output"], "calculate");
        let denied =
            evaluate("return batch([{name:'write_file',args:{path:'a',content:'x'}}]);").unwrap();
        assert_eq!(denied["ok"], false);
    }

    #[test]
    fn denies_unknown_tools_and_os_access() {
        let value =
            evaluate("return [tool('execute_program',{}).ok, typeof process, typeof fetch];")
                .unwrap();
        assert_eq!(value, json!([false, "undefined", "undefined"]));
    }

    #[test]
    fn reports_errors_and_limits_source() {
        assert!(evaluate("throw new Error('failure');").is_err());
        assert!(start("x".repeat(MAX_SOURCE + 1)).is_err());
    }
}

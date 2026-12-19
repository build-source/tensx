#!/usr/bin/env python3
"""Testa o protocolo nativo Ministral nas APIs OpenAI e Ollama."""
import argparse
import json
import os
from pathlib import Path
import urllib.request

TOOL = {"type": "function", "function": {"name": "consultar_clima",
        "description": "Consulta a temperatura de uma cidade.",
        "parameters": {"type": "object", "properties": {"cidade": {"type": "string"}},
                       "required": ["cidade"]}}}
MESSAGES = [{"role": "user", "content": "Use consultar_clima para consultar Recife. Chame a ferramenta agora."}]


def request(base, path, body, key):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + path, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read().decode()


def run(base, model, key, api, streaming):
    path = "/v1/chat/completions" if api == "openai" else "/api/chat"
    payload = {"model": model, "messages": MESSAGES, "tools": [TOOL], "stream": streaming}
    if api == "openai":
        payload.update({"temperature": 0, "max_tokens": 128, "enable_thinking": False})
    else:
        payload.update({"think": False, "options": {"temperature": 0, "num_predict": 128}})
    raw = request(base, path, payload, key)
    if api == "openai":
        if streaming:
            events = [json.loads(line[6:]) for line in raw.splitlines()
                      if line.startswith("data: ") and line[6:] != "[DONE]"]
            calls = [c for e in events for c in e["choices"][0]["delta"].get("tool_calls", [])]
            finish = any(e["choices"][0].get("finish_reason") == "tool_calls" for e in events)
            msg = {"role": "assistant", "content": None, "tool_calls": calls}
        else:
            choice = json.loads(raw)["choices"][0]
            msg = choice["message"]
            calls = msg.get("tool_calls", [])
            finish = choice.get("finish_reason") == "tool_calls"
    else:
        events = [json.loads(line) for line in raw.splitlines() if line.strip()] if streaming else [json.loads(raw)]
        calls = [c for e in events for c in (e.get("message") or {}).get("tool_calls", [])]
        finish = any(e.get("done") for e in events)
        msg = {"role": "assistant", "content": "", "tool_calls": calls}
    if not calls or not finish:
        return {"passed": False, "reason": "sem chamada estruturada", "response": raw[:1200]}
    call = calls[0]
    fn = call["function"]
    args = fn["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if fn["name"] != "consultar_clima" or "recife" not in str(args.get("cidade", "")).lower():
        return {"passed": False, "reason": "chamada incorreta", "call": call}
    tool_result = {"role": "tool", "content": "Recife: 28 graus."}
    if api == "openai":
        tool_result["tool_call_id"] = call["id"]
        call.pop("index", None)
    follow = {**payload, "messages": [*MESSAGES, msg, tool_result], "stream": False}
    reply = json.loads(request(base, path, follow, key))
    content = (reply["choices"][0]["message"]["content"] if api == "openai"
               else reply["message"]["content"])
    return {"passed": "28" in (content or ""), "call": call, "followup": content}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from urllib.parse import urlsplit
    url = urlsplit(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username:
        parser.error("Use um servidor HTTP local")
    results = {}
    for api in ("openai", "ollama"):
        for streaming in (False, True):
            name = f"{api}-{'stream' if streaming else 'normal'}"
            try:
                results[name] = run(args.url.rstrip("/"), args.model, os.getenv("TENSX_API_KEY"), api, streaming)
            except (OSError, ValueError, KeyError, TypeError) as error:
                results[name] = {"passed": False, "reason": type(error).__name__}
    report = {"model": args.model, "passed": sum(r["passed"] for r in results.values()),
              "total": len(results), "results": results}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    raise SystemExit(0 if report["passed"] == report["total"] else 1)


if __name__ == "__main__":
    main()

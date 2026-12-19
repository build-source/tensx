#!/usr/bin/env python3
"""Verifica contratos de chat em um servidor TensX local isolado."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

if __package__:
    from .evaluate_harness import NoRedirect, base_url
else:
    from evaluate_harness import NoRedirect, base_url


def call(base, path, body, key, stream=False):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + path, json.dumps(body).encode(), headers)
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(req, timeout=180) as response:
            data = response.read().decode()
            return response.status, data
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--auto-fast-model", help="Modelo esperado para saudação no catálogo de teste")
    parser.add_argument("--auto-thinking-model", help="Modelo esperado com thinking explícito")
    parser.add_argument("--auto-quality-model", help="Modelo esperado para tarefa complexa sem opção thinking")
    args = parser.parse_args()
    base = base_url(args.url)
    key = os.environ.get("TENSX_API_KEY")
    if not key:
        parser.error("Defina TENSX_API_KEY para verificar autenticação")
    results = []

    def check(name, fn):
        try:
            ok = bool(fn())
            results.append({"test": name, "passed": ok})
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            results.append({"test": name, "passed": False, "error": type(exc).__name__})

    messages = [{"role": "user", "content": "Quanto é 38 + 47? Responda só o número."}]
    body = {"model": args.model, "messages": messages, "think": False,
            "stream": False, "options": {"temperature": 0, "num_predict": 64, "seed": 42}}

    check("auth_ausente", lambda: call(base, "/api/chat", body, None)[0] in (401, 403))
    check("auth_invalida", lambda: call(base, "/api/chat", body, "invalid-smoke-key")[0] in (401, 403))
    check("fuso_invalido", lambda: call(base, "/api/chat", {**body, "tensx_context": {"timezone_offset_minutes": 900}}, key)[0] == 400)
    check("formato_invalido", lambda: call(base, "/api/chat", {**body, "format": "xml"}, key)[0] == 400)
    check("schema_nao_suportado", lambda: call(base, "/api/chat", {**body, "format": {"type": "object"}}, key)[0] == 400)
    check("json_com_tools_rejeitado", lambda: call(base, "/api/chat", {**body, "format": "json", "tools": [{"type": "function"}]}, key)[0] == 400)

    def ollama():
        status, data = call(base, "/api/chat", body, key)
        result = json.loads(data)
        return status == 200 and result.get("done") and "85" in result["message"]["content"]
    check("ollama_nao_stream", ollama)

    def openai():
        payload = {"model": args.model, "messages": messages, "stream": False, "enable_thinking": False,
                   "temperature": 0, "max_tokens": 64, "seed": 42}
        status, data = call(base, "/v1/chat/completions", payload, key)
        result = json.loads(data)
        return status == 200 and "85" in result["choices"][0]["message"]["content"]
    check("openai_nao_stream", openai)

    def streaming():
        status, data = call(base, "/api/chat", {**body, "stream": True}, key)
        events = [json.loads(line) for line in data.splitlines() if line.strip()]
        return status == 200 and any(e.get("done") for e in events) and "85" in "".join(
            (e.get("message") or {}).get("content") or "" for e in events)
    check("ollama_stream", streaming)

    def structured(stream):
        payload = {**body, "format": "json", "stream": stream,
                   "messages": [{"role": "user", "content": 'Retorne apenas JSON com "nome": "Ana".'}]}
        status, data = call(base, "/api/chat", payload, key)
        if status != 200:
            return False
        events = [json.loads(line) for line in data.splitlines() if line.strip()] if stream else [json.loads(data)]
        if not any(e.get("done") for e in events) or any(e.get("error") for e in events):
            return False
        content = "".join((e.get("message") or {}).get("content") or "" for e in events)
        value = json.loads(content)
        return isinstance(value, dict) and value.get("nome") == "Ana"
    check("json_nao_stream", lambda: structured(False))
    check("json_stream", lambda: structured(True))

    def auto_model(prompt, think, expected):
        payload = {**body, "model": "auto", "think": think,
                   "messages": [{"role": "user", "content": prompt}],
                   "options": {"temperature": 0, "num_predict": 16, "seed": 42}}
        if think is None:
            payload.pop("think")
        status, data = call(base, "/api/chat", payload, key)
        result = json.loads(data)
        return status == 200 and result.get("done") and result.get("model") == expected
    if args.auto_fast_model:
        check("auto_rapido", lambda: auto_model("Oi", False, args.auto_fast_model))
    if args.auto_thinking_model:
        check("auto_thinking_explicito", lambda: auto_model(
            "Implemente um algoritmo de ordenação.", True, args.auto_thinking_model))
    if args.auto_quality_model:
        check("auto_qualidade", lambda: auto_model(
            "Implemente um algoritmo de ordenação.", None, args.auto_quality_model))

    if args.binary:
        def cli():
            proc = subprocess.run([str(args.binary.resolve()), "chat", "--url", base, "--model", args.model,
                                   "--no-think", "--json"], input="Quanto é 38 + 47? Responda só o número.",
                                  text=True, capture_output=True, timeout=180)
            events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            return proc.returncode == 0 and any(e.get("done") for e in events)
        check("cli_stdin_ndjson", cli)
    report = {"schema": 1, "model": args.model, "passed": sum(r["passed"] for r in results),
              "total": len(results), "tests": results}
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

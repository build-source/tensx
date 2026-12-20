#!/usr/bin/env python3
"""Valida streaming de inferência real em um servidor TensX autorizado."""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request


def run_case(base, model, api, thinking, timeout):
    messages = [{"role": "user", "content": "Responda somente com o resultado de 17 + 25."}]
    if api == "openai":
        path = "/v1/chat/completions"
        payload = {"model": model, "messages": messages, "stream": True, "temperature": 0,
                   "max_tokens": 64}
    else:
        path = "/api/chat"
        payload = {"model": model, "messages": messages, "stream": True, "think": thinking,
                   "options": {"temperature": 0, "num_predict": 64}}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TENSX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSX_API_KEY"]
    request = urllib.request.Request(base + path, json.dumps(payload).encode(), headers)
    content, done = [], False
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            line = line.strip()
            if not line:
                continue
            if api == "openai":
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    done = True
                    break
                event = json.loads(line)
                for choice in event.get("choices", []):
                    content.append(choice.get("delta", {}).get("content") or "")
            else:
                event = json.loads(line)
                content.append(event.get("message", {}).get("content") or "")
                done = bool(event.get("done"))
            if "error" in event:
                raise RuntimeError("Servidor retornou erro no stream")
    answer = "".join(content).strip()
    if not done or not re.search(r"(?<!\d)42(?!\d)", answer):
        raise RuntimeError(f"Stream incompleto ou resultado inesperado ({api}, thinking={thinking})")
    return {"api": api, "thinking": thinking, "seconds": round(time.monotonic() - start, 2),
            "characters": len(answer), "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True, help="Modelo já carregado para evitar troca de GPU")
    parser.add_argument("--thinking", action="store_true", help="Inclui caso Ollama para modelo com thinking")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    try:
        results = [run_case(args.url.rstrip("/"), args.model, api, thinking, args.timeout)
                   for api, thinking in [("openai", False), ("ollama", False)] +
                   ([("ollama", True)] if args.thinking else [])]
        print(json.dumps(results, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Falha na inferência: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

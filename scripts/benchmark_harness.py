#!/usr/bin/env python3
"""Avalia contexto temporal e histórico via /api/chat, sem dados privados."""
import argparse
import datetime as dt
import json
import re
import statistics
import time
import urllib.parse
import urllib.request
import unicodedata
from pathlib import Path

WEEKDAYS = ("segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo")


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def clock_context(now):
    period = "manhã" if 5 <= now.hour < 12 else "tarde" if 12 <= now.hour < 18 else "noite" if now.hour >= 18 else "madrugada"
    offset = now.strftime("%z")
    offset = offset[:3] + ":" + offset[3:]
    return f"[Contexto atual do TensX: horário local do usuário, {WEEKDAYS[now.weekday()]}, {now:%d/%m/%Y} às {now:%H:%M}, período da {period}. O fuso UTC{offset} já foi aplicado. Use a hora local informada sem convertê-la.]"


def needs_clock(text):
    words = re.findall(r"[^\W_]+", text.lower(), re.UNICODE)
    temporal = set("hoje ontem amanhã amanha agora hora horas horário horario data dia dias semana sábado sabado domingo segunda terça quarta quinta sexta fuso today yesterday tomorrow time date now".split())
    return bool(temporal.intersection(words) or len(words) <= 5 and words and words[0] in {"oi", "olá", "ola", "hello", "hi", "bom", "boa"})


def greeting_ok(text, period):
    text = normalized(text)
    found = set(re.findall(r"\b(manha|tarde|noite|madrugada)\b", text))
    if re.search(r"\bbom dia\b", text):
        found.add("manha")
    greetings = {"manha": "bom dia", "tarde": "boa tarde", "noite": "boa noite", "madrugada": "boa madrugada"}
    return (found == {normalized(period)} and greetings[normalized(period)] in text
            and "equivale a" not in text and "corresponde a" not in text)


def cases(now):
    period = "manhã" if 5 <= now.hour < 12 else "tarde" if 12 <= now.hour < 18 else "noite" if now.hour >= 18 else "madrugada"
    return [
        ("saudacao", [{"role": "user", "content": "Oi, cumprimente-me de acordo com o horário atual."}],
         lambda s: greeting_ok(s, period)),
        ("data", [{"role": "user", "content": "Qual é a data de hoje e o dia da semana?"}],
         lambda s: normalized(WEEKDAYS[now.weekday()]) in normalized(s) and
         (now.strftime("%d/%m/%Y") in s or str(now.year) in s and str(now.day) in s)),
        ("calculo", [{"role": "user", "content": "Quanto é 17 vezes 23? Responda com o número."}],
         lambda s: bool(re.search(r"\b391\b", s))),
        ("historico", [{"role": "user", "content": "Quanto é 7 mais 5?"}, {"role": "assistant", "content": "12."},
                       {"role": "user", "content": "E se somar mais 3? Responda com o número."}],
         lambda s: bool(re.search(r"\b15\b", s))),
    ]


def fetch_json(url, key=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as response:
        return json.load(response)


def measure(base, model, messages, mode, now, tokens, key=None, tools=False, thinking=False):
    messages = [dict(m) for m in messages]
    body = {"model": model, "messages": messages, "stream": True, "think": thinking,
            "options": {"temperature": 0, "num_predict": tokens, "seed": 42}}
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": "somar", "description": "Soma dois números inteiros.",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                           "required": ["a", "b"]}}}]
    if mode == "studio_anterior":
        legacy = f"[Data e hora local atual: {WEEKDAYS[now.weekday()]}, {now:%d/%m/%Y}, {now:%H:%M} GMT{now:%z}]"
        messages[-1]["content"] = legacy + "\n\n" + messages[-1]["content"]
    elif mode == "simulacao" and needs_clock(messages[-1]["content"]):
        messages[-1]["content"] = clock_context(now) + "\n\n" + messages[-1]["content"]
    else:
        body["tensx_context"] = {"clock": mode == "com_relogio",
                                 "timezone_offset_minutes": int(now.utcoffset().total_seconds() / 60)}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(base + "/api/chat", json.dumps(body).encode(), headers)
    start = time.perf_counter()
    first = None
    content = []
    calls = []
    final = None
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("error"):
                raise ValueError("Erro durante a geração")
            message = event.get("message") or {}
            if message.get("content") or message.get("thinking") or message.get("tool_calls"):
                first = first or time.perf_counter()
            content.append(message.get("content") or "")
            calls.extend(message.get("tool_calls") or [])
            if event.get("done"):
                final = event
    elapsed = time.perf_counter() - start
    if final is None or first is None:
        raise ValueError("Fluxo incompleto ou sem tokens")
    return {"seconds": elapsed, "ttft_seconds": first - start, "tokens": final.get("eval_count"),
            "response": "".join(content), "tool_calls": calls}


def valid_sum_call(calls):
    for call in calls:
        function = call.get("function") or {}
        args = function.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if function.get("name") == "somar" and isinstance(args, dict) and (
                (args.get("a") == 7 and args.get("b") == 5) or (args.get("a") == 5 and args.get("b") == 7)):
            return True
    return False


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--simulate-legacy", action="store_true", help="Simula o novo contexto em um servidor antigo")
    parser.add_argument("--tools", action="store_true", help="Inclui chamada de ferramenta em modelos compatíveis")
    parser.add_argument("--think", action="store_true", help="Solicita raciocínio ao modelo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.url)
    if url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password or url.query or url.fragment or url.path not in ("", "/"):
        parser.error("Use uma URL base de loopback sem credenciais")
    if not 1 <= args.repeats <= 20 or not 1 <= args.tokens <= 1024:
        parser.error("repeats deve ser 1–20 e tokens 1–1024")
    key = os.environ.get("TENSX_API_KEY")
    base = args.url.rstrip("/")
    health = fetch_json(base + "/health", key)
    if not args.simulate_legacy and health.get("harness_version") != 1:
        parser.error("Servidor sem harness v1. Use --simulate-legacy apenas para simulação")
    modes = ("studio_anterior", "simulacao") if args.simulate_legacy else ("sem_relogio", "com_relogio")
    samples = []
    for repeat in range(args.repeats):
        now = dt.datetime.now().astimezone()
        suite = cases(now)
        if args.tools:
            suite.append(("ferramenta", [{"role": "user", "content": "Use a ferramenta somar com 7 e 5."}], None))
        for name, messages, check in suite:
            for mode in (modes if repeat % 2 == 0 else reversed(modes)):
                result = measure(base, args.model, messages, mode, now, args.tokens, key,
                                 tools=name == "ferramenta", thinking=args.think)
                passed = valid_sum_call(result["tool_calls"]) if name == "ferramenta" else bool(check(result["response"]))
                samples.append({"case": name, "mode": mode, "repeat": repeat, "reference_time": now.isoformat(),
                                "passed": passed, **result})
    summary = {}
    for mode in modes:
        group = [s for s in samples if s["mode"] == mode]
        summary[mode] = {"passed": sum(s["passed"] for s in group), "total": len(group),
                         "median_ttft_seconds": statistics.median(s["ttft_seconds"] for s in group),
                         "median_seconds": statistics.median(s["seconds"] for s in group),
                         "tokens": sum(s["tokens"] or 0 for s in group)}
    report = {"server_version": health.get("version"), "harness_version": health.get("harness_version"), "model": args.model,
              "thinking_requested": args.think,
              "simulated": args.simulate_legacy, "summary": summary, "samples": samples,
              "note": "Verificações heurísticas de respostas curtas. No modo simulado, os prompts reproduzem aproximadamente os dois contextos no servidor antigo. Não mede qualidade geral do modelo."}
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Capture and compare sequential OpenAI-compatible model benchmarks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def digest(data):
    return hashlib.sha256(data).hexdigest()


def endpoint(base, allow_remote):
    url = urllib.parse.urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Use uma URL HTTP(S) sem credenciais, consulta ou fragmento.")
    if not allow_remote and url.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Endpoint remoto exige --allow-remote.")
    return base.rstrip("/") + "/chat/completions"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def measure(url, model, prompt, tokens, timeout):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.environ.get("TENSX_BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSX_BENCH_API_KEY"]
    request = urllib.request.Request(url, body, headers)
    opener = urllib.request.build_opener(NoRedirect())
    start = time.perf_counter()
    first = last = usage = None
    content = []
    done = False
    with opener.open(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError("O servidor retornou erro durante o streaming.")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if text:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    content.append(text)
    elapsed = time.perf_counter() - start
    if not done or first is None:
        raise ValueError("Streaming incompleto ou sem tokens.")
    count = (usage or {}).get("completion_tokens")
    if not isinstance(count, int) or count < 1:
        raise ValueError("Servidor não informou usage.completion_tokens; não é possível medir tokens/s.")
    return {
        "seconds": elapsed, "ttft_seconds": first - start,
        "completion_tokens": count, "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "tokens_per_second": count / elapsed,
        "output_sha256": digest("".join(content).encode()),
    }


def capture(args):
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p for p in prompts):
        raise ValueError("O arquivo de prompts deve ser uma lista JSON de textos não vazios.")
    if args.tokens < 1 or args.repeats < 1 or args.warmups < 0:
        raise ValueError("Parâmetros de repetição ou tokens inválidos.")
    url = endpoint(args.url, args.allow_remote)
    samples = []
    for index, prompt in enumerate(prompts):
        for _ in range(args.warmups):
            measure(url, args.model, prompt, args.tokens, args.timeout)
        for _ in range(args.repeats):
            samples.append({"prompt_index": index, **measure(url, args.model, prompt, args.tokens, args.timeout)})
    result = {
        "schema": 1, "engine": args.engine, "model": args.model,
        "checkpoint": args.checkpoint, "precision": args.precision, "hardware": args.hardware,
        "prompts_sha256": digest(json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()),
        "parameters": {"max_tokens": args.tokens, "temperature": 0, "repeats": args.repeats,
                       "warmups": args.warmups},
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write("\n")


def compare(reference, candidate):
    if reference.get("schema") != 1 or candidate.get("schema") != 1:
        raise ValueError("Versão de relatório incompatível.")
    for field in ("checkpoint", "precision", "hardware", "prompts_sha256", "parameters"):
        if reference.get(field) != candidate.get(field) or not reference.get(field):
            raise ValueError("Condições diferentes ou ausentes: " + field)
    a, b = reference["samples"], candidate["samples"]
    if not a or len(a) != len(b) or [s["prompt_index"] for s in a] != [s["prompt_index"] for s in b]:
        raise ValueError("Amostras incompatíveis.")
    def summary(samples):
        speeds = [s["tokens_per_second"] for s in samples]
        ttft = [s["ttft_seconds"] for s in samples]
        return {"median_end_to_end_tokens_per_second": statistics.median(speeds),
                "median_ttft_seconds": statistics.median(ttft)}
    left, right = summary(a), summary(b)
    return {"reference": left, "candidate": right,
            "speed_ratio": right["median_end_to_end_tokens_per_second"] / left["median_end_to_end_tokens_per_second"],
            "matching_output_hashes": sum(x["output_sha256"] == y["output_sha256"] for x, y in zip(a, b)),
            "sample_pairs": len(a),
            "note": "Hashes iguais indicam texto idêntico; esta comparação não mede qualidade semântica."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    cap = subs.add_parser("capture")
    for name in ("url", "model", "checkpoint", "precision", "hardware"):
        cap.add_argument("--" + name, required=True)
    cap.add_argument("--engine", choices=("original", "tensx"), required=True)
    cap.add_argument("--prompts", type=Path, required=True)
    cap.add_argument("--output", type=Path, required=True)
    cap.add_argument("--tokens", type=int, default=64)
    cap.add_argument("--repeats", type=int, default=3)
    cap.add_argument("--warmups", type=int, default=1)
    cap.add_argument("--timeout", type=float, default=300)
    cap.add_argument("--allow-remote", action="store_true")
    comp = subs.add_parser("compare")
    comp.add_argument("--reference", type=Path, required=True)
    comp.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            capture(args)
        else:
            result = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
        print("Erro no benchmark: " + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

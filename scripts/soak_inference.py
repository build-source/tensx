#!/usr/bin/env python3
"""Exercise a loopback TensX server and record latency and resource samples."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import urllib.parse
import urllib.request


def percentile(values, fraction):
    return sorted(values)[max(0, min(len(values) - 1, int((len(values) - 1) * fraction)))] if values else None


def resources(pid):
    rss = None
    if pid:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
        except OSError:
            pass
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        vram = [int(n.strip()) * 1024 * 1024 for n in gpu.stdout.splitlines() if n.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        vram = None
    return {"rss_bytes": rss, "gpu_used_bytes": vram}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
        parser.error("Use um endereço HTTP de loopback.")
    if args.duration < 1:
        parser.error("A duração deve ser positiva.")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TENSX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSX_API_KEY"]

    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        return urllib.request.urlopen(urllib.request.Request(args.url.rstrip("/") + path, data, headers), timeout=120)

    prompts = ["Explique a gravidade em uma frase.", "Quanto é 17 vezes 3?",
               "Escreva uma frase curta sobre o oceano."]

    def generate(index, cancel=False):
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompts[index % len(prompts)]}],
                   "temperature": 0, "max_tokens": 24, "stream": True}
        start = time.monotonic()
        with request("/v1/chat/completions", payload) as response:
            seen = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if not seen:
                        raise ValueError("Streaming sem conteúdo.")
                    return time.monotonic() - start
                event = json.loads(data)
                if "error" in event:
                    raise ValueError("Erro no streaming.")
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    seen |= bool(delta.get("content") or delta.get("reasoning_content"))
                if cancel and seen:
                    return time.monotonic() - start
        raise ValueError("Streaming interrompido sem marcador final.")

    start = time.monotonic()
    latencies, samples, errors = [], [], []
    count = 0
    while time.monotonic() - start < args.duration:
        try:
            with request("/health") as response:
                if json.load(response).get("status") != "ok":
                    raise ValueError("Health não está ok.")
            if count % 10 == 9:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    latencies.extend(pool.map(lambda i: generate(i), (count, count + 1)))
            else:
                latencies.append(generate(count, cancel=count % 5 == 4))
            count += 1
            if count == 1 or count % 10 == 0:
                samples.append({"elapsed_seconds": time.monotonic() - start, **resources(args.pid)})
        except (OSError, ValueError, KeyError) as error:
            errors.append(type(error).__name__ + ": " + str(error)[:160])
            break
    elapsed = time.monotonic() - start
    report = {"status": "failed" if errors else "passed", "elapsed_seconds": elapsed,
              "iterations": count, "requests": len(latencies), "errors": errors,
              "latency_median_seconds": statistics.median(latencies) if latencies else None,
              "latency_p95_seconds": percentile(latencies, .95), "resource_samples": samples,
              "note": "VRAM inclui outros processos. A duração não comprova ausência de vazamentos."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["status"], "requests", report["requests"], "seconds", round(elapsed))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Avalia qualidade básica e latência de modelos TensX, um por vez."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


CASES = (
    ("calculo", "Responda somente com o resultado de 17 + 25.", r"(?<!\d)42(?!\d)"),
    ("traducao", "Traduza Good morning para português. Responda só a tradução.", r"(?i)bom dia"),
    ("codigo", "Escreva uma linha de Python que imprima oi.", r"(?i)print\s*\(.*oi"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--url", help="Servidor local existente; alterna o modelo carregado durante o teste")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--thinking-tokens", type=int, default=96)
    parser.add_argument("--compare-thinking", action="store_true", help="Também solicita modo normal nos modelos de raciocínio")
    parser.add_argument("--model", action="append", help="Nome do pacote; pode ser repetido")
    parser.add_argument("--task", action="append", choices=[c[0] for c in CASES], help="Tarefa; pode ser repetida")
    args = parser.parse_args()
    if args.tokens < 1 or args.thinking_tokens < 1:
        parser.error("Os limites de tokens devem ser positivos.")
    if args.url:
        url = urllib.parse.urlsplit(args.url)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username:
            parser.error("Use uma URL HTTP de loopback.")
    bundles = sorted(p for p in args.models_dir.glob("*.tensx") if not args.model or p.stem in args.model)
    if not bundles:
        parser.error("Nenhum pacote .tensx encontrado.")
    results = []
    with tempfile.TemporaryDirectory(prefix="tensx-model-evaluation-") as directory:
        root = Path(directory)
        env = dict(os.environ, HOME=directory, TENSX_HOME=str(root / "home"),
                   XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "data"))
        for key in ("TENSX_API_KEY", "OPENAI_API_KEY", "INVOCATION_ID"):
            env.pop(key, None)
        for bundle in bundles:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            base = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{port}"
            result = {"model": bundle.stem, "cases": []}
            results.append(result)
            with (root / "server.log").open("wb") as log:
                proc = None if args.url else subprocess.Popen([str(args.binary.resolve()), "serve", str(bundle.resolve()),
                                         "--name", bundle.stem, "--host", "127.0.0.1", "--port", str(port),
                                         "--max-seq", "4096", "--db-path", str(root / "studio.db")],
                                        env=env, stdout=log, stderr=log)
                try:
                    deadline = time.monotonic() + args.timeout
                    while time.monotonic() < deadline:
                        if proc and proc.poll() is not None:
                            raise RuntimeError("Servidor encerrou durante a carga")
                        try:
                            with urllib.request.urlopen(base + "/health", timeout=1):
                                break
                        except OSError:
                            time.sleep(.5)
                    else:
                        raise RuntimeError("Timeout de inicialização")
                    for name, prompt, pattern in CASES:
                        if args.task and name not in args.task:
                            continue
                        modes = ([False, True] if args.compare_thinking else [True]) if "reasoning" in bundle.stem else [False]
                        for thinking in modes:
                            payload = {"model": bundle.stem, "messages": [{"role": "user", "content": prompt}],
                                       "stream": True, "think": thinking,
                                       "options": {"temperature": 0, "num_predict": args.thinking_tokens if thinking else args.tokens}}
                            req = urllib.request.Request(base + "/api/chat", json.dumps(payload).encode(),
                                                         {"Content-Type": "application/json"})
                            start = time.monotonic()
                            first = None
                            content, reasoning = [], []
                            final = {}
                            with urllib.request.urlopen(req, timeout=args.timeout) as response:
                                for line in response:
                                    event = json.loads(line)
                                    if "error" in event:
                                        raise RuntimeError("Erro no stream")
                                    message = event.get("message") or {}
                                    if message.get("content") or message.get("thinking"):
                                        first = first or time.monotonic()
                                    content.append(message.get("content") or "")
                                    reasoning.append(message.get("thinking") or "")
                                    if event.get("done"):
                                        final = event
                            duration = time.monotonic() - start
                            count = final.get("eval_count", 0)
                            ns = final.get("eval_duration", 0)
                            result["cases"].append({
                                "task": name, "thinking": thinking,
                                "correct": bool(final) and bool(re.search(pattern, "".join(content))),
                                "thinking_present": bool("".join(reasoning)), "tokens": count,
                                "finish_reason": final.get("done_reason"),
                                "answer_present": bool("".join(content).strip()),
                                "seconds": round(duration, 3),
                                "ttft_seconds": round(first - start, 3) if first else None,
                                "tokens_per_second": round(count * 1e9 / ns, 2) if ns else None})
                            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                except (OSError, ValueError, RuntimeError) as exc:
                    result["error"] = type(exc).__name__ + ": " + str(exc)[:160]
                finally:
                    if proc:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
            print(bundle.stem, "erro" if "error" in result else "concluído", flush=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 1 if any("error" in r or any(not c["correct"] for c in r["cases"]) for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

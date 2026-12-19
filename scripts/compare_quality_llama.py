#!/usr/bin/env python3
"""Compare greedy text generation with an equivalent BF16 llama.cpp GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

PROMPTS = [
    "A capital do Brasil é",
    "Se uma caixa tem 12 maçãs e retiro 5, restam",
    "The Python function len([1, 2, 3]) returns",
    "Explique em uma frase por que o céu parece azul.",
]


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(base, path, data=None, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + path, None if data is None else json.dumps(data).encode(), headers)
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def serve(command, base, env, log):
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            if process.poll() is not None:
                log.seek(0)
                raise RuntimeError("Servidor encerrou antes de ficar pronto: " + log.read()[-2000:])
            try:
                if request(base, "/health").get("status") in ("ok", None):
                    return process
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError("Tempo de inicialização excedido")
    except BaseException:
        stop(process)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--tensx", default="engine/target/release/tensx")
    parser.add_argument("--llama-server")
    parser.add_argument("--gguf")
    parser.add_argument("--collect-only", action="store_true", help="Collect TensX samples before preparing GGUF")
    parser.add_argument("--tensx-samples", type=Path, help="Reuse previously collected TensX samples")
    parser.add_argument("--cpu-moe", type=int, default=38)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.collect_only and not (args.llama_server and args.gguf):
        parser.error("--llama-server and --gguf are required for comparison")
    if args.collect_only and args.tensx_samples:
        parser.error("--collect-only and --tensx-samples cannot be combined")
    def interrupted(_signum, _frame):
        raise SystemExit("Interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("TENSX_MOE_") or key == "TENSX_QWEN4_SERIAL_PREFILL":
            env.pop(key)
    env["TENSX_API_KEY"] = "local-quality-test-key"
    report = {"status": "failed", "tokens": args.tokens, "cpu_moe": args.cpu_moe, "samples": []}
    try:
        with tempfile.TemporaryDirectory(prefix="tensx-quality-") as tmp:
            env["XDG_DATA_HOME"] = tmp
            with open(Path(tmp) / "server.log", "w+") as log:
                if args.tensx_samples:
                    saved = json.loads(args.tensx_samples.read_text())
                    if saved.get("status") != "tensx_collected" or saved["tokens"] != args.tokens:
                        raise ValueError("Invalid TensX samples")
                    report["samples"] = saved["samples"]
                    for name in ("binary_sha256", "manifest_sha256"):
                        if name in saved:
                            report[name] = saved[name]
                else:
                    with Path(args.tensx).open("rb") as binary:
                        report["binary_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
                    manifest = Path(args.bundle) / "model.tensx.json"
                    if manifest.is_file():
                        with manifest.open("rb") as source:
                            report["manifest_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
                    p = port()
                    base = f"http://127.0.0.1:{p}"
                    cmd = [args.tensx, "serve", args.bundle, "--inference-only", "--host", "127.0.0.1",
                           "--port", str(p), "--name", "quality", "--max-seq", "1024", "--spec-k", "0",
                           "--db-path", tmp + "/studio.db"]
                    process = serve(cmd, base, env, log)
                    try:
                        for prompt in PROMPTS:
                            result = request(base, "/api/generate", {"model": "quality", "prompt": prompt,
                                "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": args.tokens}},
                                env["TENSX_API_KEY"])
                            report["samples"].append({"prompt": prompt, "tensx": result["response"]})
                    finally:
                        stop(process)
                if args.collect_only:
                    report["status"] = "tensx_collected"
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                    return 0
                p = port()
                base = f"http://127.0.0.1:{p}"
                cmd = [args.llama_server, "-m", args.gguf, "-c", "1024", "-np", "1", "-t", "16",
                       "-ngl", "99", "-ncmoe", str(args.cpu_moe), "-ot", ".*ple.*=CPU", "-fa", "on",
                       "--no-warmup", "--host", "127.0.0.1", "--port", str(p)]
                process = serve(cmd, base, env, log)
                try:
                    for sample in report["samples"]:
                        tokens = request(base, "/tokenize", {"content": sample["prompt"], "add_special": False})["tokens"]
                        result = request(base, "/completion", {"prompt": tokens, "n_predict": args.tokens,
                            "temperature": 0, "seed": 42, "cache_prompt": False, "stream": False})
                        sample["llama_cpp"] = result["content"]
                        sample["identical"] = sample["tensx"] == sample["llama_cpp"]
                finally:
                    stop(process)
        report["status"] = "completed"
        report["identical"] = sum(s["identical"] for s in report["samples"])
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report["error"] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(report["status"], report.get("identical", ""), flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate a local TensX inference-only server and write a JSON report."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def request(base, path, key=None, payload=None, timeout=120, raw=False):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        body, status = error.read(), error.code
    if raw:
        return status, body
    try:
        return status, json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return status, {}


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--binary", default="engine/target/release/tensx")
    parser.add_argument("--output", default="reports/release_candidate/runtime.json", type=Path)
    parser.add_argument("--prewarm", action="store_true", help="May pin tens of GiB of host RAM")
    parser.add_argument("--skip-integrity", action="store_true", help="Runtime checks only; exits 2 if they pass")
    parser.add_argument("--max-seq", type=int, default=2048)
    parser.add_argument("--expert-cache", type=int, default=1050)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--startup-timeout", type=int, default=300)
    args = parser.parse_args()
    if args.max_seq < 128 or not 2 <= args.tokens < args.max_seq or args.repeats < 2:
        parser.error("Use max-seq >= 128, 2 <= tokens < max-seq e repeats >= 2")
    report = {"status": "failed", "bundle": str(args.bundle), "integrity": "skipped" if args.skip_integrity else "pending",
              "checks": {}, "generation": [], "prewarm": args.prewarm,
              "max_seq": args.max_seq, "expert_cache": args.expert_cache, "spec_k": 0}
    checks = report["checks"]

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise RuntimeError("Falha em " + name)

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("TENSX_MOE_") or key == "TENSX_QWEN4_SERIAL_PREFILL":
            env.pop(key, None)
    key = secrets.token_urlsafe(32)
    env["TENSX_API_KEY"] = key
    proc = None
    try:
        report["binary_sha256"] = sha256_file(Path(args.binary))
        manifest = args.bundle / "model.tensx.json"
        if manifest.is_file():
            report["manifest_sha256"] = sha256_file(manifest)
        if not args.skip_integrity:
            start = time.monotonic()
            result = subprocess.run([args.binary, "verify", str(args.bundle)], env=env,
                                    capture_output=True, text=True)
            report["integrity_seconds"] = time.monotonic() - start
            report["integrity"] = "passed" if result.returncode == 0 else "failed"
            check("bundle_integrity", result.returncode == 0)
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryDirectory(prefix="tensx-rc-") as tmp:
            env["XDG_DATA_HOME"] = tmp + "/data"
            env["XDG_CACHE_HOME"] = tmp + "/cache"
            command = [args.binary, "serve", str(args.bundle), "--host", "127.0.0.1",
                       "--port", str(port), "--name", "release-candidate", "--max-seq", str(args.max_seq),
                       "--expert-cache", str(args.expert_cache), "--spec-k", "0", "--inference-only",
                       "--db-path", tmp + "/studio.db"]
            if args.prewarm:
                command.append("--prewarm")
            with open(tmp + "/server.log", "w+") as log:
                start = time.monotonic()
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                try:
                    while time.monotonic() - start < args.startup_timeout:
                        if proc.poll() is not None:
                            log.seek(0)
                            raise RuntimeError("Servidor encerrou: " + log.read()[-3000:].replace(key, "[redacted]"))
                        try:
                            status, health = request(base, "/health", timeout=2)
                            if status == 200 and health.get("status") == "ok":
                                break
                        except (OSError, urllib.error.URLError):
                            pass
                        time.sleep(0.5)
                    else:
                        raise RuntimeError("Tempo de inicialização excedido")
                    report["startup_seconds"] = time.monotonic() - start
                    report["gpu"] = health.get("gpu_name")
                    check("health_model", health.get("active_model") == "release-candidate" and health.get("spec_k") == 0)
                    check("auth_required", request(base, "/api/tags")[0] == 401)
                    check("studio_disabled", request(base, "/api/studio/tasks", key)[0] == 404)
                    check("models_endpoint", request(base, "/v1/models", key)[0] == 200)
                    bad = {"model": "release-candidate", "prompt": "Teste", "stream": False,
                           "options": {"num_predict": args.max_seq}}
                    check("output_budget_bounded", request(base, "/api/generate", key, bad)[0] == 400)
                    local_image = {"model": "release-candidate", "stream": False,
                                   "messages": [{"role": "user", "content": "Imagem",
                                                 "images": ["file:///etc/passwd"]}],
                                   "options": {"num_predict": args.tokens}}
                    check("local_image_path_rejected", request(base, "/api/chat", key, local_image)[0] == 400)
                    local_image = {"model": "release-candidate", "stream": False, "max_tokens": args.tokens,
                                   "messages": [{"role": "user", "content": [
                                       {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}]}
                    check("openai_local_image_path_rejected",
                          request(base, "/v1/chat/completions", key, local_image)[0] == 400)

                    prompts = ["A capital do Brasil é", "Na matemática, um número primo é",
                               "Explique brevemente a diferença entre memória RAM e SSD."]
                    first = None
                    for i, prompt in enumerate(prompts):
                        payload = {"model": "release-candidate", "prompt": prompt, "stream": False,
                                   "options": {"temperature": 0, "seed": 42, "num_predict": args.tokens}}
                        samples, rates = [], []
                        for _ in range(args.repeats):
                            status, result = request(base, "/api/generate", key, payload)
                            check(f"generate_{i}_response", status == 200 and result.get("done") is True
                                  and isinstance(result.get("response"), str) and bool(result["response"])
                                  and result.get("eval_count", 0) > 0)
                            samples.append(result["response"])
                            duration = result.get("eval_duration", 0) / 1e9
                            if duration > 0 and result["eval_count"] > 1:
                                rates.append((result["eval_count"] - 1) / duration)
                        check(f"generate_{i}_deterministic", len(set(samples)) == 1)
                        report["generation"].append({"prompt_index": i,
                            "response_sha256": hashlib.sha256(samples[0].encode()).hexdigest(),
                            "median_decode_tok_s": statistics.median(rates) if rates else None})
                        if i == 0:
                            first = (payload, samples[0])

                    payload, expected = first
                    stream_payload = dict(payload, stream=True)
                    status, body = request(base, "/api/generate", key, stream_payload, raw=True)
                    chunks = [json.loads(line) for line in body.splitlines() if line.strip()] if status == 200 else []
                    check("stream_matches", bool(chunks) and chunks[-1].get("done") is True
                          and "".join(c.get("response", "") for c in chunks) == expected)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        results = list(pool.map(lambda _: request(base, "/api/generate", key, payload), range(2)))
                    check("concurrent_requests", all(s == 200 and r.get("response") == expected for s, r in results))
                    chat = {"model": "release-candidate", "messages": [{"role": "user", "content": "Quanto é 2 + 2?"}],
                            "stream": False, "max_tokens": args.tokens, "temperature": 0}
                    status, result = request(base, "/v1/chat/completions", key, chat)
                    check("openai_chat", status == 200 and bool(result.get("choices"))
                          and isinstance(result["choices"][0].get("message"), dict))
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                    proc = None
        report["status"] = "passed" if not args.skip_integrity else "runtime_passed_integrity_skipped"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc).replace(key, "[redacted]")
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report.get(k) for k in ("status", "integrity", "error")}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 2 if report["status"] == "runtime_passed_integrity_skipped" else 1


if __name__ == "__main__":
    sys.exit(main())

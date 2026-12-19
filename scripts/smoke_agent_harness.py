#!/usr/bin/env python3
"""Valida o agente real em workspace temporário com ferramentas limitadas por hook."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

if __package__:
    from .evaluate_harness import base_url
else:
    from evaluate_harness import base_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace", type=Path, help="Grava stdout/stderr do agente para diagnóstico local")
    args = parser.parse_args()
    base = base_url(args.url)
    with tempfile.TemporaryDirectory(prefix="tensx-agent-smoke-") as temporary:
        root = Path(temporary)
        work = root / "workspace"
        work.mkdir()
        (work / "entrada.txt").write_text("17 e 25", encoding="utf-8")
        config = root / "config" / "tensx"
        config.mkdir(parents=True)
        mcp = root / "mcp.json"
        mcp.write_text('{"mcpServers":{}}', encoding="utf-8")
        hooks = [
            {"id": "guard", "name": "guard", "event": "pre_tool", "tool_pattern": "*", "enabled": True,
             "timeout_secs": 5, "command": 'case "$TENSX_HOOK_TOOL" in read_file|write_file|list_dir) exit 0;; *) exit 7;; esac'},
            {"id": "audit", "name": "audit", "event": "post_tool", "tool_pattern": "*", "enabled": True,
             "timeout_secs": 5, "command": 'printf "%s:%s\\n" "$TENSX_HOOK_EVENT" "$TENSX_HOOK_TOOL" >> "$TENSX_HOOK_CWD/events.txt"'},
            {"id": "stop", "name": "stop", "event": "on_stop", "tool_pattern": "*", "enabled": True,
             "timeout_secs": 5, "command": 'printf "%s:%s\\n" "$TENSX_HOOK_EVENT" "$TENSX_HOOK_TOOL" >> "$TENSX_HOOK_CWD/events.txt"'},
        ]
        (config / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
        env = {**os.environ, "XDG_CONFIG_HOME": str(root / "config"), "XDG_DATA_HOME": str(root / "data")}
        cmd = [str(args.binary.resolve()), "agent", "--url", base, "--model", args.model,
               "--cwd", str(work), "--mcp-config", str(mcp), "--approval", "workspace",
               "--max-steps", "6", "--max-tokens", "512", "--no-think", "--temperature", "0",
               "--prompt", "Leia entrada.txt com read_file. Some os dois números e grave apenas o resultado em saida.txt usando write_file. Verifique o arquivo com read_file e conclua. Não use outras ferramentas."]
        started = time.perf_counter()
        try:
            proc = subprocess.run(cmd, input="", text=True, capture_output=True, env=env, timeout=600)
            status = proc.returncode
            if args.trace:
                args.trace.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        except subprocess.TimeoutExpired:
            status = -1
        elapsed = time.perf_counter() - started
        events_path = work / "events.txt"
        events = events_path.read_text(encoding="utf-8").splitlines() if events_path.exists() else []
        output = work / "saida.txt"
        matches = output.is_file() and output.read_text(encoding="utf-8").strip() == "42"
        checks = {"processo": status == 0, "resultado": matches,
                  "leitura": events.count("post_tool:read_file") >= 2,
                  "escrita": "post_tool:write_file" in events,
                  "encerramento": "on_stop:" in events}
        report = {"schema": 1, "model": args.model, "passed": sum(checks.values()), "total": len(checks),
                  "checks": checks, "exit_code": status, "seconds": elapsed, "events": events}
        text = json.dumps(report, indent=2, ensure_ascii=False)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

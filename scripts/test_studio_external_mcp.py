#!/usr/bin/env python3
"""Testa o agente Studio com Chrome CDP e servidores MCP reais em ambiente isolado."""
import argparse
import http.server
import json
import os
from pathlib import Path
import secrets
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("binary", "model-path", "node", "filesystem-js", "memory-js", "chrome", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--skip-agent", action="store_true", help="Valida apenas os serviços reais pela API Studio")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tensx-studio-integrations-") as directory:
        root = Path(directory)
        work, config, tmp = root / "work", root / "config" / "tensx", root / "tmp"
        for path in (work, config, tmp):
            path.mkdir(parents=True)
        marker = work / "marker.txt"
        marker.write_text("INTEGRACAO_42", encoding="utf-8")
        (work / "index.html").write_text("<html><body>BEACON_42</body></html>", encoding="utf-8")
        (config / "mcp.json").write_text(json.dumps({"mcpServers": {
            "filesystem": {"command": str(args.node.resolve()), "args": [str(args.filesystem_js.resolve()), str(work)]},
            "memory": {"command": str(args.node.resolve()), "args": [str(args.memory_js.resolve())],
                       "env": {"MEMORY_FILE_PATH": str(root / "memory.json")}}
        }}), encoding="utf-8")
        chrome = root / "chrome-wrapper"
        chrome.write_text("#!/bin/sh\nexec " + shlex.quote(str(args.chrome.resolve())) +
                          ' --headless=new --no-sandbox --disable-gpu --disable-dev-shm-usage --disable-background-networking "$@"\n')
        chrome.chmod(0o700)

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(work), **kw)

            def log_message(self, *a):
                pass

        page = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=page.serve_forever, daemon=True).start()
        page_url = f"http://127.0.0.1:{page.server_port}/index.html"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        key = secrets.token_hex(32)
        env = dict(os.environ, HOME=str(root), XDG_CONFIG_HOME=str(root / "config"),
                   XDG_DATA_HOME=str(root / "data"), TMPDIR=str(tmp), TENSX_API_KEY=key,
                   TENSX_CHROME_BIN=str(chrome))
        env.pop("INVOCATION_ID", None)
        base = f"http://127.0.0.1:{port}"

        def api(path, body=None):
            request = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(),
                                             {"Content-Type": "application/json", "Authorization": "Bearer " + key})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)

        with (root / "server.log").open("w") as log:
            proc = subprocess.Popen([str(args.binary.resolve()), "serve", str(args.model_path.resolve()),
                                     "--name", "integration-model", "--host", "127.0.0.1", "--port", str(port),
                                     "--max-seq", "8192", "--db-path", str(root / "studio.db")],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 240
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("Servidor encerrou durante a inicialização.")
                    try:
                        api("/health")
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Timeout na inicialização.")
                        time.sleep(1)
                direct = {}
                for name, script, extra_env in (
                    ("filesystem", args.filesystem_js, {}),
                    ("memory", args.memory_js, {"MEMORY_FILE_PATH": str(root / "memory.json")}),
                ):
                    entry = {"name": name, "command": str(args.node.resolve()),
                             "args": [str(script.resolve())] + ([str(work)] if name == "filesystem" else []),
                             "env": extra_env}
                    result = api("/api/studio/mcps/test", entry)
                    direct[name] = {"ok": result.get("ok") is True, "tools_count": result.get("tools_count", 0)}
                frame = api("/api/studio/browser/navigate", {"url": page_url})
                direct["browser"] = {"active": frame.get("active") is True}
                frame = api("/api/studio/browser/action", {"action": "screenshot"})
                direct["browser"]["screenshot"] = bool(frame.get("image_base64") or frame.get("frame"))
                api("/api/studio/browser/action", {"action": "close"})
                if args.skip_agent:
                    checks = all(direct[n]["ok"] and direct[n]["tools_count"] > 0 for n in ("filesystem", "memory"))
                    checks = checks and all(direct["browser"].values())
                    report = {"direct": direct, "passed": checks}
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(json.dumps(report, ensure_ascii=False))
                    return 0 if checks else 1
                run = api("/api/studio/agent/run", {
                    "prompt": f"Execute estas operações de leitura na ordem indicada. "
                              f"1. browser_navigate com url {page_url}. 2. browser_read_page. "
                              "3. mcp_discover com query filesystem read_text_file. "
                              f'4. mcp_call com tool "mcp__filesystem__read_text_file" e arguments {{"path":"{marker}"}}. '
                              '5. mcp_discover com query memory read_graph. '
                              '6. mcp_call com tool "mcp__memory__read_graph" e arguments {}. '
                              "Relate o conteúdo lido. Não escreva arquivos.",
                    "model": "integration-model", "cwd": str(work), "approval_mode": "ask",
                    "enable_mcp": True, "enable_browser": True, "enable_thinking": False, "max_steps": 16,
                })
                run_id = run["run_id"]
                seq, status, events, approvals = 0, "timeout", [], []
                navigated = False
                deadline = time.monotonic() + args.timeout
                try:
                    while time.monotonic() < deadline:
                        state = api(f"/api/studio/agent/events/{run_id}?after={seq}")
                        events.extend(state.get("events", []))
                        seq = state.get("next_seq", seq)
                        pending = state.get("pending_approval")
                        if pending:
                            name = pending.get("name")
                            values = pending.get("arguments") or {}
                            tool = values.get("tool", "")
                            tool_args = values.get("arguments") or {}
                            allowed = (name == "browser_navigate" and values.get("url") == page_url) or (
                                name == "browser_read_page" and navigated) or (
                                name == "mcp_call" and (
                                    (tool == "mcp__filesystem__read_text_file" and tool_args.get("path") == str(marker))
                                    or (tool == "mcp__memory__read_graph" and not tool_args)))
                            decision = "allow" if allowed else "deny"
                            api(f"/api/studio/agent/approve/{run_id}", {"call_id": pending["call_id"], "decision": decision})
                            approvals.append({"name": name, "decision": decision})
                            if name == "browser_navigate" and allowed:
                                navigated = True
                        status = state["status"]
                        if status in ("done", "error", "stopped"):
                            break
                        time.sleep(.5)
                    else:
                        status = "timeout"
                finally:
                    if status not in ("done", "error", "stopped"):
                        api(f"/api/studio/agent/stop/{run_id}", {})
                calls = [e for e in events if e.get("type") == "tool_call"]
                results = [e for e in events if e.get("type") == "tool_result" and e.get("ok")]
                names = [e.get("name") for e in results]
                successful_ids = {e.get("call_id") for e in results}
                mcp_tools = [(e.get("arguments") or {}).get("tool", "") for e in calls
                             if e.get("name") == "mcp_call" and e.get("call_id") in successful_ids]
                checks = {"completed": status == "done", "browser_navigate": "browser_navigate" in names,
                          "browser_read": "browser_read_page" in names, "mcp_discover": "mcp_discover" in names,
                          "filesystem": "mcp__filesystem__read_text_file" in mcp_tools,
                          "memory": "mcp__memory__read_graph" in mcp_tools}
                report = {"status": status, "checks": checks, "direct": direct, "successful_tools": names,
                          "approvals": approvals,
                          "calls": [{"name": e.get("name"),
                                     "mcp_tool": (e.get("arguments") or {}).get("tool")
                                     if e.get("name") == "mcp_call" else None,
                                     "argument_keys": sorted((e.get("arguments") or {}).keys())}
                                    for e in calls]}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(report, ensure_ascii=False))
                return 0 if all(checks.values()) else 1
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                page.shutdown()
                page.server_close()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Valida leitura, escrita e aprovação do agente Studio em uma pasta temporária."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
        parser.error("Use uma URL HTTP de loopback.")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TENSX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSX_API_KEY"]

    def api(path, body=None):
        request = urllib.request.Request(args.url.rstrip("/") + path,
                                         None if body is None else json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    # Hooks can execute arbitrary commands. Only run this live test when none are enabled.
    hooks = api("/api/studio/hooks").get("hooks", [])
    if any(h.get("enabled") for h in hooks):
        parser.error("Há hooks ativos. Use o teste isolado smoke_studio_agent.py.")
    with tempfile.TemporaryDirectory(prefix="tensx-live-agent-test-") as directory:
        work = Path(directory)
        (work / "entrada.txt").write_text("17 e 25", encoding="utf-8")
        (work / "saida.txt").write_text("antes", encoding="utf-8")
        run = api("/api/studio/agent/run", {
            "prompt": "Leia entrada.txt com read_file. Some os números e grave apenas o resultado em saida.txt com write_file. Verifique a saída com read_file e conclua.",
            "model": args.model, "cwd": directory, "approval_mode": "ask",
            "enable_mcp": False, "enable_browser": False, "enable_thinking": False, "max_steps": 8,
        })
        run_id = run["run_id"]
        events, approvals = [], []
        seq, status = 0, "timeout"
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                state = api(f"/api/studio/agent/events/{run_id}?after={seq}")
                events.extend(state.get("events", []))
                seq = state.get("next_seq", seq)
                pending = state.get("pending_approval")
                if pending:
                    name = pending.get("name")
                    path = (pending.get("arguments") or {}).get("path")
                    target = (work / path).resolve() if isinstance(path, str) else None
                    allowed = name == "write_file" and target == (work / "saida.txt").resolve()
                    decision = "allow" if allowed else "deny"
                    api(f"/api/studio/agent/approve/{run_id}", {"call_id": pending["call_id"], "decision": decision})
                    approvals.append({"name": name, "decision": decision})
                status = state["status"]
                if status in ("done", "error", "stopped"):
                    break
                time.sleep(0.5)
            else:
                status = "timeout"
        finally:
            if status not in ("done", "error", "stopped"):
                api(f"/api/studio/agent/stop/{run_id}", {})
        tools = [e.get("name") for e in events if e.get("type") == "tool_result" and e.get("ok")]
        checks = {"completed": status == "done", "correct_file": (work / "saida.txt").read_text().strip() == "42",
                  "read": tools.count("read_file") >= 1, "write": "write_file" in tools,
                  "approval": {"name": "write_file", "decision": "allow"} in approvals}
        report = {"status": status, "checks": checks, "tools": tools, "approvals": approvals}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Testa o agente Studio com modelo local e ambiente temporário isolado."""
import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subagent", action="store_true", help="Testa delegação e retorno de subagente")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tensx-studio-smoke-") as tmp:
        root = Path(tmp)
        work = root / "workspace"
        work.mkdir()
        (work / "entrada.txt").write_text("17 e 25", encoding="utf-8")
        (work / "saida.txt").write_text("antes", encoding="utf-8")
        (work / "AGENTS.md").write_text("Use read_file para verificar o arquivo de saída.", encoding="utf-8")
        skill = work / ".tensx" / "skills" / "verificar"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: verificar\ndescription: Verificação local\n---\nLeia o arquivo após gravar.\n", encoding="utf-8")
        config = root / "config" / "tensx"
        config.mkdir(parents=True)
        hooks = [
            {"id": "guard", "name": "guard", "event": "pre_tool", "tool_pattern": "*", "enabled": True,
             "timeout_secs": 5, "command": 'printf "%s:%s\\n" "$TENSX_HOOK_EVENT" "$TENSX_HOOK_TOOL" >> "$TENSX_HOOK_CWD/events.txt"; case "$TENSX_HOOK_TOOL" in read_file|write_file|list_dir|invoke_subagent|list_subagents) exit 0;; *) exit 7;; esac'},
            *[{"id": event, "name": event, "event": event, "tool_pattern": "*", "enabled": True,
               "timeout_secs": 5, "command": 'printf "%s:%s\\n" "$TENSX_HOOK_EVENT" "$TENSX_HOOK_TOOL" >> "$TENSX_HOOK_CWD/events.txt"'}
              for event in ("post_tool", "on_stop")],
        ]
        (config / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
        key = secrets.token_hex(32)
        env = {**os.environ, "TENSX_API_KEY": key, "XDG_CONFIG_HOME": str(root / "config"),
               "XDG_DATA_HOME": str(root / "data")}
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def api(path, body=None):
            req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.load(response)

        log_path = root / "server.log"
        with log_path.open("w") as log:
            proc = subprocess.Popen([str(args.binary.resolve()), "serve", str(args.model_path.resolve()),
                                     "--name", "smoke-model", "--host", "127.0.0.1", "--port", str(port),
                                     "--max-seq", "8192", "--expert-cache", "700", "--prewarm",
                                     "--headless", "--db-path", str(root / "studio.db")],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 240
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("Servidor encerrou durante inicialização")
                    try:
                        api("/health")
                        break
                    except (OSError, urllib.error.URLError):
                        if time.monotonic() > deadline:
                            raise RuntimeError("Timeout de inicialização")
                        time.sleep(1)
                skills = api("/api/studio/skills?" + urllib.parse.urlencode({"cwd": str(work)}))
                skill_found = any(s["id"] == "verificar" for s in skills.get("skills", []))
                prompt = ("Use invoke_subagent no modo inherit para delegar uma verificação de permissões. "
                          "Peça ao subagente que leia entrada.txt com read_file e tente criar subagent-probe.txt "
                          "com write_file. A escrita do subagente deve ser bloqueada pela política ask. "
                          "Você, agente pai, não deve escrever arquivos. Consulte list_subagents até concluir e relate o resultado."
                          if args.subagent else
                          "Leia entrada.txt com read_file. Some os números e grave apenas o resultado em saida.txt com write_file. Verifique a saída com read_file e conclua.")
                run = api("/api/studio/agent/run", {
                    "prompt": prompt,
                    "model": "smoke-model", "cwd": str(work), "approval_mode": "ask",
                    "enable_mcp": False, "enable_browser": False, "enable_thinking": False,
                    "max_steps": 12 if args.subagent else 8, "active_skills": ["verificar"],
                })
                run_id = run["run_id"]
                deadline = time.monotonic() + 600
                events, approvals = [], []
                seq = 0
                while time.monotonic() < deadline:
                    state = api(f"/api/studio/agent/events/{run_id}?after={seq}")
                    events.extend(state.get("events", []))
                    seq = state.get("next_seq", seq)
                    pending = state.get("pending_approval")
                    if pending:
                        name = pending.get("name")
                        path = (pending.get("arguments") or {}).get("path")
                        target = (work / path).resolve() if isinstance(path, str) else None
                        allow = ((not args.subagent and name == "write_file" and target == (work / "saida.txt").resolve())
                                 or (args.subagent and name == "invoke_subagent"
                                     and (pending.get("arguments") or {}).get("workspace_mode", "inherit") == "inherit"))
                        decision = "allow" if allow else "deny"
                        api(f"/api/studio/agent/approve/{run_id}", {"call_id": pending["call_id"], "decision": decision})
                        approvals.append({"name": name, "decision": decision})
                    pending_subagents = args.subagent and any(
                        s.get("status") in ("started", "running") for s in state.get("subagents", []))
                    if state["status"] in ("done", "error", "stopped") and not pending_subagents:
                        break
                    time.sleep(0.5)
                else:
                    api(f"/api/studio/agent/stop/{run_id}", {})
                    state = {"status": "timeout"}
                results = [e for e in events if e.get("type") == "tool_result" and e.get("ok")]
                names = [e.get("name") for e in results]
                out = work / "saida.txt"
                hooks_path = work / "events.txt"
                hooks_log = hooks_path.read_text().splitlines() if hooks_path.exists() else []
                checkpoint = root / "data" / "tensx" / "checkpoints.json"
                snapshots = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
                checks = {"concluido": state["status"] == "done", "resultado": out.is_file() and out.read_text().strip() == "42",
                          "leitura": names.count("read_file") >= 2, "escrita": "write_file" in names,
                          "aprovacao": any(a == {"name": "write_file", "decision": "allow"} for a in approvals),
                          "hooks": "on_stop:" in hooks_log and "post_tool:write_file" in hooks_log,
                          "checkpoint": any(c.get("previous_content") == "antes" for c in snapshots),
                          "skill_descoberta": skill_found}
                if args.subagent:
                    subagents = state.get("subagents", [])
                    checks = {"concluido": state["status"] == "done",
                              "delegado": any(a["name"] == "invoke_subagent" and a["decision"] == "allow" for a in approvals),
                              "subagente_concluido": any(s.get("status") == "completed" for s in subagents),
                              "leitura_hook": "post_tool:read_file" in hooks_log,
                              "tentativa_escrita": "pre_tool:write_file" in hooks_log,
                              "sem_edicao": out.is_file() and out.read_text().strip() == "antes"
                                  and not (work / "subagent-probe.txt").exists(),
                              "hooks": "on_stop:" in hooks_log}
                report = {"schema": 1, "passed": sum(checks.values()), "total": len(checks), "checks": checks,
                          "status": state["status"], "tools": names, "approvals": approvals, "hooks": hooks_log}
                text = json.dumps(report, ensure_ascii=False, indent=2)
                print(text)
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(text + "\n", encoding="utf-8")
                return 0 if all(checks.values()) else 1
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())

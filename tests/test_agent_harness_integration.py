"""Integra o binário real com um modelo HTTP determinístico e um servidor MCP stdio."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BINARY = os.environ.get("TENSX_TEST_BINARY")
FIXTURE = Path(__file__).parent / "fixtures" / "mcp_echo.py"


class ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/page":
            body = b"<!doctype html><title>Fixture</title><p>MARCADOR_BROWSER_42</p>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps({"active_model": "fixture", "available_models": ["fixture"]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        index = len(self.server.requests)
        self.server.requests.append(payload)
        turns = self.server.turns
        turn = turns[index] if index < len(turns) else {"content": "Concluído."}
        if "tool" in turn:
            name, arguments = turn["tool"]
            delta = {"tool_calls": [{"index": 0, "id": "call_" + str(index), "type": "function",
                                     "function": {"name": name, "arguments": arguments if isinstance(arguments, str)
                                                  else json.dumps(arguments)}}]}
        elif "reasoning" in turn:
            delta = {"reasoning_content": turn["reasoning"]}
        else:
            delta = {"content": turn.get("content", "Concluído.")}
        event = json.dumps({"choices": [{"index": 0, "delta": delta,
                                         "finish_reason": turn.get("finish_reason")}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(("data: " + event + "\n\ndata: [DONE]\n\n").encode())


@unittest.skipUnless(BINARY and os.name == "posix", "Defina TENSX_TEST_BINARY para testar o binário local")
class AgentIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.work = self.root / "workspace"
        self.work.mkdir()
        self.config = self.root / "config"
        (self.config / "tensx").mkdir(parents=True)
        self.mcp = self.root / "mcp.json"
        self.mcp.write_text('{"mcpServers":{}}')
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
        self.server.requests = []
        self.server.turns = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def run_agent(self, turns, approval="workspace", stdin="", steps=5, browser=False, thinking=False):
        self.server.turns = turns
        env = {**os.environ, "XDG_CONFIG_HOME": str(self.config), "XDG_DATA_HOME": str(self.root / "data")}
        env.pop("TENSX_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
        if browser:
            tmp = self.root / "browser-tmp"
            tmp.mkdir()
            wrapper = self.root / "chrome-headless"
            wrapper.write_text('#!/bin/sh\nexec "$TENSX_TEST_CHROME" --headless=new --disable-gpu "$@"\n')
            wrapper.chmod(0o755)
            env.update({"TMPDIR": str(tmp), "TENSX_CHROME_BIN": str(wrapper)})
        command = [BINARY, "agent", "--url", f"http://127.0.0.1:{self.server.server_port}",
                               "--model", "fixture", "--cwd", str(self.work), "--mcp-config", str(self.mcp),
                               "--approval", approval, "--max-steps", str(steps), "--max-tokens", "128",
                               "--prompt", "Leia entrada.txt e escreva o resultado em saida.txt."]
        if browser:
            command.append("--browser")
        if thinking:
            command.append("--think")
        return subprocess.run(command,
                              input=stdin, capture_output=True, text=True, env=env, timeout=45)

    def test_resume_keeps_tool_results_without_replaying(self):
        p = self.run_agent([{"tool": ("write_file", {"path": "saida.txt", "content": "42"})}], steps=1)
        self.assertNotEqual(p.returncode, 0)
        journals = list((self.root / "data" / "tensx" / "agent-sessions").glob("*.json"))
        self.assertEqual(len(journals), 1)
        self.server.requests.clear()
        self.server.turns = [{"content": "Concluído."}]
        env = {**os.environ, "XDG_CONFIG_HOME": str(self.config), "XDG_DATA_HOME": str(self.root / "data")}
        p = subprocess.run([BINARY, "agent", "--url", f"http://127.0.0.1:{self.server.server_port}",
                            "--cwd", str(self.work), "--mcp-config", str(self.mcp),
                            "--resume", str(journals[0])],
                           capture_output=True, text=True, env=env, timeout=45)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((self.work / "saida.txt").read_text(), "42")
        self.assertEqual(len(self.server.requests), 1)
        self.assertTrue(any(m["role"] == "tool" for m in self.server.requests[0]["messages"]))

    def test_programmatic_batch_reads_in_order(self):
        (self.work / "a.txt").write_text("alpha")
        (self.work / "b.txt").write_text("beta")
        code = ("const r = batch([{name:'read_file',args:{path:'b.txt'}},"
                "{name:'read_file',args:{path:'a.txt'}}]); "
                "return r.map(x => x.output);")
        p = self.run_agent([{"tool": ("execute_program", {"code": code})},
                            {"content": "Concluído."}], approval="ask")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        output = self.server.requests[1]["messages"][-1]["content"]
        self.assertLess(output.index("beta"), output.index("alpha"))

    def test_programmatic_tools_use_normal_permissions(self):
        (self.work / "entrada.txt").write_text("42")
        code = ("const r = tool('read_file',{path:'entrada.txt'}); "
                "const w = tool('write_file',{path:'saida.txt',content:'alterado'}); "
                "return {read:r.ok,write:w.ok};")
        p = self.run_agent([{"tool": ("execute_program", {"code": code})},
                            {"content": "Concluído."}], approval="ask", stdin="n\n")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertFalse((self.work / "saida.txt").exists())
        self.assertEqual(len(self.server.requests), 2)
        output = self.server.requests[1]["messages"][-1]["content"]
        self.assertIn('"read":true', output)
        self.assertIn('"write":false', output)

    def test_programmatic_write_and_patch(self):
        (self.work / "entrada.txt").write_text("old\n")
        patch = ("diff --git a/entrada.txt b/entrada.txt\n--- a/entrada.txt\n"
                 "+++ b/entrada.txt\n@@ -1 +1 @@\n-old\n+new\n")
        code = "return tool('apply_patch'," + json.dumps({"patch": patch}) + ").ok;"
        p = self.run_agent([{"tool": ("execute_program", {"code": code})},
                            {"content": "Concluído."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((self.work / "entrada.txt").read_text(), "new\n")

    def test_read_write_and_lifecycle_hooks(self):
        (self.work / "entrada.txt").write_text("42")
        (self.work / "saida.txt").write_text("antes")
        (self.work / "AGENTS.md").write_text("Regra de teste do projeto: use o marcador PROJETO_42.")
        hooks = []
        for event in ("pre_tool", "post_tool", "on_stop"):
            hooks.append({"id": event, "name": event, "event": event, "tool_pattern": "*",
                          "command": 'printf "%s\\n" "$TENSX_HOOK_EVENT" >> "$TENSX_HOOK_CWD/events.txt"',
                          "enabled": True, "timeout_secs": 5})
        (self.config / "tensx" / "hooks.json").write_text(json.dumps(hooks))
        p = self.run_agent([{"tool": ("read_file", {"path": "entrada.txt"})},
                            {"tool": ("write_file", {"path": "saida.txt", "content": "42"})},
                            {"content": "Concluído."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual((self.work / "saida.txt").read_text(), "42")
        checkpoints = json.loads((self.root / "data" / "tensx" / "checkpoints.json").read_text())
        self.assertTrue(any(c["previous_content"] == "antes" and c["tool_name"] == "write_file"
                            for c in checkpoints))
        self.assertEqual((self.work / "events.txt").read_text().splitlines(),
                         ["pre_tool", "post_tool", "pre_tool", "post_tool",
                          "pre_tool", "post_tool", "on_stop"])
        self.assertEqual(len(self.server.requests), 3)
        self.assertIn("PROJETO_42", self.server.requests[0]["messages"][0]["content"])
        self.assertTrue(any(m["role"] == "tool" and "42" in m["content"]
                            for m in self.server.requests[1]["messages"]))

    def test_denied_write_and_blocking_hook(self):
        p = self.run_agent([{"tool": ("write_file", {"path": "saida.txt", "content": "x"})},
                            {"content": "Negado."}], approval="ask", stdin="n\n")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertFalse((self.work / "saida.txt").exists())
        self.assertIn("negada", self.server.requests[1]["messages"][-1]["content"])
        self.server.requests.clear()
        hook = {"id": "block", "name": "block", "event": "pre_tool", "tool_pattern": "write_file",
                "command": "exit 7", "enabled": True, "timeout_secs": 5}
        (self.config / "tensx" / "hooks.json").write_text(json.dumps([hook]))
        p = self.run_agent([{"tool": ("write_file", {"path": "saida.txt", "content": "x"})},
                            {"content": "Bloqueado."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertFalse((self.work / "saida.txt").exists())
        self.assertIn("bloqueada", self.server.requests[1]["messages"][-1]["content"])

    def test_invalid_arguments_and_step_limit(self):
        p = self.run_agent([{"tool": ("write_file", "{broken")}, {"content": "Corrigido."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("interpretar", self.server.requests[1]["messages"][-1]["content"])
        self.server.requests.clear()
        p = self.run_agent([{"tool": ("list_dir", {"path": "."})}], steps=1)
        self.assertNotEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(len(self.server.requests), 1)
        self.assertIn("Limite", p.stdout)

    def test_thinking_limit_reports_actionable_error(self):
        p = self.run_agent([{"reasoning": "Analisando", "finish_reason": "length"}], thinking=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--max-tokens", p.stderr)

    def test_mcp_discovery_approval_and_result(self):
        self.mcp.write_text(json.dumps({"mcpServers": {"fixture": {"command": sys.executable,
                                                                  "args": [str(FIXTURE.resolve())]}}}))
        p = self.run_agent([{"tool": ("mcp__fixture__echo", {"text": "retorno-42"})},
                            {"content": "Concluído."}], stdin="s\n")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        schemas = self.server.requests[0]["tools"]
        self.assertTrue(any(t["function"]["name"] == "mcp__fixture__echo" for t in schemas))
        self.assertIn("retorno-42", self.server.requests[1]["messages"][-1]["content"])

    def test_mcp_invalid_schema_arguments_can_be_corrected(self):
        self.mcp.write_text(json.dumps({"mcpServers": {"fixture": {"command": sys.executable,
                                                                  "args": [str(FIXTURE.resolve())]}}}))
        p = self.run_agent([{"tool": ("mcp__fixture__echo", {"text": 42})},
                            {"tool": ("mcp__fixture__echo", {"text": "corrigido-42"})},
                            {"content": "Concluído."}], approval="full")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("Argumentos inválidos", self.server.requests[1]["messages"][-1]["content"])
        self.assertIn("corrigido-42", self.server.requests[2]["messages"][-1]["content"])

    def test_contradictory_tool_summary_is_corrected_without_reexecution(self):
        (self.work / "entrada.txt").write_text("valor-42")
        p = self.run_agent([{"tool": ("read_file", {"path": "entrada.txt"})},
                            {"content": "Não foi possível ler o arquivo."},
                            {"content": "O arquivo contém valor-42."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertNotIn("tools", self.server.requests[2])
        self.assertIn("valor-42", self.server.requests[2]["messages"][-1]["content"])

    def test_repeated_contradiction_shows_verified_results(self):
        (self.work / "entrada.txt").write_text("valor-42")
        p = self.run_agent([{"tool": ("read_file", {"path": "entrada.txt"})},
                            {"content": "Não foi possível ler o arquivo."},
                            {"content": "Não foi possível ler o arquivo."}])
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("Resultados verificados das ferramentas", p.stdout)
        self.assertIn("valor-42", p.stdout)
        self.assertEqual(len(self.server.requests), 3)

    def test_disabled_browser_cannot_be_started_by_model(self):
        marker = self.root / "browser-started"
        chrome = self.root / "fake-chrome"
        chrome.write_text('#!/bin/sh\nprintf started > "$TENSX_TEST_BROWSER_MARKER"\nexit 1\n')
        chrome.chmod(0o755)
        with patch.dict(os.environ, {"TENSX_CHROME_BIN": str(chrome),
                                     "TENSX_TEST_BROWSER_MARKER": str(marker)}):
            p = self.run_agent([{"tool": ("browser_navigate", {"url": "http://127.0.0.1/"})},
                                {"content": "Navegador desativado."}], approval="full")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertFalse(marker.exists())
        self.assertIn("desativado", self.server.requests[1]["messages"][-1]["content"])

    @unittest.skipUnless(os.environ.get("TENSX_TEST_CHROME"), "Defina TENSX_TEST_CHROME para validar CDP real")
    def test_browser_cdp_local(self):
        url = f"http://127.0.0.1:{self.server.server_port}/page"
        p = self.run_agent([{"tool": ("browser_navigate", {"url": url})},
                            {"tool": ("browser_read_page", {})},
                            {"tool": ("browser_screenshot", {})},
                            {"content": "Concluído."}], stdin="s\ns\ns\n", browser=True)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("MARCADOR_BROWSER_42", str(self.server.requests[2]["messages"][-1]["content"]))
        self.assertIn("image_url", str(self.server.requests[3]["messages"][-1]["content"]))


if __name__ == "__main__":
    unittest.main()

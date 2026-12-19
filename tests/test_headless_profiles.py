"""Isolated profile, service, MCP and API smoke tests. No GPU/model required.

Set TENSX_TEST_HEADLESS and TENSX_TEST_STUDIO to binaries built from this revision.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import os
from pathlib import Path
import select
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HEADLESS = os.environ.get("TENSX_TEST_HEADLESS")
STUDIO = os.environ.get("TENSX_TEST_STUDIO")


@unittest.skipUnless(HEADLESS and STUDIO, "set TENSX_TEST_HEADLESS and TENSX_TEST_STUDIO")
class Profiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tensx-profile-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prefix = self.root / "prefix"
        self.env = os.environ.copy()
        self.env.update(HOME=str(self.root), XDG_CONFIG_HOME=str(self.root / "config"),
                        XDG_DATA_HOME=str(self.root / "data"))
        self.env.pop("TENSX_HOME", None)
        self.env.pop("TENSX_API_KEY", None)

    def run_cmd(self, *args, input=None, env=None, ok=True):
        p = subprocess.run([str(x) for x in args], input=input, text=True,
                           capture_output=True, env=env or self.env, timeout=45)
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        return p

    def install(self, profile, binary, *extra):
        return self.run_cmd(ROOT / "install.sh", "--prefix", self.prefix,
                            "--profile", profile, "--binary", binary, *extra)

    @property
    def cli(self):
        return self.prefix / "bin/tensx"

    def test_install_component_and_rollback(self):
        self.install("headless", HEADLESS)
        self.assertFalse(json.loads(self.run_cmd(self.cli, "doctor", "--json").stdout)["studio"]["available"])
        self.assertNotEqual(self.run_cmd(self.cli, "component", "install", "studio", ok=False).returncode, 0)
        asset = self.root / "studio.html"
        meta = json.loads(self.run_cmd(STUDIO, "component", "export", "studio", "--output", asset).stdout)
        self.run_cmd(self.cli, "component", "install", "studio", "--source", asset, "--sha256", meta["sha256"])
        self.assertTrue(json.loads(self.run_cmd(self.cli, "doctor").stdout)["studio"]["available"])
        self.run_cmd(self.cli, "component", "remove", "studio")
        self.assertFalse(json.loads(self.run_cmd(self.cli, "doctor").stdout)["studio"]["available"])
        self.install("studio", STUDIO)
        self.assertTrue(json.loads(self.run_cmd(self.cli, "doctor").stdout)["studio"]["available"])
        self.run_cmd(ROOT / "install.sh", "--prefix", self.prefix, "--rollback")
        state = json.loads(self.run_cmd(self.cli, "doctor").stdout)["studio"]
        self.assertFalse(state["bundled"])
        self.assertFalse(state["available"])
        self.run_cmd(ROOT / "install.sh", "--prefix", self.prefix, "--rollback")
        self.assertTrue(json.loads(self.run_cmd(self.cli, "doctor").stdout)["studio"]["available"])

    def test_service_api_mcp_and_restart(self):
        self.install("headless", HEADLESS)
        models = self.root / "models"
        models.mkdir()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        key = "test-only-" + "x" * 32
        cfg = {"models_dir": str(models), "port": port, "max_seq": 128,
               "api_key": key, "headless": False}
        self.run_cmd(self.cli, "service", "configure", "--file", "-", input=json.dumps(cfg))
        shown = self.run_cmd(self.cli, "service", "show").stdout
        self.assertNotIn(key, shown)
        env = self.env.copy()
        env["TENSX_API_KEY"] = key
        base = f"http://127.0.0.1:{port}"

        def fetch(path, auth=True, html=False):
            headers = {"Accept": "text/html"} if html else {}
            if auth:
                headers["Authorization"] = "Bearer " + key
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers), timeout=2) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, e.read()

        def start():
            p = subprocess.Popen([str(self.cli), "service", "run"], env=self.env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(100):
                if p.poll() is not None:
                    self.fail("server exited: " + self.run_cmd(self.cli, "service", "logs").stdout)
                try:
                    if fetch("/health", False)[0] == 200:
                        return p
                except OSError:
                    pass
                time.sleep(.1)
            p.terminate()
            self.fail("server did not start")

        def stop(p):
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

        proc = start()
        try:
            self.assertEqual(fetch("/", html=True)[0], 404)
            self.assertEqual(fetch("/api/tags", False)[0], 401)
            self.assertEqual(fetch("/api/tags")[0], 200)
            self.assertEqual(fetch("/v1/models")[0], 200)
            login = urllib.request.Request(base + "/api/studio/auth/login",
                data=json.dumps({"key": key}).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(login, timeout=3) as response:
                cookie = response.headers["Set-Cookie"].split(";")[0]
                self.assertIn("HttpOnly", response.headers["Set-Cookie"])
            with urllib.request.urlopen(urllib.request.Request(base + "/api/studio/stats",
                    headers={"Cookie": cookie}), timeout=3) as response:
                self.assertEqual(response.status, 200)
            logout = urllib.request.Request(base + "/api/studio/auth/logout", data=b"{}",
                headers={"Cookie": cookie, "Content-Type": "application/json"})
            with urllib.request.urlopen(logout, timeout=3) as response:
                self.assertEqual(response.status, 200)
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                urllib.request.urlopen(urllib.request.Request(base + "/api/studio/stats",
                    headers={"Cookie": cookie}), timeout=3)
            rejected.exception.close()
            self.assertEqual(rejected.exception.code, 401)
            result = self.run_cmd(self.cli, "admin", "call", "ollama_tags", "--url", base, env=env)
            self.assertEqual(json.loads(result.stdout), json.loads(fetch("/api/tags")[1]))
            pty = json.loads(self.run_cmd(self.cli, "admin", "call", "pty_create", "--url", base,
                "--input", json.dumps({"body": {"cwd": str(self.root)}}), env=env).stdout)
            terminal = subprocess.Popen([str(self.cli), "admin", "terminal", pty["id"], "--url", base],
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                terminal.stdin.write(b"printf 'TENSX_PTY_%s\\n' OK\n")
                terminal.stdin.flush()
                output = b""
                deadline = time.monotonic() + 12
                while b"TENSX_PTY_OK" not in output and time.monotonic() < deadline:
                    ready, _, _ = select.select([terminal.stdout], [], [], .5)
                    if ready:
                        chunk = os.read(terminal.stdout.fileno(), 4096)
                        if not chunk: break
                        output += chunk
                self.assertIn(b"TENSX_PTY_OK", output)
                terminal.stdin.write(b"\x1d")
                terminal.stdin.flush()
                terminal.wait(timeout=5)
            finally:
                if terminal.poll() is None: terminal.kill()
                terminal.communicate()
                self.run_cmd(self.cli, "admin", "call", "pty_kill", "--url", base,
                    "--input", json.dumps({"path": {"id": pty["id"]}}), env=env)
            messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "health"}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "delete_model"}},
            ]
            p = self.run_cmd(self.cli, "mcp", "serve", "--url", base, input="\n".join(map(json.dumps, messages)) + "\n", env=env)
            replies = [json.loads(line) for line in p.stdout.splitlines()]
            self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
            self.assertIn("content", replies[2]["result"])
            self.assertEqual(replies[3]["error"]["code"], -32602)
            asset = self.root / "studio.html"
            self.run_cmd(STUDIO, "component", "export", "studio", "--output", asset)
            self.run_cmd(self.cli, "component", "install", "studio", "--source", asset)
            status, body = fetch("/", html=True)
            self.assertEqual(status, 200)
            self.assertIn(b"TensX Studio", body)
            self.run_cmd(self.cli, "component", "remove", "studio")
            self.assertEqual(fetch("/", html=True)[0], 404)
            self.assertEqual(fetch("/api/tags")[0], 200)
        finally:
            stop(proc)
        proc = start()
        try:
            self.assertEqual(fetch("/api/tags")[0], 200)
        finally:
            stop(proc)

    def test_streaming_cli_and_explicit_mcp_tools(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                self.wfile.write(b'{"message":{"content":"Oi"},"done":false}\n')
                self.wfile.flush()
                self.wfile.write(b'{"message":{"content":"!"},"done":true}\n')

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            body = {"messages": [{"role": "user", "content": "Olá"}], "stream": True}
            result = self.run_cmd(HEADLESS, "admin", "call", "ollama_chat", "--url", base,
                                  "--input", "-", input=json.dumps({"body": body}))
            self.assertEqual(len(result.stdout.splitlines()), 2)
            messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                 "params": {"name": "ollama_chat", "arguments": {"body": body}}},
            ]
            result = self.run_cmd(HEADLESS, "mcp", "serve", "--url", base, "--no-default-tools",
                "--allow", "ollama_chat", input="\n".join(map(json.dumps, messages)) + "\n")
            replies = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(replies[0]["result"]["tools"][0]["name"], "ollama_chat")
            self.assertFalse(replies[1]["result"].get("isError", False))
            self.assertEqual(received, [("/api/chat", body), ("/api/chat", body)])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    @unittest.skipUnless(os.name == "posix", "systemd mock is Linux-only")
    def test_service_lifecycle_commands(self):
        self.install("headless", HEADLESS)
        self.run_cmd(self.cli, "service", "configure", "--file", "-", input="{}")
        fake = self.root / "fake"
        fake.mkdir()
        systemctl = fake / "systemctl"
        systemctl.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$TENSX_TEST_CALLS"\n')
        systemctl.chmod(0o755)
        env = self.env.copy()
        env.update(PATH=str(fake) + os.pathsep + env["PATH"], TENSX_TEST_CALLS=str(self.root / "calls"))
        for action in ("install", "enable", "start", "restart", "stop", "disable", "uninstall"):
            self.run_cmd(self.cli, "service", action, env=env)
        calls = (self.root / "calls").read_text()
        self.assertIn("--user daemon-reload", calls)
        self.assertIn("--user restart tensx-headless.service", calls)
        self.assertFalse((self.root / "config/systemd/user/tensx-headless.service").exists())


if __name__ == "__main__":
    unittest.main()

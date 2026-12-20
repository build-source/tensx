"""Contratos de CLI, HTTP e MCP em servidor descartável, sem modelos ou GPU.

Defina TENSX_TEST_BIN para testar um executável específico.
"""
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request


class CliMcpContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = os.environ.get("TENSX_TEST_BIN") or shutil.which("tensx")
        if not cls.binary:
            raise unittest.SkipTest("Executável TensX não encontrado")
        cls.temp = tempfile.TemporaryDirectory(prefix="tensx-contract-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        (root / "models").mkdir()
        cls.key = secrets.token_hex(32)
        cls.env = dict(os.environ, HOME=str(root), TENSX_HOME=str(root / "data"),
                       XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "xdg"),
                       XDG_CACHE_HOME=str(root / "cache"), TENSX_API_KEY=cls.key)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cls.url = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen(
            [cls.binary, "serve", "--models-dir", str(root / "models"), "--port", str(port),
             "--db-path", str(root / "studio.db")], env=cls.env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cls.addClassCleanup(cls.stop_server)
        for _ in range(100):
            if cls.proc.poll() is not None:
                raise RuntimeError("Servidor isolado encerrou antes de iniciar")
            try:
                with urllib.request.urlopen(cls.url + "/health", timeout=1):
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("Servidor isolado não iniciou")

    @classmethod
    def stop_server(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait()

    def cli(self, *args, stdin=None, env=None):
        return subprocess.run([self.binary, *args], input=stdin, text=True,
                              capture_output=True, timeout=20, env=env or self.env)

    def http(self, path, headers=None):
        req = urllib.request.Request(self.url + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read()

    def test_auth_and_public_health(self):
        self.assertEqual(self.http("/health")[0], 200)
        self.assertEqual(self.http("/v1/models")[0], 401)
        self.assertEqual(self.http("/v1/models", {"Authorization": "Bearer " + self.key})[0], 200)
        self.assertEqual(self.http("/api/tags", {"X-API-Key": self.key})[0], 200)
        self.assertEqual(self.http("/api/studio/stats", {"Origin": "https://example.invalid"})[0], 403)

    def test_admin_and_descriptions(self):
        for args in [("admin", "describe", "health"), ("architectures", "--json"),
                     ("doctor", "--json"), ("admin", "call", "health", "--url", self.url)]:
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            json.loads(result.stdout)
        self.assertNotEqual(self.cli("admin", "describe", "unknown_operation").returncode, 0)

    def test_inference_without_model_reports_error(self):
        def post(path, body):
            req = urllib.request.Request(
                self.url + path, data=json.dumps(body).encode(),
                headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as exc:
                with exc:
                    return exc.code, exc.read()

        status, raw = post("/v1/chat/completions", {"model": "missing", "messages": [
            {"role": "user", "content": "oi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")
        status, raw = post("/api/generate", {"model": "missing", "prompt": "oi"})
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(raw))
        status, raw = post("/api/chat", {"model": "missing", "messages": []})
        self.assertEqual(status, 200)
        self.assertTrue(any("error" in json.loads(line) for line in raw.splitlines()))

    def test_mcp_discovery_call_and_denial(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "health"}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "unknown_operation"}},
        ]
        result = self.cli("mcp", "serve", "--url", self.url,
                          stdin="".join(json.dumps(m) + "\n" for m in messages))
        self.assertEqual(result.returncode, 0, result.stderr)
        replies = {m["id"]: m for m in map(json.loads, result.stdout.splitlines())}
        self.assertEqual(replies[1]["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("health", {t["name"] for t in replies[2]["result"]["tools"]})
        self.assertFalse(replies[3]["result"].get("isError", False))
        self.assertEqual(replies[4]["error"]["code"], -32602)


if __name__ == "__main__":
    unittest.main()

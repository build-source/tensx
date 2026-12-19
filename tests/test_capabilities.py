"""Offline capability discovery and reference consistency."""
import json
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = os.environ.get("TENSX_TEST_STUDIO") or os.environ.get("TENSX_TEST_BINARY")


@unittest.skipUnless(BINARY, "set TENSX_TEST_BINARY or TENSX_TEST_STUDIO")
class Capabilities(unittest.TestCase):
    def run_cli(self, *args, input=None, ok=True):
        result = subprocess.run([BINARY, *args], input=input, text=True, capture_output=True, timeout=15)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_offline_discovery(self):
        data = json.loads(self.run_cli("capabilities", "--json").stdout)
        cli = {c["name"] for c in data["cli"]["commands"]}
        self.assertTrue({"serve", "agent", "admin", "service", "mcp"} <= cli)
        ops = data["administration"]["operations"]
        listed = json.loads(self.run_cli("admin", "list").stdout)
        self.assertEqual(set(ops), {o["name"] for o in listed})
        desc = json.loads(self.run_cli("admin", "describe", "web_search").stdout)
        self.assertEqual(desc["inputSchema"]["properties"]["body"]["required"], ["query"])
        self.assertEqual(desc["path"], "/api/studio/web/search")
        self.assertNotEqual(self.run_cli("admin", "describe", "missing", ok=False).returncode, 0)
        spec = json.loads(self.run_cli("admin", "openapi").stdout)
        self.assertEqual(spec["openapi"], "3.1.0")
        ids = {op["operationId"] for methods in spec["paths"].values() for op in methods.values()}
        self.assertEqual(ids, set(ops))
        self.assertIn("post", spec["paths"]["/api/studio/web/search"])

    def test_mcp_publishes_same_schema(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        ]
        result = self.run_cli("mcp", "serve", "--no-default-tools", "--allow", "web_search",
                              input="\n".join(map(json.dumps, messages)) + "\n")
        tool = json.loads(result.stdout)["result"]["tools"][0]
        desc = json.loads(self.run_cli("admin", "describe", "web_search").stdout)
        self.assertEqual(tool["inputSchema"], desc["inputSchema"])

    def test_non_loopback_requires_key(self):
        env = os.environ.copy()
        env.pop("TENSX_API_KEY", None)
        result = subprocess.run([BINARY, "serve", "--host", "0.0.0.0"], env=env,
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TENSX_API_KEY", result.stderr)

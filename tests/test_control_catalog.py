"""Verify that the CLI catalog covers every Studio HTTP route."""
from pathlib import Path
import re
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/crates/tensx-cli/src"


class Catalog(unittest.TestCase):
    def test_all_studio_routes_are_available_to_cli(self):
        server = (SRC / "server.rs").read_text()
        router = server[server.index("fn build_app_router("):]
        router = router[:router.index("#[cfg(test)]")]
        expected = set()
        for match in re.finditer(r'\.route\(\s*"([^"]+)"\s*,(.*?)(?=\n\s*\.route\(|\n\s*\.layer\(|\Z)', router, re.S):
            path, handlers = match.groups()
            if not path.startswith("/api/studio/") or path.endswith("/ws"):
                continue
            for method, _ in re.findall(r'\b(get|post|put|patch|delete)\((\w+)\)', handlers):
                expected.add((method.upper(), path))
        expected.update({("POST", "/api/studio/auth/login"), ("POST", "/api/studio/auth/logout")})
        catalog = (SRC / "control_operations.rs").read_text()
        actual = {(method, path) for _, method, path in re.findall(
            r'\(\s*"([^"]+)",\s*"([A-Z]+)",\s*"([^"]+)",?\s*\)', catalog)}
        self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()

"""Verify that the CLI catalog covers administrative Studio HTTP routes."""
from pathlib import Path
import re
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/crates/tensx-cli/src"


class Catalog(unittest.TestCase):
    def test_administrative_studio_routes_are_available_to_cli(self):
        server = (SRC / "server.rs").read_text()
        router = server[server.index("fn build_app_router("):]
        router = router[:router.index("#[cfg(test)]")]
        expected = set()
        for match in re.finditer(r'\.route\(\s*"([^"]+)"\s*,(.*?)(?=\n\s*\.route\(|\n\s*\.layer\(|\Z)', router, re.S):
            path, handlers = match.groups()
            if not path.startswith("/api/studio/") or path.endswith("/ws"):
                continue
            # This sensor requires a direct, same-origin browser request.
            # It is intentionally unavailable through the remote-capable CLI.
            if path == "/api/studio/location/system":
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

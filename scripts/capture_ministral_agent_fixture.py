#!/usr/bin/env python3
"""Captura pedidos sintéticos do teste de agente em um servidor local."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import urllib.error
import urllib.request

if __package__:
    from .evaluate_harness import NoRedirect, base_url
else:
    from evaluate_harness import NoRedirect, base_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Servidor TensX local de teste")
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Diretório novo e privado")
    args = parser.parse_args()
    upstream = base_url(args.url)
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    token = secrets.token_hex(32)
    opener = urllib.request.build_opener(NoRedirect())
    count = 0

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def forward(self, body=None):
            expected = "Bearer " + token
            if not hmac.compare_digest(self.headers.get("Authorization", ""), expected):
                self.send_error(401)
                return
            if self.path != ("/health" if body is None else "/v1/chat/completions"):
                self.send_error(404)
                return
            nonlocal count
            if body is not None:
                count += 1
                (args.output_dir / f"request-{count:03d}.json").write_bytes(body)
            # A credencial do servidor é lida do ambiente e nunca gravada na fixture.
            req = urllib.request.Request(upstream + self.path, body)
            if body is not None:
                req.add_header("Content-Type", "application/json")
            if os.getenv("TENSX_API_KEY"):
                req.add_header("Authorization", "Bearer " + os.environ["TENSX_API_KEY"])
            try:
                response = opener.open(req, timeout=300)
            except urllib.error.HTTPError as error:
                response = error
            except OSError:
                self.send_error(502)
                return
            with response:
                data = response.read()
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_GET(self):
            self.forward()

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400)
                return
            if not 0 < length <= 2 * 1024 * 1024:
                self.send_error(413)
                return
            self.forward(self.rfile.read(length))

    server = HTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        script = Path(__file__).with_name("smoke_agent_harness.py")
        command = [sys.executable, str(script), "--url", f"http://127.0.0.1:{server.server_port}",
                   "--model", args.model, "--binary", str(args.binary.resolve()),
                   "--output", str(args.output_dir / "result.json")]
        return subprocess.run(command, env={**os.environ, "TENSX_API_KEY": token}, check=False).returncode
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    raise SystemExit(main())

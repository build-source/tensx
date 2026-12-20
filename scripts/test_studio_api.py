#!/usr/bin/env python3
"""Executa o smoke da API do Studio em servidor temporário isolado."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    binary = os.environ.get("TENSX_BINARY")
    if not binary or not Path(binary).is_file():
        print("Defina TENSX_BINARY com o caminho do executável Studio.", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="tensx-api-test-") as directory:
        root = Path(directory)
        (root / "models").mkdir()
        env = dict(os.environ, HOME=directory, XDG_CONFIG_HOME=str(root / "config"),
                   XDG_DATA_HOME=str(root / "data"), XDG_CACHE_HOME=str(root / "cache"),
                   TENSX_HOME=str(root / "home"))
        for key in ("TENSX_API_KEY", "OPENAI_API_KEY"):
            env.pop(key, None)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        server = subprocess.Popen([binary, "serve", "--host", "127.0.0.1", "--port", str(port),
                                   "--models-dir", str(root / "models"),
                                   "--db-path", str(root / "studio.db")],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(150):
                if server.poll() is not None:
                    raise RuntimeError("Servidor de teste encerrou antes de iniciar")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError("Servidor de teste não iniciou")
            return subprocess.run([sys.executable, str(ROOT / "tests/studio_api_smoke.py"),
                                   "--url", url, "--isolated"], env=env).returncode
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    sys.exit(main())

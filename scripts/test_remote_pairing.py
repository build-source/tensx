#!/usr/bin/env python3
"""Testa pareamento e sincronização em um namespace de rede isolado Linux."""
import argparse
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    args = parser.parse_args()
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        parser.error("Execute em namespace isolado com apenas a interface lo.")
    with tempfile.TemporaryDirectory(prefix="tensx-remote-test-") as directory:
        root = Path(directory)
        (root / "models").mkdir()

        def port():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                return sock.getsockname()[1]

        local_port, remote_port = port(), port()
        while remote_port == local_port:
            remote_port = port()
        local = f"http://127.0.0.1:{local_port}"
        remote = f"http://127.0.0.1:{remote_port}"
        config = root / "config/tensx"
        config.mkdir(parents=True)
        (config / "remote.json").write_text(json.dumps(
            {"port": remote_port, "auto_enable": False, "public_url": remote}))
        env = dict(os.environ, HOME=directory, TENSX_HOME=str(root / "home"),
                   XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "data"))
        for key in ("TENSX_API_KEY", "OPENAI_API_KEY", "INVOCATION_ID"):
            env.pop(key, None)
        server = subprocess.Popen([str(args.binary.resolve()), "serve", "--host", "127.0.0.1",
                                   "--port", str(local_port), "--models-dir", str(root / "models"),
                                   "--db-path", str(root / "studio.db")], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def request(base, path, method="GET", body=None, headers=None, expected=200):
            h = {"Content-Type": "application/json", **(headers or {})}
            req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(),
                                         h, method=method)
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    status, raw, rh = response.status, response.read(), response.headers
            except urllib.error.HTTPError as exc:
                with exc:
                    status, raw, rh = exc.code, exc.read(), exc.headers
            if status != expected:
                raise RuntimeError(f"{method} {path}: HTTP {status}, esperado {expected}")
            return (json.loads(raw) if raw else None), rh

        try:
            for _ in range(150):
                if server.poll() is not None:
                    raise RuntimeError("Servidor encerrou antes de iniciar")
                try:
                    request(local, "/health")
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError("Servidor não iniciou")
            status, _ = request(local, "/api/studio/remote/enable", "POST", {"port": remote_port})

            def token_from(status):
                fragment = urllib.parse.urlsplit(status["active_pair_url"]).fragment
                return urllib.parse.parse_qs(fragment)["token"][0]

            token = token_from(status)
            request(remote, "/api/studio/stats", expected=401)
            request(remote, "/pair", "POST", {"token": token}, {"Origin": "https://invalid.example"}, 403)
            _, headers = request(remote, "/pair", "POST", {"token": token}, {"Origin": remote})
            cookie = headers["Set-Cookie"].split(";", 1)[0]
            assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
            request(remote, "/pair", "POST", {"token": token}, {"Origin": remote}, 401)
            mobile = {"Cookie": cookie, "Origin": remote, "X-TensX-Client-Id": "mobile"}
            request(remote, "/api/studio/stats", headers=mobile)
            events, ready = queue.Queue(), threading.Event()
            cid = "isolated-remote-test"

            def listen():
                try:
                    req = urllib.request.Request(remote + "/api/studio/sync/events", headers=mobile)
                    with urllib.request.urlopen(req, timeout=15) as stream:
                        for line in stream:
                            if line.startswith(b"data: "):
                                event = json.loads(line[6:])
                                if event.get("type") == "connected":
                                    ready.set()
                                if event.get("type") == "conversation_stream" and event.get("id") == cid:
                                    events.put(event)
                                    return
                except Exception as exc:
                    events.put(exc)

            threading.Thread(target=listen, daemon=True).start()
            if not ready.wait(5):
                raise RuntimeError("SSE remoto não conectou")
            path = "/api/studio/conversations/" + cid
            payload = {"title": "Teste", "messages": [{"role": "user", "content": "PC"}]}
            first, _ = request(local, path, "PUT", payload,
                               {"X-TensX-Revision": "0", "X-TensX-Client-Id": "pc"})
            assert first["revision"] == 1
            request(remote, "/api/studio/sync/live", "POST", {"id": cid, "content": "Celular"}, mobile)
            event = events.get(timeout=8)
            if isinstance(event, Exception):
                raise event
            assert event["content"] == "Celular"
            payload["messages"].append({"role": "user", "content": "Celular"})
            second, _ = request(remote, path, "PUT", payload, {**mobile, "X-TensX-Revision": "1"})
            assert second["revision"] == 2
            request(local, path, "PUT", payload, {"X-TensX-Revision": "1"}, 409)
            request(remote, "/api/studio/remote/session/logout", "POST", {}, mobile)
            request(remote, "/api/studio/stats", headers=mobile, expected=401)
            request(local, "/api/studio/remote/disable", "POST", {})
            print("PASS: pareamento único, origem, cookie, SSE, sincronização, conflito e revogação")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())

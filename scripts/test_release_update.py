#!/usr/bin/env python3
"""Valida atualização pública e rollback em uma instalação temporária Linux."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-binary", required=True, type=Path,
                        help="Executável de uma release oficial anterior, com SHA-256 verificado")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tensx-release-test-") as directory:
        root = Path(directory)
        exe, backup = root / "tensx", root / "previous"
        shutil.copy2(args.old_binary, exe)
        shutil.copy2(exe, backup)
        (root / "models").mkdir()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, HOME=directory, TENSX_HOME=str(root / "home"),
                   XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "data"),
                   XDG_CACHE_HOME=str(root / "cache"))
        for key in ("INVOCATION_ID", "TENSX_SYSTEMD_UNIT", "TENSX_API_KEY", "OPENAI_API_KEY"):
            env.pop(key, None)
        url = f"http://127.0.0.1:{port}"

        def request(path, post=False):
            req = urllib.request.Request(url + path, b"{}" if post else None,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.load(response)

        log_path = root / "server.log"
        log = log_path.open("ab", buffering=0)

        def start():
            return subprocess.Popen([str(exe), "serve", "--host", "127.0.0.1", "--port", str(port),
                                     "--models-dir", str(root / "models"), "--db-path", str(root / "studio.db")],
                                    env=env, start_new_session=True,
                                    stdout=log, stderr=log)

        def stop(proc):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            proc.wait(timeout=15)

        def wait_version(expected=None):
            deadline = time.monotonic() + 60
            exited_at = None
            while time.monotonic() < deadline:
                try:
                    status = request("/api/studio/update/status")
                    version = status["current_version"]
                    if expected is None or version == expected:
                        return version
                    if (status.get("job") or {}).get("state") == "error":
                        raise RuntimeError("Atualizador informou erro")
                except (OSError, urllib.error.URLError):
                    pass
                if expected is not None and proc.poll() is not None:
                    exited_at = exited_at or time.monotonic()
                    if time.monotonic() - exited_at > 3:
                        raise RuntimeError("Servidor não retornou após a atualização")
                time.sleep(1)
            raise RuntimeError("Timeout aguardando versão")

        proc = start()
        update_error = None
        old = latest = None
        try:
            old = wait_version()
            info = request("/api/studio/update/check?force=true")["info"]
            if not info.get("update_available") or not info.get("can_self_update"):
                raise RuntimeError("Release mais recente indisponível para autoatualização")
            latest = info["latest_version"]
            if not request("/api/studio/update/apply", post=True).get("started"):
                raise RuntimeError("Atualização não iniciou")
            wait_version(latest)
        except Exception:
            print(log_path.read_text(errors="replace")[-3000:], file=sys.stderr)
            update_error = sys.exc_info()[1]
        finally:
            stop(proc)
        shutil.copy2(backup, exe)
        proc = start()
        try:
            wait_version(old)
            print(json.dumps({"update": "failed" if update_error else "passed",
                              "from": old, "to": latest, "rollback": "passed",
                              "error": str(update_error) if update_error else None}))
        finally:
            stop(proc)
            log.close()
    return 1 if update_error else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Falha na validação isolada: {exc}", file=sys.stderr)
        sys.exit(1)

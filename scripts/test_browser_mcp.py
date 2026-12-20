#!/usr/bin/env python3
"""Executa a matriz Chrome/MCP com configuração temporária isolada."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    chrome = os.environ.get("CHROME_BIN") or shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("Configure CHROME_BIN com o executável Chrome/Chromium.", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="tensx-browser-mcp-", ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        for name in ("home", "tmp/config", "tmp/data", "tmp/cache"):
            (root / name).mkdir(parents=True)
        wrapper = root / "chrome"
        wrapper.write_text('#!/bin/sh\nexec "$TENSX_TEST_CHROME" --headless=new --disable-gpu --disable-background-networking "$@"\n')
        wrapper.chmod(0o755)
        env = dict(os.environ)
        env.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
        env.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
        chrome = shutil.which(chrome) or chrome
        env.update(HOME=str(root / "home"), TMPDIR=str(root / "tmp"),
                   XDG_CONFIG_HOME=str(root / "tmp/config"), XDG_DATA_HOME=str(root / "tmp/data"),
                   XDG_CACHE_HOME=str(root / "tmp/cache"), TENSX_CHROME_BIN=str(wrapper),
                   TENSX_TEST_CHROME=str(Path(chrome).resolve()), TENSX_TEST_BROWSER_MCP="1",
                   TENSX_TEST_PYTHON=sys.executable)
        return subprocess.run(["cargo", "test", "--locked", "--manifest-path", "engine/Cargo.toml",
                               "-p", "tensx-cli", "--bin", "tensx", "browser_mcp_matrix_tests",
                               "--", "--ignored", "--nocapture", "--test-threads=1"],
                              cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

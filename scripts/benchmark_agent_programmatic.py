#!/usr/bin/env python3
"""Compara tarefas locais do agente com e sem execute_program."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time

TASKS = [
    ("soma", "def soma(a, b):\n    return a - b\n",
     "Corrija soma em calc.py e valide a alteração.",
     "self.assertEqual(calc.soma(2, 3), 5)"),
    ("inversao", "def inverter(s):\n    return s\n",
     "Implemente inverter em calc.py para inverter a ordem dos caracteres e valide.",
     "self.assertEqual(calc.inverter('abc'), 'cba')"),
    ("primo", "def primo(n):\n    return True\n",
     "Corrija primo em calc.py para inteiros, incluindo valores menores que 2, e valide.",
     "self.assertTrue(calc.primo(7))\n        self.assertFalse(calc.primo(1))\n        self.assertFalse(calc.primo(9))"),
]


def validate(work, tests):
    # Código produzido pelo modelo é executado sem rede e com o workspace somente leitura.
    cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr"]
    for p in ("/bin", "/lib", "/lib64"):
        if Path(p).exists():
            cmd += ["--ro-bind", p, p]
    for p in ("/etc/ld.so.cache", "/etc/alternatives"):
        if Path(p).exists():
            cmd += ["--ro-bind", p, p]
    cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", str(work), "/workspace", "--ro-bind", str(tests), "/tests",
            "--chdir", "/workspace", "--", "/usr/bin/python3", "-I", "-B", "/tests/test_calc.py"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    rows = []
    for name, source, prompt, checks in TASKS:
        for programmatic in (False, True):
            with tempfile.TemporaryDirectory(prefix="tensx-bench-") as tmp:
                base = Path(tmp)
                work, tests = base / "work", base / "tests"
                work.mkdir()
                tests.mkdir()
                (work / "calc.py").write_text(source)
                (tests / "test_calc.py").write_text(
                    "import sys, unittest\nsys.path.insert(0, '/workspace')\nimport calc\n"
                    "class TestCalc(unittest.TestCase):\n    def test_result(self):\n        " +
                    checks + "\nunittest.main()\n")
                tools = "read_file,write_file,edit_file,apply_patch,list_dir,search_code,run_command"
                if programmatic:
                    tools += ",execute_program"
                cmd = [args.binary, "agent", "--url", args.url, "--model", args.model,
                       "--cwd", str(work), "--approval", "workspace", "--no-think",
                       "--tools", tools, "--prompt", prompt]
                env = {**os.environ, "XDG_DATA_HOME": str(base / "data"),
                       "XDG_CONFIG_HOME": str(base / "config"), "TENSX_COMMAND_SANDBOX": "required"}
                start = time.monotonic()
                try:
                    process = subprocess.run(cmd, env=env, capture_output=True, timeout=args.timeout)
                    exit_code = process.returncode
                except subprocess.TimeoutExpired:
                    exit_code = None
                elapsed = time.monotonic() - start
                count = None
                db = base / "data/tensx/studio.db"
                if db.exists():
                    with sqlite3.connect(db) as conn:
                        count = conn.execute("SELECT count(*) FROM agent_audit").fetchone()[0]
                rows.append({"task": name, "programmatic_enabled": programmatic,
                             "passed": validate(work, tests), "exit_code": exit_code,
                             "seconds": round(elapsed, 3), "audited_calls": count})
    Path(args.output).write_text(json.dumps({"model": args.model, "results": rows}, indent=2))


if __name__ == "__main__":
    main()

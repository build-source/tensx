#!/usr/bin/env python3
"""Execute as suítes de validação do TensX a partir da raiz do projeto."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CORE = ("python", "javascript", "reference", "shell")
ALL = CORE + ("rust", "profiles", "contracts", "studio-api", "studio-responsive", "studio-interactions", "browser-mcp")
COMMANDS = {
    "python": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
    "reference": [sys.executable, "scripts/generate_command_reference.py", "--check"],
    "rust": ["cargo", "test", "--locked", "--manifest-path", "engine/Cargo.toml", "--workspace"],
    "profiles": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_headless_profiles.py"],
    "contracts": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_cli_mcp_contract.py"],
    "studio-api": [sys.executable, "scripts/test_studio_api.py"],
    "studio-responsive": ["node", "tests/studio_responsive.mjs"],
    "studio-interactions": ["node", "tests/studio_interactions.mjs"],
    "browser-mcp": [sys.executable, "scripts/test_browser_mcp.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=ALL,
                        help="Suíte a executar; pode ser repetida")
    parser.add_argument("--all", action="store_true", help="Inclui Rust e testes com binários e navegador")
    parser.add_argument("--report", type=Path, help="Grava o resumo JSON neste caminho")
    args = parser.parse_args()
    if args.all and args.suite:
        parser.error("Use --all ou --suite")
    suites = args.suite or (ALL if args.all else CORE)
    env = dict(os.environ)
    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if sys.prefix == sys.base_prefix and python.is_file():
        for suite in ("python", "profiles", "contracts", "studio-api"):
            COMMANDS[suite][0] = str(python)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    results = []
    for suite in suites:
        missing = []
        if suite == "profiles":
            missing = [key for key in ("TENSX_TEST_HEADLESS", "TENSX_TEST_STUDIO") if not env.get(key)]
        elif suite == "contracts" and not env.get("TENSX_TEST_BIN"):
            missing = ["TENSX_TEST_BIN"]
        elif suite == "studio-api":
            missing = [key for key in ("TENSX_BINARY",) if not env.get(key)]
        elif suite == "browser-mcp":
            missing = [key for key in ("CHROME_BIN",) if not env.get(key)]
        elif suite.startswith("studio-"):
            missing = [key for key in ("TENSX_BINARY", "CHROME_BIN") if not env.get(key)]
            if suite == "studio-interactions" and not env.get("PLAYWRIGHT_MODULE"):
                missing.append("PLAYWRIGHT_MODULE")
        if missing:
            print(f"IGNORADA {suite}: configure {', '.join(missing)}", flush=True)
            results.append({"suite": suite, "status": "skipped", "missing": missing})
            continue
        if suite == "javascript":
            commands = [["node", "--test", *map(str, sorted((ROOT / "tests").glob("*.test.cjs")))]]
        elif suite == "shell":
            commands = [["bash", "-n", str(path)] for path in
                        [ROOT / "install.sh", *sorted((ROOT / "scripts").glob("*.sh"))]]
        else:
            commands = [COMMANDS[suite]]
        start = time.monotonic()
        status = "passed"
        print(f"\n=== {suite} ===", flush=True)
        for command in commands:
            if not shutil.which(command[0]):
                status = "failed"
                print(f"Executável não encontrado: {command[0]}", flush=True)
                break
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, check=False)
                if result.returncode:
                    status = "failed"
                    break
            except OSError as exc:
                print(exc, flush=True)
                status = "failed"
                break
        results.append({"suite": suite, "status": status, "seconds": round(time.monotonic() - start, 2)})
    print("\nResumo", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    if args.report:
        args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 1 if any(r["status"] == "failed" for r in results) else 2 if any(
        r["status"] == "skipped" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

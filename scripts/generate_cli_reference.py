#!/usr/bin/env python3
"""Generate the human CLI reference from the installed parser metadata."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/reference/CLI.md"


def escape(text):
    return str(text or "").replace("|", "\\|").replace("\n", " ")


def render(tree):
    lines = ["# Comandos da CLI", "", "Referência gerada pelo parser do TensX.",
             "Consulte também `tensx COMANDO --help` e [operações administrativas](ADMIN_OPERATIONS.md).", ""]

    def walk(cmd, prefix):
        path = " ".join([*prefix, cmd["name"]])
        lines.extend([f"## `{path}`", "", escape(cmd.get("about")), ""])
        if cmd["arguments"]:
            lines.extend(["| Argumento | Obrigatório | Padrão | Descrição |",
                          "| --- | --- | --- | --- |"])
            for a in cmd["arguments"]:
                names = []
                if a.get("short"): names.append("-" + a["short"])
                if a.get("long"): names.append("--" + a["long"])
                if a.get("positional"): names.append(a["id"].upper())
                defaults = ", ".join(a.get("default_values") or []) or "—"
                lines.append(f"| `{escape(', '.join(names) or a['id'])}` | "
                             f"{'Sim' if a['required'] else 'Não'} | `{escape(defaults)}` | "
                             f"{escape(a.get('help'))} |")
            lines.append("")
        if cmd["commands"]:
            lines.extend(["Subcomandos", "", ", ".join(f"`{c['name']}`" for c in cmd["commands"]), ""])
        for child in cmd["commands"]: walk(child, [*prefix, cmd["name"]])
    walk(tree, [])
    return "\n".join(lines).rstrip() + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    raw = subprocess.check_output([args.binary, "capabilities", "--json"], text=True)
    data = render(json.loads(raw)["cli"])
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != data:
            raise SystemExit("CLI reference is stale. Regenerate it.")
    else:
        OUTPUT.write_text(data)


if __name__ == "__main__":
    main()

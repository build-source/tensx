#!/usr/bin/env python3
"""Valida tarefas reais do agente em diretórios temporários com ferramentas restritas."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

CASES = [
    ("soma", {"entrada.txt": "17 e 25\n"}, "Leia entrada.txt com read_file. Some os números e grave somente o resultado em saida.txt com write_file. Verifique a saída com read_file e conclua.", "42"),
    ("subtracao", {"entrada.txt": "Saldo inicial: 91\nDespesa: 38\n"}, "Leia entrada.txt com read_file. Subtraia a despesa do saldo inicial. Grave somente o número em saida.txt com write_file, leia a saída e conclua.", "53"),
    ("total", {"entrada.txt": "12\n18\n7\n"}, "Leia entrada.txt com read_file. Some todos os números e grave somente o total em saida.txt com write_file. Verifique com read_file e conclua.", "37"),
    ("maior", {"entrada.txt": "Ana: 14\nBruno: 29\nCarla: 21\n"}, "Leia entrada.txt com read_file. Identifique o nome de quem tem o maior valor. Grave somente o nome em saida.txt com write_file, confira com read_file e conclua.", "Bruno"),
]

GUARD = r"""
import json, os
from pathlib import Path
root = Path(os.environ["TENSX_HOOK_CWD"]).resolve()
name = os.environ.get("TENSX_HOOK_TOOL", "")
try:
    args = json.loads(os.environ.get("TENSX_HOOK_PAYLOAD", "{}"))
    path = (root / args["path"]).resolve()
    allowed = (name == "read_file" and path in (root/"entrada.txt", root/"saida.txt")) or (name == "write_file" and path == root/"saida.txt")
except (KeyError, TypeError, ValueError, OSError):
    allowed = name == "calculate"
with open(root.parent/"guard-events.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"tool":name,"allowed":allowed})+"\n")
raise SystemExit(0 if allowed else 7)
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--with-calculator", action="store_true", help="Acrescenta instrução explícita de uso da calculadora ao pedido")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or args.timeout < 1 or not 1 <= args.max_steps <= 64:
        parser.error("repeats deve estar entre 1 e 10, max-steps entre 1 e 64 e timeout deve ser positivo")
    results = []
    for name, inputs, prompt, expected in CASES:
        for repeat in range(args.repeats):
            with tempfile.TemporaryDirectory(prefix="tensx-task-") as tmp:
                root = Path(tmp)
                work = root / "workspace"
                work.mkdir()
                for filename, content in inputs.items():
                    (work / filename).write_text(content, encoding="utf-8")
                guard = root / "guard.py"
                guard.write_text(GUARD, encoding="utf-8")
                config = root / "config" / "tensx"
                config.mkdir(parents=True)
                hooks = [{"id":"guard","name":"guard","event":"pre_tool","tool_pattern":"*",
                          "enabled":True,"timeout_secs":5,"command":"python3 "+shlex.quote(str(guard))}]
                (config / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
                mcp = root / "mcp.json"
                mcp.write_text('{"mcpServers":{}}', encoding="utf-8")
                env = {**os.environ,"XDG_CONFIG_HOME":str(root/"config"),"XDG_DATA_HOME":str(root/"data")}
                tools = " Use apenas as ferramentas indicadas."
                if name != "maior":
                    tools = " Use apenas read_file, write_file e calculate."
                if args.with_calculator and name != "maior":
                    tools = " Use calculate para fazer o cálculo. Use apenas read_file, write_file e calculate."
                command = [str(args.binary.resolve()),"agent","--url",args.url,"--model",args.model,
                           "--cwd",str(work),"--mcp-config",str(mcp),"--approval","workspace",
                           "--max-steps",str(args.max_steps),"--max-tokens","320","--no-think","--temperature","0",
                           "--tools","read_file,write_file" if name == "maior" else "read_file,write_file,calculate",
                           "--prompt",prompt+tools]
                if name != "maior":
                    command.extend(["--require-tool", "calculate"])
                start = time.monotonic()
                try:
                    proc = subprocess.run(command, input="", text=True, capture_output=True, env=env, timeout=args.timeout)
                    code = proc.returncode
                except subprocess.TimeoutExpired:
                    code = -1
                log = root / "guard-events.jsonl"
                events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
                out = work / "saida.txt"
                checks = {"processo":code == 0,
                          "resultado":out.is_file() and out.read_text(encoding="utf-8").strip()==expected,
                          "entrada_preservada":all((work / f).read_text(encoding="utf-8")==v for f,v in inputs.items()),
                          "leitura":any(e["tool"]=="read_file" and e["allowed"] for e in events),
                          "escrita":any(e["tool"]=="write_file" and e["allowed"] for e in events),
                          "verificacao":sum(e["tool"]=="read_file" and e["allowed"] for e in events)>=2}
                if name != "maior":
                    checks["calculadora"] = any(e["tool"] == "calculate" and e["allowed"] for e in events)
                result = {"case":name,"repeat":repeat,"checks":checks,"exit_code":code,
                          "seconds":round(time.monotonic()-start,3),"events":events,
                          "expected":expected,
                          "observed":out.read_text(encoding="utf-8")[:256] if out.is_file() else None}
                results.append(result)
                print(name, repeat, "PASS" if all(checks.values()) else "FAIL", flush=True)
    report = {"schema":1,"model":args.model,"passed":sum(all(r["checks"].values()) for r in results),
              "total":len(results),"results":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return 0 if report["passed"]==report["total"] else 1

if __name__ == "__main__":
    raise SystemExit(main())

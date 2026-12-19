#!/usr/bin/env python3
"""Compara a geração MoE de referência e as opções experimentais no mesmo modelo."""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys

MODES = {
    "reference": {},
    "cache_only": {"TENSX_MOE_CACHE": "1"},
    "grouped": {"TENSX_MOE_FUSED": "1"},
    "graph": {"TENSX_MOE_FUSED": "1", "TENSX_MOE_GRAPH": "1"},
    "cache": {"TENSX_MOE_FUSED": "1", "TENSX_MOE_GRAPH": "1", "TENSX_MOE_CACHE": "1"},
    "pinned": {"TENSX_MOE_FUSED": "1", "TENSX_MOE_PINNED_ROUTER": "1"},
    "pinned_graph": {"TENSX_MOE_PINNED_ROUTER": "1", "TENSX_MOE_FUSED": "1", "TENSX_MOE_GRAPH": "1"},
    "mtp1": {},
    "mtp2": {},
    "lru_index": {"TENSX_MOE_LRU_INDEX": "1"},
}

MODE_SPEC_K = {"mtp1": 1, "mtp2": 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--binary", default="engine/target/release/tensx")
    parser.add_argument("--prompt", default="Explique a diferença entre memória RAM e SSD.")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=256)
    parser.add_argument("--expert-cache", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=MODES,
                        default=["reference", "cache_only", "grouped", "graph", "cache"])
    parser.add_argument("--serial-prefill", action="store_true",
                        help="Processa o prompt token a token para diagnóstico")
    parser.add_argument("--profile", action="store_true",
                        help="Registra leituras e tempo de espera do roteador (inclui trabalho GPU pendente)")
    parser.add_argument("--output")
    parser.add_argument("--require-match", action="store_true",
                        help="Retorna erro se os IDs divergirem da referência")
    args = parser.parse_args()
    if args.repeats < 1 or args.tokens < 2:
        parser.error("--repeats deve ser positivo e --tokens deve ser pelo menos 2")
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes não pode conter modos repetidos")
    results = {mode: [] for mode in args.modes}
    for repeat in range(args.repeats):
        order = args.modes if repeat % 2 == 0 else list(reversed(args.modes))
        for mode in order:
            env = os.environ.copy()
            for key in ("TENSX_MOE_FUSED", "TENSX_MOE_GRAPH", "TENSX_MOE_CACHE",
                        "TENSX_MOE_VERIFY", "TENSX_QWEN4_SERIAL_PREFILL",
                        "TENSX_MOE_PINNED_ROUTER", "TENSX_MOE_PROFILE", "TENSX_MOE_LRU_INDEX"):
                env.pop(key, None)
            if args.serial_prefill:
                env["TENSX_QWEN4_SERIAL_PREFILL"] = "1"
            if args.profile:
                env["TENSX_MOE_PROFILE"] = "1"
            env.update(MODES[mode])
            command = [args.binary, "run", args.bundle, "--prompt", args.prompt,
                       "--tokens", str(args.tokens), "--max-seq", str(args.max_seq),
                       "--expert-cache", str(args.expert_cache), "--spec-k", str(MODE_SPEC_K.get(mode, 0)),
                       "--no-stop-eos", "--print-ids"]
            run = subprocess.run(command, env=env, text=True, capture_output=True)
            if run.returncode:
                print(run.stderr[-5000:], file=sys.stderr)
                return run.returncode
            if "[tensx-moe] captura indisponível" in run.stderr:
                print(run.stderr[-5000:], file=sys.stderr)
                return 1
            speed = re.search(r"decode=([\d.]+) tok/s", run.stderr)
            ids = re.search(r"IDS=(\[[^\n]*\])", run.stdout)
            if not speed or not ids:
                print("Saída sem métricas ou IDs: " + run.stderr[-2000:], file=sys.stderr)
                return 1
            sample = {"tokens_per_second": float(speed[1]), "ids": json.loads(ids[1])}
            mtp = re.search(r"mtp=(\d+)/(\d+)", run.stderr)
            if mtp:
                sample.update(mtp_accepted=int(mtp[1]), mtp_proposed=int(mtp[2]))
            if args.profile:
                profile = re.search(
                    r"\[tensx-moe-profile\] router_reads=(\d+) host_wait_ms=([\d.]+) pinned=(true|false)",
                    run.stderr,
                )
                if not profile:
                    print("Saída sem perfil do roteador: " + run.stderr[-2000:], file=sys.stderr)
                    return 1
                sample.update(router_reads=int(profile[1]), router_host_wait_ms=float(profile[2]),
                              pinned_router=profile[3] == "true")
            results[mode].append(sample)
            print(f"{mode} {repeat + 1}/{args.repeats}: {speed[1]} tok/s", flush=True)
    reference = results.get("reference", [])
    report = {}
    for mode, runs in results.items():
        report[mode] = {
            "median_tokens_per_second": statistics.median(r["tokens_per_second"] for r in runs),
            "matches_reference_ids": all(r["ids"] == reference[0]["ids"] for r in runs) if reference else None,
            "runs": runs,
        }
        if args.profile:
            report[mode]["median_router_host_wait_ms"] = statistics.median(r["router_host_wait_ms"] for r in runs)
            report[mode]["median_router_reads"] = statistics.median(r["router_reads"] for r in runs)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    if args.require_match and (not reference or any(not v["matches_reference_ids"] for v in report.values())):
        print("Os tokens gerados divergem da referência.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

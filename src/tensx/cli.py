import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np
from .analysis import analyze
from .safetensors import SafeFile


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Indisponível: {exc}"


def environment():
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                k, v = line.split(":", 1)
                mem[k] = v.strip()
    except OSError:
        pass
    return {"platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
            "cpu": command_output(["lscpu"]), "memory": mem,
            "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv"]),
            "gpu_processes": command_output(["nvidia-smi"])}


def main():
    parser = argparse.ArgumentParser(description="Análise de representação BF16 por tensor")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    parser.add_argument("--blocks", type=int, default=64, help="Blocos por conjunto treino/teste")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="não informada")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks deve ser positivo")
    file = SafeFile(args.checkpoint)
    rows = []
    for i, (name, tensor) in enumerate(file.tensors.items()):
        if tensor["dtype"] != "BF16" or len(tensor["shape"]) != 2:
            a, b = tensor["data_offsets"]
            row = {"name": name, "native_bytes": b-a, "methods": {"native": b-a}, "note": "Tipo ou forma mantido nativo"}
        else:
            row = analyze(file.words(name), name, args.seed, args.blocks)
        row["shape"] = tensor["shape"]
        row["dtype"] = tensor["dtype"]
        rows.append(row)
        if (i+1) % 50 == 0:
            print(f"{i+1}/{len(file.tensors)} tensores", flush=True)
    file.close()
    methods = sorted({m for row in rows for m in row["methods"]})
    native = sum(r["native_bytes"] for r in rows)
    # Métodos globais aplicam fallback nativo por tensor.
    totals = {m: sum(min(r["native_bytes"], r["methods"].get(m, r["native_bytes"])) for r in rows) for m in methods}
    best = sum(min(r["methods"].values()) for r in rows)
    overhead = args.checkpoint.stat().st_size - native
    report = {"checkpoint": str(args.checkpoint), "revision": args.revision,
              "sha256": sha256(args.checkpoint), "seed": args.seed, "blocks_per_split": args.blocks,
              "environment": environment(), "native_tensor_bytes": native,
              "original_container_bytes": native + overhead, "original_header_bytes": overhead,
              "projected_method_bytes_with_native_fallback": totals,
              "projected_best_per_tensor_bytes": best,
              "projection_note": "Estimativas amostrais de payload e tabelas. Somar manifesto, índice e alinhamento do contêiner TensX ainda não especificados. Cabeçalho original não incluído nos totais projetados. Tensores 1D mantidos nativos.",
              "tensors": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tensor", "dtype", "shape", "native_bytes", *methods])
        for r in rows:
            writer.writerow([r["name"], r["dtype"], str(r["shape"]), r["native_bytes"]] + [r["methods"].get(m, r["native_bytes"]) for m in methods])
    print(f"Relatório: {args.output} ({len(rows)} tensores)")


if __name__ == "__main__":
    main()

"""Mede memória residente CUDA em processos isolados."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .calibration import environment_metadata
from .torch_cuda import VALID_MODES

ALL_MODES = ("native",) + VALID_MODES


def measure(args):
    import torch
    from transformers import AutoModelForCausalLM
    from .container import restore, restore_resources
    from .model_bundle import restore_model
    from .torch_cuda import install
    torch.cuda.init()
    before = torch.cuda.memory_allocated()
    free_before, total = torch.cuda.mem_get_info()
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        path = args.original
        if args.mode != "native":
            root = Path(tmp)
            if args.bundle.is_dir():
                path = root/"model"
                restore_model(args.bundle, path)
            else:
                restore(args.bundle, root/"model.safetensors")
                restore_resources(args.bundle, root/"assets")
                for asset in (root/"assets").iterdir():
                    (root/asset.name).symlink_to(asset)
                path = root
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True).eval()
        installed = install(model, args.bundle, args.mode) if args.mode != "native" else None
        model.to("cuda")
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        pool_live = installed["pool"].used_bytes() if installed else 0
        pool_reserved = installed["pool"].total_bytes() if installed else 0
        free_after, _ = torch.cuda.mem_get_info()
        result = {"mode": args.mode, "gpu": torch.cuda.get_device_name(),
                  "environment": environment_metadata(attn_implementation="eager"),
                  "torch_allocated_bytes": allocated, "torch_reserved_bytes": reserved,
                  "torch_allocated_baseline_bytes": before, "cupy_pool_live_bytes": pool_live,
                  "cupy_pool_reserved_bytes": pool_reserved,
                  "combined_live_delta_bytes": allocated-before+pool_live,
                  "global_free_before_bytes": free_before, "global_free_after_bytes": free_after,
                  "replaced_linears": installed["replaced_linears"] if installed else 0,
                  "eligible_fused_exact": installed["eligible_fused_exact"] if installed else 0,
                  "strategies": installed["strategies"] if installed else {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--mode", choices=list(ALL_MODES))
    p.add_argument("--modes", nargs="+", choices=list(ALL_MODES), default=["native", "unpack", "fused_exact"])
    p.add_argument("--output", type=Path, default=Path("reports/cuda-resident.json"))
    args = p.parse_args()
    if args.mode:
        measure(args)
        return
    modes = list(dict.fromkeys(args.modes))
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        for mode in modes:
            output = Path(tmp)/(mode+".json")
            subprocess.run([sys.executable, "-m", "tensx.resident", str(args.original), str(args.bundle),
                            "--mode", mode, "--output", str(output)], check=True, env=os.environ.copy())
            results[mode] = json.loads(output.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"modes": results, "scope": "Alocações residentes após carregamento. "
        "Exclui contexto CUDA, cache KV e outros processos. Memória global pode sofrer interferência."},
        indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()

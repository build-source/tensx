"""Estimativa de capacidade persistente para a integração CUDA."""
import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from .container import read_manifest, CHUNK


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/cuda-capacity-4b.json"))
    args = p.parse_args()
    config = AutoConfig.from_pretrained(args.original, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    native = sum(p.numel()*p.element_size() for p in model.parameters())
    native += sum(b.numel()*b.element_size() for b in model.buffers())
    paths = [args.bundle]
    if args.bundle.is_dir():
        index = json.loads((args.bundle/"model.tensx.json").read_text())
        paths = [args.bundle/s["bundle"] for s in index["shards"]]
    entries = {}
    with ExitStack() as stack:
        for path in paths:
            f = stack.enter_context(path.open("rb"))
            for e in read_manifest(f)["segments"]:
                if e["name"]:
                    entries[e["name"]] = e
    replaced, compact, count = 0, 0, 0
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.nn.Linear) or name == "lm_head" or layer.in_features % 256:
            continue
        e = entries.get(name+".weight")
        if not e or e["codec"] != "exponent3":
            continue
        n = e["original_size"]//2
        frames = math.ceil(e["original_size"]/CHUNK)
        escapes = e["stored_size"] - 27*frames - n - 3*n//8
        if escapes < 0 or n % 256:
            raise ValueError("Tensor incompatível")
        replaced += n*2
        compact += n + 3*n//8 + escapes + 7 + 4*(n//256)
        count += 1
    free, total = torch.cuda.mem_get_info()
    estimated = native-replaced+compact
    report = {"model": str(args.original), "gpu": torch.cuda.get_device_name(),
              "gpu_total_bytes": total, "gpu_free_at_check_bytes": free,
              "native_persistent_estimate_bytes": native,
              "hybrid_persistent_estimate_bytes": estimated, "replaced_linears": count,
              "native_fits_persistent_only": native <= free,
              "hybrid_fits_persistent_only": estimated <= free,
              "scope": "Estimativa dos parâmetros e buffers. Exclui cache KV, temporários, contexto CUDA e fragmentação. "
                       "A disponibilidade pode mudar com outros processos."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

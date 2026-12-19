"""Compara fused_exact com F.linear por token nas projeções BF16 do Qwen3-4B."""
import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .container import read_manifest
from .gpu import cuda_stream, module
from .probe import PROMPTS
from .torch_cuda import read_parts

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def activations(cache, name, shape):
    rows, cols = shape
    x, y = (cache[name + suffix] for suffix in (".x", ".y"))
    if (cols % 256 or x.dtype != np.uint16 or y.dtype != np.uint16
            or x.shape != (len(PROMPTS), cols) or y.shape != (len(PROMPTS), rows)):
        raise ValueError(f"Ativações incompatíveis em {name}")
    return np.ascontiguousarray(x), y


def compare(output, reference):
    """Conta diferenças bit a bit por prompt e identifica o primeiro valor divergente."""
    mismatch = output != reference
    result = {"per_prompt": mismatch.sum(axis=1).tolist()}
    if mismatch.any():
        i, j = map(int, np.unravel_index(mismatch.argmax(), mismatch.shape))
        result["first"] = {"prompt_index": i, "row": j, "actual_bits": int(output[i, j]),
                           "expected_bits": int(reference[i, j])}
    return result


def timing(linear, fused):
    """Medianas de eventos em modo eager com o primeiro vetor e pesos já na GPU."""
    import torch
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    methods = [("linear", linear), ("fused_exact", fused)]
    samples = {name: [] for name, _ in methods}
    for _ in range(5):
        linear()
        fused()
    for _ in range(10):
        for name, run in methods:
            start.record()
            for _ in range(10):
                run()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 10)
        methods.reverse()
    return {key: float(np.median(values)) for key, values in samples.items()}


def check(name, source, segment, cache, fused, benchmark):
    import cupy as cp
    import torch
    from torch.nn.functional import linear

    f, entry = segment
    cpu = source.get_tensor(name + ".weight")
    if (entry["codec"] != "exponent3" or cpu.dtype != torch.bfloat16
            or list(cpu.shape) != entry["shape"]
            or hashlib.sha256(cpu.view(torch.uint8).numpy()).hexdigest() != entry["sha256"]):
        raise ValueError(f"Checkpoint incompatível em {name}")
    rows, cols = cpu.shape
    inputs, cached = activations(cache, name, cpu.shape)
    w = cpu.cuda()
    x = torch.from_numpy(inputs).view(torch.bfloat16).cuda().view(len(inputs), 1, 1, cols)
    out = torch.full((len(inputs), rows), float("nan"), dtype=torch.bfloat16, device="cuda")
    arrays = tuple(cp.asarray(a) for a in read_parts(f, entry))
    args = [(*arrays, np.uint64(v.data_ptr()), np.uint64(y.data_ptr()), np.int32(rows), np.int32(cols))
            for v, y in zip(x, out)]
    grid = ((rows + 3) // 4,)
    # Uma operação por token preserva o caminho GEMV escolhido pelo PyTorch.
    reference = torch.stack([linear(v, w).flatten() for v in x])
    for params in args:
        fused(grid, (128,), params)
    expected = reference.view(torch.uint16).cpu().numpy()
    actual = out.view(torch.uint16).cpu().numpy()
    result = {"shape": list(cpu.shape), "fused_vs_linear": compare(actual, expected),
              "linear_vs_cache": compare(expected, cached)}
    if benchmark:
        v = x[0]
        result["eager_median_us"] = timing(lambda: linear(v, w), lambda: fused(grid, (128,), args[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/benchmarks/4b-activations.npz"))
    parser.add_argument("--layers", nargs="+", type=int, choices=range(36), default=range(36))
    parser.add_argument("--output", type=Path, default=Path("reports/validate-fused-4b.json"))
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import cupy as cp
    import torch
    from safetensors import safe_open

    torch.use_deterministic_algorithms(True)
    cuda = module()
    fused = cuda.get_function("fused_exact")
    checks = {}
    with ExitStack() as stack, torch.inference_mode(), cuda_stream(torch.cuda.current_stream()):
        cache = stack.enter_context(np.load(args.cache))
        files, entries = {}, {}
        for path in sorted(args.original.glob("*.safetensors")):
            source = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            files.update(dict.fromkeys(source.keys(), source))
        for path in sorted(args.bundle.glob("*.tensx")):
            f = stack.enter_context(path.open("rb"))
            for entry in read_manifest(f)["segments"]:
                if entry["name"]:
                    entries[entry["name"]] = (f, entry)
        for layer in sorted(set(args.layers)):
            for projection in PROJECTIONS:
                name = f"model.layers.{layer}.{projection}"
                key = name + ".weight"
                checks[name] = check(name, files[key], entries[key], cache, fused, layer in (0, 17, 35))
            print(f"Camada {layer} concluída, {len(checks)} projeções", flush=True)
    totals = {key: sum(sum(c[key]["per_prompt"]) for c in checks.values())
              for key in ("fused_vs_linear", "linear_vs_cache")}
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cupy": cp.__version__,
              "cache_sha256": hashlib.sha256(args.cache.read_bytes()).hexdigest(),
              "projections": len(checks), "vectors": len(checks) * len(PROMPTS),
              "bf16_values": sum(c["shape"][0] for c in checks.values()) * len(PROMPTS),
              "mismatches": totals, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Diferenças BF16", totals)
    return int(any(totals.values()))


if __name__ == "__main__":
    raise SystemExit(main())

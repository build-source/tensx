"""Comparação por CUDA Graphs de projeções isoladas."""
import argparse
import json
from pathlib import Path
import numpy as np
from .gpu import Projection, module
from .gpu_bench import bf16, compare, gpu_state
from .safetensors import SafeFile
from .cli import sha256
from .blas import DirectBlas


def measure(proj, repeats, operations):
    import cupy as cp
    stream = cp.cuda.Stream(non_blocking=True)
    buffer = cp.empty_like(proj.weights)
    stream.synchronize()
    blas = DirectBlas(proj, stream)
    paths = {"native_warp": proj.run_native, "fused3": proj.run_fused, "fused4": proj.run_fused4,
             "planes3": proj.run_planes,
             "unpack_planes_native": lambda: proj.run_separate_planes(buffer),
             "unpack3_native": lambda: proj.run_separate(buffer),
             "unpack4_native": lambda: proj.run_separate4(buffer), "cublas": blas.run}
    graphs, checks, outputs = {}, {}, {}
    with stream:
        for name, run in paths.items():
            run()
            stream.synchronize()
            outputs[name] = proj.output.get()
            if name.startswith("unpack"):
                if not np.array_equal(buffer.get(), proj.weights.get()):
                    raise RuntimeError(f"Pesos divergentes em {name}")
        checks = {name: compare(outputs["native_warp"], out) for name, out in outputs.items()}
        for name in ("fused3", "fused4", "planes3", "unpack_planes_native", "unpack3_native", "unpack4_native"):
            if not checks[name]["bitwise_equal"]:
                raise RuntimeError(f"Saída divergente em {name}")
        for name, run in paths.items():
            run()
            stream.synchronize()
            stream.begin_capture()
            try:
                for _ in range(operations):
                    run()
            finally:
                graph = stream.end_capture()
            graphs[name] = graph
        for graph in graphs.values():
            graph.launch(stream)
        stream.synchronize()
        start, end = cp.cuda.Event(), cp.cuda.Event()
        times = {name: [] for name in paths}
        names = list(paths)
        for i in range(repeats):
            order = names if i % 2 == 0 else names[::-1]
            for name in order:
                start.record(stream)
                graphs[name].launch(stream)
                end.record(stream)
                end.synchronize()
                times[name].append(float(cp.cuda.get_elapsed_time(start, end))/operations)
    blas.set_stream(0)
    stats = {name: {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                    "samples_ms": t} for name, t in times.items()}
    rng = np.random.default_rng(42)
    speed = {}
    for base in ("native_warp", "cublas", "unpack3_native", "unpack4_native"):
        for candidate in ("fused3", "fused4", "planes3"):
            ratio = np.asarray(times[base]) / np.asarray(times[candidate])
            boot = np.median(ratio[rng.integers(0, repeats, size=(2000, repeats))], axis=1)
            speed[f"{candidate}_vs_{base}"] = {"median": float(np.median(ratio)),
                                               "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
    return {"correctness_vs_native_warp": checks, "unpacked_weights_equal": True,
            "timings": stats, "speedup": speed,
            "array_bytes": {"native": proj.weights.nbytes, "fused3": sum(x.nbytes for x in proj.parts),
                            "fused4": sum(x.nbytes for x in proj.parts4),
                            "planes3": sum(x.nbytes for x in proj.planes),
                            "separate_buffer": buffer.nbytes}}


def main():
    import cupy as cp
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/cuda-graphs.json"))
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--operations", type=int, default=16)
    args = p.parse_args()
    if args.repeats < 2 or args.operations < 1:
        p.error("Parâmetros inválidos")
    before = gpu_state()
    cuda = module()
    file = SafeFile(args.checkpoint)
    rng = np.random.default_rng(42)
    cases = {}
    specs = [("model.layers.0.mlp.gate_proj.weight", None),
             ("model.layers.0.self_attn.q_proj.weight", None),
             ("lm_head.weight", 32768)]
    for name, limit in specs:
        rows, cols = file.tensors[name]["shape"]
        if limit:
            rows = min(rows, limit)
        words = file.words(name)[:rows*cols]
        proj = Projection(words, rows, cols, cuda)
        proj.input.set(bf16(rng.standard_normal(cols)))
        cases[name] = {"shape": [rows, cols], "partial_tensor": bool(limit),
                       **measure(proj, args.repeats, args.operations)}
        del proj, words
        cp.get_default_memory_pool().free_all_blocks()
        print(name, {k: round(v["median_ms"], 4) for k, v in cases[name]["timings"].items()}, flush=True)
    file.close()
    report = {"gpu_before": before, "gpu_after": gpu_state(), "cupy": cp.__version__,
              "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "checkpoint_sha256": sha256(args.checkpoint),
              "repeats": args.repeats, "operations_per_graph": args.operations, "seed": 42,
              "method": "Eventos CUDA em stream não bloqueante. Cada grafo repete a mesma projeção. "
                        "Ordem alternada por rodada. Vetor BF16 sintético e saída FP32. "
                        "Pesos reutilizados entre operações, com possível efeito de cache. "
                        "O kernel nativo e os fundidos usam a mesma ordem de soma. "
                        "cuBLAS pode usar outra ordem. GPU compartilhada com outros processos.",
              "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(f"Relatório: {args.output}")


if __name__ == "__main__":
    main()

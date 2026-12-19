"""Mede uma projeção isolada com CUDA, eventos e ordem alternada."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from .gpu import Projection, module
from .safetensors import SafeFile
from .cli import sha256


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def gpu_state():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                                        "--format=csv"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "indisponível"


def compare(a, b):
    return {"bitwise_equal": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            "different_words": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
            "max_absolute_error": float(np.max(np.abs(a-b))),
            "relative_l2_error": float(np.linalg.norm(a.astype(np.float64)-b) / max(np.linalg.norm(a.astype(np.float64)), 1e-300))}


def benchmark(proj, repeats, warmups):
    import cupy as cp
    buffer = cp.empty_like(proj.weights)
    paths = {"native_warp": proj.run_native, "fused": proj.run_fused,
             "unpack_then_native": lambda: proj.run_separate(buffer), "cublas": proj.run_blas}
    outputs = {}
    for name, run in paths.items():
        run()
        cp.cuda.get_current_stream().synchronize()
        outputs[name] = proj.output.get()
    restored = buffer.get()
    expected = proj.weights.get()
    if not np.array_equal(restored, expected):
        raise RuntimeError("Reconstrução CUDA divergente")
    checks = {name: compare(outputs["native_warp"], out) for name, out in outputs.items()}
    if not checks["fused"]["bitwise_equal"] or not checks["unpack_then_native"]["bitwise_equal"]:
        raise RuntimeError("Projeção fundida divergente da referência com mesma ordem")
    for _ in range(warmups):
        for run in paths.values():
            run()
    cp.cuda.get_current_stream().synchronize()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    times = {name: [] for name in paths}
    names = list(paths)
    for i in range(repeats):
        order = names if i % 2 == 0 else names[::-1]
        for name in order:
            start.record()
            paths[name]()
            end.record()
            end.synchronize()
            times[name].append(float(cp.cuda.get_elapsed_time(start, end)))
    stats = {name: {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                    "min_ms": float(np.min(t)), "samples_ms": t} for name, t in times.items()}
    rng = np.random.default_rng(42)
    ratios = {}
    for name in ("native_warp", "unpack_then_native", "cublas"):
        ratio = np.asarray(times[name]) / np.asarray(times["fused"])
        bootstrap = np.median(ratio[rng.integers(0, repeats, size=(2000, repeats))], axis=1)
        ratios[name] = {"median_paired_speedup_fused": float(np.median(ratio)),
                        "bootstrap_95pct": np.percentile(bootstrap, [2.5, 97.5]).tolist()}
    return {"correctness_vs_native_warp": checks, "unpacked_weights_equal": True,
            "timings": stats, "speedup": ratios,
            "resident_bytes": {"native_weights": proj.weights.nbytes,
                               "compressed_weights_with_index": proj.compressed_bytes,
                               "separate_decompression_buffer": buffer.nbytes,
                               "input": proj.input.nbytes, "output": proj.output.nbytes}}


def main():
    import cupy as cp
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/cuda-projection.json"))
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--warmups", type=int, default=10)
    args = p.parse_args()
    if args.repeats < 2 or args.warmups < 1:
        p.error("Use ao menos 2 repetições e 1 aquecimento")
    before = gpu_state()
    cuda = module()
    rng = np.random.default_rng(42)
    file = SafeFile(args.checkpoint)
    cases = {}
    names = ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.self_attn.q_proj.weight"]
    for name in names:
        rows, cols = file.tensors[name]["shape"]
        proj = Projection(file.words(name), rows, cols, cuda)
        proj.input.set(bf16(rng.standard_normal(cols)))
        cases[name] = {"shape": [rows, cols], **benchmark(proj, args.repeats, args.warmups)}
        del proj
        cp.get_default_memory_pool().free_all_blocks()
    # Exercita escapes em todos os grupos e padrões de bits especiais.
    words = rng.integers(0, 65536, size=4*1024, dtype=np.uint16)
    words[:8] = [0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 1, 0xffff, 0x7fff]
    proj = Projection(words, 4, 1024, cuda, table=np.arange(7, dtype=np.uint8))
    proj.input.set(bf16(rng.standard_normal(1024)))
    buffer = cp.empty_like(proj.weights)
    proj.run_separate(buffer)
    if not np.array_equal(buffer.get(), words):
        raise RuntimeError("Reconstrução adversarial divergente")
    del buffer, proj
    cp.get_default_memory_pool().free_all_blocks()
    file.close()
    report = {"gpu_before": before, "gpu_after": gpu_state(), "cupy": cp.__version__,
              "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": sha256(args.checkpoint), "seed": 42,
              "warmups": args.warmups, "repeats": args.repeats,
              "method": "Um vetor BF16 sintético por matriz real. Saída FP32. Eventos CUDA alternados por rodada. "
                        "O kernel nativo usa a mesma ordem de acumulação do fundido. cuBLAS pode usar outra ordem. "
                        "O processo mantém múltiplas representações para validação. Bytes são alocações de arrays, não pico total de VRAM.",
              "gpu_state_isolation": "GPU compartilhada com outros processos observados. Tempos podem sofrer interferência.",
              "adversarial_unpack_equal": True, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"Relatório: {args.output}")
    for name, result in cases.items():
        print(name, {k: round(v["median_ms"], 4) for k, v in result["timings"].items()})


if __name__ == "__main__":
    main()

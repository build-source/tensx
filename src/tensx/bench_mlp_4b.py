"""Benchmark e perfilagem das projeções MLP do Qwen3-4B com controle de cache L2."""
from __future__ import annotations

import argparse
import gc
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .calibration import calibrate_shape, environment_metadata, launch_config, query_gpu_telemetry
from .container import read_manifest
from .gpu import cuda_stream, module
from .torch_cuda import read_parts

MLP_PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ALL_PROJECTIONS = (
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
)
DEFAULT_LAYERS = (0, 7, 14, 21, 28, 35)


def kernel_occupancy_sm89(func, block_threads: int) -> dict:
    """Estima ocupação teórica na RTX 4070 (SM 8.9: 65536 regs/SM, 48 warps/SM, 24 blocos/SM)."""
    regs = int(func.num_regs)
    shared = int(func.shared_size_bytes)
    max_tb = int(func.max_threads_per_block)
    warps_per_block = (block_threads + 31) // 32
    # Granularidade de alocação de registradores SM 8.x: 256 regs por warp
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    max_warps_by_regs = 65536 // max(regs_per_warp, 1)
    # SM 8.9 tem 4 sub-partições, 48 warps/SM (1536 threads/SM), 24 blocos/SM, 100 KiB shared/SM
    blocks_by_regs = max_warps_by_regs // warps_per_block
    blocks_by_warps = 48 // warps_per_block
    blocks_by_shared = (100 * 1024) // shared if shared > 0 else 24
    active_blocks = max(1, min(24, blocks_by_regs, blocks_by_warps, blocks_by_shared))
    active_warps = min(48, active_blocks * warps_per_block)
    return {
        "num_regs": regs,
        "shared_bytes": shared,
        "max_threads_per_block": max_tb,
        "block_threads": block_threads,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "theoretical_occupancy": active_warps / 48.0,
    }


def measure_projection(
    entries: dict,
    data,
    proj_path: str,
    layers: tuple[int, ...],
    cuda_mod,
    variants: list[tuple[str, str, str]],
    warmups: int = 5,
    repeats: int = 30,
):
    """Mede projeção em camadas alternadas (cold L2) e em 1 camada (warm L2), conferindo 0 diffs."""
    import torch
    import cupy as cp

    items = []
    byte_stats = []
    for layer in layers:
        name = f"model.layers.{layer}.{proj_path}"
        f, entry = entries[name + ".weight"]
        np_parts = read_parts(f, entry)
        n_weights = int(entry["shape"][0]) * int(entry["shape"][1])
        c_bytes, cd_bytes, esc_bytes, tbl_bytes, off_bytes = [int(a.nbytes) for a in np_parts]
        byte_stats.append({
            "layer": layer,
            "native_bytes": n_weights * 2,
            "common_bytes": c_bytes,
            "codes_bytes": cd_bytes,
            "escapes_bytes": esc_bytes,
            "table_bytes": tbl_bytes,
            "offsets_bytes": off_bytes,
            "total_tensx_bytes": c_bytes + cd_bytes + esc_bytes + tbl_bytes + off_bytes,
            "escape_rate": esc_bytes / n_weights,
        })
        cp_parts = tuple(cp.asarray(a) for a in np_parts)
        xs = torch.from_numpy(data[name + ".x"]).view(torch.bfloat16).cuda()
        ys = torch.from_numpy(data[name + ".y"]).view(torch.bfloat16).cuda()
        items.append((layer, cp_parts, xs, ys))

    rows, cols = entries[f"model.layers.{layers[0]}.{proj_path}.weight"][1]["shape"]
    tiles = rows * cols // 256
    cal = calibrate_shape(rows, cols, dtype=torch.bfloat16)
    strategy = cal["strategy"]
    if not cal["eligible"]:
        raise RuntimeError(f"Forma {rows}x{cols} não certificada: {cal}")

    unpack_vec = cuda_mod.get_function("unpack_vector")
    scratch = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda")
    out_buf = torch.empty(rows, dtype=torch.bfloat16, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cp.cuda.get_current_stream().synchronize()

    # Carrega pesos nativos reconstruídos (bit a bit validados contra cache real)
    native_weights = []
    with torch.cuda.stream(stream):
        ext = cuda_stream(stream)
        for layer, parts, xs, ys in items:
            w = torch.empty((rows, cols), dtype=torch.bfloat16, device="cuda")
            unpack_vec(((tiles + 3) // 4,), (128,), (*parts, np.uint64(w.data_ptr()), np.int32(tiles)), stream=ext)
            for vi in range(len(xs)):
                ref = torch.nn.functional.linear(xs[vi].view(1, 1, -1), w).flatten()
                if not torch.equal(ref.view(torch.uint16), ys[vi].view(torch.uint16)):
                    raise RuntimeError(f"F.linear divergiu do cache em camada {layer} prompt {vi}")
            native_weights.append(w)

        # Configura variantes fundidas (baseline e otimizadas)
        fused_runners = {}
        kernel_info = {}
        for label, k_w16, k_w32 in variants:
            kname = k_w32 if strategy == "w32" else k_w16
            if kname is None:
                continue
            fn = cuda_mod.get_function(kname)
            variant_name = "fused_opt" if label == "fused_opt" else "fused_exact"
            grid, block = launch_config(strategy, rows, variant=variant_name)
            kernel_info[label] = {"kernel": kname, **kernel_occupancy_sm89(fn, block[0])}

            # Validação bit a bit em TODAS as 6 camadas x 4 prompts reais!
            total_diffs = 0
            for (layer, parts, xs, ys), w in zip(items, native_weights):
                for vi in range(len(xs)):
                    fn(
                        grid,
                        block,
                        (*parts, np.uint64(xs[vi].data_ptr()), np.uint64(out_buf.data_ptr()),
                         np.int32(rows), np.int32(cols)),
                        stream=ext,
                    )
                    stream.synchronize()
                    diff = int((out_buf.view(torch.uint16) != ys[vi].view(torch.uint16)).sum().item())
                    total_diffs += diff
                    if diff:
                        raise RuntimeError(f"Variante {label} ({kname}) divergiu {diff} bits em camada {layer} prompt {vi}")
            fused_runners[label] = (fn, grid, block)

        def run_mode(mode_name: str, subset):
            for (layer, parts, xs, _), w in subset:
                v = xs[0].view(1, 1, -1)
                if mode_name == "linear":
                    torch.nn.functional.linear(v, w)
                elif mode_name == "unpack_vector+linear":
                    unpack_vec(
                        ((tiles + 3) // 4,),
                        (128,),
                        (*parts, np.uint64(scratch.data_ptr()), np.int32(tiles)),
                        stream=ext,
                    )
                    torch.nn.functional.linear(v, scratch)
                else:
                    fn, grid, block = fused_runners[mode_name]
                    fn(
                        grid,
                        block,
                        (*parts, np.uint64(xs[0].data_ptr()), np.uint64(out_buf.data_ptr()),
                         np.int32(rows), np.int32(cols)),
                        stream=ext,
                    )

        mode_names = ["linear", "unpack_vector+linear"] + list(fused_runners.keys())
        all_pairs = list(zip(items, native_weights))

        def bench_regime(subset, use_graph: bool, inner_reps: int):
            if use_graph:
                executors = {}
                for m in mode_names:
                    for _ in range(3):
                        run_mode(m, subset)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        run_mode(m, subset)
                    executors[m] = g.replay
            else:
                executors = {m: (lambda mm=m: run_mode(mm, subset)) for m in mode_names}

            for _ in range(warmups):
                for m in mode_names:
                    executors[m]()
            stream.synchronize()

            samples = {m: [] for m in mode_names}
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for i in range(repeats):
                order = mode_names[i % len(mode_names):] + mode_names[:i % len(mode_names)]
                if i % 2 == 1:
                    order = order[::-1]
                for m in order:
                    a.record(stream)
                    for _ in range(inner_reps):
                        executors[m]()
                    b.record(stream)
                    b.synchronize()
                    samples[m].append(a.elapsed_time(b) * 1000.0 / (inner_reps * len(subset)))

            med = {m: float(np.median(samples[m])) for m in mode_names}
            p95 = {m: float(np.percentile(samples[m], 95)) for m in mode_names}
            ref_med = med["linear"]
            speedup = {m: float(ref_med / med[m]) for m in mode_names}
            return {"median_us": med, "p95_us": p95, "speedup_vs_linear": speedup}

        # 1) Cold L2 via CUDA Graph (6 camadas alternadas = ~299 MB BF16 >> 36 MiB L2)
        cold_graph = bench_regime(all_pairs, use_graph=True, inner_reps=2)
        # 2) Cold L2 Eager (inclui custo real de lançamento Python/CuPy/PyTorch)
        cold_eager = bench_regime(all_pairs, use_graph=False, inner_reps=1)
        # 3) Warm L2 via CUDA Graph (1 camada = 49.8 MB, parcialmente residente em L2)
        warm_graph = bench_regime(all_pairs[:1], use_graph=True, inner_reps=8)

    # Limpa VRAM antes da próxima projeção
    del native_weights, items, scratch, out_buf
    gc.collect()
    torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()

    mean_native = float(np.mean([s["native_bytes"] for s in byte_stats]))
    mean_tensx = float(np.mean([s["total_tensx_bytes"] for s in byte_stats]))
    mean_esc = float(np.mean([s["escape_rate"] for s in byte_stats]))
    bw_cold_graph_gbps = {}
    for m, us in cold_graph["median_us"].items():
        logical_b = mean_native if m == "linear" else mean_tensx
        bw_cold_graph_gbps[m] = {
            "effective_native_gbps": mean_native / (us * 1e3),
            "physical_read_gbps": logical_b / (us * 1e3),
        }

    return {
        "shape": [rows, cols],
        "strategy": strategy,
        "layers": list(layers),
        "bitwise_verified_all_layers_prompts": True,
        "bytes_summary": {
            "mean_native_bytes": mean_native,
            "mean_tensx_bytes": mean_tensx,
            "size_reduction": 1.0 - mean_tensx / mean_native,
            "mean_escape_rate": mean_esc,
            "per_layer": byte_stats,
        },
        "kernel_occupancy": kernel_info,
        "cold_l2_graph": cold_graph,
        "cold_l2_eager": cold_eager,
        "warm_l2_graph": warm_graph,
        "bandwidth_cold_graph": bw_cold_graph_gbps,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path, default=Path("data/artifacts/qwen3-4b-tensx"), nargs="?")
    p.add_argument("--cache", type=Path, default=Path("data/benchmarks/4b-activations.npz"))
    p.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS))
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--include-opt", action="store_true", help="Inclui variante otimizada fused_opt")
    p.add_argument("--all-projections", action="store_true", help="Mede todas as 7 projeções além das 3 MLPs")
    p.add_argument("--output", type=Path, default=Path("reports/bench-mlp-4b-baseline.json"))
    args = p.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    cuda_mod = module()

    variants = [("fused_exact", "fused_exact_w16", "fused_exact_w32")]
    if args.include_opt:
        variants.append(("fused_opt", "fused_opt_w16", "fused_opt_w32"))

    projections = ALL_PROJECTIONS if args.all_projections else MLP_PROJECTIONS
    results = {}
    telemetry_start = query_gpu_telemetry()
    with ExitStack() as stack, torch.inference_mode():
        data = stack.enter_context(np.load(args.cache))
        entries = {}
        for path in sorted(args.bundle.glob("*.tensx")):
            f = stack.enter_context(path.open("rb"))
            for e in read_manifest(f)["segments"]:
                if e["name"]:
                    entries[e["name"]] = (f, e)
        for proj in projections:
            print(f"Medindo {proj} em {len(args.layers)} camadas...", flush=True)
            results[proj] = measure_projection(
                entries, data, proj, tuple(args.layers), cuda_mod, variants, args.warmups, args.repeats
            )
            cg = results[proj]["cold_l2_graph"]["median_us"]
            sp = results[proj]["cold_l2_graph"]["speedup_vs_linear"]
            print(f"  {proj} cold-graph (us): " + ", ".join(f"{k}={v:.2f} ({sp[k]:.3f}x)" for k, v in cg.items()), flush=True)

    report = {
        "bundle": str(args.bundle),
        "cache": str(args.cache),
        "layers": args.layers,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "environment": environment_metadata(attn_implementation="eager", seed=42),
        "telemetry_start": telemetry_start,
        "telemetry_end": query_gpu_telemetry(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Relatório salvo em {args.output}", flush=True)


if __name__ == "__main__":
    main()

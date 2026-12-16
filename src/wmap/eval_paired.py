"""Avaliação P2 pareada AB/BA com uma versão residente por vez, telemetria e picos separados."""
from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from .calibration import checkpoint_hashes, environment_metadata, query_gpu_telemetry
from .container import restore, restore_resources
from .model_bundle import restore_model
from .torch_cuda import VALID_MODES, collect_call_stats, install, reset_call_stats


def _to_device_model(model, installed, device: str):
    """Move modelo e partes compactas CuPy entre CPU e GPU garantindo residência única."""
    import torch
    import cupy as cp

    if device == "cuda":
        if installed is not None and "cpu_parts" in installed:
            pool = installed["pool"]
            with cp.cuda.using_allocator(pool.malloc):
                gpu_cache = {}
                for mod, cpu_key in installed["mod_keys"]:
                    if cpu_key not in gpu_cache:
                        gpu_cache[cpu_key] = tuple(cp.asarray(a) for a in installed["cpu_parts"][cpu_key])
                    mod.parts = gpu_cache[cpu_key]
            cp.cuda.get_current_stream().synchronize()
        model.to("cuda")
        torch.cuda.synchronize()
    else:
        model.to("cpu")
        if installed is not None:
            for mod, _ in installed["mod_keys"]:
                mod.parts = None
                if hasattr(mod, "_unit_out"):
                    mod._unit_out = None
            installed["pool"].free_all_blocks()
        gc.collect()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.synchronize()


def _prepare_pair_models(original: Path, bundle: Path, cand_mode: str, tmp_root: Path):
    """Carrega modelo nativo e candidato em CPU (1 única vez) com hashes conferidos."""
    import torch
    import cupy as cp
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(original, local_files_only=True)
    m_native = AutoModelForCausalLM.from_pretrained(
        original, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()

    if bundle.is_dir():
        cand_path = tmp_root / "restored-model"
        restore_model(bundle, cand_path)
    else:
        cand_path = tmp_root / "restored-single"
        cand_path.mkdir(parents=True, exist_ok=True)
        restore(bundle, cand_path / "model.safetensors")
        restore_resources(bundle, cand_path / "assets")
        for asset in (cand_path / "assets").iterdir():
            (cand_path / asset.name).symlink_to(asset)

    m_cand = AutoModelForCausalLM.from_pretrained(
        cand_path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    installed = install(m_cand, bundle, cand_mode)

    # Salva cópia em CPU das partes compactas (preservando compartilhamento de tied head!)
    # para mover para GPU sob demanda sem manter dois modelos residentes simultaneamente.
    cpu_parts = {}
    mod_keys = []
    for mod in m_cand.modules():
        if hasattr(mod, "parts") and mod.parts is not None:
            key = id(mod.parts)
            if key not in cpu_parts:
                cpu_parts[key] = tuple(cp.asnumpy(a) for a in mod.parts)
            mod_keys.append((mod, key))
    installed["cpu_parts"] = cpu_parts
    installed["mod_keys"] = mod_keys
    _to_device_model(m_cand, installed, "cpu")
    return tokenizer, m_native, m_cand, installed


def _run_eager_once(model, ids, tokens: int, pool_bytes: int):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    load_alloc = torch.cuda.memory_allocated()

    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    kv = out.past_key_values
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    prefill_peak = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    gen = [tok]
    lats = []
    t1 = time.perf_counter()
    for _ in range(tokens - 1):
        ts = time.perf_counter()
        out = model(input_ids=tok, past_key_values=kv, use_cache=True, logits_to_keep=1)
        tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        kv = out.past_key_values
        gen.append(tok)
        torch.cuda.synchronize()
        lats.append(time.perf_counter() - ts)
    decode_s = time.perf_counter() - t1
    decode_peak = torch.cuda.max_memory_allocated()
    gen_ids = torch.cat(gen, dim=1).cpu().tolist()[0]
    del kv, out, gen
    return {
        "prefill_seconds": prefill_s,
        "decode_seconds": decode_s,
        "token_latencies_seconds": lats,
        "load_allocated_combined_bytes": load_alloc + pool_bytes,
        "prefill_peak_combined_bytes": prefill_peak + pool_bytes,
        "decode_peak_combined_bytes": decode_peak + pool_bytes,
        "overall_peak_combined_bytes": max(load_alloc, prefill_peak, decode_peak) + pool_bytes,
        "generated_ids": gen_ids,
    }


def _build_graph_runner(model, ids, tokens: int):
    """Constrói runner CUDA Graph com avanço real de cache KV, máscara, posição e token."""
    import torch
    from transformers.cache_utils import StaticCache

    plen = ids.shape[1]
    max_len = plen + tokens
    device = ids.device
    min_val = torch.finfo(torch.bfloat16).min

    cache = StaticCache(config=model.config, max_cache_len=max_len)
    prefill_mask = torch.full((1, 1, plen, max_len), min_val, dtype=torch.bfloat16, device=device)
    tri = torch.triu(torch.ones((plen, plen), dtype=torch.bool, device=device), diagonal=1)
    prefill_mask[0, 0, :, :plen] = torch.where(tri, min_val, torch.tensor(0.0, dtype=torch.bfloat16, device=device))
    prefill_cpos = torch.arange(plen, dtype=torch.long, device=device)

    dec_input = torch.zeros((1, 1), dtype=torch.long, device=device)
    dec_cpos = torch.tensor([plen], dtype=torch.long, device=device)
    dec_pos = torch.tensor([[plen]], dtype=torch.long, device=device)
    dec_mask = torch.full((1, 1, 1, max_len), min_val, dtype=torch.bfloat16, device=device)
    dec_mask[0, 0, 0, : plen + 1] = 0.0

    # Inicialização lazy de StaticCache fora da captura
    _ = model(
        input_ids=ids,
        attention_mask=prefill_mask,
        cache_position=prefill_cpos,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _ = model(
                input_ids=dec_input,
                attention_mask=dec_mask,
                position_ids=dec_pos,
                cache_position=dec_cpos,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dec_mask.index_fill_(3, dec_cpos, 0.0)
            out_g = model(
                input_ids=dec_input,
                attention_mask=dec_mask,
                position_ids=dec_pos,
                cache_position=dec_cpos,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            next_tok = out_g.logits[:, -1].argmax(dim=-1, keepdim=True)
            dec_input.copy_(next_tok)
            dec_cpos.add_(1)
            dec_pos.add_(1)
    torch.cuda.current_stream().wait_stream(stream)
    gen_buf = torch.empty(tokens, dtype=torch.long, device=device)

    def run_once(pool_bytes: int):
        for layer in cache.layers:
            layer.keys.zero_()
            layer.values.zero_()
        dec_mask.fill_(min_val)
        dec_mask[0, 0, 0, :plen] = 0.0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        load_alloc = torch.cuda.memory_allocated()

        t0 = time.perf_counter()
        out0 = model(
            input_ids=ids,
            attention_mask=prefill_mask,
            cache_position=prefill_cpos,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        tok0 = out0.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        prefill_peak = torch.cuda.max_memory_allocated()

        gen_buf[0] = tok0[0, 0]
        dec_input.copy_(tok0)
        dec_cpos.fill_(plen)
        dec_pos.fill_(plen)
        stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        lats = []
        t1 = time.perf_counter()
        with torch.cuda.stream(stream):
            for s in range(tokens - 1):
                ts = time.perf_counter()
                graph.replay()
                gen_buf[s + 1] = dec_input[0, 0]
                stream.synchronize()
                lats.append(time.perf_counter() - ts)
        decode_s = time.perf_counter() - t1
        decode_peak = torch.cuda.max_memory_allocated()
        return {
            "prefill_seconds": prefill_s,
            "decode_seconds": decode_s,
            "token_latencies_seconds": lats,
            "load_allocated_combined_bytes": load_alloc + pool_bytes,
            "prefill_peak_combined_bytes": prefill_peak + pool_bytes,
            "decode_peak_combined_bytes": decode_peak + pool_bytes,
            "overall_peak_combined_bytes": max(load_alloc, prefill_peak, decode_peak) + pool_bytes,
            "generated_ids": gen_buf.cpu().tolist(),
        }

    return run_once, (cache, prefill_mask, prefill_cpos, dec_input, dec_cpos, dec_pos, dec_mask, graph, gen_buf)


def _paired_summary(nat_samples, cand_samples, tokens: int):
    rng = np.random.default_rng(42)
    nat_dec = np.array([s["decode_seconds"] for s in nat_samples])
    cand_dec = np.array([s["decode_seconds"] for s in cand_samples])
    nat_pre = np.array([s["prefill_seconds"] for s in nat_samples])
    cand_pre = np.array([s["prefill_seconds"] for s in cand_samples])
    nat_lat = np.array([t for s in nat_samples for t in s["token_latencies_seconds"]])
    cand_lat = np.array([t for s in cand_samples for t in s["token_latencies_seconds"]])

    paired_ratios = nat_dec / cand_dec
    idx = rng.integers(0, len(paired_ratios), size=(10000, len(paired_ratios)))
    boot_ratio_of_medians = np.median(nat_dec[idx], axis=1) / np.median(cand_dec[idx], axis=1)
    boot_median_of_ratios = np.median(paired_ratios[idx], axis=1)

    nat_tps = float((tokens - 1) / np.median(nat_dec))
    cand_tps = float((tokens - 1) / np.median(cand_dec))
    nat_ttft = float(np.median(nat_pre) * 1000)
    cand_ttft = float(np.median(cand_pre) * 1000)
    nat_p95 = float(np.percentile(nat_lat, 95) * 1000)
    cand_p95 = float(np.percentile(cand_lat, 95) * 1000)

    nat_load = max(s["load_allocated_combined_bytes"] for s in nat_samples)
    cand_load = max(s["load_allocated_combined_bytes"] for s in cand_samples)
    nat_prefill_pk = max(s["prefill_peak_combined_bytes"] for s in nat_samples)
    cand_prefill_pk = max(s["prefill_peak_combined_bytes"] for s in cand_samples)
    nat_dec_pk = max(s["decode_peak_combined_bytes"] for s in nat_samples)
    cand_dec_pk = max(s["decode_peak_combined_bytes"] for s in cand_samples)
    nat_ov_pk = max(s["overall_peak_combined_bytes"] for s in nat_samples)
    cand_ov_pk = max(s["overall_peak_combined_bytes"] for s in cand_samples)

    ids_all_equal = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(nat_samples, cand_samples))
    nat_consistent = all(a["generated_ids"] == nat_samples[0]["generated_ids"] for a in nat_samples)

    return {
        "pairs": len(nat_samples),
        "ids_all_equal": ids_all_equal,
        "native_internally_consistent": nat_consistent,
        "native": {
            "decode_tokens_per_second": nat_tps,
            "ttft_median_ms": nat_ttft,
            "token_p95_ms": nat_p95,
            "load_allocated_bytes": nat_load,
            "prefill_peak_bytes": nat_prefill_pk,
            "decode_peak_bytes": nat_dec_pk,
            "overall_peak_bytes": nat_ov_pk,
        },
        "candidate": {
            "decode_tokens_per_second": cand_tps,
            "ttft_median_ms": cand_ttft,
            "token_p95_ms": cand_p95,
            "load_allocated_bytes": cand_load,
            "prefill_peak_bytes": cand_prefill_pk,
            "decode_peak_bytes": cand_dec_pk,
            "overall_peak_bytes": cand_ov_pk,
        },
        "comparison": {
            "decode_speedup_ratio_of_medians": float(cand_tps / nat_tps),
            "decode_speedup_paired_ci95": np.percentile(boot_ratio_of_medians, [2.5, 97.5]).tolist(),
            "decode_speedup_median_of_paired_ratios": float(np.median(paired_ratios)),
            "decode_speedup_median_of_ratios_ci95": np.percentile(boot_median_of_ratios, [2.5, 97.5]).tolist(),
            "ttft_regression": float(cand_ttft / nat_ttft - 1.0),
            "p95_regression": float(cand_p95 / nat_p95 - 1.0),
            "load_vram_reduction": float(1.0 - cand_load / nat_load),
            "prefill_peak_reduction": float(1.0 - cand_prefill_pk / nat_prefill_pk),
            "decode_peak_reduction": float(1.0 - cand_dec_pk / nat_dec_pk),
            "overall_peak_reduction": float(1.0 - cand_ov_pk / nat_ov_pk),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--mode", choices=list(VALID_MODES), default="fused_opt_tied")
    p.add_argument("--executor", choices=["eager", "graph"], default="eager")
    p.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--output", type=Path, default=Path("reports/eval-paired-p2.json"))
    args = p.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    env_meta = environment_metadata(attn_implementation="eager", seed=42)
    ckpt_meta = checkpoint_hashes(args.original)
    telemetry_start = query_gpu_telemetry()

    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        tokenizer, m_nat, m_cand, installed = _prepare_pair_models(args.original, args.bundle, args.mode, Path(tmp))

        # Texto pouco repetitivo variado para o benchmark longo (evitando repetir 1 frase curta)
        rich_text = (
            "A engenharia de compiladores para redes neurais busca explorar padrões estruturais dos pesos sem alterar "
            "a semântica numérica da inferência. Em arquiteturas modernas de GPUs, o gargalo durante a decodificação "
            "de lote unitário reside na largura de banda entre a memória DRAM e os multiprocessadores. Quando cada "
            "parâmetro em formato bfloat16 ocupa dezesseis bits, o expoente de oito bits apresenta baixa entropia "
            "em matrizes treinadas, permitindo codificação compacta com acesso paralelo por bloco. "
            "No entanto, qualquer ganho de tráfego só se traduz em menor tempo de parede se o custo de reconstrução "
            "em registradores, o alinhamento de leituras vetorizadas e a ocupação de warps não introduzirem esperas "
            "superiores à economia de leitura. Além disso, a validação rigorosa exige preservar bit a bit a ordem das "
            "somas em ponto flutuante e o arredondamento final, conferindo logits, tokens e cache KV em pontos fixos. "
        )
        base_ids = tokenizer(rich_text, return_tensors="pt").input_ids

        scenarios = {}
        with torch.inference_mode():
            for length in args.lengths:
                ids_cpu = base_ids.repeat(1, (length + base_ids.shape[1] - 1) // base_ids.shape[1])[:, :length].contiguous()
                nat_samples, cand_samples = [], []
                telemetry_trace = []
                cand_call_stats = None

                # Aquecimento inicial (5 aquecimentos por modo, 1 residente por vez)
                print(f"[L={length}, {args.executor}] Aquecendo native ({args.warmups}x)...", flush=True)
                _to_device_model(m_nat, None, "cuda")
                ids_gpu = ids_cpu.cuda()
                if args.executor == "graph":
                    run_fn, refs = _build_graph_runner(m_nat, ids_gpu, args.tokens)
                    for _ in range(args.warmups):
                        run_fn(0)
                    del run_fn, refs
                else:
                    for _ in range(args.warmups):
                        _run_eager_once(m_nat, ids_gpu, args.tokens, 0)
                del ids_gpu
                _to_device_model(m_nat, None, "cpu")

                print(f"[L={length}, {args.executor}] Aquecendo {args.mode} ({args.warmups}x)...", flush=True)
                _to_device_model(m_cand, installed, "cuda")
                ids_gpu = ids_cpu.cuda()
                pool_b = installed["pool"].used_bytes()
                if args.executor == "graph":
                    run_fn, refs = _build_graph_runner(m_cand, ids_gpu, args.tokens)
                    for _ in range(args.warmups):
                        run_fn(pool_b)
                    del run_fn, refs
                else:
                    for _ in range(args.warmups):
                        _run_eager_once(m_cand, ids_gpu, args.tokens, pool_b)
                del ids_gpu
                _to_device_model(m_cand, installed, "cpu")

                # Pares alternados AB / BA
                print(f"[L={length}, {args.executor}] Executando {args.pairs} pares alternados AB/BA...", flush=True)
                reset_call_stats(m_cand)
                for pair_idx in range(args.pairs):
                    order = ("native", "cand") if pair_idx % 2 == 0 else ("cand", "native")
                    for who in order:
                        if who == "native":
                            _to_device_model(m_nat, None, "cuda")
                            ids_gpu = ids_cpu.cuda()
                            if args.executor == "graph":
                                run_fn, refs = _build_graph_runner(m_nat, ids_gpu, args.tokens)
                                res = run_fn(0)
                                del run_fn, refs
                            else:
                                res = _run_eager_once(m_nat, ids_gpu, args.tokens, 0)
                            del ids_gpu
                            nat_samples.append(res)
                            _to_device_model(m_nat, None, "cpu")
                        else:
                            _to_device_model(m_cand, installed, "cuda")
                            ids_gpu = ids_cpu.cuda()
                            pool_b = installed["pool"].used_bytes()
                            if args.executor == "graph":
                                run_fn, refs = _build_graph_runner(m_cand, ids_gpu, args.tokens)
                                res = run_fn(pool_b)
                                del run_fn, refs
                            else:
                                res = _run_eager_once(m_cand, ids_gpu, args.tokens, pool_b)
                            del ids_gpu
                            cand_samples.append(res)
                            cand_call_stats = collect_call_stats(m_cand)
                            _to_device_model(m_cand, installed, "cpu")
                    if (pair_idx + 1) % 10 == 0 or pair_idx == 0:
                        tel = query_gpu_telemetry()
                        telemetry_trace.append({"pair": pair_idx + 1, **tel})
                        print(
                            f"  par {pair_idx+1}/{args.pairs} | temp={tel.get('temperature_c')}C "
                            f"clk={tel.get('graphics_clock_mhz')}MHz",
                            flush=True,
                        )

                if args.mode.startswith("fused") and (not cand_call_stats or cand_call_stats["fused_calls"] == 0):
                    raise RuntimeError(f"Modo {args.mode} não executou chamadas fundidas!")

                summary = _paired_summary(nat_samples, cand_samples, args.tokens)
                summary["call_stats"] = cand_call_stats
                summary["telemetry_trace"] = telemetry_trace
                scenarios[str(length)] = summary
                cmp = summary["comparison"]
                print(
                    f"==> L={length}: speedup={cmp['decode_speedup_ratio_of_medians']:.3f}x "
                    f"CI95={cmp['decode_speedup_paired_ci95']} | "
                    f"nat={summary['native']['decode_tokens_per_second']:.2f} vs "
                    f"cand={summary['candidate']['decode_tokens_per_second']:.2f} tok/s | "
                    f"ΔTTFT={cmp['ttft_regression']:.1%} Δp95={cmp['p95_regression']:.1%} "
                    f"ΔloadVRAM={cmp['load_vram_reduction']:.1%} ΔpeakVRAM={cmp['overall_peak_reduction']:.1%}",
                    flush=True,
                )

    report = {
        "model": str(args.original),
        "bundle": str(args.bundle),
        "candidate_mode": args.mode,
        "executor": args.executor,
        "tokens": args.tokens,
        "warmups": args.warmups,
        "pairs": args.pairs,
        "environment": env_meta,
        "checkpoint": ckpt_meta,
        "telemetry_start": telemetry_start,
        "telemetry_end": query_gpu_telemetry(),
        "tied_head_compressed": installed.get("tied_head_compressed", False),
        "calibrations": installed.get("calibrations", {}),
        "scenarios": scenarios,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Relatório salvo em {args.output}", flush=True)


if __name__ == "__main__":
    main()

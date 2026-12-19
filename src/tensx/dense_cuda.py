"""Avaliação CUDA ponta a ponta do modelo denso com pesos TensX."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from .calibration import checkpoint_hashes, environment_metadata, query_gpu_telemetry
from .torch_cuda import VALID_MODES, collect_call_stats, reset_call_stats

ALL_MODES = ("native",) + VALID_MODES


def worker(args):
    import torch
    import cupy as cp
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .container import restore, restore_resources
    from .torch_cuda import install
    from .model_bundle import restore_model
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA indisponível")
    args.workdir.mkdir(parents=True, exist_ok=True)
    free_start, total = torch.cuda.mem_get_info()
    telemetry_start = query_gpu_telemetry()
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        path = args.original
        if args.worker != "native":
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
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True).eval()
        installed = install(model, args.bundle, args.worker) if args.worker != "native" else None
        model.to("cuda")
        torch.cuda.synchronize()
    pool = installed["pool"] if installed else None
    pool_bytes = pool.used_bytes() if pool else 0
    tests = {}
    cases = [
        ("portugues", "Explique como funciona a memória de um computador."),
        ("codigo", "Escreva uma função Python que ordena uma lista de números."),
        ("matematica", "Calcule 17 vezes 23 e mostre o resultado."),
        ("json", 'Responda em JSON com os campos "cidade" e "populacao" para Recife.'),
    ]

    def sync():
        torch.cuda.synchronize()

    def generation(ids, tokens):
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        cache = out.past_key_values
        sync()
        prefill = time.perf_counter()-start
        generated = [token]
        latencies = []
        start = time.perf_counter()
        for _ in range(tokens-1):
            step = time.perf_counter()
            out = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            cache = out.past_key_values
            generated.append(token)
            sync()
            latencies.append(time.perf_counter()-step)
        decode = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        return {"prefill_seconds": prefill, "decode_seconds": decode,
                "token_latencies_seconds": latencies, "torch_peak_allocated_bytes": peak,
                "torch_peak_reserved_bytes": reserved, "cupy_live_bytes": pool_bytes,
                "generated_ids": torch.cat(generated, dim=1).cpu().tolist()}

    def trace_decode(ids, steps=8):
        # A sequência fornecida é fixa para que a comparação dos logits use as mesmas entradas.
        continuation = tokenizer(" exemplo de resposta com números e palavras.", return_tensors="pt").input_ids.to("cuda")
        continuation = continuation.repeat(1, (steps+continuation.shape[1]-1)//continuation.shape[1])
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        hashes = []
        for step in range(steps):
            raw = out.logits.contiguous().view(torch.uint8).cpu().numpy()
            hashes.append(hashlib.sha256(raw).hexdigest())
            if step+1 < steps:
                out = model(input_ids=continuation[:, step:step+1], past_key_values=out.past_key_values,
                            use_cache=True, logits_to_keep=1)
        return hashes, out.logits[0, -1].float().cpu().numpy()

    reset_call_stats(model)
    with torch.inference_mode():
        for name, prompt in cases:
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
            logits = model(input_ids=ids, use_cache=False).logits
            raw = logits.contiguous().view(torch.uint8).cpu().numpy()
            digest = hashlib.sha256(raw).hexdigest()
            last = logits[0, -1].float().cpu().numpy()
            np.save(args.workdir/(args.worker+"-"+name+".npy"), last)
            del logits, raw, last
            decode_hashes, decode_last = trace_decode(ids)
            np.save(args.workdir/(args.worker+"-"+name+"-decode.npy"), decode_last)
            gen = generation(ids, args.tokens)
            tests[name] = {"input_ids": ids.cpu().tolist(), "logits_sha256": digest,
                           "decode_logits_sha256": decode_hashes, "generated_ids": gen["generated_ids"]}
            print(f"{args.worker} fidelidade {name}", flush=True)
        fidelity_stats = collect_call_stats(model)
        reset_call_stats(model)
        timings = {}
        base = tokenizer("Usuário: Explique os passos de uma análise de dados. Assistente: Primeiro examinamos os dados. ",
                         return_tensors="pt").input_ids
        for length in args.lengths:
            ids = base.repeat(1, (length+base.shape[1]-1)//base.shape[1])[:, :length].contiguous().to("cuda")
            for _ in range(args.warmups):
                generation(ids, args.tokens)
            samples = []
            for i in range(args.repeats):
                samples.append(generation(ids, args.tokens))
                if (i+1) % 10 == 0:
                    print(f"{args.worker} {length} tokens {i+1}/{args.repeats}", flush=True)
            timings[str(length)] = samples
        timing_stats = collect_call_stats(model)

    if args.worker.startswith("fused") and timing_stats["fused_calls"] == 0:
        raise RuntimeError(f"Modo {args.worker} executou integralmente em fallback (0 chamadas fundidas)")

    result = {
        "mode": args.worker,
        "environment": environment_metadata(attn_implementation="eager", seed=42),
        "checkpoint": checkpoint_hashes(args.original),
        "telemetry_start": telemetry_start,
        "telemetry_end": query_gpu_telemetry(),
        "torch": torch.__version__,
        "cupy": cp.__version__,
        "gpu": torch.cuda.get_device_name(),
        "free_start_bytes": free_start,
        "total_bytes": total,
        "free_end_bytes": torch.cuda.mem_get_info()[0],
        "cupy_live_bytes": pool_bytes,
        "replaced_linears": installed["replaced_linears"] if installed else 0,
        "eligible_fused_exact": installed["eligible_fused_exact"] if installed else 0,
        "strategies": installed["strategies"] if installed else {},
        "calibrations": installed["calibrations"] if installed else {},
        "fidelity_call_stats": fidelity_stats,
        "timing_call_stats": timing_stats,
        "fidelity": tests,
        "timings": timings,
    }
    (args.workdir/(args.worker+".json")).write_text(json.dumps(result)+"\n")


def summarize(raw, tokens):
    out = {}
    for length, samples in raw["timings"].items():
        pre = np.array([x["prefill_seconds"] for x in samples])
        dec = np.array([x["decode_seconds"] for x in samples])
        per = np.array([t for x in samples for t in x["token_latencies_seconds"]])
        out[length] = {"ttft_median_ms": float(np.median(pre)*1000),
                        "prefill_tokens_per_second": float(int(length)/np.median(pre)),
                        "decode_tokens_per_second": float((tokens-1)/np.median(dec)),
                        "token_p95_ms": float(np.percentile(per, 95)*1000),
                        "peak_allocated_combined_bytes": max(x["torch_peak_allocated_bytes"]+x["cupy_live_bytes"] for x in samples),
                        "peak_torch_reserved_bytes": max(x["torch_peak_reserved_bytes"] for x in samples),
                        "ttft_samples_seconds": pre.tolist(), "decode_samples_seconds": dec.tolist()}
    return out


def orchestrate(args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    modes = list(dict.fromkeys(args.modes))
    if "native" not in modes:
        modes = ["native"] + modes
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in modes:
        cmd = [sys.executable, "-m", "tensx.dense_cuda", str(args.original), str(args.bundle),
               "--worker", mode, "--workdir", str(args.workdir), "--tokens", str(args.tokens),
               "--warmups", str(args.warmups), "--repeats", str(args.repeats),
               "--lengths", *map(str, args.lengths)]
        subprocess.run(cmd, env=env, check=True)
    raw = {mode: json.loads((args.workdir/(mode+".json")).read_text()) for mode in modes}
    checks = {}
    for mode in modes:
        if mode == "native":
            continue
        checks[mode] = {}
        for name, ref in raw["native"]["fidelity"].items():
            actual = raw[mode]["fidelity"][name]
            a = np.load(args.workdir/("native-"+name+".npy"))
            b = np.load(args.workdir/(mode+"-"+name+".npy"))
            da = np.load(args.workdir/("native-"+name+"-decode.npy"))
            db = np.load(args.workdir/(mode+"-"+name+"-decode.npy"))
            checks[mode][name] = {"input_equal": ref["input_ids"] == actual["input_ids"],
                                  "decode_logits_bitwise_equal": ref["decode_logits_sha256"] == actual["decode_logits_sha256"],
                                  "decode_last_logit_max_absolute_error": float(np.max(np.abs(da-db))),
                                  "logits_bitwise_equal": ref["logits_sha256"] == actual["logits_sha256"],
                                  "tokens_equal": ref["generated_ids"] == actual["generated_ids"],
                                  "last_logit_max_absolute_error": float(np.max(np.abs(a-b)))}
    report = {"model": str(args.original), "bundle": str(args.bundle), "tokens": args.tokens,
              "warmups": args.warmups, "repeats": args.repeats, "modes_order": modes, "checks": checks,
              "modes": {m: {"gpu": r["gpu"], "torch": r["torch"], "cupy": r["cupy"],
                             "environment": r.get("environment"),
                             "checkpoint": r.get("checkpoint"),
                             "free_start_bytes": r["free_start_bytes"],
                             "replaced_linears": r["replaced_linears"],
                             "eligible_fused_exact": r.get("eligible_fused_exact", 0),
                             "strategies": r.get("strategies", {}),
                             "fidelity_call_stats": r.get("fidelity_call_stats"),
                             "timing_call_stats": r.get("timing_call_stats"),
                             "cupy_live_bytes": r["cupy_live_bytes"],
                             "timings": summarize(r, args.tokens)} for m, r in raw.items()},
              "method": "Processos separados por modo, GPU compartilhada. Sincronização por token e tempos de parede. "
                        "Pico combinado soma memória alocada PyTorch e pool vivo CuPy. Contexto CUDA e outros processos excluídos. "
                        "Prefill compacto descompacta cada matriz temporariamente. Modos fundidos usam calibração automática de redução."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(f"Relatório: {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--worker", choices=list(ALL_MODES))
    p.add_argument("--modes", nargs="+", choices=list(ALL_MODES), default=["native", "unpack", "fused_exact"])
    p.add_argument("--workdir", type=Path, default=Path("data/benchmarks/dense-cuda"))
    p.add_argument("--output", type=Path, default=Path("reports/dense-cuda-e2e.json"))
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    args = p.parse_args()
    if args.tokens < 2 or args.warmups < 1 or args.repeats < 2 or min(args.lengths) < 1:
        p.error("Parâmetros de medição inválidos")
    if args.worker:
        worker(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()

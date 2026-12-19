"""Benchmark experimental de decode com cache estático e CUDA Graphs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np


def worker(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
    from .container import restore, restore_resources
    from .model_bundle import restore_model
    from .torch_cuda import install
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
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
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                    attn_implementation="eager", local_files_only=True).eval()
        installed = install(model, args.bundle, "unpack") if args.mode == "unpack" else None
        model.to("cuda")
        torch.cuda.synchronize()
    base = tok("Explique os passos de uma análise de dados. ", return_tensors="pt").input_ids
    ids = base.repeat(1, (args.length+base.shape[1]-1)//base.shape[1])[:, :args.length].contiguous().cuda()
    token = base[:, :1].contiguous().cuda()
    position = torch.tensor([args.length], dtype=torch.long, device="cuda")
    mask = {"full_attention": torch.zeros((1, 1, 1, args.length+1),
                                           dtype=torch.bfloat16, device="cuda")}
    cache = StaticCache(config=model.config, max_cache_len=args.length+1)
    with torch.inference_mode():
        model(input_ids=ids, past_key_values=cache, use_cache=True, cache_position=torch.arange(
            args.length, device="cuda"), logits_to_keep=1)
        def step():
            return model(input_ids=token, past_key_values=cache, use_cache=True,
                         cache_position=position, attention_mask=mask, logits_to_keep=1).logits
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = step().clone()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = step()
        graph.replay()
        torch.cuda.synchronize()
        if not torch.equal(result.view(torch.uint8), expected.view(torch.uint8)):
            raise RuntimeError("Grafo diverge da execução eager")
        logits = result.contiguous().view(torch.uint8).cpu().numpy()
        digest = hashlib.sha256(logits).hexdigest()
        # A posição e o token são fixos em cada replay. O slot é sobrescrito.
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            start.record()
            for _ in range(args.operations):
                graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end)/args.operations)
        peak = torch.cuda.max_memory_allocated()
    report = {"mode": args.mode, "length": args.length, "logits_sha256": digest,
              "graph_matches_eager": True, "median_ms": float(np.median(times)),
              "p95_ms": float(np.percentile(times, 95)), "samples_ms": times,
              "torch_peak_allocated_bytes": peak,
              "cupy_live_bytes": installed["pool"].used_bytes() if installed else 0}
    args.output.write_text(json.dumps(report, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--mode", choices=["native", "unpack"])
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--operations", type=int, default=16)
    p.add_argument("--output", type=Path, default=Path("reports/static-decode.json"))
    args = p.parse_args()
    if min(args.length, args.repeats, args.operations) < 1:
        p.error("Parâmetros devem ser positivos")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode:
        worker(args)
        return
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
        for mode in ("native", "unpack"):
            out = Path(tmp)/(mode+".json")
            subprocess.run([sys.executable, "-m", "tensx.static_decode", str(args.original),
                            str(args.bundle), "--mode", mode, "--length", str(args.length),
                            "--repeats", str(args.repeats), "--operations", str(args.operations),
                            "--output", str(out)], check=True, env=env)
            results[mode] = json.loads(out.read_text())
    report = {"modes": results, "logits_equal": results["native"]["logits_sha256"] == results["unpack"]["logits_sha256"],
              "speedup": results["native"]["median_ms"]/results["unpack"]["median_ms"],
              "scope": "Decode com token e posição fixos. Cada replay sobrescreve o mesmo slot do cache. "
                       "Mede tempo GPU, exclui prefill e custos de lançamento Python. Modos em processos separados."}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()

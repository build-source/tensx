"""Compara as projeções exatas em três camadas reais com CUDA Graphs."""
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from .gpu import cuda_stream, module
from .torch_cuda import read_parts
from .container import read_manifest


def measure(entries, data, path, cuda):
    import torch
    import cupy as cp
    items = []
    stream = torch.cuda.Stream()
    kernels = {k: cuda.get_function(k) for k in ("unpack_weights", "unpack_vector")}
    for layer in (0, 17, 35):
        name = f"model.layers.{layer}.{path}"
        f, entry = entries[name+".weight"]
        arrays = tuple(cp.asarray(a) for a in read_parts(f, entry))
        inputs, expected = [torch.from_numpy(data[name+s]).view(torch.bfloat16).cuda()
                            for s in (".x", ".y")]
        items.append((arrays, inputs, expected))
    rows, cols = entry["shape"]
    tiles = rows*cols//256
    scratch = torch.empty(rows, cols, dtype=torch.bfloat16, device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    cp.cuda.get_current_stream().synchronize()
    with torch.cuda.stream(stream):
        external = cuda_stream(stream)
        def decode(kernel, arrays, target):
            kernel(((tiles+3)//4,), (128,), (*arrays, np.uint64(target.data_ptr()),
                   np.int32(tiles)), stream=external)

        weights = []
        for arrays, inputs, expected in items:
            w = torch.empty_like(scratch)
            decode(kernels["unpack_weights"], arrays, w)
            decode(kernels["unpack_vector"], arrays, scratch)
            if not torch.equal(w.view(torch.int16), scratch.view(torch.int16)):
                raise RuntimeError("Vetor de pesos divergente")
            for x, y in zip(inputs, expected):
                z = torch.nn.functional.linear(x.view(1,1,-1), scratch)
                if not torch.equal(z.flatten().view(torch.int16), y.view(torch.int16)):
                    raise RuntimeError("Saída BF16 divergente")
            weights.append(w)

        def execute(kind):
            for (arrays, inputs, _), w in zip(items, weights):
                if kind != "linear":
                    decode(kernels[kind.removesuffix("+linear")], arrays, scratch)
                    w = scratch
                if kind.endswith("linear"):
                    torch.nn.functional.linear(inputs[0].view(1,1,-1), w)

        graphs = {}
        for kind in ("linear", "unpack_weights", "unpack_vector", "unpack_weights+linear", "unpack_vector+linear"):
            for _ in range(5):
                execute(kind)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                execute(kind)
            graphs[kind] = graph
        for _ in range(5):
            for graph in graphs.values():
                graph.replay()
        stream.synchronize()
        samples = {key: [] for key in graphs}
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for i in range(30):
            order = list(graphs)
            order = order[i%5:]+order[:i%5]
            for key in order if i%2 == 0 else order[::-1]:
                a.record()
                for _ in range(8):
                    graphs[key].replay()
                b.record()
                b.synchronize()
                samples[key].append(a.elapsed_time(b)*1000/(8*len(items)))
    return {"shape":[rows, cols], "equal":True, "samples_us":samples,
            "median_us":{k:float(np.median(t)) for k,t in samples.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--cache", type=Path, default=Path("data/benchmarks/4b-activations.npz"))
    p.add_argument("--output", type=Path, default=Path("reports/probe-speed-4b.json"))
    args = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import cupy as cp
    torch.use_deterministic_algorithms(True)
    cuda = module()
    results = {}
    with ExitStack() as stack, torch.inference_mode():
        data = stack.enter_context(np.load(args.cache))
        entries = {}
        for path in sorted(args.bundle.glob("*.tensx")):
            f = stack.enter_context(path.open("rb"))
            for e in read_manifest(f)["segments"]:
                if e["name"]:
                    entries[e["name"]] = (f, e)
        for name in ("mlp.gate_proj","mlp.up_proj","mlp.down_proj","self_attn.q_proj",
                     "self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"):
            results[name] = measure(entries, data, name, cuda)
            print(name, results[name]["median_us"], flush=True)
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
    report = {"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"cupy":cp.__version__,
              "layers":[0,17,35],"repeats":30,"graph_replays":8,"results":results}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()

"""Diagnóstico de projeções Qwen3 na primeira passagem incremental."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from contextlib import ExitStack
import numpy as np

PROMPTS = ("Explique como funciona a memória de um computador.",
           "Escreva uma função Python que ordena uma lista de números.",
           "Calcule 17 vezes 23 e mostre o resultado.",
           'Responda em JSON com os campos "cidade" e "populacao" para Recife.')


def capture(root, dest):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .layer_stream import install
    model = AutoModelForCausalLM.from_pretrained(root, dtype=torch.bfloat16,
             attn_implementation="eager", local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    data = {}
    def hook(name):
        def save(layer, inputs, output):
            if inputs[0].numel() == layer.in_features:
                for key, tensor in (("x", inputs[0]), ("y", output)):
                    data.setdefault(name+"."+key, []).append(
                        tensor.detach().view(torch.uint16).flatten().cpu().numpy().copy())
        return save
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear) and name.startswith("model.layers."):
            layer.register_forward_hook(hook(name))
    install(model, "cuda")
    with torch.inference_mode():
        for prompt in PROMPTS:
            ids = tok(prompt, return_tensors="pt").input_ids.cuda()
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, **data)
    print("Projeções capturadas", len(data)//2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/benchmarks/4b-activations.npz"))
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/probe-4b.json"))
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    if args.capture:
        capture(args.original, args.cache)
    else:
        probe(args)


def raw_check(weights, inputs, expected, native):
    import torch
    rows, cols = weights.shape
    out = torch.empty(rows, device="cuda", dtype=torch.float32)
    outputs = []
    for x in inputs:
        native(((rows+3)//4,), (128,), (np.uint64(weights.data_ptr()), np.uint64(x.data_ptr()),
                np.uint64(out.data_ptr()), np.int32(rows), np.int32(cols)))
        outputs.append(out.clone())
    raw = torch.stack(outputs)
    return raw, differences(raw.bfloat16(), expected)


def differences(a, b):
    import torch
    return (a.view(torch.int16) != b.view(torch.int16)).sum(dim=-1).tolist()


def probe(args):
    import torch
    import cupy as cp
    from safetensors import safe_open
    from .gpu import module
    from .container import read_manifest
    cuda = module()
    native = cuda.get_function("native_mv")
    with ExitStack() as stack, torch.inference_mode():
        data = stack.enter_context(np.load(args.cache))
        files = {}
        for path in sorted(args.original.glob("*.safetensors")):
            source = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            files.update(dict.fromkeys(source.keys(), source))
        entries = {}
        for shard in sorted(args.bundle.glob("*.tensx")):
            f = stack.enter_context(shard.open("rb"))
            for e in read_manifest(f)["segments"]:
                if e["name"]:
                    entries[e["name"]] = (f, e)
        checks = {}
        for key in data.files:
            if not key.endswith(".x"):
                continue
            name = key[:-2]
            param = name+".weight"
            cpu = files[param].get_tensor(param)
            f, entry = entries[param]
            if hashlib.sha256(cpu.view(torch.uint8).numpy()).hexdigest() != entry["sha256"]:
                raise ValueError(param)
            w = cpu.cuda()
            x, y = [torch.from_numpy(data[name+suffix]).view(torch.bfloat16).cuda()
                    for suffix in (".x", ".y")]
            if w.shape[1] % 256 or x.shape != (len(PROMPTS), w.shape[1]):
                raise ValueError(name)
            reference = torch.stack([torch.nn.functional.linear(v.view(1,1,-1), w).flatten() for v in x])
            if differences(reference, y) != [0]*len(PROMPTS):
                raise RuntimeError(f"Referência não reproduzida em {name}")
            raw, diffs = raw_check(w, x, y, native)
            item = {"shape": list(w.shape), "native_mv_vs_linear": diffs}
            checks[name] = item
            if int(name.split(".")[2]) in (0, 17, 35):
                item.update(check_compact(f, entry, cuda, w, x, y, raw))
        report = {"gpu":torch.cuda.get_device_name(), "torch":torch.__version__, "cupy":cp.__version__,
                  "prompts": PROMPTS, "checks": checks, "cache_sha256":hashlib.sha256(args.cache.read_bytes()).hexdigest()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
        print("Projeções", len(checks), "com divergência", sum(any(c["native_mv_vs_linear"]) for c in checks.values()))


def check_compact(f, entry, cuda, w, x, y, raw):
    import torch
    import cupy as cp
    from .torch_cuda import read_parts
    rows, cols = w.shape
    arrays = tuple(cp.asarray(a) for a in read_parts(f, entry))
    buf = torch.empty_like(w)
    tiles = rows*cols//256
    unpack = cuda.get_function("unpack_weights")
    unpack(((tiles+3)//4,), (128,), (*arrays, np.uint64(buf.data_ptr()), np.int32(tiles)))
    if not torch.equal(buf.view(torch.int16), w.view(torch.int16)):
        raise RuntimeError("Peso divergente")
    fused = cuda.get_function("fused_mv")
    out = torch.empty_like(raw)
    for i, v in enumerate(x):
        fused(((rows+3)//4,), (128,), (*arrays, np.uint64(v.data_ptr()), np.uint64(out[i].data_ptr()),
                                      np.int32(rows), np.int32(cols)))
    if not torch.equal(out.view(torch.int32), raw.view(torch.int32)):
        raise RuntimeError("Acumulação divergente")
    return {"weights_equal": True, "fused_vs_native_mv_fp32_equal": True,
            "fused_vs_linear": differences(out.bfloat16(), y)}


if __name__ == "__main__":
    main()

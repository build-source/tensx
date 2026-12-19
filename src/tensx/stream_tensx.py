"""Diagnóstico de streaming de pesos TensX por camada.

As partes compactas ficam na RAM e são copiadas sob demanda para CUDA.
O caminho de prefill reconstrói uma matriz temporária para F.linear.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .container import read_manifest, valid_asset_name
from .calibration import launch_config
from .gpu import cuda_stream
from .torch_cuda import read_parts, layer_strategy
from .layer_stream import install as stream_layers


def unpack_host(parts):
    common, packed, escapes, table, offsets = parts
    n = len(common)
    bits = np.unpackbits(packed, bitorder="little")[:3*n].reshape(n, 3)
    codes = (bits * np.array([1, 2, 4], dtype=np.uint8)).sum(axis=1).astype(np.int64)
    ex = np.empty(n, dtype=np.uint8)
    valid = codes != 7
    ex[valid] = table[codes[valid]]
    mask = (~valid).reshape(-1, 256)
    local = np.cumsum(mask, axis=1, dtype=np.int64)-1
    indices = offsets.astype(np.int64)[:, None] + local
    ex[~valid] = escapes[indices[mask]]
    return ((common.astype(np.uint16) & 127) | ((common.astype(np.uint16) & 128) << 8)
            | (ex.astype(np.uint16) << 7))


@lru_cache(maxsize=4)
def cuda_kernels(strategy):
    from .gpu import module
    mod = module()
    kname = f"fused_exact_{strategy}" if strategy else "fused_mv"
    return mod, mod.get_function(kname), mod.get_function("unpack_vector")


class StreamLinear(torch.nn.Module):
    def __init__(self, original, parts, mode="hybrid"):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        self.register_parameter("bias", original.bias)
        self.parts = parts
        self.mode = mode
        self.strategy = layer_strategy(original) if mode == "fused_exact" else None
        self.use_exact = mode == "fused_exact" and self.strategy is not None
        self.transferred_bytes = 0
        self.fused_calls = 0
        self.fallback_decode_calls = 0
        self.prefill_calls = 0

    def forward(self, x):
        if x.device.type == "cpu":
            # Caminho de verificação funcional em CPU.
            words = unpack_host(self.parts).view(np.int16)
            weight = torch.from_numpy(words).view(torch.bfloat16).reshape(self.out_features, self.in_features)
            return torch.nn.functional.linear(x, weight, self.bias)
        if x.dtype != torch.bfloat16 or x.device.type != "cuda":
            raise ValueError("A projeção requer BF16 CUDA")
        _, fused, unpack = cuda_kernels(self.strategy if self.use_exact else None)
        x = x.contiguous()
        parts = [torch.from_numpy(np.array(a, copy=True)).to(x.device) for a in self.parts]
        self.transferred_bytes += sum(p.numel()*p.element_size() for p in parts)
        stream = cuda_stream(torch.cuda.current_stream(x.device))
        pointers = tuple(np.uint64(p.data_ptr()) for p in parts)
        rows, cols = self.out_features, self.in_features
        is_unit = (x.numel() == cols)
        if is_unit and (self.use_exact or self.mode == "hybrid"):
            self.fused_calls += 1
            if self.use_exact:
                grid, block = launch_config(self.strategy, rows)
                out = torch.empty((*x.shape[:-1], rows), dtype=torch.bfloat16, device=x.device)
                fused(grid, block, (*pointers, np.uint64(x.data_ptr()),
                      np.uint64(out.data_ptr()), np.int32(rows), np.int32(cols)), stream=stream)
                return out
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            fused(((rows+3)//4,), (128,), (*pointers, np.uint64(x.data_ptr()),
                   np.uint64(out.data_ptr()), np.int32(rows), np.int32(cols)), stream=stream)
            out = out.to(torch.bfloat16).reshape(*x.shape[:-1], rows)
            return out if self.bias is None else out+self.bias
        if is_unit:
            self.fallback_decode_calls += 1
        else:
            self.prefill_calls += 1
        weight = torch.empty((rows, cols), dtype=torch.bfloat16, device=x.device)
        tiles = rows*cols//256
        unpack(((tiles+3)//4,), (128,), (*pointers, np.uint64(weight.data_ptr()), np.int32(tiles)), stream=stream)
        return torch.nn.functional.linear(x, weight, self.bias)


def install(model, bundle, device, mode="hybrid"):
    bundle = Path(bundle)
    if bundle.is_dir():
        index = json.loads((bundle/"model.tensx.json").read_text())
        names = [s["bundle"] for s in index["shards"]]
        if any(not valid_asset_name(n) for n in names):
            raise ValueError("Nome de shard inválido")
        paths = [bundle/n for n in names]
    else:
        paths = [bundle]
    count = 0
    with ExitStack() as stack:
        entries = {}
        for path in paths:
            f = stack.enter_context(path.open("rb"))
            for e in read_manifest(f)["segments"]:
                if e["name"]:
                    if e["name"] in entries:
                        raise ValueError("Tensor duplicado")
                    entries[e["name"]] = (f, e)
        for name, layer in list(model.named_modules()):
            if not isinstance(layer, torch.nn.Linear) or name == "lm_head" or layer.in_features % 256:
                continue
            pair = entries.get(name+".weight")
            if not pair or pair[1]["codec"] != "exponent3":
                continue
            f, e = pair
            if list(layer.weight.shape) != e["shape"]:
                raise ValueError("Forma divergente")
            raw = layer.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
            if hashlib.sha256(raw).hexdigest() != e["sha256"]:
                raise ValueError(f"Origem divergente: {name}")
            parts = read_parts(f, e)
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, StreamLinear(layer, parts, mode))
            count += 1
    wrappers = stream_layers(model, device)
    return wrappers, count


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--decode", choices=["hybrid", "unpack", "fused_exact"], default="hybrid")
    p.add_argument("--output", type=Path, default=Path("reports/tensx-layer-stream.json"))
    args = p.parse_args()
    if args.tokens < 1 or not torch.cuda.is_available():
        p.error("CUDA e ao menos um token são necessários")
    tokenizer = AutoTokenizer.from_pretrained(args.original, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.original, dtype=torch.bfloat16,
        attn_implementation="eager", local_files_only=True).eval()
    wrappers, count = install(model, args.bundle, "cuda", args.decode)
    ids = tokenizer("Explique como funciona a memória RAM.", return_tensors="pt").input_ids.to("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    generated, logits_hashes = [], []
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        for step in range(args.tokens):
            logits_hashes.append(hashlib.sha256(out.logits.contiguous().view(torch.uint8).cpu().numpy()).hexdigest())
            token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token)
            if step+1 < args.tokens:
                out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    report = {"model": str(args.original), "bundle": str(args.bundle), "gpu": torch.cuda.get_device_name(),
              "scope": "Diagnóstico de capacidade com streaming de pesos compactos CPU/GPU. "
                       "Inclui projeções nativas restantes e transferências por chamada.",
              "decode_mode": args.decode, "logits_sha256": logits_hashes, "seconds": elapsed, "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
              "eligible_fused_exact": sum(m.use_exact for m in model.modules() if isinstance(m, StreamLinear)),
              "fused_calls": sum(m.fused_calls for m in model.modules() if isinstance(m, StreamLinear)),
              "fallback_decode_calls": sum(m.fallback_decode_calls for m in model.modules() if isinstance(m, StreamLinear)),
              "prefill_calls": sum(m.prefill_calls for m in model.modules() if isinstance(m, StreamLinear)),
              "replaced_linears": count, "layer_calls": sum(w.calls for w in wrappers),
              "native_transfer_bytes": sum(w.transfer_bytes for w in wrappers),
              "compact_transfer_bytes": sum(m.transferred_bytes for m in model.modules() if isinstance(m, StreamLinear)),
              "generated_ids": torch.cat(generated, dim=1).cpu().tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

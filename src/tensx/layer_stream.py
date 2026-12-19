"""Diagnóstico de capacidade com camadas Qwen mantidas na CPU.

Transfere os parâmetros de cada camada a cada chamada. Este caminho nativo
serve para diagnóstico funcional de capacidade, sem otimização de tráfego.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch


class StreamLayer(torch.nn.Module):
    def __init__(self, layer, device):
        super().__init__()
        self.layer = layer
        self.attention_type = getattr(layer, "attention_type", "full_attention")
        self.target = torch.device(device)
        self.calls = 0
        self.transfer_bytes = 0

    def forward(self, *args, **kwargs):
        state = {}
        for name, value in self.layer.named_parameters():
            state[name] = value.detach().to(self.target)
        for name, value in self.layer.named_buffers():
            state[name] = value.detach().to(self.target)
        self.calls += 1
        self.transfer_bytes += sum(v.numel()*v.element_size() for v in state.values())
        return torch.func.functional_call(self.layer, state, args, kwargs, strict=True)


def install(model, device):
    """Instala wrappers nas camadas Qwen3 e move componentes restantes."""
    core = model.model
    if not isinstance(core.layers, torch.nn.ModuleList):
        raise ValueError("Arquitetura Qwen3 esperada")
    # Todos os parâmetros da camada permanecem na CPU.
    layers = list(core.layers)
    for layer in layers:
        layer.cpu()
    for name, child in core.named_children():
        if name != "layers":
            child.to(device)
    for name, child in model.named_children():
        if name != "model":
            child.to(device)
    wrappers = [StreamLayer(layer, device) for layer in layers]
    core.layers = torch.nn.ModuleList(wrappers)
    return wrappers


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("reports/cuda-layer-stream.json"))
    args = p.parse_args()
    if args.tokens < 1 or not torch.cuda.is_available():
        p.error("CUDA e ao menos um token são necessários")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
             attn_implementation="eager", local_files_only=True).eval()
    wrappers = install(model, "cuda")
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
                out = model(input_ids=token, past_key_values=out.past_key_values,
                            use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    report = {"model": str(args.model), "gpu": torch.cuda.get_device_name(),
              "scope": "Diagnóstico nativo com transferência CPU/GPU por camada. Não mede TensX fundido.",
              "seconds": elapsed, "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
              "layer_calls": sum(w.calls for w in wrappers),
              "transfer_bytes": sum(w.transfer_bytes for w in wrappers), "logits_sha256": logits_hashes,
              "generated_ids": torch.cat(generated, dim=1).cpu().tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

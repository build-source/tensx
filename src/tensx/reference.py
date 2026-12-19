"""Referência BF16 em CPU para verificar repetibilidade do checkpoint original."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .cli import sha256, environment
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/reference-cpu.json"))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    prompts = ["Explique a diferença entre memória RAM e VRAM.",
               "Escreva uma função Python que soma dois números.",
               "Resolva 17 × 23 e retorne o resultado em JSON."]
    cases = []
    def digest(t):
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    with torch.inference_mode():
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt")
            a = model(**inputs, use_cache=False).logits
            b = model(**inputs, use_cache=False).logits
            equal = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            ga = model.generate(**inputs, do_sample=False, max_new_tokens=8)
            gb = model.generate(**inputs, do_sample=False, max_new_tokens=8)
            cases.append({"prompt": prompt, "input_ids": inputs.input_ids.tolist(),
                          "logits_sha256": digest(a), "logits_bitwise_equal": equal,
                          "generated_ids": ga.tolist(), "generation_equal": torch.equal(ga, gb)})
            if not equal or not torch.equal(ga, gb):
                raise RuntimeError("Referência não repetível")
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": "cpu", "dtype": "bfloat16", "attention": "eager",
              "threads": 4, "seed": 42, "deterministic_algorithms": True,
              "files_sha256": {p.name: sha256(p) for p in sorted(args.model.iterdir())
                               if p.is_file() and p.suffix in (".json", ".safetensors", ".txt")},
              "environment": environment(), "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(f"Referência repetível em {len(cases)} casos: {args.output}")


if __name__ == "__main__":
    main()

"""Validação de inferência densa a partir do pacote TensX restaurado."""
import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path
from .container import restore, restore_resources
from .cli import sha256


def evaluate(path, cases, threads, max_new_tokens=8):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True).eval()
    load_seconds = time.perf_counter()-start
    results = {}
    with torch.inference_mode():
        for name, text, length in cases:
            print(f"Validando {path.name}: {name}", flush=True)
            ids = tokenizer(text, return_tensors="pt").input_ids
            if length:
                ids = ids.repeat(1, (length+ids.shape[1]-1)//ids.shape[1])[:, :length].contiguous()
            mask = torch.ones_like(ids)
            start = time.perf_counter()
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            elapsed = time.perf_counter()-start
            digest = hashlib.sha256(logits.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            del logits
            generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                       max_new_tokens=max_new_tokens).tolist()
            results[name] = {"input_ids": ids.tolist(), "logits_sha256": digest,
                             "generated_ids": generated, "single_prefill_seconds": elapsed}
    del model, tokenizer
    gc.collect()
    return {"load_seconds": load_seconds, "cases": results,
            "torch": torch.__version__, "transformers": transformers.__version__}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/dense-validation.json"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    cases = [
        ("portugues", "Explique como funciona a memória de um computador.", None),
        ("codigo", "Escreva uma função Python que ordena uma lista de números.", None),
        ("matematica", "Calcule 17 vezes 23 e mostre o resultado.", None),
        ("json", 'Responda em JSON com os campos "cidade" e "populacao" para Recife.', None),
        ("conversa_512", "Usuário: Descreva a arquitetura de um compilador. Assistente: Um compilador analisa o código. ", 512),
        ("conversa_2048", "Usuário: Explique os passos de uma análise. Assistente: Primeiro examinamos os dados. ", 2048),
    ]
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        root = Path(tmp)
        start = time.perf_counter()
        restore(args.bundle, root/"model.safetensors")
        restore_resources(args.bundle, root/"assets")
        restore_seconds = time.perf_counter()-start
        if sha256(root/"model.safetensors") != sha256(args.original/"model.safetensors"):
            raise RuntimeError("Checkpoint restaurado divergente")
        for asset in (root/"assets").iterdir():
            (root/asset.name).symlink_to(asset)
        original = evaluate(args.original, cases, args.threads)
        restored = evaluate(root, cases, args.threads)
        checks = {}
        for name in original["cases"]:
            a, b = original["cases"][name], restored["cases"][name]
            checks[name] = {"input_equal": a["input_ids"] == b["input_ids"],
                            "logits_bitwise_equal": a["logits_sha256"] == b["logits_sha256"],
                            "tokens_equal": a["generated_ids"] == b["generated_ids"]}
        if not all(all(c.values()) for c in checks.values()):
            raise RuntimeError("Inferência divergente")
    report = {"original_sha256": sha256(args.original/"model.safetensors"),
              "bundle_sha256": sha256(args.bundle), "device": "cpu", "dtype": "bfloat16",
              "attention": "eager", "threads": args.threads, "seed": 42,
              "restore_seconds": restore_seconds, "checks": checks,
              "original": original, "restored": restored,
              "scope": "Inferência Transformers sobre pesos restaurados. O executor CUDA fundido ainda não está integrado. "
                       "Tempos de uma passagem servem ao diagnóstico e não representam benchmark de velocidade TensX."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"Validação concluída em {len(checks)} casos: {args.output}")


if __name__ == "__main__":
    main()

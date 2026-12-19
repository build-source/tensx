"""Validação do modelo denso dividido em shards."""
import argparse
import json
import tempfile
import time
from pathlib import Path
from .cli import sha256
from .model_bundle import restore_model
from .dense_validation import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--inference", action="store_true")
    p.add_argument("--output", type=Path, default=Path("reports/dense-4b-validation.json"))
    args = p.parse_args()
    manifest = json.loads((args.bundle/"model.tensx.json").read_text())
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        dest = Path(tmp)/"restored"
        restore_model(args.bundle, dest)
        elapsed = time.perf_counter()-start
        names = [s["source"] for s in manifest["shards"]] + list(manifest["resources"])
        hashes = {}
        for name in names:
            original_hash = sha256(args.original/name)
            restored_hash = sha256(dest/name)
            if original_hash != restored_hash:
                raise RuntimeError(f"Arquivo divergente: {name}")
            hashes[name] = original_hash
        inference = None
        if args.inference:
            cases = [("portugues", "Explique o que é memória RAM.", None),
                     ("codigo", "Escreva uma função Python que soma dois números.", None)]
            a = evaluate(args.original, cases, 4, max_new_tokens=2)
            b = evaluate(dest, cases, 4, max_new_tokens=2)
            checks = {}
            for name in a["cases"]:
                x, y = a["cases"][name], b["cases"][name]
                checks[name] = {"input_equal": x["input_ids"] == y["input_ids"],
                                "logits_bitwise_equal": x["logits_sha256"] == y["logits_sha256"],
                                "tokens_equal": x["generated_ids"] == y["generated_ids"]}
            if not all(all(c.values()) for c in checks.values()):
                raise RuntimeError("Inferência divergente")
            inference = {"device": "cpu", "dtype": "bfloat16", "attention": "eager",
                         "threads": 4, "checks": checks, "original": a, "restored": b}
    source_bytes = sum((args.original/n).stat().st_size for n in names)
    bundle_bytes = sum(f.stat().st_size for f in args.bundle.iterdir() if f.is_file())
    report = {"model": manifest["model_id"], "revision": manifest["revision"],
              "source_bytes": source_bytes, "bundle_bytes": bundle_bytes,
              "saving_percent": 100*(1-bundle_bytes/source_bytes),
              "restoration_seconds": elapsed, "file_hashes": hashes, "all_hashes_equal": True,
              "inference": inference,
              "scope": "Pesos restaurados para Transformers. Executor CUDA fundido não integrado. "
                       "Sem benchmark de velocidade ou VRAM de ponta a ponta."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"Validação concluída: {args.output}")


if __name__ == "__main__":
    main()

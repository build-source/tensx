#!/usr/bin/env python3
"""Compara um checkpoint BF16 original com TensX usando geração gulosa."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import urllib.parse
import urllib.request


PROMPTS = ["Responda somente com o resultado de 17 + 25.",
           "Traduza Good morning para português. Responda só a tradução.",
           "Escreva uma linha de Python que imprima oi."]


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("both", "reference", "candidate"), default="both")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.tokens < 1 or args.repeats < 1:
        parser.error("Tokens e repetições devem ser positivos.")
    if args.mode != "reference":
        url = urllib.parse.urlsplit(args.url or "")
        if url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1") or url.username or url.password or not args.model:
            parser.error("Informe --url de loopback e --model.")
    if args.mode == "candidate" and not args.reference:
        parser.error("Informe --reference.")

    manifest = json.loads((args.bundle / "model.tensx.json").read_text())
    hashes = {s["source"]: s["source_sha256"] for s in manifest["shards"]}
    if args.mode != "candidate":
        for name, expected in hashes.items():
            with (args.checkpoint / name).open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    parser.error("Os pesos originais não correspondem ao manifesto TensX.")
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        ).to(args.device).eval()

        def synchronize():
            if args.device == "cuda":
                torch.cuda.synchronize()

        def generate(prompt):
            synchronize()
            start = time.monotonic()
            inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True).to(args.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, do_sample=False, max_new_tokens=args.tokens,
                                     pad_token_id=tokenizer.eos_token_id)
            synchronize()
            new = ids[0, inputs["input_ids"].shape[-1]:]
            answer = tokenizer.decode(new, skip_special_tokens=True).strip()
            return answer, len(new), time.monotonic() - start

        generate(PROMPTS[0])
        samples = []
        for prompt in PROMPTS:
            runs = [generate(prompt) for _ in range(args.repeats)]
            samples.append({"prompt": prompt, "original": runs[0][0],
                            "original_tokens": [r[1] for r in runs],
                            "original_seconds": [round(r[2], 4) for r in runs]})
        report = {"model": manifest.get("model_id"), "weights_sha256": hashes,
                  "reference": "Transformers", "reference_device": args.device,
                  "tokens": args.tokens, "repeats": args.repeats, "samples": samples}
        if args.mode == "reference":
            write_report(args.output, report)
            return 0
        del model, tokenizer
        if args.device == "cuda":
            torch.cuda.empty_cache()
    else:
        report = json.loads(args.reference.read_text())
        if (report.get("weights_sha256") != hashes or report.get("tokens") != args.tokens
                or report.get("repeats") != args.repeats
                or [s["prompt"] for s in report["samples"]] != PROMPTS):
            parser.error("A referência não corresponde ao pacote e aos parâmetros.")

    headers = {"Content-Type": "application/json"}
    if os.environ.get("TENSX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSX_API_KEY"]

    def candidate(prompt):
        request = urllib.request.Request(args.url.rstrip("/") + "/api/chat", json.dumps({
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "think": False, "options": {"temperature": 0, "num_predict": args.tokens},
        }).encode(), headers)
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.load(response)
        return (result.get("message", {}).get("content") or "").strip(), result.get("eval_count"), time.monotonic() - start

    candidate(PROMPTS[0])
    for sample in report["samples"]:
        runs = [candidate(sample["prompt"]) for _ in range(args.repeats)]
        sample.update(tensx=runs[0][0], identical=sample["original"] == runs[0][0],
                      tensx_tokens=[r[1] for r in runs], tensx_seconds=[round(r[2], 4) for r in runs])
    report["candidate_device"] = "TensX CUDA"
    report["note"] = ("Tempos incluem geração e preparação. TensX inclui HTTP. Dispositivos distintos não medem ganho. "
                      "Amostras idênticas não provam equivalência geral.")
    write_report(args.output, report)
    print("Amostras idênticas:", sum(s["identical"] for s in report["samples"]), "/", len(report["samples"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compara tokens do executor experimental com Transformers usando pesos locais."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Checkpoint BF16 local")
    parser.add_argument("--bundle", type=Path, required=True, help="Pacote TensX do mesmo checkpoint")
    parser.add_argument("--tensx", default="tensx-dev")
    parser.add_argument("--device", default="cpu", help="Dispositivo da referência Transformers")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--prompt", default="<s>[INST]Explique a gravidade em uma frase.[/INST]")
    parser.add_argument("--suite", action="store_true", help="Inclui entradas adicionais de comparação")
    parser.add_argument("--check-graph", action="store_true", help="Compara também o caminho CUDA Graph")
    parser.add_argument("--diagnose", action="store_true", help="Registra os logits de referência na primeira divergência")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens deve ser positivo")

    import torch
    from tokenizers import Tokenizer
    from transformers import Mistral3ForConditionalGeneration

    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    prompts = [args.prompt]
    if args.suite:
        prompts += [
            "<s>[INST]Quanto é 17 vezes 3? Responda brevemente.[/INST]",
            "<s>[INST]Escreva uma frase curta em português sobre o oceano.[/INST]",
        ]
    cases = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            parser.error("Prompt sem tokens")
        results = {}
        for graph in ([False, True] if args.check_graph else [False]):
            cmd = [
                args.tensx, "run", str(args.bundle), "--prompt", prompt,
                "--tokens", str(args.tokens), "--max-seq", str(len(ids) + args.tokens + 16),
                "--no-stop-eos", "--spec-k", "0", "--print-ids",
            ]
            if not graph:
                cmd.append("--no-graph")
            start = time.perf_counter()
            run = subprocess.run(cmd, capture_output=True, text=True, check=False)
            wall = time.perf_counter() - start
            if run.returncode:
                raise RuntimeError(f"TensX falhou ({run.returncode}): {run.stderr[-3000:]}")
            match = re.search(r"IDS=(\[[^\n]*\])", run.stdout)
            metrics = re.search(r"TTFT=([\d.]+) ms \| decode=([\d.]+) tok/s", run.stderr)
            if not match or not metrics:
                raise RuntimeError("Saída TensX inesperada: " + run.stderr[-1500:])
            results["graph" if graph else "no_graph"] = {
                "ids": ast.literal_eval(match.group(1)), "wall_seconds_including_load": wall,
                "prefill_ms": float(metrics.group(1)), "decode_tokens_per_second": float(metrics.group(2)),
            }
        cases.append({"prompt": prompt, "input_ids": ids, "tensx": results})

    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(args.source), torch_dtype=torch.bfloat16, local_files_only=True,
    ).to(args.device).eval()
    def sync():
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize(args.device)

    with torch.inference_mode():
        for case in cases:
            x = torch.tensor([case.pop("input_ids")], dtype=torch.long, device=args.device)
            reference = []
            cache = None
            mismatch_topk = None
            sync()
            start = time.perf_counter()
            for step in range(args.tokens):
                output = model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                x = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                reference.append(int(x.item()))
                if args.diagnose and mismatch_topk is None:
                    candidates = {r["ids"][step] for r in case["tensx"].values() if step < len(r["ids"])}
                    if any(candidate != reference[-1] for candidate in candidates):
                        values, indices = output.logits[0, -1].float().topk(5)
                        mismatch_topk = {
                            "step": step, "tensx_candidates": sorted(candidates),
                            "reference_top5": list(zip(indices.tolist(), values.tolist())),
                        }
                if step == 0:
                    prefill_seconds = time.perf_counter() - start
                    start = time.perf_counter()
            sync()
            decode_seconds = time.perf_counter() - start
            case["reference"] = {
                "ids": reference, "prefill_ms": prefill_seconds * 1000,
                "decode_tokens_per_second": (args.tokens - 1) / decode_seconds if args.tokens > 1 else 0,
            }
            if mismatch_topk is not None:
                case["first_mismatch_diagnostic"] = mismatch_topk
            for result in case["tensx"].values():
                prefix = 0
                for a, b in zip(result["ids"], reference):
                    if a != b:
                        break
                    prefix += 1
                result["matching_prefix"] = prefix
                result["all_tokens_equal"] = result["ids"] == reference
    ok = all(r["all_tokens_equal"] for c in cases for r in c["tensx"].values())
    report = {"requested_tokens": args.tokens, "all_tokens_equal": ok, "cases": cases,
              "note": "Tempos de uma execução, sem aquecimento controlado; não constituem benchmark definitivo."}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

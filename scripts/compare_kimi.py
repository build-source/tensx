#!/usr/bin/env python3
"""Compara tokens do executor Kimi K2.6 (kimi_k25) com Transformers usando pesos locais."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import time


def load_tokenizer(source: Path):
    """Carrega o tokenizer de um checkpoint Kimi K2.6 (AutoTokenizer/tiktoken.model ou tokenizer.json)."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            str(source), trust_remote_code=True, local_files_only=True
        )
        return ("hf", tok)
    except Exception as hf_err:
        tok_json = source / "tokenizer.json"
        if tok_json.is_file():
            from tokenizers import Tokenizer

            return ("fast", Tokenizer.from_file(str(tok_json)))
        hint = ""
        if (source / "tiktoken.model").is_file():
            hint = " (tiktoken.model encontrado; instale o pacote 'tiktoken' para usar AutoTokenizer)"
        raise RuntimeError(f"Falha ao carregar tokenizer de {source}{hint}: {hf_err}") from hf_err


def encode_prompt(tokenizer_entry, prompt: str) -> list[int]:
    kind, tok = tokenizer_entry
    if kind == "hf":
        return list(tok.encode(prompt, add_special_tokens=False))
    return list(tok.encode(prompt, add_special_tokens=False).ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Checkpoint Kimi K2.6 local")
    parser.add_argument("--bundle", type=Path, required=True, help="Pacote TensX do mesmo checkpoint")
    parser.add_argument("--tensx", default="tensx-dev", help="Executável tensx")
    parser.add_argument("--device", default="cpu", help="Dispositivo da referência Transformers")
    parser.add_argument("--tokens", type=int, default=16, help="Quantidade de tokens gerados")
    parser.add_argument(
        "--prompt",
        default="<|im_user|>user<|im_middle|>Explain gravity in one sentence.<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>",
    )
    parser.add_argument("--suite", action="store_true", help="Inclui entradas adicionais de comparação")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Registra os logits de referência na primeira divergência",
    )
    parser.add_argument("--output", type=Path, default=None, help="Salva o relatório JSON neste arquivo")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens deve ser positivo")

    import torch
    from transformers import AutoModelForCausalLM

    tokenizer_entry = load_tokenizer(args.source)
    prompts = [args.prompt]
    if args.suite:
        prompts += [
            "<|im_user|>user<|im_middle|>What is 17 times 3? Answer briefly.<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>",
            "<|im_user|>user<|im_middle|>Escreva uma frase curta em português sobre o oceano.<|im_end|><|im_assistant|>assistant<|im_middle|><think></think>",
            "<|im_user|>user<|im_middle|>List the first three prime numbers.<|im_end|><|im_assistant|>assistant<|im_middle|><think>",
        ]

    cases = []
    for prompt in prompts:
        ids = encode_prompt(tokenizer_entry, prompt)
        if not ids:
            parser.error("Prompt sem tokens")
        cmd = [
            args.tensx,
            "run",
            str(args.bundle),
            "--prompt",
            prompt,
            "--tokens",
            str(args.tokens),
            "--max-seq",
            str(len(ids) + args.tokens + 16),
            "--no-stop-eos",
            "--spec-k",
            "0",
            "--no-graph",
            "--print-ids",
        ]
        start = time.perf_counter()
        run = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall = time.perf_counter() - start
        if run.returncode:
            raise RuntimeError(f"TensX falhou ({run.returncode}): {run.stderr[-3000:]}")
        match = re.search(r"IDS=(\[[^\n]*\])", run.stdout)
        metrics = re.search(r"TTFT=([\d.]+) ms \| decode=([\d.]+) tok/s", run.stderr)
        if not match or not metrics:
            raise RuntimeError("Saída TensX inesperada: " + run.stderr[-1500:])
        entry = {
            "ids": ast.literal_eval(match.group(1)),
            "wall_seconds_including_load": wall,
            "prefill_ms": float(metrics.group(1)),
            "decode_tokens_per_second": float(metrics.group(2)),
        }
        cache_match = re.search(r"MoE cache=(\d+)/(\d+)", run.stderr)
        if cache_match:
            hits = int(cache_match.group(1))
            total = int(cache_match.group(2))
            entry["moe_cache_hits"] = hits
            entry["moe_cache_misses"] = total - hits
        cases.append({"prompt": prompt, "input_ids": ids, "tensx": {"no_graph": entry}})

    model = (
        AutoModelForCausalLM.from_pretrained(
            str(args.source),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        )
        .to(args.device)
        .eval()
    )

    def sync():
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize(args.device)

    with torch.inference_mode():
        for case in cases:
            x = torch.tensor([case.pop("input_ids")], dtype=torch.long, device=args.device)
            reference = []
            cache = None
            mismatch_topk = None
            prefill_seconds = 0.0
            sync()
            start = time.perf_counter()
            for step in range(args.tokens):
                output = model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                x = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                reference.append(int(x.item()))
                if args.diagnose and mismatch_topk is None:
                    candidates = {
                        r["ids"][step] for r in case["tensx"].values() if step < len(r["ids"])
                    }
                    if any(candidate != reference[-1] for candidate in candidates):
                        values, indices = output.logits[0, -1].float().topk(5)
                        mismatch_topk = {
                            "step": step,
                            "tensx_candidates": sorted(candidates),
                            "reference_top5": list(zip(indices.tolist(), values.tolist())),
                        }
                if step == 0:
                    prefill_seconds = time.perf_counter() - start
                    start = time.perf_counter()
            sync()
            decode_seconds = time.perf_counter() - start
            case["reference"] = {
                "ids": reference,
                "prefill_ms": prefill_seconds * 1000.0,
                "decode_tokens_per_second": (
                    (args.tokens - 1) / decode_seconds if args.tokens > 1 else 0.0
                ),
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
    report = {
        "model": "kimi_k25",
        "requested_tokens": args.tokens,
        "all_tokens_equal": ok,
        "cases": cases,
        "note": "Tempos de uma execução, sem aquecimento controlado; não constituem benchmark definitivo.",
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

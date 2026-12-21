#!/usr/bin/env python3
"""Compara tokens do executor DeepSeek V4.1 Flash (TensX) com a referência PyTorch/Transformers."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import time


DEFAULT_PROMPT = (
    "<｜begin▁of▁sentence｜><｜System｜>"
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    "<｜User｜>Explique a gravidade em uma frase.<｜Assistant｜><think>"
)

SUITE_PROMPTS = [
    (
        "<｜begin▁of▁sentence｜><｜System｜>"
        "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        "<｜User｜>Quanto é 17 vezes 3? Responda brevemente.<｜Assistant｜><think>"
    ),
    (
        "<｜begin▁of▁sentence｜><｜User｜>"
        "Escreva uma frase curta em português sobre o oceano.<｜Assistant｜></think>"
    ),
]


def load_reference(source: Path, device: str, max_seq_len: int):
    import torch
    from transformers import AutoModelForCausalLM

    try:
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(source),
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                local_files_only=True,
            )
            .to(device)
            .eval()
        )
        return "transformers", model
    except Exception as exc:
        infer_dir = source / "inference"
        if not (infer_dir / "model.py").exists():
            raise RuntimeError(
                f"Falha ao carregar AutoModelForCausalLM ({exc}) e {infer_dir / 'model.py'} não encontrado."
            ) from exc

        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        sys.path.insert(0, str(infer_dir))
        from model import ModelArgs, Transformer  # type: ignore

        cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        rs = tc.get("rope_scaling") or {}
        vc = cfg.get("vision_config") or {}
        args = ModelArgs(
            max_batch_size=1,
            max_seq_len=max_seq_len,
            temperature=0.0,
            vocab_size=tc["vocab_size"],
            dim=tc["hidden_size"],
            moe_inter_dim=tc["moe_intermediate_size"],
            n_layers=tc["num_hidden_layers"],
            n_heads=tc["num_attention_heads"],
            n_routed_experts=tc["n_routed_experts"],
            n_shared_experts=tc.get("n_shared_experts", 1),
            n_activated_experts=tc["num_experts_per_tok"],
            gate_temp=tc.get("gate_temp", 1.0),
            norm_topk_prob=tc.get("norm_topk_prob", True),
            route_scale=tc.get("routed_scaling_factor", 1.0),
            swiglu_limit=tc.get("swiglu_limit", 0.0),
            q_lora_rank=tc["q_lora_rank"],
            head_dim=tc["head_dim"],
            rope_head_dim=tc["qk_rope_head_dim"],
            norm_eps=tc.get("rms_norm_eps", 1e-20),
            o_groups=tc["o_groups"],
            o_lora_rank=tc["o_lora_rank"],
            window_size=tc["sliding_window"],
            compress_ratios=tuple(tc["compress_ratios"]),
            kv_source_layers=tuple(tc.get("kv_source_layer_ids", ())),
            index_source_layers=tuple(tc.get("index_source_layer_ids", ())),
            compress_rope_theta=tc.get("compress_rope_theta", 160000.0),
            original_seq_len=rs.get("original_max_position_embeddings", 0),
            rope_theta=tc.get("rope_theta", 10000.0),
            rope_factor=rs.get("factor", 1.0),
            beta_fast=rs.get("beta_fast", 32),
            beta_slow=rs.get("beta_slow", 1),
            index_n_heads=tc.get("index_n_heads", 0),
            index_head_dim=tc.get("index_head_dim", 0),
            index_topk=tc.get("index_topk", 0),
            candidate_source_layer=tc.get("candidate_source_layer_id", -1),
            candidate_topk_blocks=tc.get("candidate_topk_blocks", 0),
            candidate_block_size=tc.get("candidate_block_size", 0),
            hc_mult=tc["hc_mult"],
            hc_sinkhorn_iters=tc.get("hc_sinkhorn_iters", 20),
            hc_eps=tc.get("hc_eps", 1e-6),
            engram_layer_ids=tuple(tc.get("engram_layer_ids", ())),
            engram_num_embeddings=tuple(tc.get("engram_num_embeddings", ())),
            engram_max_ngram_size=tc.get("engram_max_ngram_size", 1),
            engram_vocab_size=tc.get("engram_vocab_size", 0),
            engram_n_heads=tc.get("engram_n_heads", 0),
            engram_head_dim=tc.get("engram_head_dim", 0),
            engram_pad_id=tc.get("engram_pad_token_id", 2),
            engram_compressed_vocab_size=tc.get("engram_compressed_vocab_size", 0),
            vision_n_layers=vc.get("num_hidden_layers", 0),
            vision_dim=vc.get("hidden_size", 1024),
            vision_n_heads=vc.get("num_attention_heads", 16),
            vision_inter_dim=vc.get("intermediate_size", 2816),
            vision_patch_size=vc.get("patch_size", 14),
            vision_rope_theta=vc.get("rope_theta", 10000.0),
            vision_downsample_ratio=vc.get("downsample_ratio", 3),
            image_token_id=cfg.get("image_token_id", 129264),
        )
        tok = Tokenizer.from_file(str(source / "tokenizer.json"))

        class _TokWrap:
            backend_tokenizer = tok

            def __len__(self):
                return tok.get_vocab_size(with_added_tokens=True)

        model = Transformer(args, tokenizer=_TokWrap() if args.engram_layer_ids else None)
        state = {}
        for sf in sorted(source.glob("*.safetensors")):
            state.update(load_file(str(sf), device="cpu"))
        model.load_state_dict(state, strict=False)
        model = model.to(device).eval()
        return "native_model_py", model


def run_reference(backend: str, model, input_ids: list[int], tokens: int, device: str, diagnose: bool, tensx_ids: list[int]):
    import torch

    def sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    reference = []
    mismatch_topk = None
    prefill_seconds = 0.0

    with torch.inference_mode():
        if backend == "transformers":
            cache = None
            sync()
            start = time.perf_counter()
            for step in range(tokens):
                output = model(input_ids=x, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                logits = output.logits[:, -1, :]
                x = logits.argmax(dim=-1, keepdim=True)
                reference.append(int(x.item()))
                if diagnose and mismatch_topk is None and step < len(tensx_ids):
                    if tensx_ids[step] != reference[-1]:
                        values, indices = logits[0].float().topk(5)
                        mismatch_topk = {
                            "step": step,
                            "tensx_id": tensx_ids[step],
                            "reference_top5": list(zip(indices.tolist(), values.tolist())),
                        }
                if step == 0:
                    prefill_seconds = time.perf_counter() - start
                    start = time.perf_counter()
            sync()
            decode_seconds = time.perf_counter() - start
        else:
            start_pos = 0
            sync()
            start = time.perf_counter()
            for step in range(tokens):
                _, logits, _ = model(x, start_pos=start_pos)
                start_pos += x.size(1)
                x = logits.argmax(dim=-1, keepdim=True)
                reference.append(int(x.item()))
                if diagnose and mismatch_topk is None and step < len(tensx_ids):
                    if tensx_ids[step] != reference[-1]:
                        values, indices = logits[0].float().topk(5)
                        mismatch_topk = {
                            "step": step,
                            "tensx_id": tensx_ids[step],
                            "reference_top5": list(zip(indices.tolist(), values.tolist())),
                        }
                if step == 0:
                    prefill_seconds = time.perf_counter() - start
                    start = time.perf_counter()
            sync()
            decode_seconds = time.perf_counter() - start

    return (
        reference,
        prefill_seconds * 1000.0,
        (tokens - 1) / decode_seconds if tokens > 1 and decode_seconds > 0 else 0.0,
        mismatch_topk,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Checkpoint HF local DeepSeek V4.1 Flash")
    parser.add_argument("--bundle", type=Path, required=True, help="Pacote .tensx do mesmo checkpoint")
    parser.add_argument("--tensx", default="tensx-dev")
    parser.add_argument("--device", default="cpu", help="Dispositivo da referência PyTorch")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--suite", action="store_true", help="Inclui prompts adicionais (thinking e chat)")
    parser.add_argument("--diagnose", action="store_true", help="Registra top-5 logits de referência na primeira divergência")
    parser.add_argument("--output", type=Path, default=None, help="Salva relatório JSON neste caminho")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens deve ser positivo")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    prompts = [args.prompt]
    if args.suite:
        prompts.extend(SUITE_PROMPTS)

    cases = []
    max_seq_len = 64
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            parser.error("Prompt sem tokens")
        case_max_seq = len(ids) + args.tokens + 16
        max_seq_len = max(max_seq_len, case_max_seq)
        cmd = [
            args.tensx,
            "run",
            str(args.bundle),
            "--prompt",
            prompt,
            "--tokens",
            str(args.tokens),
            "--max-seq",
            str(case_max_seq),
            "--no-stop-eos",
            "--no-graph",
            "--spec-k",
            "0",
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
        cases.append(
            {
                "prompt": prompt,
                "input_ids": ids,
                "tensx": {
                    "ids": ast.literal_eval(match.group(1)),
                    "wall_seconds_including_load": wall,
                    "prefill_ms": float(metrics.group(1)),
                    "decode_tokens_per_second": float(metrics.group(2)),
                },
            }
        )

    backend, model = load_reference(args.source, args.device, max_seq_len)
    for case in cases:
        ids = case.pop("input_ids")
        ref_ids, ref_pre_ms, ref_tok_s, diag = run_reference(
            backend, model, ids, args.tokens, args.device, args.diagnose, case["tensx"]["ids"]
        )
        case["reference"] = {
            "backend": backend,
            "ids": ref_ids,
            "prefill_ms": ref_pre_ms,
            "decode_tokens_per_second": ref_tok_s,
        }
        if diag is not None:
            case["first_mismatch_diagnostic"] = diag
        tensx_ids = case["tensx"]["ids"]
        prefix = 0
        for a, b in zip(tensx_ids, ref_ids):
            if a != b:
                break
            prefix += 1
        case["tensx"]["matching_prefix"] = prefix
        case["tensx"]["all_tokens_equal"] = tensx_ids == ref_ids

    ok = all(c["tensx"]["all_tokens_equal"] for c in cases)
    report = {
        "model_type": "deepseek_v41",
        "reference_backend": backend,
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

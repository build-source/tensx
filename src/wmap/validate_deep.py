"""Validação profunda P0: repetibilidade nativa, 255 passos forçados (logits/KV/camadas) e 256 livres."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .calibration import checkpoint_hashes, environment_metadata
from .container import restore, restore_resources
from .model_bundle import restore_model
from .torch_cuda import VALID_MODES, collect_call_stats, install, reset_call_stats

DIVERSE_PROMPTS = (
    ("portugues", "Explique em detalhes como funciona a hierarquia de memória cache L1, L2 e DRAM em GPUs modernas."),
    ("matematica", "Resolva passo a passo o sistema linear 3x + 2y = 19 e 5x - 4y = 17, verificando a solução ao final."),
    ("codigo", "Escreva uma implementação em Python de ordenação por intercalação (merge sort) iterativa sem recursão, tratando listas vazias e duplicatas."),
    ("json", 'Retorne apenas um objeto JSON válido descrevendo três capitais do Nordeste brasileiro com campos "cidade", "estado", "regiao" e "ddd".'),
    (
        "pouco_repetitivo",
        "Durante a expedição oceanográfica pelo Atlântico Sul, a equipe registrou variações abruptas de salinidade próximas à dorsais meso-oceânicas. "
        "Sensores acústicos detectaram correntes profundas deslocando sedimentos ricos em manganês, enquanto biólogos catalogavam organismos luminescentes "
        "adaptados a pressões superiores a quatrocentas atmosferas. A bordo do navio polar, físicos calibravam espectrômetros a laser para cruzar dados "
        "térmicos com imagens orbitais coletadas durante o solstício austral.",
    ),
    (
        "repetitivo",
        "Bloco A1-B2-C3: verificar paridade, somar acumulador, conferir bits. " * 12,
    ),
)

TEACHER_CONTINUATION = (
    "Analisando os dados observados em cada etapa: primeiro verificamos os limites de endereço, "
    "depois conferimos a aritmética ponto flutuante BF16 com acumulação em FP32, "
    "em seguida validamos índices, deslocamentos, tabelas de expoentes e exceções literais. "
    "Quando o padrão alterna entre sinais positivos, negativos, valores pequenos e magnitudes elevadas, "
    "qualquer alteração na ordem das somas ou no arredondamento aparece nos bits menos significativos. "
    "def verificar(a, b): return sum(x != y for x, y in zip(a, b)) # 0 erros esperados em 256 passos. "
)


def _tensor_sha256(t) -> str:
    import torch
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _kv_sha256(past_key_values) -> str:
    import torch
    h = hashlib.sha256()
    for layer in past_key_values:
        for tensor in layer:
            h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def _load_model(original: Path, bundle: Path, mode: str, tmp_root: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = original
    if mode != "native":
        if bundle.is_dir():
            path = tmp_root / f"model-{mode}"
            if not path.exists():
                restore_model(bundle, path)
        else:
            path = tmp_root / f"single-{mode}"
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
                restore(bundle, path / "model.safetensors")
                restore_resources(bundle, path / "assets")
                for asset in (path / "assets").iterdir():
                    (path / asset.name).symlink_to(asset)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    installed = install(model, bundle, mode) if mode != "native" else None
    model.to("cuda")
    torch.cuda.synchronize()
    return model, tokenizer, installed


def _collect_mode_traces(
    model,
    tokenizer,
    prompts,
    forced_steps: int,
    free_tokens: int,
    kv_checkpoints: tuple[int, ...],
    layer_checkpoints: tuple[int, ...],
):
    import torch

    num_layers = len(model.model.layers)
    watched_layers = sorted({0, num_layers // 2, num_layers - 1})
    cont_base = tokenizer(TEACHER_CONTINUATION, return_tensors="pt").input_ids
    cont = cont_base.repeat(1, (forced_steps + cont_base.shape[1] - 1) // cont_base.shape[1])[:, :forced_steps].contiguous().cuda()

    layer_hashes_buf = {}
    current_step = [-1]
    hooks = []

    def make_hook(li):
        def _fn(_mod, _inp, out):
            step = current_step[0]
            if step in layer_checkpoints:
                hidden = out[0] if isinstance(out, tuple) else out
                layer_hashes_buf.setdefault(step, {})[str(li)] = _tensor_sha256(hidden)
        return _fn

    for li in watched_layers:
        hooks.append(model.model.layers[li].register_forward_hook(make_hook(li)))

    traces = {}
    reset_call_stats(model)
    try:
        with torch.inference_mode():
            for name, text in prompts:
                ids = tokenizer(text, return_tensors="pt").input_ids.cuda()
                layer_hashes_buf.clear()

                # 1) Prefill + forced_steps passos incrementais com tokens idênticos (teacher-forced)
                forced_logit_hashes = []
                forced_argmax = []
                kv_hashes = {}

                current_step[0] = 0
                out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                forced_logit_hashes.append(_tensor_sha256(out.logits))
                forced_argmax.append(int(out.logits[0, -1].argmax().item()))
                kv = out.past_key_values
                if 0 in kv_checkpoints:
                    kv_hashes["0"] = _kv_sha256(kv)

                for s in range(1, forced_steps + 1):
                    current_step[0] = s
                    tok = cont[:, s - 1 : s]
                    out = model(input_ids=tok, past_key_values=kv, use_cache=True, logits_to_keep=1)
                    forced_logit_hashes.append(_tensor_sha256(out.logits))
                    forced_argmax.append(int(out.logits[0, -1].argmax().item()))
                    kv = out.past_key_values
                    if s in kv_checkpoints:
                        kv_hashes[str(s)] = _kv_sha256(kv)

                forced_layers = {str(k): dict(v) for k, v in layer_hashes_buf.items()}
                del kv, out

                # 2) Geração livre determinística de free_tokens tokens
                current_step[0] = -1
                free_logit_hashes = []
                free_ids = []
                out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                free_logit_hashes.append(_tensor_sha256(out.logits))
                tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                free_ids.append(int(tok.item()))
                kv = out.past_key_values
                for _ in range(free_tokens - 1):
                    out = model(input_ids=tok, past_key_values=kv, use_cache=True, logits_to_keep=1)
                    free_logit_hashes.append(_tensor_sha256(out.logits))
                    tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    free_ids.append(int(tok.item()))
                    kv = out.past_key_values
                free_kv_final = _kv_sha256(kv)
                del kv, out

                traces[name] = {
                    "input_ids": ids.cpu().tolist(),
                    "forced_steps": forced_steps,
                    "forced_logit_hashes": forced_logit_hashes,
                    "forced_argmax": forced_argmax,
                    "forced_kv_hashes": kv_hashes,
                    "forced_layer_hashes": forced_layers,
                    "free_tokens": free_tokens,
                    "free_ids": free_ids,
                    "free_logit_hashes": free_logit_hashes,
                    "free_kv_final_hash": free_kv_final,
                }
                print(f"  trace concluído: {name}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    stats = collect_call_stats(model)
    return traces, stats


def _diagnose_first_divergence(
    original: Path,
    bundle: Path,
    mode: str,
    tmp_root: Path,
    prompt_text: str,
    target_step: int,
    forced_steps: int,
):
    """Captura saída de cada projeção linear no passo divergente para localizar a primeira diferença."""
    import torch

    def capture_step(run_mode):
        model, tok, installed = _load_model(original, bundle, run_mode, tmp_root)
        cont_base = tok(TEACHER_CONTINUATION, return_tensors="pt").input_ids
        cont = cont_base.repeat(1, (forced_steps + cont_base.shape[1] - 1) // cont_base.shape[1])[:, :forced_steps].contiguous().cuda()
        ids = tok(prompt_text, return_tensors="pt").input_ids.cuda()
        captured = {}
        active = [False]
        hooks = []
        for lname, mod in model.named_modules():
            if lname.startswith("model.layers.") and (isinstance(mod, torch.nn.Linear) or hasattr(mod, "fused_calls")):
                def _mk(n):
                    def _h(_m, _i, o):
                        if active[0]:
                            captured[n] = o.detach().contiguous().view(torch.uint16).flatten().cpu().numpy().copy()
                    return _h
                hooks.append(mod.register_forward_hook(_mk(lname)))
        with torch.inference_mode():
            active[0] = (target_step == 0)
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            kv = out.past_key_values
            for s in range(1, target_step + 1):
                active[0] = (s == target_step)
                out = model(input_ids=cont[:, s - 1 : s], past_key_values=kv, use_cache=True, logits_to_keep=1)
                kv = out.past_key_values
            final_logits = out.logits.detach().contiguous().view(torch.uint16).flatten().cpu().numpy().copy()
        for h in hooks:
            h.remove()
        del model, installed, kv, out
        gc.collect()
        torch.cuda.empty_cache()
        return captured, final_logits

    ref_caps, ref_logits = capture_step("native")
    cand_caps, cand_logits = capture_step(mode)
    for lname in ref_caps:
        a = ref_caps[lname]
        b = cand_caps[lname]
        diff = a != b
        if diff.any():
            idx = int(np.argmax(diff))
            parts = lname.split(".")
            return {
                "step": target_step,
                "layer": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
                "projection": lname,
                "index": idx,
                "expected_bits": int(a[idx]),
                "actual_bits": int(b[idx]),
                "total_diff_elements": int(diff.sum()),
            }
    ldiff = ref_logits != cand_logits
    idx = int(np.argmax(ldiff)) if ldiff.any() else -1
    return {
        "step": target_step,
        "layer": None,
        "projection": "lm_head_or_non_linear",
        "index": idx,
        "expected_bits": int(ref_logits[idx]) if idx >= 0 else None,
        "actual_bits": int(cand_logits[idx]) if idx >= 0 else None,
        "total_diff_elements": int(ldiff.sum()),
    }


def _compare_traces(ref_traces, cand_traces):
    per_prompt = {}
    first_divergence = None
    for name, ref in ref_traces.items():
        cand = cand_traces[name]
        forced_step_match = [a == b for a, b in zip(ref["forced_logit_hashes"], cand["forced_logit_hashes"])]
        free_step_match = [a == b for a, b in zip(ref["free_logit_hashes"], cand["free_logit_hashes"])]
        first_forced_diff_step = next((i for i, ok in enumerate(forced_step_match) if not ok), None)
        first_free_diff_step = next((i for i, ok in enumerate(free_step_match) if not ok), None)
        first_free_id_diff = next(
            (i for i, (a, b) in enumerate(zip(ref["free_ids"], cand["free_ids"])) if a != b),
            None,
        )
        kv_equal = ref["forced_kv_hashes"] == cand["forced_kv_hashes"]
        layers_equal = ref["forced_layer_hashes"] == cand["forced_layer_hashes"]
        free_kv_equal = ref["free_kv_final_hash"] == cand["free_kv_final_hash"]
        all_ok = (
            ref["input_ids"] == cand["input_ids"]
            and first_forced_diff_step is None
            and ref["forced_argmax"] == cand["forced_argmax"]
            and kv_equal
            and layers_equal
            and first_free_diff_step is None
            and first_free_id_diff is None
            and free_kv_equal
        )
        per_prompt[name] = {
            "all_bitwise_equal": all_ok,
            "input_equal": ref["input_ids"] == cand["input_ids"],
            "forced_all_logits_equal": first_forced_diff_step is None,
            "forced_first_diff_step": first_forced_diff_step,
            "forced_argmax_equal": ref["forced_argmax"] == cand["forced_argmax"],
            "forced_kv_equal": kv_equal,
            "forced_layers_equal": layers_equal,
            "free_all_logits_equal": first_free_diff_step is None,
            "free_first_logit_diff_step": first_free_diff_step,
            "free_tokens_equal": first_free_id_diff is None,
            "free_first_token_diff_step": first_free_id_diff,
            "free_kv_final_equal": free_kv_equal,
        }
        if not all_ok and first_divergence is None:
            first_divergence = {
                "prompt": name,
                "forced_first_diff_step": first_forced_diff_step,
                "free_first_logit_diff_step": first_free_diff_step,
                "free_first_token_diff_step": first_free_id_diff,
            }
    return per_prompt, first_divergence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--mode", choices=list(VALID_MODES), default="fused_exact")
    p.add_argument("--forced-steps", type=int, default=255)
    p.add_argument("--free-tokens", type=int, default=256)
    p.add_argument("--output", type=Path, default=Path("reports/validate-deep-p0.json"))
    args = p.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import cupy as cp

    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    kv_ckpts = tuple(sorted({0, min(64, args.forced_steps), min(128, args.forced_steps), args.forced_steps}))
    layer_ckpts = tuple(sorted({0, 1, min(63, args.forced_steps), min(127, args.forced_steps), args.forced_steps}))

    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as tmp:
        tmp_root = Path(tmp)
        env_meta = environment_metadata(attn_implementation="eager", seed=42)
        ckpt_meta = checkpoint_hashes(args.original)

        # 1) Controle de repetibilidade: nativo vs nativo em 2 prompts
        print("Etapa 1/3: Verificando repetibilidade nativa (referência contra si mesma)...", flush=True)
        model_nat, tok_nat, _ = _load_model(args.original, args.bundle, "native", tmp_root)
        rep_a, _ = _collect_mode_traces(model_nat, tok_nat, DIVERSE_PROMPTS[:2], 32, 32, (0, 32), (0, 1, 32))
        rep_b, _ = _collect_mode_traces(model_nat, tok_nat, DIVERSE_PROMPTS[:2], 32, 32, (0, 32), (0, 1, 32))
        rep_checks, rep_div = _compare_traces(rep_a, rep_b)
        native_repeatable = rep_div is None
        if not native_repeatable:
            report = {
                "status": "inconclusive",
                "reason": "Referência nativa variou contra si mesma",
                "environment": env_meta,
                "checkpoint": ckpt_meta,
                "repeatability": rep_checks,
                "first_divergence": rep_div,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            print("INCONCLUSIVO: referência nativa variou!", flush=True)
            return 2

        # 2) Coleta nativa completa (6 prompts x 255 passos forçados + 256 livres)
        print("Etapa 2/3: Coletando referência nativa BF16 completa...", flush=True)
        ref_traces, _ = _collect_mode_traces(
            model_nat, tok_nat, DIVERSE_PROMPTS, args.forced_steps, args.free_tokens, kv_ckpts, layer_ckpts
        )
        del model_nat, tok_nat
        gc.collect()
        torch.cuda.empty_cache()

        # 3) Coleta do modo candidato
        print(f"Etapa 3/3: Coletando candidato '{args.mode}'...", flush=True)
        model_cand, tok_cand, installed = _load_model(args.original, args.bundle, args.mode, tmp_root)
        cand_traces, cand_stats = _collect_mode_traces(
            model_cand, tok_cand, DIVERSE_PROMPTS, args.forced_steps, args.free_tokens, kv_ckpts, layer_ckpts
        )
        calibrations = installed["calibrations"] if installed else {}
        del model_cand, tok_cand, installed
        gc.collect()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()

        checks, first_div = _compare_traces(ref_traces, cand_traces)
        diagnosis = None
        if first_div is not None and first_div["forced_first_diff_step"] is not None:
            prompt_map = dict(DIVERSE_PROMPTS)
            print(f"Divergência detectada em {first_div}; diagnosticando primeira projeção...", flush=True)
            diagnosis = _diagnose_first_divergence(
                args.original,
                args.bundle,
                args.mode,
                tmp_root,
                prompt_map[first_div["prompt"]],
                first_div["forced_first_diff_step"],
                args.forced_steps,
            )

    fused_active = (not args.mode.startswith("fused")) or (cand_stats["fused_calls"] > 0)
    passed = native_repeatable and fused_active and (first_div is None)

    report = {
        "status": "passed" if passed else ("invalid_no_fused_calls" if not fused_active else "failed"),
        "mode": args.mode,
        "model": str(args.original),
        "bundle": str(args.bundle),
        "forced_steps": args.forced_steps,
        "free_tokens": args.free_tokens,
        "kv_checkpoints": list(kv_ckpts),
        "layer_checkpoints": list(layer_ckpts),
        "environment": env_meta,
        "checkpoint": ckpt_meta,
        "native_repeatable": native_repeatable,
        "calibrations": calibrations,
        "call_stats": cand_stats,
        "checks": checks,
        "first_divergence": first_div,
        "first_divergence_diagnosis": diagnosis,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Validação profunda concluída: status={report['status']} fused_calls={cand_stats['fused_calls']} fallback_decode={cand_stats['fallback_decode_calls']}", flush=True)
    print(f"Relatório: {args.output}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

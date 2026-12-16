"""Analisa resultados CUDA densos sem acessar a GPU."""
import argparse
import json
from pathlib import Path
import numpy as np


def analyze(raw):
    rng = np.random.default_rng(42)
    native = raw["modes"]["native"]["timings"]
    modes = [m for m in raw["modes"].keys() if m != "native"]
    fidelity = {}
    for mode, cases in raw.get("checks", {}).items():
        fidelity[mode] = all(
            all(case.get(k, False) for k in ("input_equal", "logits_bitwise_equal", "decode_logits_bitwise_equal", "tokens_equal"))
            for case in cases.values()) and bool(cases)
    result = {"model": raw["model"], "fidelity": fidelity, "scenarios": {},
              "limitations": ["Processos separados sem alternância entre modos.",
                              "GPU compartilhada e contexto CUDA excluído do pico combinado.",
                              "Prefill compacto usa descompactação temporária.",
                              "A aprovação do Qwen3-4B requer medição própria."]}
    for mode in modes:
        result["scenarios"][mode] = {}
        for length, ref in native.items():
            if length not in raw["modes"][mode]["timings"]:
                continue
            cur = raw["modes"][mode]["timings"][length]
            a = np.asarray(ref["decode_samples_seconds"])
            b = np.asarray(cur["decode_samples_seconds"])
            ra = rng.choice(a, (5000, len(a)), replace=True)
            rb = rng.choice(b, (5000, len(b)), replace=True)
            ratio = np.median(ra, axis=1)/np.median(rb, axis=1)
            speed = float(np.median(a)/np.median(b))
            ttft = cur["ttft_median_ms"]/ref["ttft_median_ms"]-1
            p95 = cur["token_p95_ms"]/ref["token_p95_ms"]-1
            peak = 1-cur["peak_allocated_combined_bytes"]/ref["peak_allocated_combined_bytes"]
            result["scenarios"][mode][length] = {
                "decode_speedup": speed, "decode_speedup_ci95": np.percentile(ratio, [2.5, 97.5]).tolist(),
                "ttft_regression": ttft, "p95_regression": p95,
                "peak_memory_reduction": peak, "speed_target": speed >= 1.10,
                "ttft_target": ttft <= .05, "p95_target": p95 <= .05,
                "peak_target": peak >= .15}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--prefix", type=Path, default=Path("reports/decisao-dense-cuda"))
    args = p.parse_args()
    r = analyze(json.loads(args.input.read_text()))
    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    args.prefix.with_suffix(".json").write_text(json.dumps(r, indent=2, ensure_ascii=False)+"\n")
    lines = ["# Análise CUDA densa", "", f"Modelo `{r['model']}`.", "",
             "## Fidelidade", ""]
    for mode, ok in r["fidelity"].items():
        lines.append(f"- {mode}: {'aprovada nos casos medidos' if ok else 'não comprovada'}")
    lines += ["", "## Desempenho", "",
              "| Modo | Entrada | Ganho decode | IC 95% | Δ TTFT | Δ p95 | Economia pico |",
              "|---|---:|---:|---|---:|---:|---:|"]
    for mode, scenarios in r["scenarios"].items():
        for length, s in scenarios.items():
            ci = s["decode_speedup_ci95"]
            lines.append(f"| {mode} | {length} | {s['decode_speedup']:.3f}× | {ci[0]:.3f}–{ci[1]:.3f} | {s['ttft_regression']:.1%} | {s['p95_regression']:.1%} | {s['peak_memory_reduction']:.1%} |")
    lines += ["", "## Limites", "", *["- "+x for x in r["limitations"]], "",
              "O intervalo usa bootstrap independente das amostras de cada processo. A aprovação integral exige também tamanho do pacote e VRAM residente dos pesos."]
    args.prefix.with_suffix(".md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()

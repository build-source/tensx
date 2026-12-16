"""Compara um worker fused_exact com o controle nativo gravado."""
import argparse
import json
import statistics
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/fused-exact-06b.json"))
    args = p.parse_args()
    base, run = [json.loads(path.read_text()) for path in (args.native, args.candidate)]
    if (base["mode"] != "native" or run["mode"] != "fused_exact" or not run["eligible_fused_exact"]
            or not base["fidelity"] or base["fidelity"].keys() != run["fidelity"].keys()):
        raise ValueError("Execuções incompatíveis ou sem fusão ativa")
    checks = {}
    for name, expected in base["fidelity"].items():
        checks[name] = {key: expected[key] == run["fidelity"][name][key] for key in
                        ("input_ids","logits_sha256","decode_logits_sha256","generated_ids")}
    times = {}
    for length, samples in run["timings"].items():
        reference = base["timings"][length][0]["generated_ids"]
        times[length] = {
            "generated_ids_equal": all(s["generated_ids"] == reference for s in samples),
            "repeats": len(samples), "tokens": len(reference[0]),
            "median_tokens_s": (len(reference[0])-1)/statistics.median(s["decode_seconds"] for s in samples)}
    report = {"checks": checks, "eligible": run["eligible_fused_exact"], "linears":run["replaced_linears"],
              "timings": times, "candidate": str(args.candidate), "native": str(args.native),
              "scope": "Triagem sem pareamento. O hash da decodificação cobre oito posições por prompt."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    return int(not all(all(c.values()) for c in checks.values()) or
               not all(t["generated_ids_equal"] for t in times.values()))

if __name__ == "__main__":
    raise SystemExit(main())

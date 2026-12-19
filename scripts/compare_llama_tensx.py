#!/usr/bin/env python3
"""Compare historical llama-bench BF16 output with TensX decode and prefill runs."""
import argparse
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama", required=True, help="llama-bench JSON array")
    parser.add_argument("--tensx-decode", required=True, help="TensX bench with length 1")
    parser.add_argument("--tensx-prefill", required=True, help="TensX bench with matching prompt length")
    args = parser.parse_args()
    rows = read(args.llama)
    dec, pre = read(args.tensx_decode), read(args.tensx_prefill)
    tg = next(r for r in rows if r["n_prompt"] == 0 and r["n_gen"] > 0 and r.get("n_depth", 0) == 0)
    pp = next(r for r in rows if r["n_prompt"] > 0 and r["n_gen"] == 0 and r.get("n_depth", 0) == 0)
    if dec["length"] != 1 or dec["tokens"] != tg["n_gen"] or pre["length"] != pp["n_prompt"]:
        parser.error("Decode or prefill lengths do not match the comparison protocol")
    if dec["gpu"] != tg["gpu_info"] or pre["gpu"] != pp["gpu_info"]:
        parser.error("GPU names differ")
    if dec.get("spec_k", 0) or pre.get("spec_k", 0):
        parser.error("Disable speculative decoding for this comparison")
    print(f'{tg["model_type"]} | {tg["gpu_info"]}')
    for name, original, tensx in [
        ("Decode", tg["avg_ts"], dec["decode_tokens_per_second"]),
        (f'Prefill {pp["n_prompt"]}', pp["avg_ts"], pre["prefill_tokens_per_second"]),
    ]:
        print(f"{name}: llama.cpp {original:.2f} tok/s | TensX {tensx:.2f} tok/s | {(tensx / original - 1) * 100:+.2f}%")
    print("Decode starts with 0 prompt tokens in llama-bench and 1 in TensX. Engines and timing methods differ.")
    print("Confirm checkpoint identity, precision, GPU offload and machine load before interpreting results.")

if __name__ == "__main__":
    main()

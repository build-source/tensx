"""Validação integral de um tensor real com o codec experimental de expoentes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from . import exponent
from .analysis import sample
from .safetensors import SafeFile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tensor", default="model.layers.0.mlp.gate_proj.weight")
    p.add_argument("--output", type=Path, default=Path("reports/real-roundtrip.json"))
    args = p.parse_args()
    file = SafeFile(args.checkpoint)
    words = file.words(args.tensor)
    train, _ = sample(words, args.tensor, 42, 64)
    counts = np.bincount(((train >> 7) & 255).reshape(-1), minlength=256)
    table = np.argsort(-counts, kind="stable")[:7].astype(np.uint8)
    start = time.perf_counter()
    packed = exponent.encode(words, table, 3)
    encode_seconds = time.perf_counter() - start
    start = time.perf_counter()
    restored = exponent.decode(packed)
    decode_seconds = time.perf_counter() - start
    original_hash = hashlib.sha256(words).hexdigest()
    restored_hash = hashlib.sha256(restored.astype("<u2").tobytes()).hexdigest()
    if original_hash != restored_hash or not np.array_equal(words, restored):
        raise RuntimeError("Restauração divergente")
    report = {"tensor": args.tensor, "shape": file.tensors[args.tensor]["shape"],
              "native_bytes": words.nbytes, "encoded_bytes": len(packed),
              "sha256_original": original_hash, "sha256_restored": restored_hash,
              "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
              "table": table.tolist(), "bits": 3, "bitwise_equal": True,
              "scope": "Um tensor completo. Tabela escolhida na amostra de treino; tempo CPU sem GPU."}
    del words
    file.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

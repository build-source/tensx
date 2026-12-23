#!/usr/bin/env python3
"""Baixa metadados de revisões oficiais fixadas, sem baixar pesos ou executar código remoto."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


MODELS = {
    "mistral5": (
        "mistralai/NemoChonk-Nano-95B-A7B-Preview", "001e8a39c5a0559a4da5683056bcc5547f0a2a18",
        ("README.md", "LICENSE.md"),
    ),
    "kimi": (
        "moonshotai/Kimi-K2.6", "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
        ("configuration_deepseek.py", "configuration_kimi_k25.py",
         "modeling_deepseek.py", "modeling_kimi_k25.py"),
    ),
    "deepseek": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522",
        ("inference/model.py", "inference/convert.py", "inference/kernel.py"),
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-code", action="store_true",
                        help="Inclui arquivos de referência para leitura, sem executá-los")
    args = parser.parse_args()
    repo, revision, reference = MODELS[args.model]
    if args.model == "mistral5":
        files = ("params.json", "consolidated.safetensors.index.json", "tekken.json")
    else:
        files = ("config.json", "model.safetensors.index.json", "tokenizer_config.json")
    if args.reference_code:
        files += reference
    dest = args.output / args.model / revision
    dest.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name in files:
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if name.endswith(".json"):
            json.loads(data)
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
        checksums[name] = hashlib.sha256(data).hexdigest()
    manifest = {"repository": repo, "revision": revision, "sha256": checksums}
    (dest / "metadata-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()

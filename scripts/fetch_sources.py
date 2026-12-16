"""Baixa arquivos fixados e verifica hashes publicados pelo repositório."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def verify(path, info):
    if not path.exists() or path.stat().st_size != info["size"]:
        return False
    sha256 = hashlib.sha256()
    sha1 = hashlib.sha1(f'blob {info["size"]}\0'.encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha256.update(chunk)
            sha1.update(chunk)
    return (sha256.hexdigest() == info["lfs_sha256"] if info["lfs_sha256"]
            else sha1.hexdigest() == info["git_blob_sha1"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["Qwen3-0.6B", "Qwen3-30B-A3B", "Qwen3-4B"])
    args = p.parse_args()
    spec = json.loads((ROOT / "manifests/sources.json").read_text())[args.model]
    dest = ROOT / "data" / args.model
    dest.mkdir(parents=True, exist_ok=True)
    for name in spec["download"]:
        path = dest / name
        info = spec["files"][name]
        if verify(path, info):
            print(f"Verificado {name}", flush=True)
            continue
        url = f'https://huggingface.co/{spec["repo"]}/resolve/{spec["revision"]}/{name}'
        temp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as f:
            for chunk in iter(lambda: response.read(8 << 20), b""):
                f.write(chunk)
        if not verify(temp, info):
            raise ValueError(f"Hash ou tamanho inválido: {name}")
        temp.replace(path)
        print(f"Baixado e verificado {name}", flush=True)


if __name__ == "__main__":
    main()

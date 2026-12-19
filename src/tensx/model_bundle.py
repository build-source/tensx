"""Compilação e restauração de checkpoints Safetensors divididos em arquivos."""
import argparse
import json
import shutil
from pathlib import Path
from .container import pack, restore, restore_resources, valid_asset_name
from .cli import sha256

ASSETS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "merges.txt", "vocab.json", "LICENSE")
INDEX = "model.safetensors.index.json"


def shard_names(index):
    names = sorted(set(index["weight_map"].values()))
    if not names or any(not valid_asset_name(n) or not n.endswith(".safetensors") for n in names):
        raise ValueError("Índice de shards inválido")
    return names


def pack_model(source, dest, model_id=None, revision=None, license_id=None):
    source, dest = Path(source), Path(dest)
    index = json.loads((source/INDEX).read_text())
    names = shard_names(index)
    assets = [source/INDEX] + [source/n for n in ASSETS if (source/n).is_file()]
    dest.mkdir(parents=True, exist_ok=False)
    try:
        shards = []
        for i, name in enumerate(names):
            output = dest/(name+".tensx")
            pack(source/name, output, assets if i == 0 else (), model_id, revision, license_id)
            shards.append({"source": name, "bundle": output.name,
                           "source_sha256": sha256(source/name), "bundle_sha256": sha256(output),
                           "bundle_bytes": output.stat().st_size})
        manifest = {"format": "tensx-model-v1", "model_id": model_id, "revision": revision,
                    "license": license_id, "shards": shards,
                    "resources": {p.name: sha256(p) for p in assets}}
        (dest/"model.tensx.json").write_text(json.dumps(manifest, indent=2)+"\n")
    except BaseException:
        shutil.rmtree(dest)
        raise


def restore_model(source, dest):
    source, dest = Path(source), Path(dest)
    m = json.loads((source/"model.tensx.json").read_text())
    if m.get("format") != "tensx-model-v1" or not m["shards"]:
        raise ValueError("Manifesto de modelo inválido")
    for shard in m["shards"]:
        if not valid_asset_name(shard["source"]) or not valid_asset_name(shard["bundle"]):
            raise ValueError("Nome de shard inválido")
        if sha256(source/shard["bundle"]) != shard["bundle_sha256"]:
            raise ValueError("Hash do pacote divergente")
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for shard in m["shards"]:
            output = dest/shard["source"]
            restore(source/shard["bundle"], output)
            if sha256(output) != shard["source_sha256"]:
                raise ValueError("Hash do shard divergente")
        restore_resources(source/m["shards"][0]["bundle"], dest/"assets")
        for name, digest in m["resources"].items():
            if not valid_asset_name(name) or (dest/name).exists():
                raise ValueError("Recurso inválido")
            asset = dest/"assets"/name
            if sha256(asset) != digest:
                raise ValueError("Hash do recurso divergente")
            asset.rename(dest/name)
        (dest/"assets").rmdir()
    except BaseException:
        shutil.rmtree(dest)
        raise


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("pack")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("dest", type=Path)
    cmd.add_argument("--model-id")
    cmd.add_argument("--revision")
    cmd.add_argument("--license")
    cmd = sub.add_parser("restore")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("dest", type=Path)
    args = p.parse_args()
    if args.action == "pack":
        pack_model(args.source, args.dest, args.model_id, args.revision, args.license)
    else:
        restore_model(args.source, args.dest)


if __name__ == "__main__":
    main()

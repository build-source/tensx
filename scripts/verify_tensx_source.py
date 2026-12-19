#!/usr/bin/env python3
"""Compare original safetensors and resources with the TensX manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def child(directory, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Nome inválido no manifesto")
    return directory / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"status": "failed", "shards": [], "resources": []}
    start = time.monotonic()
    try:
        manifest_path = args.bundle / "model.tensx.json"
        report["manifest_sha256"] = digest(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if manifest["format"] != "tensx-model-v1" or not manifest["shards"]:
            raise ValueError("Manifesto inválido")
        for shard in manifest["shards"]:
            source = child(args.source, shard["source"])
            actual = digest(source)
            if actual != shard["source_sha256"]:
                raise ValueError("SHA-256 de origem divergente em " + source.name)
            report["shards"].append({"name": source.name, "sha256": actual})
        first = child(args.bundle, manifest["shards"][0]["bundle"])
        with first.open("rb") as stream:
            header = stream.read(32)
            offset, length = struct.unpack_from("<QQ", header, 16)
            if length > 64 * 1024 * 1024 or offset + length > first.stat().st_size:
                raise ValueError("Manifesto do shard inválido")
            stream.seek(offset)
            shard_manifest = json.loads(stream.read(length))
        resources = {r["name"]: r for r in shard_manifest["resources"]}
        for name in manifest["resources"]:
            resource = child(args.source, name)
            if not resource.is_file():
                resource = child(args.source / "tokenizer-compat", name)
            actual = digest(resource)
            if name not in resources or actual != resources[name]["sha256"]:
                raise ValueError("SHA-256 do recurso divergente em " + name)
            report["resources"].append({"name": name, "sha256": actual})
        report["status"] = "passed"
    except (OSError, ValueError, KeyError, struct.error) as exc:
        report["error"] = str(exc)
    report["seconds"] = time.monotonic() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"])
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

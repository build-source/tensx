"""Compila e valida o checkpoint denso com recursos auxiliares."""
import hashlib
import json
import tempfile
import time
from pathlib import Path
from tensx.container import pack, restore, restore_resources, read_manifest
from tensx.cli import sha256

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/Qwen3-0.6B"
BUNDLE = ROOT / "data/artifacts/qwen3-0.6b-bundle.tensx"
ASSETS = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
          "merges.txt", "vocab.json", "LICENSE"]


def equal_files(a, b):
    with a.open("rb") as x, b.open("rb") as y:
        while True:
            left, right = x.read(1 << 20), y.read(1 << 20)
            if left != right:
                return False
            if not left:
                return True


def main():
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    pack(MODEL/"model.safetensors", BUNDLE, [MODEL/n for n in ASSETS],
         model_id="Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
         license_id="Apache-2.0")
    pack_time = time.perf_counter()-start
    with BUNDLE.open("rb") as f:
        m = read_manifest(f)
    with tempfile.TemporaryDirectory(dir=BUNDLE.parent) as tmp:
        temp = Path(tmp)
        start = time.perf_counter()
        restore(BUNDLE, temp/"model.safetensors")
        restore_resources(BUNDLE, temp/"assets")
        restore_time = time.perf_counter()-start
        if not equal_files(MODEL/"model.safetensors", temp/"model.safetensors"):
            raise RuntimeError("Arquivo de pesos divergente")
        for n in ASSETS:
            if not equal_files(MODEL/n, temp/"assets"/n):
                raise RuntimeError(f"Recurso divergente: {n}")
        restored_sha = sha256(temp/"model.safetensors")
    original = (MODEL/"model.safetensors").stat().st_size
    assets = sum((MODEL/n).stat().st_size for n in ASSETS)
    size = BUNDLE.stat().st_size
    referenced = sum(s["original_size"] for s in m["segments"] if s["codec"] == "reference")
    report = {"bundle": str(BUNDLE.relative_to(ROOT)), "source_bytes": original,
              "resource_bytes": assets, "bundle_bytes": size,
              "total_saving_percent": 100*(1-size/(original+assets)),
              "source_without_duplicate_bytes": original-referenced,
              "saving_vs_deduplicated_source_percent": 100*(1-size/(original-referenced+assets)),
              "referenced_bytes": referenced, "bundle_sha256": sha256(BUNDLE),
              "source_sha256": m["source_sha256"], "restored_sha256": restored_sha,
              "all_files_byte_equal": True, "pack_seconds": pack_time,
              "restore_weights_and_resources_seconds": restore_time,
              "codecs": {c: sum(s["codec"] == c for s in m["segments"])
                         for c in ("raw", "exponent3", "reference")},
              "resource_count": len(m["resources"])}
    (ROOT/"reports/bundle-validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Amostragem HTTP por intervalos de checkpoints públicos fixados por revisão."""
import argparse
import hashlib
import json
import re
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .analysis import analyze

REPO = "Qwen/Qwen3-30B-A3B"
REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"


def fetch(filename, start, size):
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start+size-1}"})
            with urllib.request.urlopen(req, timeout=60) as response:
                expected = f"bytes {start}-{start+size-1}/"
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError("Servidor não confirmou o intervalo solicitado")
                data = response.read(size+1)
                if len(data) != size:
                    raise ValueError("Intervalo truncado")
                return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def category(name):
    expert = re.search(r"\.mlp\.experts\.\d+\.(\w+)\.weight$", name)
    if expert:
        return "expert." + expert.group(1)
    return re.sub(r"^model\.layers\.\d+\.", "", name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path("data/Qwen3-30B-A3B/model.safetensors.index.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/Qwen3-30B-A3B/ranges"))
    parser.add_argument("--output", type=Path, default=Path("reports/qwen3-30b-a3b-sample.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    index = json.loads(args.index.read_text())["weight_map"]
    shards = sorted(set(index.values()))

    def header(shard):
        cache = args.cache / (shard + ".header")
        if cache.exists():
            data = cache.read_bytes()
        else:
            prefix = fetch(shard, 0, 8)
            n = struct.unpack("<Q", prefix)[0]
            if n > 16 << 20:
                raise ValueError("Cabeçalho excessivo")
            data = prefix + fetch(shard, 8, n)
            cache.write_bytes(data)
        n = struct.unpack_from("<Q", data)[0]
        return shard, (8+n, json.loads(data[8:8+n]))

    with ThreadPoolExecutor(max_workers=6) as pool:
        headers = dict(pool.map(header, shards))
    tensors = {}
    for name, shard in index.items():
        offset, h = headers[shard]
        t = h[name]
        a, b = t["data_offsets"]
        tensors[name] = (shard, offset+a, b-a, t)
    chosen = []
    for layer in (0, 12, 24, 36, 47):
        for expert in (0, 31, 63, 95, 127):
            for proj in ("down_proj", "gate_proj", "up_proj"):
                chosen.append(f"model.layers.{layer}.mlp.experts.{expert}.{proj}.weight")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            chosen.append(f"model.layers.{layer}.self_attn.{proj}.weight")
    chosen += ["model.embed_tokens.weight", "lm_head.weight"]

    def collect(name):
        shard, offset, size, t = tensors[name]
        if t["dtype"] != "BF16" or size < 131072:
            raise ValueError(f"Tensor inesperado: {name}")
        # Dois intervalos independentes de 32 KiB em posições alinhadas a 512 B.
        seed = int.from_bytes(hashlib.sha256(("42:"+name).encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        length = 32768
        half = size // 2
        starts = [int(rng.integers(0, (half-length)//512+1))*512,
                  ((half+511)//512)*512 + int(rng.integers(0, (size-((half+511)//512)*512-length)//512+1))*512]
        chunks, ranges = [], []
        for start in starts:
            cache = args.cache / (hashlib.sha256(f"{name}:{start}:{length}".encode()).hexdigest()+".bin")
            if cache.exists():
                chunk = cache.read_bytes()
            else:
                chunk = fetch(shard, offset+start, length)
                cache.write_bytes(chunk)
            if len(chunk) != length:
                raise ValueError("Cache truncado")
            chunks.append(chunk)
            ranges.append({"offset": offset+start, "length": length, "sha256": hashlib.sha256(chunk).hexdigest()})
        words = np.frombuffer(b"".join(chunks), dtype="<u2")
        row = analyze(words, name, seed=42, blocks=64, total_words=size//2)
        row.update({"shape": t["shape"], "dtype": t["dtype"], "shard": shard, "ranges": ranges})
        return row, words

    with ThreadPoolExecutor(max_workers=6) as pool:
        collected = list(pool.map(collect, chosen))
    rows = [row for row, _ in collected]
    expert_sets = {}
    for row, words in collected:
        match = re.search(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.weight", row["name"])
        if match:
            layer, expert, projection = match.groups()
            expert_sets.setdefault(f"layer_{layer}.{projection}", []).append((expert, words))
    sharing = {}
    for group, entries in expert_sets.items():
        sizes = {}
        for width in (16, 256):
            seen, repeated, count = set(), 0, 0
            for expert, words in entries:
                patterns = {block.tobytes() for block in words.reshape(-1, width)}
                repeated += len(patterns & seen)
                count += len(patterns)
                seen.update(patterns)
            sizes[str(width)] = {"unique_blocks_per_expert_sum": count,
                                 "repeated_across_experts": repeated}
        distances = []
        for i in range(1, len(entries)):
            query = entries[i][1].reshape(-1, 16)[:64]
            candidates = np.concatenate([w.reshape(-1, 16)[:64] for _, w in entries[:i]])
            nearest = np.min(np.count_nonzero(query[:, None, :] != candidates[None, :, :], axis=2), axis=1)
            distances.extend(nearest.tolist())
        sharing[group] = {"exact": sizes, "nearest_16_word_mean_differences": float(np.mean(distances))}

    groups = {}
    for name, (_, _, size, t) in tensors.items():
        cat = category(name)
        group = groups.setdefault(cat, {"total_bytes": 0, "sample_native": 0, "samples": 0, "methods": {}})
        group["total_bytes"] += size
    for row in rows:
        g = groups[category(row["name"])]
        g["samples"] += 1
        g["sample_native"] += row["native_bytes"]
        for method, cost in row["methods"].items():
            g["methods"][method] = g["methods"].get(method, 0) + min(cost, row["native_bytes"])
    methods = sorted({m for r in rows for m in r["methods"]})
    total = sum(g["total_bytes"] for g in groups.values())
    projections = {}
    for method in methods:
        projections[method] = round(sum(
            g["total_bytes"] * (g["methods"].get(method, g["sample_native"]) / g["sample_native"] if g["sample_native"] else 1)
            for g in groups.values()))
    report = {"repo": REPO, "revision": REVISION, "seed": 42, "tensor_bytes": total,
              "projection_note": "Estimativa estratificada por nome de projeção. Categorias sem amostra ficam nativas. Intervalos contíguos amostrados, sem execução GPU. Custos incluem tabelas por tensor amostrado; manifesto, índice e alinhamento do contêiner ainda pendentes.",
              "projected_method_bytes": projections, "groups": groups, "expert_sharing_samples": sharing, "tensors": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"{len(rows)} tensores amostrados: {args.output}")


if __name__ == "__main__":
    main()

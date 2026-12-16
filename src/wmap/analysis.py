"""Estimativas por amostragem sem alteração do checkpoint."""
import hashlib
import numpy as np
from .interval import encode_block


def sample(words, name, seed, blocks):
    n = len(words) // 256
    key = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    indices = rng.choice(n, size=min(n, 2 * blocks), replace=False)
    # Para tensores pequenos manter pelo menos uma amostra de avaliação.
    split = len(indices) // 2
    view = words[:n*256].reshape(n, 256)
    return view[indices[:split]], view[indices[split:]]


def dictionary_cost(train, test, width):
    a, b = train.reshape(-1, width), test.reshape(-1, width)
    patterns, counts = np.unique(a, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:16]
    table = patterns[order]
    distance = np.full(len(b), width, dtype=np.int32)
    for row in table:
        distance = np.minimum(distance, np.count_nonzero(b != row, axis=1))
    # Modo 1 B, índice 1 B, máscara ceil(n/8), palavras literais 2 B.
    costs = np.minimum(1 + 2*width, 2 + (width+7)//8 + 2*distance)
    return float(costs.sum()), 16 + table.nbytes, len(b), width


def xor_cost(train, test, width=32):
    a = train.reshape(-1, width).astype("<u2").view(np.uint8).reshape(-1, width*2)
    b = test.reshape(-1, width).astype("<u2").view(np.uint8).reshape(-1, width*2)
    bits = np.unpackbits(a[:, :, None], axis=2, bitorder="little").sum(axis=0)
    base = np.packbits((bits * 2 >= len(a)).astype(np.uint8), axis=1, bitorder="little").reshape(-1)
    nonzero = np.count_nonzero(b ^ base, axis=1)
    costs = np.minimum(1 + 2*width, 1 + (2*width+7)//8 + nonzero)
    return float(costs.sum()), 16 + base.nbytes, len(b), width


def exponent_cost(train, test, bits):
    ex = ((train >> 7) & 255).reshape(-1)
    counts = np.bincount(ex, minlength=256)
    k = (1 << bits) - 1
    table = np.argsort(-counts, kind="stable")[:k]
    test_ex = ((test >> 7) & 255).reshape(-1)
    escapes = int(np.count_nonzero(~np.isin(test_ex, table)))
    # 8 bits sinal/fração, código de bits fixos, expoente literal no escape.
    cost = (len(test_ex) * (8+bits) + escapes*8 + 7)//8
    return cost, 16 + k, escapes


def analyze(words, name, seed=42, blocks=64, total_words=None):
    total = len(words) if total_words is None else total_words
    result = {"name": name, "words": total, "native_bytes": total*2,
              "methods": {"native": total*2}}
    if total < 1024:
        result["note"] = "Tensor pequeno mantido nativo"
        return result
    train, test = sample(words, name, seed, blocks)
    result["train_blocks"] = len(train)
    result["test_blocks"] = len(test)
    exponents = ((test >> 7) & 255).reshape(-1)
    counts = np.bincount(exponents, minlength=256)
    probabilities = counts[counts > 0] / len(exponents)
    result["sample_stats"] = {
        "exponent_entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()),
        "distinct_exponents": int(np.count_nonzero(counts)),
        "distinct_256_word_blocks": int(len(np.unique(test, axis=0))),
        "top_exponents": [[int(i), int(counts[i])] for i in np.argsort(-counts, kind="stable")[:8]],
    }
    full_blocks, tail = divmod(total, 256)
    def project(sample_bytes, samples, width, overhead):
        # Projetar somente blocos completos. Bordas ficam nativas.
        units = full_blocks * 256 // width
        return int(np.ceil(sample_bytes / samples * units)) + overhead + tail*2
    for steps, label in [(False, "interval_fixed"), (True, "interval_steps")]:
        sizes = [len(encode_block(row, steps)) for row in test]
        raw = sum(s == 516 for s in sizes)
        result[label + "_raw_fraction"] = raw / len(test)
        result["methods"][label] = project(sum(sizes), len(test), 256, 16)
    for width in (8, 16, 32, 64):
        cost, table, n, width = dictionary_cost(train, test, width)
        result["methods"][f"dictionary_{width}"] = project(cost, n, width, table)
    cost, table, n, width = xor_cost(train, test)
    result["methods"]["xor_32"] = project(cost, n, width, table)
    for bits in (2, 3, 4, 5, 6):
        cost, table, escapes = exponent_cost(train, test, bits)
        result["methods"][f"exponent_{bits}"] = int(np.ceil(cost / test.size * (full_blocks*256))) + table + tail*2
    result["best"] = min(result["methods"], key=result["methods"].get)
    return result

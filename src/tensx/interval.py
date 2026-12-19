"""Bloco experimental de 256 palavras BF16, tratado apenas como uint16."""
import numpy as np

BLOCK = 256


def encode_block(words: np.ndarray, try_steps: bool = True) -> bytes:
    x = np.asarray(words, dtype=np.uint16).reshape(-1)
    if len(x) != BLOCK:
        raise ValueError("O bloco deve conter 256 palavras")
    u = (x & 0x7fff).astype(np.int32)
    ordered = np.sort(u)
    extended = np.concatenate((ordered, ordered + 32768))
    counts = np.searchsorted(extended, ordered + 1024, side="left") - np.arange(BLOCK)
    base = int(ordered[int(np.argmax(counts))])
    d = (u - base) & 32767
    q = d >> 10
    positions = np.flatnonzero(q)
    descriptor = base
    corrections = bytearray(32)
    step_found = None
    if len(positions) <= 32:
        for step in range(32 if try_steps else 1):
            slots = ((positions % 32) + (positions // 32) * step) % 32
            if len(np.unique(slots)) == len(slots):
                step_found = step
                for pos, slot in zip(positions, slots):
                    corrections[int(slot)] = (int(pos) // 32 << 5) | int(q[pos])
                break
    if step_found is None:
        return (1 << 20).to_bytes(4, "little") + x.astype("<u2").tobytes()
    descriptor |= step_found << 15
    low = (d & 255).astype(np.uint8).tobytes()
    high = ((d >> 8) & 3) | ((x.astype(np.int32) >> 15) << 2)
    bits = ((high[:, None] >> np.arange(3)) & 1).astype(np.uint8).reshape(-1)
    return descriptor.to_bytes(4, "little") + low + np.packbits(bits, bitorder="little").tobytes() + corrections


def decode_block(data: bytes) -> np.ndarray:
    if len(data) < 4:
        raise ValueError("Descritor truncado")
    descriptor = int.from_bytes(data[:4], "little")
    if descriptor >> 21:
        raise ValueError("Descritor inválido")
    if descriptor & (1 << 20):
        if len(data) != 516 or descriptor != 1 << 20:
            raise ValueError("Bloco bruto inválido")
        return np.frombuffer(data, dtype="<u2", offset=4).copy()
    if len(data) != 388:
        raise ValueError("Bloco compacto inválido")
    base, step = descriptor & 32767, (descriptor >> 15) & 31
    low = np.frombuffer(data, dtype=np.uint8, count=256, offset=4).astype(np.int32)
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8, count=96, offset=260), bitorder="little")
    high = (bits.reshape(256, 3) * (1 << np.arange(3))).sum(axis=1)
    correction = np.frombuffer(data, dtype=np.uint8, count=32, offset=356)
    pos = np.arange(256)
    entry = correction[((pos % 32) + (pos // 32) * step) % 32]
    q = np.where((entry >> 5) == pos // 32, entry & 31, 0).astype(np.int32)
    return (((base + low + ((high & 3) << 8) + (q << 10)) & 32767) | ((high >> 2) << 15)).astype(np.uint16)

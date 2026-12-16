"""Codec experimental de expoentes BF16 com escape literal."""
import struct
import numpy as np

HEADER = struct.Struct("<4sBBHQ")


def encode(words, table, bits):
    x = np.asarray(words, dtype=np.uint16).reshape(-1)
    table = np.asarray(table, dtype=np.uint8).reshape(-1)
    if not 1 <= bits <= 7 or len(table) != (1 << bits)-1 or len(np.unique(table)) != len(table):
        raise ValueError("Tabela inválida")
    lookup = np.full(256, len(table), dtype=np.uint8)
    lookup[table] = np.arange(len(table), dtype=np.uint8)
    ex = ((x >> 7) & 255).astype(np.uint8)
    codes = lookup[ex]
    common = ((x & 127) | ((x >> 8) & 128)).astype(np.uint8)
    packed = np.packbits(((codes[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1), bitorder="little")
    return HEADER.pack(b"WXE1", bits, len(table), 0, len(x)) + table.tobytes() + common.tobytes() + packed.tobytes() + ex[codes == len(table)].tobytes()


def decode(data):
    if len(data) < HEADER.size:
        raise ValueError("Cabeçalho truncado")
    magic, bits, k, reserved, n = HEADER.unpack_from(data)
    if magic != b"WXE1" or not 1 <= bits <= 7 or k != (1 << bits)-1 or reserved:
        raise ValueError("Cabeçalho inválido")
    packed_size = (n*bits+7)//8
    start = HEADER.size
    end = start+k+n+packed_size
    if end > len(data):
        raise ValueError("Dados truncados")
    table = np.frombuffer(data, dtype=np.uint8, count=k, offset=start)
    common = np.frombuffer(data, dtype=np.uint8, count=n, offset=start+k)
    packed = np.frombuffer(data, dtype=np.uint8, count=packed_size, offset=start+k+n)
    bit_array = np.unpackbits(packed, bitorder="little")[:n*bits].reshape(n, bits)
    codes = (bit_array * (1 << np.arange(bits))).sum(axis=1)
    escaped = codes == k
    if len(data) != end + int(escaped.sum()):
        raise ValueError("Escapes inválidos")
    ex = np.empty(n, dtype=np.uint8)
    ex[~escaped] = table[codes[~escaped]]
    ex[escaped] = np.frombuffer(data, dtype=np.uint8, offset=end)
    return ((common.astype(np.uint16) & 127) | ((common.astype(np.uint16) & 128) << 8) | (ex.astype(np.uint16) << 7))

"""Leitura somente para análise de offsets e palavras, sem conversão numérica."""
import json
import mmap
import struct
from pathlib import Path
import numpy as np


class SafeFile:
    def __init__(self, path):
        self.file = Path(path).open("rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.map) < 8:
            raise ValueError("Arquivo truncado")
        size = struct.unpack_from("<Q", self.map)[0]
        if size > len(self.map) - 8:
            raise ValueError("Cabeçalho inválido")
        self.start = 8 + size
        self.header = json.loads(self.map[8:self.start])
        self.tensors = {k: v for k, v in self.header.items() if k != "__metadata__"}
        for name, t in self.tensors.items():
            a, b = t["data_offsets"]
            if not 0 <= a <= b <= len(self.map) - self.start:
                raise ValueError(f"Offsets inválidos: {name}")
            if t["dtype"] == "BF16" and b-a != 2 * int(np.prod(t["shape"], dtype=np.int64)):
                raise ValueError(f"Forma inválida: {name}")

    def words(self, name):
        t = self.tensors[name]
        if t["dtype"] != "BF16":
            raise ValueError("Tensor não BF16")
        a, b = t["data_offsets"]
        return np.frombuffer(self.map, dtype="<u2", count=(b-a)//2, offset=self.start+a)

    def close(self):
        self.map.close()
        self.file.close()

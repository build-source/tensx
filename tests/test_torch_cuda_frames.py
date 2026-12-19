import json
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tensx.container import pack, read_manifest, CHUNK
from tensx.torch_cuda import read_parts


def fixture(root):
    rng = np.random.default_rng(12)
    n = CHUNK + 512
    words = rng.integers(0, 65536, size=n//2, dtype=np.uint16)
    ex = rng.choice(np.array([120, 121, 122, 123, 124, 125, 126, 250], dtype=np.uint16),
                    size=len(words), p=[.14,.14,.14,.14,.14,.14,.14,.02])
    words = (words & np.uint16(0x807f)) | (ex << 7)
    header = json.dumps({"w": {"dtype": "BF16", "shape": [len(words)],
                               "data_offsets": [0, n]}}).encode()
    source = root/"model.safetensors"
    source.write_bytes(struct.pack("<Q", len(header))+header+words.astype("<u2").tobytes())
    bundle = root/"model.tensx"
    pack(source, bundle)
    return bundle, words


def reconstruct(parts):
    common, packed, escapes, table, offsets = parts
    n = len(common)
    bits = np.unpackbits(packed, bitorder="little")[:n*3].reshape(n, 3)
    codes = (bits * np.array([1,2,4], dtype=np.uint8)).sum(axis=1).astype(np.int64)
    ex = np.empty(n, dtype=np.uint8)
    for tile, offset in enumerate(offsets):
        a, b = tile*256, (tile+1)*256
        tile_codes = codes[a:b]
        mask = tile_codes == 7
        tile_ex = np.empty(256, dtype=np.uint8)
        tile_ex[~mask] = table[tile_codes[~mask]]
        tile_ex[mask] = escapes[int(offset):int(offset)+int(mask.sum())]
        ex[a:b] = tile_ex
    return ((common.astype(np.uint16) & 127) | ((common.astype(np.uint16) & 128) << 8)
            | (ex.astype(np.uint16) << 7))


class FrameTests(unittest.TestCase):
    def test_multiple_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, words = fixture(Path(tmp))
            with bundle.open("rb") as f:
                entry = next(e for e in read_manifest(f)["segments"] if e["name"] == "w")
                self.assertEqual(entry["codec"], "exponent3")
                parts = read_parts(f, entry)
            np.testing.assert_array_equal(reconstruct(parts), words)
            self.assertGreater(len(parts[-1]), CHUNK//2//256)

    def test_corrupted_frame_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = fixture(Path(tmp))
            with bundle.open("rb") as f:
                entry = next(e for e in read_manifest(f)["segments"] if e["name"] == "w")
            with bundle.open("r+b") as f:
                # Altera um byte do sinal/fração no primeiro quadro.
                f.seek(entry["offset"]+4+23)
                byte = f.read(1)
                f.seek(-1, 1)
                f.write(bytes([byte[0] ^ 1]))
            with bundle.open("rb") as f, self.assertRaises(ValueError):
                read_parts(f, entry)


if __name__ == "__main__":
    unittest.main()

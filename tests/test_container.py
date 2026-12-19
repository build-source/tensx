import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tensx.container import pack, restore, restore_stream, read_manifest, restore_resources


def fixture(path):
    words = np.array([0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 1]*1000, dtype="<u2").tobytes()
    other = b"abcde"
    gap = b"padding"
    a = len(words)
    header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "BF16", "shape": [a//2], "data_offsets": [0, a]},
        "b": {"dtype": "BF16", "shape": [a//2], "data_offsets": [a+len(gap), 2*a+len(gap)]},
        "c": {"dtype": "U8", "shape": [5], "data_offsets": [2*a+len(gap), 2*a+len(gap)+5]},
        "empty": {"dtype": "BF16", "shape": [0], "data_offsets": [0, 0]}
    }
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + words + gap + words + other + b"tail")


class ContainerTests(unittest.TestCase):
    def test_roundtrip_and_reference(self):
        with tempfile.TemporaryDirectory() as d:
            src, packed, restored = [Path(d)/n for n in ("a", "a.tensx", "restored")]
            fixture(src)
            pack(src, packed)
            with packed.open("rb") as f:
                m = restore_stream(f)
            self.assertTrue(any(e["codec"] == "reference" for e in m["segments"]))
            self.assertTrue(any(e["codec"] == "exponent3" for e in m["segments"]))
            restore(packed, restored)
            self.assertEqual(src.read_bytes(), restored.read_bytes())
            with self.assertRaises(FileExistsError):
                pack(src, packed)
            with self.assertRaises(FileExistsError):
                restore(packed, src)

    def test_corruption_never_publishes(self):
        with tempfile.TemporaryDirectory() as d:
            src, packed, broken, restored = [Path(d)/n for n in ("a", "p", "bad", "out")]
            fixture(src)
            pack(src, packed)
            with packed.open("rb") as f:
                m = read_manifest(f)
            entry = next(e for e in m["segments"] if e["codec"] == "exponent3")
            data = bytearray(packed.read_bytes())
            data[entry["offset"]+8] ^= 1
            broken.write_bytes(data)
            with self.assertRaises(ValueError):
                restore(broken, restored)
            self.assertFalse(restored.exists())
            data = bytearray(packed.read_bytes())
            data[-1] ^= 1
            broken.write_bytes(data)
            with self.assertRaises(ValueError):
                restore(broken, restored)
            self.assertFalse(restored.exists())
            broken.write_bytes(packed.read_bytes()[:-10])
            with self.assertRaises(ValueError):
                restore(broken, restored)

    def test_resources(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, bundle, resource = root/"a", root/"p", root/"config.json"
            fixture(src)
            resource.write_text('{"dtype":"bf16"}')
            pack(src, bundle, [resource], model_id="test", revision="abc")
            with bundle.open("rb") as f:
                m = restore_stream(f)
            self.assertEqual(m["model"]["revision"], "abc")
            restore_resources(bundle, root/"assets")
            self.assertEqual(resource.read_bytes(), (root/"assets"/resource.name).read_bytes())
            with self.assertRaises(FileExistsError):
                restore_resources(bundle, root/"assets")
            data = bytearray(bundle.read_bytes())
            data[m["resources"][0]["offset"]] ^= 1
            bundle.write_bytes(data)
            with bundle.open("rb") as f, self.assertRaises(ValueError):
                restore_stream(f)
            with self.assertRaises(ValueError):
                restore_resources(bundle, root/"bad-assets")
            self.assertFalse((root/"bad-assets").exists())

    def test_overlapping_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            src, packed = Path(d)/"a", Path(d)/"p"
            h = json.dumps({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
                            "y":{"dtype":"BF16","shape":[2],"data_offsets":[2,6]}}).encode()
            src.write_bytes(struct.pack("<Q", len(h))+h+bytes(6))
            with self.assertRaises(ValueError):
                pack(src, packed)
            self.assertFalse(packed.exists())


if __name__ == "__main__":
    unittest.main()

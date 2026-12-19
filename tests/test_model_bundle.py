import json
import struct
import tempfile
import unittest
from pathlib import Path
from tensx.model_bundle import pack_model, restore_model


def write_shard(path, name, data):
    header = json.dumps({name: {"dtype": "BF16", "shape": [len(data)//2],
                                "data_offsets": [0, len(data)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header))+header+data)


class ModelBundleTests(unittest.TestCase):
    def test_shards_and_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"source"
            source.mkdir()
            write_shard(source/"a.safetensors", "a", bytes(4096))
            write_shard(source/"b.safetensors", "b", bytes([128, 63])*2048)
            (source/"model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
            (source/"config.json").write_text("{}")
            pack_model(source, root/"packed", "test", "rev")
            restore_model(root/"packed", root/"restored")
            for p in source.iterdir():
                self.assertEqual(p.read_bytes(), (root/"restored"/p.name).read_bytes())
            (root/"packed/a.safetensors.tensx").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                restore_model(root/"packed", root/"bad")
            self.assertFalse((root/"bad").exists())


if __name__ == "__main__":
    unittest.main()

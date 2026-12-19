import unittest
import numpy as np
from tensx.interval import encode_block, decode_block
from tensx.exponent import encode, decode


class CodecTests(unittest.TestCase):
    def test_all_bf16_patterns(self):
        words = np.arange(65536, dtype=np.uint16)
        for block in words.reshape(-1, 256):
            for steps in (False, True):
                np.testing.assert_array_equal(decode_block(encode_block(block, steps)), block)
        for bits in (2, 3, 4, 5, 6):
            table = np.arange((1 << bits)-1, dtype=np.uint8)
            np.testing.assert_array_equal(decode(encode(words, table, bits)), words)

    def test_random_and_uniform(self):
        rng = np.random.default_rng(42)
        for block in [np.zeros(256, dtype=np.uint16), np.full(256, 0x8000, dtype=np.uint16),
                      *rng.integers(0, 65536, size=(100, 256), dtype=np.uint16)]:
            np.testing.assert_array_equal(decode_block(encode_block(block)), block)

    def test_compact_with_collisions(self):
        block = (10000 + np.arange(256) % 100).astype(np.uint16)
        block[[0, 32, 64, 96]] = [20000, 21000, 22000, 23000]
        packed = encode_block(block)
        self.assertEqual(len(packed), 388)
        self.assertGreater((int.from_bytes(packed[:4], "little") >> 15) & 31, 0)
        np.testing.assert_array_equal(decode_block(packed), block)

    def test_sparse_corrections(self):
        rng = np.random.default_rng(123)
        for _ in range(100):
            block = rng.integers(10000, 10500, size=256, dtype=np.uint16)
            indices = rng.choice(256, size=12, replace=False)
            block[indices] = rng.integers(16000, 32000, size=12, dtype=np.uint16)
            block |= rng.integers(0, 2, size=256, dtype=np.uint16) << 15
            packed = encode_block(block)
            np.testing.assert_array_equal(decode_block(packed), block)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            decode_block(b"\0")
        with self.assertRaises(ValueError):
            decode(b"WXE1")
        data = encode(np.arange(100, dtype=np.uint16), np.arange(7, dtype=np.uint8), 3)
        with self.assertRaises(ValueError):
            decode(data[:-1])


if __name__ == "__main__":
    unittest.main()

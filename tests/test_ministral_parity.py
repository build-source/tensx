import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

from scripts.validate_ministral_parity import compare_ids, sha256, suite, verify_hashes


class TokenizerStub:
    def decode(self, ids, skip_special_tokens=False):
        return str(ids[0])


class MinistralParityTests(unittest.TestCase):
    def test_suite_contains_native_tool_history(self):
        cases = dict(suite())
        self.assertIn("17 + 25", cases["sum"])
        self.assertIn("[AVAILABLE_TOOLS]", cases["tool_read"])
        self.assertIn("[TOOL_RESULTS]17 e 25[/TOOL_RESULTS]", cases["tool_write"])
        self.assertIn("[TOOL_CALLS]write_file[ARGS]", cases["tool_verify"])

    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights"
            path.write_bytes(b"bf16")
            self.assertEqual(sha256(path), hashlib.sha256(b"bf16").hexdigest())

    def test_source_hashes_reject_changes_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model").write_bytes(b"weights")
            digest = hashlib.sha256(b"weights").hexdigest()
            self.assertEqual(verify_hashes(root, {"model": digest}), {"model": digest})
            with self.assertRaises(ValueError):
                verify_hashes(root, {"model": "invalid"})
            with self.assertRaises(ValueError):
                verify_hashes(root, {"../model": digest})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch indisponível")
    def test_first_divergence_and_eos(self):
        import torch
        logits = torch.tensor([[0., 3., 1.], [1., 0., 4.], [9., 0., 1.]])
        result = compare_ids([1, 0, 2], logits, TokenizerStub(), {2})
        self.assertEqual(result["matching_prefix"], 1)
        self.assertEqual(result["first_divergence"]["reference_id"], 2)
        self.assertEqual(result["first_divergence"]["reference_rank_of_tensx"], 2)
        self.assertEqual(result["mismatches_on_tensx_path"], 2)
        stopped = compare_ids([1, 2, 0], logits, TokenizerStub(), {2})
        self.assertEqual(stopped["compared_steps"], 2)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            compare_ids([], [], TokenizerStub(), set())


if __name__ == "__main__":
    unittest.main()

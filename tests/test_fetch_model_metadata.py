import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_model_metadata.py"
spec = importlib.util.spec_from_file_location("fetch_model_metadata", SCRIPT)
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)


class FetchMetadata(unittest.TestCase):
    def test_pinned_revisions_and_no_weight_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            urls = []

            def fetch(url, timeout):
                urls.append(url)
                return io.BytesIO(b'{"ok":true}')

            with patch.object(metadata.urllib.request, "urlopen", side_effect=fetch), \
                 patch("sys.argv", [str(SCRIPT), "kimi", "--output", tmp]):
                metadata.main()
            _, revision, _ = metadata.MODELS["kimi"]
            target = Path(tmp) / "kimi" / revision
            manifest = json.loads((target / "metadata-manifest.json").read_text())
            self.assertEqual(manifest["revision"], revision)
            self.assertEqual(len(urls), 3)
            self.assertTrue(all(f"/resolve/{revision}/" in url for url in urls))
            self.assertFalse(any(url.endswith(".safetensors") for url in urls))
            self.assertEqual(manifest["sha256"]["config.json"],
                             hashlib.sha256((target / "config.json").read_bytes()).hexdigest())

    def test_reference_files_are_only_downloaded_on_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fetch(url, timeout):
                return io.BytesIO(b"source" if url.endswith(".py") else b"{}")

            with patch.object(metadata.urllib.request, "urlopen", side_effect=fetch), \
                 patch("sys.argv", [str(SCRIPT), "deepseek", "--output", tmp, "--reference-code"]):
                metadata.main()
            _, revision, _ = metadata.MODELS["deepseek"]
            self.assertTrue((Path(tmp) / "deepseek" / revision / "inference/model.py").is_file())


if __name__ == "__main__":
    unittest.main()

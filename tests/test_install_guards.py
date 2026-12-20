"""Installer validation without installing software or touching user configuration."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "posix", "Linux shell installer")
class InstallGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tensx-install-guards-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prefix = self.root / "prefix"
        self.env = dict(os.environ, HOME=str(self.root), XDG_CONFIG_HOME=str(self.root / "config"),
                        XDG_DATA_HOME=str(self.root / "data"))
        self.env.pop("TENSX_HOME", None)
        self.binary = self.root / "fake-tensx"
        self.binary.write_text('#!/bin/sh\necho \'{"studio":{"bundled":true}}\'\n')
        self.binary.chmod(0o755)

    def run_installer(self, *args):
        return subprocess.run([str(ROOT / "install.sh"), "--prefix", str(self.prefix),
                               "--binary", str(self.binary), *args], env=self.env,
                              capture_output=True, text=True, timeout=10)

    def test_rejects_invalid_profile_before_writing(self):
        self.assertNotEqual(self.run_installer("--profile", "unknown").returncode, 0)
        self.assertFalse(self.prefix.exists())

    def test_rejects_checksum_mismatch_before_writing(self):
        result = self.run_installer("--sha256", "0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256", result.stderr)
        self.assertFalse(self.prefix.exists())

    def test_headless_rejects_bundled_studio_before_writing(self):
        result = self.run_installer("--profile", "headless")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("inclui Studio", result.stderr)
        self.assertFalse(self.prefix.exists())

    def test_unmanaged_install_is_not_removed(self):
        self.prefix.mkdir()
        sentinel = self.prefix / "keep.txt"
        sentinel.write_text("preserve")
        result = self.run_installer("--uninstall")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sentinel.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()

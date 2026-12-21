import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_voice", ROOT / "scripts/setup-voice.py")
setup_voice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_voice)


class VoiceSetupTests(unittest.TestCase):
    def test_uses_configured_tensx_home(self):
        with patch.dict(os.environ, {"TENSX_HOME": "/example/tensx"}):
            self.assertEqual(setup_voice.default_home(), Path("/example/tensx"))

    def test_marks_model_ready_only_after_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)

            def create_env(env):
                python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                python.parent.mkdir(parents=True)
                python.touch()

            def run(command, **kwargs):
                if "snapshot_download" in " ".join(command):
                    model = Path(command[-1])
                    model.mkdir(parents=True)
                    (model / "model.bin").touch()
                    (model / "config.json").touch()
                return subprocess.CompletedProcess(command, 0)

            with patch("sys.argv", ["setup-voice.py", "--home", tmp, "--model", "small"]), \
                 patch.object(setup_voice.venv.EnvBuilder, "create", side_effect=create_env), \
                 patch.object(setup_voice.subprocess, "run", side_effect=run):
                setup_voice.main()
            self.assertEqual((home / "voice/model.txt").read_text().strip(), "small")

    def test_failed_download_does_not_mark_model_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("sys.argv", ["setup-voice.py", "--home", tmp]), \
                 patch.object(setup_voice.venv.EnvBuilder, "create"), \
                 patch.object(setup_voice.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")):
                with self.assertRaises(subprocess.CalledProcessError):
                    setup_voice.main()
            self.assertFalse((Path(tmp) / "voice/model.txt").exists())


if __name__ == "__main__":
    unittest.main()

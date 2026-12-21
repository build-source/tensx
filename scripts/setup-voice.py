#!/usr/bin/env python3
"""Instala o transcritor opcional no computador que executa o TensX."""

import argparse
import os
from pathlib import Path
import subprocess
import venv


def default_home():
    if os.environ.get("TENSX_HOME"):
        return Path(os.environ["TENSX_HOME"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "tensx"
    return Path(os.environ.get("HOME", ".")) / ".local/share/tensx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=default_home(), help="Diretório TENSX_HOME do servidor")
    parser.add_argument("--model", choices=["base", "small", "medium", "large-v3"], default="medium")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    requirements = next((p for p in (here / "requirements-voice.txt", here.parent / "requirements-voice.txt")
                         if p.is_file()), None)
    if requirements is None:
        parser.error("requirements-voice.txt não encontrado.")
    voice = args.home.expanduser().resolve() / "voice"
    env = voice / "venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(env)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements)], check=True)
    model = voice / "models" / args.model
    subprocess.run([
        str(python), "-c",
        "from huggingface_hub import snapshot_download; import sys; "
        "snapshot_download(repo_id='Systran/faster-whisper-' + sys.argv[1], "
        "local_dir=sys.argv[2], allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json'])",
        args.model, str(model),
    ], check=True, env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1"})
    if not (model / "model.bin").is_file() or not (model / "config.json").is_file():
        raise RuntimeError("O download do modelo está incompleto.")
    marker = voice / "model.txt.tmp"
    marker.write_text(args.model + "\n", encoding="utf-8")
    marker.replace(voice / "model.txt")
    print("Transcrição local configurada. Reinicie o servidor TensX.")


if __name__ == "__main__":
    main()

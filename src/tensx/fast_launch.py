"""Compilação e carga sob demanda da extensão C++ de lançamento cuLaunchKernel."""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sysconfig
from pathlib import Path

_EXT = None
_TRIED = False


def get_fast_launcher():
    """Retorna módulo nativo `_tensx_fast_launch` (ou None se compilador C++ ausente)."""
    global _EXT, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    src = Path(__file__).parent / "cuda" / "fast_launch.cpp"
    if not src.exists() or not shutil.which("g++"):
        return None
    include_dir = sysconfig.get_path("include")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path(__file__).parent / "cuda" / "__build__"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"_tensx_fast_launch_{digest}{ext_suffix}"
    if not target.exists():
        tmp = target.with_suffix(".tmp" + ext_suffix)
        cmd = [
            "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
            f"-I{include_dir}", str(src), "-ldl", "-o", str(tmp),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            tmp.replace(target)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            return None
    spec = importlib.util.spec_from_file_location("_tensx_fast_launch", str(target))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT = mod
    return _EXT

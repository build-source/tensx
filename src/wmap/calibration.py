"""Sonda automática de cancelamento e calibração de redução BF16 por forma e ambiente."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
import numpy as np

from .gpu import cuda_stream, module, prepare

# Cache de calibração por chave de ambiente + forma (rows, cols).
_CALIBRATION_CACHE: dict[tuple, dict] = {}
_CUDA_MODULE = None


def _get_module():
    global _CUDA_MODULE
    if _CUDA_MODULE is None:
        _CUDA_MODULE = module()
    return _CUDA_MODULE


def query_gpu_telemetry() -> dict:
    """Consulta driver, clocks e temperatura via nvidia-smi sem falhar se ausente."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "temperature_c": float(parts[2]),
            "graphics_clock_mhz": float(parts[3]),
            "memory_clock_mhz": float(parts[4]),
            "power_draw_w": float(parts[5]),
            "memory_used_mib": float(parts[6]),
            "memory_free_mib": float(parts[7]),
            "memory_total_mib": float(parts[8]),
        }
    except Exception:
        return {}


def checkpoint_hashes(root: Path) -> dict[str, str]:
    """Registra SHA-256 dos arquivos de configuração/índice e metadados de safetensors."""
    root = Path(root)
    info = {}
    if root.is_file():
        info[root.name] = hashlib.sha256(root.read_bytes()).hexdigest()
        return info
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        p = root / name
        if p.exists():
            info[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    # Para shards grandes, registrar tamanho + sha256 se manifesto existir ou cabeçalho safetensors.
    for p in sorted(root.glob("*.safetensors")):
        with p.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr = f.read(min(hdr_len, 1024 * 1024))
        info[p.name] = {
            "size_bytes": p.stat().st_size,
            "header_sha256": hashlib.sha256(hdr).hexdigest(),
        }
    return info


def environment_metadata(attn_implementation: str = "eager", seed: int = 42) -> dict:
    """Captura metadados reprodutíveis de hardware, CUDA, cuBLAS, Torch e CuPy."""
    import torch
    import cupy as cp
    import transformers

    cublas_ver = None
    driver_ver = None
    runtime_ver = None
    cc = None
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name()
        cc = list(torch.cuda.get_device_capability())
        try:
            handle = cp.cuda.device.get_cublas_handle()
            cublas_ver = int(cp.cuda.cublas.getVersion(handle))
            driver_ver = int(cp.cuda.runtime.driverGetVersion())
            runtime_ver = int(cp.cuda.runtime.runtimeGetVersion())
        except Exception:
            pass
    return {
        "gpu": gpu,
        "compute_capability": cc,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "cupy": str(cp.__version__),
        "cublas_version": cublas_ver,
        "cuda_runtime_version": runtime_ver,
        "cuda_driver_version": driver_ver,
        "transformers": str(transformers.__version__),
        "seed": seed,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "attn_implementation": attn_implementation,
        "telemetry": query_gpu_telemetry(),
    }


def _env_key(device=None):
    import torch
    import cupy as cp

    dev = torch.cuda.current_device() if device is None else torch.device(device).index
    if dev is None:
        dev = torch.cuda.current_device()
    cc = torch.cuda.get_device_capability(dev)
    cublas_ver = int(cp.cuda.cublas.getVersion(cp.cuda.device.get_cublas_handle()))
    return (
        dev,
        torch.cuda.get_device_name(dev),
        cc,
        str(torch.__version__),
        str(torch.version.cuda),
        str(cp.__version__),
        cublas_ver,
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.backends.cuda.matmul.allow_tf32),
        os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    )


def probe_reduction_signature(rows: int, cols: int, device=None) -> str | None:
    """Executa sonda de cancelamento (+2^30, -2^30, +1) contra F.linear em BF16."""
    import torch

    if rows < 2 or cols < 256 or cols % 256 != 0:
        return None
    dev = torch.device("cuda") if device is None else torch.device(device)
    w = torch.zeros((rows, cols), dtype=torch.bfloat16, device=dev)
    x = torch.ones((1, 1, cols), dtype=torch.bfloat16, device=dev)
    big = torch.tensor(float(2**30), dtype=torch.bfloat16, device=dev)
    neg = torch.tensor(-float(2**30), dtype=torch.bfloat16, device=dev)
    one = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)

    # Linha 0: +2^30 em 0, -2^30 em 16, +1 em 32 -> 1.0 para W=16/MMA, 0.0 para W=32
    w[0, 0] = big
    w[0, 16] = neg
    w[0, 32] = one
    # Linha 1: +2^30 em 0, -2^30 em 1, +1 em 32 -> 1.0 para MMA (K=8), 0.0 para W=16/W=32
    w[1, 0] = big
    w[1, 1] = neg
    w[1, 32] = one

    with torch.inference_mode():
        y = torch.nn.functional.linear(x, w).flatten().float().cpu().numpy()
    r0, r1 = float(y[0]), float(y[1])
    if r0 == 0.0 and r1 == 0.0:
        return "w32"
    if r0 == 1.0 and r1 == 0.0:
        return "w16"
    if r0 == 1.0 and r1 == 1.0:
        cc = torch.cuda.get_device_capability(dev)
        if rows % 16 == 0 and cc >= (8, 0):
            return "mma16"
    return None


def launch_config(strategy: str, rows: int, variant: str = "fused_exact") -> tuple[tuple[int], tuple[int]]:
    """Retorna (grid, block) para cada estratégia e variante exata."""
    if variant == "fused_opt":
        if strategy == "mma16":
            return ((rows + 15) // 16,), (512,)
        if strategy == "w16":
            # 2 linhas por warp -> 8 linhas por bloco de 128 threads
            return ((rows + 7) // 8,), (128,)
        if strategy == "w32":
            # Acima de 2048 linhas (ex.: 2560), 2 linhas/warp evita tail wave na RTX 4070
            if rows > 2048:
                return ((rows + 7) // 8,), (128,)
            return ((rows + 3) // 4,), (128,)
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    if strategy == "mma16":
        # Cada warp calcula 16 linhas; 4 warps por bloco = 64 linhas por bloco.
        return ((rows + 63) // 64,), (128,)
    if strategy in ("w16", "w32"):
        # Cada warp calcula 1 linha; 4 warps por bloco = 4 linhas por bloco.
        return ((rows + 3) // 4,), (128,)
    raise ValueError(f"Estratégia desconhecida: {strategy}")


def verify_strategy(
    rows: int,
    cols: int,
    strategy: str,
    kernel_name: str | None = None,
    grid_block: tuple[tuple[int], tuple[int]] | None = None,
    vectors: int = 4,
    device=None,
) -> dict:
    """Valida bit a bit um kernel WXE1 contra F.linear em controles adversariais e aleatórios."""
    import torch
    import cupy as cp

    dev = torch.device("cuda") if device is None else torch.device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(12345 + rows * 31 + cols)

    w_cpu = torch.randn((rows, cols), generator=gen, dtype=torch.bfloat16)
    # Inserir controles adversariais de cancelamento, desempate e zeros com sinal nas primeiras linhas.
    if rows >= 8:
        w_cpu[:6].zero_()
        big = torch.tensor(float(2**30), dtype=torch.bfloat16)
        neg = torch.tensor(-float(2**30), dtype=torch.bfloat16)
        one = torch.tensor(1.0, dtype=torch.bfloat16)
        w_cpu[0, [0, 16, 32]] = torch.stack([big, neg, one])
        w_cpu[1, [0, 16, 32]] = torch.stack([big, one, neg])
        w_cpu[2, [0, 1, 32]] = torch.stack([big, neg, one])
        w_cpu[3, [0, 8, 16]] = torch.stack([big, neg, one])
        w_cpu[4, [0, 32, 64]] = torch.stack([big, neg, one])
        # Desempate para par e zero negativo
        w_cpu[5, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)

    w_gpu = w_cpu.to(dev)
    parts = tuple(cp.asarray(a) for a in prepare(w_cpu.view(torch.uint16).numpy().ravel()))
    kname = kernel_name or f"fused_exact_{strategy}"
    kernel = _get_module().get_function(kname)
    grid, block = grid_block or launch_config(strategy, rows)
    stream = cuda_stream(torch.cuda.current_stream(dev))

    xs = [torch.ones((1, 1, cols), dtype=torch.bfloat16, device=dev)]
    for _ in range(vectors - 1):
        xs.append(torch.randn((1, 1, cols), generator=gen, dtype=torch.bfloat16).to(dev))

    out = torch.empty(rows, dtype=torch.bfloat16, device=dev)
    total_diffs = 0
    first_diff = None
    with torch.inference_mode():
        for vi, x in enumerate(xs):
            ref = torch.nn.functional.linear(x, w_gpu).flatten()
            kernel(
                grid,
                block,
                (*parts, np.uint64(x.data_ptr()), np.uint64(out.data_ptr()), np.int32(rows), np.int32(cols)),
                stream=stream,
            )
            torch.cuda.current_stream(dev).synchronize()
            diff_mask = out.view(torch.uint16) != ref.view(torch.uint16)
            n_diff = int(diff_mask.sum().item())
            total_diffs += n_diff
            if n_diff and first_diff is None:
                idx = int(diff_mask.nonzero(as_tuple=False)[0].item())
                first_diff = {
                    "vector_index": vi,
                    "row": idx,
                    "actual_bits": int(out.view(torch.uint16)[idx].item()),
                    "expected_bits": int(ref.view(torch.uint16)[idx].item()),
                }
    return {
        "verified": total_diffs == 0,
        "strategy": strategy,
        "kernel": kname,
        "rows": rows,
        "cols": cols,
        "vectors": vectors,
        "mismatches": total_diffs,
        "first_diff": first_diff,
    }


def calibrate_shape(
    rows: int,
    cols: int,
    dtype=None,
    has_bias: bool = False,
    device=None,
    variant: str = "fused_exact",
) -> dict:
    """Calibra e certifica automaticamente a estratégia fundida exata para (rows, cols)."""
    import torch

    if not torch.cuda.is_available():
        return {"eligible": False, "strategy": None, "reason": "cuda_unavailable"}
    if dtype is not None and dtype != torch.bfloat16:
        return {"eligible": False, "strategy": None, "reason": f"unsupported_dtype:{dtype}"}
    if has_bias:
        return {"eligible": False, "strategy": None, "reason": "bias_present"}
    if rows <= 0 or cols <= 0 or cols % 256 != 0:
        return {"eligible": False, "strategy": None, "reason": "shape_unaligned"}

    key = (_env_key(device), str(variant), int(rows), int(cols))
    cached = _CALIBRATION_CACHE.get(key)
    if cached is not None:
        return cached

    strategy = probe_reduction_signature(rows, cols, device=device)
    if strategy is None:
        res = {"eligible": False, "strategy": None, "reason": "probe_unknown_signature", "rows": rows, "cols": cols}
        _CALIBRATION_CACHE[key] = res
        return res

    prefix = "fused_opt" if variant == "fused_opt" else "fused_exact"
    kname = f"{prefix}_{strategy}"
    gb = launch_config(strategy, rows, variant=variant)
    ver = verify_strategy(rows, cols, strategy, kernel_name=kname, grid_block=gb, device=device)
    res = {
        "eligible": bool(ver["verified"]),
        "strategy": strategy if ver["verified"] else None,
        "probed_strategy": strategy,
        "variant": variant,
        "kernel": kname,
        "reason": "verified" if ver["verified"] else "verification_mismatch",
        "verification": ver,
        "rows": rows,
        "cols": cols,
    }
    _CALIBRATION_CACHE[key] = res
    return res


def clear_calibration_cache() -> None:
    _CALIBRATION_CACHE.clear()

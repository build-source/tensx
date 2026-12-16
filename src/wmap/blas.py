"""Chamada direta a cuBLAS para captura em CUDA Graphs."""
import ctypes as ct
from pathlib import Path
import numpy as np


class DirectBlas:
    def __init__(self, projection, stream):
        import cupy as cp
        import nvidia.cublas
        path = Path(next(iter(nvidia.cublas.__path__)))/"lib/libcublas.so.12"
        self.lib = ct.CDLL(str(path))
        p, i = ct.c_void_p, ct.c_int
        self.lib.cublasSetStream_v2.argtypes = [p, p]
        self.lib.cublasSetStream_v2.restype = i
        self.lib.cublasGemmEx.argtypes = [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i]
        self.lib.cublasGemmEx.restype = i
        self.handle = cp.cuda.device.get_cublas_handle()
        self.proj = projection
        self.alpha = np.array(1, dtype=np.float32)
        self.beta = np.array(0, dtype=np.float32)
        self.set_stream(stream.ptr)

    def set_stream(self, ptr):
        status = self.lib.cublasSetStream_v2(self.handle, ptr)
        if status:
            raise RuntimeError(f"cublasSetStream: {status}")

    def run(self):
        p = self.proj
        # CUBLAS_OP_T=1, OP_N=0, CUDA_R_16BF=14, CUDA_R_32F=0.
        status = self.lib.cublasGemmEx(
            self.handle, 1, 0, p.rows, 1, p.cols, self.alpha.ctypes.data,
            p.weights.data.ptr, 14, p.cols, p.input.data.ptr, 14, p.cols,
            self.beta.ctypes.data, p.output.data.ptr, 0, p.rows, 68, -1)
        if status:
            raise RuntimeError(f"cublasGemmEx: {status}")

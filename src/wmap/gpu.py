"""Preparação e execução do experimento CUDA de projeção isolada."""
from pathlib import Path
import numpy as np
from . import exponent


def prepare(words, table=None):
    """Converte WXE1 em regiões acessíveis por bloco de 256 palavras."""
    words = np.asarray(words, dtype=np.uint16).reshape(-1)
    if len(words) == 0 or len(words) % 256:
        raise ValueError("A projeção deve conter blocos completos")
    if table is None:
        counts = np.bincount((words >> 7) & 255, minlength=256)
        table = np.argsort(-counts, kind="stable")[:7].astype(np.uint8)
    frame = exponent.encode(words, table, 3)
    count = len(words)
    table = np.frombuffer(frame, dtype=np.uint8, count=7, offset=16)
    common = np.frombuffer(frame, dtype=np.uint8, count=count, offset=23)
    codes = np.frombuffer(frame, dtype=np.uint8, count=count*3//8, offset=23+count)
    escapes = np.frombuffer(frame, dtype=np.uint8, offset=23+count+count*3//8)
    lengths = np.count_nonzero(~np.isin(((words >> 7) & 255), table).reshape(-1, 256), axis=1)
    offsets64 = np.cumsum(lengths, dtype=np.uint64) - lengths
    if int(lengths.sum()) > np.iinfo(np.uint32).max:
        raise ValueError("Índice de escapes excede uint32")
    return (common, codes, escapes, table, offsets64.astype(np.uint32))


def prepare4(words, table=None):
    words = np.asarray(words, dtype=np.uint16).reshape(-1)
    ex = ((words >> 7) & 255).astype(np.uint8)
    if table is None:
        counts = np.bincount(ex, minlength=256)
        table = np.argsort(-counts, kind="stable")[:15].astype(np.uint8)
    table = np.asarray(table, dtype=np.uint8)
    if len(words) == 0 or len(words) % 256 or len(table) != 15 or len(np.unique(table)) != 15:
        raise ValueError("Blocos ou tabela inválidos")
    lookup = np.full(256, 15, dtype=np.uint8)
    lookup[table] = np.arange(15, dtype=np.uint8)
    codes = lookup[ex]
    common = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
    packed = codes[0::2] | (codes[1::2] << 4)
    escape = codes == 15
    lengths = np.count_nonzero(escape.reshape(-1, 256), axis=1)
    offsets = np.cumsum(lengths, dtype=np.uint64) - lengths
    if int(lengths.sum()) >= 1 << 31:
        raise ValueError("Índice de escapes excede 31 bits")
    offsets = offsets.astype(np.uint32)
    offsets[lengths == 0] |= np.uint32(0x80000000)
    return common, packed, ex[escape], table, offsets


def prepare_planes(words):
    words = np.asarray(words, dtype=np.uint16).reshape(-1)
    ex = ((words >> 7) & 255).astype(np.uint8)
    table = np.argsort(-np.bincount(ex, minlength=256), kind="stable")[:7].astype(np.uint8)
    lookup = np.full(256, 7, dtype=np.uint8)
    lookup[table] = np.arange(7, dtype=np.uint8)
    codes = lookup[ex].reshape(-1, 32)
    planes = np.zeros((len(codes), 3), dtype="<u4")
    shifts = np.arange(32, dtype=np.uint32)
    for bit in range(3):
        planes[:, bit] = np.bitwise_or.reduce(((codes.astype(np.uint32) >> bit) & 1) << shifts, axis=1)
    escape = codes == 7
    lengths = escape.sum(axis=1)
    offsets = np.cumsum(lengths, dtype=np.uint64) - lengths
    if int(lengths.sum()) >= 1 << 31:
        raise ValueError("Índice de escapes excede 31 bits")
    offsets = offsets.astype(np.uint32)
    offsets[lengths == 0] |= np.uint32(0x80000000)
    common = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
    return common, planes, ex[escape.reshape(-1)], table, offsets


def cuda_stream(torch_stream):
    """Cria visão CuPy de um stream PyTorch sem disparar aviso de depreciação."""
    import cupy as cp
    if hasattr(cp.cuda.Stream, "from_external"):
        return cp.cuda.Stream.from_external(torch_stream)
    return cp.cuda.ExternalStream(torch_stream.cuda_stream)


def module():
    import cupy as cp
    source = (Path(__file__).parent/"cuda/projection.cu").read_text()
    cc = cp.cuda.Device().compute_capability
    return cp.RawModule(code=source, options=("-std=c++14", f"-arch=sm_{cc}"), name_expressions=(
        "native_mv", "fused_exact", "fused_exact_w16", "fused_exact_w32", "fused_exact_mma16",
        "fused_opt_w16", "fused_opt_w32", "fused_opt_mma16", "embed_gather_wxe1",
        "fused_mv", "unpack_weights", "unpack_vector", "fused_mv4", "unpack_weights4",
        "fused_planes", "unpack_planes"))


class Projection:
    def __init__(self, words, rows, cols, cuda_module=None, table=None):
        import cupy as cp
        if cols % 256 or rows <= 0 or cols <= 0 or len(words) != rows*cols:
            raise ValueError("Dimensões incompatíveis")
        self.rows, self.cols = rows, cols
        self.tiles = rows*cols//256
        self.module = cuda_module or module()
        self.native = self.module.get_function("native_mv")
        self.fused = self.module.get_function("fused_mv")
        self.unpack = self.module.get_function("unpack_weights")
        self.fused4 = self.module.get_function("fused_mv4")
        self.unpack4 = self.module.get_function("unpack_weights4")
        self.planes_kernel = self.module.get_function("fused_planes")
        self.planes_unpack = self.module.get_function("unpack_planes")
        self.weights = cp.asarray(np.asarray(words, dtype=np.uint16))
        self.parts = tuple(cp.asarray(p) for p in prepare(words, table))
        self.parts4 = tuple(cp.asarray(p) for p in prepare4(words))
        self.planes = tuple(cp.asarray(p) for p in prepare_planes(words))
        self.output = cp.empty(rows, dtype=cp.float32)
        self.input = cp.empty(cols, dtype=cp.uint16)
        self.grid = ((rows+3)//4,)
        self.dims = (np.int32(rows), np.int32(cols))

    def run_native(self):
        self.native(self.grid, (128,), (self.weights, self.input, self.output, *self.dims))

    def run_fused(self):
        self.fused(self.grid, (128,), (*self.parts, self.input, self.output, *self.dims))

    def run_planes(self):
        self.planes_kernel(self.grid, (128,), (*self.planes, self.input, self.output, *self.dims))

    def run_separate_planes(self, buffer):
        groups = self.rows * self.cols // 32
        self.planes_unpack(((groups+3)//4,), (128,), (*self.planes, buffer, np.int32(groups)))
        self.native(self.grid, (128,), (buffer, self.input, self.output, *self.dims))

    def run_fused4(self):
        self.fused4(self.grid, (128,), (*self.parts4, self.input, self.output, *self.dims))

    def run_separate4(self, buffer):
        self.unpack4(((self.tiles+3)//4,), (128,), (*self.parts4, buffer, np.int32(self.tiles)))
        self.native(self.grid, (128,), (buffer, self.input, self.output, *self.dims))

    def run_separate(self, buffer):
        self.unpack(((self.tiles+3)//4,), (128,), (*self.parts, buffer, np.int32(self.tiles)))
        self.native(self.grid, (128,), (buffer, self.input, self.output, *self.dims))

    def run_blas(self, output=None):
        import cupy as cp
        c = cp.cuda.cublas
        if output is None:
            output = self.output
        alpha = np.array(1, dtype=np.float32)
        beta = np.array(0, dtype=np.float32)
        c.gemmEx(cp.cuda.device.get_cublas_handle(), c.CUBLAS_OP_T, c.CUBLAS_OP_N,
                 self.rows, 1, self.cols, alpha.ctypes.data,
                 self.weights.data.ptr, cp.cuda.runtime.CUDA_R_16BF, self.cols,
                 self.input.data.ptr, cp.cuda.runtime.CUDA_R_16BF, self.cols,
                 beta.ctypes.data, output.data.ptr, cp.cuda.runtime.CUDA_R_32F, self.rows,
                 c.CUBLAS_COMPUTE_32F, c.CUBLAS_GEMM_DEFAULT)

    @property
    def compressed_bytes(self):
        return sum(p.nbytes for p in self.parts)

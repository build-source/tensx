"""Integração experimental TensX com projeções lineares do Transformers."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from . import exponent
from .calibration import calibrate_shape, launch_config
from .container import read_manifest, FRAME, CHUNK
from .fast_launch import get_fast_launcher
from .gpu import cuda_stream, module


def read_parts(f, entry):
    """Lê quadros WXE1 e constrói índices CUDA sem expandir os pesos residentes."""
    f.seek(entry["offset"])
    left = entry["stored_size"]
    common, codes, escapes, offsets = [], [], [], []
    table = None
    escape_base = 0
    words = 0
    digest = hashlib.sha256()
    while left:
        prefix = f.read(4)
        if len(prefix) != 4:
            raise ValueError("Quadro truncado")
        size = FRAME.unpack(prefix)[0]
        left -= 4
        if not 23 <= size <= min(left, CHUNK*2+256):
            raise ValueError("Quadro inválido")
        frame = f.read(size)
        left -= size
        if len(frame) != size:
            raise ValueError("Quadro truncado")
        magic, bits, k, reserved, n = exponent.HEADER.unpack_from(frame)
        if magic != b"WXE1" or bits != 3 or k != 7 or reserved or n > CHUNK//2 or n % 256:
            raise ValueError("Quadro incompatível com CUDA")
        frame_table = np.frombuffer(frame, dtype=np.uint8, count=7, offset=16)
        if table is None:
            table = frame_table.copy()
        elif not np.array_equal(table, frame_table):
            raise ValueError("Tabela variável entre quadros")
        code_bytes = n*3//8
        c = np.frombuffer(frame, dtype=np.uint8, count=n, offset=23)
        packed = np.frombuffer(frame, dtype=np.uint8, count=code_bytes, offset=23+n)
        e = np.frombuffer(frame, dtype=np.uint8, offset=23+n+code_bytes)
        bit_array = np.unpackbits(packed, bitorder="little").reshape(n, 3)
        indices = (bit_array * np.array([1, 2, 4], dtype=np.uint8)).sum(axis=1)
        counts = np.count_nonzero((indices == 7).reshape(-1, 256), axis=1)
        if int(counts.sum()) != len(e):
            raise ValueError("Escapes incompatíveis")
        local = np.cumsum(counts, dtype=np.uint64)-counts+escape_base
        if escape_base+len(e) > np.iinfo(np.uint32).max:
            raise ValueError("Índice de escapes excedido")
        common.append(c)
        codes.append(packed)
        escapes.append(e)
        offsets.append(local.astype(np.uint32))
        escape_base += len(e)
        words += n
        # Validação integral do fluxo de origem durante o carregamento.
        digest.update(exponent.decode(frame).astype("<u2", copy=False).tobytes())
    if words*2 != entry["original_size"] or digest.hexdigest() != entry["sha256"] or table is None:
        raise ValueError("Tensor TensX divergente")
    return (np.concatenate(common), np.concatenate(codes), np.concatenate(escapes),
            table, np.concatenate(offsets))


# Referência histórica de formas compatíveis com o kernel escalar legado fused_exact.
# A calibração ativa usa tensx.calibration.calibrate_shape (incluindo mma16 para 2048x1024).
FUSED_SHAPES = frozenset({
    (1024, 1024), (3072, 1024), (1024, 3072), (1024, 2048),
    (4096, 2560), (1024, 2560), (2560, 4096), (9728, 2560), (2560, 9728),
})

VALID_MODES = ("unpack", "hybrid", "vector", "fused_exact", "fused_opt", "fused_opt_tied")


def supports_fusion(layer, allow_mma=True, variant="fused_exact"):
    """Consulta a sonda automática de redução e certificação bit a bit para a camada."""
    import torch
    dtype = layer.weight.dtype if hasattr(layer, "weight") and layer.weight is not None else torch.bfloat16
    cal = calibrate_shape(
        layer.out_features, layer.in_features, dtype=dtype,
        has_bias=(layer.bias is not None), variant=variant,
    )
    if not cal["eligible"]:
        return False
    if not allow_mma and cal["strategy"] == "mma16":
        return False
    return True


def layer_strategy(layer, allow_mma=True, variant="fused_exact"):
    """Retorna a estratégia verificada ('w16', 'w32', 'mma16') ou None."""
    import torch
    dtype = layer.weight.dtype if hasattr(layer, "weight") and layer.weight is not None else torch.bfloat16
    cal = calibrate_shape(
        layer.out_features, layer.in_features, dtype=dtype,
        has_bias=(layer.bias is not None), variant=variant,
    )
    if not cal["eligible"]:
        return None
    if not allow_mma and cal["strategy"] == "mma16":
        return None
    return cal["strategy"]


def reset_call_stats(model):
    """Zera contadores efetivos de chamadas fundidas, fallback e prefill no modelo."""
    for m in model.modules():
        if hasattr(m, "fused_calls"):
            m.fused_calls = 0
            m.fallback_decode_calls = 0
            m.prefill_calls = 0
        if hasattr(m, "embed_calls"):
            m.embed_calls = 0


def collect_call_stats(model):
    """Coleta contagem de projeções elegíveis e chamadas efetivas por caminho."""
    eligible = 0
    replaced = 0
    fused_calls = 0
    fallback_decode_calls = 0
    prefill_calls = 0
    embed_calls = 0
    strategies = {}
    for m in model.modules():
        if hasattr(m, "fused_calls"):
            replaced += 1
            if getattr(m, "use_exact", False):
                eligible += 1
                st = getattr(m, "strategy", "unknown")
                strategies[st] = strategies.get(st, 0) + 1
            fused_calls += int(m.fused_calls)
            fallback_decode_calls += int(m.fallback_decode_calls)
            prefill_calls += int(m.prefill_calls)
        if hasattr(m, "embed_calls"):
            embed_calls += int(m.embed_calls)
    return {
        "replaced_linears": replaced,
        "eligible_fused_exact": eligible,
        "strategies": strategies,
        "fused_calls": fused_calls,
        "fallback_decode_calls": fallback_decode_calls,
        "prefill_calls": prefill_calls,
        "embed_calls": embed_calls,
    }


def install(model, bundle, mode, allow_mma=True, skip_suffixes=()):
    import torch
    import cupy as cp
    if mode not in VALID_MODES:
        raise ValueError(f"Modo inválido: {mode}")
    cuda = module()
    fused_legacy = cuda.get_function("fused_mv")
    is_opt = mode in ("fused_opt", "fused_opt_tied")
    is_exact_mode = mode in ("fused_exact", "fused_opt", "fused_opt_tied")
    variant = "fused_opt" if is_opt else "fused_exact"
    prefix = "fused_opt" if is_opt else "fused_exact"
    exact_kernels = {
        "w16": cuda.get_function(f"{prefix}_w16"),
        "w32": cuda.get_function(f"{prefix}_w32"),
        "mma16": cuda.get_function(f"{prefix}_mma16"),
    }
    embed_kernel = cuda.get_function("embed_gather_wxe1")
    unpack = cuda.get_function("unpack_vector" if mode in ("vector", "fused_exact", "fused_opt", "fused_opt_tied") else "unpack_weights")
    fast_ext = get_fast_launcher() if is_opt else None
    launch_fused_c = fast_ext.launch_fused if fast_ext is not None else None
    launch_unpack_c = fast_ext.launch_unpack if fast_ext is not None else None
    embed_fn_ptr = int(embed_kernel.kernel.ptr)
    unpack_fn_ptr = int(unpack.kernel.ptr)
    pool = cp.cuda.MemoryPool()
    streams = {}

    class TensXEmbedding(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, parts):
            super().__init__()
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self._parts = None
            self._part_ptrs = None
            self.parts = parts
            self._cols_i32 = np.int32(embedding_dim)
            self._tiles_per_row = embedding_dim // 256
            self._unit_out = None
            self.embed_calls = 0

        @property
        def parts(self):
            return self._parts

        @parts.setter
        def parts(self, value):
            self._parts = value
            self._part_ptrs = tuple(int(p.data.ptr) for p in value) if value is not None else None

        def forward(self, input_ids):
            if not input_ids.is_cuda:
                raise ValueError("TensXEmbedding requer input_ids em CUDA")
            self.embed_calls += 1
            ids_i64 = input_ids.to(torch.int64).contiguous()
            n_tok = ids_i64.numel()
            if n_tok == 1 and input_ids.dim() == 2:
                if self._unit_out is None or self._unit_out.device != input_ids.device:
                    self._unit_out = torch.empty((1, 1, self.embedding_dim), dtype=torch.bfloat16, device=input_ids.device)
                out = self._unit_out
            else:
                out = torch.empty((*input_ids.shape, self.embedding_dim), dtype=torch.bfloat16, device=input_ids.device)
            total_work = n_tok * self._tiles_per_row
            gx = (total_work + 3) // 4
            if launch_fused_c is not None:
                p0, p1, p2, p3, p4 = self._part_ptrs
                launch_fused_c(
                    embed_fn_ptr, gx, 128,
                    p0, p1, p2, p3, p4,
                    ids_i64.data_ptr(), out.data_ptr(),
                    n_tok, self.embedding_dim,
                    torch.cuda.current_stream(input_ids.device).cuda_stream,
                )
                return out
            torch_stream = torch.cuda.current_stream(input_ids.device)
            ptr = torch_stream.cuda_stream
            stream = streams.get(ptr)
            if stream is None:
                stream = streams[ptr] = cuda_stream(torch_stream)
            embed_kernel(
                (gx,),
                (128,),
                (*self._parts, np.uint64(ids_i64.data_ptr()), np.uint64(out.data_ptr()),
                 np.int32(n_tok), self._cols_i32),
                stream=stream,
            )
            return out

    class Linear(torch.nn.Module):
        def __init__(self, original, parts, strategy):
            super().__init__()
            self.in_features = original.in_features
            self.out_features = original.out_features
            self.register_parameter("bias", original.bias)
            self._parts = None
            self._part_ptrs = None
            self.parts = parts
            self.strategy = strategy if is_exact_mode else None
            self.use_exact = is_exact_mode and strategy is not None
            self._rows_i32 = np.int32(self.out_features)
            self._cols_i32 = np.int32(self.in_features)
            self._tiles = self.out_features * self.in_features // 256
            self._tiles_i32 = np.int32(self._tiles)
            self._unpack_gx = (self._tiles + 3) // 4
            self._unpack_grid = (self._unpack_gx,)
            if self.use_exact:
                self._fused_kernel = exact_kernels[strategy]
                self._fused_grid, self._fused_block = launch_config(strategy, self.out_features, variant=variant)
            else:
                self._fused_kernel = fused_legacy
                self._fused_grid, self._fused_block = ((self.out_features + 3) // 4,), (128,)
            self._fused_fn_ptr = int(self._fused_kernel.kernel.ptr)
            self._fused_gx = int(self._fused_grid[0])
            self._fused_bx = int(self._fused_block[0])
            # Reutiliza buffer de saída em decodificação unitária para evitar FillFunctor sob determinismo.
            self._reuse_unit_out = is_opt
            self._unit_out = None
            self.fused_calls = 0
            self.fallback_decode_calls = 0
            self.prefill_calls = 0

        @property
        def parts(self):
            return self._parts

        @parts.setter
        def parts(self, value):
            self._parts = value
            self._part_ptrs = tuple(int(p.data.ptr) for p in value) if value is not None else None

        def forward(self, x):
            if x.dtype != torch.bfloat16 or not x.is_cuda:
                raise ValueError("A projeção TensX requer BF16 em CUDA")
            if not x.is_contiguous():
                x = x.contiguous()
            rows, cols = self.out_features, self.in_features
            is_unit_decode = (x.numel() == cols)
            if is_unit_decode and (self.use_exact or mode == "hybrid"):
                self.fused_calls += 1
                if self.use_exact:
                    if self._reuse_unit_out and x.dim() == 3 and x.shape[0] == 1 and x.shape[1] == 1:
                        if self._unit_out is None or self._unit_out.device != x.device:
                            self._unit_out = torch.empty((1, 1, rows), dtype=torch.bfloat16, device=x.device)
                        out = self._unit_out
                    else:
                        out = torch.empty((*x.shape[:-1], rows), dtype=torch.bfloat16, device=x.device)
                    if launch_fused_c is not None:
                        p0, p1, p2, p3, p4 = self._part_ptrs
                        launch_fused_c(
                            self._fused_fn_ptr, self._fused_gx, self._fused_bx,
                            p0, p1, p2, p3, p4,
                            x.data_ptr(), out.data_ptr(),
                            rows, cols,
                            torch.cuda.current_stream(x.device).cuda_stream,
                        )
                        return out
                    torch_stream = torch.cuda.current_stream(x.device)
                    ptr = torch_stream.cuda_stream
                    stream = streams.get(ptr)
                    if stream is None:
                        stream = streams[ptr] = cuda_stream(torch_stream)
                    self._fused_kernel(
                        self._fused_grid,
                        self._fused_block,
                        (*self._parts, np.uint64(x.data_ptr()), np.uint64(out.data_ptr()),
                         self._rows_i32, self._cols_i32),
                        stream=stream,
                    )
                    return out
                torch_stream = torch.cuda.current_stream(x.device)
                ptr = torch_stream.cuda_stream
                stream = streams.get(ptr)
                if stream is None:
                    stream = streams[ptr] = cuda_stream(torch_stream)
                out = torch.empty(rows, dtype=torch.float32, device=x.device)
                self._fused_kernel(
                    self._fused_grid,
                    self._fused_block,
                    (*self._parts, np.uint64(x.data_ptr()), np.uint64(out.data_ptr()),
                     self._rows_i32, self._cols_i32),
                    stream=stream,
                )
                out = out.to(torch.bfloat16).reshape(*x.shape[:-1], rows)
                return out if self.bias is None else out + self.bias
            if is_unit_decode:
                self.fallback_decode_calls += 1
            else:
                self.prefill_calls += 1
            weight = torch.empty((rows, cols), dtype=torch.bfloat16, device=x.device)
            if launch_unpack_c is not None:
                p0, p1, p2, p3, p4 = self._part_ptrs
                launch_unpack_c(
                    unpack_fn_ptr, self._unpack_gx, 128,
                    p0, p1, p2, p3, p4,
                    weight.data_ptr(), self._tiles,
                    torch.cuda.current_stream(x.device).cuda_stream,
                )
            else:
                torch_stream = torch.cuda.current_stream(x.device)
                ptr = torch_stream.cuda_stream
                stream = streams.get(ptr)
                if stream is None:
                    stream = streams[ptr] = cuda_stream(torch_stream)
                unpack(self._unpack_grid, (128,),
                       (*self._parts, np.uint64(weight.data_ptr()), self._tiles_i32),
                       stream=stream)
            return torch.nn.functional.linear(x, weight, self.bias)

    count = 0
    tied_head_compressed = False
    calibrations = {}
    bundle = Path(bundle)
    with ExitStack() as stack:
        stack.enter_context(cp.cuda.using_allocator(pool.malloc))
        if bundle.is_dir():
            index = json.loads((bundle/"model.tensx.json").read_text())
            from .container import valid_asset_name
            paths = []
            for shard in index["shards"]:
                if not valid_asset_name(shard["bundle"]):
                    raise ValueError("Nome de shard inválido")
                paths.append(bundle/shard["bundle"])
        else:
            paths = [bundle]
        entries = {}
        for path in paths:
            f = stack.enter_context(path.open("rb"))
            manifest = read_manifest(f)
            for entry in manifest["segments"]:
                if entry["name"]:
                    if entry["name"] in entries:
                        raise ValueError("Tensor duplicado entre shards")
                    entries[entry["name"]] = (f, entry)
        modules = list(model.named_modules())
        for name, layer in modules:
            if not isinstance(layer, torch.nn.Linear) or name == "lm_head" or layer.in_features % 256:
                continue
            if skip_suffixes and any(name.endswith(sfx) for sfx in skip_suffixes):
                continue
            pair = entries.get(name+".weight")
            if not pair or pair[1]["codec"] != "exponent3":
                continue
            f, entry = pair
            if list(layer.weight.shape) != entry["shape"]:
                raise ValueError(f"Forma divergente em {name}")
            arrays = read_parts(f, entry)
            # Conferir também os pesos do modelo que permanecerão como referência de arquitetura.
            original = layer.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
            if hashlib.sha256(original).hexdigest() != entry["sha256"]:
                raise ValueError(f"Checkpoint de origem divergente em {name}")
            parts = tuple(cp.asarray(a) for a in arrays)
            strategy = None
            if is_exact_mode:
                shape_key = f"{layer.out_features}x{layer.in_features}"
                strategy = layer_strategy(layer, allow_mma=allow_mma, variant=variant)
                if shape_key not in calibrations:
                    calibrations[shape_key] = strategy
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, Linear(layer, parts, strategy))
            count += 1

        # Modo fused_opt_tied: cabeça de saída + embeddings compartilhados em representação única WXE1.
        if (mode == "fused_opt_tied" and getattr(model.config, "tie_word_embeddings", False)
                and hasattr(model, "lm_head") and hasattr(model, "model") and hasattr(model.model, "embed_tokens")):
            lm_head = model.lm_head
            embed = model.model.embed_tokens
            if (isinstance(lm_head, torch.nn.Linear) and isinstance(embed, torch.nn.Embedding)
                    and lm_head.bias is None and embed.padding_idx is None
                    and lm_head.in_features % 256 == 0
                    and lm_head.weight.data_ptr() == embed.weight.data_ptr()):
                pair = entries.get("lm_head.weight")
                if not pair or pair[1]["codec"] != "exponent3":
                    pair = entries.get("model.embed_tokens.weight")
                if pair and pair[1]["codec"] == "exponent3":
                    f, entry = pair
                    strategy = layer_strategy(lm_head, allow_mma=allow_mma, variant=variant)
                    if strategy is not None and list(lm_head.weight.shape) == entry["shape"]:
                        original = lm_head.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
                        if hashlib.sha256(original).hexdigest() != entry["sha256"]:
                            raise ValueError("Checkpoint de origem divergente em lm_head/embed_tokens")
                        arrays = read_parts(f, entry)
                        parts = tuple(cp.asarray(a) for a in arrays)
                        shape_key = f"{lm_head.out_features}x{lm_head.in_features}"
                        calibrations[shape_key] = strategy
                        model.lm_head = Linear(lm_head, parts, strategy)
                        model.model.embed_tokens = TensXEmbedding(embed.num_embeddings, embed.embedding_dim, parts)
                        count += 1
                        tied_head_compressed = True

    cp.cuda.get_current_stream().synchronize()
    stats = collect_call_stats(model)
    return {
        "replaced_linears": count,
        "eligible_fused_exact": stats["eligible_fused_exact"],
        "tied_head_compressed": tied_head_compressed,
        "strategies": stats["strategies"],
        "calibrations": calibrations,
        "pool": pool,
        "cuda_module": cuda,
    }

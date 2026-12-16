"""Mede alocações de cada representação isoladamente no pool CUDA."""
import argparse
import json
from pathlib import Path
import numpy as np
from .gpu import module, prepare, prepare4, prepare_planes
from .safetensors import SafeFile
from .gpu_bench import gpu_state


def measure(words, rows, cols, kind, cuda):
    import cupy as cp
    pool = cp.cuda.MemoryPool()
    native = cuda.get_function("native_mv")
    functions = {"fused3": "fused_mv", "fused4": "fused_mv4", "planes3": "fused_planes"}
    unpackers = {"fused3": "unpack_weights", "fused4": "unpack_weights4", "planes3": "unpack_planes"}
    preparations = {"fused3": prepare, "fused4": prepare4, "planes3": prepare_planes}
    cp.cuda.get_current_stream().synchronize()
    free_before, _ = cp.cuda.runtime.memGetInfo()
    with cp.cuda.using_allocator(pool.malloc):
        inp = cp.zeros(cols, dtype=cp.uint16)
        out = cp.empty(rows, dtype=cp.float32)
        grid = ((rows+3)//4,)
        dims = (np.int32(rows), np.int32(cols))
        arrays = []
        if kind == "native":
            arrays = [cp.asarray(words)]
            native(grid, (128,), (*arrays, inp, out, *dims))
        else:
            variant = kind.replace("separate_", "")
            arrays = [cp.asarray(a) for a in preparations[variant](words)]
            if kind.startswith("separate_"):
                buffer = cp.empty(words.size, dtype=cp.uint16)
                cuda.get_function(unpackers[variant])(((words.size//(32 if variant == "planes3" else 256)+3)//4,),
                                                     (128,), (*arrays, buffer, np.int32(words.size//(32 if variant == "planes3" else 256))))
                native(grid, (128,), (buffer, inp, out, *dims))
            else:
                cuda.get_function(functions[variant])(grid, (128,), (*arrays, inp, out, *dims))
        cp.cuda.get_current_stream().synchronize()
        free_after, _ = cp.cuda.runtime.memGetInfo()
        result = {"pool_live_bytes": pool.used_bytes(), "pool_reserved_bytes": pool.total_bytes(),
                  "array_bytes": sum(a.nbytes for a in arrays)+inp.nbytes+out.nbytes+
                                 (buffer.nbytes if kind.startswith("separate_") else 0),
                  "global_free_delta_bytes": free_before-free_after}
    del arrays, inp, out
    if kind.startswith("separate_"):
        del buffer
    pool.free_all_blocks()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/cuda-memory.json"))
    args = p.parse_args()
    before = gpu_state()
    cuda = module()
    file = SafeFile(args.checkpoint)
    cases = {}
    for name in ("model.layers.0.mlp.gate_proj.weight", "lm_head.weight"):
        rows, cols = file.tensors[name]["shape"]
        rows = min(rows, 32768)
        words = file.words(name)[:rows*cols]
        cases[name] = {kind: measure(words, rows, cols, kind, cuda) for kind in
                       ("native", "fused3", "fused4", "planes3", "separate_fused3")}
        cases[name]["shape"] = [rows, cols]
        del words
    file.close()
    report = {"gpu_before": before, "gpu_after": gpu_state(), "cases": cases,
              "method": "Pool CuPy independente por caminho. Inclui entrada, saída e arrays de pesos. "
                        "Não inclui contexto CUDA, módulos, outros processos ou alocações fora do pool. "
                        "A variação global de memória pode sofrer interferência de outros processos."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(f"Relatório: {args.output}")


if __name__ == "__main__":
    main()

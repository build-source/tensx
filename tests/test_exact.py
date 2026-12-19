import os
import unittest
import warnings
import numpy as np


@unittest.skipUnless(os.environ.get("TENSX_TEST_CUDA") == "1", "CUDA opcional")
class ExactTests(unittest.TestCase):
    def test_reduction_order(self):
        import cupy as cp
        from tensx.gpu import module, prepare
        from tensx.gpu_bench import bf16
        kernel = module().get_function("fused_exact")
        rng = np.random.default_rng(42)
        for rows, cols, width in [(1024, 1024, 32), (1024, 2560, 16), (2560, 9728, 32)]:
            # Gera BF16 diretamente, com controles sensíveis ao cancelamento.
            w = bf16(rng.standard_normal((rows, cols), dtype=np.float32))
            w[:2] = 0
            w[0, [0, 16, 32]] = bf16([2**30, -2**30, 1])
            w[1, [0, 16, 32]] = bf16([2**30, 1, -2**30])
            parts = tuple(cp.asarray(a) for a in prepare(w.ravel()))
            x = cp.full(cols, 0x3f80, dtype=cp.uint16)
            out = cp.empty(rows, dtype=cp.uint16)
            kernel(((rows+3)//4,), (128,), (*parts, x, out, np.int32(rows), np.int32(cols)))
            acc = np.zeros((rows, width), dtype=np.float32)
            for i in range(0, cols, width):
                acc += (w[:, i:i+width].astype(np.uint32) << 16).view(np.float32)
            while width > 1:
                width //= 2
                acc[:, :width] += acc[:, width:2*width]
            np.testing.assert_array_equal(out.get(), bf16(acc[:, 0]))

    def test_tensor_core_shape_excluded(self):
        from tensx.torch_cuda import FUSED_SHAPES
        self.assertNotIn((2048, 1024), FUSED_SHAPES)

    def test_auto_calibration_and_opt_kernels(self):
        import torch
        from tensx.calibration import calibrate_shape, clear_calibration_cache
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        clear_calibration_cache()

        # Testa rejeições de segurança (bias, dtype incompatível, desalinhamento)
        self.assertFalse(calibrate_shape(1024, 1024, dtype=torch.float16)["eligible"])
        self.assertFalse(calibrate_shape(1024, 1024, dtype=torch.bfloat16, has_bias=True)["eligible"])
        self.assertFalse(calibrate_shape(1024, 300, dtype=torch.bfloat16)["eligible"])

        # Calibração automática nas formas reais (incluindo 2048x1024 via mma16)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            for variant in ("fused_exact", "fused_opt"):
                for rows, cols in [(2048, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (1024, 3072)]:
                    res = calibrate_shape(rows, cols, dtype=torch.bfloat16, variant=variant)
                    self.assertTrue(res["eligible"], f"Falhou {variant} {rows}x{cols}: {res}")
                    self.assertEqual(res["verification"]["mismatches"], 0)

    def test_opt_w16_odd_rows_and_all_escapes(self):
        import cupy as cp
        from tensx.gpu import module, prepare
        from tensx.gpu_bench import bf16
        mod = module()
        k_base = mod.get_function("fused_exact_w16")
        k_opt = mod.get_function("fused_opt_w16")
        rng = np.random.default_rng(7)
        for rows in (1, 3, 15, 33):
            cols = 512
            w = bf16(rng.standard_normal((rows, cols), dtype=np.float32))
            # Força muitos escapes com tabela artificial
            table = np.arange(7, dtype=np.uint8)
            parts = tuple(cp.asarray(a) for a in prepare(w.ravel(), table=table))
            x = cp.asarray(bf16(rng.standard_normal(cols, dtype=np.float32)))
            o1 = cp.empty(rows, dtype=cp.uint16)
            o2 = cp.empty(rows, dtype=cp.uint16)
            k_base(((rows + 3) // 4,), (128,), (*parts, x, o1, np.int32(rows), np.int32(cols)))
            k_opt(((rows + 7) // 8,), (128,), (*parts, x, o2, np.int32(rows), np.int32(cols)))
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(o2.get(), o1.get())

    def test_embed_gather_wxe1_exact(self):
        import cupy as cp
        from tensx.gpu import module, prepare
        from tensx.gpu_bench import bf16
        kern = module().get_function("embed_gather_wxe1")
        rng = np.random.default_rng(99)
        vocab, dim = 256, 512
        w = bf16(rng.standard_normal((vocab, dim), dtype=np.float32))
        parts = tuple(cp.asarray(a) for a in prepare(w.ravel()))
        ids = cp.asarray(np.array([0, 7, 255, 13, 0, 128], dtype=np.int64))
        out = cp.empty((len(ids), dim), dtype=cp.uint16)
        tiles_per_row = dim // 256
        total_work = len(ids) * tiles_per_row
        kern(((total_work + 3) // 4,), (128,), (*parts, ids, out, np.int32(len(ids)), np.int32(dim)))
        cp.cuda.get_current_stream().synchronize()
        np.testing.assert_array_equal(out.get(), w[ids.get()])

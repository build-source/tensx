import os
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get("TENSX_TEST_CUDA") == "1", "CUDA opcional")
class CudaTests(unittest.TestCase):
    def test_all_patterns_unpack(self):
        import cupy as cp
        from tensx.gpu import Projection, module
        words = np.arange(65536, dtype=np.uint16)
        proj = Projection(words, 64, 1024, module(), table=np.arange(7, dtype=np.uint8))
        buf = cp.empty_like(proj.weights)
        for unpack in (proj.run_separate, proj.run_separate4, proj.run_separate_planes):
            unpack(buf)
            np.testing.assert_array_equal(buf.get(), words)

    def test_vector_unpack(self):
        import cupy as cp
        from tensx.gpu import prepare, module
        kernel = module().get_function("unpack_vector")
        rng = np.random.default_rng(42)
        for words in (np.arange(65536, dtype=np.uint16),
                      np.full(256, 0x3f80, dtype=np.uint16),
                      np.full(5*256, 0xffff, dtype=np.uint16),
                      rng.integers(0, 65536, 31*256, dtype=np.uint16)):
            table = np.arange(122, 129, dtype=np.uint8)
            parts = tuple(cp.asarray(p) for p in prepare(words, table))
            tiles = words.size//256
            dst = cp.empty(words.size+16, dtype=cp.uint16)
            dst.fill(0x5555)
            kernel(((tiles+3)//4,), (128,), (*parts, dst, np.int32(tiles)))
            np.testing.assert_array_equal(dst.get()[:words.size], words)
            np.testing.assert_array_equal(dst.get()[words.size:], 0x5555)

    def test_fused_finite_and_no_escapes(self):
        import cupy as cp
        from tensx.gpu import Projection, module
        from tensx.gpu_bench import bf16
        rng = np.random.default_rng(42)
        cuda = module()
        for words in (bf16(rng.standard_normal(5*1024)), np.full(5*1024, 0x3f80, dtype=np.uint16)):
            proj = Projection(words, 5, 1024, cuda)
            proj.input.set(bf16(rng.standard_normal(1024)))
            proj.run_native()
            expected = proj.output.get()
            for fused in (proj.run_fused, proj.run_fused4, proj.run_planes):
                fused()
                np.testing.assert_array_equal(proj.output.get().view(np.uint32), expected.view(np.uint32))
            cp.cuda.get_current_stream().synchronize()


if __name__ == "__main__":
    unittest.main()

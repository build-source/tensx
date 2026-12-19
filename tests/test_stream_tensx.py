import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch opcional")
class StreamTensxTests(unittest.TestCase):
    def test_wrapped_layer_cpu(self):
        import numpy as np
        from tensx.gpu import prepare
        from tensx.stream_tensx import StreamLinear
        from tensx.layer_stream import StreamLayer
        layer = torch.nn.Sequential(torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16),
                                    torch.nn.ReLU()).eval()
        x = torch.randn(2, 256, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = layer(x)
            words = layer[0].weight.detach().view(torch.int16).numpy().view(np.uint16).reshape(-1)
            layer[0] = StreamLinear(layer[0], prepare(words))
            streamed = StreamLayer(layer, "cpu")
            self.assertTrue(torch.equal(expected, streamed(x)))

    def test_linear_cpu(self):
        import numpy as np
        from tensx.gpu import prepare
        from tensx.stream_tensx import StreamLinear, unpack_host
        torch.manual_seed(42)
        layer = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        words = layer.weight.detach().view(torch.int16).numpy().view(np.uint16).reshape(-1)
        parts = prepare(words)
        np.testing.assert_array_equal(unpack_host(parts), words)
        streamed = StreamLinear(layer, parts)
        x = torch.randn(2, 256, dtype=torch.bfloat16)
        with torch.inference_mode():
            self.assertTrue(torch.equal(layer(x), streamed(x)))


if __name__ == "__main__":
    unittest.main()

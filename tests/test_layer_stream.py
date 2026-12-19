import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch opcional")
class StreamTests(unittest.TestCase):
    def test_qwen_cpu(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            self.skipTest("Transformers opcional")
        from tensx.layer_stream import install
        config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16)
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            expected = model(ids, use_cache=False).logits
            wrappers = install(model, "cpu")
            actual = model(ids, use_cache=False).logits
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual([w.calls for w in wrappers], [1, 1])

    def test_functional_cpu(self):
        from tensx.layer_stream import StreamLayer
        torch.manual_seed(42)
        layer = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16),
                                    torch.nn.GELU(), torch.nn.Linear(16, 8)).eval()
        wrapped = StreamLayer(layer, "cpu")
        x = torch.randn(2, 8)
        with torch.inference_mode():
            torch.testing.assert_close(wrapped(x), layer(x), rtol=0, atol=0)
            torch.testing.assert_close(wrapped(x), layer(x), rtol=0, atol=0)
        self.assertEqual(wrapped.calls, 2)
        self.assertEqual(wrapped.transfer_bytes, 2*sum(p.numel()*p.element_size() for p in layer.parameters()))


if __name__ == "__main__":
    unittest.main()

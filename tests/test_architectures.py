"""Testes de descoberta e pré-validação, sem GPU ou modelos externos."""
import json
import math
import os
from array import array
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

BINARY = os.environ.get("TENSX_TEST_BINARY") or os.environ.get("TENSX_TEST_STUDIO")


@unittest.skipUnless(BINARY, "defina TENSX_TEST_BINARY")
class Architectures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, *args, success=True):
        result = subprocess.run([BINARY, *map(str, args)], capture_output=True,
                                text=True, timeout=30)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def checkpoint(self, model_type):
        source = self.root / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps({"model_type": model_type}))
        (source / "tokenizer.json").write_text("{}")
        header = json.dumps({"weight": {"dtype": "BF16", "shape": [1],
                                       "data_offsets": [0, 2]}}).encode()
        (source / "model.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + b"\x80\x3f")
        return source

    @staticmethod
    def valid_tokenizer():
        return json.dumps({
            "version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [], "normalizer": None, "pre_tokenizer": None,
            "post_processor": None, "decoder": None,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"}
        })

    @staticmethod
    def write_tensors(source, shapes):
        header, data = {}, bytearray()
        for i, (name, shape) in enumerate(shapes.items()):
            start = len(data)
            words = array("H", (0x3E80 + (j + i) % 64 for j in range(math.prod(shape))))
            if sys.byteorder != "little":
                words.byteswap()
            data.extend(words.tobytes())
            header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(data)]}
        encoded = json.dumps(header).encode()
        (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

    def test_registry_and_config_inspection(self):
        registry = json.loads(self.cli("architectures", "--json").stdout)
        types = [a["model_type"] for a in registry]
        self.assertTrue({"qwen3", "qwen4_moe"}.issubset(types))
        self.assertEqual(len(types), len(set(types)))
        config = self.root / "config.json"
        config.write_text('{"model_type":"qwen4_moe"}')
        supported = json.loads(self.cli("architectures", "--config", config).stdout)
        self.assertTrue(supported["supported"])
        config.write_text('{"model_type":"future_arch"}')
        unknown = json.loads(self.cli("architectures", "--config", config).stdout)
        self.assertFalse(unknown["supported"])
        config.write_text("{}")
        self.assertIn("model_type", self.cli("architectures", "--config", config, success=False).stderr)

    def test_unknown_can_be_compiled_and_verified_but_not_run(self):
        source = self.checkpoint("future_arch")
        bundle = self.root / "qwen4-vision.tensx"
        rejected = self.cli("compile", source, bundle, "--require-supported", success=False)
        self.assertIn("sem executor", rejected.stderr)
        self.assertFalse(bundle.exists())
        self.cli("compile", source, bundle)
        self.cli("verify", bundle)
        self.assertIn("future_arch", self.cli("inspect", bundle).stdout)
        for command in ("run", "bench"):
            self.assertIn("sem executor", self.cli(command, bundle, success=False).stderr)

    def test_supported_preflight_accepts_registered_type(self):
        source = self.checkpoint("qwen3")
        config = {"model_type": "qwen3", "hidden_size": 256, "intermediate_size": 256,
                  "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                  "head_dim": 128, "vocab_size": 256, "rms_norm_eps": 1e-6,
                  "rope_theta": 10000.0, "tie_word_embeddings": True}
        (source / "config.json").write_text(json.dumps(config))
        (source / "tokenizer.json").write_text(self.valid_tokenizer())
        shapes = {"model.embed_tokens.weight": [256, 256], "model.norm.weight": [256]}
        for name, shape in {
            "input_layernorm.weight": [256], "post_attention_layernorm.weight": [256],
            "self_attn.q_norm.weight": [128], "self_attn.k_norm.weight": [128],
            **{f"self_attn.{p}_proj.weight": [256, 256] for p in ("q", "k", "v", "o")},
            **{f"mlp.{p}_proj.weight": [256, 256] for p in ("gate", "up", "down")},
        }.items():
            shapes[f"model.layers.0.{name}"] = shape
        self.write_tensors(source, shapes)
        bundle = self.root / "test.tensx"
        self.cli("compile", source, bundle, "--require-supported")
        self.assertIn("qwen3", self.cli("inspect", bundle).stdout)
        self.cli("verify", bundle)

    def test_missing_type_is_inspectable_but_never_assumed(self):
        source = self.checkpoint(None)
        bundle = self.root / "missing-type.tensx"
        self.cli("compile", source, bundle)
        self.assertIn("não identificada", self.cli("inspect", bundle).stdout)
        self.assertIn("model_type", self.cli("run", bundle, success=False).stderr)

    def test_model_plan_reports_unimplemented_families_and_headers(self):
        source = self.checkpoint("kimi_k25")
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"language_model.model.layers.0.mlp.experts.0.up_proj.weight_packed":
                           "model.safetensors"}
        }))
        plan = json.loads(self.cli("model-plan", source, "--headers").stdout)
        self.assertIsNone(plan["registered_executor"])
        self.assertEqual(plan["packed_weight_count"], 1)
        self.assertEqual(plan["tensor_dtypes"], {"BF16": 1})
        self.assertEqual(plan["components"]["experts"], 1)
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"weight": "../outside.safetensors"}
        }))
        self.assertIn("shard", self.cli("model-plan", source, success=False).stderr)

    def test_invalid_mistral_config_rejected_before_compile(self):
        source = self.checkpoint("mistral3")
        plan = json.loads(self.cli("model-plan", source).stdout)
        self.assertFalse(plan["config_validation"]["accepted"])
        bundle = self.root / "invalid.tensx"
        self.cli("compile", source, bundle, "--require-supported", success=False)
        self.assertFalse(bundle.exists())

    def test_ministral_package_layout_without_gpu(self):
        source = self.root / "ministral"
        source.mkdir()
        config = {
            "model_type": "mistral3", "dtype": "bfloat16",
            "text_config": {
                "model_type": "ministral3", "hidden_size": 128, "intermediate_size": 256,
                "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
                "head_dim": 128, "vocab_size": 256, "rms_norm_eps": 1e-5,
                "tie_word_embeddings": True, "hidden_act": "silu",
                "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000,
                                    "factor": 16, "original_max_position_embeddings": 16384},
            },
        }
        (source / "config.json").write_text(json.dumps(config))
        (source / "tokenizer.json").write_text(self.valid_tokenizer())
        prefix = "language_model.model."
        shapes = {
            "embed_tokens.weight": [256, 128], "norm.weight": [128],
            "layers.0.input_layernorm.weight": [128],
            "layers.0.post_attention_layernorm.weight": [128],
            **{f"layers.0.self_attn.{p}_proj.weight": [128, 128] for p in ("q", "k", "v", "o")},
            "layers.0.mlp.gate_proj.weight": [256, 128],
            "layers.0.mlp.up_proj.weight": [256, 128],
            "layers.0.mlp.down_proj.weight": [128, 256],
        }
        self.write_tensors(source, {prefix + name: shape for name, shape in shapes.items()})
        bundle = self.root / "ministral.tensx"
        self.cli("compile", source, bundle, "--require-supported")
        plan = json.loads(self.cli("model-plan", bundle).stdout)
        self.assertTrue(plan["package_validation"]["accepted"], plan)
        self.assertTrue(plan["experimental"])


if __name__ == "__main__":
    unittest.main()

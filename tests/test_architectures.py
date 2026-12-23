"""Testes de descoberta e pré-validação, sem GPU ou modelos externos."""
import base64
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
        source = self.checkpoint("future_arch")
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"language_model.model.layers.0.mlp.experts.0.up_proj.weight_packed":
                           "model.safetensors"}
        }))
        plan = json.loads(self.cli("model-plan", source, "--headers").stdout)
        self.assertIsNone(plan["registered_executor"])
        self.assertEqual(plan["packed_weight_count"], 1)
        self.assertEqual(plan["tensor_dtypes"], {"BF16": 1})
        self.assertEqual(plan["components"], {})
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"weight": "../outside.safetensors"}
        }))
        self.assertIn("shard", self.cli("model-plan", source, success=False).stderr)

    def test_registered_kimi_k25_executor_in_model_plan(self):
        source = self.checkpoint("kimi_k25")
        (source / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"language_model.model.layers.0.mlp.experts.0.up_proj.weight_packed":
                           "model.safetensors"}
        }))
        plan = json.loads(self.cli("model-plan", source, "--headers").stdout)
        self.assertEqual(plan["registered_executor"], "kimi_k25")
        self.assertFalse(plan["experimental"])
        self.assertEqual(plan["packed_weight_count"], 1)
        self.assertEqual(plan["components"]["experts"], 1)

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
        self.assertFalse(plan["experimental"])

    @staticmethod
    def write_typed_tensors(source, tensors):
        header, data = {}, bytearray()
        for name, (dtype, shape, raw) in tensors.items():
            start = len(data)
            data.extend(raw)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
        encoded = json.dumps(header).encode()
        (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

    def test_kimi_k25_package_layout_without_gpu(self):
        source = self.root / "kimi_k25"
        source.mkdir()
        h, mi, heads, q_rank, kv_rank, nope, rope, v_dim, vocab, n_exp = (
            64, 32, 2, 16, 16, 8, 8, 8, 256, 2
        )
        config = {
            "model_type": "kimi_k25",
            "tie_word_embeddings": True,
            "text_config": {
                "model_type": "kimi_k25",
                "vocab_size": vocab,
                "hidden_size": h,
                "intermediate_size": h,
                "moe_intermediate_size": mi,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "q_lora_rank": q_rank,
                "kv_lora_rank": kv_rank,
                "qk_nope_head_dim": nope,
                "qk_rope_head_dim": rope,
                "v_head_dim": v_dim,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "max_position_embeddings": 128,
                "first_k_dense_replace": 0,
                "moe_layer_freq": 1,
                "n_routed_experts": n_exp,
                "n_shared_experts": 1,
                "num_experts_per_tok": 1,
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 1.0,
                "tie_word_embeddings": True,
            },
        }
        (source / "config.json").write_text(json.dumps(config))
        tiktoken_lines = [
            f"{base64.b64encode(bytes([i])).decode()} {i}" for i in range(256)
        ]
        (source / "tiktoken.model").write_text("\n".join(tiktoken_lines) + "\n")
        (source / "tokenizer_config.json").write_text(json.dumps({
            "added_tokens_decoder": {
                "255": {"content": "<|im_end|>", "special": True}
            }
        }))

        counter = [0]

        def bf16(shape):
            counter[0] += 1
            seed = counter[0]
            words = array("H", (0x3E80 + (j + seed * 7) % 128 for j in range(math.prod(shape))))
            if sys.byteorder != "little":
                words.byteswap()
            return ("BF16", shape, words.tobytes())

        def i32(shape):
            counter[0] += 1
            seed = counter[0]
            words = array("I", (0x88888888 ^ ((j + seed) & 0xFF) for j in range(math.prod(shape))))
            if sys.byteorder != "little":
                words.byteswap()
            return ("I32", shape, words.tobytes())

        p = "language_model.model.layers.0"
        tensors = {
            "language_model.model.embed_tokens.weight": bf16([vocab, h]),
            "language_model.model.norm.weight": bf16([h]),
            f"{p}.input_layernorm.weight": bf16([h]),
            f"{p}.post_attention_layernorm.weight": bf16([h]),
            f"{p}.self_attn.q_a_proj.weight": bf16([q_rank, h]),
            f"{p}.self_attn.q_a_layernorm.weight": bf16([q_rank]),
            f"{p}.self_attn.q_b_proj.weight": bf16([heads * (nope + rope), q_rank]),
            f"{p}.self_attn.kv_a_proj_with_mqa.weight": bf16([kv_rank + rope, h]),
            f"{p}.self_attn.kv_a_layernorm.weight": bf16([kv_rank]),
            f"{p}.self_attn.kv_b_proj.weight": bf16([heads * (nope + v_dim), kv_rank]),
            f"{p}.self_attn.o_proj.weight": bf16([h, heads * v_dim]),
            f"{p}.mlp.gate.weight": bf16([n_exp, h]),
            f"{p}.mlp.gate.e_score_correction_bias": ("F32", [n_exp], b"\x00\x00\x00\x00" * n_exp),
            f"{p}.mlp.shared_experts.gate_proj.weight": bf16([mi, h]),
            f"{p}.mlp.shared_experts.up_proj.weight": bf16([mi, h]),
            f"{p}.mlp.shared_experts.down_proj.weight": bf16([h, mi]),
        }
        for e in range(n_exp):
            ep = f"{p}.mlp.experts.{e}"
            for proj, r, c in [("gate_proj", mi, h), ("up_proj", mi, h), ("down_proj", h, mi)]:
                tensors[f"{ep}.{proj}.weight_packed"] = i32([r, c // 8])
                tensors[f"{ep}.{proj}.weight_scale"] = bf16([r, c // 32])
        self.write_typed_tensors(source, tensors)
        bundle = self.root / "kimi_k25.tensx"
        self.cli("compile", source, bundle, "--require-supported")
        plan = json.loads(self.cli("model-plan", bundle).stdout)
        self.assertTrue(plan["package_validation"]["accepted"], plan)
        self.assertFalse(plan["experimental"])

    def test_deepseek_v41_package_layout_without_gpu(self):
        source = self.root / "deepseek_v41"
        source.mkdir()
        vocab, h, mi, heads, hd, rd, q_lora, o_lora, o_groups = 128, 64, 32, 2, 32, 16, 32, 16, 2
        hc_mult, n_exp, idx_h, idx_d = 2, 2, 2, 32
        mix_hc = hc_mult * (hc_mult + 2)
        config = {
            "model_type": "deepseek_v41",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": h,
                "moe_intermediate_size": mi,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "head_dim": hd,
                "qk_rope_head_dim": rd,
                "q_lora_rank": q_lora,
                "o_lora_rank": o_lora,
                "o_groups": o_groups,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000.0,
                "n_routed_experts": n_exp,
                "n_shared_experts": 1,
                "num_experts_per_tok": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "sliding_window": 4,
                "compress_ratios": [2],
                "compress_rope_theta": 160000.0,
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [0],
                "index_n_heads": idx_h,
                "index_head_dim": idx_d,
                "index_topk": 2,
                "candidate_source_layer_id": 0,
                "candidate_topk_blocks": 1,
                "candidate_block_size": 2,
                "hc_mult": hc_mult,
                "hc_sinkhorn_iters": 4,
                "hc_eps": 1e-6,
            },
        }
        (source / "config.json").write_text(json.dumps(config))
        (source / "tokenizer.json").write_text(self.valid_tokenizer())

        counter = [0]

        def bf16(shape):
            counter[0] += 1
            seed = counter[0]
            words = array("H", (0x3E80 + (j + seed * 7) % 128 for j in range(math.prod(shape))))
            if sys.byteorder != "little":
                words.byteswap()
            return ("BF16", shape, words.tobytes())

        def f32(shape):
            return ("F32", shape, b"\x00\x00\x80\x3f" * math.prod(shape))

        def fp8_pair(tensors, name, r, c):
            tensors[f"{name}.weight"] = ("F8_E4M3", [r, c], b"\x38" * (r * c))
            sr, sc = math.ceil(r / 32), math.ceil(c / 32)
            tensors[f"{name}.scale"] = ("U8", [sr, sc], b"\x7f" * (sr * sc))

        def fp4_pair(tensors, name, r, c):
            tensors[f"{name}.weight"] = ("F4_E2M1", [r, c // 2], b"\x00" * (r * (c // 2)))
            tensors[f"{name}.scale"] = ("U8", [r, c // 32], b"\x7f" * (r * (c // 32)))

        p = "layers.0"
        tensors = {
            "embed.weight": bf16([vocab, h]),
            "head.weight": bf16([vocab, h]),
            "norm.weight": f32([h]),
            f"{p}.hc_attn_fn": f32([mix_hc, hc_mult * h]),
            f"{p}.hc_attn_scale": f32([3]),
            f"{p}.hc_attn_base": f32([mix_hc]),
            f"{p}.hc_ffn_fn": f32([mix_hc, hc_mult * h]),
            f"{p}.hc_ffn_scale": f32([3]),
            f"{p}.hc_ffn_base": f32([mix_hc]),
            f"{p}.attn_norm.weight": f32([h]),
            f"{p}.ffn_norm.weight": f32([h]),
            f"{p}.attn.attn_sink": f32([heads]),
            f"{p}.attn.q_norm.weight": f32([q_lora]),
            f"{p}.attn.kv_norm.weight": f32([hd]),
            f"{p}.attn.wo_a.weight": bf16([o_groups, o_lora, (heads * hd) // o_groups]),
            f"{p}.attn.compressor.norm.weight": f32([hd]),
            f"{p}.attn.compressor.wkv.weight": f32([hd, h]),
            f"{p}.attn.compressor.wgate.weight": f32([hd, h]),
            f"{p}.attn.indexer.wq_b.weight": bf16([idx_h * idx_d, q_lora]),
            f"{p}.attn.indexer.weights_proj.weight": bf16([idx_h, h]),
            f"{p}.attn.indexer.wk.weight": bf16([idx_d, hd]),
            f"{p}.attn.indexer.k_norm.weight": f32([idx_d]),
            f"{p}.ffn.gate.weight": bf16([n_exp, h]),
            f"{p}.ffn.gate.bias": f32([n_exp]),
        }
        fp8_pair(tensors, f"{p}.attn.wq_a", q_lora, h)
        fp8_pair(tensors, f"{p}.attn.wq_b", heads * hd, q_lora)
        fp8_pair(tensors, f"{p}.attn.wkv", hd, h)
        fp8_pair(tensors, f"{p}.attn.wo_b", h, o_groups * o_lora)
        fp8_pair(tensors, f"{p}.ffn.shared_experts.w1", mi, h)
        fp8_pair(tensors, f"{p}.ffn.shared_experts.w2", h, mi)
        fp8_pair(tensors, f"{p}.ffn.shared_experts.w3", mi, h)
        for e in range(n_exp):
            fp4_pair(tensors, f"{p}.ffn.experts.{e}.w1", mi, h)
            fp4_pair(tensors, f"{p}.ffn.experts.{e}.w2", h, mi)
            fp4_pair(tensors, f"{p}.ffn.experts.{e}.w3", mi, h)
        self.write_typed_tensors(source, tensors)
        bundle = self.root / "deepseek_v41.tensx"
        self.cli("compile", source, bundle, "--require-supported")
        plan = json.loads(self.cli("model-plan", bundle).stdout)
        self.assertTrue(plan["package_validation"]["accepted"], plan)
        self.assertFalse(plan["experimental"])

    def test_mistral_large5_package_layout_without_gpu(self):
        source = self.root / "mistral5"
        source.mkdir()
        dim, hdim, heads, kv_heads, hd, vocab, ns = 32, 64, 4, 1, 16, 64, 3
        gdp_h, gdp_qkd, gdp_vd, gdp_ck, gdp_hh = 2, 16, 8, 4, 3
        dsa_h, dsa_d = 2, 8
        n_exp, eh, ld = 2, 32, 32
        pattern = "M-*" + "E"
        params = {
            "dim": dim,
            "n_layers": len(pattern),
            "head_dim": hd,
            "hidden_dim": hdim,
            "n_heads": heads,
            "n_kv_heads": kv_heads,
            "norm_eps": 1e-5,
            "vocab_size": vocab,
            "nope": "nope",
            "dsa": {"topk": 4, "n_heads": dsa_h, "head_dim": dsa_d, "norm_eps": 1e-6, "sharing": "off,off,full,off"},
            "moe": {
                "num_experts": n_exp, "num_experts_per_tok": 1, "routed_scale": 3.16,
                "expert_hidden_dim": eh, "num_shared_experts": 1, "expert_latent_dim": ld,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score",
            },
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": gdp_h, "n_v_heads": gdp_h, "qk_head_dim": gdp_qkd, "v_head_dim": gdp_vd,
                "conv_kernel_size": gdp_ck, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": gdp_hh,
            },
            "residual": {"wide_residual": {"num_residuals": ns, "wide_embedding": False, "retention": {"max_forget": 0.1}}},
        }
        (source / "params.json").write_text(json.dumps(params))
        tekken = {
            "config": {"pattern": r"\S+|\s+", "num_vocab_tokens": vocab, "default_vocab_size": vocab, "default_num_special_tokens": 16, "version": "v15"},
            "vocab": [{"rank": r, "token_bytes": base64.b64encode(bytes([r % 256])).decode()} for r in range(vocab - 16)],
            "special_tokens": [{"rank": 1, "token_str": "<s>", "is_control": True}, {"rank": 2, "token_str": "</s>", "is_control": True}],
        }
        (source / "tekken.json").write_text(json.dumps(tekken))

        counter = [0]

        def bf16(shape):
            counter[0] += 1
            seed = counter[0]
            words = array("H", (0x3E80 + (j + seed * 7) % 128 for j in range(math.prod(shape))))
            if sys.byteorder != "little":
                words.byteswap()
            return ("BF16", shape, words.tobytes())

        def f32(shape):
            counter[0] += 1
            return ("F32", shape, struct.pack("<f", 0.01 * counter[0]) * math.prod(shape))

        def u8(shape):
            counter[0] += 1
            return ("U8", shape, bytes([(counter[0] + j) & 0x7f for j in range(math.prod(shape))]))

        qd, kd, vd, od = gdp_h * gdp_qkd, gdp_h * gdp_hh * gdp_qkd, gdp_h * gdp_hh * gdp_vd, gdp_h * gdp_vd
        tensors = {
            "tok_embeddings.weight": bf16([vocab, dim]),
            "norm.weight": bf16([dim]),
            "output.weight": bf16([vocab, dim]),
            "wide_residual_readout.read_logit": bf16([ns]),
            # Block 0: M (0) + Dense (1)
            "layers.0.attention_norm.weight": bf16([dim]),
            "layers.0.attention_connection.reader.read_logit": bf16([ns]),
            "layers.0.attention_connection.writer.write_logit": bf16([ns]),
            "layers.0.attention_connection.writer.discount.retention_logit": bf16([ns]),
            "layers.0.attention.wq.weight": bf16([qd, dim]),
            "layers.0.attention.wk.weight": bf16([kd, dim]),
            "layers.0.attention.wv.weight": bf16([vd, dim]),
            "layers.0.attention.wo.weight": bf16([dim, od]),
            "layers.0.attention.wo_gate.weight": bf16([od, dim]),
            "layers.0.attention.w_decay.weight": bf16([gdp_h, dim]),
            "layers.0.attention.w_beta.weight": bf16([gdp_h * gdp_hh, dim]),
            "layers.0.attention.q_conv1d.weight": bf16([qd, gdp_ck]),
            "layers.0.attention.k_conv1d.weight": bf16([kd, gdp_ck]),
            "layers.0.attention.v_conv1d.weight": bf16([vd, gdp_ck]),
            "layers.0.attention.decay.A_log": bf16([gdp_h]),
            "layers.0.attention.decay.dt_bias": bf16([gdp_h]),
            "layers.0.attention.o_norm.weight": bf16([od]),
            "layers.1.ffn_norm.weight": bf16([dim]),
            "layers.1.ffn_connection.reader.read_logit": bf16([ns]),
            "layers.1.ffn_connection.writer.write_logit": bf16([ns]),
            "layers.1.ffn_connection.writer.discount.retention_logit": bf16([ns]),
            "layers.1.ffn.ffn.w1.weight": bf16([hdim, dim]),
            "layers.1.ffn.ffn.w2.weight": bf16([dim, hdim]),
            # Block 1: * (2) + MoE (2)
            "layers.2.attention_norm.weight": bf16([dim]),
            "layers.2.attention_connection.reader.read_logit": bf16([ns]),
            "layers.2.attention_connection.writer.write_logit": bf16([ns]),
            "layers.2.attention_connection.writer.discount.retention_logit": bf16([ns]),
            "layers.2.attention.wq.weight": bf16([heads * hd, dim]),
            "layers.2.attention.wk.weight": bf16([kv_heads * hd, dim]),
            "layers.2.attention.wv.weight": bf16([kv_heads * hd, dim]),
            "layers.2.attention.wo.weight": bf16([dim, heads * hd]),
            "layers.2.attention.indexer.q_input_norm.weight": bf16([dim]),
            "layers.2.attention.indexer.q_input_norm.bias": bf16([dim]),
            "layers.2.attention.indexer.k_norm.weight": bf16([dsa_d]),
            "layers.2.attention.indexer.k_norm.bias": bf16([dsa_d]),
            "layers.2.attention.indexer.wq_b.weight": bf16([dsa_h * dsa_d, dim]),
            "layers.2.attention.indexer.wk.weight": bf16([dsa_d, dim]),
            "layers.2.attention.indexer.weights_proj.weight": bf16([dsa_h, dim]),
            "layers.2.ffn_norm.weight": bf16([dim]),
            "layers.2.ffn_connection.reader.read_logit": bf16([ns]),
            "layers.2.ffn_connection.writer.write_logit": bf16([ns]),
            "layers.2.ffn_connection.writer.discount.retention_logit": bf16([ns]),
            "layers.2.shortcut_moe_pre_norm.weight": bf16([dim]),
            "layers.2.shortcut_moe_reader.read_logit": bf16([ns]),
            "layers.2.gate.weight": bf16([n_exp, dim]),
            "layers.2.router_biases": f32([n_exp]),
            "layers.2.routed_expert_down_proj.weight": bf16([ld, dim]),
            "layers.2.routed_expert_norm.weight": bf16([ld]),
            "layers.2.routed_expert_up_proj.weight": bf16([dim, ld]),
            "layers.2.shared_experts.w1.weight": bf16([eh, dim]),
            "layers.2.shared_experts.w2.weight": bf16([dim, eh]),
        }
        for e in range(n_exp):
            tensors[f"layers.2.experts.{e}.w1.weight"] = u8([eh, ld // 2])
            tensors[f"layers.2.experts.{e}.w1.weight_scale"] = u8([eh, ld // 32])
            tensors[f"layers.2.experts.{e}.w2.weight"] = u8([ld, eh // 2])
            tensors[f"layers.2.experts.{e}.w2.weight_scale"] = u8([ld, eh // 32])
        self.write_typed_tensors(source, tensors)
        bundle = self.root / "mistral5.tensx"
        self.cli("compile", source, bundle, "--require-supported")
        plan = json.loads(self.cli("model-plan", bundle).stdout)
        self.assertEqual(plan["model_type"], "mistral_large5")
        self.assertTrue(plan["package_validation"]["accepted"], plan)
        self.assertFalse(plan["experimental"])


if __name__ == "__main__":
    unittest.main()

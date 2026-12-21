#!/usr/bin/env python3
"""Validação ponta a ponta (CLI + servidor OpenAI/Ollama + visão) de pacotes sintéticos
Kimi K2.6 (kimi_k25) e DeepSeek V4.1 Flash (deepseek_v41) usando o binário TensX real.
"""
import argparse
from array import array
import base64
import concurrent.futures
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib


def make_png_bytes(width=28, height=28):
    """Gera um PNG RGB simples válido sem dependências externas."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(((x * 9) % 256, (y * 9) % 256, ((x + y) * 5) % 256))

    def chunk(ctype, data):
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def write_safetensors(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


class SeededGen:
    def __init__(self, seed=42):
        self.seed = seed

    def next_f32(self, scale=0.08):
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = (self.seed >> 40) / float(1 << 24)
        return (u * 2.0 - 1.0) * scale

    def bf16(self, shape, scale=0.08):
        n = math.prod(shape)
        out = bytearray(n * 2)
        for i in range(n):
            bits = struct.unpack("<I", struct.pack("<f", self.next_f32(scale)))[0]
            b16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
            struct.pack_into("<H", out, i * 2, b16)
        return ("BF16", shape, bytes(out))

    def f32(self, shape, val=None, scale=0.08):
        n = math.prod(shape)
        arr = array("f", [val if val is not None else self.next_f32(scale) for _ in range(n)])
        if sys.byteorder != "little":
            arr.byteswap()
        return ("F32", shape, arr.tobytes())

    def i32_packed(self, rows, cols):
        words = array("I")
        for r in range(rows):
            for cg in range(cols // 8):
                w = 0
                for b in range(8):
                    nib = ((r * 3 + cg * 5 + b + int(self.seed & 7)) % 15) & 0xF
                    w |= nib << (4 * b)
                words.append(w)
                self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        if sys.byteorder != "little":
            words.byteswap()
        return ("I32", [rows, cols // 8], words.tobytes())

    def fp8_pair(self, tensors, name, r, c):
        n = r * c
        raw = bytearray(n)
        for i in range(n):
            # Valores E4M3FN finitos pequenos (evita NaN 0x7F/0xFF)
            sign = 0x80 if (i + int(self.seed & 1)) & 1 else 0x00
            exp = 4 + ((i + r + c) % 4)
            mant = (i * 3 + int(self.seed & 7)) & 7
            raw[i] = sign | (exp << 3) | mant
            self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        sr, sc = math.ceil(r / 32), math.ceil(c / 32)
        scales = bytes((125 + ((i + r + c) % 3)) for i in range(sr * sc))
        tensors[f"{name}.weight"] = ("F8_E4M3", [r, c], bytes(raw))
        tensors[f"{name}.scale"] = ("U8", [sr, sc], scales)

    def fp4_pair(self, tensors, name, r, c):
        raw = bytearray(r * (c // 2))
        for i in range(len(raw)):
            lo = (i * 3 + r + int(self.seed & 7)) & 0xF
            hi = (i * 5 + c + int((self.seed >> 4) & 7)) & 0xF
            raw[i] = lo | (hi << 4)
            self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        scales = bytes((125 + ((i + r + c) % 3)) for i in range(r * (c // 32)))
        tensors[f"{name}.weight"] = ("F4_E2M1", [r, c // 2], bytes(raw))
        tensors[f"{name}.scale"] = ("U8", [r, c // 32], scales)


def build_kimi_source(root):
    src = root / "kimi_src"
    src.mkdir(parents=True, exist_ok=True)
    g = SeededGen(101)
    h, mi, heads, q_rank, kv_rank, nope, rope, v_dim, vocab, n_exp = 64, 32, 2, 32, 32, 16, 16, 16, 280, 4
    vt_h, vt_inter, vt_heads, patch, kh, kw = 32, 64, 2, 14, 2, 2
    merged_dim = vt_h * kh * kw
    config = {
        "model_type": "kimi_k25",
        "bos_token_id": 256,
        "eos_token_id": 257,
        "pad_token_id": 258,
        "media_placeholder_token_id": 265,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "kimi_k2",
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": h,
            "moe_intermediate_size": mi,
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            "q_lora_rank": q_rank,
            "kv_lora_rank": kv_rank,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": v_dim,
            "rms_norm_eps": 1e-5,
            "rope_theta": 50000.0,
            "rope_scaling": {
                "type": "yarn",
                "factor": 64.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
            "max_position_embeddings": 512,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "n_routed_experts": n_exp,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.827,
            "tie_word_embeddings": False,
            "bos_token_id": 256,
            "eos_token_id": 257,
        },
        "vision_config": {
            "init_pos_emb_height": 4,
            "init_pos_emb_width": 4,
            "init_pos_emb_time": 1,
            "merge_kernel_size": [kh, kw],
            "mm_hidden_size": vt_h,
            "patch_size": patch,
            "projector_ln_eps": 1e-5,
            "text_hidden_size": h,
            "vt_hidden_size": vt_h,
            "vt_intermediate_size": vt_inter,
            "vt_num_attention_heads": vt_heads,
            "vt_num_hidden_layers": 1,
        },
    }
    (src / "config.json").write_text(json.dumps(config))
    lines = [f"{base64.b64encode(bytes([i])).decode()} {i}" for i in range(256)]
    (src / "tiktoken.model").write_text("\n".join(lines) + "\n")
    specials = {
        "256": {"content": "<|im_start|>", "special": True},
        "257": {"content": "<|im_end|>", "special": True},
        "258": {"content": "<|pad|>", "special": True},
        "259": {"content": "<|im_user|>", "special": True},
        "260": {"content": "<|im_assistant|>", "special": True},
        "261": {"content": "<|im_system|>", "special": True},
        "262": {"content": "<|im_middle|>", "special": True},
        "263": {"content": "<|media_begin|>", "special": True},
        "264": {"content": "<|media_content|>", "special": True},
        "265": {"content": "<|media_pad|>", "special": True},
        "266": {"content": "<|media_end|>", "special": True},
        "267": {"content": "<think>", "special": True},
        "268": {"content": "</think>", "special": True},
    }
    (src / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": specials}))

    tensors = {
        "language_model.model.embed_tokens.weight": g.bf16([vocab, h]),
        "language_model.lm_head.weight": g.bf16([vocab, h]),
        "language_model.model.norm.weight": g.f32([h], val=1.0),
    }
    for l in range(2):
        p = f"language_model.model.layers.{l}"
        tensors.update({
            f"{p}.input_layernorm.weight": g.f32([h], val=1.0),
            f"{p}.post_attention_layernorm.weight": g.f32([h], val=1.0),
            f"{p}.self_attn.q_a_proj.weight": g.bf16([q_rank, h]),
            f"{p}.self_attn.q_a_layernorm.weight": g.f32([q_rank], val=1.0),
            f"{p}.self_attn.q_b_proj.weight": g.bf16([heads * (nope + rope), q_rank]),
            f"{p}.self_attn.kv_a_proj_with_mqa.weight": g.bf16([kv_rank + rope, h]),
            f"{p}.self_attn.kv_a_layernorm.weight": g.f32([kv_rank], val=1.0),
            f"{p}.self_attn.kv_b_proj.weight": g.bf16([heads * (nope + v_dim), kv_rank]),
            f"{p}.self_attn.o_proj.weight": g.bf16([h, heads * v_dim]),
        })
        if l == 0:
            tensors.update({
                f"{p}.mlp.gate_proj.weight": g.bf16([h, h]),
                f"{p}.mlp.up_proj.weight": g.bf16([h, h]),
                f"{p}.mlp.down_proj.weight": g.bf16([h, h]),
            })
        else:
            tensors.update({
                f"{p}.mlp.gate.weight": g.bf16([n_exp, h]),
                f"{p}.mlp.gate.e_score_correction_bias": g.f32([n_exp], scale=0.05),
                f"{p}.mlp.shared_experts.gate_proj.weight": g.bf16([mi, h]),
                f"{p}.mlp.shared_experts.up_proj.weight": g.bf16([mi, h]),
                f"{p}.mlp.shared_experts.down_proj.weight": g.bf16([h, mi]),
            })
            for e in range(n_exp):
                ep = f"{p}.mlp.experts.{e}"
                for proj, r, c in [("gate_proj", mi, h), ("up_proj", mi, h), ("down_proj", h, mi)]:
                    tensors[f"{ep}.{proj}.weight_packed"] = g.i32_packed(r, c)
                    tensors[f"{ep}.{proj}.weight_scale"] = g.bf16([r, c // 32], scale=0.05)

    # MoonVision3d + PatchMergerMLP
    tensors.update({
        "vision_tower.patch_embed.proj.weight": g.f32([vt_h, 3 * patch * patch], scale=0.05),
        "vision_tower.patch_embed.proj.bias": g.f32([vt_h], scale=0.01),
        "vision_tower.patch_embed.pos_emb.weight": g.f32([4, 4, vt_h], scale=0.05),
        "vision_tower.encoder.blocks.0.norm0.weight": g.bf16([vt_h], scale=0.5),
        "vision_tower.encoder.blocks.0.norm0.bias": g.bf16([vt_h], scale=0.01),
        "vision_tower.encoder.blocks.0.wqkv.weight": g.bf16([3 * vt_h, vt_h]),
        "vision_tower.encoder.blocks.0.wqkv.bias": g.bf16([3 * vt_h], scale=0.01),
        "vision_tower.encoder.blocks.0.wo.weight": g.bf16([vt_h, vt_h]),
        "vision_tower.encoder.blocks.0.wo.bias": g.bf16([vt_h], scale=0.01),
        "vision_tower.encoder.blocks.0.norm1.weight": g.bf16([vt_h], scale=0.5),
        "vision_tower.encoder.blocks.0.norm1.bias": g.bf16([vt_h], scale=0.01),
        "vision_tower.encoder.blocks.0.mlp.fc0.weight": g.bf16([vt_inter, vt_h]),
        "vision_tower.encoder.blocks.0.mlp.fc0.bias": g.bf16([vt_inter], scale=0.01),
        "vision_tower.encoder.blocks.0.mlp.fc1.weight": g.bf16([vt_h, vt_inter]),
        "vision_tower.encoder.blocks.0.mlp.fc1.bias": g.bf16([vt_h], scale=0.01),
        "vision_tower.encoder.final_layernorm.weight": g.bf16([vt_h], scale=0.5),
        "vision_tower.encoder.final_layernorm.bias": g.bf16([vt_h], scale=0.01),
        "mm_projector.pre_norm.weight": g.bf16([vt_h], scale=0.5),
        "mm_projector.pre_norm.bias": g.bf16([vt_h], scale=0.01),
        "mm_projector.proj.0.weight": g.bf16([merged_dim, merged_dim]),
        "mm_projector.proj.0.bias": g.bf16([merged_dim], scale=0.01),
        "mm_projector.proj.2.weight": g.bf16([h, merged_dim]),
        "mm_projector.proj.2.bias": g.bf16([h], scale=0.01),
    })
    write_safetensors(src / "model.safetensors", tensors)
    return src


def build_deepseek_source(root):
    src = root / "deepseek_src"
    src.mkdir(parents=True, exist_ok=True)
    g = SeededGen(202)
    vocab, h, mi, heads, hd, rd, q_lora, o_lora, o_groups = 128, 64, 32, 2, 32, 16, 32, 16, 2
    hc_mult, n_exp, idx_h, idx_d = 2, 4, 2, 32
    mix_hc = hc_mult * (hc_mult + 2)
    vdim, vinter, vheads, patch, ratio = 32, 64, 2, 14, 3
    config = {
        "model_type": "deepseek_v41",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 127,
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
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "head_dim": hd,
            "qk_rope_head_dim": rd,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "rope_theta": 10000.0,
            "n_routed_experts": n_exp,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 4,
            "compress_ratios": [0, 2],
            "compress_rope_theta": 160000.0,
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1],
            "index_n_heads": idx_h,
            "index_head_dim": idx_d,
            "index_topk": 2,
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 1,
            "candidate_block_size": 2,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
        },
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": vdim,
            "num_attention_heads": vheads,
            "intermediate_size": vinter,
            "patch_size": patch,
            "rope_theta": 10000.0,
            "downsample_ratio": ratio,
            "max_image_tokens": 16,
            "min_pixels": 196 * 4,
        },
    }
    (src / "config.json").write_text(json.dumps(config))
    tok_vocab = {f"t{i}": i for i in range(vocab)}
    tok_vocab["<｜begin▁of▁sentence｜>"] = 0
    tok_vocab["<｜end▁of▁sentence｜>"] = 1
    tok_vocab["<｜deepseek_image｜>"] = 127
    (src / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 127, "content": "<｜deepseek_image｜>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "model": {"type": "WordLevel", "vocab": tok_vocab, "unk_token": "t2"},
        "pre_tokenizer": {"type": "Whitespace"},
    }))

    tensors = {
        "embed.weight": g.bf16([vocab, h]),
        "head.weight": g.bf16([vocab, h]),
        "norm.weight": g.f32([h], val=1.0),
    }
    for l in range(2):
        p = f"layers.{l}"
        tensors.update({
            f"{p}.hc_attn_fn": g.f32([mix_hc, hc_mult * h], scale=0.05),
            f"{p}.hc_attn_scale": g.f32([3], val=0.1),
            f"{p}.hc_attn_base": g.f32([mix_hc], scale=0.05),
            f"{p}.hc_ffn_fn": g.f32([mix_hc, hc_mult * h], scale=0.05),
            f"{p}.hc_ffn_scale": g.f32([3], val=0.1),
            f"{p}.hc_ffn_base": g.f32([mix_hc], scale=0.05),
            f"{p}.attn_norm.weight": g.f32([h], val=1.0),
            f"{p}.ffn_norm.weight": g.f32([h], val=1.0),
            f"{p}.attn.attn_sink": g.f32([heads], val=0.0),
            f"{p}.attn.q_norm.weight": g.f32([q_lora], val=1.0),
            f"{p}.attn.kv_norm.weight": g.f32([hd], val=1.0),
            f"{p}.attn.wo_a.weight": g.bf16([o_groups, o_lora, (heads * hd) // o_groups]),
            f"{p}.ffn.gate.weight": g.bf16([n_exp, h]),
            f"{p}.ffn.gate.bias": g.f32([n_exp], scale=0.02),
            f"{p}.ffn.gate.bias_vl": g.f32([n_exp], scale=0.02),
        })
        g.fp8_pair(tensors, f"{p}.attn.wq_a", q_lora, h)
        g.fp8_pair(tensors, f"{p}.attn.wq_b", heads * hd, q_lora)
        g.fp8_pair(tensors, f"{p}.attn.wkv", hd, h)
        g.fp8_pair(tensors, f"{p}.attn.wo_b", h, o_groups * o_lora)
        g.fp8_pair(tensors, f"{p}.ffn.shared_experts.w1", mi, h)
        g.fp8_pair(tensors, f"{p}.ffn.shared_experts.w2", h, mi)
        g.fp8_pair(tensors, f"{p}.ffn.shared_experts.w3", mi, h)
        if l == 1:
            tensors.update({
                f"{p}.attn.compressor.norm.weight": g.f32([hd], val=1.0),
                f"{p}.attn.compressor.wkv.weight": g.f32([hd, h], scale=0.05),
                f"{p}.attn.compressor.wgate.weight": g.f32([hd, h], scale=0.05),
                f"{p}.attn.indexer.wq_b.weight": g.bf16([idx_h * idx_d, q_lora]),
                f"{p}.attn.indexer.weights_proj.weight": g.bf16([idx_h, h]),
                f"{p}.attn.indexer.wk.weight": g.bf16([idx_d, hd]),
                f"{p}.attn.indexer.k_norm.weight": g.f32([idx_d], val=1.0),
            })
        for e in range(n_exp):
            g.fp4_pair(tensors, f"{p}.ffn.experts.{e}.w1", mi, h)
            g.fp4_pair(tensors, f"{p}.ffn.experts.{e}.w2", h, mi)
            g.fp4_pair(tensors, f"{p}.ffn.experts.{e}.w3", mi, h)

    # DeepSeek ViT + Aligner
    tensors.update({
        "vision.patch_embed.proj.weight": g.bf16([vdim, 3 * patch * patch], scale=0.05),
        "vision.patch_embed.proj.bias": g.bf16([vdim], scale=0.01),
        "vision.blocks.0.norm1.weight": g.f32([vdim], val=1.0),
        "vision.blocks.0.attn.wqkv.weight": g.bf16([3 * vdim, vdim]),
        "vision.blocks.0.attn.wqkv.bias": g.bf16([3 * vdim], scale=0.01),
        "vision.blocks.0.attn.wo.weight": g.bf16([vdim, vdim]),
        "vision.blocks.0.attn.wo.bias": g.bf16([vdim], scale=0.01),
        "vision.blocks.0.norm2.weight": g.f32([vdim], val=1.0),
        "vision.blocks.0.mlp.w1.weight": g.bf16([2 * vinter, vdim]),
        "vision.blocks.0.mlp.w2.weight": g.bf16([vdim, vinter]),
        "vision.norm.weight": g.f32([vdim], val=1.0),
        "aligner.w1.weight": g.bf16([h, vdim * ratio * ratio]),
        "aligner.w1.bias": g.bf16([h], scale=0.01),
        "aligner.w2.weight": g.bf16([h, h]),
        "aligner.w2.bias": g.bf16([h], scale=0.01),
        "image_start": g.bf16([h], scale=0.05),
        "image_end": g.bf16([h], scale=0.05),
        "image_newline": g.bf16([h], scale=0.05),
    })
    write_safetensors(src / "model.safetensors", tensors)
    return src


def http_request(base, path, key=None, payload=None, timeout=120, raw=False):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body, status = resp.read(), resp.status
    except urllib.error.HTTPError as err:
        body, status = err.read(), err.code
    if raw:
        return status, body
    try:
        return status, json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return status, {}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def validate_family(binary, root, name, src, png_path, png_b64):
    bundle = root / f"{name}.tensx"
    checks = {}
    env = os.environ.copy()
    key = secrets.token_urlsafe(24)
    env["TENSX_API_KEY"] = key
    result = {"model": name, "status": "failed", "checks": checks}

    def run_cli(*args):
        return subprocess.run([str(binary), *map(str, args)], env=env, capture_output=True, text=True, timeout=180)

    def check(label, cond, detail=None):
        checks[label] = bool(cond)
        if not cond:
            raise RuntimeError(f"[{name}] Falha em {label}" + (f": {detail}" if detail else ""))

    p = run_cli("compile", src, bundle, "--require-supported")
    check("compile_require_supported", p.returncode == 0, p.stderr[-800:])
    p = run_cli("verify", bundle)
    check("verify", p.returncode == 0, p.stderr[-800:])
    p = run_cli("model-plan", bundle)
    plan = json.loads(p.stdout) if p.returncode == 0 else {}
    check("model_plan_accepted", p.returncode == 0 and plan.get("package_validation", {}).get("accepted") is True, p.stderr[-500:])
    check("model_plan_experimental", plan.get("experimental") is True, plan)

    p = run_cli("run", bundle, "--prompt", "t0 t5", "--tokens", "6", "--max-seq", "64", "--no-graph", "--expert-cache", "4")
    check("cli_run_text", p.returncode == 0, p.stderr[-800:])
    p = run_cli("run", bundle, "--prompt", "t0 t5", "--image", png_path, "--tokens", "4", "--max-seq", "128", "--no-graph", "--expert-cache", "4")
    check("cli_run_vision", p.returncode == 0, p.stderr[-800:])
    p = run_cli("bench", bundle, "--length", "16", "--tokens", "6", "--warmups", "1", "--repeats", "2", "--no-graph", "--expert-cache", "4")
    check("cli_bench", p.returncode == 0, p.stderr[-800:])

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = None
    with tempfile.TemporaryDirectory(prefix=f"tensx-e2e-{name}-") as tmp:
        env["XDG_DATA_HOME"] = tmp + "/data"
        env["XDG_CACHE_HOME"] = tmp + "/cache"
        log_path = Path(tmp) / "server.log"
        with log_path.open("w+") as log:
            cmd = [
                str(binary), "serve", str(bundle), "--host", "127.0.0.1", "--port", str(port),
                "--name", name, "--max-seq", "512", "--expert-cache", "4", "--spec-k", "0",
                "--inference-only", "--db-path", tmp + "/studio.db",
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                start = time.monotonic()
                health = {}
                while time.monotonic() - start < 90:
                    if proc.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(f"[{name}] Servidor encerrou: " + log.read()[-1500:].replace(key, "[redacted]"))
                    try:
                        st, health = http_request(base, "/health", timeout=2)
                        if st == 200 and health.get("status") == "ok":
                            break
                    except (OSError, urllib.error.URLError):
                        pass
                    time.sleep(0.3)
                else:
                    raise RuntimeError(f"[{name}] Timeout no /health")
                check("health", health.get("active_model") == name, health)
                check("auth_required", http_request(base, "/api/tags")[0] == 401)
                st, models = http_request(base, "/v1/models", key)
                check("v1_models", st == 200 and bool(models.get("data")), models)

                gen_payload = {"model": name, "prompt": "t0 t5", "stream": False,
                               "options": {"temperature": 0, "seed": 42, "num_predict": 6}}
                st1, r1 = http_request(base, "/api/generate", key, gen_payload)
                st2, r2 = http_request(base, "/api/generate", key, gen_payload)
                check("generate_ok", st1 == 200 and st2 == 200 and r1.get("done") is True and r1.get("eval_count", 0) > 0, (st1, r1))
                check("generate_deterministic", r1.get("response") == r2.get("response"), (r1.get("response"), r2.get("response")))
                expected = r1.get("response", "")

                st_s, body_s = http_request(base, "/api/generate", key, dict(gen_payload, stream=True), raw=True)
                chunks = [json.loads(line) for line in body_s.splitlines() if line.strip()] if st_s == 200 else []
                check("generate_stream_matches", bool(chunks) and chunks[-1].get("done") is True
                      and "".join(c.get("response", "") for c in chunks) == expected)

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    c_res = list(pool.map(lambda _: http_request(base, "/api/generate", key, gen_payload), range(2)))
                check("concurrent_generate", all(s == 200 and r.get("response") == expected for s, r in c_res))

                for think in (False, True):
                    cp = {"model": name, "messages": [{"role": "user", "content": "t0 t5"}],
                          "stream": False, "max_tokens": 6, "temperature": 0, "enable_thinking": think}
                    st_c, rc = http_request(base, "/v1/chat/completions", key, cp)
                    check(f"openai_chat_think_{think}", st_c == 200 and bool(rc.get("choices")), (st_c, rc))

                st_cs, body_cs = http_request(
                    base, "/v1/chat/completions", key,
                    {"model": name, "messages": [{"role": "user", "content": "t0 t5"}],
                     "stream": True, "max_tokens": 6, "temperature": 0, "enable_thinking": False},
                    raw=True,
                )
                check("openai_chat_stream", st_cs == 200 and b"data: [DONE]" in body_cs, body_cs[:400])

                img_cp = {
                    "model": name, "stream": False, "max_tokens": 4, "temperature": 0,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "t0 t5"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ]}],
                }
                st_i, ri = http_request(base, "/v1/chat/completions", key, img_cp)
                check("openai_chat_vision", st_i == 200 and bool(ri.get("choices")), (st_i, ri))

                tool = {"type": "function", "function": {
                    "name": "ping", "description": "Ping test",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                }}
                for stream_flag in (False, True):
                    op = {"model": name, "messages": [{"role": "user", "content": "t0 t5"}],
                          "tools": [tool], "stream": stream_flag, "think": False,
                          "options": {"temperature": 0, "num_predict": 6}}
                    st_o, ro = http_request(base, "/api/chat", key, op, raw=stream_flag)
                    if stream_flag:
                        evs = [json.loads(ln) for ln in ro.splitlines() if ln.strip()] if st_o == 200 else []
                        check("ollama_chat_tools_stream", st_o == 200 and any(e.get("done") for e in evs), ro[:400])
                    else:
                        check("ollama_chat_tools", st_o == 200 and ro.get("done") is True, (st_o, ro))
            finally:
                if proc and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    result["status"] = "passed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="engine/target/release/tensx", type=Path)
    parser.add_argument("--output", default="docs/validation/kimi-k26-deepseek-v41-e2e.json", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"Binário não encontrado: {binary}")

    png_bytes = make_png_bytes(28, 28)
    png_b64 = base64.b64encode(png_bytes).decode()
    report = {"status": "failed", "binary": str(args.binary), "models": {}}
    with tempfile.TemporaryDirectory(prefix="tensx-kimi-ds-e2e-") as td:
        root = Path(td)
        png_path = root / "sample.png"
        png_path.write_bytes(png_bytes)
        for name, builder in (("kimi_k25", build_kimi_source), ("deepseek_v41", build_deepseek_source)):
            src = builder(root)
            try:
                report["models"][name] = validate_family(binary, root, name, src, png_path, png_b64)
            except Exception as exc:
                report["models"][name] = {"model": name, "status": "failed", "error": str(exc)}
    all_ok = all(m.get("status") == "passed" for m in report["models"].values())
    report["status"] = "passed" if all_ok else "failed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Pure-Python safetensors generator for all 5 DREX v3 model families (dense FP32/BF16, MoE, Hybrid DeltaNet, VL, Qwen-Image-2.1)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
from pathlib import Path
from typing import Dict, List, Tuple


def _f32_bytes(vals: List[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _bf16_bytes(vals: List[float]) -> bytes:
    # IEEE float32 upper 16 bits with round-to-nearest-even
    raw = _f32_bytes(vals)
    u32s = struct.unpack(f"<{len(vals)}I", raw)
    u16s = [((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF for u in u32s]
    return struct.pack(f"<{len(u16s)}H", *u16s)


def _rand_vec(rng: random.Random, n: int, scale: float = 0.06) -> List[float]:
    return [rng.uniform(-scale, scale) for _ in range(n)]


def write_safetensors(path: Path, tensors: List[Tuple[str, str, Tuple[int, ...], List[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, dict] = {}
    chunks: List[bytes] = []
    offset = 0
    for name, dtype, shape, vals in tensors:
        raw = _f32_bytes(vals) if dtype == "F32" else _bf16_bytes(vals)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def build_dense_llm(out_dir: Path, dtype: str = "BF16", hidden: int = 128, inter: int = 384, layers: int = 2) -> None:
    rng = random.Random(42)
    heads, kv_heads, hd = 4, 2, hidden // 4
    vocab = 128
    cfg = {
        "model_type": "qwen2",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    ts: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("model.embed_tokens.weight", dtype, (vocab, hidden), _rand_vec(rng, vocab * hidden)),
        ("model.norm.weight", dtype, (hidden,), [1.0] * hidden),
    ]
    for l in range(layers):
        lp = f"model.layers.{l}."
        ts.extend([
            (lp + "input_layernorm.weight", dtype, (hidden,), [1.0] * hidden),
            (lp + "post_attention_layernorm.weight", dtype, (hidden,), [1.0] * hidden),
            (lp + "self_attn.q_proj.weight", dtype, (heads * hd, hidden), _rand_vec(rng, heads * hd * hidden)),
            (lp + "self_attn.k_proj.weight", dtype, (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.v_proj.weight", dtype, (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.o_proj.weight", dtype, (hidden, heads * hd), _rand_vec(rng, hidden * heads * hd)),
            (lp + "mlp.gate_proj.weight", dtype, (inter, hidden), _rand_vec(rng, inter * hidden)),
            (lp + "mlp.up_proj.weight", dtype, (inter, hidden), _rand_vec(rng, inter * hidden)),
            (lp + "mlp.down_proj.weight", dtype, (hidden, inter), _rand_vec(rng, hidden * inter)),
        ])
    write_safetensors(out_dir / "model.safetensors", ts)


def build_qwen3_moe(out_dir: Path, hidden: int = 128, inter: int = 128, layers: int = 2) -> None:
    rng = random.Random(101)
    heads, kv_heads, hd = 4, 2, hidden // 4
    vocab, n_exp, topk = 128, 4, 2
    cfg = {
        "model_type": "qwen3_moe",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "moe_intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "num_experts": n_exp,
        "num_experts_per_tok": topk,
        "norm_topk_prob": True,
        "max_position_embeddings": 256,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    ts: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("model.embed_tokens.weight", "BF16", (vocab, hidden), _rand_vec(rng, vocab * hidden)),
        ("model.norm.weight", "BF16", (hidden,), [1.0] * hidden),
    ]
    for l in range(layers):
        lp = f"model.layers.{l}."
        ts.extend([
            (lp + "input_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "post_attention_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "self_attn.q_proj.weight", "BF16", (heads * hd, hidden), _rand_vec(rng, heads * hd * hidden)),
            (lp + "self_attn.k_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.v_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.o_proj.weight", "BF16", (hidden, heads * hd), _rand_vec(rng, hidden * heads * hd)),
            (lp + "self_attn.q_norm.weight", "BF16", (hd,), [1.0] * hd),
            (lp + "self_attn.k_norm.weight", "BF16", (hd,), [1.0] * hd),
            (lp + "mlp.gate.weight", "BF16", (n_exp, hidden), _rand_vec(rng, n_exp * hidden)),
        ])
        for e in range(n_exp):
            ep = f"{lp}mlp.experts.{e}."
            ts.extend([
                (ep + "gate_proj.weight", "BF16", (inter, hidden), _rand_vec(rng, inter * hidden)),
                (ep + "up_proj.weight", "BF16", (inter, hidden), _rand_vec(rng, inter * hidden)),
                (ep + "down_proj.weight", "BF16", (hidden, inter), _rand_vec(rng, hidden * inter)),
            ])
    write_safetensors(out_dir / "model.safetensors", ts)


def build_qwen35_hybrid(out_dir: Path, hidden: int = 128, inter: int = 256, layers: int = 4) -> None:
    rng = random.Random(202)
    heads, kv_heads, hd = 4, 2, hidden // 4
    n_kh, n_vh, kd, vd, conv_k = 4, 4, hidden // 4, hidden // 4, 4
    key_dim, val_dim = n_kh * kd, n_vh * vd
    conv_dim = 2 * key_dim + val_dim
    vocab = 128
    cfg = {
        "model_type": "qwen3_5_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "full_attention_interval": 2,
        "linear_num_key_heads": n_kh,
        "linear_num_value_heads": n_vh,
        "linear_key_head_dim": kd,
        "linear_value_head_dim": vd,
        "linear_conv_kernel_dim": conv_k,
        "max_position_embeddings": 256,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    ts: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("model.embed_tokens.weight", "BF16", (vocab, hidden), _rand_vec(rng, vocab * hidden)),
        ("model.norm.weight", "BF16", (hidden,), [1.0] * hidden),
    ]
    for l in range(layers):
        lp = f"model.layers.{l}."
        ts.extend([
            (lp + "input_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "post_attention_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "mlp.gate_proj.weight", "BF16", (inter, hidden), _rand_vec(rng, inter * hidden)),
            (lp + "mlp.up_proj.weight", "BF16", (inter, hidden), _rand_vec(rng, inter * hidden)),
            (lp + "mlp.down_proj.weight", "BF16", (hidden, inter), _rand_vec(rng, hidden * inter)),
        ])
        if (l + 1) % 2 == 0:
            ts.extend([
                (lp + "self_attn.q_proj.weight", "BF16", (heads * hd, hidden), _rand_vec(rng, heads * hd * hidden)),
                (lp + "self_attn.k_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
                (lp + "self_attn.v_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
                (lp + "self_attn.o_proj.weight", "BF16", (hidden, heads * hd), _rand_vec(rng, hidden * heads * hd)),
            ])
        else:
            ts.extend([
                (lp + "linear_attn.in_proj_qkv.weight", "BF16", (conv_dim, hidden), _rand_vec(rng, conv_dim * hidden)),
                (lp + "linear_attn.in_proj_z.weight", "BF16", (val_dim, hidden), _rand_vec(rng, val_dim * hidden)),
                (lp + "linear_attn.in_proj_a.weight", "BF16", (n_vh, hidden), _rand_vec(rng, n_vh * hidden)),
                (lp + "linear_attn.in_proj_b.weight", "BF16", (n_vh, hidden), _rand_vec(rng, n_vh * hidden)),
                (lp + "linear_attn.conv1d.weight", "BF16", (conv_dim, 1, conv_k), _rand_vec(rng, conv_dim * conv_k)),
                (lp + "linear_attn.A_log", "F32", (n_vh,), [1.0] * n_vh),
                (lp + "linear_attn.dt_bias", "F32", (n_vh,), _rand_vec(rng, n_vh, 0.01)),
                (lp + "linear_attn.norm.weight", "BF16", (vd,), [1.0] * vd),
                (lp + "linear_attn.out_proj.weight", "BF16", (hidden, val_dim), _rand_vec(rng, hidden * val_dim)),
            ])
    write_safetensors(out_dir / "model.safetensors", ts)


def build_qwen2_vl(out_dir: Path, hidden: int = 64, layers: int = 2) -> None:
    rng = random.Random(303)
    heads, kv_heads, hd = 2, 1, hidden // 2
    vh, v_inter, pvol, merged = 32, 64, 3 * 2 * 4 * 4, 32 * 4
    vocab = 128
    cfg = {
        "model_type": "qwen2_5_vl",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": hidden * 2,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "max_position_embeddings": 256,
        "rope_scaling": {"mrope_section": [2, 3, 3]},
        "vision_config": {
            "depth": 1,
            "hidden_size": vh,
            "intermediate_size": v_inter,
            "num_heads": 2,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "spatial_merge_size": 2,
            "out_hidden_size": hidden,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    ts: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("model.embed_tokens.weight", "BF16", (vocab, hidden), _rand_vec(rng, vocab * hidden)),
        ("model.norm.weight", "BF16", (hidden,), [1.0] * hidden),
        ("visual.patch_embed.proj.weight", "BF16", (vh, pvol), _rand_vec(rng, vh * pvol)),
        ("visual.blocks.0.norm1.weight", "BF16", (vh,), [1.0] * vh),
        ("visual.blocks.0.norm2.weight", "BF16", (vh,), [1.0] * vh),
        ("visual.blocks.0.attn.qkv.weight", "BF16", (3 * vh, vh), _rand_vec(rng, 3 * vh * vh)),
        ("visual.blocks.0.attn.proj.weight", "BF16", (vh, vh), _rand_vec(rng, vh * vh)),
        ("visual.blocks.0.mlp.gate_proj.weight", "BF16", (v_inter, vh), _rand_vec(rng, v_inter * vh)),
        ("visual.blocks.0.mlp.up_proj.weight", "BF16", (v_inter, vh), _rand_vec(rng, v_inter * vh)),
        ("visual.blocks.0.mlp.down_proj.weight", "BF16", (vh, v_inter), _rand_vec(rng, vh * v_inter)),
        ("visual.merger.ln_q.weight", "BF16", (vh,), [1.0] * vh),
        ("visual.merger.mlp.0.weight", "BF16", (merged, merged), _rand_vec(rng, merged * merged)),
        ("visual.merger.mlp.2.weight", "BF16", (hidden, merged), _rand_vec(rng, hidden * merged)),
    ]
    for l in range(layers):
        lp = f"model.layers.{l}."
        ts.extend([
            (lp + "input_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "post_attention_layernorm.weight", "BF16", (hidden,), [1.0] * hidden),
            (lp + "self_attn.q_proj.weight", "BF16", (heads * hd, hidden), _rand_vec(rng, heads * hd * hidden)),
            (lp + "self_attn.k_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.v_proj.weight", "BF16", (kv_heads * hd, hidden), _rand_vec(rng, kv_heads * hd * hidden)),
            (lp + "self_attn.o_proj.weight", "BF16", (hidden, heads * hd), _rand_vec(rng, hidden * heads * hd)),
            (lp + "mlp.gate_proj.weight", "BF16", (hidden * 2, hidden), _rand_vec(rng, hidden * 2 * hidden)),
            (lp + "mlp.up_proj.weight", "BF16", (hidden * 2, hidden), _rand_vec(rng, hidden * 2 * hidden)),
            (lp + "mlp.down_proj.weight", "BF16", (hidden, hidden * 2), _rand_vec(rng, hidden * hidden * 2)),
        ])
    write_safetensors(out_dir / "model.safetensors", ts)


def build_qwen_image(out_dir: Path, dtype: str = "BF16", d: int = 64, layers: int = 2) -> None:
    rng = random.Random(404)
    c_in, ctx, mlp, freq = 16, 32, d * 2, 32
    tdir = out_dir / "transformer"
    vdir = out_dir / "vae"
    tdir.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    (tdir / "config.json").write_text(json.dumps({
        "_class_name": "QwenImage21Transformer2DModel",
        "patch_size": 1,
        "in_channels": c_in,
        "out_channels": c_in,
        "num_layers": layers,
        "attention_head_dim": 16,
        "num_attention_heads": d // 16,
        "context_in_dim": ctx,
        "mlp_ratio": 2.0,
        "axes_dims_rope": [4, 6, 6],
    }, indent=2), encoding="utf-8")
    dt: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("img_in.weight", dtype, (d, c_in), _rand_vec(rng, d * c_in)),
        ("txt_in.weight", dtype, (d, ctx), _rand_vec(rng, d * ctx)),
        ("time_text_embed.timestep_embedder.linear_1.weight", dtype, (d, freq), _rand_vec(rng, d * freq)),
        ("time_text_embed.timestep_embedder.linear_2.weight", dtype, (d, d), _rand_vec(rng, d * d)),
        ("norm_out.linear.weight", dtype, (2 * d, d), _rand_vec(rng, 2 * d * d)),
        ("proj_out.weight", dtype, (c_in, d), _rand_vec(rng, c_in * d)),
    ]
    for l in range(layers):
        bp = f"transformer_blocks.{l}."
        dt.extend([
            (bp + "img_mod.1.weight", dtype, (6 * d, d), _rand_vec(rng, 6 * d * d)),
            (bp + "attn.to_q.weight", dtype, (d, d), _rand_vec(rng, d * d)),
            (bp + "attn.to_k.weight", dtype, (d, d), _rand_vec(rng, d * d)),
            (bp + "attn.to_v.weight", dtype, (d, d), _rand_vec(rng, d * d)),
            (bp + "attn.to_out.0.weight", dtype, (d, d), _rand_vec(rng, d * d)),
            (bp + "img_mlp.gate_layer.weight", dtype, (mlp, d), _rand_vec(rng, mlp * d)),
            (bp + "img_mlp.proj.weight", dtype, (mlp, d), _rand_vec(rng, mlp * d)),
            (bp + "img_mlp.out.weight", dtype, (d, mlp), _rand_vec(rng, d * mlp)),
        ])
    write_safetensors(tdir / "model.safetensors", dt)

    (vdir / "config.json").write_text(json.dumps({
        "in_channels": 4, "out_channels": 4, "z_dim": 4, "base_dim": 8, "dim_mult": [1, 1], "num_res_blocks": 1
    }, indent=2), encoding="utf-8")
    b, z = 8, 4
    vt: List[Tuple[str, str, Tuple[int, ...], List[float]]] = [
        ("decoder.conv_in.weight", dtype, (b, z, 1, 3, 3), _rand_vec(rng, b * z * 9)),
        ("decoder.up_blocks.0.resnets.0.conv1.weight", dtype, (b, b, 1, 3, 3), _rand_vec(rng, b * b * 9)),
        ("decoder.up_blocks.0.resnets.0.conv2.weight", dtype, (b, b, 1, 3, 3), _rand_vec(rng, b * b * 9)),
        ("decoder.up_blocks.0.upsample.conv.weight", dtype, (b, b, 3, 3), _rand_vec(rng, b * b * 9)),
        ("decoder.up_blocks.1.resnets.0.conv1.weight", dtype, (b, b, 1, 3, 3), _rand_vec(rng, b * b * 9)),
        ("decoder.up_blocks.1.resnets.0.conv2.weight", dtype, (b, b, 1, 3, 3), _rand_vec(rng, b * b * 9)),
        ("decoder.conv_out.weight", dtype, (4, b, 1, 3, 3), _rand_vec(rng, 4 * b * 9)),
    ]
    write_safetensors(vdir / "model.safetensors", vt)


ALL_BUILDERS = {
    "qwen2-dense-fp32": lambda d: build_dense_llm(d, dtype="F32"),
    "qwen2-dense-bf16": lambda d: build_dense_llm(d, dtype="BF16"),
    "qwen2":            lambda d: build_dense_llm(d, dtype="BF16"),
    "qwen3-moe":        lambda d: build_qwen3_moe(d),
    "qwen3.5-hybrid":   lambda d: build_qwen35_hybrid(d),
    "qwen2-vl":         lambda d: build_qwen2_vl(d),
    "qwen-image-2.1":   lambda d: build_qwen_image(d),
}


def generate_model(name: str, out_root: Path) -> Path:
    if name not in ALL_BUILDERS:
        raise ValueError(f"Unknown synthetic model '{name}'. Supported: {list(ALL_BUILDERS)}")
    target = out_root / name
    ALL_BUILDERS[name](target)
    return target


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all")
    p.add_argument("--out-dir", default="build-intel/synth_models")
    args = p.parse_args()
    out_root = Path(args.out_dir)
    names = ["qwen2-dense-fp32", "qwen2-dense-bf16", "qwen3-moe", "qwen3.5-hybrid", "qwen2-vl", "qwen-image-2.1"] if args.model == "all" else [args.model]
    for nm in names:
        dest = generate_model(nm, out_root)
        print(f"Generated {nm} -> {dest}")


if __name__ == "__main__":
    main()

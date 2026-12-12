#!/usr/bin/env python3
"""
Fast Zero-Dependency (NumPy) Safetensors -> GGUF v3 Quantizer (Q4_0 / Q8_0)
Converts any HuggingFace Qwen2 / Qwen2.5 / Qwen3 safetensors directory into a
single-file zero-copy .gguf checkpoint for DREX v3 (standalone or draft model!).
"""
import argparse
import glob
import json
import os
import struct
import numpy as np

GGML_TYPE_F32  = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12


def load_safetensors_tensors(model_dir: str):
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors found in {model_dir}")
    index = {}
    for fp in files:
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                index[k] = (fp, data_base + meta["data_offsets"][0], meta["data_offsets"][1] - meta["data_offsets"][0], meta["dtype"], meta["shape"])
    return index


def read_tensor_f32(entry) -> np.ndarray:
    fp, off, nbytes, dtype, shape = entry
    with open(fp, "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unsupported source dtype: {dtype}")
    return arr.reshape(shape)


def quantize_q8_0(mat_2d: np.ndarray) -> bytes:
    rows, cols = mat_2d.shape
    assert cols % 32 == 0
    blks = mat_2d.reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)[:, None]
    qs = np.clip(np.round(blks * inv_d), -128, 127).astype(np.int8)
    out = np.empty(blks.shape[0], dtype=[("d", "<f2"), ("qs", "i1", (32,))])
    out["d"] = d
    out["qs"] = qs
    return out.tobytes()


def quantize_q4_0(mat_2d: np.ndarray) -> bytes:
    rows, cols = mat_2d.shape
    assert cols % 32 == 0
    blks = mat_2d.reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1)
    d = (amax / 7.5).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)[:, None]
    q = np.clip(np.round(blks * inv_d) + 8.0, 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty(blks.shape[0], dtype=[("d", "<f2"), ("qs", "u1", (16,))])
    out["d"] = d
    out["qs"] = packed
    return out.tobytes()


def quantize_q4_k(mat_2d: np.ndarray) -> bytes:
    rows, cols = mat_2d.shape
    assert cols % 256 == 0
    sblks = mat_2d.reshape(-1, 8, 32)  # [N_sb, 8 sub-blocks, 32]
    mins = np.maximum(0.0, -np.min(sblks, axis=2))      # [N_sb, 8] >= 0
    maxs = np.max(sblks, axis=2)                        # [N_sb, 8]
    scales = np.maximum(0.0, (maxs + mins) / 15.0)      # [N_sb, 8] >= 0

    d = (np.max(scales, axis=1) / 63.0).astype(np.float16)
    dmin = (np.max(mins, axis=1) / 63.0).astype(np.float16)
    d_f = d.astype(np.float32)[:, None]
    dm_f = dmin.astype(np.float32)[:, None]

    sc_q = np.clip(np.round(np.where(d_f > 0, scales / d_f, 0.0)), 0, 63).astype(np.uint8)
    m_q  = np.clip(np.round(np.where(dm_f > 0, mins / dm_f, 0.0)), 0, 63).astype(np.uint8)

    d_eff  = (d_f * sc_q)[:, :, None]
    dm_eff = (dm_f * m_q)[:, :, None]
    q = np.clip(np.round(np.where(d_eff > 0, (sblks + dm_eff) / d_eff, 0.0)), 0, 15).astype(np.uint8)

    # Pack 12-byte 6-bit scales/mins per GGML Q4_K layout
    sc_bytes = np.zeros((sblks.shape[0], 12), dtype=np.uint8)
    sc_bytes[:, 0:4] = (sc_q[:, 0:4] & 63) | ((sc_q[:, 4:8] >> 4) << 6)
    sc_bytes[:, 4:8] = (m_q[:, 0:4]  & 63) | ((m_q[:, 4:8]  >> 4) << 6)
    sc_bytes[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((m_q[:, 4:8] & 0x0F) << 4)

    # Pack 128-byte nibbles: each pair of 32-elem sub-blocks (2*i, 2*i+1) -> 32 bytes (low=2*i, high=2*i+1)
    q_even = q[:, 0::2, :]  # [N_sb, 4, 32]
    q_odd  = q[:, 1::2, :]  # [N_sb, 4, 32]
    qs = ((q_even & 0x0F) | ((q_odd & 0x0F) << 4)).reshape(sblks.shape[0], 128)

    out = np.empty(sblks.shape[0], dtype=[("d", "<f2"), ("dmin", "<f2"), ("sc", "u1", (12,)), ("qs", "u1", (128,))])
    out["d"] = d
    out["dmin"] = dmin
    out["sc"] = sc_bytes
    out["qs"] = qs
    return out.tobytes()


def map_hf_name_to_gguf(hf_name: str):
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    if hf_name.startswith("model.layers."):
        rest = hf_name[len("model.layers."):]
        lid, sub = rest.split(".", 1)
        table = {
            "input_layernorm.weight": f"blk.{lid}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{lid}.ffn_norm.weight",
            "self_attn.q_proj.weight": f"blk.{lid}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{lid}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{lid}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{lid}.attn_output.weight",
            "self_attn.q_proj.bias": f"blk.{lid}.attn_q.bias",
            "self_attn.k_proj.bias": f"blk.{lid}.attn_k.bias",
            "self_attn.v_proj.bias": f"blk.{lid}.attn_v.bias",
            "self_attn.q_norm.weight": f"blk.{lid}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{lid}.attn_k_norm.weight",
            "mlp.gate_proj.weight": f"blk.{lid}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{lid}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{lid}.ffn_down.weight",
        }
        return table.get(sub)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Input HF model directory")
    ap.add_argument("--out", required=True, help="Output .gguf file")
    ap.add_argument("--qtype", choices=["q4_0", "q4_k", "q8_0"], default="q4_k")
    ap.add_argument("--pure-q4", action="store_true", help="Also quantize token_embd/output to Q4_0 for smallest footprint")
    args = ap.parse_args()

    with open(os.path.join(args.model, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    mtype = cfg.get("model_type", "qwen2")
    arch = "qwen3" if mtype.startswith("qwen3") else "qwen2"
    index = load_safetensors_tensors(args.model)

    kvs = [
        ("general.architecture", 8, arch),
        (f"{arch}.embedding_length", 4, int(cfg["hidden_size"])),
        (f"{arch}.feed_forward_length", 4, int(cfg["intermediate_size"])),
        (f"{arch}.block_count", 4, int(cfg["num_hidden_layers"])),
        (f"{arch}.attention.head_count", 4, int(cfg["num_attention_heads"])),
        (f"{arch}.attention.head_count_kv", 4, int(cfg.get("num_key_value_heads", cfg["num_attention_heads"]))),
        (f"{arch}.context_length", 4, int(cfg.get("max_position_embeddings", 32768))),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, float(cfg.get("rms_norm_eps", 1e-6))),
        (f"{arch}.rope.freq_base", 6, float(cfg.get("rope_theta", 1000000.0))),
    ]
    if "head_dim" in cfg:
        kvs.append((f"{arch}.attention.key_length", 4, int(cfg["head_dim"])))

    tensors = []
    for hf_name, entry in index.items():
        gname = map_hf_name_to_gguf(hf_name)
        if not gname:
            continue
        arr = read_tensor_f32(entry)
        if arr.ndim == 2:
            # Keep embedding/tied LM head in Q8_0 when q4_0 is chosen if desired? Both Q4_0 and Q8_0 work;
            # using Q8_0 for token_embd preserves vocabulary sharpness while keeping body 4-bit (like Q4_K_M)!
            use_q8 = (args.qtype == "q8_0") or ((not args.pure_q4) and gname in ("token_embd.weight", "output.weight"))
            if use_q8:
                gtype, raw = GGML_TYPE_Q8_0, quantize_q8_0(arr)
            elif args.qtype == "q4_k" and (arr.shape[1] % 256) == 0:
                gtype, raw = GGML_TYPE_Q4_K, quantize_q4_k(arr)
            else:
                gtype, raw = GGML_TYPE_Q4_0, quantize_q4_0(arr)
            ne = [arr.shape[1], arr.shape[0]]
        else:
            gtype = GGML_TYPE_F32
            raw = arr.astype(np.float32).tobytes()
            ne = [arr.shape[0]]
        tensors.append((gname, ne, gtype, raw))

    with open(args.out, "wb") as out:
        def w_str(s: str):
            b = s.encode("utf-8")
            out.write(struct.pack("<Q", len(b)))
            out.write(b)

        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, vt, val in kvs:
            w_str(k)
            out.write(struct.pack("<I", vt))
            if vt == 8:
                w_str(val)
            elif vt == 4:
                out.write(struct.pack("<I", val))
            elif vt == 6:
                out.write(struct.pack("<f", val))

        rel_off = 0
        for gname, ne, gtype, raw in tensors:
            w_str(gname)
            out.write(struct.pack("<I", len(ne)))
            for d in ne:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", gtype, rel_off))
            rel_off = (rel_off + len(raw) + 31) & ~31

        pos = out.tell()
        pad = ((pos + 31) & ~31) - pos
        if pad:
            out.write(b"\x00" * pad)

        for _, _, _, raw in tensors:
            out.write(raw)
            tp = ((len(raw) + 31) & ~31) - len(raw)
            if tp:
                out.write(b"\x00" * tp)

    print(f"Wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, {len(tensors)} tensors)")


if __name__ == "__main__":
    main()

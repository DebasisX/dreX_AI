"""Self-contained HF -> GGUF exporter for the DREX reference fixtures.

Mirrors the tensor naming, metadata keys and weight transforms of llama.cpp's `convert_hf_to_gguf.py`
for the architectures DREX loads from GGUF:

  * llama / mistral (`llama` arch): Q/K rows permuted to the interleaved "NORM" RoPE layout,
    Llama-3 RoPE scaling exported as the `rope_freqs.weight` factor tensor.
  * qwen2 / qwen3 / qwen2moe / qwen3moe: NeoX RoPE, q/k/v biases (qwen2), q/k norms (qwen3), stacked experts.
  * phi3 (Phi-3 / Phi-4-mini): fused `attn_qkv` and `ffn_up` (gate|up), LongRoPE `rope_factors_{short,long}`,
    `rope.scaling.attn_factor`, `rope.dimension_count` for partial rotary.
  * gemma / gemma2 / gemma3: norm weights stored as (1 + w) ("norm_shift"), soft-capping & sliding window keys.

Quantisation:
  * F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 use gguf-py's reference quantizers.
  * K-quants and IQ formats have no Python quantizer, so blocks are filled with random bits and
    rescaled (via their fp16 super-block scales) to the original weight's standard deviation. The oracle
    for every variant is rebuilt from `gguf.quants.dequantize` (llama.cpp's reference dequantizer), so
    the test checks DREX's *decoding and kernels* for each format without depending on DREX code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import gguf
from gguf import GGMLQuantizationType as QT

QTYPES: Dict[str, QT] = {
    "f32": QT.F32, "f16": QT.F16, "bf16": QT.BF16, "q8_0": QT.Q8_0, "q4_0": QT.Q4_0, "q4_1": QT.Q4_1,
    "q5_0": QT.Q5_0, "q5_1": QT.Q5_1, "q2_k": QT.Q2_K, "q3_k": QT.Q3_K, "q4_k": QT.Q4_K, "q5_k": QT.Q5_K,
    "q6_k": QT.Q6_K, "iq2_xxs": QT.IQ2_XXS, "iq3_xxs": QT.IQ3_XXS, "iq4_nl": QT.IQ4_NL, "iq4_xs": QT.IQ4_XS,
    "iq2_xs": QT.IQ2_XS, "iq2_s": QT.IQ2_S, "iq3_s": QT.IQ3_S, "iq1_s": QT.IQ1_S, "iq1_m": QT.IQ1_M,
}
# byte offsets of the fp16 scale fields inside one block (randomised formats only)
_SCALE_FIELDS = {
    QT.Q2_K: [80, 82], QT.Q3_K: [108], QT.Q4_K: [0, 2], QT.Q5_K: [0, 2], QT.Q6_K: [208],
    QT.IQ2_XXS: [0], QT.IQ3_XXS: [0], QT.IQ4_NL: [0], QT.IQ4_XS: [0],
    QT.IQ2_XS: [0], QT.IQ2_S: [0], QT.IQ3_S: [0], QT.IQ1_S: [0],
}


def dequantize(data: np.ndarray, qt: QT) -> np.ndarray:
    """gguf-py reference dequantiser, except IQ1_M where gguf-py has an operator-precedence bug
    (`qh & 0x08 == 0`); that one follows llama.cpp's dequantize_row_iq1_m exactly."""
    if qt != QT.IQ1_M:
        return gguf.quants.dequantize(data, qt)
    q1 = gguf.quants.IQ1_M
    q1.init_grid()
    grid = q1.grid.reshape(2048, 8)
    blocks = data.reshape(-1, 56)
    nb = blocks.shape[0]
    qs, qh, sc = blocks[:, :32], blocks[:, 32:48], blocks[:, 48:56].copy().view(np.uint16)
    dbits = ((sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0x00F0) | ((sc[:, 2] >> 4) & 0x0F00) | (sc[:, 3] & 0xF000)).astype(np.uint16)
    d = dbits.view(np.float16).astype(np.float32)
    out = np.empty((nb, 256), dtype=np.float32)
    for i in range(32):
        s = i // 2
        dl = d * (2 * ((sc[:, s // 4] >> (3 * (s % 4))) & 7) + 1)
        nib = (qh[:, i // 2] >> (4 * (i % 2))) & 0x0F
        idx = qs[:, i].astype(np.int64) | ((nib & 7).astype(np.int64) << 8)
        delta = np.where(nib & 8, -q1.delta, q1.delta).astype(np.float32)
        out[:, 8 * i:8 * i + 8] = dl[:, None] * (grid[idx] + delta[:, None])
    return out.reshape(data.shape[:-1] + (-1,)) if data.ndim > 1 else out.reshape(-1)
_NATIVE = {QT.F32, QT.F16, QT.BF16, QT.Q8_0, QT.Q4_0, QT.Q4_1, QT.Q5_0, QT.Q5_1}

ARCH = {"llama": "llama", "mistral": "llama", "qwen2": "qwen2", "qwen3": "qwen3", "qwen2_moe": "qwen2moe",
        "qwen3_moe": "qwen3moe", "phi3": "phi3", "gemma": "gemma", "gemma2": "gemma2", "gemma3_text": "gemma3",
        "mixtral": "llama"}


# llama-quantize style per-tensor mixes (src/llama-quant.cpp llama_tensor_get_type, no imatrix, small n_gqa):
# role -> GGUF type. Real "IQ3_XXS" / "IQ2_XXS" files mix several i-quant and K-quant types.
MIXES = {
    "mix_q4_k_m": {"default": "q4_k", "attn_v": "q6_k", "ffn_down": "q6_k", "output": "q6_k", "token_embd": "q4_k"},
    "mix_iq3_xxs": {"default": "iq3_xxs", "attn_q": "iq2_s", "attn_k": "iq2_s", "attn_qkv": "iq3_s", "attn_output": "iq3_s",
                    "attn_v": "q4_k", "ffn_down": "q3_k", "ffn_down_first": "q4_k", "token_embd": "iq3_s", "output": "q6_k"},
    "mix_iq2_xxs": {"default": "iq2_xxs", "attn_v": "q4_k", "attn_output": "iq2_xs", "ffn_down": "q2_k",
                    "token_embd": "q2_k", "output": "q5_k"},
    "mix_iq1_s": {"default": "iq1_s", "attn_v": "q4_k", "ffn_down": "iq2_xxs", "attn_output": "iq1_m",
                  "token_embd": "iq2_xs", "output": "q5_k"},
}


def mix_type(qname: str, gname: str) -> str:
    if qname not in MIXES:
        return qname
    m = MIXES[qname]
    role = gname.split(".")[-2] if gname.startswith("blk.") else gname.split(".")[0]
    if role == "ffn_down" and gname.startswith("blk.0.") and "ffn_down_first" in m:
        return m["ffn_down_first"]
    if role in ("ffn_gate_exps", "ffn_up_exps"):
        role = "default"
    if role == "ffn_down_exps":
        role = "ffn_down"
    return m.get(role, m["default"])


def supported(model_type: str) -> bool:
    return model_type in ARCH


def _permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """llama.cpp LlamaModel.permute: NeoX half-split rows -> interleaved pairs per head."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _random_blocks(w: np.ndarray, qt: QT, rng: np.random.Generator) -> np.ndarray:
    """Random-but-valid blocks of type `qt` whose dequantised std matches `w`'s std."""
    blk, nbytes = gguf.GGML_QUANT_SIZES[qt]
    rows, cols = w.shape
    assert cols % blk == 0, f"{qt.name} needs cols % {blk} == 0 (got {cols})"
    raw = rng.integers(0, 256, size=(rows, cols // blk, nbytes), dtype=np.uint8)
    if qt == QT.IQ1_M:
        def set_d(r, dval):
            words = r[..., 48:56].copy().view(np.uint16)
            bits = np.asarray(dval, dtype=np.float16).view(np.uint16)
            words[..., 0] = (words[..., 0] & 0x0FFF) | ((bits & 0x000F) << 12)
            words[..., 1] = (words[..., 1] & 0x0FFF) | ((bits & 0x00F0) << 8)
            words[..., 2] = (words[..., 2] & 0x0FFF) | ((bits & 0x0F00) << 4)
            words[..., 3] = (words[..., 3] & 0x0FFF) | (bits & 0xF000)
            r[..., 48:56] = words.view(np.uint8)
        set_d(raw, np.full(raw.shape[:2], 1.0, dtype=np.float16))
        deq = dequantize(raw.reshape(rows, -1), qt)
        scale = (float(np.std(w)) or 1e-3) / (float(np.std(deq)) + 1e-12)
        set_d(raw, np.full(raw.shape[:2], scale, dtype=np.float16))
        return raw.reshape(rows, -1)
    if qt == QT.IQ4_NL:
        # IQ4_NL's fixed codebook is asymmetric (mean -6.4 of +-127) and has no block minimum, so uniform codes
        # give every row the same negative bias. Draw codes from an exponentially tilted distribution whose
        # expected codebook value is 0.
        kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)
        lo, hi = -0.1, 0.1
        for _ in range(60):
            lam = 0.5 * (lo + hi)
            pr = np.exp(lam * kv); pr /= pr.sum()
            lo, hi = (lam, hi) if (pr * kv).sum() < 0 else (lo, lam)
        codes = rng.choice(16, size=(rows, cols // blk, 32), p=pr).astype(np.uint8)
        raw[..., 2:] = codes[..., :16] | (codes[..., 16:] << 4)
    offs = _SCALE_FIELDS[qt]
    for k, off in enumerate(offs):  # d = 1.0, dmin = 0.25 (dmin only for *_K with 2 fields)
        val = np.float16(1.0 if k == 0 else 0.25).view(np.uint16)
        raw[..., off] = val & 0xFF
        raw[..., off + 1] = val >> 8
    if len(offs) == 2:
        # Formats with a block minimum (Q2_K/Q4_K/Q5_K: y = d*sc*q - dmin*m): choose dmin per super-block so the
        # block mean is ~0. Unsigned 4/5-bit codes otherwise give every row a large positive mean, which collapses
        # all hidden states onto one direction and makes the logits comparison vacuous.
        d_only = raw.copy(); d_only[..., offs[1]] = 0; d_only[..., offs[1] + 1] = 0
        m_only = raw.copy()
        one = np.float16(1.0).view(np.uint16)
        m_only[..., offs[0]] = 0; m_only[..., offs[0] + 1] = 0
        m_only[..., offs[1]] = one & 0xFF; m_only[..., offs[1] + 1] = one >> 8
        a = dequantize(d_only.reshape(rows, -1), qt).reshape(rows, cols // blk, blk).mean(-1)
        b = -dequantize(m_only.reshape(rows, -1), qt).reshape(rows, cols // blk, blk).mean(-1)
        dmin = np.where(np.abs(b) > 1e-6, a / np.where(np.abs(b) > 1e-6, b, 1.0), 0.0).astype(np.float16).view(np.uint16)
        raw[..., offs[1]] = (dmin & 0xFF).astype(np.uint8)
        raw[..., offs[1] + 1] = (dmin >> 8).astype(np.uint8)
    q = raw.reshape(rows, -1)
    deq = dequantize(q, qt).astype(np.float32)
    deq_mean = float(np.mean(deq))
    target = float(np.std(w)) or 1e-3
    s = target / (float(np.std(deq)) + 1e-12)
    for k, off in enumerate(offs):
        cur = (raw[..., off].astype(np.uint16) | (raw[..., off + 1].astype(np.uint16) << 8)).view(np.float16)
        new = (cur.astype(np.float32) * s).astype(np.float16).view(np.uint16)
        raw[..., off] = (new & 0xFF).astype(np.uint8)
        raw[..., off + 1] = (new >> 8).astype(np.uint8)
    return raw.reshape(rows, -1)


def _encode(w: np.ndarray, qt: QT, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (stored GGUF data, float32 dequantised values with w's shape)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    if qt == QT.F32:
        return w, w
    if qt == QT.F16:
        d = w.astype(np.float16)
        return d, d.astype(np.float32)
    shape2 = (int(np.prod(w.shape[:-1])), w.shape[-1])
    w2 = w.reshape(shape2)
    if qt in _NATIVE:
        data = gguf.quants.quantize(w2, qt)
    else:
        data = _random_blocks(w2, qt, rng)
    deq = dequantize(data, qt).astype(np.float32).reshape(w.shape)
    if len(w.shape) == 3:
        data = data.reshape(w.shape[0], w.shape[1], -1)
    return data, deq


class _Writer:
    def __init__(self, path: Path, arch: str):
        self.w = gguf.GGUFWriter(str(path), arch)
        self.arch = arch

    def kv(self, key: str, val, kind: str):
        getattr(self.w, f"add_{kind}")(f"{self.arch}.{key}", val)


def export(hf_model: torch.nn.Module, cfg, model_type: str, out_path: Path, qname: str,
           vocab_tokens: List[str]):
    """Write `out_path`; return (dequantised state dict, {HF param name: stored qtype}) for building the oracle."""
    qt = QTYPES[mix_type(qname, "blk.0.ffn_up.weight")] if qname in MIXES else QTYPES[qname]
    arch = ARCH[model_type]
    rng = np.random.default_rng(99)
    sd = {k: v.detach().float().numpy() for k, v in hf_model.state_dict().items()}
    deq_sd: Dict[str, np.ndarray] = {}
    used: Dict[str, str] = {}  # HF parameter name -> GGUF qtype name actually stored
    L = cfg.num_hidden_layers
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    norm_shift = 1.0 if arch.startswith("gemma") else 0.0

    tensors: List[Tuple[str, np.ndarray, QT]] = []

    def add_lin(gname: str, arr: np.ndarray, hf_names: List[str], splits=None, unperm=None):
        tq = QTYPES[mix_type(qname, gname)]
        data, deq = _encode(arr, tq if arr.shape[-1] % gguf.GGML_QUANT_SIZES[tq][0] == 0 else QT.F32, rng)
        used_qt = tq if arr.shape[-1] % gguf.GGML_QUANT_SIZES[tq][0] == 0 else QT.F32
        tensors.append((gname, data, used_qt))
        for n in hf_names:
            used[n] = used_qt.name.lower()
        if unperm is not None:
            deq = _unpermute(deq, unperm)
        if splits is None:
            deq_sd[hf_names[0]] = deq
        else:
            parts = np.split(deq, np.cumsum(splits)[:-1], axis=0)
            for n, p in zip(hf_names, parts):
                deq_sd[n] = p

    def add_f32(gname: str, arr: np.ndarray, hf_name: Optional[str], shift: float = 0.0):
        tensors.append((gname, (arr + shift).astype(np.float32), QT.F32))
        if hf_name:
            deq_sd[hf_name] = arr.astype(np.float32)

    add_lin("token_embd.weight", sd["model.embed_tokens.weight"], ["model.embed_tokens.weight"])
    add_f32("output_norm.weight", sd["model.norm.weight"], "model.norm.weight", norm_shift)
    if "lm_head.weight" in sd and not cfg.tie_word_embeddings:
        add_lin("output.weight", sd["lm_head.weight"], ["lm_head.weight"])

    for i in range(L):
        hp, gp = f"model.layers.{i}.", f"blk.{i}."
        add_f32(gp + "attn_norm.weight", sd[hp + "input_layernorm.weight"], hp + "input_layernorm.weight", norm_shift)
        a = hp + "self_attn."
        if model_type == "phi3":
            add_lin(gp + "attn_qkv.weight", sd[a + "qkv_proj.weight"], [a + "qkv_proj.weight"])
        else:
            q, k = sd[a + "q_proj.weight"], sd[a + "k_proj.weight"]
            perm = arch == "llama"
            add_lin(gp + "attn_q.weight", _permute(q, nh) if perm else q, [a + "q_proj.weight"], unperm=nh if perm else None)
            add_lin(gp + "attn_k.weight", _permute(k, nkv) if perm else k, [a + "k_proj.weight"], unperm=nkv if perm else None)
            add_lin(gp + "attn_v.weight", sd[a + "v_proj.weight"], [a + "v_proj.weight"])
            for b, gb in (("q_proj.bias", "attn_q.bias"), ("k_proj.bias", "attn_k.bias"), ("v_proj.bias", "attn_v.bias")):
                if a + b in sd:
                    add_f32(gp + gb, sd[a + b], a + b)
            for n, gn in (("q_norm.weight", "attn_q_norm.weight"), ("k_norm.weight", "attn_k_norm.weight")):
                if a + n in sd:
                    add_f32(gp + gn, sd[a + n], a + n, norm_shift)
        add_lin(gp + "attn_output.weight", sd[a + "o_proj.weight"], [a + "o_proj.weight"])

        if arch in ("gemma2", "gemma3"):
            add_f32(gp + "post_attention_norm.weight", sd[hp + "post_attention_layernorm.weight"], hp + "post_attention_layernorm.weight", norm_shift)
            add_f32(gp + "ffn_norm.weight", sd[hp + "pre_feedforward_layernorm.weight"], hp + "pre_feedforward_layernorm.weight", norm_shift)
            add_f32(gp + "post_ffw_norm.weight", sd[hp + "post_feedforward_layernorm.weight"], hp + "post_feedforward_layernorm.weight", norm_shift)
        else:
            add_f32(gp + "ffn_norm.weight", sd[hp + "post_attention_layernorm.weight"], hp + "post_attention_layernorm.weight", norm_shift)

        m = hp + "mlp."
        if model_type == "phi3":
            add_lin(gp + "ffn_up.weight", sd[m + "gate_up_proj.weight"], [m + "gate_up_proj.weight"])
            add_lin(gp + "ffn_down.weight", sd[m + "down_proj.weight"], [m + "down_proj.weight"])
        elif model_type in ("qwen2_moe", "qwen3_moe", "mixtral"):
            if model_type == "mixtral":
                m = hp + "block_sparse_moe."
                gate, names = m + "gate.weight", ("w1", "w3", "w2")
            else:
                gate, names = m + "gate.weight", ("gate_proj", "up_proj", "down_proj")
            add_lin(gp + "ffn_gate_inp.weight", sd[gate], [gate])
            E = cfg.num_local_experts if model_type == "mixtral" else cfg.num_experts
            for nm, gname in zip(names, ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
                keys = [f"{m}experts.{e}.{nm}.weight" for e in range(E)]
                stacked = np.stack([sd[k] for k in keys])
                eq = QTYPES[mix_type(qname, gp + gname + ".weight")]
                data, deq = _encode(stacked, eq, rng)
                tensors.append((gp + gname + ".weight", data, eq))
                for e, k in enumerate(keys):
                    deq_sd[k] = deq[e]
                    used[k] = eq.name.lower()
            if model_type == "qwen2_moe":
                for nm, gname in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
                    add_lin(gp + gname + ".weight", sd[f"{m}shared_expert.{nm}.weight"], [f"{m}shared_expert.{nm}.weight"])
                add_f32(gp + "ffn_gate_inp_shexp.weight", sd[m + "shared_expert_gate.weight"].reshape(-1), None)
                deq_sd[m + "shared_expert_gate.weight"] = sd[m + "shared_expert_gate.weight"]
        else:
            add_lin(gp + "ffn_gate.weight", sd[m + "gate_proj.weight"], [m + "gate_proj.weight"])
            add_lin(gp + "ffn_up.weight", sd[m + "up_proj.weight"], [m + "up_proj.weight"])
            add_lin(gp + "ffn_down.weight", sd[m + "down_proj.weight"], [m + "down_proj.weight"])

    # ---- RoPE factor tensors ----
    rs = getattr(cfg, "rope_scaling", None) or {}
    rope_type = rs.get("rope_type", rs.get("type", ""))
    prf = getattr(cfg, "partial_rotary_factor", 1.0) or 1.0
    rot_dim = int(hd * prf)
    if rope_type == "llama3":
        base, factor = cfg.rope_theta, rs["factor"]
        lf, hf_, old = rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
        freqs = 1.0 / (base ** (np.arange(0, rot_dim, 2, dtype=np.float32) / rot_dim))
        facs = []
        for f in freqs:
            wl = 2 * math.pi / f
            if wl < old / hf_:
                facs.append(1.0)
            elif wl > old / lf:
                facs.append(factor)
            else:
                sm = (old / wl - lf) / (hf_ - lf)
                facs.append(1.0 / ((1 - sm) / factor + sm))
        tensors.append(("rope_freqs.weight", np.asarray(facs, dtype=np.float32), QT.F32))
    if rope_type in ("longrope", "su"):
        tensors.append(("rope_factors_long.weight", np.asarray(rs["long_factor"], dtype=np.float32), QT.F32))
        tensors.append(("rope_factors_short.weight", np.asarray(rs["short_factor"], dtype=np.float32), QT.F32))

    # ---- metadata ----
    W = _Writer(out_path, arch)
    w = W.w
    w.add_name(f"drex-fixture-{model_type}")
    W.kv("context_length", int(cfg.max_position_embeddings), "uint32")
    W.kv("embedding_length", int(cfg.hidden_size), "uint32")
    W.kv("block_count", int(L), "uint32")
    W.kv("feed_forward_length", int(cfg.intermediate_size), "uint32")
    W.kv("attention.head_count", int(nh), "uint32")
    W.kv("attention.head_count_kv", int(nkv), "uint32")
    W.kv("attention.layer_norm_rms_epsilon", float(cfg.rms_norm_eps), "float32")
    W.kv("rope.freq_base", float(cfg.rope_theta), "float32")
    W.kv("rope.dimension_count", int(rot_dim), "uint32")
    if hd != cfg.hidden_size // nh or arch.startswith("gemma") or arch.startswith("qwen3"):
        W.kv("attention.key_length", int(hd), "uint32")
        W.kv("attention.value_length", int(hd), "uint32")
    if model_type in ("qwen2_moe", "qwen3_moe", "mixtral"):
        E = cfg.num_local_experts if model_type == "mixtral" else cfg.num_experts
        W.kv("expert_count", int(E), "uint32")
        W.kv("expert_used_count", int(cfg.num_experts_per_tok), "uint32")
        if model_type != "mixtral":
            W.kv("expert_feed_forward_length", int(cfg.moe_intermediate_size), "uint32")
        if model_type == "qwen2_moe":
            W.kv("expert_shared_feed_forward_length", int(cfg.shared_expert_intermediate_size), "uint32")
    if rope_type in ("longrope", "su"):
        orig = int(getattr(cfg, "original_max_position_embeddings", cfg.max_position_embeddings))
        scale = cfg.max_position_embeddings / orig
        attn = math.sqrt(1 + math.log(scale) / math.log(orig)) if scale > 1 else 1.0
        W.kv("rope.scaling.attn_factor", float(attn), "float32")
        W.kv("rope.scaling.original_context_length", orig, "uint32")
    if rope_type == "linear":
        W.kv("rope.scaling.type", "linear", "string")
        W.kv("rope.scaling.factor", float(rs["factor"]), "float32")
    if getattr(cfg, "sliding_window", None) and arch in ("gemma2", "gemma3", "phi3") or (model_type == "mistral" and cfg.sliding_window):
        W.kv("attention.sliding_window", int(cfg.sliding_window), "uint32")
    if arch == "gemma2":
        W.kv("attn_logit_softcapping", float(cfg.attn_logit_softcapping), "float32")
        W.kv("final_logit_softcapping", float(cfg.final_logit_softcapping), "float32")
    if arch == "gemma3" and getattr(cfg, "rope_local_base_freq", None):
        W.kv("rope.freq_base_swa", float(cfg.rope_local_base_freq), "float32")

    w.add_tokenizer_model("gpt2")
    w.add_token_list(vocab_tokens)
    types = [gguf.TokenType.NORMAL] * len(vocab_tokens)
    for i, t in enumerate(vocab_tokens):
        if t.startswith("<|") and t.endswith("|>"):
            types[i] = gguf.TokenType.CONTROL
    w.add_token_types(types)
    w.add_token_merges([])
    w.add_bos_token_id(int(cfg.bos_token_id))
    w.add_eos_token_id(int(cfg.eos_token_id))

    for name, data, t in tensors:
        w.add_tensor(name, data, raw_dtype=t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in deq_sd.items()}, used


# Metadata keys this exporter writes but llama.cpp's convert_hf_to_gguf.py does not (llama.cpp hardcodes the
# value at load time). Real GGUFs from Hugging Face lack them, so the loader must not depend on them; the
# fixture builder writes a "<fmt>_llamacpp" copy without these keys to test exactly that.
LLAMACPP_ABSENT_KEYS = {
    "gemma3": ["gemma3.rope.freq_base_swa"],  # llama.cpp: rope_freq_base_train_swa = 10000 for LLM_ARCH_GEMMA3
}


# general.sampling.* keys llama.cpp's converter copies from the family's generation_config.json.
LLAMACPP_SAMPLING_KEYS = {
    "gemma3": {"general.sampling.top_k": 64, "general.sampling.top_p": 0.95},
}


def write_without_keys(src, dst, drop_keys, add_keys=None) -> None:
    """Copy a GGUF file without the metadata keys in `drop_keys`, plus `add_keys` (int -> int32, float ->
    float32, as llama.cpp writes general.sampling.*). Tensors are copied byte for byte."""
    import gguf
    r = gguf.GGUFReader(str(src))
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch=arch)
    for name, field in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name in drop_keys:
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(name, field.contents(), vtype, sub_type=sub)
    for name, val in (add_keys or {}).items():
        if isinstance(val, int):
            w.add_int32(name, val)
        else:
            w.add_float32(name, float(val))
    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

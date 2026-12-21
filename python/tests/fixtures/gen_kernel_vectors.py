#!/usr/bin/env python3
"""Generate reference vectors for the C++ core kernel tests (tests/kernels/cpu/test_kernels.cpp).

Writes tests/fixtures/kernels/kernel_vectors.gguf containing:
  * w.<fmt>   : a [N, K] weight tensor in every GGUF format DREX supports (native gguf-py quantizers for the
                legacy formats, random-but-valid blocks for K-quants / IQ formats, see models/gguf_export.py)
  * ref.<fmt> : the same weights dequantised by gguf-py (llama.cpp's reference dequantizer), F32
  * x         : [M_MAX, K] F32 activations
  * rope.<case>.inv_freq : HF transformers inverse RoPE frequencies, with the HF config.json stored in
                metadata `rope.<case>.config` and the cos/sin attention scaling in `rope.<case>.attn`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType as QT  # noqa: E402

import gguf_export  # noqa: E402

N, K, M_MAX = 37, 512, 17
FORMATS = ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
           "iq2_xxs", "iq3_xxs", "iq4_nl", "iq4_xs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s", "iq1_m"]


def rope_cases():
    """HF configs for every RoPE scaling type DREX implements (transformers computes the oracle)."""
    import transformers
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    common = dict(vocab_size=64, hidden_size=512, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
                  num_hidden_layers=1)
    cases = {
        "default": transformers.LlamaConfig(**common, rope_theta=10000.0),
        "linear": transformers.LlamaConfig(**common, rope_theta=10000.0, rope_scaling={"rope_type": "linear", "factor": 4.0}),
        "llama3": transformers.LlamaConfig(**common, rope_theta=500000.0, max_position_embeddings=131072,
                                           rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                                         "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}),
        "yarn": transformers.Qwen2Config(**common, rope_theta=1e6, max_position_embeddings=131072,
                                         rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                                       "original_max_position_embeddings": 32768}),
        "yarn_mscale": transformers.DeepseekV3Config(**common, rope_theta=10000.0, max_position_embeddings=163840,
                                                     qk_rope_head_dim=64, qk_nope_head_dim=64, v_head_dim=64,
                                                     kv_lora_rank=64, q_lora_rank=64,
                                                     rope_scaling={"rope_type": "yarn", "factor": 40.0, "beta_fast": 32,
                                                                   "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0,
                                                                   "original_max_position_embeddings": 4096}),
        "longrope": transformers.Phi3Config(**common, rope_theta=10000.0, partial_rotary_factor=0.75,
                                            max_position_embeddings=131072, original_max_position_embeddings=4096,
                                            rope_scaling={"type": "longrope",
                                                          "short_factor": [1.0 + 0.03 * i for i in range(48)],
                                                          "long_factor": [1.0 + 0.7 * i for i in range(48)]}),
        # factor != max_pos / orig_max: transformers 4.x recomputes the factor, 5.x keeps the explicit one
        "yarn_factor": transformers.Qwen2Config(**common, rope_theta=1e6, max_position_embeddings=65536,
                                                rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                                              "original_max_position_embeddings": 32768}),
        # transformers 5.x serializes this as nested {full_attention, sliding_attention} rope_parameters
        "gemma3": transformers.Gemma3TextConfig(**common, rope_theta=1e6, rope_local_base_freq=10000.0,
                                                rope_scaling={"rope_type": "linear", "factor": 8.0}),
    }
    out = {}
    for name, cfg in cases.items():
        if name == "yarn_mscale":
            # DeepSeek applies RoPE over qk_rope_head_dim only
            cfg.head_dim = cfg.qk_rope_head_dim
        # transformers 5.x moved rope_theta + rope_scaling into rope_parameters (nested per layer type for Gemma3)
        rp = getattr(cfg, "rope_parameters", None)
        kwargs = {}
        if rp is None:
            rp = cfg.rope_scaling or {}
        elif "full_attention" in rp:
            rp, kwargs = rp["full_attention"], {"layer_type": "full_attention"}
        rtype = rp.get("rope_type", rp.get("type", "default"))
        if rtype in ROPE_INIT_FUNCTIONS:
            inv, attn = ROPE_INIT_FUNCTIONS[rtype](cfg, "cpu", **kwargs)
            inv = inv.numpy()
        else:  # 5.x dropped "default" from ROPE_INIT_FUNCTIONS: plain 1 / theta^(2i/d)
            head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
            dim = int(head_dim * (getattr(cfg, "partial_rotary_factor", None) or 1.0))
            theta = rp.get("rope_theta", getattr(cfg, "rope_theta", None))
            inv, attn = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.int64).astype(np.float32) / dim)), 1.0
        out[name] = (cfg, np.asarray(inv).astype(np.float32), float(attn))
    return out


def main() -> int:
    out_dir = HERE.parents[2] / "tests" / "fixtures" / "kernels"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "kernel_vectors.gguf"
    rng = np.random.default_rng(2024)
    w_src = rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(M_MAX, K)).astype(np.float32)

    wr = gguf.GGUFWriter(str(path), "drex_kernel_vectors")
    wr.add_uint32("vectors.n", N)
    wr.add_uint32("vectors.k", K)
    wr.add_uint32("vectors.m_max", M_MAX)
    wr.add_string("vectors.formats", ",".join(FORMATS))
    wr.add_tensor("x", x)
    for fmt in FORMATS:
        data, deq = gguf_export._encode(w_src, gguf_export.QTYPES[fmt], rng)
        wr.add_tensor(f"w.{fmt}", data, raw_dtype=gguf_export.QTYPES[fmt])
        wr.add_tensor(f"ref.{fmt}", deq.astype(np.float32))
    try:
        cases = rope_cases()
    except Exception as exc:  # transformers missing: RoPE vectors are skipped by the C++ test
        print(f"[warn] RoPE vectors skipped: {exc}")
        cases = {}
    wr.add_string("rope.cases", ",".join(cases))
    for name, (cfg, inv, attn) in cases.items():
        wr.add_string(f"rope.{name}.config", cfg.to_json_string())
        wr.add_float32(f"rope.{name}.attn", attn)
        wr.add_tensor(f"rope.{name}.inv_freq", inv)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"wrote {path} ({path.stat().st_size // 1024} KiB, {len(FORMATS)} formats, {len(cases)} RoPE cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

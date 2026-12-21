#!/usr/bin/env python3
"""Build tiny random-weight reference checkpoints for every architecture family DREX registers.

For each family this script:
  1. Instantiates the *official* HuggingFace `transformers` implementation with a small config.
  2. Rounds every weight to BF16 (so DREX's BF16 weights and the FP32 oracle see identical values).
  3. Saves a HuggingFace safetensors checkpoint (`<out>/<family>/hf/`).
  4. Runs the HF model in FP32 as the oracle and stores:
       - `ref.json`        : prompt ids, prefix lengths, greedy continuation, tolerances, metadata
       - `ref_logits.bin`  : float32 [n_prefixes, vocab] last-position logits for each prefix length
  5. Exports GGUF variants (F32 ... IQ4_XS) with llama.cpp-compatible layout (gguf_export.py) and builds a
     separate oracle per variant from the *dequantised* GGUF weights.

The outputs are consumed by the portable C++ end-to-end runner (`tests/models/test_model_e2e.cpp`),
which runs unchanged on laptops, servers, Android (adb) and Raspberry Pi, and by the Python
shared-library runner (`python/models/validate.py`).

Requires: torch, transformers (>= 4.55), safetensors, numpy. GGUF export additionally needs the `gguf`
Python package (PyPI); see gguf_export.py for the llama.cpp-compatible conventions it reproduces.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

try:
    import torch
    import transformers
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(f"[build_reference_models] torch/transformers required: {exc}\n")
    sys.exit(2)

VOCAB = 512
PROMPT = [1, 17, 42, 99, 3, 250, 7, 311, 64, 128, 5, 401, 23, 77, 190, 2, 333, 12, 480, 9]
PREFIX_LENS = [1, 2, 3, 5, 8, 12, 16, 20]
GREEDY_NEW = 12
ALL_FORMATS = ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
               "iq2_xxs", "iq3_xxs", "iq4_nl", "iq4_xs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s", "iq1_m",
               "mix_q4_k_m", "mix_iq3_xxs", "mix_iq2_xxs", "mix_iq1_s"]
REDUCED_FORMATS = ["f32", "q8_0", "q4_k", "mix_q4_k_m", "mix_iq3_xxs"]
FULL_FORMAT_FAMILIES = {"llama3", "qwen2", "phi4_mini"}

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gguf_export  # noqa: E402
except ImportError:  # gguf package not installed: GGUF fixtures are skipped
    gguf_export = None


@dataclass
class Family:
    name: str              # directory / test name
    model_type: str        # DREX ModelRegistry key (HF config.model_type)
    make: Callable[[], "transformers.PreTrainedModel"]
    gguf: bool = True      # llama.cpp converter supports this architecture
    tags: List[str] = field(default_factory=list)
    note: str = ""


def _common(**kw):
    base = dict(vocab_size=VOCAB, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                rms_norm_eps=1e-6, initializer_range=0.08, tie_word_embeddings=False,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
                # The oracle must use eager attention: HF's SDPA path silently drops Gemma 2's attn_logit_softcapping
                # (only eager/flash honour it), which makes the reference wrong whenever attention scores are large.
                attn_implementation="eager")
    base.update(kw)
    return base


def fam_qwen2():
    cfg = transformers.Qwen2Config(**_common(rope_theta=1e6, attention_bias=True, tie_word_embeddings=True))
    return transformers.Qwen2ForCausalLM(cfg)


def fam_qwen2_moe():
    cfg = transformers.Qwen2MoeConfig(**_common(rope_theta=1e6, num_experts=4, num_experts_per_tok=2,
                                                moe_intermediate_size=256, shared_expert_intermediate_size=512,
                                                decoder_sparse_step=1, norm_topk_prob=False, qkv_bias=True))
    return transformers.Qwen2MoeForCausalLM(cfg)


def fam_qwen3():
    cfg = transformers.Qwen3Config(**_common(head_dim=64, rope_theta=1e6, attention_bias=False, tie_word_embeddings=True))
    return transformers.Qwen3ForCausalLM(cfg)


def fam_qwen3_moe():
    cfg = transformers.Qwen3MoeConfig(**_common(head_dim=64, rope_theta=1e6, num_experts=4, num_experts_per_tok=2,
                                                moe_intermediate_size=256, decoder_sparse_step=1, norm_topk_prob=True))
    return transformers.Qwen3MoeForCausalLM(cfg)


def fam_llama3():
    # Llama 3.2-style: llama3 RoPE frequency scaling + tied embeddings
    cfg = transformers.LlamaConfig(**_common(rope_theta=500000.0, max_position_embeddings=131072, tie_word_embeddings=True,
                                             rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                                           "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}))
    return transformers.LlamaForCausalLM(cfg)


def fam_mistral():
    cfg = transformers.MistralConfig(**_common(rope_theta=1e6, sliding_window=6, head_dim=64))
    return transformers.MistralForCausalLM(cfg)


def fam_mixtral():
    cfg = transformers.MixtralConfig(**_common(rope_theta=1e6, num_local_experts=4, num_experts_per_tok=2))
    return transformers.MixtralForCausalLM(cfg)


def fam_gemma():
    cfg = transformers.GemmaConfig(**_common(head_dim=64, hidden_act="gelu_pytorch_tanh", hidden_activation="gelu_pytorch_tanh",
                                             tie_word_embeddings=True))
    return transformers.GemmaForCausalLM(cfg)


def fam_gemma2():
    cfg = transformers.Gemma2Config(**_common(head_dim=64, hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True,
                                              sliding_window=6, query_pre_attn_scalar=64, attn_logit_softcapping=50.0,
                                              final_logit_softcapping=30.0))
    return transformers.Gemma2ForCausalLM(cfg)


def fam_gemma3():
    cfg = transformers.Gemma3TextConfig(**_common(head_dim=64, hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True,
                                                  num_hidden_layers=6, sliding_window=6, query_pre_attn_scalar=64,
                                                  rope_theta=1e6, rope_local_base_freq=10000.0,
                                                  rope_scaling={"rope_type": "linear", "factor": 8.0},
                                                  layer_types=["sliding_attention"] * 5 + ["full_attention"]))
    return transformers.Gemma3ForCausalLM(cfg)


def fam_phi4_mini():
    # Phi-4-mini-style: partial rotary (0.75), LongRoPE short/long factors, tied embeddings, fused qkv / gate_up
    rd = int(64 * 0.75)
    short = [1.0 + 0.05 * i for i in range(rd // 2)]
    long = [1.0 + 0.9 * i for i in range(rd // 2)]
    cfg = transformers.Phi3Config(**_common(num_attention_heads=4, num_key_value_heads=2, rope_theta=10000.0,
                                            partial_rotary_factor=0.75, tie_word_embeddings=True,
                                            max_position_embeddings=131072, original_max_position_embeddings=4096,
                                            rope_scaling={"type": "longrope", "short_factor": short, "long_factor": long},
                                            sliding_window=262144, hidden_act="silu"))
    return transformers.Phi3ForCausalLM(cfg)


def fam_phi3():
    cfg = transformers.Phi3Config(**_common(num_attention_heads=4, num_key_value_heads=4, rope_theta=10000.0,
                                            sliding_window=2047, hidden_act="silu"))
    return transformers.Phi3ForCausalLM(cfg)


def fam_deepseek_v2():
    cfg = transformers.DeepseekV2Config(**_common(num_hidden_layers=3, num_key_value_heads=4, kv_lora_rank=64, q_lora_rank=96,
                                                  qk_rope_head_dim=32, qk_nope_head_dim=32, v_head_dim=64,
                                                  n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=128,
                                                  n_shared_experts=1, first_k_dense_replace=1, routed_scaling_factor=1.0,
                                                  topk_method="greedy", n_group=1, topk_group=1, norm_topk_prob=False,
                                                  rope_theta=10000.0))
    return transformers.DeepseekV2ForCausalLM(cfg)


def fam_deepseek_v3():
    cfg = transformers.DeepseekV3Config(**_common(num_hidden_layers=3, num_key_value_heads=4, kv_lora_rank=64, q_lora_rank=96,
                                                  qk_rope_head_dim=32, qk_nope_head_dim=32, v_head_dim=64,
                                                  n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=128,
                                                  n_shared_experts=1, first_k_dense_replace=1, routed_scaling_factor=2.5,
                                                  n_group=2, topk_group=1, norm_topk_prob=True, rope_theta=10000.0,
                                                  rope_interleave=True))
    return transformers.DeepseekV3ForCausalLM(cfg)


FAMILIES: Dict[str, Family] = {f.name: f for f in [
    Family("qwen2", "qwen2", fam_qwen2, tags=["dense", "bias", "tied"]),
    Family("qwen2_moe", "qwen2_moe", fam_qwen2_moe, tags=["moe", "shared_expert"]),
    Family("qwen3", "qwen3", fam_qwen3, tags=["dense", "qk_norm"]),
    Family("qwen3_moe", "qwen3_moe", fam_qwen3_moe, tags=["moe", "qk_norm"]),
    Family("llama3", "llama", fam_llama3, tags=["dense", "llama3_rope", "tied"], note="Llama 3.2 style"),
    Family("mistral", "mistral", fam_mistral, tags=["dense", "sliding_window"]),
    Family("mixtral", "mixtral", fam_mixtral, tags=["moe"]),
    Family("gemma", "gemma", fam_gemma, tags=["dense", "geglu", "zero_centered_norm"]),
    Family("gemma2", "gemma2", fam_gemma2, tags=["dense", "softcap", "sliding_window", "sandwich_norm"]),
    Family("gemma3", "gemma3_text", fam_gemma3, tags=["dense", "qk_norm", "dual_rope", "sliding_window"]),
    Family("phi3", "phi3", fam_phi3, tags=["dense", "fused_qkv"]),
    Family("phi4_mini", "phi3", fam_phi4_mini, tags=["dense", "longrope", "partial_rotary", "tied"], note="Phi-4-mini style"),
    Family("deepseek_v2", "deepseek_v2", fam_deepseek_v2, tags=["mla", "moe"]),
    Family("deepseek_v3", "deepseek_v3", fam_deepseek_v3, tags=["mla", "moe", "sigmoid_router"]),
]}


def round_to_bf16_(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


@torch.no_grad()
def noise_floor_cos(model, prompt: List[int], rows: np.ndarray, eps: float = 1e-3, seeds: int = 3) -> float:
    """How far the oracle itself moves under precision-sized changes (min cosine over prefixes):
      * every linear-layer input perturbed by `eps` relative noise (about BF16 / Q8-activation rounding), 3 seeds;
      * a BF16-activation emulation: outputs of embeddings, norms, linears, decoder layers and post-RoPE Q/K rounded
        to BF16, mirroring DREX's BF16 residual stream and KV cache (llama.cpp keeps F32 activations).
    Tiny random-weight models can have near one-hot attention or near-tied routing at some positions, where such
    noise legitimately moves the logits; GGUF tolerances widen to twice this measured floor, so tests flag real
    bugs rather than the model's own conditioning."""
    def worst_vs(full) -> float:
        w = 1.0
        for i, n in enumerate(PREFIX_LENS):
            a, b = rows[i].astype(np.float64), full[n - 1].numpy().astype(np.float64)
            w = min(w, float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
        return w

    ids = torch.tensor([prompt], dtype=torch.long)
    worst = 1.0
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed)
        hooks = [mod.register_forward_pre_hook(
                     lambda mod, a: (a[0] * (1 + eps * torch.randn(a[0].shape, generator=g)),), prepend=True)
                 for mod in model.modules() if isinstance(mod, torch.nn.Linear)]
        try:
            worst = min(worst, worst_vs(model(ids).logits[0].float()))
        finally:
            for h in hooks:
                h.remove()

    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    def round_out(mod, args, out):
        return (bf(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else bf(out)
    hooks = [mod.register_forward_hook(round_out) for mod in model.modules()
             if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding))
             or type(mod).__name__.endswith(("RMSNorm", "DecoderLayer"))]
    mmod = sys.modules.get(type(model).__module__)
    rope = getattr(mmod, "apply_rotary_pos_emb", None)
    if rope is not None:
        setattr(mmod, "apply_rotary_pos_emb", lambda q, k, *a, **kw: tuple(bf(x) for x in rope(q, k, *a, **kw)))
    try:
        worst = min(worst, worst_vs(model(ids).logits[0].float()))
    finally:
        for h in hooks:
            h.remove()
        if rope is not None:
            setattr(mmod, "apply_rotary_pos_emb", rope)
    return worst


@torch.no_grad()
def oracle(model, prompt: List[int], fixed_greedy_prompt: Optional[List[int]] = None):
    model.eval()
    ids = torch.tensor([prompt], dtype=torch.long)
    full = model(ids).logits[0].float()                   # [L, V] teacher-forced logits
    rows = np.stack([full[n - 1].numpy() for n in PREFIX_LENS]).astype(np.float32)
    def run_greedy(start):
        g, ms, cur = [], [], list(start)
        for _ in range(GREEDY_NEW):
            lg = model(torch.tensor([cur], dtype=torch.long)).logits[0, -1].float()
            top2 = torch.topk(lg, 2).values
            t = int(torch.argmax(lg))
            g.append(t)
            # top-1/top-2 gap relative to the logit spread: small values mean BF16 noise can flip argmax
            ms.append(float((top2[0] - top2[1]) / (lg.std() + 1e-6)))
            cur.append(t)
        return g, ms

    # Pick the greedy prompt (of 16 seeded candidates) with the longest run of unambiguous steps so the
    # greedy-token check is meaningful on random weights.
    rng = np.random.default_rng(7)
    best = None
    if fixed_greedy_prompt is not None:
        g, ms = run_greedy(fixed_greedy_prompt)
        return rows, list(fixed_greedy_prompt), g, ms
    for c in range(16):
        start = list(prompt[:8]) if c == 0 else [int(x) for x in rng.integers(3, VOCAB, size=8)]
        g, ms = run_greedy(start)
        run = next((i for i, m in enumerate(ms) if m < 0.05), len(ms))
        key = (run, min(ms[:max(run, 1)]))
        if best is None or key > best[0]:
            best = (key, start, g, ms)
    _, greedy_prompt, greedy, margins = best
    return rows, greedy_prompt, greedy, margins


# Weight formats whose DREX kernels quantise the *activations* to Q8 per 32-block (d = amax/127, round-half-even)
ACT_Q8_FORMATS = {"q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k"}


def simulate_act_q8(model: torch.nn.Module, fmt_by_param: Dict[str, str]) -> list:
    """Make the oracle mirror DREX's (and llama.cpp's) integer-dot arithmetic: inputs of linear layers whose weights are
    in an act-Q8 format are rounded to BF16 then fake-quantised to Q8 blocks. Returns hook handles."""
    hooks = []

    def pre_hook(mod, args):
        x = args[0]
        xb = x.to(torch.bfloat16).float()
        K = xb.shape[-1]
        if K % 32:
            return None
        blk = xb.reshape(*xb.shape[:-1], K // 32, 32)
        amax = blk.abs().amax(-1, keepdim=True)
        d = amax / 127.0
        q = torch.round(blk * torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax)))
        return (q * d).reshape(xb.shape).to(x.dtype),
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and fmt_by_param.get(name + ".weight") in ACT_Q8_FORMATS:
            hooks.append(mod.register_forward_pre_hook(pre_hook))
    return hooks


@torch.no_grad()
def onload_oracle(model, model_type: str, qn: str):
    """Oracle for DREX's on-load conversion of the BF16 checkpoint to `qn` (bit-exact with llama.cpp's reference
    quantiser): every 2-D linear weight -> qn, except embeddings / LM head which DREX keeps at Q8_0 when Q4_0 is
    requested (drex/models/decoder.cpp `emb_q`). Activations of act-Q8 formats are fake-quantised like DREX does."""
    import gguf
    qm = copy.deepcopy(model)
    fmt = {}
    for name, p in qm.named_parameters():
        if p.dim() != 2 or p.shape[1] % 32:
            continue
        is_emb = name.endswith("embed_tokens.weight") or name == "lm_head.weight"
        q = "q8_0" if (is_emb and qn == "q4_0") else qn
        qt = gguf_export.QTYPES[q]
        w = p.detach().numpy().astype(np.float32)
        p.copy_(torch.from_numpy(gguf.quants.dequantize(gguf.quants.quantize(w, qt), qt).reshape(w.shape)))
        fmt[name] = q
    if getattr(qm.config, "tie_word_embeddings", False) and "lm_head.weight" not in fmt:
        fmt["lm_head.weight"] = fmt.get("model.embed_tokens.weight", qn)
    simulate_act_q8(qm, fmt)
    return qm


@torch.no_grad()
def quant_baselines(model, ref_rows: np.ndarray) -> dict:
    """How much the oracle itself degrades when every linear weight is rounded with llama.cpp's reference
    Q8_0 / Q4_0 quantisers. On-load conversion tolerances in the runner are calibrated against this."""
    if gguf_export is None:
        return {}
    import gguf
    out = {}
    for qn in ("q8_0", "q4_0"):
        qt = gguf_export.QTYPES[qn]
        qm = copy.deepcopy(model)
        for name, p in qm.named_parameters():
            if p.dim() == 2 and p.shape[1] % 32 == 0 and "norm" not in name:
                w = p.detach().numpy().astype(np.float32)
                p.copy_(torch.from_numpy(gguf.quants.dequantize(gguf.quants.quantize(w, qt), qt).reshape(w.shape)))
        ids = torch.tensor([PROMPT], dtype=torch.long)
        full = qm(ids).logits[0].float()
        rows = np.stack([full[n - 1].numpy() for n in PREFIX_LENS])
        cos = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(ref_rows, rows)]
        agree = [int(np.argmax(a) == np.argmax(b)) for a, b in zip(ref_rows, rows)]
        out[qn] = {"min_cos": round(min(cos), 5), "mean_cos": round(float(np.mean(cos)), 5),
                   "argmax_rate": round(float(np.mean(agree)), 3)}
    return out


def write_tokenizer_stub(hf_dir: Path, family: Family) -> None:
    """A byte-level BPE tokenizer.json with exactly VOCAB entries (needed by the GGUF converter)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    vocab = {}
    bl = pre_tokenizers.ByteLevel.alphabet()
    for i, ch in enumerate(sorted(bl)):
        vocab[ch] = i
    nxt = len(vocab)
    specials = ["<|endoftext|>", "<|bos|>"]
    while nxt < VOCAB - len(specials):
        vocab[f"tok{nxt}"] = nxt
        nxt += 1
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(specials)
    tok.save(str(hf_dir / "tokenizer.json"))
    (hf_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|bos|>", "eos_token": "<|endoftext|>",
        "model_max_length": 4096}))


def add_llamacpp_metadata_variants(model_type: str, fdir: Path, meta: dict) -> None:
    """For families where llama.cpp's converter omits keys our exporter writes, add "<fmt>_llamacpp" GGUFs
    without those keys; they must give the same logits (same reference files)."""
    # The metadata tables use the GGUF architecture name.
    arch = getattr(gguf_export, "ARCH", {}).get(model_type, model_type)
    drop = getattr(gguf_export, "LLAMACPP_ABSENT_KEYS", {}).get(arch)
    if not drop:
        return
    for qn in [q for q in list(meta["gguf"]) if q in ("q8_0", "mix_iq3_xxs") and "file" in meta["gguf"][q]]:
        info = dict(meta["gguf"][qn])
        dst = f"model-{qn}_llamacpp.gguf"
        gguf_export.write_without_keys(fdir / info["file"], fdir / dst, drop,
                                       getattr(gguf_export, "LLAMACPP_SAMPLING_KEYS", {}).get(arch))
        info["file"] = dst
        meta["gguf"][f"{qn}_llamacpp"] = info


def build_family(fam: Family, out_root: Path, gguf_types: List[str]) -> dict:
    torch.manual_seed(1234)
    model = fam.make().float()
    round_to_bf16_(model)
    fdir = out_root / fam.name
    if fdir.exists():
        shutil.rmtree(fdir)
    hf_dir = fdir / "hf"
    hf_dir.mkdir(parents=True)
    # Save from a copy: casting the live model would also round non-persistent buffers (RoPE inv_freq) to BF16.
    copy.deepcopy(model).to(torch.bfloat16).save_pretrained(hf_dir, safe_serialization=True)
    write_tokenizer_stub(hf_dir, fam)

    rows, greedy_prompt, greedy, margins = oracle(model, PROMPT)
    rows.tofile(fdir / "ref_logits.bin")
    meta = {
        "family": fam.name,
        "model_type": fam.model_type,
        "tags": fam.tags,
        "note": fam.note,
        "vocab": VOCAB,
        "prompt": PROMPT,
        "prefix_lens": PREFIX_LENS,
        "greedy_prompt": greedy_prompt,
        "greedy": greedy,
        "greedy_margins": [round(m, 5) for m in margins],
        "transformers": transformers.__version__,
        "quant_baseline": quant_baselines(model, rows),
        "gguf": {},
        "onload": {},
    }
    if gguf_export is not None:
        for qn in ("q8_0", "q4_0"):
            qrows, _, qg, qm_ = oracle(onload_oracle(model, fam.model_type, qn), PROMPT, fixed_greedy_prompt=greedy_prompt)
            qrows.tofile(fdir / f"ref_logits-onload_{qn}.bin")
            meta["onload"][qn] = {"logits": f"ref_logits-onload_{qn}.bin", "greedy": qg,
                                  "greedy_margins": [round(m, 5) for m in qm_]}
    if gguf_types and fam.gguf and gguf_export is not None and gguf_export.supported(fam.model_type):
        tokens = json.loads((hf_dir / "tokenizer.json").read_text())
        vocab_tokens = [""] * VOCAB
        for t, i in tokens["model"]["vocab"].items():
            vocab_tokens[i] = t
        for at in tokens.get("added_tokens", []):
            vocab_tokens[at["id"]] = at["content"]
        full = fam.name in FULL_FORMAT_FAMILIES or os.environ.get("DREX_FIXTURE_ALL_FORMATS") == "1"
        types = gguf_types if full else [t for t in gguf_types if t in REDUCED_FORMATS]
        for qn in types:
            try:
                deq, used = gguf_export.export(model, model.config, fam.model_type, fdir / f"model-{qn}.gguf", qn, vocab_tokens)
                qmodel = fam.make().float()
                missing, unexpected = qmodel.load_state_dict(deq, strict=False)
                missing = [m for m in missing if not (m == "lm_head.weight" and model.config.tie_word_embeddings)]
                if missing or unexpected:
                    raise RuntimeError(f"state mismatch missing={missing[:3]} unexpected={unexpected[:3]}")
                if model.config.tie_word_embeddings:
                    qmodel.tie_weights()
                    used.setdefault("lm_head.weight", used.get("model.embed_tokens.weight", qn))
                simulate_act_q8(qmodel, used)
                qrows, _, qgreedy, qmargins = oracle(qmodel, PROMPT, fixed_greedy_prompt=greedy_prompt)
                qrows.tofile(fdir / f"ref_logits-{qn}.bin")
                meta["gguf"][qn] = {"file": f"model-{qn}.gguf", "logits": f"ref_logits-{qn}.bin", "greedy": qgreedy,
                                    "greedy_margins": [round(m, 5) for m in qmargins],
                                    "noise_floor_cos": round(noise_floor_cos(qmodel, PROMPT, qrows), 5)}
            except Exception as exc:  # record and continue with the remaining formats
                meta["gguf"][qn] = {"error": f"{type(exc).__name__}: {exc}"}
        add_llamacpp_metadata_variants(fam.model_type, fdir, meta)
    (fdir / "ref.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "models")
    ap.add_argument("--families", default="all", help="comma-separated subset of: " + ",".join(FAMILIES))
    ap.add_argument("--gguf-types", default=",".join(ALL_FORMATS),
                    help="GGUF formats to export ('' disables GGUF); reduced set for non-matrix families")
    args = ap.parse_args()

    names = list(FAMILIES) if args.families == "all" else [n.strip() for n in args.families.split(",") if n.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    index = {}
    for n in names:
        fam = FAMILIES[n]
        try:
            meta = build_family(fam, args.out, [t for t in args.gguf_types.split(",") if t])
            index[n] = {"ok": True, "gguf": meta["gguf"]}
            gs = {k: ("ok" if "file" in v else v["error"][:60]) for k, v in meta["gguf"].items()}
            print(f"[ok]   {n:12s} ({fam.model_type}) gguf={gs}")
        except Exception as exc:  # keep building the remaining families
            index[n] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"[FAIL] {n:12s} {type(exc).__name__}: {exc}")
    (args.out / "index.json").write_text(json.dumps(index, indent=2))
    return 0 if all(v["ok"] for v in index.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

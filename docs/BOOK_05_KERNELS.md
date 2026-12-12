# Book 5: Kernels — GEMM, GEMV, Pack-B, VNNI & Transformer Ops

This book documents `include/drex/core/gemm.hpp`, `microkernels.hpp`, `pack_b.hpp`, `quant_weights.hpp`, `simd_ops.hpp`, and `amx_kernels.hpp`.

---

## 1. GEMM & GEMV Dispatch (`gemm.hpp` & `quant_weights.hpp`)

- **`drex::ops::linear_bf16_out(...)`:** Unpacked `bf16` linear projection.
- **`drex::ops::linear_quant_bf16_out(...)`:** Unified entry point for `QuantLinearWeight`:
  - Dispatches `M == 1` to the **GEMV** path (`optimal_gemv_threads`, `gemv_nr` row unrolling).
  - Dispatches `M > 1` to the **3-level cache-blocked GEMM** path (`MC × KC` in L2, `NC × KC` in L3, `MR × NR` register tile).

---

## 2. Pack-B & VNNI-2 / VNNI-4 (`pack_b.hpp`)

`convert_and_pack_weight(src, target_fmt, pack_b, arena, pool, nr)` reorders weight matrices `[N, K]` into `NR`-wide contiguous panels:
- **Why:** Eliminates stride jumps across `NR` rows during the `K`-loop, turning `NR` scattered streams into 1 sequential stream for the hardware prefetcher.
- **`BF16_VNNI2`:** Pairs adjacent `bf16` elements along `K` for `vdpbf16ps` (AVX-512 BF16) and `vbfmmlaq_f32` (ARM64 BF16).
- **`Q8_VNNI4`:** Packs 4 `int8` elements along `K` for `vpdpbusd` (AVX-VNNI / AVX-512 VNNI), `vdotq_s32` (ARM64 DotProd), and `vmmlaq_s32` (ARM64 I8MM).

---

## 3. Microkernels (`microkernels.hpp` & `amx_kernels.hpp`)

- `gemm_nt_micro_f32_bf16<MR, NR, UNROLL>`: Accumulates an `MR × NR` `f32` tile in SIMD registers (`zmm` on AVX-512, `ymm` on AVX2, `float32x4_t` on NEON, `svfloat32_t` on SVE/SVE2) with software prefetching (`PREFETCH_BYTES`).
- `amx_kernels.hpp`: Uses Intel AMX 2D tile registers (`_tile_loadd`, `_tile_dpbf16ps`, `_tile_dpbssd`, `_tile_stored`) for $16 \times 16$ / $16 \times 32$ matrix tiles.

---

## 4. Elementwise & Attention Kernels (`simd_ops.hpp` & `components/`)

- `rms_norm.hpp`: Vectorized `f32` sum-of-squares + `rsqrt` + `bf16` weight scaling.
- `rope.hpp`: Applies rotary `cos`/`sin` pairs to `Q` and `K` heads.
- `swiglu_ffn.hpp`: Computes `silu(gate) * up` using vectorized `expf` approximation.
- `gqa_attention.hpp`: Flash-style online softmax over `KVCache` `[batch, layer, kv_head, seq, head_dim]` without materializing `[seq, seq]`.

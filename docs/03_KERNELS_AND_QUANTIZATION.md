# 3. Kernels, SIMD, Packing and Quantization

This is the "performance heart" of the repo. Files: `core/microkernels.hpp`, `core/gemm.hpp`, `core/pack_b.hpp`, `core/quant_weights.hpp`, `core/amx_kernels.hpp`, `core/simd_ops.hpp`, `core/kernels.hpp`.

## 3.1 What a microkernel is

A **microkernel** is the tiniest, hottest loop: it computes a small block of the output, e.g. `MR x NR = 4 x 4` outputs, entirely in CPU registers.

```
for k in 0..K step (SIMD width * K_UNROLL):
    load a few activation values (MR rows)
    load a few weight values (NR rows)
    acc[m][n] += a[m] * w[n]        // fused multiply-add on whole SIMD vectors
horizontal-sum each accumulator -> write C[m][n]
```
Why small tiles? A CPU has ~16–32 vector registers. Bigger tiles reuse each loaded value more (less memory traffic) until registers run out and the compiler "spills" to the stack, which is slow. The probe (doc 04) tries `4x3, 4x4, 6x4, 4x6` and picks the winner per machine.

### Template parameters
`gemm_nt_micro_f32_bf16<MR, NR, K_UNROLL, PREFETCH_BYTES>` and `gemv_nt_micro_f32_bf16<NR, K_UNROLL>` in `microkernels.hpp`:
* `MR`,`NR` — register tile.
* `K_UNROLL` — how many K-steps per loop iteration (hides latency of FMA chains). Probe picks 1/2/4.
* `PREFETCH_BYTES` — software prefetch distance: `prefetch_t0(w + k + prefetch_elems)` tells the CPU to pull future weight lines into L1 early.

Each microkernel has **one implementation per ISA**, selected at compile time:

```cpp
#if defined(__AVX512F__)        // 512-bit, 16 floats/vector
#elif defined(__AVX2__)         // 256-bit, 8 floats
#elif defined(__ARM_FEATURE_SVE) // length-agnostic ARM vectors
#elif defined(__ARM_NEON) || defined(__aarch64__) // 128-bit, 4 floats
#else  // portable scalar fallback
#endif
```
Important: the **order of `#elif` matters**. SVE is checked before NEON; if you compile with `-march=armv9-a+sve2`, the SVE branch wins. The shipped Android app is built with NEON `-march=armv8.6-a+dotprod+i8mm+bf16` (Snapdragon 8 Elite has no SVE2).

### BF16 widening
Weights are bf16 but FMAs run in f32: `simd::widen_bf16_8/16/4(ptr)` converts bf16 -> f32 by shifting the 16 bits into the upper half of a 32-bit lane (`<< 16`). With `AVX512BF16` or ARM `bf16`, native dot instructions (`_mm512_dpbf16_ps`, `vbfdotq_f32`, `svbfdot`) process pairs directly.

## 3.2 GEMM vs GEMV driver code (`gemm.hpp`)

`ops::linear_bf16_out(C, A, W, bias, planner, pool)` and variants:
1. Ask `planner.plan_gemm(M,N,K)` for tile sizes `(mc,nc,kc,mr,nr)`, thread count and grain.
2. Split the `N` dimension (output columns) across threads with `pool.parallel_for`.
3. Each thread loops over cache blocks: `for m0 in M step MC: for k0 in K step KC: dispatch_gemm_nt_tile(...)` (this is BLIS-style cache blocking; the `A` block lives in L2, `W` panel streams).
4. For `M == 1` it dispatches to the **GEMV** path (`plan_gemv_bytes`): split rows across threads in groups of `NR` and run `gemv_nt_micro_f32_bf16<NR>`.

`dispatch_gemm_nt_tile` chooses MR in {6,4,2,1} and NR in {6,4,3,1}, running full tiles first then edge cases (this guarantees correct results for any M, N).

Fused ops reduce memory passes:
* `fused_gate_up_swiglu_*` — computes gate and up projections together and applies `silu(g)*u` immediately.
* `fused_qkv_quant_bf16_out` — one parallel region for Q, K and V (saves 2 thread barriers per layer).
* `fused_residual_rms_norm_*` — residual add + norm in one pass.
* `linear_argmax_*` — LM head + argmax without materialising 151k logits.

## 3.3 Pack-B (weight re-layout)

HF weights are `W[N][K]` row-major. A GEMV that processes `NR` output rows at once reads `NR` separate streams (one per row), which can thrash hardware prefetchers/TLB. **Pack-B** stores weights in panels so the `NR` rows are interleaved:

```
Linear Pack-B (BF16_PACKED/F32_PACKED):  panel p holds [K][NR]:  b_panel[k*NR + r]
VNNI-2 (BF16_VNNI2): [panel][K/2][NR][2]  -> pairs of K per lane (matches bf16 dot instructions)
VNNI-4 (Q8_VNNI4):   per 32-K block: float scales[NR] + uint8 qs[8][NR][4]  (weights stored +128 as unsigned)
```
Benefits: one sequential stream per panel, a single wide load feeds a dot-product instruction across all NR lanes with no horizontal reduction. Packing costs time/RAM at load; whether it helps is **measured by the probe** (`pack_b`, `pack_vnni` flags) because it depends on the CPU.

`Q8_VNNI4` signedness trick: x86 `dpbusd` multiplies *unsigned* by *signed*, so int8 weights are shifted by +128 into u8 and the activation block stores `d_sum128` to subtract the offset exactly. ARM `vusdotq` does the same; ARM plain `vdotq` instead XORs 0x80 back to signed (`xor80`).

## 3.4 Quantized weights (`quant_weights.hpp`)

### `QuantLinearWeight`
A tiny descriptor: `{format, ptr, rows, cols, pack_nr, tensor_scale, row_scales}`. Factories: `from_bf16`, `from_safetensors`, `from_gguf`, `from_q8_vnni4`. Helper `is_pure_bf16()` lets code take the fast BF16 path; `row_bytes()` feeds the planner.

### `WeightFormat` enum
`BF16, F16, F32, INT8/FP8 (+scales), GGUF_Q8_0, GGUF_Q4_0, GGUF_Q5_0, GGUF_Q4_K, GGUF_Q5_K, GGUF_Q6_K, BF16_PACKED, F32_PACKED, BF16_VNNI2, Q8_VNNI4, Empty`.

### Block layouts (bytes)
| Format | Block | Layout |
|---|---|---|
| Q8_0 | 32 weights = **34 B** | `fp16 d` + `int8 qs[32]` |
| Q4_0 | 32 weights = **18 B** | `fp16 d` + `uint8 qs[16]` (low nibble = elems 0–15, high = 16–31, values biased by 8) |
| Q5_0 | 32 weights = **22 B** | `fp16 d` (2B) + `uint32 qh` (4B, 5th bit) + `uint8 qs[16]` (4-bit nibbles, offset `-16`) |
| Q4_K | 256 weights = **144 B** | `fp16 d, fp16 dmin, 12B packed 6-bit scales/mins, 128B nibbles` |
| Q5_K | 256 = **176 B** | adds 32 B of high bits |
| Q6_K | 256 = **210 B** | 128B low nibbles + 64B high 2-bits + 16 int8 scales + fp16 d |

Q4_K scale/min unpacking is `detail::unpack_q4k_scale_min` (6-bit values squeezed into 12 bytes).

### `convert_and_pack_weight(src, target_fmt, pack_b, arena, pool, requested_nr)`
The universal load-time converter:
1. If the source already is the requested format and no packing requested: return the mmap view (zero-copy).
2. `GGUF Q8_0 -> Q8_VNNI4`: direct repack with no dequantization.
3. Dense (`BF16/F16/F32`) -> `Q8_0`/`Q4_0` quantization in parallel (`amax/127` or `amax/7.5` scale per 32 block), then optionally pack.
4. Dense -> `BF16_PACKED`, `BF16_VNNI2`, `F32_PACKED` via `pack::*`.
5. Result buffers live in an **arena** (vector of buffers owned by the model) so pointers stay valid.

### Activation quantization (`vnni::quantize_row_act_q8`)
For int8 dot kernels the activation row is quantized per 32 block: `d = amax/127`, `qs = round(x/d)`, plus `d_sum8 = d*8*Σqs` (Q4_0 zero-point correction) and `d_sum128 = d*128*Σqs` (VNNI +128 offset correction).

### Dispatch inside the ops
`ops::detail::compute_quant_rows_bf16` / `compute_quant_m_by_4_f32` / `dot_f32_quant_row` switch on `W.format`. Per-format kernels exist as: AVX-512 (`gemm_q8_0_mr_nr4`, `gemm_q4_0_mr_nr4`, Q4_K/Q6_K block), **AVX2 / AVX-VNNI** (`dpbusd256_u8s8` 4-row + 1-row kernels: `dot4_q4_0_act_q8`, `dot4_q8_0_act_q8`, `dot4_q5_0_act_q8`, `dot4_q4_k_act_q8`, `dot4_q6_k_act_q8` plus `dot1_*` tails), NEON (`dot4_q4_0_act_q8`, `dot4_q8_0_act_q8` using `vdotq`/`vusdotq`), and scalar fallbacks. On NVIDIA CUDA GPUs (`cuda_backend.cpp`), prefill (`M >= 8`) dispatches Tensor Core `mma.sync.aligned.m16n8k16` kernels (`drex_tc_gemm_{bf16,q8_0,q4_0,q5_0,q4_k,q6_k}`) while decode (`M <= 4`) dispatches `drex_quantize_x_q8_1` + coalesced `dp4a` GEMV kernels (`drex_gemv_{q8_0,q4_0,q5_0,q4_k,q6_k}_dp4a`). K-quants without a vectorized path (e.g., `Q5_K` on CPU) fall back to the scalar/AVX2 reference path.

> **Rule:** *every* format must have a scalar reference path. Fast paths are tested against it (and FP64 / CPU reference) in `tests/test_drex_v3.cpp` and `tests/test_drex_v4_hetero.cpp`.

## 3.5 Other kernels (`kernels.hpp`)

* `rms_norm_row_bf16`, `fused_residual_rms_norm_row_bf16` — compute mean-square in f32, scale, round to bf16.
* RoPE application, GELU (`simd` fast approx), SiLU via `simd::fast_exp_*`.
* `flash_gqa_bf16` — attention for a block of queries against the KV cache using **online softmax**: process K/V in blocks of size `plan.kc` (≈ `l1d/512`, 32–128), keep running max/sum so the full `seq x seq` score matrix is never stored. GQA: each KV head serves `num_heads/num_kv_heads` query heads.

## 3.6 Intel AMX (`amx_kernels.hpp`)
AMX = tile matrix instructions (`_tile_dpbf16ps`, `_tile_dpbsud`) on Sapphire Rapids+. Requires OS permission (XSAVE tile state): checked via `GetEnabledXStateFeatures` (Windows) / `arch_prctl` (Linux). If unavailable, code falls back to AVX-512.

## 3.7 Numerical correctness policy
* Accumulate in f32 (or int32 for int8) always; round to bf16 only on store.
* Kernels are validated against scalar/FP64 references; batched vs unbatched results are compared **bit-exact** (`max_diff = 0`).
* `-ffast-math` is on for speed. It may reorder floating-point adds; don't rely on bitwise reproducibility between different ISAs.

## 3.8 Performance pitfalls checklist
1. Did you add a new `#if` branch *before* an existing one that now shadows it? (SVE before NEON!)
2. Arrays of SVE vectors, or `std::vector<svfloat32_t>` -> won't compile.
3. Unaligned `_mm512_load` -> use `loadu` or ensure 64B alignment.
4. Remainder loops: always handle `K % vector_width != 0` and `N % NR != 0`.
5. Tail blocks for quantized rows: `K` must be a multiple of the block size (32 / 256); otherwise convert/fallback (`if ((K % 32) != 0) return src;`).
6. Thread safety of scratch: scratch buffers are `thread_local` (`tls_a_scratch`, `tls_c_scratch`, `tls_act_q8_scratch`).

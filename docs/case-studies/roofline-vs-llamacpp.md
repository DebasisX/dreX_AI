# Case study: end-to-end Roofline Optimization & Apples-to-Apples Benchmark vs. `llama.cpp`

> **Scope:** Engineering case study on an Intel Tiger Lake AVX-512 VNNI laptop (`i7-1165G7` + Intel Iris Xe iGPU), from the first CPU baseline (`pp512 = 579 tok/s` on Qwen2.5-0.5B Q4_0, behind `llama.cpp` CPU) to the current results (`pp512 = 1,705 tok/s`, `tg128 = 99.6 tok/s`). With `--hw all`, `dreX_AI` is ahead of both `llama.cpp` CPU and Vulkan on the mean in all 15 workloads on each of three models, using strategies it found by its own measurements. CPU-only mode is still behind `llama.cpp` CPU on long Qwen prompts and most F16 workloads; the results section lists them.

---

## Reference Machine Hardware & Theoretical Silicon Roofline

Every optimization in DREX starts from live measurements collected by `scripts\build\profile.bat` (`drex_probe` → `drex_hw_profile.json` + `drex_compiled_config.hpp`):

| Hardware Dimension | Measured Value (`drex_hw_profile.json`) | Architectural Implication |
|---|---|---|
| **CPU Silicon** | 11th Gen Intel Core i7-1165G7 @ 2.80 GHz (Tiger Lake / Willow Cove) | 4 physical P-cores / 8 logical threads, 15W–28W PL1/PL2 laptop envelope |
| **Active ISA** | `avx512_vnni` (Auto-ISA via `icx` `/QxHost`) | Native 512-bit `vpdpbusd` (`128 INT8 ops/cycle/core` on Port 0) |
| **Cache Hierarchy** | **L1d**: 48 KB/core · **L2**: 1.25 MB/core · **L3**: 12 MB shared | `b_panel` must stay `< 48 KB` for L1d residency; `a_q8` tile must fit in `< 1.25 MB` L2 |
| **Host DRAM Bandwidth** | `38–42 GB/s` sustained cold RAM | Sets the `M = 1` decode ceiling (`~90 tok/s` on 0.5B Q4_0) |
| **VNNI-4 Peak Compute** | `~1,084–1,228 GOPS` measured (`~1,536 GOPS` raw clock issue peak at 4×3.0 GHz) | Sets the prefill ceiling (`~1,150–1,350 tok/s` on 0.5B Q4_0) |
| **Integrated GPU** | Intel Iris Xe Graphics (96 EUs, 1300 MHz, UMA zero-copy) | OpenCL FP16 `~264–292 GF/s`, raw Q4_0 `~153–168 GOPS`, BW `~21–23 GB/s` (shared DRAM) |
| **Discovered Backends** | 4 GPU drivers (`opencl`, `vulkan`, `directml`, `openvino`) | `gpu_backend_tier()` ranks native `opencl` above `openvino`/`directml` wrappers |

### Roofline Math for `Qwen2.5-0.5B-Instruct` (`qwen2.5-0.5b-q4_0.gguf`)
- Architecture: 24 layers, `H = 896`, `FFN = 4864`, `num_heads = 14`, `num_kv_heads = 2`, `head_dim = 64`, `vocab = 151,936`.
- Non-embedding weights: `357.8M` params → **`0.716 GFLOPs/token`** in prefill, **`~201 MB`** raw `Q4_0` (plus `~76 MB` `lm_head` = `~277 MB` read per `M = 1` decode token).
- **Decode Roofline (`M = 1`)**: `41 GB/s / 0.277 GB` ≈ `148 tok/s` theoretical; realistic ceiling after Q4_0 dequant + attention + norms ≈ **`85–95 tok/s`**.
- **Prefill Roofline (`M = 64..512`)**:
  - At `1,000 GOPS`: `1,000 / 0.716 ≈ 1,397 tok/s` pure matmul ceiling.
  - Including `M = 512` O(M²) causal GQA attention (~`11.3 GFLOPs`), RoPE, RMSNorm, and cold 24-layer DRAM streaming: realistic full-model ceiling ≈ **`1,050–1,200 tok/s`**.

---

## Starting Default Baseline & Diagnosed Bottlenecks

Before this optimization pass, `dreX_AI` (`dtype=auto`, `--hw all`) showed three severe gaps vs. `llama.cpp` (`b13333`):

| Baseline Issue | Symptom Observed | Root Cause |
|---|---|---|
| **1. OpenVINO iGPU Hang & `kernel.errors.txt`** | `scripts\run\chat.bat` hung on first prompt and generated Intel IGC vISA dump `kernel.errors.txt` | `OpenVinoBackend` hardcoded `is_uma = false` on Intel Iris Xe iGPU, tricking the discrete-GPU preference into picking OpenVINO GPU over native OpenCL. |
| **2. Slow GPU Q4_0 Path** | `--hw gpu` decode was `6.7 tok/s`, prefill `35.5 GOPS` | OpenCL fell back to scalar `Q4_0` dot loops without shared-memory tiling or coalesced subgroup GEMV. |
| **3. Long-Context CPU Prefill Collapse (`pp64 = 719` → `pp512 = 579 tok/s`)** | `dreX_AI` achieved only **~415 GOPS (~40% of roofline)** while `llama.cpp` CPU scaled up to `1,154 tok/s` | Six compounding bottlenecks in the CPU prefill path (detailed below). |

### The Six CPU Prefill Bottlenecks Found by Profiling
1. **`pack_nr` Half-Width Bug (`dispatcher.hpp` / `drex/execution/runtime.cpp`)**: `get_or_pack_cpu_shard()` forwarded `hw.gemv_nr` (`4` or `8`), causing `convert_and_pack_weight` to pack `Q4_VNNI4` with **`NR = 8` (256-bit AVX2 half-width!)** instead of **`NR = 16` (full 512-bit AVX-512)**.
2. **Fused QKV & Fused Gate+Up+SwiGLU Disabled (`drex/execution/runtime.cpp`, `gqa_attention.hpp`, `swiglu_ffn.hpp`)**: Wiring `hetero_fn` unconditionally forced `GqaAttention` into 3 separate linear ops (3 barriers + 3× activation prep) and `SwigluFfn` into 2 separate linear ops + a scalar `silu_mul_block` pass over a `10 MB` intermediate buffer.
3. **Only `MR = 4` Register Blocking + Double-FMA Dequant (`pack_b.hpp`)**: `gemm_q4_vnni4_panel<16>` used only `12/32` ZMM registers (`MR = 4`), spending ~33% of cycles unpacking 4-bit nibbles, and executed two 512-bit FMAs + a `mins[16]` load per block even for symmetric `GGUF_Q4_0` weights (`min == -8 * scale`).
4. **Serial `BF16 → FP32 → ActBlockQ8` Quantization (`quant_weights.hpp`)**: On every linear op, 1 core serially expanded `A[M, K]` into a `10 MB` FP32 `a_wide` staging buffer and ran AVX2 quantization while 3 P-cores sat idle.
5. **Multi-Pass DRAM Weight Thrashing at `M = 512` (`quant_weights.hpp`)**: Without L1d K-tiling (`W_down` panel = `58.4 KB > 48 KB` L1d) and with an outer-`M` / inner-`N` loop order, cold 24-layer weights (`268 MB`) were re-read from L3/DRAM 5–9 times per prefill.
6. **1-Query-at-a-Time Flash-GQA Prefill (`kernels.hpp`)**: `flash_gqa_bf16` reloaded and unpacked `K[t]` and `V[t]` from BF16 independently for every `(head, query)` pair (`7 × 512 = 3,584` passes per KV head per layer).

---

## Step-by-Step Engineering Breakthroughs

Every change below is **100% profile-guided and dynamic** (zero model-specific hardcoding):

### A. Backend Tiering & OpenCL Q4_0 Kernels
- **[`drex/hal/device.hpp`](../../drex/hal/device.hpp)**: Added `gpu_backend_tier(const AcceleratorCaps&)` ranking native resident backends (`CUDA > ROCm > discrete native > integrated UMA native > OpenVINO/DirectML wrappers`) across all 5 GPU selection sites (`hetero_planner.hpp`, `autotuner.hpp`, `drex/profiler/hw_profile.cpp`, `drex/execution/runtime.cpp`, `qwen_image.cpp`).
- **[`drex/kernels/npu/openvino/openvino_backend.cpp`](../../drex/kernels/npu/openvino/openvino_backend.cpp)**: Queried OpenVINO `DEVICE_TYPE` / `FULL_DEVICE_NAME` so Intel iGPUs accurately report `is_uma = true` and `MemoryDomain::UnifiedZeroCopy`, eliminating the hang and `kernel.errors.txt`.
- **[`drex/kernels/gpu/opencl/opencl_backend.cpp`](../../drex/kernels/gpu/opencl/opencl_backend.cpp)**: Added `drex_gemm_q4_0_tiled` (`16×16×32` `__local` tile) and coalesced 4-row × 16-lane `drex_gemv_q4_0_wg` (OpenCL raw Q4 GEMM jumped `35.5 → 153.1 GOPS`; GPU decode `6.7 → 32.8 tok/s`).

### B. `MR = 12` AVX-512 VNNI-4 Microkernels + Exact INT32 Zero-Point Cancellation + L1d K-Tiling
- **[`drex/kernels/cpu/pack_b.hpp`](../../drex/kernels/cpu/pack_b.hpp)**:
  - Placed `std::int32_t sum8` (`8 * isum`) and `std::int32_t sum128` (`128 * isum`) inside the existing 20-byte tail padding of `alignas(64) VnniActBlockQ8` (keeps `sizeof == 64 B`, zero extra memory).
  - Upgraded `gemm_q4_vnni4_panel<16>` and `gemm_q8_vnni4_panel<16>` from `MR = 4` → **`MR = 12` + `MR = 8`** (`28/32` ZMM registers, zero spills) with direct `_mm512_storeu_ps` output (eliminating stack bounce).
  - Added compile-time `SYM_Q4_0 = true` specialization (tagged on `QuantLinearWeight` when packed from `GGUF_Q4_0`): cancels `-8 * isum` in exact INT32 (`_mm512_sub_epi32`) before FP32 conversion, skipping `mins[16]` loads entirely and cutting FP512 dequant FMAs in half.
  - Added L1d-resident **`KB = 64` block K-tiling** (`24.5 KB` of `b_panel` in `48 KB` L1d) for wide-`K` matrices (`nb > 80`, e.g., `W_down` `K = 4864`), eliminating L1d weight evictions across `MR = 12` sweeps.

### C. Direct Parallel AVX-512 `BF16 → ActBlockQ8` & Outer-`N` / Inner-`M` Single-Pass DRAM Streaming
- **[`drex/kernels/cpu/quant_weights.hpp`](../../drex/kernels/cpu/quant_weights.hpp)**:
  - Added `vnni::quantize_bf16_row_act_q8` (AVX-512 `_mm512_cvtsepi32_epi8` + AVX2 fallback) and `vnni::quantize_bf16_act_q8_parallel` across `ThreadPool`.
  - Skipped allocating/writing `a_wide` completely whenever all weights satisfy `format_only_needs_act_q8` (`Q4_VNNI4`, `Q8_VNNI4`, and unpacked `GGUF_Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` on AVX2/AVX-512/NEON) — speeding up both prefill and `M = 1` decode (`tg128`).
  - Added profile-guided `pick_vnni_mc_tile(M, K, hw.l2_bytes)` (since profile schema v6 the probed per-dtype `gemm_mc` / `gemm_kb_blocks` override this heuristic, and the L1d K-tile is `kb_blocks` instead of the fixed `KB = 48 / 64`) (multiples of 12 on AVX-512, keeping `a_q8` strictly L2-resident) with **outer-`N` / inner-`M`** loop order and 64-byte full-cache-line column steps (`panel_step = 32` BF16s), so every cold weight panel is streamed from DRAM **exactly once** while `c_tile` / `gu_buf` stays `8–16 KB` inside L1d.

### D. Restored Fused QKV, Fused SwiGLU, Full `NR = 16` Packing, & Zero-Bounce `LmHead`
- **[`drex/execution/dispatcher.hpp`](../../drex/execution/dispatcher.hpp)**: Fixed `get_or_pack_cpu_shard()` to always pass `req_nr = 0` for `Q4_VNNI4` / `Q8_VNNI4` so AVX-512 always packs at native `NR = 16`.
- **[`drex/planner/planner.hpp`](../../drex/planner/planner.hpp)**, **[`drex/execution/runtime.cpp`](../../drex/execution/runtime.cpp)**, **[`drex/models/layers/gqa_attention.hpp`](../../drex/models/layers/gqa_attention.hpp)**, **[`drex/models/layers/swiglu_ffn.hpp`](../../drex/models/layers/swiglu_ffn.hpp)**, **[`drex/models/layers/lm_head.hpp`](../../drex/models/layers/lm_head.hpp)**:
  - Added `CpuVnniResolveFn` (dynamic `Q4_VNNI4` for `M >= 4` prefill, raw `GGUF_Q4_0` for `M < 4` decode, `Q8_VNNI4` for `Q8_0`) and `PreferFusedCpuFn` (queries `HeterogeneousPlanner::plan_linear` so whenever GPU/NPU does not participate in an op, fused CPU QKV, fused Gate+Up+SwiGLU, and direct FP32/argmax `LmHead` execute with zero indirection — while still automatically dispatching to GPU/NPU whenever `drex_probe` says the accelerator is faster).

### E. Multi-Head GQA L1d KV Tile Reuse + 4-Way Transpose Reduction
- **[`drex/kernels/cpu/kernels.hpp`](../../drex/kernels/cpu/kernels.hpp)**: Added an AVX-512 4-query × GQA-group blocked fast path (`kAvxTileBc = 64`) in `flash_gqa_bf16` that unpacks each `K`/`V` BF16 tile **once** into L1d (`16 KB`) for all `4 × kv_group` query vectors (`28×` fewer BF16 unpacks on Qwen2.5-0.5B) and replaces 4 serial horizontal reductions with a single 4×4 SSE/AVX transpose-sum.

### F. Jitter-Free Roofline Profiler & Interactive Chat Polish
- **[`drex/tuner/autotuner.hpp`](../../drex/tuner/autotuner.hpp)**: Added `Q4_VNNI4` to Stage 6 VNNI sweep and switched Stage 6 / Stage 8 timing to best-of-N (`q4_vnni4` moved from a jitter-corrupted `56.7 GOPS` to **`967.7–969.8 GOPS`, 108% of baseline VNNI roofline**).
- **[`tools/drex_cli.cpp`](../../tools/drex_cli.cpp)**:
  - Dynamic default reply length (runs until EOS or remaining `--max-seq`; capped only when `--max-tokens <N>` or `/max <N>` is explicitly set).
  - Excluded hidden dot-directories (`.cache/`, `.git/`, etc.) from `discover_local_models()`.
  - Defaulted interactive `--mode chat` to `repeat_penalty = 1.1` (matching `Qwen2.5-0.5B-Instruct/generation_config.json` and `llama-cli`, with `/rep <val>` to override; `--mode bench` stays at `1.0`).

---

## Measured Progression: From Baseline to Silicon Roofline

### Per-Op `M = 512` Micro-Profiler Breakdown (`Qwen2.5-0.5B` Q4_0)

| Operator (×24 layers, `M = 512`) | Stage 1 (`MR=8`, outer-`M`, 1-layer hot) | Stage 2 (`MR=12` + `sum8` + `KB=64`, 1-layer hot) | Stage 3 (24-layer **cold DRAM**, outer-`N` / inner-`M`) |
|---|---:|---:|---:|
| **Fused QKV (`896 → 1152`)** | `22.82 ms` (`1,111.8 GOPS`) | `19.62 ms` (`1,293.2 GOPS`) | `25.76 ms` (`984.7 GOPS`) |
| **RoPE + KV Scatter** | — | — | `2.25 ms` |
| **Flash-GQA (`M = 512`)** | `59.11 ms` | `51.59 ms` | `61.72 ms` |
| **Wo (`896 → 896`)** | `17.74 ms` (`1,112.4 GOPS`) | `15.18 ms` (`1,300.1 GOPS`) | `22.19 ms` (`889.3 GOPS`) |
| **Fused Gate+Up+SwiGLU (`896 → 2×4864`)** | `233.35 ms` (`918.0 GOPS`) | **`161.18 ms` (`1,329.0 GOPS`)** | **`201.00 ms` (`1,065.7 GOPS`)** |
| **Down (`4864 → 896`)** | `114.64 ms` (`934.3 GOPS`) | **`85.44 ms` (`1,253.5 GOPS`)** | `113.61 ms` (`942.7 GOPS`) |
| **2× Fused Residual + RMSNorm** | `1.98 ms` | `1.69 ms` | `4.70 ms` |
| **Total 24-Layer Time → Throughput** | `449.63 ms` (**1,138.7 tok/s**) | **`334.70 ms` (1,529.7 tok/s)** | **`431.23 ms` (1,187.3 tok/s)** |

### Result of the CPU Stage (Earlier Build)

This table shows what the CPU kernel work above achieved at the time, before the Vulkan prefill and the execution strategies. The current results are in the full sweep below.

Model: `Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-q4_0.gguf` · `llama.cpp` official `b13333` (`ggml-cpu-icelake.dll` + `ggml-vulkan.dll`) · greedy (`temp = 0.0`) · isolated `pp → tg → pg` order with 5s thermal cooldown.

| Metric | `dreX_AI` Baseline (`all`) | **After CPU stage (`all`)** | **After CPU stage (`cpu`)** | `llama.cpp` CPU (`-ngl 0 -t 4 -fa 0`) | `llama.cpp` Vulkan (`-ngl 99 -t 4 -fa 1`) | Speedup vs. `llama.cpp` CPU |
|---|---:|---:|---:|---:|---:|---:|
| **`pp64`** (tok/s) | 718.91 ± 16.02 | **1,087.71 ± 4.37** | **1,167.49 ± 7.70** | 463.80 ± 22.55 | 959.66 ± 1.33 | **2.35× (`all`) / 2.52× (`cpu`)** |
| **`pp512`** (tok/s) | 579.19 ± 3.13 | **1,024.13 ± 8.78** | **1,094.69 ± 9.72** | 803.63 ± 39.16 | 1,552.02 ± 12.53 | **1.27× (`all`) / 1.36× (`cpu`)** |
| **`tg128`** (tok/s) | 83.94 ± 0.34 | **89.70 ± 1.20** | **82.07 ± 12.22** | 52.73 ± 0.73 | 51.05 ± 0.52 | **1.70× (`all`)** (+76% vs. Vulkan) |
| **`pg64,128`** (tok/s) | 116.46 ± 0.61 | **112.63 ± 4.53** | **101.43 ± 1.46** | 71.84 ± 1.61 | 72.27 ± 0.53 | **1.57× (`all`)** (+56% vs. Vulkan) |
| **`pg512,128`** (tok/s) | 249.96 ± 0.62 | **266.00 ± 0.97** | **244.80 ± 2.12** | 173.82 ± 15.54 | 205.45 ± 2.75 | **1.53× (`all`)** (+29% vs. Vulkan) |

- **Result at this stage:** ahead of `llama.cpp` CPU in all 5 workloads (`+27%` to `+152%`) and of `llama.cpp` Vulkan in 4 of 5. `pp512` was still behind Vulkan, which the next section addresses.
- **Numerical & Model-Quality Parity:** Verified the CPU kernel suite (then `test_drex_core`, `25/25 PASS`) and the heterogeneous suite (then `test_drex_hetero`, all PASS), and side-by-side generation parity with `llama-completion.exe` on identical weights and prompts (confirming identical token sequences and factual limitations of 0.5B Q4_0 under both runtimes).

### Phase-Aware Vulkan `Q8_1` DP4A + Tiled FlashAttention-2 (Full Sweep)

To beat `llama.cpp` Vulkan on long-context prefill (`M >= 512..8192`) while preserving CPU decode leadership, DREX's Vulkan backend and Stage 8 autotuner were upgraded cleanly:

1. **Dynamic Activation `Q8_1` Pre-Quantization (`drex_quantize_q8_1.comp`):** Quantizes BF16 activations into 36-byte `Q8_1` blocks (`d`, `s`, `32 × int8`) once per shared hidden state (reused across `Q/K/V` and `Gate/Up` projections).
2. **`64×64×32` Bank-Conflict-Free DP4A GEMM (`drex_gemm_q4_0_dp4a.comp`):** Replaces float dequant/FMA GEMM with native `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`) and bank-conflict-free shared tiles (`Bs` strided `lx*2`, `lx*2+32`), hitting **`1,309.6 GOPS`** in Stage 8 GPU autotuning.
3. **Subgroup-Shuffle `Q8_1` DP4A GEMV (`drex_gemv_q4_0_q8_dp4a.comp`):** Uses `gl_SubgroupSize >= 16u` `subgroupShuffleXor` with zero shared-memory barriers on Intel Iris Xe SIMD32.
4. **Core GLSL 450 Tiled FlashAttention-2 Prefill (`drex_res_flash_gqa_prefill_f16.comp` + `drex_res_flash_gqa_prefill.comp`):** `BQ=64, BKV=32` tiled causal GQA prefill (`head_dim == 64` fast path + `16×16` fallback up to `head_dim <= 128`) using raw packed BF16x2 shared-memory tiles and FP32 accumulation (zero FP16 overflow, ~17.5 KB SLM).
5. **Profile-Guided Phase-Aware Routing (`Phase-Aware Hybrid`):** Stage 8 autotuning measures matched `2048×2048` prefill throughput on CPU (`1,138.4 GOPS`) vs. Vulkan (`1,309.6 GOPS`) + decode bandwidth, routing prefill to the Vulkan GPU and `M = 1` decode + KV generation to AVX-512 VNNI-4 CPU (`zero copy overhead`). Today the execution strategy makes this choice by measuring the loaded model ([tuner README](../../drex/tuner/README.md#how-a-strategy-wins)).

Current results (2026-12-19, `-t 4`, greedy, 3 timed runs per test; before every test of both engines a 5 s cooldown and 2 untimed warm-up runs; full report in [`qwen25_05b_q4_0.pdf`](../../benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/qwen25_05b_q4_0.pdf)):

| Metric (tok/s) | `dreX_AI` (`all`) | `dreX_AI` (`cpu`) | `dreX_AI` (`gpu`) | `llama.cpp` CPU (`-ngl 0`) | `llama.cpp` Vulkan (`-ngl 99`) | `all` vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|---|
| `pp128` | **1,600.88 ± 25.51** | 1,399.65 ± 14.50 | 1,593.71 ± 18.87 | 674.58 ± 17.54 | 1,075.29 ± 62.48 | 2.37× vs CPU / 1.49× vs Vulkan |
| `pp256` | **1,675.52 ± 7.73** | 1,314.14 ± 9.74 | 1,674.43 ± 23.54 | 1,113.73 ± 3.51 | 1,499.38 ± 15.31 | 1.50× vs CPU / 1.12× vs Vulkan |
| `pp512` | 1,704.61 ± 8.26 | 1,311.72 ± 4.63 | **1,710.41 ± 3.15** | 1,160.98 ± 8.25 | 1,518.63 ± 74.99 | 1.47× vs CPU / 1.12× vs Vulkan |
| `pp1024` | 1,561.99 ± 6.87 | 1,145.58 ± 10.38 | **1,565.08 ± 1.71** | 992.64 ± 6.84 | 1,435.08 ± 1.93 | 1.57× vs CPU / 1.09× vs Vulkan |
| `pp2048` | 1,343.24 ± 1.89 | 609.46 ± 14.49 | **1,344.38 ± 1.39** | 818.87 ± 40.82 | 1,148.55 ± 7.54 | 1.64× vs CPU / 1.17× vs Vulkan |
| `pp4096` | **1,045.57 ± 0.37** | 452.05 ± 10.73 | 1,044.14 ± 0.39 | 534.38 ± 5.07 | 742.82 ± 4.27 | 1.96× vs CPU / 1.41× vs Vulkan |
| `pp8192` | **665.70 ± 4.06** | 293.54 ± 5.73 | 664.24 ± 4.76 | 337.09 ± 0.82 | 513.02 ± 3.08 | 1.97× vs CPU / 1.30× vs Vulkan |
| `tg128` | **99.58 ± 5.11** | 93.43 ± 11.17 | 56.26 ± 0.65 | 71.88 ± 10.51 | 51.97 ± 0.23 | 1.39× vs CPU / 1.92× vs Vulkan |
| `pg128,128` | **172.08 ± 7.47** | 164.14 ± 4.18 | 105.81 ± 0.42 | 113.23 ± 14.96 | 98.98 ± 0.61 | 1.52× vs CPU / 1.74× vs Vulkan |
| `pg256,128` | **235.05 ± 8.44** | 226.33 ± 13.48 | 151.01 ± 0.54 | 151.50 ± 7.17 | 142.67 ± 0.86 | 1.55× vs CPU / 1.65× vs Vulkan |
| `pg512,128` | **354.08 ± 17.58** | 305.61 ± 5.19 | 230.17 ± 0.62 | 222.70 ± 1.34 | 221.38 ± 0.72 | 1.59× vs CPU / 1.60× vs Vulkan |
| `pg1024,128` | **495.01 ± 7.67** | 383.52 ± 17.77 | 340.09 ± 0.61 | 297.68 ± 13.60 | 343.68 ± 1.17 | 1.66× vs CPU / 1.44× vs Vulkan |
| `pg2048,128` | **604.68 ± 5.22** | 429.15 ± 2.22 | 463.30 ± 1.64 | 384.88 ± 8.91 | 476.65 ± 12.61 | 1.57× vs CPU / 1.27× vs Vulkan |
| `pg4096,128` | **637.01 ± 6.92** | 374.83 ± 3.55 | 530.34 ± 0.11 | 382.06 ± 2.65 | 502.14 ± 1.78 | 1.67× vs CPU / 1.27× vs Vulkan |
| `pg8192,128` | **531.47 ± 0.74** | 267.61 ± 0.89 | 479.48 ± 5.45 | 278.75 ± 1.82 | 424.14 ± 5.34 | 1.91× vs CPU / 1.25× vs Vulkan |

### More Models: Llama-3.2-1B F16 & Gemma-3-1B Q8_0 (15/15 each)

Same laptop, `llama.cpp` build and protocol; `--hw all` vs the better of `llama.cpp` CPU and Vulkan. F16 weights run on native F16 kernels (AVX-512 `gemv_f16_dispatch` decode + `gemm_f16_mr_nr4` prefill on CPU, FP16 tiled GEMM + resident FA2 on Vulkan), not converted to BF16.

| Metric (tok/s) | Llama-3.2-1B **F16** `dreX_AI` | `llama.cpp` best | | Gemma-3-1B **Q8_0** `dreX_AI` | `llama.cpp` best | |
|---|---:|---:|---|---:|---:|---|
| `pp128` | 413.25 | 210.48 | **1.96×** | 511.14 | 494.64 | **1.03×** |
| `pp256` | 417.47 | 206.03 | **2.03×** | 795.67 | 561.59 | **1.42×** |
| `pp512` | 426.25 | 183.34 | **2.32×** | 877.19 | 576.19 | **1.52×** |
| `pp1024` | 412.39 | 203.15 | **2.03×** | 850.18 | 557.95 | **1.52×** |
| `pp2048` | 357.79 | 235.15 | **1.52×** | 824.30 | 541.75 | **1.52×** |
| `pp4096` | 316.03 | 201.56 | **1.57×** | 718.65 | 463.79 | **1.55×** |
| `pp8192` | 256.49 | 151.65 | **1.69×** | 643.20 | 391.54 | **1.64×** |
| `tg128` | 16.43 | 14.58 | **1.13×** | 30.49 | 26.51 | **1.15×** |
| `pg128,128` | 30.71 | 26.64 | **1.15×** | 53.90 | 49.48 | **1.09×** |
| `pg256,128` | 45.50 | 38.26 | **1.19×** | 74.39 | 70.14 | **1.06×** |
| `pg512,128` | 69.36 | 57.75 | **1.20×** | 112.96 | 101.05 | **1.12×** |
| `pg1024,128` | 105.39 | 86.67 | **1.22×** | 177.83 | 153.66 | **1.16×** |
| `pg2048,128` | 154.10 | 116.65 | **1.32×** | 267.06 | 218.15 | **1.22×** |
| `pg4096,128` | 191.79 | 134.07 | **1.43×** | 398.66 | 280.69 | **1.42×** |
| `pg8192,128` | 194.38 | 123.53 | **1.57×** | 474.32 | 313.64 | **1.51×** |

- **Configuration.** Each strategy was found by the engine's own measurements (`--deep`) before the benchmark started: GPU prefill + CPU decode for all three models, with different kernels. A normal start finds one within its 10 s budget and validates it over the next starts.
- **Close results.** In 87 of the 90 comparisons (15 workloads, 2 `llama.cpp` backends, 3 models) the slowest `dreX_AI` run also beat the fastest `llama.cpp` run. The other three are Gemma `pp128` vs Vulkan, `pg128,128` vs CPU and `pg256,128` vs CPU, where single runs overlap.
- **CPU only.** Without the GPU, `dreX_AI` is slower than `llama.cpp` CPU on 13 of 15 Llama F16 workloads (all but `tg128` and `pg128,128`) and on 5 of 15 Qwen workloads (`pp2048`–`pp8192`, `pg4096,128`, `pg8192,128`). **These `llama.cpp` CPU numbers are probably too high.** They come from a build with Vulkan, which computes large products on the GPU even with `-ngl 0`. On an i7-13700HX the same build ran prompts 8 to 9 times faster than with `-dev none`, which keeps it on the CPU. They will be measured again with that flag. The `--hw all` comparisons stand: `llama.cpp` had the GPU in both columns.
- **F16 decode.** The Llama strategy uses the [screened LM head](../../drex/tuner/README.md#screened-lm-head): an 8-bit copy of the LM head rules out tokens that cannot win, and the rest are evaluated in F16. The chosen token is the F16 argmax. This applies to greedy decoding only.

Full sweeps: [`llama32_1b_f16.pdf`](../../benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/llama32_1b_f16.pdf) and [`gemma3_1b_q8_0.pdf`](../../benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/gemma3_1b_q8_0.pdf).

### Profile-Driven Kernels (Schema v6)

Since profile schema v6, which the results above include:
- Tile sizes that were tuned by hand on this laptop (`mc = 48` / `MR = 6` for F16 prefill, `KB = 48 / 64` VNNI-4 K-tiles, `B_c` for Flash-GQA, the GPU GEMV→GEMM cutoff) are read from the probed profile. Without a profile the old hand-tuned values remain the defaults.
- VNNI-4 batched rows are bit-identical to single rows: the Q8 `MR = 12` tile now uses the same `fmsub(i, d, d·sum128)` epilogue as the other tiles, and the symmetric Q4_0 GEMV / `MR = 8 / 4` tiles use the exact INT32 `i − sum8` cancellation. Measured on a 4-core AVX-512 Xeon: Q8_VNNI4 prefill 4–9 % faster, Q4_VNNI4 `M = 1..8` about 5–8 % faster, nothing slower beyond noise.

---

## Reproducing the Benchmark & PDF Report on Any Machine

Any user can reproduce the full end-to-end `dreX_AI` vs. `llama.cpp` comparison. The harness writes `results.json` (schema `drex-bench/1`), `report.tex` and a vector `report.pdf` (`pgfplots` scaling curves for multi-length sweeps plus a roofline table of the selected strategy) into `benchmarks/reports/<date>_<host>_<model>/`:

```bash
# 1. Profile your silicon & rebuild optimized binaries
scripts/build/profile.sh
scripts/build/build_lib.sh

# 2. Run the apples-to-apples benchmark vs. llama.cpp and render report.pdf
scripts/run/bench.sh --model Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-q4_0.gguf --engines drex,llamacpp \
    --input-sizes 128,256,512,1k,2k,4k,8k --output-sizes 128 --deep
```

(On Windows use the matching `.bat` scripts.) The full option set, through [`python -m python.benchmarks run`](../../python/benchmarks/README.md):

```bash
python -m python.benchmarks run \
    --model Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-q4_0.gguf \
    --engines drex,llamacpp \
    --input-sizes 128,256,512,1024,2048,4096,8192 \
    --output-sizes 128 \
    --batch-sizes 1 \
    --reps 3 --warmups 2 --cooldown 5.0 \
    --deep \
    --drex-modes cpu,gpu,all
```

Every mode is tuned before the first measurement, so no tuning runs while either engine is timed. `--deep` searches without the startup budget; without it the normal startup tuning is repeated until the strategy settles. `--cooldown` and `--warmups` apply before every test of both engines, and warm-up runs are not counted. `--batch-sizes 1,4,8` adds batched workloads (`pp512@b4` …), measured with `llama-batched-bench` on the llama.cpp side.

The harness caches the official `llama.cpp` release binary for this OS/arch in `.cache/benchmarks/` (or uses `--llama-bin`), fixes GGUF metadata that llama.cpp rejects in a cached copy, matches `llama-bench`'s `pp → tg → pg` order, and compiles the PDF with tectonic or TeX Live. The 2026-12-19 numbers above were produced by the pre-v5 script that this harness replaces; `python -m python.benchmarks import-legacy` re-renders those JSON files in the new layout.

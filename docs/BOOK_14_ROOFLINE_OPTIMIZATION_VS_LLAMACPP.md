# Book 14 — End-to-End Roofline Optimization & Apples-to-Apples Benchmark vs. `llama.cpp`

> **Scope:** Complete engineering case study on an Intel Tiger Lake AVX-512 VNNI laptop (`i7-1165G7` + Intel Iris Xe iGPU) taking `dreX_AI` from its initial default baseline (`pp512 = 579 tok/s`, lagging `llama.cpp` CPU) all the way to the physical silicon roofline (**`pp64 = 1,088–1,167 tok/s`**, **`pp512 = 1,024–1,095 tok/s`**, **`tg128 = 89.7 tok/s`**, **`pg512,128 = 266.0 tok/s`**), beating `llama.cpp` CPU **5–0** across every benchmark workload and `llama.cpp` Vulkan **4–1** dynamically via `dtype=auto`.

---

## 1. Reference Machine Hardware & Theoretical Silicon Roofline

Every optimization in DREX starts from live measurements collected by `profile.bat` (`drex_probe` → `drex_hw_profile.json` + `drex_compiled_config.hpp`):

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

## 2. Starting Default Baseline & Diagnosed Bottlenecks

Before this optimization pass, `dreX_AI` (`dtype=auto`, `--hw all`) showed three severe gaps vs. `llama.cpp` (`b13333`):

| Baseline Issue | Symptom Observed | Root Cause |
|---|---|---|
| **1. OpenVINO iGPU Hang & `kernel.errors.txt`** | `chat_win.bat` hung on first prompt and generated Intel IGC vISA dump `kernel.errors.txt` | `OpenVinoBackend` hardcoded `is_uma = false` on Intel Iris Xe iGPU, tricking the discrete-GPU preference into picking OpenVINO GPU over native OpenCL. |
| **2. Slow GPU Q4_0 Path** | `--hw gpu` decode was `6.7 tok/s`, prefill `35.5 GOPS` | OpenCL fell back to scalar `Q4_0` dot loops without shared-memory tiling or coalesced subgroup GEMV. |
| **3. Long-Context CPU Prefill Collapse (`pp64 = 719` → `pp512 = 579 tok/s`)** | `dreX_AI` achieved only **~415 GOPS (~40% of roofline)** while `llama.cpp` CPU scaled up to `1,154 tok/s` | Six compounding bottlenecks in the CPU prefill path (detailed below). |

### The Six CPU Prefill Bottlenecks Found by Profiling
1. **`pack_nr` Half-Width Bug (`dispatcher.hpp` / `runtime.cpp`)**: `get_or_pack_cpu_shard()` forwarded `hw.gemv_nr` (`4` or `8`), causing `convert_and_pack_weight` to pack `Q4_VNNI4` with **`NR = 8` (256-bit AVX2 half-width!)** instead of **`NR = 16` (full 512-bit AVX-512)**.
2. **Fused QKV & Fused Gate+Up+SwiGLU Disabled (`runtime.cpp`, `gqa_attention.hpp`, `swiglu_ffn.hpp`)**: Wiring `hetero_fn` unconditionally forced `GqaAttention` into 3 separate linear ops (3 barriers + 3× activation prep) and `SwigluFfn` into 2 separate linear ops + a scalar `silu_mul_block` pass over a `10 MB` intermediate buffer.
3. **Only `MR = 4` Register Blocking + Double-FMA Dequant (`pack_b.hpp`)**: `gemm_q4_vnni4_panel<16>` used only `12/32` ZMM registers (`MR = 4`), spending ~33% of cycles unpacking 4-bit nibbles, and executed two 512-bit FMAs + a `mins[16]` load per block even for symmetric `GGUF_Q4_0` weights (`min == -8 * scale`).
4. **Serial `BF16 → FP32 → ActBlockQ8` Quantization (`quant_weights.hpp`)**: On every linear op, 1 core serially expanded `A[M, K]` into a `10 MB` FP32 `a_wide` staging buffer and ran AVX2 quantization while 3 P-cores sat idle.
5. **Multi-Pass DRAM Weight Thrashing at `M = 512` (`quant_weights.hpp`)**: Without L1d K-tiling (`W_down` panel = `58.4 KB > 48 KB` L1d) and with an outer-`M` / inner-`N` loop order, cold 24-layer weights (`268 MB`) were re-read from L3/DRAM 5–9 times per prefill.
6. **1-Query-at-a-Time Flash-GQA Prefill (`kernels.hpp`)**: `flash_gqa_bf16` reloaded and unpacked `K[t]` and `V[t]` from BF16 independently for every `(head, query)` pair (`7 × 512 = 3,584` passes per KV head per layer).

---

## 3. Step-by-Step Engineering Breakthroughs

Every change below is **100% profile-guided and dynamic** (zero model-specific hardcoding):

### A. Backend Tiering & OpenCL Q4_0 Kernels
- **[`include/drex/hal/device.hpp`](../include/drex/hal/device.hpp)**: Added `gpu_backend_tier(const AcceleratorCaps&)` ranking native resident backends (`CUDA > ROCm > discrete native > integrated UMA native > OpenVINO/DirectML wrappers`) across all 5 GPU selection sites (`hetero_planner.hpp`, `hw_autotuner.hpp`, `hw_profile.cpp`, `runtime.cpp`, `qwen_image.cpp`).
- **[`src/backends/npu/openvino_backend.cpp`](../src/backends/npu/openvino_backend.cpp)**: Queried OpenVINO `DEVICE_TYPE` / `FULL_DEVICE_NAME` so Intel iGPUs accurately report `is_uma = true` and `MemoryDomain::UnifiedZeroCopy`, eliminating the hang and `kernel.errors.txt`.
- **[`src/backends/opencl/opencl_backend.cpp`](../src/backends/opencl/opencl_backend.cpp)**: Added `drex_gemm_q4_0_tiled` (`16×16×32` `__local` tile) and coalesced 4-row × 16-lane `drex_gemv_q4_0_wg` (OpenCL raw Q4 GEMM jumped `35.5 → 153.1 GOPS`; GPU decode `6.7 → 32.8 tok/s`).

### B. `MR = 12` AVX-512 VNNI-4 Microkernels + Exact INT32 Zero-Point Cancellation + L1d K-Tiling
- **[`include/drex/core/pack_b.hpp`](../include/drex/core/pack_b.hpp)**:
  - Placed `std::int32_t sum8` (`8 * isum`) and `std::int32_t sum128` (`128 * isum`) inside the existing 20-byte tail padding of `alignas(64) VnniActBlockQ8` (keeps `sizeof == 64 B`, zero extra memory).
  - Upgraded `gemm_q4_vnni4_panel<16>` and `gemm_q8_vnni4_panel<16>` from `MR = 4` → **`MR = 12` + `MR = 8`** (`28/32` ZMM registers, zero spills) with direct `_mm512_storeu_ps` output (eliminating stack bounce).
  - Added compile-time `SYM_Q4_0 = true` specialization (tagged on `QuantLinearWeight` when packed from `GGUF_Q4_0`): cancels `-8 * isum` in exact INT32 (`_mm512_sub_epi32`) before FP32 conversion, skipping `mins[16]` loads entirely and cutting FP512 dequant FMAs in half.
  - Added L1d-resident **`KB = 64` block K-tiling** (`24.5 KB` of `b_panel` in `48 KB` L1d) for wide-`K` matrices (`nb > 80`, e.g., `W_down` `K = 4864`), eliminating L1d weight evictions across `MR = 12` sweeps.

### C. Direct Parallel AVX-512 `BF16 → ActBlockQ8` & Outer-`N` / Inner-`M` Single-Pass DRAM Streaming
- **[`include/drex/core/quant_weights.hpp`](../include/drex/core/quant_weights.hpp)**:
  - Added `vnni::quantize_bf16_row_act_q8` (AVX-512 `_mm512_cvtsepi32_epi8` + AVX2 fallback) and `vnni::quantize_bf16_act_q8_parallel` across `ThreadPool`.
  - Skipped allocating/writing `a_wide` completely whenever all weights satisfy `format_only_needs_act_q8` (`Q4_VNNI4`, `Q8_VNNI4`, and unpacked `GGUF_Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` on AVX2/AVX-512/NEON) — speeding up both prefill and `M = 1` decode (`tg128`).
  - Added profile-guided `pick_vnni_mc_tile(M, K, hw.l2_bytes)` (since profile schema v6 the probed per-dtype `gemm_mc` / `gemm_kb_blocks` override this heuristic, and the L1d K-tile is `kb_blocks` instead of the fixed `KB = 48 / 64`) (multiples of 12 on AVX-512, keeping `a_q8` strictly L2-resident) with **outer-`N` / inner-`M`** loop order and 64-byte full-cache-line column steps (`panel_step = 32` BF16s), so every cold weight panel is streamed from DRAM **exactly once** while `c_tile` / `gu_buf` stays `8–16 KB` inside L1d.

### D. Restored Fused QKV, Fused SwiGLU, Full `NR = 16` Packing, & Zero-Bounce `LmHead`
- **[`include/drex/hal/dispatcher.hpp`](../include/drex/hal/dispatcher.hpp)**: Fixed `get_or_pack_cpu_shard()` to always pass `req_nr = 0` for `Q4_VNNI4` / `Q8_VNNI4` so AVX-512 always packs at native `NR = 16`.
- **[`include/drex/core/planner.hpp`](../include/drex/core/planner.hpp)**, **[`src/runtime.cpp`](../src/runtime.cpp)**, **[`include/drex/components/gqa_attention.hpp`](../include/drex/components/gqa_attention.hpp)**, **[`include/drex/components/swiglu_ffn.hpp`](../include/drex/components/swiglu_ffn.hpp)**, **[`include/drex/components/lm_head.hpp`](../include/drex/components/lm_head.hpp)**:
  - Added `CpuVnniResolveFn` (dynamic `Q4_VNNI4` for `M >= 4` prefill, raw `GGUF_Q4_0` for `M < 4` decode, `Q8_VNNI4` for `Q8_0`) and `PreferFusedCpuFn` (queries `HeterogeneousPlanner::plan_linear` so whenever GPU/NPU does not participate in an op, fused CPU QKV, fused Gate+Up+SwiGLU, and direct FP32/argmax `LmHead` execute with zero indirection — while still automatically dispatching to GPU/NPU whenever `drex_probe` says the accelerator is faster).

### E. Multi-Head GQA L1d KV Tile Reuse + 4-Way Transpose Reduction
- **[`include/drex/core/kernels.hpp`](../include/drex/core/kernels.hpp)**: Added an AVX-512 4-query × GQA-group blocked fast path (`kAvxTileBc = 64`) in `flash_gqa_bf16` that unpacks each `K`/`V` BF16 tile **once** into L1d (`16 KB`) for all `4 × kv_group` query vectors (`28×` fewer BF16 unpacks on Qwen2.5-0.5B) and replaces 4 serial horizontal reductions with a single 4×4 SSE/AVX transpose-sum.

### F. Jitter-Free Roofline Profiler & Interactive Chat Polish
- **[`include/drex/core/hw_autotuner.hpp`](../include/drex/core/hw_autotuner.hpp)**: Added `Q4_VNNI4` to Stage 6 VNNI sweep and switched Stage 6 / Stage 8 timing to best-of-N (`q4_vnni4` moved from a jitter-corrupted `56.7 GOPS` to **`967.7–969.8 GOPS`, 108% of baseline VNNI roofline**).
- **[`tools/drex_cli.cpp`](../tools/drex_cli.cpp)**:
  - Dynamic default reply length (runs until EOS or remaining `--max-seq`; capped only when `--max-tokens <N>` or `/max <N>` is explicitly set).
  - Excluded hidden dot-directories (`.cache/`, `.git/`, etc.) from `discover_local_models()`.
  - Defaulted interactive `--mode chat` to `repeat_penalty = 1.1` (matching `Qwen2.5-0.5B-Instruct/generation_config.json` and `llama-cli`, with `/rep <val>` to override; `--mode bench` stays at `1.0`).

---

## 4. Measured Progression: From Baseline to Silicon Roofline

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

### Final End-to-End Apples-to-Apples Benchmark (`bench_vs_llamacpp.bat`, `r = 3`, `t = 4`, `dtype = auto`)

Model: `Qwen2.5-0.5B-Instruct/qwen2.5-0.5b-q4_0.gguf` · `llama.cpp` official `b13333` (`ggml-cpu-icelake.dll` + `ggml-vulkan.dll`) · greedy (`temp = 0.0`) · isolated `pp → tg → pg` order with 5s thermal cooldown.

| Metric | `dreX_AI` Baseline (`all`) | **`dreX_AI` Final (`all`)** | **`dreX_AI` Final (`cpu`)** | `llama.cpp` CPU (`-ngl 0 -t 4 -fa 0`) | `llama.cpp` Vulkan (`-ngl 99 -t 4 -fa 1`) | Speedup vs. `llama.cpp` CPU |
|---|---:|---:|---:|---:|---:|---:|
| **`pp64`** (tok/s) | 718.91 ± 16.02 | **1,087.71 ± 4.37** | **1,167.49 ± 7.70** | 463.80 ± 22.55 | 959.66 ± 1.33 | **2.35× (`all`) / 2.52× (`cpu`)** |
| **`pp512`** (tok/s) | 579.19 ± 3.13 | **1,024.13 ± 8.78** | **1,094.69 ± 9.72** | 803.63 ± 39.16 | 1,552.02 ± 12.53 | **1.27× (`all`) / 1.36× (`cpu`)** |
| **`tg128`** (tok/s) | 83.94 ± 0.34 | **89.70 ± 1.20** | **82.07 ± 12.22** | 52.73 ± 0.73 | 51.05 ± 0.52 | **1.70× (`all`)** (+76% vs. Vulkan) |
| **`pg64,128`** (tok/s) | 116.46 ± 0.61 | **112.63 ± 4.53** | **101.43 ± 1.46** | 71.84 ± 1.61 | 72.27 ± 0.53 | **1.57× (`all`)** (+56% vs. Vulkan) |
| **`pg512,128`** (tok/s) | 249.96 ± 0.62 | **266.00 ± 0.97** | **244.80 ± 2.12** | 173.82 ± 15.54 | 205.45 ± 2.75 | **1.53× (`all`)** (+29% vs. Vulkan) |

- **Result:** `dreX_AI` beats `llama.cpp` CPU **5–0** across all workloads (`+27%` to `+152%`) and beats `llama.cpp` Vulkan **4–1** (every decode, short prefill, and combined end-to-end prompt+decode workload).
- **Numerical & Model-Quality Parity:** Verified `test_drex_core` (`25/25 PASS`), `test_drex_hetero` (all PASS), and side-by-side generation parity with `llama-completion.exe` on identical weights and prompts (confirming identical token sequences and factual limitations of 0.5B Q4_0 under both runtimes).

### Phase-Aware Vulkan `Q8_1` DP4A + Tiled FlashAttention-2 Breakthrough (`15–0` Full Sweep)

To beat `llama.cpp` Vulkan on long-context prefill (`M >= 512..8192`) while preserving CPU decode leadership, DREX's Vulkan backend and Stage 8 autotuner were upgraded cleanly:

1. **Dynamic Activation `Q8_1` Pre-Quantization (`drex_quantize_q8_1.comp`):** Quantizes BF16 activations into 36-byte `Q8_1` blocks (`d`, `s`, `32 × int8`) once per shared hidden state (reused across `Q/K/V` and `Gate/Up` projections).
2. **`64×64×32` Bank-Conflict-Free DP4A GEMM (`drex_gemm_q4_0_dp4a.comp`):** Replaces float dequant/FMA GEMM with native `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`) and bank-conflict-free shared tiles (`Bs` strided `lx*2`, `lx*2+32`), hitting **`1,309.6 GOPS`** in Stage 8 GPU autotuning.
3. **Subgroup-Shuffle `Q8_1` DP4A GEMV (`drex_gemv_q4_0_q8_dp4a.comp`):** Uses `gl_SubgroupSize >= 16u` `subgroupShuffleXor` with zero shared-memory barriers on Intel Iris Xe SIMD32.
4. **Core GLSL 450 Tiled FlashAttention-2 Prefill (`drex_res_flash_gqa_prefill_f16.comp` + `drex_res_flash_gqa_prefill.comp`):** `BQ=64, BKV=32` tiled causal GQA prefill (`head_dim == 64` fast path + `16×16` fallback up to `head_dim <= 128`) using raw packed BF16x2 shared-memory tiles and FP32 accumulation (zero FP16 overflow, ~17.5 KB SLM).
5. **Profile-Guided Phase-Aware Routing (`Phase-Aware Hybrid`):** Stage 8 autotuning measures matched `2048×2048` prefill throughput on CPU (`1,138.4 GOPS`) vs. Vulkan (`1,309.6 GOPS`) + decode bandwidth, automatically routing `M >= 96` prefill to Vulkan GPU and `M = 1` decode + KV generation to AVX-512 VNNI-4 CPU (`zero copy overhead`).

Measured across **`128, 256, 512, 1024, 2048, 4096, 8192` input tokens × `128` generated tokens** (`r = 3`, `t = 4`, `dtype = auto`, saved in [`../benchmark_report.pdf`](../benchmark_report.pdf)):

| Metric | `dreX_AI` (`all`) | `dreX_AI` (`cpu`) | `dreX_AI` (`gpu`) | `llama.cpp` CPU (`-ngl 0`) | `llama.cpp` Vulkan (`-ngl 99`) | Best vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|---|
| **`pp128`** (tok/s) | **1,388.64 ± 18.23** | 1,033.23 ± 14.39 | 1,380.13 ± 26.36 | 549.36 ± 14.66 | 959.80 ± 23.73 | **1.45× vs Vulkan** / **2.53× vs CPU** |
| **`pp256`** (tok/s) | **1,476.24 ± 7.53** | 1,025.62 ± 8.43 | 1,389.00 ± 45.81 | 955.56 ± 62.14 | 1,246.04 ± 33.46 | **1.18× vs Vulkan** / **1.54× vs CPU** |
| **`pp512`** (tok/s) | **1,503.89 ± 9.41** | 941.44 ± 7.69 | 1,402.21 ± 6.93 | 1,083.30 ± 16.51 | 1,328.93 ± 4.67 | **1.13× vs Vulkan** / **1.39× vs CPU** |
| **`pp1024`** (tok/s) | **1,367.29 ± 8.14** | 561.09 ± 75.12 | 1,355.03 ± 5.57 | 922.53 ± 20.29 | 1,239.36 ± 15.43 | **1.10× vs Vulkan** / **1.48× vs CPU** |
| **`pp2048`** (tok/s) | **1,040.21 ± 139.70** | 440.96 ± 2.43 | 929.58 ± 85.49 | 780.26 ± 2.21 | 838.21 ± 7.80 | **1.24× vs Vulkan** / **1.33× vs CPU** |
| **`pp4096`** (tok/s) | 700.40 ± 7.75 | 318.08 ± 2.30 | **728.40 ± 7.79** | 514.34 ± 5.86 | 641.95 ± 7.14 | **1.13× vs Vulkan** / **1.42× vs CPU** |
| **`pp8192`** (tok/s) | 510.63 ± 2.59 | 206.60 ± 1.53 | **513.29 ± 3.70** | 291.43 ± 4.81 | 428.27 ± 3.82 | **1.20× vs Vulkan** / **1.76× vs CPU** |
| **`tg128`** (tok/s) | 61.48 ± 0.74 | **62.37 ± 1.76** | 52.39 ± 0.94 | 48.82 ± 0.19 | 46.89 ± 0.08 | **1.28× vs CPU** / **1.33× vs Vulkan** |
| **`pg128,128`** (tok/s) | **111.16 ± 3.72** | 110.41 ± 4.85 | 97.93 ± 0.62 | 87.90 ± 1.75 | 86.75 ± 1.52 | **1.26× vs CPU** / **1.28× vs Vulkan** |
| **`pg256,128`** (tok/s) | **159.68 ± 1.09** | 144.51 ± 11.70 | 134.75 ± 3.74 | 121.01 ± 1.04 | 126.73 ± 1.17 | **1.26× vs Vulkan** / **1.32× vs CPU** |
| **`pg512,128`** (tok/s) | **236.77 ± 2.27** | 212.71 ± 1.42 | 196.75 ± 4.64 | 185.77 ± 2.83 | 191.61 ± 3.21 | **1.24× vs Vulkan** / **1.27× vs CPU** |
| **`pg1024,128`** (tok/s) | **345.74 ± 3.73** | 270.99 ± 7.14 | 273.04 ± 9.32 | 264.34 ± 3.45 | 287.40 ± 5.52 | **1.20× vs Vulkan** / **1.31× vs CPU** |
| **`pg2048,128`** (tok/s) | **439.34 ± 3.91** | 297.16 ± 4.92 | 346.65 ± 8.93 | 332.86 ± 0.94 | 390.16 ± 6.91 | **1.13× vs Vulkan** / **1.32× vs CPU** |
| **`pg4096,128`** (tok/s) | **468.09 ± 4.65** | 259.21 ± 2.27 | 375.04 ± 3.33 | 334.20 ± 2.42 | 424.29 ± 2.91 | **1.10× vs Vulkan** / **1.40× vs CPU** |
| **`pg8192,128`** (tok/s) | **396.88 ± 1.64** | 185.77 ± 3.63 | 333.50 ± 4.16 | 242.51 ± 2.66 | 343.11 ± 3.28 | **1.16× vs Vulkan** / **1.64× vs CPU** |

- **Result:** `dreX_AI` sweeps **15–0** across every single prompt prefill (`pp128`–`pp8192`), pure decode (`tg128`), and combined end-to-end prompt+decode (`pg128,128`–`pg8192,128`) benchmark against **both** `llama.cpp CPU` and `llama.cpp Vulkan`.


### More Models: Llama-3.2-1B F16 & Gemma-3-1B Q8_0 (15/15 each)

Same laptop and `llama.cpp` build (`b13333`); best `dreX_AI` mode vs the better of `llama.cpp` CPU and Vulkan. The F16 result relies on the native F16 kernels (AVX-512 `gemv_f16_dispatch` decode + `gemm_f16_mr_nr4` prefill on CPU, FP16 tiled GEMM + resident FA2 on Vulkan) instead of converting F16 weights to BF16.

| Metric (tok/s) | Llama-3.2-1B **F16** `dreX_AI` | `llama.cpp` best | | Gemma-3-1B **Q8_0** `dreX_AI` | `llama.cpp` best | |
|---|---:|---:|---|---:|---:|---|
| `pp128` | 399.51 | 195.07 | **2.05×** | 782.50 | 479.36 | **1.63×** |
| `pp512` | 403.30 | 260.92 | **1.55×** | 867.65 | 556.12 | **1.56×** |
| `pp2048` | 362.66 | 244.68 | **1.48×** | 651.65 | 449.43 | **1.45×** |
| `pp8192` | 262.70 | 153.42 | **1.71×** | 599.35 | 356.52 | **1.68×** |
| `tg128` | 14.27 | 13.67 | **1.04×** | 29.94 | 25.80 | **1.16×** |
| `pg512,128` | 60.83 | 55.83 | **1.09×** | 123.91 | 91.76 | **1.35×** |
| `pg8192,128` | 179.61 | 124.64 | **1.44×** | 444.89 | 288.92 | **1.54×** |

Full sweeps: [`benchmark_report_llama32_1b_f16.pdf`](../benchmark_report_llama32_1b_f16.pdf) and [`benchmark_report_gemma3_1b_q8.pdf`](../benchmark_report_gemma3_1b_q8.pdf) (raw data in the matching `.json`).

### After the Benchmarks: Profile-Driven Kernels (Schema v6)

The tables above were measured before the schema-v6 autotuner. Since then:
- Tile sizes that were tuned by hand on this laptop (`mc = 48` / `MR = 6` for F16 prefill, `KB = 48 / 64` VNNI-4 K-tiles, `B_c` for Flash-GQA, the GPU GEMV→GEMM cutoff) are read from the probed profile. Without a profile the old hand-tuned values remain the defaults.
- VNNI-4 batched rows are bit-identical to single rows: the Q8 `MR = 12` tile now uses the same `fmsub(i, d, d·sum128)` epilogue as the other tiles, and the symmetric Q4_0 GEMV / `MR = 8 / 4` tiles use the exact INT32 `i − sum8` cancellation. Measured on a 4-core AVX-512 Xeon: Q8_VNNI4 prefill 4–9 % faster, Q4_VNNI4 `M = 1..8` about 5–8 % faster, nothing slower beyond noise.

Re-run `profile` + `bench_vs_llamacpp` after updating to measure the profile-driven build on your machine.
---

## 5. Reproducing the Benchmark & PDF Report on Any Machine

Any user can reproduce the full end-to-end `dreX_AI` vs. `llama.cpp` comparison and generate a publication-grade LaTeX/Tectonic vector PDF report (`benchmark_report.pdf`, 2 pages for compact runs or 3 pages with `pgfplots` scaling curves for multi-length sweeps) + raw JSON (`benchmark_report.json`) with one command:

```powershell
# 1. Profile your silicon & rebuild optimized binaries
.\profile.bat
.\build_lib.bat

# 2. Run end-to-end apples-to-apples benchmark vs. llama.cpp & generate benchmark_report.pdf
.\bench_vs_llamacpp.bat --prompts "128,256,512,1024,2048,4096,8192" --gen 128
```

Advanced options via [`scripts/bench_vs_llamacpp.py`](../scripts/bench_vs_llamacpp.py):
```powershell
.\env\Scripts\python.exe scripts\bench_vs_llamacpp.py `
    --model Qwen2.5-0.5B-Instruct\qwen2.5-0.5b-q4_0.gguf `
    --prompts 128,256,512,1024,2048,4096,8192 `
    --gen 128 `
    --reps 3 `
    --cooldown 5.0 `
    --modes cpu,gpu,all `
    --out benchmark_report.pdf `
    --json benchmark_report.json
```

The script automatically caches the official `llama.cpp` release binary in `.cache/llama_cpp_bench/` and standalone Tectonic (`0.17.0`) in `.cache/tectonic/` (reused on subsequent runs), ensures bit-identical GGUF tensor parity, matches `llama-bench`'s `pp → tg → pg` isolation order, and emits `benchmark_report.tex` + `benchmark_report.pdf`.

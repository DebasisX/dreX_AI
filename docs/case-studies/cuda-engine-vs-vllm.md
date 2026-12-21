# Case study: dynamic Per-Input-Size CUDA Engine vs. vLLM 0.19.1 (NVIDIA A100 Case Study)

> **Target Files:**
> - Embedded NVRTC Kernel Suite: `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp`
> - Dynamic Autotuner, `cuBLASLt` Loader & Resident Engine: `drex/kernels/gpu/cuda/cuda_backend.cpp`
> - Zero-Copy GPU Embedding Interface & Wiring: `drex/hal/resident_engine.hpp`, `drex/models/decoder.cpp`
> - A100 Hardware Profile: `benchmarks/profiles/a100.json`
> - Reproducible Benchmark & Vector PDF Report: `python -m python.benchmarks`, `benchmarks/reports/a100_vs_vllm/report.pdf`, `benchmarks/reports/a100_vs_vllm/report.json`

---

## Motivation & Core Principle: Dynamic Per-Input-Size Selection

Static inference engines pick a single GEMM library call, a single attention tile size, and a fixed decode heuristic for every prompt length and tensor shape. On modern GPUs like the **NVIDIA A100-SXM4-80GB**, the fastest kernel changes dramatically across both **matrix shape `(N, K, format)`** and **input length `M`** (or KV length `kv_len`):

- At **`M = 1` (autoregressive decode)**, performance is 100% HBM bandwidth- and launch-bound (`1,580–1,800 GB/s`). Different shapes `(N, K)` favor completely different strategies: `vec4_r1` vs. `vec4_r2` vs. `splitk_w2/w4` vs. fused `Gate+Up+SwiGLU` (`fused_gu_swiglu`), and decode attention must scale its Split-KV parallelism from `16` splits at `kv=64` up to `128–256` splits at `kv=8192`.
- At **`M = 128..1024` (short/medium prefill)**, occupancy matters more than per-block tile size: `fa2_tc_d128_64x64_causal` beats `128x64` because `64x64` spawns 2× more CTAs across 108 SMs, and `cublasGemmEx` occasionally beats `cuBLASLt` on specific `(M, N, K)` shapes.
- At **`M = 2048..8192` (long-context prefill)**, arithmetic intensity saturates Tensor Cores (`270+ TFLOP/s` GEMM, `162+ TFLOP/s` causal FlashAttention-2): wider `fa2_tc_d128_128x64_4w_causal` cuts K/V HBM reads in half and `cuBLASLt` heuristic search discovers split-K / 128×256 Tensor Core algorithms unavailable to default `cublasGemmEx`.

DREX solves this by **empirically timing candidate kernels on the live GPU with CUDA events** and caching the exact winner per `(op_shape, format, M_bucket)` and per `kv_len` bucket — while maintaining **zero compile-time CUDA SDK dependencies** (`dlopen` + NVRTC).

---

## Zero-SDK Dynamic CUDA Architecture

All CUDA runtime components are loaded dynamically at runtime with zero `#include <cuda_runtime.h>` or link-time `.lib`/`.so` dependencies:

1. **Driver API (`libcuda.so.1` / `nvcuda.dll`)**: Context, streams, events, memory management, kernel launch, and CUDA Graph capture (`cuStreamBeginCapture_v2`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`).
2. **NVRTC (`libnvrtc.so` / `nvrtc64_*.dll`)**: Compiles the embedded CUDA C++ kernel sources in `cuda_backend.cpp` and `cuda_fast_kernels.hpp` once per GPU architecture (`compute_80`, `compute_89`, `sm_120`), caching compiled PTX on disk under the OS temp cache (`drex_ptx_cache`) keyed by `(device_ordinal, sm_arch, source_hash)`.
3. **cuBLAS (`libcublas.so` / `cublas64_*.dll`)**: Standard `cublasGemmEx` with algorithm sweep (`CUBLAS_GEMM_DEFAULT_TENSOR_OP` and `CUBLAS_GEMM_ALGO0_TENSOR_OP..23`).
4. **cuBLASLt (`libcublasLt.so.13` / `.12` / `cublasLt64_*.dll`)**: Dynamically loaded with a persistent **32 MB workspace** and `cublasLtMatmulAlgoGetHeuristic` returning the **top 32 candidate Tensor Core algorithms** per `(M, N, K)`. Each candidate is live-timed on the GPU to pick the true fastest kernel (reaching **270.7 TFLOP/s** BF16 GEMM on A100).

> **MSVC Portability Rule (`C2026`):** MSVC enforces a strict **16,380-byte** maximum per string literal. `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp` splits all embedded CUDA sources across **12 separate raw string literals** (`R"CU(...)CU"`), each verified `< 16,000` bytes. Always run the literal-size check in Section 7 before committing kernel additions.

---

## Kernel Suite Deep Dive (`drex/kernels/gpu/cuda/cuda_fast_kernels.hpp`)

### Ampere BF16 FlashAttention-2 (`162.4 TFLOP/s` at `S = 8192`)

Implemented in pure NVRTC PTX/CUDA using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` and `ldmatrix.sync.aligned.m8n8.x4`:

| Kernel | Tile `(BR × BC)` | Warps | Shared Mem | Best Regime (A100) |
|---|---|---:|---:|---|
| `drex_fa2_tc_d128_32x32` | `32 × 32` | 2 | 24 KB | Small `M` / low head count |
| `drex_fa2_tc_d128_64x32` | `64 × 32` | 4 | 32 KB | Medium `M` (`1024–2048`) |
| `drex_fa2_tc_d128_64x64_causal` | `64 × 64` | 4 | 48 KB | Short/medium causal (`M = 128–1024`) |
| `drex_fa2_tc_d128_128x64_4w_causal` | `128 × 64` | 4 | 64 KB | Long causal (`M = 2048–8192`, **162.4 TFLOP/s**) |
| `drex_fa2_tc_d64_64x64` | `64 × 64` (`hd=64`) | 4 | 24 KB | `head_dim = 64` models |

Key micro-architectural optimizations inside `drex_fa2_tc_d128_128x64_4w_causal`:
1. **Bank-Conflict-Free XOR Shared-Memory Swizzle**: `cs = c ^ ((r & 7u) << 3)` eliminates all 32-way shared-memory bank conflicts on both `cp.async.cg.shared.global` 16-byte stores and `ldmatrix` loads.
2. **Asynchronous Double-Pipelined Loads (`cp.async`) + `PreferredSharedMemoryCarveout = 100`**: Overlaps `Vs` async transfer with `Q @ K^T` MMA, and next-tile `Ks` async transfer with `P @ V` MMA. Setting `MAX_DYNAMIC_SHARED_SIZE_BYTES = 98304` and `PREFERRED_SHARED_MEMORY_CARVEOUT = 100` achieves **2 resident CTAs/SM** (`128 KB <= 164 KB` L1/smem on A100).
3. **Head-First Reversed-Q Causal Grid `(num_heads, num_q_tiles, 1)`**: `q_tile = ((gridDim.y - 1) - blockIdx.y) * BR` schedules the longest causal Q tiles (`q = 8064..8191`, 128 KV iterations) *first* and shortest tiles *last*, eliminating tail wave imbalance across 108 SMs.
4. **Branchless Full-Tile `cp.async` Fast Path**: `if (k0 + BC <= kv_limit)` and `if (k0 + 2*BC <= kv_limit)` hoist boundary checks out of the inner load loops for 98%+ of KV tiles.
5. **Warp-Level Lazy Softmax Rescaling (`__any_sync`)**: Checks `if (__any_sync(0xFFFFFFFFu, mn0 > m0 || mn1 > m1))` before rescaling the 64 FP32 accumulators `acc[0]` (and separately for `acc[1]`). After early attention-sink tiles, row maxima rarely increase, skipping 60–80% of all FP32 rescaling multiplies bit-exactly.
6. **`sliding_window >= max_seq` Fast-Path Dispatch**: Models like `Qwen2.5-1.5B-Instruct` declare `"sliding_window": 32768, "use_sliding_window": false` in `config.json`. `launch_fa2_variant` checks `no_sw = (sliding_window == 0u || sliding_window >= u_ms)` so causal fast-path kernels activate whenever the window cannot truncate active KV tokens.

### Zero-Spill 128-bit Split-KV FlashDecoding (`drex_flash_decode_gqa_v2`)

- **16 threads per Q head** (`uint4` 128-bit loads for `hd=128`, `uint2` for `hd=64`), **0 bytes shared memory**, **0 threadblock barriers** in the inner KV loop, and hardware `exp2f` (`EX2`) with `scale_log2 = scale * log2(e)`.
- All Q heads sharing a KV head execute in lockstep within the same threadblock (`grid = (nkv, total_tok, num_splits)`), guaranteeing L1 cache reuse of `K`/`V` across GQA query groups (e.g., 6 Q heads per KV head on Qwen2.5-1.5B).
- Supports up to **`kMaxKvSplits = 256`**, paired with an 8-warp parallel `float4` log-sum-exp reducer (`drex_flash_decode_reduce_v2`). On Qwen2.5-1.5B `kv=8192`, decode attention dropped from **`65.8 µs` → `33.5 µs`**.

### GPU-Aligned Quantized Kernels (`BF16`, `Q8_0`, `Q4_K`, `Q6_K`)

| Format | Decode (`M = 1`) Kernels | Prefill (`M > 1`) Strategy |
|---|---|---|
| **BF16** | `vec4_r1`, `vec4_r2`, `vec4_r4`, `splitk_w2`, `splitk_w4` (`uint4` 128-bit loads) + `drex_fused_gu_swiglu_bf16_vec4` | Autotuned `cublasGemmEx` vs. `cuBLASLt` (top-32 heuristic search) |
| **Q8_0** | On-load GPU repack into aligned `(W_qs int8[], W_sc fp16[])` → 5 DP4A (`__dp4a`) GEMV variants + `drex_fused_gu_swiglu_q8a_dp4a` | Fast `drex_dequant_q8a_to_bf16` → autotuned `cuBLAS` / `cuBLASLt` Tensor Core GEMM |
| **Q4_K** | 128-bit `uint4` nibble GEMVs (`vec4_r1/r2/r4`, `splitk_w2/w4`) + `drex_fused_gu_swiglu_q4k_vec4` | Fast `drex_dequant_q4k_to_bf16_v2` → autotuned `cuBLAS` / `cuBLASLt` Tensor Core GEMM |
| **Q6_K** | On-load GPU repack into aligned `(W_ql, W_qh, W_sc, W_d)` → SWAR 4-wide DP4A GEMVs | Fast `drex_dequant_q6ka_to_bf16` → autotuned `cuBLAS` / `cuBLASLt` Tensor Core GEMM |

> **Why DREX beats vLLM 6×–18× on Q8_0 / Q4_K_M prefill:** On high-TFLOP Tensor Core GPUs, dequantizing quantized weights into a scratch BF16 buffer at `~1.5 TB/s` and executing `270 TFLOP/s` `cuBLASLt` BF16 Tensor Core GEMMs is dramatically faster than vLLM's on-the-fly GGUF MMQ kernels once `M >= 128`.

### Full-Model Fusion, Zero-Copy GPU Embeddings & CUDA Graphs

1. **1-Block-Per-Token 128-bit Fused Bias+RoPE+KV-Scatter (`drex_rope_kv_scatter_packed_qkv_fast`)**:
   - Launches `Grid = (total_tok, 1, 1)`, `Block = 128` threads (eliminating `98,304` tiny 64-thread blocks on `pp8192`).
   - Loads `cos`/`sin` ONCE per token into shared memory instead of `num_heads` times, fuses QKV bias addition directly into the rotation pass, and executes pure 128-bit `uint4` loads/stores across Q, K, and V. Cut Qwen2.5 `pp8192` RoPE time from **`81.4 µs` → `~39 µs/layer`**.
2. **Single-Pass Register-Cached Residual + RMSNorm (`drex_fused_res_rmsnorm_bf16_vec4`)**:
   - Keeps `uint4` hidden values in registers for `D <= 2048` so the normalized store never re-reads the residual from HBM.
3. **Zero-Copy GPU Token Embedding (`forward_tokens_greedy`)**:
   - Added `embed_tied_with_lm_head`, `embed_scale`, `supports_gpu_embedding()`, and `forward_tokens_greedy()` to `IResidentTransformer` (`drex/hal/resident_engine.hpp`) and `drex/models/decoder.cpp`.
   - When `embedding_.weight()` and `lm_head_.weight()` share exact pointer + format (BF16, Q8_0, or Q6_K), DREX uploads only 4-byte token IDs (`32 KB` for 8,192 tokens vs. `25 MB` BF16 hidden states!) and runs `drex_embed_lookup_{bf16,q8a,q6ka}` directly on the resident `lm_head_` weights (`16 µs` for 8,192 tokens, **0 extra VRAM**).
4. **End-to-End CUDA Graph Capture (Prefill + Decode)**:
   - Captures full prefill passes (`past_len == 0 && seq_len >= 16 && seq_len <= 8192`) and full decode passes (including GPU token embedding lookup + Split-KV attention + argmax) into single-launch CUDA Graphs.

---

## Live Dynamic Autotuner Strategy & Telemetry (`DREX_CUDA_TUNE_LOG=1`)

Set `DREX_CUDA_TUNE_LOG=1` to inspect every live kernel selection made on startup and on each new input length bucket:

```bash
DREX_CUDA_TUNE_LOG=1 python3 -u python -m python.benchmarks --run-drex \
    --hw-profile benchmarks/profiles/a100.json
```

### Live Kernel Selection Matrix Captured on NVIDIA A100-SXM4-80GB

| Model / Op | `M = 1` (Decode) | `M = 128` | `M = 512` | `M = 2048` | `M = 8192` |
|---|---|---|---|---|---|
| **Qwen2.5 FA2** | Split-KV `16→128` (`9.5→33.5 µs`) | `fa2_64x64_causal` (`11.6 µs`) | `fa2_64x64_causal` (`25.9 µs`) | `fa2_64x32` (`141.3 µs`) | `fa2_128x64_causal` (`1269 µs`) |
| **Qwen2.5 `gate_up`** | `fused_gu_swiglu` (`36.7 µs`) | `cublas(99)` (`59.1 µs`) | `cublas(102)` (`129.7 µs`) | `cublasLt(2)` (`437.6 µs`) | `cublasLt(2)` (`1661 µs`) |
| **Qwen2.5 `w_down`** | `splitk_w4` (`11.4 µs`) | `cublasLt(2)` (`31.7 µs`) | `cublas(100)` (`68.3 µs`) | `cublas(105)` (`221.2 µs`) | `cublasLt(5)` (`834.6 µs`) |
| **Phi-4 Q8 FA2** | Split-KV `16→256` (`9.5→52.7 µs`) | `fa2_64x64_causal` (`11.6 µs`) | `fa2_64x64_causal` (`31.1 µs`) | `fa2_128x64_causal` (`194 µs`) | `fa2_128x64_causal` (`2484 µs`) |
| **Phi-4 Q8 `gate_up`** | `fused_gu_swiglu` (`36.9 µs`) | `dq+cublas(102)` (`185.7 µs`) | `dq+cublasLt(4)` (`290.1 µs`) | `dq+cublasLt(3)` (`829.4 µs`) | `dq+cublas(114)` (`3024 µs`) |
| **Llama Q4 FA2** | Split-KV `16→256` (`9.5→53.0 µs`) | `fa2_64x64_causal` (`11.6 µs`) | `fa2_64x64_causal` (`31.4 µs`) | `fa2_128x64_causal` (`195 µs`) | `fa2_128x64_causal` (`2510 µs`) |
| **Llama Q4 `gate_up`** | `fused_gu_swiglu` (`21.5 µs`) | `dq+cublas(99)` (`177.8 µs`) | `dq+cublasLt(4)` (`287.7 µs`) | `dq+cublasLt(3)` (`827.4 µs`) | `dq+cublasLt(2)` (`2998 µs`) |

Notice how the engine switches algorithms *within the same model* as `M` grows: e.g., on Qwen2.5-1.5B, FA2 transitions across **three distinct kernels** (`64x64_causal` → `64x32` → `128x64_4w_causal`), and `w_down` dynamically alternates between `cublasLt(id=2)`, `cublas(id=100)`, `cublas(id=105)`, and `cublasLt(id=5)`.

---

## End-to-End Benchmark Results vs. vLLM 0.19.1 (45/45 Wins)

Evaluated apples-to-apples on **NVIDIA A100-SXM4-80GB** (`Driver 580.82.07`, `vLLM 0.19.1` with `enable_prefix_caching=False`, `max_model_len=8500`, `max_num_batched_tokens=8500`, `dtype=bfloat16`, greedy `temperature=0.0`, 2 warmups + 5 timed runs for `pp`/`tg`, 3 runs for `pg`):

| Model | Wins vs. vLLM | `pp128` (`tok/s`) | Peak Prefill (`tok/s`) | `pp8192` (`tok/s`) | `tg128` (`tok/s`) | `pg8192,128` (`tok/s`) | Geomean vs. vLLM | Peak vs. Base DREX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B (BF16)** | **15/15** | `31,598` (`2.74×`) | `68,448` (`pp2048`) | `59,396` (`1.04×`) | `388.6` (`1.57×`) | `13,897` (`1.12×`) | **1.42×** | **39.24×** |
| **Phi-4-mini (Q8_0)** | **15/15** | `9,716` (`6.82×`) | `28,861` (`pp2048`, `18.41×`) | `25,645` (`16.45×`) | `270.2` (`1.70×`) | `8,649` (`6.37×`) | **5.88×** | **43.81×** |
| **Llama-3.2-3B (Q4_K_M)** | **15/15** | `10,750` (`6.14×`) | `32,301` (`pp2048`, `16.61×`) | `29,003` (`15.00×`) | `369.9` (`1.55×`) | `10,532` (`6.12×`) | **5.43×** | **53.00×** |

Full 45-workload tables, scaling plots, and dynamic kernel matrices are archived in [`benchmarks/reports/a100_vs_vllm/report.pdf`](../../benchmarks/reports/a100_vs_vllm/report.pdf) and [`benchmarks/reports/a100_vs_vllm/report.json`](../../benchmarks/reports/a100_vs_vllm/report.json).

### Correctness Verification
- **Qwen2.5-1.5B (BF16)**: 24/24 exact greedy token match vs. CPU reference (short prompt), 12/12 exact match to EOS at `seq_len=256`, and accurate needle-in-a-haystack recall at 4K context (`128x64_4w_causal`).
- **Phi-4-mini (Q8_0)**: Exact first-token and EOS greedy parity vs. CPU on short and 256-token prompts.
- **Llama-3.2-3B (Q4_K_M)**: 16/16 exact greedy token match vs. CPU on both short and 256-token prompts.
- **Live CUDA Resident Unit Tests (`drex_test_hal`)**: `BF16` prefill `max_err = 0.00098`, `Q4_0` prefill `max_err = 0.00586`; greedy, batched, and speculative verification all PASS.

---

## Hard-Won CUDA Kernel Engineering Lessons & Anti-Patterns

Read these empirical findings before modifying `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp` or `cuda_backend.cpp`:

1. **Keep `asm volatile` on `ldmatrix` and `mma.sync` in `128x64_4w` FA2:**
   Removing `volatile` lets `ptxas` hoist loads aggressively, raising local-memory register spills from `16 B` → `32 B` and regressing `S=8192` FA2 from `1,554 µs` → `1,872 µs`.
2. **Precompute `pf[2][4][4]` BF16 softmax weights *before* `cp_async_wait_0()`:**
   Computing `pf` on-the-fly inside the `P @ V` loop keeps the full `S[2][8][4]` FP32 matrix alive across `P @ V`, blowing register spills to `48 B` and regressing FA2 (`1,554 µs` → `1,795 µs`). Precomputing `pf` lets `S` die immediately while hiding `Vs` `cp.async` latency.
3. **Do NOT pin `Q` in registers (`af[8][4]`) in `64x64` FA2:**
   Uses 32 persistent registers per thread (raising total to ~190 regs), reducing ILP and regressing `1,631 µs` → `1,876 µs`. Reading `Qs` from bank-conflict-free swizzled shared memory via `ldmatrix.x4` is strictly faster.
4. **Never benchmark CUDA Tensor Core kernels with `cudaMemset(..., 0x00)`:**
   Zero-filled inputs draw minimal power and stay pinned at 1,410 MHz boost clocks, producing artificially fast standalone numbers that disappear under real TDP clocks. Always fill standalone microbenchmark buffers with non-zero finite values (e.g. `0x3C` BF16).
5. **Check `sliding_window >= max_seq` before disabling causal fast paths:**
   HuggingFace configs frequently specify `"sliding_window": 32768` alongside `"use_sliding_window": false`. Checking `sliding_window == 0u` alone silently falls back to generic FA2 kernels (~`8 ms` slower on `pp8192`). Always guard with `(sliding_window == 0u || sliding_window >= u_ms)`.
6. **Always pass `hw_profile_json` in Python when no compiled profile header is baked in:**
   `DrexRuntime(hw_mask='cuda')` without `hw_profile_json` (e.g. `benchmarks/profiles/a100.json`) can fall back to CPU-only placement if no local `drex_hw_profile.json` exists.
7. **Always inspect `nsys profile` before guessing where time goes:**
   Using `nsys profile --stats=true` immediately revealed the `sliding_window=32768` dispatch bug (showing `drex_fa2_tc_d128_128x64_4w` instead of `_causal`) and exposed `drex_rope_kv_scatter_packed_qkv` (`81 µs` due to 98,304 half-idle 64-thread blocks).

---

## Verification Commands & Future CUDA Roadmap

### Quick Verification Checklist
```bash
# 1. Verify MSVC 16,380-byte raw string literal limit in cuda_fast_kernels.hpp
python3 -c '
import re
s = open("drex/kernels/gpu/cuda/cuda_fast_kernels.hpp").read()
for m in re.finditer(r"static const char\*\s+(\w+)\s*=\s*R\"CU\((.*?)\)CU\";", s, re.S):
    n = len(m.group(2))
    assert n < 16380, f"{m.group(1)} exceeds MSVC limit: {n}"
    print(f"{m.group(1):35s} {n:6d} bytes")
'

# 2. Build & run live CUDA resident parity tests
cmake --build build -j$(nproc)
ctest --test-dir build -L hal --output-on-failure

# 3. Re-generate A100 profile or regenerate the PDF report vs. vLLM
./build/drex_probe --quick --output benchmarks/profiles/a100.json
python3 -m python.benchmarks run --engines drex,vllm --model <model> --input-sizes 128,512,2048 --output-sizes 128
```

### Next-Generation CUDA Optimization Roadmap
- **Fused Marlin-Style W4A16 / W8A16 Tensor Core GEMMs (`M = 8..128`)**: Dequantize directly into MMA operand registers during small-batch prefill / batched decode, eliminating the intermediate BF16 dequant scratch buffer for `M = 8..128` on Q4_K / Q8_0 / Q6_K.
- **Hopper (`sm_90`) & Blackwell (`sm_100`/`sm_120`) Fast Paths**: Add dynamic `wgmma.mma_async` + TMA FlashAttention-3 and FP8 (`e4m3`) Tensor Core `cuBLASLt` GEMM candidates to the runtime autotuner when `sm_arch >= 90`.
- **Persistent-CTA / Megakernel Decode**: Fuse layer norm + QKV + RoPE + FlashDecode + Wo + Residual+Norm into fewer persistent cooperative launches for sub-`2.0 ms` ITL on small models.
- **Continuous-Batching Paged CUDA Graphs**: Bucketed CUDA Graph capture over `forward_paged_greedy` with dynamic block-table updates for high-concurrency `drex_serve` throughput.

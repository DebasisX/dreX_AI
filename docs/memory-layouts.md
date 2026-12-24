# Weight Packing, Memory Layouts & Zero-Overhead Caching

> **Source Files Covered:**
> - CPU Packing: `drex/kernels/cpu/pack_b.hpp`, `drex/kernels/cpu/quant_weights.hpp`
> - Unified Buffers & Shard Cache: `drex/hal/buffer.hpp`, `drex/execution/dispatcher.hpp` (`WeightShardCache`)
> - GPU/NPU Shard Uploaders: `opencl_backend.cpp`, `vulkan_backend.cpp`, `metal_backend.mm`, `cuda_backend.cpp`, `directml_backend.cpp`, `qnn_htp_backend.cpp`, `hailo_backend.cpp`
> - Load-Time Pre-Warm: `android/app/src/main/cpp/drex_jni.cpp` (`nativeRunBenchmark`)

One of the deepest architectural truths in high-performance AI inference is that **no single memory layout is optimal for every processor on a chip**:
- A **CPU** wants weights interleaved in `NR`-wide cache-line panels (`Pack-B`) or 2-way/4-way dot-product quads (`VNNI2` / `VNNI4`).
- A **Qualcomm Adreno / Intel GPU** wants weights packed into 2D RGBA `uint16` texture tiles (`image2d_t`) to hit its dedicated read-only L1 texture cache.
- A **Windows DirectML NPU / GPU** wants weights converted to IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`) in `D3D12_HEAP_TYPE_DEFAULT` or upload buffers.
- A **Qualcomm Hexagon HTP NPU** wants per-channel quantized `INT8` static tensors sized to fit inside its 8 MB on-chip VTCM SRAM.
- A **Hailo-8 / 8L / 10H NPU** wants offline-compiled `.hef` dataflow graphs baked for its systolic neural cores.

DREX solves this cleanly with **per-device, per-shard lazy packing and caching (`WeightShardCache`)**, ensuring every silicon block gets its mathematically ideal layout **once at load/warmup time** — never during hot token generation and never inside benchmark timers!

---

## Master Weight Packing Matrix (Every Hardware Target)

| Hardware / Backend | Needs Separate Packing? | Packed Format / Layout | Where Packing Happens | Zero-Copy Possible? |
|---|---|---|---|---|
| **CPU — Unpacked Baseline** | No | Raw mmap `BF16`, `F16`, `F32`, `GGUF_*`, `ST_AWQ_INT4`, `ST_GPTQ_INT4`, `ST_MXFP4` | None (direct mmap read) | Yes (100% mmap) |
| **CPU — `Pack-B` (`BF16`/`FP32`)** | **Yes** | `NR`-wide contiguous row panels (`[N/NR, K, NR]`) | `pack_b.hpp` (`convert_and_pack_weight`) & `WeightShardCache::get_or_pack_cpu_shard` | No (1× load-time reorder) |
| **CPU — `BF16_VNNI2`** | **Yes** | Adjacent `bf16` pairs along `K` (`[N/NR, K/2, NR, 2]`) for `vdpbf16ps` | `pack_b.hpp` & `WeightShardCache` | No (1× load-time reorder) |
| **CPU — `Q8_0_PANELS`, `Q4_0_PANELS`, `Q4_K_PANELS`, `Q5_K_PANELS`, `Q6_K_PANELS`** | Where measured faster | 16-row (AVX-512) or 8-row (AVX2) panels of the same bits, at most 3% larger ([tile README](../drex/kernels/cpu/tile/README.md)) | `PreparedWeights` at load | No (reordered at load; the file pages are given back) |
| **CPU — `Q8_VNNI4` & `Q4_VNNI4`** | **Yes** | 4-elem interleaved quads along `K` (`Q8_VNNI4`: `int8` + scales; `Q4_VNNI4`: 24B/32-elem packed 4-bit `(d, m, quad nibbles)` from `Q4_0`/`Q4_K`) | `pack_b.hpp` (`pack_b_q4_vnni4_from_q4_0`) & `WeightShardCache` | No (1× load-time reorder) |
| **OpenCL GPU (Adreno / Intel)** | **Yes (for `BF16`)** / No (for `Q8_0`/`Q4_0`/`Q5_0`/`Q*_K`/`F16`/`FP8`) | **`image2d_t`** (`CL_RGBA` + `CL_UNSIGNED_INT16`, 4 `bf16`/pixel) when `use_image2d` wins autotune; else raw SSBO buffer | `OpenCLBackend::upload_weight_shard` & `OpenCLResidentTransformer` | Yes on UMA (`CL_MEM_USE_HOST_PTR`) for non-image buffers |
| **Vulkan Compute GPU** | No | Raw row-sliced `BF16`/`F16`/`FP8`/`INT8`/`Q8_0`/`Q4_0`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K` in 16B-aligned `STORAGE_BUFFER`; 16×16 `shared` tiling runs on-chip inside the shader | `VulkanBackend::upload_weight_shard` & `VulkanResidentTransformer` | Yes on UMA (`HOST_VISIBLE \| HOST_COHERENT`) |
| **Apple Metal GPU (M1–M4)** | No | Raw row-sliced `BF16`/`F16`/`FP8`/`INT8`/`Q8_0`/`Q4_0`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K` in `MTLResourceStorageModeShared` | `MetalBackend::upload_weight_shard` & `MetalResidentTransformer` | **Yes** (100% UMA shared pages) |
| **NVIDIA CUDA GPU** | No (VRAM copy) | Contiguous row-sliced `BF16`/`F16`/`FP8`/`INT8`/`GGUF_*`/`IQ*` uploaded once to device VRAM via `cuMemcpyHtoD` | `CudaBackend::upload_weight_shard` & `(MultiGpu)CudaResidentTransformer` | No (discrete PCIe VRAM / P2P NVLink; cached once) |
| **AMD ROCm GPU** | No (VRAM copy) | Contiguous row-sliced `BF16`/`F16`/`FP8`/`INT8`/`GGUF_*`/`IQ*` uploaded once to HBM via `hipMemcpyHtoDAsync` | `RocmBackend::upload_weight_shard` & `RocmResidentTransformer` | No (discrete VRAM; cached once) |
| **Windows DirectML (NPU / GPU)** | **Yes** | Converted once from `BF16` (or dequantized) to **IEEE `FP16`** (`uint16_t`, `DML_TENSOR_DATA_TYPE_FLOAT16`) for `DML_OPERATOR_GEMM` | `DirectMLBackend::upload_weight_shard` (`db.is_fp16 = true`) | Upload heap once, stays resident |
| **Qualcomm Hexagon HTP NPU** | **Yes** | Per-tensor symmetric **`INT8` static weight tensor** (`QNN_DATATYPE_SFIXED_POINT_8`) + scale baked into finalized `QnnGraph` | `QnnHtpBackend::upload_weight_shard` (under `DREX_HAS_QNN_SDK`) | UMA `AHardwareBuffer` for activations |
| **Hailo-8 / 8L / 10H NPU** | **Yes (Offline AOT)** | Pre-compiled **`.hef` (Hailo Executable Format)** binary dataflow tiles in `DREX_HAILO_HEF_DIR` | Offline via `scripts/tools/hailo_export_linear_hef.py` + Hailo DFC; loaded once by `HailoBackend` | No (PCIe DMA host buffers) |

---

## Deep Dive: CPU `Pack-B`, `BF16_VNNI2` & `Q8_VNNI4` (`drex/kernels/cpu/pack_b.hpp`)

### Why Standard Row-Major Weights Bottleneck CPUs
In row-major storage, weight matrix $W$ has shape `[N, K]`. When a GEMM microkernel computes `NR = 8` output rows simultaneously at step `k`:
- It reads `W[row+0, k]`, `W[row+1, k]`, …, `W[row+7, k]` — which are separated in memory by `stride = K * sizeof(T)` (often 4 KB–16 KB apart!).
- That forces **8 independent hardware prefetcher streams**, causes **L1/TLB set-associativity conflicts** (especially when `K` is a power of 2 like `2048` or `4096`), and prevents wide contiguous loads.

### How `Pack-B` Fixes It
`Pack-B` reorders each `NR`-row strip into a single sequential panel along `K`:
```text
Row-major [N, K]:
  row 0: w00 w01 w02 w03 ...
  row 1: w10 w11 w12 w13 ...
  row 2: w20 w21 w22 w23 ...
  row 3: w30 w31 w32 w33 ...

Pack-B (NR = 4):
  [w00 w10 w20 w30 | w01 w11 w21 w31 | w02 w12 w22 w32 | ...]
   ^-- single sequential cache-line stream for the hardware prefetcher!
```

### How `BF16_VNNI2`, `Q8_VNNI4` & `Q4_VNNI4` Unlock Single-Instruction Dot Products
Modern vector dot-product instructions consume **2 `bf16` elements** (`vdpbf16ps` on AVX-512 BF16) or **4 `int8` elements** (`vpdpbusd` on x86 VNNI, `vdotq_s32` on ARM64 DotProd/I8MM) per lane in a single instruction:
- **`BF16_VNNI2` Layout:** Interleaves pairs `(k, k+1)` across `NR` rows so one 512-bit load fills 16 lanes of `[bf16_a, bf16_b]` pairs ready for `_mm512_dpbf16_ps`.
- **`Q8_VNNI4` Layout & The `XOR 0x80` Trick:**
  - On x86, `vpdpbusd` multiplies **unsigned `uint8` activations** by **signed `int8` weights** (`u8 × s8 → s32`).
  - Rather than forcing unsigned quantization on activations (which hurts accuracy), DREX dynamically quantizes activations to signed `int8` (`VnniActBlockQ8`), flips bit 7 (`x ^ 0x80` = `x + 128`, converting `[-128, 127]` → `[0, 255]`), runs `vpdpbusd`, and subtracts the precomputed `128 * sum(w_row)` bias stored inside each packed weight block!
  - On ARM64 (`sdot`), hardware supports native `s8 × s8 → s32`, so no `XOR 0x80` bias correction is required.
- **`Q4_VNNI4` (`[ceil(N/NR), K/32, NR*24B]`):** Packs `GGUF_Q4_0` weights online (`pack_b_q4_vnni4_from_q4_0`) into interleaved `(d, m, quad nibbles)` `NR`-wide panels (`WeightFormat::Q4_VNNI4`), eliminating runtime nibble-unpack shuffles during prefill and GEMV.
- **Stage 8 Roofline Coverage (`drex_probe`):** Benchmarks all CPU packed/quantized formats alongside all GPU resident formats **including `GGUF_Q5_K`** so hardware subset rooflines accurately capture every dtype.

### Per-Shard CPU Packing in Heterogeneous Mode (`WeightShardCache`)
When DREX splits a `4096`-row weight matrix across NPU (`[0..2048)`), GPU (`[2048..3584)`), and CPU (`[3584..4096)`), the CPU only ever touches rows `[3584..4096)`.
Inside `WeightShardCache` (`drex/execution/dispatcher.hpp`):
- Key: `(weight_ptr, backend_kind, row_begin, row_count)`.
- For `BackendKind::CPU`: `get_or_pack_cpu_shard(...)` packs **only the CPU's disjoint row slice `[row_begin .. row_begin + row_count)`** into a `Pack-B` or `VNNI` micro-weight buffer, saving RAM and keeping the CPU's L2/L3 footprint razor-thin!

---

## Deep Dive: OpenCL `image2d_t` Texture Packing (Adreno & Intel)

On mobile GPUs like **Qualcomm Adreno 830** and integrated GPUs like **Intel Iris Xe**, the texture sampler (`TP`) has a dedicated, high-bandwidth **L1 texture cache** separate from the general load/store unit.

In `OpenCLBackend::upload_weight_shard()` (`drex/kernels/gpu/opencl/opencl_backend.cpp`):
- If `use_image2d_` won autotuning and `W.format == WeightFormat::BF16` and `(K % 4) == 0`:
  - `cl_image_format fmt{CL_RGBA, CL_UNSIGNED_INT16};`
    - **Critical ABI detail:** `CL_UNSIGNED_INT16` is `0x10DB` (8 bytes per RGBA pixel = 4 `bf16` values). Using `0x10D9` (`CL_SIGNED_INT32`, 16 bytes/pixel) would cause a 2× out-of-bounds read!
  - `cl_image_desc desc`: `CL_MEM_OBJECT_IMAGE2D`, `image_width = K / 4`, `image_height = row_count`, `image_row_pitch = K * sizeof(bf16)`.
  - Each `read_imageui(W_img, sampler, (int2)(k4, n))` fetches **4 `bf16` weights in 1 texture instruction** directly through the L1 texture cache with hardware 2D spatial prefetching.
  - Note: For Decode (`M == 1`), `drex_gemv_bf16_wg` uses raw `cl_mem` buffer loads when no `image2d_t` is bound, or `drex_gemm_bf16_img` directly when `cached_shard->is_image2d` is true — guaranteeing zero re-upload and zero format mismatch.

---

## Deep Dive: DirectML `FP16` Packing (Windows NPU / GPU)

DirectML's `DML_OPERATOR_GEMM` does **not** natively accept `BF16` (`bfloat16`) across all D3D12 drivers and MCDM NPUs — it universally accelerates **IEEE `FP16` (`binary16`)** on Tensor Cores, XMX, RDNA WMMA, and NPU MAC arrays.

In `DirectMLBackend::upload_weight_shard()` (`drex/kernels/npu/directml/directml_backend.cpp`):
- Converts each `bf16` weight in `[row_begin .. row_begin + row_count)` once via exact software `f32_to_f16()` (IEEE-754 round-to-nearest-even with subnormal/overflow clamping) into a resident D3D12 buffer (`db.is_fp16 = true`).
- At runtime, only the tiny input activation vector `X[M, K]` is converted to `FP16`, dispatched via `IDMLCommandRecorder::RecordDispatch`, and output `Y[M, N_slice]` is read back as `FP16` → `BF16`.

---

## Unified Zero-Copy Memory (`DeviceBuffer` in `drex/hal/buffer.hpp`)

On Unified Memory Architecture (UMA) devices — **Android SoCs (Snapdragon 8 Elite)**, **Apple Silicon (M1–M4)**, **Intel/AMD iGPUs**, and **Raspberry Pi 4/5** — CPU, GPU, and NPU share the same physical LPDDR5X/LPDDR4X RAM. Copying tensors back and forth wastes 50%+ of available memory bandwidth!

`DeviceBuffer` (`MemoryDomain::UnifiedZeroCopy`, `is_uma_zero_copy()`) abstracts both shared UMA allocations and discrete device buffers:
- **UMA / Shared Memory:** Backs a 64-byte cache-line-aligned host allocation (`host_ptr`) with a zero-copy native handle via `CL_MEM_USE_HOST_PTR` (OpenCL), `MTLResourceStorageModeShared` (Metal), or `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT` (Vulkan) so CPU NEON, GPU, and NPU read the same physical pages without duplicate copies.
- **Discrete / Device-Owned:** Uses `native_handle` (`CUdeviceptr`, `hipDeviceptr_t`, `VkBuffer`, `ID3D12Resource*`, `Qnn_MemHandle_t`) with `WeightShardCache` resident allocations to avoid per-token host transfers.

---

## Load-Time Pre-Warming & Benchmark Integrity

> **Design Rule:** Weight packing, GPU/NPU shard upload, OpenCL JIT compilation, and DirectML operator initialization are **load-time operations** — they MUST NEVER pollute inference latency (TTFT or ITL) benchmarks.

How DREX enforces this:
1. **OpenCL Disk Binary Cache:** Compiled GPU kernels are written to `<temp>/drex_ocl_<hash>.bin` on first run and reloaded via `clCreateProgramWithBinary` on every subsequent run.
2. **`PreparedWeights` on the CPU** (`drex/execution/weight_prep.cpp`): measures which layout is faster for each format, packs
   before the first request, and is read without a lock afterwards. A hidden request then warms up devices and working memory. See [drex/execution/README.md](../drex/execution/README.md#startup-and-generation).
3. **Persistent `WeightShardCache`:** Owned by `DrexRuntime`; once a layer's `(weight_ptr, backend, row_begin, row_count)` shard is uploaded/packed on the first call, every subsequent token reuses the resident handle in $O(1)$ hash-map lookup time.
4. **Android Benchmark Pre-Warm (`android/app/src/main/cpp/drex_jni.cpp`):** Inside `nativeRunBenchmark`, DREX executes a 2-token silent warmup pass (`prefill` + `decode`) and resets the KV cache **before** starting `t0` (`steady_clock::now()`), ensuring TTFT and ITL reflect pure steady-state compute + memory speed.

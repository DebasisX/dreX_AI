# drex/kernels/npu: NPU backends

| Folder | Accelerator | Built on | Runtime |
|---|---|---|---|
| [`qnn_htp/`](qnn_htp/README.md) | Qualcomm Hexagon HTP | Android/Linux/Windows on ARM (always compiled; graph path with `DREX_HAS_QNN_SDK`) | QAIRT `libQnnHtp` |
| [`directml/`](directml/README.md) | DirectML NPU/GPU (MCDM) | Windows | `DirectML.dll`, `d3d12.dll` |
| [`openvino/`](openvino/README.md) | Intel NPU / GPU | Linux, Windows | `openvino_c` |
| [`hailo/`](hailo/README.md) | Hailo-8 / 8L / 10H | Linux, Windows | HailoRT (`.hef` tiles from `scripts/tools/hailo_export_linear_hef.py`) |

**Depends on:** hal, kernels/cpu (host packing), models (config for graph building), planner, execution
(`NpuBinaryCache`). **Used by:** planner and execution through `hal::BackendRegistry`.
**Tests:** [`tests/hal/`](../../../tests/hal/) (start-up and parity; skip without the device).

## NPU Accelerator Backends

### Windows DirectML Backend (`drex/kernels/npu/directml/directml_backend.cpp`)
Loaded dynamically via `d3d12.dll` + `dxgi.dll` + `DirectML.dll` (zero Windows SDK / DirectML NuGet required at runtime):
- Enumerates both **MCDM Compute-Only NPUs** (Intel Core Ultra AI Boost, Qualcomm Snapdragon X Elite Hexagon, AMD Ryzen AI XDNA — via `DXCore` / `DXGI` adapter discovery) and **D3D12 hardware GPUs**.
- Packs `BF16` weights once into **IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`)** inside `upload_weight_shard()` (`cached_shard->is_fp16 = true`).
- Compiles a persistent **`DML_OPERATOR_GEMM`** (`TransB = DML_MATRIX_TRANSFORM_TRANSPOSE`) with `DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION`, executes asynchronously on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, and synchronizes via `ID3D12Fence` (`max_err = 0.00195` live verified on Windows).

### Qualcomm Hexagon HTP NPU (`drex/kernels/npu/qnn_htp/qnn_htp_backend.cpp`)
- Detects Snapdragon 8 Elite (Hexagon HTP **v79**, 8 MB VTCM, 75 TOPS INT4 / 45 TOPS INT8), 8 Gen 3 (**v75**), and 8 Gen 2 (**v73**) via Android `ro.soc.model` / `/sys/devices/soc0/soc_id` and `libcdsprpc.so`.
- Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is bundled directly inside `dreX_AI.apk`, shipping `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV79Skel.so`/`Stub.so`, and setting `ADSP_LIBRARY_PATH` in `MainActivity.kt`.
- Under `#if defined(DREX_HAS_QNN_SDK)` (activated by passing `-DDREX_QNN_SDK_ROOT=<path-to-qairt>` to CMake/Gradle), wires full QNN Graph execution: `QnnBackend_create` → `QnnDevice_create` → `QnnContext_create` → `QnnGraph_create` → W8A16 static weight quantization → `QnnGraph_addNode("MatMul", transpose_in1=1)` → `QnnGraph_finalize` → `QnnGraph_execute`. Without QAIRT headers, safely validates `libQnnHtp.so` + `QnnInterface_getProviders` and falls back cleanly to CPU+Adreno GPU.

### Hailo-8 / Hailo-8L / Hailo-10H NPU (`drex/kernels/npu/hailo/hailo_backend.cpp`)
- Built for **Raspberry Pi 5 + AI HAT+ (Hailo-8L 13 TOPS / Hailo-8 26 TOPS)**, **AI HAT+ 2 (Hailo-10H 40 TOPS GenAI NPU)**, and Linux/Windows PCIe Hailo cards.
- **Native HailoRT Mode (`DREX_HAS_HAILORT=1`):** Auto-detected by `CMakeLists.txt` when `sudo apt install hailo-all` is present. Uses `hailort::VDevice::create()`, loads precompiled `.hef` linear tiles from `DREX_HAILO_HEF_DIR` (`linear_<N_slice>x<K>.hef` or `linear_<M>x<N_slice>x<K>.hef`), configures `HAILO_FORMAT_TYPE_FLOAT32` input/output bindings, and dispatches **`ConfiguredInferModel::run_async()`** asynchronously over PCIe DMA.
- **Zero-Dependency Portable Mode:** Dynamically probes `libhailort.so` / `hailort.dll` and `/dev/hailo*` PCIe sysfs (`device`, `current_link_speed`, `current_link_width`) so `drex_probe` accurately models PCIe Gen2/Gen3 DMA bandwidth even without SDK headers.

---

## Next-Level NPU Kernels: Hexagon VTCM Block Fusion, `NpuBinaryCache` & OpenVINO/DirectML

- **Hexagon HTP Native W4A16/W8A16 & `FP16`/`UFIXED16` (`qnn_htp_backend.cpp`, `npu_cache.hpp`):**
  - **Activation Precision (`DREX_QNN_ACT`):** Switches `QnnHtpBackend` inputs/outputs from heavy `FLOAT_32` casts to native `FLOAT_16` (default) or dynamic asymmetric `UFIXED_POINT_16`, configured alongside `QnnHtpGraph_CustomConfig_t` (8 MB VTCM SRAM, FP16 precision, graph optimization level 3).
  - **Weight Packing:** 4-bit formats (`GGUF_Q4_0`, `Q4_1`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `ST_AWQ_INT4`, `ST_GPTQ_INT4`, `ST_MXFP4`) pack into `QNN_DATATYPE_SFIXED_POINT_4` (`W4A16`), halving HTP DRAM traffic vs `SFIXED_POINT_8` (`W8A16`) used for `BF16`/`F16`/`F32`/`Q8_0`/`Q5_*`/`Q2_K`/`Q3_K`/`Q6_K`/`FP8`/`INT8`.
  - **Resident Transformer Block Fusion (`QnnHtpResidentTransformer`):** Fuses `RMSNorm -> QKV` (`drex_qkv_l{l}`) and `Residual -> RMSNorm -> SwiGLU -> Residual` (`drex_ffn_l{l}`) inside 8 MB VTCM SRAM so intermediate tensors stay on-chip.
  - **Zero-Compile Startup (`NpuBinaryCache`):** Serializes compiled `QnnContext` graphs via `contextGetBinary` into `<DREX_NPU_CACHE_DIR>/*.qnnbin` with FNV-1a 64-bit model/config hashes and reloads instantaneously on subsequent runs via `contextCreateFromBinary` + `graphRetrieve`.
- **OpenVINO & DirectML Polish:**
  - `OpenVinoBackend` wires `"CACHE_DIR"` via `ov_core_set_property` for instant zero-compile NPU/iGPU startup across all GGUF/SafeTensors formats.
  - `DirectMLBackend` supports every DREX `WeightFormat` universally via `dequantize_row_to_bf16` -> resident `FP16` packing.

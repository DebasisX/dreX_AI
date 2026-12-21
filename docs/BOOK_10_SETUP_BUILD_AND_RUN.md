# Book 10: Complete Setup, Installation, Build & Run Guide

This book provides exact, copy-paste setup, build, verification, and execution instructions for **dreX_AI (DREX v4.1)** across every supported platform:
1. **Windows 10/11 Laptops & Desktops** (CPU AVX2/AVX-512 + OpenCL + Vulkan + DirectML NPU/GPU + CUDA)
2. **macOS Apple Silicon (M1–M4)** (CPU NEON I8MM + Metal UMA Zero-Copy GPU)
3. **Linux x86_64 & ARM64 Laptops / Servers** (Auto-ISA AMX/AVX-512/SVE2 + NUMA + OpenCL + Vulkan + CUDA)
4. **Raspberry Pi 4 / Pi 5 + Hailo-8/8L/10H AI HAT+** (Auto-ISA NEON/DotProd + VideoCore Vulkan + HailoRT Async NPU)
5. **Android Flagships (Samsung Galaxy S25 Ultra / Snapdragon 8 Elite / Mali / Xclipse)** (Release APK + OpenCL/Vulkan + Bundled QNN HTP v79)

---

## 1. Prerequisites Matrix

| Platform | Required Tools | Optional Accelerator Runtimes (Auto-Detected) |
|---|---|---|
| **Windows 10/11** | MSVC 2022+ / Intel oneAPI `icx` (full DirectML NPU/GPU) **or** MinGW-w64 GCC 13+ + Ninja (CPU + OpenCL + Vulkan + CUDA; DirectML stub), CMake `>= 3.25` | GPU drivers (`OpenCL.dll`, `vulkan-1.dll`, `nvcuda.dll`), Windows 11 `DirectML.dll` (built-in / NPU driver) |
| **macOS Apple Silicon** | Xcode Command Line Tools (`clang++`), CMake `>= 3.25` | Metal & Foundation frameworks (built into macOS) |
| **Linux x86_64 / ARM64** | GCC 13+ or Clang 17+, CMake `>= 3.25`, Ninja/Make | `libnuma-dev` (multi-socket), Mesa/vendor OpenCL & Vulkan ICDs, NVIDIA CUDA Driver + NVRTC |
| **Raspberry Pi 4 / 5** | Raspberry Pi OS 64-bit (`aarch64`), `g++`/`clang++`, `cmake`, `mesa-vulkan-drivers` | `sudo apt install hailo-all` (enables native Hailo-8/8L/10H `InferModel::run_async`) |
| **Android APK** | JDK 17, Android SDK 35 (`minSdk 29`), Android NDK `r27c`, Gradle `8.10.2` | `com.qualcomm.qti:qnn-runtime:2.53.0` (auto-fetched from Maven Central); optional Qualcomm QAIRT SDK (`-DDREX_QNN_SDK_ROOT=...`) |

---

## 1.5 First-Time Machine Setup (`machine_setup.bat` / `machine_setup.sh`)

Run the machine setup script once on any fresh machine. It inspects the host's PCI/device silicon and driver runtimes across **all 9 supported backends**, installs and configures every compiler, build tool, SDK, runtime DLL/SO, Python dependency, and Android/Hexagon toolchain in one shot — and persists your User `PATH` and SDK environment variables (`JAVA_HOME`, `ANDROID_HOME`, `ANDROID_SDK_ROOT`, `ANDROID_NDK_HOME`, `QNN_SDK_ROOT`, `VULKAN_SDK`, `OPENVINO_DIR`, `CUDA_PATH`, `HIP_PATH` on Windows; `ANDROID_*`, `QNN_SDK_ROOT`, `ROCM_PATH`/`LD_LIBRARY_PATH` in `~/.bashrc`/`~/.zshrc` on Unix) so new terminals work immediately with zero manual setup:

| Hardware / Backend | Auto-Detection Signal | What Setup Installs, Stages & Persists |
|---|---|---|
| **Core Toolchain** | Always | CMake `>= 3.25`, Ninja, Git (`Git.MinGit` portable fallback on Windows), C++23 compiler (VS 2022 Build Tools + Windows SDK by default unless `--mingw`), Python deps (`numpy`, `pillow`, `huggingface_hub`, `safetensors`, `requests`) |
| **NVIDIA CUDA** | `nvcuda.dll` / `libcuda.so.1`, `/dev/nvidia*`, PCI `VEN_10DE` | Stages `nvrtc*`, `nvrtc-builtins*`, `cublas*`, and `cublasLt*` into `lib/` via `nvidia-cuda-nvrtc-cu12` + `nvidia-cublas-cu12`; persists `CUDA_PATH` if installed |
| **AMD ROCm / HIP** | `/dev/kfd`, `amdhip64*`, `HIP_PATH`, PCI `VEN_1002` | Installs `mesa-opencl-icd` + distro HIP/rocBLAS packages on Linux (`libamdhip64-dev`/`rocblas`/`hip-runtime-amd`) and persists `ROCM_PATH` / `HIP_PATH` |
| **Intel GPU / NPU (OpenVINO)** | PCI `VEN_8086`, `/dev/accel/accel*`, `--with-openvino` | Installs/extracts `openvino_c.dll` / `libopenvino_c.so` + CPU/GPU/NPU plugins into `lib/openvino/` + `intel-opencl-icd` on x86_64 Linux |
| **Windows DirectML (NPU/GPU)** | Windows | Installs Windows SDK (`DirectML.h`, `dxcore.h`) by default and stages `DirectML.dll` into `lib/` if missing from `System32` |
| **OpenCL & Vulkan** | `OpenCL.dll`/`vulkan-1.dll`, `libOpenCL`/`libvulkan` | Installs `libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`, `glslang-tools`, `ocl-icd-libopencl1` on Linux; optional `KhronosGroup.VulkanSDK` on Windows |
| **Apple Silicon Metal** | `uname -s == Darwin` | Verifies Xcode CLT (Metal + Accelerate) + installs `cmake`, `ninja`, `git`, `python` via Homebrew |
| **Hailo-8 / 8L / 10H NPU** | `/dev/hailo*`, PCI `VEN_1E60`, `hailort.dll`, `--with-hailo` | Installs `hailo-all` on Raspberry Pi OS; persists `C:\Program Files\HailoRT\bin` on Windows |
| **Android + Hexagon HTP** | Detected on host or `--android` (Unix) | Installs JDK 17, `adb`, Android SDK 35 + NDK `27.2.12479018` + CMake `3.22.1`, writes `android/local.properties`, auto-detects Qualcomm QAIRT (`QNN_SDK_ROOT`), stages `jniLibs/arm64-v8a`, and uses bundled Gradle `8.10.2` wrapper (`android/gradlew*`) |

After installing and staging, setup configures CMake with `-G Ninja`, runs `drex_probe` to emit `drex_hw_profile.json` and `build/generated/drex_compiled_config.hpp`, builds all targets (`drex_lib`, `drex_cli`, `drex_serve`, `drex_probe`, `test_drex_core`, `test_drex_hetero`), and verifies everything via `ctest`.

**Windows (`machine_setup.bat`):**
```powershell
.\machine_setup.bat                   # Interactive one-shot setup, persist env, probe, build & CTest
.\machine_setup.bat --auto            # Non-interactive full install + persist + build + CTest
.\machine_setup.bat --check           # Read-only toolchain, PCI vendor, SDK, DLL & Android check
.\machine_setup.bat --no-build        # Install & persist tools/SDKs without CMake build/test
.\machine_setup.bat --mingw           # Skip VS 2022 Build Tools install (MinGW-only setup)
.\machine_setup.bat --with-openvino   # Force OpenVINO staging even without Intel GPU/NPU PCI
.\machine_setup.bat --skip-android    # Skip JDK 17 / Android SDK+NDK setup
.\machine_setup.bat --skip-vulkan-sdk # Skip optional Khronos Vulkan SDK (glslc)
```

**Linux / macOS / Raspberry Pi (`machine_setup.sh`):**
```bash
chmod +x machine_setup.sh
./machine_setup.sh                    # Interactive one-shot setup, probe, build & CTest
./machine_setup.sh --auto             # Non-interactive full install + build + CTest
./machine_setup.sh --check            # Read-only toolchain, PCI vendor & accelerator check
./machine_setup.sh --with-hailo       # Force HailoRT (hailo-all) install on Raspberry Pi OS
./machine_setup.sh --with-openvino    # Force OpenVINO C runtime staging into lib/openvino/
./machine_setup.sh --android          # Also install OpenJDK 17 + Android SDK 35 + NDK r27c
./machine_setup.sh --no-build         # Install & configure prerequisites only
```

Once setup completes, build the Android APK anytime (no system Gradle required — uses bundled `android/gradlew.bat` / `android/gradlew`):
```powershell
.\build-android.bat apk               # Windows -> dreX_AI.apk
./build-android.sh apk                # Linux/macOS -> dreX_AI.apk
```

---

## 2. One-Click Interactive Chat, Benchmark & Peak Mode Launchers (Windows & Linux)

The fastest way to launch **dreX_AI** on any laptop, desktop, server, or Raspberry Pi is via the unified one-click launchers — which auto-build `drex_probe` + `drex_cli` (with Auto-ISA), auto-profile your CPU + GPU + NPU into `drex_hw_profile.json`, and launch a **zero-Python native C++ streaming TUI** (`drex/loader/tokenizer/bpe_tokenizer.hpp`) with full mobile-app parity:

**Windows (`chat_win.bat`):**
```powershell
.\profile.bat                              # Run exhaustive per-dtype & HW-subset roofline probe first
.\build_lib.bat                            # Compile optimized lib\drex_lib.dll & build\drex_cli.exe
.\chat_win.bat                             # Interactive Chat + /bench + /peak + /tune + /hw + /models
.\chat_win.bat --bench --hw-gpu            # One-shot pre-warmed TTFT + ITL benchmark on GPU
.\chat_win.bat --bench --hw-cpu            # CPU-only reference benchmark
.\chat_win.bat --model path\model.gguf     # Start with a specific GGUF model
```

**Linux / Raspberry Pi / macOS (`chat_linux.sh`):**
```bash
./profile.sh                               # Exhaustive per-dtype & HW-subset roofline probe
./build_lib.sh                             # Compile optimized lib/libdrex_lib.so (.dylib) & build/drex_cli
./chat_linux.sh                            # Interactive Chat + /bench + /peak + /tune + /hw + /models
./chat_linux.sh --bench --hw-all         # One-shot pre-warmed TTFT + ITL benchmark
```

### Interactive Slash Commands (Inside `--mode chat`)
| Command | What It Does |
|---|---|
| `/bench [N]` | Pre-warms GPU/NPU/CPU shards *before* timing, then measures `TTFT`, `Prefill tok/s`, `Decode tok/s`, and `ITL avg / p50 / p95 / min / max` |
| `/peak` | Shows CPU silicon, active ISA, P/E cores, cache tiles, Pack-B/VNNI, active `--hw-*` mask, and every profiled GPU/NPU accelerator |
| `/tune` | Runs `drex_probe` live to refresh `drex_hw_profile.json` and reloads Peak Mode |
| `/models` / `/load <idx\|path>` | Lists all local `.gguf` models and hot-switches without restarting |
| `/hw <spec>` | Live hardware selection (`cpu`, `gpu`, `npu`, `cpu+gpu`, `all`) without restarting |
| `/hetero on\|off` | Live toggle between Heterogeneous (`all`) and CPU-only execution |
| `/spec on\|off` | Toggle N-gram Speculative Decoding |
| `/temp <val>` / `/max <N>` | Adjust sampling temperature and max tokens per reply |
| `/clear` / `/help` / `/exit` | Clear conversation & KV cache, print help, or exit |

---

## 3. Manual Build & Run — Windows 10/11 (Laptops, Copilot+ PCs & Desktops)

### 2.1 One-Command Auto-Profiled Build
```powershell
# Runs drex_probe -> emits drex_hw_profile.json & compiled configs -> re-configures with Auto-ISA -> builds all targets
.\build.bat
```

### 2.2 Manual CMake Build (Visual Studio / MSVC / MinGW + Ninja)
```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target drex_probe drex_cli test_drex_core test_drex_hetero drex_lib
```
> **If a build fails:** `build_lib.bat`, `build.bat`, `profile.bat`, `bench.bat` and `build-android.bat` stop with exit code 1. `LNK1104: cannot open file 'libircmt.lib'` means the Intel oneAPI library paths were not loaded; build through these scripts, which set them up in `scripts\win_env.bat`.

> **Note:** `CMakeLists.txt` outputs the shared library to the single canonical `lib/` folder (`lib\drex_lib.dll` on Windows — alongside staged `nvrtc64_120_0.dll` / `nvrtc-builtins64_129.dll` for NVIDIA CUDA NVRTC — or `lib/libdrex_lib.so` / `lib/libdrex_lib.dylib` on Linux/macOS). Executables (`drex_probe.exe`, `drex_cli.exe`, `test_*.exe`) are placed directly in `build\`.

### 2.3 Profile, Test & Run
```powershell
# 1. Profile CPU + OpenCL + Vulkan + DirectML NPU/GPU + CUDA (strictly idle)
#    --quick (~10-15 s) | default | --exhaustive (~90-120 s); --dtypes f16,q4_0 limits the per-dtype sweep;
#    --verify-only checks an existing profile (exit 0 ok, 2 stale, 3 a tuned policy no longer wins)
.\build\drex_probe.exe --output drex_hw_profile.json --emit-header build\generated\drex_compiled_config.hpp

# 2. Run all 10 C++ CTest programs (drex_test_kernels/strategy/tuner/manager/tokenizer/models/hardware/v6_profile + test_drex_core + test_drex_hetero) + Python shared-lib checks
ctest --test-dir build --output-on-failure -V
ctest --test-dir build -L core --output-on-failure            # layered suites by label: core / models / hardware (tests\README.md)

# 3. Run GPU-resident / heterogeneous inference or benchmark (--no-hetero forces CPU-only)
.\build\drex_cli.exe --mode bench --model path\to\model.gguf --profile drex_hw_profile.json --max-tokens 32
.\build\drex_cli.exe --model path\to\model.gguf --profile drex_hw_profile.json --prompt "Explain roofline models."
```
- **Windows Copilot+ NPU & iGPU:** `DirectMLBackend` (`d3d12.dll` + `DirectML.dll`), `OpenCLBackend`, and `VulkanBackend` are all discovered dynamically with zero extra install steps!

---

## 3. macOS Apple Silicon (M1 / M2 / M3 / M4)

```bash
chmod +x profile.sh build_lib.sh build.sh bench.sh chat_linux.sh
./profile.sh && ./build_lib.sh
```
What happens automatically on macOS:
1. `CMakeLists.txt` detects `APPLE`, compiles `drex/kernels/gpu/metal/metal_backend.mm`, and links `-framework Metal -framework Foundation`.
2. `drex_probe` detects Apple Silicon `neon_i8mm` + Metal UMA GPU (zero-copy `MTLResourceStorageModeShared`), writes `drex_hw_profile.json`, and `build.sh` re-configures with `-march=armv8.6-a+dotprod+i8mm+bf16`.
3. Verify & run:
```bash
./build/test_drex_hetero
./build/test_drex_core
./build/drex_cli --model path/to/model.gguf --profile drex_hw_profile.json
```

---

## 4. Linux (x86_64 & ARM64 Laptops / Servers)

```bash
# Optional server packages (Ubuntu/Debian):
sudo apt update && sudo apt install -y build-essential cmake ninja-build libnuma-dev libvulkan1 mesa-vulkan-drivers ocl-icd-libopencl1

# Auto-profile + Auto-ISA build:
chmod +x profile.sh build_lib.sh build.sh bench.sh chat_linux.sh
./profile.sh && ./build_lib.sh
```
- **Force a specific ISA (optional override of `DREX_ISA=auto`):**
  ```bash
  DREX_ISA=avx512_bf16 ./build.sh      # Intel Xeon / Zen 4-5
  DREX_ISA=amx ./build.sh              # Intel Sapphire/Emerald/Granite Rapids
  DREX_ISA=sve2 ./build.sh             # ARMv9 Grace / Neoverse V2
  ```
- **Dedicated Server OpenAI HTTP + Continuous Batching (`drex_serve`):**
  ```bash
  DREX_NO_SLEEP=1 ./build/drex_serve \
      --model /models/qwen2.5-7b-q4_k_m.gguf \
      --profile drex_hw_profile.json \
      --port 8000 \
      --max-batch 16 \
      --max-seq 4096 \
      --kv-blocks 2048 \
      --kv-dtype int8 \
      --hw all
  ```
  Exposes OpenAI-compatible `POST /v1/chat/completions` (SSE `stream: true` & JSON), `POST /v1/completions`, `GET /v1/models`, `GET /health`, and Prometheus `GET /metrics` over true `PagedKVCache` iteration-level batching. Works identically on Windows (`build\drex_serve.exe`) and multi-GPU CUDA / AMD ROCm / Intel OpenVINO Linux servers.

---

## 5. Raspberry Pi 4, Raspberry Pi 5 & Hailo AI HAT+ (8 / 8L / 10H)

### 5.1 Base Raspberry Pi 4 / 5 Setup (CPU + VideoCore VI/VII Vulkan GPU)
```bash
sudo apt update && sudo apt install -y git cmake g++ mesa-vulkan-drivers libvulkan1
git clone <repo-url> drex_AI && cd drex_AI
chmod +x build.sh
./build.sh
```
- **Zero manual ISA flags required!** `build.sh` runs `drex_probe`, detects:
  - **Pi 5 (Cortex-A76):** `best_isa = "neon_dotprod"` → automatically compiles with `-march=armv8.2-a+dotprod+fp16`.
  - **Pi 4 (Cortex-A72):** `best_isa = "neon"` → automatically compiles with `-march=armv8-a`.
- Mesa `v3dv` Vulkan Compute is automatically discovered and profiled for VideoCore VI/VII.

### 5.2 Enabling Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS AI HAT+) / Hailo-10H (40 TOPS AI HAT+ 2)
1. **Install official Hailo packages on Raspberry Pi OS:**
   ```bash
   sudo apt update && sudo apt install -y hailo-all
   sudo reboot
   ```
   Verify the NPU appears at `/dev/hailo0` (`hailortcli fw-control identify`).
2. **Rebuild DREX (CMake auto-detects HailoRT!):**
   ```bash
   DREX_REPROFILE=1 ./build.sh
   ```
   Confirm CMake logs:
   `[DREX Hailo NPU] Found HailoRT SDK (/usr/lib/libhailort.so) — enabling native VDevice + InferModel::run_async!`
3. **Compile `.hef` Linear Tiles (on a host with Hailo Dataflow Compiler):**
   ```bash
   python3 scripts/hailo_export_linear_hef.py \
       --weights shard_2048x1024.npy \
       --out-dir ./hailo_hefs \
       --hw-arch hailo8l \
       --batch 1
   ```
4. **Run DREX on Raspberry Pi 5 with CPU + VideoCore VII + Hailo-8L:**
   ```bash
   export DREX_HAILO_HEF_DIR=/home/pi/hailo_hefs
   ./build/drex_cli --model model.gguf --profile drex_hw_profile.json
   ```
   *(Any layer without a `.hef` tile transparently falls back to Cortex-A76 + VideoCore VII!)*

---

## 6. Android (Snapdragon 8 Elite / 8s Gen 4 / Mali / Xclipse)

### 6.1 Build the Signed Release APK (`dreX_AI.apk`)
```powershell
.\build-android.bat apk               # Windows (uses bundled android\gradlew.bat)
./build-android.sh apk                # Linux / macOS (uses bundled android/gradlew)
```
- Output APK: `android\app\build\outputs\apk\release\app-release.apk` (also copied automatically to root `dreX_AI.apk`).
- **What is bundled automatically:**
  - `libdrex_jni.so` compiled with `-O3 -ffast-math -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16`.
  - Official `com.qualcomm.qti:qnn-runtime:2.53.0` (`libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV73Skel.so`/`Stub.so` for 8s Gen 4 / 8 Gen 2 / 8s Gen 3, `libQnnHtpV75Skel.so`/`Stub.so` for 8 Gen 3, `libQnnHtpV79Skel.so`/`Stub.so` for 8 Elite, plus V68/V69/V81/V85 and `libQnnGpu.so`), packaged uncompressed via `useLegacyPackaging = true`.
  - All 9 precompiled Vulkan SPIR-V shaders (16×16 tiled GEMM, 64-thread Decode GEMV, `Q4_K`/`Q5_K`/`Q6_K`) + OpenCL `image2d_t` / tiled / GEMV / K-quant kernels.

### 6.2 Compiled Qualcomm QNN Graph HTP NPU Execution (`DREX_HAS_QNN_SDK=1`)
`android/app/build.gradle.kts` and `android/app/src/main/cpp/CMakeLists.txt` automatically wire the Qualcomm QAIRT SDK when present:
1. Checks `QNN_SDK_ROOT` environment variable or `-PqnnSdkRoot` Gradle property (e.g., `<path-to-qairt-sdk>`).
2. `CMakeLists.txt` resolves both `${DREX_QNN_SDK_ROOT}/include/QNN/QnnInterface.h` and nested version directories (`*/include/QNN/QnnInterface.h`), defining `DREX_HAS_QNN_SDK=1`.
3. To override explicitly:
```powershell
$env:QNN_SDK_ROOT = "C:/path/to/qairt/2.44.0.260225"
.\build-android.bat apk
```

### 6.3 Install & First-Run Workflow on Phone
```powershell
adb install -r dreX_AI.apk
```
1. **Models Tab:** Download any GGUF model (e.g., Qwen2.5-0.5B `Q4_K_M` or `Q8_0`) and tap **Load**.
2. **Peak Mode Tab:** Toggle **Peak Performance Mode** ON and tap **Auto Tune** once. This runs the on-device profiler across CPU Prime/Perf/Eff cores + Adreno GPU (OpenCL vs Vulkan) + Hexagon HTP NPU (live `QnnGraph` compute/BW benchmarks), builds the 4-way UMA contention matrix + per-dtype rooflines + subset rooflines, and saves `drex_hw_profile.json`.
3. **Benchmark Tab:** Tap **Run Benchmark**. DREX automatically pre-warms GPU/NPU/CPU weight shards *before* starting the timer so TTFT and ITL measure pure inference speed using the optimal placement path (`CpuOnly`, Full GPU, Full NPU, Tiered GPU/NPU/CPU, or Combined).
4. **Chat Tab:** Offline streaming chat with full IME keyboard-aware input bar and auto-scroll.

---

## 7. Complete Feature & Environment Variable Reference

| Feature / Env Var | Default | What It Controls |
|---|---|---|
| `DREX_ISA` (CMake) | `auto` | Reads `best_isa` from `drex_hw_profile.json`, or manually pins `amx`, `avx512_bf16`, `avx512_vnni`, `avx2_vnni`, `avx2`, `amd`, `sve2`, `sve`, `neon_i8mm`, `neon_dotprod`, `neon`. |
| `DREX_REPROFILE=1` | `0` | Forces `build.sh` / `build.bat` to re-run `drex_probe` and regenerate `drex_hw_profile.json` + compiled headers. |
| `DREX_QUICK_PROBE=1` | `0` | Runs a faster probe sweep during CI or rapid iteration. |
| `DREX_PACK_B=1` | Profile-driven | Enables/disables load-time `Pack-B` panel reordering (`NR`-wide contiguous strips). |
| `DREX_NO_SLEEP=1/0` | `1` (server) / `0` (Android) | `1` keeps CPU workers spinning for sub-µs wakeup and parks them after 200 ms without work; `0` spins `40000` iters then parks at 0% CPU (always forced to `0` on Android for thermal safety). |
| `DREX_DTYPE` | Model native | Selects/converts weight storage precision (`bf16`, `f16`, `fp8`, `q8_0`, `q4_0`, `q4_k`, `q5_k`, `q6_k`, etc.). |
| `DREX_KV_DTYPE` / `--kv-dtype` | `bf16` | Compresses runtime KV cache storage & FlashGQA (`bf16`, `int8`, `fp8`, `q4_0`) on both CPU and `CudaResidentTransformer`. |
| `DREX_CUDA_TUNE_LOG` | `0` | Set to `1` to log live per-shape and per-input-size CUDA kernel autotuner selections (`M=1` GEMVs, fused SwiGLU, Split-KV split counts, `cuBLAS` vs. `cuBLASLt` algorithm IDs, and FlashAttention-2 tile geometries with measured µs/layer). |
| `DREX_QNN_ACT` | `fp16` | Sets Qualcomm Hexagon HTP activation precision (`fp16` = `FLOAT_16`, `u16` = `UFIXED_POINT_16`, `fp32` = `FLOAT_32`). |
| `DREX_NPU_CACHE_DIR` | `<temp>/drex_npu_cache` | Directory persisting compiled Hexagon HTP `.qnnbin` contexts (`NpuBinaryCache`) and OpenVINO `"CACHE_DIR"` NPU/iGPU artifacts for instant warm startup. |
| `DREX_HAILO_HEF_DIR` | `./hailo_hefs` | Directory containing compiled Hailo `.hef` linear tiles (`linear_<N>x<K>.hef`). |
| `DREX_QNN_SDK_ROOT` (CMake) | Auto-detected if `QNN_SDK_ROOT` / QAIRT exists | Path to Qualcomm QAIRT SDK headers (direct or parent `qairt/` dir) to compile `QnnGraph` MatMul execution on Hexagon HTP (`DREX_HAS_QNN_SDK=1`). |
| `ADSP_LIBRARY_PATH` (Android) | Auto-set (`MainActivity.kt` + `dladdr`) | Points Qualcomm FastRPC (`libcdsprpc.so`) to `nativeLibraryDir` for `libQnnHtpV73Skel.so` / `libQnnHtpV79Skel.so`. |
| **Speculative Decoding** | Optional | Load a small draft model via `rt->load_draft_model(path)` or rely on zero-RAM `draft_ngram_lookup` in `generate_speculative()`. |
| **Batched Inference (`B >= 1`)** | `max_batch_size` | `prefill_batch` / `decode_batch` / `generate_batch` (C++ & C ABI) turns memory-bound decode into compute-bound GEMM across CPU+GPU+NPU. |
| **NUMA Binding** | Auto (`numa_nodes > 1`) | Automatically binds weight pages (`row-mbind`) and KV-cache heads (`commit_by_kv_head`) to local NUMA nodes when `libnuma` is present. |

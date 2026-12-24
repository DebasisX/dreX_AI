# Getting started

From a fresh clone to chatting with a model, on Windows, Linux, macOS or a Raspberry Pi. For Android see
[android.md](android.md). For every build option see [building.md](building.md).

## 1. Prerequisites

| Platform | Required tools | Optional accelerator runtimes (detected at run time) |
|---|---|---|
| **Windows 10/11** | CMake ≥ 3.25 and MSVC 2022+ or Intel oneAPI `icx` (full DirectML), **or** MinGW-w64 GCC 13+ and Ninja (CPU, OpenCL, Vulkan, CUDA; DirectML stub) | GPU drivers (`OpenCL.dll`, `vulkan-1.dll`, `nvcuda.dll`), Windows 11 `DirectML.dll` |
| **macOS (Apple Silicon)** | Xcode Command Line Tools, CMake ≥ 3.25 | Metal (part of macOS) |
| **Linux x86_64 / ARM64** | GCC 13+ or Clang 19+ (C++23 with `std::expected`), CMake ≥ 3.25, Ninja or Make | `libnuma-dev`, OpenCL/Vulkan ICDs, NVIDIA driver (NVRTC and cuBLAS are staged into `lib/`), ROCm/HIP |
| **Raspberry Pi 4 / 5** | Raspberry Pi OS 64-bit, `g++`, `cmake`, `mesa-vulkan-drivers` | `hailo-all` for the Hailo-8/8L/10H AI HAT+ |
| **Android app** | JDK 17, Android SDK 35, NDK r27c, the bundled Gradle wrapper | Qualcomm QAIRT SDK for compiled Hexagon HTP graphs |

Python 3.10+ is optional. It runs the Python SDK, the benchmark harness and the test fixture generators.

## 2. One-shot machine setup

`scripts/setup/machine_setup` checks the machine's devices and drivers and installs what is missing:
compilers, build tools, SDKs, runtime libraries and Python packages. It saves `PATH` and the SDK variables
(Windows user environment, or `~/.bashrc`/`~/.zshrc`). Then it profiles the machine, builds every target
and runs `ctest`.

| Hardware / backend | Detected by | What setup installs or stages |
|---|---|---|
| Core toolchain | always | CMake, Ninja, Git, a C++23 compiler (VS 2022 Build Tools by default on Windows unless `--mingw`), Python packages (`numpy`, `pillow`, `huggingface_hub`, `safetensors`, `requests`) |
| NVIDIA CUDA | `nvcuda.dll` / `libcuda.so.1`, `/dev/nvidia*`, PCI `VEN_10DE` | NVRTC and cuBLAS/cuBLASLt into `lib/` (from the `nvidia-cuda-nvrtc-cu12` and `nvidia-cublas-cu12` wheels) |
| AMD ROCm / HIP | `/dev/kfd`, `amdhip64*`, `HIP_PATH`, PCI `VEN_1002` | distro HIP/rocBLAS packages, `ROCM_PATH` / `HIP_PATH` |
| Intel GPU / NPU (OpenVINO) | PCI `VEN_8086`, `/dev/accel/accel*`, `--with-openvino` | OpenVINO C runtime and plugins into `lib/openvino/`, `intel-opencl-icd` |
| DirectML (NPU/GPU) | Windows | Windows SDK headers; stages `DirectML.dll` into `lib/` when missing |
| OpenCL and Vulkan | `OpenCL.dll` / `vulkan-1.dll`, `libOpenCL` / `libvulkan` | `libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`, `glslang-tools`, `ocl-icd-libopencl1` |
| Apple Metal | macOS | checks Xcode CLT; Homebrew `cmake ninja git python` |
| Hailo-8 / 8L / 10H | `/dev/hailo*`, PCI `VEN_1E60`, `--with-hailo` | `hailo-all` on Raspberry Pi OS |
| Android + Hexagon HTP | `--android` (Unix) or detected | JDK 17, `adb`, SDK 35, NDK 27.2.12479018, `android/local.properties`, QAIRT detection |

```bash
scripts/setup/machine_setup.sh                # interactive: install, profile, build, ctest
scripts/setup/machine_setup.sh --auto         # non-interactive
scripts/setup/machine_setup.sh --check        # read-only report of toolchains, devices and SDKs
scripts/setup/machine_setup.sh --no-build     # install prerequisites only
scripts/setup/machine_setup.sh --with-hailo   # also install HailoRT (Raspberry Pi OS)
scripts/setup/machine_setup.sh --with-openvino
scripts/setup/machine_setup.sh --android      # also install JDK 17, Android SDK 35 and NDK r27c
```

```bat
scripts\setup\machine_setup.bat --auto
scripts\setup\machine_setup.bat --check
scripts\setup\machine_setup.bat --mingw            :: skip the VS 2022 Build Tools install
scripts\setup\machine_setup.bat --skip-android --skip-vulkan-sdk
```

## 3. Profile and build by hand

If the toolchain is already installed, three commands do the same as setup:

```bash
scripts/build/profile.sh      # build drex_probe, measure this machine, write drex_hw_profile.json + generated headers
scripts/build/build_lib.sh    # lib/libdrex_lib.so (.dylib/.dll) and build/drex_cli, compiled for the profiled ISA
scripts/run/test.sh           # ctest (add --full for every device profile through python/tests/run_all.py)
```

Each `.sh` has a `.bat` twin with the same arguments. `profile` takes `--quick` (about 10–15 s),
the default, or `--exhaustive` (several minutes); profile on an idle machine, plugged in. Profile again
after a CPU, GPU driver or OS kernel change: at load the runtime prints a one-time `profile is stale` warning.
It never re-probes on its own.

## 4. Run a model

Any GGUF file or HuggingFace safetensors directory of a [supported architecture](reference/models-formats-hardware.md):

```bash
scripts/run/chat.sh --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf          # interactive chat
scripts/run/chat.sh --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --bench  # one pre-warmed TTFT/ITL benchmark
build/drex_cli --model model.gguf --prompt "Explain roofline models." --max-tokens 128
```

The first load of a model runs the per-model strategy search (up to 10 s, `--tune-budget`). The result is
stored in the per-user cache and later starts reuse it. See [drex/tuner](../drex/tuner/README.md).

### Commands inside `--mode chat`

| Command | What it does |
|---|---|
| `/bench [N]` | pre-warms GPU/NPU/CPU weights, then measures TTFT, prefill tok/s, decode tok/s and ITL avg/p50/p95/min/max |
| `/peak` | CPU, active ISA, P/E cores, cache tiles, Pack-B/VNNI, the active device mask and every profiled accelerator |
| `/tune`, `/tune <mode>` | `/tune` re-profiles the machine with `drex_probe` and reloads the profile; with a mode it tunes this model's strategy again (`auto`, `quick`, `deep`, `offline`, `verify`, `off`) |
| `/models`, `/load <idx\|path>` | list local `.gguf` models and switch without restarting |
| `/hw <spec>` | device selection: `cpu`, `gpu`, `npu`, `cpu+gpu`, `all` |
| `/hetero on\|off` | heterogeneous or CPU-only execution |
| `/spec on\|off` | guess tokens and check several at once (same output) |
| `/temp <v>`, `/max <N>` | sampling temperature, max tokens per reply |
| `/clear`, `/help`, `/exit` | clear conversation and KV cache, help, quit |

## 5. Serve over HTTP

```bash
scripts/run/serve.sh --model models/qwen2.5-7b-q4_k_m.gguf --port 8000 --max-batch 16 --kv-dtype int8
```

`drex_serve` runs continuous batching over a paged KV cache and exposes `POST /v1/chat/completions`
(JSON and SSE `stream: true`), `POST /v1/completions`, `GET /v1/models`, `GET /health` and Prometheus
`GET /metrics`. All flags: [reference/cli.md](reference/cli.md#drex_serve).

## 6. Use it from Python

```python
from python.drex import DrexRuntime, SamplingParams, HW_ALL, compiled_config, library_version

print(library_version(), compiled_config())     # e.g. 5.0.0 and the ISA/tiles baked into the library
sp = SamplingParams(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1, seed=42)
with DrexRuntime(max_seq_len=2048, max_batch_size=4, dtype="auto", hw_mask=HW_ALL) as rt:
    rt.load_model("models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    out = rt.generate([1, 2, 3], max_new_tokens=64, sampling=sp)
    outs = rt.generate_batch([[1, 2, 3], [4, 5, 6, 7]], max_new_tokens=64)
    print(rt.placement_summary(), rt.stats())
```

Full API: [reference/python-sdk.md](reference/python-sdk.md). The C ABI underneath it:
[reference/c-api.md](reference/c-api.md).

## 7. Benchmark

```bash
scripts/run/bench.sh --model models/qwen2.5-0.5b-instruct-q4_0.gguf --engines drex,llamacpp \
    --input-sizes 128,512,2k --output-sizes 128 --batch-sizes 1,4,8
```

This writes `results.json`, `report.tex` and `report.pdf` to `benchmarks/reports/<date>_<host>_<model>/`.
See [benchmarking.md](benchmarking.md).

## Next

* How the pieces fit: [architecture.md](architecture.md)
* Platform tuning notes: [platforms.md](platforms.md)
* Something failed: [troubleshooting.md](troubleshooting.md)

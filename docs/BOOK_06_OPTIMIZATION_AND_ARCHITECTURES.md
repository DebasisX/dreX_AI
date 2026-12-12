# Book 6: Optimization & Hardware Architectures (x86_64 & ARM64)

This book documents the ISA-specific compiler flags (`CMakeLists.txt`, `android/app/src/main/cpp/CMakeLists.txt`) and architectural optimizations across x86_64 and ARM64.

---

## 1. x86_64 ISA Ladder (`CMakeLists.txt`)

- **`amx` / `amx_bf16` / `amx_int8`:** `-march=native -mamx-tile -mamx-bf16 -mamx-int8 -mavx512bf16 -mavx512vnni`
- **`avx512_bf16` / `avx512_vnni` / `avx512`:** 512-bit `zmm` registers with `vdpbf16ps` / `vpdpbusd`.
- **`avx2_vnni` / `avx2`:** `-mavx2 -mfma -mf16c` (+ `-mavxvnni`).
- **`amd`:** `-march=native -mtune=native` for AMD Zen1–Zen5.

---

## 2. ARM64 ISA Ladder (`CMakeLists.txt` & `android/app/src/main/cpp/CMakeLists.txt`)

- **`neon`:** `-march=armv8.2-a+fp16`
- **`neon_dotprod`:** `-march=armv8.2-a+dotprod+fp16` (`vdotq_s32` / `sdot`)
- **`neon_i8mm`:** `-march=armv8.6-a+dotprod+i8mm+bf16` (`vmmlaq_s32` / `smmla`, `vbfmmlaq_f32` / `bfmmla`) — used by `android/app/src/main/cpp/CMakeLists.txt` for flagship Android SoCs like Snapdragon 8 Elite (S25 Ultra).
- **`sve` / `sve2`:** `-march=armv8.2-a+sve+dotprod+fp16` and `-march=armv9-a+sve2+bf16+i8mm`.

---

## 3. Android Release & Thermal Optimization

1. **Release + `NDEBUG`:** `android/app/build.gradle.kts` signs `release` with debug keys for direct installation, and `android/app/src/main/cpp/CMakeLists.txt` defines `NDEBUG` with `-O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer`.
2. **Spin-Then-Park (`no_sleep_ = false` on `__ANDROID__`):** Prevents 7 background worker threads from spinning at 100% CPU while idle between messages, eliminating thermal throttling on mobile SoCs while keeping `kSpinIterations = 40000` for zero-latency wakeup during active token generation.

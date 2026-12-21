# drex/kernels/npu/qnn_htp: Qualcomm Hexagon HTP backend

**Files:** `qnn_htp_backend.cpp`.

Graph execution needs the QAIRT headers at build time (`DREX_QNN_SDK_ROOT`, sets `DREX_HAS_QNN_SDK=1`); runtime libraries come from the app's `jniLibs` (see `scripts/setup/windows/install_qnn_libs.bat` and `scripts/build/build_android.sh apk`). Compiled graphs are cached as `.qnnbin` in `DREX_NPU_CACHE_DIR`. `DREX_QNN_ACT` sets activation precision.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.

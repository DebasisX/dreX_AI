# tests/hal

Tests for [`drex/hal`](../../drex/hal/README.md). Binary `drex_test_hal` (ctest label `hal`).

**Covers:** every GPU/NPU backend: init/teardown, linear and attention parity per format, resident engines, device-lost fallback, QNN/OpenVINO/Hailo; each case skips when its device or driver is absent. `test_slots.cpp` serves several sequences at once on every resident engine with slots and compares each row with the same request alone, for every kernel the tuner may choose.

**Files:** test_backends.cpp, test_live_backends.cpp, test_slots.cpp. Run: `ctest --test-dir build -L hal` or `build/tests/hal/drex_test_hal --list`.

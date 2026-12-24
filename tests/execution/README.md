# tests/execution

Tests for [`drex/execution`](../../drex/execution/README.md). Binary `drex_test_execution` (ctest label `execution`).

**Covers:** runtime and C ABI, multi-device dispatcher, paged KV cache with copy-on-write, batching, weights prepared at load, serving under load.

**Files:** test_runtime.cpp, test_weight_prep.cpp, test_scheduler.cpp, test_speculation.cpp, test_dispatcher.cpp, test_paged_kv.cpp. Run: `ctest --test-dir build -L execution` or `build/tests/execution/drex_test_execution --list`.

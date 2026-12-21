# tests/profiler

Tests for [`drex/profiler`](../../drex/profiler/README.md). Binary `drex_test_profiler` (ctest label `profiler`).

**Covers:** profile schema round trip, v5/v6 compatibility, stale fingerprints, online calibrator, measured placement on six simulated machines.

**Files:** test_profile.cpp, test_profile_io.cpp. Run: `ctest --test-dir build -L profiler` or `build/tests/profiler/drex_test_profiler --list`.

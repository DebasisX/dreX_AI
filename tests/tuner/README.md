# tests/tuner

Tests for [`drex/tuner`](../../drex/tuner/README.md). Binary `drex_test_tuner` (ctest label `tuner`).

**Covers:** strategy records and store, promotion rules, roofline report (`test_strategy.cpp`, which also replays the archived profiles in `benchmarks/`); joint kernel search and the screened LM head (`test_tuner.cpp`); the full tuning cycle on a simulated model (`test_manager.cpp`); the profile a machine gets without `drex_probe` (`test_quick_profile.cpp`).

**Files:** test_strategy.cpp, test_tuner.cpp, test_manager.cpp, test_quick_profile.cpp. Run: `ctest --test-dir build -L tuner` or `build/tests/tuner/drex_test_tuner --list`.

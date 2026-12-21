# tests/planner

Tests for [`drex/planner`](../../drex/planner/README.md). Binary `drex_test_planner` (ctest label `planner`).

**Covers:** roofline water-filling, capacity-tiered GPU → NPU → CPU placement, `--hw-*` subsets, simulated phone / Pi + Hailo / laptop / server profiles.

**Files:** test_hetero_planner.cpp, test_planner_profiles.cpp. Run: `ctest --test-dir build -L planner` or `build/tests/planner/drex_test_planner --list`.

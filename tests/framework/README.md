# tests/framework: test framework

| File | What it does |
|---|---|
| `drex_test.hpp` | `DREX_TEST(name, "tags") { ... }` self-registration; `t.expect`, `t.near`, `t.skip`; binary options `--filter`, `--shard`, `--list`, `--json`; `fixture_dir()` (`DREX_TEST_FIXTURES`) |
| `main.cpp` | the shared `main` linked into every stage binary (except `drex_test_models`, which has its own) |
| `fixtures.hpp` | `CHECK`/`EXPECT` macros, live hardware singletons (`live_hw()`, `live_planner()`, `live_pool()`), a safetensors writer, a mock accelerator and simulated machine profiles |

See [tests/README.md](../README.md#adding-a-test).

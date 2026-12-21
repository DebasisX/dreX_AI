# Book 2: End-to-End Flow — From Disk & Hardware Probe to Token Output

This book traces the **exact execution path** through `dreX_AI`, naming the exact files, classes, and methods involved at every step.

---

## 1. Stage A: Hardware Probe → `drex_hw_profile.json` → `drex_compiled_config.hpp`

1. **Live Probe (`HardwareProfile::probe_live()` in `drex/profiler/hw_profile.cpp`):**
   - Reads CPU ISA flags (`CPUID`/`XGETBV` on x86, `getauxval` on ARM64), physical/logical cores, P-core vs E-core topology, L1d/L2/L3 cache sizes and associativity (`l1d_ways`, `l2_ways`), RAM, and NUMA nodes.
   - Calls `compute_roofline_metrics()` to compute `ridge_ai_bf16`, `ridge_ai_q8`, `ridge_batch_bf16`, `ridge_batch_q8`, and `machine_tier`.
2. **Autotuner (`tools/drex_probe.cpp` or `drex::run_device_profiler()` in `android/app/src/main/cpp/hw_profiler_bridge.hpp`):**
   - Sweeps `gemm_mr × gemm_nr`, `k_unroll`, `tile_mc × tile_kc`, `e_to_p_ratio`, `gemv_nr`, `optimal_gemv_threads`, `prefetch_distance_bytes`, `pack_b`, and `pack_vnni`.
   - Schema v6 stages add the thread-pool profile (barrier latency, steal sub-chunks), a `CpuDtypeKernelPolicy` per weight format, the `AttentionProfile` (Flash-GQA `B_c`, Split-KV thresholds, prefill chunk, attention GFLOP/s), deep per-accelerator tuning, dense + quantized contention, and a hardware/driver fingerprint.
   - Saves `drex_hw_profile.json` (`HardwareProfile::save_json()`). At runtime `DrexRuntime` compares the stored fingerprint with the live machine and warns once if it is stale.
   - On desktop/server builds, `HardwareProfile::emit_compiled_header()` can generate `drex_compiled_config.hpp`, which `drex/profiler/compiled_config.hpp` includes via `__has_include("drex_compiled_config.hpp")`.

---

## 2. Stage B: Runtime Initialization & Model Loading (`drex/execution/runtime.cpp`)

1. **`DrexRuntime::DrexRuntime(opts)`:**
   - Calls `register_qwen2_model()` so `ModelRegistry::instance()` knows how to construct `Qwen2Model`.
   - Loads `opts.hw_profile_path` via `HardwareProfile::load_json()` if present, else calls `HardwareProfile::probe_live()`.
   - Resolves `opts_.runtime_quant` (`WeightFormat`), `opts_.pack_b`, and `opts_.max_batch_size`.
   - Constructs `planner_ = std::make_unique<RuntimePlanner>(hw)` and `pool_ = std::make_unique<ThreadPool>(planner_->hw())`.
2. **`DrexRuntime::load_model(model_path)`:**
   - Calls `load_model_impl(model_path)`:
     - If `.gguf`: opens `GgufArchive::open(model_path, opts_.prefetch_mmap)` → `ModelConfig::from_gguf(*garch)` → `ModelRegistry::instance().create_from_gguf(...)`.
     - If directory: checks for `.gguf` + `config.json` or `SafetensorsArchive::open(...)`.
   - Inside `Qwen2Model::load(...)` (`drex/models/decoder.cpp`), weights are converted/packed into `QuantLinearWeight` arenas (`convert_and_pack_weight` in `quant_weights.hpp` / `pack_b.hpp`) and `KVCache` is allocated.

---

## 3. Stage C: Android / JNI Call Flow (`drex_jni.cpp` & `DrexViewModel.kt`)

1. User taps **Send** in `ChatScreen.kt` → `DrexViewModel.sendMessage(userText)` (`DrexViewModel.kt`).
2. `ChatRepository.buildChatMlPrompt(session)` formats the conversation into ChatML.
3. `DrexViewModel` launches a coroutine on `Dispatchers.IO` calling `DrexNativeEngine.nativeGenerateChat(prompt, maxNewTokens, temperature, callback)`.
4. In `android/app/src/main/cpp/drex_jni.cpp`:
   - `engine().tokenizer.encode(prompt)` tokenizes the prompt.
   - If `tokens.size() + 8 >= max_seq_len`, oldest tokens are trimmed.
   - `rt->reset()` clears `KVCache` sequence lengths.
   - `rt->prefill(tokens, sp)` runs Prefill and returns the first token `*first` (timed for `ttftMs`).
   - Loop calls `rt->decode_next(tok, sp)` until `max_new`, `stop_requested`, or `is_stop_token(tok)` / `is_eos(tok)`.
   - `BpeTokenizer::StreamDecoder::push()` decodes each token to UTF-8 and invokes `TokenCallback.onToken(piece)` via `to_jstring()`.
   - Returns JSON with `ttftMs`, `itlMs`, `prefillTokSec`, `decodeTokSec`, `promptTokens`, `generatedTokens`.

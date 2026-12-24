#include "drex/execution/runtime.hpp"
#include "drex/common/json_write.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/execution/c_api.h"
#include "drex/tuner/quick_profile.hpp"
#include "drex/tuner/strategy_store.hpp"
#include "drex/version.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <cstring>
#include <fstream>
#include <sstream>

namespace drex {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}


} // namespace

DrexRuntime::DrexRuntime(const RuntimeOptions& opts) : opts_(opts) {
    register_qwen2_model();

    HardwareProfile hw;
    if (!opts.hw_profile_path.empty() && std::filesystem::exists(opts.hw_profile_path)) {
        auto loaded = HardwareProfile::load_json(opts.hw_profile_path);
        if (loaded) { hw = std::move(*loaded); profile_from_json_ = true; }
        else        hw = HardwareProfile::probe_live();
    } else {
        hw = HardwareProfile::probe_live();
    }

    if (opts_.runtime_quant == WeightFormat::Empty) {
        opts_.runtime_quant = parse_weight_format(hw.target_dtype);
        if (opts_.runtime_quant == WeightFormat::Empty) {
            opts_.runtime_quant = default_compiled_weight_format();
        }
    }
    if (!opts.pack_b && hw.pack_b) opts_.pack_b = true;
    if (opts_.max_batch_size <= 1 && hw.batch_size > 1) opts_.max_batch_size = hw.batch_size;
    if (opts_.kv_dtype == KvCacheDtype::BF16) {
        if (const char* ekv = std::getenv("DREX_KV_DTYPE")) {
            opts_.kv_dtype = parse_kv_dtype(ekv);
        }
    }
    if (!opts_.enable_hetero) opts_.hw_mask = hal::kMaskCPU;
    opts_.hw_mask &= hal::kMaskAll;
    if (opts_.hw_mask == 0) opts_.hw_mask = hal::kMaskCPU;

    if (!profile_from_json_ && (opts_.hw_mask & (hal::kMaskGPU | hal::kMaskNPU)) != 0 && hw.accelerators.empty())
        (void)tuner::complete_profile(hw, opts_.hw_mask, opts_.tuning.cache_dir.empty() ? strategy::StrategyStore::default_root() : opts_.tuning.cache_dir,
                                      tune_mode() != strategy::TuneMode::Offline);

    planner_ = std::make_unique<RuntimePlanner>(hw);
    pool_    = std::make_unique<ThreadPool>(planner_->hw());

    // CPU-side fingerprint check right away (GPU driver is checked once backends are discovered)
    check_profile_staleness(nullptr);
    configure_hetero_hooks();
}

// A drex_hw_profile.json probed on other hardware, another OS kernel or another GPU driver is
// still loaded (its numbers are better than none), but every decision it drives may be off:
// warn once with the exact reason and the command that refreshes it. No automatic re-probe:
// a 35-50 s benchmark must never start implicitly inside an application.
void DrexRuntime::check_profile_staleness(const hal::IComputeBackend* primary_gpu) {
    if (!profile_from_json_) return;
    const auto& hw = planner_->hw();
    ProfileFingerprint live = HardwareProfile::live_fingerprint();
    if (primary_gpu) {
        live.primary_gpu_name   = primary_gpu->caps().name;
        live.primary_gpu_driver = primary_gpu->caps().driver_ver;
    }
    const std::string why = hw.fingerprint.stale_reason(live);
    if (why.empty()) return;
    profile_stale_reason_ = why;
    if (stale_warned_) return;
    stale_warned_ = true;
    if (std::getenv("DREX_QUIET_STALE_PROFILE")) return;
    std::fprintf(stderr,
                 "[drex] WARNING: hardware profile '%s' is stale: %s.\n"
                 "[drex]          Kernel / placement decisions may be suboptimal. Re-run: drex_probe --output %s\n",
                 opts_.hw_profile_path.string().c_str(), why.c_str(), opts_.hw_profile_path.string().c_str());
}

std::string DrexRuntime::calibration_summary() const {
    if (!hetero_planner_) return "CPU-only (no heterogeneous calibration active)";
    return hetero_planner_->calibration_summary();
}

void DrexRuntime::configure_hetero_hooks() {
    const auto& hw = planner_->hw();
    planner_->set_hetero_hook(nullptr, nullptr);
    planner_->set_flash_gqa_hook(nullptr, nullptr);
    planner_->set_hetero_planner_ptr(nullptr);
    planner_->set_cpu_vnni_hook(nullptr, nullptr);
    planner_->set_head_screen(nullptr);
    planner_->set_prefer_fused_cpu_hook(nullptr, nullptr);

    auto register_cpu_vnni = [&]() {
        if (prepares()) { planner_->set_cpu_vnni_hook(prepared_slots_, PreparedWeights::resolve_hook, true); return; }
        if (!hw.pack_vnni) return;
        if (!shard_cache_) shard_cache_ = std::make_unique<hal::WeightShardCache>();
        hetero_ctx_.cache = shard_cache_.get();
        planner_->set_cpu_vnni_hook(
            &hetero_ctx_,
            [](void* vctx, const void* vw, std::size_t M,
               const RuntimePlanner& pl, void* vpool) -> const void* {
                auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                auto* W   = static_cast<const QuantLinearWeight*>(vw);
                auto* p   = static_cast<ThreadPool*>(vpool);
                if (ctx && ctx->cache && hal::MultiDeviceDispatcher::should_use_cpu_vnni_shard(*W, M, pl)) {
                    if (const QuantLinearWeight* packed_cpu = ctx->cache->get_or_pack_cpu_shard(
                            *W, 0, W->rows, pl.hw().pack_b, true, 0, p)) {
                        return packed_cpu;
                    }
                }
                return vw;
            });
    };

    if ((opts_.hw_mask & (hal::kMaskGPU | hal::kMaskNPU)) == 0 || hw.accelerators.empty()) {
        if (hetero_planner_) hetero_planner_->set_allowed_mask(hal::kMaskCPU);
        hetero_ctx_.planner = nullptr;
        register_cpu_vnni();
        return;
    }

    auto& reg = hal::BackendRegistry::instance();
    reg.discover_all();

    // Push the probed per-device tuning (tiles, workgroups, image2d, chunk_m, per-dtype kernel
    // variants and GEMV->GEMM cutoffs) into every discovered backend so a fresh process runs the
    // probe's winners instead of compiled-in defaults.
    for (const auto& ap : hw.accelerators) {
        if (!ap.caps.available) continue;
        hal::IComputeBackend* b = reg.get(ap.caps.backend, ap.caps.device_index);
        if (!b) continue;
        hal::TunedAccelConfig cfg;
        cfg.profile     = ap;
        cfg.has_profile = true;
        for (std::size_t f = 0; f < kNumWeightFormats; ++f) {
            const char* key = weight_format_profile_key(static_cast<WeightFormat>(f));
            if (!key[0]) continue;
            const auto* dr = hw.find_dtype(key);
            if (!dr || !dr->gpu.tuned) continue;
            if (!dr->gpu.best_backend.empty() && !hal::backend_name_matches(dr->gpu.best_backend, ap.caps.backend)) continue;
            cfg.dtype[f] = dr->gpu;
        }
        b->apply_tuned_profile(cfg);
    }

    // Workload-specific GPU choice: the probe's per-dtype winner for the runtime dtype, else the
    // measured end-to-end score (decode BW + prefill GF/s + FlashAttention-2 GF/s).
    // Models re-select for their real weight format / head_dim at placement time.
    // The choice is kept in this runtime's planner, never in the process-wide registry.
    if (!hetero_planner_) hetero_planner_ = std::make_unique<hal::HeterogeneousPlanner>(hw);
    {
        auto registered = [](const hal::AcceleratorProfile& ap, void* vreg) -> bool {
            return static_cast<hal::BackendRegistry*>(vreg)->get(ap.caps.backend) != nullptr;
        };
        const WeightFormat ref_fmt = opts_.runtime_quant == WeightFormat::Empty ? WeightFormat::BF16 : opts_.runtime_quant;
        hetero_planner_->select_gpu_for_workload(ref_fmt, 0, registered, &reg);
    }
    check_profile_staleness(hal::selected_backend(*hetero_planner_, hal::DeviceClass::GPU));
    if (!shard_cache_)    shard_cache_    = std::make_unique<hal::WeightShardCache>();
    hetero_planner_->set_allowed_mask(opts_.hw_mask);

    if (hetero_planner_->gpu_allowed() || hetero_planner_->npu_allowed()) {
        // Keep model-level base weights raw so GPU/DirectML/NPU shards read zero-copy,
        // while WeightShardCache packs ONLY the CPU disjoint slice into Pack-B / VNNI!
        if (!hal::is_cpu_packed_format(opts_.runtime_quant)) {
            opts_.pack_b = false;
        }
        hetero_ctx_.planner = hetero_planner_.get();
        hetero_ctx_.cache   = shard_cache_.get();
        register_cpu_vnni();
        planner_->set_hetero_planner_ptr(hetero_planner_.get());
        planner_->set_prefer_fused_cpu_hook(
            &hetero_ctx_,
            [](void* vctx, std::size_t M, std::size_t N, std::size_t K, std::uint8_t fmt) -> bool {
                auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                if (!ctx || !ctx->planner) return true;
                const bool has_gpu = (hal::selected_backend(*ctx->planner, hal::DeviceClass::GPU) != nullptr);
                const bool has_npu = (hal::selected_backend(*ctx->planner, hal::DeviceClass::NPU) != nullptr);
                const auto plan = ctx->planner->plan_linear(
                    M, N, K, static_cast<WeightFormat>(fmt), has_gpu, has_npu);
                return !plan.uses_gpu() && !plan.uses_npu();
            });
        planner_->set_hetero_hook(
            &hetero_ctx_,
            [](void* vctx, void* vc, void* va, const void* vw, const float* bias,
               const RuntimePlanner& pl, void* vpool) {
                auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                auto* C   = static_cast<mdspan2d<bf16>*>(vc);
                auto* A   = static_cast<mdspan2d<const bf16>*>(va);
                auto* W   = static_cast<const QuantLinearWeight*>(vw);
                auto* p   = static_cast<ThreadPool*>(vpool);
                hal::MultiDeviceDispatcher::execute_linear_bf16_out(
                    *C, *A, *W, bias, pl, *p, ctx->planner, nullptr, nullptr, nullptr, ctx->cache);
            });

        // Wire 100% profile-guided Transfer-Aware Roofline GPU FlashAttention-2 offload
        if (hetero_planner_->gpu_allowed()) {
            planner_->set_flash_gqa_hook(
                &hetero_ctx_,
                [](void* vctx, void* vout, const void* vq, const void* vk, const void* vv,
                   std::size_t seq_q, std::size_t past_len, std::size_t max_seq,
                   std::size_t num_heads, std::size_t num_kv_heads, std::size_t head_dim) -> bool {
                    if (head_dim > 256 || seq_q == 0 || num_heads == 0 || num_kv_heads == 0) return false;
                    auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                    if (!ctx || !ctx->planner || !ctx->planner->gpu_allowed()) return false;

                    const auto& hw_ref = ctx->planner->hw();
                    const hal::AcceleratorProfile* gpu_prof = nullptr;
                    auto* gpu = hal::selected_backend(*ctx->planner, hal::DeviceClass::GPU);
                    if (!gpu || !gpu->is_available()) return false;
                    for (const auto& ap : hw_ref.accelerators) {
                        if (ap.caps.available && ap.caps.backend == gpu->kind() &&
                            ap.caps.device_index == gpu->caps().device_index) {
                            gpu_prof = &ap;
                            break;
                        }
                    }
                    if (!gpu_prof) return false;

                    // Measured roofline: CPU FlashGQA GF/s (stage 3) vs GPU FlashAttention-2 GF/s (stage 4)
                    // at this head_dim, plus the measured per-op staging cost of this execute_flash_gqa path.
                    const double avg_kv   = static_cast<double>(past_len) + 0.5 * static_cast<double>(seq_q);
                    const double flops    = 4.0 * static_cast<double>(seq_q) * static_cast<double>(num_heads)
                                          * avg_kv * static_cast<double>(head_dim);
                    const double q_bytes  = 2.0 * static_cast<double>(seq_q) * static_cast<double>(num_heads) * static_cast<double>(head_dim);
                    const double kv_bytes = 4.0 * static_cast<double>(num_kv_heads) * static_cast<double>(past_len + seq_q) * static_cast<double>(head_dim);
                    const double tot_bytes = q_bytes * 2.0 + kv_bytes;

                    const double cpu_attn_meas = hw_ref.attention.cpu_attn_gflops(head_dim);
                    double gpu_attn_meas = hal::HeterogeneousPlanner::accel_attn_gflops(*gpu_prof, head_dim);
                    if (gpu_attn_meas <= 0.0) gpu_attn_meas = hw_ref.attention.gpu_attn_gflops(head_dim);
                    const bool measured = cpu_attn_meas > 0.0 && gpu_attn_meas > 0.0;

                    const double cpu_scale = ctx->planner->compute_scale(hal::DeviceClass::CPU);
                    const double gpu_scale = ctx->planner->compute_scale(hal::DeviceClass::GPU);
                    const double derate    = gpu_prof->effective_derate();
                    const double cpu_gf = std::max(1.0, (cpu_attn_meas > 0.0 ? cpu_attn_meas : hw_ref.peak_gflops) * cpu_scale);
                    const double cpu_bw = std::max(1.0, hw_ref.mem_bw_gbps * ctx->planner->bw_scale(hal::DeviceClass::CPU));
                    const double t_cpu_us = std::max(flops / (cpu_gf * 1e3), tot_bytes / (cpu_bw * 1e3));

                    const double gpu_gf = std::max(1.0, (gpu_attn_meas > 0.0 ? gpu_attn_meas : gpu_prof->peak_fp32_gflops) * derate * gpu_scale);
                    const double gpu_bw = std::max(1.0, gpu_prof->mem_bw_gbps * derate * ctx->planner->bw_scale(hal::DeviceClass::GPU));
                    // Per-op execute_flash_gqa copies Q + the full max_seq K/V cache into temporary GPU buffers and reads Out back.
                    // Fixed cost: the measured device->host round trip (KV-export bench) when probed, else the legacy 150 us.
                    const double fixed_us = gpu_prof->kv_export_fixed_us > 0.0 ? gpu_prof->kv_export_fixed_us
                                          : (hw_ref.attention.gpu_kv_sync_fixed_us > 0.0 ? hw_ref.attention.gpu_kv_sync_fixed_us : 150.0);
                    const double full_kv_bytes = 4.0 * static_cast<double>(num_kv_heads) * static_cast<double>(max_seq) * static_cast<double>(head_dim);
                    double xfer_us = 0.0;
                    if (gpu_prof->caps.supports_zero_copy) {
                        const double xfer_bw = std::max(1.0, std::min(cpu_bw, gpu_bw));
                        xfer_us = (q_bytes * 3.0 + full_kv_bytes) / (xfer_bw * 1e3) + fixed_us;
                    } else {
                        const double d2h_meas = gpu_prof->d2h_bw_gbps > 0.0 ? gpu_prof->d2h_bw_gbps : gpu_prof->kv_export_bw_gbps;
                        const double h2d = std::max(1.0, gpu_prof->h2d_bw_gbps > 0.0 ? gpu_prof->h2d_bw_gbps : (d2h_meas > 0.0 ? d2h_meas : 12.0));
                        const double d2h = std::max(1.0, d2h_meas > 0.0 ? d2h_meas : h2d);
                        xfer_us = (q_bytes + full_kv_bytes) / (h2d * 1e3) + (q_bytes * 2.0) / (d2h * 1e3) + fixed_us;
                    }
                    const double t_gpu_us = gpu_prof->launch_latency_us + gpu_prof->sync_latency_us + xfer_us
                                          + std::max(flops / (gpu_gf * 1e3), tot_bytes / (gpu_bw * 1e3));

                    // Measured on both sides: offload whenever the GPU wins by the probe's 3 % noise margin.
                    // Unprobed: keep the conservative legacy rule (GPU must be >= 25 % faster).
                    const double margin = measured ? (1.0 / 1.03) : 0.75;
                    if (ctx->planner->cpu_allowed() && t_gpu_us >= t_cpu_us * margin) return false;

                    hal::FlashGqaDesc fd;
                    fd.Out          = static_cast<bf16*>(vout);
                    fd.Q            = static_cast<const bf16*>(vq);
                    fd.K_cache      = static_cast<const bf16*>(vk);
                    fd.V_cache      = static_cast<const bf16*>(vv);
                    fd.seq_q        = seq_q;
                    fd.past_len     = past_len;
                    fd.max_seq      = max_seq;
                    fd.num_heads    = num_heads;
                    fd.num_kv_heads = num_kv_heads;
                    fd.head_dim     = head_dim;
                    return static_cast<bool>(gpu->execute_flash_gqa(fd));
                });
        }
    }
}

void DrexRuntime::set_hw_mask(std::uint8_t mask) noexcept {
    mask &= hal::kMaskAll;
    if (mask == 0) mask = hal::kMaskCPU;
    opts_.hw_mask = mask;
    opts_.enable_hetero = (mask != hal::kMaskCPU);
    configure_hetero_hooks();
    if (model_) model_->invalidate_placement();
    if (draft_model_) draft_model_->invalidate_placement();
    // A plan made for another set of devices must not survive the change. Nothing is measured here.
    if (strategy_) {
        try {
            if (strategy_->report().mode != strategy::TuneMode::Off) strategy_->load_only(mask);
        } catch (...) { strategy_.reset(); model_->set_strategy(nullptr); planner_->clear_shape_policies(); }
    }
}

std::string DrexRuntime::placement_summary() const {
    if (model_) return model_->placement_summary(planner_.get());
    return "HW=" + hal::hw_mask_name(opts_.hw_mask);
}

Result<std::unique_ptr<IModel>> DrexRuntime::load_model_impl(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(model_path) && model_path.extension() == ".gguf") {
        auto garch = GgufArchive::open(model_path, opts_.prefetch_mmap);
        if (!garch) return std::unexpected(garch.error());
        auto cfg = ModelConfig::from_gguf(*garch);
        if (!cfg) return std::unexpected(cfg.error());
        return ModelRegistry::instance().create_from_gguf(
            *cfg, std::move(*garch), opts_.max_seq_len, opts_.pack_b, opts_.max_batch_size, pool_.get(), opts_.runtime_quant);
    }

    if (fs::is_directory(model_path)) {
        // Check if directory holds a .gguf checkpoint without safetensors
        fs::path found_gguf;
        bool has_safetensors = false;
        for (const auto& entry : fs::directory_iterator(model_path)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension();
            if (ext == ".safetensors") has_safetensors = true;
            else if (ext == ".gguf" && found_gguf.empty()) found_gguf = entry.path();
        }
        if (!has_safetensors && !found_gguf.empty()) {
            auto garch = GgufArchive::open(found_gguf, opts_.prefetch_mmap);
            if (!garch) return std::unexpected(garch.error());
            if (fs::exists(model_path / "config.json")) {
                auto cfg = ModelConfig::from_json_file(model_path / "config.json");
                if (!cfg) return std::unexpected(cfg.error());
                return ModelRegistry::instance().create_from_gguf(
                    *cfg, std::move(*garch), opts_.max_seq_len, opts_.pack_b, opts_.max_batch_size, pool_.get(), opts_.runtime_quant);
            }
            auto cfg = ModelConfig::from_gguf(*garch);
            if (!cfg) return std::unexpected(cfg.error());
            return ModelRegistry::instance().create_from_gguf(
                *cfg, std::move(*garch), opts_.max_seq_len, opts_.pack_b, opts_.max_batch_size, pool_.get(), opts_.runtime_quant);
        }
    }

    auto cfg_path = model_path / "config.json";
    auto cfg = ModelConfig::from_json_file(cfg_path);
    if (!cfg) return std::unexpected(cfg.error());
    return load_model_cfg_impl(*cfg, model_path);
}

Result<std::unique_ptr<IModel>> DrexRuntime::load_model_cfg_impl(
    const ModelConfig& cfg, const std::filesystem::path& weights_path)
{
    if (std::filesystem::is_regular_file(weights_path) && weights_path.extension() == ".gguf") {
        auto garch = GgufArchive::open(weights_path, opts_.prefetch_mmap);
        if (!garch) return std::unexpected(garch.error());
        return ModelRegistry::instance().create_from_gguf(
            cfg, std::move(*garch), opts_.max_seq_len, opts_.pack_b, opts_.max_batch_size, pool_.get(), opts_.runtime_quant);
    }

    auto archive = SafetensorsArchive::open(weights_path, opts_.prefetch_mmap);
    if (!archive) return std::unexpected(archive.error());
    return ModelRegistry::instance().create(cfg, std::move(*archive), opts_.max_seq_len,
                                            opts_.runtime_quant, pool_.get(),
                                            opts_.pack_b, opts_.max_batch_size);
}

bool DrexRuntime::prepares() const noexcept {
    if (opts_.prepare) return *opts_.prepare;
    const char* e = std::getenv("DREX_PREPARE");
    return !(e && (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0));
}

void DrexRuntime::prepare_weights(IModel& model, PreparedWeights& weights, const strategy::TuneOptions& tuning, strategy::TuneMode mode) {
    PreparedWeights::Options o;
    o.mode = mode;
    o.tuning = tuning;
    o.cpu_only = planner_->hetero_planner_ptr() == nullptr;
    weights.prepare(model, *planner_, *pool_, o);
    if (!weights.report().note.empty()) std::fprintf(stderr, "[drex] NOTE: %s\n", weights.report().note.c_str());
}

// One short request nobody sees: working memory, KV pages, device uploads and pipelines then exist before the first real one
void DrexRuntime::warm_up(IModel& model) {
    if (model.config().max_position_embeddings == 0 || model.vocab_size() < 2) return;
    std::vector<std::size_t> tokens(std::min<std::size_t>(64, std::max<std::size_t>(1, opts_.max_seq_len / 2)));
    for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = (i * 7919 + 1) % model.vocab_size();
    model.reset();
    if (auto t = model.prefill(tokens, SamplingParams{}, *planner_, *pool_); t && model.kv_seq_len() + 1 < opts_.max_seq_len)
        (void)model.decode_next(*t, SamplingParams{}, *planner_, *pool_);
    model.reset();
    if (hetero_planner_) hetero_planner_->reset_telemetry();
}

Status DrexRuntime::load_model(const std::filesystem::path& model_path) {
    const auto t0 = std::chrono::steady_clock::now();
    if (shard_cache_) shard_cache_->clear();
    auto m = load_model_impl(model_path);
    if (!m) return std::unexpected(m.error());
    prepared_.clear();
    ready_ = {ms_since(t0) / 1e3};
    strategy_.reset(); // refers to the model being replaced
    model_ = std::move(*m);
    return start_strategy();
}

Status DrexRuntime::load_model(const ModelConfig& cfg, const std::filesystem::path& weights_path) {
    const auto t0 = std::chrono::steady_clock::now();
    if (shard_cache_) shard_cache_->clear();
    auto m = load_model_cfg_impl(cfg, weights_path);
    if (!m) return std::unexpected(m.error());
    prepared_.clear();
    ready_ = {ms_since(t0) / 1e3};
    strategy_.reset();
    model_ = std::move(*m);
    return start_strategy();
}

strategy::TuneMode DrexRuntime::tune_mode() const {
    if (opts_.tune) return *opts_.tune;
    if (const char* e = std::getenv("DREX_TUNE"); e && e[0]) {
        if (const auto m = strategy::parse_tune_mode(e)) return *m;
        std::fprintf(stderr, "[drex] WARNING: DREX_TUNE='%s' is not auto, quick, deep, offline, verify or off; using auto\n", e);
    }
    return strategy::TuneMode::Auto;
}

Status DrexRuntime::start_strategy() {
    if (opts_.kv_dtype != KvCacheDtype::BF16) model_->set_kv_dtype(opts_.kv_dtype);
    const strategy::TuneMode mode = tune_mode();
    auto tuning = opts_.tuning;
    if (const char* hint = std::getenv("DREX_EXPECTED_DECODE_STEPS"); hint && *hint) {
        std::size_t steps = 0;
        const char* end = hint + std::char_traits<char>::length(hint);
        const auto parsed = std::from_chars(hint, end, steps);
        if (parsed.ec == std::errc{} && parsed.ptr == end && steps > 0)
            tuning.expected_decode_steps = steps;
    }
    auto t = std::chrono::steady_clock::now();
    const auto lap = [&](double& s) { s = ms_since(t) / 1e3; t = std::chrono::steady_clock::now(); };
    if (prepares()) prepare_weights(*model_, prepared_, tuning, mode);
    lap(ready_.prepare_s);
    strategy_ = std::make_unique<strategy::StrategyManager>(*model_, *planner_, *pool_, hetero_planner_.get(),
                                                            opts_.hw_mask, tuning);
    Status st = tune(mode);
    lap(ready_.tune_s);
    if (st && prepares()) {
        const auto* plan = strategy_->active();
        prepared_.settle(*model_, *pool_, !plan || plan->plan.placement != strategy::Placement::GpuResident);
        warm_up(*model_);
    }
    lap(ready_.warm_up_s);
    at_ready_ = SetupWork::now();
    return st;
}

Status DrexRuntime::tune(strategy::TuneMode mode) {
    if (!strategy_) return fail(ErrorCode::NotInitialized, "No model loaded");
    drift_reported_ = false;
    auto st = strategy_->start(mode);
    // Trials must not steer later decisions: the calibrator starts from the profile again
    if (hetero_planner_ && strategy_->report().measured) {
        hetero_planner_->calibrator().reset();
        hetero_planner_->reset_telemetry();
    }
    return st;
}

std::string DrexRuntime::strategy_report() const {
    return strategy_ ? json::dump(strategy_->report_json()) : std::string("{}");
}

Status DrexRuntime::begin_request(std::size_t prompt_tokens, std::size_t outputs) {
    if (!strategy_ || model_->kv_seq_len() != 0) return {}; // mid-sequence: the KV cache belongs to the current plan
    check_drift();
    return strategy_->select_request(prompt_tokens, outputs);
}

void DrexRuntime::note_prefill(std::size_t tokens, double ms) noexcept {
    if (strategy_) {
        strategy_->monitor().on_prefill(tokens, ms);
        strategy_->complete_prefill(tokens);
    }
}

void DrexRuntime::note_decode(double ms) noexcept {
    if (strategy_) strategy_->monitor().on_decode(model_->kv_seq_len(), ms);
}

void DrexRuntime::check_drift() {
    if (drift_reported_ || !strategy_->monitor().drifted()) return;
    drift_reported_ = true;
    strategy_->note_drift(strategy_->monitor().reason());
}

namespace {
// A draft model has to use the same token ids. Sizes may differ a little: some checkpoints of one family pad their vocabulary.
bool same_vocabulary(const IModel& a, const IModel& b) noexcept {
    const std::size_t x = a.vocab_size(), y = b.vocab_size();
    return (x > y ? x - y : y - x) <= 128;
}
} // namespace

Status DrexRuntime::start_draft(std::unique_ptr<IModel> model) {
    if (model_ && !same_vocabulary(*model_, *model)) {
        return fail(ErrorCode::InvalidArgument, "The draft model has another vocabulary (" + std::to_string(model->vocab_size()) + " tokens, not " +
                                                std::to_string(model_->vocab_size()) + "): it cannot guess for this model");
    }
    draft_prepared_.clear();
    draft_model_ = std::move(model);
    if (opts_.kv_dtype != KvCacheDtype::BF16) draft_model_->set_kv_dtype(opts_.kv_dtype);
    if (prepares()) {
        prepare_weights(*draft_model_, draft_prepared_, opts_.tuning, opts_.tune.value_or(strategy::TuneMode::Auto));
        draft_prepared_.settle(*draft_model_, *pool_, true);
        warm_up(*draft_model_);
        if (model_) warm_up(*model_); // loading the draft model dropped the main model's device copies
    }
    at_ready_ = SetupWork::now();
    return {};
}

Status DrexRuntime::load_draft_model(const std::filesystem::path& draft_model_path) {
    if (shard_cache_) shard_cache_->clear();
    auto dm = load_model_impl(draft_model_path);
    if (!dm) return std::unexpected(dm.error());
    return start_draft(std::move(*dm));
}

Status DrexRuntime::load_draft_model(const ModelConfig& cfg, const std::filesystem::path& weights_path) {
    if (shard_cache_) shard_cache_->clear();
    auto dm = load_model_cfg_impl(cfg, weights_path);
    if (!dm) return std::unexpected(dm.error());
    return start_draft(std::move(*dm));
}

Result<std::size_t> DrexRuntime::prefill(std::span<const std::size_t> tokens,
                                        const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (hetero_planner_) hetero_planner_->reset_telemetry();
    if (auto st = begin_request(tokens.size()); !st) return std::unexpected(st.error());
    const bool fresh = model_->kv_seq_len() == 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto r = model_->prefill(tokens, sampling, *planner_, *pool_);
    if (r && fresh) note_prefill(tokens.size(), ms_since(t0));
    return r;
}

Result<std::vector<std::size_t>> DrexRuntime::prefill_batch(
    std::span<const std::span<const std::size_t>> sequences,
    const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (hetero_planner_) hetero_planner_->reset_telemetry();
    if (!sequences.empty()) {
        if (auto st = begin_request(sequences[0].size()); !st) return std::unexpected(st.error());
    }
    const bool single = sequences.size() == 1 && model_->kv_seq_len() == 0;
    auto result = model_->prefill_batch(sequences, sampling, *planner_, *pool_);
    if (result && single && strategy_) strategy_->complete_prefill(sequences.front().size());
    return result;
}

Result<std::size_t> DrexRuntime::prefill_multimodal(std::span<const std::size_t> tokens,
                                                   mdspan2d<const bf16> image_patches,
                                                   std::array<std::size_t, 3> grid_thw,
                                                   const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (auto st = begin_request(tokens.size()); !st) return std::unexpected(st.error());
    return model_->prefill_multimodal(tokens, image_patches, grid_thw, sampling, *planner_, *pool_);
}

Result<std::size_t> DrexRuntime::decode_next(std::size_t token_id,
                                            const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (strategy_ && !strategy_->allow_decode())
        return fail(ErrorCode::InvalidArgument, "Decode outside prepared request");
    const auto t0 = std::chrono::steady_clock::now();
    auto r = model_->decode_next(token_id, sampling, *planner_, *pool_);
    if (r) note_decode(ms_since(t0));
    return r;
}

Result<std::vector<std::size_t>> DrexRuntime::decode_batch(
    std::span<const std::size_t> tokens,
    const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    return model_->decode_batch(tokens, sampling, *planner_, *pool_);
}

Result<std::vector<std::size_t>> DrexRuntime::forward_paged_batch(
    std::span<const std::size_t> tokens_packed,
    std::span<const std::size_t> seq_lens,
    std::span<const std::size_t> past_lens,
    std::span<const std::uint32_t> block_tables,
    std::size_t max_blocks_per_seq,
    PagedKVCache& paged_kv,
    std::span<const SamplingParams> sampling,
    std::span<ServedSequence* const> sequences)
{
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    // Plans change only when no sequence is in flight
    if (sequences.empty() && strategy_ && std::all_of(past_lens.begin(), past_lens.end(), [](std::size_t p) { return p == 0; }))
        strategy_->on_server_batch();
    return model_->forward_paged_batch(
        tokens_packed, seq_lens, past_lens, block_tables, max_blocks_per_seq,
        paged_kv, sampling, sequences, *planner_, *pool_);
}

void DrexRuntime::begin_server_batch() { if (strategy_) strategy_->on_server_batch(); }
void DrexRuntime::serving_is_ready() { if (strategy_) strategy_->save_server_kernels(); }

Result<std::vector<std::vector<std::size_t>>> DrexRuntime::generate_batch(
    std::span<const std::span<const std::size_t>> prompt_sequences,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    GenerationStats* out_stats)
{
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    const std::size_t B = prompt_sequences.size();
    if (B == 0) return std::vector<std::vector<std::size_t>>{};
    if (B == 1) {
        auto r = generate(prompt_sequences[0], max_new_tokens, sampling, nullptr, out_stats);
        if (!r) return std::unexpected(r.error());
        return std::vector<std::vector<std::size_t>>{std::move(*r)};
    }

    model_->reset();
    if (hetero_planner_) hetero_planner_->reset_telemetry();
    using clock = std::chrono::steady_clock;
    if (auto st = begin_request(prompt_sequences[0].size(), max_new_tokens); !st) return std::unexpected(st.error());
    auto t0 = clock::now();
    auto first = model_->prefill_batch(prompt_sequences, sampling, *planner_, *pool_);
    auto t1 = clock::now();
    if (!first) return std::unexpected(first.error());

    std::size_t prompt_tok_sum = 0;
    for (const auto& s : prompt_sequences) prompt_tok_sum += s.size();

    std::vector<std::vector<std::size_t>> outputs(B);
    std::vector<std::size_t> cur_tokens(B);
    std::vector<bool> done(B, false);
    std::size_t gen_tok_sum = 0;

    if (max_new_tokens > 0) {
        for (std::size_t b = 0; b < B; ++b) {
            cur_tokens[b] = (*first)[b];
            outputs[b].push_back(cur_tokens[b]);
            ++gen_tok_sum;
            if (model_->is_eos(cur_tokens[b])) done[b] = true;
        }
    }

    auto d0 = clock::now();
    for (std::size_t step = 1; step < max_new_tokens; ++step) {
        bool all_done = true;
        for (std::size_t b = 0; b < B; ++b) if (!done[b]) all_done = false;
        if (all_done) break;

        auto nxt = model_->decode_batch(cur_tokens, sampling, *planner_, *pool_);
        if (!nxt) return std::unexpected(nxt.error());
        for (std::size_t b = 0; b < B; ++b) {
            if (done[b]) continue;
            cur_tokens[b] = (*nxt)[b];
            outputs[b].push_back(cur_tokens[b]);
            ++gen_tok_sum;
            if (model_->is_eos(cur_tokens[b])) done[b] = true;
        }
    }
    auto d1 = clock::now();

    if (out_stats) {
        *out_stats = GenerationStats{};
        out_stats->prompt_tokens    = prompt_tok_sum;
        out_stats->generated_tokens = gen_tok_sum;
        out_stats->prefill_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->decode_ms        = std::chrono::duration<double, std::milli>(d1 - d0).count();
        out_stats->active_hw_mask   = opts_.hw_mask;
        if (hetero_planner_) {
            out_stats->gpu_ops     = hetero_planner_->gpu_ops();
            out_stats->total_ops   = hetero_planner_->total_ops();
            out_stats->gpu_row_pct = hetero_planner_->gpu_row_pct();
        }
    }
    return outputs;
}

Result<std::vector<std::size_t>> DrexRuntime::generate(
    std::span<const std::size_t> prompt_tokens,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    const std::function<void(std::size_t)>& on_token,
    GenerationStats* out_stats)
{
    static const bool env_on = [] { const char* e = std::getenv("DREX_SPECULATE"); return e == nullptr || std::string_view(e) != "off"; }();
    // Devices may round a step of several rows differently, so there it has to be asked for (or a draft model loaded)
    const bool on = draft_model_ != nullptr || (opts_.speculate.value_or(env_on) && serves_on_cpu());
    return generate_loop(prompt_tokens, max_new_tokens, sampling, SpeculativeParams{on, 0}, on_token, out_stats);
}

Result<std::vector<std::size_t>> DrexRuntime::generate_speculative(
    std::span<const std::size_t> prompt_tokens,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    const SpeculativeParams& spec,
    const std::function<void(std::size_t)>& on_token,
    GenerationStats* out_stats)
{
    return generate_loop(prompt_tokens, max_new_tokens, sampling, spec, on_token, out_stats);
}

namespace {

// Guesses from a small model that follows the same text. It reads new tokens only when it is asked to guess.
class ModelDrafter {
public:
    ModelDrafter(IModel& model, std::size_t vocab, const RuntimePlanner& planner, ThreadPool& pool, std::size_t max_seq_len, double& step_s, double& read_s)
        : model_(model), vocab_(vocab), planner_(planner), pool_(pool), max_seq_len_(max_seq_len), step_s_(step_s), read_s_(read_s) {
        model_.reset();
        model_.track_confidence(true);
    }
    ~ModelDrafter() { model_.track_confidence(false); }

    // Tokens per second to expect from guessing with this model. The text it has not read yet costs time too, once: short answers
    // to long prompts may not be worth it. `text`: tokens so far, `left`: tokens that may still come.
    double expected_speed(const StepCost& cost, std::size_t most, std::size_t text, std::size_t left) const noexcept {
        const double p = sure_.rate(0.7);
        const double reading = static_cast<double>(text - read_) * (read_s_ > 0.0 ? read_s_ : step_s_ / 8.0) / static_cast<double>(std::min(left, kLikelyAnswer));
        double tokens = 1.0, right = 1.0, best = 0.0;
        for (std::size_t n = 1; n <= most; ++n) {
            tokens += right *= p;
            best = std::max(best, tokens / (cost.estimate(1 + n) + static_cast<double>(n) * step_s_ + tokens * reading));
        }
        return best;
    }
    // Goes on while the next guess is likely to earn more than its time
    Status propose(std::span<const std::size_t> text, const StepCost& cost, std::size_t most, std::vector<Guess>& out) {
        out.clear();
        double tokens = 1.0, right = 1.0, spent = 0.0;
        for (std::size_t n = 0; n < most && text.size() + n < max_seq_len_; ++n) {
            const double check = std::max(0.0, cost.estimate(2 + n) - cost.estimate(1 + n));
            const double speed = tokens / (cost.estimate(1 + n) + spent);
            if (n > 0 && right * sure_.rate(0.7) <= speed * (check + step_s_)) break;
            const std::span<const std::size_t> fresh = n == 0 ? text.subspan(read_) : std::span<const std::size_t>(&out.back().token, 1);
            if (std::any_of(fresh.begin(), fresh.end(), [&](std::size_t t) { return t >= model_.vocab_size(); })) break;
            const auto t0 = std::chrono::steady_clock::now();
            auto tok = fresh.size() == 1 ? model_.decode_next(fresh[0], {}, planner_, pool_) : model_.prefill(fresh, {}, planner_, pool_);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!tok) return std::unexpected(tok.error());
            if (fresh.size() >= 32) read_s_ = sec / static_cast<double>(fresh.size());
            if (fresh.size() == 1) step_s_ = step_s_ > 0.0 ? 0.8 * step_s_ + 0.2 * std::min(sec, 2.0 * step_s_) : sec;
            read_ += fresh.size();
            if (*tok >= vocab_) break;
            spent += step_s_;
            const float says = model_.confidence();
            const auto kind = says < 0.0f ? kKinds : std::min<std::uint32_t>(static_cast<std::uint32_t>(says * kKinds), kKinds - 1);
            right *= rates_[kind].rate(says < 0.0f ? 0.7 : says);
            if (n > 0 && right <= speed * check) break; // checking it costs more than it is worth
            out.push_back({*tok, right, kind});
            tokens += right;
            if (model_.is_eos(*tok)) break;
        }
        return {};
    }
    void judged(std::span<const Guess> checked, std::size_t right) noexcept {
        for (std::size_t j = 0; j < checked.size() && j <= right; ++j) { rates_[checked[j].kind].add(j < right); sure_.add(j < right); }
    }
    // Only the first `tokens` it has read are still part of the text
    void keep(std::size_t tokens) noexcept {
        if (read_ <= tokens) return;
        read_ = tokens;
        model_.rewind(tokens);
    }

private:
    static constexpr std::size_t kLikelyAnswer = 256; // tokens, when the limit is far away
    static constexpr std::uint32_t kKinds = 10; // by the probability the model gives its guess; one more for "unknown"
    IModel& model_;
    std::size_t vocab_ = 0; // of the main model
    const RuntimePlanner& planner_;
    ThreadPool& pool_;
    std::size_t max_seq_len_ = 0, read_ = 0;
    double& step_s_;
    double& read_s_; // per token of a longer text
    std::array<HitRate, kKinds + 1> rates_{};
    HitRate sure_;
};

} // namespace

Result<std::vector<std::size_t>> DrexRuntime::generate_loop(
    std::span<const std::size_t> prompt_tokens,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    const SpeculativeParams& spec,
    const std::function<void(std::size_t)>& on_token,
    GenerationStats* out_stats)
{
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    model_->reset();
    if (hetero_planner_) hetero_planner_->reset_telemetry();
    if (auto st = begin_request(prompt_tokens.size(), max_new_tokens); !st) return std::unexpected(st.error());

    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clock::now();
    auto first = model_->prefill(prompt_tokens, sampling, *planner_, *pool_);
    const auto t1 = clock::now();
    if (!first) return std::unexpected(first.error());
    note_prefill(prompt_tokens.size(), ms(t0, t1));

    std::vector<std::size_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<double> itls;
    itls.reserve(max_new_tokens);
    std::size_t proposed = 0, accepted = 0, verify_steps = 0;

    const bool guess = spec.enabled && model_->supports_speculative() && max_new_tokens > 2;
    LookupDrafter lookup;
    std::optional<ModelDrafter> drafter;
    std::vector<std::size_t> text;   // prompt and output; only kept for a draft model
    std::vector<Guess> guesses;
    std::vector<double> right;
    std::vector<std::size_t> feed;
    if (guess) {
        lookup.start(prompt_tokens);
        if (draft_model_ != nullptr && draft_model_->supports_speculative() && same_vocabulary(*model_, *draft_model_)) {
            drafter.emplace(*draft_model_, model_->vocab_size(), *planner_, *pool_, opts_.max_seq_len, draft_step_s_, draft_read_s_);
            text.assign(prompt_tokens.begin(), prompt_tokens.end());
        }
    }
    // False = this was the last one
    const auto take = [&](std::size_t tok) {
        generated.push_back(tok);
        if (guess) lookup.push(tok);
        if (drafter) text.push_back(tok);
        if (on_token) on_token(tok);
        return generated.size() < max_new_tokens && !model_->is_eos(tok);
    };

    bool more = max_new_tokens > 0 && take(*first);
    const auto d0 = clock::now();
    while (more) {
        const auto s0 = clock::now();
        const std::size_t before = model_->kv_seq_len();
        bool from_model = false;
        std::size_t count = 0;
        if (guess && before + 2 < opts_.max_seq_len) {
            std::size_t most = std::min({kMaxGuesses, max_new_tokens - generated.size() - 1, opts_.max_seq_len - before - 2});
            if (spec.draft_k > 0) most = std::min(most, spec.draft_k);
            lookup.propose(most, guesses);
            right.clear();
            double tokens = 1.0;
            for (const Guess& g : guesses) right.push_back(g.right);
            count = guesses_worth_checking(step_cost_, 1, right);
            for (std::size_t j = 0; j < count; ++j) tokens += right[j];
            if (drafter && most > 0 && drafter->expected_speed(step_cost_, most, text.size(), max_new_tokens - generated.size()) > tokens / step_cost_.estimate(1 + count)) {
                if (auto st = drafter->propose(text, step_cost_, most, guesses); !st) return std::unexpected(st.error());
                from_model = true;
                count = guesses.size();
            }
            guesses.resize(count);
        }
        const auto s1 = clock::now();
        if (count == 0) {
            auto next = model_->decode_next(generated.back(), sampling, *planner_, *pool_);
            const auto s2 = clock::now();
            if (!next) return std::unexpected(next.error());
            note_decode(ms(s1, s2));
            step_cost_.observe(1, ms(s1, s2) / 1e3);
            itls.push_back(ms(s0, s2));
            more = take(*next);
            continue;
        }
        feed.assign(1, generated.back());
        for (const Guess& g : guesses) feed.push_back(g.token);
        auto next = model_->forward_verify_batch(feed, sampling, *planner_, *pool_);
        const auto s2 = clock::now();
        if (!next) return std::unexpected(next.error());
        step_cost_.observe(feed.size(), ms(s1, s2) / 1e3);
        const std::size_t hits = next->size() - 1; // the last one is not its guess, or comes after all of them
        proposed += count;
        accepted += hits;
        ++verify_steps;
        if (from_model) drafter->judged(guesses, hits);
        else            lookup.judged(guesses, hits);
        model_->rewind(before + next->size());
        for (std::size_t i = 0; i < next->size() && more; ++i) {
            itls.push_back(i == 0 ? ms(s0, s2) : 0.0); // the tokens of one step arrive together
            more = take((*next)[i]);
        }
        if (drafter) drafter->keep(prompt_tokens.size() + generated.size() - 1); // the last token is new to it
    }
    const auto d1 = clock::now();

    if (out_stats) {
        *out_stats = GenerationStats{};
        out_stats->prompt_tokens    = prompt_tokens.size();
        out_stats->generated_tokens = generated.size();
        out_stats->draft_proposed   = proposed;
        out_stats->draft_accepted   = accepted;
        out_stats->verify_steps     = verify_steps;
        out_stats->prefill_ms       = ms(t0, t1);
        out_stats->decode_ms        = ms(d0, d1);
        out_stats->active_hw_mask   = opts_.hw_mask;
        if (!itls.empty()) {
            std::sort(itls.begin(), itls.end());
            out_stats->itl_p50_ms = itls[itls.size() / 2];
            out_stats->itl_p95_ms = itls[std::min(itls.size() - 1, (itls.size() * 95) / 100)];
        }
        if (hetero_planner_) {
            out_stats->gpu_ops     = hetero_planner_->gpu_ops();
            out_stats->total_ops   = hetero_planner_->total_ops();
            out_stats->gpu_row_pct = hetero_planner_->gpu_row_pct();
        }
    }
    return generated;
}

Result<aligned_vector<float>> DrexRuntime::forward_logits(std::span<const std::size_t> tokens) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (auto st = begin_request(tokens.size()); !st) return std::unexpected(st.error());
    const bool fresh = model_->kv_seq_len() == 0;
    auto result = model_->forward_logits(tokens, *planner_, *pool_);
    if (result && fresh && strategy_) strategy_->complete_prefill(tokens.size());
    return result;
}

void DrexRuntime::reset() noexcept {
    if (model_) model_->reset();
    if (draft_model_) draft_model_->reset();
    if (hetero_planner_) hetero_planner_->reset_telemetry();
}

} // namespace drex

// ============================================================================
// C ABI Implementation
// ============================================================================
struct drex_runtime_handle {
    std::unique_ptr<drex::DrexRuntime> rt;
    std::string last_error;
    drex::GenerationStats last_stats{};
};

struct drex_image_handle {
    std::unique_ptr<drex::QwenImagePipeline> pipe;
    std::string last_error;
};

template <typename Handle, typename R, typename Fn>
static R drex_c_guard(Handle* h, R err_val, Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::exception& e) {
        if (h) h->last_error = e.what();
        return err_val;
    } catch (...) {
        if (h) h->last_error = "Unknown C++ exception";
        return err_val;
    }
}

extern "C" {

static drex::SamplingParams to_cpp_sampling(const drex_sampling_params_t* s) noexcept {
    drex::SamplingParams sp;
    if (!s) return sp;
    sp.temperature    = s->temperature;
    sp.top_k          = s->top_k;
    sp.top_p          = s->top_p;
    sp.min_p          = s->min_p;
    sp.repeat_penalty = s->repeat_penalty > 0.0f ? s->repeat_penalty : 1.0f;
    sp.repeat_last_n  = s->repeat_last_n;
    sp.seed           = s->seed;
    sp.presence_penalty  = s->presence_penalty;
    sp.frequency_penalty = s->frequency_penalty;
    return sp;
}

DREX_API drex_sampling_params_t drex_sampling_default(void) {
    drex_sampling_params_t s;
    s.temperature    = 0.0f;
    s.top_k          = 40u;
    s.top_p          = 0.9f;
    s.min_p          = 0.0f;
    s.repeat_penalty = 1.0f;
    s.repeat_last_n  = 64u;
    s.seed           = 42ull;
    s.presence_penalty  = 0.0f;
    s.frequency_penalty = 0.0f;
    return s;
}

DREX_API drex_runtime_t* drex_create(const char* hw_profile_json_path, size_t max_seq_len) {
    return drex_create_v2(hw_profile_json_path, max_seq_len, 0, nullptr, -1, DREX_HW_ALL);
}

DREX_API drex_runtime_t* drex_create_ex(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b) {
    return drex_create_v2(hw_profile_json_path, max_seq_len, max_batch_size, target_dtype, pack_b, DREX_HW_ALL);
}

DREX_API drex_runtime_t* drex_create_v2(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b, uint8_t hw_mask) {
    try {
        auto* h = new drex_runtime_handle();
        drex::RuntimeOptions opts;
        if (hw_profile_json_path && hw_profile_json_path[0] != '\0') {
            opts.hw_profile_path = hw_profile_json_path;
        }
        opts.max_seq_len = max_seq_len > 0 ? max_seq_len : 2048;
        if (max_batch_size > 0) opts.max_batch_size = max_batch_size;
        if (target_dtype && target_dtype[0] != '\0') {
            opts.runtime_quant = drex::parse_weight_format(target_dtype);
        }
        if (pack_b >= 0) opts.pack_b = (pack_b != 0);
        opts.hw_mask = (hw_mask & DREX_HW_ALL) ? static_cast<std::uint8_t>(hw_mask & DREX_HW_ALL) : DREX_HW_CPU;
        opts.enable_hetero = (opts.hw_mask != DREX_HW_CPU);
        h->rt = std::make_unique<drex::DrexRuntime>(opts);
        return h;
    } catch (...) {
        return nullptr;
    }
}

DREX_API int drex_set_hw_mask(drex_runtime_t* h, uint8_t hw_mask) {
    if (!h || !h->rt) return -1;
    return drex_c_guard(h, -1, [&]() {
        h->rt->set_hw_mask(hw_mask);
        return 0;
    });
}

DREX_API uint8_t drex_get_hw_mask(drex_runtime_t* h) {
    if (!h || !h->rt) return DREX_HW_CPU;
    return h->rt->hw_mask();
}

DREX_API int drex_get_placement_summary(drex_runtime_t* h, char* out_buf, size_t buf_size) {
    if (!h || !h->rt) return -1;
    return drex_c_guard(h, -1, [&]() {
        std::string s = h->rt->placement_summary();
        if (!out_buf || buf_size == 0) return static_cast<int>(s.size());
        std::size_t n = std::min(s.size(), buf_size - 1);
        std::memcpy(out_buf, s.data(), n);
        out_buf[n] = '\0';
        return static_cast<int>(n);
    });
}

static int copy_text(const std::string& s, char* out_buf, size_t buf_size) {
    if (out_buf && buf_size > 0) {
        const std::size_t n = std::min(s.size(), buf_size - 1);
        std::memcpy(out_buf, s.data(), n);
        out_buf[n] = '\0';
    }
    return static_cast<int>(s.size());
}

DREX_API int drex_set_tune_options(drex_runtime_t* h, const drex_tune_options_t* o) {
    if (!h || !h->rt) return -1;
    return drex_c_guard(h, -1, [&]() {
        constexpr std::size_t kFirstVersion = offsetof(drex_tune_options_t, cache_dir) + sizeof(const char*);
        if (!o || o->struct_size < kFirstVersion) { h->last_error = "drex_tune_options_t: struct_size is not set"; return -1; }
        std::optional<drex::strategy::TuneMode> mode;
        if (o->mode && o->mode[0]) {
            mode = drex::strategy::parse_tune_mode(o->mode);
            if (!mode) { h->last_error = std::string("Unknown tuning mode: ") + o->mode; return -1; }
        }
        drex::strategy::TuneOptions t;
        if (o->startup_budget_s > 0.0) t.startup_budget_s = o->startup_budget_s;
        if (o->deep_budget_s > 0.0)    t.deep_budget_s    = o->deep_budget_s;
        if (o->prompt_tokens > 0)      t.prompt_tokens    = o->prompt_tokens;
        if (o->cache_dir && o->cache_dir[0]) t.cache_dir = o->cache_dir;
        if (o->struct_size >= offsetof(drex_tune_options_t, expected_decode_steps) + sizeof(size_t) &&
            o->expected_decode_steps) t.expected_decode_steps = o->expected_decode_steps;
        if (o->struct_size >= offsetof(drex_tune_options_t, prepare_count) + sizeof(size_t) && o->prepare_count) {
            if (!o->prepare_lengths || o->prepare_count > 1024) {
                h->last_error = "Invalid preparation lengths"; return -1;
            }
            t.prepare_lengths.assign(o->prepare_lengths, o->prepare_lengths + o->prepare_count);
        }
        if (o->struct_size >= offsetof(drex_tune_options_t, benchmark_pin) + sizeof(const char*) &&
            o->benchmark_pin) t.benchmark_pin = o->benchmark_pin;
        if (o->struct_size >= offsetof(drex_tune_options_t, validation_vocab) + sizeof(size_t) &&
            (o->validation_count || o->validation_vocab)) {
            if (!o->validation_tokens || !o->validation_count || !o->validation_logits || !o->validation_vocab ||
                o->validation_count > (1u << 20) || o->validation_vocab > (1u << 24)) {
                h->last_error = "Invalid validation example"; return -1;
            }
            t.validation_tokens.assign(o->validation_tokens, o->validation_tokens + o->validation_count);
            t.validation_logits.assign(o->validation_logits, o->validation_logits + o->validation_vocab);
        }
        h->rt->set_tuning(mode, std::move(t));
        return 0;
    });
}

DREX_API int drex_tune(drex_runtime_t* h, const char* mode) {
    if (!h || !h->rt || !mode) return -1;
    return drex_c_guard(h, -1, [&]() {
        const auto m = drex::strategy::parse_tune_mode(mode);
        if (!m) { h->last_error = std::string("Unknown tuning mode: ") + mode; return -1; }
        if (auto st = h->rt->tune(*m); !st) { h->last_error = st.error().message; return -1; }
        return 0;
    });
}

DREX_API int drex_cancel_tuning(drex_runtime_t* h) {
    if (!h || !h->rt) return -1;
    h->rt->cancel_tuning();
    return 0;
}

DREX_API int drex_get_strategy_summary(drex_runtime_t* h, char* out_buf, size_t buf_size) {
    if (!h || !h->rt) return -1;
    return drex_c_guard(h, -1, [&]() { return copy_text(h->rt->strategy_summary(), out_buf, buf_size); });
}

DREX_API int drex_get_strategy_report(drex_runtime_t* h, char* out_buf, size_t buf_size) {
    if (!h || !h->rt) return -1;
    return drex_c_guard(h, -1, [&]() { return copy_text(h->rt->strategy_report(), out_buf, buf_size); });
}

DREX_API size_t drex_vocab_size(drex_runtime_t* h) {
    if (!h || !h->rt) return 0;
    return h->rt->vocab_size();
}

DREX_API void drex_destroy(drex_runtime_t* h) {
    delete h;
}

DREX_API int drex_load_model(drex_runtime_t* h, const char* model_dir) {
    if (!h || !h->rt || !model_dir) return -1;
    return drex_c_guard(h, -1, [&]() {
        auto st = h->rt->load_model(model_dir);
        if (!st) { h->last_error = st.error().message; return -1; }
        return 0;
    });
}

DREX_API int drex_load_draft_model(drex_runtime_t* h, const char* draft_model_path) {
    if (!h || !h->rt || !draft_model_path) return -1;
    return drex_c_guard(h, -1, [&]() {
        auto st = h->rt->load_draft_model(draft_model_path);
        if (!st) { h->last_error = st.error().message; return -1; }
        return 0;
    });
}

DREX_API int64_t drex_prefill_ex(drex_runtime_t* h, const uint64_t* tokens, size_t num_tokens,
                                const drex_sampling_params_t* sampling) {
    if (!h || !h->rt || !tokens || num_tokens == 0) return -1;
    return drex_c_guard<drex_runtime_handle, int64_t>(h, -1, [&]() -> int64_t {
        std::vector<std::size_t> toks(tokens, tokens + num_tokens);
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        auto t0 = std::chrono::steady_clock::now();
        auto res = h->rt->prefill(toks, sp);
        auto t1 = std::chrono::steady_clock::now();
        if (!res) { h->last_error = res.error().message; return -1; }
        h->last_stats = drex::GenerationStats{};
        h->last_stats.prompt_tokens = num_tokens;
        h->last_stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        h->last_stats.active_hw_mask = h->rt->hw_mask();
        return static_cast<int64_t>(*res);
    });
}

DREX_API int64_t drex_decode_next_ex(drex_runtime_t* h, uint64_t token_id,
                                    const drex_sampling_params_t* sampling) {
    if (!h || !h->rt) return -1;
    return drex_c_guard<drex_runtime_handle, int64_t>(h, -1, [&]() -> int64_t {
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        auto res = h->rt->decode_next(static_cast<std::size_t>(token_id), sp);
        if (!res) { h->last_error = res.error().message; return -1; }
        return static_cast<int64_t>(*res);
    });
}

DREX_API int drex_generate_stream(drex_runtime_t* h, const uint64_t* prompt_tokens, size_t prompt_len,
                                     size_t max_new_tokens, const drex_sampling_params_t* sampling,
                                     drex_token_callback_t on_token, void* user_data,
                                     uint64_t* out_tokens, size_t* out_len) {
    if (!h || !h->rt || !prompt_tokens || prompt_len == 0) return -1;
    return drex_c_guard(h, -1, [&]() {
        std::vector<std::size_t> prompt(prompt_tokens, prompt_tokens + prompt_len);
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        drex::GenerationStats st{};
        std::function<void(std::size_t)> cb;
        if (on_token) {
            cb = [on_token, user_data](std::size_t tok) {
                on_token(static_cast<uint64_t>(tok), user_data);
            };
        }
        auto res = h->rt->generate(prompt, max_new_tokens, sp, cb, &st);
        if (!res) { h->last_error = res.error().message; return -1; }
        h->last_stats = st;
        if (out_len) *out_len = res->size();
        if (out_tokens) {
            for (size_t i = 0; i < res->size(); ++i) out_tokens[i] = static_cast<uint64_t>((*res)[i]);
        }
        return 0;
    });
}

DREX_API int drex_generate_speculative(drex_runtime_t* h, const uint64_t* prompt_tokens, size_t prompt_len,
                                          size_t max_new_tokens, size_t draft_k,
                                          const drex_sampling_params_t* sampling,
                                          drex_token_callback_t on_token, void* user_data,
                                          uint64_t* out_tokens, size_t* out_len) {
    if (!h || !h->rt || !prompt_tokens || prompt_len == 0) return -1;
    return drex_c_guard(h, -1, [&]() {
        std::vector<std::size_t> prompt(prompt_tokens, prompt_tokens + prompt_len);
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        drex::SpeculativeParams spec{true, draft_k};
        drex::GenerationStats st{};
        std::function<void(std::size_t)> cb;
        if (on_token) {
            cb = [on_token, user_data](std::size_t tok) {
                on_token(static_cast<uint64_t>(tok), user_data);
            };
        }
        auto res = h->rt->generate_speculative(prompt, max_new_tokens, sp, spec, cb, &st);
        if (!res) { h->last_error = res.error().message; return -1; }
        h->last_stats = st;
        if (out_len) *out_len = res->size();
        if (out_tokens) {
            for (size_t i = 0; i < res->size(); ++i) out_tokens[i] = static_cast<uint64_t>((*res)[i]);
        }
        return 0;
    });
}

DREX_API int drex_forward_logits(drex_runtime_t* h, const uint64_t* tokens, size_t num_tokens,
                                    float* out_logits, size_t logits_cap) {
    if (!h || !h->rt || !tokens || num_tokens == 0 || !out_logits) return -1;
    return drex_c_guard(h, -1, [&]() {
        std::vector<std::size_t> toks(tokens, tokens + num_tokens);
        auto res = h->rt->forward_logits(toks);
        if (!res) { h->last_error = res.error().message; return -1; }
        if (logits_cap < res->size()) {
            h->last_error = "out_logits buffer smaller than vocab size";
            return -1;
        }
        std::memcpy(out_logits, res->data(), res->size() * sizeof(float));
        return static_cast<int>(res->size());
    });
}

DREX_API int64_t drex_prefill(drex_runtime_t* h, const uint64_t* tokens, size_t num_tokens, float temperature) {
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = temperature;
    return drex_prefill_ex(h, tokens, num_tokens, &sp);
}

DREX_API int64_t drex_decode_next(drex_runtime_t* h, uint64_t token_id, float temperature) {
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = temperature;
    return drex_decode_next_ex(h, token_id, &sp);
}

DREX_API int drex_prefill_batch_ex(drex_runtime_t* h, const uint64_t* flat_tokens, const size_t* seq_lens,
                                    size_t batch_size, const drex_sampling_params_t* sampling,
                                    int64_t* out_next_tokens) {
    if (!h || !h->rt || !flat_tokens || !seq_lens || !out_next_tokens || batch_size == 0) return -1;
    return drex_c_guard(h, -1, [&]() {
        for (size_t b = 0; b < batch_size; ++b) {
            if (seq_lens[b] == 0) {
                h->last_error = "Empty seq_len in drex_prefill_batch_ex";
                return -1;
            }
        }
        std::vector<std::vector<std::size_t>> seqs(batch_size);
        std::vector<std::span<const std::size_t>> spans;
        spans.reserve(batch_size);
        std::size_t off = 0;
        for (size_t b = 0; b < batch_size; ++b) {
            seqs[b].assign(flat_tokens + off, flat_tokens + off + seq_lens[b]);
            spans.push_back(seqs[b]);
            off += seq_lens[b];
        }
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        auto t0 = std::chrono::steady_clock::now();
        auto res = h->rt->prefill_batch(spans, sp);
        auto t1 = std::chrono::steady_clock::now();
        if (!res) { h->last_error = res.error().message; return -1; }
        for (size_t b = 0; b < batch_size; ++b) out_next_tokens[b] = static_cast<int64_t>((*res)[b]);
        h->last_stats = drex::GenerationStats{};
        h->last_stats.prompt_tokens = off;
        h->last_stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        h->last_stats.active_hw_mask = h->rt->hw_mask();
        return 0;
    });
}

DREX_API int drex_decode_batch_ex(drex_runtime_t* h, const uint64_t* tokens, size_t batch_size,
                                   const drex_sampling_params_t* sampling, int64_t* out_next_tokens) {
    if (!h || !h->rt || !tokens || !out_next_tokens || batch_size == 0) return -1;
    return drex_c_guard(h, -1, [&]() {
        std::vector<std::size_t> toks(batch_size);
        for (size_t b = 0; b < batch_size; ++b) toks[b] = static_cast<std::size_t>(tokens[b]);
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        auto res = h->rt->decode_batch(toks, sp);
        if (!res) { h->last_error = res.error().message; return -1; }
        for (size_t b = 0; b < batch_size; ++b) out_next_tokens[b] = static_cast<int64_t>((*res)[b]);
        return 0;
    });
}

DREX_API int drex_generate_batch_ex(drex_runtime_t* h, const uint64_t* flat_prompts, const size_t* prompt_lens,
                                     size_t batch_size, size_t max_new_tokens,
                                     const drex_sampling_params_t* sampling,
                                     uint64_t* out_tokens, size_t* out_lens) {
    if (!h || !h->rt || !flat_prompts || !prompt_lens || !out_lens || batch_size == 0) return -1;
    if (max_new_tokens > 0 && !out_tokens) return -1;
    return drex_c_guard(h, -1, [&]() {
        for (size_t b = 0; b < batch_size; ++b) {
            if (prompt_lens[b] == 0) {
                h->last_error = "Empty prompt_len in drex_generate_batch_ex";
                return -1;
            }
        }
        std::vector<std::vector<std::size_t>> seqs(batch_size);
        std::vector<std::span<const std::size_t>> spans;
        spans.reserve(batch_size);
        std::size_t off = 0;
        for (size_t b = 0; b < batch_size; ++b) {
            seqs[b].assign(flat_prompts + off, flat_prompts + off + prompt_lens[b]);
            spans.push_back(seqs[b]);
            off += prompt_lens[b];
        }
        drex::SamplingParams sp = to_cpp_sampling(sampling);
        drex::GenerationStats st{};
        auto res = h->rt->generate_batch(spans, max_new_tokens, sp, &st);
        if (!res) { h->last_error = res.error().message; return -1; }
        h->last_stats = st;
        for (size_t b = 0; b < batch_size; ++b) {
            const auto& o = (*res)[b];
            const size_t n = std::min(o.size(), max_new_tokens);
            out_lens[b] = n;
            for (size_t i = 0; i < n; ++i) {
                out_tokens[b * max_new_tokens + i] = static_cast<uint64_t>(o[i]);
            }
        }
        return 0;
    });
}

DREX_API int drex_prefill_batch(drex_runtime_t* h, const uint64_t* flat_tokens, const size_t* seq_lens,
                              size_t batch_size, float temperature, int64_t* out_next_tokens) {
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = temperature;
    return drex_prefill_batch_ex(h, flat_tokens, seq_lens, batch_size, &sp, out_next_tokens);
}

DREX_API int drex_decode_batch(drex_runtime_t* h, const uint64_t* tokens, size_t batch_size,
                             float temperature, int64_t* out_next_tokens) {
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = temperature;
    return drex_decode_batch_ex(h, tokens, batch_size, &sp, out_next_tokens);
}

DREX_API int drex_generate_batch(drex_runtime_t* h, const uint64_t* flat_prompts, const size_t* prompt_lens,
                               size_t batch_size, size_t max_new_tokens, float temperature,
                               uint64_t* out_tokens, size_t* out_lens) {
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = temperature;
    return drex_generate_batch_ex(h, flat_prompts, prompt_lens, batch_size, max_new_tokens, &sp, out_tokens, out_lens);
}

DREX_API void drex_reset(drex_runtime_t* h) {
    if (h) {
        if (h->rt) h->rt->reset();
        h->last_stats = drex::GenerationStats{};
    }
}

DREX_API int drex_is_eos(drex_runtime_t* h, uint64_t token_id) {
    if (!h || !h->rt || !h->rt->model()) return 0;
    return h->rt->model()->is_eos(static_cast<std::size_t>(token_id)) ? 1 : 0;
}

DREX_API int drex_get_stats(drex_runtime_t* h, drex_stats_t* out_stats) {
    if (!h || !out_stats) return -1;
    out_stats->prompt_tokens    = h->last_stats.prompt_tokens;
    out_stats->generated_tokens = h->last_stats.generated_tokens;
    out_stats->prefill_ms       = h->last_stats.prefill_ms;
    out_stats->decode_ms        = h->last_stats.decode_ms;
    out_stats->prefill_tok_s    = h->last_stats.prefill_tok_per_sec();
    out_stats->decode_tok_s     = h->last_stats.decode_tok_per_sec();
    out_stats->itl_p50_ms       = h->last_stats.itl_p50_ms;
    out_stats->itl_p95_ms       = h->last_stats.itl_p95_ms;
    out_stats->active_hw_mask   = h->rt ? h->rt->hw_mask() : DREX_HW_CPU;
    if (h->rt && h->rt->hetero_planner() && h->last_stats.total_ops == 0) {
        out_stats->gpu_ops     = h->rt->hetero_planner()->gpu_ops();
        out_stats->total_ops   = h->rt->hetero_planner()->total_ops();
        out_stats->gpu_row_pct = h->rt->hetero_planner()->gpu_row_pct();
    } else {
        out_stats->gpu_ops     = h->last_stats.gpu_ops;
        out_stats->total_ops   = h->last_stats.total_ops;
        out_stats->gpu_row_pct = h->last_stats.gpu_row_pct;
    }
    return 0;
}

DREX_API int drex_get_compiled_config(char* out_buf, size_t buf_size) {
    try {
        std::string j = drex::cfg::compiled_config_json();
        if (!out_buf || buf_size == 0) return static_cast<int>(j.size());
        std::size_t n = std::min(j.size(), buf_size - 1);
        std::memcpy(out_buf, j.data(), n);
        out_buf[n] = '\0';
        return static_cast<int>(n);
    } catch (...) {
        return -1;
    }
}

DREX_API const char* drex_last_error(drex_runtime_t* h) {
    return h ? h->last_error.c_str() : "null handle";
}

DREX_API const char* drex_version(void) {
    return DREX_VERSION_STRING;
}

DREX_API drex_image_t* drex_image_create(const char* hw_profile_json_path,
                                      const char* dit_path, const char* dit_config,
                                      const char* vae_dir, const char* text_encoder_dir,
                                      const char* target_dtype, int pack_b) {
    return drex_image_create_ex(hw_profile_json_path, dit_path, dit_config, vae_dir, text_encoder_dir, target_dtype, pack_b, DREX_HW_ALL);
}

DREX_API drex_image_t* drex_image_create_ex(const char* hw_profile_json_path,
                                         const char* dit_path, const char* dit_config,
                                         const char* vae_dir, const char* text_encoder_dir,
                                         const char* target_dtype, int pack_b, uint8_t hw_mask) {
    try {
        auto* h = new drex_image_handle();
        drex::RuntimeOptions opts;
        if (hw_profile_json_path && hw_profile_json_path[0] != '\0') opts.hw_profile_path = hw_profile_json_path;
        if (target_dtype && target_dtype[0] != '\0') opts.runtime_quant = drex::parse_weight_format(target_dtype);
        if (pack_b >= 0) opts.pack_b = (pack_b != 0);
        opts.hw_mask = (hw_mask & DREX_HW_ALL) ? static_cast<std::uint8_t>(hw_mask & DREX_HW_ALL) : DREX_HW_CPU;
        opts.enable_hetero = (opts.hw_mask != DREX_HW_CPU);
        h->pipe = std::make_unique<drex::QwenImagePipeline>(opts);

        if (!dit_path || !vae_dir) {
            h->last_error = "dit_path and vae_dir are required";
            return h;
        }
        if ((!dit_config || dit_config[0] == '\0') && std::filesystem::is_directory(dit_path) &&
            !std::filesystem::exists(std::filesystem::path(dit_path) / "config.json")) {
            auto st = h->pipe->load_pipeline(dit_path);
            if (!st) h->last_error = st.error().message;
            return h;
        }

        auto dcfg = (dit_config && dit_config[0] != '\0')
            ? drex::QwenImageDiTConfig::from_json_file(dit_config)
            : drex::QwenImageDiTConfig::from_json_file(std::filesystem::path(dit_path) / "config.json");
        if (!dcfg) { h->last_error = dcfg.error().message; return h; }

        drex::VaeConfig vcfg{};
        std::filesystem::path vae_cfg_p = std::filesystem::path(vae_dir) / "config.json";
        if (std::filesystem::exists(vae_cfg_p)) {
            std::ifstream vf(vae_cfg_p);
            std::ostringstream vss;
            vss << vf.rdbuf();
            if (auto vp = drex::json::parse(vss.str()); vp && vp->is_object()) {
                if (auto* v = vp->get("in_channels"))    vcfg.in_channels    = v->as_size(vcfg.in_channels);
                if (auto* v = vp->get("out_channels"))   vcfg.out_channels   = v->as_size(vcfg.out_channels);
                if (auto* v = vp->get("z_dim"))          vcfg.z_dim          = v->as_size(vcfg.z_dim);
                if (auto* v = vp->get("base_dim"))       vcfg.base_dim       = v->as_size(vcfg.base_dim);
                if (auto* v = vp->get("num_res_blocks")) vcfg.num_res_blocks = v->as_size(vcfg.num_res_blocks);
                if (auto* v = vp->get("dim_mult"); v && v->is_array()) {
                    vcfg.dim_mult.clear();
                    for (const auto& e : v->as_array()) vcfg.dim_mult.push_back(e.as_size());
                }
            }
        }

        auto st = h->pipe->load_components(*dcfg, dit_path, vcfg, vae_dir, text_encoder_dir ? text_encoder_dir : "");
        if (!st) h->last_error = st.error().message;
        return h;
    } catch (...) {
        return nullptr;
    }
}

DREX_API int drex_image_t2i_batch(drex_image_t* img, const float* text_embeds_f32,
                                size_t text_len, size_t text_dim,
                                size_t width, size_t height, size_t steps,
                                size_t batch_size, uint64_t seed, uint8_t* out_rgba_buf) {
    if (!img || !img->pipe || !text_embeds_f32 || !out_rgba_buf ||
        text_len == 0 || text_dim == 0 || width == 0 || height == 0 || steps == 0 || batch_size == 0) {
        if (img) img->last_error = "Invalid arguments to drex_image_t2i_batch";
        return -1;
    }
    return drex_c_guard(img, -1, [&]() {
        drex::ImageGenRequest req;
        req.mode = drex::ImageMode::TextToImage;
        req.width = width;
        req.height = height;
        req.num_inference_steps = steps;
        req.batch_size = batch_size;
        req.true_cfg_scale = 1.0f;
        req.seed = seed;
        req.prompt_embeds_override.resize(text_len * text_dim);
        drex::simd::f32_to_bf16_row(text_embeds_f32, req.prompt_embeds_override.data(), text_len * text_dim);

        auto res = img->pipe->generate_batch(req);
        if (!res) { img->last_error = res.error().message; return -1; }

        auto to_u8 = [](float x) noexcept -> std::uint8_t {
            int v = static_cast<int>((x * 0.5f + 0.5f) * 255.0f + 0.5f);
            return static_cast<std::uint8_t>(std::clamp(v, 0, 255));
        };
        const std::size_t cap_px = width * height;
        std::size_t off = 0;
        for (const auto& buf : *res) {
            const std::size_t px = buf.width * buf.height;
            if (px > cap_px) {
                img->last_error = "Generated image dimensions exceed caller buffer capacity";
                return -1;
            }
            for (std::size_t i = 0; i < px; ++i) {
                out_rgba_buf[off + i * 4 + 0] = to_u8(buf.data[0 * px + i]);
                out_rgba_buf[off + i * 4 + 1] = to_u8(buf.channels > 1 ? buf.data[1 * px + i] : buf.data[i]);
                out_rgba_buf[off + i * 4 + 2] = to_u8(buf.channels > 2 ? buf.data[2 * px + i] : buf.data[i]);
                out_rgba_buf[off + i * 4 + 3] = buf.channels > 3 ? to_u8(buf.data[3 * px + i]) : 255;
            }
            off += px * 4;
        }
        return 0;
    });
}

DREX_API void drex_image_destroy(drex_image_t* img) {
    delete img;
}

DREX_API const char* drex_image_last_error(drex_image_t* img) {
    return img ? img->last_error.c_str() : "null handle";
}

} // extern "C"

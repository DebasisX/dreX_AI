#include "drex/hal/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(DREX_HAS_HAILORT)
#include <hailo/hailort.hpp>
#endif

namespace drex::hal {

namespace {

std::string read_trimmed_text(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return {};
    std::string s;
    std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

std::filesystem::path find_hef_dir() {
    if (const char* env = std::getenv("DREX_HAILO_HEF_DIR"); env && *env) {
        std::filesystem::path p(env);
        if (std::filesystem::exists(p)) return p;
    }
    std::filesystem::path local("hailo_hefs");
    if (std::filesystem::exists(local)) return local;
    return {};
}

#if defined(DREX_HAS_HAILORT)

struct HailoCachedHef {
    std::string                                     hef_path;
    std::shared_ptr<hailort::InferModel>            infer_model;
    hailort::ConfiguredInferModel                   configured;
    std::size_t                                     in_bytes  = 0;
    std::size_t                                     out_bytes = 0;
    bool                                            valid     = false;
};

struct HailoTicketState {
    std::vector<float>                                      x_f32;
    std::vector<float>                                      y_f32;
    std::vector<hailort::ConfiguredInferModel::Bindings>    bindings_vec;
    std::vector<hailort::AsyncInferJob>                     jobs;
    bf16*                                 dst_y     = nullptr;
    const float*                          bias_f32  = nullptr;
    const bf16*                           bias_bf16 = nullptr;
    std::size_t                           M         = 0;
    std::size_t                           N_total   = 0;
    std::size_t                           row_begin = 0;
    std::size_t                           row_count = 0;
};

#endif // DREX_HAS_HAILORT

// ============================================================================
// HailoBackend — Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS, Pi 5 AI HAT+) /
//                Hailo-10H (40 TOPS GenAI NPU, Pi 5 AI HAT+ 2)
//
// Dual-mode design:
//   1. When built with HailoRT SDK (`sudo apt install hailo-all` -> DREX_HAS_HAILORT=1):
//      Uses official `hailort::VDevice` + `InferModel` + `ConfiguredInferModel::run_async`
//      to dispatch compiled `.hef` linear tiles asynchronously over PCIe DMA.
//   2. Without compile-time headers (zero-dependency portable build):
//      Dynamically probes `libhailort.so` / `hailort.dll` and Linux `/dev/hailo*`
//      PCIe sysfs so `drex_probe` & Roofline reports exact Hailo hardware specs,
//      while safely falling back to CPU+GPU until built with `hailo-all`.
// ============================================================================
class HailoBackend final : public IComputeBackend {
public:
    HailoBackend() {
        caps_.device_class  = DeviceClass::NPU;
        caps_.backend       = BackendKind::Hailo;
        caps_.memory_domain = MemoryDomain::NpuTcm;
        caps_.vendor        = "Hailo";
        caps_.name          = "Hailo-8/8L/10H NPU (not detected)";
    }

    ~HailoBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::Hailo; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::NPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        hef_dir_ = find_hef_dir();

#if defined(DREX_HAS_HAILORT)
        auto vd_exp = hailort::VDevice::create();
        if (!vd_exp) {
            return fail(ErrorCode::BackendUnavailable, "HailoRT VDevice::create() found no Hailo NPU");
        }
        vdevice_ = vd_exp.release();

        std::uint32_t chip_count = 1;
        hailo_device_architecture_t arch = HAILO_ARCH_HAILO8L;
        std::string fw_str = "hailort";

        auto pdevs_exp = vdevice_->get_physical_devices();
        if (pdevs_exp && !pdevs_exp->empty()) {
            chip_count = static_cast<std::uint32_t>(pdevs_exp->size());
            auto id_exp = pdevs_exp->front().get().identify();
            if (id_exp) {
                arch = id_exp->device_architecture;
                fw_str = std::to_string(id_exp->fw_version.major) + "." +
                         std::to_string(id_exp->fw_version.minor) + "." +
                         std::to_string(id_exp->fw_version.revision);
            }
        }

        populate_caps_for_arch(arch, chip_count, fw_str);
        caps_.available = true;
        available_      = true;
        return {};
#else
        // Zero-SDK runtime discovery: check libhailort + /dev/hailo0 sysfs
        const bool lib_ok = load_runtime_lib();
        std::uint32_t dev_count = 0;
        std::string detected_chip;
        double pcie_bw_gbps = 0.85; // Pi 5 PCIe Gen3 x1 default (~850 MB/s effective)

#if defined(__linux__) && !defined(__ANDROID__)
        for (int idx = 0; idx < 8; ++idx) {
            std::filesystem::path dev_node = "/dev/hailo" + std::to_string(idx);
            if (!std::filesystem::exists(dev_node)) continue;
            ++dev_count;
            if (detected_chip.empty()) {
                std::filesystem::path sys_dev = "/sys/class/hailo_chardev/hailo" + std::to_string(idx) + "/device";
                std::string pci_dev_id = read_trimmed_text(sys_dev / "device");
                std::string link_spd   = read_trimmed_text(sys_dev / "current_link_speed");
                std::string link_wid   = read_trimmed_text(sys_dev / "current_link_width");

                if (pci_dev_id.find("45c4") != std::string::npos || pci_dev_id.find("45C4") != std::string::npos) {
                    detected_chip = "Hailo-10H";
                } else {
                    detected_chip = "Hailo-8/8L";
                }

                // Estimate effective PCIe DMA bandwidth from negotiated link speed & width
                double per_lane_gbps = 0.40; // Gen2 x1 (~400 MB/s)
                if (link_spd.find("8.0") != std::string::npos)      per_lane_gbps = 0.85; // Gen3
                else if (link_spd.find("16.0") != std::string::npos) per_lane_gbps = 1.70; // Gen4
                int lanes = 1;
                if (!link_wid.empty()) {
                    try { lanes = std::max(1, std::stoi(link_wid)); } catch (...) { lanes = 1; }
                }
                pcie_bw_gbps = per_lane_gbps * static_cast<double>(lanes);
            }
        }
#endif

        if (dev_count == 0 && !lib_ok) {
            return fail(ErrorCode::BackendUnavailable, "No Hailo NPU (/dev/hailo* or libhailort) detected");
        }
        if (dev_count == 0) {
            // Library installed, check if a physical device actually responds via hailo_scan_devices
            if (!probe_device_via_c_api(dev_count) || dev_count == 0) {
                unload_runtime_lib();
                return fail(ErrorCode::BackendUnavailable, "HailoRT library present but no Hailo device connected");
            }
        }

        pcie_bw_est_gbps_ = pcie_bw_gbps;
        const bool is_10h = (detected_chip == "Hailo-10H");
        caps_.name               = (is_10h ? "Hailo-10H GenAI NPU" : "Hailo-8/8L AI HAT+ NPU")
                                 + (dev_count > 1 ? (" x" + std::to_string(dev_count)) : "");
        caps_.vendor             = "Hailo";
        caps_.driver_ver         = lib_ok ? "libhailort-dlopen (rebuild with hailo-all headers for HEF exec)" : "sysfs-only";
        caps_.is_uma             = false;
        caps_.supports_zero_copy = false;
        caps_.memory_domain      = is_10h ? MemoryDomain::DeviceLocalVRAM : MemoryDomain::NpuTcm;
        caps_.supports_fp16      = is_10h;
        caps_.supports_bf16      = false;
        caps_.supports_int8_dp4a = true;
        caps_.supports_int4      = true;
        caps_.supports_graph_exec = true;
        caps_.compute_units      = dev_count;
        caps_.global_mem_mb      = is_10h ? (8192ULL * dev_count) : 0ULL;
        caps_.local_sram_kb      = is_10h ? 32768ULL : 16384ULL;
        is_hailo10h_             = is_10h;
        is_hailo8_full_          = false;
        chip_count_              = dev_count;
        caps_.available          = true;
        available_               = true;
        return {};
#endif
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
#if defined(DREX_HAS_HAILORT)
        hef_cache_.clear();
        vdevice_.reset();
#else
        unload_runtime_lib();
#endif
        available_      = false;
        caps_.available = false;
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Hailo NPU not available");
#if defined(DREX_HAS_HAILORT)
        std::lock_guard<std::mutex> lk(mu_);
        // If a benchmark HEF tile exists in DREX_HAILO_HEF_DIR, time real hardware inference!
        auto* cached = get_or_load_hef_locked(M, N, K);
        if (cached && cached->valid) {
            auto bind_exp = cached->configured.create_bindings();
            if (bind_exp) {
                auto bindings = bind_exp.release();
                std::vector<float> in_buf(cached->in_bytes / sizeof(float), 0.01f);
                std::vector<float> out_buf(cached->out_bytes / sizeof(float), 0.0f);
                bindings.input()->set_buffer(hailort::MemoryView(in_buf.data(), cached->in_bytes));
                bindings.output()->set_buffer(hailort::MemoryView(out_buf.data(), cached->out_bytes));
                // Warmup
                auto wjob = cached->configured.run_async(bindings, [](const hailort::AsyncInferCompletionInfo&) {});
                if (wjob) (void)wjob->wait(std::chrono::milliseconds(5000));
                const int reps = std::max(1, iters);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    auto job = cached->configured.run_async(bindings, [](const hailort::AsyncInferCompletionInfo&) {});
                    if (job) (void)job->wait(std::chrono::milliseconds(5000));
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
                if (sec > 0.0) {
                    return (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) / sec) / 1e9;
                }
            }
        }
#else
        (void)M; (void)N; (void)K; (void)iters;
#endif
        return nominal_int8_gops();
    }

    Result<double> bench_bandwidth_gbps(std::size_t, std::size_t, int) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Hailo NPU not available");
        // Hailo-10H has ~25 GB/s on-module LPDDR4X; Hailo-8/8L streams over PCIe + on-chip SRAM
        return is_hailo10h_ ? 25.0 * static_cast<double>(chip_count_) : pcie_bw_est_gbps_;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Hailo NPU not available");
        AcceleratorProfile prof;
        prof.caps = caps_;

        const double int8_gops = nominal_int8_gops();
        const double int4_gops = nominal_int4_gops();
        const double bw        = is_hailo10h_ ? (25.0 * static_cast<double>(chip_count_)) : pcie_bw_est_gbps_;

        prof.launch_latency_us = is_hailo10h_ ? 120.0 : 180.0; // PCIe DMA + HailoRT scheduler dispatch
        prof.sync_latency_us   = 35.0;
        prof.cache_flush_us    = 0.0;
        prof.h2d_bw_gbps       = pcie_bw_est_gbps_;
        prof.d2h_bw_gbps       = pcie_bw_est_gbps_;

        prof.peak_fp32_gflops  = 0.0; // Hailo executes quantized INT8/INT4 dataflow graphs
        prof.peak_fp16_gflops  = is_hailo10h_ ? (int8_gops * 0.5) : (int8_gops * 0.25);
        prof.peak_bf16_gflops  = 0.0;
        prof.peak_int8_gops    = int8_gops;
        prof.peak_int4_gops    = int4_gops;
        prof.mem_bw_gbps       = bw;
        prof.thermal_derate    = 0.95; // ~2.5W TDP stays cool on Pi 5 AI HAT+
        prof.npu_chunk_m       = 64;

        const double safe_bw = std::max(0.5, bw);
        prof.ridge_ai_fp16 = prof.peak_fp16_gflops / safe_bw;
        prof.ridge_ai_q8   = prof.peak_int8_gops   / safe_bw;
        prof.ridge_ai_q4   = prof.peak_int4_gops   / safe_bw;
        return prof;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Hailo NPU not available");
        (void)row_begin;
#if defined(DREX_HAS_HAILORT)
        std::lock_guard<std::mutex> lk(mu_);
        auto* cached = get_or_load_hef_locked(1, row_count, full_weight.cols);
        if (!cached || !cached->valid) {
            return fail(ErrorCode::UnsupportedDtype,
                        "No compiled Hailo .hef tile found in DREX_HAILO_HEF_DIR for this layer shape");
        }
        DeviceBuffer db;
        db.backend       = BackendKind::Hailo;
        db.domain        = caps_.memory_domain;
        db.native_handle = cached; // Non-owning pointer into hef_cache_
        db.size_bytes    = cached->in_bytes + cached->out_bytes;
        return db;
#else
        (void)full_weight; (void)row_count;
        return fail(ErrorCode::UnsupportedDtype,
                    "Hailo NPU detected: install hailo-all headers & rebuild to execute compiled .hef tiles");
#endif
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        // Cached InferModels are owned by hef_cache_ and released on shutdown()
        buf.native_handle = nullptr;
        buf.size_bytes    = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Hailo NPU not available");
        if (!desc.input_x || !desc.output_y || desc.M == 0 || desc.K == 0 || desc.row_count == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc for Hailo NPU");
        }
#if defined(DREX_HAS_HAILORT)
        std::lock_guard<std::mutex> lk(mu_);
        HailoCachedHef* hef = nullptr;
        if (cached_weight_shard && cached_weight_shard->native_handle) {
            hef = static_cast<HailoCachedHef*>(cached_weight_shard->native_handle);
        } else {
            hef = get_or_load_hef_locked(desc.M, desc.row_count, desc.K);
        }
        if (!hef || !hef->valid) {
            return fail(ErrorCode::UnsupportedDtype,
                        "No Hailo .hef tile for shape; falling back cleanly to CPU+GPU");
        }

        const std::size_t expected_in_floats  = hef->in_bytes / sizeof(float);
        const std::size_t expected_out_floats = hef->out_bytes / sizeof(float);
        if (expected_in_floats == 0 || expected_out_floats == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid Hailo HEF tensor frame sizes");
        }

        const std::size_t frame_m = std::max<std::size_t>(1, expected_in_floats / std::max<std::size_t>(1, desc.K));
        if (expected_in_floats != frame_m * desc.K || expected_out_floats != frame_m * desc.row_count) {
            return fail(ErrorCode::ShapeMismatch, "Hailo HEF input/output frame size does not match [M,K]->[M,N_slice]");
        }

        const std::size_t num_frames = (desc.M + frame_m - 1) / frame_m;
        auto st = std::make_unique<HailoTicketState>();
        st->x_f32.assign(num_frames * frame_m * desc.K, 0.0f);
        st->y_f32.assign(num_frames * frame_m * desc.row_count, 0.0f);
        for (std::size_t i = 0; i < desc.M * desc.K; ++i) {
            st->x_f32[i] = desc.input_x[i].to_float();
        }

        st->bindings_vec.reserve(num_frames);
        st->jobs.reserve(num_frames);

        for (std::size_t f = 0; f < num_frames; ++f) {
            auto bind_exp = hef->configured.create_bindings();
            if (!bind_exp) {
                for (auto& j : st->jobs) (void)j.wait(std::chrono::milliseconds(5000));
                return fail(ErrorCode::InternalError, "Hailo ConfiguredInferModel::create_bindings failed");
            }
            st->bindings_vec.push_back(bind_exp.release());
            auto& bnd = st->bindings_vec.back();
            float* in_ptr  = st->x_f32.data() + f * expected_in_floats;
            float* out_ptr = st->y_f32.data() + f * expected_out_floats;
            if (bnd.input()->set_buffer(hailort::MemoryView(in_ptr, hef->in_bytes)) != HAILO_SUCCESS ||
                bnd.output()->set_buffer(hailort::MemoryView(out_ptr, hef->out_bytes)) != HAILO_SUCCESS) {
                for (auto& j : st->jobs) (void)j.wait(std::chrono::milliseconds(5000));
                return fail(ErrorCode::InternalError, "Hailo set_buffer failed");
            }
            auto job_exp = hef->configured.run_async(
                bnd, [](const hailort::AsyncInferCompletionInfo&) {});
            if (!job_exp) {
                for (auto& j : st->jobs) (void)j.wait(std::chrono::milliseconds(5000));
                return fail(ErrorCode::DeviceLost, "Hailo ConfiguredInferModel::run_async failed");
            }
            st->jobs.push_back(job_exp.release());
        }

        st->dst_y     = desc.output_y;
        st->bias_f32  = desc.bias_f32;
        st->bias_bf16 = desc.bias_bf16;
        st->M         = desc.M;
        st->N_total   = desc.N_total;
        st->row_begin = desc.row_begin;
        st->row_count = desc.row_count;

        AsyncTicket t;
        t.backend = BackendKind::Hailo;
        t.handle  = st.release();
        t.pending = true;
        return t;
#else
        (void)desc; (void)cached_weight_shard;
        return fail(ErrorCode::UnsupportedDtype,
                    "Hailo NPU requires compile-time HailoRT headers (DREX_HAS_HAILORT) + compiled .hef tiles");
#endif
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
#if defined(DREX_HAS_HAILORT)
        std::unique_ptr<HailoTicketState> st(static_cast<HailoTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        for (auto& job : st->jobs) {
            hailo_status hs = job.wait(std::chrono::milliseconds(5000));
            if (hs != HAILO_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "Hailo AsyncInferJob::wait failed");
            }
        }
        if (st->dst_y) {
            for (std::size_t m = 0; m < st->M; ++m) {
                bf16* dst_row        = st->dst_y + m * st->N_total + st->row_begin;
                const float* src_row = st->y_f32.data() + m * st->row_count;
                for (std::size_t r = 0; r < st->row_count; ++r) {
                    float v = src_row[r];
                    if (st->bias_f32)       v += st->bias_f32[st->row_begin + r];
                    else if (st->bias_bf16) v += st->bias_bf16[st->row_begin + r].to_float();
                    dst_row[r] = bf16::from_float(v);
                }
            }
        }
        return {};
#else
        ticket.handle  = nullptr;
        ticket.pending = false;
        return {};
#endif
    }

private:
    double nominal_int8_gops() const noexcept {
        // Hailo-8L (Pi AI HAT+): 13 TOPS INT8; Hailo-8: 26 TOPS INT8; Hailo-10H: 20 TOPS INT8 / 40 TOPS INT4
        const double per_chip = is_hailo10h_ ? 20000.0 : (is_hailo8_full_ ? 26000.0 : 13000.0);
        return per_chip * static_cast<double>(std::max<std::uint32_t>(1, chip_count_));
    }

    double nominal_int4_gops() const noexcept {
        const double per_chip = is_hailo10h_ ? 40000.0 : (is_hailo8_full_ ? 52000.0 : 26000.0);
        return per_chip * static_cast<double>(std::max<std::uint32_t>(1, chip_count_));
    }

#if defined(DREX_HAS_HAILORT)
    void populate_caps_for_arch(hailo_device_architecture_t arch, std::uint32_t chips, const std::string& fw) {
        chip_count_ = std::max<std::uint32_t>(1, chips);
        is_hailo8_full_ = (arch == HAILO_ARCH_HAILO8);
#if defined(HAILO_ARCH_HAILO10H)
        is_hailo10h_ = (arch == HAILO_ARCH_HAILO10H || arch == HAILO_ARCH_HAILO15H);
#else
        is_hailo10h_ = (arch == HAILO_ARCH_HAILO15H);
#endif
        std::string chip_name = is_hailo10h_ ? "Hailo-10H GenAI NPU"
                              : (is_hailo8_full_ ? "Hailo-8 NPU (26 TOPS)" : "Hailo-8L NPU (13 TOPS AI HAT+)");
        caps_.name               = chip_name + (chip_count_ > 1 ? (" x" + std::to_string(chip_count_)) : "");
        caps_.vendor             = "Hailo";
        caps_.driver_ver         = "HailoRT-fw-" + fw;
        caps_.is_uma             = false;
        caps_.supports_zero_copy = false;
        caps_.memory_domain      = is_hailo10h_ ? MemoryDomain::DeviceLocalVRAM : MemoryDomain::NpuTcm;
        caps_.supports_fp16      = is_hailo10h_;
        caps_.supports_bf16      = false;
        caps_.supports_int8_dp4a = true;
        caps_.supports_int4      = true;
        caps_.supports_graph_exec = true;
        caps_.compute_units      = chip_count_;
        caps_.global_mem_mb      = is_hailo10h_ ? (8192ULL * chip_count_) : 0ULL;
        caps_.local_sram_kb      = is_hailo10h_ ? 32768ULL : (is_hailo8_full_ ? 32768ULL : 16384ULL);
    }

    HailoCachedHef* get_or_load_hef_locked(std::size_t M, std::size_t N_slice, std::size_t K) {
        if (hef_dir_.empty() || !vdevice_) return nullptr;
        const std::string key_exact = "linear_" + std::to_string(M) + "x" + std::to_string(N_slice) + "x" + std::to_string(K);
        const std::string key_shape = "linear_" + std::to_string(N_slice) + "x" + std::to_string(K);

        if (auto it = hef_cache_.find(key_exact); it != hef_cache_.end()) return it->second.get();
        if (auto it = hef_cache_.find(key_shape); it != hef_cache_.end()) return it->second.get();

        std::filesystem::path chosen;
        std::string chosen_key;
        if (std::filesystem::exists(hef_dir_ / (key_exact + ".hef"))) {
            chosen     = hef_dir_ / (key_exact + ".hef");
            chosen_key = key_exact;
        } else if (std::filesystem::exists(hef_dir_ / (key_shape + ".hef"))) {
            chosen     = hef_dir_ / (key_shape + ".hef");
            chosen_key = key_shape;
        } else {
            return nullptr;
        }

        auto im_exp = vdevice_->create_infer_model(chosen.string());
        if (!im_exp) return nullptr;
        auto im = im_exp.release();
        im->input()->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        im->output()->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        auto cfg_exp = im->configure();
        if (!cfg_exp) return nullptr;

        auto entry = std::make_unique<HailoCachedHef>(HailoCachedHef{
            chosen.string(),
            im,
            cfg_exp.release(),
            im->input()->get_frame_size(),
            im->output()->get_frame_size(),
            true
        });
        auto* raw = entry.get();
        hef_cache_.emplace(chosen_key, std::move(entry));
        return raw;
    }
#else
    bool load_runtime_lib() noexcept {
        if (lib_) return true;
#if defined(_WIN32)
        lib_ = static_cast<void*>(LoadLibraryA("hailort.dll"));
#elif defined(__APPLE__)
        lib_ = dlopen("libhailort.dylib", RTLD_NOW | RTLD_LOCAL);
#else
        const char* names[] = {"libhailort.so", "libhailort.so.4", "/usr/lib/libhailort.so", "/usr/lib/aarch64-linux-gnu/libhailort.so"};
        for (const char* n : names) {
            lib_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (lib_) break;
        }
#endif
        return lib_ != nullptr;
    }

    void unload_runtime_lib() noexcept {
        if (!lib_) return;
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(lib_));
#else
        dlclose(lib_);
#endif
        lib_ = nullptr;
    }

    bool probe_device_via_c_api(std::uint32_t& out_count) noexcept {
        if (!lib_) return false;
        // Official HailoRT C API: hailo_status hailo_scan_devices(hailo_scan_devices_params_t* params, hailo_device_id_t* ids, size_t* count)
        struct HailoDeviceIdRaw { char id[64]; };
        using PfnScan = std::int32_t (*)(void*, HailoDeviceIdRaw*, std::size_t*);
#if defined(_WIN32)
        auto fn = reinterpret_cast<PfnScan>(GetProcAddress(static_cast<HMODULE>(lib_), "hailo_scan_devices"));
#else
        auto fn = reinterpret_cast<PfnScan>(dlsym(lib_, "hailo_scan_devices"));
#endif
        if (!fn) return false;
        HailoDeviceIdRaw ids[8]{};
        std::size_t cnt = 8;
        if (fn(nullptr, ids, &cnt) == 0 && cnt > 0) {
            out_count = static_cast<std::uint32_t>(cnt);
            return true;
        }
        return false;
    }
#endif

    std::mutex mu_;
    AcceleratorCaps caps_;
    bool available_ = false;
    bool is_hailo8_full_ = false;
    bool is_hailo10h_ = false;
    std::uint32_t chip_count_ = 1;
    double pcie_bw_est_gbps_ = 0.85;
    std::filesystem::path hef_dir_;

#if defined(DREX_HAS_HAILORT)
    std::unique_ptr<hailort::VDevice> vdevice_;
    std::unordered_map<std::string, std::unique_ptr<HailoCachedHef>> hef_cache_;
#else
    void* lib_ = nullptr;
#endif
};

} // namespace

std::unique_ptr<IComputeBackend> create_hailo_backend() {
    return std::make_unique<HailoBackend>();
}

} // namespace drex::hal

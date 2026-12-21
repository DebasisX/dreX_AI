#include "drex/hal/backend.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/rms_norm.hpp"
#include "drex/models/layers/rope.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#  include <dlfcn.h>
#endif
#if defined(__ANDROID__)
#  include <sys/system_properties.h>
#endif

#if defined(DREX_HAS_QNN_SDK)
#  include <QnnBackend.h>
#  include <QnnCommon.h>
#  include <QnnContext.h>
#  include <QnnDevice.h>
#  include <QnnGraph.h>
#  include <QnnInterface.h>
#  include <QnnOpDef.h>
#  include <QnnTensor.h>
#  include <QnnTypes.h>
#  if defined(__has_include) && __has_include(<HTP/QnnHtpGraph.h>)
#    include <HTP/QnnHtpGraph.h>
#    define DREX_HAS_QNN_HTP_GRAPH 1
#  endif
#endif
#ifndef DREX_HAS_QNN_HTP_GRAPH
#  define DREX_HAS_QNN_HTP_GRAPH 0
#endif

namespace drex::hal {

namespace {

static void drex_qnn_anchor() noexcept {}

static std::size_t read_proc_meminfo_kb(const char* prefix) noexcept {
#if !defined(_WIN32)
    std::ifstream f("/proc/meminfo");
    std::string line;
    const std::size_t plen = std::strlen(prefix);
    while (std::getline(f, line)) {
        if (line.rfind(prefix, 0) == 0) {
            std::size_t val = 0;
            std::istringstream iss(line.substr(plen));
            if (iss >> val) return val;
        }
    }
#else
    (void)prefix;
#endif
    return 0;
}

static bool is_cpu_packed_format(WeightFormat fmt) noexcept {
    return fmt == WeightFormat::BF16_PACKED ||
           fmt == WeightFormat::F32_PACKED ||
           fmt == WeightFormat::BF16_VNNI2 ||
           fmt == WeightFormat::Q8_VNNI4;
}

static bool is_qnn_unpackable_format(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::BF16:
        case WeightFormat::F16:
        case WeightFormat::F32:
        case WeightFormat::GGUF_Q8_0:
        case WeightFormat::GGUF_Q4_0:
        case WeightFormat::GGUF_Q4_1:
        case WeightFormat::GGUF_Q5_0:
        case WeightFormat::GGUF_Q5_1:
        case WeightFormat::GGUF_Q2_K:
        case WeightFormat::GGUF_Q3_K:
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::GGUF_Q5_K:
        case WeightFormat::GGUF_Q6_K:
        case WeightFormat::GGUF_IQ4_NL:
        case WeightFormat::GGUF_IQ4_XS:
        case WeightFormat::ST_AWQ_INT4:
        case WeightFormat::ST_GPTQ_INT4:
        case WeightFormat::ST_MXFP4:
        case WeightFormat::INT8_SCALED:
        case WeightFormat::FP8_E4M3:
            return true;
        default:
            return false;
    }
}

static bool is_qnn_4bit_weight_format(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::GGUF_Q4_0:
        case WeightFormat::GGUF_Q4_1:
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::GGUF_IQ4_NL:
        case WeightFormat::GGUF_IQ4_XS:
        case WeightFormat::ST_AWQ_INT4:
        case WeightFormat::ST_GPTQ_INT4:
        case WeightFormat::ST_MXFP4:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Qualcomm Hexagon HTP NPU Backend (Snapdragon 8 Elite v79 / 8s Gen 4 v73 / 8 Gen 3 v75)
//
// - Official Qualcomm runtime (`com.qualcomm.qti:qnn-runtime:2.53.0`) is bundled
//   directly in the Android APK (`libQnnHtp.so`, `libQnnHtpV73Skel.so`, `libQnnHtpV79Skel.so`, etc.).
// - Always probes Hexagon silicon & configures FastRPC `ADSP_LIBRARY_PATH` to the
//   APK nativeLibraryDir before loading `libQnnHtp.so`.
// - When built with `-DDREX_QNN_SDK_ROOT=<path>` (`DREX_HAS_QNN_SDK=1`), compiles &
//   executes real W8A16 `QnnGraph` MatMul nodes on Hexagon HTP with VTCM SRAM,
//   supports all GGUF + BF16/F16/F32 weight formats, and measures live empirical
//   compute + bandwidth ceilings for the heterogeneous roofline planner.
// ============================================================================

#if defined(DREX_HAS_QNN_SDK)
class QnnHtpResidentTransformer;

struct QnnQuantizedWeight {
    std::vector<std::int8_t>  data;    // [row_count, K] symmetric INT8 (W8A16 / fallback)
    std::vector<std::uint8_t> data_i4; // [ceil(row_count * K / 2)] packed symmetric INT4 (W4A16)
    float scale       = 1.0f;
    float scale_i4    = 1.0f;
    bool  is_int4     = false;
    std::uint64_t weight_hash = 0;
    std::size_t rows  = 0;
    std::size_t cols  = 0;
};

struct QnnCompiledMatMul {
    Qnn_ContextHandle_t ctx      = nullptr;
    Qnn_GraphHandle_t   graph    = nullptr;
    std::uint32_t       in_id    = 0;
    std::uint32_t       out_id   = 0;
    npu::NpuActMode     act_mode = npu::NpuActMode::FP16;
    float               out_scale = 1.0f;
    std::int32_t        out_offset = 0;
    std::size_t         M = 0, N = 0, K = 0;
};

static bool quantize_linear_for_qnn(const QuantLinearWeight& W, std::size_t row_begin,
                                    std::size_t row_count, QnnQuantizedWeight& out) {
    if (!W.ptr || W.cols == 0 || row_count == 0 || row_begin + row_count > W.rows) return false;
    out.rows = row_count;
    out.cols = W.cols;
    out.is_int4 = is_qnn_4bit_weight_format(W.format);
    const std::size_t count = row_count * W.cols;
    out.data.resize(count);

    std::vector<bf16> deq;
    const bf16* bf16_src = nullptr;
    float max_abs = 1e-6f;
    if (W.format == WeightFormat::BF16 && W.tensor_scale == 1.0f && W.row_scales == nullptr) {
        bf16_src = reinterpret_cast<const bf16*>(W.ptr) + row_begin * W.cols;
    } else {
        deq.resize(count);
        for (std::size_t r = 0; r < row_count; ++r) {
            drex::ops::dequantize_row_to_bf16(W, row_begin + r, deq.data() + r * W.cols);
        }
        bf16_src = deq.data();
    }

    for (std::size_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::abs(bf16_src[i].to_float()));
    }
    out.scale = max_abs / 127.0f;
    const float inv = 127.0f / max_abs;
    for (std::size_t i = 0; i < count; ++i) {
        const int v = static_cast<int>(std::lround(bf16_src[i].to_float() * inv));
        out.data[i] = static_cast<std::int8_t>(std::clamp(v, -127, 127));
    }
    if (out.is_int4) {
        npu::pack_int4_symmetric_weights(bf16_src, row_count, W.cols, out.data_i4, out.scale_i4);
        out.weight_hash = npu::fnv1a_64(out.data_i4.data(), out.data_i4.size(), row_count ^ (W.cols << 16));
    } else {
        out.weight_hash = npu::fnv1a_64(out.data.data(), out.data.size(), row_count ^ (W.cols << 16));
    }
    return true;
}
#endif

class QnnHtpBackend final : public IComputeBackend {
public:
    QnnHtpBackend() {
        caps_.device_class  = DeviceClass::NPU;
        caps_.backend       = BackendKind::QnnHtp;
        caps_.vendor        = "Qualcomm";
        caps_.name          = "Hexagon HTP NPU (not detected)";
        caps_.memory_domain = MemoryDomain::UnifiedZeroCopy;
    }

    ~QnnHtpBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::QnnHtp; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::NPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    std::size_t free_memory_bytes() const noexcept override {
        std::size_t avail_kb = read_proc_meminfo_kb("MemAvailable:");
        if (avail_kb > 0) return (avail_kb * 1024ull) / 2ull;
        return caps_.global_mem_mb * 1024ull * 1024ull;
    }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        probe_hexagon_silicon();

#if !defined(_WIN32)
#if defined(__ANDROID__)
        // Configure FastRPC ADSP_LIBRARY_PATH to point to the APK nativeLibraryDir so
        // libcdsprpc.so can resolve libQnnHtpV73Skel.so / libQnnHtpV79Skel.so on Hexagon DSP.
        {
            Dl_info dl_info{};
            if (dladdr(reinterpret_cast<const void*>(&drex_qnn_anchor), &dl_info) && dl_info.dli_fname) {
                std::filesystem::path lib_dir = std::filesystem::path(dl_info.dli_fname).parent_path();
                if (!lib_dir.empty()) {
                    const char* cur = std::getenv("ADSP_LIBRARY_PATH");
                    std::string lib_str = lib_dir.string();
                    if (!cur || std::string(cur).find(lib_str) == std::string::npos) {
                        std::string next = lib_str + ";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp";
                        if (cur && cur[0] != '\0') {
                            next = lib_str + ";" + std::string(cur);
                        }
                        setenv("ADSP_LIBRARY_PATH", next.c_str(), 1);
                    }
                }
            }
        }
#endif
        const char* qnn_paths[] = {
            "libQnnHtp.so",
            "/vendor/lib64/libQnnHtp.so",
            "/system/vendor/lib64/libQnnHtp.so",
            "/odm/lib64/libQnnHtp.so",
        };
        for (const char* p : qnn_paths) {
            qnn_handle_ = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (qnn_handle_) break;
        }
        if (!qnn_handle_) {
            return fail(ErrorCode::BackendUnavailable,
                        "libQnnHtp.so not found — CPU + GPU active");
        }

        void* sym = dlsym(qnn_handle_, "QnnInterface_getProviders");
        if (!sym) {
            dlclose(qnn_handle_);
            qnn_handle_ = nullptr;
            return fail(ErrorCode::BackendUnavailable, "libQnnHtp.so missing QnnInterface_getProviders");
        }

#if defined(DREX_HAS_QNN_SDK)
        using pfn_getProviders = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
        auto get_providers = reinterpret_cast<pfn_getProviders>(sym);
        const QnnInterface_t** providers = nullptr;
        uint32_t num_providers = 0;
        if (get_providers(&providers, &num_providers) != QNN_SUCCESS || !providers || num_providers == 0) {
            dlclose(qnn_handle_);
            qnn_handle_ = nullptr;
            return fail(ErrorCode::BackendUnavailable, "QnnInterface_getProviders returned 0 providers");
        }

        const QnnInterface_t* chosen = nullptr;
        uint32_t best_minor = 0;
        for (uint32_t i = 0; i < num_providers; ++i) {
            if (!providers[i]) continue;
            const auto& v = providers[i]->apiVersion.coreApiVersion;
            if (v.major != QNN_API_VERSION_MAJOR) continue;
            if (v.minor == QNN_API_VERSION_MINOR) {
                chosen = providers[i];
                break;
            }
            if (!chosen || (v.minor >= QNN_API_VERSION_MINOR && v.minor >= best_minor) ||
                (best_minor < QNN_API_VERSION_MINOR && v.minor > best_minor)) {
                chosen = providers[i];
                best_minor = v.minor;
            }
        }
        if (!chosen) chosen = providers[0];
        qnn_iface_ = chosen->QNN_INTERFACE_VER_NAME;

        if (!qnn_iface_.backendCreate || !qnn_iface_.contextCreate || !qnn_iface_.graphCreate ||
            !qnn_iface_.tensorCreateGraphTensor || !qnn_iface_.graphAddNode ||
            !qnn_iface_.graphFinalize || !qnn_iface_.graphExecute) {
            dlclose(qnn_handle_);
            qnn_handle_ = nullptr;
            return fail(ErrorCode::BackendUnavailable, "QNN provider interface missing required Graph API entrypoints");
        }

        if (qnn_iface_.backendCreate(nullptr, nullptr, &qnn_backend_) != QNN_SUCCESS || !qnn_backend_) {
            dlclose(qnn_handle_);
            qnn_handle_ = nullptr;
            return fail(ErrorCode::BackendUnavailable, "QnnBackend_create failed on HTP");
        }
        if (qnn_iface_.deviceCreate) {
            (void)qnn_iface_.deviceCreate(nullptr, nullptr, &qnn_device_);
        }
        caps_.driver_ver = (!htp_arch_.empty() ? htp_arch_ : std::string("HTP")) + " (QNN Graph Active)";
        caps_.available  = true;
        available_       = true;
        return {};
#else
        dlclose(qnn_handle_);
        qnn_handle_ = nullptr;
        caps_.driver_ver = "QNN 2.53.0 runtime bundled (SDK headers needed for Graph API)";
        return fail(ErrorCode::BackendUnavailable,
                    "libQnnHtp.so 2.53.0 bundled & verified; pass -DDREX_QNN_SDK_ROOT=<sdk> to compile QnnGraph HTP nodes");
#endif
#else
        return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU requires Qualcomm Snapdragon Android/ARM64");
#endif
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
#if defined(DREX_HAS_QNN_SDK)
        for (auto& [k, g] : graph_cache_) {
            if (g.ctx && qnn_iface_.contextFree) qnn_iface_.contextFree(g.ctx, nullptr);
        }
        graph_cache_.clear();
        if (qnn_device_ && qnn_iface_.deviceFree) {
            qnn_iface_.deviceFree(qnn_device_);
            qnn_device_ = nullptr;
        }
        if (qnn_backend_ && qnn_iface_.backendFree) {
            qnn_iface_.backendFree(qnn_backend_);
            qnn_backend_ = nullptr;
        }
#endif
#if !defined(_WIN32)
        if (qnn_handle_) {
            dlclose(qnn_handle_);
            qnn_handle_ = nullptr;
        }
#endif
        available_ = false;
        caps_.available = false;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU runtime not active");
#if defined(DREX_HAS_QNN_SDK)
        // Measure live launch latency and verify QnnGraph HTP execution actually works on device
        double measured_launch_us = 120.0;
        {
            std::vector<bf16> tiny_w(64 * 64, bf16::from_float(0.02f));
            std::vector<bf16> tiny_x(64, bf16::from_float(0.01f));
            std::vector<bf16> tiny_y(64);
            QuantLinearWeight qw(mdspan2d<const bf16>(tiny_w.data(), 64, 64));
            auto shard = upload_weight_shard(qw, 0, 64);
            if (!shard) {
                std::lock_guard<std::mutex> lk(mu_);
                available_ = false;
                caps_.available = false;
                caps_.driver_ver = (!htp_arch_.empty() ? htp_arch_ : std::string("HTP")) + " (HTP probe failed)";
                return fail(ErrorCode::BackendUnavailable, shard.error().message);
            }
            LinearOpDesc d;
            d.input_x = tiny_x.data(); d.output_y = tiny_y.data(); d.weight = &qw;
            d.M = 1; d.N_total = 64; d.K = 64; d.row_begin = 0; d.row_count = 64;

            // Warmup (builds & finalizes QnnGraph outside timed region)
            auto wt = launch_linear_async(d, &(*shard));
            Status wst = wt ? wait(*wt) : std::unexpected(wt.error());
            if (!wst) {
                free_buffer(*shard);
                std::lock_guard<std::mutex> lk(mu_);
                available_ = false;
                caps_.available = false;
                caps_.driver_ver = (!htp_arch_.empty() ? htp_arch_ : std::string("HTP")) + " (QnnGraph execution unsupported)";
                return fail(ErrorCode::BackendUnavailable, wst.error().message);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) {
                auto tk = launch_linear_async(d, &(*shard));
                if (!tk || !wait(*tk)) break;
            }
            auto t1 = std::chrono::steady_clock::now();
            measured_launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 3.0;
            free_buffer(*shard);
        }

        auto gf_res = bench_compute_gflops(64, 512, 512, 3);
        auto bw_res = bench_bandwidth_gbps(2048, 1024, 3);
        if (!gf_res || !bw_res) {
            std::lock_guard<std::mutex> lk(mu_);
            available_ = false;
            caps_.available = false;
            return fail(ErrorCode::BackendUnavailable, "Hexagon HTP live benchmark failed");
        }

        const double emp_gf = std::max(1.0, *gf_res);
        const double emp_bw = std::max(1.0, *bw_res);

        AcceleratorProfile prof;
        prof.caps              = caps_;
        prof.launch_latency_us = std::max(5.0, measured_launch_us);
        prof.sync_latency_us   = std::max(2.0, measured_launch_us * 0.2);
        prof.cache_flush_us    = 3.0;
        prof.peak_int8_gops    = emp_gf;
        prof.peak_fp16_gflops  = emp_gf;
        prof.peak_int4_gops    = emp_gf * 1.5;
        prof.mem_bw_gbps       = emp_bw;
        prof.npu_chunk_m       = 64;
        prof.ridge_ai_fp16     = prof.peak_fp16_gflops / emp_bw;
        prof.ridge_ai_q8       = prof.peak_int8_gops / emp_bw;
        prof.ridge_ai_q4       = prof.peak_int4_gops / emp_bw;
        return prof;
#else
        return fail(ErrorCode::BackendUnavailable, "QNN HTP SDK headers not compiled");
#endif
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
#if defined(DREX_HAS_QNN_SDK)
        const std::size_t bm = std::max<std::size_t>(1, M);
        const std::size_t bn = std::max<std::size_t>(64, N);
        const std::size_t bk = std::max<std::size_t>(64, K);
        const int reps = std::max(1, iters);

        std::vector<bf16> w_raw(bn * bk, bf16::from_float(0.02f));
        std::vector<bf16> x_in(bm * bk, bf16::from_float(0.01f));
        std::vector<bf16> y_out(bm * bn);
        QuantLinearWeight W(mdspan2d<const bf16>(w_raw.data(), bn, bk));
        auto shard = upload_weight_shard(W, 0, bn);
        if (!shard) return std::unexpected(shard.error());

        LinearOpDesc d;
        d.input_x = x_in.data(); d.output_y = y_out.data(); d.weight = &W;
        d.M = bm; d.N_total = bn; d.K = bk; d.row_begin = 0; d.row_count = bn;

        // Warmup builds & finalizes QnnGraph before timer starts
        auto wt = launch_linear_async(d, &(*shard));
        Status wst = wt ? wait(*wt) : std::unexpected(wt.error());
        if (!wst) {
            free_buffer(*shard);
            return std::unexpected(wst.error());
        }

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            auto tk = launch_linear_async(d, &(*shard));
            Status tst = tk ? wait(*tk) : std::unexpected(tk.error());
            if (!tst) {
                free_buffer(*shard);
                return std::unexpected(tst.error());
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        free_buffer(*shard);

        const double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        const double flops = 2.0 * static_cast<double>(bm) * static_cast<double>(bn) * static_cast<double>(bk);
        return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
#else
        (void)M; (void)N; (void)K; (void)iters;
        return fail(ErrorCode::BackendUnavailable, "QNN HTP SDK headers not compiled");
#endif
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
#if defined(DREX_HAS_QNN_SDK)
        const std::size_t bn = std::max<std::size_t>(256, N);
        const std::size_t bk = std::max<std::size_t>(256, K);
        const int reps = std::max(1, iters);

        std::vector<bf16> w_raw(bn * bk, bf16::from_float(0.02f));
        std::vector<bf16> x_in(bk, bf16::from_float(0.01f));
        std::vector<bf16> y_out(bn);
        QuantLinearWeight W(mdspan2d<const bf16>(w_raw.data(), bn, bk));
        auto shard = upload_weight_shard(W, 0, bn);
        if (!shard) return std::unexpected(shard.error());

        LinearOpDesc d;
        d.input_x = x_in.data(); d.output_y = y_out.data(); d.weight = &W;
        d.M = 1; d.N_total = bn; d.K = bk; d.row_begin = 0; d.row_count = bn;

        auto wt = launch_linear_async(d, &(*shard));
        Status wst = wt ? wait(*wt) : std::unexpected(wt.error());
        if (!wst) {
            free_buffer(*shard);
            return std::unexpected(wst.error());
        }

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            auto tk = launch_linear_async(d, &(*shard));
            Status tst = tk ? wait(*tk) : std::unexpected(tk.error());
            if (!tst) {
                free_buffer(*shard);
                return std::unexpected(tst.error());
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        free_buffer(*shard);

        const double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        const double bytes = static_cast<double>(bn) * static_cast<double>(bk); // INT8 static weight bytes on HTP
        return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
#else
        (void)N; (void)K; (void)iters;
        return fail(ErrorCode::BackendUnavailable, "QNN HTP SDK headers not compiled");
#endif
    }

    Result<DeviceBuffer> upload_weight_shard(const QuantLinearWeight& W, std::size_t row_begin, std::size_t row_count) override {
#if defined(DREX_HAS_QNN_SDK)
        if (!available_) return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
        if (!W.ptr || W.cols == 0 || row_count == 0 || row_begin + row_count > W.rows) {
            return fail(ErrorCode::InvalidArgument, "Invalid weight shard dimensions for QNN HTP");
        }
        if (is_cpu_packed_format(W.format) || !is_qnn_unpackable_format(W.format)) {
            return fail(ErrorCode::UnsupportedDtype, "QNN HTP NPU supports unpacked BF16/F16/F32 and GGUF Q4/Q5/Q6/Q8 shards");
        }

        auto* qw = new QnnQuantizedWeight();
        if (!quantize_linear_for_qnn(W, row_begin, row_count, *qw)) {
            delete qw;
            return fail(ErrorCode::InvalidArgument, "Failed to pack QNN NPU weight shard");
        }

        DeviceBuffer db;
        db.backend       = BackendKind::QnnHtp;
        db.domain        = MemoryDomain::UnifiedZeroCopy;
        db.native_handle = qw;
        db.size_bytes    = qw->is_int4 ? qw->data_i4.size() : qw->data.size();
        return db;
#else
        (void)W; (void)row_begin; (void)row_count;
        return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
#endif
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
#if defined(DREX_HAS_QNN_SDK)
        if (buf.native_handle) {
            auto* qw = static_cast<QnnQuantizedWeight*>(buf.native_handle);
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = graph_cache_.begin(); it != graph_cache_.end(); ) {
                    if (std::get<0>(it->first) == qw) {
                        if (it->second.ctx && qnn_iface_.contextFree) {
                            qnn_iface_.contextFree(it->second.ctx, nullptr);
                        }
                        it = graph_cache_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            delete qw;
            buf.native_handle = nullptr;
        }
#else
        buf.native_handle = nullptr;
#endif
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(const LinearOpDesc& desc, const DeviceBuffer* cached_weight_shard) override {
#if defined(DREX_HAS_QNN_SDK)
        if (!available_ || !cached_weight_shard || !cached_weight_shard->native_handle) {
            return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU requires cached W8A16 shard");
        }
        if (!desc.input_x || !desc.output_y || desc.M == 0 || desc.K == 0 || desc.row_count == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc for QNN HTP");
        }
        auto* qw = static_cast<const QnnQuantizedWeight*>(cached_weight_shard->native_handle);
        std::lock_guard<std::mutex> lk(mu_);
        auto* cg = get_or_build_matmul_graph_locked(qw, desc.M, desc.row_count, desc.K);
        if (!cg) return fail(ErrorCode::InternalError, "QnnGraph MatMul finalize failed");

        uint32_t in_dims[2]  = {static_cast<uint32_t>(desc.M), static_cast<uint32_t>(desc.K)};
        uint32_t out_dims[2] = {static_cast<uint32_t>(desc.M), static_cast<uint32_t>(desc.row_count)};

        Qnn_Tensor_t in_t  = QNN_TENSOR_INIT;
        in_t.version       = QNN_TENSOR_VERSION_1;
        in_t.v1.id         = cg->in_id;
        in_t.v1.type       = QNN_TENSOR_TYPE_APP_WRITE;
        in_t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        in_t.v1.rank       = 2;
        in_t.v1.dimensions = in_dims;
        in_t.v1.memType    = QNN_TENSORMEMTYPE_RAW;

        Qnn_Tensor_t out_t  = QNN_TENSOR_INIT;
        out_t.version       = QNN_TENSOR_VERSION_1;
        out_t.v1.id         = cg->out_id;
        out_t.v1.type       = QNN_TENSOR_TYPE_APP_READ;
        out_t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        out_t.v1.rank       = 2;
        out_t.v1.dimensions = out_dims;
        out_t.v1.memType    = QNN_TENSORMEMTYPE_RAW;

        const std::size_t in_elems  = desc.M * desc.K;
        const std::size_t out_elems = desc.M * desc.row_count;
        if (cg->act_mode == npu::NpuActMode::FP16) {
            if (fp16_x_.size() < in_elems)  fp16_x_.resize(in_elems);
            if (fp16_y_.size() < out_elems) fp16_y_.resize(out_elems);
            npu::bf16_to_fp16_row(desc.input_x, fp16_x_.data(), in_elems);
            in_t.v1.dataType   = QNN_DATATYPE_FLOAT_16;
            in_t.v1.clientBuf  = {fp16_x_.data(), static_cast<uint32_t>(in_elems * sizeof(std::uint16_t))};
            out_t.v1.dataType  = QNN_DATATYPE_FLOAT_16;
            out_t.v1.clientBuf = {fp16_y_.data(), static_cast<uint32_t>(out_elems * sizeof(std::uint16_t))};
            if (qnn_iface_.graphExecute(cg->graph, &in_t, 1, &out_t, 1, nullptr, nullptr) != QNN_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "QnnGraph_execute (FP16) failed on Hexagon HTP");
            }
            for (std::size_t m = 0; m < desc.M; ++m) {
                for (std::size_t r = 0; r < desc.row_count; ++r) {
                    const float bias = (desc.bias_f32 ? desc.bias_f32[desc.row_begin + r] : 0.0f)
                                     + (desc.bias_bf16 ? desc.bias_bf16[desc.row_begin + r].to_float() : 0.0f);
                    const float v = fp16_to_f32(fp16_y_[m * desc.row_count + r]) + bias;
                    desc.output_y[m * desc.N_total + desc.row_begin + r] = bf16::from_float(v);
                }
            }
        } else if (cg->act_mode == npu::NpuActMode::UFIXED16) {
            if (fp16_x_.size() < in_elems)  fp16_x_.resize(in_elems);
            if (fp16_y_.size() < out_elems) fp16_y_.resize(out_elems);
            float in_scale = 1.0f;
            std::int32_t in_off = 0;
            npu::bf16_to_ufixed16_row(desc.input_x, fp16_x_.data(), in_elems, in_scale, in_off);
            in_t.v1.dataType = QNN_DATATYPE_UFIXED_POINT_16;
            in_t.v1.quantizeParams.encodingDefinition   = QNN_DEFINITION_DEFINED;
            in_t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            in_t.v1.quantizeParams.scaleOffsetEncoding  = {in_scale, in_off};
            in_t.v1.clientBuf = {fp16_x_.data(), static_cast<uint32_t>(in_elems * sizeof(std::uint16_t))};

            out_t.v1.dataType = QNN_DATATYPE_UFIXED_POINT_16;
            out_t.v1.quantizeParams.encodingDefinition   = QNN_DEFINITION_DEFINED;
            out_t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            out_t.v1.quantizeParams.scaleOffsetEncoding  = {cg->out_scale, cg->out_offset};
            out_t.v1.clientBuf = {fp16_y_.data(), static_cast<uint32_t>(out_elems * sizeof(std::uint16_t))};
            if (qnn_iface_.graphExecute(cg->graph, &in_t, 1, &out_t, 1, nullptr, nullptr) != QNN_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "QnnGraph_execute (UFIXED16) failed on Hexagon HTP");
            }
            for (std::size_t m = 0; m < desc.M; ++m) {
                for (std::size_t r = 0; r < desc.row_count; ++r) {
                    const float bias = (desc.bias_f32 ? desc.bias_f32[desc.row_begin + r] : 0.0f)
                                     + (desc.bias_bf16 ? desc.bias_bf16[desc.row_begin + r].to_float() : 0.0f);
                    const float raw = (static_cast<float>(fp16_y_[m * desc.row_count + r]) - static_cast<float>(cg->out_offset))
                                    * cg->out_scale;
                    desc.output_y[m * desc.N_total + desc.row_begin + r] = bf16::from_float(raw + bias);
                }
            }
        } else {
            if (f32_x_.size() < in_elems)  f32_x_.resize(in_elems);
            if (f32_y_.size() < out_elems) f32_y_.resize(out_elems);
            for (std::size_t i = 0; i < in_elems; ++i) f32_x_[i] = desc.input_x[i].to_float();
            in_t.v1.dataType   = QNN_DATATYPE_FLOAT_32;
            in_t.v1.clientBuf  = {f32_x_.data(), static_cast<uint32_t>(in_elems * sizeof(float))};
            out_t.v1.dataType  = QNN_DATATYPE_FLOAT_32;
            out_t.v1.clientBuf = {f32_y_.data(), static_cast<uint32_t>(out_elems * sizeof(float))};
            if (qnn_iface_.graphExecute(cg->graph, &in_t, 1, &out_t, 1, nullptr, nullptr) != QNN_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "QnnGraph_execute (FP32) failed on Hexagon HTP");
            }
            for (std::size_t m = 0; m < desc.M; ++m) {
                for (std::size_t r = 0; r < desc.row_count; ++r) {
                    const float bias = (desc.bias_f32 ? desc.bias_f32[desc.row_begin + r] : 0.0f)
                                     + (desc.bias_bf16 ? desc.bias_bf16[desc.row_begin + r].to_float() : 0.0f);
                    desc.output_y[m * desc.N_total + desc.row_begin + r] = bf16::from_float(f32_y_[m * desc.row_count + r] + bias);
                }
            }
        }
        AsyncTicket t;
        t.backend = BackendKind::QnnHtp;
        t.pending = false;
        return t;
#else
        (void)desc; (void)cached_weight_shard;
        return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
#endif
    }

    Status wait(AsyncTicket& t) override {
        t.pending = false;
        t.handle  = nullptr;
        return {};
    }

    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(
        const ResidentModelDesc& desc) override;

private:
#if defined(DREX_HAS_QNN_SDK)
    friend class QnnHtpResidentTransformer;

    bool create_htp_graph(Qnn_ContextHandle_t ctx, const char* name, Qnn_GraphHandle_t* out_graph) {
#if DREX_HAS_QNN_HTP_GRAPH
        QnnHtpGraph_CustomConfig_t cfg_opt = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
        cfg_opt.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
        cfg_opt.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG;
        cfg_opt.optimizationOption.floatValue = 3.0f;

        QnnHtpGraph_CustomConfig_t cfg_prec = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
        cfg_prec.option = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION;
        cfg_prec.precision = QNN_PRECISION_FLOAT16;

        QnnHtpGraph_CustomConfig_t cfg_vtcm = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
        cfg_vtcm.option = QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE_IN_MB;
        cfg_vtcm.vtcmSizeInMB = static_cast<uint32_t>(std::max<std::size_t>(1, caps_.local_sram_kb / 1024));

        QnnGraph_Config_t g0 = QNN_GRAPH_CONFIG_INIT;
        g0.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g0.customConfig = &cfg_opt;
        QnnGraph_Config_t g1 = QNN_GRAPH_CONFIG_INIT;
        g1.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g1.customConfig = &cfg_prec;
        QnnGraph_Config_t g2 = QNN_GRAPH_CONFIG_INIT;
        g2.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g2.customConfig = &cfg_vtcm;
        const QnnGraph_Config_t* gcfgs[] = {&g0, &g1, &g2, nullptr};
        if (qnn_iface_.graphCreate(ctx, name, gcfgs, out_graph) == QNN_SUCCESS && *out_graph) {
            return true;
        }
#endif
        return qnn_iface_.graphCreate(ctx, name, nullptr, out_graph) == QNN_SUCCESS && *out_graph != nullptr;
    }

    QnnCompiledMatMul* get_or_build_matmul_graph_locked(const QnnQuantizedWeight* qw,
                                                        std::size_t M, std::size_t N, std::size_t K) {
        GraphKey key{qw, M, N, K};
        auto it = graph_cache_.find(key);
        if (it != graph_cache_.end()) return &it->second;

        const npu::NpuActMode req_act = npu::parse_npu_act_mode_env();
        const std::uint64_t sig[6] = {
            static_cast<std::uint64_t>(M), static_cast<std::uint64_t>(N),
            static_cast<std::uint64_t>(K), static_cast<std::uint64_t>(req_act),
            static_cast<std::uint64_t>(qw->is_int4 ? 1 : 0), qw->weight_hash
        };
        const std::string ckey = npu::NpuBinaryCache::make_key(
            "qnn", htp_arch_, "matmul", npu::fnv1a_64(sig, sizeof(sig)));

        if (qnn_iface_.contextCreateFromBinary && qnn_iface_.graphRetrieve) {
            npu::CachedContextMeta meta{};
            std::vector<std::uint8_t> bin;
            if (npu::NpuBinaryCache::load(ckey, meta, bin) && meta.num_ids >= 5) {
                Qnn_ContextHandle_t ctx = nullptr;
                Qnn_GraphHandle_t graph = nullptr;
                if (qnn_iface_.contextCreateFromBinary(
                        qnn_backend_, qnn_device_, nullptr,
                        bin.data(), static_cast<Qnn_ContextBinarySize_t>(bin.size()),
                        &ctx, nullptr) == QNN_SUCCESS && ctx &&
                    qnn_iface_.graphRetrieve(ctx, "drex_matmul", &graph) == QNN_SUCCESS && graph) {
                    const auto reloaded_mode = static_cast<npu::NpuActMode>(meta.ids[2]);
                    float out_s = 1.0f;
                    std::memcpy(&out_s, &meta.ids[3], sizeof(float));
                    const std::int32_t out_off = static_cast<std::int32_t>(meta.ids[4]);
                    auto [ins_it, _] = graph_cache_.emplace(
                        key, QnnCompiledMatMul{ctx, graph, meta.ids[0], meta.ids[1], reloaded_mode, out_s, out_off, M, N, K});
                    return &ins_it->second;
                }
                if (ctx && qnn_iface_.contextFree) qnn_iface_.contextFree(ctx, nullptr);
            }
        }

        auto try_compile = [&](npu::NpuActMode act_mode, bool try_int4) -> bool {
            Qnn_ContextHandle_t ctx = nullptr;
            if (qnn_iface_.contextCreate(qnn_backend_, qnn_device_, nullptr, &ctx) != QNN_SUCCESS || !ctx) {
                return false;
            }
            Qnn_GraphHandle_t graph = nullptr;
            if (!create_htp_graph(ctx, "drex_matmul", &graph)) {
                qnn_iface_.contextFree(ctx, nullptr);
                return false;
            }

            uint32_t in_dims[2]  = {static_cast<uint32_t>(M), static_cast<uint32_t>(K)};
            uint32_t w_dims[2]   = {static_cast<uint32_t>(N), static_cast<uint32_t>(K)};
            uint32_t out_dims[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(N)};

            const Qnn_DataType_t act_dt = (act_mode == npu::NpuActMode::FP16) ? QNN_DATATYPE_FLOAT_16
                                        : (act_mode == npu::NpuActMode::UFIXED16 ? QNN_DATATYPE_UFIXED_POINT_16
                                                                                 : QNN_DATATYPE_FLOAT_32);
            const float out_scale = (act_mode == npu::NpuActMode::UFIXED16) ? (32.0f / 65535.0f) : 1.0f;
            const std::int32_t out_off = (act_mode == npu::NpuActMode::UFIXED16) ? 32768 : 0;

            Qnn_Tensor_t t_in = QNN_TENSOR_INIT;
            t_in.version       = QNN_TENSOR_VERSION_1;
            t_in.v1.name       = "X";
            t_in.v1.type       = QNN_TENSOR_TYPE_APP_WRITE;
            t_in.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t_in.v1.dataType   = act_dt;
            t_in.v1.rank       = 2;
            t_in.v1.dimensions = in_dims;
            if (act_mode == npu::NpuActMode::UFIXED16) {
                t_in.v1.quantizeParams.encodingDefinition   = QNN_DEFINITION_DEFINED;
                t_in.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
                t_in.v1.quantizeParams.scaleOffsetEncoding  = {16.0f / 65535.0f, 32768};
            }

            Qnn_Tensor_t t_w = QNN_TENSOR_INIT;
            t_w.version       = QNN_TENSOR_VERSION_1;
            t_w.v1.name       = "W";
            t_w.v1.type       = QNN_TENSOR_TYPE_STATIC;
            t_w.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t_w.v1.quantizeParams.encodingDefinition   = QNN_DEFINITION_DEFINED;
            t_w.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            t_w.v1.quantizeParams.scaleOffsetEncoding.offset = 0;
            t_w.v1.rank       = 2;
            t_w.v1.dimensions = w_dims;
            t_w.v1.memType    = QNN_TENSORMEMTYPE_RAW;
            if (try_int4 && qw->is_int4 && !qw->data_i4.empty()) {
                t_w.v1.dataType = QNN_DATATYPE_SFIXED_POINT_4;
                t_w.v1.quantizeParams.scaleOffsetEncoding.scale = qw->scale_i4;
                t_w.v1.clientBuf = {const_cast<std::uint8_t*>(qw->data_i4.data()), static_cast<uint32_t>(qw->data_i4.size())};
            } else {
                t_w.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
                t_w.v1.quantizeParams.scaleOffsetEncoding.scale = qw->scale;
                t_w.v1.clientBuf = {const_cast<std::int8_t*>(qw->data.data()), static_cast<uint32_t>(qw->data.size())};
            }

            Qnn_Tensor_t t_out = QNN_TENSOR_INIT;
            t_out.version       = QNN_TENSOR_VERSION_1;
            t_out.v1.name       = "Y";
            t_out.v1.type       = QNN_TENSOR_TYPE_APP_READ;
            t_out.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t_out.v1.dataType   = act_dt;
            t_out.v1.rank       = 2;
            t_out.v1.dimensions = out_dims;
            if (act_mode == npu::NpuActMode::UFIXED16) {
                t_out.v1.quantizeParams.encodingDefinition   = QNN_DEFINITION_DEFINED;
                t_out.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
                t_out.v1.quantizeParams.scaleOffsetEncoding  = {out_scale, out_off};
            }

            if (qnn_iface_.tensorCreateGraphTensor(graph, &t_in) != QNN_SUCCESS ||
                qnn_iface_.tensorCreateGraphTensor(graph, &t_w) != QNN_SUCCESS ||
                qnn_iface_.tensorCreateGraphTensor(graph, &t_out) != QNN_SUCCESS) {
                qnn_iface_.contextFree(ctx, nullptr);
                return false;
            }

            Qnn_Param_t tr_param = QNN_PARAM_INIT;
            tr_param.paramType              = QNN_PARAMTYPE_SCALAR;
            tr_param.name                   = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
            tr_param.scalarParam.dataType   = QNN_DATATYPE_BOOL_8;
            tr_param.scalarParam.bool8Value = 1;

            Qnn_Tensor_t inputs[2]  = {t_in, t_w};
            Qnn_Tensor_t outputs[1] = {t_out};
            Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
            op.version         = QNN_OPCONFIG_VERSION_1;
            op.v1.name         = "matmul_0";
            op.v1.packageName  = QNN_OP_PACKAGE_NAME_QTI_AISW;
            op.v1.typeName     = QNN_OP_MAT_MUL;
            op.v1.numOfParams  = 1;
            op.v1.params       = &tr_param;
            op.v1.numOfInputs  = 2;
            op.v1.inputTensors = inputs;
            op.v1.numOfOutputs = 1;
            op.v1.outputTensors = outputs;

            if (qnn_iface_.graphAddNode(graph, op) != QNN_SUCCESS ||
                qnn_iface_.graphFinalize(graph, nullptr, nullptr) != QNN_SUCCESS) {
                qnn_iface_.contextFree(ctx, nullptr);
                return false;
            }

            if (qnn_iface_.contextGetBinarySize && qnn_iface_.contextGetBinary) {
                Qnn_ContextBinarySize_t bin_sz = 0, written = 0;
                if (qnn_iface_.contextGetBinarySize(ctx, &bin_sz) == QNN_SUCCESS && bin_sz > 0) {
                    std::vector<std::uint8_t> bin(static_cast<std::size_t>(bin_sz));
                    if (qnn_iface_.contextGetBinary(ctx, bin.data(), bin_sz, &written) == QNN_SUCCESS && written > 0) {
                        npu::CachedContextMeta meta{};
                        meta.num_ids = 5;
                        meta.ids[0]  = t_in.v1.id;
                        meta.ids[1]  = t_out.v1.id;
                        meta.ids[2]  = static_cast<std::uint32_t>(act_mode);
                        std::memcpy(&meta.ids[3], &out_scale, sizeof(float));
                        meta.ids[4]  = static_cast<std::uint32_t>(out_off);
                        (void)npu::NpuBinaryCache::save(ckey, meta, bin.data(), static_cast<std::size_t>(written));
                    }
                }
            }

            graph_cache_.emplace(key, QnnCompiledMatMul{ctx, graph, t_in.v1.id, t_out.v1.id, act_mode, out_scale, out_off, M, N, K});
            return true;
        };

        if (try_compile(req_act, qw->is_int4) ||
            (qw->is_int4 && try_compile(req_act, false)) ||
            (req_act != npu::NpuActMode::FP16 && try_compile(npu::NpuActMode::FP16, false)) ||
            (req_act != npu::NpuActMode::FP32 && try_compile(npu::NpuActMode::FP32, false))) {
            return &graph_cache_.at(key);
        }
        return nullptr;
    }
#endif

    void probe_hexagon_silicon() noexcept {
#if defined(__ANDROID__)
        auto get_prop = [](const char* key) -> std::string {
            char buf[PROP_VALUE_MAX + 1] = {};
            int len = __system_property_get(key, buf);
            return (len > 0) ? std::string(buf, static_cast<std::size_t>(len)) : std::string{};
        };
        auto read_line = [](const char* path) -> std::string {
            std::ifstream f(path);
            std::string s;
            if (std::getline(f, s)) {
                while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
            }
            return s;
        };
        auto to_upper = [](std::string s) {
            for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            return s;
        };

        // SELinux-safe Android properties work on ALL OEM ROMs (Samsung, Xiaomi/POCO, iQOO, OnePlus, Nothing, etc.)
        const std::string prop_soc  = get_prop("ro.soc.model");
        const std::string prop_mfg  = get_prop("ro.soc.manufacturer");
        const std::string prop_plat = get_prop("ro.board.platform");
        const std::string prop_hw   = get_prop("ro.hardware");
        const std::string sys_mach  = read_line("/sys/devices/soc0/machine");
        const std::string soc_id    = read_line("/sys/devices/soc0/soc_id");

        const std::string soc_raw = !prop_soc.empty() ? prop_soc
                                  : (!sys_mach.empty() ? sys_mach : prop_plat);
        const std::string soc_up  = to_upper(soc_raw);
        const std::string mfg_up  = to_upper(prop_mfg);
        const std::string plat_up = to_upper(prop_plat);
        const std::string hw_up   = to_upper(prop_hw);

        // Dynamic FastRPC check (present on every Qualcomm Snapdragon Hexagon DSP/NPU)
        bool has_cdsprpc = false;
        if (void* h = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL)) {
            has_cdsprpc = true;
            dlclose(h);
        }

        const bool is_qualcomm =
            (mfg_up.find("QTI") != std::string::npos) ||
            (mfg_up.find("QUALCOMM") != std::string::npos) ||
            (hw_up.find("QCOM") != std::string::npos) ||
            (soc_up.rfind("SM", 0) == 0) ||
            (soc_up.rfind("QCS", 0) == 0) ||
            (soc_up.rfind("SDM", 0) == 0) ||
            has_cdsprpc;

        if (!is_qualcomm) return;

        const std::size_t total_kb = read_proc_meminfo_kb("MemTotal:");
        const std::size_t uma_npu_mb = total_kb > 0 ? std::max<std::size_t>(1024, (total_kb / 1024) / 2) : 4096;

        auto fill_htp = [&](std::string name, std::string arch, std::size_t vtcm_kb) {
            htp_arch_                 = arch;
            caps_.name                = std::move(name);
            caps_.driver_ver          = std::move(arch) + " (QNN 2.53.0 bundled)";
            caps_.is_uma              = true;
            caps_.supports_zero_copy  = true;
            caps_.supports_fp16       = true;
            caps_.supports_int8_dp4a  = true;
            caps_.supports_int4       = true;
            caps_.supports_graph_exec = true;
            caps_.local_sram_kb       = vtcm_kb;
            caps_.global_mem_mb       = uma_npu_mb;
        };

        if (soc_up.find("SM8850") != std::string::npos) {
            fill_htp("Qualcomm Hexagon HTP v81 (Snapdragon 8 Elite Gen 2)", "HTP-v81", 8192);
        } else if (soc_up.find("SM8750") != std::string::npos || plat_up == "SUN" || soc_id == "618" || soc_id == "639") {
            fill_htp("Qualcomm Hexagon HTP v79 (Snapdragon 8 Elite)", "HTP-v79", 8192);
        } else if (soc_up.find("SM8735") != std::string::npos || plat_up == "TUNA") {
            fill_htp("Qualcomm Hexagon HTP v73 (Snapdragon 8s Gen 4)", "HTP-v73", 8192);
        } else if (soc_up.find("SM8650") != std::string::npos || plat_up == "PINEAPPLE" || soc_id == "557") {
            fill_htp("Qualcomm Hexagon HTP v75 (Snapdragon 8 Gen 3)", "HTP-v75", 8192);
        } else if (soc_up.find("SM8635") != std::string::npos || plat_up == "CLIFFS") {
            fill_htp("Qualcomm Hexagon HTP v73 (Snapdragon 8s Gen 3)", "HTP-v73", 4096);
        } else if (soc_up.find("SM8550") != std::string::npos || plat_up == "KALAMA") {
            fill_htp("Qualcomm Hexagon HTP v73 (Snapdragon 8 Gen 2)", "HTP-v73", 8192);
        } else if (soc_up.find("SM7675") != std::string::npos) {
            fill_htp("Qualcomm Hexagon HTP v73 (Snapdragon 7+ Gen 3)", "HTP-v73", 4096);
        } else {
            const std::string label = !soc_raw.empty() ? soc_raw : "Snapdragon";
            fill_htp("Qualcomm Hexagon HTP NPU (" + label + ")", "HTP", 4096);
        }
#endif
    }

    std::mutex mu_;
    void* qnn_handle_ = nullptr;
    bool available_ = false;
    std::string htp_arch_;
    AcceleratorCaps caps_;
#if defined(DREX_HAS_QNN_SDK)
    using GraphKey = std::tuple<const QnnQuantizedWeight*, std::size_t, std::size_t, std::size_t>;
    QNN_INTERFACE_VER_TYPE qnn_iface_{};
    Qnn_BackendHandle_t qnn_backend_ = nullptr;
    Qnn_DeviceHandle_t  qnn_device_  = nullptr;
    std::map<GraphKey, QnnCompiledMatMul> graph_cache_;
    std::vector<std::uint16_t> fp16_x_, fp16_y_;
    std::vector<float> f32_x_, f32_y_;
#endif
};

#if defined(DREX_HAS_QNN_SDK)
// ============================================================================
// Fused Transformer Block QnnGraph Engine (QnnHtpResidentTransformer)
// Executes RMSNorm -> QKV inside one 8MB-VTCM FP16/W8(W4) QnnGraph, runs NEON
// QK-Norm + RoPE + FlashGQA + O_proj across CPU/NPU, then executes
// Residual -> RMSNorm -> SwiGLU -> Residual inside a second 8MB-VTCM QnnGraph.
// Both compiled graphs serialize via NpuBinaryCache for instant startup!
// ============================================================================
class QnnHtpResidentTransformer final : public IResidentTransformer {
public:
    explicit QnnHtpResidentTransformer(QnnHtpBackend& backend)
        : parent_(backend), hw_(HardwareProfile::probe_live()), rp_(hw_), pool_(hw_) {}

    ~QnnHtpResidentTransformer() override { destroy_all(); }

    Status init(const ResidentModelDesc& desc) {
        if (!parent_.is_available()) return fail(ErrorCode::BackendUnavailable, "QNN HTP NPU not active");
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.intermediate_size == 0 ||
            desc.head_dim == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc for QNN HTP");
        }
        if (desc.final_logit_softcap > 0.0f) {
            return fail(ErrorCode::UnsupportedDtype, "QNN HTP resident requires standard dense SwiGLU/GQA layers");
        }
        for (const auto& l : desc.layers) {
            if (l.has_output_gate || l.use_geglu || l.sliding_window > 0 ||
                l.attn_logit_softcap > 0.0f || l.attn_scale_override > 0.0f ||
                l.pre_ffn_norm_w != nullptr || l.post_ffn_norm_w != nullptr ||
                l.bq != nullptr || l.bk != nullptr || l.bv != nullptr) {
                return fail(ErrorCode::UnsupportedDtype, "QNN HTP resident requires standard dense SwiGLU/GQA layers");
            }
        }

        H_            = desc.hidden_size;
        I_            = desc.intermediate_size;
        V_            = desc.vocab_size;
        num_heads_    = desc.num_heads;
        num_kv_heads_ = desc.num_kv_heads;
        head_dim_     = desc.head_dim;
        rotary_dim_   = (desc.rotary_dim > 0) ? desc.rotary_dim : desc.head_dim;
        max_seq_      = desc.max_seq_len;
        max_batch_    = std::max<std::size_t>(1, desc.max_batch_size);
        q_dim_        = num_heads_ * head_dim_;
        kv_dim_       = num_kv_heads_ * head_dim_;
        has_lm_head_  = desc.has_lm_head;

        if (desc.cos_table && desc.sin_table && max_seq_ > 0 && rotary_dim_ >= 2) {
            RopeScalingConfig rsc;
            rsc.interleaved = desc.rope_interleaved;
            rope_ = RotaryEmbedding(max_seq_, rotary_dim_, 10000.0f, false, {16, 24, 24}, rsc);
            std::memcpy(const_cast<float*>(rope_.cos_ptr()), desc.cos_table, max_seq_ * (rotary_dim_ / 2) * sizeof(float));
            std::memcpy(const_cast<float*>(rope_.sin_ptr()), desc.sin_table, max_seq_ * (rotary_dim_ / 2) * sizeof(float));
        }
        kv_cache_ = KVCache(desc.layers.size(), num_kv_heads_, max_seq_, head_dim_, max_batch_, false, desc.kv_dtype);

        layers_.resize(desc.layers.size());
        for (std::size_t l = 0; l < desc.layers.size(); ++l) {
            const auto& src = desc.layers[l];
            auto& dst       = layers_[l];
            dst.eps = src.norm_eps;
            dst.in_norm_fp16.resize(H_);
            dst.post_norm_fp16.resize(H_);
            for (std::size_t i = 0; i < H_; ++i) {
                const float g1 = src.norm_zero_centered ? (1.0f + src.in_norm_w[i].to_float()) : src.in_norm_w[i].to_float();
                const float g2 = src.norm_zero_centered ? (1.0f + src.post_norm_w[i].to_float()) : src.post_norm_w[i].to_float();
                dst.in_norm_fp16[i]   = npu::f32_to_fp16_bits(g1);
                dst.post_norm_fp16[i] = npu::f32_to_fp16_bits(g2);
            }
            if (!quantize_linear_for_qnn(src.wq, 0, src.wq.rows, dst.wq) ||
                !quantize_linear_for_qnn(src.wk, 0, src.wk.rows, dst.wk) ||
                !quantize_linear_for_qnn(src.wv, 0, src.wv.rows, dst.wv) ||
                !quantize_linear_for_qnn(src.w_gate, 0, src.w_gate.rows, dst.w_gate) ||
                !quantize_linear_for_qnn(src.w_up,   0, src.w_up.rows,   dst.w_up) ||
                !quantize_linear_for_qnn(src.w_down, 0, src.w_down.rows, dst.w_down)) {
                return fail(ErrorCode::UnsupportedDtype, "Failed to pack QNN resident layer weights");
            }
            auto sh_wo = parent_.upload_weight_shard(src.wo, 0, src.wo.rows);
            if (!sh_wo) return std::unexpected(sh_wo.error());
            dst.wo_raw   = src.wo;
            dst.wo_shard = *sh_wo;
            if (src.q_norm_w) {
                dst.q_norm_vec.assign(src.q_norm_w, src.q_norm_w + head_dim_);
                dst.q_norm = RMSNorm(mdspan1d<const bf16>(dst.q_norm_vec.data(), head_dim_), src.norm_eps, src.norm_zero_centered);
            }
            if (src.k_norm_w) {
                dst.k_norm_vec.assign(src.k_norm_w, src.k_norm_w + head_dim_);
                dst.k_norm = RMSNorm(mdspan1d<const bf16>(dst.k_norm_vec.data(), head_dim_), src.norm_eps, src.norm_zero_centered);
            }
        }

        if (has_lm_head_) {
            final_norm_vec_.assign(desc.final_norm_w, desc.final_norm_w + H_);
            final_norm_ = RMSNorm(mdspan1d<const bf16>(final_norm_vec_.data(), H_), desc.final_norm_eps, desc.final_norm_zero_centered);
            lm_head_raw_ = desc.lm_head_w;
            auto sh_lm = parent_.upload_weight_shard(desc.lm_head_w, 0, desc.lm_head_w.rows);
            if (!sh_lm) return std::unexpected(sh_lm.error());
            lm_head_shard_ = *sh_lm;
        }
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return layers_.size(); }
    bool        has_lm_head() const noexcept override { return has_lm_head_; }
    bool        graph_enabled() const noexcept override { return !layers_.empty(); }
    void        reset() noexcept override { kv_cache_.reset(); }
    void        rewind(std::size_t new_seq_len, std::size_t batch_idx = 0) noexcept override {
        kv_cache_.rewind(new_seq_len, batch_idx);
    }
    Status      ensure_batch_capacity(std::size_t batch_size) override {
        kv_cache_.ensure_batch_size(batch_size);
        max_batch_ = std::max(max_batch_, batch_size);
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_len == 0) return fail(ErrorCode::InvalidArgument, "Invalid QNN greedy args");
        std::array<std::size_t, 1> sl{seq_len}, pl{past_len};
        std::vector<float> logits(V_);
        auto st = forward_logits(hidden_in, sl, pl, logits.data(), out_linear_ops, out_linear_rows);
        if (!st) return std::unexpected(st.error());
        std::size_t best_id = 0;
        float best_val = logits[0];
        for (std::size_t i = 1; i < V_; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        }
        return best_id;
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_lens.empty()) return fail(ErrorCode::InvalidArgument, "Invalid QNN batch greedy args");
        const std::size_t B = seq_lens.size();
        std::vector<float> logits(B * V_);
        auto st = forward_logits(hidden_in, seq_lens, past_lens, logits.data(), out_linear_ops, out_linear_rows);
        if (!st) return std::unexpected(st.error());
        std::vector<std::size_t> out(B);
        for (std::size_t b = 0; b < B; ++b) {
            std::size_t best = 0;
            float bv = logits[b * V_];
            for (std::size_t v = 1; v < V_; ++v) {
                if (logits[b * V_ + v] > bv) { bv = logits[b * V_ + v]; best = v; }
            }
            out[b] = best;
        }
        return out;
    }

    Status forward_logits(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !logits_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid QNN forward_logits args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        std::vector<bf16> h_buf(total_tok * H_);
        auto st = forward_layers(hidden_in, h_buf.data(), seq_lens, past_lens, out_linear_ops, out_linear_rows);
        if (!st) return st;

        std::vector<bf16> last_in(B * H_), last_norm(B * H_), lm_bf16(B * V_);
        std::size_t off = 0;
        for (std::size_t b = 0; b < B; ++b) {
            if (seq_lens[b] == 0) {
                return fail(ErrorCode::InvalidArgument, "Empty sequence length in QNN forward_greedy");
            }
            std::memcpy(last_in.data() + b * H_, h_buf.data() + (off + seq_lens[b] - 1) * H_, H_ * sizeof(bf16));
            off += seq_lens[b];
        }
        final_norm_.forward(mdspan2d<const bf16>(last_in.data(), B, H_), mdspan2d<bf16>(last_norm.data(), B, H_), rp_, pool_);

        LinearOpDesc lmd;
        lmd.input_x = last_norm.data(); lmd.output_y = lm_bf16.data(); lmd.weight = &lm_head_raw_;
        lmd.M = B; lmd.N_total = V_; lmd.K = H_; lmd.row_begin = 0; lmd.row_count = V_;
        auto tk = parent_.launch_linear_async(lmd, &lm_head_shard_);
        if (!tk || !parent_.wait(*tk)) return fail(ErrorCode::DeviceLost, "QNN HTP LM head failed");
        out_linear_ops += 1;
        out_linear_rows += V_;
        for (std::size_t i = 0; i < B * V_; ++i) logits_out[i] = lm_bf16[i].to_float();
        return {};
    }

    Status forward_layers(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!hidden_in || !hidden_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid QNN forward_layers args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (total_tok == 0) return {};

        std::memcpy(hidden_out, hidden_in, total_tok * H_ * sizeof(bf16));
        std::vector<bf16> q_buf(total_tok * q_dim_), k_buf(total_tok * kv_dim_), v_buf(total_tok * kv_dim_);
        std::vector<bf16> attn_out(total_tok * q_dim_), delta_buf(total_tok * H_);
        std::vector<std::uint16_t> h16_in(total_tok * H_), h16_delta(total_tok * H_), h16_out(total_tok * H_);
        std::vector<std::uint16_t> q16(total_tok * q_dim_), k16(total_tok * kv_dim_), v16(total_tok * kv_dim_);

        out_linear_ops  = 0;
        out_linear_rows = 0;

        for (std::size_t l = 0; l < layers_.size(); ++l) {
            auto& lay = layers_[l];
            FusedQkvGraph* qkv_g = nullptr;
            FusedFfnGraph* ffn_g = nullptr;
            {
                std::lock_guard<std::mutex> lk(parent_.mu_);
                qkv_g = get_or_build_qkv_locked(l, lay, total_tok);
                ffn_g = get_or_build_ffn_locked(l, lay, total_tok);
            }
            if (!qkv_g || !ffn_g) {
                return fail(ErrorCode::InternalError, "Failed to finalize fused VTCM QnnGraph block");
            }

            // 1. Fused VTCM QnnGraph: RMSNorm(hidden) -> MatMul(Q, K, V)
            npu::bf16_to_fp16_row(hidden_out, h16_in.data(), total_tok * H_);
            uint32_t dim_h[2] = {static_cast<uint32_t>(total_tok), static_cast<uint32_t>(H_)};
            uint32_t dim_q[2] = {static_cast<uint32_t>(total_tok), static_cast<uint32_t>(q_dim_)};
            uint32_t dim_k[2] = {static_cast<uint32_t>(total_tok), static_cast<uint32_t>(kv_dim_)};
            Qnn_Tensor_t qin = make_io_t(qkv_g->id_in, QNN_TENSOR_TYPE_APP_WRITE, dim_h, h16_in.data(), total_tok * H_ * 2);
            Qnn_Tensor_t qouts[3] = {
                make_io_t(qkv_g->id_q, QNN_TENSOR_TYPE_APP_READ, dim_q, q16.data(), total_tok * q_dim_ * 2),
                make_io_t(qkv_g->id_k, QNN_TENSOR_TYPE_APP_READ, dim_k, k16.data(), total_tok * kv_dim_ * 2),
                make_io_t(qkv_g->id_v, QNN_TENSOR_TYPE_APP_READ, dim_k, v16.data(), total_tok * kv_dim_ * 2),
            };
            {
                std::lock_guard<std::mutex> lk(parent_.mu_);
                if (parent_.qnn_iface_.graphExecute(qkv_g->graph, &qin, 1, qouts, 3, nullptr, nullptr) != QNN_SUCCESS) {
                    return fail(ErrorCode::DeviceLost, "QnnGraph fused QKV execute failed");
                }
            }
            npu::fp16_to_bf16_row(q16.data(), q_buf.data(), total_tok * q_dim_);
            npu::fp16_to_bf16_row(k16.data(), k_buf.data(), total_tok * kv_dim_);
            npu::fp16_to_bf16_row(v16.data(), v_buf.data(), total_tok * kv_dim_);

            // 2. QK-Norm + RoPE + KV scatter + Online-Softmax FlashGQA
            std::size_t off = 0;
            for (std::size_t b = 0; b < B; ++b) {
                const std::size_t sb = seq_lens[b], pb = past_lens[b];
                for (std::size_t t = 0; t < sb; ++t) {
                    const std::size_t gt = off + t, pos = pb + t;
                    for (std::size_t h = 0; h < num_heads_; ++h) {
                        std::span<bf16> qh(q_buf.data() + gt * q_dim_ + h * head_dim_, head_dim_);
                        if (lay.q_norm.valid()) lay.q_norm.apply_in_place(qh);
                        rope_.apply_head(qh, pos);
                    }
                    for (std::size_t kvh = 0; kvh < num_kv_heads_; ++kvh) {
                        std::span<bf16> kh(k_buf.data() + gt * kv_dim_ + kvh * head_dim_, head_dim_);
                        if (lay.k_norm.valid()) lay.k_norm.apply_in_place(kh);
                        rope_.apply_head(kh, pos);
                        kv_cache_.store_kv_token(l, b, kvh, pos, kh.data(), v_buf.data() + gt * kv_dim_ + kvh * head_dim_);
                    }
                }
                ops::flash_gqa_bf16(
                    mdspan2d<bf16>(attn_out.data() + off * q_dim_, sb, q_dim_),
                    mdspan2d<const bf16>(q_buf.data() + off * q_dim_, sb, q_dim_),
                    kv_cache_.k_layer_const(l, b), kv_cache_.v_layer_const(l, b),
                    pb, num_heads_, num_kv_heads_, head_dim_, rp_, pool_);
                off += sb;
            }

            // 3. Output projection on HTP
            LinearOpDesc od;
            od.input_x = attn_out.data(); od.output_y = delta_buf.data(); od.weight = &lay.wo_raw;
            od.M = total_tok; od.N_total = H_; od.K = q_dim_; od.row_begin = 0; od.row_count = H_;
            auto wtk = parent_.launch_linear_async(od, &lay.wo_shard);
            if (!wtk || !parent_.wait(*wtk)) return fail(ErrorCode::DeviceLost, "QNN HTP wo proj failed");

            // 4. Fused VTCM QnnGraph: h1 = hidden + delta -> RMSNorm -> SwiGLU -> hidden + ffn_out
            npu::bf16_to_fp16_row(delta_buf.data(), h16_delta.data(), total_tok * H_);
            Qnn_Tensor_t fins[2] = {
                make_io_t(ffn_g->id_h, QNN_TENSOR_TYPE_APP_WRITE, dim_h, h16_in.data(),    total_tok * H_ * 2),
                make_io_t(ffn_g->id_d, QNN_TENSOR_TYPE_APP_WRITE, dim_h, h16_delta.data(), total_tok * H_ * 2),
            };
            Qnn_Tensor_t fout = make_io_t(ffn_g->id_out, QNN_TENSOR_TYPE_APP_READ, dim_h, h16_out.data(), total_tok * H_ * 2);
            {
                std::lock_guard<std::mutex> lk(parent_.mu_);
                if (parent_.qnn_iface_.graphExecute(ffn_g->graph, fins, 2, &fout, 1, nullptr, nullptr) != QNN_SUCCESS) {
                    return fail(ErrorCode::DeviceLost, "QnnGraph fused FFN execute failed");
                }
            }
            npu::fp16_to_bf16_row(h16_out.data(), hidden_out, total_tok * H_);

            out_linear_ops  += 7;
            out_linear_rows += q_dim_ + 2 * kv_dim_ + H_ + 2 * I_ + H_;
        }
        return {};
    }

private:
    struct FusedQkvGraph { Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t graph = nullptr; uint32_t id_in = 0, id_q = 0, id_k = 0, id_v = 0; };
    struct FusedFfnGraph { Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t graph = nullptr; uint32_t id_h = 0, id_d = 0, id_out = 0; };

    struct LayerData {
        float eps = 1e-6f;
        std::vector<std::uint16_t> in_norm_fp16, post_norm_fp16;
        QnnQuantizedWeight wq, wk, wv, w_gate, w_up, w_down;
        QuantLinearWeight wo_raw;
        DeviceBuffer wo_shard;
        std::vector<bf16> q_norm_vec, k_norm_vec;
        RMSNorm q_norm, k_norm;
        std::map<std::size_t, FusedQkvGraph> qkv_graphs;
        std::map<std::size_t, FusedFfnGraph> ffn_graphs;
    };

    static Qnn_Tensor_t make_io_t(uint32_t id, Qnn_TensorType_t type, uint32_t* dims, void* ptr, uint32_t bytes) {
        Qnn_Tensor_t t = QNN_TENSOR_INIT;
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.id = id;
        t.v1.type = type;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = QNN_DATATYPE_FLOAT_16;
        t.v1.rank = 2;
        t.v1.dimensions = dims;
        t.v1.memType = QNN_TENSORMEMTYPE_RAW;
        t.v1.clientBuf = {ptr, bytes};
        return t;
    }

    static void fill_weight_tensor(Qnn_Tensor_t& t, const char* name, uint32_t* dims, const QnnQuantizedWeight& qw) {
        t = QNN_TENSOR_INIT;
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.name = name;
        t.v1.type = QNN_TENSOR_TYPE_STATIC;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v1.quantizeParams.scaleOffsetEncoding.offset = 0;
        t.v1.rank = 2;
        t.v1.dimensions = dims;
        t.v1.memType = QNN_TENSORMEMTYPE_RAW;
        if (qw.is_int4 && !qw.data_i4.empty()) {
            t.v1.dataType = QNN_DATATYPE_SFIXED_POINT_4;
            t.v1.quantizeParams.scaleOffsetEncoding.scale = qw.scale_i4;
            t.v1.clientBuf = {const_cast<std::uint8_t*>(qw.data_i4.data()), static_cast<uint32_t>(qw.data_i4.size())};
        } else {
            t.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
            t.v1.quantizeParams.scaleOffsetEncoding.scale = qw.scale;
            t.v1.clientBuf = {const_cast<std::int8_t*>(qw.data.data()), static_cast<uint32_t>(qw.data.size())};
        }
    }

    bool add_rmsnorm(Qnn_GraphHandle_t g, const char* op_name, const Qnn_Tensor_t& in, const Qnn_Tensor_t& gamma,
                     const Qnn_Tensor_t& out, float eps) {
        static uint32_t ax = 1u;
        uint32_t ax_dim[1] = {1u};
        Qnn_Param_t params[2] = {QNN_PARAM_INIT, QNN_PARAM_INIT};
        params[0].paramType = QNN_PARAMTYPE_SCALAR;
        params[0].name = QNN_OP_RMS_NORM_PARAM_EPSILON;
        params[0].scalarParam.dataType = QNN_DATATYPE_FLOAT_32;
        params[0].scalarParam.floatValue = eps;
        params[1].paramType = QNN_PARAMTYPE_TENSOR;
        params[1].name = QNN_OP_RMS_NORM_PARAM_AXES;
        params[1].tensorParam = QNN_TENSOR_INIT;
        params[1].tensorParam.version = QNN_TENSOR_VERSION_1;
        params[1].tensorParam.v1.type = QNN_TENSOR_TYPE_STATIC;
        params[1].tensorParam.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        params[1].tensorParam.v1.dataType = QNN_DATATYPE_UINT_32;
        params[1].tensorParam.v1.rank = 1;
        params[1].tensorParam.v1.dimensions = ax_dim;
        params[1].tensorParam.v1.memType = QNN_TENSORMEMTYPE_RAW;
        params[1].tensorParam.v1.clientBuf = {&ax, sizeof(ax)};
        Qnn_Tensor_t ins[2] = {in, gamma}, outs[1] = {out};
        Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
        op.version = QNN_OPCONFIG_VERSION_1;
        op.v1.name = op_name; op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW; op.v1.typeName = QNN_OP_RMS_NORM;
        op.v1.numOfParams = 2; op.v1.params = params;
        op.v1.numOfInputs = 2; op.v1.inputTensors = ins;
        op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;
        return parent_.qnn_iface_.graphAddNode(g, op) == QNN_SUCCESS;
    }

    bool add_matmul(Qnn_GraphHandle_t g, const char* op_name, const Qnn_Tensor_t& a, const Qnn_Tensor_t& b,
                    const Qnn_Tensor_t& out) {
        Qnn_Param_t p = QNN_PARAM_INIT;
        p.paramType = QNN_PARAMTYPE_SCALAR;
        p.name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
        p.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
        p.scalarParam.bool8Value = 1;
        Qnn_Tensor_t ins[2] = {a, b}, outs[1] = {out};
        Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
        op.version = QNN_OPCONFIG_VERSION_1;
        op.v1.name = op_name; op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW; op.v1.typeName = QNN_OP_MAT_MUL;
        op.v1.numOfParams = 1; op.v1.params = &p;
        op.v1.numOfInputs = 2; op.v1.inputTensors = ins;
        op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;
        return parent_.qnn_iface_.graphAddNode(g, op) == QNN_SUCCESS;
    }

    bool add_eltwise(Qnn_GraphHandle_t g, const char* op_name, const char* op_type,
                     const Qnn_Tensor_t* ins, uint32_t nin, const Qnn_Tensor_t& out) {
        Qnn_Tensor_t outs[1] = {out};
        Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
        op.version = QNN_OPCONFIG_VERSION_1;
        op.v1.name = op_name; op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW; op.v1.typeName = op_type;
        op.v1.numOfInputs = nin; op.v1.inputTensors = const_cast<Qnn_Tensor_t*>(ins);
        op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;
        return parent_.qnn_iface_.graphAddNode(g, op) == QNN_SUCCESS;
    }

    FusedQkvGraph* get_or_build_qkv_locked(std::size_t layer_idx, LayerData& lay, std::size_t M) {
        auto it = lay.qkv_graphs.find(M);
        if (it != lay.qkv_graphs.end()) return &it->second;

        const std::string gname = "drex_qkv_l" + std::to_string(layer_idx);
        const std::uint64_t sig[5] = {layer_idx, M, lay.wq.weight_hash, lay.wk.weight_hash, lay.wv.weight_hash};
        const std::string ckey = npu::NpuBinaryCache::make_key("qnn", parent_.htp_arch_, gname, npu::fnv1a_64(sig, sizeof(sig)));
        if (parent_.qnn_iface_.contextCreateFromBinary && parent_.qnn_iface_.graphRetrieve) {
            npu::CachedContextMeta meta{};
            std::vector<std::uint8_t> bin;
            if (npu::NpuBinaryCache::load(ckey, meta, bin) && meta.num_ids >= 4) {
                Qnn_ContextHandle_t ctx = nullptr;
                Qnn_GraphHandle_t g = nullptr;
                if (parent_.qnn_iface_.contextCreateFromBinary(
                        parent_.qnn_backend_, parent_.qnn_device_, nullptr,
                        bin.data(), static_cast<Qnn_ContextBinarySize_t>(bin.size()), &ctx, nullptr) == QNN_SUCCESS && ctx &&
                    parent_.qnn_iface_.graphRetrieve(ctx, gname.c_str(), &g) == QNN_SUCCESS && g) {
                    auto [ins, _] = lay.qkv_graphs.emplace(M, FusedQkvGraph{ctx, g, meta.ids[0], meta.ids[1], meta.ids[2], meta.ids[3]});
                    return &ins->second;
                }
                if (ctx && parent_.qnn_iface_.contextFree) parent_.qnn_iface_.contextFree(ctx, nullptr);
            }
        }

        Qnn_ContextHandle_t ctx = nullptr;
        Qnn_GraphHandle_t g = nullptr;
        if (parent_.qnn_iface_.contextCreate(parent_.qnn_backend_, parent_.qnn_device_, nullptr, &ctx) != QNN_SUCCESS || !ctx) return nullptr;
        if (!parent_.create_htp_graph(ctx, gname.c_str(), &g)) { parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr; }

        uint32_t d_mh[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(H_)};
        uint32_t d_mq[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(q_dim_)};
        uint32_t d_mk[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(kv_dim_)};
        uint32_t d_g[1]  = {static_cast<uint32_t>(H_)};
        uint32_t d_wq[2] = {static_cast<uint32_t>(q_dim_), static_cast<uint32_t>(H_)};
        uint32_t d_wk[2] = {static_cast<uint32_t>(kv_dim_), static_cast<uint32_t>(H_)};

        auto mk_nat = [](const char* n, uint32_t* dims, uint32_t rank = 2) {
            Qnn_Tensor_t t = QNN_TENSOR_INIT; t.version = QNN_TENSOR_VERSION_1; t.v1.name = n;
            t.v1.type = QNN_TENSOR_TYPE_NATIVE; t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t.v1.dataType = QNN_DATATYPE_FLOAT_16; t.v1.rank = rank; t.v1.dimensions = dims; return t;
        };
        Qnn_Tensor_t t_in = mk_nat("X", d_mh); t_in.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
        Qnn_Tensor_t t_gm = mk_nat("in_gamma", d_g, 1); t_gm.v1.type = QNN_TENSOR_TYPE_STATIC; t_gm.v1.memType = QNN_TENSORMEMTYPE_RAW;
        t_gm.v1.clientBuf = {lay.in_norm_fp16.data(), static_cast<uint32_t>(lay.in_norm_fp16.size() * 2)};
        Qnn_Tensor_t t_nm = mk_nat("normed", d_mh);
        Qnn_Tensor_t t_wq, t_wk, t_wv;
        fill_weight_tensor(t_wq, "wq", d_wq, lay.wq);
        fill_weight_tensor(t_wk, "wk", d_wk, lay.wk);
        fill_weight_tensor(t_wv, "wv", d_wk, lay.wv);
        Qnn_Tensor_t t_q = mk_nat("Q", d_mq); t_q.v1.type = QNN_TENSOR_TYPE_APP_READ;
        Qnn_Tensor_t t_k = mk_nat("K", d_mk); t_k.v1.type = QNN_TENSOR_TYPE_APP_READ;
        Qnn_Tensor_t t_v = mk_nat("V", d_mk); t_v.v1.type = QNN_TENSOR_TYPE_APP_READ;

        for (auto* tp : {&t_in, &t_gm, &t_nm, &t_wq, &t_wk, &t_wv, &t_q, &t_k, &t_v}) {
            if (parent_.qnn_iface_.tensorCreateGraphTensor(g, tp) != QNN_SUCCESS) {
                parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr;
            }
        }
        if (!add_rmsnorm(g, "rms_in", t_in, t_gm, t_nm, lay.eps) ||
            !add_matmul(g, "mm_q", t_nm, t_wq, t_q) ||
            !add_matmul(g, "mm_k", t_nm, t_wk, t_k) ||
            !add_matmul(g, "mm_v", t_nm, t_wv, t_v) ||
            parent_.qnn_iface_.graphFinalize(g, nullptr, nullptr) != QNN_SUCCESS) {
            parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr;
        }
        if (parent_.qnn_iface_.contextGetBinarySize && parent_.qnn_iface_.contextGetBinary) {
            Qnn_ContextBinarySize_t bsz = 0, wr = 0;
            if (parent_.qnn_iface_.contextGetBinarySize(ctx, &bsz) == QNN_SUCCESS && bsz > 0) {
                std::vector<std::uint8_t> bin(bsz);
                if (parent_.qnn_iface_.contextGetBinary(ctx, bin.data(), bsz, &wr) == QNN_SUCCESS && wr > 0) {
                    npu::CachedContextMeta meta{}; meta.num_ids = 4;
                    meta.ids[0] = t_in.v1.id; meta.ids[1] = t_q.v1.id; meta.ids[2] = t_k.v1.id; meta.ids[3] = t_v.v1.id;
                    (void)npu::NpuBinaryCache::save(ckey, meta, bin.data(), wr);
                }
            }
        }
        auto [ins, _] = lay.qkv_graphs.emplace(M, FusedQkvGraph{ctx, g, t_in.v1.id, t_q.v1.id, t_k.v1.id, t_v.v1.id});
        return &ins->second;
    }

    FusedFfnGraph* get_or_build_ffn_locked(std::size_t layer_idx, LayerData& lay, std::size_t M) {
        auto it = lay.ffn_graphs.find(M);
        if (it != lay.ffn_graphs.end()) return &it->second;

        const std::string gname = "drex_ffn_l" + std::to_string(layer_idx);
        const std::uint64_t sig[5] = {layer_idx, M, lay.w_gate.weight_hash, lay.w_up.weight_hash, lay.w_down.weight_hash};
        const std::string ckey = npu::NpuBinaryCache::make_key("qnn", parent_.htp_arch_, gname, npu::fnv1a_64(sig, sizeof(sig)));
        if (parent_.qnn_iface_.contextCreateFromBinary && parent_.qnn_iface_.graphRetrieve) {
            npu::CachedContextMeta meta{};
            std::vector<std::uint8_t> bin;
            if (npu::NpuBinaryCache::load(ckey, meta, bin) && meta.num_ids >= 5) {
                Qnn_ContextHandle_t ctx = nullptr;
                Qnn_GraphHandle_t g = nullptr;
                if (parent_.qnn_iface_.contextCreateFromBinary(
                        parent_.qnn_backend_, parent_.qnn_device_, nullptr,
                        bin.data(), static_cast<Qnn_ContextBinarySize_t>(bin.size()), &ctx, nullptr) == QNN_SUCCESS && ctx &&
                    parent_.qnn_iface_.graphRetrieve(ctx, gname.c_str(), &g) == QNN_SUCCESS && g) {
                    auto [ins, _] = lay.ffn_graphs.emplace(M, FusedFfnGraph{ctx, g, meta.ids[0], meta.ids[1], meta.ids[2]});
                    return &ins->second;
                }
                if (ctx && parent_.qnn_iface_.contextFree) parent_.qnn_iface_.contextFree(ctx, nullptr);
            }
        }

        Qnn_ContextHandle_t ctx = nullptr;
        Qnn_GraphHandle_t g = nullptr;
        if (parent_.qnn_iface_.contextCreate(parent_.qnn_backend_, parent_.qnn_device_, nullptr, &ctx) != QNN_SUCCESS || !ctx) return nullptr;
        if (!parent_.create_htp_graph(ctx, gname.c_str(), &g)) { parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr; }

        uint32_t d_mh[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(H_)};
        uint32_t d_mi[2] = {static_cast<uint32_t>(M), static_cast<uint32_t>(I_)};
        uint32_t d_g[1]  = {static_cast<uint32_t>(H_)};
        uint32_t d_wi[2] = {static_cast<uint32_t>(I_), static_cast<uint32_t>(H_)};
        uint32_t d_wd[2] = {static_cast<uint32_t>(H_), static_cast<uint32_t>(I_)};

        auto mk_nat = [](const char* n, uint32_t* dims, uint32_t rank = 2) {
            Qnn_Tensor_t t = QNN_TENSOR_INIT; t.version = QNN_TENSOR_VERSION_1; t.v1.name = n;
            t.v1.type = QNN_TENSOR_TYPE_NATIVE; t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
            t.v1.dataType = QNN_DATATYPE_FLOAT_16; t.v1.rank = rank; t.v1.dimensions = dims; return t;
        };
        Qnn_Tensor_t t_h = mk_nat("H_in", d_mh); t_h.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
        Qnn_Tensor_t t_d = mk_nat("Delta", d_mh); t_d.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
        Qnn_Tensor_t t_h1 = mk_nat("H1", d_mh);
        Qnn_Tensor_t t_gm = mk_nat("post_gamma", d_g, 1); t_gm.v1.type = QNN_TENSOR_TYPE_STATIC; t_gm.v1.memType = QNN_TENSORMEMTYPE_RAW;
        t_gm.v1.clientBuf = {lay.post_norm_fp16.data(), static_cast<uint32_t>(lay.post_norm_fp16.size() * 2)};
        Qnn_Tensor_t t_nm = mk_nat("normed", d_mh);
        Qnn_Tensor_t t_wg, t_wu, t_wd;
        fill_weight_tensor(t_wg, "w_gate", d_wi, lay.w_gate);
        fill_weight_tensor(t_wu, "w_up",   d_wi, lay.w_up);
        fill_weight_tensor(t_wd, "w_down", d_wd, lay.w_down);
        Qnn_Tensor_t t_gt = mk_nat("gate", d_mi), t_up = mk_nat("up", d_mi);
        Qnn_Tensor_t t_sg = mk_nat("sig", d_mi), t_si = mk_nat("silu", d_mi), t_sw = mk_nat("swiglu", d_mi);
        Qnn_Tensor_t t_fn = mk_nat("ffn_out", d_mh);
        Qnn_Tensor_t t_out = mk_nat("H_out", d_mh); t_out.v1.type = QNN_TENSOR_TYPE_APP_READ;

        for (auto* tp : {&t_h, &t_d, &t_h1, &t_gm, &t_nm, &t_wg, &t_wu, &t_wd, &t_gt, &t_up, &t_sg, &t_si, &t_sw, &t_fn, &t_out}) {
            if (parent_.qnn_iface_.tensorCreateGraphTensor(g, tp) != QNN_SUCCESS) {
                parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr;
            }
        }
        Qnn_Tensor_t add1_in[2] = {t_h, t_d}, mul1_in[2] = {t_gt, t_sg}, mul2_in[2] = {t_si, t_up}, add2_in[2] = {t_h1, t_fn};
        if (!add_eltwise(g, "add_res1", QNN_OP_ELEMENT_WISE_ADD, add1_in, 2, t_h1) ||
            !add_rmsnorm(g, "rms_post", t_h1, t_gm, t_nm, lay.eps) ||
            !add_matmul(g, "mm_gate", t_nm, t_wg, t_gt) ||
            !add_matmul(g, "mm_up",   t_nm, t_wu, t_up) ||
            !add_eltwise(g, "sig_g",  QNN_OP_SIGMOID, &t_gt, 1, t_sg) ||
            !add_eltwise(g, "mul_si", QNN_OP_ELEMENT_WISE_MULTIPLY, mul1_in, 2, t_si) ||
            !add_eltwise(g, "mul_sw", QNN_OP_ELEMENT_WISE_MULTIPLY, mul2_in, 2, t_sw) ||
            !add_matmul(g, "mm_down", t_sw, t_wd, t_fn) ||
            !add_eltwise(g, "add_res2", QNN_OP_ELEMENT_WISE_ADD, add2_in, 2, t_out) ||
            parent_.qnn_iface_.graphFinalize(g, nullptr, nullptr) != QNN_SUCCESS) {
            parent_.qnn_iface_.contextFree(ctx, nullptr); return nullptr;
        }
        if (parent_.qnn_iface_.contextGetBinarySize && parent_.qnn_iface_.contextGetBinary) {
            Qnn_ContextBinarySize_t bsz = 0, wr = 0;
            if (parent_.qnn_iface_.contextGetBinarySize(ctx, &bsz) == QNN_SUCCESS && bsz > 0) {
                std::vector<std::uint8_t> bin(bsz);
                if (parent_.qnn_iface_.contextGetBinary(ctx, bin.data(), bsz, &wr) == QNN_SUCCESS && wr > 0) {
                    npu::CachedContextMeta meta{}; meta.num_ids = 3;
                    meta.ids[0] = t_h.v1.id; meta.ids[1] = t_d.v1.id; meta.ids[2] = t_out.v1.id;
                    (void)npu::NpuBinaryCache::save(ckey, meta, bin.data(), wr);
                }
            }
        }
        auto [ins, _] = lay.ffn_graphs.emplace(M, FusedFfnGraph{ctx, g, t_h.v1.id, t_d.v1.id, t_out.v1.id});
        return &ins->second;
    }

    void destroy_all() noexcept {
        for (auto& lay : layers_) {
            parent_.free_buffer(lay.wo_shard);
        }
        if (has_lm_head_) parent_.free_buffer(lm_head_shard_);
        {
            std::lock_guard<std::mutex> lk(parent_.mu_);
            for (auto& lay : layers_) {
                for (auto& [m, qg] : lay.qkv_graphs) {
                    if (qg.ctx && parent_.qnn_iface_.contextFree) parent_.qnn_iface_.contextFree(qg.ctx, nullptr);
                }
                for (auto& [m, fg] : lay.ffn_graphs) {
                    if (fg.ctx && parent_.qnn_iface_.contextFree) parent_.qnn_iface_.contextFree(fg.ctx, nullptr);
                }
            }
        }
        layers_.clear();
    }

    QnnHtpBackend& parent_;
    HardwareProfile hw_;
    RuntimePlanner rp_;
    ThreadPool pool_;
    std::size_t H_ = 0, I_ = 0, V_ = 0;
    std::size_t num_heads_ = 0, num_kv_heads_ = 0, head_dim_ = 0, rotary_dim_ = 0;
    std::size_t max_seq_ = 0, max_batch_ = 1, q_dim_ = 0, kv_dim_ = 0;
    bool has_lm_head_ = false;
    RotaryEmbedding rope_;
    KVCache kv_cache_;
    std::vector<LayerData> layers_;
    std::vector<bf16> final_norm_vec_;
    RMSNorm final_norm_;
    QuantLinearWeight lm_head_raw_;
    DeviceBuffer lm_head_shard_;
};
#endif

Result<std::unique_ptr<IResidentTransformer>> QnnHtpBackend::create_resident_transformer(const ResidentModelDesc& desc) {
#if defined(DREX_HAS_QNN_SDK)
    auto eng = std::make_unique<QnnHtpResidentTransformer>(*this);
    auto st = eng->init(desc);
    if (!st) return std::unexpected(st.error());
    return eng;
#else
    (void)desc;
    return fail(ErrorCode::BackendUnavailable, "QNN HTP SDK headers not compiled");
#endif
}

} // namespace

std::unique_ptr<IComputeBackend> create_qnn_htp_backend() {
    return std::make_unique<QnnHtpBackend>();
}

} // namespace drex::hal

#include "drex/hal/backend.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace drex::hal {

namespace {

// Minimal OpenVINO 2.0 C API ABI (zero OpenVINO SDK compile-time dependency!)
// Supports Intel Linux Core Ultra / Xeon NPUs ("NPU") & Intel Data Center GPU Max ("GPU").
using ov_status_e       = int;
using ov_core_t         = struct ov_core;
using ov_model_t        = struct ov_model;
using ov_compiled_model_t = struct ov_compiled_model;
using ov_infer_request_t  = struct ov_infer_request;
using ov_tensor_t       = struct ov_tensor;

struct ov_shape_t {
    std::int64_t  rank = 0;
    std::int64_t* dims = nullptr;
};

struct ov_available_devices_t {
    char**      devices = nullptr;
    std::size_t size    = 0;
};

using pfn_ov_core_create               = ov_status_e (*)(ov_core_t**);
using pfn_ov_core_free                 = void (*)(ov_core_t*);
using pfn_ov_core_get_available_devices = ov_status_e (*)(const ov_core_t*, ov_available_devices_t*);
using pfn_ov_available_devices_free    = void (*)(ov_available_devices_t*);
using pfn_ov_core_get_property         = ov_status_e (*)(const ov_core_t*, const char*, const char*, char**);
using pfn_ov_core_set_property         = ov_status_e (*)(ov_core_t*, const char*, const char*, const char*);
using pfn_ov_free                      = void (*)(const char*);
using pfn_ov_core_read_model_from_memory_buffer = ov_status_e (*)(
    ov_core_t*, const char*, std::size_t, const ov_tensor_t*, ov_model_t**);
using pfn_ov_model_free                = void (*)(ov_model_t*);
using pfn_ov_core_compile_model        = ov_status_e (*)(
    ov_core_t*, const ov_model_t*, const char*, std::size_t, ov_compiled_model_t**);
using pfn_ov_compiled_model_free       = void (*)(ov_compiled_model_t*);
using pfn_ov_compiled_model_create_infer_request = ov_status_e (*)(const ov_compiled_model_t*, ov_infer_request_t**);
using pfn_ov_infer_request_free        = void (*)(ov_infer_request_t*);
using pfn_ov_infer_request_get_input_tensor  = ov_status_e (*)(ov_infer_request_t*, std::size_t, ov_tensor_t**);
using pfn_ov_infer_request_get_output_tensor = ov_status_e (*)(ov_infer_request_t*, std::size_t, ov_tensor_t**);
using pfn_ov_infer_request_start_async = ov_status_e (*)(ov_infer_request_t*);
using pfn_ov_infer_request_wait        = ov_status_e (*)(ov_infer_request_t*);

using pfn_ov_tensor_create_from_host_ptr = ov_status_e (*)(int, ov_shape_t, void*, ov_tensor_t**);
using pfn_ov_tensor_data               = ov_status_e (*)(const ov_tensor_t*, void**);
using pfn_ov_tensor_free               = void (*)(ov_tensor_t*);

static std::uint16_t f32_to_fp16_ov(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    std::uint32_t sign = (u >> 16) & 0x8000u;
    std::int32_t exp   = static_cast<std::int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    std::uint32_t m_round = (mant + 0x1000u) >> 13;
    if (m_round >= 0x400u) {
        m_round = 0;
        ++exp;
        if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | m_round);
}

static bool is_ov_unpackable(WeightFormat fmt) noexcept {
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

struct OvWeightShard {
    std::vector<std::uint16_t> fp16_data; // [rows, cols] row-major FP16
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct OvCompiledMatMul {
    ov_compiled_model_t*  compiled = nullptr;
    ov_infer_request_t*   req      = nullptr;
    bool                  req_busy = false;
    std::shared_ptr<void> alive    = std::make_shared<int>(0);
};

struct OvTicketState {
    ov_infer_request_t* req      = nullptr;
    bool*               busy_ptr = nullptr;
    std::weak_ptr<void> alive;
    bool                owns_req = false;
    bf16*               dst_y    = nullptr;
    std::size_t         M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

class OpenVinoBackend final : public IComputeBackend {
public:
    OpenVinoBackend() {
        caps_.device_class  = DeviceClass::NPU;
        caps_.backend       = BackendKind::OpenVino;
        caps_.vendor        = "Intel";
        caps_.name          = "Intel OpenVINO NPU/GPU (not detected)";
        caps_.memory_domain = MemoryDomain::UnifiedZeroCopy;
    }

    ~OpenVinoBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::OpenVino; }
    DeviceClass            device_class() const noexcept override { return caps_.device_class; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};
        if (!load_libs()) {
            return fail(ErrorCode::BackendUnavailable, "libopenvino_c not found");
        }
        if (ov_core_create_(&core_) != 0 || !core_) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "ov_core_create failed");
        }

        ov_available_devices_t devs{};
        if (ov_core_get_available_devices_(core_, &devs) != 0 || devs.size == 0) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "No OpenVINO devices available");
        }
        for (std::size_t i = 0; i < devs.size; ++i) {
            std::string d = devs.devices[i] ? devs.devices[i] : "";
            if (d == "NPU") { target_dev_ = "NPU"; break; }
            if (d.rfind("GPU", 0) == 0 && target_dev_.empty()) target_dev_ = d;
        }
        ov_available_devices_free_(&devs);
        if (target_dev_.empty()) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "OpenVINO present, but no NPU or Data Center GPU device found");
        }
        std::string full_name = "Intel OpenVINO " + target_dev_;
        std::string dev_type;
        if (ov_core_get_property_) {
            char* val = nullptr;
            if (ov_core_get_property_(core_, target_dev_.c_str(), "FULL_DEVICE_NAME", &val) == 0 && val) {
                full_name = val;
                if (ov_free_) ov_free_(val);
            }
            char* tval = nullptr;
            if (ov_core_get_property_(core_, target_dev_.c_str(), "DEVICE_TYPE", &tval) == 0 && tval) {
                dev_type = tval;
                if (ov_free_) ov_free_(tval);
            }
        }
        bool is_integrated_gpu = false;
        if (target_dev_.rfind("GPU", 0) == 0) {
            std::string upper_type = dev_type;
            for (char& ch : upper_type) {
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            }
            if (upper_type.find("INTEGRATED") != std::string::npos) {
                is_integrated_gpu = true;
            } else if (upper_type.find("DISCRETE") == std::string::npos) {
                if (full_name.find("(iGPU)") != std::string::npos ||
                    full_name.find("Iris") != std::string::npos ||
                    full_name.find("UHD Graphics") != std::string::npos ||
                    full_name.find("HD Graphics") != std::string::npos) {
                    is_integrated_gpu = true;
                }
            }
            caps_.device_class  = DeviceClass::GPU;
            caps_.memory_domain = is_integrated_gpu ? MemoryDomain::UnifiedZeroCopy
                                                    : MemoryDomain::DeviceLocalVRAM;
        } else {
            caps_.device_class  = DeviceClass::NPU;
            caps_.memory_domain = MemoryDomain::UnifiedZeroCopy;
        }

        caps_.name               = std::move(full_name);
        if (ov_core_set_property_) {
            const auto cdir = npu::NpuBinaryCache::cache_dir();
            std::error_code ec;
            std::filesystem::create_directories(cdir, ec);
            if (!ec) {
                (void)ov_core_set_property_(core_, target_dev_.c_str(), "CACHE_DIR", cdir.string().c_str());
            }
        }
        caps_.driver_ver         = "OpenVINO-2.0 (" + target_dev_ + ")";
        caps_.is_uma             = (target_dev_ == "NPU") || is_integrated_gpu;
        caps_.supports_zero_copy = caps_.is_uma;
        caps_.supports_fp16      = true;
        caps_.supports_int8_dp4a = true;
        caps_.supports_graph_exec = true;
        caps_.global_mem_mb      = 4096;
        caps_.available          = true;
        available_               = true;
        return {};
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenVINO not initialized");
        auto gf = bench_compute_gflops(64, 512, 512, 3);
        auto bw = bench_bandwidth_gbps(2048, 1024, 3);
        if (!gf || !bw) {
            std::lock_guard<std::mutex> lk(mu_);
            available_ = false;
            caps_.available = false;
            return fail(ErrorCode::BackendUnavailable, "OpenVINO live graph execution unsupported");
        }
        AcceleratorProfile prof;
        prof.caps              = caps_;
        prof.launch_latency_us = 150.0;
        prof.sync_latency_us   = 35.0;
        prof.cache_flush_us    = caps_.is_uma ? 3.0 : 0.0;
        prof.h2d_bw_gbps       = caps_.is_uma ? 0.0 : 20.0;
        prof.d2h_bw_gbps       = caps_.is_uma ? 0.0 : 20.0;
        prof.peak_fp32_gflops  = std::max(1.0, *gf);
        prof.peak_fp16_gflops  = std::max(1.0, *gf);
        prof.peak_int8_gops    = prof.peak_fp16_gflops * 1.5;
        prof.peak_int4_gops    = prof.peak_fp16_gflops * 2.0;
        prof.mem_bw_gbps       = std::max(1.0, *bw);
        prof.wg_x              = 16;
        prof.wg_y              = 16;
        prof.npu_chunk_m       = 64;
        prof.ridge_ai_fp16     = prof.peak_fp16_gflops / prof.mem_bw_gbps;
        prof.ridge_ai_q8       = prof.peak_int8_gops / prof.mem_bw_gbps;
        prof.ridge_ai_q4       = prof.peak_int4_gops / prof.mem_bw_gbps;
        return prof;
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenVINO not active");
        std::vector<bf16> w_raw(N * K, bf16::from_float(0.02f));
        std::vector<bf16> x_in(M * K, bf16::from_float(0.01f));
        std::vector<bf16> y_out(M * N);
        QuantLinearWeight W(mdspan2d<const bf16>(w_raw.data(), N, K));
        auto shard = upload_weight_shard(W, 0, N);
        if (!shard) return std::unexpected(shard.error());
        LinearOpDesc d{x_in.data(), y_out.data(), &W, nullptr, nullptr, M, N, K, 0, N};
        auto wt = launch_linear_async(d, &(*shard));
        Status wst = wt ? wait(*wt) : std::unexpected(wt.error());
        if (!wst) {
            free_buffer(*shard);
            return std::unexpected(wst.error());
        }
        const int reps = std::max(1, iters);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            auto tk = launch_linear_async(d, &(*shard));
            Status tst = tk ? wait(*tk) : std::unexpected(tk.error());
            if (!tst) { free_buffer(*shard); return std::unexpected(tst.error()); }
        }
        auto t1 = std::chrono::steady_clock::now();
        free_buffer(*shard);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        return sec > 0.0 ? (2.0 * M * N * K / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenVINO not active");
        std::vector<bf16> w_raw(N * K, bf16::from_float(0.02f));
        std::vector<bf16> x_in(K, bf16::from_float(0.01f));
        std::vector<bf16> y_out(N);
        QuantLinearWeight W(mdspan2d<const bf16>(w_raw.data(), N, K));
        auto shard = upload_weight_shard(W, 0, N);
        if (!shard) return std::unexpected(shard.error());
        LinearOpDesc d{x_in.data(), y_out.data(), &W, nullptr, nullptr, 1, N, K, 0, N};
        auto wt = launch_linear_async(d, &(*shard));
        Status wst = wt ? wait(*wt) : std::unexpected(wt.error());
        if (!wst) {
            free_buffer(*shard);
            return std::unexpected(wst.error());
        }
        const int reps = std::max(1, iters);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            auto tk = launch_linear_async(d, &(*shard));
            Status tst = tk ? wait(*tk) : std::unexpected(tk.error());
            if (!tst) { free_buffer(*shard); return std::unexpected(tst.error()); }
        }
        auto t1 = std::chrono::steady_clock::now();
        free_buffer(*shard);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        return sec > 0.0 ? (static_cast<double>(N) * static_cast<double>(K) * 2.0 / sec) / 1e9 : 0.0;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& W, std::size_t row_begin, std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenVINO not active");
        if (!W.ptr || W.cols == 0 || row_count == 0 || row_begin + row_count > W.rows ||
            !is_ov_unpackable(W.format)) {
            return fail(ErrorCode::UnsupportedDtype, "OpenVINO shard requires unpacked BF16/F16/F32/GGUF weights");
        }
        auto* sh = new OvWeightShard();
        sh->rows = row_count;
        sh->cols = W.cols;
        sh->fp16_data.resize(row_count * W.cols);
        std::vector<bf16> row_bf16(W.cols);
        for (std::size_t r = 0; r < row_count; ++r) {
            drex::ops::dequantize_row_to_bf16(W, row_begin + r, row_bf16.data());
            for (std::size_t c = 0; c < W.cols; ++c) {
                sh->fp16_data[r * W.cols + c] = f32_to_fp16_ov(row_bf16[c].to_float());
            }
        }
        DeviceBuffer buf;
        buf.backend       = BackendKind::OpenVino;
        buf.domain        = caps_.memory_domain;
        buf.native_handle = sh;
        buf.size_bytes    = sh->fp16_data.size() * sizeof(std::uint16_t);
        return buf;
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            auto* sh = static_cast<OvWeightShard*>(buf.native_handle);
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = graph_cache_.begin(); it != graph_cache_.end(); ) {
                    if (std::get<0>(it->first) == sh) {
                        if (it->second.req && ov_infer_request_free_) ov_infer_request_free_(it->second.req);
                        if (it->second.compiled && ov_compiled_model_free_) ov_compiled_model_free_(it->second.compiled);
                        it = graph_cache_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            delete sh;
            buf.native_handle = nullptr;
        }
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc, const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_ || !cached_weight_shard || !cached_weight_shard->native_handle) {
            return fail(ErrorCode::BackendUnavailable, "OpenVINO requires cached weight shard");
        }
        if (!desc.input_x || !desc.output_y || desc.M == 0 || desc.K == 0 || desc.row_count == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc for OpenVINO");
        }
        if (desc.bias_f32 || desc.bias_bf16) {
            return fail(ErrorCode::UnsupportedDtype, "OpenVINO bias handled on fallback");
        }
        auto* sh = static_cast<const OvWeightShard*>(cached_weight_shard->native_handle);
        std::lock_guard<std::mutex> lk(mu_);
        auto* cm = get_or_compile_locked(sh, desc.M, desc.row_count, desc.K);
        if (!cm || !cm->compiled || !cm->req) return fail(ErrorCode::InternalError, "OpenVINO MatMul compile failed");

        ov_infer_request_t* req = nullptr;
        bool owns_req = false;
        if (!cm->req_busy) {
            req = cm->req;
            cm->req_busy = true;
        } else {
            if (ov_compiled_model_create_infer_request_(cm->compiled, &req) != 0 || !req) {
                return fail(ErrorCode::InternalError, "ov_compiled_model_create_infer_request failed");
            }
            owns_req = true;
        }
        auto release_req = [&]() noexcept {
            if (owns_req && req && ov_infer_request_free_) ov_infer_request_free_(req);
            else if (!owns_req) cm->req_busy = false;
        };

        ov_tensor_t* in_t = nullptr;
        if (ov_infer_request_get_input_tensor_(req, 0, &in_t) != 0 || !in_t) {
            release_req();
            return fail(ErrorCode::InternalError, "ov_infer_request_get_input_tensor failed");
        }
        void* in_ptr = nullptr;
        if (ov_tensor_data_(in_t, &in_ptr) != 0 || !in_ptr) {
            ov_tensor_free_(in_t);
            release_req();
            return fail(ErrorCode::InternalError, "ov_tensor_data failed");
        }
        float* f_in = static_cast<float*>(in_ptr);
        for (std::size_t i = 0; i < desc.M * desc.K; ++i) f_in[i] = desc.input_x[i].to_float();
        ov_tensor_free_(in_t);

        if (ov_infer_request_start_async_(req) != 0) {
            release_req();
            return fail(ErrorCode::DeviceLost, "ov_infer_request_start_async failed");
        }
        auto st = std::make_unique<OvTicketState>();
        st->req = req;
        st->owns_req = owns_req;
        if (!owns_req) {
            st->busy_ptr = &cm->req_busy;
            st->alive = cm->alive;
        }
        st->dst_y = desc.output_y;
        st->M = desc.M; st->N_total = desc.N_total;
        st->row_begin = desc.row_begin; st->row_count = desc.row_count;

        AsyncTicket tk;
        tk.backend = BackendKind::OpenVino;
        tk.handle  = st.release();
        tk.pending = true;
        return tk;
    }

    Status wait(AsyncTicket& tk) override {
        if (!tk.pending || !tk.handle) return {};
        std::unique_ptr<OvTicketState> st(static_cast<OvTicketState*>(tk.handle));
        tk.handle = nullptr;
        tk.pending = false;

        std::lock_guard<std::mutex> lk(mu_);
        auto release_req = [&]() noexcept {
            if (st->owns_req && st->req && ov_infer_request_free_) {
                ov_infer_request_free_(st->req);
            } else if (!st->owns_req && st->alive.lock() && st->busy_ptr) {
                *st->busy_ptr = false;
            }
        };
        if (ov_infer_request_wait_(st->req) != 0) {
            release_req();
            return fail(ErrorCode::DeviceLost, "ov_infer_request_wait failed");
        }
        ov_tensor_t* out_t = nullptr;
        if (ov_infer_request_get_output_tensor_(st->req, 0, &out_t) != 0 || !out_t) {
            release_req();
            return fail(ErrorCode::InternalError, "ov_infer_request_get_output_tensor failed");
        }
        void* out_ptr = nullptr;
        if (ov_tensor_data_(out_t, &out_ptr) == 0 && out_ptr && st->dst_y) {
            const float* f_out = static_cast<const float*>(out_ptr);
            for (std::size_t m = 0; m < st->M; ++m) {
                for (std::size_t r = 0; r < st->row_count; ++r) {
                    st->dst_y[m * st->N_total + st->row_begin + r] = bf16::from_float(f_out[m * st->row_count + r]);
                }
            }
        }
        ov_tensor_free_(out_t);
        release_req();
        return {};
    }

private:
    OvCompiledMatMul* get_or_compile_locked(const OvWeightShard* sh,
                                            std::size_t M, std::size_t N, std::size_t K) {
        GraphKey key{sh, M, N, K};
        auto it = graph_cache_.find(key);
        if (it != graph_cache_.end()) return &it->second;

        const std::size_t w_bytes = N * K * sizeof(std::uint16_t);
        std::ostringstream xml;
        xml << "<?xml version=\"1.0\"?>\n"
            << "<net name=\"drex_mm\" version=\"11\">\n"
            << "  <layers>\n"
            << "    <layer id=\"0\" name=\"X\" type=\"Parameter\" version=\"opset1\">\n"
            << "      <data shape=\"" << M << "," << K << "\" element_type=\"f32\"/>\n"
            << "      <output><port id=\"0\" precision=\"FP32\"><dim>" << M << "</dim><dim>" << K << "</dim></port></output>\n"
            << "    </layer>\n"
            << "    <layer id=\"1\" name=\"W\" type=\"Const\" version=\"opset1\">\n"
            << "      <data element_type=\"f16\" offset=\"0\" shape=\"" << N << "," << K << "\" size=\"" << w_bytes << "\"/>\n"
            << "      <output><port id=\"0\" precision=\"FP16\"><dim>" << N << "</dim><dim>" << K << "</dim></port></output>\n"
            << "    </layer>\n"
            << "    <layer id=\"2\" name=\"W_f32\" type=\"Convert\" version=\"opset1\">\n"
            << "      <data destination_type=\"f32\"/>\n"
            << "      <input><port id=\"0\"><dim>" << N << "</dim><dim>" << K << "</dim></port></input>\n"
            << "      <output><port id=\"1\" precision=\"FP32\"><dim>" << N << "</dim><dim>" << K << "</dim></port></output>\n"
            << "    </layer>\n"
            << "    <layer id=\"3\" name=\"MM\" type=\"MatMul\" version=\"opset1\">\n"
            << "      <data transpose_a=\"false\" transpose_b=\"true\"/>\n"
            << "      <input><port id=\"0\"><dim>" << M << "</dim><dim>" << K << "</dim></port>\n"
            << "             <port id=\"1\"><dim>" << N << "</dim><dim>" << K << "</dim></port></input>\n"
            << "      <output><port id=\"2\" precision=\"FP32\"><dim>" << M << "</dim><dim>" << N << "</dim></port></output>\n"
            << "    </layer>\n"
            << "    <layer id=\"4\" name=\"Y\" type=\"Result\" version=\"opset1\">\n"
            << "      <input><port id=\"0\"><dim>" << M << "</dim><dim>" << N << "</dim></port></input>\n"
            << "    </layer>\n"
            << "  </layers>\n"
            << "  <edges>\n"
            << "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"3\" to-port=\"0\"/>\n"
            << "    <edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/>\n"
            << "    <edge from-layer=\"2\" from-port=\"1\" to-layer=\"3\" to-port=\"1\"/>\n"
            << "    <edge from-layer=\"3\" from-port=\"2\" to-layer=\"4\" to-port=\"0\"/>\n"
            << "  </edges>\n"
            << "</net>\n";

        std::string xml_s = xml.str();
        std::int64_t dims[1] = {static_cast<std::int64_t>(w_bytes)};
        ov_shape_t w_shape{1, dims};
        ov_tensor_t* w_tensor = nullptr;
        if (ov_tensor_create_from_host_ptr_(
                16 /* U8 byte buffer for IR bin */, w_shape,
                const_cast<std::uint16_t*>(sh->fp16_data.data()), &w_tensor) != 0 || !w_tensor) {
            return nullptr;
        }
        ov_model_t* model = nullptr;
        ov_status_e st = ov_core_read_model_from_memory_buffer_(core_, xml_s.data(), xml_s.size(), w_tensor, &model);
        ov_tensor_free_(w_tensor);
        if (st != 0 || !model) return nullptr;

        ov_compiled_model_t* compiled = nullptr;
        st = ov_core_compile_model_(core_, model, target_dev_.c_str(), 0, &compiled);
        ov_model_free_(model);
        if (st != 0 || !compiled) return nullptr;

        ov_infer_request_t* req = nullptr;
        if (ov_compiled_model_create_infer_request_(compiled, &req) != 0 || !req) {
            ov_compiled_model_free_(compiled);
            return nullptr;
        }

        auto [ins_it, _] = graph_cache_.emplace(key, OvCompiledMatMul{compiled, req});
        return &ins_it->second;
    }

    static void drex_ov_anchor() noexcept {}

    bool load_libs() noexcept {
        try {
#if defined(_WIN32)
            h_ov_ = static_cast<void*>(LoadLibraryA("openvino_c.dll"));
            if (!h_ov_) {
                namespace fs = std::filesystem;
                std::vector<fs::path> candidates;
                HMODULE self_mod = nullptr;
                char mod_path[MAX_PATH] = {};
                if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                       GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       reinterpret_cast<LPCSTR>(&drex_ov_anchor), &self_mod) &&
                    GetModuleFileNameA(self_mod, mod_path, MAX_PATH) > 0) {
                    fs::path mod_dir = fs::path(mod_path).parent_path();
                    candidates.push_back(mod_dir / "openvino_c.dll");
                    candidates.push_back(mod_dir / "openvino" / "openvino_c.dll");
                    candidates.push_back(mod_dir.parent_path() / "lib" / "openvino" / "openvino_c.dll");
                    candidates.push_back(mod_dir.parent_path() / "lib" / "openvino_c.dll");
                }
                candidates.push_back(fs::current_path() / "lib" / "openvino" / "openvino_c.dll");
                candidates.push_back(fs::current_path() / "lib" / "openvino_c.dll");
                if (const char* ov_dir = std::getenv("OPENVINO_DIR"); ov_dir && *ov_dir) {
                    candidates.push_back(fs::path(ov_dir) / "runtime" / "bin" / "intel64" / "Release" / "openvino_c.dll");
                }
                for (const auto& c : candidates) {
                    std::error_code ec;
                    if (!fs::exists(c, ec)) continue;
                    std::string s = c.string();
                    h_ov_ = static_cast<void*>(LoadLibraryExA(s.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
                    if (h_ov_) break;
                }
            }
#else
            namespace fs = std::filesystem;
            std::vector<std::string> candidates = {
                "libopenvino_c.so",
                "libopenvino_c.so.2460",
                "libopenvino_c.so.2500",
                "./lib/openvino/libopenvino_c.so",
                "./lib/libopenvino_c.so",
                "../lib/openvino/libopenvino_c.so",
                "../lib/libopenvino_c.so",
            };
            if (const char* ov_dir = std::getenv("OPENVINO_DIR"); ov_dir && *ov_dir) {
                candidates.push_back((fs::path(ov_dir) / "runtime" / "lib" / "intel64" / "libopenvino_c.so").string());
            }
            for (const auto& n : candidates) {
                h_ov_ = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (h_ov_) break;
            }
#endif
        } catch (...) {
            return false;
        }
        if (!h_ov_) return false;
        auto sym = [](void* h, const char* n) -> void* {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), n));
#else
            return dlsym(h, n);
#endif
        };

#define LOAD_OV(var, name) var = reinterpret_cast<decltype(var)>(sym(h_ov_, name)); if (!var) return false;
        LOAD_OV(ov_core_create_, "ov_core_create");
        LOAD_OV(ov_core_free_, "ov_core_free");
        LOAD_OV(ov_core_get_available_devices_, "ov_core_get_available_devices");
        LOAD_OV(ov_available_devices_free_, "ov_available_devices_free");
        LOAD_OV(ov_core_read_model_from_memory_buffer_, "ov_core_read_model_from_memory_buffer");
        LOAD_OV(ov_model_free_, "ov_model_free");
        LOAD_OV(ov_core_compile_model_, "ov_core_compile_model");
        LOAD_OV(ov_compiled_model_free_, "ov_compiled_model_free");
        LOAD_OV(ov_compiled_model_create_infer_request_, "ov_compiled_model_create_infer_request");
        LOAD_OV(ov_infer_request_free_, "ov_infer_request_free");
        LOAD_OV(ov_infer_request_get_input_tensor_, "ov_infer_request_get_input_tensor_by_index");
        LOAD_OV(ov_infer_request_get_output_tensor_, "ov_infer_request_get_output_tensor_by_index");
        LOAD_OV(ov_infer_request_start_async_, "ov_infer_request_start_async");
        LOAD_OV(ov_infer_request_wait_, "ov_infer_request_wait");
        LOAD_OV(ov_tensor_create_from_host_ptr_, "ov_tensor_create_from_host_ptr");
        LOAD_OV(ov_tensor_data_, "ov_tensor_data");
        LOAD_OV(ov_tensor_free_, "ov_tensor_free");
#undef LOAD_OV
        ov_core_get_property_ = reinterpret_cast<pfn_ov_core_get_property>(sym(h_ov_, "ov_core_get_property"));
        ov_core_set_property_ = reinterpret_cast<pfn_ov_core_set_property>(sym(h_ov_, "ov_core_set_property"));
        ov_free_              = reinterpret_cast<pfn_ov_free>(sym(h_ov_, "ov_free"));
        return true;
    }

    void shutdown_locked() noexcept {
        for (auto& [k, c] : graph_cache_) {
            if (c.req && ov_infer_request_free_) ov_infer_request_free_(c.req);
            if (c.compiled && ov_compiled_model_free_) ov_compiled_model_free_(c.compiled);
        }
        graph_cache_.clear();
        if (core_ && ov_core_free_) { ov_core_free_(core_); core_ = nullptr; }
        if (h_ov_) {
#if defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(h_ov_));
#else
            dlclose(h_ov_);
#endif
            h_ov_ = nullptr;
        }
        available_ = false;
        caps_.available = false;
    }

    using GraphKey = std::tuple<const OvWeightShard*, std::size_t, std::size_t, std::size_t>;
    std::mutex mu_;
    void* h_ov_ = nullptr;
    ov_core_t* core_ = nullptr;
    std::string target_dev_;
    AcceleratorCaps caps_;
    bool available_ = false;
    std::map<GraphKey, OvCompiledMatMul> graph_cache_;

    pfn_ov_core_create ov_core_create_ = nullptr;
    pfn_ov_core_free ov_core_free_ = nullptr;
    pfn_ov_core_get_available_devices ov_core_get_available_devices_ = nullptr;
    pfn_ov_available_devices_free ov_available_devices_free_ = nullptr;
    pfn_ov_core_get_property ov_core_get_property_ = nullptr;
    pfn_ov_core_set_property ov_core_set_property_ = nullptr;
    pfn_ov_free ov_free_ = nullptr;
    pfn_ov_core_read_model_from_memory_buffer ov_core_read_model_from_memory_buffer_ = nullptr;
    pfn_ov_model_free ov_model_free_ = nullptr;
    pfn_ov_core_compile_model ov_core_compile_model_ = nullptr;
    pfn_ov_compiled_model_free ov_compiled_model_free_ = nullptr;
    pfn_ov_compiled_model_create_infer_request ov_compiled_model_create_infer_request_ = nullptr;
    pfn_ov_infer_request_free ov_infer_request_free_ = nullptr;
    pfn_ov_infer_request_get_input_tensor ov_infer_request_get_input_tensor_ = nullptr;
    pfn_ov_infer_request_get_output_tensor ov_infer_request_get_output_tensor_ = nullptr;
    pfn_ov_infer_request_start_async ov_infer_request_start_async_ = nullptr;
    pfn_ov_infer_request_wait ov_infer_request_wait_ = nullptr;
    pfn_ov_tensor_create_from_host_ptr ov_tensor_create_from_host_ptr_ = nullptr;
    pfn_ov_tensor_data ov_tensor_data_ = nullptr;
    pfn_ov_tensor_free ov_tensor_free_ = nullptr;
};

} // namespace

std::unique_ptr<IComputeBackend> create_openvino_backend() {
    return std::make_unique<OpenVinoBackend>();
}

} // namespace drex::hal

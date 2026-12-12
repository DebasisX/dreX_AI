#include "drex/hal/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#if DREX_HAS_DIRECTML_HEADERS && defined(__has_include)
#  if __has_include(<d3d12.h>) && __has_include(<dxgi1_6.h>) && __has_include(<dxcore.h>) && __has_include(<DirectML.h>)
#    define DREX_HAS_DIRECTML_HEADERS 1
#  endif
#endif
#ifndef DREX_HAS_DIRECTML_HEADERS
#  define DREX_HAS_DIRECTML_HEADERS 0
#endif

#if DREX_HAS_DIRECTML_HEADERS
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <initguid.h>
#  include <d3d12.h>
#  include <dxgi1_6.h>
#  include <dxcore.h>
#  include <DirectML.h>
#endif

namespace drex::hal {

namespace {

#if DREX_HAS_DIRECTML_HEADERS

// Dynamic function pointers so drex_v3 has ZERO hard link-time DLL dependencies on d3d12/dxgi/dxcore/DirectML
using pfn_CreateDXGIFactory1          = HRESULT (WINAPI*)(REFIID, void**);
using pfn_DXCoreCreateAdapterFactory  = HRESULT (WINAPI*)(REFIID, void**);
using pfn_D3D12CreateDevice           = HRESULT (WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
using pfn_DMLCreateDevice             = HRESULT (WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);

static std::string wide_to_utf8(const wchar_t* ws) {
    if (!ws || !ws[0]) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return "";
    std::string out(static_cast<std::size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}

static bool is_npu_adapter_name(const std::string& name) {
    auto has_ci = [&](const char* sub) {
        std::string a = name, b = sub;
        for (char& c : a) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (char& c : b) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return a.find(b) != std::string::npos;
    };
    return has_ci("npu") || has_ci("ai boost") || has_ci("xdna") || has_ci("hexagon") || has_ci("neural");
}

// Portable bit-exact IEEE FP32 -> FP16 converter (2x smaller & 2x faster DirectML tensors!)
static inline std::uint16_t f32_to_fp16(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    std::uint32_t sign = (x >> 16) & 0x8000u;
    std::int32_t  exp  = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu); // clamp to max finite FP16
    std::uint32_t rounded = (static_cast<std::uint32_t>(exp) << 10) + ((mant + 0x00001000u) >> 13);
    if (rounded >= 0x7C00u) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    return static_cast<std::uint16_t>(sign | rounded);
}

// Dequantize a row slice [row_begin .. row_begin + row_count) of QuantLinearWeight into contiguous F32 [row_count, K]
static bool dequant_weight_slice_to_f32(const QuantLinearWeight& W,
                                        std::size_t row_begin,
                                        std::size_t row_count,
                                        std::vector<float>& out_f32) {
    if (!W.ptr || row_count == 0) return false;
    const std::size_t K = W.cols;
    out_f32.resize(row_count * K);

    if (W.format == WeightFormat::BF16) {
        const auto* src = reinterpret_cast<const bf16*>(W.ptr) + row_begin * K;
        for (std::size_t i = 0; i < row_count * K; ++i) out_f32[i] = src[i].to_float();
        return true;
    }
    if (W.format == WeightFormat::F32) {
        const auto* src = reinterpret_cast<const float*>(W.ptr) + row_begin * K;
        std::memcpy(out_f32.data(), src, row_count * K * sizeof(float));
        return true;
    }
    if (W.format == WeightFormat::F16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(W.ptr) + row_begin * K;
        for (std::size_t i = 0; i < row_count * K; ++i) out_f32[i] = fp16_to_f32(src[i]);
        return true;
    }
    if (W.format == WeightFormat::GGUF_Q8_0) {
        const std::size_t nb = (K + 31) / 32;
        for (std::size_t r = 0; r < row_count; ++r) {
            const std::uint8_t* row_ptr = W.ptr + (row_begin + r) * nb * 34;
            float* dst = out_f32.data() + r * K;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row_ptr + b * 34;
                std::uint16_t d_bits = static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
                float scale = fp16_to_f32(d_bits);
                const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
                const std::size_t base = b * 32;
                const std::size_t lim  = std::min<std::size_t>(32, K - base);
                for (std::size_t j = 0; j < lim; ++j) dst[base + j] = scale * static_cast<float>(qs[j]);
            }
        }
        return true;
    }
    if (W.format == WeightFormat::GGUF_Q4_0) {
        const std::size_t nb = (K + 31) / 32;
        for (std::size_t r = 0; r < row_count; ++r) {
            const std::uint8_t* row_ptr = W.ptr + (row_begin + r) * nb * 18;
            float* dst = out_f32.data() + r * K;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row_ptr + b * 18;
                std::uint16_t d_bits = static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
                float scale = fp16_to_f32(d_bits);
                const std::uint8_t* qs = blk + 2;
                const std::size_t base = b * 32;
                for (std::size_t j = 0; j < 16; ++j) {
                    std::uint8_t bv = qs[j];
                    int q0 = static_cast<int>(bv & 0x0Fu) - 8;
                    int q1 = static_cast<int>(bv >> 4) - 8;
                    if (base + j < K)      dst[base + j]      = scale * static_cast<float>(q0);
                    if (base + j + 16 < K) dst[base + j + 16] = scale * static_cast<float>(q1);
                }
            }
        }
        return true;
    }
    if (W.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) {
        const std::size_t nb = K / 256;
        for (std::size_t r = 0; r < row_count; ++r) {
            const std::uint8_t* row_ptr = W.ptr + (row_begin + r) * nb * 144;
            float* dst = out_f32.data() + r * K;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row_ptr + b * 144;
                float d    = fp16_to_f32(static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8));
                float dmin = fp16_to_f32(static_cast<std::uint16_t>(blk[2]) | (static_cast<std::uint16_t>(blk[3]) << 8));
                const std::uint8_t* sc = blk + 4;
                const std::uint8_t* qs = blk + 16;
                float* bd = dst + b * 256;
                std::size_t is = 0;
                for (std::size_t j = 0; j < 256; j += 64) {
                    std::uint8_t sc1, m1, sc2, m2;
                    if (is < 4) {
                        sc1 = sc[is] & 63u;      m1 = sc[is + 4] & 63u;
                        sc2 = sc[is + 1] & 63u;  m2 = sc[is + 5] & 63u;
                    } else {
                        sc1 = static_cast<std::uint8_t>((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4));
                        m1  = static_cast<std::uint8_t>((sc[is + 4] >> 4)   | ((sc[is]     >> 6) << 4));
                        sc2 = static_cast<std::uint8_t>((sc[is + 5] & 0xFu) | ((sc[is - 3] >> 6) << 4));
                        m2  = static_cast<std::uint8_t>((sc[is + 5] >> 4)   | ((sc[is + 1] >> 6) << 4));
                    }
                    float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
                    float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);
                    const std::uint8_t* q = qs + (j >> 1);
                    for (std::size_t l = 0; l < 32; ++l) {
                        std::uint8_t bv = q[l];
                        bd[j + l]      = d1 * static_cast<float>(bv & 0xFu) - min1;
                        bd[j + l + 32] = d2 * static_cast<float>(bv >> 4)   - min2;
                    }
                    is += 2;
                }
            }
        }
        return true;
    }
    if (W.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) {
        const std::size_t nb = K / 256;
        for (std::size_t r = 0; r < row_count; ++r) {
            const std::uint8_t* row_ptr = W.ptr + (row_begin + r) * nb * 176;
            float* dst = out_f32.data() + r * K;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row_ptr + b * 176;
                float d    = fp16_to_f32(static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8));
                float dmin = fp16_to_f32(static_cast<std::uint16_t>(blk[2]) | (static_cast<std::uint16_t>(blk[3]) << 8));
                const std::uint8_t* sc = blk + 4;
                const std::uint8_t* qh = blk + 16;
                const std::uint8_t* qs = blk + 48;
                float* bd = dst + b * 256;
                std::size_t is = 0;
                std::uint8_t u1 = 1u, u2 = 2u;
                for (std::size_t j = 0; j < 256; j += 64) {
                    std::uint8_t sc1, m1, sc2, m2;
                    if (is < 4) {
                        sc1 = sc[is] & 63u;      m1 = sc[is + 4] & 63u;
                        sc2 = sc[is + 1] & 63u;  m2 = sc[is + 5] & 63u;
                    } else {
                        sc1 = static_cast<std::uint8_t>((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4));
                        m1  = static_cast<std::uint8_t>((sc[is + 4] >> 4)   | ((sc[is]     >> 6) << 4));
                        sc2 = static_cast<std::uint8_t>((sc[is + 5] & 0xFu) | ((sc[is - 3] >> 6) << 4));
                        m2  = static_cast<std::uint8_t>((sc[is + 5] >> 4)   | ((sc[is + 1] >> 6) << 4));
                    }
                    float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
                    float d2 = d * static_cast<float>(sc2), min2 = dmin * static_cast<float>(m2);
                    const std::uint8_t* q = qs + (j >> 1);
                    for (std::size_t l = 0; l < 32; ++l) {
                        std::uint8_t bv = q[l];
                        int q0 = static_cast<int>(bv & 0xFu) + ((qh[l] & u1) ? 16 : 0);
                        int q1 = static_cast<int>(bv >> 4)   + ((qh[l] & u2) ? 16 : 0);
                        bd[j + l]      = d1 * static_cast<float>(q0) - min1;
                        bd[j + l + 32] = d2 * static_cast<float>(q1) - min2;
                    }
                    is += 2;
                    u1 = static_cast<std::uint8_t>(u1 << 2);
                    u2 = static_cast<std::uint8_t>(u2 << 2);
                }
            }
        }
        return true;
    }
    if (W.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) {
        const std::size_t nb = K / 256;
        for (std::size_t r = 0; r < row_count; ++r) {
            const std::uint8_t* row_ptr = W.ptr + (row_begin + r) * nb * 210;
            float* dst = out_f32.data() + r * K;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = row_ptr + b * 210;
                const std::uint8_t* ql = blk;
                const std::uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
                float d = fp16_to_f32(static_cast<std::uint16_t>(blk[208]) | (static_cast<std::uint16_t>(blk[209]) << 8));
                float* bd = dst + b * 256;
                for (std::size_t n128 = 0; n128 < 2; ++n128) {
                    const std::uint8_t* qlp = ql + n128 * 64;
                    const std::uint8_t* qhp = qh + n128 * 32;
                    const std::int8_t*  scp = sc + n128 * 8;
                    float* b128 = bd + n128 * 128;
                    for (std::size_t l = 0; l < 32; ++l) {
                        std::size_t is = l / 16;
                        int q1 = static_cast<int>((qlp[l]      & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((qlp[l]      >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((qlp[l + 32] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                        b128[l]      = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
                        b128[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
                        b128[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
                        b128[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
                    }
                }
            }
        }
        return true;
    }
    return false;
}

struct CachedGemmOp {
    IDMLCompiledOperator* compiled   = nullptr;
    ID3D12Resource*       persistent = nullptr;
    ID3D12Resource*       temporary  = nullptr;
    UINT64                temp_bytes = 0;
    UINT64                pers_bytes = 0;
    UINT                  desc_count = 0;
};

struct DmlTicketState {
    ID3D12Resource* x_res    = nullptr;
    ID3D12Resource* w_res    = nullptr;
    ID3D12Resource* b_res    = nullptr;
    ID3D12Resource* y_res    = nullptr;
    ID3D12Resource* y_rb     = nullptr;
    bool            owns_w   = false;
    UINT64          fence_val = 0;
    bf16*           dst_y    = nullptr;
    std::size_t     M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

#endif // _WIN32

// ============================================================================
// Windows DirectML + Direct3D 12 Compute / NPU Backend
//
// - Automatically detects Windows MCDM NPU adapters (Intel Core Ultra AI Boost,
//   AMD Ryzen AI XDNA, Qualcomm Snapdragon X Elite Hexagon) first, or binds to
//   hardware DirectML GPU when no dedicated NPU is present.
// - Compiles & caches native DML_OPERATOR_GEMM graphs on a D3D12 Compute Queue.
// - Supports BF16, F32, F16, GGUF Q8_0, and GGUF Q4_0 shards with async fence sync.
// ============================================================================
class DirectMLBackend final : public IComputeBackend {
public:
    DirectMLBackend() {
        caps_.device_class  = DeviceClass::NPU;
        caps_.backend       = BackendKind::DirectML;
        caps_.vendor        = "Microsoft DirectML";
        caps_.name          = "DirectML NPU/GPU (not detected)";
        caps_.memory_domain = MemoryDomain::UnifiedZeroCopy;
    }

    ~DirectMLBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::DirectML; }
    DeviceClass            device_class() const noexcept override { return caps_.device_class; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};
#if DREX_HAS_DIRECTML_HEADERS
        h_dxgi_  = LoadLibraryA("dxgi.dll");
        h_d3d12_ = LoadLibraryA("d3d12.dll");
        h_dml_   = LoadLibraryA("DirectML.dll");
        if (!h_dxgi_ || !h_d3d12_ || !h_dml_) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "DirectML / D3D12 / DXGI DLLs not available");
        }

        auto fn_dxgi  = reinterpret_cast<pfn_CreateDXGIFactory1>(GetProcAddress(h_dxgi_, "CreateDXGIFactory1"));
        auto fn_d3d12 = reinterpret_cast<pfn_D3D12CreateDevice>(GetProcAddress(h_d3d12_, "D3D12CreateDevice"));
        auto fn_dml   = reinterpret_cast<pfn_DMLCreateDevice>(GetProcAddress(h_dml_, "DMLCreateDevice"));
        if (!fn_dxgi || !fn_d3d12 || !fn_dml) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "Required DirectML / D3D12 entrypoints missing");
        }

        // Step 1: Probe DXCore.dll first to catch compute-only MCDM NPUs (Intel AI Boost,
        // AMD XDNA / XDNA2, Qualcomm Snapdragon X Hexagon) that do not appear in DXGI!
        IUnknown* chosen_unk   = nullptr;
        bool is_dedicated_npu  = false;
        std::string chosen_name;
        std::size_t chosen_mem_mb = 0;

        h_dxcore_ = LoadLibraryA("dxcore.dll");
        if (h_dxcore_) {
            auto fn_dxcore = reinterpret_cast<pfn_DXCoreCreateAdapterFactory>(
                GetProcAddress(h_dxcore_, "DXCoreCreateAdapterFactory"));
            IDXCoreAdapterFactory* dc_factory = nullptr;
            if (fn_dxcore && SUCCEEDED(fn_dxcore(IID_PPV_ARGS(&dc_factory))) && dc_factory) {
                const GUID attrs[] = {
#if defined(DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML)
                    DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML,
#endif
                    DXCORE_ADAPTER_ATTRIBUTE_D3D12_CORE_COMPUTE,
                };
                for (const GUID& attr : attrs) {
                    if (chosen_unk) break;
                    IDXCoreAdapterList* list = nullptr;
                    if (FAILED(dc_factory->CreateAdapterList(1, &attr, IID_PPV_ARGS(&list))) || !list) continue;
                    const std::uint32_t count = list->GetAdapterCount();
                    for (std::uint32_t i = 0; i < count; ++i) {
                        IDXCoreAdapter* ad = nullptr;
                        if (FAILED(list->GetAdapter(i, IID_PPV_ARGS(&ad))) || !ad) continue;
                        bool is_hw = false;
                        ad->GetProperty(DXCoreAdapterProperty::IsHardware, &is_hw);
                        if (!is_hw) { ad->Release(); continue; }
                        std::size_t desc_sz = 0;
                        std::string aname;
                        if (SUCCEEDED(ad->GetPropertySize(DXCoreAdapterProperty::DriverDescription, &desc_sz)) && desc_sz > 1) {
                            aname.resize(desc_sz, '\0');
                            if (SUCCEEDED(ad->GetProperty(DXCoreAdapterProperty::DriverDescription, desc_sz, aname.data()))) {
                                while (!aname.empty() && aname.back() == '\0') aname.pop_back();
                            }
                        }
                        const bool has_gfx = ad->IsAttributeSupported(DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS);
                        if (!has_gfx || is_npu_adapter_name(aname)) {
                            std::uint64_t dmem = 0, smem = 0;
                            ad->GetProperty(DXCoreAdapterProperty::DedicatedAdapterMemory, &dmem);
                            ad->GetProperty(DXCoreAdapterProperty::SharedSystemMemory, &smem);
                            chosen_unk       = ad;
                            is_dedicated_npu = true;
                            chosen_name      = aname.empty() ? "Windows MCDM NPU" : aname;
                            chosen_mem_mb    = static_cast<std::size_t>((dmem > 0 ? dmem : smem) / (1024ULL * 1024ULL));
                            break;
                        }
                        ad->Release();
                    }
                    list->Release();
                }
                dc_factory->Release();
            }
        }

        // Step 2: If no DXCore MCDM NPU found, fall back to DXGI (catches DXGI-visible NPUs & hardware GPUs)
        if (!chosen_unk) {
            IDXGIFactory4* factory = nullptr;
            if (FAILED(fn_dxgi(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
                shutdown_locked();
                return fail(ErrorCode::BackendUnavailable, "CreateDXGIFactory1 failed");
            }

            IDXGIAdapter1* best_npu = nullptr;
            DXGI_ADAPTER_DESC1 npu_desc{};
            IDXGIAdapter1* best_gpu = nullptr;
            DXGI_ADAPTER_DESC1 gpu_desc{};

            for (UINT idx = 0; ; ++idx) {
                IDXGIAdapter1* ad = nullptr;
                if (factory->EnumAdapters1(idx, &ad) == DXGI_ERROR_NOT_FOUND) break;
                if (!ad) continue;
                DXGI_ADAPTER_DESC1 desc{};
                ad->GetDesc1(&desc);
                if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) {
                    ad->Release();
                    continue;
                }
                std::string aname = wide_to_utf8(desc.Description);
                if (is_npu_adapter_name(aname) && !best_npu) {
                    best_npu = ad;
                    npu_desc = desc;
                } else if (!best_gpu) {
                    best_gpu = ad;
                    gpu_desc = desc;
                } else {
                    ad->Release();
                }
            }
            factory->Release();

            IDXGIAdapter1* chosen = best_npu ? best_npu : best_gpu;
            DXGI_ADAPTER_DESC1 chosen_desc = best_npu ? npu_desc : gpu_desc;
            is_dedicated_npu = (best_npu != nullptr);
            if (best_npu && best_gpu) best_gpu->Release();
            if (!chosen) {
                shutdown_locked();
                return fail(ErrorCode::BackendUnavailable, "No hardware DXGI/DXCore adapter found for DirectML");
            }
            chosen_unk    = chosen;
            chosen_name   = wide_to_utf8(chosen_desc.Description);
            chosen_mem_mb = static_cast<std::size_t>((chosen_desc.DedicatedVideoMemory > 0
                                                      ? chosen_desc.DedicatedVideoMemory
                                                      : chosen_desc.SharedSystemMemory) / (1024ULL * 1024ULL));
        }

        // Create D3D12 device (use 1_0_CORE for MCDM NPU, 11_0 for GPU)
        HRESULT hr = fn_d3d12(chosen_unk,
                              is_dedicated_npu ? D3D_FEATURE_LEVEL_1_0_CORE : D3D_FEATURE_LEVEL_11_0,
                              __uuidof(ID3D12Device),
                              reinterpret_cast<void**>(&d3d_dev_));
        if (FAILED(hr) && is_dedicated_npu) {
            hr = fn_d3d12(chosen_unk, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d3d_dev_));
        }
        chosen_unk->Release();
        if (FAILED(hr) || !d3d_dev_) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "D3D12CreateDevice failed");
        }

        hr = fn_dml(d3d_dev_, DML_CREATE_DEVICE_FLAG_NONE, __uuidof(IDMLDevice), reinterpret_cast<void**>(&dml_dev_));
        if (FAILED(hr) || !dml_dev_) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "DMLCreateDevice failed");
        }

        // Compute command queue, allocator, list, fence, recorder, descriptor heap
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type     = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (FAILED(d3d_dev_->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&cmd_queue_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "CreateCommandQueue(COMPUTE) failed");
        }
        if (FAILED(d3d_dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, __uuidof(ID3D12CommandAllocator), reinterpret_cast<void**>(&cmd_alloc_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "CreateCommandAllocator failed");
        }
        if (FAILED(d3d_dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, cmd_alloc_, nullptr, __uuidof(ID3D12GraphicsCommandList), reinterpret_cast<void**>(&cmd_list_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "CreateCommandList failed");
        }
        cmd_list_->Close();

        if (FAILED(d3d_dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "CreateFence failed");
        }
        fence_event_ = CreateEventA(nullptr, FALSE, FALSE, nullptr);

        if (FAILED(dml_dev_->CreateCommandRecorder(__uuidof(IDMLCommandRecorder), reinterpret_cast<void**>(&dml_rec_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "DML CreateCommandRecorder failed");
        }
        if (FAILED(dml_dev_->CreateOperatorInitializer(0, nullptr, __uuidof(IDMLOperatorInitializer), reinterpret_cast<void**>(&dml_init_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "DML CreateOperatorInitializer failed");
        }

        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 64;
        hd.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(d3d_dev_->CreateDescriptorHeap(&hd, __uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(&desc_heap_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "CreateDescriptorHeap failed");
        }

        if (FAILED(dml_dev_->CreateBindingTable(nullptr, __uuidof(IDMLBindingTable), reinterpret_cast<void**>(&bind_table_)))) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "DML CreateBindingTable failed");
        }

        D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
        bool is_uma = false;
        if (SUCCEEDED(d3d_dev_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)))) {
            is_uma = (arch.UMA == TRUE);
        }

        // Probe native FP16 support in DirectML (cuts tensor memory & transfer size in half!)
        DML_FEATURE_QUERY_TENSOR_DATA_TYPE_SUPPORT q_fp16{DML_TENSOR_DATA_TYPE_FLOAT16};
        DML_FEATURE_DATA_TENSOR_DATA_TYPE_SUPPORT d_fp16{};
        use_fp16_ = SUCCEEDED(dml_dev_->CheckFeatureSupport(
            DML_FEATURE_TENSOR_DATA_TYPE_SUPPORT, sizeof(q_fp16), &q_fp16, sizeof(d_fp16), &d_fp16)) && d_fp16.IsSupported;

        caps_.device_class        = is_dedicated_npu ? DeviceClass::NPU : DeviceClass::GPU;
        caps_.backend             = BackendKind::DirectML;
        caps_.name                = chosen_name + (is_dedicated_npu ? " [DirectML NPU]" : (use_fp16_ ? " [DirectML FP16]" : " [DirectML]"));
        caps_.vendor              = "Microsoft DirectML";
        caps_.driver_ver          = is_dedicated_npu ? "D3D12-DXCore-MCDM-NPU" : (use_fp16_ ? "D3D12-DirectML-FP16" : "D3D12-DirectML");
        caps_.is_uma              = is_uma;
        caps_.supports_zero_copy  = is_uma;
        caps_.memory_domain       = is_uma ? MemoryDomain::UnifiedZeroCopy : MemoryDomain::DeviceLocalVRAM;
        caps_.global_mem_mb       = chosen_mem_mb;
        caps_.supports_fp16       = use_fp16_;
        caps_.supports_int8_dp4a  = true;
        caps_.supports_int4       = true;
        caps_.supports_graph_exec = true;
        caps_.available           = true;
        available_                = true;
        return {};
#else
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
#if DREX_HAS_DIRECTML_HEADERS
        if (!available_) return fail(ErrorCode::BackendUnavailable, "DirectML not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        auto* op = get_or_compile_gemm_locked(M, N, K, false);
        if (!op) return fail(ErrorCode::InternalError, "DirectML GEMM compile failed");

        const UINT64 elem_sz = use_fp16_ ? sizeof(std::uint16_t) : sizeof(float);
        const UINT64 x_sz = M * K * elem_sz;
        const UINT64 w_sz = N * K * elem_sz;
        const UINT64 y_sz = M * N * elem_sz;
        ID3D12Resource* dX = create_default_buf(x_sz);
        ID3D12Resource* dW = create_default_buf(w_sz);
        ID3D12Resource* dY = create_default_buf(y_sz);
        if (!dX || !dW || !dY) {
            if (dX) dX->Release(); if (dW) dW->Release(); if (dY) dY->Release();
            return fail(ErrorCode::OutOfDeviceMemory, "DirectML bench buffer alloc failed");
        }

        auto run_once = [&]() -> bool {
            return dispatch_gemm_sync_locked(op, dX, x_sz, dW, w_sz, nullptr, 0, dY, y_sz);
        };
        if (!run_once()) {
            dX->Release(); dW->Release(); dY->Release();
            return fail(ErrorCode::DeviceLost, "DirectML GEMM dispatch failed");
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) run_once();
        auto t1 = std::chrono::steady_clock::now();

        dX->Release(); dW->Release(); dY->Release();
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
#else
        (void)M; (void)N; (void)K; (void)iters;
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
#if DREX_HAS_DIRECTML_HEADERS
        if (!available_) return fail(ErrorCode::BackendUnavailable, "DirectML not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        const UINT64 bytes = std::max<UINT64>(16ULL * 1024 * 1024, static_cast<UINT64>(N) * K * 2);
        ID3D12Resource* src = create_default_buf(bytes);
        ID3D12Resource* dst = create_default_buf(bytes);
        if (!src || !dst) {
            if (src) src->Release(); if (dst) dst->Release();
            return fail(ErrorCode::OutOfDeviceMemory, "DirectML BW buffer alloc failed");
        }
        auto run_copy = [&]() {
            cmd_alloc_->Reset();
            cmd_list_->Reset(cmd_alloc_, nullptr);
            cmd_list_->CopyResource(dst, src);
            cmd_list_->Close();
            ID3D12CommandList* lists[] = {cmd_list_};
            cmd_queue_->ExecuteCommandLists(1, lists);
            wait_queue_idle_locked();
        };
        run_copy();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) run_copy();
        auto t1 = std::chrono::steady_clock::now();
        src->Release(); dst->Release();
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(bytes) / sec) / 1e9 : 0.0;
#else
        (void)N; (void)K; (void)iters;
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    Result<AcceleratorProfile> profile_device() override {
#if DREX_HAS_DIRECTML_HEADERS
        if (!available_) return fail(ErrorCode::BackendUnavailable, "DirectML not initialized");
        AcceleratorProfile prof;
        prof.caps = caps_;

        // 1. Measure empty command-list submission round-trip latency
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto nop_once = [&]() {
                cmd_alloc_->Reset();
                cmd_list_->Reset(cmd_alloc_, nullptr);
                cmd_list_->Close();
                ID3D12CommandList* lists[] = {cmd_list_};
                cmd_queue_->ExecuteCommandLists(1, lists);
                wait_queue_idle_locked();
            };
            nop_once();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 40; ++i) nop_once();
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 40.0;
            prof.launch_latency_us = us * 0.7;
            prof.sync_latency_us   = us * 0.3;
        }

        auto gf = bench_compute_gflops(64, 896, 896, 3);
        auto bw = bench_bandwidth_gbps(4096, 2048, 3);
        if (use_fp16_) {
            prof.peak_fp16_gflops = gf ? *gf : 100.0;
            prof.peak_fp32_gflops = prof.peak_fp16_gflops * 0.5;
        } else {
            prof.peak_fp32_gflops = gf ? *gf : 50.0;
            prof.peak_fp16_gflops = prof.peak_fp32_gflops * 1.8;
        }
        prof.peak_bf16_gflops = prof.peak_fp32_gflops;
        prof.peak_int8_gops   = prof.peak_fp16_gflops * 1.5;
        prof.peak_int4_gops   = prof.peak_fp16_gflops * 1.5;
        prof.mem_bw_gbps      = bw ? *bw : 25.0;
        prof.cache_flush_us   = caps_.is_uma ? 3.0 : 0.0;
        prof.h2d_bw_gbps      = caps_.is_uma ? 0.0 : 12.0;
        prof.d2h_bw_gbps      = caps_.is_uma ? 0.0 : 12.0;
        const double bws      = std::max(1.0, prof.mem_bw_gbps);
        prof.ridge_ai_fp16    = prof.peak_fp16_gflops / bws;
        prof.ridge_ai_q8      = prof.peak_int8_gops / bws;
        prof.ridge_ai_q4      = prof.peak_int4_gops / bws;
        return prof;
#else
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) override
    {
#if DREX_HAS_DIRECTML_HEADERS
        if (!available_) return fail(ErrorCode::BackendUnavailable, "DirectML not initialized");
        std::vector<float> f32_w;
        if (!dequant_weight_slice_to_f32(full_weight, row_begin, row_count, f32_w)) {
            return fail(ErrorCode::UnsupportedDtype, "DirectML weight shard dtype unsupported");
        }
        std::lock_guard<std::mutex> lk(mu_);
        ID3D12Resource* res = nullptr;
        UINT64 bytes = 0;
        if (use_fp16_) {
            std::vector<std::uint16_t> fp16_w(f32_w.size());
            for (std::size_t i = 0; i < f32_w.size(); ++i) fp16_w[i] = f32_to_fp16(f32_w[i]);
            bytes = fp16_w.size() * sizeof(std::uint16_t);
            res   = upload_f32_to_default_locked(fp16_w.data(), bytes);
        } else {
            bytes = f32_w.size() * sizeof(float);
            res   = upload_f32_to_default_locked(f32_w.data(), bytes);
        }
        if (!res) return fail(ErrorCode::OutOfDeviceMemory, "DirectML weight upload failed");

        DeviceBuffer db;
        db.backend       = BackendKind::DirectML;
        db.domain        = caps_.memory_domain;
        db.native_handle = res;
        db.size_bytes    = static_cast<std::size_t>(bytes);
        db.is_fp16       = use_fp16_;
        return db;
#else
        (void)full_weight; (void)row_begin; (void)row_count;
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
#if DREX_HAS_DIRECTML_HEADERS
        if (buf.native_handle) {
            static_cast<ID3D12Resource*>(buf.native_handle)->Release();
            buf.native_handle = nullptr;
        }
#endif
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
#if DREX_HAS_DIRECTML_HEADERS
        if (!available_) return fail(ErrorCode::BackendUnavailable, "DirectML not initialized");
        if (!desc.weight || !desc.input_x || !desc.output_y || desc.row_count == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc");
        }

        const UINT64 elem_sz = use_fp16_ ? sizeof(std::uint16_t) : sizeof(float);

        std::lock_guard<std::mutex> lk(mu_);
        const bool has_bias = (desc.bias_f32 != nullptr);
        auto* op = get_or_compile_gemm_locked(desc.M, desc.row_count, desc.K, has_bias);
        if (!op) return fail(ErrorCode::InternalError, "DirectML GEMM compile failed");

        auto st = std::make_unique<DmlTicketState>();
        const UINT64 x_sz = desc.M * desc.K * elem_sz;
        if (use_fp16_) {
            std::vector<std::uint16_t> x_fp16(desc.M * desc.K);
            for (std::size_t i = 0; i < x_fp16.size(); ++i) x_fp16[i] = f32_to_fp16(desc.input_x[i].to_float());
            st->x_res = upload_f32_to_default_locked(x_fp16.data(), x_sz);
        } else {
            std::vector<float> x_f32(desc.M * desc.K);
            for (std::size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = desc.input_x[i].to_float();
            st->x_res = upload_f32_to_default_locked(x_f32.data(), x_sz);
        }
        if (!st->x_res) return fail(ErrorCode::OutOfDeviceMemory, "DirectML X upload failed");

        UINT64 w_sz = desc.row_count * desc.K * elem_sz;
        if (cached_weight_shard && cached_weight_shard->native_handle && cached_weight_shard->is_fp16 == use_fp16_) {
            st->w_res  = static_cast<ID3D12Resource*>(cached_weight_shard->native_handle);
            st->owns_w = false;
        } else {
            std::vector<float> w_f32;
            if (!dequant_weight_slice_to_f32(*desc.weight, desc.row_begin, desc.row_count, w_f32)) {
                release_ticket_locked(st.get());
                return fail(ErrorCode::UnsupportedDtype, "DirectML weight slice failed");
            }
            if (use_fp16_) {
                std::vector<std::uint16_t> w_fp16(w_f32.size());
                for (std::size_t i = 0; i < w_f32.size(); ++i) w_fp16[i] = f32_to_fp16(w_f32[i]);
                st->w_res = upload_f32_to_default_locked(w_fp16.data(), w_sz);
            } else {
                st->w_res = upload_f32_to_default_locked(w_f32.data(), w_sz);
            }
            st->owns_w = true;
            if (!st->w_res) { release_ticket_locked(st.get()); return fail(ErrorCode::OutOfDeviceMemory, "DirectML W upload failed"); }
        }

        UINT64 b_sz = 0;
        if (has_bias) {
            b_sz = desc.row_count * elem_sz;
            if (use_fp16_) {
                std::vector<std::uint16_t> b_fp16(desc.row_count);
                for (std::size_t i = 0; i < desc.row_count; ++i) b_fp16[i] = f32_to_fp16(desc.bias_f32[desc.row_begin + i]);
                st->b_res = upload_f32_to_default_locked(b_fp16.data(), b_sz);
            } else {
                st->b_res = upload_f32_to_default_locked(desc.bias_f32 + desc.row_begin, b_sz);
            }
            if (!st->b_res) { release_ticket_locked(st.get()); return fail(ErrorCode::OutOfDeviceMemory, "DirectML bias upload failed"); }
        }

        const UINT64 y_sz = desc.M * desc.row_count * elem_sz;
        st->y_res = create_default_buf(y_sz);
        st->y_rb  = create_readback_buf(y_sz);
        if (!st->y_res || !st->y_rb) {
            release_ticket_locked(st.get());
            return fail(ErrorCode::OutOfDeviceMemory, "DirectML Y alloc failed");
        }

        // Bind & submit async compute dispatch + copy to readback heap
        DML_BINDING_TABLE_DESC btd{};
        btd.Dispatchable        = op->compiled;
        btd.CPUDescriptorHandle = desc_heap_->GetCPUDescriptorHandleForHeapStart();
        btd.GPUDescriptorHandle = desc_heap_->GetGPUDescriptorHandleForHeapStart();
        btd.SizeInDescriptors   = std::max<UINT>(op->desc_count, 8u);
        bind_table_->Reset(&btd);

        DML_BUFFER_BINDING bA{st->x_res, 0, x_sz};
        DML_BUFFER_BINDING bB{st->w_res, 0, w_sz};
        DML_BUFFER_BINDING bC{st->b_res, 0, b_sz};
        DML_BINDING_DESC inputs[3] = {
            {DML_BINDING_TYPE_BUFFER, &bA},
            {DML_BINDING_TYPE_BUFFER, &bB},
            {has_bias ? DML_BINDING_TYPE_BUFFER : DML_BINDING_TYPE_NONE, has_bias ? &bC : nullptr},
        };
        bind_table_->BindInputs(3, inputs);

        DML_BUFFER_BINDING bY{st->y_res, 0, y_sz};
        DML_BINDING_DESC output{DML_BINDING_TYPE_BUFFER, &bY};
        bind_table_->BindOutputs(1, &output);

        if (op->persistent && op->pers_bytes > 0) {
            DML_BUFFER_BINDING bP{op->persistent, 0, op->pers_bytes};
            DML_BINDING_DESC pdesc{DML_BINDING_TYPE_BUFFER, &bP};
            bind_table_->BindPersistentResource(&pdesc);
        }
        if (op->temporary && op->temp_bytes > 0) {
            DML_BUFFER_BINDING bT{op->temporary, 0, op->temp_bytes};
            DML_BINDING_DESC tdesc{DML_BINDING_TYPE_BUFFER, &bT};
            bind_table_->BindTemporaryResource(&tdesc);
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_, nullptr);
        ID3D12DescriptorHeap* heaps[] = {desc_heap_};
        cmd_list_->SetDescriptorHeaps(1, heaps);
        dml_rec_->RecordDispatch(cmd_list_, op->compiled, bind_table_);

        D3D12_RESOURCE_BARRIER uav_b{};
        uav_b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav_b.UAV.pResource = st->y_res;
        cmd_list_->ResourceBarrier(1, &uav_b);

        D3D12_RESOURCE_BARRIER trans{};
        trans.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        trans.Transition.pResource   = st->y_res;
        trans.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        trans.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
        trans.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list_->ResourceBarrier(1, &trans);
        cmd_list_->CopyResource(st->y_rb, st->y_res);
        cmd_list_->Close();

        ID3D12CommandList* lists[] = {cmd_list_};
        cmd_queue_->ExecuteCommandLists(1, lists);
        st->fence_val = ++fence_counter_;
        cmd_queue_->Signal(fence_, st->fence_val);

        st->dst_y     = desc.output_y;
        st->M         = desc.M;
        st->N_total   = desc.N_total;
        st->row_begin = desc.row_begin;
        st->row_count = desc.row_count;

        AsyncTicket t;
        t.backend = BackendKind::DirectML;
        t.handle  = st.release();
        t.pending = true;
        return t;
#else
        (void)desc; (void)cached_weight_shard;
        return fail(ErrorCode::BackendUnavailable, "DirectML requires Windows SDK headers (dxcore.h, DirectML.h)");
#endif
    }

    Status wait(AsyncTicket& ticket) override {
#if DREX_HAS_DIRECTML_HEADERS
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<DmlTicketState> st(static_cast<DmlTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        std::lock_guard<std::mutex> lk(mu_);
        if (fence_->GetCompletedValue() < st->fence_val) {
            fence_->SetEventOnCompletion(st->fence_val, fence_event_);
            WaitForSingleObject(fence_event_, INFINITE);
        }

        if (st->y_rb && st->dst_y) {
            void* mapped = nullptr;
            const std::size_t elem_sz = use_fp16_ ? sizeof(std::uint16_t) : sizeof(float);
            D3D12_RANGE r{0, st->M * st->row_count * elem_sz};
            if (SUCCEEDED(st->y_rb->Map(0, &r, &mapped)) && mapped) {
                if (use_fp16_) {
                    const auto* src = static_cast<const std::uint16_t*>(mapped);
                    for (std::size_t m = 0; m < st->M; ++m) {
                        bf16* dst_row = st->dst_y + m * st->N_total + st->row_begin;
                        const std::uint16_t* src_row = src + m * st->row_count;
                        for (std::size_t c = 0; c < st->row_count; ++c) {
                            dst_row[c] = bf16::from_float(fp16_to_f32(src_row[c]));
                        }
                    }
                } else {
                    const auto* src = static_cast<const float*>(mapped);
                    for (std::size_t m = 0; m < st->M; ++m) {
                        bf16* dst_row = st->dst_y + m * st->N_total + st->row_begin;
                        const float* src_row = src + m * st->row_count;
                        for (std::size_t c = 0; c < st->row_count; ++c) {
                            dst_row[c] = bf16::from_float(src_row[c]);
                        }
                    }
                }
                D3D12_RANGE empty{0, 0};
                st->y_rb->Unmap(0, &empty);
            }
        }
        release_ticket_locked(st.get());
        return {};
#else
        ticket.pending = false;
        ticket.handle  = nullptr;
        return {};
#endif
    }

private:
#if DREX_HAS_DIRECTML_HEADERS
    ID3D12Resource* create_buf(UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width            = std::max<UINT64>(16, (bytes + 15ULL) & ~15ULL);
        rd.Height           = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels        = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags            = flags;
        ID3D12Resource* res = nullptr;
        if (FAILED(d3d_dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr,
                                                     __uuidof(ID3D12Resource), reinterpret_cast<void**>(&res)))) {
            return nullptr;
        }
        return res;
    }

    ID3D12Resource* create_default_buf(UINT64 bytes) {
        return create_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    ID3D12Resource* create_upload_buf(UINT64 bytes) {
        return create_buf(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    ID3D12Resource* create_readback_buf(UINT64 bytes) {
        return create_buf(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    }

    void wait_queue_idle_locked() {
        UINT64 v = ++fence_counter_;
        cmd_queue_->Signal(fence_, v);
        if (fence_->GetCompletedValue() < v) {
            fence_->SetEventOnCompletion(v, fence_event_);
            WaitForSingleObject(fence_event_, INFINITE);
        }
    }

    ID3D12Resource* upload_f32_to_default_locked(const void* data, UINT64 bytes) {
        ID3D12Resource* up  = create_upload_buf(bytes);
        ID3D12Resource* def = create_default_buf(bytes);
        if (!up || !def) { if (up) up->Release(); if (def) def->Release(); return nullptr; }
        void* p = nullptr;
        D3D12_RANGE none{0, 0};
        if (SUCCEEDED(up->Map(0, &none, &p)) && p) {
            std::memcpy(p, data, static_cast<std::size_t>(bytes));
            up->Unmap(0, nullptr);
        }
        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_, nullptr);
        D3D12_RESOURCE_BARRIER b1{};
        b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1.Transition = {def, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
        cmd_list_->ResourceBarrier(1, &b1);
        cmd_list_->CopyResource(def, up);
        D3D12_RESOURCE_BARRIER b2{};
        b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b2.Transition = {def, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_list_->ResourceBarrier(1, &b2);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_};
        cmd_queue_->ExecuteCommandLists(1, lists);
        wait_queue_idle_locked();
        up->Release();
        return def;
    }

    CachedGemmOp* get_or_compile_gemm_locked(std::size_t M, std::size_t N, std::size_t K, bool has_bias) {
        OpKey key{M, N, K, has_bias};
        auto it = op_cache_.find(key);
        if (it != op_cache_.end()) return &it->second;

        UINT a_sizes[4] = {1u, 1u, static_cast<UINT>(M), static_cast<UINT>(K)};
        UINT b_sizes[4] = {1u, 1u, static_cast<UINT>(N), static_cast<UINT>(K)};
        UINT c_sizes[4] = {1u, 1u, static_cast<UINT>(M), static_cast<UINT>(N)};
        UINT c_strides[4] = {0u, 0u, 0u, 1u}; // broadcast bias [N] across M
        UINT y_sizes[4] = {1u, 1u, static_cast<UINT>(M), static_cast<UINT>(N)};

        const DML_TENSOR_DATA_TYPE dtype = use_fp16_ ? DML_TENSOR_DATA_TYPE_FLOAT16 : DML_TENSOR_DATA_TYPE_FLOAT32;
        const UINT64 elem_sz = use_fp16_ ? 2ULL : 4ULL;
        DML_BUFFER_TENSOR_DESC a_td{dtype, DML_TENSOR_FLAG_NONE, 4, a_sizes, nullptr, M * K * elem_sz, 0};
        DML_BUFFER_TENSOR_DESC b_td{dtype, DML_TENSOR_FLAG_NONE, 4, b_sizes, nullptr, N * K * elem_sz, 0};
        DML_BUFFER_TENSOR_DESC c_td{dtype, DML_TENSOR_FLAG_NONE, 4, c_sizes, c_strides, N * elem_sz, 0};
        DML_BUFFER_TENSOR_DESC y_td{dtype, DML_TENSOR_FLAG_NONE, 4, y_sizes, nullptr, M * N * elem_sz, 0};

        DML_TENSOR_DESC a_desc{DML_TENSOR_TYPE_BUFFER, &a_td};
        DML_TENSOR_DESC b_desc{DML_TENSOR_TYPE_BUFFER, &b_td};
        DML_TENSOR_DESC c_desc{DML_TENSOR_TYPE_BUFFER, &c_td};
        DML_TENSOR_DESC y_desc{DML_TENSOR_TYPE_BUFFER, &y_td};

        DML_GEMM_OPERATOR_DESC gemm{};
        gemm.ATensor      = &a_desc;
        gemm.BTensor      = &b_desc;
        gemm.CTensor      = has_bias ? &c_desc : nullptr;
        gemm.OutputTensor = &y_desc;
        gemm.TransA       = DML_MATRIX_TRANSFORM_NONE;
        gemm.TransB       = DML_MATRIX_TRANSFORM_TRANSPOSE;
        gemm.Alpha        = 1.0f;
        gemm.Beta         = has_bias ? 1.0f : 0.0f;
        gemm.FusedActivation = nullptr;

        DML_OPERATOR_DESC op_desc{DML_OPERATOR_GEMM, &gemm};
        IDMLOperator* dml_op = nullptr;
        if (FAILED(dml_dev_->CreateOperator(&op_desc, __uuidof(IDMLOperator), reinterpret_cast<void**>(&dml_op))) || !dml_op) {
            return nullptr;
        }
        IDMLCompiledOperator* compiled = nullptr;
        HRESULT hr = dml_dev_->CompileOperator(dml_op, DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION,
                                               __uuidof(IDMLCompiledOperator), reinterpret_cast<void**>(&compiled));
        dml_op->Release();
        if (FAILED(hr) || !compiled) return nullptr;

        DML_BINDING_PROPERTIES exec_props = compiled->GetBindingProperties();
        CachedGemmOp entry{};
        entry.compiled   = compiled;
        entry.pers_bytes = exec_props.PersistentResourceSize;
        entry.temp_bytes = exec_props.TemporaryResourceSize;
        entry.desc_count = exec_props.RequiredDescriptorCount;

        if (entry.pers_bytes > 0) entry.persistent = create_default_buf(entry.pers_bytes);
        if (entry.temp_bytes > 0) entry.temporary  = create_default_buf(entry.temp_bytes);

        // Initialize compiled operator once on the compute queue
        dml_init_->Reset(1, &compiled);
        DML_BINDING_PROPERTIES init_props = dml_init_->GetBindingProperties();
        ID3D12Resource* init_temp = (init_props.TemporaryResourceSize > 0)
            ? create_default_buf(init_props.TemporaryResourceSize) : nullptr;

        DML_BINDING_TABLE_DESC ibtd{};
        ibtd.Dispatchable        = dml_init_;
        ibtd.CPUDescriptorHandle = desc_heap_->GetCPUDescriptorHandleForHeapStart();
        ibtd.GPUDescriptorHandle = desc_heap_->GetGPUDescriptorHandleForHeapStart();
        ibtd.SizeInDescriptors   = std::max<UINT>(init_props.RequiredDescriptorCount, 8u);
        bind_table_->Reset(&ibtd);
        if (init_temp) {
            DML_BUFFER_BINDING b{init_temp, 0, init_props.TemporaryResourceSize};
            DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
            bind_table_->BindTemporaryResource(&d);
        }
        if (entry.persistent && entry.pers_bytes > 0) {
            DML_BUFFER_BINDING b{entry.persistent, 0, entry.pers_bytes};
            DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
            bind_table_->BindOutputs(1, &d);
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_, nullptr);
        ID3D12DescriptorHeap* heaps[] = {desc_heap_};
        cmd_list_->SetDescriptorHeaps(1, heaps);
        dml_rec_->RecordDispatch(cmd_list_, dml_init_, bind_table_);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_};
        cmd_queue_->ExecuteCommandLists(1, lists);
        wait_queue_idle_locked();
        if (init_temp) init_temp->Release();

        auto [ins_it, _] = op_cache_.emplace(key, entry);
        return &ins_it->second;
    }

    bool dispatch_gemm_sync_locked(CachedGemmOp* op,
                                   ID3D12Resource* dX, UINT64 x_sz,
                                   ID3D12Resource* dW, UINT64 w_sz,
                                   ID3D12Resource* dB, UINT64 b_sz,
                                   ID3D12Resource* dY, UINT64 y_sz) {
        DML_BINDING_TABLE_DESC btd{};
        btd.Dispatchable        = op->compiled;
        btd.CPUDescriptorHandle = desc_heap_->GetCPUDescriptorHandleForHeapStart();
        btd.GPUDescriptorHandle = desc_heap_->GetGPUDescriptorHandleForHeapStart();
        btd.SizeInDescriptors   = std::max<UINT>(op->desc_count, 8u);
        bind_table_->Reset(&btd);

        DML_BUFFER_BINDING bA{dX, 0, x_sz};
        DML_BUFFER_BINDING bB{dW, 0, w_sz};
        DML_BUFFER_BINDING bC{dB, 0, b_sz};
        DML_BINDING_DESC inputs[3] = {
            {DML_BINDING_TYPE_BUFFER, &bA},
            {DML_BINDING_TYPE_BUFFER, &bB},
            {dB ? DML_BINDING_TYPE_BUFFER : DML_BINDING_TYPE_NONE, dB ? &bC : nullptr},
        };
        bind_table_->BindInputs(3, inputs);
        DML_BUFFER_BINDING bY{dY, 0, y_sz};
        DML_BINDING_DESC outd{DML_BINDING_TYPE_BUFFER, &bY};
        bind_table_->BindOutputs(1, &outd);
        if (op->persistent && op->pers_bytes > 0) {
            DML_BUFFER_BINDING bP{op->persistent, 0, op->pers_bytes};
            DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &bP};
            bind_table_->BindPersistentResource(&d);
        }
        if (op->temporary && op->temp_bytes > 0) {
            DML_BUFFER_BINDING bT{op->temporary, 0, op->temp_bytes};
            DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &bT};
            bind_table_->BindTemporaryResource(&d);
        }

        cmd_alloc_->Reset();
        cmd_list_->Reset(cmd_alloc_, nullptr);
        ID3D12DescriptorHeap* heaps[] = {desc_heap_};
        cmd_list_->SetDescriptorHeaps(1, heaps);
        dml_rec_->RecordDispatch(cmd_list_, op->compiled, bind_table_);
        cmd_list_->Close();
        ID3D12CommandList* lists[] = {cmd_list_};
        cmd_queue_->ExecuteCommandLists(1, lists);
        wait_queue_idle_locked();
        return true;
    }

    void release_ticket_locked(DmlTicketState* st) noexcept {
        if (!st) return;
        if (st->x_res) { st->x_res->Release(); st->x_res = nullptr; }
        if (st->w_res && st->owns_w) { st->w_res->Release(); st->w_res = nullptr; }
        if (st->b_res) { st->b_res->Release(); st->b_res = nullptr; }
        if (st->y_res) { st->y_res->Release(); st->y_res = nullptr; }
        if (st->y_rb)  { st->y_rb->Release();  st->y_rb  = nullptr; }
    }
#endif

    void shutdown_locked() noexcept {
#if DREX_HAS_DIRECTML_HEADERS
        for (auto& [k, op] : op_cache_) {
            if (op.compiled)   op.compiled->Release();
            if (op.persistent) op.persistent->Release();
            if (op.temporary)  op.temporary->Release();
        }
        op_cache_.clear();
        if (bind_table_)  { bind_table_->Release(); bind_table_ = nullptr; }
        if (desc_heap_)   { desc_heap_->Release();  desc_heap_  = nullptr; }
        if (dml_init_)    { dml_init_->Release();   dml_init_   = nullptr; }
        if (dml_rec_)     { dml_rec_->Release();    dml_rec_    = nullptr; }
        if (fence_event_) { CloseHandle(fence_event_); fence_event_ = nullptr; }
        if (fence_)       { fence_->Release();      fence_      = nullptr; }
        if (cmd_list_)    { cmd_list_->Release();   cmd_list_   = nullptr; }
        if (cmd_alloc_)   { cmd_alloc_->Release();  cmd_alloc_  = nullptr; }
        if (cmd_queue_)   { cmd_queue_->Release();  cmd_queue_  = nullptr; }
        if (dml_dev_)     { dml_dev_->Release();    dml_dev_    = nullptr; }
        if (d3d_dev_)     { d3d_dev_->Release();    d3d_dev_    = nullptr; }
#endif
        available_      = false;
        caps_.available = false;
    }

    std::mutex mu_;
    AcceleratorCaps caps_;
    bool available_ = false;

#if DREX_HAS_DIRECTML_HEADERS
    using OpKey = std::tuple<std::size_t, std::size_t, std::size_t, bool>;
    HMODULE                   h_dxcore_   = nullptr;
    HMODULE                   h_dxgi_     = nullptr;
    HMODULE                   h_d3d12_    = nullptr;
    HMODULE                   h_dml_      = nullptr;
    ID3D12Device*             d3d_dev_    = nullptr;
    IDMLDevice*               dml_dev_    = nullptr;
    ID3D12CommandQueue*       cmd_queue_  = nullptr;
    ID3D12CommandAllocator*   cmd_alloc_  = nullptr;
    ID3D12GraphicsCommandList* cmd_list_  = nullptr;
    ID3D12Fence*              fence_      = nullptr;
    HANDLE                    fence_event_ = nullptr;
    UINT64                    fence_counter_ = 0;
    IDMLCommandRecorder*      dml_rec_    = nullptr;
    IDMLOperatorInitializer*  dml_init_   = nullptr;
    ID3D12DescriptorHeap*     desc_heap_  = nullptr;
    IDMLBindingTable*         bind_table_ = nullptr;
    bool                      use_fp16_   = false;
    std::map<OpKey, CachedGemmOp> op_cache_;
#endif
};

} // namespace

std::unique_ptr<IComputeBackend> create_directml_backend() {
    return std::make_unique<DirectMLBackend>();
}

} // namespace drex::hal

#include "drex/hal/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define DREX_CU_API __stdcall
#else
#  include <dlfcn.h>
#  define DREX_CU_API
#endif

namespace drex::hal {

namespace {

// Minimal CUDA Driver API + NVRTC ABI (zero CUDA SDK compile-time dependency!)
using CUresult    = int;
using CUdevice    = int;
using CUcontext   = struct CUctx_st*;
using CUmodule    = struct CUmod_st*;
using CUfunction  = struct CUfunc_st*;
using CUstream    = struct CUstream_st*;
using CUdeviceptr = std::uint64_t;

using nvrtcResult  = int;
using nvrtcProgram = struct _nvrtcProgram*;

inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT      = 16;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK     = 1;
inline constexpr int CU_DEVICE_ATTRIBUTE_CLOCK_RATE                = 13;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLK = 8;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR  = 75;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR  = 76;
inline constexpr int CU_DEVICE_ATTRIBUTE_INTEGRATED                = 18;

using pfn_cuInit                  = CUresult (DREX_CU_API*)(unsigned int);
using pfn_cuDeviceGetCount        = CUresult (DREX_CU_API*)(int*);
using pfn_cuDeviceGet             = CUresult (DREX_CU_API*)(CUdevice*, int);
using pfn_cuDeviceGetName         = CUresult (DREX_CU_API*)(char*, int, CUdevice);
using pfn_cuDeviceTotalMem_v2     = CUresult (DREX_CU_API*)(std::size_t*, CUdevice);
using pfn_cuDeviceGetAttribute    = CUresult (DREX_CU_API*)(int*, int, CUdevice);
using pfn_cuCtxCreate_v2          = CUresult (DREX_CU_API*)(CUcontext*, unsigned int, CUdevice);
using pfn_cuCtxDestroy_v2         = CUresult (DREX_CU_API*)(CUcontext);
using pfn_cuCtxSetCurrent         = CUresult (DREX_CU_API*)(CUcontext);
using pfn_cuStreamCreate          = CUresult (DREX_CU_API*)(CUstream*, unsigned int);
using pfn_cuStreamDestroy_v2      = CUresult (DREX_CU_API*)(CUstream);
using pfn_cuStreamSynchronize     = CUresult (DREX_CU_API*)(CUstream);
using pfn_cuMemAlloc_v2           = CUresult (DREX_CU_API*)(CUdeviceptr*, std::size_t);
using pfn_cuMemFree_v2            = CUresult (DREX_CU_API*)(CUdeviceptr);
using pfn_cuMemcpyHtoDAsync_v2    = CUresult (DREX_CU_API*)(CUdeviceptr, const void*, std::size_t, CUstream);
using pfn_cuMemcpyDtoHAsync_v2    = CUresult (DREX_CU_API*)(void*, CUdeviceptr, std::size_t, CUstream);
using pfn_cuModuleLoadData        = CUresult (DREX_CU_API*)(CUmodule*, const void*);
using pfn_cuModuleUnload          = CUresult (DREX_CU_API*)(CUmodule);
using pfn_cuModuleGetFunction     = CUresult (DREX_CU_API*)(CUfunction*, CUmodule, const char*);
using pfn_cuLaunchKernel          = CUresult (DREX_CU_API*)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                            unsigned int, unsigned int, unsigned int,
                                                            unsigned int, CUstream, void**, void**);

using pfn_nvrtcCreateProgram  = nvrtcResult (*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
using pfn_nvrtcCompileProgram = nvrtcResult (*)(nvrtcProgram, int, const char* const*);
using pfn_nvrtcGetPTXSize     = nvrtcResult (*)(nvrtcProgram, std::size_t*);
using pfn_nvrtcGetPTX         = nvrtcResult (*)(nvrtcProgram, char*);
using pfn_nvrtcDestroyProgram = nvrtcResult (*)(nvrtcProgram*);

static const char* kCudaKernelsSrc = R"CU(
extern "C" {

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float v) {
    unsigned int u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)0x7FC0u;
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    int exp  = (h >> 10) & 0x1F;
    int mant = h & 0x03FF;
    if (exp == 0) {
        if (mant == 0) return __uint_as_float(sign);
        while ((mant & 0x0400) == 0) { mant <<= 1; --exp; }
        ++exp; mant &= ~0x0400;
    } else if (exp == 31) {
        return __uint_as_float(sign | 0x7F800000u | ((unsigned int)mant << 13));
    }
    return __uint_as_float(sign | ((unsigned int)(exp + 112) << 23) | ((unsigned int)mant << 13));
}

__global__ void drex_nop(unsigned char* dummy) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dummy) dummy[0] = 1;
}

__global__ void drex_bw_stream(const float4* __restrict__ src, float4* __restrict__ dst, unsigned int n4) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

__global__ void drex_gemm_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int N_total, unsigned int row_begin, int has_bias)
{
    unsigned int n = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N_slice || m >= M) return;

    const unsigned short* x_row = X + (unsigned long long)m * K;
    const unsigned short* w_row = W + (unsigned long long)n * K;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    Y[(unsigned long long)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__global__ void drex_gemm_q8_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q8,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int N_total, unsigned int row_begin, int has_bias)
{
    unsigned int n = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N_slice || m >= M) return;

    const unsigned int nb = (K + 31u) / 32u;
    const unsigned short* x_row = X + (unsigned long long)m * K;
    const unsigned char*  w_row = W_q8 + (unsigned long long)n * nb * 34ull;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (unsigned int b = 0; b < nb; ++b) {
        const unsigned char* blk = w_row + (unsigned long long)b * 34ull;
        unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        float scale = fp16_to_f32(d_bits);
        const signed char* qs = (const signed char*)(blk + 2);
        unsigned int base = b * 32u;
        float sub = 0.0f;
        unsigned int lim = (K - base < 32u) ? (K - base) : 32u;
        for (unsigned int j = 0; j < lim; ++j) {
            sub = fmaf(bf16_to_f32(x_row[base + j]), (float)qs[j], sub);
        }
        acc = fmaf(scale, sub, acc);
    }
    Y[(unsigned long long)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__global__ void drex_gemm_q4_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int N_total, unsigned int row_begin, int has_bias)
{
    unsigned int n = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N_slice || m >= M) return;

    const unsigned int nb = (K + 31u) / 32u;
    const unsigned short* x_row = X + (unsigned long long)m * K;
    const unsigned char*  w_row = W_q4 + (unsigned long long)n * nb * 18ull;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (unsigned int b = 0; b < nb; ++b) {
        const unsigned char* blk = w_row + (unsigned long long)b * 18ull;
        unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        float scale = fp16_to_f32(d_bits);
        const unsigned char* qs = blk + 2;
        unsigned int base = b * 32u;
        float sub = 0.0f;
        for (unsigned int j = 0; j < 16u; ++j) {
            unsigned char byte_v = qs[j];
            int q0 = (int)(byte_v & 0x0Fu) - 8;
            int q1 = (int)(byte_v >> 4) - 8;
            if (base + j < K)       sub = fmaf(bf16_to_f32(x_row[base + j]), (float)q0, sub);
            if (base + j + 16u < K) sub = fmaf(bf16_to_f32(x_row[base + j + 16u]), (float)q1, sub);
        }
        acc = fmaf(scale, sub, acc);
    }
    Y[(unsigned long long)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__global__ void drex_flash_gqa_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    unsigned int seq_q, unsigned int past_len, unsigned int max_seq,
    unsigned int num_heads, unsigned int num_kv_heads, unsigned int head_dim, float scale)
{
    unsigned int wi  = blockIdx.x;
    unsigned int lid = threadIdx.x;
    if (wi >= num_heads * seq_q) return;

    unsigned int h      = wi / seq_q;
    unsigned int qi     = wi % seq_q;
    unsigned int kvh    = h / (num_heads / num_kv_heads);
    unsigned int kv_len = past_len + qi + 1u;

    unsigned long long q_off  = (unsigned long long)(qi * num_heads + h) * head_dim;
    unsigned long long kv_off = (unsigned long long)kvh * max_seq * head_dim;

    float q_reg[4], acc_reg[4];
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        q_reg[r] = (d < head_dim) ? bf16_to_f32(Q[q_off + d]) : 0.0f;
        acc_reg[r] = 0.0f;
    }

    __shared__ float smem[64];
    __shared__ float tile_scores[32];
    __shared__ float tile_meta[4];
    if (lid == 0u) { tile_meta[0] = -3.402823466e+38f; tile_meta[1] = 0.0f; }
    __syncthreads();

    for (unsigned int t0 = 0u; t0 < kv_len; t0 += 32u) {
        unsigned int tile_len = (kv_len - t0 < 32u) ? (kv_len - t0) : 32u;
        for (unsigned int j = 0u; j < tile_len; ++j) {
            unsigned long long k_row = kv_off + (unsigned long long)(t0 + j) * head_dim;
            float psum = 0.0f;
            for (unsigned int r = 0u; r < 4u; ++r) {
                unsigned int d = lid + r * 64u;
                if (d < head_dim) psum = fmaf(q_reg[r], bf16_to_f32(K_cache[k_row + d]), psum);
            }
            smem[lid] = psum;
            __syncthreads();
            for (unsigned int s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) smem[lid] += smem[lid + s];
                __syncthreads();
            }
            if (lid == 0u) tile_scores[j] = smem[0] * scale;
            __syncthreads();
        }
        if (lid == 0u) {
            float m_tile = -3.402823466e+38f;
            for (unsigned int j = 0u; j < tile_len; ++j) m_tile = fmaxf(m_tile, tile_scores[j]);
            float m_old = tile_meta[0], l_old = tile_meta[1];
            float m_new = fmaxf(m_old, m_tile);
            float rescale = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
            float l_new = l_old * rescale;
            for (unsigned int j = 0u; j < tile_len; ++j) {
                float p = expf(tile_scores[j] - m_new);
                tile_scores[j] = p;
                l_new += p;
            }
            tile_meta[0] = m_new; tile_meta[1] = l_new; tile_meta[2] = rescale;
        }
        __syncthreads();
        float rescale = tile_meta[2];
        for (unsigned int r = 0u; r < 4u; ++r) acc_reg[r] *= rescale;
        for (unsigned int j = 0u; j < tile_len; ++j) {
            float prob = tile_scores[j];
            unsigned long long v_row = kv_off + (unsigned long long)(t0 + j) * head_dim;
            for (unsigned int r = 0u; r < 4u; ++r) {
                unsigned int d = lid + r * 64u;
                if (d < head_dim) acc_reg[r] = fmaf(prob, bf16_to_f32(V_cache[v_row + d]), acc_reg[r]);
            }
        }
        __syncthreads();
    }
    float inv_l = (tile_meta[1] > 0.0f) ? (1.0f / tile_meta[1]) : 0.0f;
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < head_dim) Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
    }
}

} // extern "C"
)CU";

struct CudaTicketState {
    CUdeviceptr dX = 0, dW = 0, dB = 0, dY = 0;
    bool owns_w = false;
    bf16* dst_y = nullptr;
    std::size_t M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

class CudaBackend final : public IComputeBackend {
public:
    CudaBackend() {
        caps_.device_class = DeviceClass::GPU;
        caps_.backend      = BackendKind::CUDA;
        caps_.vendor       = "NVIDIA";
        caps_.name         = "NVIDIA CUDA GPU (not detected)";
    }

    ~CudaBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::CUDA; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::GPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        if (!load_libs()) {
            return fail(ErrorCode::BackendUnavailable, "NVIDIA CUDA driver or NVRTC library not found");
        }
        if (cuInit_(0) != CUDA_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "cuInit failed");
        }
        int count = 0;
        if (cuDeviceGetCount_(&count) != CUDA_SUCCESS || count <= 0) {
            return fail(ErrorCode::BackendUnavailable, "No CUDA GPUs found");
        }
        if (cuDeviceGet_(&dev_, 0) != CUDA_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "cuDeviceGet failed");
        }

        char name[256] = {};
        cuDeviceGetName_(name, sizeof(name) - 1, dev_);
        std::size_t vram = 0;
        cuDeviceTotalMem_(&vram, dev_);
        int sm = 0, clk_khz = 0, smem = 0, max_t = 256, cc_maj = 7, cc_min = 0, integ = 0;
        cuDeviceGetAttribute_(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev_);
        cuDeviceGetAttribute_(&clk_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev_);
        cuDeviceGetAttribute_(&smem, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLK, dev_);
        cuDeviceGetAttribute_(&max_t, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev_);
        cuDeviceGetAttribute_(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev_);
        cuDeviceGetAttribute_(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev_);
        cuDeviceGetAttribute_(&integ, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev_);

        caps_.name                  = name;
        caps_.driver_ver            = "sm_" + std::to_string(cc_maj) + std::to_string(cc_min);
        caps_.compute_units         = static_cast<std::uint32_t>(sm);
        caps_.max_clock_mhz         = static_cast<std::uint32_t>(clk_khz / 1000);
        caps_.global_mem_mb         = vram / (1024ULL * 1024ULL);
        caps_.local_sram_kb         = static_cast<std::size_t>(smem / 1024);
        caps_.max_workgroup_size    = static_cast<std::size_t>(max_t);
        caps_.warp_or_subgroup      = 32;
        caps_.is_uma                = (integ != 0);
        caps_.supports_zero_copy    = (integ != 0);
        caps_.memory_domain         = caps_.is_uma ? MemoryDomain::UnifiedZeroCopy : MemoryDomain::DeviceLocalVRAM;
        caps_.supports_fp16         = true;
        caps_.supports_bf16         = (cc_maj >= 8);
        caps_.supports_int8_dp4a    = (cc_maj >= 6);
        caps_.supports_int4         = true;
        caps_.supports_tensor_cores = (cc_maj >= 7);
        caps_.supports_graph_exec   = true;

        if (cuCtxCreate_(&ctx_, 0, dev_) != CUDA_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "cuCtxCreate failed");
        }
        if (cuStreamCreate_(&stream_, 0) != CUDA_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "cuStreamCreate failed");
        }

        // Compile embedded CUDA kernels to PTX via NVRTC
        nvrtcProgram prog = nullptr;
        if (nvrtcCreateProgram_(&prog, kCudaKernelsSrc, "drex_cuda.cu", 0, nullptr, nullptr) != 0) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "nvrtcCreateProgram failed");
        }
        std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(cc_maj) + std::to_string(cc_min);
        const char* opts[] = {arch_opt.c_str(), "--use_fast_math"};
        if (nvrtcCompileProgram_(prog, 2, opts) != 0) {
            nvrtcDestroyProgram_(&prog);
            shutdown_locked();
            return fail(ErrorCode::InternalError, "nvrtcCompileProgram failed");
        }
        std::size_t ptx_sz = 0;
        nvrtcGetPTXSize_(prog, &ptx_sz);
        std::string ptx(ptx_sz, '\0');
        nvrtcGetPTX_(prog, ptx.data());
        nvrtcDestroyProgram_(&prog);

        if (cuModuleLoadData_(&mod_, ptx.c_str()) != CUDA_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "cuModuleLoadData failed");
        }
        cuModuleGetFunction_(&f_nop_, mod_, "drex_nop");
        cuModuleGetFunction_(&f_bw_, mod_, "drex_bw_stream");
        cuModuleGetFunction_(&f_bf16_, mod_, "drex_gemm_bf16");
        cuModuleGetFunction_(&f_q8_, mod_, "drex_gemm_q8_0");
        cuModuleGetFunction_(&f_q4_, mod_, "drex_gemm_q4_0");
        cuModuleGetFunction_(&f_flash_gqa_, mod_, "drex_flash_gqa_bf16");
        if (!f_nop_ || !f_bw_ || !f_bf16_ || !f_q8_ || !f_q4_) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "cuModuleGetFunction failed");
        }

        caps_.available = true;
        available_      = true;
        return {};
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        cuCtxSetCurrent_(ctx_);
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        CUdeviceptr dX = 0, dW = 0, dB = 0, dY = 0;
        cuMemAlloc_(&dX, hX.size() * 2);
        cuMemAlloc_(&dW, hW.size() * 2);
        cuMemAlloc_(&dB, 16);
        cuMemAlloc_(&dY, M * N * 2);
        cuMemcpyHtoDAsync_(dX, hX.data(), hX.size() * 2, stream_);
        cuMemcpyHtoDAsync_(dW, hW.data(), hW.size() * 2, stream_);
        cuStreamSynchronize_(stream_);

        unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(N),
                     uK = static_cast<unsigned int>(K), uNt = uN, uRb = 0;
        int hb = 0;
        void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uNt, &uRb, &hb};
        unsigned int gx = (uN + 15u) / 16u, gy = (uM + 15u) / 16u;

        cuLaunchKernel_(f_bf16_, gx, gy, 1, 16, 16, 1, 0, stream_, args, nullptr);
        cuStreamSynchronize_(stream_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            cuLaunchKernel_(f_bf16_, gx, gy, 1, 16, 16, 1, 0, stream_, args, nullptr);
        }
        cuStreamSynchronize_(stream_);
        auto t1 = std::chrono::steady_clock::now();

        cuMemFree_(dX); cuMemFree_(dW); cuMemFree_(dB); cuMemFree_(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        cuCtxSetCurrent_(ctx_);
        const std::size_t bytes = std::max<std::size_t>(32ULL * 1024 * 1024, N * K * 2);
        const unsigned int n4 = static_cast<unsigned int>(bytes / 16);
        CUdeviceptr dA = 0, dB = 0;
        cuMemAlloc_(&dA, static_cast<std::size_t>(n4) * 16);
        cuMemAlloc_(&dB, static_cast<std::size_t>(n4) * 16);
        void* args[] = {&dA, &dB, const_cast<unsigned int*>(&n4)};
        unsigned int gx = (n4 + 255u) / 256u;

        cuLaunchKernel_(f_bw_, gx, 1, 1, 256, 1, 1, 0, stream_, args, nullptr);
        cuStreamSynchronize_(stream_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            cuLaunchKernel_(f_bw_, gx, 1, 1, 256, 1, 1, 0, stream_, args, nullptr);
        }
        cuStreamSynchronize_(stream_);
        auto t1 = std::chrono::steady_clock::now();
        cuMemFree_(dA); cuMemFree_(dB);

        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(n4) * 16.0 / sec) / 1e9 : 0.0;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        cuCtxSetCurrent_(ctx_);
        AcceleratorProfile prof;
        prof.caps = caps_;

        // 1. Launch latency
        {
            CUdeviceptr dDummy = 0;
            cuMemAlloc_(&dDummy, 16);
            void* args[] = {&dDummy};
            cuLaunchKernel_(f_nop_, 1, 1, 1, 1, 1, 1, 0, stream_, args, nullptr);
            cuStreamSynchronize_(stream_);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) {
                cuLaunchKernel_(f_nop_, 1, 1, 1, 1, 1, 1, 0, stream_, args, nullptr);
                cuStreamSynchronize_(stream_);
            }
            auto t1 = std::chrono::steady_clock::now();
            cuMemFree_(dDummy);
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;
            prof.launch_latency_us = us * 0.6;
            prof.sync_latency_us   = us * 0.4;
        }

        // 2. PCIe H2D / D2H bandwidth
        {
            const std::size_t xfer = 8ULL * 1024 * 1024;
            std::vector<std::uint8_t> hBuf(xfer, 1);
            CUdeviceptr dBuf = 0;
            cuMemAlloc_(&dBuf, xfer);
            cuMemcpyHtoDAsync_(dBuf, hBuf.data(), xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) cuMemcpyHtoDAsync_(dBuf, hBuf.data(), xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) cuMemcpyDtoHAsync_(hBuf.data(), dBuf, xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t2 = std::chrono::steady_clock::now();
            cuMemFree_(dBuf);
            double s1 = std::chrono::duration<double>(t1 - t0).count() / 4.0;
            double s2 = std::chrono::duration<double>(t2 - t1).count() / 4.0;
            prof.h2d_bw_gbps = s1 > 0.0 ? (static_cast<double>(xfer) / s1) / 1e9 : 16.0;
            prof.d2h_bw_gbps = s2 > 0.0 ? (static_cast<double>(xfer) / s2) / 1e9 : 16.0;
        }

        auto gf = bench_compute_gflops(64, 1024, 1024, 4);
        auto bw = bench_bandwidth_gbps(4096, 4096, 4);
        prof.peak_fp32_gflops = gf ? *gf : 500.0;
        prof.peak_fp16_gflops = caps_.supports_tensor_cores ? prof.peak_fp32_gflops * 4.0 : prof.peak_fp32_gflops * 2.0;
        prof.peak_bf16_gflops = caps_.supports_bf16 ? prof.peak_fp16_gflops : prof.peak_fp32_gflops;
        prof.peak_int8_gops   = prof.peak_fp16_gflops * 2.0;
        prof.peak_int4_gops   = prof.peak_fp16_gflops * 2.0;
        prof.mem_bw_gbps      = bw ? *bw : 250.0;
        const double bws      = std::max(1.0, prof.mem_bw_gbps);
        prof.ridge_ai_fp16    = prof.peak_fp16_gflops / bws;
        prof.ridge_ai_q8      = prof.peak_int8_gops / bws;
        prof.ridge_ai_q4      = prof.peak_int4_gops / bws;
        return prof;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        cuCtxSetCurrent_(ctx_);
        std::size_t off = 0, len = 0;
        if (!slice_bytes(full_weight, row_begin, row_count, off, len)) {
            return fail(ErrorCode::UnsupportedDtype, "CUDA shard format unsupported");
        }
        CUdeviceptr dW = 0;
        if (cuMemAlloc_(&dW, len) != CUDA_SUCCESS) return fail(ErrorCode::OutOfDeviceMemory, "cuMemAlloc failed");
        const std::uint8_t* ptr = full_weight.ptr + off;
        cuMemcpyHtoDAsync_(dW, ptr, len, stream_);
        cuStreamSynchronize_(stream_);

        DeviceBuffer buf;
        buf.backend       = BackendKind::CUDA;
        buf.domain        = caps_.memory_domain;
        buf.native_handle = reinterpret_cast<void*>(static_cast<std::uintptr_t>(dW));
        buf.size_bytes    = len;
        return buf;
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            cuCtxSetCurrent_(ctx_);
            cuMemFree_(static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(buf.native_handle)));
            buf.native_handle = nullptr;
        }
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        CUfunction fn = nullptr;
        if (desc.weight->format == WeightFormat::BF16)           fn = f_bf16_;
        else if (desc.weight->format == WeightFormat::GGUF_Q8_0) fn = f_q8_;
        else if (desc.weight->format == WeightFormat::GGUF_Q4_0) fn = f_q4_;
        else return fail(ErrorCode::UnsupportedDtype, "CUDA supports BF16 / Q8_0 / Q4_0");

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);
        auto st = std::make_unique<CudaTicketState>();
        cuMemAlloc_(&st->dX, desc.M * desc.K * sizeof(bf16));
        cuMemcpyHtoDAsync_(st->dX, desc.input_x, desc.M * desc.K * sizeof(bf16), stream_);

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->dW     = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(cached_weight_shard->native_handle));
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                cuMemFree_(st->dX);
                return fail(ErrorCode::UnsupportedDtype, "CUDA weight slice failed");
            }
            cuMemAlloc_(&st->dW, len);
            st->owns_w = true;
            cuMemcpyHtoDAsync_(st->dW, desc.weight->ptr + off, len, stream_);
        }

        int hb = desc.bias_f32 ? 1 : 0;
        if (hb) {
            cuMemAlloc_(&st->dB, desc.N_total * sizeof(float));
            cuMemcpyHtoDAsync_(st->dB, desc.bias_f32, desc.N_total * sizeof(float), stream_);
        } else {
            cuMemAlloc_(&st->dB, 16);
        }
        cuMemAlloc_(&st->dY, desc.M * desc.N_total * sizeof(bf16));

        unsigned int uM  = static_cast<unsigned int>(desc.M);
        unsigned int uNs = static_cast<unsigned int>(desc.row_count);
        unsigned int uK  = static_cast<unsigned int>(desc.K);
        unsigned int uNt = static_cast<unsigned int>(desc.N_total);
        unsigned int uRb = static_cast<unsigned int>(desc.row_begin);
        void* args[] = {&st->dX, &st->dW, &st->dB, &st->dY, &uM, &uNs, &uK, &uNt, &uRb, &hb};

        unsigned int bx = 16, by = (desc.M == 1 ? 1u : 16u);
        unsigned int gx = (uNs + bx - 1u) / bx;
        unsigned int gy = (uM + by - 1u) / by;
        if (cuLaunchKernel_(fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr) != CUDA_SUCCESS) {
            release_state(st.get());
            return fail(ErrorCode::DeviceLost, "cuLaunchKernel failed");
        }

        st->dst_y     = desc.output_y;
        st->M         = desc.M;
        st->N_total   = desc.N_total;
        st->row_begin = desc.row_begin;
        st->row_count = desc.row_count;

        AsyncTicket t;
        t.backend = BackendKind::CUDA;
        t.handle  = st.release();
        t.pending = true;
        return t;
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<CudaTicketState> st(static_cast<CudaTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        cuCtxSetCurrent_(ctx_);
        CUresult r = cuStreamSynchronize_(stream_);
        if (r == CUDA_SUCCESS && st->dst_y) {
            for (std::size_t m = 0; m < st->M; ++m) {
                std::size_t off = (m * st->N_total + st->row_begin) * sizeof(bf16);
                cuMemcpyDtoHAsync_(st->dst_y + m * st->N_total + st->row_begin,
                                   st->dY + off, st->row_count * sizeof(bf16), stream_);
            }
            r = cuStreamSynchronize_(stream_);
        }
        release_state(st.get());
        if (r != CUDA_SUCCESS) return fail(ErrorCode::DeviceLost, "CUDA wait failed");
        return {};
    }

    Status execute_flash_gqa(const FlashGqaDesc& desc) override {
        if (!available_ || !f_flash_gqa_) {
            return fail(ErrorCode::BackendUnavailable, "CUDA FlashAttention-2 not initialized");
        }
        if (!desc.Q || !desc.K_cache || !desc.V_cache || !desc.Out ||
            desc.seq_q == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256) {
            return fail(ErrorCode::InvalidArgument, "Invalid FlashGqaDesc for CUDA (head_dim <= 256)");
        }
        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);
        const std::size_t q_bytes  = desc.seq_q * desc.num_heads * desc.head_dim * sizeof(bf16);
        const std::size_t kv_bytes = desc.num_kv_heads * desc.max_seq * desc.head_dim * sizeof(bf16);
        CUdeviceptr dQ = 0, dK = 0, dV = 0, dO = 0;
        if (cuMemAlloc_(&dQ, q_bytes) != CUDA_SUCCESS || cuMemAlloc_(&dK, kv_bytes) != CUDA_SUCCESS ||
            cuMemAlloc_(&dV, kv_bytes) != CUDA_SUCCESS || cuMemAlloc_(&dO, q_bytes) != CUDA_SUCCESS) {
            if (dQ) cuMemFree_(dQ); if (dK) cuMemFree_(dK); if (dV) cuMemFree_(dV); if (dO) cuMemFree_(dO);
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA FlashAttention-2 alloc failed");
        }
        cuMemcpyHtoDAsync_(dQ, desc.Q, q_bytes, stream_);
        cuMemcpyHtoDAsync_(dK, desc.K_cache, kv_bytes, stream_);
        cuMemcpyHtoDAsync_(dV, desc.V_cache, kv_bytes, stream_);

        unsigned int u_sq = static_cast<unsigned int>(desc.seq_q);
        unsigned int u_pl = static_cast<unsigned int>(desc.past_len);
        unsigned int u_ms = static_cast<unsigned int>(desc.max_seq);
        unsigned int u_nh = static_cast<unsigned int>(desc.num_heads);
        unsigned int u_nk = static_cast<unsigned int>(desc.num_kv_heads);
        unsigned int u_hd = static_cast<unsigned int>(desc.head_dim);
        float scale = 1.0f / std::sqrt(static_cast<float>(desc.head_dim));
        void* args[] = {&dQ, &dK, &dV, &dO, &u_sq, &u_pl, &u_ms, &u_nh, &u_nk, &u_hd, &scale};
        unsigned int gx = static_cast<unsigned int>(desc.num_heads * desc.seq_q);
        CUresult r = cuLaunchKernel_(f_flash_gqa_, gx, 1, 1, 64, 1, 1, 0, stream_, args, nullptr);
        if (r == CUDA_SUCCESS) {
            cuMemcpyDtoHAsync_(desc.Out, dO, q_bytes, stream_);
            r = cuStreamSynchronize_(stream_);
        }
        cuMemFree_(dQ); cuMemFree_(dK); cuMemFree_(dV); cuMemFree_(dO);
        return (r == CUDA_SUCCESS) ? Status{} : fail(ErrorCode::DeviceLost, "CUDA FlashAttention-2 failed");
    }

private:
    static bool slice_bytes(const QuantLinearWeight& W, std::size_t rb, std::size_t rc,
                            std::size_t& off, std::size_t& len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16) { off = rb * K * 2; len = rc * K * 2; return true; }
        if (W.format == WeightFormat::GGUF_Q8_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        return false;
    }

    bool load_libs() noexcept {
#if defined(_WIN32)
        h_cu_ = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
        const char* nvrtcs[] = {"nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc64_130_0.dll"};
        for (const char* n : nvrtcs) { h_nvrtc_ = static_cast<void*>(LoadLibraryA(n)); if (h_nvrtc_) break; }
#else
        h_cu_    = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        h_nvrtc_ = dlopen("libnvrtc.so", RTLD_NOW | RTLD_LOCAL);
        if (!h_nvrtc_) h_nvrtc_ = dlopen("libnvrtc.so.12", RTLD_NOW | RTLD_LOCAL);
#endif
        if (!h_cu_ || !h_nvrtc_) return false;

        auto sym = [](void* h, const char* n) -> void* {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), n));
#else
            return dlsym(h, n);
#endif
        };

#define LOAD_CU(var, name) var = reinterpret_cast<decltype(var)>(sym(h_cu_, name)); if (!var) return false;
        LOAD_CU(cuInit_, "cuInit");
        LOAD_CU(cuDeviceGetCount_, "cuDeviceGetCount");
        LOAD_CU(cuDeviceGet_, "cuDeviceGet");
        LOAD_CU(cuDeviceGetName_, "cuDeviceGetName");
        LOAD_CU(cuDeviceTotalMem_, "cuDeviceTotalMem_v2");
        LOAD_CU(cuDeviceGetAttribute_, "cuDeviceGetAttribute");
        LOAD_CU(cuCtxCreate_, "cuCtxCreate_v2");
        LOAD_CU(cuCtxDestroy_, "cuCtxDestroy_v2");
        LOAD_CU(cuCtxSetCurrent_, "cuCtxSetCurrent");
        LOAD_CU(cuStreamCreate_, "cuStreamCreate");
        LOAD_CU(cuStreamDestroy_, "cuStreamDestroy_v2");
        LOAD_CU(cuStreamSynchronize_, "cuStreamSynchronize");
        LOAD_CU(cuMemAlloc_, "cuMemAlloc_v2");
        LOAD_CU(cuMemFree_, "cuMemFree_v2");
        LOAD_CU(cuMemcpyHtoDAsync_, "cuMemcpyHtoDAsync_v2");
        LOAD_CU(cuMemcpyDtoHAsync_, "cuMemcpyDtoHAsync_v2");
        LOAD_CU(cuModuleLoadData_, "cuModuleLoadData");
        LOAD_CU(cuModuleUnload_, "cuModuleUnload");
        LOAD_CU(cuModuleGetFunction_, "cuModuleGetFunction");
        LOAD_CU(cuLaunchKernel_, "cuLaunchKernel");
#undef LOAD_CU

#define LOAD_NVRTC(var, name) var = reinterpret_cast<decltype(var)>(sym(h_nvrtc_, name)); if (!var) return false;
        LOAD_NVRTC(nvrtcCreateProgram_, "nvrtcCreateProgram");
        LOAD_NVRTC(nvrtcCompileProgram_, "nvrtcCompileProgram");
        LOAD_NVRTC(nvrtcGetPTXSize_, "nvrtcGetPTXSize");
        LOAD_NVRTC(nvrtcGetPTX_, "nvrtcGetPTX");
        LOAD_NVRTC(nvrtcDestroyProgram_, "nvrtcDestroyProgram");
#undef LOAD_NVRTC
        return true;
    }

    void release_state(CudaTicketState* st) noexcept {
        if (!st) return;
        if (st->dX) { cuMemFree_(st->dX); st->dX = 0; }
        if (st->dW && st->owns_w) { cuMemFree_(st->dW); st->dW = 0; }
        if (st->dB) { cuMemFree_(st->dB); st->dB = 0; }
        if (st->dY) { cuMemFree_(st->dY); st->dY = 0; }
    }

    void shutdown_locked() noexcept {
        if (mod_)    { cuModuleUnload_(mod_); mod_ = nullptr; }
        if (stream_) { cuStreamDestroy_(stream_); stream_ = nullptr; }
        if (ctx_)    { cuCtxDestroy_(ctx_); ctx_ = nullptr; }
        available_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    void* h_cu_    = nullptr;
    void* h_nvrtc_ = nullptr;
    AcceleratorCaps caps_;
    bool available_ = false;
    CUdevice   dev_    = 0;
    CUcontext  ctx_    = nullptr;
    CUstream   stream_ = nullptr;
    CUmodule   mod_    = nullptr;
    CUfunction f_nop_  = nullptr, f_bw_ = nullptr, f_bf16_ = nullptr, f_q8_ = nullptr, f_q4_ = nullptr, f_flash_gqa_ = nullptr;

    pfn_cuInit               cuInit_ = nullptr;
    pfn_cuDeviceGetCount     cuDeviceGetCount_ = nullptr;
    pfn_cuDeviceGet          cuDeviceGet_ = nullptr;
    pfn_cuDeviceGetName      cuDeviceGetName_ = nullptr;
    pfn_cuDeviceTotalMem_v2  cuDeviceTotalMem_ = nullptr;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute_ = nullptr;
    pfn_cuCtxCreate_v2       cuCtxCreate_ = nullptr;
    pfn_cuCtxDestroy_v2      cuCtxDestroy_ = nullptr;
    pfn_cuCtxSetCurrent      cuCtxSetCurrent_ = nullptr;
    pfn_cuStreamCreate       cuStreamCreate_ = nullptr;
    pfn_cuStreamDestroy_v2   cuStreamDestroy_ = nullptr;
    pfn_cuStreamSynchronize  cuStreamSynchronize_ = nullptr;
    pfn_cuMemAlloc_v2        cuMemAlloc_ = nullptr;
    pfn_cuMemFree_v2         cuMemFree_ = nullptr;
    pfn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_ = nullptr;
    pfn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_ = nullptr;
    pfn_cuModuleLoadData     cuModuleLoadData_ = nullptr;
    pfn_cuModuleUnload       cuModuleUnload_ = nullptr;
    pfn_cuModuleGetFunction  cuModuleGetFunction_ = nullptr;
    pfn_cuLaunchKernel       cuLaunchKernel_ = nullptr;

    pfn_nvrtcCreateProgram   nvrtcCreateProgram_ = nullptr;
    pfn_nvrtcCompileProgram  nvrtcCompileProgram_ = nullptr;
    pfn_nvrtcGetPTXSize      nvrtcGetPTXSize_ = nullptr;
    pfn_nvrtcGetPTX          nvrtcGetPTX_ = nullptr;
    pfn_nvrtcDestroyProgram  nvrtcDestroyProgram_ = nullptr;
};

} // namespace

std::unique_ptr<IComputeBackend> create_cuda_backend() {
    return std::make_unique<CudaBackend>();
}

} // namespace drex::hal

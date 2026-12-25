#include "drex/hal/backend.hpp"
#include "drex/hal/f16_sums.hpp"
#include "cuda_fast_kernels.hpp"
#include "cuda_few_rows_kernels.hpp"
#include "cuda_tuning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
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
using CUgraph     = struct CUgraph_st*;
using CUgraphExec = struct CUgraphExec_st*;
using CUevent     = struct CUevent_st*;
using CUdeviceptr = std::uint64_t;

inline constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
inline constexpr int CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9;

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
using pfn_cuMemHostAlloc          = CUresult (DREX_CU_API*)(void**, std::size_t, unsigned int);
using pfn_cuMemFreeHost           = CUresult (DREX_CU_API*)(void*);
using pfn_cuDeviceCanAccessPeer   = CUresult (DREX_CU_API*)(int*, CUdevice, CUdevice);
using pfn_cuCtxEnablePeerAccess   = CUresult (DREX_CU_API*)(CUcontext, unsigned int);
using pfn_cuMemcpyPeerAsync       = CUresult (DREX_CU_API*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, std::size_t, CUstream);
using pfn_cuMemGetInfo_v2         = CUresult (DREX_CU_API*)(std::size_t*, std::size_t*);
using pfn_cuMemcpyHtoDAsync_v2    = CUresult (DREX_CU_API*)(CUdeviceptr, const void*, std::size_t, CUstream);
using pfn_cuMemcpyDtoHAsync_v2    = CUresult (DREX_CU_API*)(void*, CUdeviceptr, std::size_t, CUstream);
using pfn_cuMemcpyDtoDAsync_v2    = CUresult (DREX_CU_API*)(CUdeviceptr, CUdeviceptr, std::size_t, CUstream);
using pfn_cuModuleLoadData        = CUresult (DREX_CU_API*)(CUmodule*, const void*);
using pfn_cuModuleUnload          = CUresult (DREX_CU_API*)(CUmodule);
using pfn_cuModuleGetFunction     = CUresult (DREX_CU_API*)(CUfunction*, CUmodule, const char*);
using pfn_cuLaunchKernel          = CUresult (DREX_CU_API*)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                            unsigned int, unsigned int, unsigned int,
                                                            unsigned int, CUstream, void**, void**);
using pfn_cuStreamBeginCapture_v2 = CUresult (DREX_CU_API*)(CUstream, unsigned int);
using pfn_cuStreamEndCapture      = CUresult (DREX_CU_API*)(CUstream, CUgraph*);
using pfn_cuGraphInstantiateFlags = CUresult (DREX_CU_API*)(CUgraphExec*, CUgraph, unsigned long long);
using pfn_cuGraphInstantiate_v2   = CUresult (DREX_CU_API*)(CUgraphExec*, CUgraph, void*, char*, std::size_t);
using pfn_cuGraphLaunch           = CUresult (DREX_CU_API*)(CUgraphExec, CUstream);
using pfn_cuGraphExecDestroy      = CUresult (DREX_CU_API*)(CUgraphExec);
using pfn_cuGraphDestroy          = CUresult (DREX_CU_API*)(CUgraph);
using pfn_cuEventCreate           = CUresult (DREX_CU_API*)(CUevent*, unsigned int);
using pfn_cuEventDestroy_v2       = CUresult (DREX_CU_API*)(CUevent);
using pfn_cuEventRecord           = CUresult (DREX_CU_API*)(CUevent, CUstream);
using pfn_cuEventSynchronize      = CUresult (DREX_CU_API*)(CUevent);
using pfn_cuEventElapsedTime      = CUresult (DREX_CU_API*)(float*, CUevent, CUevent);
using pfn_cuFuncSetAttribute      = CUresult (DREX_CU_API*)(CUfunction, int, int);

using pfn_nvrtcCreateProgram  = nvrtcResult (*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
using pfn_nvrtcCompileProgram = nvrtcResult (*)(nvrtcProgram, int, const char* const*);
using pfn_nvrtcGetPTXSize     = nvrtcResult (*)(nvrtcProgram, std::size_t*);
using pfn_nvrtcGetPTX         = nvrtcResult (*)(nvrtcProgram, char*);
using pfn_nvrtcDestroyProgram = nvrtcResult (*)(nvrtcProgram*);

using cublasHandle_t = void*;
using cublasStatus_t = int;
inline constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS         = 0;
inline constexpr int CUBLAS_OP_N                            = 0;
inline constexpr int CUBLAS_OP_T                            = 1;
inline constexpr int DREX_CUDA_R_32F                        = 0;
inline constexpr int DREX_CUDA_R_16F                        = 2;
inline constexpr int DREX_CUDA_R_16BF                       = 14;
inline constexpr int CUBLAS_COMPUTE_16F                     = 64;
inline constexpr int CUBLAS_COMPUTE_32F                     = 68;
inline constexpr int CUBLAS_GEMM_DEFAULT_TENSOR_OP          = cuda_tuning::default_tensor_op;
inline constexpr int CUBLAS_GEMM_ALGO0_TENSOR_OP            = 100;
inline constexpr int CUBLAS_GEMM_ALGO15_TENSOR_OP           = 115;
inline constexpr int CUBLAS_TENSOR_OP_MATH                  = 1;

using cublasLtHandle_t           = void*;
using cublasLtMatmulDesc_t       = void*;
using cublasLtMatrixLayout_t     = void*;
using cublasLtMatmulPreference_t = void*;
struct alignas(8) DrexCublasLtAlgo {
    std::uint64_t data[8] = {};
};
struct alignas(8) DrexCublasLtHeuristicResult {
    DrexCublasLtAlgo algo{};
    std::size_t      workspaceSize = 0;
    cublasStatus_t   state = 0;
    float            wavesCount = 0.0f;
    int              reserved[4] = {};
};
static_assert(sizeof(DrexCublasLtAlgo) == 64);
static_assert(sizeof(DrexCublasLtHeuristicResult) == 96);
inline constexpr int DREX_CUBLASLT_MATMUL_DESC_TRANSA            = 3;
inline constexpr int DREX_CUBLASLT_MATMUL_DESC_TRANSB            = 4;
inline constexpr int DREX_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE     = 1;

using pfn_cublasCreate_v2   = cublasStatus_t (DREX_CU_API*)(cublasHandle_t*);
using pfn_cublasDestroy_v2  = cublasStatus_t (DREX_CU_API*)(cublasHandle_t);
using pfn_cublasSetStream_v2 = cublasStatus_t (DREX_CU_API*)(cublasHandle_t, CUstream);
using pfn_cublasSetMathMode = cublasStatus_t (DREX_CU_API*)(cublasHandle_t, int);
using pfn_cublasGemmEx      = cublasStatus_t (DREX_CU_API*)(
    cublasHandle_t, int transa, int transb, int m, int n, int k,
    const void* alpha, const void* A, int Atype, int lda,
    const void* B, int Btype, int ldb,
    const void* beta, void* C, int Ctype, int ldc,
    int computeType, int algo);

using pfn_cublasLtCreate                    = cublasStatus_t (DREX_CU_API*)(cublasLtHandle_t*);
using pfn_cublasLtDestroy                   = cublasStatus_t (DREX_CU_API*)(cublasLtHandle_t);
using pfn_cublasLtMatmulDescCreate          = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulDesc_t*, int computeType, int scaleType);
using pfn_cublasLtMatmulDescDestroy         = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulDesc_t);
using pfn_cublasLtMatmulDescSetAttribute    = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulDesc_t, int attr, const void* buf, std::size_t sizeInBytes);
using pfn_cublasLtMatrixLayoutCreate        = cublasStatus_t (DREX_CU_API*)(cublasLtMatrixLayout_t*, int type, std::uint64_t rows, std::uint64_t cols, std::int64_t ld);
using pfn_cublasLtMatrixLayoutDestroy       = cublasStatus_t (DREX_CU_API*)(cublasLtMatrixLayout_t);
using pfn_cublasLtMatmulPreferenceCreate    = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulPreference_t*);
using pfn_cublasLtMatmulPreferenceDestroy   = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulPreference_t);
using pfn_cublasLtMatmulPreferenceSetAttr   = cublasStatus_t (DREX_CU_API*)(cublasLtMatmulPreference_t, int attr, const void* buf, std::size_t sizeInBytes);
using pfn_cublasLtMatmulAlgoGetHeuristic    = cublasStatus_t (DREX_CU_API*)(
    cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t,
    int requestedAlgoCount, DrexCublasLtHeuristicResult* heuristicResultsArray, int* returnAlgoCount);
using pfn_cublasLtMatmul                    = cublasStatus_t (DREX_CU_API*)(
    cublasLtHandle_t, cublasLtMatmulDesc_t,
    const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc,
    const void* B, cublasLtMatrixLayout_t Bdesc,
    const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc,
    void* D, cublasLtMatrixLayout_t Ddesc,
    const DrexCublasLtAlgo* algo, void* workspace, std::size_t workspaceSizeInBytes, CUstream stream);

static const char* kCudaKernelsSrc1 = R"CU(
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
#if __CUDA_ARCH__ >= 530
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#else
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
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void unpack_q4k_sm(
    const unsigned char* sc, int idx, unsigned char& s_out, unsigned char& m_out)
{
    if (idx < 4) {
        s_out = sc[idx] & 63u;
        m_out = sc[idx + 4] & 63u;
    } else {
        s_out = (unsigned char)((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
        m_out = (unsigned char)((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4));
    }
}

__global__ void drex_nop(unsigned char* dummy) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dummy) dummy[0] = 1;
}

__global__ void drex_bw_stream(const float4* __restrict__ src, float4* __restrict__ dst, unsigned int n4) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

// Warp-per-row BF16 GEMV/GEMM (4 warps/block = 128 threads, grid=((N_slice+3)/4, M))
__global__ void drex_gemm_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m    = blockIdx.y;
    if (n >= N_slice || m >= M) return;

    const unsigned short* x_row = X + (unsigned long long)m * K;
    const unsigned short* w_row = W + (unsigned long long)n * K;
    float acc = 0.0f;
    for (unsigned int k = lane; k < K; k += 32u) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) acc += bias[row_begin + n];
        Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc);
    }
}

// 16x16 shared-memory tiled BF16 GEMM (used when M >= 8)
__global__ void drex_gemm_bf16_tiled(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ float Xs[16][17];
    __shared__ float Ws[16][17];

    unsigned int tx = threadIdx.x; // 0..15 (along N)
    unsigned int ty = threadIdx.y; // 0..15 (along M)
    unsigned int n  = blockIdx.x * 16u + tx;
    unsigned int m  = blockIdx.y * 16u + ty;

    float acc = 0.0f;
    for (unsigned int k0 = 0u; k0 < K; k0 += 16u) {
        unsigned int xk = k0 + tx;
        unsigned int wk = k0 + ty;
        Xs[ty][tx] = (m < M && xk < K) ? bf16_to_f32(X[(unsigned long long)m * K + xk]) : 0.0f;
        Ws[ty][tx] = (n < N_slice && wk < K) ? bf16_to_f32(W[(unsigned long long)n * K + wk]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(Xs[ty][kk], Ws[kk][tx], acc);
        }
        __syncthreads();
    }
    if (m < M && n < N_slice) {
        if (has_bias) acc += bias[row_begin + n];
        Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc);
    }
}

__global__ void drex_gemm_q8_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q8,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = (K + 31u) / 32u;
    const unsigned char* w_row = W_q8 + (unsigned long long)n * nb * 34ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_cnt == 4u) {
        const unsigned short* x0 = X + (unsigned long long)m0 * K;
        const unsigned short* x1 = x0 + K;
        const unsigned short* x2 = x1 + K;
        const unsigned short* x3 = x2 + K;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 34ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            const signed char* qs = (const signed char*)(blk + 2);
            unsigned int base = b * 32u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            unsigned int lim = (K - base < 32u) ? (K - base) : 32u;
            for (unsigned int j = 0; j < lim; ++j) {
                float w = (float)qs[j];
                s0 = fmaf(bf16_to_f32(x0[base + j]), w, s0);
                s1 = fmaf(bf16_to_f32(x1[base + j]), w, s1);
                s2 = fmaf(bf16_to_f32(x2[base + j]), w, s2);
                s3 = fmaf(bf16_to_f32(x3[base + j]), w, s3);
            }
            acc[0] = fmaf(scale, s0, acc[0]);
            acc[1] = fmaf(scale, s1, acc[1]);
            acc[2] = fmaf(scale, s2, acc[2]);
            acc[3] = fmaf(scale, s3, acc[3]);
        }
    } else {
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 34ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            const signed char* qs = (const signed char*)(blk + 2);
            unsigned int base = b * 32u;
            float sub[3] = {0.0f, 0.0f, 0.0f};
            unsigned int lim = (K - base < 32u) ? (K - base) : 32u;
            for (unsigned int j = 0; j < lim; ++j) {
                float w = (float)qs[j];
                for (unsigned int r = 0u; r < m_cnt; ++r) {
                    sub[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + base + j]), w, sub[r]);
                }
            }
            for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(scale, sub[r], acc[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_gemm_q4_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = (K + 31u) / 32u;
    const unsigned char* w_row = W_q4 + (unsigned long long)n * nb * 18ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_cnt == 4u) {
        const unsigned short* x0 = X + (unsigned long long)m0 * K;
        const unsigned short* x1 = x0 + K;
        const unsigned short* x2 = x1 + K;
        const unsigned short* x3 = x2 + K;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 18ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            const unsigned char* qs = blk + 2;
            unsigned int base = b * 32u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (unsigned int j = 0; j < 16u; ++j) {
                unsigned char byte_v = qs[j];
                float q0 = (float)((int)(byte_v & 0x0Fu) - 8);
                float q1 = (float)((int)(byte_v >> 4) - 8);
                if (base + j < K) {
                    s0 = fmaf(bf16_to_f32(x0[base + j]), q0, s0);
                    s1 = fmaf(bf16_to_f32(x1[base + j]), q0, s1);
                    s2 = fmaf(bf16_to_f32(x2[base + j]), q0, s2);
                    s3 = fmaf(bf16_to_f32(x3[base + j]), q0, s3);
                }
                if (base + j + 16u < K) {
                    s0 = fmaf(bf16_to_f32(x0[base + j + 16u]), q1, s0);
                    s1 = fmaf(bf16_to_f32(x1[base + j + 16u]), q1, s1);
                    s2 = fmaf(bf16_to_f32(x2[base + j + 16u]), q1, s2);
                    s3 = fmaf(bf16_to_f32(x3[base + j + 16u]), q1, s3);
                }
            }
            acc[0] = fmaf(scale, s0, acc[0]);
            acc[1] = fmaf(scale, s1, acc[1]);
            acc[2] = fmaf(scale, s2, acc[2]);
            acc[3] = fmaf(scale, s3, acc[3]);
        }
    } else {
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 18ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            const unsigned char* qs = blk + 2;
            unsigned int base = b * 32u;
            float sub[3] = {0.0f, 0.0f, 0.0f};
            for (unsigned int j = 0; j < 16u; ++j) {
                unsigned char byte_v = qs[j];
                float q0 = (float)((int)(byte_v & 0x0Fu) - 8);
                float q1 = (float)((int)(byte_v >> 4) - 8);
                if (base + j < K) {
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        sub[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + base + j]), q0, sub[r]);
                    }
                }
                if (base + j + 16u < K) {
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        sub[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + base + j + 16u]), q1, sub[r]);
                    }
                }
            }
            for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(scale, sub[r], acc[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}
)CU";

static const char* kCudaKernelsSrc2 = R"CU(
__global__ void drex_gemm_q5_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = (K + 31u) / 32u;
    const unsigned char* w_row = W_q5 + (unsigned long long)n * nb * 22ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_cnt == 4u) {
        const unsigned short* x0 = X + (unsigned long long)m0 * K;
        const unsigned short* x1 = x0 + K;
        const unsigned short* x2 = x1 + K;
        const unsigned short* x3 = x2 + K;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 22ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            unsigned int qh = (unsigned int)blk[2]
                            | ((unsigned int)blk[3] << 8)
                            | ((unsigned int)blk[4] << 16)
                            | ((unsigned int)blk[5] << 24);
            const unsigned char* qs = blk + 6;
            unsigned int base = b * 32u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (unsigned int j = 0; j < 16u; ++j) {
                unsigned char bv = qs[j];
                int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                int xh1 = (int)((qh >> (j + 12u)) & 0x10u);
                float q0 = (float)(((int)(bv & 0x0Fu) | xh0) - 16);
                float q1 = (float)(((int)(bv >> 4)    | xh1) - 16);
                if (base + j < K) {
                    s0 = fmaf(bf16_to_f32(x0[base + j]), q0, s0);
                    s1 = fmaf(bf16_to_f32(x1[base + j]), q0, s1);
                    s2 = fmaf(bf16_to_f32(x2[base + j]), q0, s2);
                    s3 = fmaf(bf16_to_f32(x3[base + j]), q0, s3);
                }
                if (base + j + 16u < K) {
                    s0 = fmaf(bf16_to_f32(x0[base + j + 16u]), q1, s0);
                    s1 = fmaf(bf16_to_f32(x1[base + j + 16u]), q1, s1);
                    s2 = fmaf(bf16_to_f32(x2[base + j + 16u]), q1, s2);
                    s3 = fmaf(bf16_to_f32(x3[base + j + 16u]), q1, s3);
                }
            }
            acc[0] = fmaf(scale, s0, acc[0]);
            acc[1] = fmaf(scale, s1, acc[1]);
            acc[2] = fmaf(scale, s2, acc[2]);
            acc[3] = fmaf(scale, s3, acc[3]);
        }
    } else {
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* blk = w_row + (unsigned long long)b * 22ull;
            unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            float scale = fp16_to_f32(d_bits);
            unsigned int qh = (unsigned int)blk[2]
                            | ((unsigned int)blk[3] << 8)
                            | ((unsigned int)blk[4] << 16)
                            | ((unsigned int)blk[5] << 24);
            const unsigned char* qs = blk + 6;
            unsigned int base = b * 32u;
            float sub[3] = {0.0f, 0.0f, 0.0f};
            for (unsigned int j = 0; j < 16u; ++j) {
                unsigned char bv = qs[j];
                int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                int xh1 = (int)((qh >> (j + 12u)) & 0x10u);
                float q0 = (float)(((int)(bv & 0x0Fu) | xh0) - 16);
                float q1 = (float)(((int)(bv >> 4)    | xh1) - 16);
                if (base + j < K) {
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        sub[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + base + j]), q0, sub[r]);
                    }
                }
                if (base + j + 16u < K) {
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        sub[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + base + j + 16u]), q1, sub[r]);
                    }
                }
            }
            for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(scale, sub[r], acc[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_gemm_q4_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K / 256u;
    const unsigned char* w_row = W_q4k + (unsigned long long)n * nb * 144ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_cnt == 4u) {
        const unsigned short* x0 = X + (unsigned long long)m0 * K;
        const unsigned short* x1 = x0 + K;
        const unsigned short* x2 = x1 + K;
        const unsigned short* x3 = x2 + K;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 144ull;
            float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            const unsigned char* sc = bp + 4;
            const unsigned char* qs = bp + 16;
            const unsigned int boff = b * 256u;
            int is = 0;
            for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                unsigned char sc1, m1, sc2, m2;
                unpack_q4k_sm(sc, is + 0, sc1, m1);
                unpack_q4k_sm(sc, is + 1, sc2, m2);
                float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                float sq1_0 = 0.0f, sx1_0 = 0.0f, sq2_0 = 0.0f, sx2_0 = 0.0f;
                float sq1_1 = 0.0f, sx1_1 = 0.0f, sq2_1 = 0.0f, sx2_1 = 0.0f;
                float sq1_2 = 0.0f, sx1_2 = 0.0f, sq2_2 = 0.0f, sx2_2 = 0.0f;
                float sq1_3 = 0.0f, sx1_3 = 0.0f, sq2_3 = 0.0f, sx2_3 = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    float w1 = (float)(qs[l] & 0x0Fu);
                    float w2 = (float)(qs[l] >> 4);
                    unsigned int idx1 = boff + (unsigned int)(j + l);
                    unsigned int idx2 = idx1 + 32u;
                    float vx1_0 = bf16_to_f32(x0[idx1]), vx2_0 = bf16_to_f32(x0[idx2]);
                    float vx1_1 = bf16_to_f32(x1[idx1]), vx2_1 = bf16_to_f32(x1[idx2]);
                    float vx1_2 = bf16_to_f32(x2[idx1]), vx2_2 = bf16_to_f32(x2[idx2]);
                    float vx1_3 = bf16_to_f32(x3[idx1]), vx2_3 = bf16_to_f32(x3[idx2]);
                    sq1_0 = fmaf(vx1_0, w1, sq1_0); sx1_0 += vx1_0; sq2_0 = fmaf(vx2_0, w2, sq2_0); sx2_0 += vx2_0;
                    sq1_1 = fmaf(vx1_1, w1, sq1_1); sx1_1 += vx1_1; sq2_1 = fmaf(vx2_1, w2, sq2_1); sx2_1 += vx2_1;
                    sq1_2 = fmaf(vx1_2, w1, sq1_2); sx1_2 += vx1_2; sq2_2 = fmaf(vx2_2, w2, sq2_2); sx2_2 += vx2_2;
                    sq1_3 = fmaf(vx1_3, w1, sq1_3); sx1_3 += vx1_3; sq2_3 = fmaf(vx2_3, w2, sq2_3); sx2_3 += vx2_3;
                }
                acc[0] += d1 * sq1_0 - min1 * sx1_0 + d2 * sq2_0 - min2 * sx2_0;
                acc[1] += d1 * sq1_1 - min1 * sx1_1 + d2 * sq2_1 - min2 * sx2_1;
                acc[2] += d1 * sq1_2 - min1 * sx1_2 + d2 * sq2_2 - min2 * sx2_2;
                acc[3] += d1 * sq1_3 - min1 * sx1_3 + d2 * sq2_3 - min2 * sx2_3;
            }
        }
    } else {
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 144ull;
            float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            const unsigned char* sc = bp + 4;
            const unsigned char* qs = bp + 16;
            const unsigned int boff = b * 256u;
            int is = 0;
            for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                unsigned char sc1, m1, sc2, m2;
                unpack_q4k_sm(sc, is + 0, sc1, m1);
                unpack_q4k_sm(sc, is + 1, sc2, m2);
                float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                float s_q1[3] = {0.0f, 0.0f, 0.0f}, s_x1[3] = {0.0f, 0.0f, 0.0f};
                float s_q2[3] = {0.0f, 0.0f, 0.0f}, s_x2[3] = {0.0f, 0.0f, 0.0f};
                for (int l = 0; l < 32; ++l) {
                    float w1 = (float)(qs[l] & 0x0Fu);
                    float w2 = (float)(qs[l] >> 4);
                    unsigned int idx1 = boff + (unsigned int)(j + l);
                    unsigned int idx2 = idx1 + 32u;
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        const unsigned short* xr = X + (unsigned long long)(m0 + r) * K;
                        float x1v = bf16_to_f32(xr[idx1]);
                        float x2v = bf16_to_f32(xr[idx2]);
                        s_q1[r] = fmaf(x1v, w1, s_q1[r]);
                        s_x1[r] += x1v;
                        s_q2[r] = fmaf(x2v, w2, s_q2[r]);
                        s_x2[r] += x2v;
                    }
                }
                for (unsigned int r = 0u; r < m_cnt; ++r) {
                    acc[r] += d1 * s_q1[r] - min1 * s_x1[r] + d2 * s_q2[r] - min2 * s_x2[r];
                }
            }
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}
)CU";

static const char* kCudaKernelsSrc3 = R"CU(
__global__ void drex_gemm_q6_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q6k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K / 256u;
    const unsigned char* w_row = W_q6k + (unsigned long long)n * nb * 210ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m_cnt == 4u) {
        const unsigned short* x0 = X + (unsigned long long)m0 * K;
        const unsigned short* x1 = x0 + K;
        const unsigned short* x2 = x1 + K;
        const unsigned short* x3 = x2 + K;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 210ull;
            const unsigned char* ql = bp;
            const unsigned char* qh = bp + 128;
            const signed char*   sc = (const signed char*)(bp + 192);
            float d = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
            const unsigned int boff = b * 256u;
            float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f, blk3 = 0.0f;
            for (int half = 0; half < 256; half += 128, ql += 64, qh += 32, sc += 8) {
                unsigned int hbase = boff + (unsigned int)half;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    float w1 = (float)(sc[is + 0] * q1);
                    float w2 = (float)(sc[is + 2] * q2);
                    float w3 = (float)(sc[is + 4] * q3);
                    float w4 = (float)(sc[is + 6] * q4);
                    unsigned int i0 = hbase + (unsigned int)l;
                    blk0 = fmaf(bf16_to_f32(x0[i0]), w1, blk0);
                    blk0 = fmaf(bf16_to_f32(x0[i0 + 32u]), w2, blk0);
                    blk0 = fmaf(bf16_to_f32(x0[i0 + 64u]), w3, blk0);
                    blk0 = fmaf(bf16_to_f32(x0[i0 + 96u]), w4, blk0);
                    blk1 = fmaf(bf16_to_f32(x1[i0]), w1, blk1);
                    blk1 = fmaf(bf16_to_f32(x1[i0 + 32u]), w2, blk1);
                    blk1 = fmaf(bf16_to_f32(x1[i0 + 64u]), w3, blk1);
                    blk1 = fmaf(bf16_to_f32(x1[i0 + 96u]), w4, blk1);
                    blk2 = fmaf(bf16_to_f32(x2[i0]), w1, blk2);
                    blk2 = fmaf(bf16_to_f32(x2[i0 + 32u]), w2, blk2);
                    blk2 = fmaf(bf16_to_f32(x2[i0 + 64u]), w3, blk2);
                    blk2 = fmaf(bf16_to_f32(x2[i0 + 96u]), w4, blk2);
                    blk3 = fmaf(bf16_to_f32(x3[i0]), w1, blk3);
                    blk3 = fmaf(bf16_to_f32(x3[i0 + 32u]), w2, blk3);
                    blk3 = fmaf(bf16_to_f32(x3[i0 + 64u]), w3, blk3);
                    blk3 = fmaf(bf16_to_f32(x3[i0 + 96u]), w4, blk3);
                }
            }
            acc[0] = fmaf(d, blk0, acc[0]);
            acc[1] = fmaf(d, blk1, acc[1]);
            acc[2] = fmaf(d, blk2, acc[2]);
            acc[3] = fmaf(d, blk3, acc[3]);
        }
    } else {
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 210ull;
            const unsigned char* ql = bp;
            const unsigned char* qh = bp + 128;
            const signed char*   sc = (const signed char*)(bp + 192);
            float d = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
            const unsigned int boff = b * 256u;
            float blk_acc[3] = {0.0f, 0.0f, 0.0f};
            for (int half = 0; half < 256; half += 128, ql += 64, qh += 32, sc += 8) {
                unsigned int hbase = boff + (unsigned int)half;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    float w1 = (float)(sc[is + 0] * q1);
                    float w2 = (float)(sc[is + 2] * q2);
                    float w3 = (float)(sc[is + 4] * q3);
                    float w4 = (float)(sc[is + 6] * q4);
                    unsigned int i0 = hbase + (unsigned int)l;
                    for (unsigned int r = 0u; r < m_cnt; ++r) {
                        const unsigned short* xr = X + (unsigned long long)(m0 + r) * K;
                        blk_acc[r] = fmaf(bf16_to_f32(xr[i0]), w1, blk_acc[r]);
                        blk_acc[r] = fmaf(bf16_to_f32(xr[i0 + 32u]), w2, blk_acc[r]);
                        blk_acc[r] = fmaf(bf16_to_f32(xr[i0 + 64u]), w3, blk_acc[r]);
                        blk_acc[r] = fmaf(bf16_to_f32(xr[i0 + 96u]), w4, blk_acc[r]);
                    }
                }
            }
            for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(d, blk_acc[r], acc[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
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
)CU";

static const char* kCudaDp4aKernelsSrc1 = R"CU(
__device__ __forceinline__ int drex_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    s += (int)((signed char)(a))       * (int)((signed char)(b));
    s += (int)((signed char)(a >> 8))  * (int)((signed char)(b >> 8));
    s += (int)((signed char)(a >> 16)) * (int)((signed char)(b >> 16));
    s += (int)((signed char)(a >> 24)) * (int)((signed char)(b >> 24));
    return s;
#endif
}

__device__ __forceinline__ int read_s32_u8(const unsigned char* p) {
    unsigned int v = (unsigned int)p[0]
                   | ((unsigned int)p[1] << 8)
                   | ((unsigned int)p[2] << 16)
                   | ((unsigned int)p[3] << 24);
    return (int)v;
}

__device__ __forceinline__ int read_s32_u16(const unsigned char* p) {
    const unsigned short* q = (const unsigned short*)p;
    return (int)(((unsigned int)q[1] << 16) | (unsigned int)q[0]);
}

__device__ __forceinline__ unsigned int drex_q5_spread4(unsigned int nib) {
    return (nib * 0x02040810u) & 0x10101010u;
}

__device__ __forceinline__ unsigned int pack_bf162(unsigned short lo, unsigned short hi) {
    return ((unsigned int)hi << 16) | (unsigned int)lo;
}

__device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
    unsigned int addr;
    asm("{ .reg .u64 s64; cvta.to.shared.u64 s64, %1; cvt.u32.u64 %0, s64; }" : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(smem_ptr)), "l"(gmem_ptr));
#else
    const unsigned int* src = (const unsigned int*)gmem_ptr;
    unsigned int* dst       = (unsigned int*)smem_ptr;
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" :::);
#endif
}

__device__ __forceinline__ void cp_async_wait_0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" :::);
#endif
}

// Quantize BF16 activations X[M, K] into 40-byte Q8_1 blocks (d, d_sum, qs[32])
__global__ void drex_quantize_x_q8_1(
    const unsigned short* __restrict__ X,
    unsigned char* __restrict__ X_q8,
    unsigned int M, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int nb   = K >> 5;
    unsigned int b    = blockIdx.x * 4u + warp;
    unsigned int m    = blockIdx.y;
    if (b >= nb || m >= M) return;

    float xv = bf16_to_f32(X[(unsigned long long)m * K + b * 32u + lane]);
    float amax = fabsf(xv);
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        amax = fmaxf(amax, other);
    }
    float d     = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q       = __float2int_rn(xv * inv_d);
    if (q < -127) q = -127;
    if (q >  127) q =  127;
    int isum = q;
    for (int off = 16; off > 0; off >>= 1) {
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, off);
    }
    unsigned char* dst = X_q8 + ((unsigned long long)m * nb + b) * 40ull;
    ((signed char*)(dst + 8))[lane] = (signed char)q;
    if (lane == 0u) {
        ((float*)dst)[0] = d;
        ((float*)dst)[1] = d * (float)isum;
    }
}

__global__ void drex_gemv_q8_0_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q8,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = blockIdx.x * 8u + warp * 2u;
    unsigned int n1   = n0 + 1u;
    unsigned int m0   = blockIdx.y * 4u;
    if (n0 >= N_slice || m0 >= M) return;

    const bool has_n1       = (n1 < N_slice);
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K >> 5;
    const unsigned long long row_bytes = (unsigned long long)nb * 34ull;
    const unsigned char* w_row0 = W_q8 + (unsigned long long)n0 * row_bytes;
    const unsigned char* w_row1 = has_n1 ? (w_row0 + row_bytes) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* blk0 = w_row0 + (unsigned long long)b * 34ull;
        float dw0 = fp16_to_f32((unsigned short)blk0[0] | ((unsigned short)blk0[1] << 8));
        int wv0[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) wv0[k] = read_s32_u16(blk0 + 2 + k * 4);

        float dw1 = 0.0f;
        int wv1[8];
        if (has_n1) {
            const unsigned char* blk1 = w_row1 + (unsigned long long)b * 34ull;
            dw1 = fp16_to_f32((unsigned short)blk1[0] | ((unsigned short)blk1[1] << 8));
            #pragma unroll
            for (int k = 0; k < 8; ++k) wv1[k] = read_s32_u16(blk1 + 2 + k * 4);
        }

        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb + b) * 40ull;
            float dx = ((const float*)xb)[0];
            const int* xp = (const int*)(xb + 8);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int xv = xp[k];
                dp0 = drex_dp4a(wv0[k], xv, dp0);
                if (has_n1) dp1 = drex_dp4a(wv1[k], xv, dp1);
            }
            acc0[r] = fmaf(dw0 * dx, (float)dp0, acc0[r]);
            if (has_n1) acc1[r] = fmaf(dw1 * dx, (float)dp1, acc1[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float s0 = warp_reduce_sum(acc0[r]);
        float s1 = has_n1 ? warp_reduce_sum(acc1[r]) : 0.0f;
        if (lane == 0u) {
            if (has_bias) s0 += bias[row_begin + n0];
            Y[(unsigned long long)(m0 + r) * N_slice + n0] = f32_to_bf16(s0);
            if (has_n1) {
                if (has_bias) s1 += bias[row_begin + n1];
                Y[(unsigned long long)(m0 + r) * N_slice + n1] = f32_to_bf16(s1);
            }
        }
    }
}

__global__ void drex_gemv_q4_0_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = blockIdx.x * 8u + warp * 2u;
    unsigned int n1   = n0 + 1u;
    unsigned int m0   = blockIdx.y * 4u;
    if (n0 >= N_slice || m0 >= M) return;

    const bool has_n1        = (n1 < N_slice);
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K >> 5;
    const unsigned long long row_bytes = (unsigned long long)nb * 18ull;
    const unsigned char* w_row0 = W_q4 + (unsigned long long)n0 * row_bytes;
    const unsigned char* w_row1 = has_n1 ? (w_row0 + row_bytes) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* blk0 = w_row0 + (unsigned long long)b * 18ull;
        float dw0 = fp16_to_f32((unsigned short)blk0[0] | ((unsigned short)blk0[1] << 8));
        int w_lo0[4], w_hi0[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int v = (unsigned int)read_s32_u16(blk0 + 2 + k * 4);
            w_lo0[k] = (int)(v & 0x0F0F0F0Fu);
            w_hi0[k] = (int)((v >> 4) & 0x0F0F0F0Fu);
        }

        float dw1 = 0.0f;
        int w_lo1[4], w_hi1[4];
        if (has_n1) {
            const unsigned char* blk1 = w_row1 + (unsigned long long)b * 18ull;
            dw1 = fp16_to_f32((unsigned short)blk1[0] | ((unsigned short)blk1[1] << 8));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned int v = (unsigned int)read_s32_u16(blk1 + 2 + k * 4);
                w_lo1[k] = (int)(v & 0x0F0F0F0Fu);
                w_hi1[k] = (int)((v >> 4) & 0x0F0F0F0Fu);
            }
        }

        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb + b) * 40ull;
            float dx   = ((const float*)xb)[0];
            float dsum = ((const float*)xb)[1];
            const int* xp = (const int*)(xb + 8);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int xlo = xp[k], xhi = xp[k + 4];
                dp0 = drex_dp4a(w_lo0[k], xlo, dp0);
                dp0 = drex_dp4a(w_hi0[k], xhi, dp0);
                if (has_n1) {
                    dp1 = drex_dp4a(w_lo1[k], xlo, dp1);
                    dp1 = drex_dp4a(w_hi1[k], xhi, dp1);
                }
            }
            acc0[r] = fmaf(dw0, fmaf(dx, (float)dp0, -8.0f * dsum), acc0[r]);
            if (has_n1) acc1[r] = fmaf(dw1, fmaf(dx, (float)dp1, -8.0f * dsum), acc1[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float s0 = warp_reduce_sum(acc0[r]);
        float s1 = has_n1 ? warp_reduce_sum(acc1[r]) : 0.0f;
        if (lane == 0u) {
            if (has_bias) s0 += bias[row_begin + n0];
            Y[(unsigned long long)(m0 + r) * N_slice + n0] = f32_to_bf16(s0);
            if (has_n1) {
                if (has_bias) s1 += bias[row_begin + n1];
                Y[(unsigned long long)(m0 + r) * N_slice + n1] = f32_to_bf16(s1);
            }
        }
    }
}
)CU";

static const char* kCudaDp4aKernelsSrc2 = R"CU(
__global__ void drex_gemv_q5_0_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q5,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = blockIdx.x * 8u + warp * 2u;
    unsigned int n1   = n0 + 1u;
    unsigned int m0   = blockIdx.y * 4u;
    if (n0 >= N_slice || m0 >= M) return;

    const bool has_n1        = (n1 < N_slice);
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K >> 5;
    const unsigned long long row_bytes = (unsigned long long)nb * 22ull;
    const unsigned char* w_row0 = W_q5 + (unsigned long long)n0 * row_bytes;
    const unsigned char* w_row1 = has_n1 ? (w_row0 + row_bytes) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* blk0 = w_row0 + (unsigned long long)b * 22ull;
        float dw0 = fp16_to_f32((unsigned short)blk0[0] | ((unsigned short)blk0[1] << 8));
        unsigned int qh0 = (unsigned int)read_s32_u16(blk0 + 2);
        int w_lo0[4], w_hi0[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int v = (unsigned int)read_s32_u16(blk0 + 6 + k * 4);
            w_lo0[k] = (int)((v & 0x0F0F0F0Fu) | drex_q5_spread4((qh0 >> (k * 4)) & 0xFu));
            w_hi0[k] = (int)(((v >> 4) & 0x0F0F0F0Fu) | drex_q5_spread4((qh0 >> (16 + k * 4)) & 0xFu));
        }

        float dw1 = 0.0f;
        int w_lo1[4], w_hi1[4];
        if (has_n1) {
            const unsigned char* blk1 = w_row1 + (unsigned long long)b * 22ull;
            dw1 = fp16_to_f32((unsigned short)blk1[0] | ((unsigned short)blk1[1] << 8));
            unsigned int qh1 = (unsigned int)read_s32_u16(blk1 + 2);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned int v = (unsigned int)read_s32_u16(blk1 + 6 + k * 4);
                w_lo1[k] = (int)((v & 0x0F0F0F0Fu) | drex_q5_spread4((qh1 >> (k * 4)) & 0xFu));
                w_hi1[k] = (int)(((v >> 4) & 0x0F0F0F0Fu) | drex_q5_spread4((qh1 >> (16 + k * 4)) & 0xFu));
            }
        }

        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb + b) * 40ull;
            float dx   = ((const float*)xb)[0];
            float dsum = ((const float*)xb)[1];
            const int* xp = (const int*)(xb + 8);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int xlo = xp[k], xhi = xp[k + 4];
                dp0 = drex_dp4a(w_lo0[k], xlo, dp0);
                dp0 = drex_dp4a(w_hi0[k], xhi, dp0);
                if (has_n1) {
                    dp1 = drex_dp4a(w_lo1[k], xlo, dp1);
                    dp1 = drex_dp4a(w_hi1[k], xhi, dp1);
                }
            }
            acc0[r] = fmaf(dw0, fmaf(dx, (float)dp0, -16.0f * dsum), acc0[r]);
            if (has_n1) acc1[r] = fmaf(dw1, fmaf(dx, (float)dp1, -16.0f * dsum), acc1[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float s0 = warp_reduce_sum(acc0[r]);
        float s1 = has_n1 ? warp_reduce_sum(acc1[r]) : 0.0f;
        if (lane == 0u) {
            if (has_bias) s0 += bias[row_begin + n0];
            Y[(unsigned long long)(m0 + r) * N_slice + n0] = f32_to_bf16(s0);
            if (has_n1) {
                if (has_bias) s1 += bias[row_begin + n1];
                Y[(unsigned long long)(m0 + r) * N_slice + n1] = f32_to_bf16(s1);
            }
        }
    }
}

// Coalesced 8-lanes-per-superblock Q4_K dp4a GEMV
__global__ void drex_gemv_q4_k_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K / 256u;
    const unsigned int nb32  = K >> 5;
    const unsigned int sub   = lane & 7u;
    const unsigned int chunk = sub >> 1;
    const unsigned int hi    = sub & 1u;
    const unsigned char* w_row = W_q4k + (unsigned long long)n * nb * 144ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 144ull;
        float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        float d_sub   = d * (float)sc_s;
        float min_sub = dmin * (float)m_s;
        const unsigned char* qs = bp + 16 + chunk * 32u;

        int wv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int v = (unsigned int)read_s32_u8(qs + k * 4);
            wv[k] = hi ? (int)((v >> 4) & 0x0F0F0F0Fu) : (int)(v & 0x0F0F0F0Fu);
        }
        const unsigned int xb_idx = b * 8u + sub;
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb32 + xb_idx) * 40ull;
            float dx   = ((const float*)xb)[0];
            float dsum = ((const float*)xb)[1];
            const int* xp = (const int*)(xb + 8);
            int dp = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dp = drex_dp4a(wv[k], xp[k], dp);
            acc[r] += d_sub * dx * (float)dp - min_sub * dsum;
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

// Coalesced 8-lanes-per-superblock Q6_K dp4a GEMV (exact 16-elem scales, signed 6-bit weights [-32..31])
__global__ void drex_gemv_q6_k_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q6k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K / 256u;
    const unsigned int nb32  = K >> 5;
    const unsigned int sub   = lane & 7u;
    const unsigned int half  = sub >> 2;
    const unsigned int qtr   = sub & 3u;
    const unsigned int is_hi = qtr >> 1;
    const unsigned int qh_sh = qtr * 2u;
    const unsigned char* w_row = W_q6k + (unsigned long long)n * nb * 210ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 210ull;
        const unsigned char* ql = bp + half * 64u + (qtr & 1u) * 32u;
        const unsigned char* qh = bp + 128u + half * 32u;
        const signed char*   sc = (const signed char*)(bp + 192u + sub * 2u);
        float d  = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
        float s0 = d * (float)sc[0];
        float s1 = d * (float)sc[1];

        int wv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int pack = 0u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int l = k * 4 + t;
                int qval = (int)(((ql[l] >> (is_hi * 4u)) & 0x0Fu) | (((qh[l] >> qh_sh) & 3u) << 4)) - 32;
                pack |= ((unsigned int)(unsigned char)(signed char)qval) << (t * 8);
            }
            wv[k] = (int)pack;
        }

        const unsigned int xb_idx = b * 8u + sub;
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb32 + xb_idx) * 40ull;
            float dx = ((const float*)xb)[0];
            const int* xp = (const int*)(xb + 8);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dp0 = drex_dp4a(wv[k],     xp[k],     dp0);
                dp1 = drex_dp4a(wv[k + 4], xp[k + 4], dp1);
            }
            acc[r] = fmaf(dx, fmaf(s0, (float)dp0, s1 * (float)dp1), acc[r]);
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}
)CU";

static const char* kCudaTcGemmKernelsSrc1 = R"CU(
__device__ __forceinline__ void drex_tc64_compute(
    float acc[2][4][4],
    unsigned short (*Xs_s)[40],
    unsigned short (*Ws_s)[40],
    unsigned int warp_m,
    unsigned int warp_n,
    unsigned int lane)
{
#if __CUDA_ARCH__ >= 800
    #pragma unroll
    for (unsigned int ks = 0u; ks < 32u; ks += 16u) {
        unsigned int a_frag[2][4];
        #pragma unroll
        for (unsigned int mh = 0u; mh < 2u; ++mh) {
            unsigned int a_r = warp_m + mh * 16u + (lane & 15u);
            unsigned int a_c = ks + ((lane >> 4) * 8u);
            unsigned int addr = smem_u32(&Xs_s[a_r][a_c]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_frag[mh][0]), "=r"(a_frag[mh][1]), "=r"(a_frag[mh][2]), "=r"(a_frag[mh][3])
                : "r"(addr));
        }
        #pragma unroll
        for (unsigned int ng = 0u; ng < 2u; ++ng) {
            unsigned int b_frag[4];
            unsigned int b_r = warp_n + ng * 16u + ((lane >> 4) * 8u) + (lane & 7u);
            unsigned int b_c = ks + (((lane >> 3) & 1u) * 8u);
            unsigned int baddr = smem_u32(&Ws_s[b_r][b_c]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                : "r"(baddr));
            #pragma unroll
            for (unsigned int mh = 0u; mh < 2u; ++mh) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mh][ng * 2u + 0u][0]), "+f"(acc[mh][ng * 2u + 0u][1]),
                      "+f"(acc[mh][ng * 2u + 0u][2]), "+f"(acc[mh][ng * 2u + 0u][3])
                    : "r"(a_frag[mh][0]), "r"(a_frag[mh][1]), "r"(a_frag[mh][2]), "r"(a_frag[mh][3]),
                      "r"(b_frag[0]), "r"(b_frag[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mh][ng * 2u + 1u][0]), "+f"(acc[mh][ng * 2u + 1u][1]),
                      "+f"(acc[mh][ng * 2u + 1u][2]), "+f"(acc[mh][ng * 2u + 1u][3])
                    : "r"(a_frag[mh][0]), "r"(a_frag[mh][1]), "r"(a_frag[mh][2]), "r"(a_frag[mh][3]),
                      "r"(b_frag[2]), "r"(b_frag[3]));
            }
        }
    }
#else
    unsigned int gid   = lane >> 2;
    unsigned int tid_l = lane & 3u;
    for (unsigned int mh = 0u; mh < 2u; ++mh) {
        for (unsigned int nh = 0u; nh < 4u; ++nh) {
            unsigned int c0 = warp_n + nh * 8u + tid_l * 2u;
            unsigned int c1 = c0 + 1u;
            for (unsigned int kk = 0u; kk < 32u; ++kk) {
                float x0 = bf16_to_f32(Xs_s[warp_m + mh * 16u + gid][kk]);
                float x1 = bf16_to_f32(Xs_s[warp_m + mh * 16u + gid + 8u][kk]);
                float w0 = bf16_to_f32(Ws_s[c0][kk]);
                float w1 = bf16_to_f32(Ws_s[c1][kk]);
                acc[mh][nh][0] = fmaf(x0, w0, acc[mh][nh][0]);
                acc[mh][nh][1] = fmaf(x0, w1, acc[mh][nh][1]);
                acc[mh][nh][2] = fmaf(x1, w0, acc[mh][nh][2]);
                acc[mh][nh][3] = fmaf(x1, w1, acc[mh][nh][3]);
            }
        }
    }
#endif
}

__device__ __forceinline__ void drex_tc64_epilogue(
    const float acc[2][4][4],
    unsigned short* __restrict__ Y,
    const float* __restrict__ bias,
    unsigned int M, unsigned int N_slice, unsigned int row_begin, int has_bias,
    unsigned int bm, unsigned int bn, unsigned int warp_m, unsigned int warp_n, unsigned int lane)
{
    unsigned int gid   = lane >> 2;
    unsigned int tid_l = lane & 3u;
    #pragma unroll
    for (unsigned int mh = 0u; mh < 2u; ++mh) {
        unsigned int m0 = bm + warp_m + mh * 16u + gid;
        unsigned int m1 = m0 + 8u;
        #pragma unroll
        for (unsigned int nh = 0u; nh < 4u; ++nh) {
            unsigned int n0 = bn + warp_n + nh * 8u + tid_l * 2u;
            unsigned int n1 = n0 + 1u;
            if (m0 < M && n0 < N_slice) {
                float v = acc[mh][nh][0] + (has_bias ? bias[row_begin + n0] : 0.0f);
                Y[(unsigned long long)m0 * N_slice + n0] = f32_to_bf16(v);
            }
            if (m0 < M && n1 < N_slice) {
                float v = acc[mh][nh][1] + (has_bias ? bias[row_begin + n1] : 0.0f);
                Y[(unsigned long long)m0 * N_slice + n1] = f32_to_bf16(v);
            }
            if (m1 < M && n0 < N_slice) {
                float v = acc[mh][nh][2] + (has_bias ? bias[row_begin + n0] : 0.0f);
                Y[(unsigned long long)m1 * N_slice + n0] = f32_to_bf16(v);
            }
            if (m1 < M && n1 < N_slice) {
                float v = acc[mh][nh][3] + (has_bias ? bias[row_begin + n1] : 0.0f);
                Y[(unsigned long long)m1 * N_slice + n1] = f32_to_bf16(v);
            }
        }
    }
}

__device__ __forceinline__ void drex_tc64_load_bf16_8(
    unsigned short* dst8, const unsigned short* __restrict__ src,
    unsigned int gr, unsigned int limit, unsigned int k0, unsigned int c0, unsigned int K)
{
    if (gr < limit) {
        const unsigned short* p = src + (unsigned long long)gr * K + k0 + c0;
        if ((k0 + c0 + 8u <= K) && ((((unsigned long long)p) & 15ull) == 0ull)) {
            cp_async_16(dst8, p);
        } else {
            #pragma unroll
            for (unsigned int i = 0u; i < 8u; ++i) dst8[i] = (k0 + c0 + i < K) ? p[i] : 0u;
        }
    } else {
        unsigned int* d32 = (unsigned int*)dst8;
        d32[0] = 0u; d32[1] = 0u; d32[2] = 0u; d32[3] = 0u;
    }
}

__device__ __forceinline__ void drex_zero_8(unsigned short* dst8) {
    unsigned int* d32 = (unsigned int*)dst8;
    d32[0] = 0u; d32[1] = 0u; d32[2] = 0u; d32[3] = 0u;
}

__global__ void drex_tc_gemm_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M,       0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M,       0u, c0, K);
        drex_tc64_load_bf16_8(&Ws[0][r0][c0], W, bn + r0, N_slice, 0u, c0, K);
        drex_tc64_load_bf16_8(&Ws[0][r1][c0], W, bn + r1, N_slice, 0u, c0, K);
        cp_async_commit();
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M,       k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M,       k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Ws[nxt][r0][c0], W, bn + r0, N_slice, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Ws[nxt][r1][c0], W, bn + r1, N_slice, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}

__device__ __forceinline__ void drex_tc64_dequant_q8_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q8,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        const unsigned char* blk = W_q8 + ((unsigned long long)gn * nb + (k0 >> 5)) * 34ull;
        float dw = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const signed char* qs = (const signed char*)(blk + 2 + c0);
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            unsigned short b0 = f32_to_bf16(dw * (float)qs[i * 2u + 0u]);
            unsigned short b1 = f32_to_bf16(dw * (float)qs[i * 2u + 1u]);
            d32[i] = pack_bf162(b0, b1);
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q8_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q8,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K >> 5;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q8_row(&Ws[0][r0][c0], W_q8, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q8_row(&Ws[0][r1][c0], W_q8, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q8_row(&Ws[nxt][r0][c0], W_q8, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q8_row(&Ws[nxt][r1][c0], W_q8, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}

__device__ __forceinline__ void drex_tc64_dequant_q4_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q4,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        const unsigned char* blk = W_q4 + ((unsigned long long)gn * nb + (k0 >> 5)) * 18ull;
        float dw = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char* qs = blk + 2 + (c0 & 15u);
        unsigned int hi_sh = (c0 >= 16u) ? 4u : 0u;
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            int q0 = (int)((qs[i * 2u + 0u] >> hi_sh) & 0x0Fu) - 8;
            int q1 = (int)((qs[i * 2u + 1u] >> hi_sh) & 0x0Fu) - 8;
            d32[i] = pack_bf162(f32_to_bf16(dw * (float)q0), f32_to_bf16(dw * (float)q1));
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q4_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K >> 5;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q4_row(&Ws[0][r0][c0], W_q4, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q4_row(&Ws[0][r1][c0], W_q4, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q4_row(&Ws[nxt][r0][c0], W_q4, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q4_row(&Ws[nxt][r1][c0], W_q4, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}
)CU";

static const char* kCudaTcGemmKernelsSrc2 = R"CU(
__device__ __forceinline__ void drex_tc64_dequant_q5_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q5,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        const unsigned char* blk = W_q5 + ((unsigned long long)gn * nb + (k0 >> 5)) * 22ull;
        float dw = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        unsigned int qh = (unsigned int)read_s32_u16(blk + 2);
        const unsigned char* qs = blk + 6 + (c0 & 15u);
        unsigned int hi_sh = (c0 >= 16u) ? 4u : 0u;
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            int xh0 = (int)(((qh >> (c0 + i * 2u + 0u)) & 1u) << 4);
            int xh1 = (int)(((qh >> (c0 + i * 2u + 1u)) & 1u) << 4);
            int q0  = ((int)((qs[i * 2u + 0u] >> hi_sh) & 0x0Fu) | xh0) - 16;
            int q1  = ((int)((qs[i * 2u + 1u] >> hi_sh) & 0x0Fu) | xh1) - 16;
            d32[i] = pack_bf162(f32_to_bf16(dw * (float)q0), f32_to_bf16(dw * (float)q1));
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q5_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K >> 5;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q5_row(&Ws[0][r0][c0], W_q5, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q5_row(&Ws[0][r1][c0], W_q5, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q5_row(&Ws[nxt][r0][c0], W_q5, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q5_row(&Ws[nxt][r1][c0], W_q5, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}

__device__ __forceinline__ void drex_tc64_dequant_q4k_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q4k,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        unsigned int b     = k0 >> 8;
        unsigned int sub   = (k0 & 255u) >> 5;
        unsigned int chunk = sub >> 1;
        unsigned int hi_sh = (sub & 1u) * 4u;
        const unsigned char* bp = W_q4k + ((unsigned long long)gn * nb + b) * 144ull;
        float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        float d_sub   = d * (float)sc_s;
        float min_sub = dmin * (float)m_s;
        const unsigned char* qs = bp + 16 + chunk * 32u + c0;
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            int q0 = (int)((qs[i * 2u + 0u] >> hi_sh) & 0x0Fu);
            int q1 = (int)((qs[i * 2u + 1u] >> hi_sh) & 0x0Fu);
            d32[i] = pack_bf162(f32_to_bf16(d_sub * (float)q0 - min_sub),
                                f32_to_bf16(d_sub * (float)q1 - min_sub));
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q4_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K / 256u;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q4k_row(&Ws[0][r0][c0], W_q4k, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q4k_row(&Ws[0][r1][c0], W_q4k, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q4k_row(&Ws[nxt][r0][c0], W_q4k, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q4k_row(&Ws[nxt][r1][c0], W_q4k, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}

__device__ __forceinline__ void drex_tc64_dequant_q6k_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q6k,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        unsigned int b     = k0 >> 8;
        unsigned int sub   = (k0 & 255u) >> 5;
        unsigned int half  = sub >> 2;
        unsigned int qtr   = sub & 3u;
        unsigned int is_hi = (qtr >> 1) * 4u;
        unsigned int qh_sh = qtr * 2u;
        unsigned int sc_idx = sub * 2u + (c0 >> 4);
        const unsigned char* bp = W_q6k + ((unsigned long long)gn * nb + b) * 210ull;
        const unsigned char* ql = bp + half * 64u + (qtr & 1u) * 32u + c0;
        const unsigned char* qh = bp + 128u + half * 32u + c0;
        const signed char*   sc = (const signed char*)(bp + 192u);
        float d  = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
        float ds = d * (float)sc[sc_idx];
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            int q0 = (int)(((ql[i * 2u + 0u] >> is_hi) & 0x0Fu) | (((qh[i * 2u + 0u] >> qh_sh) & 3u) << 4)) - 32;
            int q1 = (int)(((ql[i * 2u + 1u] >> is_hi) & 0x0Fu) | (((qh[i * 2u + 1u] >> qh_sh) & 3u) << 4)) - 32;
            d32[i] = pack_bf162(f32_to_bf16(ds * (float)q0), f32_to_bf16(ds * (float)q1));
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q6_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q6k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K / 256u;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q6k_row(&Ws[0][r0][c0], W_q6k, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q6k_row(&Ws[0][r1][c0], W_q6k, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q6k_row(&Ws[nxt][r0][c0], W_q6k, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q6k_row(&Ws[nxt][r1][c0], W_q6k, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}
)CU";

static const char* kCudaDequantKernelsSrc = R"CU(
// Fast coalesced dequantize-to-BF16 kernels (8 threads / 32-elem sub-block, 4 weights / thread) for cuBLAS GEMM
__global__ void drex_dequant_q8_0_to_bf16(
    const unsigned char* __restrict__ W_q8, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned long long total_sb = (unsigned long long)N_chunk * (K >> 5);
    if (sb >= total_sb) return;
    unsigned int elem0 = (unsigned int)((idx & 7ull) * 4ull);
    const unsigned char* bp = W_q8 + sb * 34ull;
    float dw = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    const signed char* qs = (const signed char*)(bp + 2 + elem0);
    unsigned int p0 = pack_bf162(f32_to_bf16(dw * (float)qs[0]), f32_to_bf16(dw * (float)qs[1]));
    unsigned int p1 = pack_bf162(f32_to_bf16(dw * (float)qs[2]), f32_to_bf16(dw * (float)qs[3]));
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(p0, p1);
}

__global__ void drex_dequant_q4_0_to_bf16(
    const unsigned char* __restrict__ W_q4, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned long long total_sb = (unsigned long long)N_chunk * (K >> 5);
    if (sb >= total_sb) return;
    unsigned int elem0 = (unsigned int)((idx & 7ull) * 4ull);
    const unsigned char* bp = W_q4 + sb * 18ull;
    float dw = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    const unsigned char* qs = bp + 2 + (elem0 & 15u);
    unsigned int hi_sh = (elem0 >= 16u) ? 4u : 0u;
    unsigned int p0 = pack_bf162(f32_to_bf16(dw * (float)((int)((qs[0] >> hi_sh) & 0x0Fu) - 8)),
                                 f32_to_bf16(dw * (float)((int)((qs[1] >> hi_sh) & 0x0Fu) - 8)));
    unsigned int p1 = pack_bf162(f32_to_bf16(dw * (float)((int)((qs[2] >> hi_sh) & 0x0Fu) - 8)),
                                 f32_to_bf16(dw * (float)((int)((qs[3] >> hi_sh) & 0x0Fu) - 8)));
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(p0, p1);
}

__global__ void drex_dequant_q5_0_to_bf16(
    const unsigned char* __restrict__ W_q5, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned long long total_sb = (unsigned long long)N_chunk * (K >> 5);
    if (sb >= total_sb) return;
    unsigned int elem0 = (unsigned int)((idx & 7ull) * 4ull);
    const unsigned char* bp = W_q5 + sb * 22ull;
    float dw = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    unsigned int qh = (unsigned int)read_s32_u16(bp + 2);
    const unsigned char* qs = bp + 6 + (elem0 & 15u);
    unsigned int hi_sh = (elem0 >= 16u) ? 4u : 0u;
    unsigned short bf[4];
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        int xh = (int)(((qh >> (elem0 + i)) & 1u) << 4);
        int q  = ((int)((qs[i] >> hi_sh) & 0x0Fu) | xh) - 16;
        bf[i] = f32_to_bf16(dw * (float)q);
    }
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(pack_bf162(bf[0], bf[1]), pack_bf162(bf[2], bf[3]));
}

__global__ void drex_dequant_q4_k_to_bf16(
    const unsigned char* __restrict__ W_q4k, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned int nb32      = K >> 5;
    unsigned long long total_sb = (unsigned long long)N_chunk * nb32;
    if (sb >= total_sb) return;
    unsigned long long n   = sb / nb32;
    unsigned int sub32     = (unsigned int)(sb % nb32);
    unsigned int b         = sub32 >> 3;
    unsigned int sub       = sub32 & 7u;
    unsigned int chunk     = sub >> 1;
    unsigned int hi_sh     = (sub & 1u) * 4u;
    unsigned int elem0     = (unsigned int)((idx & 7ull) * 4ull);
    const unsigned char* bp = W_q4k + (n * (K / 256u) + b) * 144ull;
    float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    unsigned char sc_s, m_s;
    unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
    float d_sub   = d * (float)sc_s;
    float min_sub = dmin * (float)m_s;
    const unsigned char* qs = bp + 16 + chunk * 32u + elem0;
    unsigned int p0 = pack_bf162(f32_to_bf16(d_sub * (float)((qs[0] >> hi_sh) & 0x0Fu) - min_sub),
                                 f32_to_bf16(d_sub * (float)((qs[1] >> hi_sh) & 0x0Fu) - min_sub));
    unsigned int p1 = pack_bf162(f32_to_bf16(d_sub * (float)((qs[2] >> hi_sh) & 0x0Fu) - min_sub),
                                 f32_to_bf16(d_sub * (float)((qs[3] >> hi_sh) & 0x0Fu) - min_sub));
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(p0, p1);
}

__global__ void drex_dequant_q6_k_to_bf16(
    const unsigned char* __restrict__ W_q6k, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned int nb32      = K >> 5;
    unsigned long long total_sb = (unsigned long long)N_chunk * nb32;
    if (sb >= total_sb) return;
    unsigned long long n   = sb / nb32;
    unsigned int sub32     = (unsigned int)(sb % nb32);
    unsigned int b         = sub32 >> 3;
    unsigned int sub       = sub32 & 7u;
    unsigned int half      = sub >> 2;
    unsigned int qtr       = sub & 3u;
    unsigned int is_hi     = (qtr >> 1) * 4u;
    unsigned int qh_sh     = qtr * 2u;
    unsigned int elem0     = (unsigned int)((idx & 7ull) * 4ull);
    unsigned int sc_idx    = sub * 2u + (elem0 >> 4);
    const unsigned char* bp = W_q6k + (n * (K / 256u) + b) * 210ull;
    const unsigned char* ql = bp + half * 64u + (qtr & 1u) * 32u + elem0;
    const unsigned char* qh = bp + 128u + half * 32u + elem0;
    const signed char*   sc = (const signed char*)(bp + 192u);
    float d  = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
    float ds = d * (float)sc[sc_idx];
    unsigned short bf[4];
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        int q = (int)(((ql[i] >> is_hi) & 0x0Fu) | (((qh[i] >> qh_sh) & 3u) << 4)) - 32;
        bf[i] = f32_to_bf16(ds * (float)q);
    }
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(pack_bf162(bf[0], bf[1]), pack_bf162(bf[2], bf[3]));
}

__global__ void drex_add_bias_bf16(
    unsigned short* __restrict__ Y, const float* __restrict__ bias,
    unsigned int M, unsigned int N_slice, unsigned int row_begin)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)M * N_slice;
    if (idx >= tot) return;
    unsigned int n = (unsigned int)(idx % N_slice);
    Y[idx] = f32_to_bf16(bf16_to_f32(Y[idx]) + bias[row_begin + n]);
}
)CU";

static const char* kCudaQ5KKernelsSrc = R"CU(
__global__ void drex_gemm_q5_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int gn = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int gm = blockIdx.y * blockDim.y + threadIdx.y;
    if (gm >= M || gn >= N_slice) return;

    const unsigned int nb = K / 256u;
    const unsigned short* x_row = X + (unsigned long long)gm * K;
    const unsigned char*  w_row = W_q5k + (unsigned long long)gn * nb * 176ull;
    float acc = has_bias ? bias[row_begin + gn] : 0.0f;
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char* bp = w_row + (unsigned long long)b * 176ull;
        float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        const unsigned char* sc = bp + 4;
        const unsigned char* qh = bp + 16;
        const unsigned char* qs = bp + 48;
        const unsigned short* xb = x_row + b * 256u;
        for (int sub = 0; sub < 8; ++sub) {
            unsigned char sc_s, m_s;
            unpack_q4k_sm(sc, sub, sc_s, m_s);
            float d_sub = d * (float)sc_s, min_sub = dmin * (float)m_s;
            const unsigned char* qp = qs + (sub >> 1) * 32;
            const unsigned short* xsub = xb + sub * 32;
            unsigned int sh = (sub & 1) ? 4u : 0u;
            unsigned char hb_mask = (unsigned char)(1u << sub);
            for (int l = 0; l < 32; ++l) {
                int q = (int)((qp[l] >> sh) & 0x0Fu) + ((qh[l] & hb_mask) ? 16 : 0);
                acc = fmaf(d_sub * (float)q - min_sub, bf16_to_f32(xsub[l]), acc);
            }
        }
    }
    Y[(unsigned long long)gm * N_slice + gn] = f32_to_bf16(acc);
}

__global__ void drex_gemv_q5_k_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q5k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;

    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb    = K / 256u;
    const unsigned int nb32  = K >> 5;
    const unsigned int sub   = lane & 7u;
    const unsigned int chunk = sub >> 1;
    const unsigned int hi    = sub & 1u;
    const unsigned char* w_row = W_q5k + (unsigned long long)n * nb * 176ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 176ull;
        float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        float d_sub   = d * (float)sc_s;
        float min_sub = dmin * (float)m_s;
        const unsigned char* qh = bp + 16;
        const unsigned char* qs = bp + 48 + chunk * 32u;

        int wv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int v  = (unsigned int)read_s32_u8(qs + k * 4);
            unsigned int hb = (unsigned int)read_s32_u8(qh + k * 4);
            unsigned int h4 = ((hb >> sub) & 0x01010101u) << 4;
            unsigned int lo = hi ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
            wv[k] = (int)(lo | h4);
        }
        const unsigned int xb_idx = b * 8u + sub;
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            const unsigned char* xb = X_q8 + ((unsigned long long)(m0 + r) * nb32 + xb_idx) * 40ull;
            float dx   = ((const float*)xb)[0];
            float dsum = ((const float*)xb)[1];
            const int* xp = (const int*)(xb + 8);
            int dp = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dp = drex_dp4a(wv[k], xp[k], dp);
            acc[r] += d_sub * dx * (float)dp - min_sub * dsum;
        }
    }

    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__device__ __forceinline__ void drex_tc64_dequant_q5k_row(
    unsigned short* dst8, const unsigned char* __restrict__ W_q5k,
    unsigned int gn, unsigned int N_slice, unsigned int k0, unsigned int c0, unsigned int nb)
{
    if (gn < N_slice) {
        unsigned int b     = k0 >> 8;
        unsigned int sub   = (k0 & 255u) >> 5;
        unsigned int chunk = sub >> 1;
        unsigned int hi_sh = (sub & 1u) * 4u;
        const unsigned char* bp = W_q5k + ((unsigned long long)gn * nb + b) * 176ull;
        float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        float d_sub   = d * (float)sc_s;
        float min_sub = dmin * (float)m_s;
        const unsigned char* qh = bp + 16 + c0;
        const unsigned char* qs = bp + 48 + chunk * 32u + c0;
        unsigned char hb_mask = (unsigned char)(1u << sub);
        unsigned int* d32 = (unsigned int*)dst8;
        #pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            int q0 = (int)((qs[i * 2u + 0u] >> hi_sh) & 0x0Fu) + ((qh[i * 2u + 0u] & hb_mask) ? 16 : 0);
            int q1 = (int)((qs[i * 2u + 1u] >> hi_sh) & 0x0Fu) + ((qh[i * 2u + 1u] & hb_mask) ? 16 : 0);
            d32[i] = pack_bf162(f32_to_bf16(d_sub * (float)q0 - min_sub),
                                f32_to_bf16(d_sub * (float)q1 - min_sub));
        }
    } else {
        drex_zero_8(dst8);
    }
}

__global__ void drex_tc_gemm_q5_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ unsigned short Xs[2][64][40];
    __shared__ unsigned short Ws[2][64][40];

    unsigned int tid    = threadIdx.x;
    unsigned int warp   = tid >> 5;
    unsigned int lane   = tid & 31u;
    unsigned int bm     = blockIdx.y * 64u;
    unsigned int bn     = blockIdx.x * 64u;
    unsigned int warp_m = (warp >> 1) * 32u;
    unsigned int warp_n = (warp & 1u) * 32u;
    unsigned int r0     = tid >> 2;
    unsigned int r1     = r0 + 32u;
    unsigned int c0     = (tid & 3u) * 8u;
    const unsigned int nb = K >> 8;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }

    if (K > 0u) {
        drex_tc64_load_bf16_8(&Xs[0][r0][c0], X, bm + r0, M, 0u, c0, K);
        drex_tc64_load_bf16_8(&Xs[0][r1][c0], X, bm + r1, M, 0u, c0, K);
        cp_async_commit();
        drex_tc64_dequant_q5k_row(&Ws[0][r0][c0], W_q5k, bn + r0, N_slice, 0u, c0, nb);
        drex_tc64_dequant_q5k_row(&Ws[0][r1][c0], W_q5k, bn + r1, N_slice, 0u, c0, nb);
        cp_async_wait_0();
        __syncthreads();
    }

    for (unsigned int k0 = 0u; k0 < K; k0 += 32u) {
        unsigned int cur = (k0 >> 5) & 1u;
        unsigned int nxt = cur ^ 1u;
        if (k0 + 32u < K) {
            drex_tc64_load_bf16_8(&Xs[nxt][r0][c0], X, bm + r0, M, k0 + 32u, c0, K);
            drex_tc64_load_bf16_8(&Xs[nxt][r1][c0], X, bm + r1, M, k0 + 32u, c0, K);
            cp_async_commit();
        }
        drex_tc64_compute(acc, Xs[cur], Ws[cur], warp_m, warp_n, lane);
        if (k0 + 32u < K) {
            drex_tc64_dequant_q5k_row(&Ws[nxt][r0][c0], W_q5k, bn + r0, N_slice, k0 + 32u, c0, nb);
            drex_tc64_dequant_q5k_row(&Ws[nxt][r1][c0], W_q5k, bn + r1, N_slice, k0 + 32u, c0, nb);
            cp_async_wait_0();
            __syncthreads();
        }
    }
    drex_tc64_epilogue(acc, Y, bias, M, N_slice, row_begin, has_bias, bm, bn, warp_m, warp_n, lane);
}

__global__ void drex_dequant_q5_k_to_bf16(
    const unsigned char* __restrict__ W_q5k, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    unsigned int nb32      = K >> 5;
    unsigned long long total_sb = (unsigned long long)N_chunk * nb32;
    if (sb >= total_sb) return;
    unsigned long long n   = sb / nb32;
    unsigned int sub32     = (unsigned int)(sb % nb32);
    unsigned int b         = sub32 >> 3;
    unsigned int sub       = sub32 & 7u;
    unsigned int chunk     = sub >> 1;
    unsigned int hi_sh     = (sub & 1u) * 4u;
    unsigned int elem0     = (unsigned int)((idx & 7ull) * 4ull);
    const unsigned char* bp = W_q5k + (n * (K / 256u) + b) * 176ull;
    float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    unsigned char sc_s, m_s;
    unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
    float d_sub   = d * (float)sc_s;
    float min_sub = dmin * (float)m_s;
    const unsigned char* qh = bp + 16 + elem0;
    const unsigned char* qs = bp + 48 + chunk * 32u + elem0;
    unsigned char hb_mask = (unsigned char)(1u << sub);
    unsigned short bf[4];
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        int q = (int)((qs[i] >> hi_sh) & 0x0Fu) + ((qh[i] & hb_mask) ? 16 : 0);
        bf[i] = f32_to_bf16(d_sub * (float)q - min_sub);
    }
    ((uint2*)(W_bf16 + sb * 32ull))[idx & 7ull] = make_uint2(pack_bf162(bf[0], bf[1]), pack_bf162(bf[2], bf[3]));
}
)CU";

static const char* kCudaResidentKernelsSrc1 = R"CU(
__global__ void drex_rmsnorm_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x;
    const unsigned short* x_row = X + (unsigned long long)m * D;
    unsigned short*       y_row = Y + (unsigned long long)m * D;

    float ss = 0.0f;
    for (unsigned int d = tid; d < D; d += 256u) {
        float v = bf16_to_f32(x_row[d]);
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[8];
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int d = tid; d < D; d += 256u) {
        float xv = bf16_to_f32(x_row[d]);
        float gv = bf16_to_f32(gamma[d]);
        float sc = zero_centered ? (1.0f + gv) : gv;
        y_row[d] = f32_to_bf16(xv * inv * sc);
    }
}

__global__ void drex_fused_res_rmsnorm_bf16(
    unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ norm_out,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x;
    unsigned short*       r_row = residual + (unsigned long long)m * D;
    const unsigned short* d_row = delta    + (unsigned long long)m * D;
    unsigned short*       n_row = norm_out + (unsigned long long)m * D;

    float ss = 0.0f;
    for (unsigned int d = tid; d < D; d += 256u) {
        float rv = bf16_to_f32(r_row[d]) + bf16_to_f32(d_row[d]);
        r_row[d] = f32_to_bf16(rv);
        float rv_q = bf16_to_f32(r_row[d]);
        ss = fmaf(rv_q, rv_q, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[8];
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int d = tid; d < D; d += 256u) {
        float rv = bf16_to_f32(r_row[d]);
        float gv = bf16_to_f32(gamma[d]);
        float sc = zero_centered ? (1.0f + gv) : gv;
        n_row[d] = f32_to_bf16(rv * inv * sc);
    }
}

__global__ void drex_residual_add_bf16(
    unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    unsigned int total_elems)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        residual[i] = f32_to_bf16(bf16_to_f32(residual[i]) + bf16_to_f32(delta[i]));
    }
}

__global__ void drex_rope_kv_scatter_bf16(
    unsigned short* __restrict__ Q,
    unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ K_cache,
    unsigned short* __restrict__ V_cache,
    const unsigned short* __restrict__ q_norm_w,
    const unsigned short* __restrict__ k_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok,
    unsigned int num_heads, unsigned int num_kv_heads, unsigned int head_dim,
    unsigned int rotary_dim, unsigned int max_seq,
    unsigned int layer_idx, unsigned int num_layers,
    float eps, int zero_centered, int has_qn, int has_kn, int rope_interleaved)
{
    unsigned int h  = blockIdx.x;
    unsigned int gt = blockIdx.y;
    if (h >= num_heads || gt >= total_tok) return;
    unsigned int tid = threadIdx.x;

    unsigned int b = 0u, pos = 0u;
    if (B == 1u) {
        b   = 0u;
        pos = d_pos_arr[0] + gt;
    } else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi];
            unsigned int sl  = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) {
                b   = bi;
                pos = d_pos_arr[bi] + (gt - off);
                break;
            }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;

    const unsigned int half      = rotary_dim >> 1;
    const unsigned int q_dim     = num_heads * head_dim;
    const unsigned int kv_dim    = num_kv_heads * head_dim;
    unsigned short* qh           = Q + (unsigned long long)gt * q_dim + (unsigned long long)h * head_dim;
    const float* cs              = cos_tbl + (unsigned long long)pos * half;
    const float* sn              = sin_tbl + (unsigned long long)pos * half;

    __shared__ float smem[2];
    if (has_qn) {
        float ss = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            float v = bf16_to_f32(qh[d]);
            ss = fmaf(v, v, ss);
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        if ((tid & 31u) == 0u) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) smem[0] = rsqrtf((smem[0] + smem[1]) / (float)head_dim + eps);
        __syncthreads();
        float inv = smem[0];
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            float gv = bf16_to_f32(q_norm_w[d]);
            float sc = zero_centered ? (1.0f + gv) : gv;
            qh[d] = f32_to_bf16(bf16_to_f32(qh[d]) * inv * sc);
        }
        __syncthreads();
    }

    if (rope_interleaved != 0) {
        for (unsigned int d = tid; d < half; d += 64u) {
            float x0 = bf16_to_f32(qh[2u * d]);
            float x1 = bf16_to_f32(qh[2u * d + 1u]);
            float c  = cs[d], s = sn[d];
            qh[2u * d]      = f32_to_bf16(x0 * c - x1 * s);
            qh[2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (unsigned int d = tid; d < half; d += 64u) {
            float x0 = bf16_to_f32(qh[d]);
            float x1 = bf16_to_f32(qh[d + half]);
            float c  = cs[d], s = sn[d];
            qh[d]        = f32_to_bf16(x0 * c - x1 * s);
            qh[d + half] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < num_kv_heads) {
        unsigned short*       kh = K + (unsigned long long)gt * kv_dim + (unsigned long long)h * head_dim;
        const unsigned short* vh = V + (unsigned long long)gt * kv_dim + (unsigned long long)h * head_dim;
        if (has_kn) {
            float ss = 0.0f;
            for (unsigned int d = tid; d < head_dim; d += 64u) {
                float v = bf16_to_f32(kh[d]);
                ss = fmaf(v, v, ss);
            }
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            if ((tid & 31u) == 0u) smem[tid >> 5] = ss;
            __syncthreads();
            if (tid == 0u) smem[0] = rsqrtf((smem[0] + smem[1]) / (float)head_dim + eps);
            __syncthreads();
            float inv = smem[0];
            for (unsigned int d = tid; d < head_dim; d += 64u) {
                float gv = bf16_to_f32(k_norm_w[d]);
                float sc = zero_centered ? (1.0f + gv) : gv;
                kh[d] = f32_to_bf16(bf16_to_f32(kh[d]) * inv * sc);
            }
            __syncthreads();
        }
        const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
        const unsigned long long batch_stride = (unsigned long long)num_layers * layer_stride;
        const unsigned long long dst_off      = (unsigned long long)b * batch_stride
                                              + (unsigned long long)layer_idx * layer_stride
                                              + ((unsigned long long)h * max_seq + pos) * head_dim;
        if (rope_interleaved != 0) {
            for (unsigned int d = tid; d < half; d += 64u) {
                float x0 = bf16_to_f32(kh[2u * d]);
                float x1 = bf16_to_f32(kh[2u * d + 1u]);
                float c  = cs[d], s = sn[d];
                K_cache[dst_off + 2u * d]      = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + 2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (unsigned int d = tid; d < half; d += 64u) {
                float x0 = bf16_to_f32(kh[d]);
                float x1 = bf16_to_f32(kh[d + half]);
                float c  = cs[d], s = sn[d];
                K_cache[dst_off + d]        = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + d + half] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) {
            K_cache[dst_off + d] = kh[d];
        }
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            V_cache[dst_off + d] = vh[d];
        }
    }
}

)CU"
R"CU(
// A warp computes sixteen causal rows at once. Both contractions use BF16
// tensor cores. Keep the running row maxima, sums and output in FP32.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void drex_attn_mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

} // extern "C"
template<int D>
__device__ __forceinline__ void drex_attn_tile(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    unsigned short* O, unsigned past, unsigned nh, unsigned nk, unsigned capacity,
    unsigned layer, float scale, unsigned window)
{
    const unsigned h=blockIdx.x, t=blockIdx.y*16, g=threadIdx.x/4, pair=2*(threadIdx.x%4);
    const unsigned long long base=((unsigned long long)layer*nk+h/(nh/nk))*capacity*D;
    const unsigned long long row=((unsigned long long)(t+g)*nh+h)*D;
    K+=base;
    V+=base;
    unsigned q[D/16][4];
    float acc[D/8][4]={};
    #pragma unroll
    for (int i=0;i<D/16;i++) {
        #pragma unroll
        for (int r=0;r<4;r++)
            q[i][r]=*(const unsigned*)(Q+row+(r%2)*8*nh*D+i*16+(r/2)*8+pair);
    }
    float mx[2]={-3.402823466e38f,-3.402823466e38f}, sum[2]={};
    const unsigned first=past+t;
    const unsigned start=window && first>window ? ((first-window)/16)*16 : 0;
    for (unsigned j=start;j<first+16;j+=16) {
        float score[2][4]={};
        #pragma unroll
        for (int i=0;i<D/16;i++) {
            #pragma unroll
            for (int b=0;b<2;b++) {
                const unsigned short* k=K+(j+g+8*b)*D+16*i+pair;
                drex_attn_mma(score[b],q[i],*(const unsigned*)k,*(const unsigned*)(k+8));
            }
        }
        unsigned prob[4];
        #pragma unroll
        for (int r=0;r<2;r++) {
            const unsigned pos=first+g+8*r;
            float m=mx[r];
            #pragma unroll
            for (int c=0;c<4;c++) {
                const unsigned key=j+pair+8*(c/2)+c%2;
                float &x=score[c/2][2*r+c%2];
                x=key<=pos && (!window || pos-key<window) ? x*scale : -3.402823466e38f;
                m=fmaxf(m,x);
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,2));
            const float rescale=__expf(mx[r]-m);
            mx[r]=m;
            float delta=0;
            #pragma unroll
            for (int b=0;b<2;b++) {
                float x=score[b][2*r],y=score[b][2*r+1];
                x=x==-3.402823466e38f?0:__expf(x-m);
                y=y==-3.402823466e38f?0:__expf(y-m);
                delta+=x+y;
                prob[b*2+r]=(unsigned)f32_to_bf16(x) | ((unsigned)f32_to_bf16(y)<<16);
            }
            delta+=__shfl_xor_sync(0xffffffffu,delta,1);
            delta+=__shfl_xor_sync(0xffffffffu,delta,2);
            sum[r]=sum[r]*rescale+delta;
            #pragma unroll
            for (int b=0;b<D/8;b++) {
                acc[b][2*r]*=rescale;
                acc[b][2*r+1]*=rescale;
            }
        }
        #pragma unroll
        for (int b=0;b<D/8;b++) {
            const unsigned short *v=V+(j+pair)*D+g+8*b;
            const unsigned valid=first+16-j;
            drex_attn_mma(acc[b],prob, (pair<valid ? (unsigned)v[0]:0u) |
                         (pair+1<valid ? (unsigned)v[D]<<16:0u),
                         (pair+8<valid ? (unsigned)v[8*D]:0u) |
                         (pair+9<valid ? (unsigned)v[9*D]<<16:0u));
        }
    }
    #pragma unroll
    for(int b=0;b<D/8;b++) {
        #pragma unroll
        for(int r=0;r<4;r++)
            O[row+(r/2)*8*nh*D+8*b+pair+r%2]=f32_to_bf16(acc[b][r]/sum[r/2]);
    }
}
extern "C" {
__global__ void drex_tensor_attention(const unsigned short* Q, const unsigned short* K,
    const unsigned short* V, unsigned short* O, const unsigned* past, unsigned nh, unsigned nk,
    unsigned hd, unsigned capacity, unsigned layer, float scale, unsigned window) {
    if (hd==64) drex_attn_tile<64>(Q,K,V,O,past[0],nh,nk,capacity,layer,scale,window);
    if (hd==128) drex_attn_tile<128>(Q,K,V,O,past[0],nh,nk,capacity,layer,scale,window);
    if (hd==256) drex_attn_tile<256>(Q,K,V,O,past[0],nh,nk,capacity,layer,scale,window);
}
#endif
)CU"
R"CU(
// One warp per query. The online softmax keeps its numerator and denominator
// in registers, with no CTA barriers or intermediate score matrix.
__global__ void drex_warp_attention(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V,
    unsigned short* out, const unsigned int* past, unsigned int rows,
    unsigned int nh, unsigned int nk, unsigned int hd, unsigned int capacity,
    unsigned int layer, float scale, unsigned int window, float cap)
{
    const unsigned h = blockIdx.x, t = blockIdx.y * 4 + threadIdx.x / 32;
    if (t >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned end = min(capacity, past[0] + t + 1);
    const unsigned start = window && end > window ? end - window : 0;
    const unsigned long long base = ((unsigned long long)layer * nk + h / (nh / nk)) * capacity * hd;
    const unsigned long long row = ((unsigned long long)t * nh + h) * hd;
    float q[8], acc[8] = {};
    #pragma unroll
    for (int r=0; r<8; ++r) {
        const unsigned d = lane + 32*r;
        q[r] = d < hd ? bf16_to_f32(Q[row+d]) : 0.f;
    }
    float mx = -3.402823466e38f, sum = 0.f;
    for (unsigned j=start; j<end; ++j) {
        const unsigned long long offset = base + (unsigned long long)j * hd;
        float score = 0.f;
        #pragma unroll
        for (int r=0; r<8; ++r) {
            const unsigned d = lane + 32*r;
            if (d < hd) score = fmaf(q[r], bf16_to_f32(K[offset+d]), score);
        }
        #pragma unroll
        for (int delta=16; delta; delta >>= 1)
            score += __shfl_xor_sync(0xffffffffu, score, delta);
        score *= scale;
        if (cap > 0.f) score = cap * tanhf(score / cap);
        const float m = fmaxf(mx, score);
        const float old = __expf(mx-m), w = __expf(score-m);
        sum = fmaf(sum, old, w);
        mx = m;
        #pragma unroll
        for (int r=0; r<8; ++r) {
            const unsigned d = lane + 32*r;
            if (d < hd) acc[r] = fmaf(w, bf16_to_f32(V[offset+d]), acc[r]*old);
        }
    }
    #pragma unroll
    for (int r=0; r<8; ++r) {
        const unsigned d = lane + 32*r;
        if (d < hd) out[row+d] = f32_to_bf16(acc[r]/sum);
    }
}

__global__ void drex_flash_gqa_resident_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok,
    unsigned int num_heads, unsigned int num_kv_heads, unsigned int head_dim,
    unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers, float scale)
{
    unsigned int h   = blockIdx.x;
    unsigned int gt  = blockIdx.y;
    unsigned int lid = threadIdx.x;
    if (h >= num_heads || gt >= total_tok) return;

    unsigned int b = 0u, past = 0u, qi = gt;
    if (B == 1u) {
        b    = 0u;
        past = d_pos_arr[0];
        qi   = gt;
    } else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi];
            unsigned int sl  = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) {
                b    = bi;
                past = d_pos_arr[bi];
                qi   = gt - off;
                break;
            }
        }
    }

    unsigned int kvh    = h / (num_heads / num_kv_heads);
    unsigned int kv_len = past + qi + 1u;
    if (kv_len > max_seq) kv_len = max_seq;

    const unsigned long long q_off        = ((unsigned long long)gt * num_heads + h) * head_dim;
    const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
    const unsigned long long batch_stride = (unsigned long long)num_layers * layer_stride;
    const unsigned long long kv_off       = (unsigned long long)b * batch_stride
                                          + (unsigned long long)layer_idx * layer_stride
                                          + (unsigned long long)kvh * max_seq * head_dim;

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
)CU";

static const char* kCudaResidentKernelsSrc2 = R"CU(
__global__ void drex_swiglu_inplace_bf16(
    unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned int total_elems)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        float s = g / (1.0f + __expf(-g));
        gate[i] = f32_to_bf16(s * u);
    }
}

__global__ void drex_gather_last_rows_bf16(
    const unsigned short* __restrict__ hidden_in,
    unsigned short* __restrict__ last_out,
    const unsigned int* __restrict__ d_last_idx,
    unsigned int B, unsigned int H)
{
    unsigned int b = blockIdx.y;
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B && d < H) {
        unsigned int row = d_last_idx[b];
        last_out[(unsigned long long)b * H + d] = hidden_in[(unsigned long long)row * H + d];
    }
}

__global__ void drex_argmax_stage1_bf16(
    const unsigned short* __restrict__ logits,
    float* __restrict__ block_vals,
    unsigned int* __restrict__ block_ids,
    unsigned int B, unsigned int V)
{
    unsigned int b   = blockIdx.y;
    unsigned int gid = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (b >= B) return;

    const unsigned short* row = logits + (unsigned long long)b * V;
    float        bv = -3.402823466e+38f;
    unsigned int bi = 0u;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = gid * blockDim.x + tid; i < V; i += stride) {
        float v = bf16_to_f32(row[i]);
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float        sv[256];
    __shared__ unsigned int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        unsigned int out_i = b * gridDim.x + gid;
        block_vals[out_i] = sv[0];
        block_ids[out_i]  = si[0];
    }
}

__global__ void drex_argmax_stage2(
    const float* __restrict__ block_vals,
    const unsigned int* __restrict__ block_ids,
    unsigned int* __restrict__ out_ids,
    unsigned int B, unsigned int G)
{
    unsigned int b   = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (b >= B) return;

    float        bv = -3.402823466e+38f;
    unsigned int bi = 0u;
    unsigned int off = b * G;
    for (unsigned int i = tid; i < G; i += 256u) {
        float v = block_vals[off + i];
        unsigned int idx = block_ids[off + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    __shared__ float        sv[256];
    __shared__ unsigned int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) out_ids[b] = si[0];
}

__global__ void drex_bf16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned int total_elems)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) dst[i] = bf16_to_f32(src[i]);
}

} // extern "C"
)CU";

static const char* kCudaExtraFormatsSrc1 = R"CU(
extern "C" {

__device__ __forceinline__ float fp8_e4m3_to_f32(unsigned char b) {
    unsigned int sign = (b & 0x80u) ? 0x80000000u : 0u;
    int exp  = (b >> 3) & 0x0F;
    int mant = b & 0x07;
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0)
        ? ldexpf((float)mant * 0.125f, -6)
        : ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
    return sign ? -v : v;
}

__device__ __constant__ signed char c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// One warp owns each row. The two-row variant reuses activation loads,
// and independent accumulators hide the latency of the fp16 conversions.
__global__ void drex_gemv_f16_rows(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned N, unsigned K, int has_bias, unsigned rows)
{
    const unsigned lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * 4u + (threadIdx.x >> 5)) * rows;
    if (n >= N) return;
    const bool second = rows == 2 && n + 1 < N;
    float a[4] = {}, b[4] = {};
    for (unsigned k = lane * 8; k < K; k += 256) {
        const auto* row = W + (unsigned long long)n * K + k;
        const uint4 x = *(const uint4*)(X + k);
        const uint4 u = *(const uint4*)row;
        const uint4 v = second ? *(const uint4*)(row + K) : u;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float t = bf16_to_f32(((const unsigned short*)&x)[i]);
            a[i & 3] = fmaf(t, fp16_to_f32(((const unsigned short*)&u)[i]), a[i & 3]);
            if (second) b[i & 3] = fmaf(t, fp16_to_f32(((const unsigned short*)&v)[i]), b[i & 3]);
        }
    }
    const float first = warp_reduce_sum((a[0] + a[1]) + (a[2] + a[3]));
    if (!lane) Y[n] = f32_to_bf16(first + (has_bias ? bias[n] : 0.f));
    if (second) {
        const float next = warp_reduce_sum((b[0] + b[1]) + (b[2] + b[3]));
        if (!lane) Y[n + 1] = f32_to_bf16(next + (has_bias ? bias[n + 1] : 0.f));
    }
}

__global__ void drex_gemm_f16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned short* w_row = W + (unsigned long long)n * K;
    if (M == 1 && K % 8 == 0) {
        float sum = 0.f;
        for (unsigned k = lane * 8; k < K; k += 256) {
            const uint4 w = *(const uint4*)(w_row+k);
            const uint4 x = *(const uint4*)(X+k);
            #pragma unroll
            for (int r=0;r<8;r++)
                sum = fmaf(fp16_to_f32(((const unsigned short*)&w)[r]),
                           bf16_to_f32(((const unsigned short*)&x)[r]),sum);
        }
        sum = warp_reduce_sum(sum);
        if (!lane) Y[n]=f32_to_bf16(sum+(has_bias?bias[row_begin+n]:0.f));
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int k = lane; k < K; k += 32u) {
        float wv = fp16_to_f32(w_row[k]);
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + k]), wv, acc[r]);
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_f16_to_bf16(
    const unsigned short* __restrict__ W_f16,
    unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_quads = (unsigned long long)N_rows * (K >> 2);
    if (idx >= total_quads) return;
    unsigned long long base = idx * 4ull;
    for (int i = 0; i < 4; ++i) W_bf16[base + i] = f32_to_bf16(fp16_to_f32(W_f16[base + i]));
}

__global__ void drex_gemm_fp8_e4m3(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias, float tensor_scale)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned char* w_row = W + (unsigned long long)n * K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int k = lane; k < K; k += 32u) {
        float wv = fp8_e4m3_to_f32(w_row[k]);
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + k]), wv, acc[r]);
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]) * tensor_scale;
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_fp8_to_bf16(
    const unsigned char* __restrict__ W_fp8,
    unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K, float tensor_scale)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_quads = (unsigned long long)N_rows * (K >> 2);
    if (idx >= total_quads) return;
    unsigned long long base = idx * 4ull;
    for (int i = 0; i < 4; ++i) W_bf16[base + i] = f32_to_bf16(fp8_e4m3_to_f32(W_fp8[base + i]) * tensor_scale);
}

__global__ void drex_gemm_int8_scaled(
    const unsigned short* __restrict__ X,
    const signed char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias, float tensor_scale)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const signed char* w_row = W + (unsigned long long)n * K;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int k = lane; k < K; k += 32u) {
        float wv = (float)w_row[k];
        for (unsigned int r = 0u; r < m_cnt; ++r) {
            acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + k]), wv, acc[r]);
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]) * tensor_scale;
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_int8_to_bf16(
    const signed char* __restrict__ W_i8,
    unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K, float tensor_scale)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_quads = (unsigned long long)N_rows * (K >> 2);
    if (idx >= total_quads) return;
    unsigned long long base = idx * 4ull;
    for (int i = 0; i < 4; ++i) W_bf16[base + i] = f32_to_bf16((float)W_i8[base + i] * tensor_scale);
}

} // extern "C"
)CU";

static const char* kCudaExtraFormatsSrc2 = R"CU(
extern "C" {

__global__ void drex_gemm_q4_1(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K >> 5;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 20ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 20ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float m = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        const unsigned char* qs = bp + 4;
        for (int j = 0; j < 16; ++j) {
            float w0 = d * (float)(qs[j] & 0x0Fu) + m;
            float w1 = d * (float)(qs[j] >> 4) + m;
            for (unsigned int r = 0u; r < m_cnt; ++r) {
                const unsigned short* xr = X + (unsigned long long)(m0 + r) * K + b * 32u;
                acc[r] = fmaf(bf16_to_f32(xr[j]), w0, acc[r]);
                acc[r] = fmaf(bf16_to_f32(xr[j + 16]), w1, acc[r]);
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_q4_1_to_bf16(
    const unsigned char* __restrict__ W_q41, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int sub = (unsigned int)(idx & 7u) * 4u;
    const unsigned char* bp = W_q41 + sb * 20ull;
    float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float m = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    const unsigned char* qs = bp + 4;
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned int k = sub + i;
        unsigned char q = (k < 16u) ? (qs[k] & 0x0Fu) : (qs[k - 16u] >> 4);
        W_bf16[sb * 32ull + k] = f32_to_bf16(d * (float)q + m);
    }
}

__global__ void drex_gemm_q5_1(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K >> 5;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 24ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 24ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float m = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned int qh = (unsigned int)bp[4] | ((unsigned int)bp[5] << 8) |
                          ((unsigned int)bp[6] << 16) | ((unsigned int)bp[7] << 24);
        const unsigned char* qs = bp + 8;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)(qs[j] & 0x0Fu) | (int)(((qh >> j) << 4) & 0x10u);
            int q1 = (int)(qs[j] >> 4)    | (int)((qh >> (j + 12)) & 0x10u);
            float w0 = d * (float)q0 + m;
            float w1 = d * (float)q1 + m;
            for (unsigned int r = 0u; r < m_cnt; ++r) {
                const unsigned short* xr = X + (unsigned long long)(m0 + r) * K + b * 32u;
                acc[r] = fmaf(bf16_to_f32(xr[j]), w0, acc[r]);
                acc[r] = fmaf(bf16_to_f32(xr[j + 16]), w1, acc[r]);
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_q5_1_to_bf16(
    const unsigned char* __restrict__ W_q51, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int sub = (unsigned int)(idx & 7u) * 4u;
    const unsigned char* bp = W_q51 + sb * 24ull;
    float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float m = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    unsigned int qh = (unsigned int)bp[4] | ((unsigned int)bp[5] << 8) |
                      ((unsigned int)bp[6] << 16) | ((unsigned int)bp[7] << 24);
    const unsigned char* qs = bp + 8;
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned int k = sub + i;
        unsigned char q = (k < 16u)
            ? (unsigned char)((qs[k] & 0x0Fu) | (((qh >> k) << 4) & 0x10u))
            : (unsigned char)((qs[k - 16u] >> 4) | ((qh >> (k - 4u)) & 0x10u));
        W_bf16[sb * 32ull + k] = f32_to_bf16(d * (float)q + m);
    }
}

__global__ void drex_gemm_iq4_nl(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K >> 5;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 18ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 18ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        const unsigned char* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            float w0 = d * (float)c_iq4nl[qs[j] & 0x0Fu];
            float w1 = d * (float)c_iq4nl[qs[j] >> 4];
            for (unsigned int r = 0u; r < m_cnt; ++r) {
                const unsigned short* xr = X + (unsigned long long)(m0 + r) * K + b * 32u;
                acc[r] = fmaf(bf16_to_f32(xr[j]), w0, acc[r]);
                acc[r] = fmaf(bf16_to_f32(xr[j + 16]), w1, acc[r]);
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_iq4_nl_to_bf16(
    const unsigned char* __restrict__ W_iq4nl, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int sub = (unsigned int)(idx & 7u) * 4u;
    const unsigned char* bp = W_iq4nl + sb * 18ull;
    float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    const unsigned char* qs = bp + 2;
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned int k = sub + i;
        unsigned char nib = (k < 16u) ? (qs[k] & 0x0Fu) : (qs[k - 16u] >> 4);
        W_bf16[sb * 32ull + k] = f32_to_bf16(d * (float)c_iq4nl[nib]);
    }
}

} // extern "C"
)CU";

static const char* kCudaExtraFormatsSrc3 = R"CU(
extern "C" {

__global__ void drex_gemm_q2_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K / 256u;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 84ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 84ull;
        const unsigned char* sc = bp;
        const unsigned char* q  = bp + 16;
        float d    = fp16_to_f32((unsigned short)bp[80] | ((unsigned short)bp[81] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[82] | ((unsigned short)bp[83] << 8));
        int is = 0;
        for (int half = 0; half < 256; half += 128, q += 32) {
            int shift = 0;
            for (int j = 0; j < 4; ++j, shift += 2) {
                unsigned char s0 = sc[is++];
                float dl = d * (s0 & 0x0Fu), ml = dmin * (s0 >> 4);
                for (int l = 0; l < 16; ++l) {
                    float wv = dl * (float)((q[l] >> shift) & 3u) - ml;
                    unsigned int kk = b * 256u + (unsigned int)(half + j * 32 + l);
                    for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + kk]), wv, acc[r]);
                }
                s0 = sc[is++];
                dl = d * (s0 & 0x0Fu); ml = dmin * (s0 >> 4);
                for (int l = 0; l < 16; ++l) {
                    float wv = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    unsigned int kk = b * 256u + (unsigned int)(half + j * 32 + 16 + l);
                    for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + kk]), wv, acc[r]);
                }
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_q2_k_to_bf16(
    const unsigned char* __restrict__ W_q2k, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int elem0 = (unsigned int)(idx & 7u) * 4u;
    unsigned int row_b = (unsigned int)(sb % (K >> 5));
    unsigned long long sb_256 = (unsigned long long)(sb / (K >> 5)) * (K / 256u) + (row_b >> 3);
    const unsigned char* bp = W_q2k + sb_256 * 84ull;
    unsigned int sub = row_b & 7u;
    unsigned char s0 = bp[sub * 2u + (elem0 >> 4)];
    float d    = fp16_to_f32((unsigned short)bp[80] | ((unsigned short)bp[81] << 8));
    float dmin = fp16_to_f32((unsigned short)bp[82] | ((unsigned short)bp[83] << 8));
    float dl = d * (float)(s0 & 0x0Fu), ml = dmin * (float)(s0 >> 4);
    const unsigned char* q = bp + 16u + (sub >> 2) * 32u + elem0;
    unsigned int shift = (sub & 3u) * 2u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        W_bf16[sb * 32ull + elem0 + i] = f32_to_bf16(dl * (float)((q[i] >> shift) & 3u) - ml);
    }
}

__global__ void drex_gemm_q3_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K / 256u;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 110ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 110ull;
        const unsigned char* hm = bp;
        const unsigned char* q  = bp + 32;
        unsigned int aux[4];
        for (int i = 0; i < 3; ++i) {
            aux[i] = (unsigned int)bp[96 + 4*i] | ((unsigned int)bp[97 + 4*i] << 8) |
                     ((unsigned int)bp[98 + 4*i] << 16) | ((unsigned int)bp[99 + 4*i] << 24);
        }
        unsigned int tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const signed char* sc = (const signed char*)aux;
        float d_all = fp16_to_f32((unsigned short)bp[108] | ((unsigned short)bp[109] << 8));
        int is = 0; unsigned char m = 1u;
        for (int half = 0; half < 256; half += 128, q += 32) {
            int shift = 0;
            for (int j = 0; j < 4; ++j, shift += 2, m <<= 1) {
                float dl0 = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int w = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    unsigned int kk = b * 256u + (unsigned int)(half + j * 32 + l);
                    for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + kk]), dl0 * (float)w, acc[r]);
                }
                float dl1 = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int w = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    unsigned int kk = b * 256u + (unsigned int)(half + j * 32 + 16 + l);
                    for (unsigned int r = 0u; r < m_cnt; ++r) acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + kk]), dl1 * (float)w, acc[r]);
                }
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_q3_k_to_bf16(
    const unsigned char* __restrict__ W_q3k, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int elem0 = (unsigned int)(idx & 7u) * 4u;
    unsigned int row_b = (unsigned int)(sb % (K >> 5));
    unsigned long long sb_256 = (unsigned long long)(sb / (K >> 5)) * (K / 256u) + (row_b >> 3);
    const unsigned char* bp = W_q3k + sb_256 * 110ull;
    unsigned int aux[4];
    for (int i = 0; i < 3; ++i) {
        aux[i] = (unsigned int)bp[96 + 4*i] | ((unsigned int)bp[97 + 4*i] << 8) |
                 ((unsigned int)bp[98 + 4*i] << 16) | ((unsigned int)bp[99 + 4*i] << 24);
    }
    unsigned int tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    const signed char* sc = (const signed char*)aux;
    float d_all = fp16_to_f32((unsigned short)bp[108] | ((unsigned short)bp[109] << 8));
    unsigned int k32 = row_b & 7u;
    unsigned int half = k32 >> 2;
    unsigned int j = k32 & 3u;
    unsigned int is = k32 * 2u + (elem0 >> 4);
    float dl = d_all * (float)(sc[is] - 32);
    unsigned char m = (unsigned char)(1u << k32);
    const unsigned char* q  = bp + 32 + half * 32 + (elem0 & 16u);
    const unsigned char* hm = bp + (elem0 & 16u);
    unsigned int shift = j * 2u;
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned int l = (elem0 & 15u) + i;
        int w = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
        W_bf16[sb * 32ull + elem0 + i] = f32_to_bf16(dl * (float)w);
    }
}

__global__ void drex_gemm_iq4_xs(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    unsigned int m0   = blockIdx.y * 4u;
    if (n >= N_slice || m0 >= M) return;
    const unsigned int m_cnt = (M - m0 < 4u) ? (M - m0) : 4u;
    const unsigned int nb = K / 256u;
    const unsigned char* w_row = W + (unsigned long long)n * nb * 136ull;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 136ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        unsigned short sh = (unsigned short)bp[2] | ((unsigned short)bp[3] << 8);
        const unsigned char* sl = bp + 4;
        const unsigned char* qs = bp + 8;
        for (int ib = 0; ib < 8; ++ib, qs += 16) {
            int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                float w0 = dl * (float)c_iq4nl[qs[j] & 0x0Fu];
                float w1 = dl * (float)c_iq4nl[qs[j] >> 4];
                unsigned int k0 = b * 256u + (unsigned int)(ib * 32 + j);
                for (unsigned int r = 0u; r < m_cnt; ++r) {
                    acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + k0]), w0, acc[r]);
                    acc[r] = fmaf(bf16_to_f32(X[(unsigned long long)(m0 + r) * K + k0 + 16u]), w1, acc[r]);
                }
            }
        }
    }
    for (unsigned int r = 0u; r < m_cnt; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias) sum += bias[row_begin + n];
            Y[(unsigned long long)(m0 + r) * N_slice + n] = f32_to_bf16(sum);
        }
    }
}

__global__ void drex_dequant_iq4_xs_to_bf16(
    const unsigned char* __restrict__ W_iq4xs, unsigned short* __restrict__ W_bf16,
    unsigned int N_rows, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sb  = idx >> 3;
    if (sb >= (unsigned long long)N_rows * (K >> 5)) return;
    unsigned int elem0 = (unsigned int)(idx & 7u) * 4u;
    unsigned int row_b = (unsigned int)(sb % (K >> 5));
    unsigned long long sb_256 = (unsigned long long)(sb / (K >> 5)) * (K / 256u) + (row_b >> 3);
    const unsigned char* bp = W_iq4xs + sb_256 * 136ull;
    float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    unsigned short sh = (unsigned short)bp[2] | ((unsigned short)bp[3] << 8);
    int ib = (int)(row_b & 7u);
    int ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);
    const unsigned char* qs = bp + 8 + ib * 16;
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned int k = elem0 + i;
        unsigned char nib = (k < 16u) ? (qs[k] & 0x0Fu) : (qs[k - 16u] >> 4);
        W_bf16[sb * 32ull + k] = f32_to_bf16(dl * (float)c_iq4nl[nib]);
    }
}

} // extern "C"
)CU";

static const char* kCudaFusedDecodeSrc1 = R"CU(
extern "C" {

__device__ __forceinline__ float fused_dot_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    float acc = 0.0f;
    for (unsigned int k = lane * 2u; k + 1u < K; k += 64u) {
        acc = fmaf(bf16_to_f32(X[k]),     bf16_to_f32(w_row[k]),     acc);
        acc = fmaf(bf16_to_f32(X[k + 1u]), bf16_to_f32(w_row[k + 1u]), acc);
    }
    if ((K & 1u) != 0u && lane == 0u) {
        acc = fmaf(bf16_to_f32(X[K - 1u]), bf16_to_f32(w_row[K - 1u]), acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float fused_dot_q8_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    const unsigned int nb = K >> 5;
    float acc = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* blk = w_row + (unsigned long long)b * 34ull;
        float dw = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = ((const float*)xb)[0];
        const int* xp = (const int*)(xb + 8);
        int dp = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dp = drex_dp4a(read_s32_u16(blk + 2 + k * 4), xp[k], dp);
        acc = fmaf(dw * dx, (float)dp, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float fused_dot_q4_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    const unsigned int nb = K >> 5;
    float acc = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* blk = w_row + (unsigned long long)b * 18ull;
        float dw = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = ((const float*)xb)[0], dsum = ((const float*)xb)[1];
        const int* xp = (const int*)(xb + 8);
        int dp = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int v = (unsigned int)read_s32_u16(blk + 2 + k * 4);
            dp = drex_dp4a((int)(v & 0x0F0F0F0Fu), xp[k], dp);
            dp = drex_dp4a((int)((v >> 4) & 0x0F0F0F0Fu), xp[k + 4], dp);
        }
        acc = fmaf(dw, fmaf(dx, (float)dp, -8.0f * dsum), acc);
    }
    return warp_reduce_sum(acc);
}

__global__ void drex_fused_qkv_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned short* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned short* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    unsigned int total = Nq + Nk + Nv;
    if (n_all >= total) return;
    const unsigned short* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B          = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                  = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y       = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n          = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_bf16(X, W + (unsigned long long)n * K, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_qkv_q8_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned char* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned char* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n_all >= Nq + Nk + Nv) return;
    const unsigned char* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B         = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                 = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y      = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n         = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_q8_0(X_q8, W + (unsigned long long)n * (K >> 5) * 34ull, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_qkv_q4_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned char* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned char* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n_all >= Nq + Nk + Nv) return;
    const unsigned char* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B         = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                 = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y      = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n         = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_q4_0(X_q8, W + (unsigned long long)n * (K >> 5) * 18ull, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_gate_up_swiglu_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Wg, const unsigned short* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    float g = fused_dot_bf16(X, Wg + (unsigned long long)n * K, K, lane);
    float u = fused_dot_bf16(X, Wu + (unsigned long long)n * K, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

__global__ void drex_fused_gate_up_swiglu_q8_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    unsigned long long rb = (unsigned long long)(K >> 5) * 34ull;
    float g = fused_dot_q8_0(X_q8, Wg + (unsigned long long)n * rb, K, lane);
    float u = fused_dot_q8_0(X_q8, Wu + (unsigned long long)n * rb, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

__global__ void drex_fused_gate_up_swiglu_q4_0(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    unsigned long long rb = (unsigned long long)(K >> 5) * 18ull;
    float g = fused_dot_q4_0(X_q8, Wg + (unsigned long long)n * rb, K, lane);
    float u = fused_dot_q4_0(X_q8, Wu + (unsigned long long)n * rb, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

} // extern "C"
)CU";

static const char* kCudaFusedDecodeSrc2 = R"CU(
extern "C" {

__device__ __forceinline__ float fused_dot_q4_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    const unsigned int nb = K / 256u, nb32 = K >> 5;
    const unsigned int sub = lane & 7u, chunk = sub >> 1, hi = sub & 1u;
    float acc = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 144ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        const unsigned char* qs = bp + 16 + chunk * 32u;
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        const int* xp = (const int*)(xb + 8);
        int dp = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int v = (unsigned int)read_s32_u8(qs + k * 4);
            int w = hi ? (int)((v >> 4) & 0x0F0F0F0Fu) : (int)(v & 0x0F0F0F0Fu);
            dp = drex_dp4a(w, xp[k], dp);
        }
        (void)nb32;
        acc += d * (float)sc_s * ((const float*)xb)[0] * (float)dp - dmin * (float)m_s * ((const float*)xb)[1];
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float fused_dot_q5_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    const unsigned int nb = K / 256u;
    const unsigned int sub = lane & 7u, chunk = sub >> 1, hi = sub & 1u;
    float acc = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 176ull;
        float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
        unsigned char sc_s, m_s;
        unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
        const unsigned char* qh = bp + 16;
        const unsigned char* qs = bp + 48 + chunk * 32u;
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        const int* xp = (const int*)(xb + 8);
        int dp = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int v = (unsigned int)read_s32_u8(qs + k * 4);
            unsigned int hb = (unsigned int)read_s32_u8(qh + k * 4);
            unsigned int h4 = ((hb >> sub) & 0x01010101u) << 4;
            unsigned int lo = hi ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
            dp = drex_dp4a((int)(lo | h4), xp[k], dp);
        }
        acc += d * (float)sc_s * ((const float*)xb)[0] * (float)dp - dmin * (float)m_s * ((const float*)xb)[1];
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float fused_dot_q6_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ w_row,
    unsigned int K, unsigned int lane)
{
    const unsigned int nb = K / 256u;
    const unsigned int sub = lane & 7u, half = sub >> 2, qtr = sub & 3u, is_hi = qtr >> 1, qh_sh = qtr * 2u;
    float acc = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* bp = w_row + (unsigned long long)b * 210ull;
        const unsigned char* ql = bp + half * 64u + (qtr & 1u) * 32u;
        const unsigned char* qh = bp + 128u + half * 32u;
        const signed char* sc = (const signed char*)(bp + 192u + sub * 2u);
        float d = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        const int* xp = (const int*)(xb + 8);
        int dp0 = 0, dp1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int l0 = k * 4 + t, l1 = (k + 4) * 4 + t;
                int q0 = (int)(((ql[l0] >> (is_hi * 4u)) & 0x0Fu) | (((qh[l0] >> qh_sh) & 3u) << 4)) - 32;
                int q1 = (int)(((ql[l1] >> (is_hi * 4u)) & 0x0Fu) | (((qh[l1] >> qh_sh) & 3u) << 4)) - 32;
                p0 |= ((unsigned int)(unsigned char)(signed char)q0) << (t * 8);
                p1 |= ((unsigned int)(unsigned char)(signed char)q1) << (t * 8);
            }
            dp0 = drex_dp4a((int)p0, xp[k], dp0);
            dp1 = drex_dp4a((int)p1, xp[k + 4], dp1);
        }
        acc = fmaf(((const float*)xb)[0], fmaf(d * (float)sc[0], (float)dp0, d * (float)sc[1] * (float)dp1), acc);
    }
    return warp_reduce_sum(acc);
}

__global__ void drex_fused_qkv_q4_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned char* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned char* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u, n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n_all >= Nq + Nk + Nv) return;
    const unsigned char* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B         = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                 = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y      = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n         = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_q4_k(X_q8, W + (unsigned long long)n * (K / 256u) * 144ull, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_qkv_q5_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned char* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned char* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u, n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n_all >= Nq + Nk + Nv) return;
    const unsigned char* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B         = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                 = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y      = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n         = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_q5_k(X_q8, W + (unsigned long long)n * (K / 256u) * 176ull, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_qkv_q6_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wq, const float* __restrict__ bq,
    const unsigned char* __restrict__ Wk, const float* __restrict__ bk,
    const unsigned char* __restrict__ Wv, const float* __restrict__ bv,
    unsigned short* __restrict__ Yq, unsigned short* __restrict__ Yk, unsigned short* __restrict__ Yv,
    unsigned int Nq, unsigned int Nk, unsigned int Nv, unsigned int K, int hq, int hk, int hv)
{
    unsigned int lane = threadIdx.x & 31u, n_all = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n_all >= Nq + Nk + Nv) return;
    const unsigned char* W = (n_all < Nq) ? Wq : ((n_all < Nq + Nk) ? Wk : Wv);
    const float* B         = (n_all < Nq) ? bq : ((n_all < Nq + Nk) ? bk : bv);
    int hb                 = (n_all < Nq) ? hq : ((n_all < Nq + Nk) ? hk : hv);
    unsigned short* Y      = (n_all < Nq) ? Yq : ((n_all < Nq + Nk) ? Yk : Yv);
    unsigned int n         = (n_all < Nq) ? n_all : ((n_all < Nq + Nk) ? (n_all - Nq) : (n_all - Nq - Nk));
    float s = fused_dot_q6_k(X_q8, W + (unsigned long long)n * (K / 256u) * 210ull, K, lane);
    if (lane == 0u) { if (hb) s += B[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_gate_up_swiglu_q4_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u, n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    unsigned long long rb = (unsigned long long)(K / 256u) * 144ull;
    float g = fused_dot_q4_k(X_q8, Wg + (unsigned long long)n * rb, K, lane);
    float u = fused_dot_q4_k(X_q8, Wu + (unsigned long long)n * rb, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

__global__ void drex_fused_gate_up_swiglu_q5_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u, n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    unsigned long long rb = (unsigned long long)(K / 256u) * 176ull;
    float g = fused_dot_q5_k(X_q8, Wg + (unsigned long long)n * rb, K, lane);
    float u = fused_dot_q5_k(X_q8, Wu + (unsigned long long)n * rb, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

__global__ void drex_fused_gate_up_swiglu_q6_k(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg, const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int lane = threadIdx.x & 31u, n = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (n >= I) return;
    unsigned long long rb = (unsigned long long)(K / 256u) * 210ull;
    float g = fused_dot_q6_k(X_q8, Wg + (unsigned long long)n * rb, K, lane);
    float u = fused_dot_q6_k(X_q8, Wu + (unsigned long long)n * rb, K, lane);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

} // extern "C"
)CU";

static const char* kCudaFlashDecodeAndPagedSrc1 = R"CU(
extern "C" {

__device__ __forceinline__ float d_kv_fp8_to_f32(unsigned char b) {
    unsigned int sign = (b & 0x80u) ? 0x80000000u : 0u;
    unsigned int exp  = (b >> 3) & 0x0Fu;
    unsigned int mant = b & 0x07u;
    if (exp == 0u) {
        float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ unsigned char d_kv_f32_to_fp8(float v) {
    if (v == 0.0f) return 0u;
    unsigned char sign = (v < 0.0f) ? 0x80u : 0u;
    float av = fabsf(v);
    if (av >= 448.0f) return sign | 0x7Eu;
    if (av < 0.001953125f) {
        int m = __float2int_rn(av * 512.0f);
        if (m <= 0) return sign;
        return sign | (unsigned char)(m > 7 ? 7 : m);
    }
    unsigned int bits = __float_as_uint(av);
    int exp_bits = (int)((bits >> 23) & 0xFFu) - 120;
    int mant     = (int)((bits >> 20) & 0x7u);
    if ((bits >> 19) & 1u) { ++mant; if (mant >= 8) { mant = 0; ++exp_bits; } }
    if (exp_bits <= 0) return sign;
    if (exp_bits >= 15 && mant >= 7) { exp_bits = 15; mant = 6; }
    return sign | (unsigned char)((exp_bits << 3) | mant);
}

__device__ __forceinline__ float d_block64_sum(float val, unsigned int lid, float* sm2) {
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    if ((lid & 31u) == 0u) sm2[lid >> 5] = val;
    __syncthreads();
    return (lid == 0u) ? (sm2[0] + sm2[1]) : 0.0f;
}

__device__ __forceinline__ float d_block64_max(float val, unsigned int lid, float* sm2) {
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    if ((lid & 31u) == 0u) sm2[lid >> 5] = val;
    __syncthreads();
    return (lid == 0u) ? fmaxf(sm2[0], sm2[1]) : 0.0f;
}

__global__ void drex_rope_kv_scatter_qkv(
    unsigned short* Q, unsigned short* K, const unsigned short* __restrict__ V,
    unsigned char* K_q, unsigned char* V_q, float* K_scales, float* V_scales,
    const unsigned short* __restrict__ q_norm_w, const unsigned short* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const unsigned int* __restrict__ d_pos_arr, const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int rd, unsigned int max_seq, unsigned int layer_idx,
    unsigned int num_layers, float eps, int zc, int hqn, int hkn, int kv_mode, int rope_interleaved)
{
    __shared__ float sm[4];
    __shared__ float k_sh[256];
    __shared__ float v_sh[256];
    unsigned int h = blockIdx.x, gt = blockIdx.y, tid = threadIdx.x;
    if (h >= nh || gt >= total_tok) return;

    unsigned int b = 0u, pos = 0u;
    if (B == 1u) { b = 0u; pos = d_pos_arr[0] + gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;
    unsigned int half_rd = rd >> 1u;
    unsigned long long q_off = ((unsigned long long)gt * nh + h) * hd;

    if (hqn != 0) {
        float ss = 0.0f;
        for (unsigned int d = tid; d < hd; d += 64u) { float v = bf16_to_f32(Q[q_off + d]); ss = fmaf(v, v, ss); }
        float ssum = d_block64_sum(ss, tid, sm);
        if (tid == 0u) sm[2] = rsqrtf(ssum / (float)hd + eps);
        __syncthreads();
        float inv = sm[2];
        for (unsigned int d = tid; d < hd; d += 64u) {
            float g = bf16_to_f32(q_norm_w[d]);
            Q[q_off + d] = f32_to_bf16(bf16_to_f32(Q[q_off + d]) * inv * ((zc != 0) ? (1.0f + g) : g));
        }
        __syncthreads();
    }
    if (rope_interleaved != 0) {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + 2u * i]), x1 = bf16_to_f32(Q[q_off + 2u * i + 1u]);
            float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
            Q[q_off + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + i]), x1 = bf16_to_f32(Q[q_off + half_rd + i]);
            float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
            Q[q_off + i]           = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < nkv) {
        unsigned long long kv_off = ((unsigned long long)gt * nkv + h) * hd;
        for (unsigned int d = tid; d < hd; d += 64u) {
            k_sh[d] = bf16_to_f32(K[kv_off + d]);
            v_sh[d] = bf16_to_f32(V[kv_off + d]);
        }
        __syncthreads();
        if (hkn != 0) {
            float ss = 0.0f;
            for (unsigned int d = tid; d < hd; d += 64u) ss = fmaf(k_sh[d], k_sh[d], ss);
            float ssum = d_block64_sum(ss, tid, sm);
            if (tid == 0u) sm[2] = rsqrtf(ssum / (float)hd + eps);
            __syncthreads();
            float inv = sm[2];
            for (unsigned int d = tid; d < hd; d += 64u) {
                float g = bf16_to_f32(k_norm_w[d]);
                k_sh[d] = k_sh[d] * inv * ((zc != 0) ? (1.0f + g) : g);
            }
            __syncthreads();
        }
        if (rope_interleaved != 0) {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = k_sh[2u * i], x1 = k_sh[2u * i + 1u];
                float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
                k_sh[2u * i]      = x0 * c - x1 * s;
                k_sh[2u * i + 1u] = x1 * c + x0 * s;
            }
        } else {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = k_sh[i], x1 = k_sh[half_rd + i];
                float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
                k_sh[i]           = x0 * c - x1 * s;
                k_sh[half_rd + i] = x1 * c + x0 * s;
            }
        }
        __syncthreads();
        float ka = 0.0f, va = 0.0f;
        for (unsigned int d = tid; d < hd; d += 64u) {
            ka = fmaxf(ka, fabsf(k_sh[d]));
            va = fmaxf(va, fabsf(v_sh[d]));
        }
        float km = d_block64_max(ka, tid, sm);
        if (tid == 0u) sm[2] = km;
        __syncthreads();
        float vm = d_block64_max(va, tid, sm);
        if (tid == 0u) sm[3] = vm;
        __syncthreads();
        float k_amax = sm[2], v_amax = sm[3];

        float denom = (kv_mode == 1) ? 127.0f : ((kv_mode == 2) ? 448.0f : 7.5f);
        float k_sc = (k_amax > 1e-8f) ? (k_amax / denom) : 0.0f;
        float v_sc = (v_amax > 1e-8f) ? (v_amax / denom) : 0.0f;
        float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

        unsigned long long s_idx = ((unsigned long long)b * num_layers + layer_idx) * ((unsigned long long)nkv * max_seq)
                                 + (unsigned long long)h * max_seq + pos;
        if (tid == 0u) { K_scales[s_idx] = k_sc; V_scales[s_idx] = v_sc; }
        unsigned int row_b = (kv_mode == 3) ? ((hd + 1u) >> 1u) : hd;
        unsigned long long qdst = s_idx * row_b;
        if (kv_mode == 1) {
            for (unsigned int d = tid; d < hd; d += 64u) {
                int ik = max(-127, min(127, __float2int_rn(k_sh[d] * k_inv)));
                int iv = max(-127, min(127, __float2int_rn(v_sh[d] * v_inv)));
                K_q[qdst + d] = (unsigned char)(signed char)ik;
                V_q[qdst + d] = (unsigned char)(signed char)iv;
            }
        } else if (kv_mode == 2) {
            for (unsigned int d = tid; d < hd; d += 64u) {
                K_q[qdst + d] = d_kv_f32_to_fp8(k_sh[d] * k_inv);
                V_q[qdst + d] = d_kv_f32_to_fp8(v_sh[d] * v_inv);
            }
        } else {
            for (unsigned int p = tid; p < row_b; p += 64u) {
                unsigned int d0 = p * 2u, d1 = d0 + 1u;
                int k0 = max(0, min(15, __float2int_rn(k_sh[d0] * k_inv) + 8));
                int k1 = (d1 < hd) ? max(0, min(15, __float2int_rn(k_sh[d1] * k_inv) + 8)) : 8;
                int v0 = max(0, min(15, __float2int_rn(v_sh[d0] * v_inv) + 8));
                int v1 = (d1 < hd) ? max(0, min(15, __float2int_rn(v_sh[d1] * v_inv) + 8)) : 8;
                K_q[qdst + p] = (unsigned char)(k0 | (k1 << 4));
                V_q[qdst + p] = (unsigned char)(v0 | (v1 << 4));
            }
        }
    }
}

__global__ void drex_rope_kv_scatter_paged(
    unsigned short* Q, unsigned short* K, const unsigned short* __restrict__ V,
    unsigned short* K_pool, unsigned short* V_pool,
    const unsigned short* __restrict__ q_norm_w, const unsigned short* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const unsigned int* __restrict__ d_pos_arr, const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens, const unsigned int* __restrict__ block_tables,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int rd, unsigned int max_blocks_per_seq, unsigned int block_size,
    unsigned int layer_idx, unsigned int num_layers, float eps, int zc, int hqn, int hkn, int rope_interleaved)
{
    __shared__ float sm[4];
    unsigned int h = blockIdx.x, gt = blockIdx.y, tid = threadIdx.x;
    if (h >= nh || gt >= total_tok) return;

    unsigned int b = 0u, pos = 0u;
    for (unsigned int bi = 0u; bi < B; ++bi) {
        unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
        if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
    }
    unsigned int half_rd = rd >> 1u;
    unsigned long long q_off = ((unsigned long long)gt * nh + h) * hd;

    if (hqn != 0) {
        float ss = 0.0f;
        for (unsigned int d = tid; d < hd; d += 64u) { float v = bf16_to_f32(Q[q_off + d]); ss = fmaf(v, v, ss); }
        float ssum = d_block64_sum(ss, tid, sm);
        if (tid == 0u) sm[2] = rsqrtf(ssum / (float)hd + eps);
        __syncthreads();
        float inv = sm[2];
        for (unsigned int d = tid; d < hd; d += 64u) {
            float g = bf16_to_f32(q_norm_w[d]);
            Q[q_off + d] = f32_to_bf16(bf16_to_f32(Q[q_off + d]) * inv * ((zc != 0) ? (1.0f + g) : g));
        }
        __syncthreads();
    }
    if (rope_interleaved != 0) {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + 2u * i]), x1 = bf16_to_f32(Q[q_off + 2u * i + 1u]);
            float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
            Q[q_off + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + i]), x1 = bf16_to_f32(Q[q_off + half_rd + i]);
            float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
            Q[q_off + i]           = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < nkv) {
        unsigned long long kv_off = ((unsigned long long)gt * nkv + h) * hd;
        if (hkn != 0) {
            float ss = 0.0f;
            for (unsigned int d = tid; d < hd; d += 64u) { float v = bf16_to_f32(K[kv_off + d]); ss = fmaf(v, v, ss); }
            float ssum = d_block64_sum(ss, tid, sm);
            if (tid == 0u) sm[2] = rsqrtf(ssum / (float)hd + eps);
            __syncthreads();
            float inv = sm[2];
            for (unsigned int d = tid; d < hd; d += 64u) {
                float g = bf16_to_f32(k_norm_w[d]);
                K[kv_off + d] = f32_to_bf16(bf16_to_f32(K[kv_off + d]) * inv * ((zc != 0) ? (1.0f + g) : g));
            }
            __syncthreads();
        }
        unsigned int blk  = block_tables[b * max_blocks_per_seq + pos / block_size];
        unsigned int boff = pos % block_size;
        unsigned long long dst = (((unsigned long long)blk * num_layers + layer_idx) * nkv + h) * ((unsigned long long)block_size * hd)
                               + (unsigned long long)boff * hd;
        if (rope_interleaved != 0) {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + 2u * i]), x1 = bf16_to_f32(K[kv_off + 2u * i + 1u]);
                float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
                K_pool[dst + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
                K_pool[dst + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + i]), x1 = bf16_to_f32(K[kv_off + half_rd + i]);
                float c = cos_table[(unsigned long long)pos * half_rd + i], s = sin_table[(unsigned long long)pos * half_rd + i];
                K_pool[dst + i]           = f32_to_bf16(x0 * c - x1 * s);
                K_pool[dst + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (unsigned int d = tid + rd; d < hd; d += 64u) K_pool[dst + d] = K[kv_off + d];
        for (unsigned int d = tid; d < hd; d += 64u)      V_pool[dst + d] = V[kv_off + d];
    }
}

} // extern "C"
)CU";

static const char* kCudaFlashDecodeAndPagedSrc2 = R"CU(
extern "C" {

__global__ void drex_flash_decoding_split_kv(
    const unsigned short* __restrict__ Q,
    const unsigned char* __restrict__ K_ptr,
    const unsigned char* __restrict__ V_ptr,
    const float* __restrict__ K_scales,
    const float* __restrict__ V_scales,
    const unsigned int* __restrict__ block_tables,
    float* __restrict__ O_part, float* __restrict__ M_part, float* __restrict__ L_part,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int max_seq_or_bsize, unsigned int max_blocks_per_seq,
    unsigned int layer_idx, unsigned int num_layers, unsigned int num_splits,
    float scale, int kv_mode, int is_paged,
    unsigned int sliding_window, float logit_softcap)
{
    unsigned int h = blockIdx.x, gt = blockIdx.y, sp = blockIdx.z, lid = threadIdx.x;
    if (h >= nh || gt >= total_tok || sp >= num_splits) return;

    unsigned int b = 0u, past = 0u, qi = gt;
    if (B == 1u) { b = 0u; past = d_pos_arr[0]; qi = gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; past = d_pos_arr[bi]; qi = gt - off; break; }
        }
    }
    unsigned int kvh    = h / (nh / nkv);
    unsigned int kv_len = past + qi + 1u;
    if (is_paged == 0 && kv_len > max_seq_or_bsize) kv_len = max_seq_or_bsize;

    unsigned int win_beg = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    unsigned int active_len = (kv_len > win_beg) ? (kv_len - win_beg) : 0u;
    unsigned int chunk = (active_len + num_splits - 1u) / num_splits;
    unsigned int t_beg = win_beg + sp * chunk;
    unsigned int t_end = min(kv_len, t_beg + chunk);
    unsigned long long part_off = ((unsigned long long)gt * nh + h) * num_splits + sp;
    if (t_beg >= t_end) {
        if (lid == 0u) { M_part[part_off] = -3.402823466e+38f; L_part[part_off] = 0.0f; }
        for (unsigned int r = 0u; r < 4u; ++r) {
            unsigned int d = lid + r * 64u;
            if (d < hd) O_part[part_off * hd + d] = 0.0f;
        }
        return;
    }

    unsigned long long q_off = ((unsigned long long)gt * nh + h) * hd;
    // Process eight keys concurrently. Merge online softmax states once per split.
    if (!is_paged && !kv_mode && hd == 64 && total_tok == 1) {
        const unsigned lane = lid & 7, group = lid >> 3;
        const unsigned long long base = ((unsigned long long)layer_idx*nkv+kvh)*max_seq_or_bsize;
        const unsigned short* keys = (const unsigned short*)K_ptr + base*64;
        const unsigned short* vals = (const unsigned short*)V_ptr + base*64;
        float q[8], a[8]={}, m=-3.402823466e38f, l=0;
        #pragma unroll
        for (int d=0;d<8;++d) q[d]=bf16_to_f32(Q[q_off+lane*8+d]);
        const unsigned mask=0xffu << ((group&3)*8);
        for (unsigned j=t_beg+group;j<t_end;j+=8) {
            const unsigned long long off=(unsigned long long)j*64+lane*8;
            const uint4 k=*(const uint4*)(keys+off);
            const uint4 v=*(const uint4*)(vals+off);
            float dot=0;
            #pragma unroll
            for (int d=0;d<8;++d) dot=fmaf(q[d],bf16_to_f32(((const unsigned short*)&k)[d]),dot);
            #pragma unroll
            for (int delta=4;delta;delta>>=1) dot+=__shfl_xor_sync(mask,dot,delta,8);
            dot*=scale;
            if (logit_softcap>0) dot=logit_softcap*tanhf(dot/logit_softcap);
            float next=fmaxf(m,dot), alpha=__expf(m-next), p=__expf(dot-next);
            l=l*alpha+p;
            m=next;
            #pragma unroll
            for (int d=0;d<8;++d) a[d]=a[d]*alpha+p*bf16_to_f32(((const unsigned short*)&v)[d]);
        }
        __shared__ float maxima[8], sums[8], partial[8][64];
        if (!lane) { maxima[group]=m; sums[group]=l; }
        #pragma unroll
        for (int d=0;d<8;++d) partial[group][lane*8+d]=a[d];
        __syncthreads();
        float peak=maxima[0], norm=0, out=0;
        #pragma unroll
        for (int i=1;i<8;++i) peak=fmaxf(peak,maxima[i]);
        #pragma unroll
        for (int i=0;i<8;++i) {
            const float factor=__expf(maxima[i]-peak);
            norm+=sums[i]*factor;
            out+=partial[i][lid]*factor;
        }
        if (!lid) { M_part[part_off]=peak; L_part[part_off]=norm; }
        O_part[part_off*64+lid]=out;
        return;
    }
    float q_reg[4], acc_reg[4];
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        q_reg[r] = (d < hd) ? bf16_to_f32(Q[q_off + d]) : 0.0f;
        acc_reg[r] = 0.0f;
    }

    __shared__ float sm2[2];
    __shared__ float tile_scores[32];
    __shared__ float tile_meta[4];
    if (lid == 0u) { tile_meta[0] = -3.402823466e+38f; tile_meta[1] = 0.0f; }
    __syncthreads();

    unsigned int row_bytes = (kv_mode == 0) ? (hd * 2u) : ((kv_mode == 3) ? ((hd + 1u) >> 1u) : hd);
    unsigned long long contig_s_base = ((unsigned long long)b * num_layers + layer_idx) * ((unsigned long long)nkv * max_seq_or_bsize)
                                     + (unsigned long long)kvh * max_seq_or_bsize;
    const unsigned int* seq_bt = is_paged ? (block_tables + (unsigned long long)b * max_blocks_per_seq) : nullptr;

    for (unsigned int t0 = t_beg; t0 < t_end; t0 += 32u) {
        unsigned int tile_len = min(32u, t_end - t0);
        for (unsigned int j = 0u; j < tile_len; ++j) {
            unsigned int pos = t0 + j;
            unsigned long long tok_idx = is_paged
                ? ((((unsigned long long)seq_bt[pos / max_seq_or_bsize] * num_layers + layer_idx) * nkv + kvh) * max_seq_or_bsize + (pos % max_seq_or_bsize))
                : (contig_s_base + pos);
            unsigned long long byte_off = tok_idx * row_bytes;
            float ks = (kv_mode == 0) ? 1.0f : K_scales[tok_idx];
            float psum = 0.0f;
            if (kv_mode == 0) {
                const unsigned short* kp = reinterpret_cast<const unsigned short*>(K_ptr + byte_off);
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) psum = fmaf(q_reg[r], bf16_to_f32(kp[d]), psum); }
            } else if (kv_mode == 1) {
                const signed char* kp = reinterpret_cast<const signed char*>(K_ptr + byte_off);
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) psum = fmaf(q_reg[r], (float)kp[d], psum); }
            } else if (kv_mode == 2) {
                const unsigned char* kp = K_ptr + byte_off;
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) psum = fmaf(q_reg[r], d_kv_fp8_to_f32(kp[d]), psum); }
            } else {
                const unsigned char* kp = K_ptr + byte_off;
                for (unsigned int r = 0u; r < 4u; ++r) {
                    unsigned int d = lid + r * 64u;
                    if (d < hd) {
                        unsigned char bq = kp[d >> 1u];
                        int qv = (int)((d & 1u) ? (bq >> 4) : (bq & 0x0Fu)) - 8;
                        psum = fmaf(q_reg[r], (float)qv, psum);
                    }
                }
            }
            float dot = d_block64_sum(psum, lid, sm2);
            if (lid == 0u) {
                float s_val = dot * ks * scale;
                if (logit_softcap > 0.0f) s_val = logit_softcap * tanhf(s_val / logit_softcap);
                tile_scores[j] = s_val;
            }
            __syncthreads();
        }
        if (lid == 0u) {
            float m_tile = -3.402823466e+38f;
            for (unsigned int j = 0u; j < tile_len; ++j) m_tile = fmaxf(m_tile, tile_scores[j]);
            float mo = tile_meta[0], lo = tile_meta[1], mn = fmaxf(mo, m_tile);
            float rsc = (lo > 0.0f) ? expf(mo - mn) : 0.0f;
            float ln = lo * rsc;
            for (unsigned int j = 0u; j < tile_len; ++j) { float p = expf(tile_scores[j] - mn); tile_scores[j] = p; ln += p; }
            tile_meta[0] = mn; tile_meta[1] = ln; tile_meta[2] = rsc;
        }
        __syncthreads();
        float rsc = tile_meta[2];
        for (unsigned int r = 0u; r < 4u; ++r) acc_reg[r] *= rsc;
        for (unsigned int j = 0u; j < tile_len; ++j) {
            unsigned int pos = t0 + j;
            unsigned long long tok_idx = is_paged
                ? ((((unsigned long long)seq_bt[pos / max_seq_or_bsize] * num_layers + layer_idx) * nkv + kvh) * max_seq_or_bsize + (pos % max_seq_or_bsize))
                : (contig_s_base + pos);
            unsigned long long byte_off = tok_idx * row_bytes;
            float prob = tile_scores[j] * ((kv_mode == 0) ? 1.0f : V_scales[tok_idx]);
            if (kv_mode == 0) {
                const unsigned short* vp = reinterpret_cast<const unsigned short*>(V_ptr + byte_off);
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) acc_reg[r] = fmaf(prob, bf16_to_f32(vp[d]), acc_reg[r]); }
            } else if (kv_mode == 1) {
                const signed char* vp = reinterpret_cast<const signed char*>(V_ptr + byte_off);
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) acc_reg[r] = fmaf(prob, (float)vp[d], acc_reg[r]); }
            } else if (kv_mode == 2) {
                const unsigned char* vp = V_ptr + byte_off;
                for (unsigned int r = 0u; r < 4u; ++r) { unsigned int d = lid + r * 64u; if (d < hd) acc_reg[r] = fmaf(prob, d_kv_fp8_to_f32(vp[d]), acc_reg[r]); }
            } else {
                const unsigned char* vp = V_ptr + byte_off;
                for (unsigned int r = 0u; r < 4u; ++r) {
                    unsigned int d = lid + r * 64u;
                    if (d < hd) {
                        unsigned char bq = vp[d >> 1u];
                        int qv = (int)((d & 1u) ? (bq >> 4) : (bq & 0x0Fu)) - 8;
                        acc_reg[r] = fmaf(prob, (float)qv, acc_reg[r]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (lid == 0u) { M_part[part_off] = tile_meta[0]; L_part[part_off] = tile_meta[1]; }
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < hd) O_part[part_off * hd + d] = acc_reg[r];
    }
}

__global__ void drex_flash_decoding_reduce(
    const float* __restrict__ O_part, const float* __restrict__ M_part, const float* __restrict__ L_part,
    unsigned short* __restrict__ Out,
    unsigned int total_tok, unsigned int nh, unsigned int hd, unsigned int num_splits)
{
    unsigned int h = blockIdx.x, gt = blockIdx.y, lid = threadIdx.x;
    if (h >= nh || gt >= total_tok) return;
    unsigned long long base_s = ((unsigned long long)gt * nh + h) * num_splits;

    float m_glob = -3.402823466e+38f;
    for (unsigned int sp = 0u; sp < num_splits; ++sp) {
        if (L_part[base_s + sp] > 0.0f) m_glob = fmaxf(m_glob, M_part[base_s + sp]);
    }
    float l_glob = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int sp = 0u; sp < num_splits; ++sp) {
        float ls = L_part[base_s + sp];
        if (ls <= 0.0f) continue;
        float w = expf(M_part[base_s + sp] - m_glob);
        l_glob += w * ls;
        unsigned long long po = (base_s + sp) * hd;
        for (unsigned int r = 0u; r < 4u; ++r) {
            unsigned int d = lid + r * 64u;
            if (d < hd) acc[r] = fmaf(w, O_part[po + d], acc[r]);
        }
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    unsigned long long q_off = ((unsigned long long)gt * nh + h) * hd;
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < hd) Out[q_off + d] = f32_to_bf16(acc[r] * inv_l);
    }
}

} // extern "C"
)CU";

static const char* kCudaStep4ResidentExtSrc = R"CU(
extern "C" {

__global__ void drex_split_q_gate_bf16(
    const unsigned short* __restrict__ Q_raw,
    unsigned short* __restrict__ Q_out,
    unsigned short* __restrict__ Gate_out,
    unsigned int total_tok, unsigned int nh, unsigned int hd)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int q_dim = nh * hd;
    unsigned int total = total_tok * q_dim;
    if (idx >= total) return;
    unsigned int t   = idx / q_dim;
    unsigned int rem = idx % q_dim;
    unsigned int h   = rem / hd;
    unsigned int d   = rem % hd;
    unsigned int raw_base = (t * nh + h) * (2u * hd) + d;
    Q_out[idx]    = Q_raw[raw_base];
    Gate_out[idx] = Q_raw[raw_base + hd];
}

__global__ void drex_apply_attn_gate_bf16(
    unsigned short* __restrict__ A,
    const unsigned short* __restrict__ Gate,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float a = bf16_to_f32(A[i]);
    float g = bf16_to_f32(Gate[i]);
    float sig = 1.0f / (1.0f + expf(-g));
    A[i] = f32_to_bf16(a * sig);
}

__global__ void drex_geglu_bf16(
    unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned int total)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    float c = 0.7978845608f * (g + 0.044715f * g * g * g);
    float gelu = 0.5f * g * (1.0f + tanhf(c));
    gate[i] = f32_to_bf16(gelu * u);
}

__global__ void drex_softcap_f32(float* __restrict__ logits, unsigned int total, float cap) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    logits[i] = cap * tanhf(logits[i] / cap);
}

__global__ void drex_rmsnorm_inplace_bf16(
    unsigned short* XY,
    const unsigned short* __restrict__ gamma,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x;
    unsigned short* row = XY + (unsigned long long)m * D;

    float ss = 0.0f;
    for (unsigned int d = tid; d < D; d += 256u) {
        float v = bf16_to_f32(row[d]);
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[8];
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int d = tid; d < D; d += 256u) {
        float xv = bf16_to_f32(row[d]);
        float gv = bf16_to_f32(gamma[d]);
        float sc = zero_centered ? (1.0f + gv) : gv;
        row[d] = f32_to_bf16(xv * inv * sc);
    }
}

} // extern "C"
)CU";

inline std::string build_cuda_kernel_source() {
    std::string src;
    src.reserve(85000);
    src += kCudaKernelsSrc1;
    src += kCudaKernelsSrc2;
    src += kCudaKernelsSrc3;
    src += kCudaDp4aKernelsSrc1;
    src += kCudaDp4aKernelsSrc2;
    src += kCudaTcGemmKernelsSrc1;
    src += kCudaTcGemmKernelsSrc2;
    src += kCudaDequantKernelsSrc;
    src += kCudaQ5KKernelsSrc;
    src += kCudaResidentKernelsSrc1;
    src += kCudaResidentKernelsSrc2;
    src += kCudaExtraFormatsSrc1;
    src += kCudaExtraFormatsSrc2;
    src += kCudaExtraFormatsSrc3;
    src += kCudaFusedDecodeSrc1;
    src += kCudaFusedDecodeSrc2;
    src += kCudaFlashDecodeAndPagedSrc1;
    src += kCudaFlashDecodeAndPagedSrc2;
    src += kCudaStep4ResidentExtSrc;
    src += kCudaFastGemvBf16Src;
    src += kCudaFastGemvQ8AlignedSrc;
    src += kCudaFastGemvQ4KAndQ6KSrc;
    src += kCudaFastGemvQ6KAlignedSrc;
    src += kCudaFastFlashAttn2Src;
    src += kCudaFastFlashAttn2CausalSrc;
    src += kCudaFastFlashAttn2WideSrc;
    src += kCudaFastFlashAttn2WideCausalSrc;
    src += kCudaFastFlashDecodeAndElemSrc;
    src += kCudaFastFlashDecodeReduceSrc;
    src += kCudaFastElemSrc;
    src += kCudaFastRopeSrc;
    src += kCudaFastEmbedSrc;
    src += kCudaFastGemvF16Src;
    src += kCudaFastGemvCsSrc;
    src += kCudaFastGemvQ4AlignedSrc;
    src += kCudaFastGemvQ4AlignedSrc2;
    src += kCudaFastScreenedLmHeadSrc;
    src += kCudaFastScreenedLmHeadQ8Src;
    src += kCudaFastImmaQ8Src;
    src += kCudaFewRowsSrc;
    src += kCudaTilesSrc;
    src += kCudaFastImmaQ4Src;
    src += kCudaFastGemmaFusionsSrc;
    src += kCudaFastImmaWideQ8Src;
    src += kCudaFastImmaWideQ4Src;
        src += kCudaFastFp32ResSrc;
    return src;
}

struct CudaTicketState {
    CUdeviceptr dX = 0, dW = 0, dB = 0, dY = 0;
    bool owns_w = false;
    bf16* dst_y = nullptr;
    std::size_t M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

class CudaBackend final : public IComputeBackend {
public:
    explicit CudaBackend(int device_ordinal = 0) : dev_ordinal_(device_ordinal) {
        caps_.device_class = DeviceClass::GPU;
        caps_.backend      = BackendKind::CUDA;
        caps_.vendor       = "NVIDIA";
        caps_.device_index = static_cast<std::uint32_t>(std::max(0, device_ordinal));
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
        if (cuDeviceGetCount_(&count) != CUDA_SUCCESS || count <= dev_ordinal_ || dev_ordinal_ < 0) {
            return fail(ErrorCode::BackendUnavailable, "No CUDA GPU at requested ordinal");
        }
        if (cuDeviceGet_(&dev_, dev_ordinal_) != CUDA_SUCCESS) {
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
        caps_.supports_tensor_cores = (cc_maj >= 8);
        if (count > 1 && cuDeviceCanAccessPeer_) {
            for (int oi = 0; oi < count; ++oi) {
                if (oi == dev_ordinal_) continue;
                CUdevice odev = 0;
                int can = 0;
                if (cuDeviceGet_(&odev, oi) == CUDA_SUCCESS &&
                    cuDeviceCanAccessPeer_(&can, dev_, odev) == CUDA_SUCCESS && can != 0) {
                    caps_.supports_p2p = true;
                    break;
                }
            }
        }
        cc_major_                   = cc_maj;

        if (cuCtxCreate_(&ctx_, 0, dev_) != CUDA_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "cuCtxCreate failed");
        }
        if (cuStreamCreate_(&stream_, 0) != CUDA_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "cuStreamCreate failed");
        }

        // Compile embedded CUDA kernels to PTX via NVRTC with on-disk PTX cache for instant startup
        std::string native_arch = "compute_" + std::to_string(cc_maj) + std::to_string(cc_min);
        const std::vector<std::string> arch_candidates = {native_arch, "compute_89", "compute_80", "compute_75"};
        const std::string kernel_src = build_cuda_kernel_source();

        auto fnv1a64 = [](std::string_view s, std::string_view tag) -> std::string {
            std::uint64_t h = 14695981039346656037ULL;
            auto mix = [&](std::string_view v) {
                for (unsigned char ch : v) { h ^= ch; h *= 1099511628211ULL; }
            };
            mix(s); mix("|"); mix(tag);
            char hex[17] = {};
            std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
            return std::string(hex);
        };

        std::filesystem::path cache_dir;
        {
            std::error_code ec;
            cache_dir = std::filesystem::temp_directory_path(ec) / "drex_ptx_cache";
        }
        const std::filesystem::path cache_file = cache_dir.empty() ? std::filesystem::path{}
            : (cache_dir / ("drex_cuda_" + native_arch + "_" + fnv1a64(kernel_src, native_arch) + ".ptx"));

        std::string ptx;
        bool loaded_cached = false;
        if (!cache_file.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(cache_file, ec)) {
                std::ifstream ifs(cache_file, std::ios::binary);
                if (ifs) {
                    ptx.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    if (!ptx.empty() && ptx.back() != '\0') ptx.push_back('\0');
                    if (ptx.size() > 64 && cuModuleLoadData_(&mod_, ptx.c_str()) == CUDA_SUCCESS) {
                        loaded_cached = true;
                    } else {
                        ptx.clear();
                        mod_ = nullptr;
                    }
                }
            }
        }

        if (!loaded_cached) {
            nvrtcProgram prog = nullptr;
            bool compiled = false;
            for (const auto& arch_name : arch_candidates) {
                if (nvrtcCreateProgram_(&prog, kernel_src.c_str(), "drex_cuda.cu", 0, nullptr, nullptr) != 0) {
                    shutdown_locked();
                    return fail(ErrorCode::InternalError, "nvrtcCreateProgram failed");
                }
                std::string arch_opt = "--gpu-architecture=" + arch_name;
                const char* opts[] = {arch_opt.c_str(), "--use_fast_math"};
                if (nvrtcCompileProgram_(prog, 2, opts) == 0) {
                    compiled = true;
                    break;
                }
                nvrtcDestroyProgram_(&prog);
                prog = nullptr;
            }
            if (!compiled || !prog) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "nvrtcCompileProgram failed");
            }
            std::size_t ptx_sz = 0;
            nvrtcGetPTXSize_(prog, &ptx_sz);
            ptx.assign(ptx_sz, '\0');
            nvrtcGetPTX_(prog, ptx.data());
            nvrtcDestroyProgram_(&prog);

            if (cuModuleLoadData_(&mod_, ptx.c_str()) != CUDA_SUCCESS) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "cuModuleLoadData failed");
            }
            if (!cache_file.empty() && ptx.size() > 64) {
                std::error_code ec;
                std::filesystem::create_directories(cache_dir, ec);
                auto tmp_ptx = cache_file;
                tmp_ptx += ".tmp";
                {
                    std::ofstream ofs(tmp_ptx, std::ios::binary | std::ios::trunc);
                    if (ofs) {
                        ofs.write(ptx.data(), static_cast<std::streamsize>(ptx.size()));
                        ofs.flush();
                    }
                }
                std::filesystem::rename(tmp_ptx, cache_file, ec);
                if (ec) {
                    std::error_code ec2;
                    std::filesystem::remove(cache_file, ec2);
                    ec.clear();
                    std::filesystem::rename(tmp_ptx, cache_file, ec);
                    if (ec) std::filesystem::remove(tmp_ptx, ec2);
                }
            }
        }
        cuModuleGetFunction_(&f_nop_, mod_, "drex_nop");
        cuModuleGetFunction_(&f_bw_, mod_, "drex_bw_stream");
        cuModuleGetFunction_(&f_bf16_, mod_, "drex_gemm_bf16");
        cuModuleGetFunction_(&f_bf16_tiled_, mod_, "drex_gemm_bf16_tiled");
        cuModuleGetFunction_(&f_q8_, mod_, "drex_gemm_q8_0");
        cuModuleGetFunction_(&f_q4_, mod_, "drex_gemm_q4_0");
        cuModuleGetFunction_(&f_q5_0_, mod_, "drex_gemm_q5_0");
        cuModuleGetFunction_(&f_q4_k_, mod_, "drex_gemm_q4_k");
        cuModuleGetFunction_(&f_q5_k_, mod_, "drex_gemm_q5_k");
        cuModuleGetFunction_(&f_q6_k_, mod_, "drex_gemm_q6_k");
        cuModuleGetFunction_(&f_flash_gqa_, mod_, "drex_flash_gqa_bf16");

        cuModuleGetFunction_(&f_quant_x_q8_, mod_, "drex_quantize_x_q8_1");
        cuModuleGetFunction_(&f_q8_dp4a_, mod_, "drex_gemv_q8_0_dp4a");
        cuModuleGetFunction_(&f_q4_dp4a_, mod_, "drex_gemv_q4_0_dp4a");
        cuModuleGetFunction_(&f_q5_0_dp4a_, mod_, "drex_gemv_q5_0_dp4a");
        cuModuleGetFunction_(&f_q4_k_dp4a_, mod_, "drex_gemv_q4_k_dp4a");
        cuModuleGetFunction_(&f_q5_k_dp4a_, mod_, "drex_gemv_q5_k_dp4a");
        cuModuleGetFunction_(&f_q6_k_dp4a_, mod_, "drex_gemv_q6_k_dp4a");

        cuModuleGetFunction_(&f_tc_bf16_, mod_, "drex_tc_gemm_bf16");
        cuModuleGetFunction_(&f_tc_q8_, mod_, "drex_tc_gemm_q8_0");
        cuModuleGetFunction_(&f_tc_q4_, mod_, "drex_tc_gemm_q4_0");
        cuModuleGetFunction_(&f_tc_q5_0_, mod_, "drex_tc_gemm_q5_0");
        cuModuleGetFunction_(&f_tc_q4_k_, mod_, "drex_tc_gemm_q4_k");
        cuModuleGetFunction_(&f_tc_q5_k_, mod_, "drex_tc_gemm_q5_k");
        cuModuleGetFunction_(&f_tc_q6_k_, mod_, "drex_tc_gemm_q6_k");

        cuModuleGetFunction_(&f_dequant_q8_, mod_, "drex_dequant_q8_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4_, mod_, "drex_dequant_q4_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q5_0_, mod_, "drex_dequant_q5_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4_k_, mod_, "drex_dequant_q4_k_to_bf16");
        cuModuleGetFunction_(&f_dequant_q5_k_, mod_, "drex_dequant_q5_k_to_bf16");
        cuModuleGetFunction_(&f_dequant_q6_k_, mod_, "drex_dequant_q6_k_to_bf16");
        cuModuleGetFunction_(&f_f16_, mod_, "drex_gemm_f16");
        cuModuleGetFunction_(&f_f16_rows_, mod_, "drex_gemv_f16_rows");
        cuModuleGetFunction_(&f_fp8_, mod_, "drex_gemm_fp8_e4m3");
        cuModuleGetFunction_(&f_int8_, mod_, "drex_gemm_int8_scaled");
        cuModuleGetFunction_(&f_q4_1_, mod_, "drex_gemm_q4_1");
        cuModuleGetFunction_(&f_q5_1_, mod_, "drex_gemm_q5_1");
        cuModuleGetFunction_(&f_q2_k_, mod_, "drex_gemm_q2_k");
        cuModuleGetFunction_(&f_q3_k_, mod_, "drex_gemm_q3_k");
        cuModuleGetFunction_(&f_iq4_nl_, mod_, "drex_gemm_iq4_nl");
        cuModuleGetFunction_(&f_iq4_xs_, mod_, "drex_gemm_iq4_xs");
        cuModuleGetFunction_(&f_dequant_f16_, mod_, "drex_dequant_f16_to_bf16");
        cuModuleGetFunction_(&f_dequant_fp8_, mod_, "drex_dequant_fp8_to_bf16");
        cuModuleGetFunction_(&f_dequant_int8_, mod_, "drex_dequant_int8_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4_1_, mod_, "drex_dequant_q4_1_to_bf16");
        cuModuleGetFunction_(&f_dequant_q5_1_, mod_, "drex_dequant_q5_1_to_bf16");
        cuModuleGetFunction_(&f_dequant_q2_k_, mod_, "drex_dequant_q2_k_to_bf16");
        cuModuleGetFunction_(&f_dequant_q3_k_, mod_, "drex_dequant_q3_k_to_bf16");
        cuModuleGetFunction_(&f_dequant_iq4_nl_, mod_, "drex_dequant_iq4_nl_to_bf16");
        cuModuleGetFunction_(&f_dequant_iq4_xs_, mod_, "drex_dequant_iq4_xs_to_bf16");
        cuModuleGetFunction_(&f_add_bias_bf16_, mod_, "drex_add_bias_bf16");

        cuModuleGetFunction_(&f_rmsnorm_, mod_, "drex_rmsnorm_bf16");
        cuModuleGetFunction_(&f_fused_res_norm_, mod_, "drex_fused_res_rmsnorm_bf16");
        cuModuleGetFunction_(&f_res_add_, mod_, "drex_residual_add_bf16");
        cuModuleGetFunction_(&f_rope_kv_, mod_, "drex_rope_kv_scatter_bf16");
        cuModuleGetFunction_(&f_tensor_attention_, mod_, "drex_tensor_attention");
        cuModuleGetFunction_(&f_warp_attention_, mod_, "drex_warp_attention");
        cuModuleGetFunction_(&f_flash_gqa_res_, mod_, "drex_flash_gqa_resident_bf16");
        cuModuleGetFunction_(&f_swiglu_, mod_, "drex_swiglu_inplace_bf16");
        cuModuleGetFunction_(&f_gather_last_, mod_, "drex_gather_last_rows_bf16");
        cuModuleGetFunction_(&f_argmax_s1_, mod_, "drex_argmax_stage1_bf16");
        cuModuleGetFunction_(&f_argmax_s2_, mod_, "drex_argmax_stage2");
        cuModuleGetFunction_(&f_bf16_to_f32_, mod_, "drex_bf16_to_f32");

        cuModuleGetFunction_(&f_fused_qkv_bf16_,  mod_, "drex_fused_qkv_bf16");
        cuModuleGetFunction_(&f_fused_qkv_q8_,    mod_, "drex_fused_qkv_q8_0");
        cuModuleGetFunction_(&f_fused_qkv_q4_,    mod_, "drex_fused_qkv_q4_0");
        cuModuleGetFunction_(&f_fused_qkv_q4_k_,  mod_, "drex_fused_qkv_q4_k");
        cuModuleGetFunction_(&f_fused_qkv_q5_k_,  mod_, "drex_fused_qkv_q5_k");
        cuModuleGetFunction_(&f_fused_qkv_q6_k_,  mod_, "drex_fused_qkv_q6_k");
        cuModuleGetFunction_(&f_fused_gu_bf16_,   mod_, "drex_fused_gate_up_swiglu_bf16");
        cuModuleGetFunction_(&f_fused_gu_q8_,     mod_, "drex_fused_gate_up_swiglu_q8_0");
        cuModuleGetFunction_(&f_fused_gu_q4_,     mod_, "drex_fused_gate_up_swiglu_q4_0");
        cuModuleGetFunction_(&f_fused_gu_q4_k_,   mod_, "drex_fused_gate_up_swiglu_q4_k");
        cuModuleGetFunction_(&f_fused_gu_q5_k_,   mod_, "drex_fused_gate_up_swiglu_q5_k");
        cuModuleGetFunction_(&f_fused_gu_q6_k_,   mod_, "drex_fused_gate_up_swiglu_q6_k");
        cuModuleGetFunction_(&f_rope_kv_qkv_,     mod_, "drex_rope_kv_scatter_qkv");
        cuModuleGetFunction_(&f_rope_kv_paged_,   mod_, "drex_rope_kv_scatter_paged");
        cuModuleGetFunction_(&f_flash_split_kv_,  mod_, "drex_flash_decoding_split_kv");
        cuModuleGetFunction_(&f_flash_reduce_,    mod_, "drex_flash_decoding_reduce");
        cuModuleGetFunction_(&f_split_q_gate_,    mod_, "drex_split_q_gate_bf16");
        cuModuleGetFunction_(&f_apply_attn_gate_, mod_, "drex_apply_attn_gate_bf16");
        cuModuleGetFunction_(&f_geglu_,           mod_, "drex_geglu_bf16");
        cuModuleGetFunction_(&f_softcap_f32_,     mod_, "drex_softcap_f32");
        cuModuleGetFunction_(&f_rmsnorm_inplace_, mod_, "drex_rmsnorm_inplace_bf16");

        // High-bandwidth vectorized GEMV / aligned-repack / FA2 TC / GQA FlashDecode kernels
        cuModuleGetFunction_(&f_bf16_v4_r1_,       mod_, "drex_gemv_bf16_vec4_r1");
        cuModuleGetFunction_(&f_bf16_v4_r2_,       mod_, "drex_gemv_bf16_vec4_r2");
        cuModuleGetFunction_(&f_bf16_v4_r4_,       mod_, "drex_gemv_bf16_vec4_r4");
        cuModuleGetFunction_(&f_bf16_sk2_,         mod_, "drex_gemv_bf16_splitk_w2");
        cuModuleGetFunction_(&f_bf16_sk4_,         mod_, "drex_gemv_bf16_splitk_w4");
        cuModuleGetFunction_(&f_fused_gu_bf16_v4_, mod_, "drex_fused_gu_swiglu_bf16_vec4");

        cuModuleGetFunction_(&f_repack_q8a_,       mod_, "drex_repack_q8_0_aligned");
        cuModuleGetFunction_(&f_q8a_r1_,           mod_, "drex_gemv_q8a_dp4a_r1");
        cuModuleGetFunction_(&f_q8a_r2_,           mod_, "drex_gemv_q8a_dp4a_r2");
        cuModuleGetFunction_(&f_q8a_r4_,           mod_, "drex_gemv_q8a_dp4a_r4");
        cuModuleGetFunction_(&f_q8a_sk2_,          mod_, "drex_gemv_q8a_dp4a_splitk2");
        cuModuleGetFunction_(&f_q8a_sk4_,          mod_, "drex_gemv_q8a_dp4a_splitk4");
        cuModuleGetFunction_(&f_fused_gu_q8a_,     mod_, "drex_fused_gu_swiglu_q8a_dp4a");
        cuModuleGetFunction_(&f_dequant_q8a_,      mod_, "drex_dequant_q8a_to_bf16");

        cuModuleGetFunction_(&f_q4k_v4_r1_,        mod_, "drex_gemv_q4k_vec4_r1");
        cuModuleGetFunction_(&f_q4k_v4_r2_,        mod_, "drex_gemv_q4k_vec4_r2");
        cuModuleGetFunction_(&f_q4k_v4_sk2_,       mod_, "drex_gemv_q4k_vec4_splitk2");
        cuModuleGetFunction_(&f_q4k_v4_sk4_,       mod_, "drex_gemv_q4k_vec4_splitk4");
        cuModuleGetFunction_(&f_fused_gu_q4k_v4_,  mod_, "drex_fused_gu_swiglu_q4k_vec4");
        cuModuleGetFunction_(&f_dequant_q4k_v2_,   mod_, "drex_dequant_q4k_to_bf16_v2");

        cuModuleGetFunction_(&f_repack_q6ka_,      mod_, "drex_repack_q6_k_aligned");
        cuModuleGetFunction_(&f_q6ka_r1_,          mod_, "drex_gemv_q6ka_dp4a_r1");
        cuModuleGetFunction_(&f_q6ka_r2_,          mod_, "drex_gemv_q6ka_dp4a_r2");
        cuModuleGetFunction_(&f_q6ka_sk2_,         mod_, "drex_gemv_q6ka_dp4a_splitk2");
        cuModuleGetFunction_(&f_q6ka_sk4_,         mod_, "drex_gemv_q6ka_dp4a_splitk4");
        cuModuleGetFunction_(&f_dequant_q6ka_,     mod_, "drex_dequant_q6ka_to_bf16");

        if (cc_major_ >= 8) {
            cuModuleGetFunction_(&f_fa2_d128_32x32_,       mod_, "drex_fa2_tc_d128_32x32");
            cuModuleGetFunction_(&f_fa2_d128_64x32_,       mod_, "drex_fa2_tc_d128_64x32");
            cuModuleGetFunction_(&f_fa2_d128_64x64_,       mod_, "drex_fa2_tc_d128_64x64");
            cuModuleGetFunction_(&f_fa2_d128_64x64_causal_,      mod_, "drex_fa2_tc_d128_64x64_causal");
            cuModuleGetFunction_(&f_fa2_d128_128x64_4w_,         mod_, "drex_fa2_tc_d128_128x64_4w");
            cuModuleGetFunction_(&f_fa2_d128_128x64_4w_causal_,  mod_, "drex_fa2_tc_d128_128x64_4w_causal");
            cuModuleGetFunction_(&f_fa2_d64_64x32_,              mod_, "drex_fa2_tc_d64_64x32");
            cuModuleGetFunction_(&f_fa2_d64_64x64_,              mod_, "drex_fa2_tc_d64_64x64");
            cuModuleGetFunction_(&f_fa2_d64_128x64_,             mod_, "drex_fa2_tc_d64_128x64");
            cuModuleGetFunction_(&f_fa2_d256_32x32_,             mod_, "drex_fa2_tc_d256_32x32");
            cuModuleGetFunction_(&f_fa2_d256_64x32_,             mod_, "drex_fa2_tc_d256_64x32");
            cuModuleGetFunction_(&f_fa2_d256_64x64_,             mod_, "drex_fa2_tc_d256_64x64");
            if (cuFuncSetAttribute_) {
                if (f_fa2_d128_64x64_) {
                    (void)cuFuncSetAttribute_(f_fa2_d128_64x64_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536);
                    (void)cuFuncSetAttribute_(f_fa2_d128_64x64_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                }
                if (f_fa2_d128_64x64_causal_) {
                    (void)cuFuncSetAttribute_(f_fa2_d128_64x64_causal_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536);
                    (void)cuFuncSetAttribute_(f_fa2_d128_64x64_causal_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                }
                if (f_fa2_d128_128x64_4w_) {
                    (void)cuFuncSetAttribute_(f_fa2_d128_128x64_4w_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304);
                    (void)cuFuncSetAttribute_(f_fa2_d128_128x64_4w_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                }
                if (f_fa2_d128_128x64_4w_causal_) {
                    (void)cuFuncSetAttribute_(f_fa2_d128_128x64_4w_causal_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304);
                    (void)cuFuncSetAttribute_(f_fa2_d128_128x64_4w_causal_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                }
                if (f_fa2_d256_32x32_) {
                    (void)cuFuncSetAttribute_(f_fa2_d256_32x32_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152);
                    (void)cuFuncSetAttribute_(f_fa2_d256_32x32_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                }
                if (f_fa2_d256_64x32_) {
                    if (cuFuncSetAttribute_(f_fa2_d256_64x32_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536) != CUDA_SUCCESS) {
                        f_fa2_d256_64x32_ = nullptr;
                    } else {
                        (void)cuFuncSetAttribute_(f_fa2_d256_64x32_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                    }
                }
                if (f_fa2_d256_64x64_) {
                    if (cuFuncSetAttribute_(f_fa2_d256_64x64_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304) != CUDA_SUCCESS) {
                        f_fa2_d256_64x64_ = nullptr;
                    } else {
                        (void)cuFuncSetAttribute_(f_fa2_d256_64x64_, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                    }
                }
            }
        }
        cuModuleGetFunction_(&f_flash_dec_gqa_v2_, mod_, "drex_flash_decode_gqa_v2");
        cuModuleGetFunction_(&f_flash_red_v2_,     mod_, "drex_flash_decode_reduce_v2");
        cuModuleGetFunction_(&f_rmsnorm_v4_,       mod_, "drex_rmsnorm_bf16_vec4");
        cuModuleGetFunction_(&f_fused_rn_v4_,      mod_, "drex_fused_res_rmsnorm_bf16_vec4");
        cuModuleGetFunction_(&f_swiglu_packed_v4_, mod_, "drex_swiglu_packed_bf16_vec4");
        cuModuleGetFunction_(&f_add_bias_v4_,      mod_, "drex_add_bias_bf16_vec4");
        cuModuleGetFunction_(&f_rope_kv_packed_,      mod_, "drex_rope_kv_scatter_packed_qkv");
        cuModuleGetFunction_(&f_rope_kv_packed_fast_, mod_, "drex_rope_kv_scatter_packed_qkv_fast");
        cuModuleGetFunction_(&f_embed_bf16_,       mod_, "drex_embed_lookup_bf16");
        cuModuleGetFunction_(&f_embed_q8a_,        mod_, "drex_embed_lookup_q8a");
        cuModuleGetFunction_(&f_embed_q6ka_,       mod_, "drex_embed_lookup_q6ka");
        cuModuleGetFunction_(&f_embed_f16_,        mod_, "drex_embed_lookup_f16");
        cuModuleGetFunction_(&f_embed_q4a_,        mod_, "drex_embed_lookup_q4a");

        cuModuleGetFunction_(&f_f16_v4_r1_,        mod_, "drex_gemv_f16_vec4_r1");
        cuModuleGetFunction_(&f_f16_v4_r2_,        mod_, "drex_gemv_f16_vec4_r2");
        cuModuleGetFunction_(&f_f16_v4_r4_,        mod_, "drex_gemv_f16_vec4_r4");
        cuModuleGetFunction_(&f_f16_sk2_,          mod_, "drex_gemv_f16_splitk_w2");
        cuModuleGetFunction_(&f_f16_sk4_,          mod_, "drex_gemv_f16_splitk_w4");
        cuModuleGetFunction_(&f_f16_cs_r2_,        mod_, "drex_gemv_f16_cs_r2");
        cuModuleGetFunction_(&f_f16_cs_k64_,       mod_, "drex_gemv_f16_cs_k64");
        cuModuleGetFunction_(&f_fused_gu_act_f16_, mod_, "drex_fused_gu_act_f16_vec4");
        cuModuleGetFunction_(&f_bf16_to_f16_v4_,   mod_, "drex_bf16_to_f16_vec4");
        cuModuleGetFunction_(&f_f16_to_bf16_inp_v4_, mod_, "drex_f16_to_bf16_inplace_vec4");
        cuModuleGetFunction_(&f_all_finite_,       mod_, "drex_all_finite");

        cuModuleGetFunction_(&f_bf16_cs_r2_,       mod_, "drex_gemv_bf16_cs_r2");
        cuModuleGetFunction_(&f_bf16_cs_k64_,      mod_, "drex_gemv_bf16_cs_k64");
        cuModuleGetFunction_(&f_q8a_cs_r2_,        mod_, "drex_gemv_q8a_dp4a_cs_r2");
        cuModuleGetFunction_(&f_q8a_cs_k64_,       mod_, "drex_gemv_q8a_dp4a_cs_k64");
        cuModuleGetFunction_(&f_fused_gu_act_q8a_, mod_, "drex_fused_gu_act_q8a_dp4a");
        cuModuleGetFunction_(&f_dequant_q8a_f16_,  mod_, "drex_dequant_q8a_to_f16");

        cuModuleGetFunction_(&f_repack_q4a_,       mod_, "drex_repack_q4_0_aligned");
        cuModuleGetFunction_(&f_q4a_r1_,           mod_, "drex_gemv_q4a_dp4a_r1");
        cuModuleGetFunction_(&f_q4a_r2_,           mod_, "drex_gemv_q4a_dp4a_r2");
        cuModuleGetFunction_(&f_q4a_r4_,           mod_, "drex_gemv_q4a_dp4a_r4");
        cuModuleGetFunction_(&f_q4a_sk2_,          mod_, "drex_gemv_q4a_dp4a_splitk2");
        cuModuleGetFunction_(&f_q4a_sk4_,          mod_, "drex_gemv_q4a_dp4a_splitk4");
        cuModuleGetFunction_(&f_q4a_cs_r2_,        mod_, "drex_gemv_q4a_dp4a_cs_r2");
        cuModuleGetFunction_(&f_q4a_cs_k64_,       mod_, "drex_gemv_q4a_dp4a_cs_k64");
        cuModuleGetFunction_(&f_fused_gu_act_q4a_, mod_, "drex_fused_gu_act_q4a_dp4a");
        cuModuleGetFunction_(&f_dequant_q4a_,      mod_, "drex_dequant_q4a_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4a_f16_,  mod_, "drex_dequant_q4a_to_f16");

        cuModuleGetFunction_(&f_build_screen_q4a_,   mod_, "drex_build_screen_to_q4a");
        cuModuleGetFunction_(&f_quant_x_q8_norms_,   mod_, "drex_quant_x_q8_with_norms");
        cuModuleGetFunction_(&f_screen_lm_head_q4a_, mod_, "drex_screen_lm_head_q4a");
        cuModuleGetFunction_(&f_screen_pick_lb_,     mod_, "drex_screen_pick_lb");
        cuModuleGetFunction_(&f_screen_verify_,      mod_, "drex_screen_verify");
        cuModuleGetFunction_(&f_build_screen_q8a_,   mod_, "drex_build_screen_to_q8a");
        cuModuleGetFunction_(&f_screen_lm_head_q8a_, mod_, "drex_screen_lm_head_q8a");

        cuModuleGetFunction_(&f_f16_cs_r1_,          mod_, "drex_gemv_f16_cs_r1");
        cuModuleGetFunction_(&f_bf16_cs_r1_,         mod_, "drex_gemv_bf16_cs_r1");
        cuModuleGetFunction_(&f_f16_cs_r4_,          mod_, "drex_gemv_f16_cs_r4");
        cuModuleGetFunction_(&f_bf16_cs_r4_,         mod_, "drex_gemv_bf16_cs_r4");
        cuModuleGetFunction_(&f_q8a_cs_r4_,          mod_, "drex_gemv_q8a_dp4a_cs_r4");
        cuModuleGetFunction_(&f_q4a_cs_r4_,          mod_, "drex_gemv_q4a_dp4a_cs_r4");

        cuModuleGetFunction_(&f_quant_x_q8a_,        mod_, "drex_quantize_x_q8_aligned");
        cuModuleGetFunction_(&f_quant_tiles_, mod_, "drex_quant_tiles");
        for (int f = 0; f < 2; ++f)
            for (int m = 0; m < 3; ++m)
                for (int k = 0; k < 3; ++k) {
                    const std::string name = std::string(f ? "drex_tiles_q8_" : "drex_tiles_q4_") + std::to_string(16 << m) + "_" + std::to_string(1 << k);
                    if (cuModuleGetFunction_(&f_tiles_[f][m][k], mod_, name.c_str()) != CUDA_SUCCESS) f_tiles_[f][m][k] = nullptr;
                }
        for (int f = 0; f < 4; ++f)
            for (int m = 0; m < 4; ++m)
                for (int r = 0; r < 3; ++r) {
                    static constexpr const char* kFormat[] = {"q4", "q8", "f16", "bf16"};
                    const std::string name = std::string("drex_few_rows_") + kFormat[f] + "_" + std::to_string(2 << m) + "_" + std::to_string(1 << r);
                    if (cuModuleGetFunction_(&f_few_rows_[f][m][r], mod_, name.c_str()) != CUDA_SUCCESS) f_few_rows_[f][m][r] = nullptr;
                }
        cuModuleGetFunction_(&f_glu_quant_q8a_,      mod_, "drex_glu_quant_q8_aligned");
        if (cc_major_ >= 8) {
            cuModuleGetFunction_(&f_imma_q8a_32x64_,  mod_, "drex_imma_q8a_32x64_s3");
            cuModuleGetFunction_(&f_imma_q8a_64x64_,  mod_, "drex_imma_q8a_64x64_s3");
            cuModuleGetFunction_(&f_imma_q8a_64x128_, mod_, "drex_imma_q8a_64x128_s3");
            cuModuleGetFunction_(&f_imma_q8a_128x64_, mod_, "drex_imma_q8a_128x64_s3");
            cuModuleGetFunction_(&f_imma_q4a_32x64_,  mod_, "drex_imma_q4a_32x64_s3");
            cuModuleGetFunction_(&f_imma_q4a_64x64_,  mod_, "drex_imma_q4a_64x64_s3");
            cuModuleGetFunction_(&f_imma_q4a_64x128_, mod_, "drex_imma_q4a_64x128_s3");
            cuModuleGetFunction_(&f_imma_q4a_128x64_, mod_, "drex_imma_q4a_128x64_s3");
            cuModuleGetFunction_(&f_imma_q8a_64x128_8w_,  mod_, "drex_imma_q8a_64x128_8w");
            cuModuleGetFunction_(&f_imma_q8a_128x128_8w_, mod_, "drex_imma_q8a_128x128_8w");
            cuModuleGetFunction_(&f_imma_q4a_64x128_8w_,  mod_, "drex_imma_q4a_64x128_8w");
            cuModuleGetFunction_(&f_imma_q4a_128x128_8w_, mod_, "drex_imma_q4a_128x128_8w");
            if (cuFuncSetAttribute_) {
                for (CUfunction fn : {f_imma_q8a_64x128_8w_, f_imma_q8a_128x128_8w_, f_imma_q4a_64x128_8w_, f_imma_q4a_128x128_8w_}) {
                    if (fn) {
                        (void)cuFuncSetAttribute_(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152);
                        (void)cuFuncSetAttribute_(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
                    }
                }
            }
        }
        cuModuleGetFunction_(&f_fused_nrn_v4_,        mod_, "drex_fused_norm_res_norm_bf16_vec4");
        cuModuleGetFunction_(&f_bf16_to_f32_v4_,      mod_, "drex_bf16_to_f32_vec4");
        cuModuleGetFunction_(&f_f32_to_bf16_v4_,      mod_, "drex_f32_to_bf16_vec4");
        cuModuleGetFunction_(&f_embed_q8a_f32_,       mod_, "drex_embed_lookup_q8a_f32");
        cuModuleGetFunction_(&f_rmsnorm_f32_v4_,      mod_, "drex_rmsnorm_f32_to_bf16_v4");
        cuModuleGetFunction_(&f_fused_rn_f32_v4_,     mod_, "drex_fused_res_rmsnorm_f32_v4");
        cuModuleGetFunction_(&f_fused_nrn_f32_v4_,    mod_, "drex_fused_norm_res_norm_f32_v4");
        cuModuleGetFunction_(&f_res_add_f32_bf16_,    mod_, "drex_residual_add_f32_bf16");
        cuModuleGetFunction_(&f_gather_last_f32_rn_,  mod_, "drex_gather_last_f32_rmsnorm_bf16");
        cuModuleGetFunction_(&f_rope_kv_packed_qknorm_, mod_, "drex_rope_kv_scatter_packed_qknorm_fast");

        if (!f_nop_ || !f_bw_ || !f_bf16_ || !f_bf16_tiled_ || !f_q8_ || !f_q4_ || !f_q5_0_ || !f_q4_k_ || !f_q6_k_) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "cuModuleGetFunction failed");
        }

        if (h_cublas_ && cublasCreate_v2_ && cublasSetStream_v2_ && cublasGemmEx_ && f_add_bias_bf16_) {
            if (cublasCreate_v2_(&cublas_) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream_v2_(cublas_, stream_);
                if (cublasSetMathMode_) cublasSetMathMode_(cublas_, CUBLAS_TENSOR_OP_MATH);
                cublas_ready_ = true;
            } else {
                cublas_ = nullptr;
            }
        }
        if (h_cublaslt_ && cublasLtCreate_ && cublasLtMatmul_ && cublasLtMatmulAlgoGetHeuristic_) {
            if (cublasLtCreate_(&cublaslt_) == CUBLAS_STATUS_SUCCESS) {
                const std::size_t ws_bytes = 32u * 1024u * 1024u;
                if (cuMemAlloc_(&cublaslt_ws_, ws_bytes) == CUDA_SUCCESS) {
                    cublaslt_ws_size_ = ws_bytes;
                } else {
                    cublaslt_ws_ = 0;
                    cublaslt_ws_size_ = 0;
                }
                cublaslt_ready_ = true;
            } else {
                cublaslt_ = nullptr;
            }
        }

        caps_.supports_graph_exec = (cuStreamBeginCapture_ != nullptr && cuStreamEndCapture_ != nullptr &&
                                     (cuGraphInstantiateFlags_ != nullptr || cuGraphInstantiate_v2_ != nullptr) &&
                                     cuGraphLaunch_ != nullptr);
        caps_.available = true;
        available_      = true;
        return {};
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();
    }

    std::size_t free_memory_bytes() const noexcept override {
        if (!available_) return caps_.global_mem_mb * 1024ull * 1024ull;
        if (cuMemGetInfo_) {
            cuCtxSetCurrent_(ctx_);
            std::size_t free_b = 0, total_b = 0;
            if (cuMemGetInfo_(&free_b, &total_b) == CUDA_SUCCESS && free_b > 0) {
                return free_b;
            }
        }
        return caps_.global_mem_mb * 1024ull * 1024ull;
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

        const bool use_cublas_bench = (cublas_ready_ && M >= 8);
        unsigned int uM  = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(N),
                     uK  = static_cast<unsigned int>(K), uRb = 0;
        int hb = 0;
        void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uRb, &hb};
        CUfunction bench_fn = f_bf16_;
        unsigned int bx = 128u, by = 1u, gx = (uN + 3u) / 4u, gy = uM;
        if (M >= 8 && cc_major_ >= 8 && (K % 32) == 0 && f_tc_bf16_) {
            bench_fn = f_tc_bf16_;
            bx = 128u; by = 1u;
            gx = (uN + 63u) / 64u;
            gy = (uM + 63u) / 64u;
        } else if (M >= 8 && f_bf16_tiled_) {
            bench_fn = f_bf16_tiled_;
            bx = 16u; by = 16u;
            gx = (uN + 15u) / 16u;
            gy = (uM + 15u) / 16u;
        }

        if (use_cublas_bench) {
            run_cublas_bf16_gemm(dX, dW, dB, dY, M, N, N, K, 0, false);
        } else {
            cuLaunchKernel_(bench_fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr);
        }
        cuStreamSynchronize_(stream_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            if (use_cublas_bench) {
                run_cublas_bf16_gemm(dX, dW, dB, dY, M, N, N, K, 0, false);
            } else {
                cuLaunchKernel_(bench_fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr);
            }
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

    Result<double> bench_quant_prefill_gflops(
        WeightFormat fmt, std::size_t M, std::size_t N, std::size_t K, int iters) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        if (M == 0 || N == 0 || K == 0) return fail(ErrorCode::InvalidArgument, "Invalid shape");
        std::size_t blk_e = 1, blk_b = 2;
        if (fmt == WeightFormat::F16 || fmt == WeightFormat::BF16) { blk_e = 1; blk_b = 2; }
        else if (fmt == WeightFormat::GGUF_Q8_0) { blk_e = 32; blk_b = 34; }
        else if (fmt == WeightFormat::GGUF_Q4_0) { blk_e = 32; blk_b = 18; }
        else if (fmt == WeightFormat::GGUF_Q5_0) { blk_e = 32; blk_b = 22; }
        else if (fmt == WeightFormat::GGUF_Q4_K) { blk_e = 256; blk_b = 144; }
        else if (fmt == WeightFormat::GGUF_Q5_K) { blk_e = 256; blk_b = 176; }
        else if (fmt == WeightFormat::GGUF_Q6_K) { blk_e = 256; blk_b = 210; }
        else return fail(ErrorCode::UnsupportedDtype, "CUDA bench_quant_prefill_gflops unsupported dtype");
        if ((K % blk_e) != 0) return fail(ErrorCode::InvalidDimension, "K not divisible by block size");

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);
        const std::size_t w_bytes = N * (K / blk_e) * blk_b;
        std::vector<std::uint8_t> hW(w_bytes, 0);
        if (fmt == WeightFormat::F16 || fmt == WeightFormat::BF16) {
            for (std::size_t i = 0; i + 1 < w_bytes; i += 2) { hW[i] = 0x00u; hW[i + 1] = 0x3Cu; }
        } else if (fmt == WeightFormat::GGUF_Q6_K) {
            for (std::size_t off = 208; off + 1 < w_bytes; off += 210) { hW[off] = 0x66u; hW[off + 1] = 0x2Eu; }
        } else {
            for (std::size_t off = 0; off + 1 < w_bytes; off += blk_b) { hW[off] = 0x66u; hW[off + 1] = 0x2Eu; }
        }
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        CUdeviceptr dX = 0, dW = 0, dB = 0, dY = 0;
        if (cuMemAlloc_(&dX, M * K * sizeof(bf16)) != CUDA_SUCCESS ||
            cuMemAlloc_(&dW, w_bytes) != CUDA_SUCCESS ||
            cuMemAlloc_(&dB, 16) != CUDA_SUCCESS ||
            cuMemAlloc_(&dY, M * N * sizeof(bf16)) != CUDA_SUCCESS) {
            if (dX) cuMemFree_(dX);
            if (dW) cuMemFree_(dW);
            if (dB) cuMemFree_(dB);
            if (dY) cuMemFree_(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA quant bench alloc failed");
        }
        cuMemcpyHtoDAsync_(dX, hX.data(), M * K * sizeof(bf16), stream_);
        cuMemcpyHtoDAsync_(dW, hW.data(), w_bytes, stream_);
        cuStreamSynchronize_(stream_);

        // Benchmark the fastest resident prefill kernel available for each format (native FP16 cuBLAS / 8w IMMA / cuBLAS BF16)
        const int reps = std::max(1, iters);
        double sec = 0.0;
        bool ok = false;
        if (fmt == WeightFormat::F16 && cublas_ready_ && (K % 8) == 0 && (N % 8) == 0) {
            ok = run_cublas_f16_gemm(dX, dW, dY, M, N, N, K, true);
            cuStreamSynchronize_(stream_);
            if (ok) {
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    if (!run_cublas_f16_gemm(dX, dW, dY, M, N, N, K, true)) { ok = false; break; }
                }
                cuStreamSynchronize_(stream_);
                auto t1 = std::chrono::steady_clock::now();
                sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
            }
        } else if ((fmt == WeightFormat::GGUF_Q8_0 || fmt == WeightFormat::GGUF_Q4_0) &&
                   cc_major_ >= 8 && (K % 64) == 0 && f_quant_x_q8a_ &&
                   ((fmt == WeightFormat::GGUF_Q8_0 && f_repack_q8a_ && f_imma_q8a_128x128_8w_) ||
                    (fmt == WeightFormat::GGUF_Q4_0 && f_repack_q4a_ && f_imma_q4a_128x128_8w_))) {
            const std::size_t nb = K >> 5;
            CUdeviceptr dXq = 0, dXsc = 0, dXsum = 0, dWqs = 0, dWsc = 0;
            const std::size_t wqs_b = (fmt == WeightFormat::GGUF_Q8_0) ? (N * K) : (N * (K >> 1));
            if (cuMemAlloc_(&dXq, M * K) == CUDA_SUCCESS &&
                cuMemAlloc_(&dXsc, M * nb * sizeof(float)) == CUDA_SUCCESS &&
                cuMemAlloc_(&dXsum, M * nb * sizeof(float)) == CUDA_SUCCESS &&
                cuMemAlloc_(&dWqs, wqs_b) == CUDA_SUCCESS &&
                cuMemAlloc_(&dWsc, N * nb * sizeof(unsigned short)) == CUDA_SUCCESS) {
                unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(N), uK = static_cast<unsigned int>(K);
                unsigned long long tot_sb = static_cast<unsigned long long>(N) * nb;
                void* rargs[] = {&dW, &dWqs, &dWsc, &uN, &uK};
                CUfunction rfn = (fmt == WeightFormat::GGUF_Q8_0) ? f_repack_q8a_ : f_repack_q4a_;
                cuLaunchKernel_(rfn, static_cast<unsigned int>((tot_sb + 255ull) / 256ull), 1, 1, 256, 1, 1, 0, stream_, rargs, nullptr);
                int need_sum = (fmt == WeightFormat::GGUF_Q4_0) ? 1 : 0, hb = 0;
                unsigned int grid = ((uM + 127u) / 128u) * ((uN + 127u) / 128u);
                unsigned int smem = (fmt == WeightFormat::GGUF_Q8_0)
                    ? (2u * (128u * 64u + 128u * 64u + 256u * 8u))
                    : (2u * (128u * 64u + 128u * 32u + 384u * 8u));
                CUfunction imfn = (fmt == WeightFormat::GGUF_Q8_0) ? f_imma_q8a_128x128_8w_ : f_imma_q4a_128x128_8w_;
                auto run_once = [&]() -> bool {
                    void* qargs[] = {&dX, &dXq, &dXsc, &dXsum, &uM, &uK, &need_sum};
                    if (cuLaunchKernel_(f_quant_x_q8a_, (static_cast<unsigned int>(nb) + 31u) / 32u, uM, 1, 256, 1, 1, 0, stream_, qargs, nullptr) != CUDA_SUCCESS) return false;
                    if (fmt == WeightFormat::GGUF_Q8_0) {
                        void* iargs[] = {&dXq, &dXsc, &dWqs, &dWsc, &dB, &dY, &uM, &uN, &uK, &hb};
                        return cuLaunchKernel_(imfn, grid, 1, 1, 256, 1, 1, smem, stream_, iargs, nullptr) == CUDA_SUCCESS;
                    } else {
                        void* iargs[] = {&dXq, &dXsc, &dXsum, &dWqs, &dWsc, &dB, &dY, &uM, &uN, &uK, &hb};
                        return cuLaunchKernel_(imfn, grid, 1, 1, 256, 1, 1, smem, stream_, iargs, nullptr) == CUDA_SUCCESS;
                    }
                };
                ok = run_once();
                cuStreamSynchronize_(stream_);
                if (ok) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < reps; ++i) { if (!run_once()) { ok = false; break; } }
                    cuStreamSynchronize_(stream_);
                    auto t1 = std::chrono::steady_clock::now();
                    sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
                }
            }
            if (dXq) cuMemFree_(dXq);
            if (dXsc) cuMemFree_(dXsc);
            if (dXsum) cuMemFree_(dXsum);
            if (dWqs) cuMemFree_(dWqs);
            if (dWsc) cuMemFree_(dWsc);
        } else {
            CUfunction fn = f_bf16_;
            bool use_tc = false;
            if (fmt == WeightFormat::F16) fn = f_f16_;
            else if (fmt == WeightFormat::GGUF_Q8_0) { fn = (cc_major_ >= 8 && f_tc_q8_) ? f_tc_q8_ : f_q8_; use_tc = (fn == f_tc_q8_); }
            else if (fmt == WeightFormat::GGUF_Q4_0) { fn = (cc_major_ >= 8 && f_tc_q4_) ? f_tc_q4_ : f_q4_; use_tc = (fn == f_tc_q4_); }
            else if (fmt == WeightFormat::GGUF_Q5_0) { fn = (cc_major_ >= 8 && f_tc_q5_0_) ? f_tc_q5_0_ : f_q5_0_; use_tc = (fn == f_tc_q5_0_); }
            else if (fmt == WeightFormat::GGUF_Q4_K) { fn = (cc_major_ >= 8 && f_tc_q4_k_) ? f_tc_q4_k_ : f_q4_k_; use_tc = (fn == f_tc_q4_k_); }
            else if (fmt == WeightFormat::GGUF_Q5_K) { fn = (cc_major_ >= 8 && f_tc_q5_k_) ? f_tc_q5_k_ : f_q5_k_; use_tc = (fn == f_tc_q5_k_); }
            else if (fmt == WeightFormat::GGUF_Q6_K) { fn = (cc_major_ >= 8 && f_tc_q6_k_) ? f_tc_q6_k_ : f_q6_k_; use_tc = (fn == f_tc_q6_k_); }

            ok = dispatch_gemm_locked(dX, fmt, dW, dB, dY, M, N, K, 0, false, fn, use_tc, false, 1.0f);
            cuStreamSynchronize_(stream_);
            if (ok) {
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    if (!dispatch_gemm_locked(dX, fmt, dW, dB, dY, M, N, K, 0, false, fn, use_tc, false, 1.0f)) { ok = false; break; }
                }
                cuStreamSynchronize_(stream_);
                auto t1 = std::chrono::steady_clock::now();
                sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
            }
        }
        cuMemFree_(dX); cuMemFree_(dW); cuMemFree_(dB); cuMemFree_(dY);
        if (!ok || sec <= 0.0) return fail(ErrorCode::InternalError, "CUDA quant bench failed");
        return (2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) / sec) / 1e9;
    }

    // ---- Schema v6: profile-driven DP4A GEMV cutoff & tensor-core preference ----
    // DP4A GEMV serves M <= dp4a_max_m (probed GEMV->GEMM crossover, clamped to the 4-row
    // pre-quantised activation path the resident engines share); 0 when "fp" won decode.
    std::size_t dp4a_max_m(WeightFormat f) const noexcept {
        const GpuDtypeKernelPolicy* p = tuned_policy(f);
        if (!p) return 4;
        if (p->decode_variant == "fp") return 0;
        return std::clamp<std::size_t>(p->gemv_max_m, 1, 4);
    }
    // Tensor-core MMA kernels for M >= 8 unless the probe measured the SIMT tiles faster
    bool tc_allowed(WeightFormat f) const noexcept {
        const GpuDtypeKernelPolicy* p = tuned_policy(f);
        return !(p && p->prefill_variant == "simt");
    }

    std::vector<std::string> kernel_variants(WeightFormat fmt, bool decode) const override {
        const bool dp4a_fmt = fmt == WeightFormat::GGUF_Q8_0 || fmt == WeightFormat::GGUF_Q4_0 ||
                              fmt == WeightFormat::GGUF_Q5_0 || fmt == WeightFormat::GGUF_Q4_K ||
                              fmt == WeightFormat::GGUF_Q5_K || fmt == WeightFormat::GGUF_Q6_K;
        if (decode) {
            if (dp4a_fmt && f_quant_x_q8_) return {"dp4a", "fp"};
            return {};
        }
        if (cc_major_ >= 8 && (dp4a_fmt || fmt == WeightFormat::BF16)) return {"tc", "simt"};
        return {};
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

        // 2. PCIe H2D / D2H bandwidth (prefer pinned host memory for true PCIe DMA rate)
        {
            const std::size_t xfer = 8ULL * 1024 * 1024;
            void* pHost = nullptr;
            std::vector<std::uint8_t> hBufFallback;
            const bool is_pinned = (cuMemHostAlloc_ && cuMemHostAlloc_(&pHost, xfer, 0) == CUDA_SUCCESS && pHost != nullptr);
            void* hPtr = is_pinned ? pHost : (hBufFallback.assign(xfer, 1), static_cast<void*>(hBufFallback.data()));
            if (is_pinned) std::memset(pHost, 1, xfer);
            CUdeviceptr dBuf = 0;
            cuMemAlloc_(&dBuf, xfer);
            cuMemcpyHtoDAsync_(dBuf, hPtr, xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) cuMemcpyHtoDAsync_(dBuf, hPtr, xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) cuMemcpyDtoHAsync_(hPtr, dBuf, xfer, stream_);
            cuStreamSynchronize_(stream_);
            auto t2 = std::chrono::steady_clock::now();
            cuMemFree_(dBuf);
            if (is_pinned && cuMemFreeHost_) cuMemFreeHost_(pHost);
            double s1 = std::chrono::duration<double>(t1 - t0).count() / 4.0;
            double s2 = std::chrono::duration<double>(t2 - t1).count() / 4.0;
            prof.h2d_bw_gbps = s1 > 0.0 ? (static_cast<double>(xfer) / s1) / 1e9 : 16.0;
            prof.d2h_bw_gbps = s2 > 0.0 ? (static_cast<double>(xfer) / s2) / 1e9 : 16.0;
        }

        auto gf = bench_compute_gflops(256, 2048, 2048, 6);
        auto bw = bench_bandwidth_gbps(4096, 4096, 4);
        prof.peak_fp32_gflops = gf ? *gf : 500.0;
        prof.peak_fp16_gflops = (caps_.supports_tensor_cores && cc_major_ >= 8)
            ? prof.peak_fp32_gflops
            : (caps_.supports_tensor_cores ? prof.peak_fp32_gflops * 4.0 : prof.peak_fp32_gflops * 2.0);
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
        if (!desc.weight || !desc.input_x || !desc.output_y ||
            desc.M == 0 || desc.row_count == 0 || desc.K == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid CUDA LinearOpDesc");
        }
        const bool is_dp4a_fmt =
            (desc.weight->format == WeightFormat::GGUF_Q8_0 || desc.weight->format == WeightFormat::GGUF_Q4_0 ||
             desc.weight->format == WeightFormat::GGUF_Q5_0 || desc.weight->format == WeightFormat::GGUF_Q4_K ||
             desc.weight->format == WeightFormat::GGUF_Q5_K || desc.weight->format == WeightFormat::GGUF_Q6_K);
        const bool can_tc   = (desc.M >= 8 && cc_major_ >= 8 && (desc.K % 32) == 0 && tc_allowed(desc.weight->format));
        const bool can_dp4a = (is_dp4a_fmt && desc.M <= dp4a_max_m(desc.weight->format) && (desc.K % 32) == 0 && f_quant_x_q8_ != nullptr);
        bool use_dp4a = false;
        bool use_tc   = false;
        CUfunction fn = nullptr;

        if (desc.weight->format == WeightFormat::BF16) {
            if (can_tc && f_tc_bf16_) { fn = f_tc_bf16_; use_tc = true; }
            else                      { fn = (desc.M >= 8 && f_bf16_tiled_) ? f_bf16_tiled_ : f_bf16_; }
        } else if (desc.weight->format == WeightFormat::F16) {
            fn = f_f16_;
        } else if (desc.weight->format == WeightFormat::FP8_E4M3 && desc.weight->row_scales == nullptr) {
            fn = f_fp8_;
        } else if (desc.weight->format == WeightFormat::INT8_SCALED && desc.weight->row_scales == nullptr) {
            fn = f_int8_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q8_0 && (desc.K % 32) == 0) {
            if (can_dp4a && f_q8_dp4a_) { fn = f_q8_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q8_) { fn = f_tc_q8_; use_tc = true; }
            else                         { fn = f_q8_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_0 && (desc.K % 32) == 0) {
            if (can_dp4a && f_q4_dp4a_) { fn = f_q4_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q4_) { fn = f_tc_q4_; use_tc = true; }
            else                         { fn = f_q4_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_1 && (desc.K % 32) == 0) {
            fn = f_q4_1_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_0 && (desc.K % 32) == 0) {
            if (can_dp4a && f_q5_0_dp4a_) { fn = f_q5_0_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q5_0_) { fn = f_tc_q5_0_; use_tc = true; }
            else                           { fn = f_q5_0_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_1 && (desc.K % 32) == 0) {
            fn = f_q5_1_;
        } else if (desc.weight->format == WeightFormat::GGUF_IQ4_NL && (desc.K % 32) == 0) {
            fn = f_iq4_nl_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q2_K && (desc.K % 256) == 0) {
            fn = f_q2_k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q3_K && (desc.K % 256) == 0) {
            fn = f_q3_k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_K && (desc.K % 256) == 0) {
            if (can_dp4a && f_q4_k_dp4a_) { fn = f_q4_k_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q4_k_) { fn = f_tc_q4_k_; use_tc = true; }
            else                           { fn = f_q4_k_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_K && (desc.K % 256) == 0) {
            if (can_dp4a && f_q5_k_dp4a_) { fn = f_q5_k_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q5_k_) { fn = f_tc_q5_k_; use_tc = true; }
            else                           { fn = f_q5_k_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q6_K && (desc.K % 256) == 0) {
            if (can_dp4a && f_q6_k_dp4a_) { fn = f_q6_k_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q6_k_) { fn = f_tc_q6_k_; use_tc = true; }
            else                           { fn = f_q6_k_; }
        } else if (desc.weight->format == WeightFormat::GGUF_IQ4_XS && (desc.K % 256) == 0) {
            fn = f_iq4_xs_;
        } else {
            return fail(ErrorCode::UnsupportedDtype, "CUDA unsupported weight format");
        }
        if (!fn) return fail(ErrorCode::InternalError, "CUDA kernel missing for format");

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);

        const bool has_bias = (desc.bias_f32 != nullptr || desc.bias_bf16 != nullptr);
        const std::size_t x_bytes    = desc.M * desc.K * sizeof(bf16);
        const std::size_t x_q8_bytes = use_dp4a ? (desc.M * (desc.K / 32) * 40u) : 0u;
        const std::size_t b_bytes    = has_bias ? desc.N_total * sizeof(float) : 16u;
        const std::size_t y_bytes    = desc.M * desc.row_count * sizeof(bf16);
        if (!ensure_scratch(x_bytes, b_bytes, y_bytes, x_q8_bytes)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch allocation failed");
        }

        auto st = std::make_unique<CudaTicketState>();
        st->dX = scratch_x_;
        st->dB = scratch_b_;
        st->dY = scratch_y_;
        CUresult h2d_res = CUDA_SUCCESS;
        if (x_bytes <= 16u * 1024u * 1024u && ensure_pinned_host(pinned_x_, pinned_x_cap_, x_bytes)) {
            std::memcpy(pinned_x_, desc.input_x, x_bytes);
            h2d_res = cuMemcpyHtoDAsync_(st->dX, pinned_x_, x_bytes, stream_);
        } else {
            h2d_res = cuMemcpyHtoDAsync_(st->dX, desc.input_x, x_bytes, stream_);
        }
        if (h2d_res != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA H2D X copy failed");
        }

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->dW     = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(cached_weight_shard->native_handle));
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                return fail(ErrorCode::UnsupportedDtype, "CUDA weight slice failed");
            }
            if (cuMemAlloc_(&st->dW, len) != CUDA_SUCCESS) {
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA weight alloc failed");
            }
            st->owns_w = true;
            if (cuMemcpyHtoDAsync_(st->dW, desc.weight->ptr + off, len, stream_) != CUDA_SUCCESS) {
                release_state(st.get());
                return fail(ErrorCode::DeviceLost, "CUDA H2D weight copy failed");
            }
        }

        int hb = has_bias ? 1 : 0;
        if (hb) {
            if (desc.bias_f32) {
                if (cuMemcpyHtoDAsync_(st->dB, desc.bias_f32, b_bytes, stream_) != CUDA_SUCCESS) {
                    release_state(st.get());
                    return fail(ErrorCode::DeviceLost, "CUDA H2D bias copy failed");
                }
            } else {
                std::vector<float> tmp_b(desc.N_total);
                for (std::size_t i = 0; i < desc.N_total; ++i) tmp_b[i] = desc.bias_bf16[i].to_float();
                if (cuMemcpyHtoDAsync_(st->dB, tmp_b.data(), b_bytes, stream_) != CUDA_SUCCESS ||
                    cuStreamSynchronize_(stream_) != CUDA_SUCCESS) {
                    release_state(st.get());
                    return fail(ErrorCode::DeviceLost, "CUDA H2D bias_bf16 copy failed");
                }
            }
        }

        unsigned int uM  = static_cast<unsigned int>(desc.M);
        unsigned int uK  = static_cast<unsigned int>(desc.K);

        CUdeviceptr dX_arg = st->dX;
        if (use_dp4a) {
            unsigned int nb = uK >> 5;
            void* qargs[] = {&st->dX, &scratch_x_q8_, &uM, &uK};
            if (cuLaunchKernel_(f_quant_x_q8_, (nb + 3u) / 4u, uM, 1, 128, 1, 1, 0, stream_, qargs, nullptr) != CUDA_SUCCESS) {
                release_state(st.get());
                return fail(ErrorCode::DeviceLost, "cuLaunchKernel quantize_x_q8_1 failed");
            }
            dX_arg = scratch_x_q8_;
        }

        if (!dispatch_gemm_locked(dX_arg, desc.weight->format, st->dW, st->dB, st->dY,
                                  desc.M, desc.row_count, desc.K, desc.row_begin, hb != 0,
                                  fn, use_tc, use_dp4a, desc.weight->tensor_scale)) {
            release_state(st.get());
            return fail(ErrorCode::DeviceLost, "CUDA kernel/cuBLAS dispatch failed");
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

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);
        CUresult r = cuStreamSynchronize_(stream_);
        if (r == CUDA_SUCCESS && st->dst_y) {
            const std::size_t elems   = st->M * st->row_count;
            const std::size_t y_bytes = elems * sizeof(bf16);
            const bf16* y_src = nullptr;
            if (y_bytes <= 16u * 1024u * 1024u && ensure_pinned_host(pinned_y_, pinned_y_cap_, y_bytes)) {
                cuMemcpyDtoHAsync_(pinned_y_, st->dY, y_bytes, stream_);
                r = cuStreamSynchronize_(stream_);
                y_src = static_cast<const bf16*>(pinned_y_);
            } else if (st->M == 1) {
                cuMemcpyDtoHAsync_(st->dst_y + st->row_begin, st->dY, y_bytes, stream_);
                r = cuStreamSynchronize_(stream_);
            } else {
                if (host_y_stage_.size() < elems) host_y_stage_.resize(elems);
                cuMemcpyDtoHAsync_(host_y_stage_.data(), st->dY, y_bytes, stream_);
                r = cuStreamSynchronize_(stream_);
                y_src = host_y_stage_.data();
            }
            if (r == CUDA_SUCCESS && y_src) {
                if (st->M == 1) {
                    std::memcpy(st->dst_y + st->row_begin, y_src, y_bytes);
                } else {
                    for (std::size_t m = 0; m < st->M; ++m) {
                        std::memcpy(st->dst_y + m * st->N_total + st->row_begin,
                                    y_src + m * st->row_count,
                                    st->row_count * sizeof(bf16));
                    }
                }
            }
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
            if (dQ) cuMemFree_(dQ);
            if (dK) cuMemFree_(dK);
            if (dV) cuMemFree_(dV);
            if (dO) cuMemFree_(dO);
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

    friend class CudaResidentTransformer;
    friend class MultiGpuCudaResidentTransformer;
    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(const ResidentModelDesc& desc) override;

private:
    static bool slice_bytes(const QuantLinearWeight& W, std::size_t rb, std::size_t rc,
                            std::size_t& off, std::size_t& len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::F16) {
            off = rb * K * 2; len = rc * K * 2; return true;
        }
        if ((W.format == WeightFormat::FP8_E4M3 || W.format == WeightFormat::INT8_SCALED) && W.row_scales == nullptr) {
            off = rb * K; len = rc * K; return true;
        }
        if (W.format == WeightFormat::GGUF_Q8_0 && (K % 32) == 0)    { std::size_t nb = K / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0 && (K % 32) == 0)    { std::size_t nb = K / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q4_1 && (K % 32) == 0)    { std::size_t nb = K / 32; off = rb * nb * 20; len = rc * nb * 20; return true; }
        if (W.format == WeightFormat::GGUF_Q5_0 && (K % 32) == 0)    { std::size_t nb = K / 32; off = rb * nb * 22; len = rc * nb * 22; return true; }
        if (W.format == WeightFormat::GGUF_Q5_1 && (K % 32) == 0)    { std::size_t nb = K / 32; off = rb * nb * 24; len = rc * nb * 24; return true; }
        if (W.format == WeightFormat::GGUF_IQ4_NL && (K % 32) == 0)  { std::size_t nb = K / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q2_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 84;  len = rc * nb * 84;  return true; }
        if (W.format == WeightFormat::GGUF_Q3_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 110; len = rc * nb * 110; return true; }
        if (W.format == WeightFormat::GGUF_Q4_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 144; len = rc * nb * 144; return true; }
        if (W.format == WeightFormat::GGUF_Q5_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 176; len = rc * nb * 176; return true; }
        if (W.format == WeightFormat::GGUF_Q6_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 210; len = rc * nb * 210; return true; }
        if (W.format == WeightFormat::GGUF_IQ4_XS && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 136; len = rc * nb * 136; return true; }
        return false;
    }

    static bool supports_linear_weight(const QuantLinearWeight& W) noexcept {
        if (!W.ptr || W.rows == 0 || W.cols == 0) return false;
        if ((W.format == WeightFormat::BF16 || W.format == WeightFormat::F16) && W.cols > 0) {
            return true;
        }
        if ((W.format == WeightFormat::GGUF_Q8_0 || W.format == WeightFormat::GGUF_Q4_0 ||
             W.format == WeightFormat::GGUF_Q4_1 || W.format == WeightFormat::GGUF_Q5_0 ||
             W.format == WeightFormat::GGUF_Q5_1 || W.format == WeightFormat::GGUF_IQ4_NL) && (W.cols % 32) == 0) {
            return true;
        }
        if ((W.format == WeightFormat::FP8_E4M3 || W.format == WeightFormat::INT8_SCALED) &&
            W.row_scales == nullptr) {
            return true;
        }
        if ((W.format == WeightFormat::GGUF_Q2_K || W.format == WeightFormat::GGUF_Q3_K ||
             W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q5_K ||
             W.format == WeightFormat::GGUF_Q6_K || W.format == WeightFormat::GGUF_IQ4_XS) && (W.cols % 256) == 0) {
            return true;
        }
        return false;
    }

    bool ensure_w_bf16_scratch(std::size_t bytes) noexcept {
        if (bytes <= scratch_w_bf16_cap_) return true;
        if (scratch_w_bf16_) { cuMemFree_(scratch_w_bf16_); scratch_w_bf16_ = 0; scratch_w_bf16_cap_ = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 1024u * 1024u);
        if (cuMemAlloc_(&scratch_w_bf16_, alloc) != CUDA_SUCCESS) return false;
        scratch_w_bf16_cap_ = alloc;
        return true;
    }

    bool run_cublas_bf16_gemm(CUdeviceptr dX, CUdeviceptr dW_bf16, CUdeviceptr dB, CUdeviceptr dY_sub,
                              std::size_t M, std::size_t N_chunk, std::size_t N_ldc, std::size_t K,
                              std::size_t row_begin, bool has_bias,
                              int algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP) noexcept
    {
        if (!cublas_ready_ || !cublas_) return false;
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        if (cublasGemmEx_(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(N_chunk), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dW_bf16)), DREX_CUDA_R_16BF, static_cast<int>(K),
                reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dX)),      DREX_CUDA_R_16BF, static_cast<int>(K),
                &beta,
                reinterpret_cast<void*>(static_cast<std::uintptr_t>(dY_sub)),       DREX_CUDA_R_16BF, static_cast<int>(N_ldc),
                CUBLAS_COMPUTE_32F, algo) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if (has_bias && dB) {
            unsigned int uM  = static_cast<unsigned int>(M);
            unsigned int uN  = static_cast<unsigned int>(N_ldc);
            unsigned int uRb = static_cast<unsigned int>(row_begin);
            void* bargs[] = {&dY_sub, &dB, &uM, &uN, &uRb};
            if (f_add_bias_v4_ && (N_ldc % 8u) == 0u && (row_begin % 8u) == 0u) {
                unsigned int n4 = uN >> 3;
                if (cuLaunchKernel_(f_add_bias_v4_, (n4 + 255u) / 256u, uM, 1,
                                    256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) {
                    return false;
                }
            } else if (f_add_bias_bf16_) {
                unsigned long long tot = static_cast<unsigned long long>(M) * N_ldc;
                if (cuLaunchKernel_(f_add_bias_bf16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                    1, 1, 256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) {
                    return false;
                }
            }
        }
        return true;
    }

    std::vector<DrexCublasLtAlgo> query_cublaslt_bf16_algos(std::size_t M, std::size_t N_chunk, std::size_t N_ldc, std::size_t K, int max_count = 16) noexcept {
        std::vector<DrexCublasLtAlgo> out;
        if (!cublaslt_ready_ || !cublaslt_) return out;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulDescCreate_(&desc, CUBLAS_COMPUTE_32F, DREX_CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return out;
        int opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (cublasLtMatrixLayoutCreate_(&lA, DREX_CUDA_R_16BF, K, N_chunk, static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate_(&lB, DREX_CUDA_R_16BF, K, M,       static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate_(&lC, DREX_CUDA_R_16BF, N_chunk, M, static_cast<std::int64_t>(N_ldc)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate_(&pref) == CUBLAS_STATUS_SUCCESS) {
            std::size_t ws = cublaslt_ws_size_;
            cublasLtMatmulPreferenceSetAttr_(pref, DREX_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE, &ws, sizeof(ws));
            std::vector<DrexCublasLtHeuristicResult> heur(static_cast<std::size_t>(max_count));
            int nret = 0;
            if (cublasLtMatmulAlgoGetHeuristic_(cublaslt_, desc, lA, lB, lC, lC, pref, max_count, heur.data(), &nret) == CUBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < nret; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= cublaslt_ws_size_) {
                        out.push_back(heur[i].algo);
                    }
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy_(pref);
        if (lA) cublasLtMatrixLayoutDestroy_(lA);
        if (lB) cublasLtMatrixLayoutDestroy_(lB);
        if (lC) cublasLtMatrixLayoutDestroy_(lC);
        if (desc) cublasLtMatmulDescDestroy_(desc);
        return out;
    }

    bool run_cublaslt_bf16_gemm(CUdeviceptr dX, CUdeviceptr dW_bf16, CUdeviceptr dB, CUdeviceptr dY_sub,
                                std::size_t M, std::size_t N_chunk, std::size_t N_ldc, std::size_t K,
                                std::size_t row_begin, bool has_bias, const DrexCublasLtAlgo& algo) noexcept
    {
        if (!cublaslt_ready_ || !cublaslt_) return false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        bool ok = false;
        if (cublasLtMatmulDescCreate_(&desc, CUBLAS_COMPUTE_32F, DREX_CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
            int opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (cublasLtMatrixLayoutCreate_(&lA, DREX_CUDA_R_16BF, K, N_chunk, static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate_(&lB, DREX_CUDA_R_16BF, K, M,       static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate_(&lC, DREX_CUDA_R_16BF, N_chunk, M, static_cast<std::int64_t>(N_ldc)) == CUBLAS_STATUS_SUCCESS) {
                const float alpha = 1.0f, beta = 0.0f;
                ok = (cublasLtMatmul_(
                    cublaslt_, desc, &alpha,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dW_bf16)), lA,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dX)), lB,
                    &beta,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dY_sub)), lC,
                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(dY_sub)), lC,
                    &algo,
                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(cublaslt_ws_)), cublaslt_ws_size_,
                    stream_) == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (lA) cublasLtMatrixLayoutDestroy_(lA);
        if (lB) cublasLtMatrixLayoutDestroy_(lB);
        if (lC) cublasLtMatrixLayoutDestroy_(lC);
        if (desc) cublasLtMatmulDescDestroy_(desc);
        if (!ok) return false;
        if (has_bias && dB) {
            unsigned int uM  = static_cast<unsigned int>(M);
            unsigned int uN  = static_cast<unsigned int>(N_ldc);
            unsigned int uRb = static_cast<unsigned int>(row_begin);
            void* bargs[] = {&dY_sub, &dB, &uM, &uN, &uRb};
            if (f_add_bias_v4_ && (N_ldc % 8u) == 0u && (row_begin % 8u) == 0u) {
                unsigned int n4 = uN >> 3;
                if (cuLaunchKernel_(f_add_bias_v4_, (n4 + 255u) / 256u, uM, 1,
                                    256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) return false;
            } else if (f_add_bias_bf16_) {
                unsigned long long tot = static_cast<unsigned long long>(M) * N_ldc;
                if (cuLaunchKernel_(f_add_bias_bf16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                    1, 1, 256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) return false;
            }
        }
        return true;
    }

    bool run_cublas_f16_gemm(CUdeviceptr dX_f16, CUdeviceptr dW_f16, CUdeviceptr dY_f16_sub,
                             std::size_t M, std::size_t N_chunk, std::size_t N_ldc, std::size_t K,
                             bool compute_16f, int algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP) noexcept
    {
        if (!cublas_ready_ || !cublas_) return false;
        const std::uint16_t alpha_h = 0x3C00u, beta_h = 0x0000u;
        const float alpha_f = 1.0f, beta_f = 0.0f;
        const void* pa = compute_16f ? static_cast<const void*>(&alpha_h) : static_cast<const void*>(&alpha_f);
        const void* pb = compute_16f ? static_cast<const void*>(&beta_h)  : static_cast<const void*>(&beta_f);
        const int ctype = compute_16f ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        return cublasGemmEx_(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N_chunk), static_cast<int>(M), static_cast<int>(K),
            pa,
            reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dW_f16)), DREX_CUDA_R_16F, static_cast<int>(K),
            reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dX_f16)), DREX_CUDA_R_16F, static_cast<int>(K),
            pb,
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(dY_f16_sub)),   DREX_CUDA_R_16F, static_cast<int>(N_ldc),
            ctype, algo) == CUBLAS_STATUS_SUCCESS;
    }

    std::vector<DrexCublasLtAlgo> query_cublaslt_f16_algos(std::size_t M, std::size_t N_chunk, std::size_t N_ldc,
                                                           std::size_t K, bool compute_16f, int max_count = 16) noexcept {
        std::vector<DrexCublasLtAlgo> out;
        if (!cublaslt_ready_ || !cublaslt_) return out;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        const int ctype = compute_16f ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        const int stype = compute_16f ? DREX_CUDA_R_16F    : DREX_CUDA_R_32F;
        if (cublasLtMatmulDescCreate_(&desc, ctype, stype) != CUBLAS_STATUS_SUCCESS) return out;
        int opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (cublasLtMatrixLayoutCreate_(&lA, DREX_CUDA_R_16F, K, N_chunk, static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate_(&lB, DREX_CUDA_R_16F, K, M,       static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate_(&lC, DREX_CUDA_R_16F, N_chunk, M, static_cast<std::int64_t>(N_ldc)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate_(&pref) == CUBLAS_STATUS_SUCCESS) {
            std::size_t ws = cublaslt_ws_size_;
            cublasLtMatmulPreferenceSetAttr_(pref, DREX_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE, &ws, sizeof(ws));
            std::vector<DrexCublasLtHeuristicResult> heur(static_cast<std::size_t>(max_count));
            int nret = 0;
            if (cublasLtMatmulAlgoGetHeuristic_(cublaslt_, desc, lA, lB, lC, lC, pref, max_count, heur.data(), &nret) == CUBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < nret; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= cublaslt_ws_size_) {
                        out.push_back(heur[i].algo);
                    }
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy_(pref);
        if (lA) cublasLtMatrixLayoutDestroy_(lA);
        if (lB) cublasLtMatrixLayoutDestroy_(lB);
        if (lC) cublasLtMatrixLayoutDestroy_(lC);
        if (desc) cublasLtMatmulDescDestroy_(desc);
        return out;
    }

    bool run_cublaslt_f16_gemm(CUdeviceptr dX_f16, CUdeviceptr dW_f16, CUdeviceptr dY_f16_sub,
                               std::size_t M, std::size_t N_chunk, std::size_t N_ldc, std::size_t K,
                               bool compute_16f, const DrexCublasLtAlgo& algo) noexcept
    {
        if (!cublaslt_ready_ || !cublaslt_) return false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        bool ok = false;
        const int ctype = compute_16f ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        const int stype = compute_16f ? DREX_CUDA_R_16F    : DREX_CUDA_R_32F;
        if (cublasLtMatmulDescCreate_(&desc, ctype, stype) == CUBLAS_STATUS_SUCCESS) {
            int opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute_(desc, DREX_CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (cublasLtMatrixLayoutCreate_(&lA, DREX_CUDA_R_16F, K, N_chunk, static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate_(&lB, DREX_CUDA_R_16F, K, M,       static_cast<std::int64_t>(K)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate_(&lC, DREX_CUDA_R_16F, N_chunk, M, static_cast<std::int64_t>(N_ldc)) == CUBLAS_STATUS_SUCCESS) {
                const std::uint16_t alpha_h = 0x3C00u, beta_h = 0x0000u;
                const float alpha_f = 1.0f, beta_f = 0.0f;
                const void* pa = compute_16f ? static_cast<const void*>(&alpha_h) : static_cast<const void*>(&alpha_f);
                const void* pb = compute_16f ? static_cast<const void*>(&beta_h)  : static_cast<const void*>(&beta_f);
                ok = (cublasLtMatmul_(
                    cublaslt_, desc, pa,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dW_f16)), lA,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dX_f16)), lB,
                    pb,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dY_f16_sub)), lC,
                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(dY_f16_sub)), lC,
                    &algo,
                    reinterpret_cast<void*>(static_cast<std::uintptr_t>(cublaslt_ws_)), cublaslt_ws_size_,
                    stream_) == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (lA) cublasLtMatrixLayoutDestroy_(lA);
        if (lB) cublasLtMatrixLayoutDestroy_(lB);
        if (lC) cublasLtMatrixLayoutDestroy_(lC);
        if (desc) cublasLtMatmulDescDestroy_(desc);
        return ok;
    }

    bool dispatch_gemm_locked(CUdeviceptr dX_arg, WeightFormat fmt, CUdeviceptr dW, CUdeviceptr dB, CUdeviceptr dY,
                              std::size_t M, std::size_t N_slice, std::size_t K, std::size_t row_begin,
                              bool has_bias, CUfunction fn, bool use_tc, bool use_dp4a,
                              float tensor_scale = 1.0f) noexcept
    {
        if (cublas_ready_ && fmt == WeightFormat::BF16 && M >= 8) {
            if (run_cublas_bf16_gemm(dX_arg, dW, dB, dY, M, N_slice, N_slice, K, row_begin, has_bias)) {
                return true;
            }
        }

        const std::size_t dequant_min_m = (fmt == WeightFormat::F16 || fmt == WeightFormat::FP8_E4M3 ||
                                           fmt == WeightFormat::INT8_SCALED) ? 8u : 64u;
        if (cublas_ready_ && M >= dequant_min_m && fmt != WeightFormat::BF16 && (K % 32) == 0 && !use_dp4a) {
            CUfunction dfn = nullptr;
            std::size_t row_bytes = 0;
            bool has_scale_arg = false;
            if (fmt == WeightFormat::F16)              { dfn = f_dequant_f16_;    row_bytes = K * 2ull; }
            else if (fmt == WeightFormat::FP8_E4M3)    { dfn = f_dequant_fp8_;    row_bytes = K;        has_scale_arg = true; }
            else if (fmt == WeightFormat::INT8_SCALED) { dfn = f_dequant_int8_;   row_bytes = K;        has_scale_arg = true; }
            else if (fmt == WeightFormat::GGUF_Q8_0)   { dfn = f_dequant_q8_;     row_bytes = (K / 32) * 34ull; }
            else if (fmt == WeightFormat::GGUF_Q4_0)   { dfn = f_dequant_q4_;     row_bytes = (K / 32) * 18ull; }
            else if (fmt == WeightFormat::GGUF_Q4_1)   { dfn = f_dequant_q4_1_;   row_bytes = (K / 32) * 20ull; }
            else if (fmt == WeightFormat::GGUF_Q5_0)   { dfn = f_dequant_q5_0_;   row_bytes = (K / 32) * 22ull; }
            else if (fmt == WeightFormat::GGUF_Q5_1)   { dfn = f_dequant_q5_1_;   row_bytes = (K / 32) * 24ull; }
            else if (fmt == WeightFormat::GGUF_IQ4_NL) { dfn = f_dequant_iq4_nl_; row_bytes = (K / 32) * 18ull; }
            else if (fmt == WeightFormat::GGUF_Q2_K  && (K % 256) == 0) { dfn = f_dequant_q2_k_;  row_bytes = (K / 256) * 84ull; }
            else if (fmt == WeightFormat::GGUF_Q3_K  && (K % 256) == 0) { dfn = f_dequant_q3_k_;  row_bytes = (K / 256) * 110ull; }
            else if (fmt == WeightFormat::GGUF_Q4_K  && (K % 256) == 0) { dfn = f_dequant_q4_k_;  row_bytes = (K / 256) * 144ull; }
            else if (fmt == WeightFormat::GGUF_Q5_K  && (K % 256) == 0) { dfn = f_dequant_q5_k_;  row_bytes = (K / 256) * 176ull; }
            else if (fmt == WeightFormat::GGUF_Q6_K  && (K % 256) == 0) { dfn = f_dequant_q6_k_;  row_bytes = (K / 256) * 210ull; }
            else if (fmt == WeightFormat::GGUF_IQ4_XS && (K % 256) == 0) { dfn = f_dequant_iq4_xs_; row_bytes = (K / 256) * 136ull; }

            if (dfn && row_bytes > 0) {
                const std::size_t max_chunk = std::min<std::size_t>(N_slice, 8192u);
                if (ensure_w_bf16_scratch(max_chunk * K * sizeof(bf16))) {
                    bool ok = true;
                    unsigned int uK = static_cast<unsigned int>(K);
                    for (std::size_t n0 = 0; n0 < N_slice; n0 += max_chunk) {
                        const std::size_t nc = std::min(max_chunk, N_slice - n0);
                        CUdeviceptr dW_sub   = dW + n0 * row_bytes;
                        unsigned int uNc     = static_cast<unsigned int>(nc);
                        unsigned long long n_threads = (fmt == WeightFormat::F16 || fmt == WeightFormat::FP8_E4M3 ||
                                                        fmt == WeightFormat::INT8_SCALED)
                            ? static_cast<unsigned long long>(nc) * (K >> 2)
                            : static_cast<unsigned long long>(nc) * (K >> 5) * 8ull;
                        void* dargs[5] = {&dW_sub, &scratch_w_bf16_, &uNc, &uK, &tensor_scale};
                        if (cuLaunchKernel_(dfn, static_cast<unsigned int>((n_threads + 255ull) / 256ull),
                                            1, 1, 256, 1, 1, 0, stream_, dargs, nullptr) != CUDA_SUCCESS) {
                            ok = false;
                            break;
                        }
                        CUdeviceptr dY_sub = dY + n0 * sizeof(bf16);
                        if (!run_cublas_bf16_gemm(dX_arg, scratch_w_bf16_, 0, dY_sub, M, nc, N_slice, K, row_begin, false)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok && has_bias && dB && f_add_bias_bf16_) {
                        unsigned int uM  = static_cast<unsigned int>(M);
                        unsigned int uN  = static_cast<unsigned int>(N_slice);
                        unsigned int uRb = static_cast<unsigned int>(row_begin);
                        unsigned long long tot = static_cast<unsigned long long>(M) * N_slice;
                        void* bargs[] = {&dY, &dB, &uM, &uN, &uRb};
                        if (cuLaunchKernel_(f_add_bias_bf16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                            1, 1, 256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) {
                            ok = false;
                        }
                    }
                    if (ok) return true;
                }
            }
        }

        unsigned int uM  = static_cast<unsigned int>(M);
        unsigned int uNs = static_cast<unsigned int>(N_slice);
        unsigned int uK  = static_cast<unsigned int>(K);
        unsigned int uRb = static_cast<unsigned int>(row_begin);
        int hb           = has_bias ? 1 : 0;
        void* args[]     = {&dX_arg, &dW, &dB, &dY, &uM, &uNs, &uK, &uRb, &hb, &tensor_scale};

        unsigned int bx = 128u, by = 1u;
        unsigned int gx = (uNs + 3u) / 4u;
        unsigned int gy = (fn == f_bf16_) ? uM : (uM + 3u) / 4u;
        if (use_tc) {
            bx = 128u; by = 1u;
            gx = (uNs + 63u) / 64u;
            gy = (uM + 63u) / 64u;
        } else if (use_dp4a && (fn == f_q8_dp4a_ || fn == f_q4_dp4a_ || fn == f_q5_0_dp4a_)) {
            gx = (uNs + 7u) / 8u;
            gy = (uM + 3u) / 4u;
        } else if (fn == f_bf16_tiled_ || fn == f_q5_k_) {
            bx = 16u; by = 16u;
            gx = (uNs + 15u) / 16u;
            gy = (uM + 15u) / 16u;
        }
        return cuLaunchKernel_(fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr) == CUDA_SUCCESS;
    }

    bool ensure_pinned_host(void*& ptr, std::size_t& cap, std::size_t bytes) noexcept {
        if (!cuMemHostAlloc_ || !cuMemFreeHost_) return false;
        if (bytes <= cap && ptr) return true;
        if (ptr) { cuMemFreeHost_(ptr); ptr = nullptr; cap = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 64u * 1024u);
        if (cuMemHostAlloc_(&ptr, alloc, 0) != CUDA_SUCCESS || !ptr) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = alloc;
        return true;
    }

    bool ensure_scratch(std::size_t x_bytes, std::size_t b_bytes, std::size_t y_bytes, std::size_t x_q8_bytes = 0) noexcept {
        if (x_bytes > scratch_x_cap_) {
            if (scratch_x_) { cuMemFree_(scratch_x_); scratch_x_ = 0; scratch_x_cap_ = 0; }
            std::size_t alloc = std::max<std::size_t>(x_bytes, 64u * 1024u);
            if (cuMemAlloc_(&scratch_x_, alloc) != CUDA_SUCCESS) return false;
            scratch_x_cap_ = alloc;
        }
        if (b_bytes > scratch_b_cap_) {
            if (scratch_b_) { cuMemFree_(scratch_b_); scratch_b_ = 0; scratch_b_cap_ = 0; }
            std::size_t alloc = std::max<std::size_t>(b_bytes, 64u * 1024u);
            if (cuMemAlloc_(&scratch_b_, alloc) != CUDA_SUCCESS) return false;
            scratch_b_cap_ = alloc;
        }
        if (y_bytes > scratch_y_cap_) {
            if (scratch_y_) { cuMemFree_(scratch_y_); scratch_y_ = 0; scratch_y_cap_ = 0; }
            std::size_t alloc = std::max<std::size_t>(y_bytes, 256u * 1024u);
            if (cuMemAlloc_(&scratch_y_, alloc) != CUDA_SUCCESS) return false;
            scratch_y_cap_ = alloc;
        }
        if (x_q8_bytes > scratch_x_q8_cap_) {
            if (scratch_x_q8_) { cuMemFree_(scratch_x_q8_); scratch_x_q8_ = 0; scratch_x_q8_cap_ = 0; }
            std::size_t alloc = std::max<std::size_t>(x_q8_bytes, 64u * 1024u);
            if (cuMemAlloc_(&scratch_x_q8_, alloc) != CUDA_SUCCESS) return false;
            scratch_x_q8_cap_ = alloc;
        }
        return true;
    }

    bool load_libs() noexcept {
#if defined(_WIN32)
        h_cu_ = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
        const char* nvrtcs[] = {"nvrtc64_120_0.dll", "nvrtc64_130_0.dll", "nvrtc64_112_0.dll"};
        for (const char* n : nvrtcs) {
            h_nvrtc_ = static_cast<void*>(LoadLibraryA(n));
            if (h_nvrtc_) break;
        }
        if (!h_nvrtc_) {
            std::vector<std::string> search_dirs;
            char mod_path[MAX_PATH] = {};
            HMODULE hm = nullptr;
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(&create_all_cuda_backends), &hm) &&
                GetModuleFileNameA(hm, mod_path, MAX_PATH) > 0) {
                std::string mp(mod_path);
                auto slash = mp.find_last_of("\\/");
                if (slash != std::string::npos) {
                    std::string mdir = mp.substr(0, slash);
                    search_dirs.push_back(mdir);
                    search_dirs.push_back(mdir + "\\..\\lib");
                }
            }
            search_dirs.push_back("lib");
            if (const char* cp = std::getenv("CUDA_PATH")) {
                search_dirs.push_back(std::string(cp) + "\\bin");
            }
            for (const auto& dir : search_dirs) {
                char abs_dir[MAX_PATH] = {};
                const char* dir_ptr = (GetFullPathNameA(dir.c_str(), MAX_PATH, abs_dir, nullptr) > 0)
                    ? abs_dir
                    : dir.c_str();
                for (const char* n : nvrtcs) {
                    std::string full = std::string(dir_ptr) + "\\" + n;
                    h_nvrtc_ = static_cast<void*>(LoadLibraryExA(
                        full.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                    if (h_nvrtc_) {
                        // Pre-load nvrtc-builtins64_*.dll from the same directory so nvrtcCompileProgram
                        // finds it via LoadLibrary without requiring lib/ on PATH.
                        WIN32_FIND_DATAA fd{};
                        std::string pattern = std::string(dir_ptr) + "\\nvrtc-builtins64_*.dll";
                        HANDLE hFind = FindFirstFileA(pattern.c_str(), &fd);
                        if (hFind != INVALID_HANDLE_VALUE) {
                            do {
                                std::string bpath = std::string(dir_ptr) + "\\" + fd.cFileName;
                                (void)LoadLibraryExA(bpath.c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                            } while (FindNextFileA(hFind, &fd));
                            FindClose(hFind);
                        }
                        break;
                    }
                }
                if (h_nvrtc_) break;
            }
        }
#else
        h_cu_ = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        const char* nvrtcs[] = {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"};
        for (const char* n : nvrtcs) {
            h_nvrtc_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (h_nvrtc_) break;
        }
        if (!h_nvrtc_) {
            try {
                namespace fs = std::filesystem;
                std::vector<fs::path> dirs = {fs::path("./lib"), fs::path("../lib")};
                if (const char* cp = std::getenv("CUDA_PATH"); cp && *cp) {
                    dirs.push_back(fs::path(cp) / "lib64");
                }
                dirs.push_back(fs::path("/usr/local/cuda/lib64"));
                for (const auto& d : dirs) {
                    std::error_code ec;
                    if (!fs::exists(d, ec)) continue;
                    for (const auto& ent : fs::directory_iterator(d, ec)) {
                        if (ent.path().filename().string().rfind("libnvrtc-builtins.so", 0) == 0) {
                            (void)dlopen(ent.path().c_str(), RTLD_NOW | RTLD_GLOBAL);
                        }
                    }
                    for (const char* n : nvrtcs) {
                        fs::path full = d / n;
                        if (fs::exists(full, ec)) {
                            h_nvrtc_ = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL);
                            if (h_nvrtc_) break;
                        }
                    }
                    if (h_nvrtc_) break;
                }
            } catch (...) {
            }
        }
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

        cuMemGetInfo_            = reinterpret_cast<pfn_cuMemGetInfo_v2>(sym(h_cu_, "cuMemGetInfo_v2"));
        cuMemHostAlloc_          = reinterpret_cast<pfn_cuMemHostAlloc>(sym(h_cu_, "cuMemHostAlloc"));
        cuMemFreeHost_           = reinterpret_cast<pfn_cuMemFreeHost>(sym(h_cu_, "cuMemFreeHost"));
        cuDeviceCanAccessPeer_   = reinterpret_cast<pfn_cuDeviceCanAccessPeer>(sym(h_cu_, "cuDeviceCanAccessPeer"));
        cuCtxEnablePeerAccess_   = reinterpret_cast<pfn_cuCtxEnablePeerAccess>(sym(h_cu_, "cuCtxEnablePeerAccess"));
        cuMemcpyPeerAsync_       = reinterpret_cast<pfn_cuMemcpyPeerAsync>(sym(h_cu_, "cuMemcpyPeerAsync"));
        cuMemcpyDtoDAsync_       = reinterpret_cast<pfn_cuMemcpyDtoDAsync_v2>(sym(h_cu_, "cuMemcpyDtoDAsync_v2"));
        cuStreamBeginCapture_    = reinterpret_cast<pfn_cuStreamBeginCapture_v2>(sym(h_cu_, "cuStreamBeginCapture_v2"));
        cuStreamEndCapture_      = reinterpret_cast<pfn_cuStreamEndCapture>(sym(h_cu_, "cuStreamEndCapture"));
        cuGraphInstantiateFlags_ = reinterpret_cast<pfn_cuGraphInstantiateFlags>(sym(h_cu_, "cuGraphInstantiateWithFlags"));
        cuGraphInstantiate_v2_   = reinterpret_cast<pfn_cuGraphInstantiate_v2>(sym(h_cu_, "cuGraphInstantiate_v2"));
        cuGraphLaunch_           = reinterpret_cast<pfn_cuGraphLaunch>(sym(h_cu_, "cuGraphLaunch"));
        cuGraphExecDestroy_      = reinterpret_cast<pfn_cuGraphExecDestroy>(sym(h_cu_, "cuGraphExecDestroy"));
        cuGraphDestroy_          = reinterpret_cast<pfn_cuGraphDestroy>(sym(h_cu_, "cuGraphDestroy"));
        cuEventCreate_           = reinterpret_cast<pfn_cuEventCreate>(sym(h_cu_, "cuEventCreate"));
        cuEventDestroy_          = reinterpret_cast<pfn_cuEventDestroy_v2>(sym(h_cu_, "cuEventDestroy_v2"));
        cuEventRecord_           = reinterpret_cast<pfn_cuEventRecord>(sym(h_cu_, "cuEventRecord"));
        cuEventSynchronize_      = reinterpret_cast<pfn_cuEventSynchronize>(sym(h_cu_, "cuEventSynchronize"));
        cuEventElapsedTime_      = reinterpret_cast<pfn_cuEventElapsedTime>(sym(h_cu_, "cuEventElapsedTime"));
        cuFuncSetAttribute_      = reinterpret_cast<pfn_cuFuncSetAttribute>(sym(h_cu_, "cuFuncSetAttribute"));

#define LOAD_NVRTC(var, name) var = reinterpret_cast<decltype(var)>(sym(h_nvrtc_, name)); if (!var) return false;
        LOAD_NVRTC(nvrtcCreateProgram_, "nvrtcCreateProgram");
        LOAD_NVRTC(nvrtcCompileProgram_, "nvrtcCompileProgram");
        LOAD_NVRTC(nvrtcGetPTXSize_, "nvrtcGetPTXSize");
        LOAD_NVRTC(nvrtcGetPTX_, "nvrtcGetPTX");
        LOAD_NVRTC(nvrtcDestroyProgram_, "nvrtcDestroyProgram");
#undef LOAD_NVRTC

        // Optional vendor cuBLAS dynamic loading (for Tensor Core BF16 & chunked prefill)
#if defined(_WIN32)
        const char* cublass[] = {"cublas64_13.dll", "cublas64_12.dll"};
        for (const char* n : cublass) {
            h_cublas_ = static_cast<void*>(LoadLibraryA(n));
            if (h_cublas_) break;
        }
        if (!h_cublas_) {
            std::vector<std::string> cdirs;
            char mod_path[MAX_PATH] = {};
            HMODULE hm = nullptr;
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(&create_all_cuda_backends), &hm) &&
                GetModuleFileNameA(hm, mod_path, MAX_PATH) > 0) {
                std::string mp(mod_path);
                auto slash = mp.find_last_of("\\/");
                if (slash != std::string::npos) {
                    std::string mdir = mp.substr(0, slash);
                    cdirs.push_back(mdir);
                    cdirs.push_back(mdir + "\\..\\lib");
                }
            }
            cdirs.push_back("lib");
            if (const char* cp = std::getenv("CUDA_PATH")) cdirs.push_back(std::string(cp) + "\\bin");
            for (const auto& dir : cdirs) {
                char abs_dir[MAX_PATH] = {};
                const char* dp = (GetFullPathNameA(dir.c_str(), MAX_PATH, abs_dir, nullptr) > 0) ? abs_dir : dir.c_str();
                for (const char* lt : {"cublasLt64_13.dll", "cublasLt64_12.dll"}) {
                    std::string lt_full = std::string(dp) + "\\" + lt;
                    if (GetFileAttributesA(lt_full.c_str()) != INVALID_FILE_ATTRIBUTES) {
                        (void)LoadLibraryExA(lt_full.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                    }
                }
                for (const char* n : cublass) {
                    std::string full = std::string(dp) + "\\" + n;
                    if (GetFileAttributesA(full.c_str()) != INVALID_FILE_ATTRIBUTES) {
                        h_cublas_ = static_cast<void*>(LoadLibraryExA(full.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                        if (h_cublas_) break;
                    }
                }
                if (h_cublas_) break;
            }
        }
#else
        const char* cublass[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so"};
        for (const char* n : cublass) {
            h_cublas_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (h_cublas_) break;
        }
        if (!h_cublas_) {
            try {
                namespace fs = std::filesystem;
                std::vector<fs::path> dirs = {fs::path("./lib"), fs::path("../lib")};
                if (const char* cp = std::getenv("CUDA_PATH"); cp && *cp) {
                    dirs.push_back(fs::path(cp) / "lib64");
                }
                dirs.push_back(fs::path("/usr/local/cuda/lib64"));
                for (const auto& d : dirs) {
                    std::error_code ec;
                    if (!fs::exists(d, ec)) continue;
                    for (const char* lt : {"libcublasLt.so.13", "libcublasLt.so.12"}) {
                        fs::path ltf = d / lt;
                        if (fs::exists(ltf, ec)) (void)dlopen(ltf.c_str(), RTLD_NOW | RTLD_GLOBAL);
                    }
                    for (const char* n : cublass) {
                        fs::path full = d / n;
                        if (fs::exists(full, ec)) {
                            h_cublas_ = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL);
                            if (h_cublas_) break;
                        }
                    }
                    if (h_cublas_) break;
                }
            } catch (...) {
            }
        }
#endif
        if (h_cublas_) {
            cublasCreate_v2_   = reinterpret_cast<pfn_cublasCreate_v2>(sym(h_cublas_, "cublasCreate_v2"));
            cublasDestroy_v2_  = reinterpret_cast<pfn_cublasDestroy_v2>(sym(h_cublas_, "cublasDestroy_v2"));
            cublasSetStream_v2_ = reinterpret_cast<pfn_cublasSetStream_v2>(sym(h_cublas_, "cublasSetStream_v2"));
            cublasSetMathMode_ = reinterpret_cast<pfn_cublasSetMathMode>(sym(h_cublas_, "cublasSetMathMode"));
            cublasGemmEx_      = reinterpret_cast<pfn_cublasGemmEx>(sym(h_cublas_, "cublasGemmEx"));
            if (!cublasCreate_v2_ || !cublasDestroy_v2_ || !cublasSetStream_v2_ || !cublasGemmEx_) {
                h_cublas_ = nullptr;
            }
        }
        // Optional cuBLASLt dynamic loading for top-K heuristic Tensor Core GEMM autotuning
#if defined(_WIN32)
        const char* cublaslts[] = {"cublasLt64_13.dll", "cublasLt64_12.dll"};
        for (const char* n : cublaslts) {
            h_cublaslt_ = static_cast<void*>(LoadLibraryA(n));
            if (h_cublaslt_) break;
        }
        if (!h_cublaslt_) {
            std::vector<std::string> ltdirs;
            char mod_path[MAX_PATH] = {};
            HMODULE hm = nullptr;
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(&create_all_cuda_backends), &hm) &&
                GetModuleFileNameA(hm, mod_path, MAX_PATH) > 0) {
                std::string mp(mod_path);
                auto slash = mp.find_last_of("\\/");
                if (slash != std::string::npos) {
                    std::string mdir = mp.substr(0, slash);
                    ltdirs.push_back(mdir);
                    ltdirs.push_back(mdir + "\\..\\lib");
                }
            }
            ltdirs.push_back("lib");
            if (const char* cp = std::getenv("CUDA_PATH")) ltdirs.push_back(std::string(cp) + "\\bin");
            for (const auto& dir : ltdirs) {
                char abs_dir[MAX_PATH] = {};
                const char* dp = (GetFullPathNameA(dir.c_str(), MAX_PATH, abs_dir, nullptr) > 0) ? abs_dir : dir.c_str();
                for (const char* n : cublaslts) {
                    std::string full = std::string(dp) + "\\" + n;
                    if (GetFileAttributesA(full.c_str()) != INVALID_FILE_ATTRIBUTES) {
                        h_cublaslt_ = static_cast<void*>(LoadLibraryExA(full.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                        if (h_cublaslt_) break;
                    }
                }
                if (h_cublaslt_) break;
            }
        }
#else
        for (const char* n : {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"}) {
            h_cublaslt_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (h_cublaslt_) break;
        }
        if (!h_cublaslt_) {
            for (const char* p : {"/usr/local/cuda/lib64/libcublasLt.so.13", "/usr/local/cuda/lib64/libcublasLt.so.12"}) {
                h_cublaslt_ = dlopen(p, RTLD_NOW | RTLD_LOCAL);
                if (h_cublaslt_) break;
            }
        }
#endif
        if (h_cublaslt_) {
            cublasLtCreate_                  = reinterpret_cast<pfn_cublasLtCreate>(sym(h_cublaslt_, "cublasLtCreate"));
            cublasLtDestroy_                 = reinterpret_cast<pfn_cublasLtDestroy>(sym(h_cublaslt_, "cublasLtDestroy"));
            cublasLtMatmulDescCreate_        = reinterpret_cast<pfn_cublasLtMatmulDescCreate>(sym(h_cublaslt_, "cublasLtMatmulDescCreate"));
            cublasLtMatmulDescDestroy_       = reinterpret_cast<pfn_cublasLtMatmulDescDestroy>(sym(h_cublaslt_, "cublasLtMatmulDescDestroy"));
            cublasLtMatmulDescSetAttribute_  = reinterpret_cast<pfn_cublasLtMatmulDescSetAttribute>(sym(h_cublaslt_, "cublasLtMatmulDescSetAttribute"));
            cublasLtMatrixLayoutCreate_      = reinterpret_cast<pfn_cublasLtMatrixLayoutCreate>(sym(h_cublaslt_, "cublasLtMatrixLayoutCreate"));
            cublasLtMatrixLayoutDestroy_     = reinterpret_cast<pfn_cublasLtMatrixLayoutDestroy>(sym(h_cublaslt_, "cublasLtMatrixLayoutDestroy"));
            cublasLtMatmulPreferenceCreate_  = reinterpret_cast<pfn_cublasLtMatmulPreferenceCreate>(sym(h_cublaslt_, "cublasLtMatmulPreferenceCreate"));
            cublasLtMatmulPreferenceDestroy_ = reinterpret_cast<pfn_cublasLtMatmulPreferenceDestroy>(sym(h_cublaslt_, "cublasLtMatmulPreferenceDestroy"));
            cublasLtMatmulPreferenceSetAttr_ = reinterpret_cast<pfn_cublasLtMatmulPreferenceSetAttr>(sym(h_cublaslt_, "cublasLtMatmulPreferenceSetAttribute"));
            cublasLtMatmulAlgoGetHeuristic_  = reinterpret_cast<pfn_cublasLtMatmulAlgoGetHeuristic>(sym(h_cublaslt_, "cublasLtMatmulAlgoGetHeuristic"));
            cublasLtMatmul_                  = reinterpret_cast<pfn_cublasLtMatmul>(sym(h_cublaslt_, "cublasLtMatmul"));
            if (!cublasLtCreate_ || !cublasLtDestroy_ || !cublasLtMatmulDescCreate_ || !cublasLtMatmulDescDestroy_ ||
                !cublasLtMatmulDescSetAttribute_ || !cublasLtMatrixLayoutCreate_ || !cublasLtMatrixLayoutDestroy_ ||
                !cublasLtMatmulPreferenceCreate_ || !cublasLtMatmulPreferenceDestroy_ || !cublasLtMatmulPreferenceSetAttr_ ||
                !cublasLtMatmulAlgoGetHeuristic_ || !cublasLtMatmul_) {
                h_cublaslt_ = nullptr;
            }
        }
        return true;
    }

    void release_state(CudaTicketState* st) noexcept {
        if (!st) return;
        if (st->dW && st->owns_w) { cuMemFree_(st->dW); st->dW = 0; }
        st->dX = 0;
        st->dB = 0;
        st->dY = 0;
    }

    void shutdown_locked() noexcept {
        if (ctx_ && cuCtxSetCurrent_) cuCtxSetCurrent_(ctx_);
        if (cublas_ && cublasDestroy_v2_) { cublasDestroy_v2_(cublas_); cublas_ = nullptr; }
        cublas_ready_ = false;
        if (cublaslt_ws_) { cuMemFree_(cublaslt_ws_); cublaslt_ws_ = 0; cublaslt_ws_size_ = 0; }
        if (cublaslt_ && cublasLtDestroy_) { cublasLtDestroy_(cublaslt_); cublaslt_ = nullptr; }
        cublaslt_ready_ = false;
        if (pinned_x_ && cuMemFreeHost_) { cuMemFreeHost_(pinned_x_); pinned_x_ = nullptr; pinned_x_cap_ = 0; }
        if (pinned_y_ && cuMemFreeHost_) { cuMemFreeHost_(pinned_y_); pinned_y_ = nullptr; pinned_y_cap_ = 0; }
        if (scratch_x_)      { cuMemFree_(scratch_x_);      scratch_x_ = 0;      scratch_x_cap_ = 0; }
        if (scratch_x_q8_)   { cuMemFree_(scratch_x_q8_);   scratch_x_q8_ = 0;   scratch_x_q8_cap_ = 0; }
        if (scratch_b_)      { cuMemFree_(scratch_b_);      scratch_b_ = 0;      scratch_b_cap_ = 0; }
        if (scratch_y_)      { cuMemFree_(scratch_y_);      scratch_y_ = 0;      scratch_y_cap_ = 0; }
        if (scratch_w_bf16_) { cuMemFree_(scratch_w_bf16_); scratch_w_bf16_ = 0; scratch_w_bf16_cap_ = 0; }
        if (mod_)    { cuModuleUnload_(mod_); mod_ = nullptr; }
        if (stream_) { cuStreamDestroy_(stream_); stream_ = nullptr; }
        if (ctx_)    { cuCtxDestroy_(ctx_); ctx_ = nullptr; }
        available_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    void* h_cu_     = nullptr;
    void* h_nvrtc_  = nullptr;
    void* h_cublas_ = nullptr;
    void* h_cublaslt_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublaslt_ = nullptr;
    CUdeviceptr cublaslt_ws_ = 0;
    std::size_t cublaslt_ws_size_ = 0;
    bool cublas_ready_ = false;
    bool cublaslt_ready_ = false;
    AcceleratorCaps caps_;
    int dev_ordinal_ = 0;
    bool available_ = false;
    int cc_major_   = 7;
    CUdevice   dev_    = 0;
    CUcontext  ctx_    = nullptr;
    CUstream   stream_ = nullptr;
    CUmodule   mod_    = nullptr;
    CUfunction f_nop_  = nullptr, f_bw_ = nullptr, f_bf16_ = nullptr, f_bf16_tiled_ = nullptr;
    CUfunction f_q8_   = nullptr, f_q4_ = nullptr, f_q5_0_ = nullptr, f_q4_k_ = nullptr, f_q5_k_ = nullptr, f_q6_k_ = nullptr;
    CUfunction f_flash_gqa_ = nullptr;
    CUfunction f_quant_x_q8_ = nullptr;
    CUfunction f_q8_dp4a_ = nullptr, f_q4_dp4a_ = nullptr, f_q5_0_dp4a_ = nullptr, f_q4_k_dp4a_ = nullptr, f_q5_k_dp4a_ = nullptr, f_q6_k_dp4a_ = nullptr;
    CUfunction f_tc_bf16_ = nullptr, f_tc_q8_ = nullptr, f_tc_q4_ = nullptr, f_tc_q5_0_ = nullptr, f_tc_q4_k_ = nullptr, f_tc_q5_k_ = nullptr, f_tc_q6_k_ = nullptr;
    CUfunction f_dequant_q8_ = nullptr, f_dequant_q4_ = nullptr, f_dequant_q5_0_ = nullptr, f_dequant_q4_k_ = nullptr, f_dequant_q5_k_ = nullptr, f_dequant_q6_k_ = nullptr;
    CUfunction f_f16_rows_ = nullptr;
    CUfunction f_f16_ = nullptr, f_fp8_ = nullptr, f_int8_ = nullptr, f_q4_1_ = nullptr, f_q5_1_ = nullptr;
    CUfunction f_q2_k_ = nullptr, f_q3_k_ = nullptr, f_iq4_nl_ = nullptr, f_iq4_xs_ = nullptr;
    CUfunction f_dequant_f16_ = nullptr, f_dequant_fp8_ = nullptr, f_dequant_int8_ = nullptr;
    CUfunction f_dequant_q4_1_ = nullptr, f_dequant_q5_1_ = nullptr, f_dequant_q2_k_ = nullptr;
    CUfunction f_dequant_q3_k_ = nullptr, f_dequant_iq4_nl_ = nullptr, f_dequant_iq4_xs_ = nullptr;
    CUfunction f_add_bias_bf16_ = nullptr;
    CUfunction f_rmsnorm_ = nullptr, f_fused_res_norm_ = nullptr, f_res_add_ = nullptr;
    CUfunction f_tensor_attention_ = nullptr, f_warp_attention_ = nullptr, f_rope_kv_ = nullptr, f_flash_gqa_res_ = nullptr, f_swiglu_ = nullptr;
    CUfunction f_gather_last_ = nullptr, f_argmax_s1_ = nullptr, f_argmax_s2_ = nullptr, f_bf16_to_f32_ = nullptr;
    CUfunction f_fused_qkv_bf16_ = nullptr, f_fused_qkv_q8_ = nullptr, f_fused_qkv_q4_ = nullptr;
    CUfunction f_fused_qkv_q4_k_ = nullptr, f_fused_qkv_q5_k_ = nullptr, f_fused_qkv_q6_k_ = nullptr;
    CUfunction f_fused_gu_bf16_ = nullptr, f_fused_gu_q8_ = nullptr, f_fused_gu_q4_ = nullptr;
    CUfunction f_fused_gu_q4_k_ = nullptr, f_fused_gu_q5_k_ = nullptr, f_fused_gu_q6_k_ = nullptr;
    CUfunction f_rope_kv_qkv_ = nullptr, f_rope_kv_paged_ = nullptr;
    CUfunction f_flash_split_kv_ = nullptr, f_flash_reduce_ = nullptr;
    CUfunction f_split_q_gate_ = nullptr, f_apply_attn_gate_ = nullptr;
    CUfunction f_geglu_ = nullptr, f_softcap_f32_ = nullptr, f_rmsnorm_inplace_ = nullptr;
    CUfunction f_bf16_v4_r1_ = nullptr, f_bf16_v4_r2_ = nullptr, f_bf16_v4_r4_ = nullptr;
    CUfunction f_bf16_sk2_ = nullptr, f_bf16_sk4_ = nullptr, f_fused_gu_bf16_v4_ = nullptr;
    CUfunction f_repack_q8a_ = nullptr, f_q8a_r1_ = nullptr, f_q8a_r2_ = nullptr, f_q8a_r4_ = nullptr;
    CUfunction f_q8a_sk2_ = nullptr, f_q8a_sk4_ = nullptr, f_fused_gu_q8a_ = nullptr, f_dequant_q8a_ = nullptr;
    CUfunction f_q4k_v4_r1_ = nullptr, f_q4k_v4_r2_ = nullptr, f_q4k_v4_sk2_ = nullptr, f_q4k_v4_sk4_ = nullptr;
    CUfunction f_fused_gu_q4k_v4_ = nullptr, f_dequant_q4k_v2_ = nullptr;
    CUfunction f_repack_q6ka_ = nullptr, f_q6ka_r1_ = nullptr, f_q6ka_r2_ = nullptr;
    CUfunction f_q6ka_sk2_ = nullptr, f_q6ka_sk4_ = nullptr, f_dequant_q6ka_ = nullptr;
    CUfunction f_fa2_d128_32x32_ = nullptr, f_fa2_d128_64x32_ = nullptr, f_fa2_d128_64x64_ = nullptr;
    CUfunction f_fa2_d128_64x64_causal_ = nullptr, f_fa2_d128_128x64_4w_ = nullptr, f_fa2_d128_128x64_4w_causal_ = nullptr;
    CUfunction f_fa2_d64_64x32_ = nullptr, f_fa2_d64_64x64_ = nullptr, f_fa2_d64_128x64_ = nullptr;
    CUfunction f_fa2_d256_32x32_ = nullptr, f_fa2_d256_64x32_ = nullptr, f_fa2_d256_64x64_ = nullptr;
    CUfunction f_flash_dec_gqa_v2_ = nullptr, f_flash_red_v2_ = nullptr;
    CUfunction f_rmsnorm_v4_ = nullptr, f_fused_rn_v4_ = nullptr, f_swiglu_packed_v4_ = nullptr;
    CUfunction f_add_bias_v4_ = nullptr, f_rope_kv_packed_ = nullptr, f_rope_kv_packed_fast_ = nullptr;
    CUfunction f_embed_bf16_ = nullptr, f_embed_q8a_ = nullptr, f_embed_q6ka_ = nullptr;
    CUfunction f_embed_f16_ = nullptr, f_embed_q4a_ = nullptr;
    CUfunction f_f16_v4_r1_ = nullptr, f_f16_v4_r2_ = nullptr, f_f16_v4_r4_ = nullptr;
    CUfunction f_f16_sk2_ = nullptr, f_f16_sk4_ = nullptr, f_f16_cs_r2_ = nullptr, f_f16_cs_k64_ = nullptr;
    CUfunction f_fused_gu_act_f16_ = nullptr, f_bf16_to_f16_v4_ = nullptr, f_f16_to_bf16_inp_v4_ = nullptr, f_all_finite_ = nullptr;
    CUfunction f_bf16_cs_r2_ = nullptr, f_bf16_cs_k64_ = nullptr;
    CUfunction f_q8a_cs_r2_ = nullptr, f_q8a_cs_k64_ = nullptr, f_fused_gu_act_q8a_ = nullptr, f_dequant_q8a_f16_ = nullptr;
    CUfunction f_repack_q4a_ = nullptr, f_q4a_r1_ = nullptr, f_q4a_r2_ = nullptr, f_q4a_r4_ = nullptr;
    CUfunction f_q4a_sk2_ = nullptr, f_q4a_sk4_ = nullptr, f_q4a_cs_r2_ = nullptr, f_q4a_cs_k64_ = nullptr;
    CUfunction f_fused_gu_act_q4a_ = nullptr, f_dequant_q4a_ = nullptr, f_dequant_q4a_f16_ = nullptr;
    CUfunction f_build_screen_q4a_ = nullptr, f_quant_x_q8_norms_ = nullptr;
    CUfunction f_screen_lm_head_q4a_ = nullptr, f_screen_pick_lb_ = nullptr, f_screen_verify_ = nullptr;
    CUfunction f_build_screen_q8a_ = nullptr, f_screen_lm_head_q8a_ = nullptr;
    CUfunction f_f16_cs_r1_ = nullptr, f_bf16_cs_r1_ = nullptr;
    CUfunction f_f16_cs_r4_ = nullptr, f_bf16_cs_r4_ = nullptr, f_q8a_cs_r4_ = nullptr, f_q4a_cs_r4_ = nullptr;
    CUfunction f_few_rows_[4][4][3] = {}; // [q4, q8, f16, bf16][2, 4, 8, 16 input rows][1, 2, 4 weight rows per warp]
    CUfunction f_tiles_[2][3][3] = {};    // [q4, q8][16, 32, 64 input rows][a weight row split over 1, 2, 4 warps]
    CUfunction f_quant_tiles_ = nullptr;
    CUfunction f_quant_x_q8a_ = nullptr, f_glu_quant_q8a_ = nullptr;
    CUfunction f_imma_q8a_32x64_ = nullptr, f_imma_q8a_64x64_ = nullptr, f_imma_q8a_64x128_ = nullptr, f_imma_q8a_128x64_ = nullptr;
    CUfunction f_imma_q4a_32x64_ = nullptr, f_imma_q4a_64x64_ = nullptr, f_imma_q4a_64x128_ = nullptr, f_imma_q4a_128x64_ = nullptr;
    CUfunction f_imma_q8a_64x128_8w_ = nullptr, f_imma_q8a_128x128_8w_ = nullptr;
    CUfunction f_imma_q4a_64x128_8w_ = nullptr, f_imma_q4a_128x128_8w_ = nullptr;
    CUfunction f_fused_nrn_v4_ = nullptr, f_rope_kv_packed_qknorm_ = nullptr;
    CUfunction f_bf16_to_f32_v4_ = nullptr, f_f32_to_bf16_v4_ = nullptr, f_embed_q8a_f32_ = nullptr;
    CUfunction f_rmsnorm_f32_v4_ = nullptr, f_fused_rn_f32_v4_ = nullptr, f_fused_nrn_f32_v4_ = nullptr;
    CUfunction f_res_add_f32_bf16_ = nullptr, f_gather_last_f32_rn_ = nullptr;
    CUdeviceptr scratch_x_ = 0, scratch_x_q8_ = 0, scratch_b_ = 0, scratch_y_ = 0, scratch_w_bf16_ = 0;
    std::size_t scratch_x_cap_ = 0, scratch_x_q8_cap_ = 0, scratch_b_cap_ = 0, scratch_y_cap_ = 0, scratch_w_bf16_cap_ = 0;
    void* pinned_x_ = nullptr;
    void* pinned_y_ = nullptr;
    std::size_t pinned_x_cap_ = 0, pinned_y_cap_ = 0;
    std::vector<bf16> host_y_stage_;

    pfn_cuInit                  cuInit_ = nullptr;
    pfn_cuDeviceGetCount        cuDeviceGetCount_ = nullptr;
    pfn_cuDeviceGet             cuDeviceGet_ = nullptr;
    pfn_cuDeviceGetName         cuDeviceGetName_ = nullptr;
    pfn_cuDeviceTotalMem_v2     cuDeviceTotalMem_ = nullptr;
    pfn_cuDeviceGetAttribute    cuDeviceGetAttribute_ = nullptr;
    pfn_cuCtxCreate_v2          cuCtxCreate_ = nullptr;
    pfn_cuCtxDestroy_v2         cuCtxDestroy_ = nullptr;
    pfn_cuCtxSetCurrent         cuCtxSetCurrent_ = nullptr;
    pfn_cuStreamCreate          cuStreamCreate_ = nullptr;
    pfn_cuStreamDestroy_v2      cuStreamDestroy_ = nullptr;
    pfn_cuStreamSynchronize     cuStreamSynchronize_ = nullptr;
    pfn_cuMemAlloc_v2           cuMemAlloc_ = nullptr;
    pfn_cuMemFree_v2            cuMemFree_ = nullptr;
    pfn_cuMemHostAlloc          cuMemHostAlloc_ = nullptr;
    pfn_cuMemFreeHost           cuMemFreeHost_ = nullptr;
    pfn_cuDeviceCanAccessPeer   cuDeviceCanAccessPeer_ = nullptr;
    pfn_cuCtxEnablePeerAccess   cuCtxEnablePeerAccess_ = nullptr;
    pfn_cuMemcpyPeerAsync       cuMemcpyPeerAsync_ = nullptr;
    pfn_cuMemGetInfo_v2         cuMemGetInfo_ = nullptr;
    pfn_cuMemcpyHtoDAsync_v2    cuMemcpyHtoDAsync_ = nullptr;
    pfn_cuMemcpyDtoHAsync_v2    cuMemcpyDtoHAsync_ = nullptr;
    pfn_cuMemcpyDtoDAsync_v2    cuMemcpyDtoDAsync_ = nullptr;
    pfn_cuModuleLoadData        cuModuleLoadData_ = nullptr;
    pfn_cuModuleUnload          cuModuleUnload_ = nullptr;
    pfn_cuModuleGetFunction     cuModuleGetFunction_ = nullptr;
    pfn_cuLaunchKernel          cuLaunchKernel_ = nullptr;
    pfn_cuStreamBeginCapture_v2 cuStreamBeginCapture_ = nullptr;
    pfn_cuStreamEndCapture      cuStreamEndCapture_ = nullptr;
    pfn_cuGraphInstantiateFlags cuGraphInstantiateFlags_ = nullptr;
    pfn_cuGraphInstantiate_v2   cuGraphInstantiate_v2_ = nullptr;
    pfn_cuGraphLaunch           cuGraphLaunch_ = nullptr;
    pfn_cuGraphExecDestroy      cuGraphExecDestroy_ = nullptr;
    pfn_cuGraphDestroy          cuGraphDestroy_ = nullptr;
    pfn_cuEventCreate           cuEventCreate_ = nullptr;
    pfn_cuEventDestroy_v2       cuEventDestroy_ = nullptr;
    pfn_cuEventRecord           cuEventRecord_ = nullptr;
    pfn_cuEventSynchronize      cuEventSynchronize_ = nullptr;
    pfn_cuEventElapsedTime      cuEventElapsedTime_ = nullptr;
    pfn_cuFuncSetAttribute      cuFuncSetAttribute_ = nullptr;

    pfn_nvrtcCreateProgram   nvrtcCreateProgram_ = nullptr;
    pfn_nvrtcCompileProgram  nvrtcCompileProgram_ = nullptr;
    pfn_nvrtcGetPTXSize      nvrtcGetPTXSize_ = nullptr;
    pfn_nvrtcGetPTX          nvrtcGetPTX_ = nullptr;
    pfn_nvrtcDestroyProgram  nvrtcDestroyProgram_ = nullptr;

    pfn_cublasCreate_v2   cublasCreate_v2_ = nullptr;
    pfn_cublasDestroy_v2  cublasDestroy_v2_ = nullptr;
    pfn_cublasSetStream_v2 cublasSetStream_v2_ = nullptr;
    pfn_cublasSetMathMode cublasSetMathMode_ = nullptr;
    pfn_cublasGemmEx      cublasGemmEx_ = nullptr;

    pfn_cublasLtCreate                    cublasLtCreate_ = nullptr;
    pfn_cublasLtDestroy                   cublasLtDestroy_ = nullptr;
    pfn_cublasLtMatmulDescCreate          cublasLtMatmulDescCreate_ = nullptr;
    pfn_cublasLtMatmulDescDestroy         cublasLtMatmulDescDestroy_ = nullptr;
    pfn_cublasLtMatmulDescSetAttribute    cublasLtMatmulDescSetAttribute_ = nullptr;
    pfn_cublasLtMatrixLayoutCreate        cublasLtMatrixLayoutCreate_ = nullptr;
    pfn_cublasLtMatrixLayoutDestroy       cublasLtMatrixLayoutDestroy_ = nullptr;
    pfn_cublasLtMatmulPreferenceCreate    cublasLtMatmulPreferenceCreate_ = nullptr;
    pfn_cublasLtMatmulPreferenceDestroy   cublasLtMatmulPreferenceDestroy_ = nullptr;
    pfn_cublasLtMatmulPreferenceSetAttr   cublasLtMatmulPreferenceSetAttr_ = nullptr;
    pfn_cublasLtMatmulAlgoGetHeuristic    cublasLtMatmulAlgoGetHeuristic_ = nullptr;
    pfn_cublasLtMatmul                    cublasLtMatmul_ = nullptr;
};

struct CudaDeviceWeight {
    CUdeviceptr packed = 0;
    CUdeviceptr  dW = 0;
    CUdeviceptr  dB = 0;
    CUdeviceptr  dW_qs = 0;   // Q8_0 aligned int8[N,K] or Q6_K aligned ql[N, nb*128]
    CUdeviceptr  dW_sc = 0;   // Q8_0 aligned fp16[N,K/32] or Q6_K aligned sc[N, nb*16]
    CUdeviceptr  dW_qh = 0;   // Q6_K aligned qh[N, nb*64]
    CUdeviceptr  dW_d  = 0;   // Q6_K aligned fp16[N, nb]
    WeightFormat fmt = WeightFormat::BF16;
    std::size_t  N = 0;
    std::size_t  K = 0;
    float        tensor_scale = 1.0f;
    bool         has_bias = false;
    bool         aligned_repack = false;
    enum Sums { Checked, Proven, F32 } sums = Checked; // may products be summed in F16? See CudaResidentTransformer::half_sums
};

struct CudaResidentLayer {
    CUdeviceptr d_in_norm       = 0;
    CUdeviceptr d_post_norm     = 0;
    CUdeviceptr d_pre_ffn_norm  = 0;
    CUdeviceptr d_post_ffn_norm = 0;
    CUdeviceptr d_q_norm        = 0;
    CUdeviceptr d_k_norm        = 0;
    float       norm_eps        = 1e-6f;
    int         zero_centered   = 0;
    int         has_qn          = 0;
    int         has_kn          = 0;
    bool        has_output_gate = false;
    bool        use_geglu       = false;
    bool        has_4norm       = false;
    bool        has_fused_qkv   = false;
    bool        has_fused_gu    = false;
    unsigned int sliding_window = 0;
    float       attn_softcap    = 0.0f;
    float       attn_scale_over = 0.0f;
    CudaDeviceWeight wq, wk, wv, wo, w_qkv;
    CudaDeviceWeight w_gate, w_up, w_down, w_gu;
};

class CudaResidentTransformer final : public IResidentTransformer {
public:
    explicit CudaResidentTransformer(CudaBackend& backend) : parent_(backend) {}

    ~CudaResidentTransformer() override { destroy_all(); }

    Status init(const ResidentModelDesc& desc) {
        if (!parent_.is_available()) return fail(ErrorCode::BackendUnavailable, "CUDA not initialized");
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.intermediate_size == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256 || desc.num_heads == 0 || desc.num_kv_heads == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc");
        }

        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);

        H_            = desc.hidden_size;
        I_            = desc.intermediate_size;
        V_            = desc.vocab_size;
        num_heads_    = desc.num_heads;
        num_kv_heads_ = desc.num_kv_heads;
        head_dim_     = desc.head_dim;
        rotary_dim_   = (desc.rotary_dim > 0) ? desc.rotary_dim : desc.head_dim;
        max_seq_      = desc.max_seq_len;
        max_batch_    = std::max<std::size_t>(1, desc.max_batch_size);
        kv_dtype_     = desc.kv_dtype;
        rope_interleaved_ = desc.rope_interleaved ? 1 : 0;
        q_dim_        = num_heads_ * head_dim_;
        kv_dim_       = num_kv_heads_ * head_dim_;

        if (parent_.cuMemAlloc_(&d_dummy_buf_, 64) != CUDA_SUCCESS) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA dummy alloc failed");
        }
        if (parent_.cuEventCreate_) {
            (void)parent_.cuEventCreate_(&ev_start_, 0);
            (void)parent_.cuEventCreate_(&ev_stop_, 0);
        }
        if (parent_.cuMemHostAlloc_) {
            (void)parent_.cuMemHostAlloc_(&h_pin_meta_, 64 * sizeof(unsigned int), 0);
            (void)parent_.cuMemHostAlloc_(&h_pin_tok_,  64 * sizeof(unsigned int), 0);
            constexpr unsigned int kSeenByGpu = 2; // CU_MEMHOSTALLOC_DEVICEMAP
            if (parent_.f_all_finite_ && parent_.cuMemHostAlloc_(&h_overflow_, 64, kSeenByGpu) != CUDA_SUCCESS) h_overflow_ = nullptr;
            if (h_overflow_) *static_cast<unsigned int*>(h_overflow_) = 0;
        }

        auto alloc_and_copy = [&](const void* src, std::size_t bytes, CUdeviceptr& dst) -> bool {
            if (!src || bytes == 0) { dst = 0; return true; }
            if (parent_.cuMemAlloc_(&dst, bytes) != CUDA_SUCCESS) return false;
            allocated_.push_back(dst);
            if (parent_.cuMemcpyHtoDAsync_(dst, src, bytes, parent_.stream_) != CUDA_SUCCESS) return false;
            return true;
        };

        auto repack_if_aligned = [&](CUdeviceptr d_raw, CudaDeviceWeight& out) -> bool {
            if (out.fmt == WeightFormat::GGUF_Q8_0 && (out.K % 32) == 0 && parent_.f_repack_q8a_) {
                const std::size_t nb = out.K >> 5;
                CUdeviceptr d_qs = 0, d_sc = 0;
                if (parent_.cuMemAlloc_(&d_qs, out.N * out.K) != CUDA_SUCCESS ||
                    parent_.cuMemAlloc_(&d_sc, out.N * nb * sizeof(unsigned short)) != CUDA_SUCCESS) {
                    if (d_qs) parent_.cuMemFree_(d_qs);
                    if (d_sc) parent_.cuMemFree_(d_sc);
                    return false;
                }
                unsigned int uN = static_cast<unsigned int>(out.N);
                unsigned int uK = static_cast<unsigned int>(out.K);
                unsigned long long total_sb = static_cast<unsigned long long>(out.N) * nb;
                void* rargs[] = {&d_raw, &d_qs, &d_sc, &uN, &uK};
                if (parent_.cuLaunchKernel_(parent_.f_repack_q8a_,
                        static_cast<unsigned int>((total_sb + 255ull) / 256ull), 1, 1,
                        256, 1, 1, 0, parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) {
                    parent_.cuMemFree_(d_qs);
                    parent_.cuMemFree_(d_sc);
                    return false;
                }
                parent_.cuStreamSynchronize_(parent_.stream_);
                allocated_.push_back(d_qs);
                allocated_.push_back(d_sc);
                out.dW_qs = d_qs;
                out.dW_sc = d_sc;
                out.aligned_repack = true;
                return true;
            }
            if (out.fmt == WeightFormat::GGUF_Q4_0 && (out.K % 32) == 0 && parent_.f_repack_q4a_) {
                const std::size_t nb = out.K >> 5;
                CUdeviceptr d_qs = 0, d_sc = 0;
                if (parent_.cuMemAlloc_(&d_qs, out.N * (out.K >> 1)) != CUDA_SUCCESS ||
                    parent_.cuMemAlloc_(&d_sc, out.N * nb * sizeof(unsigned short)) != CUDA_SUCCESS) {
                    if (d_qs) parent_.cuMemFree_(d_qs);
                    if (d_sc) parent_.cuMemFree_(d_sc);
                    return false;
                }
                unsigned int uN = static_cast<unsigned int>(out.N);
                unsigned int uK = static_cast<unsigned int>(out.K);
                unsigned long long total_sb = static_cast<unsigned long long>(out.N) * nb;
                void* rargs[] = {&d_raw, &d_qs, &d_sc, &uN, &uK};
                if (parent_.cuLaunchKernel_(parent_.f_repack_q4a_,
                        static_cast<unsigned int>((total_sb + 255ull) / 256ull), 1, 1,
                        256, 1, 1, 0, parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) {
                    parent_.cuMemFree_(d_qs);
                    parent_.cuMemFree_(d_sc);
                    return false;
                }
                parent_.cuStreamSynchronize_(parent_.stream_);
                allocated_.push_back(d_qs);
                allocated_.push_back(d_sc);
                out.dW_qs = d_qs;
                out.dW_sc = d_sc;
                out.aligned_repack = true;
                return true;
            }
            if (out.fmt == WeightFormat::GGUF_Q6_K && (out.K % 256) == 0 && parent_.f_repack_q6ka_) {
                const std::size_t nb = out.K / 256;
                CUdeviceptr d_ql = 0, d_qh = 0, d_sc = 0, d_d = 0;
                if (parent_.cuMemAlloc_(&d_ql, out.N * nb * 128) != CUDA_SUCCESS ||
                    parent_.cuMemAlloc_(&d_qh, out.N * nb * 64)  != CUDA_SUCCESS ||
                    parent_.cuMemAlloc_(&d_sc, out.N * nb * 16)  != CUDA_SUCCESS ||
                    parent_.cuMemAlloc_(&d_d,  out.N * nb * 2)   != CUDA_SUCCESS) {
                    if (d_ql) parent_.cuMemFree_(d_ql);
                    if (d_qh) parent_.cuMemFree_(d_qh);
                    if (d_sc) parent_.cuMemFree_(d_sc);
                    if (d_d)  parent_.cuMemFree_(d_d);
                    return false;
                }
                unsigned int uN = static_cast<unsigned int>(out.N);
                unsigned int uK = static_cast<unsigned int>(out.K);
                unsigned long long total_sb = static_cast<unsigned long long>(out.N) * nb;
                void* rargs[] = {&d_raw, &d_ql, &d_qh, &d_sc, &d_d, &uN, &uK};
                if (parent_.cuLaunchKernel_(parent_.f_repack_q6ka_,
                        static_cast<unsigned int>((total_sb + 255ull) / 256ull), 1, 1,
                        256, 1, 1, 0, parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) {
                    parent_.cuMemFree_(d_ql); parent_.cuMemFree_(d_qh);
                    parent_.cuMemFree_(d_sc); parent_.cuMemFree_(d_d);
                    return false;
                }
                parent_.cuStreamSynchronize_(parent_.stream_);
                allocated_.push_back(d_ql); allocated_.push_back(d_qh);
                allocated_.push_back(d_sc); allocated_.push_back(d_d);
                out.dW_qs = d_ql; out.dW_qh = d_qh; out.dW_sc = d_sc; out.dW_d = d_d;
                out.aligned_repack = true;
                return true;
            }
            return false;
        };

        auto make_subview = [&](const CudaDeviceWeight& full, std::size_t row_off, std::size_t row_cnt,
                                CUdeviceptr sub_bias, bool has_b, CudaDeviceWeight& sub) {
            sub = full;
            sub.N = row_cnt;
            sub.dB = has_b ? sub_bias : d_dummy_buf_;
            sub.has_bias = has_b;
            if (full.aligned_repack) {
                if (full.fmt == WeightFormat::GGUF_Q8_0) {
                    sub.dW_qs = full.dW_qs + row_off * full.K;
                    sub.dW_sc = full.dW_sc + row_off * (full.K >> 5) * sizeof(unsigned short);
                } else if (full.fmt == WeightFormat::GGUF_Q4_0) {
                    sub.dW_qs = full.dW_qs + row_off * (full.K >> 1);
                    sub.dW_sc = full.dW_sc + row_off * (full.K >> 5) * sizeof(unsigned short);
                } else if (full.fmt == WeightFormat::GGUF_Q6_K) {
                    const std::size_t nb = full.K / 256;
                    sub.dW_qs = full.dW_qs + row_off * nb * 128;
                    sub.dW_qh = full.dW_qh + row_off * nb * 64;
                    sub.dW_sc = full.dW_sc + row_off * nb * 16;
                    sub.dW_d  = full.dW_d  + row_off * nb * 2;
                }
            } else {
                std::size_t dummy_off = 0, stride_bytes = 0;
                QuantLinearWeight tmp{};
                tmp.ptr = reinterpret_cast<const std::uint8_t*>(1);
                tmp.format = full.fmt; tmp.rows = full.N; tmp.cols = full.K;
                CudaBackend::slice_bytes(tmp, row_off, row_cnt, dummy_off, stride_bytes);
                sub.dW = full.dW + dummy_off;
            }
        };

        auto upload_weight = [&](const QuantLinearWeight& W, const float* bias, CudaDeviceWeight& out) -> bool {
            if (!CudaBackend::supports_linear_weight(W)) return false;
            std::size_t off = 0, len = 0;
            if (!CudaBackend::slice_bytes(W, 0, W.rows, off, len)) return false;
            out = {};
            out.fmt          = W.format;
            out.N            = W.rows;
            out.K            = W.cols;
            out.tensor_scale = W.tensor_scale;
            out.has_bias     = (bias != nullptr);
            if (bias) {
                if (!alloc_and_copy(bias, W.rows * sizeof(float), out.dB)) return false;
            } else {
                out.dB = d_dummy_buf_;
            }
            const bool want_repack = (W.format == WeightFormat::GGUF_Q8_0 && (W.cols % 32) == 0 && parent_.f_repack_q8a_) ||
                                     (W.format == WeightFormat::GGUF_Q4_0 && (W.cols % 32) == 0 && parent_.f_repack_q4a_) ||
                                     (W.format == WeightFormat::GGUF_Q6_K && (W.cols % 256) == 0 && parent_.f_repack_q6ka_);
            if (want_repack) {
                CUdeviceptr d_tmp = 0;
                if (parent_.cuMemAlloc_(&d_tmp, len) != CUDA_SUCCESS) return false;
                if (parent_.cuMemcpyHtoDAsync_(d_tmp, W.ptr + off, len, parent_.stream_) != CUDA_SUCCESS) {
                    parent_.cuMemFree_(d_tmp);
                    return false;
                }
                bool ok = repack_if_aligned(d_tmp, out);
                parent_.cuMemFree_(d_tmp);
                if (ok) return true;
            }
            if (!alloc_and_copy(W.ptr + off, len, out.dW)) return false;
            return true;
        };

        auto upload_concat_weights = [&](const std::vector<const QuantLinearWeight*>& ws,
                                         const std::vector<const float*>& biases,
                                         CudaDeviceWeight& out) -> bool {
            std::size_t total_rows = 0, total_len = 0;
            std::vector<std::size_t> offs(ws.size()), lens(ws.size());
            bool any_bias = false;
            for (std::size_t i = 0; i < ws.size(); ++i) {
                if (!CudaBackend::supports_linear_weight(*ws[i])) return false;
                if (!CudaBackend::slice_bytes(*ws[i], 0, ws[i]->rows, offs[i], lens[i])) return false;
                total_rows += ws[i]->rows;
                total_len  += lens[i];
                if (biases[i] != nullptr) any_bias = true;
            }
            out = {};
            out.fmt          = ws[0]->format;
            out.N            = total_rows;
            out.K            = ws[0]->cols;
            out.tensor_scale = ws[0]->tensor_scale;
            out.has_bias     = any_bias;
            if (any_bias) {
                std::vector<float> hb(total_rows, 0.0f);
                std::size_t r = 0;
                for (std::size_t i = 0; i < ws.size(); ++i) {
                    if (biases[i]) std::memcpy(hb.data() + r, biases[i], ws[i]->rows * sizeof(float));
                    r += ws[i]->rows;
                }
                if (!alloc_and_copy(hb.data(), total_rows * sizeof(float), out.dB)) return false;
            } else {
                out.dB = d_dummy_buf_;
            }
            const bool want_repack = (out.fmt == WeightFormat::GGUF_Q8_0 && (out.K % 32) == 0 && parent_.f_repack_q8a_) ||
                                     (out.fmt == WeightFormat::GGUF_Q4_0 && (out.K % 32) == 0 && parent_.f_repack_q4a_) ||
                                     (out.fmt == WeightFormat::GGUF_Q6_K && (out.K % 256) == 0 && parent_.f_repack_q6ka_);
            CUdeviceptr d_buf = 0;
            if (parent_.cuMemAlloc_(&d_buf, total_len) != CUDA_SUCCESS) return false;
            std::size_t byte_cur = 0;
            for (std::size_t i = 0; i < ws.size(); ++i) {
                if (parent_.cuMemcpyHtoDAsync_(d_buf + byte_cur, ws[i]->ptr + offs[i], lens[i], parent_.stream_) != CUDA_SUCCESS) {
                    parent_.cuMemFree_(d_buf);
                    return false;
                }
                byte_cur += lens[i];
            }
            if (want_repack) {
                bool ok = repack_if_aligned(d_buf, out);
                parent_.cuMemFree_(d_buf);
                if (ok) return true;
                return false;
            }
            allocated_.push_back(d_buf);
            out.dW = d_buf;
            return true;
        };

        const std::size_t table_bytes = max_seq_ * (rotary_dim_ / 2) * sizeof(float);
        if (!alloc_and_copy(desc.cos_table, table_bytes, d_cos_tbl_) ||
            !alloc_and_copy(desc.sin_table, table_bytes, d_sin_tbl_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA RoPE table upload failed");
        }

        if (desc.cos_table_local && desc.sin_table_local &&
            (!alloc_and_copy(desc.cos_table_local, table_bytes, d_cos_local_) ||
             !alloc_and_copy(desc.sin_table_local, table_bytes, d_sin_local_))) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA local RoPE upload failed");
        }
        layers_.resize(desc.layers.size());
        any_output_gate_ = false;
        any_4norm_ = false;
        any_large_qkv_bias_ = false;
        for (std::size_t i = 0; i < desc.layers.size(); ++i) {
            const auto& src = desc.layers[i];
            auto& dst       = layers_[i];
            dst.norm_eps        = src.norm_eps;
            dst.zero_centered   = src.norm_zero_centered ? 1 : 0;
            dst.has_qn          = (src.q_norm_w != nullptr) ? 1 : 0;
            dst.has_kn          = (src.k_norm_w != nullptr) ? 1 : 0;
            dst.has_output_gate = src.has_output_gate && (src.wq.rows == 2 * q_dim_);
            dst.use_geglu       = src.use_geglu;
            dst.has_4norm       = (src.pre_ffn_norm_w != nullptr && src.post_ffn_norm_w != nullptr);
            dst.sliding_window  = static_cast<unsigned int>(src.sliding_window);
            dst.attn_softcap    = src.attn_logit_softcap;
            dst.attn_scale_over = src.attn_scale_override;
            if (dst.has_output_gate) any_output_gate_ = true;
            if (dst.has_4norm) any_4norm_ = true;
            auto check_large_bias = [&](const float* b, std::size_t n) {
                if (!b || any_large_qkv_bias_) return;
                for (std::size_t bi = 0; bi < n; ++bi) {
                    if (std::fabs(b[bi]) > 4.0f) { any_large_qkv_bias_ = true; return; }
                }
            };
            check_large_bias(src.bq, q_dim_);
            check_large_bias(src.bk, kv_dim_);
            check_large_bias(src.bv, kv_dim_);

            if (!alloc_and_copy(src.in_norm_w, H_ * sizeof(bf16), dst.d_in_norm) ||
                !alloc_and_copy(src.post_norm_w, H_ * sizeof(bf16), dst.d_post_norm)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA norm upload failed");
            }
            if (dst.has_4norm) {
                if (!alloc_and_copy(src.pre_ffn_norm_w, H_ * sizeof(bf16), dst.d_pre_ffn_norm) ||
                    !alloc_and_copy(src.post_ffn_norm_w, H_ * sizeof(bf16), dst.d_post_ffn_norm)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA 4-norm upload failed");
                }
            }
            if (src.q_norm_w) {
                if (!alloc_and_copy(src.q_norm_w, head_dim_ * sizeof(bf16), dst.d_q_norm)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA q_norm upload failed");
                }
            } else {
                dst.d_q_norm = d_dummy_buf_;
            }
            if (src.k_norm_w) {
                if (!alloc_and_copy(src.k_norm_w, head_dim_ * sizeof(bf16), dst.d_k_norm)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA k_norm upload failed");
                }
            } else {
                dst.d_k_norm = d_dummy_buf_;
            }

            // Fuse QKV into one contiguous weight when formats match (zero extra VRAM!)
            const bool can_fuse_qkv = !dst.has_output_gate &&
                src.wq.format == src.wk.format && src.wq.format == src.wv.format &&
                src.wq.tensor_scale == 1.0f && src.wk.tensor_scale == 1.0f && src.wv.tensor_scale == 1.0f &&
                src.wq.cols == H_ && src.wk.cols == H_ && src.wv.cols == H_;
            if (can_fuse_qkv && upload_concat_weights({&src.wq, &src.wk, &src.wv}, {src.bq, src.bk, src.bv}, dst.w_qkv)) {
                dst.has_fused_qkv = true;
                make_subview(dst.w_qkv, 0, q_dim_, dst.w_qkv.dB, src.bq != nullptr, dst.wq);
                make_subview(dst.w_qkv, q_dim_, kv_dim_, dst.w_qkv.dB + q_dim_ * sizeof(float), src.bk != nullptr, dst.wk);
                make_subview(dst.w_qkv, q_dim_ + kv_dim_, kv_dim_, dst.w_qkv.dB + (q_dim_ + kv_dim_) * sizeof(float), src.bv != nullptr, dst.wv);
            } else {
                if (!upload_weight(src.wq, src.bq, dst.wq) ||
                    !upload_weight(src.wk, src.bk, dst.wk) ||
                    !upload_weight(src.wv, src.bv, dst.wv)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident QKV upload failed");
                }
            }

            if (!upload_weight(src.wo, nullptr, dst.wo)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident wo upload failed");
            }

            // Fuse Gate+Up into one contiguous weight when formats match (zero extra VRAM!)
            const bool can_fuse_gu = (src.w_gate.format == src.w_up.format) &&
                src.w_gate.tensor_scale == 1.0f && src.w_up.tensor_scale == 1.0f &&
                src.w_gate.rows == I_ && src.w_up.rows == I_ && src.w_gate.cols == H_ && src.w_up.cols == H_;
            if (can_fuse_gu && upload_concat_weights({&src.w_gate, &src.w_up}, {nullptr, nullptr}, dst.w_gu)) {
                dst.has_fused_gu = true;
                make_subview(dst.w_gu, 0, I_, d_dummy_buf_, false, dst.w_gate);
                make_subview(dst.w_gu, I_, I_, d_dummy_buf_, false, dst.w_up);
            } else {
                if (!upload_weight(src.w_gate, nullptr, dst.w_gate) ||
                    !upload_weight(src.w_up,   nullptr, dst.w_up)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident gate/up upload failed");
                }
            }

            if (!upload_weight(src.w_down, nullptr, dst.w_down)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident down upload failed");
            }
        }

        has_lm_head_ = desc.has_lm_head;
        embed_tied_with_lm_head_ = desc.embed_tied_with_lm_head;
        embed_scale_ = desc.embed_scale;
        final_logit_softcap_ = desc.final_logit_softcap;
        use_f32_residual_ = (any_4norm_ || embed_scale_ > 2.0f || final_logit_softcap_ > 0.0f) &&
                            (H_ % 8) == 0 && parent_.f_bf16_to_f32_v4_ != nullptr &&
                            parent_.f_f32_to_bf16_v4_ != nullptr && parent_.f_rmsnorm_f32_v4_ != nullptr &&
                            parent_.f_fused_rn_f32_v4_ != nullptr && parent_.f_fused_nrn_f32_v4_ != nullptr &&
                            parent_.f_res_add_f32_bf16_ != nullptr && parent_.f_gather_last_f32_rn_ != nullptr;
        if (has_lm_head_) {
            final_norm_eps_           = desc.final_norm_eps;
            final_norm_zero_centered_ = desc.final_norm_zero_centered ? 1 : 0;
            if (!alloc_and_copy(desc.final_norm_w, H_ * sizeof(bf16), d_final_norm_) ||
                !upload_weight(desc.lm_head_w, nullptr, lm_head_)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident lm_head upload failed");
            }
        }

        if (!alloc_kv_buffers(max_batch_) ||
            !ensure_tok_capacity_locked(std::max<std::size_t>(128, max_batch_)) ||
            !ensure_batch_meta_locked(max_batch_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident scratch/KV alloc failed");
        }

        init_screened_lm_head_locked();
        parent_.cuStreamSynchronize_(parent_.stream_);
        search_ = desc.kernel_search ? desc.kernel_search : std::make_shared<strategy::KernelSearch>();
        prefix_ = "cuda." + std::to_string(parent_.caps_.device_index) + "." +
                  std::to_string(layers_.size()) + ".";
        prove_half_sums(desc);
        autotune_decode_locked();
        cache_prefill_weights();
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return layers_.size(); }
    bool        has_lm_head() const noexcept override { return has_lm_head_; }
    bool        graph_enabled() const noexcept override {
        for (const auto& kv : graph_cache_) {
            if (kv.second.exec != nullptr) return true;
        }
        return false;
    }

    void reset() noexcept override {}
    void rewind(std::size_t, std::size_t) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= max_batch_) return {};
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        invalidate_graph_locked();
        if (!alloc_kv_buffers(batch_size) || !ensure_batch_meta_locked(batch_size)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA KV resize failed");
        }
        max_batch_ = batch_size;
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in,
        std::size_t seq_len,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_len == 0) {
            return fail(ErrorCode::InvalidArgument, "Resident forward_greedy requires lm_head and seq_len > 0");
        }
        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(seq_len)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }
        if (seq_len > 1) {
            ensure_tuned_for_seq_locked(seq_len);
        }

        const std::size_t h_bytes = seq_len * H_ * sizeof(bf16);
        if (h_bytes <= 16u * 1024u * 1024u && ensure_pinned_hidden_locked(h_bytes)) {
            std::memcpy(h_pin_hidden_, hidden_in, h_bytes);
            parent_.cuMemcpyHtoDAsync_(d_hidden_, h_pin_hidden_, h_bytes, parent_.stream_);
        } else {
            parent_.cuMemcpyHtoDAsync_(d_hidden_, hidden_in, h_bytes, parent_.stream_);
        }

        out_linear_ops  = 0;
        out_linear_rows = 0;

        if (seq_len == 1) {
            const std::size_t split_b = choose_split_bucket(past_len + 1, 1);
            if (h_pin_meta_) {
                auto* pm = static_cast<unsigned int*>(h_pin_meta_);
                pm[0] = static_cast<unsigned int>(past_len);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &pm[0], sizeof(unsigned int), parent_.stream_);
            } else {
                unsigned int u_past = static_cast<unsigned int>(past_len);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &u_past, sizeof(unsigned int), parent_.stream_);
            }
            const std::uint64_t key = (split_b << 40) | (1ULL << 16) | 1ULL;
            if (!run_with_graph_locked(key, [&]() { return enqueue_forward_greedy_ops(1, 1, split_b); })) {
                return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
            }
            count_forward_ops(1, true, out_linear_ops, out_linear_rows);
        } else {
            const std::size_t split_b = choose_split_bucket(1, seq_len);
            if (h_pin_meta_) {
                auto* pm = static_cast<unsigned int*>(h_pin_meta_);
                pm[0] = static_cast<unsigned int>(past_len);
                pm[1] = 0u;
                pm[2] = static_cast<unsigned int>(seq_len);
                pm[3] = static_cast<unsigned int>(seq_len - 1);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &pm[0], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &pm[1], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &pm[2], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_last_idx_, &pm[3], sizeof(unsigned int), parent_.stream_);
            } else {
                unsigned int u_past = static_cast<unsigned int>(past_len);
                unsigned int u_off = 0u, u_len = static_cast<unsigned int>(seq_len), u_last = static_cast<unsigned int>(seq_len - 1);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &u_past, sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &u_off,  sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &u_len,  sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_last_idx_, &u_last, sizeof(unsigned int), parent_.stream_);
            }
            // Capture CUDA Graph for repeated prefills (past_len == 0, seq_len <= 8192)
            const bool can_prefill_graph = (past_len == 0 && seq_len >= 16 && seq_len <= 8192);
            bool ok = false;
            if (can_prefill_graph) {
                const std::uint64_t key = (1ULL << 48) | (split_b << 40) | (1ULL << 16) | static_cast<std::uint64_t>(seq_len);
                ok = run_with_graph_locked(key, [&]() { return enqueue_forward_greedy_ops(seq_len, 1, split_b); });
            } else {
                ok = enqueue_forward_greedy_ops(seq_len, 1, split_b);
            }
            if (!ok) {
                return fail(ErrorCode::DeviceLost, "CUDA resident prefill failed");
            }
            count_forward_ops(seq_len, true, out_linear_ops, out_linear_rows);
        }

        unsigned int tok = 0;
        if (h_pin_tok_) {
            parent_.cuMemcpyDtoHAsync_(h_pin_tok_, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
            if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "CUDA resident sync failed");
            }
            tok = *static_cast<unsigned int*>(h_pin_tok_);
        } else {
            parent_.cuMemcpyDtoHAsync_(&tok, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
            if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "CUDA resident sync failed");
            }
        }
        if (overflow_locked()) { lk.unlock(); return forward_greedy(hidden_in, seq_len, past_len, out_linear_ops, out_linear_rows); }
        return static_cast<std::size_t>(tok);
    }

    bool supports_gpu_embedding() const noexcept override {
        if (!has_lm_head_ || !embed_tied_with_lm_head_ || (H_ % 8) != 0) return false;
        if (lm_head_.fmt == WeightFormat::BF16 && lm_head_.tensor_scale == 1.0f && parent_.f_embed_bf16_) return true;
        if (lm_head_.fmt == WeightFormat::F16 && lm_head_.tensor_scale == 1.0f && parent_.f_embed_f16_) return true;
        if (lm_head_.fmt == WeightFormat::GGUF_Q8_0 && lm_head_.aligned_repack && parent_.f_embed_q8a_) return true;
        if (lm_head_.fmt == WeightFormat::GGUF_Q4_0 && lm_head_.aligned_repack && (H_ % 32) == 0 && parent_.f_embed_q4a_) return true;
        if (lm_head_.fmt == WeightFormat::GGUF_Q6_K && lm_head_.aligned_repack && (H_ % 256) == 0 && parent_.f_embed_q6ka_) return true;
        return false;
    }

    Result<std::size_t> forward_tokens_greedy(
        std::span<const std::size_t> tokens,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        const std::size_t seq_len = tokens.size();
        if (!supports_gpu_embedding() || seq_len == 0) {
            return fail(ErrorCode::InvalidArgument, "Resident forward_tokens_greedy invalid args");
        }
        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(seq_len)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }
        if (seq_len > 1) {
            ensure_tuned_for_seq_locked(seq_len);
        }

        const std::size_t id_bytes = seq_len * sizeof(unsigned int);
        if (ensure_pinned_tok_ids_locked(id_bytes)) {
            auto* dst = static_cast<unsigned int*>(h_pin_tok_ids_);
            for (std::size_t i = 0; i < seq_len; ++i) dst[i] = static_cast<unsigned int>(tokens[i]);
            parent_.cuMemcpyHtoDAsync_(d_tok_ids_, h_pin_tok_ids_, id_bytes, parent_.stream_);
        } else {
            h_tok_ids_tmp_.resize(seq_len);
            for (std::size_t i = 0; i < seq_len; ++i) h_tok_ids_tmp_[i] = static_cast<unsigned int>(tokens[i]);
            parent_.cuMemcpyHtoDAsync_(d_tok_ids_, h_tok_ids_tmp_.data(), id_bytes, parent_.stream_);
        }

        out_linear_ops  = 0;
        out_linear_rows = 0;

        if (seq_len == 1) {
            const std::size_t split_b = choose_split_bucket(past_len + 1, 1);
            if (h_pin_meta_) {
                auto* pm = static_cast<unsigned int*>(h_pin_meta_);
                pm[0] = static_cast<unsigned int>(past_len);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &pm[0], sizeof(unsigned int), parent_.stream_);
            } else {
                unsigned int u_past = static_cast<unsigned int>(past_len);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &u_past, sizeof(unsigned int), parent_.stream_);
            }
            const std::uint64_t key = (1ULL << 50) | (split_b << 40) | (1ULL << 16) | 1ULL;
            if (!run_with_graph_locked(key, [&]() {
                return enqueue_gpu_embedding(1) && enqueue_forward_greedy_ops(1, 1, split_b);
            })) {
                return fail(ErrorCode::DeviceLost, "CUDA resident token forward failed");
            }
            count_forward_ops(1, true, out_linear_ops, out_linear_rows);
        } else {
            const std::size_t split_b = choose_split_bucket(1, seq_len);
            if (h_pin_meta_) {
                auto* pm = static_cast<unsigned int*>(h_pin_meta_);
                pm[0] = static_cast<unsigned int>(past_len);
                pm[1] = 0u;
                pm[2] = static_cast<unsigned int>(seq_len);
                pm[3] = static_cast<unsigned int>(seq_len - 1);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &pm[0], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &pm[1], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &pm[2], sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_last_idx_, &pm[3], sizeof(unsigned int), parent_.stream_);
            } else {
                unsigned int u_past = static_cast<unsigned int>(past_len);
                unsigned int u_off = 0u, u_len = static_cast<unsigned int>(seq_len), u_last = static_cast<unsigned int>(seq_len - 1);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &u_past, sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &u_off,  sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &u_len,  sizeof(unsigned int), parent_.stream_);
                parent_.cuMemcpyHtoDAsync_(d_last_idx_, &u_last, sizeof(unsigned int), parent_.stream_);
            }
            const bool can_prefill_graph = (past_len == 0 && seq_len >= 16 && seq_len <= 8192);
            bool ok = false;
            if (can_prefill_graph) {
                const std::uint64_t key = (1ULL << 50) | (1ULL << 48) | (split_b << 40) | (1ULL << 16) | static_cast<std::uint64_t>(seq_len);
                ok = run_with_graph_locked(key, [&]() {
                    return enqueue_gpu_embedding(seq_len) && enqueue_forward_greedy_ops(seq_len, 1, split_b);
                });
            } else {
                ok = enqueue_gpu_embedding(seq_len) && enqueue_forward_greedy_ops(seq_len, 1, split_b);
            }
            if (!ok) {
                return fail(ErrorCode::DeviceLost, "CUDA resident token prefill failed");
            }
            count_forward_ops(seq_len, true, out_linear_ops, out_linear_rows);
        }

        unsigned int tok = 0;
        if (h_pin_tok_) {
            parent_.cuMemcpyDtoHAsync_(h_pin_tok_, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
            if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "CUDA resident token sync failed");
            }
            tok = *static_cast<unsigned int*>(h_pin_tok_);
        } else {
            parent_.cuMemcpyDtoHAsync_(&tok, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
            if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "CUDA resident token sync failed");
            }
        }
        if (overflow_locked()) { lk.unlock(); return forward_tokens_greedy(tokens, past_len, out_linear_ops, out_linear_rows); }
        return static_cast<std::size_t>(tok);
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid resident forward_batch_greedy args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        bool all_decode = true;
        for (std::size_t s : seq_lens) {
            total_tok += s;
            if (s != 1) all_decode = false;
        }
        if (total_tok == 0) return std::vector<std::size_t>{};

        if (auto st = ensure_batch_capacity(B); !st) return std::unexpected(st.error());

        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }
        if (total_tok > 1) ensure_tuned_for_seq_locked(total_tok);

        if (all_decode) prepare_rows_locked(B);
        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        std::size_t max_past = 0;
        for (std::size_t i = 0; i < B; ++i) max_past = std::max(max_past, past_lens[i] + seq_lens[i]);
        const std::size_t split_b = all_decode ? row_splits(B, max_past) : choose_split_bucket(max_past, total_tok);
        row_attention_ = all_decode;
        const bool bucket_graph = all_decode &&
            (B == 1 || B == 2 || B == 4 || B == 8 || B == 16 || B == 32);
        bool ok = false;
        if (bucket_graph) {
            const std::uint64_t key = (split_b << 40) | (static_cast<std::uint64_t>(B) << 16) | static_cast<std::uint64_t>(B);
            ok = run_with_graph_locked(key, [&]() { return enqueue_forward_greedy_ops(total_tok, B, split_b); });
        } else {
            ok = enqueue_forward_greedy_ops(total_tok, B, split_b);
        }
        row_attention_ = false;
        if (!ok) {
            return fail(ErrorCode::DeviceLost, "CUDA resident batch greedy failed");
        }
        count_forward_ops(B, true, out_linear_ops, out_linear_rows);

        std::vector<unsigned int> h_toks(B, 0u);
        parent_.cuMemcpyDtoHAsync_(h_toks.data(), d_argmax_out_, B * sizeof(unsigned int), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA resident batch sync failed");
        }
        if (overflow_locked()) { lk.unlock(); return forward_batch_greedy(hidden_in, seq_lens, past_lens, out_linear_ops, out_linear_rows); }
        std::vector<std::size_t> out(B);
        for (std::size_t b = 0; b < B; ++b) out[b] = static_cast<std::size_t>(h_toks[b]);
        return out;
    }

    Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in,
        std::size_t seq_len,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !hidden_in || seq_len == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid resident forward_verify_greedy args");
        }
        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(seq_len) ||
            !ensure_batch_meta_locked(std::max(max_batch_, seq_len))) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA verify scratch resize failed");
        }

        parent_.cuMemcpyHtoDAsync_(d_hidden_, hidden_in, seq_len * H_ * sizeof(bf16), parent_.stream_);
        unsigned int u_past = static_cast<unsigned int>(past_len);
        unsigned int u_off  = 0u;
        unsigned int u_len  = static_cast<unsigned int>(seq_len);
        parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &u_past, sizeof(unsigned int), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &u_off,  sizeof(unsigned int), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &u_len,  sizeof(unsigned int), parent_.stream_);

        auto enqueue_verify = [&]() -> bool {
            if (!enqueue_layers_only(seq_len, 1, false, 1u)) return false;
            unsigned int uM = static_cast<unsigned int>(seq_len);
            unsigned int uH = static_cast<unsigned int>(H_);
            if (use_f32_residual_ && d_hidden_f32_) {
                void* nargs[] = {&d_hidden_f32_, &d_final_norm_, &d_normed_, &uM, &uH,
                                 &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_f32_v4_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
            } else {
                void* nargs[] = {&d_hidden_, &d_final_norm_, &d_normed_, &uM, &uH,
                                 &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
            }
            if (!enqueue_linear(d_normed_, lm_head_, d_logits_, seq_len, false)) return false;
            unsigned int uB = static_cast<unsigned int>(seq_len);
            unsigned int uV = static_cast<unsigned int>(V_);
            unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(256, (V_ + 1023) / 1024));
            void* a1args[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &uB, &uV};
            if (parent_.cuLaunchKernel_(parent_.f_argmax_s1_, uG, uB, 1, 256, 1, 1, 0,
                                        parent_.stream_, a1args, nullptr) != CUDA_SUCCESS) return false;
            void* a2args[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
            return parent_.cuLaunchKernel_(parent_.f_argmax_s2_, uB, 1, 1, 256, 1, 1, 0,
                                           parent_.stream_, a2args, nullptr) == CUDA_SUCCESS;
        };

        bool ok = false;
        if (seq_len <= 16) {
            const std::uint64_t key = (1ULL << 32) | (1ULL << 16) | static_cast<std::uint64_t>(seq_len);
            ok = run_with_graph_locked(key, enqueue_verify);
        } else {
            ok = enqueue_verify();
        }
        if (!ok) {
            return fail(ErrorCode::DeviceLost, "CUDA resident forward_verify_greedy failed");
        }

        std::vector<unsigned int> h_toks(seq_len, 0u);
        parent_.cuMemcpyDtoHAsync_(h_toks.data(), d_argmax_out_, seq_len * sizeof(unsigned int), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA verify sync failed");
        }
        if (overflow_locked()) { lk.unlock(); return forward_verify_greedy(hidden_in, seq_len, past_len, out_linear_ops, out_linear_rows); }
        count_forward_ops(seq_len, true, out_linear_ops, out_linear_rows);
        std::vector<std::size_t> out(seq_len);
        for (std::size_t i = 0; i < seq_len; ++i) out[i] = static_cast<std::size_t>(h_toks[i]);
        return out;
    }

    Status forward_logits(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        float* logits_out,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !logits_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid resident forward_logits args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }
        if (total_tok > 1) ensure_tuned_for_seq_locked(total_tok);

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        std::size_t max_past = 0;
        for (std::size_t i = 0; i < B; ++i) max_past = std::max(max_past, past_lens[i] + seq_lens[i]);
        if (!enqueue_layers_and_final_norm(total_tok, B, choose_split_bucket(max_past, total_tok), B)) {
            return fail(ErrorCode::DeviceLost, "CUDA resident logits forward failed");
        }
        if (!enqueue_linear(d_normed_, lm_head_, d_logits_, B, false)) {
            return fail(ErrorCode::DeviceLost, "CUDA resident lm_head failed");
        }
        unsigned int total_l = static_cast<unsigned int>(B * V_);
        void* cargs[] = {&d_logits_, &d_logits_f32_, &total_l};
        if (parent_.cuLaunchKernel_(parent_.f_bf16_to_f32_, (total_l + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                    parent_.stream_, cargs, nullptr) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA drex_bf16_to_f32 failed");
        }
        if (final_logit_softcap_ > 0.0f && parent_.f_softcap_f32_) {
            float cap = final_logit_softcap_;
            void* sargs[] = {&d_logits_f32_, &total_l, &cap};
            if (parent_.cuLaunchKernel_(parent_.f_softcap_f32_, (total_l + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) {
                return fail(ErrorCode::DeviceLost, "CUDA drex_softcap_f32 failed");
            }
        }
        parent_.cuMemcpyDtoHAsync_(logits_out, d_logits_f32_, B * V_ * sizeof(float), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA logits sync failed");
        }
        if (overflow_locked()) { lk.unlock(); return forward_logits(hidden_in, seq_lens, past_lens, logits_out, out_linear_ops, out_linear_rows); }
        count_forward_ops(B, true, out_linear_ops, out_linear_rows);
        return {};
    }

    Status forward_layers(
        const bf16* hidden_in,
        bf16* hidden_out,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!hidden_in || !hidden_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid resident forward_layers args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (total_tok == 0) return {};
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }
        if (total_tok > 1) ensure_tuned_for_seq_locked(total_tok);

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_only(total_tok, B, false, 1u)) {
            return fail(ErrorCode::DeviceLost, "CUDA resident forward_layers failed");
        }
        if (use_f32_residual_ && d_hidden_f32_) {
            unsigned int n_tot = static_cast<unsigned int>(total_tok * H_);
            void* cargs[] = {&d_hidden_f32_, &d_hidden_, &n_tot};
            if (parent_.cuLaunchKernel_(parent_.f_f32_to_bf16_v4_, ((n_tot + 7u) / 8u + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, cargs, nullptr) != CUDA_SUCCESS)
                return fail(ErrorCode::DeviceLost, "CUDA f32->bf16 hidden convert failed");
        }
        // Before the result is copied: the caller may want it where the input is
        if (half_used_ && parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) return fail(ErrorCode::DeviceLost, "CUDA forward_layers sync failed");
        if (overflow_locked()) { lk.unlock(); return forward_layers(hidden_in, hidden_out, seq_lens, past_lens, out_linear_ops, out_linear_rows); }
        parent_.cuMemcpyDtoHAsync_(hidden_out, d_hidden_, total_tok * H_ * sizeof(bf16), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA forward_layers sync failed");
        }
        count_forward_ops(B, false, out_linear_ops, out_linear_rows);
        return {};
    }

    bool supports_paged_kv() const noexcept override {
        return parent_.f_rope_kv_paged_ != nullptr && parent_.f_flash_split_kv_ != nullptr &&
               parent_.f_flash_reduce_ != nullptr;
    }

    Status init_paged_kv(std::size_t num_physical_blocks, std::size_t block_size) override {
        if (!supports_paged_kv()) {
            return fail(ErrorCode::UnsupportedDtype, "CUDA PagedAttention kernels unavailable");
        }
        if (num_physical_blocks == 0 || block_size == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid GPU paged KV dimensions");
        }
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (d_paged_k_pool_) { parent_.cuMemFree_(d_paged_k_pool_); d_paged_k_pool_ = 0; }
        if (d_paged_v_pool_) { parent_.cuMemFree_(d_paged_v_pool_); d_paged_v_pool_ = 0; }
        paged_block_bytes_ = layers_.size() * num_kv_heads_ * block_size * head_dim_ * sizeof(bf16);
        const std::size_t total_bytes = num_physical_blocks * paged_block_bytes_;
        if (parent_.cuMemAlloc_(&d_paged_k_pool_, total_bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_paged_v_pool_, total_bytes) != CUDA_SUCCESS) {
            if (d_paged_k_pool_) { parent_.cuMemFree_(d_paged_k_pool_); d_paged_k_pool_ = 0; }
            if (d_paged_v_pool_) { parent_.cuMemFree_(d_paged_v_pool_); d_paged_v_pool_ = 0; }
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA GPU paged KV pool allocation failed");
        }
        paged_num_blocks_ = num_physical_blocks;
        paged_block_size_ = block_size;
        return {};
    }

    Status copy_paged_block(std::uint32_t src_block, std::uint32_t dst_block) override {
        if (!d_paged_k_pool_ || !d_paged_v_pool_ || !parent_.cuMemcpyDtoDAsync_ ||
            src_block >= paged_num_blocks_ || dst_block >= paged_num_blocks_) {
            return fail(ErrorCode::InvalidArgument, "Invalid GPU paged block copy");
        }
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        const std::size_t src_off = static_cast<std::size_t>(src_block) * paged_block_bytes_;
        const std::size_t dst_off = static_cast<std::size_t>(dst_block) * paged_block_bytes_;
        if (parent_.cuMemcpyDtoDAsync_(d_paged_k_pool_ + dst_off, d_paged_k_pool_ + src_off, paged_block_bytes_, parent_.stream_) != CUDA_SUCCESS ||
            parent_.cuMemcpyDtoDAsync_(d_paged_v_pool_ + dst_off, d_paged_v_pool_ + src_off, paged_block_bytes_, parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA paged CoW block copy failed");
        }
        return {};
    }

    Result<std::vector<std::size_t>> forward_paged_greedy(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size() || !d_paged_k_pool_) {
            return fail(ErrorCode::InvalidArgument, "Invalid CUDA forward_paged_greedy args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0, max_past = 0;
        for (std::size_t i = 0; i < B; ++i) {
            total_tok += seq_lens[i];
            max_past = std::max(max_past, past_lens[i] + seq_lens[i]);
        }
        if (total_tok == 0) return std::vector<std::size_t>{};
        if (auto st = ensure_batch_capacity(B); !st) return std::unexpected(st.error());

        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA paged scratch resize failed");
        }
        if (block_tables.size() > bt_cap_) {
            if (d_block_tables_) { parent_.cuMemFree_(d_block_tables_); d_block_tables_ = 0; }
            const std::size_t need = std::max<std::size_t>(block_tables.size(), 256);
            if (parent_.cuMemAlloc_(&d_block_tables_, need * sizeof(unsigned int)) != CUDA_SUCCESS) {
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA block_tables alloc failed");
            }
            bt_cap_ = need;
        }
        if (!block_tables.empty()) {
            parent_.cuMemcpyHtoDAsync_(d_block_tables_, block_tables.data(),
                                       block_tables.size() * sizeof(unsigned int), parent_.stream_);
        }
        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        const std::size_t split_b = choose_split_bucket(max_past, total_tok);

        const bool fused_tail = (total_tok == B);
        if (!enqueue_layers_only(total_tok, B, fused_tail, split_b, true, max_blocks_per_seq)) {
            return fail(ErrorCode::DeviceLost, "CUDA paged layer execution failed");
        }
        if (!fused_tail) {
            unsigned int uB = static_cast<unsigned int>(B), uH = static_cast<unsigned int>(H_);
            if (use_f32_residual_ && d_hidden_f32_) {
                void* gnargs[] = {&d_hidden_f32_, &d_last_idx_, &d_final_norm_, &d_normed_, &uB, &uH,
                                  &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_gather_last_f32_rn_, uB, 1, 1, 256, 1, 1, 0, parent_.stream_, gnargs, nullptr) != CUDA_SUCCESS) {
                    return fail(ErrorCode::DeviceLost, "CUDA paged final norm f32 failed");
                }
            } else {
                void* gargs[] = {&d_hidden_, &d_delta_, &d_last_idx_, &uB, &uH};
                void* nargs[] = {&d_delta_, &d_final_norm_, &d_normed_, &uB, &uH,
                                 &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_gather_last_, (uH + 255u) / 256u, uB, 1, 256, 1, 1, 0, parent_.stream_, gargs, nullptr) != CUDA_SUCCESS ||
                    parent_.cuLaunchKernel_(parent_.f_rmsnorm_, uB, 1, 1, 256, 1, 1, 0, parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) {
                    return fail(ErrorCode::DeviceLost, "CUDA paged final norm failed");
                }
            }
        }
        if (!enqueue_linear(d_normed_, lm_head_, d_logits_, B, false)) {
            return fail(ErrorCode::DeviceLost, "CUDA paged lm_head failed");
        }
        unsigned int uB = static_cast<unsigned int>(B), uV = static_cast<unsigned int>(V_);
        unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(256, (V_ + 1023) / 1024));
        void* a1args[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &uB, &uV};
        void* a2args[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
        if (parent_.cuLaunchKernel_(parent_.f_argmax_s1_, uG, uB, 1, 256, 1, 1, 0, parent_.stream_, a1args, nullptr) != CUDA_SUCCESS ||
            parent_.cuLaunchKernel_(parent_.f_argmax_s2_, uB, 1, 1, 256, 1, 1, 0, parent_.stream_, a2args, nullptr) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA paged argmax failed");
        }
        count_forward_ops(B, true, out_linear_ops, out_linear_rows);
        std::vector<unsigned int> h_toks(B, 0u);
        parent_.cuMemcpyDtoHAsync_(h_toks.data(), d_argmax_out_, B * sizeof(unsigned int), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA paged forward sync failed");
        }
        if (overflow_locked()) { lk.unlock(); return forward_paged_greedy(hidden_in, seq_lens, past_lens, block_tables, max_blocks_per_seq, out_linear_ops, out_linear_rows); }
        std::vector<std::size_t> out(B);
        for (std::size_t b = 0; b < B; ++b) out[b] = static_cast<std::size_t>(h_toks[b]);
        return out;
    }

    std::size_t reserve_slots(std::size_t wanted) override {
        if (!has_lm_head_ || wanted == 0 || layers_.empty()) return 0;
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (wanted > max_batch_) {
            // More than fits is not refused by every driver: Windows moves the rest to main memory, which is far slower
            const std::size_t scales = kv_dtype_ == KvCacheDtype::BF16 ? 0 : 2 * layers_.size() * num_kv_heads_ * max_seq_ * sizeof(float);
            const std::size_t slot = 2 * slot_bytes() + scales;
            std::size_t fit = wanted, free = 0, total = 0;
            if (parent_.cuMemGetInfo_ && parent_.cuMemGetInfo_(&free, &total) == CUDA_SUCCESS) {
                const std::size_t keep = std::max<std::size_t>(total / 16, 256u << 20);
                fit = (std::max(free + max_batch_ * slot, keep) - keep) / slot;
            }
            const std::size_t n = std::min(wanted, std::max(fit, max_batch_));
            if (n < std::min<std::size_t>(wanted, 4)) return 0;
            if (n > max_batch_) {
                invalidate_graph_locked();
                if (!alloc_kv_buffers(n)) {
                    if (!alloc_kv_buffers(max_batch_)) max_batch_ = 0;
                    return 0;
                }
                max_batch_ = n;
            }
        }
        num_slots_ = std::min(wanted, max_batch_);
        if (!ensure_batch_meta_locked(std::max(max_batch_, num_slots_)) || !ensure_tok_capacity_locked(std::max<std::size_t>(1024, tok_cap_))) return 0;
        // Everything that depends on the size of a step is settled before the first request
        for (std::size_t m = 2; m <= num_slots_; m *= 2) prepare_rows_locked(m);
        prepare_rows_locked(num_slots_);
        // Any size can come up: requests join and leave at any time, prompts run in pieces, and guessed tokens add rows
        for (const std::size_t m : {16u, 32u, 64u, 128u, 256u, 512u, 768u, 1024u}) if (m <= max_seq_ * num_slots_) ensure_tuned_for_seq_locked(m);
        for (const std::size_t m : {16u, 32u, 64u}) // the output layer; its results need room first
            if (m <= 4 * num_slots_ && ensure_batch_meta_locked(std::max(max_batch_, m))) ensure_tuned_for_seq_locked(m, true);
        parent_.cuStreamSynchronize_(parent_.stream_);
        return num_slots_;
    }

    Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) override {
        if (from >= num_slots_ || to >= num_slots_ || tokens > max_seq_ || !parent_.cuMemcpyDtoDAsync_)
            return fail(ErrorCode::InvalidArgument, "Invalid CUDA slot copy");
        if (from == to || tokens == 0) return {};
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        const std::size_t heads = layers_.size() * num_kv_heads_, row = kv_row_bytes(), stride = max_seq_ * row;
        bool ok = true;
        for (const CUdeviceptr base : {d_kv_k_, d_kv_v_})
            for (std::size_t h = 0; h < heads && ok; ++h)
                ok = parent_.cuMemcpyDtoDAsync_(base + (to * heads + h) * stride, base + (from * heads + h) * stride, tokens * row, parent_.stream_) == CUDA_SUCCESS;
        if (kv_dtype_ != KvCacheDtype::BF16)
            for (const CUdeviceptr base : {d_kv_k_scales_, d_kv_v_scales_})
                for (std::size_t h = 0; h < heads && ok; ++h)
                    ok = parent_.cuMemcpyDtoDAsync_(base + (to * heads + h) * max_seq_ * sizeof(float), base + (from * heads + h) * max_seq_ * sizeof(float),
                                                    tokens * sizeof(float), parent_.stream_) == CUDA_SUCCESS;
        if (!ok) return fail(ErrorCode::DeviceLost, "CUDA slot copy failed");
        return {};
    }

    Result<SlotOutput> forward_slots(const SlotStep& step, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override {
        const std::size_t n = step.slots.size(), outputs = step.out_rows.size();
        if (!has_lm_head_ || n == 0 || step.seq_lens.size() != n || step.past_lens.size() != n)
            return fail(ErrorCode::InvalidArgument, "Invalid CUDA forward_slots args");
        std::size_t total = 0, longest = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (step.slots[i] >= num_slots_ || step.seq_lens[i] == 0 || step.past_lens[i] + step.seq_lens[i] > max_seq_)
                return fail(ErrorCode::InvalidArgument, "Invalid slot or length in CUDA forward_slots");
            total += step.seq_lens[i];
            longest = std::max(longest, step.past_lens[i] + step.seq_lens[i]);
        }
        const bool embed = supports_gpu_embedding();
        if (total != step.tokens.size() || outputs > total || (!embed && !step.hidden))
            return fail(ErrorCode::InvalidArgument, "Invalid tokens in CUDA forward_slots");

        std::unique_lock<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        // One sequence runs as a batch of one on its own part of the cache. More share a table with an entry for every slot.
        const std::size_t S = n == 1 ? 1 : num_slots_;
        const std::size_t ints = total + 3 * S + outputs;
        const std::size_t bytes = ints * sizeof(unsigned int) + (embed ? 0 : total * H_ * sizeof(bf16));
        if (!ensure_tok_capacity_locked(total) || !ensure_batch_meta_locked(std::max({max_batch_, S, outputs})) ||
            !pinned_locked(h_step_, h_step_cap_, bytes) || !pinned_locked(h_out_, h_out_cap_, std::max<std::size_t>(1, outputs) * sizeof(unsigned int)))
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        const bool decode = total == n && outputs == total;
        if (decode) prepare_rows_locked(total);
        else {
            if (total > 1) ensure_tuned_for_seq_locked(total);
            if (outputs > 1) ensure_tuned_for_seq_locked(outputs, true);
        }

        auto* ids  = static_cast<unsigned int*>(h_step_);
        auto* pos  = ids + total;
        auto* offs = pos + S;
        auto* lens = offs + S;
        auto* rows = lens + S;
        std::fill(pos, rows, 0u);
        for (std::size_t i = 0; i < total; ++i) ids[i] = static_cast<unsigned int>(step.tokens[i]);
        for (std::size_t i = 0, off = 0; i < n; off += step.seq_lens[i++]) {
            const std::size_t at = n == 1 ? 0 : step.slots[i];
            pos[at]  = static_cast<unsigned int>(step.past_lens[i]);
            offs[at] = static_cast<unsigned int>(off);
            lens[at] = static_cast<unsigned int>(step.seq_lens[i]);
        }
        for (std::size_t i = 0; i < outputs; ++i) rows[i] = static_cast<unsigned int>(step.out_rows[i]);
        h_lens_tmp_.assign(lens, lens + S);
        const auto upload = [&](CUdeviceptr to, const void* from, std::size_t size) {
            return size == 0 || parent_.cuMemcpyHtoDAsync_(to, from, size, parent_.stream_) == CUDA_SUCCESS;
        };
        bool ok = upload(d_pos_arr_, pos, S * sizeof(unsigned int)) && upload(d_seq_offs_, offs, S * sizeof(unsigned int)) &&
                  upload(d_seq_lens_, lens, S * sizeof(unsigned int)) && upload(d_last_idx_, rows, outputs * sizeof(unsigned int));
        if (embed) {
            ok = ok && upload(d_tok_ids_, ids, total * sizeof(unsigned int));
        } else {
            std::memcpy(ids + ints, step.hidden, total * H_ * sizeof(bf16));
            ok = ok && upload(d_hidden_, ids + ints, total * H_ * sizeof(bf16));
        }

        const CUdeviceptr all[] = {d_kv_k_, d_kv_v_, d_kv_k_scales_, d_kv_v_scales_};
        if (n == 1) {
            const std::size_t scales = step.slots[0] * layers_.size() * num_kv_heads_ * max_seq_ * sizeof(float);
            d_kv_k_ += step.slots[0] * slot_bytes();
            d_kv_v_ += step.slots[0] * slot_bytes();
            if (d_kv_k_scales_) d_kv_k_scales_ += scales;
            if (d_kv_v_scales_) d_kv_v_scales_ += scales;
        }
        const std::size_t splits = decode ? row_splits(total, longest) : choose_split_bucket(longest, total);
        row_attention_ = decode;
        const auto enqueue = [&] {
            if (embed && !enqueue_gpu_embedding(total)) return false;
            if (outputs == 0) return enqueue_layers_only(total, S, false, splits);
            return enqueue_forward_greedy_ops(total, S, splits, outputs, step.want_logits);
        };
        if (ok && decode) {
            const std::uint64_t key = (1ULL << 51) | (step.want_logits ? 1ULL << 50 : 0ULL) | (static_cast<std::uint64_t>(splits) << 40) |
                                      (static_cast<std::uint64_t>(n == 1 ? step.slots[0] : num_slots_) << 16) | total;
            ok = run_with_graph_locked(key, enqueue);
        } else {
            ok = ok && enqueue();
        }
        row_attention_ = false;
        d_kv_k_ = all[0]; d_kv_v_ = all[1]; d_kv_k_scales_ = all[2]; d_kv_v_scales_ = all[3];

        SlotOutput out;
        if (ok && outputs > 0) {
            ok = parent_.cuMemcpyDtoHAsync_(h_out_, d_argmax_out_, outputs * sizeof(unsigned int), parent_.stream_) == CUDA_SUCCESS;
            if (ok && step.want_logits) {
                unsigned int count = static_cast<unsigned int>(outputs * V_);
                void* cargs[] = {&d_logits_, &d_logits_f32_, &count};
                ok = pinned_locked(h_logits_, h_logits_cap_, outputs * V_ * sizeof(float)) &&
                     parent_.cuLaunchKernel_(parent_.f_bf16_to_f32_, (count + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                             parent_.stream_, cargs, nullptr) == CUDA_SUCCESS &&
                     parent_.cuMemcpyDtoHAsync_(h_logits_, d_logits_f32_, outputs * V_ * sizeof(float), parent_.stream_) == CUDA_SUCCESS;
                out.logits = static_cast<const float*>(h_logits_);
            }
        }
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS || !ok)
            return fail(ErrorCode::DeviceLost, "CUDA forward_slots failed");
        if (overflow_locked()) { lk.unlock(); return forward_slots(step, out_linear_ops, out_linear_rows); }
        out.best.assign(static_cast<const unsigned int*>(h_out_), static_cast<const unsigned int*>(h_out_) + outputs);
        count_forward_ops(outputs, outputs > 0, out_linear_ops, out_linear_rows);
        return out;
    }

private:
    static constexpr std::size_t kMaxKvSplits = 256;

    std::size_t kv_row_bytes() const noexcept {
        return kv_dtype_ == KvCacheDtype::BF16 ? head_dim_ * sizeof(bf16) : kv_dtype_ == KvCacheDtype::Q4_0 ? (head_dim_ + 1) / 2 : head_dim_;
    }
    std::size_t slot_bytes() const noexcept { return layers_.size() * num_kv_heads_ * max_seq_ * kv_row_bytes(); } // of keys, and again of values

    // Page-locked memory of at least `bytes`; the old contents are lost when it grows
    bool pinned_locked(void*& p, std::size_t& cap, std::size_t bytes) noexcept {
        if (p && bytes <= cap) return true;
        if (!parent_.cuMemHostAlloc_ || !parent_.cuMemFreeHost_) return false;
        parent_.cuStreamSynchronize_(parent_.stream_);
        if (p) parent_.cuMemFreeHost_(p);
        cap = std::max<std::size_t>(bytes + bytes / 2, 4096);
        if (parent_.cuMemHostAlloc_(&p, cap, 0) != CUDA_SUCCESS) { p = nullptr; cap = 0; }
        return p != nullptr;
    }

    // A decode step of `rows` sequences: kernels of the layers, the output layer, and into how many parts attention splits the keys
    void prepare_rows_locked(std::size_t rows) noexcept {
        if (rows > 1) {
            ensure_tuned_for_seq_locked(rows);
            ensure_tuned_for_seq_locked(rows, true);
        }
        const std::size_t mb = m_bucket_of(rows);
        if (rows <= 1 || kv_dtype_ != KvCacheDtype::BF16 || !parent_.f_flash_dec_gqa_v2_ || row_splits_.count({mb, 64})) return;
        const float scale = layers_[0].attn_scale_over > 0.0f ? layers_[0].attn_scale_over : 1.0f / std::sqrt(static_cast<float>(head_dim_));
        for (const std::size_t kb : {std::size_t{64}, std::size_t{256}, std::size_t{1024}, std::size_t{4096}, std::size_t{8192}}) {
            if (kb > max_seq_ && kb > 64) break;
            const auto id = prefix_ + "rows." + std::to_string(mb) + "." + std::to_string(kb);
            if (const int stored = search_->lookup(id); stored > 0 && stored <= int(kMaxKvSplits) && (stored & (stored - 1)) == 0) {
                row_splits_[{mb, kb}] = static_cast<std::size_t>(stored);
                continue;
            }
            if (!search_->can_tune()) return;
            const unsigned int past = static_cast<unsigned int>(std::min(kb, max_seq_) - 1), zero = 0u, len = static_cast<unsigned int>(rows);
            // One sequence with `rows` queries reads the same number of keys per query as `rows` sequences
            parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &past, sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &zero, sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &len,  sizeof(unsigned int), parent_.stream_);
            cuda_tuning::KernelRace race{search_->incumbent(id)};
            std::size_t best = 0;
            for (std::size_t sp = 1; sp <= 32 && sp <= kb && rows * sp <= tok_cap_; sp *= 2) {
                const double us = measure_gpu_us_locked([&] {
                    return launch_flash_decode_gqa(rows, 1, sp, 0, scale, layers_[0].sliding_window, layers_[0].attn_softcap);
                }, 1, 4);
                if (us < 1e12 && race.leads(us, static_cast<int>(sp))) best = sp;
            }
            if (best == 0) return;
            search_->choices[id] = static_cast<int>(best);
            row_splits_[{mb, kb}] = best;
        }
    }
    std::size_t row_splits(std::size_t rows, std::size_t kv_len) const noexcept {
        if (rows == 1) return choose_split_bucket(kv_len, 1);
        const auto it = row_splits_.find({m_bucket_of(rows), kv_bucket_of(kv_len)});
        const std::size_t sp = it != row_splits_.end() ? it->second : kv_len >= 1024 ? 4u : 1u;
        return rows * sp <= tok_cap_ ? sp : 1u;
    }

    enum class GemvKind : std::uint8_t {
        Default  = 0,
        Vec4R1   = 1,
        Vec4R2   = 2,
        Vec4R4   = 3,
        SplitK2  = 4,
        SplitK4  = 5,
        CsR1     = 6,
        CsR2     = 7,
        CsR4     = 8,
        CsK64    = 9,
        F16Rows1 = 10,
        F16Rows2 = 11,
    };

    struct GemmPlan {
        enum Mode : std::uint8_t {
            Default               = 0,
            CuBlasDirect          = 1,
            CuBlasLtDirect        = 2,
            DequantCuBlas         = 3,
            DequantCuBlasLt       = 4,
            F16CuBlas16F          = 5,
            F16CuBlas32F          = 6,
            F16CuBlasLt16F        = 7,
            F16CuBlasLt32F        = 8,
            DequantF16CuBlas16F   = 9,
            DequantF16CuBlasLt16F = 10,
            Imma32x64             = 11,
            Imma64x64             = 12,
            Imma64x128            = 13,
            Imma128x64            = 14,
            Imma64x128_8w         = 15,
            Imma128x128_8w        = 16,
            TcMma                 = 17,
            Dp4a                  = 18,
            FewRows1              = 19, // few input rows, by weight rows per warp (cuda_few_rows_kernels.hpp)
            FewRows2              = 20,
            FewRows4              = 21,
            Tiles1                = 22, // the same with tensor cores, by warps per weight row
            Tiles2                = 23,
            Tiles4                = 24,
        } mode = Default;
        int cublas_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        DrexCublasLtAlgo lt_algo{};
    };

    enum class Fa2Kind : std::uint8_t {
        Legacy           = 0,
        TcD128_32x32     = 1,
        TcD128_64x32     = 2,
        TcD128_64x64     = 3,
        TcD128_128x64_4w = 4,
        TcD64_64x32      = 5,
        TcD64_64x64      = 6,
        TcD64_128x64     = 7,
        TcD256_32x32     = 8,
        TcD256_64x32     = 9,
        TcD256_64x64     = 10,
        Tensor16         = 11,
        Warp             = 12,
    };

    static std::size_t m_bucket_of(std::size_t M) noexcept {
        if (M <= 1) return 1;
        if (M <= 2) return 2;
        if (M <= 4) return 4;
        if (M <= 8) return 8;
        if (M <= 16) return 16;
        if (M <= 32) return 32;
        if (M <= 64) return 64;
        if (M <= 128) return 128;
        if (M <= 256) return 256;
        if (M <= 512) return 512;
        if (M <= 768) return 768;
        if (M <= 1024) return 1024;
        if (M <= 2048) return 2048;
        if (M <= 4096) return 4096;
        return 8192;
    }

    static std::size_t kv_bucket_of(std::size_t kv_len) noexcept {
        if (kv_len <= 64) return 64;
        if (kv_len <= 256) return 256;
        if (kv_len <= 1024) return 1024;
        if (kv_len <= 4096) return 4096;
        return 8192;
    }

    static const char* gemv_kind_name(GemvKind k) noexcept {
        switch (k) {
            case GemvKind::Vec4R1:  return "vec4_r1";
            case GemvKind::Vec4R2:  return "vec4_r2";
            case GemvKind::Vec4R4:  return "vec4_r4";
            case GemvKind::SplitK2: return "splitk_w2";
            case GemvKind::SplitK4: return "splitk_w4";
            case GemvKind::CsR1:    return "cs_r1";
            case GemvKind::CsR2:    return "cs_r2";
            case GemvKind::CsR4:    return "cs_r4";
            case GemvKind::CsK64:    return "cs_k64";
            case GemvKind::F16Rows1: return "f16_rows1";
            case GemvKind::F16Rows2: return "f16_rows2";
            default:                 return "default";
        }
    }

    static const char* fa2_kind_name(Fa2Kind k) noexcept {
        switch (k) {
            case Fa2Kind::TcD128_32x32:    return "fa2_tc_d128_32x32";
            case Fa2Kind::TcD128_64x32:    return "fa2_tc_d128_64x32";
            case Fa2Kind::TcD128_64x64:    return "fa2_tc_d128_64x64";
            case Fa2Kind::TcD128_128x64_4w:return "fa2_tc_d128_128x64_4w";
            case Fa2Kind::Tensor16:        return "tensor16";
            case Fa2Kind::Warp:            return "warp";
            case Fa2Kind::TcD64_64x32:     return "fa2_tc_d64_64x32";
            case Fa2Kind::TcD64_64x64:     return "fa2_tc_d64_64x64";
            case Fa2Kind::TcD64_128x64:    return "fa2_tc_d64_128x64";
            case Fa2Kind::TcD256_32x32:    return "fa2_tc_d256_32x32";
            case Fa2Kind::TcD256_64x32:    return "fa2_tc_d256_64x32";
            case Fa2Kind::TcD256_64x64:    return "fa2_tc_d256_64x64";
            default:                       return "legacy_gqa";
        }
    }

    bool ensure_pinned_tok_ids_locked(std::size_t bytes) noexcept {
        if (!parent_.cuMemHostAlloc_ || !parent_.cuMemFreeHost_) return false;
        if (bytes <= h_pin_tok_ids_cap_ && h_pin_tok_ids_) return true;
        if (h_pin_tok_ids_) { parent_.cuMemFreeHost_(h_pin_tok_ids_); h_pin_tok_ids_ = nullptr; h_pin_tok_ids_cap_ = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 4096u);
        if (parent_.cuMemHostAlloc_(&h_pin_tok_ids_, alloc, 0) != CUDA_SUCCESS || !h_pin_tok_ids_) {
            h_pin_tok_ids_ = nullptr; h_pin_tok_ids_cap_ = 0; return false;
        }
        h_pin_tok_ids_cap_ = alloc;
        return true;
    }

    bool enqueue_gpu_embedding(std::size_t seq_len) noexcept {
        unsigned int uM = static_cast<unsigned int>(seq_len);
        unsigned int uH = static_cast<unsigned int>(H_);
        unsigned int uV = static_cast<unsigned int>(V_);
        unsigned int h4 = uH >> 3;
        unsigned int gx = (h4 + 255u) / 256u;
        float sc = embed_scale_;
        if (lm_head_.fmt == WeightFormat::BF16 && parent_.f_embed_bf16_) {
            CUdeviceptr dT = lm_head_.dW;
            void* args[] = {&d_tok_ids_, &dT, &d_hidden_, &uM, &uH, &uV, &sc};
            return parent_.cuLaunchKernel_(parent_.f_embed_bf16_, gx, uM, 1, 256, 1, 1, 0,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (lm_head_.fmt == WeightFormat::F16 && parent_.f_embed_f16_) {
            CUdeviceptr dT = lm_head_.dW;
            void* args[] = {&d_tok_ids_, &dT, &d_hidden_, &uM, &uH, &uV, &sc};
            return parent_.cuLaunchKernel_(parent_.f_embed_f16_, gx, uM, 1, 256, 1, 1, 0,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (lm_head_.fmt == WeightFormat::GGUF_Q4_0 && lm_head_.aligned_repack && parent_.f_embed_q4a_) {
            CUdeviceptr dQs = lm_head_.dW_qs, dSc = lm_head_.dW_sc;
            void* args[] = {&d_tok_ids_, &dQs, &dSc, &d_hidden_, &uM, &uH, &uV, &sc};
            return parent_.cuLaunchKernel_(parent_.f_embed_q4a_, gx, uM, 1, 256, 1, 1, 0,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (lm_head_.fmt == WeightFormat::GGUF_Q8_0 && lm_head_.aligned_repack && parent_.f_embed_q8a_) {
            CUdeviceptr dQs = lm_head_.dW_qs, dSc = lm_head_.dW_sc;
            if (use_f32_residual_ && d_hidden_f32_ && parent_.f_embed_q8a_f32_) {
                void* args[] = {&d_tok_ids_, &dQs, &dSc, &d_hidden_f32_, &uM, &uH, &uV, &sc};
                bool ok = parent_.cuLaunchKernel_(parent_.f_embed_q8a_f32_, gx, uM, 1, 256, 1, 1, 0,
                                                  parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                if (ok) hidden_f32_ready_ = true;
                return ok;
            }
            void* args[] = {&d_tok_ids_, &dQs, &dSc, &d_hidden_, &uM, &uH, &uV, &sc};
            return parent_.cuLaunchKernel_(parent_.f_embed_q8a_, gx, uM, 1, 256, 1, 1, 0,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (lm_head_.fmt == WeightFormat::GGUF_Q6_K && lm_head_.aligned_repack && parent_.f_embed_q6ka_) {
            CUdeviceptr dQl = lm_head_.dW_qs, dQh = lm_head_.dW_qh, dSc = lm_head_.dW_sc, dD = lm_head_.dW_d;
            void* args[] = {&d_tok_ids_, &dQl, &dQh, &dSc, &dD, &d_hidden_, &uM, &uH, &uV, &sc};
            return parent_.cuLaunchKernel_(parent_.f_embed_q6ka_, gx, uM, 1, 256, 1, 1, 0,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        return false;
    }

    bool ensure_pinned_hidden_locked(std::size_t bytes) noexcept {
        if (!parent_.cuMemHostAlloc_ || !parent_.cuMemFreeHost_) return false;
        if (bytes <= h_pin_hidden_cap_ && h_pin_hidden_) return true;
        if (h_pin_hidden_) { parent_.cuMemFreeHost_(h_pin_hidden_); h_pin_hidden_ = nullptr; h_pin_hidden_cap_ = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 64u * 1024u);
        if (parent_.cuMemHostAlloc_(&h_pin_hidden_, alloc, 0) != CUDA_SUCCESS || !h_pin_hidden_) {
            h_pin_hidden_ = nullptr; h_pin_hidden_cap_ = 0; return false;
        }
        h_pin_hidden_cap_ = alloc;
        return true;
    }

    template <typename Fn>
    double measure_gpu_us_locked(Fn&& fn, int warmups = 2, int reps = 5) noexcept {
        if (!search_->can_tune()) { search_->interrupted = true; return 1e12; }
        ++search_->trials;
        if (!ev_start_ || !ev_stop_ || !parent_.cuEventRecord_ || !parent_.cuEventElapsedTime_ || !parent_.cuEventSynchronize_) {
            return 1e12;
        }
        for (int i = 0; i < warmups; ++i) {
            if (!fn()) return 1e12;
        }
        // A GPU that was idle runs at a fraction of its clock: the first candidates would look slow
        using clock = std::chrono::steady_clock;
        if (clock::now() - gpu_busy_at_ > std::chrono::milliseconds(50)) {
            for (const auto until = clock::now() + std::chrono::milliseconds(15); clock::now() < until;) {
                for (int i = 0; i < 8; ++i) if (!fn()) return 1e12;
                parent_.cuStreamSynchronize_(parent_.stream_);
            }
        }
        parent_.cuEventRecord_(ev_start_, parent_.stream_);
        for (int i = 0; i < reps; ++i) {
            if (!fn()) return 1e12;
        }
        parent_.cuEventRecord_(ev_stop_, parent_.stream_);
        if (parent_.cuEventSynchronize_(ev_stop_) != CUDA_SUCCESS) return 1e12;
        float ms = 0.0f;
        if (parent_.cuEventElapsedTime_(&ms, ev_start_, ev_stop_) != CUDA_SUCCESS) return 1e12;
        double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(reps);
        // The time of a short kernel is mostly the wait for its launch. Steps run as graphs, where the launches are prepared.
        constexpr int kInGraph = 8;
        CUgraph g = nullptr;
        if (us < 80.0 && parent_.caps_.supports_graph_exec && parent_.cuStreamBeginCapture_(parent_.stream_, 0) == CUDA_SUCCESS) {
            bool ok = true;
            for (int i = 0; i < kInGraph && ok; ++i) ok = fn();
            ok = parent_.cuStreamEndCapture_(parent_.stream_, &g) == CUDA_SUCCESS && ok && g;
            CUgraphExec exec = nullptr;
            ok = ok && instantiate_graph(&exec, g);
            if (ok) {
                double best = 1e12;
                for (int i = 0; i < 3 && ok; ++i) {
                    parent_.cuEventRecord_(ev_start_, parent_.stream_);
                    ok = parent_.cuGraphLaunch_(exec, parent_.stream_) == CUDA_SUCCESS;
                    parent_.cuEventRecord_(ev_stop_, parent_.stream_);
                    ok = ok && parent_.cuEventSynchronize_(ev_stop_) == CUDA_SUCCESS && parent_.cuEventElapsedTime_(&ms, ev_start_, ev_stop_) == CUDA_SUCCESS;
                    if (ok) best = std::min(best, static_cast<double>(ms) * 1000.0 / kInGraph);
                }
                if (ok) us = best;
            }
            if (exec) parent_.cuGraphExecDestroy_(exec);
            if (g) parent_.cuGraphDestroy_(g);
        }
        gpu_busy_at_ = clock::now();
        return us;
    }

    std::size_t choose_split_bucket(std::size_t max_kv_len, std::size_t total_tok) const noexcept {
        if (total_tok > 4 && kv_dtype_ == KvCacheDtype::BF16) return 1u;
        const std::size_t kb = kv_bucket_of(max_kv_len);
        auto it = split_kv_cache_.find(kb);
        if (it != split_kv_cache_.end()) return it->second;
        if (max_kv_len >= 4096) return 32u;
        if (max_kv_len >= 1024) return 16u;
        if (max_kv_len >= 256)  return 8u;
        if (max_kv_len >= 64)   return 4u;
        return 1u;
    }

    struct GraphEntry {
        CUgraphExec exec        = nullptr;
        bool        warmup_done = false;
        bool        failed      = false;
        bool        half        = false; // sums in F16 and looks for an overflow
    };

    bool instantiate_graph(CUgraphExec* exec, CUgraph g) const noexcept {
        const CUresult r = parent_.cuGraphInstantiateFlags_ ? parent_.cuGraphInstantiateFlags_(exec, g, 0ULL)
                                                            : parent_.cuGraphInstantiate_v2_(exec, g, nullptr, nullptr, 0);
        return r == CUDA_SUCCESS && *exec != nullptr;
    }

    template <typename Fn>
    bool run_with_graph_locked(std::uint64_t key, Fn&& enqueue_fn) noexcept {
        auto& ge = graph_cache_[key];
        if (ge.exec) {
            half_used_ = ge.half;
            if (parent_.cuGraphLaunch_(ge.exec, parent_.stream_) == CUDA_SUCCESS) return true;
            if (parent_.cuGraphExecDestroy_) parent_.cuGraphExecDestroy_(ge.exec);
            ge.exec = nullptr;
            ge.failed = true;
            return enqueue_fn();
        }
        if (ge.warmup_done && !ge.failed && parent_.caps_.supports_graph_exec) {
            CUgraph g = nullptr;
            if (parent_.cuStreamBeginCapture_(parent_.stream_, 0) == CUDA_SUCCESS) {
                const bool enq_ok = enqueue_fn();
                ge.half = half_used_;
                const CUresult end_res = parent_.cuStreamEndCapture_(parent_.stream_, &g);
                if (enq_ok && end_res == CUDA_SUCCESS && g != nullptr) {
                    CUgraphExec exec = nullptr;
                    const bool made = instantiate_graph(&exec, g);
                    parent_.cuGraphDestroy_(g);
                    g = nullptr;
                    if (made) {
                        ge.exec = exec;
                        if (parent_.cuGraphLaunch_(ge.exec, parent_.stream_) == CUDA_SUCCESS) return true;
                        if (parent_.cuGraphExecDestroy_) parent_.cuGraphExecDestroy_(ge.exec);
                        ge.exec = nullptr;
                    }
                } else if (g) {
                    parent_.cuGraphDestroy_(g);
                    g = nullptr;
                }
            }
            ge.failed = true;
            return enqueue_fn();
        }
        if (!enqueue_fn()) return false;
        ge.warmup_done = true;
        return true;
    }

    void invalidate_graph_locked() noexcept {
        for (auto& kv : graph_cache_) {
            if (kv.second.exec && parent_.cuGraphExecDestroy_) {
                parent_.cuGraphExecDestroy_(kv.second.exec);
            }
        }
        graph_cache_.clear();
    }

    bool alloc_kv_buffers(std::size_t batch_cap) noexcept {
        if (d_kv_k_) { parent_.cuMemFree_(d_kv_k_); d_kv_k_ = 0; }
        if (d_kv_v_) { parent_.cuMemFree_(d_kv_v_); d_kv_v_ = 0; }
        if (d_kv_k_scales_) { parent_.cuMemFree_(d_kv_k_scales_); d_kv_k_scales_ = 0; }
        if (d_kv_v_scales_) { parent_.cuMemFree_(d_kv_v_scales_); d_kv_v_scales_ = 0; }
        const std::size_t tok_total = batch_cap * layers_.size() * num_kv_heads_ * max_seq_;
        const std::size_t row_bytes = (kv_dtype_ == KvCacheDtype::BF16)
            ? (head_dim_ * sizeof(bf16))
            : ((kv_dtype_ == KvCacheDtype::Q4_0) ? ((head_dim_ + 1) / 2) : head_dim_);
        const std::size_t bytes = tok_total * row_bytes;
        if (parent_.cuMemAlloc_(&d_kv_k_, bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_kv_v_, bytes) != CUDA_SUCCESS) {
            if (d_kv_k_) { parent_.cuMemFree_(d_kv_k_); d_kv_k_ = 0; }
            if (d_kv_v_) { parent_.cuMemFree_(d_kv_v_); d_kv_v_ = 0; }
            return false;
        }
        if (kv_dtype_ != KvCacheDtype::BF16) {
            const std::size_t sbytes = tok_total * sizeof(float);
            if (parent_.cuMemAlloc_(&d_kv_k_scales_, sbytes) != CUDA_SUCCESS ||
                parent_.cuMemAlloc_(&d_kv_v_scales_, sbytes) != CUDA_SUCCESS) {
                if (d_kv_k_scales_) { parent_.cuMemFree_(d_kv_k_scales_); d_kv_k_scales_ = 0; }
                if (d_kv_v_scales_) { parent_.cuMemFree_(d_kv_v_scales_); d_kv_v_scales_ = 0; }
                return false;
            }
        }
        return true;
    }

    bool ensure_batch_meta_locked(std::size_t batch_cap) noexcept {
        if (batch_cap <= meta_batch_cap_) return true;
        invalidate_graph_locked();
        if (d_pos_arr_)  { parent_.cuMemFree_(d_pos_arr_);  d_pos_arr_ = 0; }
        if (d_seq_offs_) { parent_.cuMemFree_(d_seq_offs_); d_seq_offs_ = 0; }
        if (d_seq_lens_) { parent_.cuMemFree_(d_seq_lens_); d_seq_lens_ = 0; }
        if (d_last_idx_) { parent_.cuMemFree_(d_last_idx_); d_last_idx_ = 0; }
        if (d_logits_)     { parent_.cuMemFree_(d_logits_);     d_logits_ = 0; }
        if (d_logits_f32_) { parent_.cuMemFree_(d_logits_f32_); d_logits_f32_ = 0; }
        if (d_argmax_vals_) { parent_.cuMemFree_(d_argmax_vals_); d_argmax_vals_ = 0; }
        if (d_argmax_ids_)  { parent_.cuMemFree_(d_argmax_ids_);  d_argmax_ids_ = 0; }
        if (d_argmax_out_)  { parent_.cuMemFree_(d_argmax_out_);  d_argmax_out_ = 0; }
        meta_batch_cap_ = 0;

        const std::size_t meta_b = std::max<std::size_t>(batch_cap, 4) * sizeof(unsigned int);
        if (parent_.cuMemAlloc_(&d_pos_arr_,  meta_b) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_seq_offs_, meta_b) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_seq_lens_, meta_b) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_last_idx_, meta_b) != CUDA_SUCCESS) {
            return false;
        }
        if (has_lm_head_) {
            const std::size_t arg_g = std::min<std::size_t>(256, (V_ + 1023) / 1024);
            if (parent_.cuMemAlloc_(&d_logits_,      batch_cap * V_ * sizeof(bf16)) != CUDA_SUCCESS ||
                parent_.cuMemAlloc_(&d_logits_f32_,  batch_cap * V_ * sizeof(float)) != CUDA_SUCCESS ||
                parent_.cuMemAlloc_(&d_argmax_vals_, batch_cap * arg_g * sizeof(float)) != CUDA_SUCCESS ||
                parent_.cuMemAlloc_(&d_argmax_ids_,  batch_cap * arg_g * sizeof(unsigned int)) != CUDA_SUCCESS ||
                parent_.cuMemAlloc_(&d_argmax_out_,  batch_cap * sizeof(unsigned int)) != CUDA_SUCCESS) {
                return false;
            }
        }
        meta_batch_cap_ = batch_cap;
        return true;
    }

    bool ensure_tok_capacity_locked(std::size_t tok_need) noexcept {
        if (tok_need <= tok_cap_) return true;
        invalidate_graph_locked();
        if (d_hidden_)     { parent_.cuMemFree_(d_hidden_);     d_hidden_ = 0; }
        if (d_hidden_f32_) { parent_.cuMemFree_(d_hidden_f32_); d_hidden_f32_ = 0; }
        if (d_normed_)   { parent_.cuMemFree_(d_normed_);   d_normed_ = 0; }
        if (d_delta_)    { parent_.cuMemFree_(d_delta_);    d_delta_ = 0; }
        if (d_q_)         { parent_.cuMemFree_(d_q_);         d_q_ = 0; }
        if (d_q_raw_)     { parent_.cuMemFree_(d_q_raw_);     d_q_raw_ = 0; }
        if (d_attn_gate_) { parent_.cuMemFree_(d_attn_gate_); d_attn_gate_ = 0; }
        if (d_k_)         { parent_.cuMemFree_(d_k_);         d_k_ = 0; }
        if (d_v_)        { parent_.cuMemFree_(d_v_);        d_v_ = 0; }
        if (d_attn_out_) { parent_.cuMemFree_(d_attn_out_); d_attn_out_ = 0; }
        if (d_gate_)     { parent_.cuMemFree_(d_gate_);     d_gate_ = 0; }
        if (d_up_)       { parent_.cuMemFree_(d_up_);       d_up_ = 0; }
        if (d_qkv_)      { parent_.cuMemFree_(d_qkv_);      d_qkv_ = 0; }
        if (d_gu_)       { parent_.cuMemFree_(d_gu_);       d_gu_ = 0; }
        if (d_x_q8_)     { parent_.cuMemFree_(d_x_q8_);     d_x_q8_ = 0; }
        if (d_x_f16_)    { parent_.cuMemFree_(d_x_f16_);    d_x_f16_ = 0; }
        if (d_xq_qs_)    { parent_.cuMemFree_(d_xq_qs_);    d_xq_qs_ = 0; }
        if (d_xq_sc_)    { parent_.cuMemFree_(d_xq_sc_);    d_xq_sc_ = 0; }
        if (d_xq_sum_)   { parent_.cuMemFree_(d_xq_sum_);   d_xq_sum_ = 0; }
        if (d_tok_ids_)  { parent_.cuMemFree_(d_tok_ids_);  d_tok_ids_ = 0; }
        if (d_split_o_)  { parent_.cuMemFree_(d_split_o_);  d_split_o_ = 0; }
        if (d_split_m_)  { parent_.cuMemFree_(d_split_m_);  d_split_m_ = 0; }
        if (d_split_l_)  { parent_.cuMemFree_(d_split_l_);  d_split_l_ = 0; }

        const std::size_t q8_kmax = std::max({H_, I_, q_dim_});
        const std::size_t split_slots = (kv_dtype_ == KvCacheDtype::BF16)
            ? std::max<std::size_t>(tok_need, std::max<std::size_t>(max_batch_, 4u) * kMaxKvSplits)
            : (tok_need * kMaxKvSplits);
        if ((use_f32_residual_ && parent_.cuMemAlloc_(&d_hidden_f32_, tok_need * H_ * sizeof(float)) != CUDA_SUCCESS) ||
            parent_.cuMemAlloc_(&d_hidden_,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_normed_,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_delta_,    tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_q_,        tok_need * q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_q_raw_,    tok_need * (any_output_gate_ ? 2 * q_dim_ : 1) * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_attn_gate_, tok_need * (any_output_gate_ ? q_dim_ : 1) * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_k_,        tok_need * kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_v_,        tok_need * kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_attn_out_, tok_need * q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_gate_,     tok_need * I_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_up_,       tok_need * I_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_qkv_,      tok_need * (q_dim_ + 2 * kv_dim_) * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_gu_,       tok_need * (2 * I_) * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_x_q8_,     tok_need * ((q8_kmax + 31) / 32) * 40u) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_x_f16_,    tok_need * q8_kmax * sizeof(unsigned short)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_xq_qs_,    tok_need * q8_kmax) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_xq_sc_,    tok_need * ((q8_kmax + 31) / 32) * sizeof(float)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_xq_sum_,   tok_need * ((q8_kmax + 31) / 32) * sizeof(float)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_tok_ids_,  std::max<std::size_t>(tok_need, 16u) * sizeof(unsigned int)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_split_o_,  split_slots * num_heads_ * head_dim_ * sizeof(float)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_split_m_,  split_slots * num_heads_ * sizeof(float)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_split_l_,  split_slots * num_heads_ * sizeof(float)) != CUDA_SUCCESS) {
            tok_cap_ = 0;
            return false;
        }
        tok_cap_ = tok_need;
        return true;
    }

    void upload_batch_meta_and_hidden(const bf16* hidden_in,
                                      std::span<const std::size_t> seq_lens,
                                      std::span<const std::size_t> past_lens,
                                      std::size_t total_tok) noexcept
    {
        const std::size_t B = seq_lens.size();
        h_pos_tmp_.resize(B);
        h_offs_tmp_.resize(B);
        h_lens_tmp_.resize(B);
        h_last_tmp_.resize(B);
        unsigned int off = 0u;
        for (std::size_t b = 0; b < B; ++b) {
            h_pos_tmp_[b]  = static_cast<unsigned int>(past_lens[b]);
            h_offs_tmp_[b] = off;
            h_lens_tmp_[b] = static_cast<unsigned int>(seq_lens[b]);
            h_last_tmp_[b] = off + static_cast<unsigned int>(seq_lens[b]) - 1u;
            off += static_cast<unsigned int>(seq_lens[b]);
        }
        parent_.cuMemcpyHtoDAsync_(d_hidden_,   hidden_in,          total_tok * H_ * sizeof(bf16), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  h_pos_tmp_.data(),  B * sizeof(unsigned int), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_seq_offs_, h_offs_tmp_.data(), B * sizeof(unsigned int), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_seq_lens_, h_lens_tmp_.data(), B * sizeof(unsigned int), parent_.stream_);
        parent_.cuMemcpyHtoDAsync_(d_last_idx_, h_last_tmp_.data(), B * sizeof(unsigned int), parent_.stream_);
    }

    bool enqueue_quant_x(CUdeviceptr dX, std::size_t M, std::size_t K) noexcept {
        unsigned int uM = static_cast<unsigned int>(M);
        unsigned int uK = static_cast<unsigned int>(K);
        unsigned int nb = uK >> 5;
        void* qargs[] = {&dX, &d_x_q8_, &uM, &uK};
        return parent_.cuLaunchKernel_(parent_.f_quant_x_q8_, (nb + 3u) / 4u, uM, 1, 128, 1, 1, 0,
                                       parent_.stream_, qargs, nullptr) == CUDA_SUCCESS;
    }

    bool launch_gemv_variant(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                             GemvKind kind, bool x_is_prequantized) noexcept
    {
        unsigned int uN = static_cast<unsigned int>(W.N);
        unsigned int uK = static_cast<unsigned int>(W.K);
        int hb = W.has_bias ? 1 : 0;
        CUdeviceptr dB = W.dB;

        if (W.fmt == WeightFormat::BF16 && (W.K % 8) == 0 && W.tensor_scale == 1.0f) {
            CUdeviceptr dW = W.dW;
            void* args[] = {&dX, &dW, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_bf16_v4_r1_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_v4_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_bf16_v4_r2_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_v4_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R4 && parent_.f_bf16_v4_r4_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_v4_r4_, (uN + 15u) / 16u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_bf16_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_bf16_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR1 && parent_.f_bf16_cs_r1_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_cs_r1_, (uN + 7u) / 8u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR2 && parent_.f_bf16_cs_r2_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_cs_r2_, (uN + 15u) / 16u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR4 && parent_.f_bf16_cs_r4_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_cs_r4_, (uN + 31u) / 32u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsK64 && parent_.f_bf16_cs_k64_)
                return parent_.cuLaunchKernel_(parent_.f_bf16_cs_k64_, (uN + 3u) / 4u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            return false;
        }

        if (W.fmt == WeightFormat::F16 && (W.K % 8) == 0 && W.tensor_scale == 1.0f) {
            CUdeviceptr dW = W.dW;
            void* args[] = {&dX, &dW, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_f16_v4_r1_)
                return parent_.cuLaunchKernel_(parent_.f_f16_v4_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_f16_v4_r2_)
                return parent_.cuLaunchKernel_(parent_.f_f16_v4_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R4 && parent_.f_f16_v4_r4_)
                return parent_.cuLaunchKernel_(parent_.f_f16_v4_r4_, (uN + 15u) / 16u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_f16_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_f16_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_f16_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_f16_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR1 && parent_.f_f16_cs_r1_)
                return parent_.cuLaunchKernel_(parent_.f_f16_cs_r1_, (uN + 7u) / 8u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR2 && parent_.f_f16_cs_r2_)
                return parent_.cuLaunchKernel_(parent_.f_f16_cs_r2_, (uN + 15u) / 16u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR4 && parent_.f_f16_cs_r4_)
                return parent_.cuLaunchKernel_(parent_.f_f16_cs_r4_, (uN + 31u) / 32u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsK64 && parent_.f_f16_cs_k64_)
                return parent_.cuLaunchKernel_(parent_.f_f16_cs_k64_, (uN + 3u) / 4u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if ((kind == GemvKind::F16Rows1 || kind == GemvKind::F16Rows2) && parent_.f_f16_rows_) {
                unsigned int rows = (kind == GemvKind::F16Rows1) ? 1u : 2u;
                void* rargs[] = {&dX, &dW, &dB, &dY, &uN, &uK, &hb, &rows};
                return parent_.cuLaunchKernel_(parent_.f_f16_rows_, (uN + 4u * rows - 1u) / (4u * rows), 1, 1, 128, 1, 1, 0, parent_.stream_, rargs, nullptr) == CUDA_SUCCESS;
            }
            return false;
        }

        if (W.fmt == WeightFormat::GGUF_Q8_0 && W.aligned_repack && (W.K % 32) == 0 && parent_.f_quant_x_q8_) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, 1, W.K)) return false;
            CUdeviceptr dXq = d_x_q8_, dQs = W.dW_qs, dSc = W.dW_sc;
            void* args[] = {&dXq, &dQs, &dSc, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_q8a_r1_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_q8a_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R4 && parent_.f_q8a_r4_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_r4_, (uN + 15u) / 16u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_q8a_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_q8a_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR2 && parent_.f_q8a_cs_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_cs_r2_, (uN + 15u) / 16u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR4 && parent_.f_q8a_cs_r4_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_cs_r4_, (uN + 31u) / 32u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsK64 && parent_.f_q8a_cs_k64_)
                return parent_.cuLaunchKernel_(parent_.f_q8a_cs_k64_, (uN + 3u) / 4u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            return false;
        }

        if (W.fmt == WeightFormat::GGUF_Q4_0 && W.aligned_repack && (W.K % 32) == 0 && parent_.f_quant_x_q8_) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, 1, W.K)) return false;
            CUdeviceptr dXq = d_x_q8_, dQs = W.dW_qs, dSc = W.dW_sc;
            void* args[] = {&dXq, &dQs, &dSc, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_q4a_r1_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_q4a_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R4 && parent_.f_q4a_r4_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_r4_, (uN + 15u) / 16u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_q4a_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_q4a_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR2 && parent_.f_q4a_cs_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_cs_r2_, (uN + 15u) / 16u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsR4 && parent_.f_q4a_cs_r4_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_cs_r4_, (uN + 31u) / 32u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::CsK64 && parent_.f_q4a_cs_k64_)
                return parent_.cuLaunchKernel_(parent_.f_q4a_cs_k64_, (uN + 3u) / 4u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            return false;
        }

        if (W.fmt == WeightFormat::GGUF_Q4_K && (W.K % 256) == 0 && parent_.f_quant_x_q8_) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, 1, W.K)) return false;
            CUdeviceptr dXq = d_x_q8_, dW = W.dW;
            void* args[] = {&dXq, &dW, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_q4k_v4_r1_)
                return parent_.cuLaunchKernel_(parent_.f_q4k_v4_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_q4k_v4_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q4k_v4_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_q4k_v4_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_q4k_v4_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_q4k_v4_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_q4k_v4_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            return false;
        }

        if (W.fmt == WeightFormat::GGUF_Q6_K && W.aligned_repack && (W.K % 256) == 0 && parent_.f_quant_x_q8_) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, 1, W.K)) return false;
            CUdeviceptr dXq = d_x_q8_, dQl = W.dW_qs, dQh = W.dW_qh, dSc = W.dW_sc, dD = W.dW_d;
            void* args[] = {&dXq, &dQl, &dQh, &dSc, &dD, &dB, &dY, &uN, &uK, &hb};
            if (kind == GemvKind::Vec4R1 && parent_.f_q6ka_r1_)
                return parent_.cuLaunchKernel_(parent_.f_q6ka_r1_, (uN + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::Vec4R2 && parent_.f_q6ka_r2_)
                return parent_.cuLaunchKernel_(parent_.f_q6ka_r2_, (uN + 7u) / 8u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK2 && parent_.f_q6ka_sk2_)
                return parent_.cuLaunchKernel_(parent_.f_q6ka_sk2_, uN, 1, 1, 64, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            if (kind == GemvKind::SplitK4 && parent_.f_q6ka_sk4_)
                return parent_.cuLaunchKernel_(parent_.f_q6ka_sk4_, uN, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
            return false;
        }
        return false;
    }

    // Reserve activation growth before caching immutable conversions. The
    // allocations belong to this resident model, never to a captured graph.
    void cache_prefill_weights() {
        if (!parent_.cuMemGetInfo_ || !parent_.cublas_ready_ || parent_.cc_major_ < 8) return;
        std::size_t free = 0, total = 0;
        if (parent_.cuMemGetInfo_(&free, &total) != CUDA_SUCCESS) return;
        const auto growth = max_seq_ * sizeof(bf16) * (4*H_ + 4*q_dim_ + 4*kv_dim_ + 6*I_);
        const auto reserve = growth + total/8 + (128ULL << 20);
        if (free <= reserve) return;
        std::size_t budget = free - reserve;
        auto pack = [&](CudaDeviceWeight& w) {
            if (w.fmt == WeightFormat::F16) return;
            const bool aligned_q8 = w.fmt == WeightFormat::GGUF_Q8_0 && w.aligned_repack && w.dW_qs && w.dW_sc;
            const bool aligned_q4 = w.fmt == WeightFormat::GGUF_Q4_0 && w.aligned_repack && w.dW_qs && w.dW_sc;
            const bool is_aligned = aligned_q8 || aligned_q4;
            if ((!is_aligned && (!w.dW || w.aligned_repack)) || w.K % 32 || !w.N || !w.K || w.tensor_scale != 1.0f) return;
            auto kernel = aligned_q8 ? parent_.f_dequant_q8a_
                        : aligned_q4 ? parent_.f_dequant_q4a_
                        : w.fmt == WeightFormat::GGUF_Q4_0 ? parent_.f_dequant_q4_ : nullptr;
            if (!kernel || w.N > budget / sizeof(bf16) / w.K) return;
            const std::size_t size = w.N * w.K * sizeof(bf16);
            CUdeviceptr buffer = 0;
            if (parent_.cuMemAlloc_(&buffer, size) != CUDA_SUCCESS) return;
            unsigned n = static_cast<unsigned>(w.N), k = static_cast<unsigned>(w.K);
            void* args[] = {&w.dW, &buffer, &n, &k};
            void* aligned_args[] = {&w.dW_qs, &w.dW_sc, &buffer, &n, &k};
            const auto threads = w.N * w.K / (is_aligned ? 8 : 4);
            if (parent_.cuLaunchKernel_(kernel, static_cast<unsigned>((threads + 255) / 256),
                                         1, 1, 256, 1, 1, 0, parent_.stream_, is_aligned ? aligned_args : args, nullptr) != CUDA_SUCCESS) {
                parent_.cuMemFree_(buffer);
                return;
            }
            w.packed = buffer;
            allocated_.push_back(buffer);
            budget -= size;
        };
        for (auto& l : layers_) {
            if (l.has_fused_qkv) pack(l.w_qkv);
            else { pack(l.wq); pack(l.wk); pack(l.wv); }
            pack(l.wo);
            if (l.has_fused_gu) pack(l.w_gu);
            else { pack(l.w_gate); pack(l.w_up); }
            pack(l.w_down);
        }
    }

    bool launch_dequant_cublas(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                               std::size_t M, int cublas_algo, bool skip_bias = false,
                               const DrexCublasLtAlgo* lt_algo = nullptr) noexcept
    {
        if ((!parent_.cublas_ready_ && !parent_.cublaslt_ready_) || (W.K % 32) != 0) return false;
        if (W.packed) {
            const bool bias = !skip_bias && W.has_bias;
            if (lt_algo && parent_.cublaslt_ready_)
                return parent_.run_cublaslt_bf16_gemm(dX, W.packed, W.dB, dY, M, W.N, W.N, W.K, 0, bias, *lt_algo);
            return parent_.run_cublas_bf16_gemm(dX, W.packed, W.dB, dY, M, W.N, W.N, W.K, 0, bias, cublas_algo);
        }
        const std::size_t max_bytes = 128ULL * 1024ULL * 1024ULL;
        const std::size_t row_bf16  = W.K * sizeof(bf16);
        const std::size_t max_chunk = std::min<std::size_t>(W.N, std::max<std::size_t>(2048u, max_bytes / row_bf16));
        if (!parent_.ensure_w_bf16_scratch(max_chunk * row_bf16)) return false;

        unsigned int uK = static_cast<unsigned int>(W.K);
        for (std::size_t n0 = 0; n0 < W.N; n0 += max_chunk) {
            const std::size_t nc = std::min(max_chunk, W.N - n0);
            unsigned int uNc = static_cast<unsigned int>(nc);
            CUdeviceptr dScr = parent_.scratch_w_bf16_;
            bool dq_ok = false;

            if (W.fmt == WeightFormat::GGUF_Q8_0 && W.aligned_repack && parent_.f_dequant_q8a_) {
                CUdeviceptr dQs = W.dW_qs + n0 * W.K;
                CUdeviceptr dSc = W.dW_sc + n0 * (W.K >> 5) * sizeof(unsigned short);
                unsigned long long tot8 = static_cast<unsigned long long>(nc) * (W.K >> 3);
                void* dargs[] = {&dQs, &dSc, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q8a_,
                    static_cast<unsigned int>((tot8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            } else if (W.fmt == WeightFormat::GGUF_Q4_0 && W.aligned_repack && parent_.f_dequant_q4a_) {
                CUdeviceptr dQs = W.dW_qs + n0 * (W.K >> 1);
                CUdeviceptr dSc = W.dW_sc + n0 * (W.K >> 5) * sizeof(unsigned short);
                unsigned long long tot2 = static_cast<unsigned long long>(nc) * (W.K >> 5) * 2ull;
                void* dargs[] = {&dQs, &dSc, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q4a_,
                    static_cast<unsigned int>((tot2 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            } else if (W.fmt == WeightFormat::GGUF_Q4_K && (W.K % 256) == 0 && parent_.f_dequant_q4k_v2_) {
                CUdeviceptr dW_sub = W.dW + n0 * (W.K / 256) * 144ull;
                unsigned long long tot8 = static_cast<unsigned long long>(nc) * (W.K >> 3);
                void* dargs[] = {&dW_sub, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q4k_v2_,
                    static_cast<unsigned int>((tot8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            } else if (W.fmt == WeightFormat::GGUF_Q6_K && W.aligned_repack && (W.K % 256) == 0 && parent_.f_dequant_q6ka_) {
                const std::size_t nb = W.K / 256;
                CUdeviceptr dQl = W.dW_qs + n0 * nb * 128ull;
                CUdeviceptr dQh = W.dW_qh + n0 * nb * 64ull;
                CUdeviceptr dSc = W.dW_sc + n0 * nb * 16ull;
                CUdeviceptr dD  = W.dW_d  + n0 * nb * 2ull;
                unsigned long long tot8 = static_cast<unsigned long long>(nc) * (W.K >> 3);
                void* dargs[] = {&dQl, &dQh, &dSc, &dD, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q6ka_,
                    static_cast<unsigned int>((tot8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            } else if (!W.aligned_repack) {
                CUfunction dfn = nullptr;
                std::size_t row_bytes = 0;
                if (W.fmt == WeightFormat::F16)              { dfn = parent_.f_dequant_f16_;    row_bytes = W.K * 2ull; }
                else if (W.fmt == WeightFormat::FP8_E4M3)    { dfn = parent_.f_dequant_fp8_;    row_bytes = W.K; }
                else if (W.fmt == WeightFormat::INT8_SCALED) { dfn = parent_.f_dequant_int8_;   row_bytes = W.K; }
                else if (W.fmt == WeightFormat::GGUF_Q8_0)   { dfn = parent_.f_dequant_q8_;     row_bytes = (W.K / 32) * 34ull; }
                else if (W.fmt == WeightFormat::GGUF_Q4_0)   { dfn = parent_.f_dequant_q4_;     row_bytes = (W.K / 32) * 18ull; }
                else if (W.fmt == WeightFormat::GGUF_Q4_1)   { dfn = parent_.f_dequant_q4_1_;   row_bytes = (W.K / 32) * 20ull; }
                else if (W.fmt == WeightFormat::GGUF_Q5_0)   { dfn = parent_.f_dequant_q5_0_;   row_bytes = (W.K / 32) * 22ull; }
                else if (W.fmt == WeightFormat::GGUF_Q5_1)   { dfn = parent_.f_dequant_q5_1_;   row_bytes = (W.K / 32) * 24ull; }
                else if (W.fmt == WeightFormat::GGUF_IQ4_NL) { dfn = parent_.f_dequant_iq4_nl_; row_bytes = (W.K / 32) * 18ull; }
                else if (W.fmt == WeightFormat::GGUF_Q2_K  && (W.K % 256) == 0) { dfn = parent_.f_dequant_q2_k_;  row_bytes = (W.K / 256) * 84ull; }
                else if (W.fmt == WeightFormat::GGUF_Q3_K  && (W.K % 256) == 0) { dfn = parent_.f_dequant_q3_k_;  row_bytes = (W.K / 256) * 110ull; }
                else if (W.fmt == WeightFormat::GGUF_Q4_K  && (W.K % 256) == 0) { dfn = parent_.f_dequant_q4_k_;  row_bytes = (W.K / 256) * 144ull; }
                else if (W.fmt == WeightFormat::GGUF_Q5_K  && (W.K % 256) == 0) { dfn = parent_.f_dequant_q5_k_;  row_bytes = (W.K / 256) * 176ull; }
                else if (W.fmt == WeightFormat::GGUF_Q6_K  && (W.K % 256) == 0) { dfn = parent_.f_dequant_q6_k_;  row_bytes = (W.K / 256) * 210ull; }
                else if (W.fmt == WeightFormat::GGUF_IQ4_XS && (W.K % 256) == 0) { dfn = parent_.f_dequant_iq4_xs_; row_bytes = (W.K / 256) * 136ull; }
                if (dfn && row_bytes > 0) {
                    CUdeviceptr dW_sub = W.dW + n0 * row_bytes;
                    float ts = W.tensor_scale;
                    unsigned long long nt = (W.fmt == WeightFormat::F16 || W.fmt == WeightFormat::FP8_E4M3 || W.fmt == WeightFormat::INT8_SCALED)
                        ? static_cast<unsigned long long>(nc) * (W.K >> 2)
                        : static_cast<unsigned long long>(nc) * (W.K >> 5) * 8ull;
                    void* dargs[] = {&dW_sub, &dScr, &uNc, &uK, &ts};
                    dq_ok = (parent_.cuLaunchKernel_(dfn, static_cast<unsigned int>((nt + 255ull) / 256ull),
                        1, 1, 256, 1, 1, 0, parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
                }
            }
            if (!dq_ok) return false;
            CUdeviceptr dY_sub = dY + n0 * sizeof(bf16);
            if (lt_algo && parent_.cublaslt_ready_) {
                if (!parent_.run_cublaslt_bf16_gemm(dX, dScr, 0, dY_sub, M, nc, W.N, W.K, 0, false, *lt_algo)) {
                    return false;
                }
            } else {
                if (!parent_.run_cublas_bf16_gemm(dX, dScr, 0, dY_sub, M, nc, W.N, W.K, 0, false, cublas_algo)) {
                    return false;
                }
            }
        }
        if (!skip_bias && W.has_bias && W.dB) {
            unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(W.N), uRb = 0u;
            CUdeviceptr dB = W.dB;
            void* bargs[] = {&dY, &dB, &uM, &uN, &uRb};
            if (parent_.f_add_bias_v4_ && (W.N % 8) == 0) {
                if (parent_.cuLaunchKernel_(parent_.f_add_bias_v4_, ((uN >> 3) + 255u) / 256u, uM, 1,
                    256, 1, 1, 0, parent_.stream_, bargs, nullptr) != CUDA_SUCCESS) return false;
            } else if (parent_.f_add_bias_bf16_) {
                unsigned long long tot = static_cast<unsigned long long>(M) * W.N;
                if (parent_.cuLaunchKernel_(parent_.f_add_bias_bf16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                    1, 1, 256, 1, 1, 0, parent_.stream_, bargs, nullptr) != CUDA_SUCCESS) return false;
            }
        }
        return true;
    }

    // ---- Sums in F16 ----
    // cuBLAS reads and writes F16 for F16 weights, and that ends at 65504. With sums in F32 the inputs and results are stored divided by kF16Scale,
    // which moves the end to 4.2 million and is exact for everything that matters. Sums in F16 have no such room (drex/hal/f16_sums.hpp): they are
    // only for steps of more than 64 rows, where they are faster, and drex_all_finite looks at the hidden state after the last layer. If a sum left
    // the range, the step runs again with sums in F32, and so does everything after it. Q and K need a proof instead, and nothing looks at logits.
    static constexpr float kF16Scale = 64.0f;
    bool half_sums(const CudaDeviceWeight& w, std::size_t rows) const noexcept {
        // Models with norms after the blocks, scaled embeddings or a cap on the logits have large values by design: not worth trying
        const bool likely = !any_4norm_ && embed_scale_ <= 2.0f && final_logit_softcap_ == 0.0f;
        return rows > 64 && h_overflow_ && likely && (w.sums == CudaDeviceWeight::Proven || (w.sums == CudaDeviceWeight::Checked && !overflowed_));
    }
    void prove_half_sums(const ResidentModelDesc& desc) {
        lm_head_.sums = CudaDeviceWeight::F32;
        const auto safe = f16_sums::proven_qkv(desc);
        const auto of = [](bool proven) { return proven ? CudaDeviceWeight::Proven : CudaDeviceWeight::F32; };
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            CudaResidentLayer& l = layers_[i];
            l.wq.sums = of(safe[i][0]);
            l.wk.sums = of(safe[i][1]);
            l.w_qkv.sums = of(safe[i][0] && safe[i][1] && safe[i][2]);
        }
    }
    // Part of every step that summed in F16 without a proof. `x`: BF16, or F32 if `wide`. The width is a multiple of 8 wherever F16 is possible.
    bool enqueue_all_finite(CUdeviceptr x, std::size_t rows, bool wide) noexcept {
        unsigned int n4 = static_cast<unsigned int>(rows * H_ * (wide ? 4 : 2) / 16);
        int w = wide ? 1 : 0;
        void* args[] = {&x, &n4, &w, &h_overflow_};
        return parent_.cuLaunchKernel_(parent_.f_all_finite_, (n4 + 4095u) / 4096u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
    }
    // After a step has finished: true = its results are wrong, run it again
    bool overflow_locked() noexcept {
        if (!half_used_ || overflowed_ || *static_cast<volatile unsigned int*>(h_overflow_) == 0) return false;
        if (std::getenv("DREX_CUDA_TUNE_LOG")) std::fprintf(stderr, "[DREX CUDA Tune] a sum left the range of F16: sums in F32 from now on\n");
        *static_cast<unsigned int*>(h_overflow_) = 0;
        overflowed_ = true;
        tuned_seq_buckets_.clear(); // the kernels with F32 sums may not have been measured yet
        std::erase_if(graph_cache_, [&](auto& kv) {
            if (kv.second.half && kv.second.exec && parent_.cuGraphExecDestroy_) parent_.cuGraphExecDestroy_(kv.second.exec);
            return kv.second.half;
        });
        return true;
    }

    bool launch_f16_native_cublas(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                                  std::size_t M, int cublas_algo, bool compute_16f, bool skip_bias = false,
                                  const DrexCublasLtAlgo* lt_algo = nullptr) noexcept
    {
        if (W.fmt != WeightFormat::F16 || W.tensor_scale != 1.0f || (W.K % 8) != 0 || (W.N % 8) != 0) return false;
        if (!parent_.f_bf16_to_f16_v4_ || !parent_.f_f16_to_bf16_inp_v4_) return false;
        if ((!lt_algo && !parent_.cublas_ready_) || (lt_algo && !parent_.cublaslt_ready_)) return false;
        unsigned long long n8 = (static_cast<unsigned long long>(M) * W.K) >> 3;
        float down = compute_16f ? 1.0f : 1.0f / kF16Scale, up = compute_16f ? 1.0f : kF16Scale;
        half_used_ = half_used_ || (compute_16f && W.sums != CudaDeviceWeight::Proven);
        void* cargs[] = {&dX, &d_x_f16_, &n8, &down};
        if (parent_.cuLaunchKernel_(parent_.f_bf16_to_f16_v4_,
                static_cast<unsigned int>((n8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                parent_.stream_, cargs, nullptr) != CUDA_SUCCESS) return false;
        bool gemm_ok = lt_algo
            ? parent_.run_cublaslt_f16_gemm(d_x_f16_, W.dW, dY, M, W.N, W.N, W.K, compute_16f, *lt_algo)
            : parent_.run_cublas_f16_gemm(d_x_f16_, W.dW, dY, M, W.N, W.N, W.K, compute_16f, cublas_algo);
        if (!gemm_ok) return false;
        unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(W.N);
        int hb = (!skip_bias && W.has_bias && W.dB) ? 1 : 0;
        CUdeviceptr dB = hb ? W.dB : d_dummy_buf_;
        void* oargs[] = {&dY, &dB, &uM, &uN, &hb, &up};
        return parent_.cuLaunchKernel_(parent_.f_f16_to_bf16_inp_v4_,
            ((uN >> 3) + 255u) / 256u, uM, 1, 256, 1, 1, 0,
            parent_.stream_, oargs, nullptr) == CUDA_SUCCESS;
    }

    bool launch_dequant_f16_cublas(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                                   std::size_t M, int cublas_algo, bool compute_16f, bool skip_bias = false,
                                   const DrexCublasLtAlgo* lt_algo = nullptr) noexcept
    {
        if (!W.aligned_repack || (W.K % 32) != 0 || (W.N % 8) != 0) return false;
        if (W.fmt != WeightFormat::GGUF_Q8_0 && W.fmt != WeightFormat::GGUF_Q4_0) return false;
        if (!parent_.f_bf16_to_f16_v4_ || !parent_.f_f16_to_bf16_inp_v4_) return false;
        if ((!lt_algo && !parent_.cublas_ready_) || (lt_algo && !parent_.cublaslt_ready_)) return false;
        const std::size_t max_bytes = 128ULL * 1024ULL * 1024ULL;
        const std::size_t row_f16   = W.K * sizeof(unsigned short);
        const std::size_t max_chunk = std::min<std::size_t>(W.N, std::max<std::size_t>(2048u, max_bytes / row_f16));
        if (!parent_.ensure_w_bf16_scratch(max_chunk * row_f16)) return false;

        unsigned long long n8 = (static_cast<unsigned long long>(M) * W.K) >> 3;
        float down = compute_16f ? 1.0f : 1.0f / kF16Scale, up = compute_16f ? 1.0f : kF16Scale;
        half_used_ = half_used_ || (compute_16f && W.sums != CudaDeviceWeight::Proven);
        void* cargs[] = {&dX, &d_x_f16_, &n8, &down};
        if (parent_.cuLaunchKernel_(parent_.f_bf16_to_f16_v4_,
                static_cast<unsigned int>((n8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                parent_.stream_, cargs, nullptr) != CUDA_SUCCESS) return false;

        unsigned int uK = static_cast<unsigned int>(W.K);
        for (std::size_t n0 = 0; n0 < W.N; n0 += max_chunk) {
            const std::size_t nc = std::min(max_chunk, W.N - n0);
            unsigned int uNc = static_cast<unsigned int>(nc);
            CUdeviceptr dScr = parent_.scratch_w_bf16_;
            bool dq_ok = false;
            if (W.fmt == WeightFormat::GGUF_Q8_0 && parent_.f_dequant_q8a_f16_) {
                CUdeviceptr dQs = W.dW_qs + n0 * W.K;
                CUdeviceptr dSc = W.dW_sc + n0 * (W.K >> 5) * sizeof(unsigned short);
                unsigned long long tot8 = static_cast<unsigned long long>(nc) * (W.K >> 3);
                void* dargs[] = {&dQs, &dSc, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q8a_f16_,
                    static_cast<unsigned int>((tot8 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            } else if (W.fmt == WeightFormat::GGUF_Q4_0 && parent_.f_dequant_q4a_f16_) {
                CUdeviceptr dQs = W.dW_qs + n0 * (W.K >> 1);
                CUdeviceptr dSc = W.dW_sc + n0 * (W.K >> 5) * sizeof(unsigned short);
                unsigned long long tot2 = static_cast<unsigned long long>(nc) * (W.K >> 5) * 2ull;
                void* dargs[] = {&dQs, &dSc, &dScr, &uNc, &uK};
                dq_ok = (parent_.cuLaunchKernel_(parent_.f_dequant_q4a_f16_,
                    static_cast<unsigned int>((tot2 + 255ull) / 256ull), 1, 1, 256, 1, 1, 0,
                    parent_.stream_, dargs, nullptr) == CUDA_SUCCESS);
            }
            if (!dq_ok) return false;
            CUdeviceptr dY_sub = dY + n0 * sizeof(unsigned short);
            bool gok = lt_algo
                ? parent_.run_cublaslt_f16_gemm(d_x_f16_, dScr, dY_sub, M, nc, W.N, W.K, compute_16f, *lt_algo)
                : parent_.run_cublas_f16_gemm(d_x_f16_, dScr, dY_sub, M, nc, W.N, W.K, compute_16f, cublas_algo);
            if (!gok) return false;
        }
        unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(W.N);
        int hb = (!skip_bias && W.has_bias && W.dB) ? 1 : 0;
        CUdeviceptr dB = hb ? W.dB : d_dummy_buf_;
        void* oargs[] = {&dY, &dB, &uM, &uN, &hb, &up};
        return parent_.cuLaunchKernel_(parent_.f_f16_to_bf16_inp_v4_,
            ((uN >> 3) + 255u) / 256u, uM, 1, 256, 1, 1, 0,
            parent_.stream_, oargs, nullptr) == CUDA_SUCCESS;
    }

    static bool is_imma_mode(GemmPlan::Mode m) noexcept {
        return m == GemmPlan::Imma32x64 || m == GemmPlan::Imma64x64 || m == GemmPlan::Imma64x128 ||
               m == GemmPlan::Imma128x64 || m == GemmPlan::Imma64x128_8w || m == GemmPlan::Imma128x128_8w;
    }

    static bool is_few_rows_mode(GemmPlan::Mode m) noexcept { return m >= GemmPlan::FewRows1 && m <= GemmPlan::Tiles4; }
    static bool is_tiles_mode(GemmPlan::Mode m) noexcept { return m >= GemmPlan::Tiles1 && m <= GemmPlan::Tiles4; }
    // Reads the inputs as d_xq_qs_ and its scales, so what comes before can write them there (enqueue_quant_rows)
    static bool takes_quantized_x(GemmPlan::Mode m, WeightFormat fmt) noexcept {
        return is_imma_mode(m) || (is_few_rows_mode(m) && (fmt == WeightFormat::GGUF_Q8_0 || fmt == WeightFormat::GGUF_Q4_0));
    }

    // Inputs [M, K] for a mode that takes_quantized_x. act 1 or 2: from gate and up [M, 2 K] of a SwiGLU or GeGLU
    bool enqueue_quant_rows(CUdeviceptr dX, std::size_t M, std::size_t K, WeightFormat fmt, GemmPlan::Mode mode, int act = 0) noexcept {
        unsigned int uM = static_cast<unsigned int>(M), uK = static_cast<unsigned int>(K);
        int need_sum = fmt == WeightFormat::GGUF_Q4_0 ? 1 : 0, geglu = act - 1;
        CUfunction fn = is_tiles_mode(mode) ? parent_.f_quant_tiles_ : act ? parent_.f_glu_quant_q8a_ : parent_.f_quant_x_q8a_;
        void* tiles[] = {&dX, &d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &uM, &uK, &act};
        void* plain[] = {&dX, &d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &uM, &uK, &need_sum};
        void* glu[]   = {&dX, &d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &uM, &uK, &geglu, &need_sum};
        return fn && parent_.cuLaunchKernel_(fn, ((uK >> 5) + 31u) / 32u, uM, 1, 256, 1, 1, 0, parent_.stream_,
                                             is_tiles_mode(mode) ? tiles : act ? glu : plain, nullptr) == CUDA_SUCCESS;
    }

    CUfunction few_rows_kernel(const CudaDeviceWeight& W, std::size_t M, GemmPlan::Mode mode) const noexcept {
        if (M < 2 || M > 64 || !is_few_rows_mode(mode)) return nullptr;
        const bool quant = (W.fmt == WeightFormat::GGUF_Q4_0 || W.fmt == WeightFormat::GGUF_Q8_0) && W.aligned_repack && (W.K % 32) == 0 && parent_.f_quant_x_q8a_;
        const bool dense = (W.fmt == WeightFormat::F16 || W.fmt == WeightFormat::BF16) && W.tensor_scale == 1.0f && (W.K % 8) == 0;
        if (is_tiles_mode(mode))
            return quant && parent_.f_quant_tiles_ ? parent_.f_tiles_[W.fmt == WeightFormat::GGUF_Q8_0][M <= 16 ? 0 : M <= 32 ? 1 : 2][static_cast<int>(mode) - static_cast<int>(GemmPlan::Tiles1)] : nullptr;
        if ((!quant && !dense) || M > 16) return nullptr;
        const int f = W.fmt == WeightFormat::GGUF_Q4_0 ? 0 : W.fmt == WeightFormat::GGUF_Q8_0 ? 1 : W.fmt == WeightFormat::F16 ? 2 : 3;
        return parent_.f_few_rows_[f][M <= 2 ? 0 : M <= 4 ? 1 : M <= 8 ? 2 : 3][static_cast<int>(mode) - static_cast<int>(GemmPlan::FewRows1)];
    }

    bool launch_few_rows(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY, std::size_t M, GemmPlan::Mode mode,
                         bool skip_bias, bool x_is_prequantized) noexcept
    {
        const CUfunction fn = few_rows_kernel(W, M, mode);
        if (!fn) return false;
        unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(W.N), uK = static_cast<unsigned int>(W.K);
        int hb = (!skip_bias && W.has_bias && W.dB) ? 1 : 0;
        CUdeviceptr dB = hb ? W.dB : d_dummy_buf_, dW = W.dW, dWqs = W.dW_qs, dWsc = W.dW_sc;
        // Weight rows per block of 8 warps
        const unsigned int rows = is_tiles_mode(mode) ? 64u >> (static_cast<int>(mode) - static_cast<int>(GemmPlan::Tiles1))
                                                      : 8u << (static_cast<int>(mode) - static_cast<int>(GemmPlan::FewRows1));
        void* quant[] = {&d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &dWqs, &dWsc, &dB, &dY, &uM, &uN, &uK, &hb};
        void* dense[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &hb};
        const bool q = takes_quantized_x(mode, W.fmt);
        if (q && !x_is_prequantized && !enqueue_quant_rows(dX, M, W.K, W.fmt, mode)) return false;
        return parent_.cuLaunchKernel_(fn, (uN + rows - 1u) / rows, 1, 1, 256, 1, 1, 0, parent_.stream_, q ? quant : dense, nullptr) == CUDA_SUCCESS;
    }

    bool launch_imma_gemm(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                          std::size_t M, GemmPlan::Mode mode, bool skip_bias = false,
                          bool x_is_prequantized = false) noexcept
    {
        if (parent_.cc_major_ < 8 || !W.aligned_repack || (W.K % 32) != 0 || !parent_.f_quant_x_q8a_) return false;
        if (W.fmt != WeightFormat::GGUF_Q8_0 && W.fmt != WeightFormat::GGUF_Q4_0) return false;
        unsigned int uM = static_cast<unsigned int>(M);
        unsigned int uN = static_cast<unsigned int>(W.N);
        unsigned int uK = static_cast<unsigned int>(W.K);
        unsigned int nb = uK >> 5;
        if (!x_is_prequantized) {
            int need_sum = (W.fmt == WeightFormat::GGUF_Q4_0) ? 1 : 0;
            void* qargs[] = {&dX, &d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &uM, &uK, &need_sum};
            if (parent_.cuLaunchKernel_(parent_.f_quant_x_q8a_, (nb + 31u) / 32u, uM, 1, 256, 1, 1, 0,
                                        parent_.stream_, qargs, nullptr) != CUDA_SUCCESS) return false;
        }
        unsigned int bm = 64u, bn = 128u, nthr = 128u, smem = 0u;
        CUfunction fn = nullptr;
        const bool is_8w = (mode == GemmPlan::Imma64x128_8w || mode == GemmPlan::Imma128x128_8w);
        if (is_8w && (W.K % 64) != 0) return false;
        if (W.fmt == WeightFormat::GGUF_Q8_0) {
            if (mode == GemmPlan::Imma32x64)           { bm = 32u;  bn = 64u;  fn = parent_.f_imma_q8a_32x64_;  }
            else if (mode == GemmPlan::Imma64x64)      { bm = 64u;  bn = 64u;  fn = parent_.f_imma_q8a_64x64_;  }
            else if (mode == GemmPlan::Imma64x128)     { bm = 64u;  bn = 128u; fn = parent_.f_imma_q8a_64x128_; }
            else if (mode == GemmPlan::Imma128x64)     { bm = 128u; bn = 64u;  fn = parent_.f_imma_q8a_128x64_; }
            else if (mode == GemmPlan::Imma64x128_8w)  { bm = 64u;  bn = 128u; nthr = 256u; smem = 2u * (bm * 64u + bn * 64u + (bm + bn) * 8u); fn = parent_.f_imma_q8a_64x128_8w_; }
            else if (mode == GemmPlan::Imma128x128_8w) { bm = 128u; bn = 128u; nthr = 256u; smem = 2u * (bm * 64u + bn * 64u + (bm + bn) * 8u); fn = parent_.f_imma_q8a_128x128_8w_; }
        } else {
            if (mode == GemmPlan::Imma32x64)           { bm = 32u;  bn = 64u;  fn = parent_.f_imma_q4a_32x64_;  }
            else if (mode == GemmPlan::Imma64x64)      { bm = 64u;  bn = 64u;  fn = parent_.f_imma_q4a_64x64_;  }
            else if (mode == GemmPlan::Imma64x128)     { bm = 64u;  bn = 128u; fn = parent_.f_imma_q4a_64x128_; }
            else if (mode == GemmPlan::Imma128x64)     { bm = 128u; bn = 64u;  fn = parent_.f_imma_q4a_128x64_; }
            else if (mode == GemmPlan::Imma64x128_8w)  { bm = 64u;  bn = 128u; nthr = 256u; smem = 2u * (bm * 64u + bn * 32u + (2u * bm + bn) * 8u); fn = parent_.f_imma_q4a_64x128_8w_; }
            else if (mode == GemmPlan::Imma128x128_8w) { bm = 128u; bn = 128u; nthr = 256u; smem = 2u * (bm * 64u + bn * 32u + (2u * bm + bn) * 8u); fn = parent_.f_imma_q4a_128x128_8w_; }
        }
        if (!fn) return false;
        unsigned int grid_m = (uM + bm - 1u) / bm;
        unsigned int grid_n = (uN + bn - 1u) / bn;
        int hb = (!skip_bias && W.has_bias && W.dB) ? 1 : 0;
        CUdeviceptr dB = hb ? W.dB : d_dummy_buf_;
        CUdeviceptr dWqs = W.dW_qs, dWsc = W.dW_sc;
        if (W.fmt == WeightFormat::GGUF_Q8_0) {
            void* args[] = {&d_xq_qs_, &d_xq_sc_, &dWqs, &dWsc, &dB, &dY, &uM, &uN, &uK, &hb};
            return parent_.cuLaunchKernel_(fn, grid_m * grid_n, 1, 1, nthr, 1, 1, smem,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        } else {
            void* args[] = {&d_xq_qs_, &d_xq_sc_, &d_xq_sum_, &dWqs, &dWsc, &dB, &dY, &uM, &uN, &uK, &hb};
            return parent_.cuLaunchKernel_(fn, grid_m * grid_n, 1, 1, nthr, 1, 1, smem,
                                           parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
    }

    bool launch_fa2_variant(Fa2Kind kind, std::size_t total_tok, std::size_t B,
                            unsigned int layer_idx, float eff_scale,
                            unsigned int sliding_window, float logit_softcap) noexcept
    {
        unsigned int uB = static_cast<unsigned int>(B);
        unsigned int u_nh = static_cast<unsigned int>(num_heads_);
        unsigned int u_nk = static_cast<unsigned int>(num_kv_heads_);
        unsigned int u_ms = static_cast<unsigned int>(max_seq_);
        unsigned int u_nl = static_cast<unsigned int>(layers_.size());
        unsigned int hd = static_cast<unsigned int>(head_dim_);
        unsigned int rows = static_cast<unsigned int>(total_tok);
        if (kind == Fa2Kind::Tensor16) {
            if (B != 1 || rows % 16 || u_ms % 16 || logit_softcap != 0 ||
                (hd != 64 && hd != 128 && hd != 256) || !parent_.f_tensor_attention_) return false;
            void* p[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_, &d_pos_arr_, &u_nh, &u_nk,
                         &hd, &u_ms, &layer_idx, &eff_scale, &sliding_window};
            return parent_.cuLaunchKernel_(parent_.f_tensor_attention_, u_nh, rows/16, 1, 32, 1, 1,
                                           0, parent_.stream_, p, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::Warp) {
            if (B != 1 || hd > 256 || !parent_.f_warp_attention_) return false;
            void* p[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_, &d_pos_arr_, &rows, &u_nh, &u_nk,
                         &hd, &u_ms, &layer_idx, &eff_scale, &sliding_window, &logit_softcap};
            return parent_.cuLaunchKernel_(parent_.f_warp_attention_, u_nh, (rows+3)/4, 1, 128, 1, 1,
                                           0, parent_.stream_, p, nullptr) == CUDA_SUCCESS;
        }
        unsigned int max_sq = static_cast<unsigned int>(B == 1 ? total_tok : ((total_tok + B - 1) / B));
        if (B > 1 && !h_lens_tmp_.empty()) {
            max_sq = 0u;
            for (unsigned int sl : h_lens_tmp_) max_sq = std::max(max_sq, sl);
        }
        void* args[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_,
                        &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                        &uB, &u_nh, &u_nk, &u_ms, &layer_idx, &u_nl,
                        &eff_scale, &sliding_window, &logit_softcap};

        if (kind == Fa2Kind::TcD128_32x32 && parent_.f_fa2_d128_32x32_) {
            unsigned int smem = (32u + 32u + 32u) * 128u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_32x32_, u_nh, (max_sq + 31u) / 32u, uB,
                64, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD128_64x32 && parent_.f_fa2_d128_64x32_) {
            unsigned int smem = (64u + 32u + 32u) * 128u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_64x32_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        const bool no_sw = (sliding_window == 0u || sliding_window >= u_ms);
        if (kind == Fa2Kind::TcD128_64x64 && B == 1 && no_sw && logit_softcap == 0.0f &&
            parent_.f_fa2_d128_64x64_causal_) {
            unsigned int smem = (64u + 64u + 64u) * 128u * 2u;
            void* cargs[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_,
                             &d_pos_arr_, &d_seq_lens_,
                             &u_nh, &u_nk, &u_ms, &layer_idx, &eff_scale};
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_64x64_causal_, u_nh, (max_sq + 63u) / 64u, 1,
                128, 1, 1, smem, parent_.stream_, cargs, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD128_64x64 && parent_.f_fa2_d128_64x64_) {
            unsigned int smem = (64u + 64u + 64u) * 128u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_64x64_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD128_128x64_4w && B == 1 && no_sw && logit_softcap == 0.0f &&
            parent_.f_fa2_d128_128x64_4w_causal_) {
            unsigned int smem = (128u + 64u + 64u) * 128u * 2u;
            void* cargs[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_,
                             &d_pos_arr_, &d_seq_lens_,
                             &u_nh, &u_nk, &u_ms, &layer_idx, &eff_scale};
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_128x64_4w_causal_, u_nh, (max_sq + 127u) / 128u, 1,
                128, 1, 1, smem, parent_.stream_, cargs, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD128_128x64_4w && parent_.f_fa2_d128_128x64_4w_) {
            unsigned int smem = (128u + 64u + 64u) * 128u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d128_128x64_4w_, u_nh, (max_sq + 127u) / 128u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD64_64x32 && parent_.f_fa2_d64_64x32_) {
            unsigned int smem = (64u + 32u + 32u) * 64u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d64_64x32_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD64_64x64 && parent_.f_fa2_d64_64x64_) {
            unsigned int smem = (64u + 64u + 64u) * 64u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d64_64x64_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD64_128x64 && parent_.f_fa2_d64_128x64_) {
            unsigned int smem = (128u + 64u + 64u) * 64u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d64_128x64_, u_nh, (max_sq + 127u) / 128u, uB,
                256, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD256_32x32 && parent_.f_fa2_d256_32x32_) {
            unsigned int smem = (32u + 32u + 32u) * 256u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d256_32x32_, u_nh, (max_sq + 31u) / 32u, uB,
                64, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD256_64x32 && parent_.f_fa2_d256_64x32_) {
            unsigned int smem = (64u + 32u + 32u) * 256u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d256_64x32_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        if (kind == Fa2Kind::TcD256_64x64 && parent_.f_fa2_d256_64x64_) {
            unsigned int smem = (64u + 64u + 64u) * 256u * 2u;
            return parent_.cuLaunchKernel_(parent_.f_fa2_d256_64x64_, u_nh, (max_sq + 63u) / 64u, uB,
                128, 1, 1, smem, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
        }
        return false;
    }

    bool launch_flash_decode_gqa(std::size_t total_tok, std::size_t B, std::size_t num_splits,
                                 unsigned int layer_idx, float eff_scale,
                                 unsigned int sliding_window, float logit_softcap) noexcept
    {
        if (!parent_.f_flash_dec_gqa_v2_ || !parent_.f_flash_red_v2_ ||
            (head_dim_ != 256 && head_dim_ != 128 && head_dim_ != 64) || (num_heads_ % num_kv_heads_) != 0) {
            return false;
        }
        unsigned int uB = static_cast<unsigned int>(B);
        unsigned int uM = static_cast<unsigned int>(total_tok);
        unsigned int u_nh = static_cast<unsigned int>(num_heads_);
        unsigned int u_nk = static_cast<unsigned int>(num_kv_heads_);
        unsigned int u_hd = static_cast<unsigned int>(head_dim_);
        unsigned int u_ms = static_cast<unsigned int>(max_seq_);
        unsigned int u_nl = static_cast<unsigned int>(layers_.size());
        unsigned int u_sp = static_cast<unsigned int>(std::clamp<std::size_t>(num_splits, 1, kMaxKvSplits));
        unsigned int gqa_ratio = u_nh / u_nk;
        unsigned int nthreads = (head_dim_ == 256) ? (gqa_ratio * 32u) : ((gqa_ratio * 16u + 31u) & ~31u);
        if (nthreads > 1024u) return false;
        void* sargs[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_split_o_, &d_split_m_, &d_split_l_,
                         &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                         &uB, &uM, &u_nh, &u_nk, &u_hd, &u_ms, &layer_idx, &u_nl,
                         &u_sp, &eff_scale, &sliding_window, &logit_softcap};
        if (parent_.cuLaunchKernel_(parent_.f_flash_dec_gqa_v2_, u_nk, uM, u_sp,
            nthreads, 1, 1, 0, parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
        void* rargs[] = {&d_split_o_, &d_split_m_, &d_split_l_, &d_attn_out_, &uM, &u_nh, &u_hd, &u_sp};
        return parent_.cuLaunchKernel_(parent_.f_flash_red_v2_, u_nh, uM, 1,
            256, 1, 1, 0, parent_.stream_, rargs, nullptr) == CUDA_SUCCESS;
    }

    // Dynamic per-shape decode (M=1) + Split-KV autotuner run once on model load (~50-120 ms)
    using GemmKey = std::tuple<int, std::size_t, std::size_t, std::size_t, bool>;
    GemmKey gemm_key(const CudaDeviceWeight& w, std::size_t m) const noexcept { return {static_cast<int>(w.fmt), m, w.N, w.K, half_sums(w, m)}; }
    std::string shape_key(const CudaDeviceWeight& w, std::size_t m) const {
        return prefix_ + std::to_string(m) + "." + std::to_string(static_cast<int>(w.fmt)) + "." +
               std::to_string(w.N) + "." + std::to_string(w.K);
    }

    void autotune_decode_locked() noexcept {
        if (layers_.empty() || !ev_start_ || !ev_stop_) return;
        const bool verbose = (std::getenv("DREX_CUDA_TUNE_LOG") != nullptr);

        auto collect_same_shape = [&](const CudaDeviceWeight& W) -> std::vector<const CudaDeviceWeight*> {
            std::vector<const CudaDeviceWeight*> pool;
            auto maybe_add = [&](const CudaDeviceWeight& cand) {
                if (cand.fmt == W.fmt && cand.N == W.N && cand.K == W.K && cand.aligned_repack == W.aligned_repack &&
                    (cand.dW != 0 || cand.dW_qs != 0)) {
                    pool.push_back(&cand);
                }
            };
            for (const auto& lay : layers_) {
                if (lay.has_fused_qkv) maybe_add(lay.w_qkv);
                else { maybe_add(lay.wq); maybe_add(lay.wk); maybe_add(lay.wv); }
                maybe_add(lay.wo);
                if (lay.has_fused_gu) maybe_add(lay.w_gu);
                else { maybe_add(lay.w_gate); maybe_add(lay.w_up); }
                maybe_add(lay.w_down);
            }
            if (pool.empty()) pool.push_back(&W);
            return pool;
        };

        auto tune_gemv_shape = [&](const CudaDeviceWeight& W, CUdeviceptr dX, CUdeviceptr dY, const char* tag) {
            auto key = std::make_tuple(static_cast<int>(W.fmt), W.N, W.K);
            if (gemv_cache_.count(key)) return;
            std::vector<GemvKind> cands;
            if (W.fmt == WeightFormat::BF16 && (W.K % 8) == 0 && W.tensor_scale == 1.0f) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::Vec4R4, GemvKind::SplitK2, GemvKind::SplitK4, GemvKind::CsR1, GemvKind::CsR2, GemvKind::CsR4, GemvKind::CsK64};
            } else if (W.fmt == WeightFormat::F16 && (W.K % 8) == 0 && W.tensor_scale == 1.0f) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::Vec4R4, GemvKind::SplitK2, GemvKind::SplitK4, GemvKind::CsR1, GemvKind::CsR2, GemvKind::CsR4, GemvKind::CsK64, GemvKind::F16Rows1, GemvKind::F16Rows2};
            } else if (W.fmt == WeightFormat::GGUF_Q8_0 && W.aligned_repack && (W.K % 32) == 0) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::Vec4R4, GemvKind::SplitK2, GemvKind::SplitK4, GemvKind::CsR2, GemvKind::CsR4, GemvKind::CsK64};
            } else if (W.fmt == WeightFormat::GGUF_Q4_0 && W.aligned_repack && (W.K % 32) == 0) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::Vec4R4, GemvKind::SplitK2, GemvKind::SplitK4, GemvKind::CsR2, GemvKind::CsR4, GemvKind::CsK64};
            } else if (W.fmt == WeightFormat::GGUF_Q4_K && (W.K % 256) == 0) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::SplitK2, GemvKind::SplitK4};
            } else if (W.fmt == WeightFormat::GGUF_Q6_K && W.aligned_repack && (W.K % 256) == 0) {
                cands = {GemvKind::Vec4R1, GemvKind::Vec4R2, GemvKind::SplitK2, GemvKind::SplitK4};
            } else {
                return;
            }
            const auto id = shape_key(W, 1);
            const int stored = search_->lookup(id);
            if (stored > 0) {
                const auto sk = static_cast<GemvKind>(stored);
                if (std::find(cands.begin(), cands.end(), sk) != cands.end()) {
                    gemv_cache_[key] = sk;
                    return;
                }
            }
            if (!search_->can_tune()) return;
            auto pool = collect_same_shape(W);
            const bool need_q8 = (W.fmt != WeightFormat::BF16 && W.fmt != WeightFormat::F16);
            if (need_q8) enqueue_quant_x(dX, 1, W.K);
            cuda_tuning::KernelRace race{search_->incumbent(id)};
            GemvKind best_k = cands[0];
            double best_us = 1e12;
            std::vector<double> least(cands.size(), 1e12); // best of three rounds, in turns
            for (int round = 0; round < 3; ++round)
                for (std::size_t i = 0; i < cands.size(); ++i) {
                    std::size_t iter_idx = 0;
                    const int reps = std::min<int>(std::max<int>(6, static_cast<int>(pool.size())), 12);
                    least[i] = std::min(least[i], measure_gpu_us_locked([&]() {
                        const CudaDeviceWeight& wi = *pool[(iter_idx++) % pool.size()];
                        return launch_gemv_variant(dX, wi, dY, cands[i], need_q8);
                    }, 2, reps));
                }
            for (std::size_t i = 0; i < cands.size(); ++i)
                if (race.leads(least[i], static_cast<int>(cands[i]))) { best_us = least[i]; best_k = cands[i]; }
            if (best_us >= 1e12) return;
            search_->choices[id] = static_cast<int>(best_k);
            gemv_cache_[key] = best_k;
            if (verbose) {
                std::fprintf(stderr, "[DREX CUDA Tune] M=1 %-8s (%zux%zu fmt=%d) -> %s (%.1f us)\n",
                             tag, W.N, W.K, static_cast<int>(W.fmt), gemv_kind_name(best_k), best_us);
            }
        };

        const auto& l0 = layers_[0];
        if (l0.has_fused_qkv) tune_gemv_shape(l0.w_qkv, d_normed_, d_qkv_, "qkv");
        else {
            tune_gemv_shape(l0.wq, d_normed_, d_q_, "wq");
            tune_gemv_shape(l0.wk, d_normed_, d_k_, "wk");
            tune_gemv_shape(l0.wv, d_normed_, d_v_, "wv");
        }
        tune_gemv_shape(l0.wo, d_attn_out_, d_delta_, "wo");
        if (l0.has_fused_gu) tune_gemv_shape(l0.w_gu, d_normed_, d_gu_, "gate_up");
        else {
            tune_gemv_shape(l0.w_gate, d_normed_, d_gate_, "w_gate");
            tune_gemv_shape(l0.w_up,   d_normed_, d_up_,   "w_up");
        }
        tune_gemv_shape(l0.w_down, d_gate_, d_delta_, "w_down");
        if (has_lm_head_) tune_gemv_shape(lm_head_, d_normed_, d_logits_, "lm_head");

        // Also tune any extra formats appearing in later layers (e.g., Q4_K_M mixed Q6_K layers)
        for (std::size_t li = 1; li < layers_.size(); ++li) {
            const auto& lay = layers_[li];
            if (!lay.has_fused_qkv) {
                tune_gemv_shape(lay.wq, d_normed_, d_q_, "wq");
                tune_gemv_shape(lay.wk, d_normed_, d_k_, "wk");
                tune_gemv_shape(lay.wv, d_normed_, d_v_, "wv");
            }
            tune_gemv_shape(lay.wo, d_attn_out_, d_delta_, "wo");
            tune_gemv_shape(lay.w_down, d_gate_, d_delta_, "w_down");
        }

        // Tune M=1 fused Gate+Up+Act (SwiGLU / GeGLU) vs best_gemv(w_gu) + swiglu_packed
        const auto fusion = prefix_ + "gate";
        const int fused = search_->lookup(fusion);
        if (fused == 0 || fused == 1) decode_use_fused_gu_ = fused != 0;
        else if (search_->can_tune() && l0.has_fused_gu && (H_ % 32) == 0 && (I_ % 8) == 0) {
            int ug = l0.use_geglu ? 1 : 0;
            auto run_fused_gu = [&]() -> bool {
                unsigned int uI = static_cast<unsigned int>(I_), uK = static_cast<unsigned int>(H_);
                if (!l0.use_geglu && l0.w_gate.fmt == WeightFormat::BF16 && parent_.f_fused_gu_bf16_v4_) {
                    CUdeviceptr wg = l0.w_gate.dW, wu = l0.w_up.dW;
                    void* args[] = {&d_normed_, &wg, &wu, &d_gate_, &uI, &uK};
                    return parent_.cuLaunchKernel_(parent_.f_fused_gu_bf16_v4_, (uI + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                }
                if (l0.w_gate.fmt == WeightFormat::F16 && parent_.f_fused_gu_act_f16_) {
                    CUdeviceptr wg = l0.w_gate.dW, wu = l0.w_up.dW;
                    void* args[] = {&d_normed_, &wg, &wu, &d_gate_, &uI, &uK, &ug};
                    return parent_.cuLaunchKernel_(parent_.f_fused_gu_act_f16_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                }
                if (l0.w_gate.fmt == WeightFormat::GGUF_Q8_0 && l0.w_gate.aligned_repack && parent_.f_fused_gu_act_q8a_) {
                    CUdeviceptr wgq = l0.w_gate.dW_qs, wgs = l0.w_gate.dW_sc, wuq = l0.w_up.dW_qs, wus = l0.w_up.dW_sc;
                    void* args[] = {&d_x_q8_, &wgq, &wgs, &wuq, &wus, &d_gate_, &uI, &uK, &ug};
                    return parent_.cuLaunchKernel_(parent_.f_fused_gu_act_q8a_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                }
                if (l0.w_gate.fmt == WeightFormat::GGUF_Q4_0 && l0.w_gate.aligned_repack && parent_.f_fused_gu_act_q4a_) {
                    CUdeviceptr wgq = l0.w_gate.dW_qs, wgs = l0.w_gate.dW_sc, wuq = l0.w_up.dW_qs, wus = l0.w_up.dW_sc;
                    void* args[] = {&d_x_q8_, &wgq, &wgs, &wuq, &wus, &d_gate_, &uI, &uK, &ug};
                    return parent_.cuLaunchKernel_(parent_.f_fused_gu_act_q4a_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                }
                if (!l0.use_geglu && l0.w_gate.fmt == WeightFormat::GGUF_Q4_K && (H_ % 256) == 0 && parent_.f_fused_gu_q4k_v4_) {
                    CUdeviceptr wg = l0.w_gate.dW, wu = l0.w_up.dW;
                    void* args[] = {&d_x_q8_, &wg, &wu, &d_gate_, &uI, &uK};
                    return parent_.cuLaunchKernel_(parent_.f_fused_gu_q4k_v4_, (uI + 3u) / 4u, 1, 1, 128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                }
                return false;
            };
            auto run_split_gu = [&]() -> bool {
                auto it = gemv_cache_.find(std::make_tuple(static_cast<int>(l0.w_gu.fmt), l0.w_gu.N, l0.w_gu.K));
                GemvKind k = (it != gemv_cache_.end()) ? it->second : GemvKind::Vec4R1;
                if (!launch_gemv_variant(d_normed_, l0.w_gu, d_gu_, k, true)) return false;
                unsigned int uM1 = 1u, uI = static_cast<unsigned int>(I_);
                void* sargs[] = {&d_gu_, &d_gate_, &uM1, &uI, &ug};
                return parent_.f_swiglu_packed_v4_ &&
                    parent_.cuLaunchKernel_(parent_.f_swiglu_packed_v4_, ((uI >> 3) + 255u) / 256u, 1, 1, 256, 1, 1, 0, parent_.stream_, sargs, nullptr) == CUDA_SUCCESS;
            };
            if (l0.w_gate.fmt != WeightFormat::BF16 && l0.w_gate.fmt != WeightFormat::F16) enqueue_quant_x(d_normed_, 1, H_);
            double us_fused = measure_gpu_us_locked(run_fused_gu, 2, 6);
            double us_split = measure_gpu_us_locked(run_split_gu, 2, 6);
            cuda_tuning::KernelRace race{search_->incumbent(fusion)};
            const bool fused_ok = race.leads(us_fused, 1);
            decode_use_fused_gu_ = !race.leads(us_split, 0) && fused_ok;
            search_->choices[fusion] = decode_use_fused_gu_ ? 1 : 0;
            if (verbose) {
                std::fprintf(stderr, "[DREX CUDA Tune] M=1 gate_up_act -> %s (fused=%.1f us vs split=%.1f us)\n",
                             decode_use_fused_gu_ ? "fused_gu_act" : "gemv_gu+act_packed", us_fused, us_split);
            }
        }

        // Tune M=1 Exact GPU Screened LM Head vs Full LM Head + Argmax (dynamic, realistic vector)
        if (screen_lm_ready_) {
            const auto screen_id = prefix_ + "lm_screen";
            const int stored_scr = search_->lookup(screen_id);
            if (stored_scr == 0 || stored_scr == 1) {
                decode_use_screened_lm_head_ = (stored_scr != 0);
            } else if (search_->can_tune()) {
                std::vector<bf16> hx(H_);
                for (std::size_t k = 0; k < H_; ++k) {
                    hx[k] = bf16::from_float(std::sin(static_cast<float>(k) * 0.137f + 0.42f) * 2.5f);
                }
                parent_.cuMemcpyHtoDAsync_(d_normed_, hx.data(), H_ * sizeof(bf16), parent_.stream_);
                parent_.cuStreamSynchronize_(parent_.stream_);

                auto run_full_lm = [&]() -> bool {
                    if (!enqueue_linear(d_normed_, lm_head_, d_logits_, 1, false)) return false;
                    unsigned int uB = 1u, uV = static_cast<unsigned int>(V_);
                    unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(256, (V_ + 1023) / 1024));
                    void* a1[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &uB, &uV};
                    if (parent_.cuLaunchKernel_(parent_.f_argmax_s1_, uG, 1, 1, 256, 1, 1, 0, parent_.stream_, a1, nullptr) != CUDA_SUCCESS) return false;
                    void* a2[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
                    return parent_.cuLaunchKernel_(parent_.f_argmax_s2_, 1, 1, 1, 256, 1, 1, 0, parent_.stream_, a2, nullptr) == CUDA_SUCCESS;
                };
                double us_full = measure_gpu_us_locked(run_full_lm, 2, 5);
                unsigned int tok_full = 0u, tok_scr = 0u;
                parent_.cuMemcpyDtoHAsync_(&tok_full, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
                parent_.cuStreamSynchronize_(parent_.stream_);

                double us_scr = measure_gpu_us_locked([&]() { return enqueue_screened_lm_head_greedy(); }, 2, 5);
                parent_.cuMemcpyDtoHAsync_(&tok_scr, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
                parent_.cuStreamSynchronize_(parent_.stream_);

                if (us_full < 1e12 && us_scr < 1e12) {
                    cuda_tuning::KernelRace race{search_->incumbent(screen_id)};
                    race.leads(us_full * 0.95, 0);
                    decode_use_screened_lm_head_ = (tok_full == tok_scr) && race.leads(us_scr, 1);
                    search_->choices[screen_id] = decode_use_screened_lm_head_ ? 1 : 0;
                    if (verbose) {
                        const char* sname = decode_use_screened_lm_head_ ? (screen_is_q8_ ? "exact_screened_q8a" : "exact_screened_q4a") : "full_gemv";
                        std::fprintf(stderr, "[DREX CUDA Tune] M=1 lm_head_greedy -> %s (screened=%.1f us [tok=%u] vs full=%.1f us [tok=%u])\n",
                                     sname, us_scr, tok_scr, us_full, tok_full);
                    }
                }
            }
        }

        // Tune Split-KV split counts across KV length buckets for GQA FlashDecoding
        if (kv_dtype_ == KvCacheDtype::BF16 && parent_.f_flash_dec_gqa_v2_ && (head_dim_ == 256 || head_dim_ == 128 || head_dim_ == 64)) {
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
            const std::size_t kv_buckets[] = {64, 256, 1024, 4096, 8192};
            const std::size_t sp_cands[]   = {1, 2, 4, 8, 16, 32, 64, 128, 256};
            for (std::size_t kb : kv_buckets) {
                if (kb > max_seq_) continue;
                const auto id = prefix_ + "kv." + std::to_string(kb);
                const int stored = search_->lookup(id);
                if (stored > 0 && stored <= int(kMaxKvSplits) && (stored & (stored-1)) == 0) {
                    split_kv_cache_[kb] = static_cast<std::size_t>(stored);
                    continue;
                }
                if (!search_->can_tune()) continue;
                unsigned int u_past = static_cast<unsigned int>(kb - 1);
                parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &u_past, sizeof(unsigned int), parent_.stream_);
                cuda_tuning::KernelRace race{search_->incumbent(id)};
                std::size_t best_sp = 1;
                double best_us = 1e12;
                for (std::size_t sp : sp_cands) {
                    if (sp > kMaxKvSplits || sp > kb) continue;
                    double us = measure_gpu_us_locked([&]() {
                        return launch_flash_decode_gqa(1, 1, sp, 0, scale, layers_[0].sliding_window, layers_[0].attn_softcap);
                    }, 1, 4);
                    if (race.leads(us, static_cast<int>(sp))) { best_us = us; best_sp = sp; }
                }
                if (best_us >= 1e12) continue;
                search_->choices[id] = static_cast<int>(best_sp);
                split_kv_cache_[kb] = best_sp;
                if (verbose) {
                    std::fprintf(stderr, "[DREX CUDA Tune] Decode Split-KV (kv=%zu) -> splits=%zu (%.1f us)\n", kb, best_sp, best_us);
                }
            }
        }
    }

    // Dynamic per-input-size prefill (M > 1) GEMM & FlashAttention-2 autotuner (runs once per M bucket)
    // `head`: the output layer for that many rows instead of the layers of the model
    void ensure_tuned_for_seq_locked(std::size_t seq_len, bool head = false) noexcept {
        if (seq_len <= 1 || layers_.empty() || !ev_start_ || !ev_stop_) return;
        const std::size_t mb = m_bucket_of(seq_len);
        auto& tuned = head ? tuned_head_buckets_ : tuned_seq_buckets_;
        if (tuned.count(mb)) return;

        const bool verbose = (std::getenv("DREX_CUDA_TUNE_LOG") != nullptr);

        // 1. Tune FlashAttention-2 TC tile variant for this seq_len bucket
        std::vector<Fa2Kind> fa2_cands;
        if (head) {
        } else if (seq_len <= 32 && head_dim_ <= 256 && parent_.f_warp_attention_) {
            // Tiny prompts (<=32) are memory/launch bound; FP32 warp attention avoids BF16 softmax truncation at ~5 us/layer.
            fa2_cands = {Fa2Kind::Warp};
        } else {
            if (head_dim_ == 128)
                fa2_cands = {Fa2Kind::TcD128_32x32, Fa2Kind::TcD128_64x32, Fa2Kind::TcD128_64x64,
                             Fa2Kind::TcD128_128x64_4w};
            else if (head_dim_ == 64)
                fa2_cands = {Fa2Kind::TcD64_64x32, Fa2Kind::TcD64_64x64, Fa2Kind::TcD64_128x64};
            else if (head_dim_ == 256)
                fa2_cands = {Fa2Kind::TcD256_32x32, Fa2Kind::TcD256_64x32, Fa2Kind::TcD256_64x64};
            if (seq_len % 16 == 0 && max_seq_ % 16 == 0 && layers_[0].attn_softcap == 0.0f)
                fa2_cands.push_back(Fa2Kind::Tensor16);
            if (seq_len <= 64 || (head_dim_ == 256 && seq_len % 16))
                fa2_cands.push_back(Fa2Kind::Warp);
        }

        const auto attn_id = prefix_ + "attn." + std::to_string(mb);
        const int cached = head ? -1 : search_->lookup(attn_id);
        const bool cached_ok = cached > 0 &&
            std::find(fa2_cands.begin(), fa2_cands.end(), static_cast<Fa2Kind>(cached)) != fa2_cands.end();
        if (cached_ok) {
            fa2_cache_[mb] = static_cast<Fa2Kind>(cached);
        } else if (search_->can_tune() && kv_dtype_ == KvCacheDtype::BF16 && parent_.cc_major_ >= 8 && !fa2_cands.empty()) {
            // The trial is one sequence, and that ends with the cache. More rows than that come from several sequences.
            const std::size_t trial_len = std::min(seq_len, max_seq_);
            unsigned int u_past = 0u, u_off = 0u, u_len = static_cast<unsigned int>(trial_len);
            parent_.cuMemcpyHtoDAsync_(d_pos_arr_,  &u_past, sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &u_off,  sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &u_len,  sizeof(unsigned int), parent_.stream_);
            const float scale = (layers_[0].attn_scale_over > 0.0f) ? layers_[0].attn_scale_over
                                                                   : (1.0f / std::sqrt(static_cast<float>(head_dim_)));
            const auto& cands = fa2_cands;
            double best_us = 1e12;
            cuda_tuning::KernelRace race{search_->incumbent(attn_id)};
            std::vector<double> total(cands.size(), 0.0); // of three rounds, in turns
            for (int round = 0; round < 3; ++round)
                for (std::size_t i = 0; i < cands.size(); ++i)
                    total[i] += measure_gpu_us_locked([&]() {
                        return launch_fa2_variant(cands[i], trial_len, 1, 0, scale, layers_[0].sliding_window, layers_[0].attn_softcap);
                    }, 1, 3) / 3;
            for (std::size_t i = 0; i < cands.size(); ++i)
                if (total[i] < 1e11 && race.leads(total[i], static_cast<int>(cands[i]))) { best_us = total[i]; fa2_cache_[mb] = cands[i]; }
            if (best_us < 1e12) search_->choices[attn_id] = static_cast<int>(fa2_cache_[mb]);
            if (verbose && best_us < 1e12)
                std::fprintf(stderr, "[DREX CUDA Tune] M=%zu FA2 -> %s (%.1f us/layer)\n",
                             seq_len, fa2_kind_name(fa2_cache_[mb]), best_us);
        }

        // 2. Tune GEMM backend & cuBLASLt / cuBLAS Tensor Core algorithm per unique (fmt, M_bucket, N, K)
        auto tune_gemm_shape = [&](const CudaDeviceWeight& W, CUdeviceptr dX, CUdeviceptr dY, const char* tag, bool skip_bias = false, bool imma_preq = false, bool require_f32_bias = false) {
            const bool half = half_sums(W, mb);
            const auto key = gemm_key(W, mb);
            if (gemm_cache_.count(key)) return;
            const auto id = shape_key(W, mb) + (W.packed ? ".cached" : ".stream") + (half ? ".half" : "");
            const auto encode_gemm = [](GemmPlan::Mode m, int param) noexcept -> int {
                return (static_cast<int>(m) << 8) | (param & 255);
            };
            // The plan behind a number of `encode_gemm`; mode Default = not possible here
            const auto plan_of = [&](int stored) {
                GemmPlan restored{};
                const int kind = stored >> 8, algo = stored & 255;
                const auto mode = static_cast<GemmPlan::Mode>(kind);
                const bool bf = W.fmt == WeightFormat::BF16;
                const bool is_f16 = W.fmt == WeightFormat::F16 && W.tensor_scale == 1.0f && (W.K % 8) == 0 && (W.N % 8) == 0;
                const bool is_q_aligned = W.aligned_repack && (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0);
                if (kind == (bf ? GemmPlan::CuBlasLtDirect : GemmPlan::DequantCuBlasLt) &&
                    parent_.cublaslt_ready_ && W.N && W.K) {
                    const auto variants = parent_.query_cublaslt_bf16_algos(seq_len, W.N, W.N, W.K, cuda_tuning::lt_limit(bf));
                    if (static_cast<std::size_t>(algo) < variants.size()) {
                        restored.mode = mode;
                        restored.lt_algo = variants[algo];
                    }
                } else if (kind == (bf ? GemmPlan::CuBlasDirect : GemmPlan::DequantCuBlas) &&
                           algo >= 99 && algo <= 123 && parent_.cublas_ready_) {
                    restored.mode = mode;
                    restored.cublas_algo = algo;
                } else if ((mode == GemmPlan::F16CuBlasLt16F || mode == GemmPlan::F16CuBlasLt32F) &&
                           is_f16 && parent_.cublaslt_ready_ && W.N && W.K &&
                           (mode == GemmPlan::F16CuBlasLt32F || half)) {
                    const bool c16f = (mode == GemmPlan::F16CuBlasLt16F);
                    const auto variants = parent_.query_cublaslt_f16_algos(seq_len, W.N, W.N, W.K, c16f, 12);
                    if (static_cast<std::size_t>(algo) < variants.size()) {
                        restored.mode = mode;
                        restored.lt_algo = variants[algo];
                    }
                } else if ((mode == GemmPlan::F16CuBlas16F || mode == GemmPlan::F16CuBlas32F) &&
                           is_f16 && parent_.cublas_ready_ && algo >= 99 && algo <= 123 &&
                           (mode == GemmPlan::F16CuBlas32F || half)) {
                    restored.mode = mode;
                    restored.cublas_algo = algo;
                } else if (mode == GemmPlan::DequantF16CuBlasLt16F &&
                           half && is_q_aligned && (W.N % 8) == 0 && (W.K % 32) == 0 &&
                           parent_.cublaslt_ready_ && W.N && W.K) {
                    const auto variants = parent_.query_cublaslt_f16_algos(seq_len, W.N, W.N, W.K, true, 8);
                    if (static_cast<std::size_t>(algo) < variants.size()) {
                        restored.mode = mode;
                        restored.lt_algo = variants[algo];
                    }
                } else if (mode == GemmPlan::DequantF16CuBlas16F &&
                           half && is_q_aligned && (W.N % 8) == 0 && (W.K % 32) == 0 &&
                           parent_.cublas_ready_ && algo >= 99 && algo <= 123) {
                    restored.mode = mode;
                    restored.cublas_algo = algo;
                } else if (is_imma_mode(mode) && parent_.cc_major_ >= 8 && is_q_aligned && (W.K % 32) == 0) {
                    restored.mode = mode;
                    restored.cublas_algo = 0;
                } else if (few_rows_kernel(W, seq_len, mode)) {
                    restored.mode = mode;
                    restored.cublas_algo = 0;
                } else if (mode == GemmPlan::TcMma) {
                    restored.mode = GemmPlan::TcMma;
                    restored.cublas_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
                }
                if (require_f32_bias && parent_.cc_major_ >= 8 && is_q_aligned && !takes_quantized_x(restored.mode, W.fmt))
                    restored.mode = GemmPlan::Default;
                return restored;
            };
            if (const int stored = search_->lookup(id); stored >= 0)
                if (const GemmPlan restored = plan_of(stored); restored.mode != GemmPlan::Default) { gemm_cache_[key] = restored; return; }
            if (!search_->can_tune()) return;
            cuda_tuning::KernelRace race{search_->incumbent(id)};
            GemmPlan best{};
            double best_us = 1e12;
            int best_lt_idx = -1;
            const bool eff_bias = W.has_bias && !skip_bias;
            for (const auto fm : {GemmPlan::FewRows1, GemmPlan::FewRows2, GemmPlan::FewRows4, GemmPlan::Tiles1, GemmPlan::Tiles2, GemmPlan::Tiles4}) {
                if (!few_rows_kernel(W, seq_len, fm)) continue;
                const double us = measure_gpu_us_locked([&]() { return launch_few_rows(dX, W, dY, seq_len, fm, skip_bias, imma_preq); }, 1, 3);
                if (verbose) std::fprintf(stderr, "[DREX CUDA Tune] M=%zu %-8s %s%d %.1f us\n", seq_len, tag, is_tiles_mode(fm) ? "tiles" : "few_rows",
                                          1 << ((static_cast<int>(fm) - static_cast<int>(GemmPlan::FewRows1)) % 3), us);
                if (race.leads(us, encode_gemm(fm, 0))) {
                    best_us = us;
                    best.mode = fm;
                    best.cublas_algo = 0;
                    best_lt_idx = -1;
                }
            }
            if (W.fmt == WeightFormat::BF16 && (parent_.cublas_ready_ || parent_.cublaslt_ready_)) {
                if (parent_.cublaslt_ready_) {
                    auto lt_algos = parent_.query_cublaslt_bf16_algos(seq_len, W.N, W.N, W.K, cuda_tuning::lt_limit(true));
                    for (int li = 0; li < static_cast<int>(lt_algos.size()); ++li) {
                        double us = measure_gpu_us_locked([&]() {
                            return parent_.run_cublaslt_bf16_gemm(dX, W.dW, W.dB, dY, seq_len, W.N, W.N, W.K, 0, eff_bias, lt_algos[li]);
                        }, 1, 3);
                        if (race.leads(us, encode_gemm(GemmPlan::CuBlasLtDirect, li))) {
                            best_us = us;
                            best.mode = GemmPlan::CuBlasLtDirect;
                            best.lt_algo = lt_algos[li];
                            best_lt_idx = li;
                        }
                    }
                }
                if (parent_.cublas_ready_) {
                    for (int algo : cuda_tuning::algorithms(true)) {
                        double us = measure_gpu_us_locked([&]() {
                            return parent_.run_cublas_bf16_gemm(dX, W.dW, W.dB, dY, seq_len, W.N, W.N, W.K, 0, eff_bias, algo);
                        }, 1, 3);
                        if (race.leads(us, encode_gemm(GemmPlan::CuBlasDirect, algo))) {
                            best_us = us;
                            best.mode = GemmPlan::CuBlasDirect;
                            best.cublas_algo = algo;
                            best_lt_idx = -1;
                        }
                    }
                }
                if (seq_len <= 256 && parent_.cc_major_ >= 8 && (W.K % 32) == 0 && parent_.f_tc_bf16_) {
                    double us = measure_gpu_us_locked([&]() {
                        unsigned int uM = static_cast<unsigned int>(seq_len), uN = static_cast<unsigned int>(W.N);
                        unsigned int uK = static_cast<unsigned int>(W.K), uRb = 0u; int hb = eff_bias ? 1 : 0;
                        CUdeviceptr dW = W.dW, dB = W.dB;
                        void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uRb, &hb};
                        return parent_.cuLaunchKernel_(parent_.f_tc_bf16_, (uN + 63u) / 64u, (uM + 63u) / 64u, 1,
                            128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                    }, 1, 3);
                    if (race.leads(us, encode_gemm(GemmPlan::TcMma, CUBLAS_GEMM_DEFAULT_TENSOR_OP))) { best_us = us; best.mode = GemmPlan::TcMma; best.cublas_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP; best_lt_idx = -1; }
                }
            } else if (W.fmt == WeightFormat::F16 && W.tensor_scale == 1.0f && (W.K % 8) == 0 && (W.N % 8) == 0 &&
                       (parent_.cublas_ready_ || parent_.cublaslt_ready_)) {
                const bool try_16f = half;
                const int f16_algos[] = {CUBLAS_GEMM_DEFAULT_TENSOR_OP, 100, 102, 105, 107, 110, 114};
                auto try_f16_prec = [&](bool c16f) {
                    const GemmPlan::Mode lt_mode = c16f ? GemmPlan::F16CuBlasLt16F : GemmPlan::F16CuBlasLt32F;
                    const GemmPlan::Mode cb_mode = c16f ? GemmPlan::F16CuBlas16F : GemmPlan::F16CuBlas32F;
                    if (parent_.cublaslt_ready_) {
                        auto lt_algos = parent_.query_cublaslt_f16_algos(seq_len, W.N, W.N, W.K, c16f, 12);
                        for (int li = 0; li < static_cast<int>(lt_algos.size()); ++li) {
                            double us = measure_gpu_us_locked([&]() {
                                return launch_f16_native_cublas(dX, W, dY, seq_len, CUBLAS_GEMM_DEFAULT_TENSOR_OP, c16f, skip_bias, &lt_algos[li]);
                            }, 1, 3);
                            if (race.leads(us, encode_gemm(lt_mode, li))) {
                                best_us = us;
                                best.mode = lt_mode;
                                best.lt_algo = lt_algos[li];
                                best_lt_idx = li;
                            }
                        }
                    }
                    if (parent_.cublas_ready_) {
                        for (int algo : f16_algos) {
                            double us = measure_gpu_us_locked([&]() {
                                return launch_f16_native_cublas(dX, W, dY, seq_len, algo, c16f, skip_bias);
                            }, 1, 3);
                            if (race.leads(us, encode_gemm(cb_mode, algo))) {
                                best_us = us;
                                best.mode = cb_mode;
                                best.cublas_algo = algo;
                                best_lt_idx = -1;
                            }
                        }
                    }
                };
                if (try_16f) try_f16_prec(true);
                try_f16_prec(false);
            } else if ((parent_.cublas_ready_ || parent_.cublaslt_ready_ || parent_.cc_major_ >= 8) && (W.K % 32) == 0) {
                // 1) Fused 3-stage CTA-swizzled INT8 Tensor Core IMMA (Q8_0 & Q4_0 aligned: zero weight dequant, FP32 acc)
                if (parent_.cc_major_ >= 8 && W.aligned_repack &&
                    (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0)) {
                    const GemmPlan::Mode imma_modes[] = {
                        GemmPlan::Imma32x64, GemmPlan::Imma64x64, GemmPlan::Imma64x128, GemmPlan::Imma128x64,
                        GemmPlan::Imma64x128_8w, GemmPlan::Imma128x128_8w
                    };
                    for (GemmPlan::Mode im : imma_modes) {
                        double us = measure_gpu_us_locked([&]() {
                            return launch_imma_gemm(dX, W, dY, seq_len, im, skip_bias, imma_preq);
                        }, 1, 3);
                        if (race.leads(us, encode_gemm(im, 0))) {
                            best_us = us;
                            best.mode = im;
                            best.cublas_algo = 0;
                            best_lt_idx = -1;
                        }
                    }
                }
                const bool imma_only = require_f32_bias && parent_.cc_major_ >= 8 && W.aligned_repack &&
                                       (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0) &&
                                       best.mode != GemmPlan::Default;
                // 2) Dequant -> FP16 cuBLASLt/cuBLAS COMPUTE_16F (see half_sums)
                if (!imma_only && half && W.aligned_repack && (W.N % 8) == 0 &&
                    (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0)) {
                    const std::size_t max_chunk = std::min<std::size_t>(W.N, std::max<std::size_t>(2048u, (128ULL * 1024ULL * 1024ULL) / (W.K * 2ull)));
                    if (parent_.cublaslt_ready_ && max_chunk == W.N) {
                        auto lt_algos = parent_.query_cublaslt_f16_algos(seq_len, W.N, W.N, W.K, true, 8);
                        for (int li = 0; li < static_cast<int>(lt_algos.size()); ++li) {
                            double us = measure_gpu_us_locked([&]() {
                                return launch_dequant_f16_cublas(dX, W, dY, seq_len, CUBLAS_GEMM_DEFAULT_TENSOR_OP, true, skip_bias, &lt_algos[li]);
                            }, 1, 3);
                            if (race.leads(us, encode_gemm(GemmPlan::DequantF16CuBlasLt16F, li))) {
                                best_us = us;
                                best.mode = GemmPlan::DequantF16CuBlasLt16F;
                                best.lt_algo = lt_algos[li];
                                best_lt_idx = li;
                            }
                        }
                    }
                    if (parent_.cublas_ready_) {
                        const int f16_q_algos[] = {CUBLAS_GEMM_DEFAULT_TENSOR_OP, 100, 102, 107, 110};
                        for (int algo : f16_q_algos) {
                            double us = measure_gpu_us_locked([&]() {
                                return launch_dequant_f16_cublas(dX, W, dY, seq_len, algo, true, skip_bias);
                            }, 1, 3);
                            if (race.leads(us, encode_gemm(GemmPlan::DequantF16CuBlas16F, algo))) {
                                best_us = us;
                                best.mode = GemmPlan::DequantF16CuBlas16F;
                                best.cublas_algo = algo;
                                best_lt_idx = -1;
                            }
                        }
                    }
                }
                // 3) Dequant -> BF16 cuBLASLt/cuBLAS COMPUTE_32F (always safe; wins on A100/H100!)
                if (!imma_only && parent_.cublaslt_ready_) {
                    const std::size_t max_chunk = std::min<std::size_t>(W.N, std::max<std::size_t>(2048u, (128ULL * 1024ULL * 1024ULL) / (W.K * sizeof(bf16))));
                    if (W.packed || max_chunk == W.N) {
                        auto lt_algos = parent_.query_cublaslt_bf16_algos(seq_len, W.N, W.N, W.K, cuda_tuning::lt_limit(false));
                        for (int li = 0; li < static_cast<int>(lt_algos.size()); ++li) {
                            double us = measure_gpu_us_locked([&]() {
                                return launch_dequant_cublas(dX, W, dY, seq_len, CUBLAS_GEMM_DEFAULT_TENSOR_OP, skip_bias, &lt_algos[li]);
                            }, 1, 3);
                            if (race.leads(us, (GemmPlan::DequantCuBlasLt << 8) | li)) {
                                best_us = us;
                                best.mode = GemmPlan::DequantCuBlasLt;
                                best.lt_algo = lt_algos[li];
                                best_lt_idx = li;
                            }
                        }
                    }
                }
                if (!imma_only && parent_.cublas_ready_) {
                    for (int algo : cuda_tuning::algorithms(false)) {
                        double us = measure_gpu_us_locked([&]() {
                            return launch_dequant_cublas(dX, W, dY, seq_len, algo, skip_bias);
                        }, 1, 3);
                        if (race.leads(us, (GemmPlan::DequantCuBlas << 8) | algo)) {
                            best_us = us;
                            best.mode = GemmPlan::DequantCuBlas;
                            best.cublas_algo = algo;
                            best_lt_idx = -1;
                        }
                    }
                }
                if (!W.aligned_repack && !W.packed && seq_len <= 128 && parent_.cc_major_ >= 8) {
                    CUfunction tcfn = nullptr;
                    if (W.fmt == WeightFormat::GGUF_Q4_K && (W.K % 256) == 0) tcfn = parent_.f_tc_q4_k_;
                    else if (W.fmt == WeightFormat::GGUF_Q4_0) tcfn = parent_.f_tc_q4_;
                    else if (W.fmt == WeightFormat::GGUF_Q8_0) tcfn = parent_.f_tc_q8_;
                    if (tcfn) {
                        double us = measure_gpu_us_locked([&]() {
                            unsigned int uM = static_cast<unsigned int>(seq_len), uN = static_cast<unsigned int>(W.N);
                            unsigned int uK = static_cast<unsigned int>(W.K), uRb = 0u; int hb = eff_bias ? 1 : 0;
                            CUdeviceptr dW = W.dW, dB = W.dB;
                            void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uRb, &hb};
                            return parent_.cuLaunchKernel_(tcfn, (uN + 63u) / 64u, (uM + 63u) / 64u, 1,
                                128, 1, 1, 0, parent_.stream_, args, nullptr) == CUDA_SUCCESS;
                        }, 1, 3);
                        if (race.leads(us, encode_gemm(GemmPlan::TcMma, CUBLAS_GEMM_DEFAULT_TENSOR_OP))) { best_us = us; best.mode = GemmPlan::TcMma; best.cublas_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP; best_lt_idx = -1; }
                    }
                }
            }
            if (best.mode != GemmPlan::Default) {
                int choice = encode_gemm(best.mode, best_lt_idx >= 0 ? best_lt_idx : best.cublas_algo);
                // The fastest few run again, in turns, and the sum counts: the best time of each would favour kernels that need a clock
                // the GPU cannot hold
                if (const std::vector<int> last = race.finalists(4, 1.15); last.size() > 1) {
                    std::vector<double> total(last.size(), 0.0);
                    for (int round = 0; round < 4; ++round)
                        for (std::size_t i = 0; i < last.size(); ++i) {
                            const GemmPlan plan = plan_of(last[i]);
                            if (plan.mode == GemmPlan::Default) { total[i] = 1e12; continue; }
                            gemm_cache_[key] = plan;
                            total[i] += measure_gpu_us_locked([&]() { return enqueue_linear(dX, W, dY, seq_len, imma_preq, skip_bias); }, 1, 3);
                        }
                    cuda_tuning::KernelRace final_race{search_->incumbent(id)};
                    for (std::size_t i = 0; i < last.size(); ++i)
                        if (final_race.leads(total[i], last[i])) {
                            choice  = last[i];
                            best    = plan_of(choice);
                            best_us = total[i] / 4;
                            const auto m = best.mode;
                            const bool lt = m == GemmPlan::CuBlasLtDirect || m == GemmPlan::DequantCuBlasLt || m == GemmPlan::F16CuBlasLt16F ||
                                            m == GemmPlan::F16CuBlasLt32F || m == GemmPlan::DequantF16CuBlasLt16F;
                            best_lt_idx = lt ? choice & 255 : -1;
                        }
                }
                gemm_cache_[key] = best;
                search_->choices[id] = choice;
                if (verbose) {
                    const char* mname = "tc_mma";
                    switch (best.mode) {
                        case GemmPlan::CuBlasLtDirect:        mname = "cublasLt_bf16"; break;
                        case GemmPlan::CuBlasDirect:          mname = "cublas_bf16"; break;
                        case GemmPlan::DequantCuBlasLt:       mname = "dq_bf16+cublasLt"; break;
                        case GemmPlan::DequantCuBlas:         mname = "dq_bf16+cublas"; break;
                        case GemmPlan::F16CuBlasLt16F:        mname = "native_f16_lt_16f"; break;
                        case GemmPlan::F16CuBlasLt32F:        mname = "native_f16_lt_32f"; break;
                        case GemmPlan::F16CuBlas16F:          mname = "native_f16_16f"; break;
                        case GemmPlan::F16CuBlas32F:          mname = "native_f16_32f"; break;
                        case GemmPlan::DequantF16CuBlasLt16F: mname = "dq_f16+lt_16f"; break;
                        case GemmPlan::DequantF16CuBlas16F:   mname = "dq_f16+cb_16f"; break;
                        case GemmPlan::Imma32x64:             mname = "imma_32x64_s3"; break;
                        case GemmPlan::Imma64x64:             mname = "imma_64x64_s3"; break;
                        case GemmPlan::Imma64x128:            mname = "imma_64x128_s3"; break;
                        case GemmPlan::Imma128x64:            mname = "imma_128x64_s3"; break;
                        case GemmPlan::Imma64x128_8w:         mname = "imma_64x128_8w"; break;
                        case GemmPlan::Imma128x128_8w:        mname = "imma_128x128_8w"; break;
                        case GemmPlan::FewRows1:              mname = "few_rows1"; break;
                        case GemmPlan::FewRows2:              mname = "few_rows2"; break;
                        case GemmPlan::FewRows4:              mname = "few_rows4"; break;
                        case GemmPlan::Tiles1:                mname = "tiles1"; break;
                        case GemmPlan::Tiles2:                mname = "tiles2"; break;
                        case GemmPlan::Tiles4:                mname = "tiles4"; break;
                        default: break;
                    }
                    int id = (best_lt_idx >= 0) ? best_lt_idx : best.cublas_algo;
                    std::fprintf(stderr, "[DREX CUDA Tune] M=%zu %-8s (%zux%zu fmt=%d) -> %s(id=%d) (%.1f us)\n",
                                 seq_len, tag, W.N, W.K, static_cast<int>(W.fmt), mname, id, best_us);
                }
            }
        };

        if (head) {
            tune_gemm_shape(lm_head_, d_normed_, d_logits_, "lm_head");
            if (!search_->interrupted) tuned.insert(mb);
            return;
        }
        const auto& l0 = layers_[0];
        if (l0.has_fused_qkv) tune_gemm_shape(l0.w_qkv, d_normed_, d_qkv_, "qkv", !any_large_qkv_bias_, false, any_large_qkv_bias_);
        else {
            tune_gemm_shape(l0.wq, d_normed_, d_q_, "wq");
            tune_gemm_shape(l0.wk, d_normed_, d_k_, "wk");
            tune_gemm_shape(l0.wv, d_normed_, d_v_, "wv");
        }
        tune_gemm_shape(l0.wo, d_attn_out_, d_delta_, "wo");
        if (l0.has_fused_gu) tune_gemm_shape(l0.w_gu, d_normed_, d_gu_, "gate_up");
        else {
            tune_gemm_shape(l0.w_gate, d_normed_, d_gate_, "w_gate");
            tune_gemm_shape(l0.w_up,   d_normed_, d_up_,   "w_up");
        }
        const bool can_glu_preq = (l0.has_fused_gu && (I_ % 32) == 0 && parent_.f_glu_quant_q8a_ != nullptr);
        tune_gemm_shape(l0.w_down, d_gate_, d_delta_, "w_down", false, can_glu_preq);
        for (std::size_t li = 1; li < layers_.size(); ++li) {
            const auto& lay = layers_[li];
            if (!lay.has_fused_qkv) {
                tune_gemm_shape(lay.wq, d_normed_, d_q_, "wq");
                tune_gemm_shape(lay.wk, d_normed_, d_k_, "wk");
                tune_gemm_shape(lay.wv, d_normed_, d_v_, "wv");
            }
            tune_gemm_shape(lay.wo, d_attn_out_, d_delta_, "wo");
            tune_gemm_shape(lay.w_down, d_gate_, d_delta_, "w_down", false, lay.has_fused_gu && (I_ % 32) == 0 && parent_.f_glu_quant_q8a_ != nullptr);
        }
        if (!search_->interrupted) tuned.insert(mb);
    }

    bool enqueue_linear(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                        std::size_t M, bool x_is_prequantized, bool skip_bias = false) noexcept
    {
        // Fast path 1: M == 1 dynamically autotuned high-bandwidth GEMV
        if (M == 1 && !skip_bias) {
            auto it = gemv_cache_.find(std::make_tuple(static_cast<int>(W.fmt), W.N, W.K));
            GemvKind k = (it != gemv_cache_.end()) ? it->second : GemvKind::Vec4R1;
            if (launch_gemv_variant(dX, W, dY, k, x_is_prequantized)) return true;
        }

        // Fast path 2: M > 1 dynamically autotuned GEMM (cuBLASLt / cuBLAS / dequant+cuBLASLt / TC MMA)
        if (M > 1) {
            const std::size_t mb = m_bucket_of(M);
            const bool eff_bias = W.has_bias && !skip_bias;
            auto it = gemm_cache_.find(gemm_key(W, mb));
            if (it != gemm_cache_.end()) {
                const GemmPlan& plan = it->second;
                if (plan.mode == GemmPlan::CuBlasLtDirect && W.fmt == WeightFormat::BF16) {
                    if (parent_.run_cublaslt_bf16_gemm(dX, W.dW, W.dB, dY, M, W.N, W.N, W.K, 0, eff_bias, plan.lt_algo))
                        return true;
                } else if (plan.mode == GemmPlan::CuBlasDirect && W.fmt == WeightFormat::BF16) {
                    if (parent_.run_cublas_bf16_gemm(dX, W.dW, W.dB, dY, M, W.N, W.N, W.K, 0, eff_bias, plan.cublas_algo))
                        return true;
                } else if (plan.mode == GemmPlan::F16CuBlasLt16F || plan.mode == GemmPlan::F16CuBlasLt32F) {
                    if (launch_f16_native_cublas(dX, W, dY, M, CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                                                 plan.mode == GemmPlan::F16CuBlasLt16F, skip_bias, &plan.lt_algo))
                        return true;
                } else if (plan.mode == GemmPlan::F16CuBlas16F || plan.mode == GemmPlan::F16CuBlas32F) {
                    if (launch_f16_native_cublas(dX, W, dY, M, plan.cublas_algo,
                                                 plan.mode == GemmPlan::F16CuBlas16F, skip_bias))
                        return true;
                } else if (plan.mode == GemmPlan::DequantF16CuBlasLt16F) {
                    if (launch_dequant_f16_cublas(dX, W, dY, M, CUBLAS_GEMM_DEFAULT_TENSOR_OP, true, skip_bias, &plan.lt_algo))
                        return true;
                } else if (plan.mode == GemmPlan::DequantF16CuBlas16F) {
                    if (launch_dequant_f16_cublas(dX, W, dY, M, plan.cublas_algo, true, skip_bias))
                        return true;
                } else if (is_few_rows_mode(plan.mode)) {
                    if (launch_few_rows(dX, W, dY, M, plan.mode, skip_bias, x_is_prequantized))
                        return true;
                } else if (is_imma_mode(plan.mode)) {
                    if (launch_imma_gemm(dX, W, dY, M, plan.mode, skip_bias, x_is_prequantized))
                        return true;
                } else if (plan.mode == GemmPlan::DequantCuBlasLt) {
                    if (launch_dequant_cublas(dX, W, dY, M, CUBLAS_GEMM_DEFAULT_TENSOR_OP, skip_bias, &plan.lt_algo))
                        return true;
                } else if (plan.mode == GemmPlan::DequantCuBlas) {
                    if (launch_dequant_cublas(dX, W, dY, M, plan.cublas_algo, skip_bias))
                        return true;
                }
            }
            if (W.aligned_repack || W.packed) {
                return launch_dequant_cublas(dX, W, dY, M, CUBLAS_GEMM_DEFAULT_TENSOR_OP, skip_bias);
            }
        }

        // Fast path 3: aligned repacked weight fallback (e.g. M == 1 untuned or M > 1)
        if (W.aligned_repack) {
            if (M == 1 && !skip_bias && launch_gemv_variant(dX, W, dY, GemvKind::Vec4R1, x_is_prequantized)) return true;
            return launch_dequant_cublas(dX, W, dY, M, CUBLAS_GEMM_DEFAULT_TENSOR_OP, skip_bias);
        }

        const bool can_tc   = (M >= 8 && parent_.cc_major_ >= 8 && (W.K % 32) == 0 && parent_.tc_allowed(W.fmt));
        const bool is_dp4a_fmt = (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0 ||
                                  W.fmt == WeightFormat::GGUF_Q5_0 || W.fmt == WeightFormat::GGUF_Q4_K ||
                                  W.fmt == WeightFormat::GGUF_Q5_K || W.fmt == WeightFormat::GGUF_Q6_K);
        const bool can_dp4a = (M <= parent_.dp4a_max_m(W.fmt) && (W.K % 32) == 0 && parent_.f_quant_x_q8_ != nullptr && is_dp4a_fmt);
        bool use_dp4a = false;
        bool use_tc   = false;
        CUfunction fn = nullptr;

        if (W.fmt == WeightFormat::BF16) {
            if (can_tc && parent_.f_tc_bf16_) { fn = parent_.f_tc_bf16_; use_tc = true; }
            else                              { fn = (M >= 8 && parent_.f_bf16_tiled_) ? parent_.f_bf16_tiled_ : parent_.f_bf16_; }
        } else if (W.fmt == WeightFormat::F16) {
            fn = parent_.f_f16_;
        } else if (W.fmt == WeightFormat::FP8_E4M3) {
            fn = parent_.f_fp8_;
        } else if (W.fmt == WeightFormat::INT8_SCALED) {
            fn = parent_.f_int8_;
        } else if (W.fmt == WeightFormat::GGUF_Q8_0) {
            if (can_dp4a && parent_.f_q8_dp4a_) { fn = parent_.f_q8_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q8_) { fn = parent_.f_tc_q8_; use_tc = true; }
            else                                 { fn = parent_.f_q8_; }
        } else if (W.fmt == WeightFormat::GGUF_Q4_0) {
            if (can_dp4a && parent_.f_q4_dp4a_) { fn = parent_.f_q4_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q4_) { fn = parent_.f_tc_q4_; use_tc = true; }
            else                                 { fn = parent_.f_q4_; }
        } else if (W.fmt == WeightFormat::GGUF_Q4_1) {
            fn = parent_.f_q4_1_;
        } else if (W.fmt == WeightFormat::GGUF_Q5_0) {
            if (can_dp4a && parent_.f_q5_0_dp4a_) { fn = parent_.f_q5_0_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q5_0_) { fn = parent_.f_tc_q5_0_; use_tc = true; }
            else                                   { fn = parent_.f_q5_0_; }
        } else if (W.fmt == WeightFormat::GGUF_Q5_1) {
            fn = parent_.f_q5_1_;
        } else if (W.fmt == WeightFormat::GGUF_IQ4_NL) {
            fn = parent_.f_iq4_nl_;
        } else if (W.fmt == WeightFormat::GGUF_Q2_K) {
            fn = parent_.f_q2_k_;
        } else if (W.fmt == WeightFormat::GGUF_Q3_K) {
            fn = parent_.f_q3_k_;
        } else if (W.fmt == WeightFormat::GGUF_Q4_K) {
            if (can_dp4a && parent_.f_q4_k_dp4a_) { fn = parent_.f_q4_k_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q4_k_) { fn = parent_.f_tc_q4_k_; use_tc = true; }
            else                                   { fn = parent_.f_q4_k_; }
        } else if (W.fmt == WeightFormat::GGUF_Q5_K) {
            if (can_dp4a && parent_.f_q5_k_dp4a_) { fn = parent_.f_q5_k_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q5_k_) { fn = parent_.f_tc_q5_k_; use_tc = true; }
            else                                   { fn = parent_.f_q5_k_; }
        } else if (W.fmt == WeightFormat::GGUF_Q6_K) {
            if (can_dp4a && parent_.f_q6_k_dp4a_) { fn = parent_.f_q6_k_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q6_k_) { fn = parent_.f_tc_q6_k_; use_tc = true; }
            else                                   { fn = parent_.f_q6_k_; }
        } else if (W.fmt == WeightFormat::GGUF_IQ4_XS) {
            fn = parent_.f_iq4_xs_;
        }
        if (!fn) return false;

        CUdeviceptr dX_arg = dX;
        if (use_dp4a) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, M, W.K)) return false;
            dX_arg = d_x_q8_;
        }

        return parent_.dispatch_gemm_locked(dX_arg, W.fmt, W.dW, W.dB, dY,
                                            M, W.N, W.K, 0, W.has_bias && !skip_bias, fn, use_tc, use_dp4a, W.tensor_scale);
    }

    bool enqueue_layers_only(std::size_t total_tok, std::size_t B, bool fuse_tail_final_norm,
                             std::size_t num_splits = 1u, bool use_paged = false,
                             std::size_t max_blocks_per_seq = 0) noexcept {
        half_used_ = false;
        const std::size_t L = layers_.size();
        unsigned int uM     = static_cast<unsigned int>(total_tok);
        unsigned int uD     = static_cast<unsigned int>(H_);
        unsigned int uB     = static_cast<unsigned int>(B);
        unsigned int u_nh   = static_cast<unsigned int>(num_heads_);
        unsigned int u_nk   = static_cast<unsigned int>(num_kv_heads_);
        unsigned int u_hd   = static_cast<unsigned int>(head_dim_);
        unsigned int u_rd   = static_cast<unsigned int>(rotary_dim_);
        unsigned int u_ms   = static_cast<unsigned int>(max_seq_);
        unsigned int u_nl   = static_cast<unsigned int>(L);
        float attn_scale    = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        const bool preq_h   = (total_tok <= 4 && (H_ % 32) == 0 && parent_.f_quant_x_q8_ != nullptr);
        const bool single_rows = total_tok <= 4 || row_attention_; // no tile of queries to share the keys with
        const bool f32_res = use_f32_residual_ && d_hidden_f32_ != 0;
        const bool use_vec4_norm = ((H_ % 8) == 0 && parent_.f_rmsnorm_v4_ != nullptr && parent_.f_fused_rn_v4_ != nullptr);
        CUfunction fn_rmsnorm  = f32_res ? parent_.f_rmsnorm_f32_v4_ : (use_vec4_norm ? parent_.f_rmsnorm_v4_ : parent_.f_rmsnorm_);
        CUfunction fn_fused_rn = f32_res ? parent_.f_fused_rn_f32_v4_ : (use_vec4_norm ? parent_.f_fused_rn_v4_ : parent_.f_fused_res_norm_);
        CUfunction fn_fused_nrn = f32_res ? parent_.f_fused_nrn_f32_v4_ : parent_.f_fused_nrn_v4_;
        CUdeviceptr d_res_buf = f32_res ? d_hidden_f32_ : d_hidden_;

        if (f32_res && !hidden_f32_ready_) {
            unsigned int n_tot = static_cast<unsigned int>(total_tok * H_);
            void* cargs[] = {&d_hidden_, &d_hidden_f32_, &n_tot};
            if (parent_.cuLaunchKernel_(parent_.f_bf16_to_f32_v4_, ((n_tot + 7u) / 8u + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, cargs, nullptr) != CUDA_SUCCESS) return false;
        }
        hidden_f32_ready_ = false;

        {
            CUdeviceptr gn = layers_[0].d_in_norm;
            float eps      = layers_[0].norm_eps;
            int zc         = layers_[0].zero_centered;
            void* nargs[]  = {&d_res_buf, &gn, &d_normed_, &uM, &uD, &eps, &zc};
            if (parent_.cuLaunchKernel_(fn_rmsnorm, uM, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
        }

        for (std::size_t l = 0; l < L; ++l) {
            const auto& lay = layers_[l];
            const int kv_mode = static_cast<int>(kv_dtype_);
            const bool local = lay.sliding_window && d_cos_local_ && d_sin_local_;
            CUdeviceptr cos_table = local ? d_cos_local_ : d_cos_tbl_;
            CUdeviceptr sin_table = local ? d_sin_local_ : d_sin_tbl_;
            const bool use_packed_qkv = lay.has_fused_qkv && !use_paged && kv_mode == 0 && parent_.f_rope_kv_packed_ != nullptr;

            if (use_packed_qkv) {
                // Single fused QKV GEMM/GEMV -> packed d_qkv_ -> single fused Bias+Unpack+RoPE+KV scatter!
                // On M > 1, fuse QKV bias directly into drex_rope_kv_scatter_packed_qkv to save an entire kernel + 33MB R/W!
                const bool fuse_qkv_bias = (total_tok > 1 && lay.w_qkv.has_bias && lay.w_qkv.dB != 0 && !any_large_qkv_bias_);
                if (!enqueue_linear(d_normed_, lay.w_qkv, d_qkv_, total_tok, false, fuse_qkv_bias)) return false;
                unsigned int u_li = static_cast<unsigned int>(l);
                CUdeviceptr qn = lay.d_q_norm, kn = lay.d_k_norm;
                CUdeviceptr qb = fuse_qkv_bias ? lay.w_qkv.dB : d_dummy_buf_;
                float eps = lay.norm_eps;
                int zc = lay.zero_centered, hqn = lay.has_qn, hkn = lay.has_kn, hb = fuse_qkv_bias ? 1 : 0;
                if (!hqn && !hkn && !rope_interleaved_ && u_rd == u_hd && (u_hd & 15u) == 0u && u_hd <= 256u &&
                    parent_.f_rope_kv_packed_fast_) {
                    void* fargs[] = {&d_qkv_, &qb, &d_q_, &d_kv_k_, &d_kv_v_, &cos_table, &sin_table,
                                     &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &uB, &uM, &u_nh, &u_nk, &u_hd,
                                     &u_ms, &u_li, &u_nl, &hb};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_packed_fast_, uM, 1, 1, 128, 1, 1, 0,
                                                parent_.stream_, fargs, nullptr) != CUDA_SUCCESS) return false;
                } else if (!hb && !rope_interleaved_ && u_rd == u_hd && (u_hd & 15u) == 0u && u_hd <= 256u &&
                           parent_.f_rope_kv_packed_qknorm_) {
                    void* qkargs[] = {&d_qkv_, &qn, &kn, &d_q_, &d_kv_k_, &d_kv_v_, &cos_table, &sin_table,
                                      &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &uB, &uM, &u_nh, &u_nk, &u_hd,
                                      &u_ms, &u_li, &u_nl, &eps, &zc, &hqn, &hkn};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_packed_qknorm_, uM, 1, 1, 128, 1, 1, 0,
                                                parent_.stream_, qkargs, nullptr) != CUDA_SUCCESS) return false;
                } else {
                    void* rargs[] = {&d_qkv_, &qb, &d_q_, &d_kv_k_, &d_kv_v_, &qn, &kn, &cos_table, &sin_table,
                                     &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &uB, &uM, &u_nh, &u_nk, &u_hd,
                                     &u_rd, &u_ms, &u_li, &u_nl, &eps, &zc, &hqn, &hkn, &rope_interleaved_, &hb};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_packed_, u_nh, uM, 1, 64, 1, 1, 0,
                                                parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                }
            } else {
                if (preq_h && (lay.wq.fmt != WeightFormat::BF16 || lay.wk.fmt != WeightFormat::BF16 || lay.wv.fmt != WeightFormat::BF16)) {
                    if (!enqueue_quant_x(d_normed_, total_tok, H_)) return false;
                }
                CUdeviceptr dQ_target = lay.has_output_gate ? d_q_raw_ : d_q_;
                if (!enqueue_linear(d_normed_, lay.wq, dQ_target, total_tok, preq_h) ||
                    !enqueue_linear(d_normed_, lay.wk, d_k_,      total_tok, preq_h) ||
                    !enqueue_linear(d_normed_, lay.wv, d_v_,      total_tok, preq_h)) {
                    return false;
                }
                if (lay.has_output_gate) {
                    if (!parent_.f_split_q_gate_) return false;
                    unsigned int tot_q = uM * u_nh * u_hd;
                    void* spargs[] = {&d_q_raw_, &d_q_, &d_attn_gate_, &uM, &u_nh, &u_hd};
                    if (parent_.cuLaunchKernel_(parent_.f_split_q_gate_, (tot_q + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                                parent_.stream_, spargs, nullptr) != CUDA_SUCCESS) return false;
                }

                unsigned int u_li = static_cast<unsigned int>(l);
                CUdeviceptr qn = lay.d_q_norm, kn = lay.d_k_norm;
                float eps = lay.norm_eps;
                int zc = lay.zero_centered, hqn = lay.has_qn, hkn = lay.has_kn;
                if (use_paged) {
                    unsigned int u_mb = static_cast<unsigned int>(max_blocks_per_seq);
                    unsigned int u_bs = static_cast<unsigned int>(paged_block_size_);
                    void* rargs[] = {&d_q_, &d_k_, &d_v_, &d_paged_k_pool_, &d_paged_v_pool_, &qn, &kn,
                                     &cos_table, &sin_table, &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &d_block_tables_,
                                     &uB, &uM, &u_nh, &u_nk, &u_hd, &u_rd, &u_mb, &u_bs,
                                     &u_li, &u_nl, &eps, &zc, &hqn, &hkn, &rope_interleaved_};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_paged_, u_nh, uM, 1, 64, 1, 1, 0,
                                                parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                } else if (kv_mode != 0 && parent_.f_rope_kv_qkv_) {
                    int m_kv = kv_mode;
                    void* rargs[] = {&d_q_, &d_k_, &d_v_, &d_kv_k_, &d_kv_v_, &d_kv_k_scales_, &d_kv_v_scales_,
                                     &qn, &kn, &cos_table, &sin_table, &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                                     &uB, &uM, &u_nh, &u_nk, &u_hd, &u_rd, &u_ms, &u_li, &u_nl,
                                     &eps, &zc, &hqn, &hkn, &m_kv, &rope_interleaved_};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_qkv_, u_nh, uM, 1, 64, 1, 1, 0,
                                                parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                } else {
                    void* rargs[] = {&d_q_, &d_k_, &d_v_, &d_kv_k_, &d_kv_v_, &qn, &kn, &cos_table, &sin_table,
                                     &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &uB, &uM, &u_nh, &u_nk, &u_hd,
                                     &u_rd, &u_ms, &u_li, &u_nl, &eps, &zc, &hqn, &hkn, &rope_interleaved_};
                    if (parent_.cuLaunchKernel_(parent_.f_rope_kv_, u_nh, uM, 1, 64, 1, 1, 0,
                                                parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                }
            }

            {
                unsigned int u_li = static_cast<unsigned int>(l);
                const int eff_kv_mode = use_paged ? 0 : static_cast<int>(kv_dtype_);
                const float eff_scale = (lay.attn_scale_over > 0.0f) ? lay.attn_scale_over : attn_scale;
                bool attn_done = false;

                // Fast path A: Ampere Tensor Core FlashAttention-2 Prefill (dynamically selected tile)
                if (!use_paged && eff_kv_mode == 0 && !single_rows && parent_.cc_major_ >= 8 &&
                    (head_dim_ == 256 || head_dim_ == 128 || head_dim_ == 64)) {
                    Fa2Kind fk = (head_dim_ == 256) ? Fa2Kind::TcD256_32x32
                               : (head_dim_ == 64)  ? Fa2Kind::TcD64_64x64 : Fa2Kind::TcD128_64x32;
                    auto it = fa2_cache_.find(m_bucket_of(total_tok));
                    if (it != fa2_cache_.end()) fk = it->second;
                    attn_done = launch_fa2_variant(fk, total_tok, B, u_li, eff_scale, lay.sliding_window, lay.attn_softcap);
                }

                if (!attn_done && !use_paged && !eff_kv_mode && B == 1 && !single_rows && head_dim_ <= 256) {
                    if (head_dim_ == 64 || head_dim_ == 128)
                        attn_done = launch_fa2_variant(head_dim_ == 64 ? Fa2Kind::TcD64_64x64 : Fa2Kind::TcD128_64x32,
                                                       total_tok, B, u_li, eff_scale, lay.sliding_window, lay.attn_softcap);
                    if (!attn_done) attn_done = launch_fa2_variant(Fa2Kind::Warp, total_tok, B, u_li,
                                                                   eff_scale, lay.sliding_window, lay.attn_softcap);
                }

                // Fast path B: GQA-grouped Vectorized Split-KV FlashDecoding for decode
                if (!attn_done && !use_paged && eff_kv_mode == 0 && single_rows &&
                    (head_dim_ == 256 || head_dim_ == 128 || head_dim_ == 64)) {
                    attn_done = launch_flash_decode_gqa(total_tok, B, num_splits, u_li, eff_scale, lay.sliding_window, lay.attn_softcap);
                }

                if (!attn_done) {
                    const bool need_split_kernel = use_paged || eff_kv_mode != 0 || num_splits > 1u ||
                                                   lay.sliding_window > 0u || lay.attn_softcap > 0.0f ||
                                                   lay.attn_scale_over > 0.0f;
                    if (need_split_kernel && parent_.f_flash_split_kv_ && parent_.f_flash_reduce_) {
                        unsigned int u_sp = static_cast<unsigned int>(std::max<std::size_t>(1, num_splits));
                        unsigned int u_ms_or_bs = static_cast<unsigned int>(use_paged ? paged_block_size_ : max_seq_);
                        unsigned int u_mb = static_cast<unsigned int>(use_paged ? max_blocks_per_seq : 0u);
                        int m_kv = eff_kv_mode;
                        int ip = use_paged ? 1 : 0;
                        unsigned int u_sw = lay.sliding_window;
                        float f_sc = lay.attn_softcap;
                        float f_eff = eff_scale;
                        CUdeviceptr kp = use_paged ? d_paged_k_pool_ : d_kv_k_;
                        CUdeviceptr vp = use_paged ? d_paged_v_pool_ : d_kv_v_;
                        CUdeviceptr ks = (eff_kv_mode == 0) ? d_dummy_buf_ : d_kv_k_scales_;
                        CUdeviceptr vs = (eff_kv_mode == 0) ? d_dummy_buf_ : d_kv_v_scales_;
                        CUdeviceptr bt = use_paged ? d_block_tables_ : d_dummy_buf_;
                        void* sargs[] = {&d_q_, &kp, &vp, &ks, &vs, &bt,
                                         &d_split_o_, &d_split_m_, &d_split_l_,
                                         &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                                         &uB, &uM, &u_nh, &u_nk, &u_hd, &u_ms_or_bs, &u_mb,
                                         &u_li, &u_nl, &u_sp, &f_eff, &m_kv, &ip, &u_sw, &f_sc};
                        if (parent_.cuLaunchKernel_(parent_.f_flash_split_kv_, u_nh, uM, u_sp, 64, 1, 1, 0,
                                                    parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
                        void* rargs2[] = {&d_split_o_, &d_split_m_, &d_split_l_, &d_attn_out_, &uM, &u_nh, &u_hd, &u_sp};
                        if (parent_.cuLaunchKernel_(parent_.f_flash_reduce_, u_nh, uM, 1, 64, 1, 1, 0,
                                                    parent_.stream_, rargs2, nullptr) != CUDA_SUCCESS) return false;
                    } else {
                        void* aargs[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_, &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                                         &uB, &uM, &u_nh, &u_nk, &u_hd, &u_ms, &u_li, &u_nl, &attn_scale};
                        if (parent_.cuLaunchKernel_(parent_.f_flash_gqa_res_, u_nh, uM, 1, 64, 1, 1, 0,
                                                    parent_.stream_, aargs, nullptr) != CUDA_SUCCESS) return false;
                    }
                }
            }

            if (lay.has_output_gate) {
                if (!parent_.f_apply_attn_gate_) return false;
                unsigned int tot_a = uM * u_nh * u_hd;
                void* gargs[] = {&d_attn_out_, &d_attn_gate_, &tot_a};
                if (parent_.cuLaunchKernel_(parent_.f_apply_attn_gate_, (tot_a + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, gargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (!enqueue_linear(d_attn_out_, lay.wo, d_delta_, total_tok, false)) return false;

            if (lay.has_4norm) {
                CUdeviceptr pn = lay.d_post_norm;
                CUdeviceptr pfn = lay.d_pre_ffn_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                if ((H_ % 8) == 0 && fn_fused_nrn) {
                    void* nrnargs[] = {&d_res_buf, &d_delta_, &pn, &pfn, &d_normed_, &uM, &uD, &eps, &zc};
                    if (parent_.cuLaunchKernel_(fn_fused_nrn, uM, 1, 1, 256, 1, 1, 0,
                                                parent_.stream_, nrnargs, nullptr) != CUDA_SUCCESS) return false;
                } else {
                    if (!parent_.f_rmsnorm_inplace_) return false;
                    void* rniargs[] = {&d_delta_, &pn, &uM, &uD, &eps, &zc};
                    if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_inplace_, uM, 1, 1, 256, 1, 1, 0,
                                                parent_.stream_, rniargs, nullptr) != CUDA_SUCCESS) return false;
                    void* fnargs[] = {&d_res_buf, &d_delta_, &pfn, &d_normed_, &uM, &uD, &eps, &zc};
                    if (parent_.cuLaunchKernel_(fn_fused_rn, uM, 1, 1, 256, 1, 1, 0,
                                                parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
                }
            } else {
                CUdeviceptr pn = lay.d_post_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                void* fnargs[] = {&d_res_buf, &d_delta_, &pn, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(fn_fused_rn, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            }

            // Fused Gate+Up+Act (SwiGLU / GeGLU) path
            bool gu_done = false;
            if (total_tok == 1 && decode_use_fused_gu_ &&
                lay.w_gate.fmt == lay.w_up.fmt && lay.w_gate.tensor_scale == 1.0f &&
                lay.w_up.tensor_scale == 1.0f && (H_ % 32) == 0) {
                unsigned int uI = static_cast<unsigned int>(I_), uK = static_cast<unsigned int>(H_);
                int ug = lay.use_geglu ? 1 : 0;
                if (!lay.use_geglu && lay.w_gate.fmt == WeightFormat::BF16 && parent_.f_fused_gu_bf16_v4_) {
                    CUdeviceptr wg = lay.w_gate.dW, wu = lay.w_up.dW;
                    void* args[] = {&d_normed_, &wg, &wu, &d_gate_, &uI, &uK};
                    gu_done = (parent_.cuLaunchKernel_(parent_.f_fused_gu_bf16_v4_, (uI + 3u) / 4u, 1, 1, 128, 1, 1, 0,
                                                       parent_.stream_, args, nullptr) == CUDA_SUCCESS);
                } else if (lay.w_gate.fmt == WeightFormat::F16 && parent_.f_fused_gu_act_f16_) {
                    CUdeviceptr wg = lay.w_gate.dW, wu = lay.w_up.dW;
                    void* args[] = {&d_normed_, &wg, &wu, &d_gate_, &uI, &uK, &ug};
                    gu_done = (parent_.cuLaunchKernel_(parent_.f_fused_gu_act_f16_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0,
                                                       parent_.stream_, args, nullptr) == CUDA_SUCCESS);
                } else if (lay.w_gate.fmt == WeightFormat::GGUF_Q8_0 && lay.w_gate.aligned_repack && parent_.f_fused_gu_act_q8a_) {
                    if (!enqueue_quant_x(d_normed_, 1, H_)) return false;
                    CUdeviceptr wgq = lay.w_gate.dW_qs, wgs = lay.w_gate.dW_sc, wuq = lay.w_up.dW_qs, wus = lay.w_up.dW_sc;
                    void* args[] = {&d_x_q8_, &wgq, &wgs, &wuq, &wus, &d_gate_, &uI, &uK, &ug};
                    gu_done = (parent_.cuLaunchKernel_(parent_.f_fused_gu_act_q8a_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0,
                                                       parent_.stream_, args, nullptr) == CUDA_SUCCESS);
                } else if (lay.w_gate.fmt == WeightFormat::GGUF_Q4_0 && lay.w_gate.aligned_repack && parent_.f_fused_gu_act_q4a_) {
                    if (!enqueue_quant_x(d_normed_, 1, H_)) return false;
                    CUdeviceptr wgq = lay.w_gate.dW_qs, wgs = lay.w_gate.dW_sc, wuq = lay.w_up.dW_qs, wus = lay.w_up.dW_sc;
                    void* args[] = {&d_x_q8_, &wgq, &wgs, &wuq, &wus, &d_gate_, &uI, &uK, &ug};
                    gu_done = (parent_.cuLaunchKernel_(parent_.f_fused_gu_act_q4a_, (uI + 7u) / 8u, 1, 1, 256, 1, 1, 0,
                                                       parent_.stream_, args, nullptr) == CUDA_SUCCESS);
                } else if (!lay.use_geglu && lay.w_gate.fmt == WeightFormat::GGUF_Q4_K && (H_ % 256) == 0 && parent_.f_fused_gu_q4k_v4_) {
                    if (!enqueue_quant_x(d_normed_, 1, H_)) return false;
                    CUdeviceptr wg = lay.w_gate.dW, wu = lay.w_up.dW;
                    void* args[] = {&d_x_q8_, &wg, &wu, &d_gate_, &uI, &uK};
                    gu_done = (parent_.cuLaunchKernel_(parent_.f_fused_gu_q4k_v4_, (uI + 3u) / 4u, 1, 1, 128, 1, 1, 0,
                                                       parent_.stream_, args, nullptr) == CUDA_SUCCESS);
                }
            }
            bool w_down_preq_imma = false;
            if (!gu_done && lay.has_fused_gu && (I_ % 8) == 0 && parent_.f_swiglu_packed_v4_) {
                if (!enqueue_linear(d_normed_, lay.w_gu, d_gu_, total_tok, false)) return false;
                unsigned int uI = static_cast<unsigned int>(I_);
                int ug = lay.use_geglu ? 1 : 0;
                if (total_tok > 1 && (I_ % 32) == 0 && parent_.f_glu_quant_q8a_ && lay.w_down.aligned_repack &&
                    (lay.w_down.fmt == WeightFormat::GGUF_Q8_0 || lay.w_down.fmt == WeightFormat::GGUF_Q4_0)) {
                    auto wd_it = gemm_cache_.find(gemm_key(lay.w_down, m_bucket_of(total_tok)));
                    if (wd_it != gemm_cache_.end() && takes_quantized_x(wd_it->second.mode, lay.w_down.fmt)) {
                        if (!enqueue_quant_rows(d_gu_, total_tok, I_, lay.w_down.fmt, wd_it->second.mode, 1 + ug)) return false;
                        w_down_preq_imma = true;
                        gu_done = true;
                    }
                }
                if (!gu_done) {
                    void* sargs[] = {&d_gu_, &d_gate_, &uM, &uI, &ug};
                    if (parent_.cuLaunchKernel_(parent_.f_swiglu_packed_v4_,
                                                ((uI >> 3) + 255u) / 256u, uM, 1, 256, 1, 1, 0,
                                                parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
                    gu_done = true;
                }
            }
            if (!gu_done) {
                if (preq_h && (lay.w_gate.fmt != WeightFormat::BF16 || lay.w_up.fmt != WeightFormat::BF16)) {
                    if (!enqueue_quant_x(d_normed_, total_tok, H_)) return false;
                }
                if (!enqueue_linear(d_normed_, lay.w_gate, d_gate_, total_tok, preq_h) ||
                    !enqueue_linear(d_normed_, lay.w_up,   d_up_,   total_tok, preq_h)) {
                    return false;
                }
                unsigned int sw_n = static_cast<unsigned int>(total_tok * I_);
                void* sargs[] = {&d_gate_, &d_up_, &sw_n};
                CUfunction act_fn = lay.use_geglu ? parent_.f_geglu_ : parent_.f_swiglu_;
                if (!act_fn ||
                    parent_.cuLaunchKernel_(act_fn, (sw_n + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (!enqueue_linear(d_gate_, lay.w_down, d_delta_, total_tok, w_down_preq_imma)) return false;

            const bool can_fuse_4norm_tail = lay.has_4norm && (H_ % 8) == 0 && fn_fused_nrn != nullptr;
            if (l + 1 < L && can_fuse_4norm_tail &&
                layers_[l + 1].norm_eps == lay.norm_eps && layers_[l + 1].zero_centered == lay.zero_centered) {
                CUdeviceptr pfn2 = lay.d_post_ffn_norm;
                CUdeviceptr nn   = layers_[l + 1].d_in_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                void* nrnargs[] = {&d_res_buf, &d_delta_, &pfn2, &nn, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(fn_fused_nrn, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, nrnargs, nullptr) != CUDA_SUCCESS) return false;
                continue;
            }
            if (l + 1 == L && fuse_tail_final_norm && can_fuse_4norm_tail &&
                final_norm_eps_ == lay.norm_eps && final_norm_zero_centered_ == lay.zero_centered) {
                CUdeviceptr pfn2 = lay.d_post_ffn_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                void* nrnargs[] = {&d_res_buf, &d_delta_, &pfn2, &d_final_norm_, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(fn_fused_nrn, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, nrnargs, nullptr) != CUDA_SUCCESS) return false;
                continue;
            }

            if (lay.has_4norm) {
                if (!parent_.f_rmsnorm_inplace_) return false;
                CUdeviceptr pfn2 = lay.d_post_ffn_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                void* rniargs[] = {&d_delta_, &pfn2, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_inplace_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, rniargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (l + 1 < L) {
                CUdeviceptr nn = layers_[l + 1].d_in_norm;
                float eps      = layers_[l + 1].norm_eps;
                int zc         = layers_[l + 1].zero_centered;
                void* fnargs[] = {&d_res_buf, &d_delta_, &nn, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(fn_fused_rn, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            } else if (fuse_tail_final_norm) {
                void* fnargs[] = {&d_res_buf, &d_delta_, &d_final_norm_, &d_normed_,
                                  &uM, &uD, &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(fn_fused_rn, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            } else if (f32_res) {
                unsigned int res_n = static_cast<unsigned int>(total_tok * H_);
                void* rargs[] = {&d_hidden_f32_, &d_delta_, &res_n};
                if (parent_.cuLaunchKernel_(parent_.f_res_add_f32_bf16_, ((res_n + 7u) / 8u + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
            } else {
                unsigned int res_n = static_cast<unsigned int>(total_tok * H_);
                void* rargs[] = {&d_hidden_, &d_delta_, &res_n};
                if (parent_.cuLaunchKernel_(parent_.f_res_add_, (res_n + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
            }
        }
        if (!half_used_) return true;
        return fuse_tail_final_norm ? enqueue_all_finite(d_normed_, total_tok, false) : enqueue_all_finite(d_res_buf, total_tok, f32_res);
    }

    // `outputs` rows, listed in d_last_idx_, go through the final norm; as many as there are tokens = all of them
    bool enqueue_layers_and_final_norm(std::size_t total_tok, std::size_t B, std::size_t num_splits, std::size_t outputs) noexcept {
        const bool fused_tail = (total_tok == outputs);
        if (!enqueue_layers_only(total_tok, B, fused_tail, num_splits)) return false;
        if (!fused_tail) {
            unsigned int uB = static_cast<unsigned int>(outputs);
            unsigned int uH = static_cast<unsigned int>(H_);
            if (use_f32_residual_ && d_hidden_f32_) {
                void* gnargs[] = {&d_hidden_f32_, &d_last_idx_, &d_final_norm_, &d_normed_, &uB, &uH,
                                  &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_gather_last_f32_rn_, uB, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, gnargs, nullptr) != CUDA_SUCCESS) return false;
            } else {
                void* gargs[] = {&d_hidden_, &d_delta_, &d_last_idx_, &uB, &uH};
                if (parent_.cuLaunchKernel_(parent_.f_gather_last_, (uH + 255u) / 256u, uB, 1, 256, 1, 1, 0,
                                            parent_.stream_, gargs, nullptr) != CUDA_SUCCESS) return false;
                CUfunction fn_rn = ((H_ % 8) == 0 && parent_.f_rmsnorm_v4_) ? parent_.f_rmsnorm_v4_ : parent_.f_rmsnorm_;
                void* nargs[] = {&d_delta_, &d_final_norm_, &d_normed_, &uB, &uH,
                                 &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(fn_rn, uB, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
            }
        }
        return true;
    }

    void init_screened_lm_head_locked() noexcept {
        screen_lm_ready_ = false;
        screen_is_q8_ = false;
        decode_use_screened_lm_head_ = false;
        if (!has_lm_head_ || V_ < 32768 || (H_ % 32) != 0 || lm_head_.tensor_scale != 1.0f) return;
        if (lm_head_.fmt != WeightFormat::F16 && lm_head_.fmt != WeightFormat::BF16) return;
        if (!parent_.f_quant_x_q8_norms_ || !parent_.f_screen_pick_lb_ || !parent_.f_screen_verify_) return;
        const bool can_q8 = (parent_.f_build_screen_q8a_ != nullptr && parent_.f_screen_lm_head_q8a_ != nullptr);
        const bool can_q4 = (parent_.f_build_screen_q4a_ != nullptr && parent_.f_screen_lm_head_q4a_ != nullptr);
        if (!can_q8 && !can_q4) return;

        const std::size_t nb = H_ >> 5;
        const std::size_t sc_bytes = V_ * nb * sizeof(unsigned short);
        const std::size_t en_bytes = V_ * 2 * sizeof(float);
        const std::size_t hi_bytes = V_ * sizeof(float);
        const std::size_t qs_q8 = V_ * H_;
        const std::size_t qs_q4 = V_ * (H_ >> 1);
        std::size_t free_b = 0, total_b = 0;
        bool has_meminfo = (parent_.cuMemGetInfo_ && parent_.cuMemGetInfo_(&free_b, &total_b) == CUDA_SUCCESS);

        bool use_q8 = false;
        std::size_t qs_bytes = 0;
        if (can_q8 && (!has_meminfo || free_b >= qs_q8 + sc_bytes + en_bytes + hi_bytes + (512ULL << 20))) {
            use_q8 = true;
            qs_bytes = qs_q8;
        } else if (can_q4 && (!has_meminfo || free_b >= qs_q4 + sc_bytes + en_bytes + hi_bytes + (512ULL << 20))) {
            use_q8 = false;
            qs_bytes = qs_q4;
        } else {
            return;
        }

        if (parent_.cuMemAlloc_(&d_scr_qs_, qs_bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_sc_, sc_bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_en2_, en_bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_hi_, hi_bytes) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_norms_, 16) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_blk_val_, 256 * sizeof(float)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_blk_id_, 256 * sizeof(unsigned int)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_lo_, 16) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_scr_best_id_, 16) != CUDA_SUCCESS) {
            free_screen_buffers_locked();
            return;
        }
        unsigned int uV = static_cast<unsigned int>(V_), uK = static_cast<unsigned int>(H_);
        int is_f16 = (lm_head_.fmt == WeightFormat::F16) ? 1 : 0;
        CUdeviceptr dW = lm_head_.dW;
        void* bargs[] = {&dW, &is_f16, &d_scr_qs_, &d_scr_sc_, &d_scr_en2_, &uV, &uK};
        CUfunction bfn = use_q8 ? parent_.f_build_screen_q8a_ : parent_.f_build_screen_q4a_;
        if (parent_.cuLaunchKernel_(bfn, (uV + 3u) / 4u, 1, 1, 128, 1, 1, 0,
                                    parent_.stream_, bargs, nullptr) != CUDA_SUCCESS) {
            free_screen_buffers_locked();
            return;
        }
        screen_is_q8_ = use_q8;
        screen_lm_ready_ = true;
    }

    void free_screen_buffers_locked() noexcept {
        auto fp = [&](CUdeviceptr& p) { if (p) { parent_.cuMemFree_(p); p = 0; } };
        fp(d_scr_qs_); fp(d_scr_sc_); fp(d_scr_en2_); fp(d_scr_hi_);
        fp(d_scr_norms_); fp(d_scr_blk_val_); fp(d_scr_blk_id_);
        fp(d_scr_lo_); fp(d_scr_best_id_);
        screen_lm_ready_ = false;
        screen_is_q8_ = false;
        decode_use_screened_lm_head_ = false;
    }

    bool enqueue_screened_lm_head_greedy() noexcept {
        if (!screen_lm_ready_) return false;
        unsigned int uV = static_cast<unsigned int>(V_), uK = static_cast<unsigned int>(H_);
        int is_f16 = (lm_head_.fmt == WeightFormat::F16) ? 1 : 0;
        CUdeviceptr dW = lm_head_.dW;
        void* qargs[] = {&d_normed_, &d_x_q8_, &d_scr_norms_, &uK};
        if (parent_.cuLaunchKernel_(parent_.f_quant_x_q8_norms_, 1, 1, 1, 256, 1, 1, 0,
                                    parent_.stream_, qargs, nullptr) != CUDA_SUCCESS) return false;
        unsigned int u_nblks = 256u;
        void* s1args[] = {&d_x_q8_, &d_scr_norms_, &d_scr_qs_, &d_scr_sc_, &d_scr_en2_,
                          &d_scr_hi_, &d_scr_blk_val_, &d_scr_blk_id_, &uV, &uK};
        CUfunction s1fn = screen_is_q8_ ? parent_.f_screen_lm_head_q8a_ : parent_.f_screen_lm_head_q4a_;
        if (parent_.cuLaunchKernel_(s1fn, u_nblks, 1, 1, 256, 1, 1, 0,
                                    parent_.stream_, s1args, nullptr) != CUDA_SUCCESS) return false;
        void* s2args[] = {&d_normed_, &dW, &is_f16, &d_scr_blk_val_, &d_scr_blk_id_,
                          &d_scr_lo_, &d_scr_best_id_, &u_nblks, &uK};
        if (parent_.cuLaunchKernel_(parent_.f_screen_pick_lb_, 1, 1, 1, 256, 1, 1, 0,
                                    parent_.stream_, s2args, nullptr) != CUDA_SUCCESS) return false;
        unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(64, (V_ + 1023) / 1024));
        if (uG == 0u) uG = 1u;
        void* s3args[] = {&d_normed_, &dW, &is_f16, &d_scr_hi_, &d_scr_lo_, &d_scr_best_id_,
                          &d_argmax_vals_, &d_argmax_ids_, &uV, &uK};
        if (parent_.cuLaunchKernel_(parent_.f_screen_verify_, uG, 1, 1, 256, 1, 1, 0,
                                    parent_.stream_, s3args, nullptr) != CUDA_SUCCESS) return false;
        unsigned int uB = 1u;
        void* a2args[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
        return parent_.cuLaunchKernel_(parent_.f_argmax_s2_, 1, 1, 1, 256, 1, 1, 0,
                                       parent_.stream_, a2args, nullptr) == CUDA_SUCCESS;
    }

    bool enqueue_forward_greedy_ops(std::size_t total_tok, std::size_t B, std::size_t num_splits = 1u,
                                    std::size_t outputs = 0, bool full_logits = false) noexcept {
        if (outputs == 0) outputs = B;
        if (!enqueue_layers_and_final_norm(total_tok, B, num_splits, outputs)) return false;
        if (outputs == 1 && !full_logits && decode_use_screened_lm_head_ && enqueue_screened_lm_head_greedy()) return true;
        if (!enqueue_linear(d_normed_, lm_head_, d_logits_, outputs, false)) return false;

        unsigned int uB = static_cast<unsigned int>(outputs);
        unsigned int uV = static_cast<unsigned int>(V_);
        unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(256, (V_ + 1023) / 1024));
        void* a1args[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &uB, &uV};
        if (parent_.cuLaunchKernel_(parent_.f_argmax_s1_, uG, uB, 1, 256, 1, 1, 0,
                                    parent_.stream_, a1args, nullptr) != CUDA_SUCCESS) return false;
        void* a2args[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
        return parent_.cuLaunchKernel_(parent_.f_argmax_s2_, uB, 1, 1, 256, 1, 1, 0,
                                       parent_.stream_, a2args, nullptr) == CUDA_SUCCESS;
    }

    void count_forward_ops(std::size_t, bool include_lm_head,
                           std::uint64_t& out_ops, std::uint64_t& out_rows) const noexcept {
        std::uint64_t ops  = static_cast<std::uint64_t>(layers_.size()) * 7ull;
        std::uint64_t rows = static_cast<std::uint64_t>(layers_.size()) *
            (q_dim_ + 2ull * kv_dim_ + H_ + 2ull * I_ + H_);
        if (include_lm_head && has_lm_head_) {
            ops  += 1ull;
            rows += static_cast<std::uint64_t>(V_);
        }
        out_ops  = ops;
        out_rows = rows;
    }

    void destroy_locked() noexcept {
        invalidate_graph_locked();
        auto free_p = [&](CUdeviceptr& p) {
            if (p) { parent_.cuMemFree_(p); p = 0; }
        };
        for (CUdeviceptr p : allocated_) {
            if (p) parent_.cuMemFree_(p);
        }
        allocated_.clear();
        d_cos_local_ = d_sin_local_ = 0;
        free_p(d_dummy_buf_);
        free_p(d_kv_k_);
        free_p(d_kv_v_);
        free_p(d_kv_k_scales_);
        free_p(d_kv_v_scales_);
        free_p(d_paged_k_pool_);
        free_p(d_paged_v_pool_);
        free_p(d_block_tables_);
        free_p(d_split_o_);
        free_p(d_split_m_);
        free_p(d_split_l_);
        bt_cap_ = 0;
        paged_num_blocks_ = 0;
        free_p(d_pos_arr_);
        free_p(d_seq_offs_);
        free_p(d_seq_lens_);
        free_p(d_last_idx_);
        free_p(d_logits_);
        free_p(d_logits_f32_);
        free_p(d_argmax_vals_);
        free_p(d_argmax_ids_);
        free_p(d_argmax_out_);
        free_p(d_hidden_);
        free_p(d_hidden_f32_);
        free_p(d_normed_);
        free_p(d_delta_);
        free_p(d_q_);
        free_p(d_q_raw_);
        free_p(d_attn_gate_);
        free_p(d_k_);
        free_p(d_v_);
        free_p(d_attn_out_);
        free_p(d_gate_);
        free_p(d_up_);
        free_p(d_qkv_);
        free_p(d_gu_);
        free_p(d_x_q8_);
        free_p(d_x_f16_);
        free_p(d_xq_qs_);
        free_p(d_xq_sc_);
        free_p(d_xq_sum_);
        free_p(d_tok_ids_);
        free_screen_buffers_locked();
        if (ev_start_ && parent_.cuEventDestroy_) { parent_.cuEventDestroy_(ev_start_); ev_start_ = nullptr; }
        if (ev_stop_  && parent_.cuEventDestroy_) { parent_.cuEventDestroy_(ev_stop_);  ev_stop_  = nullptr; }
        if (h_pin_meta_    && parent_.cuMemFreeHost_) { parent_.cuMemFreeHost_(h_pin_meta_);    h_pin_meta_    = nullptr; }
        if (h_pin_tok_     && parent_.cuMemFreeHost_) { parent_.cuMemFreeHost_(h_pin_tok_);     h_pin_tok_     = nullptr; }
        for (void** p : {&h_step_, &h_out_, &h_logits_, &h_overflow_}) if (*p && parent_.cuMemFreeHost_) { parent_.cuMemFreeHost_(*p); *p = nullptr; }
        h_step_cap_ = h_out_cap_ = h_logits_cap_ = 0;
        num_slots_ = 0;
        if (h_pin_hidden_  && parent_.cuMemFreeHost_) { parent_.cuMemFreeHost_(h_pin_hidden_);  h_pin_hidden_  = nullptr; h_pin_hidden_cap_ = 0; }
        if (h_pin_tok_ids_ && parent_.cuMemFreeHost_) { parent_.cuMemFreeHost_(h_pin_tok_ids_); h_pin_tok_ids_ = nullptr; h_pin_tok_ids_cap_ = 0; }
        tok_cap_ = 0;
        meta_batch_cap_ = 0;
    }

    void destroy_all() noexcept {
        if (!parent_.is_available()) return;
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        destroy_locked();
    }

    std::shared_ptr<strategy::KernelSearch> search_;
    std::string prefix_;
    CudaBackend& parent_;
    std::size_t H_ = 0, I_ = 0, V_ = 0;
    std::size_t num_heads_ = 0, num_kv_heads_ = 0, head_dim_ = 0, rotary_dim_ = 0;
    std::size_t max_seq_ = 0, max_batch_ = 1, q_dim_ = 0, kv_dim_ = 0;
    bool has_lm_head_ = false;
    bool embed_tied_with_lm_head_ = false;
    float embed_scale_ = 1.0f;
    bool any_output_gate_ = false;
    bool any_4norm_ = false, any_large_qkv_bias_ = false, use_f32_residual_ = false, hidden_f32_ready_ = false;
    int  rope_interleaved_ = 0;
    float final_norm_eps_ = 1e-6f;
    float final_logit_softcap_ = 0.0f;
    int final_norm_zero_centered_ = 0;

    std::vector<CudaResidentLayer> layers_;
    CudaDeviceWeight lm_head_;
    CUdeviceptr d_cos_local_ = 0, d_sin_local_ = 0;
    CUdeviceptr d_cos_tbl_ = 0, d_sin_tbl_ = 0, d_final_norm_ = 0;
    CUdeviceptr d_dummy_buf_ = 0;
    std::vector<CUdeviceptr> allocated_;

    CUdeviceptr d_kv_k_ = 0, d_kv_v_ = 0;
    CUdeviceptr d_kv_k_scales_ = 0, d_kv_v_scales_ = 0;
    CUdeviceptr d_paged_k_pool_ = 0, d_paged_v_pool_ = 0, d_block_tables_ = 0;
    CUdeviceptr d_split_o_ = 0, d_split_m_ = 0, d_split_l_ = 0;
    KvCacheDtype kv_dtype_ = KvCacheDtype::BF16;
    std::size_t paged_num_blocks_ = 0, paged_block_size_ = 16, paged_block_bytes_ = 0, bt_cap_ = 0;
    CUdeviceptr d_pos_arr_ = 0, d_seq_offs_ = 0, d_seq_lens_ = 0, d_last_idx_ = 0;
    CUdeviceptr d_logits_ = 0, d_logits_f32_ = 0;
    CUdeviceptr d_argmax_vals_ = 0, d_argmax_ids_ = 0, d_argmax_out_ = 0;
    CUdeviceptr d_hidden_ = 0, d_hidden_f32_ = 0, d_normed_ = 0, d_delta_ = 0;
    CUdeviceptr d_q_ = 0, d_q_raw_ = 0, d_attn_gate_ = 0, d_k_ = 0, d_v_ = 0, d_attn_out_ = 0;
    CUdeviceptr d_gate_ = 0, d_up_ = 0, d_qkv_ = 0, d_gu_ = 0, d_x_q8_ = 0, d_tok_ids_ = 0;
    CUdeviceptr d_x_f16_ = 0, d_xq_qs_ = 0, d_xq_sc_ = 0, d_xq_sum_ = 0;

    std::size_t tok_cap_ = 0;
    std::size_t meta_batch_cap_ = 0;
    std::vector<unsigned int> h_pos_tmp_, h_offs_tmp_, h_lens_tmp_, h_last_tmp_, h_tok_ids_tmp_;

    CUevent ev_start_ = nullptr, ev_stop_ = nullptr;
    void* h_pin_meta_ = nullptr;
    void* h_pin_tok_  = nullptr;
    std::size_t num_slots_ = 0;                   // serving: sequences that can run at the same time
    void *h_step_ = nullptr, *h_out_ = nullptr, *h_logits_ = nullptr;
    std::size_t h_step_cap_ = 0, h_out_cap_ = 0, h_logits_cap_ = 0;
    bool row_attention_ = false;                  // every row of this step belongs to another sequence
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> row_splits_; // (rows, cached tokens) -> parts
    std::set<std::size_t> tuned_head_buckets_;
    void* h_pin_hidden_ = nullptr;
    std::size_t h_pin_hidden_cap_ = 0;
    void* h_pin_tok_ids_ = nullptr;
    std::size_t h_pin_tok_ids_cap_ = 0;

    bool decode_use_fused_gu_ = true;
    bool screen_lm_ready_ = false;
    bool screen_is_q8_ = false;
    bool decode_use_screened_lm_head_ = false;
    CUdeviceptr d_scr_qs_ = 0, d_scr_sc_ = 0, d_scr_en2_ = 0, d_scr_hi_ = 0;
    CUdeviceptr d_scr_norms_ = 0, d_scr_blk_val_ = 0, d_scr_blk_id_ = 0;
    CUdeviceptr d_scr_lo_ = 0, d_scr_best_id_ = 0;
    std::map<std::tuple<int, std::size_t, std::size_t>, GemvKind> gemv_cache_;
    std::map<GemmKey, GemmPlan> gemm_cache_;
    std::map<std::size_t, Fa2Kind> fa2_cache_;
    std::map<std::size_t, std::size_t> split_kv_cache_;
    std::set<std::size_t> tuned_seq_buckets_;

    std::map<std::uint64_t, GraphEntry> graph_cache_;
    void* h_overflow_ = nullptr; // set by drex_all_finite
    bool  half_used_  = false;   // the last step summed in F16 without a proof
    bool  overflowed_ = false;   // a sum left the range of F16: F32 from then on
    std::chrono::steady_clock::time_point gpu_busy_at_{}; // when a kernel was last measured
};

// ============================================================================
// Multi-GPU Tensor-Parallel Resident Transformer (NVLink/PCIe P2P + Fallback)
// Shards column-parallel QKV/Gate/Up + KV heads and row-parallel O/Down
// cleanly across G >= 2 CUDA GPUs with zero per-layer host token roundtrips.
// ============================================================================
class MultiGpuCudaResidentTransformer final : public IResidentTransformer {
public:
    explicit MultiGpuCudaResidentTransformer(std::vector<CudaBackend*> ranks)
        : raw_ranks_(std::move(ranks)) {}

    ~MultiGpuCudaResidentTransformer() override { destroy_all(); }

    Status init(const ResidentModelDesc& desc) {
        const std::size_t G = raw_ranks_.size();
        if (G < 2) return fail(ErrorCode::InvalidArgument, "Multi-GPU TP requires >= 2 CUDA GPUs");
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.intermediate_size == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256 ||
            (desc.num_heads % G) != 0 || (desc.num_kv_heads % G) != 0 ||
            (desc.intermediate_size % G) != 0) {
            return fail(ErrorCode::InvalidArgument, "Model dimensions not divisible by GPU TP degree");
        }
        for (auto* b : raw_ranks_) {
            if (!b || !b->is_available()) return fail(ErrorCode::BackendUnavailable, "CUDA TP rank unavailable");
        }
        if (desc.final_logit_softcap > 0.0f) {
            return fail(ErrorCode::UnsupportedDtype, "Multi-GPU TP resident supports standard dense SwiGLU/GQA layers");
        }
        for (const auto& l : desc.layers) {
            if (l.has_output_gate || l.use_geglu || l.sliding_window > 0 ||
                l.attn_logit_softcap > 0.0f || l.attn_scale_override > 0.0f ||
                l.pre_ffn_norm_w != nullptr || l.post_ffn_norm_w != nullptr) {
                return fail(ErrorCode::UnsupportedDtype, "Multi-GPU TP resident supports standard dense SwiGLU/GQA layers");
            }
        }

        H_            = desc.hidden_size;
        I_full_       = desc.intermediate_size;
        local_I_      = I_full_ / G;
        V_            = desc.vocab_size;
        num_heads_    = desc.num_heads;
        num_kv_heads_ = desc.num_kv_heads;
        local_nh_     = num_heads_ / G;
        local_nkv_    = num_kv_heads_ / G;
        head_dim_     = desc.head_dim;
        rotary_dim_   = (desc.rotary_dim > 0) ? desc.rotary_dim : desc.head_dim;
        max_seq_      = desc.max_seq_len;
        max_batch_    = std::max<std::size_t>(1, desc.max_batch_size);
        local_q_dim_  = local_nh_ * head_dim_;
        local_kv_dim_ = local_nkv_ * head_dim_;
        has_lm_head_  = desc.has_lm_head;
        final_norm_eps_           = desc.final_norm_eps;
        final_norm_zero_centered_ = desc.final_norm_zero_centered ? 1 : 0;
        rope_interleaved_         = desc.rope_interleaved ? 1 : 0;

        auto lock_all = [&]() {
            std::vector<std::unique_lock<std::mutex>> locks;
            locks.reserve(G);
            for (auto* b : raw_ranks_) locks.emplace_back(b->mu_);
            return locks;
        };
        auto locks = lock_all();

        ranks_.resize(G);
        for (std::size_t r = 0; r < G; ++r) {
            ranks_[r].backend = raw_ranks_[r];
        }

        // Enable peer access between rank 0 and every worker rank if topology supports NVLink/P2P
        p2p_ready_ = (ranks_[0].backend->cuDeviceCanAccessPeer_ != nullptr &&
                      ranks_[0].backend->cuCtxEnablePeerAccess_ != nullptr &&
                      ranks_[0].backend->cuMemcpyPeerAsync_ != nullptr);
        if (p2p_ready_) {
            for (std::size_t r = 1; r < G; ++r) {
                int c0r = 0, cr0 = 0;
                if (ranks_[0].backend->cuDeviceCanAccessPeer_(&c0r, ranks_[0].backend->dev_, ranks_[r].backend->dev_) != CUDA_SUCCESS || c0r == 0 ||
                    ranks_[r].backend->cuDeviceCanAccessPeer_(&cr0, ranks_[r].backend->dev_, ranks_[0].backend->dev_) != CUDA_SUCCESS || cr0 == 0) {
                    p2p_ready_ = false;
                    break;
                }
                ranks_[0].backend->cuCtxSetCurrent_(ranks_[0].backend->ctx_);
                ranks_[0].backend->cuCtxEnablePeerAccess_(ranks_[r].backend->ctx_, 0);
                ranks_[r].backend->cuCtxSetCurrent_(ranks_[r].backend->ctx_);
                ranks_[r].backend->cuCtxEnablePeerAccess_(ranks_[0].backend->ctx_, 0);
            }
        }

        auto k_geom = [](WeightFormat fmt, std::size_t& blk_elems, std::size_t& blk_bytes) -> bool {
            switch (fmt) {
                case WeightFormat::BF16:
                case WeightFormat::F16:         blk_elems = 1;   blk_bytes = 2;   return true;
                case WeightFormat::FP8_E4M3:
                case WeightFormat::INT8_SCALED: blk_elems = 1;   blk_bytes = 1;   return true;
                case WeightFormat::GGUF_Q8_0:   blk_elems = 32;  blk_bytes = 34;  return true;
                case WeightFormat::GGUF_Q4_0:   blk_elems = 32;  blk_bytes = 18;  return true;
                case WeightFormat::GGUF_Q4_1:   blk_elems = 32;  blk_bytes = 20;  return true;
                case WeightFormat::GGUF_Q5_0:   blk_elems = 32;  blk_bytes = 22;  return true;
                case WeightFormat::GGUF_Q5_1:   blk_elems = 32;  blk_bytes = 24;  return true;
                case WeightFormat::GGUF_IQ4_NL: blk_elems = 32;  blk_bytes = 18;  return true;
                case WeightFormat::GGUF_Q2_K:   blk_elems = 256; blk_bytes = 84;  return true;
                case WeightFormat::GGUF_Q3_K:   blk_elems = 256; blk_bytes = 110; return true;
                case WeightFormat::GGUF_Q4_K:   blk_elems = 256; blk_bytes = 144; return true;
                case WeightFormat::GGUF_Q5_K:   blk_elems = 256; blk_bytes = 176; return true;
                case WeightFormat::GGUF_Q6_K:   blk_elems = 256; blk_bytes = 210; return true;
                case WeightFormat::GGUF_IQ4_XS: blk_elems = 256; blk_bytes = 136; return true;
                default: return false;
            }
        };

        auto alloc_and_copy = [](RankState& rs, const void* src, std::size_t bytes, CUdeviceptr& dst) -> bool {
            if (!src || bytes == 0) { dst = 0; return true; }
            auto* b = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            if (b->cuMemAlloc_(&dst, bytes) != CUDA_SUCCESS) return false;
            rs.allocated.push_back(dst);
            return b->cuMemcpyHtoDAsync_(dst, src, bytes, b->stream_) == CUDA_SUCCESS;
        };

        auto upload_col_shard = [&](RankState& rs, const QuantLinearWeight& W, const float* bias,
                                    std::size_t r0, std::size_t rc, CudaDeviceWeight& out) -> bool {
            if (!CudaBackend::supports_linear_weight(W)) return false;
            std::size_t off = 0, len = 0;
            if (!CudaBackend::slice_bytes(W, r0, rc, off, len)) return false;
            if (!alloc_and_copy(rs, W.ptr + off, len, out.dW)) return false;
            out.fmt          = W.format;
            out.N            = rc;
            out.K            = W.cols;
            out.tensor_scale = W.tensor_scale;
            out.has_bias     = (bias != nullptr);
            if (bias) {
                if (!alloc_and_copy(rs, bias + r0, rc * sizeof(float), out.dB)) return false;
            } else {
                out.dB = rs.d_dummy_buf;
            }
            return true;
        };

        auto upload_row_parallel_k_shard = [&](RankState& rs, const QuantLinearWeight& W,
                                               std::size_t k0, std::size_t kc, CudaDeviceWeight& out) -> bool {
            if (!CudaBackend::supports_linear_weight(W)) return false;
            std::size_t be = 0, bb = 0;
            if (!k_geom(W.format, be, bb) || (k0 % be) != 0 || (kc % be) != 0) return false;
            const std::size_t full_rb  = (W.cols / be) * bb;
            const std::size_t local_rb = (kc / be) * bb;
            const std::size_t k_off_b  = (k0 / be) * bb;
            std::vector<std::uint8_t> tmp(W.rows * local_rb);
            for (std::size_t row = 0; row < W.rows; ++row) {
                std::memcpy(tmp.data() + row * local_rb, W.ptr + row * full_rb + k_off_b, local_rb);
            }
            if (!alloc_and_copy(rs, tmp.data(), tmp.size(), out.dW)) return false;
            if (rs.backend->cuStreamSynchronize_(rs.backend->stream_) != CUDA_SUCCESS) return false;
            out.fmt          = W.format;
            out.N            = W.rows;
            out.K            = kc;
            out.tensor_scale = W.tensor_scale;
            out.has_bias     = false;
            out.dB           = rs.d_dummy_buf;
            return true;
        };

        const std::size_t table_bytes = max_seq_ * (rotary_dim_ / 2) * sizeof(float);
        for (std::size_t r = 0; r < G; ++r) {
            auto& rs = ranks_[r];
            rs.backend->cuCtxSetCurrent_(rs.backend->ctx_);
            if (rs.backend->cuMemAlloc_(&rs.d_dummy_buf, 64) != CUDA_SUCCESS ||
                !alloc_and_copy(rs, desc.cos_table, table_bytes, rs.d_cos_tbl) ||
                !alloc_and_copy(rs, desc.sin_table, table_bytes, rs.d_sin_tbl)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP rank init alloc failed");
            }
            rs.layers.resize(desc.layers.size());
        }

        for (std::size_t l = 0; l < desc.layers.size(); ++l) {
            const auto& src = desc.layers[l];
            for (std::size_t r = 0; r < G; ++r) {
                auto& rs  = ranks_[r];
                auto& dst = rs.layers[l];
                dst.norm_eps      = src.norm_eps;
                dst.zero_centered = src.norm_zero_centered ? 1 : 0;
                dst.has_qn        = (src.q_norm_w != nullptr) ? 1 : 0;
                dst.has_kn        = (src.k_norm_w != nullptr) ? 1 : 0;

                if (!alloc_and_copy(rs, src.in_norm_w,   H_ * sizeof(bf16), dst.d_in_norm) ||
                    !alloc_and_copy(rs, src.post_norm_w, H_ * sizeof(bf16), dst.d_post_norm)) {
                    destroy_locked();
                    return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP norm upload failed");
                }
                if (src.q_norm_w) {
                    if (!alloc_and_copy(rs, src.q_norm_w, head_dim_ * sizeof(bf16), dst.d_q_norm)) {
                        destroy_locked();
                        return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP q_norm upload failed");
                    }
                } else dst.d_q_norm = rs.d_dummy_buf;
                if (src.k_norm_w) {
                    if (!alloc_and_copy(rs, src.k_norm_w, head_dim_ * sizeof(bf16), dst.d_k_norm)) {
                        destroy_locked();
                        return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP k_norm upload failed");
                    }
                } else dst.d_k_norm = rs.d_dummy_buf;

                if (!upload_col_shard(rs, src.wq, src.bq, r * local_q_dim_,  local_q_dim_,  dst.wq) ||
                    !upload_col_shard(rs, src.wk, src.bk, r * local_kv_dim_, local_kv_dim_, dst.wk) ||
                    !upload_col_shard(rs, src.wv, src.bv, r * local_kv_dim_, local_kv_dim_, dst.wv) ||
                    !upload_row_parallel_k_shard(rs, src.wo, r * local_q_dim_, local_q_dim_, dst.wo) ||
                    !upload_col_shard(rs, src.w_gate, nullptr, r * local_I_, local_I_, dst.w_gate) ||
                    !upload_col_shard(rs, src.w_up,   nullptr, r * local_I_, local_I_, dst.w_up) ||
                    !upload_row_parallel_k_shard(rs, src.w_down, r * local_I_, local_I_, dst.w_down)) {
                    destroy_locked();
                    return fail(ErrorCode::UnsupportedDtype, "CUDA TP layer weight shard upload failed");
                }
            }
        }

        if (has_lm_head_) {
            auto& r0 = ranks_[0];
            if (!alloc_and_copy(r0, desc.final_norm_w, H_ * sizeof(bf16), d_final_norm_) ||
                !upload_col_shard(r0, desc.lm_head_w, nullptr, 0, desc.lm_head_w.rows, lm_head_)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP lm_head upload failed");
            }
        }

        if (!alloc_kv_buffers_locked(max_batch_) ||
            !ensure_tok_capacity_locked(std::max<std::size_t>(128, max_batch_)) ||
            !ensure_batch_meta_locked(max_batch_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP KV/scratch alloc failed");
        }
        for (auto& rs : ranks_) {
            rs.backend->cuCtxSetCurrent_(rs.backend->ctx_);
            rs.backend->cuStreamSynchronize_(rs.backend->stream_);
        }
        return {};
    }

    std::size_t num_resident_layers() const noexcept override {
        return ranks_.empty() ? 0 : ranks_[0].layers.size();
    }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }
    void reset() noexcept override {}
    void rewind(std::size_t, std::size_t) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= max_batch_) return {};
        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto& rs : ranks_) locks.emplace_back(rs.backend->mu_);
        if (!alloc_kv_buffers_locked(batch_size) || !ensure_batch_meta_locked(batch_size)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP KV resize failed");
        }
        max_batch_ = batch_size;
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_len == 0) return fail(ErrorCode::InvalidArgument, "Invalid TP forward_greedy");
        std::vector<std::size_t> sl{seq_len}, pl{past_len};
        auto res = forward_batch_greedy_impl(hidden_in, sl, pl, false, out_linear_ops, out_linear_rows);
        if (!res) return std::unexpected(res.error());
        return (*res)[0];
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        return forward_batch_greedy_impl(hidden_in, seq_lens, past_lens, false, out_linear_ops, out_linear_rows);
    }

    Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !hidden_in || seq_len == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid TP forward_verify_greedy");
        }
        std::vector<std::size_t> sl{seq_len}, pl{past_len};
        return forward_batch_greedy_impl(hidden_in, sl, pl, true, out_linear_ops, out_linear_rows);
    }

    Status forward_logits(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !logits_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid TP forward_logits");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto& rs : ranks_) locks.emplace_back(rs.backend->mu_);
        if (!ensure_tok_capacity_locked(total_tok)) return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP scratch failed");

        upload_batch_meta_and_hidden_locked(hidden_in, seq_lens, past_lens, total_tok);
        if (!run_layers_tp_locked(total_tok, B, true, false)) return fail(ErrorCode::DeviceLost, "CUDA TP layers failed");

        auto* b0 = ranks_[0].backend;
        b0->cuCtxSetCurrent_(b0->ctx_);
        if (!launch_linear_on_rank(ranks_[0], ranks_[0].d_normed, lm_head_, d_logits_, B, false)) {
            return fail(ErrorCode::DeviceLost, "CUDA TP lm_head failed");
        }
        unsigned int total_l = static_cast<unsigned int>(B * V_);
        void* cargs[] = {&d_logits_, &d_logits_f32_, &total_l};
        if (b0->cuLaunchKernel_(b0->f_bf16_to_f32_, (total_l + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                b0->stream_, cargs, nullptr) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP drex_bf16_to_f32 failed");
        }
        b0->cuMemcpyDtoHAsync_(logits_out, d_logits_f32_, B * V_ * sizeof(float), b0->stream_);
        if (b0->cuStreamSynchronize_(b0->stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP logits sync failed");
        }
        count_forward_ops(B, true, out_linear_ops, out_linear_rows);
        return {};
    }

    Status forward_layers(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!hidden_in || !hidden_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid TP forward_layers");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (total_tok == 0) return {};
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto& rs : ranks_) locks.emplace_back(rs.backend->mu_);
        if (!ensure_tok_capacity_locked(total_tok)) return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP scratch failed");

        upload_batch_meta_and_hidden_locked(hidden_in, seq_lens, past_lens, total_tok);
        if (!run_layers_tp_locked(total_tok, B, false, false)) return fail(ErrorCode::DeviceLost, "CUDA TP layers failed");

        auto* b0 = ranks_[0].backend;
        b0->cuCtxSetCurrent_(b0->ctx_);
        b0->cuMemcpyDtoHAsync_(hidden_out, ranks_[0].d_hidden, total_tok * H_ * sizeof(bf16), b0->stream_);
        if (b0->cuStreamSynchronize_(b0->stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP sync failed");
        }
        count_forward_ops(B, false, out_linear_ops, out_linear_rows);
        return {};
    }

private:
    struct RankState {
        CudaBackend* backend = nullptr;
        std::vector<CudaResidentLayer> layers;
        std::vector<CUdeviceptr> allocated;
        CUdeviceptr d_dummy_buf = 0, d_cos_tbl = 0, d_sin_tbl = 0;
        CUdeviceptr d_kv_k = 0, d_kv_v = 0;
        CUdeviceptr d_pos_arr = 0, d_seq_offs = 0, d_seq_lens = 0, d_last_idx = 0;
        CUdeviceptr d_hidden = 0, d_normed = 0, d_delta = 0;
        CUdeviceptr d_q = 0, d_k = 0, d_v = 0, d_attn_out = 0;
        CUdeviceptr d_gate = 0, d_up = 0, d_x_q8 = 0;
    };

    Result<std::vector<std::size_t>> forward_batch_greedy_impl(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        bool all_positions, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows)
    {
        if (!has_lm_head_ || !hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid TP forward_batch_greedy args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) {
            if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len in TP batch");
            total_tok += s;
        }
        if (total_tok == 0) return std::vector<std::size_t>{};

        const std::size_t out_n = all_positions ? total_tok : B;
        if (auto st = ensure_batch_capacity(B); !st) return std::unexpected(st.error());

        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto& rs : ranks_) locks.emplace_back(rs.backend->mu_);
        if (!ensure_batch_meta_locked(std::max(B, out_n)) || !ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA TP scratch failed");
        }

        upload_batch_meta_and_hidden_locked(hidden_in, seq_lens, past_lens, total_tok);
        if (!run_layers_tp_locked(total_tok, B, !all_positions, all_positions)) {
            return fail(ErrorCode::DeviceLost, "CUDA TP layers failed");
        }

        auto* b0 = ranks_[0].backend;
        b0->cuCtxSetCurrent_(b0->ctx_);
        if (!launch_linear_on_rank(ranks_[0], ranks_[0].d_normed, lm_head_, d_logits_, out_n, false)) {
            return fail(ErrorCode::DeviceLost, "CUDA TP lm_head failed");
        }
        unsigned int uB = static_cast<unsigned int>(out_n);
        unsigned int uV = static_cast<unsigned int>(V_);
        unsigned int uG = static_cast<unsigned int>(std::min<std::size_t>(256, (V_ + 1023) / 1024));
        void* a1args[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &uB, &uV};
        if (b0->cuLaunchKernel_(b0->f_argmax_s1_, uG, uB, 1, 256, 1, 1, 0, b0->stream_, a1args, nullptr) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP argmax s1 failed");
        }
        void* a2args[] = {&d_argmax_vals_, &d_argmax_ids_, &d_argmax_out_, &uB, &uG};
        if (b0->cuLaunchKernel_(b0->f_argmax_s2_, uB, 1, 1, 256, 1, 1, 0, b0->stream_, a2args, nullptr) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP argmax s2 failed");
        }
        std::vector<unsigned int> h_toks(out_n, 0u);
        b0->cuMemcpyDtoHAsync_(h_toks.data(), d_argmax_out_, out_n * sizeof(unsigned int), b0->stream_);
        if (b0->cuStreamSynchronize_(b0->stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA TP greedy sync failed");
        }
        count_forward_ops(out_n, true, out_linear_ops, out_linear_rows);
        std::vector<std::size_t> out(out_n);
        for (std::size_t i = 0; i < out_n; ++i) out[i] = static_cast<std::size_t>(h_toks[i]);
        return out;
    }

    bool alloc_kv_buffers_locked(std::size_t batch_cap) noexcept {
        for (auto& rs : ranks_) {
            auto* b = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            CUdeviceptr nk = 0, nv = 0;
            const std::size_t new_bytes = batch_cap * rs.layers.size() * local_nkv_ * max_seq_ * head_dim_ * sizeof(bf16);
            if (b->cuMemAlloc_(&nk, new_bytes) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&nv, new_bytes) != CUDA_SUCCESS) {
                if (nk) b->cuMemFree_(nk);
                if (nv) b->cuMemFree_(nv);
                return false;
            }
            const std::size_t old_bytes = rs.d_kv_k
                ? (max_batch_ * rs.layers.size() * local_nkv_ * max_seq_ * head_dim_ * sizeof(bf16))
                : 0;
            if (old_bytes > 0 && b->cuMemcpyDtoDAsync_) {
                if (rs.d_kv_k) b->cuMemcpyDtoDAsync_(nk, rs.d_kv_k, std::min(old_bytes, new_bytes), b->stream_);
                if (rs.d_kv_v) b->cuMemcpyDtoDAsync_(nv, rs.d_kv_v, std::min(old_bytes, new_bytes), b->stream_);
                b->cuStreamSynchronize_(b->stream_);
            }
            if (rs.d_kv_k) b->cuMemFree_(rs.d_kv_k);
            if (rs.d_kv_v) b->cuMemFree_(rs.d_kv_v);
            rs.d_kv_k = nk;
            rs.d_kv_v = nv;
        }
        return true;
    }

    bool ensure_batch_meta_locked(std::size_t batch_cap) noexcept {
        if (batch_cap <= meta_batch_cap_) return true;
        meta_batch_cap_ = 0;
        const std::size_t meta_b = std::max<std::size_t>(batch_cap, 4) * sizeof(unsigned int);
        for (auto& rs : ranks_) {
            auto* b = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            if (rs.d_pos_arr)  { b->cuMemFree_(rs.d_pos_arr);  rs.d_pos_arr = 0; }
            if (rs.d_seq_offs) { b->cuMemFree_(rs.d_seq_offs); rs.d_seq_offs = 0; }
            if (rs.d_seq_lens) { b->cuMemFree_(rs.d_seq_lens); rs.d_seq_lens = 0; }
            if (rs.d_last_idx) { b->cuMemFree_(rs.d_last_idx); rs.d_last_idx = 0; }
            if (b->cuMemAlloc_(&rs.d_pos_arr,  meta_b) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_seq_offs, meta_b) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_seq_lens, meta_b) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_last_idx, meta_b) != CUDA_SUCCESS) return false;
        }
        if (has_lm_head_) {
            auto* b0 = ranks_[0].backend;
            b0->cuCtxSetCurrent_(b0->ctx_);
            if (d_logits_)      { b0->cuMemFree_(d_logits_);      d_logits_ = 0; }
            if (d_logits_f32_)  { b0->cuMemFree_(d_logits_f32_);  d_logits_f32_ = 0; }
            if (d_argmax_vals_) { b0->cuMemFree_(d_argmax_vals_); d_argmax_vals_ = 0; }
            if (d_argmax_ids_)  { b0->cuMemFree_(d_argmax_ids_);  d_argmax_ids_ = 0; }
            if (d_argmax_out_)  { b0->cuMemFree_(d_argmax_out_);  d_argmax_out_ = 0; }
            const std::size_t arg_g = std::min<std::size_t>(256, (V_ + 1023) / 1024);
            if (b0->cuMemAlloc_(&d_logits_,      batch_cap * V_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b0->cuMemAlloc_(&d_logits_f32_,  batch_cap * V_ * sizeof(float)) != CUDA_SUCCESS ||
                b0->cuMemAlloc_(&d_argmax_vals_, batch_cap * arg_g * sizeof(float)) != CUDA_SUCCESS ||
                b0->cuMemAlloc_(&d_argmax_ids_,  batch_cap * arg_g * sizeof(unsigned int)) != CUDA_SUCCESS ||
                b0->cuMemAlloc_(&d_argmax_out_,  batch_cap * sizeof(unsigned int)) != CUDA_SUCCESS) return false;
        }
        meta_batch_cap_ = batch_cap;
        return true;
    }

    bool ensure_tok_capacity_locked(std::size_t tok_need) noexcept {
        if (tok_need <= tok_cap_) return true;
        const std::size_t q8_kmax = std::max({H_, local_I_, local_q_dim_});
        for (std::size_t r = 0; r < ranks_.size(); ++r) {
            auto& rs = ranks_[r];
            auto* b  = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            auto fp = [&](CUdeviceptr& p) { if (p) { b->cuMemFree_(p); p = 0; } };
            fp(rs.d_hidden); fp(rs.d_normed); fp(rs.d_delta);
            fp(rs.d_q); fp(rs.d_k); fp(rs.d_v); fp(rs.d_attn_out);
            fp(rs.d_gate); fp(rs.d_up); fp(rs.d_x_q8);
            if (r == 0) fp(d_peer_tmp_);
            if (b->cuMemAlloc_(&rs.d_hidden,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_normed,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_delta,    tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_q,        tok_need * local_q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_k,        tok_need * local_kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_v,        tok_need * local_kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_attn_out, tok_need * local_q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_gate,     tok_need * local_I_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_up,       tok_need * local_I_ * sizeof(bf16)) != CUDA_SUCCESS ||
                b->cuMemAlloc_(&rs.d_x_q8,     tok_need * ((q8_kmax + 31) / 32) * 40u) != CUDA_SUCCESS ||
                (r == 0 && b->cuMemAlloc_(&d_peer_tmp_, tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS)) {
                tok_cap_ = 0;
                return false;
            }
        }
        tok_cap_ = tok_need;
        return true;
    }

    void upload_batch_meta_and_hidden_locked(const bf16* hidden_in,
                                             std::span<const std::size_t> seq_lens,
                                             std::span<const std::size_t> past_lens,
                                             std::size_t total_tok) noexcept {
        const std::size_t B = seq_lens.size();
        h_pos_tmp_.resize(B); h_offs_tmp_.resize(B);
        h_lens_tmp_.resize(B); h_last_tmp_.resize(B);
        unsigned int off = 0u;
        for (std::size_t b = 0; b < B; ++b) {
            h_pos_tmp_[b]  = static_cast<unsigned int>(past_lens[b]);
            h_offs_tmp_[b] = off;
            h_lens_tmp_[b] = static_cast<unsigned int>(seq_lens[b]);
            h_last_tmp_[b] = off + static_cast<unsigned int>(seq_lens[b]) - 1u;
            off += static_cast<unsigned int>(seq_lens[b]);
        }
        for (auto& rs : ranks_) {
            auto* b = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            b->cuMemcpyHtoDAsync_(rs.d_hidden,   hidden_in,          total_tok * H_ * sizeof(bf16), b->stream_);
            b->cuMemcpyHtoDAsync_(rs.d_pos_arr,  h_pos_tmp_.data(),  B * sizeof(unsigned int), b->stream_);
            b->cuMemcpyHtoDAsync_(rs.d_seq_offs, h_offs_tmp_.data(), B * sizeof(unsigned int), b->stream_);
            b->cuMemcpyHtoDAsync_(rs.d_seq_lens, h_lens_tmp_.data(), B * sizeof(unsigned int), b->stream_);
            b->cuMemcpyHtoDAsync_(rs.d_last_idx, h_last_tmp_.data(), B * sizeof(unsigned int), b->stream_);
        }
    }

    bool launch_linear_on_rank(RankState& rs, CUdeviceptr dX, const CudaDeviceWeight& W,
                               CUdeviceptr dY, std::size_t M, bool x_preq) noexcept {
        auto* b = rs.backend;
        const bool can_tc = (M >= 8 && b->cc_major_ >= 8 && (W.K % 32) == 0 && b->tc_allowed(W.fmt));
        const bool is_dp4a = (W.fmt == WeightFormat::GGUF_Q8_0 || W.fmt == WeightFormat::GGUF_Q4_0 ||
                              W.fmt == WeightFormat::GGUF_Q5_0 || W.fmt == WeightFormat::GGUF_Q4_K ||
                              W.fmt == WeightFormat::GGUF_Q5_K || W.fmt == WeightFormat::GGUF_Q6_K);
        const bool can_dp4a = (M <= b->dp4a_max_m(W.fmt) && (W.K % 32) == 0 && b->f_quant_x_q8_ != nullptr && is_dp4a);
        bool use_dp4a = false, use_tc = false;
        CUfunction fn = nullptr;
        if (W.fmt == WeightFormat::BF16) {
            if (can_tc && b->f_tc_bf16_) { fn = b->f_tc_bf16_; use_tc = true; }
            else                         { fn = (M >= 8 && b->f_bf16_tiled_) ? b->f_bf16_tiled_ : b->f_bf16_; }
        } else if (W.fmt == WeightFormat::F16)          fn = b->f_f16_;
        else if (W.fmt == WeightFormat::FP8_E4M3)       fn = b->f_fp8_;
        else if (W.fmt == WeightFormat::INT8_SCALED)    fn = b->f_int8_;
        else if (W.fmt == WeightFormat::GGUF_Q8_0)    { if (can_dp4a && b->f_q8_dp4a_) { fn = b->f_q8_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q8_) { fn = b->f_tc_q8_; use_tc = true; } else fn = b->f_q8_; }
        else if (W.fmt == WeightFormat::GGUF_Q4_0)    { if (can_dp4a && b->f_q4_dp4a_) { fn = b->f_q4_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q4_) { fn = b->f_tc_q4_; use_tc = true; } else fn = b->f_q4_; }
        else if (W.fmt == WeightFormat::GGUF_Q4_1)      fn = b->f_q4_1_;
        else if (W.fmt == WeightFormat::GGUF_Q5_0)    { if (can_dp4a && b->f_q5_0_dp4a_) { fn = b->f_q5_0_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q5_0_) { fn = b->f_tc_q5_0_; use_tc = true; } else fn = b->f_q5_0_; }
        else if (W.fmt == WeightFormat::GGUF_Q5_1)      fn = b->f_q5_1_;
        else if (W.fmt == WeightFormat::GGUF_IQ4_NL)    fn = b->f_iq4_nl_;
        else if (W.fmt == WeightFormat::GGUF_Q2_K)      fn = b->f_q2_k_;
        else if (W.fmt == WeightFormat::GGUF_Q3_K)      fn = b->f_q3_k_;
        else if (W.fmt == WeightFormat::GGUF_Q4_K)    { if (can_dp4a && b->f_q4_k_dp4a_) { fn = b->f_q4_k_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q4_k_) { fn = b->f_tc_q4_k_; use_tc = true; } else fn = b->f_q4_k_; }
        else if (W.fmt == WeightFormat::GGUF_Q5_K)    { if (can_dp4a && b->f_q5_k_dp4a_) { fn = b->f_q5_k_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q5_k_) { fn = b->f_tc_q5_k_; use_tc = true; } else fn = b->f_q5_k_; }
        else if (W.fmt == WeightFormat::GGUF_Q6_K)    { if (can_dp4a && b->f_q6_k_dp4a_) { fn = b->f_q6_k_dp4a_; use_dp4a = true; } else if (can_tc && b->f_tc_q6_k_) { fn = b->f_tc_q6_k_; use_tc = true; } else fn = b->f_q6_k_; }
        else if (W.fmt == WeightFormat::GGUF_IQ4_XS)    fn = b->f_iq4_xs_;
        if (!fn) return false;
        CUdeviceptr dX_arg = dX;
        if (use_dp4a) {
            if (!x_preq) {
                unsigned int uM = static_cast<unsigned int>(M), uK = static_cast<unsigned int>(W.K), nb = uK >> 5;
                void* qargs[] = {&dX, &rs.d_x_q8, &uM, &uK};
                if (b->cuLaunchKernel_(b->f_quant_x_q8_, (nb + 3u) / 4u, uM, 1, 128, 1, 1, 0,
                                       b->stream_, qargs, nullptr) != CUDA_SUCCESS) return false;
            }
            dX_arg = rs.d_x_q8;
        }
        return b->dispatch_gemm_locked(dX_arg, W.fmt, W.dW, W.dB, dY, M, W.N, W.K, 0,
                                       W.has_bias, fn, use_tc, use_dp4a, W.tensor_scale);
    }

    bool allreduce_delta_locked(std::size_t total_tok) noexcept {
        const std::size_t elems = total_tok * H_;
        const std::size_t bytes = elems * sizeof(bf16);
        for (auto& rs : ranks_) {
            rs.backend->cuCtxSetCurrent_(rs.backend->ctx_);
            if (rs.backend->cuStreamSynchronize_(rs.backend->stream_) != CUDA_SUCCESS) return false;
        }
        auto* b0 = ranks_[0].backend;
        b0->cuCtxSetCurrent_(b0->ctx_);
        if (p2p_ready_) {
            unsigned int uN = static_cast<unsigned int>(elems);
            for (std::size_t r = 1; r < ranks_.size(); ++r) {
                if (b0->cuMemcpyPeerAsync_(d_peer_tmp_, b0->ctx_, ranks_[r].d_delta, ranks_[r].backend->ctx_,
                                           bytes, b0->stream_) != CUDA_SUCCESS) return false;
                void* rargs[] = {&ranks_[0].d_delta, &d_peer_tmp_, &uN};
                if (b0->cuLaunchKernel_(b0->f_res_add_, (uN + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                        b0->stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
            }
            if (b0->cuStreamSynchronize_(b0->stream_) != CUDA_SUCCESS) return false;
            for (std::size_t r = 1; r < ranks_.size(); ++r) {
                if (b0->cuMemcpyPeerAsync_(ranks_[r].d_delta, ranks_[r].backend->ctx_, ranks_[0].d_delta, b0->ctx_,
                                           bytes, b0->stream_) != CUDA_SUCCESS) return false;
            }
            return b0->cuStreamSynchronize_(b0->stream_) == CUDA_SUCCESS;
        }
        h_ar_f32_.assign(elems, 0.0f);
        h_ar_bf16_.resize(elems);
        for (auto& rs : ranks_) {
            rs.backend->cuCtxSetCurrent_(rs.backend->ctx_);
            rs.backend->cuMemcpyDtoHAsync_(h_ar_bf16_.data(), rs.d_delta, bytes, rs.backend->stream_);
            if (rs.backend->cuStreamSynchronize_(rs.backend->stream_) != CUDA_SUCCESS) return false;
            for (std::size_t i = 0; i < elems; ++i) h_ar_f32_[i] += h_ar_bf16_[i].to_float();
        }
        for (std::size_t i = 0; i < elems; ++i) h_ar_bf16_[i] = bf16::from_float(h_ar_f32_[i]);
        for (auto& rs : ranks_) {
            rs.backend->cuCtxSetCurrent_(rs.backend->ctx_);
            rs.backend->cuMemcpyHtoDAsync_(rs.d_delta, h_ar_bf16_.data(), bytes, rs.backend->stream_);
            if (rs.backend->cuStreamSynchronize_(rs.backend->stream_) != CUDA_SUCCESS) return false;
        }
        return true;
    }

    bool run_layers_tp_locked(std::size_t total_tok, std::size_t B,
                              bool prepare_last_norm, bool prepare_all_norm) noexcept {
        const std::size_t L = ranks_[0].layers.size();
        unsigned int uM   = static_cast<unsigned int>(total_tok);
        unsigned int uD   = static_cast<unsigned int>(H_);
        unsigned int uB   = static_cast<unsigned int>(B);
        unsigned int u_nh = static_cast<unsigned int>(local_nh_);
        unsigned int u_nk = static_cast<unsigned int>(local_nkv_);
        unsigned int u_hd = static_cast<unsigned int>(head_dim_);
        unsigned int u_rd = static_cast<unsigned int>(rotary_dim_);
        unsigned int u_ms = static_cast<unsigned int>(max_seq_);
        unsigned int u_nl = static_cast<unsigned int>(L);
        float attn_scale  = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        for (auto& rs : ranks_) {
            auto* b = rs.backend;
            b->cuCtxSetCurrent_(b->ctx_);
            CUdeviceptr gn = rs.layers[0].d_in_norm;
            float eps = rs.layers[0].norm_eps;
            int zc = rs.layers[0].zero_centered;
            void* nargs[] = {&rs.d_hidden, &gn, &rs.d_normed, &uM, &uD, &eps, &zc};
            if (b->cuLaunchKernel_(b->f_rmsnorm_, uM, 1, 1, 256, 1, 1, 0, b->stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
        }

        for (std::size_t l = 0; l < L; ++l) {
            unsigned int u_li = static_cast<unsigned int>(l);
            for (auto& rs : ranks_) {
                auto* b = rs.backend;
                const auto& lay = rs.layers[l];
                b->cuCtxSetCurrent_(b->ctx_);
                if (!launch_linear_on_rank(rs, rs.d_normed, lay.wq, rs.d_q, total_tok, false) ||
                    !launch_linear_on_rank(rs, rs.d_normed, lay.wk, rs.d_k, total_tok, false) ||
                    !launch_linear_on_rank(rs, rs.d_normed, lay.wv, rs.d_v, total_tok, false)) return false;
                CUdeviceptr qn = lay.d_q_norm, kn = lay.d_k_norm;
                float eps = lay.norm_eps;
                int zc = lay.zero_centered, hqn = lay.has_qn, hkn = lay.has_kn;
                void* rargs[] = {&rs.d_q, &rs.d_k, &rs.d_v, &rs.d_kv_k, &rs.d_kv_v, &qn, &kn,
                                 &rs.d_cos_tbl, &rs.d_sin_tbl, &rs.d_pos_arr, &rs.d_seq_offs, &rs.d_seq_lens,
                                 &uB, &uM, &u_nh, &u_nk, &u_hd, &u_rd, &u_ms, &u_li, &u_nl, &eps, &zc, &hqn, &hkn,
                                 &rope_interleaved_};
                if (b->cuLaunchKernel_(b->f_rope_kv_, u_nh, uM, 1, 64, 1, 1, 0, b->stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                void* aargs[] = {&rs.d_q, &rs.d_kv_k, &rs.d_kv_v, &rs.d_attn_out, &rs.d_pos_arr, &rs.d_seq_offs, &rs.d_seq_lens,
                                 &uB, &uM, &u_nh, &u_nk, &u_hd, &u_ms, &u_li, &u_nl, &attn_scale};
                if (b->cuLaunchKernel_(b->f_flash_gqa_res_, u_nh, uM, 1, 64, 1, 1, 0, b->stream_, aargs, nullptr) != CUDA_SUCCESS) return false;
                if (!launch_linear_on_rank(rs, rs.d_attn_out, lay.wo, rs.d_delta, total_tok, false)) return false;
            }
            if (!allreduce_delta_locked(total_tok)) return false;

            for (auto& rs : ranks_) {
                auto* b = rs.backend;
                const auto& lay = rs.layers[l];
                b->cuCtxSetCurrent_(b->ctx_);
                CUdeviceptr pn = lay.d_post_norm;
                float eps = lay.norm_eps;
                int zc = lay.zero_centered;
                void* fnargs[] = {&rs.d_hidden, &rs.d_delta, &pn, &rs.d_normed, &uM, &uD, &eps, &zc};
                if (b->cuLaunchKernel_(b->f_fused_res_norm_, uM, 1, 1, 256, 1, 1, 0, b->stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
                if (!launch_linear_on_rank(rs, rs.d_normed, lay.w_gate, rs.d_gate, total_tok, false) ||
                    !launch_linear_on_rank(rs, rs.d_normed, lay.w_up,   rs.d_up,   total_tok, false)) return false;
                unsigned int sw_n = static_cast<unsigned int>(total_tok * local_I_);
                void* sargs[] = {&rs.d_gate, &rs.d_up, &sw_n};
                if (b->cuLaunchKernel_(b->f_swiglu_, (sw_n + 255u) / 256u, 1, 1, 256, 1, 1, 0, b->stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
                if (!launch_linear_on_rank(rs, rs.d_gate, lay.w_down, rs.d_delta, total_tok, false)) return false;
            }
            if (!allreduce_delta_locked(total_tok)) return false;

            for (auto& rs : ranks_) {
                auto* b = rs.backend;
                b->cuCtxSetCurrent_(b->ctx_);
                if (l + 1 < L) {
                    CUdeviceptr nn = rs.layers[l + 1].d_in_norm;
                    float eps = rs.layers[l + 1].norm_eps;
                    int zc = rs.layers[l + 1].zero_centered;
                    void* fnargs[] = {&rs.d_hidden, &rs.d_delta, &nn, &rs.d_normed, &uM, &uD, &eps, &zc};
                    if (b->cuLaunchKernel_(b->f_fused_res_norm_, uM, 1, 1, 256, 1, 1, 0, b->stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
                } else {
                    unsigned int res_n = static_cast<unsigned int>(total_tok * H_);
                    void* rargs[] = {&rs.d_hidden, &rs.d_delta, &res_n};
                    if (b->cuLaunchKernel_(b->f_res_add_, (res_n + 255u) / 256u, 1, 1, 256, 1, 1, 0, b->stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
                }
            }
        }

        if (prepare_all_norm) {
            auto* b0 = ranks_[0].backend;
            b0->cuCtxSetCurrent_(b0->ctx_);
            void* nargs[] = {&ranks_[0].d_hidden, &d_final_norm_, &ranks_[0].d_normed, &uM, &uD,
                             &final_norm_eps_, &final_norm_zero_centered_};
            return b0->cuLaunchKernel_(b0->f_rmsnorm_, uM, 1, 1, 256, 1, 1, 0, b0->stream_, nargs, nullptr) == CUDA_SUCCESS;
        }
        if (prepare_last_norm) {
            auto* b0 = ranks_[0].backend;
            b0->cuCtxSetCurrent_(b0->ctx_);
            if (total_tok == B) {
                void* nargs[] = {&ranks_[0].d_hidden, &d_final_norm_, &ranks_[0].d_normed, &uB, &uD,
                                 &final_norm_eps_, &final_norm_zero_centered_};
                return b0->cuLaunchKernel_(b0->f_rmsnorm_, uB, 1, 1, 256, 1, 1, 0, b0->stream_, nargs, nullptr) == CUDA_SUCCESS;
            }
            void* gargs[] = {&ranks_[0].d_hidden, &ranks_[0].d_delta, &ranks_[0].d_last_idx, &uB, &uD};
            if (b0->cuLaunchKernel_(b0->f_gather_last_, (uD + 255u) / 256u, uB, 1, 256, 1, 1, 0,
                                    b0->stream_, gargs, nullptr) != CUDA_SUCCESS) return false;
            void* nargs[] = {&ranks_[0].d_delta, &d_final_norm_, &ranks_[0].d_normed, &uB, &uD,
                             &final_norm_eps_, &final_norm_zero_centered_};
            return b0->cuLaunchKernel_(b0->f_rmsnorm_, uB, 1, 1, 256, 1, 1, 0, b0->stream_, nargs, nullptr) == CUDA_SUCCESS;
        }
        return true;
    }

    void count_forward_ops(std::size_t /*n_tok*/, bool include_lm_head,
                           std::uint64_t& out_ops, std::uint64_t& out_rows) const noexcept {
        std::uint64_t L = static_cast<std::uint64_t>(num_resident_layers());
        out_ops  = L * 7ull;
        out_rows = L * (num_heads_ * head_dim_ + 2ull * num_kv_heads_ * head_dim_ + H_ + 2ull * I_full_ + H_);
        if (include_lm_head && has_lm_head_) {
            out_ops  += 1ull;
            out_rows += static_cast<std::uint64_t>(V_);
        }
    }

    void destroy_locked() noexcept {
        for (std::size_t r = 0; r < ranks_.size(); ++r) {
            auto& rs = ranks_[r];
            auto* b  = rs.backend;
            if (!b || !b->is_available()) continue;
            b->cuCtxSetCurrent_(b->ctx_);
            for (CUdeviceptr p : rs.allocated) if (p) b->cuMemFree_(p);
            rs.allocated.clear();
            auto fp = [&](CUdeviceptr& p) { if (p) { b->cuMemFree_(p); p = 0; } };
            fp(rs.d_dummy_buf); fp(rs.d_kv_k); fp(rs.d_kv_v);
            fp(rs.d_pos_arr); fp(rs.d_seq_offs); fp(rs.d_seq_lens); fp(rs.d_last_idx);
            fp(rs.d_hidden); fp(rs.d_normed); fp(rs.d_delta);
            fp(rs.d_q); fp(rs.d_k); fp(rs.d_v); fp(rs.d_attn_out);
            fp(rs.d_gate); fp(rs.d_up); fp(rs.d_x_q8);
            if (r == 0) {
                fp(d_peer_tmp_); fp(d_logits_); fp(d_logits_f32_);
                fp(d_argmax_vals_); fp(d_argmax_ids_); fp(d_argmax_out_);
            }
        }
        tok_cap_ = 0;
        meta_batch_cap_ = 0;
    }

    void destroy_all() noexcept {
        if (ranks_.empty()) return;
        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto& rs : ranks_) {
            if (rs.backend) locks.emplace_back(rs.backend->mu_);
        }
        destroy_locked();
    }

    std::vector<CudaBackend*> raw_ranks_;
    std::vector<RankState> ranks_;
    std::size_t H_ = 0, I_full_ = 0, local_I_ = 0, V_ = 0;
    std::size_t num_heads_ = 0, num_kv_heads_ = 0, local_nh_ = 0, local_nkv_ = 0;
    std::size_t head_dim_ = 0, rotary_dim_ = 0, max_seq_ = 0, max_batch_ = 1;
    std::size_t local_q_dim_ = 0, local_kv_dim_ = 0;
    bool has_lm_head_ = false, p2p_ready_ = false;
    int  rope_interleaved_ = 0;
    float final_norm_eps_ = 1e-6f;
    int final_norm_zero_centered_ = 0;
    CUdeviceptr d_final_norm_ = 0, d_logits_ = 0, d_logits_f32_ = 0;
    CUdeviceptr d_argmax_vals_ = 0, d_argmax_ids_ = 0, d_argmax_out_ = 0, d_peer_tmp_ = 0;
    CudaDeviceWeight lm_head_;
    std::size_t tok_cap_ = 0, meta_batch_cap_ = 0;
    std::vector<unsigned int> h_pos_tmp_, h_offs_tmp_, h_lens_tmp_, h_last_tmp_;
    std::vector<float> h_ar_f32_;
    std::vector<bf16> h_ar_bf16_;
};

inline Result<std::unique_ptr<IResidentTransformer>> CudaBackend::create_resident_transformer(const ResidentModelDesc& desc) {
    auto eng = std::make_unique<CudaResidentTransformer>(*this);
    auto st  = eng->init(desc);
    if (!st) return std::unexpected(st.error());
    return eng;
}

} // namespace

Result<std::unique_ptr<IResidentTransformer>> create_multi_gpu_resident_transformer(
    std::span<IComputeBackend* const> gpus,
    const ResidentModelDesc& desc)
{
    std::vector<CudaBackend*> cu_ranks;
    cu_ranks.reserve(gpus.size());
    for (auto* b : gpus) {
        if (!b || !b->is_available() || b->kind() != BackendKind::CUDA) {
            return fail(ErrorCode::BackendUnavailable, "All TP ranks must be active CUDA backends");
        }
        cu_ranks.push_back(static_cast<CudaBackend*>(b));
    }
    auto eng = std::make_unique<MultiGpuCudaResidentTransformer>(std::move(cu_ranks));
    auto st  = eng->init(desc);
    if (!st) return std::unexpected(st.error());
    return eng;
}

std::vector<std::unique_ptr<IComputeBackend>> create_all_cuda_backends() {
    std::vector<std::unique_ptr<IComputeBackend>> list;
    int count = 0;
#if defined(_WIN32)
    void* h_cu = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
    auto get_sym = [](void* h, const char* n) -> void* {
        return h ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), n)) : nullptr;
    };
#else
    void* h_cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    auto get_sym = [](void* h, const char* n) -> void* {
        return h ? dlsym(h, n) : nullptr;
    };
#endif
    if (h_cu) {
        auto fn_init = reinterpret_cast<pfn_cuInit>(get_sym(h_cu, "cuInit"));
        auto fn_cnt  = reinterpret_cast<pfn_cuDeviceGetCount>(get_sym(h_cu, "cuDeviceGetCount"));
        if (fn_init && fn_cnt && fn_init(0) == CUDA_SUCCESS) {
            (void)fn_cnt(&count);
        }
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(h_cu));
#else
        dlclose(h_cu);
#endif
    }
    const int n_devs = (count > 0) ? std::min(count, 16) : 1;
    list.reserve(static_cast<std::size_t>(n_devs));
    for (int i = 0; i < n_devs; ++i) {
        list.push_back(std::make_unique<CudaBackend>(i));
    }
    return list;
}

} // namespace drex::hal

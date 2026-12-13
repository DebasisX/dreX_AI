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
using CUgraph     = struct CUgraph_st*;
using CUgraphExec = struct CUgraphExec_st*;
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
inline constexpr int DREX_CUDA_R_16BF                       = 14;
inline constexpr int CUBLAS_COMPUTE_32F                     = 68;
inline constexpr int CUBLAS_GEMM_DEFAULT_TENSOR_OP          = 99;
inline constexpr int CUBLAS_TENSOR_OP_MATH                  = 1;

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

static const char* kCudaDp4aKernelsSrc = R"CU(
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

static const char* kCudaTcGemmKernelsSrc = R"CU(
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

static const char* kCudaResidentKernelsSrc = R"CU(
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
    float eps, int zero_centered, int has_qn, int has_kn)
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

    for (unsigned int d = tid; d < half; d += 64u) {
        float x0 = bf16_to_f32(qh[d]);
        float x1 = bf16_to_f32(qh[d + half]);
        float c  = cs[d], s = sn[d];
        qh[d]        = f32_to_bf16(x0 * c - x1 * s);
        qh[d + half] = f32_to_bf16(x1 * c + x0 * s);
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
        for (unsigned int d = tid; d < half; d += 64u) {
            float x0 = bf16_to_f32(kh[d]);
            float x1 = bf16_to_f32(kh[d + half]);
            float c  = cs[d], s = sn[d];
            K_cache[dst_off + d]        = f32_to_bf16(x0 * c - x1 * s);
            K_cache[dst_off + d + half] = f32_to_bf16(x1 * c + x0 * s);
        }
        for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) {
            K_cache[dst_off + d] = kh[d];
        }
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            V_cache[dst_off + d] = vh[d];
        }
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

inline std::string build_cuda_kernel_source() {
    std::string src;
    src.reserve(40000);
    src += kCudaKernelsSrc;
    src += kCudaDp4aKernelsSrc;
    src += kCudaTcGemmKernelsSrc;
    src += kCudaResidentKernelsSrc;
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
        caps_.supports_tensor_cores = (cc_maj >= 8);
        cc_major_                   = cc_maj;

        if (cuCtxCreate_(&ctx_, 0, dev_) != CUDA_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "cuCtxCreate failed");
        }
        if (cuStreamCreate_(&stream_, 0) != CUDA_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "cuStreamCreate failed");
        }

        // Compile embedded CUDA kernels to PTX via NVRTC (with PTX ISA fallback for newer GPUs like Blackwell sm_120)
        std::string native_arch = "compute_" + std::to_string(cc_maj) + std::to_string(cc_min);
        const std::vector<std::string> arch_candidates = {native_arch, "compute_89", "compute_80", "compute_75"};
        const std::string kernel_src = build_cuda_kernel_source();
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
        cuModuleGetFunction_(&f_bf16_tiled_, mod_, "drex_gemm_bf16_tiled");
        cuModuleGetFunction_(&f_q8_, mod_, "drex_gemm_q8_0");
        cuModuleGetFunction_(&f_q4_, mod_, "drex_gemm_q4_0");
        cuModuleGetFunction_(&f_q5_0_, mod_, "drex_gemm_q5_0");
        cuModuleGetFunction_(&f_q4_k_, mod_, "drex_gemm_q4_k");
        cuModuleGetFunction_(&f_q6_k_, mod_, "drex_gemm_q6_k");
        cuModuleGetFunction_(&f_flash_gqa_, mod_, "drex_flash_gqa_bf16");

        cuModuleGetFunction_(&f_quant_x_q8_, mod_, "drex_quantize_x_q8_1");
        cuModuleGetFunction_(&f_q8_dp4a_, mod_, "drex_gemv_q8_0_dp4a");
        cuModuleGetFunction_(&f_q4_dp4a_, mod_, "drex_gemv_q4_0_dp4a");
        cuModuleGetFunction_(&f_q5_0_dp4a_, mod_, "drex_gemv_q5_0_dp4a");
        cuModuleGetFunction_(&f_q4_k_dp4a_, mod_, "drex_gemv_q4_k_dp4a");
        cuModuleGetFunction_(&f_q6_k_dp4a_, mod_, "drex_gemv_q6_k_dp4a");

        cuModuleGetFunction_(&f_tc_bf16_, mod_, "drex_tc_gemm_bf16");
        cuModuleGetFunction_(&f_tc_q8_, mod_, "drex_tc_gemm_q8_0");
        cuModuleGetFunction_(&f_tc_q4_, mod_, "drex_tc_gemm_q4_0");
        cuModuleGetFunction_(&f_tc_q5_0_, mod_, "drex_tc_gemm_q5_0");
        cuModuleGetFunction_(&f_tc_q4_k_, mod_, "drex_tc_gemm_q4_k");
        cuModuleGetFunction_(&f_tc_q6_k_, mod_, "drex_tc_gemm_q6_k");

        cuModuleGetFunction_(&f_dequant_q8_, mod_, "drex_dequant_q8_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4_, mod_, "drex_dequant_q4_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q5_0_, mod_, "drex_dequant_q5_0_to_bf16");
        cuModuleGetFunction_(&f_dequant_q4_k_, mod_, "drex_dequant_q4_k_to_bf16");
        cuModuleGetFunction_(&f_dequant_q6_k_, mod_, "drex_dequant_q6_k_to_bf16");
        cuModuleGetFunction_(&f_add_bias_bf16_, mod_, "drex_add_bias_bf16");

        cuModuleGetFunction_(&f_rmsnorm_, mod_, "drex_rmsnorm_bf16");
        cuModuleGetFunction_(&f_fused_res_norm_, mod_, "drex_fused_res_rmsnorm_bf16");
        cuModuleGetFunction_(&f_res_add_, mod_, "drex_residual_add_bf16");
        cuModuleGetFunction_(&f_rope_kv_, mod_, "drex_rope_kv_scatter_bf16");
        cuModuleGetFunction_(&f_flash_gqa_res_, mod_, "drex_flash_gqa_resident_bf16");
        cuModuleGetFunction_(&f_swiglu_, mod_, "drex_swiglu_inplace_bf16");
        cuModuleGetFunction_(&f_gather_last_, mod_, "drex_gather_last_rows_bf16");
        cuModuleGetFunction_(&f_argmax_s1_, mod_, "drex_argmax_stage1_bf16");
        cuModuleGetFunction_(&f_argmax_s2_, mod_, "drex_argmax_stage2");
        cuModuleGetFunction_(&f_bf16_to_f32_, mod_, "drex_bf16_to_f32");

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
        const bool can_tc = (desc.M >= 8 && cc_major_ >= 8 && (desc.K % 32) == 0);
        const bool can_dp4a = (desc.M <= 4 && (desc.K % 32) == 0 && f_quant_x_q8_ != nullptr);
        bool use_dp4a = false;
        bool use_tc   = false;
        CUfunction fn = nullptr;

        if (desc.weight->format == WeightFormat::BF16) {
            if (can_tc && f_tc_bf16_) { fn = f_tc_bf16_; use_tc = true; }
            else                      { fn = (desc.M >= 8 && f_bf16_tiled_) ? f_bf16_tiled_ : f_bf16_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q8_0) {
            if (can_dp4a && f_q8_dp4a_) { fn = f_q8_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q8_) { fn = f_tc_q8_; use_tc = true; }
            else                         { fn = f_q8_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_0) {
            if (can_dp4a && f_q4_dp4a_) { fn = f_q4_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q4_) { fn = f_tc_q4_; use_tc = true; }
            else                         { fn = f_q4_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_0) {
            if (can_dp4a && f_q5_0_dp4a_) { fn = f_q5_0_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q5_0_) { fn = f_tc_q5_0_; use_tc = true; }
            else                           { fn = f_q5_0_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_K && (desc.K % 256) == 0) {
            if (can_dp4a && f_q4_k_dp4a_) { fn = f_q4_k_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q4_k_) { fn = f_tc_q4_k_; use_tc = true; }
            else                           { fn = f_q4_k_; }
        } else if (desc.weight->format == WeightFormat::GGUF_Q6_K && (desc.K % 256) == 0) {
            if (can_dp4a && f_q6_k_dp4a_) { fn = f_q6_k_dp4a_; use_dp4a = true; }
            else if (can_tc && f_tc_q6_k_) { fn = f_tc_q6_k_; use_tc = true; }
            else                           { fn = f_q6_k_; }
        } else {
            return fail(ErrorCode::UnsupportedDtype, "CUDA supports BF16 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K");
        }

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);

        const std::size_t x_bytes    = desc.M * desc.K * sizeof(bf16);
        const std::size_t x_q8_bytes = use_dp4a ? (desc.M * (desc.K / 32) * 40u) : 0u;
        const std::size_t b_bytes    = desc.bias_f32 ? desc.N_total * sizeof(float) : 16u;
        const std::size_t y_bytes    = desc.M * desc.row_count * sizeof(bf16);
        if (!ensure_scratch(x_bytes, b_bytes, y_bytes, x_q8_bytes)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch allocation failed");
        }

        auto st = std::make_unique<CudaTicketState>();
        st->dX = scratch_x_;
        st->dB = scratch_b_;
        st->dY = scratch_y_;
        cuMemcpyHtoDAsync_(st->dX, desc.input_x, x_bytes, stream_);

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
            cuMemcpyHtoDAsync_(st->dW, desc.weight->ptr + off, len, stream_);
        }

        int hb = desc.bias_f32 ? 1 : 0;
        if (hb) {
            cuMemcpyHtoDAsync_(st->dB, desc.bias_f32, b_bytes, stream_);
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
                                  fn, use_tc, use_dp4a)) {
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
            if (st->M == 1) {
                cuMemcpyDtoHAsync_(st->dst_y + st->row_begin, st->dY, st->row_count * sizeof(bf16), stream_);
                r = cuStreamSynchronize_(stream_);
            } else {
                const std::size_t elems = st->M * st->row_count;
                if (host_y_stage_.size() < elems) host_y_stage_.resize(elems);
                cuMemcpyDtoHAsync_(host_y_stage_.data(), st->dY, elems * sizeof(bf16), stream_);
                r = cuStreamSynchronize_(stream_);
                if (r == CUDA_SUCCESS) {
                    for (std::size_t m = 0; m < st->M; ++m) {
                        std::memcpy(st->dst_y + m * st->N_total + st->row_begin,
                                    host_y_stage_.data() + m * st->row_count,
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

    friend class CudaResidentTransformer;
    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(const ResidentModelDesc& desc) override;

private:
    static bool slice_bytes(const QuantLinearWeight& W, std::size_t rb, std::size_t rc,
                            std::size_t& off, std::size_t& len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16)      { off = rb * K * 2; len = rc * K * 2; return true; }
        if (W.format == WeightFormat::GGUF_Q8_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q5_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 22; len = rc * nb * 22; return true; }
        if (W.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 144; len = rc * nb * 144; return true; }
        if (W.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 210; len = rc * nb * 210; return true; }
        return false;
    }

    static bool supports_linear_weight(const QuantLinearWeight& W) noexcept {
        if (!W.ptr || W.rows == 0 || W.cols == 0) return false;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::GGUF_Q8_0 ||
            W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q5_0) {
            return true;
        }
        if ((W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K) && (W.cols % 256) == 0) {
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
                              std::size_t row_begin, bool has_bias) noexcept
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
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if (has_bias && dB && f_add_bias_bf16_) {
            unsigned int uM  = static_cast<unsigned int>(M);
            unsigned int uN  = static_cast<unsigned int>(N_ldc);
            unsigned int uRb = static_cast<unsigned int>(row_begin);
            unsigned long long tot = static_cast<unsigned long long>(M) * N_ldc;
            void* bargs[] = {&dY_sub, &dB, &uM, &uN, &uRb};
            if (cuLaunchKernel_(f_add_bias_bf16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                1, 1, 256, 1, 1, 0, stream_, bargs, nullptr) != CUDA_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    bool dispatch_gemm_locked(CUdeviceptr dX_arg, WeightFormat fmt, CUdeviceptr dW, CUdeviceptr dB, CUdeviceptr dY,
                              std::size_t M, std::size_t N_slice, std::size_t K, std::size_t row_begin,
                              bool has_bias, CUfunction fn, bool use_tc, bool use_dp4a) noexcept
    {
        if (cublas_ready_ && fmt == WeightFormat::BF16 && M >= 8) {
            if (run_cublas_bf16_gemm(dX_arg, dW, dB, dY, M, N_slice, N_slice, K, row_begin, has_bias)) {
                return true;
            }
        }

        if (cublas_ready_ && M >= 64 && fmt != WeightFormat::BF16 && (K % 32) == 0) {
            CUfunction dfn = nullptr;
            std::size_t row_bytes = 0;
            if (fmt == WeightFormat::GGUF_Q8_0)      { dfn = f_dequant_q8_;   row_bytes = (K / 32) * 34ull; }
            else if (fmt == WeightFormat::GGUF_Q4_0) { dfn = f_dequant_q4_;   row_bytes = (K / 32) * 18ull; }
            else if (fmt == WeightFormat::GGUF_Q5_0) { dfn = f_dequant_q5_0_; row_bytes = (K / 32) * 22ull; }
            else if (fmt == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { dfn = f_dequant_q4_k_; row_bytes = (K / 256) * 144ull; }
            else if (fmt == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { dfn = f_dequant_q6_k_; row_bytes = (K / 256) * 210ull; }

            if (dfn && row_bytes > 0) {
                const std::size_t max_chunk = std::min<std::size_t>(N_slice, 8192u);
                if (ensure_w_bf16_scratch(max_chunk * K * sizeof(bf16))) {
                    bool ok = true;
                    unsigned int uK = static_cast<unsigned int>(K);
                    for (std::size_t n0 = 0; n0 < N_slice; n0 += max_chunk) {
                        const std::size_t nc = std::min(max_chunk, N_slice - n0);
                        CUdeviceptr dW_sub   = dW + n0 * row_bytes;
                        unsigned int uNc     = static_cast<unsigned int>(nc);
                        unsigned long long n_threads = static_cast<unsigned long long>(nc) * (K >> 5) * 8ull;
                        void* dargs[] = {&dW_sub, &scratch_w_bf16_, &uNc, &uK};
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
        void* args[]     = {&dX_arg, &dW, &dB, &dY, &uM, &uNs, &uK, &uRb, &hb};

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
        } else if (fn == f_bf16_tiled_) {
            bx = 16u; by = 16u;
            gx = (uNs + 15u) / 16u;
            gy = (uM + 15u) / 16u;
        }
        return cuLaunchKernel_(fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr) == CUDA_SUCCESS;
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
                                   reinterpret_cast<LPCSTR>(&create_cuda_backend), &hm) &&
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
        h_cu_    = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        const char* nvrtcs[] = {"libnvrtc.so.12", "libnvrtc.so", "./lib/libnvrtc.so.12", "./lib/libnvrtc.so"};
        for (const char* n : nvrtcs) {
            h_nvrtc_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (h_nvrtc_) break;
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
        cuMemcpyDtoDAsync_       = reinterpret_cast<pfn_cuMemcpyDtoDAsync_v2>(sym(h_cu_, "cuMemcpyDtoDAsync_v2"));
        cuStreamBeginCapture_    = reinterpret_cast<pfn_cuStreamBeginCapture_v2>(sym(h_cu_, "cuStreamBeginCapture_v2"));
        cuStreamEndCapture_      = reinterpret_cast<pfn_cuStreamEndCapture>(sym(h_cu_, "cuStreamEndCapture"));
        cuGraphInstantiateFlags_ = reinterpret_cast<pfn_cuGraphInstantiateFlags>(sym(h_cu_, "cuGraphInstantiateWithFlags"));
        cuGraphInstantiate_v2_   = reinterpret_cast<pfn_cuGraphInstantiate_v2>(sym(h_cu_, "cuGraphInstantiate_v2"));
        cuGraphLaunch_           = reinterpret_cast<pfn_cuGraphLaunch>(sym(h_cu_, "cuGraphLaunch"));
        cuGraphExecDestroy_      = reinterpret_cast<pfn_cuGraphExecDestroy>(sym(h_cu_, "cuGraphExecDestroy"));
        cuGraphDestroy_          = reinterpret_cast<pfn_cuGraphDestroy>(sym(h_cu_, "cuGraphDestroy"));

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
                                   reinterpret_cast<LPCSTR>(&create_cuda_backend), &hm) &&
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
        for (const char* n : {"libcublas.so.13", "libcublas.so.12", "libcublas.so",
                              "./lib/libcublas.so.13", "./lib/libcublas.so.12"}) {
            h_cublas_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (h_cublas_) break;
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
        if (cublas_ && cublasDestroy_v2_) { cublasDestroy_v2_(cublas_); cublas_ = nullptr; }
        cublas_ready_ = false;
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
    cublasHandle_t cublas_ = nullptr;
    bool cublas_ready_ = false;
    AcceleratorCaps caps_;
    bool available_ = false;
    int cc_major_   = 7;
    CUdevice   dev_    = 0;
    CUcontext  ctx_    = nullptr;
    CUstream   stream_ = nullptr;
    CUmodule   mod_    = nullptr;
    CUfunction f_nop_  = nullptr, f_bw_ = nullptr, f_bf16_ = nullptr, f_bf16_tiled_ = nullptr;
    CUfunction f_q8_   = nullptr, f_q4_ = nullptr, f_q5_0_ = nullptr, f_q4_k_ = nullptr, f_q6_k_ = nullptr;
    CUfunction f_flash_gqa_ = nullptr;
    CUfunction f_quant_x_q8_ = nullptr;
    CUfunction f_q8_dp4a_ = nullptr, f_q4_dp4a_ = nullptr, f_q5_0_dp4a_ = nullptr, f_q4_k_dp4a_ = nullptr, f_q6_k_dp4a_ = nullptr;
    CUfunction f_tc_bf16_ = nullptr, f_tc_q8_ = nullptr, f_tc_q4_ = nullptr, f_tc_q5_0_ = nullptr, f_tc_q4_k_ = nullptr, f_tc_q6_k_ = nullptr;
    CUfunction f_dequant_q8_ = nullptr, f_dequant_q4_ = nullptr, f_dequant_q5_0_ = nullptr, f_dequant_q4_k_ = nullptr, f_dequant_q6_k_ = nullptr;
    CUfunction f_add_bias_bf16_ = nullptr;
    CUfunction f_rmsnorm_ = nullptr, f_fused_res_norm_ = nullptr, f_res_add_ = nullptr;
    CUfunction f_rope_kv_ = nullptr, f_flash_gqa_res_ = nullptr, f_swiglu_ = nullptr;
    CUfunction f_gather_last_ = nullptr, f_argmax_s1_ = nullptr, f_argmax_s2_ = nullptr, f_bf16_to_f32_ = nullptr;
    CUdeviceptr scratch_x_ = 0, scratch_x_q8_ = 0, scratch_b_ = 0, scratch_y_ = 0, scratch_w_bf16_ = 0;
    std::size_t scratch_x_cap_ = 0, scratch_x_q8_cap_ = 0, scratch_b_cap_ = 0, scratch_y_cap_ = 0, scratch_w_bf16_cap_ = 0;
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
};

struct CudaDeviceWeight {
    CUdeviceptr  dW = 0;
    CUdeviceptr  dB = 0;
    WeightFormat fmt = WeightFormat::BF16;
    std::size_t  N = 0;
    std::size_t  K = 0;
    bool         has_bias = false;
};

struct CudaResidentLayer {
    CUdeviceptr d_in_norm   = 0;
    CUdeviceptr d_post_norm = 0;
    CUdeviceptr d_q_norm    = 0;
    CUdeviceptr d_k_norm    = 0;
    float       norm_eps    = 1e-6f;
    int         zero_centered = 0;
    int         has_qn      = 0;
    int         has_kn      = 0;
    CudaDeviceWeight wq, wk, wv, wo;
    CudaDeviceWeight w_gate, w_up, w_down;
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
        q_dim_        = num_heads_ * head_dim_;
        kv_dim_       = num_kv_heads_ * head_dim_;

        if (parent_.cuMemAlloc_(&d_dummy_buf_, 64) != CUDA_SUCCESS) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA dummy alloc failed");
        }

        auto alloc_and_copy = [&](const void* src, std::size_t bytes, CUdeviceptr& dst) -> bool {
            if (!src || bytes == 0) { dst = 0; return true; }
            if (parent_.cuMemAlloc_(&dst, bytes) != CUDA_SUCCESS) return false;
            allocated_.push_back(dst);
            if (parent_.cuMemcpyHtoDAsync_(dst, src, bytes, parent_.stream_) != CUDA_SUCCESS) return false;
            return true;
        };

        auto upload_weight = [&](const QuantLinearWeight& W, const float* bias, CudaDeviceWeight& out) -> bool {
            if (!CudaBackend::supports_linear_weight(W)) return false;
            std::size_t off = 0, len = 0;
            if (!CudaBackend::slice_bytes(W, 0, W.rows, off, len)) return false;
            if (!alloc_and_copy(W.ptr + off, len, out.dW)) return false;
            out.fmt      = W.format;
            out.N        = W.rows;
            out.K        = W.cols;
            out.has_bias = (bias != nullptr);
            if (bias) {
                if (!alloc_and_copy(bias, W.rows * sizeof(float), out.dB)) return false;
            } else {
                out.dB = d_dummy_buf_;
            }
            return true;
        };

        const std::size_t table_bytes = max_seq_ * (rotary_dim_ / 2) * sizeof(float);
        if (!alloc_and_copy(desc.cos_table, table_bytes, d_cos_tbl_) ||
            !alloc_and_copy(desc.sin_table, table_bytes, d_sin_tbl_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA RoPE table upload failed");
        }

        layers_.resize(desc.layers.size());
        for (std::size_t i = 0; i < desc.layers.size(); ++i) {
            const auto& src = desc.layers[i];
            auto& dst       = layers_[i];
            dst.norm_eps      = src.norm_eps;
            dst.zero_centered = src.norm_zero_centered ? 1 : 0;
            dst.has_qn        = (src.q_norm_w != nullptr) ? 1 : 0;
            dst.has_kn        = (src.k_norm_w != nullptr) ? 1 : 0;

            if (!alloc_and_copy(src.in_norm_w, H_ * sizeof(bf16), dst.d_in_norm) ||
                !alloc_and_copy(src.post_norm_w, H_ * sizeof(bf16), dst.d_post_norm)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA norm upload failed");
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

            if (!upload_weight(src.wq, src.bq, dst.wq) ||
                !upload_weight(src.wk, src.bk, dst.wk) ||
                !upload_weight(src.wv, src.bv, dst.wv) ||
                !upload_weight(src.wo, nullptr, dst.wo) ||
                !upload_weight(src.w_gate, nullptr, dst.w_gate) ||
                !upload_weight(src.w_up,   nullptr, dst.w_up) ||
                !upload_weight(src.w_down, nullptr, dst.w_down)) {
                destroy_locked();
                return fail(ErrorCode::OutOfDeviceMemory, "CUDA resident layer weight upload failed");
            }
        }

        has_lm_head_ = desc.has_lm_head;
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

        parent_.cuStreamSynchronize_(parent_.stream_);
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return layers_.size(); }
    bool        has_lm_head() const noexcept override { return has_lm_head_; }
    bool        graph_enabled() const noexcept override { return graph_exec_ != nullptr; }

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
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(seq_len)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }

        parent_.cuMemcpyHtoDAsync_(d_hidden_, hidden_in, seq_len * H_ * sizeof(bf16), parent_.stream_);
        unsigned int u_past = static_cast<unsigned int>(past_len);
        parent_.cuMemcpyHtoDAsync_(d_pos_arr_, &u_past, sizeof(unsigned int), parent_.stream_);

        out_linear_ops  = 0;
        out_linear_rows = 0;

        if (seq_len == 1) {
            if (graph_exec_) {
                if (parent_.cuGraphLaunch_(graph_exec_, parent_.stream_) != CUDA_SUCCESS) {
                    invalidate_graph_locked();
                    graph_capture_failed_ = true;
                    if (!enqueue_forward_greedy_ops(1, 1)) {
                        return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
                    }
                }
            } else if (decode_warmup_done_ && !graph_capture_failed_ && parent_.caps_.supports_graph_exec) {
                CUgraph g = nullptr;
                if (parent_.cuStreamBeginCapture_(parent_.stream_, 0) == CUDA_SUCCESS &&
                    enqueue_forward_greedy_ops(1, 1) &&
                    parent_.cuStreamEndCapture_(parent_.stream_, &g) == CUDA_SUCCESS && g != nullptr) {
                    CUgraphExec ge = nullptr;
                    CUresult ir = parent_.cuGraphInstantiateFlags_
                        ? parent_.cuGraphInstantiateFlags_(&ge, g, 0ULL)
                        : parent_.cuGraphInstantiate_v2_(&ge, g, nullptr, nullptr, 0);
                    parent_.cuGraphDestroy_(g);
                    if (ir == CUDA_SUCCESS && ge != nullptr) {
                        graph_exec_ = ge;
                        if (parent_.cuGraphLaunch_(graph_exec_, parent_.stream_) != CUDA_SUCCESS) {
                            invalidate_graph_locked();
                            graph_capture_failed_ = true;
                            if (!enqueue_forward_greedy_ops(1, 1)) {
                                return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
                            }
                        }
                    } else {
                        graph_capture_failed_ = true;
                        if (!enqueue_forward_greedy_ops(1, 1)) {
                            return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
                        }
                    }
                } else {
                    if (g) parent_.cuGraphDestroy_(g);
                    graph_capture_failed_ = true;
                    if (!enqueue_forward_greedy_ops(1, 1)) {
                        return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
                    }
                }
            } else {
                if (!enqueue_forward_greedy_ops(1, 1)) {
                    return fail(ErrorCode::DeviceLost, "CUDA resident forward failed");
                }
                decode_warmup_done_ = true;
            }
            count_forward_ops(1, true, out_linear_ops, out_linear_rows);
        } else {
            unsigned int u_off = 0u, u_len = static_cast<unsigned int>(seq_len), u_last = static_cast<unsigned int>(seq_len - 1);
            parent_.cuMemcpyHtoDAsync_(d_seq_offs_, &u_off, sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_seq_lens_, &u_len, sizeof(unsigned int), parent_.stream_);
            parent_.cuMemcpyHtoDAsync_(d_last_idx_, &u_last, sizeof(unsigned int), parent_.stream_);
            if (!enqueue_forward_greedy_ops(seq_len, 1)) {
                return fail(ErrorCode::DeviceLost, "CUDA resident prefill failed");
            }
            count_forward_ops(1, true, out_linear_ops, out_linear_rows);
        }

        unsigned int tok = 0;
        parent_.cuMemcpyDtoHAsync_(&tok, d_argmax_out_, sizeof(unsigned int), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA resident sync failed");
        }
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
        for (std::size_t s : seq_lens) total_tok += s;
        if (total_tok == 0) return std::vector<std::size_t>{};

        if (auto st = ensure_batch_capacity(B); !st) return std::unexpected(st.error());

        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_forward_greedy_ops(total_tok, B)) {
            return fail(ErrorCode::DeviceLost, "CUDA resident batch greedy failed");
        }
        count_forward_ops(B, true, out_linear_ops, out_linear_rows);

        std::vector<unsigned int> h_toks(B, 0u);
        parent_.cuMemcpyDtoHAsync_(h_toks.data(), d_argmax_out_, B * sizeof(unsigned int), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA resident batch sync failed");
        }
        std::vector<std::size_t> out(B);
        for (std::size_t b = 0; b < B; ++b) out[b] = static_cast<std::size_t>(h_toks[b]);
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

        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_and_final_norm(total_tok, B)) {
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
        parent_.cuMemcpyDtoHAsync_(logits_out, d_logits_f32_, B * V_ * sizeof(float), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA logits sync failed");
        }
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

        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        if (!ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "CUDA scratch resize failed");
        }

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_only(total_tok, B, false)) {
            return fail(ErrorCode::DeviceLost, "CUDA resident forward_layers failed");
        }
        parent_.cuMemcpyDtoHAsync_(hidden_out, d_hidden_, total_tok * H_ * sizeof(bf16), parent_.stream_);
        if (parent_.cuStreamSynchronize_(parent_.stream_) != CUDA_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "CUDA forward_layers sync failed");
        }
        count_forward_ops(B, false, out_linear_ops, out_linear_rows);
        return {};
    }

private:
    void invalidate_graph_locked() noexcept {
        if (graph_exec_ && parent_.cuGraphExecDestroy_) {
            parent_.cuGraphExecDestroy_(graph_exec_);
            graph_exec_ = nullptr;
        }
    }

    bool alloc_kv_buffers(std::size_t batch_cap) noexcept {
        if (d_kv_k_) { parent_.cuMemFree_(d_kv_k_); d_kv_k_ = 0; }
        if (d_kv_v_) { parent_.cuMemFree_(d_kv_v_); d_kv_v_ = 0; }
        const std::size_t bytes = batch_cap * layers_.size() * num_kv_heads_ * max_seq_ * head_dim_ * sizeof(bf16);
        if (parent_.cuMemAlloc_(&d_kv_k_, bytes) != CUDA_SUCCESS) return false;
        if (parent_.cuMemAlloc_(&d_kv_v_, bytes) != CUDA_SUCCESS) {
            parent_.cuMemFree_(d_kv_k_);
            d_kv_k_ = 0;
            return false;
        }
        return true;
    }

    bool ensure_batch_meta_locked(std::size_t batch_cap) noexcept {
        if (batch_cap <= meta_batch_cap_) return true;
        if (d_pos_arr_)  { parent_.cuMemFree_(d_pos_arr_);  d_pos_arr_ = 0; }
        if (d_seq_offs_) { parent_.cuMemFree_(d_seq_offs_); d_seq_offs_ = 0; }
        if (d_seq_lens_) { parent_.cuMemFree_(d_seq_lens_); d_seq_lens_ = 0; }
        if (d_last_idx_) { parent_.cuMemFree_(d_last_idx_); d_last_idx_ = 0; }
        if (d_logits_)     { parent_.cuMemFree_(d_logits_);     d_logits_ = 0; }
        if (d_logits_f32_) { parent_.cuMemFree_(d_logits_f32_); d_logits_f32_ = 0; }
        if (d_argmax_vals_) { parent_.cuMemFree_(d_argmax_vals_); d_argmax_vals_ = 0; }
        if (d_argmax_ids_)  { parent_.cuMemFree_(d_argmax_ids_);  d_argmax_ids_ = 0; }
        if (d_argmax_out_)  { parent_.cuMemFree_(d_argmax_out_);  d_argmax_out_ = 0; }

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
        if (d_hidden_)   { parent_.cuMemFree_(d_hidden_);   d_hidden_ = 0; }
        if (d_normed_)   { parent_.cuMemFree_(d_normed_);   d_normed_ = 0; }
        if (d_delta_)    { parent_.cuMemFree_(d_delta_);    d_delta_ = 0; }
        if (d_q_)        { parent_.cuMemFree_(d_q_);        d_q_ = 0; }
        if (d_k_)        { parent_.cuMemFree_(d_k_);        d_k_ = 0; }
        if (d_v_)        { parent_.cuMemFree_(d_v_);        d_v_ = 0; }
        if (d_attn_out_) { parent_.cuMemFree_(d_attn_out_); d_attn_out_ = 0; }
        if (d_gate_)     { parent_.cuMemFree_(d_gate_);     d_gate_ = 0; }
        if (d_up_)       { parent_.cuMemFree_(d_up_);       d_up_ = 0; }
        if (d_x_q8_)     { parent_.cuMemFree_(d_x_q8_);     d_x_q8_ = 0; }

        const std::size_t q8_kmax = std::max({H_, I_, q_dim_});
        if (parent_.cuMemAlloc_(&d_hidden_,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_normed_,   tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_delta_,    tok_need * H_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_q_,        tok_need * q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_k_,        tok_need * kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_v_,        tok_need * kv_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_attn_out_, tok_need * q_dim_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_gate_,     tok_need * I_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_up_,       tok_need * I_ * sizeof(bf16)) != CUDA_SUCCESS ||
            parent_.cuMemAlloc_(&d_x_q8_,     tok_need * ((q8_kmax + 31) / 32) * 40u) != CUDA_SUCCESS) {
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

    bool enqueue_linear(CUdeviceptr dX, const CudaDeviceWeight& W, CUdeviceptr dY,
                        std::size_t M, bool x_is_prequantized) noexcept
    {
        const bool can_tc   = (M >= 8 && parent_.cc_major_ >= 8 && (W.K % 32) == 0);
        const bool can_dp4a = (M <= 4 && (W.K % 32) == 0 && parent_.f_quant_x_q8_ != nullptr && W.fmt != WeightFormat::BF16);
        bool use_dp4a = false;
        bool use_tc   = false;
        CUfunction fn = nullptr;

        if (W.fmt == WeightFormat::BF16) {
            if (can_tc && parent_.f_tc_bf16_) { fn = parent_.f_tc_bf16_; use_tc = true; }
            else                              { fn = (M >= 8 && parent_.f_bf16_tiled_) ? parent_.f_bf16_tiled_ : parent_.f_bf16_; }
        } else if (W.fmt == WeightFormat::GGUF_Q8_0) {
            if (can_dp4a && parent_.f_q8_dp4a_) { fn = parent_.f_q8_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q8_) { fn = parent_.f_tc_q8_; use_tc = true; }
            else                                 { fn = parent_.f_q8_; }
        } else if (W.fmt == WeightFormat::GGUF_Q4_0) {
            if (can_dp4a && parent_.f_q4_dp4a_) { fn = parent_.f_q4_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q4_) { fn = parent_.f_tc_q4_; use_tc = true; }
            else                                 { fn = parent_.f_q4_; }
        } else if (W.fmt == WeightFormat::GGUF_Q5_0) {
            if (can_dp4a && parent_.f_q5_0_dp4a_) { fn = parent_.f_q5_0_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q5_0_) { fn = parent_.f_tc_q5_0_; use_tc = true; }
            else                                   { fn = parent_.f_q5_0_; }
        } else if (W.fmt == WeightFormat::GGUF_Q4_K) {
            if (can_dp4a && parent_.f_q4_k_dp4a_) { fn = parent_.f_q4_k_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q4_k_) { fn = parent_.f_tc_q4_k_; use_tc = true; }
            else                                   { fn = parent_.f_q4_k_; }
        } else if (W.fmt == WeightFormat::GGUF_Q6_K) {
            if (can_dp4a && parent_.f_q6_k_dp4a_) { fn = parent_.f_q6_k_dp4a_; use_dp4a = true; }
            else if (can_tc && parent_.f_tc_q6_k_) { fn = parent_.f_tc_q6_k_; use_tc = true; }
            else                                   { fn = parent_.f_q6_k_; }
        }
        if (!fn) return false;

        CUdeviceptr dX_arg = dX;
        if (use_dp4a) {
            if (!x_is_prequantized && !enqueue_quant_x(dX, M, W.K)) return false;
            dX_arg = d_x_q8_;
        }

        return parent_.dispatch_gemm_locked(dX_arg, W.fmt, W.dW, W.dB, dY,
                                            M, W.N, W.K, 0, W.has_bias, fn, use_tc, use_dp4a);
    }

    bool enqueue_layers_only(std::size_t total_tok, std::size_t B, bool fuse_tail_final_norm) noexcept {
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

        {
            CUdeviceptr gn = layers_[0].d_in_norm;
            float eps      = layers_[0].norm_eps;
            int zc         = layers_[0].zero_centered;
            void* nargs[]  = {&d_hidden_, &gn, &d_normed_, &uM, &uD, &eps, &zc};
            if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_, uM, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
        }

        for (std::size_t l = 0; l < L; ++l) {
            const auto& lay = layers_[l];
            if (preq_h && (lay.wq.fmt != WeightFormat::BF16 || lay.wk.fmt != WeightFormat::BF16 || lay.wv.fmt != WeightFormat::BF16)) {
                if (!enqueue_quant_x(d_normed_, total_tok, H_)) return false;
            }
            if (!enqueue_linear(d_normed_, lay.wq, d_q_, total_tok, preq_h) ||
                !enqueue_linear(d_normed_, lay.wk, d_k_, total_tok, preq_h) ||
                !enqueue_linear(d_normed_, lay.wv, d_v_, total_tok, preq_h)) {
                return false;
            }

            {
                unsigned int u_li = static_cast<unsigned int>(l);
                CUdeviceptr qn = lay.d_q_norm, kn = lay.d_k_norm;
                float eps = lay.norm_eps;
                int zc = lay.zero_centered, hqn = lay.has_qn, hkn = lay.has_kn;
                void* rargs[] = {&d_q_, &d_k_, &d_v_, &d_kv_k_, &d_kv_v_, &qn, &kn, &d_cos_tbl_, &d_sin_tbl_,
                                 &d_pos_arr_, &d_seq_offs_, &d_seq_lens_, &uB, &uM, &u_nh, &u_nk, &u_hd,
                                 &u_rd, &u_ms, &u_li, &u_nl, &eps, &zc, &hqn, &hkn};
                if (parent_.cuLaunchKernel_(parent_.f_rope_kv_, u_nh, uM, 1, 64, 1, 1, 0,
                                            parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
            }

            {
                unsigned int u_li = static_cast<unsigned int>(l);
                void* aargs[] = {&d_q_, &d_kv_k_, &d_kv_v_, &d_attn_out_, &d_pos_arr_, &d_seq_offs_, &d_seq_lens_,
                                 &uB, &uM, &u_nh, &u_nk, &u_hd, &u_ms, &u_li, &u_nl, &attn_scale};
                if (parent_.cuLaunchKernel_(parent_.f_flash_gqa_res_, u_nh, uM, 1, 64, 1, 1, 0,
                                            parent_.stream_, aargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (!enqueue_linear(d_attn_out_, lay.wo, d_delta_, total_tok, false)) return false;

            {
                CUdeviceptr pn = lay.d_post_norm;
                float eps = lay.norm_eps;
                int zc    = lay.zero_centered;
                void* fnargs[] = {&d_hidden_, &d_delta_, &pn, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(parent_.f_fused_res_norm_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (preq_h && (lay.w_gate.fmt != WeightFormat::BF16 || lay.w_up.fmt != WeightFormat::BF16)) {
                if (!enqueue_quant_x(d_normed_, total_tok, H_)) return false;
            }
            if (!enqueue_linear(d_normed_, lay.w_gate, d_gate_, total_tok, preq_h) ||
                !enqueue_linear(d_normed_, lay.w_up,   d_up_,   total_tok, preq_h)) {
                return false;
            }

            {
                unsigned int sw_n = static_cast<unsigned int>(total_tok * I_);
                void* sargs[] = {&d_gate_, &d_up_, &sw_n};
                if (parent_.cuLaunchKernel_(parent_.f_swiglu_, (sw_n + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, sargs, nullptr) != CUDA_SUCCESS) return false;
            }

            if (!enqueue_linear(d_gate_, lay.w_down, d_delta_, total_tok, false)) return false;

            if (l + 1 < L) {
                CUdeviceptr nn = layers_[l + 1].d_in_norm;
                float eps      = layers_[l + 1].norm_eps;
                int zc         = layers_[l + 1].zero_centered;
                void* fnargs[] = {&d_hidden_, &d_delta_, &nn, &d_normed_, &uM, &uD, &eps, &zc};
                if (parent_.cuLaunchKernel_(parent_.f_fused_res_norm_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            } else if (fuse_tail_final_norm && total_tok == B) {
                void* fnargs[] = {&d_hidden_, &d_delta_, &d_final_norm_, &d_normed_,
                                  &uM, &uD, &final_norm_eps_, &final_norm_zero_centered_};
                if (parent_.cuLaunchKernel_(parent_.f_fused_res_norm_, uM, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, fnargs, nullptr) != CUDA_SUCCESS) return false;
            } else {
                unsigned int res_n = static_cast<unsigned int>(total_tok * H_);
                void* rargs[] = {&d_hidden_, &d_delta_, &res_n};
                if (parent_.cuLaunchKernel_(parent_.f_res_add_, (res_n + 255u) / 256u, 1, 1, 256, 1, 1, 0,
                                            parent_.stream_, rargs, nullptr) != CUDA_SUCCESS) return false;
            }
        }
        return true;
    }

    bool enqueue_layers_and_final_norm(std::size_t total_tok, std::size_t B) noexcept {
        const bool fused_tail = (total_tok == B);
        if (!enqueue_layers_only(total_tok, B, fused_tail)) return false;
        if (!fused_tail) {
            unsigned int uB = static_cast<unsigned int>(B);
            unsigned int uH = static_cast<unsigned int>(H_);
            void* gargs[] = {&d_hidden_, &d_delta_, &d_last_idx_, &uB, &uH};
            if (parent_.cuLaunchKernel_(parent_.f_gather_last_, (uH + 255u) / 256u, uB, 1, 256, 1, 1, 0,
                                        parent_.stream_, gargs, nullptr) != CUDA_SUCCESS) return false;
            void* nargs[] = {&d_delta_, &d_final_norm_, &d_normed_, &uB, &uH,
                             &final_norm_eps_, &final_norm_zero_centered_};
            if (parent_.cuLaunchKernel_(parent_.f_rmsnorm_, uB, 1, 1, 256, 1, 1, 0,
                                        parent_.stream_, nargs, nullptr) != CUDA_SUCCESS) return false;
        }
        return true;
    }

    bool enqueue_forward_greedy_ops(std::size_t total_tok, std::size_t B) noexcept {
        if (!enqueue_layers_and_final_norm(total_tok, B)) return false;
        if (!enqueue_linear(d_normed_, lm_head_, d_logits_, B, false)) return false;

        unsigned int uB = static_cast<unsigned int>(B);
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
        free_p(d_dummy_buf_);
        free_p(d_kv_k_);
        free_p(d_kv_v_);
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
        free_p(d_normed_);
        free_p(d_delta_);
        free_p(d_q_);
        free_p(d_k_);
        free_p(d_v_);
        free_p(d_attn_out_);
        free_p(d_gate_);
        free_p(d_up_);
        free_p(d_x_q8_);
        tok_cap_ = 0;
        meta_batch_cap_ = 0;
    }

    void destroy_all() noexcept {
        if (!parent_.is_available()) return;
        std::lock_guard<std::mutex> lk(parent_.mu_);
        parent_.cuCtxSetCurrent_(parent_.ctx_);
        destroy_locked();
    }

    CudaBackend& parent_;
    std::size_t H_ = 0, I_ = 0, V_ = 0;
    std::size_t num_heads_ = 0, num_kv_heads_ = 0, head_dim_ = 0, rotary_dim_ = 0;
    std::size_t max_seq_ = 0, max_batch_ = 1, q_dim_ = 0, kv_dim_ = 0;
    bool has_lm_head_ = false;
    float final_norm_eps_ = 1e-6f;
    int final_norm_zero_centered_ = 0;

    std::vector<CudaResidentLayer> layers_;
    CudaDeviceWeight lm_head_;
    CUdeviceptr d_cos_tbl_ = 0, d_sin_tbl_ = 0, d_final_norm_ = 0;
    CUdeviceptr d_dummy_buf_ = 0;
    std::vector<CUdeviceptr> allocated_;

    CUdeviceptr d_kv_k_ = 0, d_kv_v_ = 0;
    CUdeviceptr d_pos_arr_ = 0, d_seq_offs_ = 0, d_seq_lens_ = 0, d_last_idx_ = 0;
    CUdeviceptr d_logits_ = 0, d_logits_f32_ = 0;
    CUdeviceptr d_argmax_vals_ = 0, d_argmax_ids_ = 0, d_argmax_out_ = 0;
    CUdeviceptr d_hidden_ = 0, d_normed_ = 0, d_delta_ = 0;
    CUdeviceptr d_q_ = 0, d_k_ = 0, d_v_ = 0, d_attn_out_ = 0;
    CUdeviceptr d_gate_ = 0, d_up_ = 0, d_x_q8_ = 0;

    std::size_t tok_cap_ = 0;
    std::size_t meta_batch_cap_ = 0;
    std::vector<unsigned int> h_pos_tmp_, h_offs_tmp_, h_lens_tmp_, h_last_tmp_;

    CUgraphExec graph_exec_ = nullptr;
    bool decode_warmup_done_ = false;
    bool graph_capture_failed_ = false;
};

inline Result<std::unique_ptr<IResidentTransformer>> CudaBackend::create_resident_transformer(const ResidentModelDesc& desc) {
    auto eng = std::make_unique<CudaResidentTransformer>(*this);
    auto st  = eng->init(desc);
    if (!st) return std::unexpected(st.error());
    return eng;
}

} // namespace

std::unique_ptr<IComputeBackend> create_cuda_backend() {
    return std::make_unique<CudaBackend>();
}

} // namespace drex::hal

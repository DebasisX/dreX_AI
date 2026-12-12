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

        // Compile embedded CUDA kernels to PTX via NVRTC (with PTX ISA fallback for newer GPUs like Blackwell sm_120)
        std::string native_arch = "compute_" + std::to_string(cc_maj) + std::to_string(cc_min);
        const std::vector<std::string> arch_candidates = {native_arch, "compute_89", "compute_75"};
        nvrtcProgram prog = nullptr;
        bool compiled = false;
        for (const auto& arch_name : arch_candidates) {
            if (nvrtcCreateProgram_(&prog, kCudaKernelsSrc, "drex_cuda.cu", 0, nullptr, nullptr) != 0) {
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
        if (!f_nop_ || !f_bw_ || !f_bf16_ || !f_bf16_tiled_ || !f_q8_ || !f_q4_ || !f_q5_0_ || !f_q4_k_ || !f_q6_k_) {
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

        unsigned int uM  = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(N),
                     uK  = static_cast<unsigned int>(K), uRb = 0;
        int hb = 0;
        void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uRb, &hb};
        CUfunction bench_fn = (M >= 8 && f_bf16_tiled_) ? f_bf16_tiled_ : f_bf16_;
        unsigned int bx = (bench_fn == f_bf16_tiled_) ? 16u : 128u;
        unsigned int by = (bench_fn == f_bf16_tiled_) ? 16u : 1u;
        unsigned int gx = (bench_fn == f_bf16_tiled_) ? ((uN + 15u) / 16u) : ((uN + 3u) / 4u);
        unsigned int gy = (bench_fn == f_bf16_tiled_) ? ((uM + 15u) / 16u) : uM;

        cuLaunchKernel_(bench_fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr);
        cuStreamSynchronize_(stream_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            cuLaunchKernel_(bench_fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr);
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
        if (desc.weight->format == WeightFormat::BF16) {
            fn = (desc.M >= 8 && f_bf16_tiled_) ? f_bf16_tiled_ : f_bf16_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q8_0) {
            fn = f_q8_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_0) {
            fn = f_q4_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_0) {
            fn = f_q5_0_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_K && (desc.K % 256) == 0) {
            fn = f_q4_k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q6_K && (desc.K % 256) == 0) {
            fn = f_q6_k_;
        } else {
            return fail(ErrorCode::UnsupportedDtype, "CUDA supports BF16 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K");
        }

        std::lock_guard<std::mutex> lk(mu_);
        cuCtxSetCurrent_(ctx_);

        const std::size_t x_bytes = desc.M * desc.K * sizeof(bf16);
        const std::size_t b_bytes = desc.bias_f32 ? desc.N_total * sizeof(float) : 16u;
        const std::size_t y_bytes = desc.M * desc.row_count * sizeof(bf16);
        if (!ensure_scratch(x_bytes, b_bytes, y_bytes)) {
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
        unsigned int uNs = static_cast<unsigned int>(desc.row_count);
        unsigned int uK  = static_cast<unsigned int>(desc.K);
        unsigned int uRb = static_cast<unsigned int>(desc.row_begin);
        void* args[] = {&st->dX, &st->dW, &st->dB, &st->dY, &uM, &uNs, &uK, &uRb, &hb};

        unsigned int bx = 128u, by = 1u;
        unsigned int gx = (uNs + 3u) / 4u;
        unsigned int gy = (fn == f_bf16_) ? uM : (uM + 3u) / 4u;
        if (fn == f_bf16_tiled_) {
            bx = 16u; by = 16u;
            gx = (uNs + 15u) / 16u;
            gy = (uM + 15u) / 16u;
        }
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

    bool ensure_scratch(std::size_t x_bytes, std::size_t b_bytes, std::size_t y_bytes) noexcept {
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
        if (st->dW && st->owns_w) { cuMemFree_(st->dW); st->dW = 0; }
        st->dX = 0;
        st->dB = 0;
        st->dY = 0;
    }

    void shutdown_locked() noexcept {
        if (scratch_x_) { cuMemFree_(scratch_x_); scratch_x_ = 0; scratch_x_cap_ = 0; }
        if (scratch_b_) { cuMemFree_(scratch_b_); scratch_b_ = 0; scratch_b_cap_ = 0; }
        if (scratch_y_) { cuMemFree_(scratch_y_); scratch_y_ = 0; scratch_y_cap_ = 0; }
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
    CUfunction f_nop_  = nullptr, f_bw_ = nullptr, f_bf16_ = nullptr, f_bf16_tiled_ = nullptr;
    CUfunction f_q8_   = nullptr, f_q4_ = nullptr, f_q5_0_ = nullptr, f_q4_k_ = nullptr, f_q6_k_ = nullptr;
    CUfunction f_flash_gqa_ = nullptr;
    CUdeviceptr scratch_x_ = 0, scratch_b_ = 0, scratch_y_ = 0;
    std::size_t scratch_x_cap_ = 0, scratch_b_cap_ = 0, scratch_y_cap_ = 0;
    std::vector<bf16> host_y_stage_;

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

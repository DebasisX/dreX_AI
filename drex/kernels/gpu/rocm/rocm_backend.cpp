#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define DREX_HIP_API __stdcall
#else
#  include <dlfcn.h>
#  define DREX_HIP_API
#endif

namespace drex::hal {

namespace {

// Minimal AMD HIP + hipRTC + optional rocBLAS ABI (zero ROCm SDK compile-time dependency!)
using hipError_t    = int;
using hipDevice_t   = int;
using hipStream_t   = void*;
using hipModule_t   = void*;
using hipFunction_t = void*;
using hipDeviceptr_t = void*;
using hiprtcResult  = int;
using hiprtcProgram = void*;

inline constexpr hipError_t hipSuccess = 0;

using pfn_hipInit                = hipError_t (DREX_HIP_API*)(unsigned int);
using pfn_hipGetDeviceCount      = hipError_t (DREX_HIP_API*)(int*);
using pfn_hipSetDevice           = hipError_t (DREX_HIP_API*)(int);
using pfn_hipDeviceGetName       = hipError_t (DREX_HIP_API*)(char*, int, hipDevice_t);
using pfn_hipDeviceTotalMem      = hipError_t (DREX_HIP_API*)(std::size_t*, hipDevice_t);
using pfn_hipDeviceCanAccessPeer = hipError_t (DREX_HIP_API*)(int*, int, int);
using pfn_hipMemGetInfo          = hipError_t (DREX_HIP_API*)(std::size_t*, std::size_t*);
using pfn_hipStreamCreate        = hipError_t (DREX_HIP_API*)(hipStream_t*);
using pfn_hipStreamDestroy       = hipError_t (DREX_HIP_API*)(hipStream_t);
using pfn_hipStreamSynchronize   = hipError_t (DREX_HIP_API*)(hipStream_t);
using pfn_hipMalloc              = hipError_t (DREX_HIP_API*)(void**, std::size_t);
using pfn_hipFree                = hipError_t (DREX_HIP_API*)(void*);
using pfn_hipHostMalloc          = hipError_t (DREX_HIP_API*)(void**, std::size_t, unsigned int);
using pfn_hipHostFree            = hipError_t (DREX_HIP_API*)(void*);
using pfn_hipMemcpyHtoDAsync     = hipError_t (DREX_HIP_API*)(void*, const void*, std::size_t, hipStream_t);
using pfn_hipMemcpyDtoHAsync     = hipError_t (DREX_HIP_API*)(void*, const void*, std::size_t, hipStream_t);
using pfn_hipMemcpyDtoDAsync     = hipError_t (DREX_HIP_API*)(void*, const void*, std::size_t, hipStream_t);
using pfn_hipMemsetAsync         = hipError_t (DREX_HIP_API*)(void*, int, std::size_t, hipStream_t);
using pfn_hipModuleLoadData      = hipError_t (DREX_HIP_API*)(hipModule_t*, const void*);
using pfn_hipModuleUnload        = hipError_t (DREX_HIP_API*)(hipModule_t);
using pfn_hipModuleGetFunction   = hipError_t (DREX_HIP_API*)(hipFunction_t*, hipModule_t, const char*);
using pfn_hipModuleLaunchKernel  = hipError_t (DREX_HIP_API*)(
    hipFunction_t, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, hipStream_t, void**, void**);

using pfn_hiprtcCreateProgram  = hiprtcResult (*)(hiprtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
using pfn_hiprtcCompileProgram = hiprtcResult (*)(hiprtcProgram, int, const char* const*);
using pfn_hiprtcGetCodeSize    = hiprtcResult (*)(hiprtcProgram, std::size_t*);
using pfn_hiprtcGetCode        = hiprtcResult (*)(hiprtcProgram, char*);
using pfn_hiprtcDestroyProgram = hiprtcResult (*)(hiprtcProgram*);

using rocblas_handle = void*;
using rocblas_status = int;
using pfn_rocblas_create_handle  = rocblas_status (*)(rocblas_handle*);
using pfn_rocblas_destroy_handle = rocblas_status (*)(rocblas_handle);
using pfn_rocblas_set_stream     = rocblas_status (*)(rocblas_handle, hipStream_t);
using pfn_rocblas_gemm_ex        = rocblas_status (*)(
    rocblas_handle, int transA, int transB, int m, int n, int k,
    const void* alpha, const void* a, int a_type, int lda,
    const void* b, int b_type, int ldb,
    const void* beta, const void* c, int c_type, int ldc,
    void* d, int d_type, int ldd,
    int compute_type, int algo, std::int32_t solution_index, std::uint32_t flags);

static const char* kHipKernelsSrc1 = R"HIP(
extern "C" {

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)((u + round_bias) >> 16);
}

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float m = (float)mant * (1.0f / 16777216.0f);
        return (sign != 0u) ? -m : m;
    }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 13));
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ void unpack_q4k_sm(const unsigned char* sc, int idx,
                                              unsigned char& sc_out, unsigned char& m_out) {
    if (idx < 4) {
        sc_out = sc[idx] & 63u;
        m_out  = sc[idx + 4] & 63u;
    } else {
        sc_out = (sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4);
        m_out  = (sc[idx + 4] >> 4)     | ((sc[idx]     >> 6) << 4);
    }
}

__device__ __forceinline__ float group64_reduce_sum(float val, unsigned int tid) {
    unsigned int lane_in_64 = tid & 63u;
    for (unsigned int off = warpSize >> 1; off > 0u; off >>= 1u) {
        val += __shfl_down(val, off, warpSize);
    }
    if (warpSize == 64u) return val;
    __shared__ float half_s[4][2];
    unsigned int grp = tid >> 6;
    unsigned int hw  = (lane_in_64 >= 32u) ? 1u : 0u;
    if ((lane_in_64 & 31u) == 0u) half_s[grp][hw] = val;
    __syncthreads();
    return (lane_in_64 == 0u) ? (half_s[grp][0] + half_s[grp][1]) : 0.0f;
}

__global__ void drex_nop(unsigned char* dummy) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dummy) dummy[0] ^= 0u;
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
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    __shared__ float Xs[16][16];
    __shared__ float Ws[16][16];
    unsigned int gn = blockIdx.x * 16u + threadIdx.x;
    unsigned int gm = blockIdx.y * 16u + threadIdx.y;
    float acc = (has_bias && gn < N_slice) ? bias[row_begin + gn] : 0.0f;

    for (unsigned int k0 = 0u; k0 < K; k0 += 16u) {
        unsigned int kx = k0 + threadIdx.x;
        unsigned int kw = k0 + threadIdx.y;
        Xs[threadIdx.y][threadIdx.x] = (gm < M && kx < K) ? bf16_to_f32(X[(unsigned long long)gm * K + kx]) : 0.0f;
        Ws[threadIdx.x][threadIdx.y] = (gn < N_slice && kw < K) ? bf16_to_f32(W[(unsigned long long)gn * K + kw]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(Xs[threadIdx.y][kk], Ws[threadIdx.x][kk], acc);
        }
        __syncthreads();
    }
    if (gm < M && gn < N_slice) {
        Y[(unsigned long long)gm * N_slice + gn] = f32_to_bf16(acc);
    }
}
)HIP";

static const char* kHipKernelsSrc2 = R"HIP(
__global__ void drex_gemm_q8_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q8,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = (K + 31u) >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q8 + (unsigned long long)n * nb * 34ull;
        for (unsigned int b = lid; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 34ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            const signed char* qs = (const signed char*)(bp + 2);
            const unsigned short* xb = x_row + b * 32u;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) s = fmaf((float)qs[i], bf16_to_f32(xb[i]), s);
            acc += d * s;
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}

__global__ void drex_gemm_q4_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = (K + 31u) >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q4 + (unsigned long long)n * nb * 18ull;
        for (unsigned int b = lid; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 18ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            const unsigned char* qs = bp + 2;
            const unsigned short* xb = x_row + b * 32u;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                unsigned char q = qs[i];
                s = fmaf((float)((int)(q & 0x0Fu) - 8), bf16_to_f32(xb[i]), s);
                s = fmaf((float)((int)(q >> 4)    - 8), bf16_to_f32(xb[i + 16]), s);
            }
            acc += d * s;
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}

__global__ void drex_gemm_q5_0(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = (K + 31u) >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q5 + (unsigned long long)n * nb * 22ull;
        for (unsigned int b = lid; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 22ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            unsigned int qh = (unsigned int)bp[2] | ((unsigned int)bp[3] << 8)
                            | ((unsigned int)bp[4] << 16) | ((unsigned int)bp[5] << 24);
            const unsigned char* qs = bp + 6;
            const unsigned short* xb = x_row + b * 32u;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                unsigned char q = qs[i];
                int q0 = ((int)(q & 0x0Fu) | (int)(((qh >> i) & 1u) << 4)) - 16;
                int q1 = ((int)(q >> 4)    | (int)(((qh >> (i + 16)) & 1u) << 4)) - 16;
                s = fmaf((float)q0, bf16_to_f32(xb[i]), s);
                s = fmaf((float)q1, bf16_to_f32(xb[i + 16]), s);
            }
            acc += d * s;
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}
)HIP";

static const char* kHipKernelsSrc3 = R"HIP(
__global__ void drex_gemm_q4_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q4k + (unsigned long long)n * nb * 144ull;
        for (unsigned int b = (lid >> 3); b < nb; b += 8u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 144ull;
            float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            int sub = (int)(lid & 7u);
            unsigned char sc_s, m_s;
            unpack_q4k_sm(bp + 4, sub, sc_s, m_s);
            float d_sub = d * (float)sc_s, min_sub = dmin * (float)m_s;
            const unsigned char* qs = bp + 16 + (sub >> 1) * 32;
            const unsigned short* xb = x_row + b * 256u + sub * 32;
            unsigned int sh = (sub & 1) ? 4u : 0u;
            float s_dot = 0.0f, s_sum = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float xv = bf16_to_f32(xb[l]);
                s_dot = fmaf((float)((qs[l] >> sh) & 0x0Fu), xv, s_dot);
                s_sum += xv;
            }
            acc += d_sub * s_dot - min_sub * s_sum;
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}

__global__ void drex_gemm_q5_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q5k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q5k + (unsigned long long)n * nb * 176ull;
        for (unsigned int b = (lid >> 3); b < nb; b += 8u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 176ull;
            float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            int sub = (int)(lid & 7u);
            unsigned char sc_s, m_s;
            unpack_q4k_sm(bp + 4, sub, sc_s, m_s);
            float d_sub = d * (float)sc_s, min_sub = dmin * (float)m_s;
            const unsigned char* qh = bp + 16;
            const unsigned char* qs = bp + 48 + (sub >> 1) * 32;
            const unsigned short* xb = x_row + b * 256u + sub * 32;
            unsigned int sh = (sub & 1) ? 4u : 0u;
            unsigned char hb_mask = (unsigned char)(1u << sub);
            float s_dot = 0.0f, s_sum = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int q = (int)((qs[l] >> sh) & 0x0Fu) + ((qh[l] & hb_mask) ? 16 : 0);
                float xv = bf16_to_f32(xb[l]);
                s_dot = fmaf((float)q, xv, s_dot);
                s_sum += xv;
            }
            acc += d_sub * s_dot - min_sub * s_sum;
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}

__global__ void drex_gemm_q6_k(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ W_q6k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 6;
    unsigned int lid = tid & 63u;
    unsigned int n   = blockIdx.x * 4u + grp;
    unsigned int gm  = blockIdx.y;
    const bool active = (gm < M && n < N_slice);

    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)gm * K;
        const unsigned char*  w_row = W_q6k + (unsigned long long)n * nb * 210ull;
        for (unsigned int b = (lid >> 3); b < nb; b += 8u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 210ull;
            const signed char* sc = (const signed char*)(bp + 192);
            float d = fp16_to_f32((unsigned short)bp[208] | ((unsigned short)bp[209] << 8));
            unsigned int sub   = lid & 7u;
            unsigned int half  = sub >> 2;
            unsigned int qtr   = sub & 3u;
            unsigned int is_hi = (qtr >> 1) * 4u;
            unsigned int qh_sh = qtr * 2u;
            const unsigned char* ql = bp + half * 64u + (qtr & 1u) * 32u;
            const unsigned char* qh = bp + 128u + half * 32u;
            const unsigned short* xb = x_row + b * 256u + sub * 32u;
            float ds0 = d * (float)sc[sub * 2u + 0u];
            float ds1 = d * (float)sc[sub * 2u + 1u];
            #pragma unroll
            for (int l = 0; l < 16; ++l) {
                int q0 = (int)(((ql[l] >> is_hi) & 0x0Fu) | (((qh[l] >> qh_sh) & 3u) << 4)) - 32;
                acc = fmaf(ds0 * (float)q0, bf16_to_f32(xb[l]), acc);
            }
            #pragma unroll
            for (int l = 16; l < 32; ++l) {
                int q1 = (int)(((ql[l] >> is_hi) & 0x0Fu) | (((qh[l] >> qh_sh) & 3u) << 4)) - 32;
                acc = fmaf(ds1 * (float)q1, bf16_to_f32(xb[l]), acc);
            }
        }
    }
    float total = group64_reduce_sum(acc, tid);
    if (active && lid == 0u) {
        if (has_bias) total += bias[row_begin + n];
        Y[(unsigned long long)gm * N_slice + n] = f32_to_bf16(total);
    }
}
)HIP";

static const char* kHipFlashSrc = R"HIP(
__global__ void drex_flash_gqa_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    unsigned int seq_q, unsigned int past_len, unsigned int max_seq,
    unsigned int num_heads, unsigned int num_kv_heads, unsigned int head_dim, float scale)
{
    unsigned int g = blockIdx.x;
    unsigned int h = g % num_heads;
    unsigned int qi = g / num_heads;
    unsigned int lid = threadIdx.x;
    if (qi >= seq_q) return;

    unsigned int kv_h = (h * num_kv_heads) / num_heads;
    unsigned int kv_len = past_len + qi + 1u;
    unsigned int q_off = (qi * num_heads + h) * head_dim;
    unsigned long long kv_off = (unsigned long long)kv_h * max_seq * head_dim;

    __shared__ float smem[256];
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int t = 0u; t < kv_len; ++t) {
        unsigned long long k_row = kv_off + (unsigned long long)t * head_dim;
        float partial = 0.0f;
        for (unsigned int d = lid; d < head_dim; d += 64u) {
            partial = fmaf(bf16_to_f32(Q[q_off + d]), bf16_to_f32(K_cache[k_row + d]), partial);
        }
        smem[lid] = partial;
        __syncthreads();
        for (unsigned int off = 32u; off > 0u; off >>= 1u) {
            if (lid < off) smem[lid] += smem[lid + off];
            __syncthreads();
        }
        if (lid == 0u) {
            float sc = smem[0] * scale;
            float m_new = fmaxf(m_run, sc);
            float e_prev = (m_run > -1e30f) ? __expf(m_run - m_new) : 0.0f;
            float p_cur  = __expf(sc - m_new);
            smem[128] = m_new;
            smem[129] = e_prev;
            smem[130] = p_cur;
            m_run = m_new;
            l_run = l_run * e_prev + p_cur;
        }
        __syncthreads();
        float e_prev = smem[129];
        float p_cur  = smem[130];
        unsigned long long v_row = kv_off + (unsigned long long)t * head_dim;
        for (unsigned int r = 0u; r < 4u; ++r) {
            unsigned int d = lid + r * 64u;
            if (d < head_dim) acc_reg[r] = fmaf(p_cur, bf16_to_f32(V_cache[v_row + d]), acc_reg[r] * e_prev);
        }
        __syncthreads();
    }
    if (lid == 0u) smem[131] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __syncthreads();
    float inv_l = smem[131];
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < head_dim) Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
    }
}

} // extern "C"
)HIP";

static const char* kHipExtraSrc1 = R"HIP(
extern "C" {

__device__ __forceinline__ float hip_fp8_e4m3_to_f32(unsigned char b) {
    unsigned int sign = (b & 0x80u) ? 0x80000000u : 0u;
    int exp  = (b >> 3) & 0x0F;
    int mant = b & 0x07;
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0)
        ? ldexpf((float)mant * 0.125f, -6)
        : ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
    return sign ? -v : v;
}

__device__ __constant__ signed char hip_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__global__ void drex_gemm_f16(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned short* w_row = W + (unsigned long long)n * K;
        for (unsigned int k = lane; k < K; k += 64u) acc = fmaf(bf16_to_f32(x_row[k]), fp16_to_f32(w_row[k]), acc);
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_dequant_f16_to_bf16(
    const unsigned short* __restrict__ W_f16, unsigned short* __restrict__ W_bf16,
    unsigned long long total_elems)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) W_bf16[i] = f32_to_bf16(fp16_to_f32(W_f16[i]));
}

__global__ void drex_gemm_fp8_e4m3(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias, float tensor_scale)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * K;
        for (unsigned int k = lane; k < K; k += 64u) acc = fmaf(bf16_to_f32(x_row[k]), hip_fp8_e4m3_to_f32(w_row[k]), acc);
    }
    acc = group64_reduce_sum(acc, tid) * tensor_scale;
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_int8_scaled(
    const unsigned short* __restrict__ X, const signed char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias, float tensor_scale)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const signed char*    w_row = W + (unsigned long long)n * K;
        for (unsigned int k = lane; k < K; k += 64u) acc = fmaf(bf16_to_f32(x_row[k]), (float)w_row[k], acc);
    }
    acc = group64_reduce_sum(acc, tid) * tensor_scale;
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_q4_1(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 20ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 20ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float mv = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            const unsigned char* qs = bp + 4;
            const unsigned short* xb = x_row + b * 32u;
            for (int j = 0; j < 16; ++j) {
                acc = fmaf(bf16_to_f32(xb[j]),      d * (float)(qs[j] & 0x0Fu) + mv, acc);
                acc = fmaf(bf16_to_f32(xb[j + 16]), d * (float)(qs[j] >> 4)    + mv, acc);
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_q5_1(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 24ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 24ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float mv = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            unsigned int qh = (unsigned int)bp[4] | ((unsigned int)bp[5] << 8) | ((unsigned int)bp[6] << 16) | ((unsigned int)bp[7] << 24);
            const unsigned char* qs = bp + 8;
            const unsigned short* xb = x_row + b * 32u;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int)(qs[j] & 0x0Fu) | (int)(((qh >> j) << 4) & 0x10u);
                int q1 = (int)(qs[j] >> 4)    | (int)((qh >> (j + 12)) & 0x10u);
                acc = fmaf(bf16_to_f32(xb[j]),      d * (float)q0 + mv, acc);
                acc = fmaf(bf16_to_f32(xb[j + 16]), d * (float)q1 + mv, acc);
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_iq4_nl(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K >> 5;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 18ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 18ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            const unsigned char* qs = bp + 2;
            const unsigned short* xb = x_row + b * 32u;
            for (int j = 0; j < 16; ++j) {
                acc = fmaf(bf16_to_f32(xb[j]),      d * (float)hip_iq4nl[qs[j] & 0x0Fu], acc);
                acc = fmaf(bf16_to_f32(xb[j + 16]), d * (float)hip_iq4nl[qs[j] >> 4],    acc);
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

} // extern "C"
)HIP";

static const char* kHipExtraSrc2 = R"HIP(
extern "C" {

__global__ void drex_gemm_q2_k(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 84ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 84ull;
            const unsigned char* sc = bp;
            const unsigned char* q  = bp + 16;
            float d = fp16_to_f32((unsigned short)bp[80] | ((unsigned short)bp[81] << 8));
            float dm = fp16_to_f32((unsigned short)bp[82] | ((unsigned short)bp[83] << 8));
            int is = 0;
            for (int half = 0; half < 256; half += 128, q += 32) {
                int shift = 0;
                for (int j = 0; j < 4; ++j, shift += 2) {
                    unsigned char s0 = sc[is++];
                    float dl = d * (s0 & 0x0Fu), ml = dm * (s0 >> 4);
                    for (int l = 0; l < 16; ++l) acc = fmaf(bf16_to_f32(x_row[b * 256u + half + j * 32 + l]), dl * (float)((q[l] >> shift) & 3u) - ml, acc);
                    s0 = sc[is++];
                    dl = d * (s0 & 0x0Fu); ml = dm * (s0 >> 4);
                    for (int l = 0; l < 16; ++l) acc = fmaf(bf16_to_f32(x_row[b * 256u + half + j * 32 + 16 + l]), dl * (float)((q[l + 16] >> shift) & 3u) - ml, acc);
                }
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_q3_k(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 110ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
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
            int is = 0; unsigned char hm_m = 1u;
            for (int half = 0; half < 256; half += 128, q += 32) {
                int shift = 0;
                for (int j = 0; j < 4; ++j, shift += 2, hm_m <<= 1) {
                    float dl0 = d_all * (float)(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) acc = fmaf(bf16_to_f32(x_row[b * 256u + half + j * 32 + l]), dl0 * (float)((int)((q[l] >> shift) & 3u) - ((hm[l] & hm_m) ? 0 : 4)), acc);
                    float dl1 = d_all * (float)(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) acc = fmaf(bf16_to_f32(x_row[b * 256u + half + j * 32 + 16 + l]), dl1 * (float)((int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & hm_m) ? 0 : 4)), acc);
                }
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

__global__ void drex_gemm_iq4_xs(
    const unsigned short* __restrict__ X, const unsigned char* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int M, unsigned int N_slice, unsigned int K, unsigned int row_begin, int has_bias)
{
    unsigned int tid = threadIdx.x, grp = tid >> 6, lane = tid & 63u;
    unsigned int n = blockIdx.x * 4u + grp, m = blockIdx.y;
    const bool active = (n < N_slice && m < M);
    const unsigned int nb = K / 256u;
    float acc = 0.0f;
    if (active) {
        const unsigned short* x_row = X + (unsigned long long)m * K;
        const unsigned char*  w_row = W + (unsigned long long)n * nb * 136ull;
        for (unsigned int b = lane; b < nb; b += 64u) {
            const unsigned char* bp = w_row + (unsigned long long)b * 136ull;
            float d = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            unsigned short sh = (unsigned short)bp[2] | ((unsigned short)bp[3] << 8);
            const unsigned char* sl = bp + 4;
            const unsigned char* qs = bp + 8;
            for (int ib = 0; ib < 8; ++ib, qs += 16) {
                int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                const unsigned short* xb = x_row + b * 256u + ib * 32;
                for (int j = 0; j < 16; ++j) {
                    acc = fmaf(bf16_to_f32(xb[j]),      dl * (float)hip_iq4nl[qs[j] & 0x0Fu], acc);
                    acc = fmaf(bf16_to_f32(xb[j + 16]), dl * (float)hip_iq4nl[qs[j] >> 4],    acc);
                }
            }
        }
    }
    acc = group64_reduce_sum(acc, tid);
    if (active && lane == 0u) Y[(unsigned long long)m * N_slice + n] = f32_to_bf16(acc + (has_bias ? bias[row_begin + n] : 0.0f));
}

} // extern "C"
)HIP";

static const char* kHipResidentSrc1 = R"HIP(
extern "C" {

__global__ void drex_res_rmsnorm(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ G,
    unsigned short* __restrict__ Out,
    unsigned int M, unsigned int D, float eps, int zc)
{
    __shared__ float sm[256];
    unsigned int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const unsigned long long row = (unsigned long long)m * D;
    float ss = 0.0f;
    for (unsigned int d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32(X[row + d]);
        ss = fmaf(v, v, ss);
    }
    sm[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1u) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sm[0] / (float)D + eps);
    for (unsigned int d = tid; d < D; d += blockDim.x) {
        float x = bf16_to_f32(X[row + d]);
        float g = bf16_to_f32(G[d]);
        float sc = (zc != 0) ? (1.0f + g) : g;
        Out[row + d] = f32_to_bf16(x * inv * sc);
    }
}

__global__ void drex_res_fused_res_norm(
    unsigned short* __restrict__ Res,
    const unsigned short* __restrict__ Delta,
    const unsigned short* __restrict__ G,
    unsigned short* __restrict__ Out,
    unsigned int M, unsigned int D, float eps, int zc)
{
    __shared__ float sm[256];
    unsigned int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const unsigned long long row = (unsigned long long)m * D;
    float ss = 0.0f;
    for (unsigned int d = tid; d < D; d += blockDim.x) {
        float r = bf16_to_f32(Res[row + d]) + bf16_to_f32(Delta[row + d]);
        unsigned short rb = f32_to_bf16(r);
        Res[row + d] = rb;
        float xr = bf16_to_f32(rb);
        ss = fmaf(xr, xr, ss);
    }
    sm[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1u) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sm[0] / (float)D + eps);
    for (unsigned int d = tid; d < D; d += blockDim.x) {
        float x = bf16_to_f32(Res[row + d]);
        float g = bf16_to_f32(G[d]);
        float sc = (zc != 0) ? (1.0f + g) : g;
        Out[row + d] = f32_to_bf16(x * inv * sc);
    }
}

__global__ void drex_res_add_bf16(unsigned short* Dst, const unsigned short* Src, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) Dst[i] = f32_to_bf16(bf16_to_f32(Dst[i]) + bf16_to_f32(Src[i]));
}

__global__ void drex_res_swiglu_bf16(unsigned short* Gate, const unsigned short* Up, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = bf16_to_f32(Gate[i]);
        float u = bf16_to_f32(Up[i]);
        float sg = (g < -80.0f) ? 0.0f : (g / (1.0f + expf(-g)));
        Gate[i] = f32_to_bf16(sg * u);
    }
}

__global__ void drex_res_gather_rows(
    const unsigned short* __restrict__ Src,
    const unsigned int* __restrict__ Idx,
    unsigned short* __restrict__ Dst,
    unsigned int B, unsigned int H)
{
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (b < B && d < H) {
        unsigned int row = Idx[b];
        Dst[(unsigned long long)b * H + d] = Src[(unsigned long long)row * H + d];
    }
}

__global__ void drex_res_bf16_to_f32(const unsigned short* Src, float* Dst, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) Dst[i] = bf16_to_f32(Src[i]);
}

} // extern "C"
)HIP";

static const char* kHipResidentSrc2 = R"HIP(
extern "C" {

__global__ void drex_res_rope_kv(
    unsigned short* Q, unsigned short* K, const unsigned short* __restrict__ V,
    unsigned short* K_cache, unsigned short* V_cache,
    const unsigned short* __restrict__ qk_norm, const float* __restrict__ rope_tbl,
    const unsigned int* __restrict__ meta,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int rd, unsigned int max_seq, unsigned int layer_idx,
    unsigned int num_layers, float eps, int zc, int has_qn, int has_kn, int rope_interleaved)
{
    __shared__ float sm[64];
    unsigned int h = blockIdx.x, gt = blockIdx.y, tid = threadIdx.x;
    if (h >= nh || gt >= total_tok) return;

    unsigned int b = 0u, pos = 0u;
    if (B == 1u) { b = 0u; pos = meta[0] + gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = meta[B + bi], sl = meta[2u * B + bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = meta[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;

    unsigned int half_rd = rd >> 1u;
    unsigned long long tbl_len = (unsigned long long)max_seq * half_rd;
    unsigned long long q_off   = ((unsigned long long)gt * nh + h) * hd;
    unsigned long long cs_off  = (unsigned long long)pos * half_rd;
    unsigned long long sn_off  = tbl_len + cs_off;

    if (has_qn != 0) {
        float ss = 0.0f;
        for (unsigned int d = tid; d < hd; d += 64u) {
            float v = bf16_to_f32(Q[q_off + d]); ss = fmaf(v, v, ss);
        }
        sm[tid] = ss; __syncthreads();
        for (unsigned int s = 32u; s > 0u; s >>= 1u) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
        float inv = rsqrtf(sm[0] / (float)hd + eps);
        for (unsigned int d = tid; d < hd; d += 64u) {
            float g = bf16_to_f32(qk_norm[d]);
            float sc = (zc != 0) ? (1.0f + g) : g;
            Q[q_off + d] = f32_to_bf16(bf16_to_f32(Q[q_off + d]) * inv * sc);
        }
        __syncthreads();
    }
    if (rope_interleaved != 0) {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + 2u * i]), x1 = bf16_to_f32(Q[q_off + 2u * i + 1u]);
            float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
            Q[q_off + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (unsigned int i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + i]), x1 = bf16_to_f32(Q[q_off + half_rd + i]);
            float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
            Q[q_off + i]           = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < nkv) {
        unsigned long long kv_off = ((unsigned long long)gt * nkv + h) * hd;
        if (has_kn != 0) {
            float ss = 0.0f;
            for (unsigned int d = tid; d < hd; d += 64u) {
                float v = bf16_to_f32(K[kv_off + d]); ss = fmaf(v, v, ss);
            }
            sm[tid] = ss; __syncthreads();
            for (unsigned int s = 32u; s > 0u; s >>= 1u) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
            float inv = rsqrtf(sm[0] / (float)hd + eps);
            for (unsigned int d = tid; d < hd; d += 64u) {
                float g = bf16_to_f32(qk_norm[hd + d]);
                float sc = (zc != 0) ? (1.0f + g) : g;
                K[kv_off + d] = f32_to_bf16(bf16_to_f32(K[kv_off + d]) * inv * sc);
            }
            __syncthreads();
        }
        unsigned long long l_str = (unsigned long long)nkv * max_seq * hd;
        unsigned long long b_str = (unsigned long long)num_layers * l_str;
        unsigned long long dst   = (unsigned long long)b * b_str + (unsigned long long)layer_idx * l_str +
                                   ((unsigned long long)h * max_seq + pos) * hd;
        if (rope_interleaved != 0) {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + 2u * i]), x1 = bf16_to_f32(K[kv_off + 2u * i + 1u]);
                float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
                K_cache[dst + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (unsigned int i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + i]), x1 = bf16_to_f32(K[kv_off + half_rd + i]);
                float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
                K_cache[dst + i]           = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (unsigned int d = tid + rd; d < hd; d += 64u) K_cache[dst + d] = K[kv_off + d];
        for (unsigned int d = tid; d < hd; d += 64u)      V_cache[dst + d] = V[kv_off + d];
    }
}

__global__ void drex_res_flash_gqa(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    const unsigned int* __restrict__ meta,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers, float scale)
{
    __shared__ float sm[64];
    __shared__ float ts[32];
    __shared__ float tm[2];
    unsigned int h = blockIdx.x, gt = blockIdx.y, lid = threadIdx.x;
    if (h >= nh || gt >= total_tok) return;

    unsigned int b = 0u, past = 0u, qi = gt;
    if (B == 1u) { b = 0u; past = meta[0]; qi = gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = meta[B + bi], sl = meta[2u * B + bi];
            if (gt >= off && gt < off + sl) { b = bi; past = meta[bi]; qi = gt - off; break; }
        }
    }
    unsigned int kvh    = h / (nh / nkv);
    unsigned int kv_len = past + qi + 1u;
    if (kv_len > max_seq) kv_len = max_seq;

    unsigned long long q_off = ((unsigned long long)gt * nh + h) * hd;
    unsigned long long l_str = (unsigned long long)nkv * max_seq * hd;
    unsigned long long b_str = (unsigned long long)num_layers * l_str;
    unsigned long long kv_p  = (unsigned long long)b * b_str + (unsigned long long)layer_idx * l_str +
                               (unsigned long long)kvh * max_seq * hd;

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ar[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < hd) qr[r] = bf16_to_f32(Q[q_off + d]);
    }
    if (lid == 0u) { tm[0] = -3.402823466e+38f; tm[1] = 0.0f; }
    __syncthreads();

    for (unsigned int t0 = 0u; t0 < kv_len; t0 += 32u) {
        unsigned int tlen = min(32u, kv_len - t0);
        for (unsigned int j = 0u; j < tlen; ++j) {
            unsigned long long krow = kv_p + (unsigned long long)(t0 + j) * hd;
            float psum = 0.0f;
            for (unsigned int r = 0u; r < 4u; ++r) {
                unsigned int d = lid + r * 64u;
                if (d < hd) psum = fmaf(qr[r], bf16_to_f32(K_cache[krow + d]), psum);
            }
            sm[lid] = psum; __syncthreads();
            for (unsigned int s = 32u; s > 0u; s >>= 1u) { if (lid < s) sm[lid] += sm[lid + s]; __syncthreads(); }
            if (lid == 0u) ts[j] = sm[0] * scale;
            __syncthreads();
        }
        if (lid == 0u) {
            float mt = -3.402823466e+38f;
            for (unsigned int j = 0u; j < tlen; ++j) mt = fmaxf(mt, ts[j]);
            float mo = tm[0], lo = tm[1], mn = fmaxf(mo, mt);
            float rsc = (lo > 0.0f) ? expf(mo - mn) : 0.0f;
            float lp  = 0.0f;
            for (unsigned int j = 0u; j < tlen; ++j) { float p = expf(ts[j] - mn); ts[j] = p; lp += p; }
            tm[0] = mn; tm[1] = rsc;
            sm[0] = lo * rsc + lp;
        }
        __syncthreads();
        float rsc = tm[1];
        for (unsigned int r = 0u; r < 4u; ++r) ar[r] *= rsc;
        for (unsigned int j = 0u; j < tlen; ++j) {
            float p = ts[j];
            unsigned long long vrow = kv_p + (unsigned long long)(t0 + j) * hd;
            for (unsigned int r = 0u; r < 4u; ++r) {
                unsigned int d = lid + r * 64u;
                if (d < hd) ar[r] = fmaf(p, bf16_to_f32(V_cache[vrow + d]), ar[r]);
            }
        }
        if (lid == 0u) tm[1] = sm[0];
        __syncthreads();
    }
    float inv_l = (tm[1] > 0.0f) ? (1.0f / tm[1]) : 0.0f;
    for (unsigned int r = 0u; r < 4u; ++r) {
        unsigned int d = lid + r * 64u;
        if (d < hd) Out[q_off + d] = f32_to_bf16(ar[r] * inv_l);
    }
}

__global__ void drex_res_argmax_s1(
    const unsigned short* __restrict__ Logits,
    float* __restrict__ PartVal, unsigned int* __restrict__ PartIdx,
    unsigned int V, unsigned int n_chunks)
{
    __shared__ float sv[256];
    __shared__ unsigned int si[256];
    unsigned int cid = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    unsigned int chunk_sz = (V + n_chunks - 1u) / n_chunks;
    unsigned int start = cid * chunk_sz, end = min(V, start + chunk_sz);
    unsigned long long base = (unsigned long long)b * V;
    float bv = -3.402823466e+38f;
    unsigned int bi = 0u;
    for (unsigned int i = start + tid; i < end; i += 256u) {
        float v = bf16_to_f32(Logits[base + i]);
        if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        unsigned int o = b * n_chunks + cid;
        PartVal[o] = sv[0]; PartIdx[o] = si[0];
    }
}

__global__ void drex_res_argmax_s2(
    const float* __restrict__ PartVal, const unsigned int* __restrict__ PartIdx,
    unsigned int* __restrict__ OutIdx, unsigned int n_chunks)
{
    __shared__ float sv[256];
    __shared__ unsigned int si[256];
    unsigned int b = blockIdx.x, tid = threadIdx.x;
    unsigned int base = b * n_chunks;
    float bv = -3.402823466e+38f;
    unsigned int bi = 0u;
    for (unsigned int i = tid; i < n_chunks; i += 256u) {
        float v = PartVal[base + i];
        unsigned int idx = PartIdx[base + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) OutIdx[b] = si[0];
}

} // extern "C"
)HIP";

inline std::string build_hip_kernel_source() {
    std::string src;
    src.reserve(64000);
    src += kHipKernelsSrc1;
    src += kHipKernelsSrc2;
    src += kHipKernelsSrc3;
    src += kHipFlashSrc;
    src += kHipExtraSrc1;
    src += kHipExtraSrc2;
    src += kHipResidentSrc1;
    src += kHipResidentSrc2;
    return src;
}

struct RocmTicketState {
    void* dX = nullptr;
    void* dW = nullptr;
    void* dB = nullptr;
    void* dY = nullptr;
    bool  owns_w = false;
    bf16* dst_y = nullptr;
    std::size_t M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

class RocmResidentTransformer;

static void drex_rocm_anchor() noexcept {}

static void* load_rocm_lib(std::initializer_list<const char*> names) noexcept {
    try {
#if defined(_WIN32)
        for (const char* n : names) {
            if (void* h = static_cast<void*>(LoadLibraryA(n))) return h;
        }
        namespace fs = std::filesystem;
        std::vector<fs::path> dirs;
        HMODULE hm = nullptr;
        char mod_path[MAX_PATH] = {};
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&drex_rocm_anchor), &hm) &&
            GetModuleFileNameA(hm, mod_path, MAX_PATH) > 0) {
            fs::path mdir = fs::path(mod_path).parent_path();
            dirs.push_back(mdir / "rocm");
            dirs.push_back(mdir);
            dirs.push_back(mdir.parent_path() / "lib" / "rocm");
            dirs.push_back(mdir.parent_path() / "lib");
        }
        dirs.push_back(fs::current_path() / "lib" / "rocm");
        dirs.push_back(fs::current_path() / "lib");
        if (const char* hp = std::getenv("HIP_PATH"); hp && *hp) {
            dirs.push_back(fs::path(hp) / "bin");
        }
        for (const auto& d : dirs) {
            for (const char* n : names) {
                fs::path full = d / n;
                std::error_code ec;
                if (!fs::exists(full, ec)) continue;
                std::string s = full.string();
                if (void* h = static_cast<void*>(
                        LoadLibraryExA(s.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))) {
                    return h;
                }
            }
        }
#else
        namespace fs = std::filesystem;
        for (const char* n : names) {
            if (void* h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) return h;
        }
        std::vector<fs::path> dirs = {
            fs::path("./lib/rocm"),
            fs::path("./lib"),
            fs::path("../lib/rocm"),
            fs::path("../lib"),
        };
        if (const char* rp = std::getenv("ROCM_PATH"); rp && *rp) {
            dirs.push_back(fs::path(rp) / "lib");
        }
        dirs.push_back(fs::path("/opt/rocm/lib"));
        for (const auto& d : dirs) {
            for (const char* n : names) {
                fs::path full = d / n;
                if (void* h = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
            }
        }
#endif
    } catch (...) {
    }
    return nullptr;
}

class RocmBackend final : public IComputeBackend {
public:
    explicit RocmBackend(int device_ordinal = 0) : dev_ordinal_(device_ordinal) {
        caps_.device_class = DeviceClass::GPU;
        caps_.backend      = BackendKind::ROCm;
        caps_.vendor       = "AMD";
        caps_.device_index = static_cast<std::uint32_t>(std::max(0, device_ordinal));
        caps_.name         = "AMD ROCm/HIP GPU (not detected)";
    }

    ~RocmBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::ROCm; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::GPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        if (!load_libs()) {
            return fail(ErrorCode::BackendUnavailable, "AMD ROCm/HIP or hipRTC library not found");
        }
        if (hipInit_ && hipInit_(0) != hipSuccess) {
            return fail(ErrorCode::BackendUnavailable, "hipInit failed");
        }
        int count = 0;
        if (hipGetDeviceCount_(&count) != hipSuccess || count <= dev_ordinal_ || dev_ordinal_ < 0) {
            return fail(ErrorCode::BackendUnavailable, "No AMD ROCm GPU at requested ordinal");
        }
        if (hipSetDevice_(dev_ordinal_) != hipSuccess) {
            return fail(ErrorCode::BackendUnavailable, "hipSetDevice failed");
        }

        char name[256] = {};
        if (hipDeviceGetName_) (void)hipDeviceGetName_(name, sizeof(name) - 1, dev_ordinal_);
        std::size_t vram = 0;
        if (hipDeviceTotalMem_) (void)hipDeviceTotalMem_(&vram, dev_ordinal_);

        caps_.name               = name[0] ? std::string(name) : ("AMD ROCm GPU #" + std::to_string(dev_ordinal_));
        caps_.driver_ver         = "ROCm-HIP";
        caps_.global_mem_mb      = vram / (1024ULL * 1024ULL);
        caps_.warp_or_subgroup   = (caps_.name.find("Instinct") != std::string::npos ||
                                    caps_.name.find("MI") != std::string::npos) ? 64u : 32u;
        caps_.is_uma             = false;
        caps_.supports_zero_copy = false;
        caps_.memory_domain      = MemoryDomain::DeviceLocalVRAM;
        caps_.supports_fp16      = true;
        caps_.supports_bf16      = true;
        caps_.supports_int8_dp4a = true;
        caps_.supports_int4      = true;
        caps_.supports_tensor_cores = (caps_.warp_or_subgroup == 64u);
        if (count > 1 && hipDeviceCanAccessPeer_) {
            for (int oi = 0; oi < count; ++oi) {
                if (oi == dev_ordinal_) continue;
                int can = 0;
                if (hipDeviceCanAccessPeer_(&can, dev_ordinal_, oi) == hipSuccess && can != 0) {
                    caps_.supports_p2p = true;
                    break;
                }
            }
        }

        if (hipStreamCreate_(&stream_) != hipSuccess) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "hipStreamCreate failed");
        }

        const std::string kernel_src = build_hip_kernel_source();
        auto fnv1a64 = [](std::string_view s) -> std::string {
            std::uint64_t h = 14695981039346656037ULL;
            for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ULL; }
            char hex[17] = {};
            std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
            return std::string(hex);
        };

        std::filesystem::path cache_dir;
        {
            std::error_code ec;
            cache_dir = std::filesystem::temp_directory_path(ec) / "drex_hip_cache";
        }
        const std::filesystem::path cache_file = cache_dir.empty() ? std::filesystem::path{}
            : (cache_dir / ("drex_hip_" + std::to_string(dev_ordinal_) + "_" + fnv1a64(kernel_src) + ".hsaco"));

        std::string code;
        bool loaded_cached = false;
        if (!cache_file.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(cache_file, ec)) {
                std::ifstream ifs(cache_file, std::ios::binary);
                if (ifs) {
                    code.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    if (code.size() > 64 && hipModuleLoadData_(&mod_, code.data()) == hipSuccess) {
                        loaded_cached = true;
                    } else {
                        code.clear();
                        mod_ = nullptr;
                    }
                }
            }
        }

        if (!loaded_cached) {
            hiprtcProgram prog = nullptr;
            if (hiprtcCreateProgram_(&prog, kernel_src.c_str(), "drex_hip.hip", 0, nullptr, nullptr) != 0) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "hiprtcCreateProgram failed");
            }
            const char* opts[] = {"-O3"};
            if (hiprtcCompileProgram_(prog, 1, opts) != 0) {
                hiprtcDestroyProgram_(&prog);
                shutdown_locked();
                return fail(ErrorCode::InternalError, "hiprtcCompileProgram failed");
            }
            std::size_t code_sz = 0;
            hiprtcGetCodeSize_(prog, &code_sz);
            code.assign(code_sz, '\0');
            hiprtcGetCode_(prog, code.data());
            hiprtcDestroyProgram_(&prog);

            if (hipModuleLoadData_(&mod_, code.data()) != hipSuccess) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "hipModuleLoadData failed");
            }
            if (!cache_file.empty() && code.size() > 64) {
                std::error_code ec;
                std::filesystem::create_directories(cache_dir, ec);
                std::ofstream ofs(cache_file, std::ios::binary | std::ios::trunc);
                if (ofs) ofs.write(code.data(), static_cast<std::streamsize>(code.size()));
            }
        }

        (void)hipModuleGetFunction_(&f_nop_, mod_, "drex_nop");
        (void)hipModuleGetFunction_(&f_bw_, mod_, "drex_bw_stream");
        (void)hipModuleGetFunction_(&f_bf16_, mod_, "drex_gemm_bf16");
        (void)hipModuleGetFunction_(&f_q8_, mod_, "drex_gemm_q8_0");
        (void)hipModuleGetFunction_(&f_q4_, mod_, "drex_gemm_q4_0");
        (void)hipModuleGetFunction_(&f_q5_0_, mod_, "drex_gemm_q5_0");
        (void)hipModuleGetFunction_(&f_q4_k_, mod_, "drex_gemm_q4_k");
        (void)hipModuleGetFunction_(&f_q5_k_, mod_, "drex_gemm_q5_k");
        (void)hipModuleGetFunction_(&f_q6_k_, mod_, "drex_gemm_q6_k");
        (void)hipModuleGetFunction_(&f_f16_, mod_, "drex_gemm_f16");
        (void)hipModuleGetFunction_(&f_dequant_f16_, mod_, "drex_dequant_f16_to_bf16");
        (void)hipModuleGetFunction_(&f_fp8_, mod_, "drex_gemm_fp8_e4m3");
        (void)hipModuleGetFunction_(&f_int8_, mod_, "drex_gemm_int8_scaled");
        (void)hipModuleGetFunction_(&f_q4_1_, mod_, "drex_gemm_q4_1");
        (void)hipModuleGetFunction_(&f_q5_1_, mod_, "drex_gemm_q5_1");
        (void)hipModuleGetFunction_(&f_q2_k_, mod_, "drex_gemm_q2_k");
        (void)hipModuleGetFunction_(&f_q3_k_, mod_, "drex_gemm_q3_k");
        (void)hipModuleGetFunction_(&f_iq4_nl_, mod_, "drex_gemm_iq4_nl");
        (void)hipModuleGetFunction_(&f_iq4_xs_, mod_, "drex_gemm_iq4_xs");
        (void)hipModuleGetFunction_(&f_flash_gqa_, mod_, "drex_flash_gqa_bf16");
        (void)hipModuleGetFunction_(&f_res_rmsnorm_, mod_, "drex_res_rmsnorm");
        (void)hipModuleGetFunction_(&f_res_fused_norm_, mod_, "drex_res_fused_res_norm");
        (void)hipModuleGetFunction_(&f_res_add_, mod_, "drex_res_add_bf16");
        (void)hipModuleGetFunction_(&f_res_swiglu_, mod_, "drex_res_swiglu_bf16");
        (void)hipModuleGetFunction_(&f_res_gather_, mod_, "drex_res_gather_rows");
        (void)hipModuleGetFunction_(&f_res_bf16_to_f32_, mod_, "drex_res_bf16_to_f32");
        (void)hipModuleGetFunction_(&f_res_rope_kv_, mod_, "drex_res_rope_kv");
        (void)hipModuleGetFunction_(&f_res_flash_gqa_, mod_, "drex_res_flash_gqa");
        (void)hipModuleGetFunction_(&f_res_argmax_s1_, mod_, "drex_res_argmax_s1");
        (void)hipModuleGetFunction_(&f_res_argmax_s2_, mod_, "drex_res_argmax_s2");

        if (!f_nop_ || !f_bw_ || !f_bf16_ || !f_q8_ || !f_q4_ || !f_q5_0_ || !f_q4_k_ || !f_q5_k_ || !f_q6_k_) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "hipModuleGetFunction failed");
        }

        if (h_rocblas_ && rocblas_create_ && rocblas_set_stream_ && rocblas_gemm_ex_) {
            if (rocblas_create_(&rocblas_) == 0) {
                (void)rocblas_set_stream_(rocblas_, stream_);
                rocblas_ready_ = true;
            } else {
                rocblas_ = nullptr;
            }
        }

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
        if (hipMemGetInfo_) {
            (void)hipSetDevice_(dev_ordinal_);
            std::size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo_(&free_b, &total_b) == hipSuccess && free_b > 0) {
                return free_b;
            }
        }
        return caps_.global_mem_mb * 1024ull * 1024ull;
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        void* dX = nullptr; void* dW = nullptr; void* dB = nullptr; void* dY = nullptr;
        if (hipMalloc_(&dX, hX.size() * 2) != hipSuccess || hipMalloc_(&dW, hW.size() * 2) != hipSuccess ||
            hipMalloc_(&dB, 16) != hipSuccess || hipMalloc_(&dY, M * N * 2) != hipSuccess) {
            if (dX) hipFree_(dX); if (dW) hipFree_(dW); if (dB) hipFree_(dB); if (dY) hipFree_(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm bench alloc failed");
        }
        hipMemcpyHtoDAsync_(dX, hX.data(), hX.size() * 2, stream_);
        hipMemcpyHtoDAsync_(dW, hW.data(), hW.size() * 2, stream_);
        hipStreamSynchronize_(stream_);

        unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(N),
                     uK = static_cast<unsigned int>(K), uRb = 0;
        int hb = 0;
        void* args[] = {&dX, &dW, &dB, &dY, &uM, &uN, &uK, &uRb, &hb};
        unsigned int gx = (uN + 15u) / 16u, gy = (uM + 15u) / 16u;
        auto run_once = [&]() {
            if (rocblas_ready_ && M >= 8 && run_rocblas_bf16(dX, dW, dY, M, N, K)) return;
            hipModuleLaunchKernel_(f_bf16_, gx, gy, 1, 16, 16, 1, 0, stream_, args, nullptr);
        };
        run_once();
        hipStreamSynchronize_(stream_);

        const int reps = std::max(1, iters);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) run_once();
        hipStreamSynchronize_(stream_);
        auto t1 = std::chrono::steady_clock::now();
        hipFree_(dX); hipFree_(dW); hipFree_(dB); hipFree_(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        std::size_t bytes = std::max<std::size_t>(N * K * 2, 16ULL * 1024 * 1024);
        unsigned int n4 = static_cast<unsigned int>(bytes / 16);
        void* dA = nullptr; void* dB = nullptr;
        if (hipMalloc_(&dA, bytes) != hipSuccess || hipMalloc_(&dB, bytes) != hipSuccess) {
            if (dA) hipFree_(dA); if (dB) hipFree_(dB);
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm BW alloc failed");
        }
        void* args[] = {&dA, &dB, &n4};
        unsigned int gx = (n4 + 255u) / 256u;
        hipModuleLaunchKernel_(f_bw_, gx, 1, 1, 256, 1, 1, 0, stream_, args, nullptr);
        hipStreamSynchronize_(stream_);
        const int reps = std::max(1, iters);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            hipModuleLaunchKernel_(f_bw_, gx, 1, 1, 256, 1, 1, 0, stream_, args, nullptr);
        }
        hipStreamSynchronize_(stream_);
        auto t1 = std::chrono::steady_clock::now();
        hipFree_(dA); hipFree_(dB);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(reps);
        return sec > 0.0 ? (2.0 * static_cast<double>(n4) * 16.0 / sec) / 1e9 : 0.0;
    }

    // ---- Schema v6: profile-driven rocBLAS vs native-kernel crossover ----
    // rocBLAS serves M > gemv_max_m (probed GEMV->GEMM crossover; pre-v6 static cutoff: M >= 8)
    // unless the native HIP tiles won the prefill sweep ("native").
    bool rocblas_for(WeightFormat f, std::size_t M) const noexcept {
        if (!rocblas_ready_) return false;
        const GpuDtypeKernelPolicy* p = tuned_policy(f);
        if (!p) return M >= 8;
        if (p->prefill_variant == "native") return false;
        return M > std::clamp<std::size_t>(p->gemv_max_m, 1, 64);
    }

    std::vector<std::string> kernel_variants(WeightFormat fmt, bool decode) const override {
        if (!decode && rocblas_ready_ && (fmt == WeightFormat::BF16 || fmt == WeightFormat::F16)) return {"rocblas", "native"};
        return {};
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
        AcceleratorProfile prof;
        prof.caps = caps_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            (void)hipSetDevice_(dev_ordinal_);
            void* dDummy = nullptr;
            if (hipMalloc_(&dDummy, 16) == hipSuccess) {
                void* args[] = {&dDummy};
                hipModuleLaunchKernel_(f_nop_, 1, 1, 1, 1, 1, 1, 0, stream_, args, nullptr);
                hipStreamSynchronize_(stream_);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 60; ++i) {
                    hipModuleLaunchKernel_(f_nop_, 1, 1, 1, 1, 1, 1, 0, stream_, args, nullptr);
                    hipStreamSynchronize_(stream_);
                }
                auto t1 = std::chrono::steady_clock::now();
                hipFree_(dDummy);
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 60.0;
                prof.launch_latency_us = us * 0.6;
                prof.sync_latency_us   = us * 0.4;
            }
            const std::size_t xfer = 8ULL * 1024 * 1024;
            void* pHost = nullptr;
            std::vector<std::uint8_t> hBuf;
            const bool is_pin = (hipHostMalloc_ && hipHostMalloc_(&pHost, xfer, 0) == hipSuccess && pHost);
            void* hPtr = is_pin ? pHost : (hBuf.assign(xfer, 1), static_cast<void*>(hBuf.data()));
            void* dBuf = nullptr;
            if (hipMalloc_(&dBuf, xfer) == hipSuccess) {
                hipMemcpyHtoDAsync_(dBuf, hPtr, xfer, stream_);
                hipStreamSynchronize_(stream_);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 4; ++i) hipMemcpyHtoDAsync_(dBuf, hPtr, xfer, stream_);
                hipStreamSynchronize_(stream_);
                auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < 4; ++i) hipMemcpyDtoHAsync_(hPtr, dBuf, xfer, stream_);
                hipStreamSynchronize_(stream_);
                auto t2 = std::chrono::steady_clock::now();
                hipFree_(dBuf);
                double s1 = std::chrono::duration<double>(t1 - t0).count() / 4.0;
                double s2 = std::chrono::duration<double>(t2 - t1).count() / 4.0;
                prof.h2d_bw_gbps = s1 > 0.0 ? (static_cast<double>(xfer) / s1) / 1e9 : 24.0;
                prof.d2h_bw_gbps = s2 > 0.0 ? (static_cast<double>(xfer) / s2) / 1e9 : 24.0;
            }
            if (is_pin && hipHostFree_) hipHostFree_(pHost);
        }

        auto gf = bench_compute_gflops(256, 2048, 2048, 4);
        auto bw = bench_bandwidth_gbps(4096, 4096, 4);
        prof.peak_fp32_gflops = gf ? *gf : 500.0;
        prof.peak_fp16_gflops = prof.peak_fp32_gflops;
        prof.peak_bf16_gflops = prof.peak_fp32_gflops;
        prof.peak_int8_gops   = prof.peak_fp32_gflops * 1.5;
        prof.peak_int4_gops   = prof.peak_fp32_gflops * 2.0;
        prof.mem_bw_gbps      = bw ? *bw : 500.0;
        const double bws      = std::max(1.0, prof.mem_bw_gbps);
        prof.ridge_ai_fp16    = prof.peak_fp16_gflops / bws;
        prof.ridge_ai_q8      = prof.peak_int8_gops / bws;
        prof.ridge_ai_q4      = prof.peak_int4_gops / bws;
        return prof;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight, std::size_t row_begin, std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
        std::size_t off = 0, len = 0;
        if (!slice_bytes(full_weight, row_begin, row_count, off, len)) {
            return fail(ErrorCode::UnsupportedDtype, "ROCm weight shard format unsupported");
        }
        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        void* dW = nullptr;
        if (hipMalloc_(&dW, len) != hipSuccess) return fail(ErrorCode::OutOfDeviceMemory, "hipMalloc shard failed");
        hipMemcpyHtoDAsync_(dW, full_weight.ptr + off, len, stream_);
        hipStreamSynchronize_(stream_);

        DeviceBuffer buf;
        buf.backend       = BackendKind::ROCm;
        buf.domain        = caps_.memory_domain;
        buf.native_handle = dW;
        buf.size_bytes    = len;
        return buf;
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            (void)hipSetDevice_(dev_ordinal_);
            hipFree_(buf.native_handle);
            buf.native_handle = nullptr;
        }
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc, const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
        if (!desc.weight || !desc.input_x || !desc.output_y ||
            desc.M == 0 || desc.row_count == 0 || desc.K == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ROCm LinearOpDesc");
        }
        const auto fmt = desc.weight->format;
        hipFunction_t fn = select_linear_fn(*desc.weight, desc.K);
        if (!fn) {
            return fail(ErrorCode::UnsupportedDtype, "ROCm unsupported weight format or kernel missing");
        }

        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        const bool has_bias = (desc.bias_f32 != nullptr || desc.bias_bf16 != nullptr);
        const std::size_t x_bytes = desc.M * desc.K * sizeof(bf16);
        const std::size_t b_bytes = has_bias ? desc.N_total * sizeof(float) : 16u;
        const std::size_t y_bytes = desc.M * desc.row_count * sizeof(bf16);
        if (!ensure_scratch(x_bytes, b_bytes, y_bytes)) {
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm scratch alloc failed");
        }

        auto st = std::make_unique<RocmTicketState>();
        st->dX = scratch_x_; st->dB = scratch_b_; st->dY = scratch_y_;
        if (x_bytes <= 16u * 1024u * 1024u && ensure_pinned_host(pinned_x_, pinned_x_cap_, x_bytes)) {
            std::memcpy(pinned_x_, desc.input_x, x_bytes);
            hipMemcpyHtoDAsync_(st->dX, pinned_x_, x_bytes, stream_);
        } else {
            hipMemcpyHtoDAsync_(st->dX, desc.input_x, x_bytes, stream_);
        }

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->dW = cached_weight_shard->native_handle;
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                return fail(ErrorCode::UnsupportedDtype, "ROCm weight slice failed");
            }
            if (hipMalloc_(&st->dW, len) != hipSuccess) {
                return fail(ErrorCode::OutOfDeviceMemory, "ROCm weight alloc failed");
            }
            st->owns_w = true;
            hipMemcpyHtoDAsync_(st->dW, desc.weight->ptr + off, len, stream_);
        }

        int hb = has_bias ? 1 : 0;
        if (hb) {
            if (desc.bias_f32) {
                hipMemcpyHtoDAsync_(st->dB, desc.bias_f32, b_bytes, stream_);
            } else {
                std::vector<float> tmp_b(desc.N_total);
                for (std::size_t i = 0; i < desc.N_total; ++i) tmp_b[i] = desc.bias_bf16[i].to_float();
                hipMemcpyHtoDAsync_(st->dB, tmp_b.data(), b_bytes, stream_);
                hipStreamSynchronize_(stream_);
            }
        }

        bool ok = false;
        if (rocblas_for(fmt, desc.M) && fmt == WeightFormat::BF16 && !hb) {
            ok = run_rocblas_bf16(st->dX, st->dW, st->dY, desc.M, desc.row_count, desc.K);
        } else if (rocblas_for(fmt, desc.M) && fmt == WeightFormat::F16 && !hb && f_dequant_f16_) {
            const std::size_t wb_bytes = desc.row_count * desc.K * sizeof(bf16);
            if (ensure_w_bf16_scratch(wb_bytes)) {
                unsigned long long tot = static_cast<unsigned long long>(desc.row_count) * desc.K;
                void* dargs[] = {&st->dW, &scratch_w_bf16_, &tot};
                if (hipModuleLaunchKernel_(f_dequant_f16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                           1, 1, 256, 1, 1, 0, stream_, dargs, nullptr) == hipSuccess) {
                    ok = run_rocblas_bf16(st->dX, scratch_w_bf16_, st->dY, desc.M, desc.row_count, desc.K);
                }
            }
        }
        if (!ok) {
            unsigned int uM = static_cast<unsigned int>(desc.M),
                         uNs = static_cast<unsigned int>(desc.row_count),
                         uK = static_cast<unsigned int>(desc.K),
                         uRb = static_cast<unsigned int>(desc.row_begin);
            float ts = desc.weight->tensor_scale;
            void* args[] = {&st->dX, &st->dW, &st->dB, &st->dY, &uM, &uNs, &uK, &uRb, &hb, &ts};
            unsigned int bx = 256u, by = 1u, gx = (uNs + 3u) / 4u, gy = uM;
            if (fmt == WeightFormat::BF16) {
                bx = 16u; by = 16u; gx = (uNs + 15u) / 16u; gy = (uM + 15u) / 16u;
            }
            ok = (hipModuleLaunchKernel_(fn, gx, gy, 1, bx, by, 1, 0, stream_, args, nullptr) == hipSuccess);
        }
        if (!ok) {
            release_state(st.get());
            return fail(ErrorCode::DeviceLost, "ROCm kernel launch failed");
        }

        st->dst_y = desc.output_y; st->M = desc.M; st->N_total = desc.N_total;
        st->row_begin = desc.row_begin; st->row_count = desc.row_count;
        AsyncTicket t;
        t.backend = BackendKind::ROCm;
        t.handle  = st.release();
        t.pending = true;
        return t;
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<RocmTicketState> st(static_cast<RocmTicketState*>(ticket.handle));
        ticket.handle = nullptr;
        ticket.pending = false;

        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        hipError_t r = hipStreamSynchronize_(stream_);
        if (r == hipSuccess && st->dst_y) {
            const std::size_t elems   = st->M * st->row_count;
            const std::size_t y_bytes = elems * sizeof(bf16);
            const bf16* y_src = nullptr;
            if (y_bytes <= 16u * 1024u * 1024u && ensure_pinned_host(pinned_y_, pinned_y_cap_, y_bytes)) {
                hipMemcpyDtoHAsync_(pinned_y_, st->dY, y_bytes, stream_);
                r = hipStreamSynchronize_(stream_);
                y_src = static_cast<const bf16*>(pinned_y_);
            } else {
                if (host_y_stage_.size() < elems) host_y_stage_.resize(elems);
                hipMemcpyDtoHAsync_(host_y_stage_.data(), st->dY, y_bytes, stream_);
                r = hipStreamSynchronize_(stream_);
                y_src = host_y_stage_.data();
            }
            if (r == hipSuccess && y_src) {
                for (std::size_t m = 0; m < st->M; ++m) {
                    std::memcpy(st->dst_y + m * st->N_total + st->row_begin,
                                y_src + m * st->row_count, st->row_count * sizeof(bf16));
                }
            }
        }
        release_state(st.get());
        return (r == hipSuccess) ? Status{} : fail(ErrorCode::DeviceLost, "ROCm wait failed");
    }

    Status execute_flash_gqa(const FlashGqaDesc& desc) override {
        if (!available_ || !f_flash_gqa_) return fail(ErrorCode::BackendUnavailable, "ROCm FlashAttention-2 not ready");
        if (!desc.Q || !desc.K_cache || !desc.V_cache || !desc.Out ||
            desc.seq_q == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256) {
            return fail(ErrorCode::InvalidArgument, "Invalid FlashGqaDesc for ROCm");
        }
        std::lock_guard<std::mutex> lk(mu_);
        (void)hipSetDevice_(dev_ordinal_);
        const std::size_t q_bytes  = desc.seq_q * desc.num_heads * desc.head_dim * sizeof(bf16);
        const std::size_t kv_bytes = desc.num_kv_heads * desc.max_seq * desc.head_dim * sizeof(bf16);
        void* dQ = nullptr; void* dK = nullptr; void* dV = nullptr; void* dO = nullptr;
        if (hipMalloc_(&dQ, q_bytes) != hipSuccess || hipMalloc_(&dK, kv_bytes) != hipSuccess ||
            hipMalloc_(&dV, kv_bytes) != hipSuccess || hipMalloc_(&dO, q_bytes) != hipSuccess) {
            if (dQ) hipFree_(dQ); if (dK) hipFree_(dK); if (dV) hipFree_(dV); if (dO) hipFree_(dO);
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm FlashAttention alloc failed");
        }
        hipMemcpyHtoDAsync_(dQ, desc.Q, q_bytes, stream_);
        hipMemcpyHtoDAsync_(dK, desc.K_cache, kv_bytes, stream_);
        hipMemcpyHtoDAsync_(dV, desc.V_cache, kv_bytes, stream_);
        unsigned int u_sq = static_cast<unsigned int>(desc.seq_q),
                     u_pl = static_cast<unsigned int>(desc.past_len),
                     u_ms = static_cast<unsigned int>(desc.max_seq),
                     u_nh = static_cast<unsigned int>(desc.num_heads),
                     u_nk = static_cast<unsigned int>(desc.num_kv_heads),
                     u_hd = static_cast<unsigned int>(desc.head_dim);
        float scale = 1.0f / std::sqrt(static_cast<float>(desc.head_dim));
        void* args[] = {&dQ, &dK, &dV, &dO, &u_sq, &u_pl, &u_ms, &u_nh, &u_nk, &u_hd, &scale};
        unsigned int gx = static_cast<unsigned int>(desc.num_heads * desc.seq_q);
        hipError_t r = hipModuleLaunchKernel_(f_flash_gqa_, gx, 1, 1, 64, 1, 1, 0, stream_, args, nullptr);
        if (r == hipSuccess) {
            hipMemcpyDtoHAsync_(desc.Out, dO, q_bytes, stream_);
            r = hipStreamSynchronize_(stream_);
        }
        hipFree_(dQ); hipFree_(dK); hipFree_(dV); hipFree_(dO);
        return (r == hipSuccess) ? Status{} : fail(ErrorCode::DeviceLost, "ROCm FlashAttention failed");
    }

    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(
        const ResidentModelDesc& desc) override;

private:
    friend class RocmResidentTransformer;

    hipFunction_t select_linear_fn(const QuantLinearWeight& w, std::size_t K) const noexcept {
        const auto fmt = w.format;
        if (fmt == WeightFormat::BF16) return f_bf16_;
        if (fmt == WeightFormat::F16)  return f_f16_;
        if (fmt == WeightFormat::FP8_E4M3 && w.row_scales == nullptr) return f_fp8_;
        if (fmt == WeightFormat::INT8_SCALED && w.row_scales == nullptr) return f_int8_;
        if (fmt == WeightFormat::GGUF_Q8_0)   return f_q8_;
        if (fmt == WeightFormat::GGUF_Q4_0)   return f_q4_;
        if (fmt == WeightFormat::GGUF_Q4_1)   return f_q4_1_;
        if (fmt == WeightFormat::GGUF_Q5_0)   return f_q5_0_;
        if (fmt == WeightFormat::GGUF_Q5_1)   return f_q5_1_;
        if (fmt == WeightFormat::GGUF_IQ4_NL) return f_iq4_nl_;
        if (fmt == WeightFormat::GGUF_Q2_K && (K % 256) == 0) return f_q2_k_;
        if (fmt == WeightFormat::GGUF_Q3_K && (K % 256) == 0) return f_q3_k_;
        if (fmt == WeightFormat::GGUF_Q4_K && (K % 256) == 0) return f_q4_k_;
        if (fmt == WeightFormat::GGUF_Q5_K && (K % 256) == 0) return f_q5_k_;
        if (fmt == WeightFormat::GGUF_Q6_K && (K % 256) == 0) return f_q6_k_;
        if (fmt == WeightFormat::GGUF_IQ4_XS && (K % 256) == 0) return f_iq4_xs_;
        return nullptr;
    }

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
        if (W.format == WeightFormat::GGUF_Q8_0)   { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0)   { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q4_1)   { std::size_t nb = (K + 31) / 32; off = rb * nb * 20; len = rc * nb * 20; return true; }
        if (W.format == WeightFormat::GGUF_Q5_0)   { std::size_t nb = (K + 31) / 32; off = rb * nb * 22; len = rc * nb * 22; return true; }
        if (W.format == WeightFormat::GGUF_Q5_1)   { std::size_t nb = (K + 31) / 32; off = rb * nb * 24; len = rc * nb * 24; return true; }
        if (W.format == WeightFormat::GGUF_IQ4_NL) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q2_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 84;  len = rc * nb * 84;  return true; }
        if (W.format == WeightFormat::GGUF_Q3_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 110; len = rc * nb * 110; return true; }
        if (W.format == WeightFormat::GGUF_Q4_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 144; len = rc * nb * 144; return true; }
        if (W.format == WeightFormat::GGUF_Q5_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 176; len = rc * nb * 176; return true; }
        if (W.format == WeightFormat::GGUF_Q6_K  && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 210; len = rc * nb * 210; return true; }
        if (W.format == WeightFormat::GGUF_IQ4_XS && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 136; len = rc * nb * 136; return true; }
        return false;
    }

    bool ensure_w_bf16_scratch(std::size_t bytes) noexcept {
        if (bytes <= scratch_w_bf16_cap_ && scratch_w_bf16_) return true;
        if (scratch_w_bf16_) { hipFree_(scratch_w_bf16_); scratch_w_bf16_ = nullptr; scratch_w_bf16_cap_ = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 1024u * 1024u);
        if (hipMalloc_(&scratch_w_bf16_, alloc) != hipSuccess) return false;
        scratch_w_bf16_cap_ = alloc;
        return true;
    }

    bool run_rocblas_bf16(void* dX, void* dW, void* dY, std::size_t M, std::size_t N, std::size_t K) noexcept {
        if (!rocblas_ready_ || !rocblas_) return false;
        const float alpha = 1.0f, beta = 0.0f;
        // rocblas_operation_transpose=112, rocblas_operation_none=111, rocblas_datatype_bf16_r=158, rocblas_datatype_f32_r=151
        return rocblas_gemm_ex_(
            rocblas_, 112, 111,
            static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
            &alpha, dW, 158, static_cast<int>(K),
            dX, 158, static_cast<int>(K),
            &beta, dY, 158, static_cast<int>(N),
            dY, 158, static_cast<int>(N),
            151, 0, 0, 0) == 0;
    }

    bool ensure_pinned_host(void*& ptr, std::size_t& cap, std::size_t bytes) noexcept {
        if (!hipHostMalloc_ || !hipHostFree_) return false;
        if (bytes <= cap && ptr) return true;
        if (ptr) { hipHostFree_(ptr); ptr = nullptr; cap = 0; }
        std::size_t alloc = std::max<std::size_t>(bytes, 64u * 1024u);
        if (hipHostMalloc_(&ptr, alloc, 0) != hipSuccess || !ptr) { ptr = nullptr; cap = 0; return false; }
        cap = alloc;
        return true;
    }

    bool ensure_scratch(std::size_t x_bytes, std::size_t b_bytes, std::size_t y_bytes) noexcept {
        auto grow = [&](void*& p, std::size_t& c, std::size_t need, std::size_t min_sz) -> bool {
            if (need <= c) return true;
            if (p) { hipFree_(p); p = nullptr; c = 0; }
            std::size_t a = std::max(need, min_sz);
            if (hipMalloc_(&p, a) != hipSuccess) return false;
            c = a;
            return true;
        };
        return grow(scratch_x_, scratch_x_cap_, x_bytes, 64u * 1024u) &&
               grow(scratch_b_, scratch_b_cap_, b_bytes, 64u * 1024u) &&
               grow(scratch_y_, scratch_y_cap_, y_bytes, 256u * 1024u);
    }

    void release_state(RocmTicketState* st) noexcept {
        if (!st) return;
        if (st->dW && st->owns_w) { hipFree_(st->dW); st->dW = nullptr; }
        st->dX = st->dB = st->dY = nullptr;
    }

    bool load_libs() noexcept {
#if defined(_WIN32)
        h_hip_     = load_rocm_lib({"amdhip64.dll", "amdhip64_6.dll", "amdhip64_7.dll"});
        h_hiprtc_  = load_rocm_lib({"hiprtc.dll", "hiprtc0600.dll"});
        h_rocblas_ = load_rocm_lib({"rocblas.dll"});
#else
        h_hip_     = load_rocm_lib({"libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"});
        h_hiprtc_  = load_rocm_lib({"libhiprtc.so", "libhiprtc.so.6", "libhiprtc.so.5"});
        h_rocblas_ = load_rocm_lib({"librocblas.so", "librocblas.so.4"});
#endif
        if (!h_hip_ || !h_hiprtc_) return false;
        auto sym = [](void* h, const char* n) -> void* {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), n));
#else
            return dlsym(h, n);
#endif
        };

#define LOAD_HIP(var, name) var = reinterpret_cast<decltype(var)>(sym(h_hip_, name)); if (!var) return false;
        LOAD_HIP(hipGetDeviceCount_, "hipGetDeviceCount");
        LOAD_HIP(hipSetDevice_, "hipSetDevice");
        LOAD_HIP(hipStreamCreate_, "hipStreamCreate");
        LOAD_HIP(hipStreamDestroy_, "hipStreamDestroy");
        LOAD_HIP(hipStreamSynchronize_, "hipStreamSynchronize");
        LOAD_HIP(hipMalloc_, "hipMalloc");
        LOAD_HIP(hipFree_, "hipFree");
        LOAD_HIP(hipMemcpyHtoDAsync_, "hipMemcpyHtoDAsync");
        LOAD_HIP(hipMemcpyDtoHAsync_, "hipMemcpyDtoHAsync");
        LOAD_HIP(hipModuleLoadData_, "hipModuleLoadData");
        LOAD_HIP(hipModuleUnload_, "hipModuleUnload");
        LOAD_HIP(hipModuleGetFunction_, "hipModuleGetFunction");
        LOAD_HIP(hipModuleLaunchKernel_, "hipModuleLaunchKernel");
#undef LOAD_HIP

        hipInit_                = reinterpret_cast<pfn_hipInit>(sym(h_hip_, "hipInit"));
        hipDeviceGetName_       = reinterpret_cast<pfn_hipDeviceGetName>(sym(h_hip_, "hipDeviceGetName"));
        hipDeviceTotalMem_      = reinterpret_cast<pfn_hipDeviceTotalMem>(sym(h_hip_, "hipDeviceTotalMem"));
        hipDeviceCanAccessPeer_ = reinterpret_cast<pfn_hipDeviceCanAccessPeer>(sym(h_hip_, "hipDeviceCanAccessPeer"));
        hipMemGetInfo_          = reinterpret_cast<pfn_hipMemGetInfo>(sym(h_hip_, "hipMemGetInfo"));
        hipHostMalloc_          = reinterpret_cast<pfn_hipHostMalloc>(sym(h_hip_, "hipHostMalloc"));
        hipHostFree_            = reinterpret_cast<pfn_hipHostFree>(sym(h_hip_, "hipHostFree"));
        hipMemcpyDtoDAsync_     = reinterpret_cast<pfn_hipMemcpyDtoDAsync>(sym(h_hip_, "hipMemcpyDtoDAsync"));
        hipMemsetAsync_         = reinterpret_cast<pfn_hipMemsetAsync>(sym(h_hip_, "hipMemsetAsync"));

#define LOAD_HRTC(var, name) var = reinterpret_cast<decltype(var)>(sym(h_hiprtc_, name)); if (!var) return false;
        LOAD_HRTC(hiprtcCreateProgram_, "hiprtcCreateProgram");
        LOAD_HRTC(hiprtcCompileProgram_, "hiprtcCompileProgram");
        LOAD_HRTC(hiprtcGetCodeSize_, "hiprtcGetCodeSize");
        LOAD_HRTC(hiprtcGetCode_, "hiprtcGetCode");
        LOAD_HRTC(hiprtcDestroyProgram_, "hiprtcDestroyProgram");
#undef LOAD_HRTC

        if (h_rocblas_) {
            rocblas_create_     = reinterpret_cast<pfn_rocblas_create_handle>(sym(h_rocblas_, "rocblas_create_handle"));
            rocblas_destroy_    = reinterpret_cast<pfn_rocblas_destroy_handle>(sym(h_rocblas_, "rocblas_destroy_handle"));
            rocblas_set_stream_ = reinterpret_cast<pfn_rocblas_set_stream>(sym(h_rocblas_, "rocblas_set_stream"));
            rocblas_gemm_ex_    = reinterpret_cast<pfn_rocblas_gemm_ex>(sym(h_rocblas_, "rocblas_gemm_ex"));
            if (!rocblas_create_ || !rocblas_destroy_ || !rocblas_set_stream_ || !rocblas_gemm_ex_) h_rocblas_ = nullptr;
        }
        return true;
    }

    void shutdown_locked() noexcept {
        if (rocblas_ && rocblas_destroy_) { rocblas_destroy_(rocblas_); rocblas_ = nullptr; }
        rocblas_ready_ = false;
        if (pinned_x_ && hipHostFree_) { hipHostFree_(pinned_x_); pinned_x_ = nullptr; pinned_x_cap_ = 0; }
        if (pinned_y_ && hipHostFree_) { hipHostFree_(pinned_y_); pinned_y_ = nullptr; pinned_y_cap_ = 0; }
        if (scratch_x_)      { hipFree_(scratch_x_);      scratch_x_ = nullptr;      scratch_x_cap_ = 0; }
        if (scratch_b_)      { hipFree_(scratch_b_);      scratch_b_ = nullptr;      scratch_b_cap_ = 0; }
        if (scratch_y_)      { hipFree_(scratch_y_);      scratch_y_ = nullptr;      scratch_y_cap_ = 0; }
        if (scratch_w_bf16_) { hipFree_(scratch_w_bf16_); scratch_w_bf16_ = nullptr; scratch_w_bf16_cap_ = 0; }
        if (mod_)    { hipModuleUnload_(mod_); mod_ = nullptr; }
        if (stream_) { hipStreamDestroy_(stream_); stream_ = nullptr; }
        available_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    int dev_ordinal_ = 0;
    void* h_hip_     = nullptr;
    void* h_hiprtc_  = nullptr;
    void* h_rocblas_ = nullptr;
    rocblas_handle rocblas_ = nullptr;
    bool rocblas_ready_ = false;
    AcceleratorCaps caps_;
    bool available_ = false;
    hipStream_t   stream_ = nullptr;
    hipModule_t   mod_    = nullptr;
    hipFunction_t f_nop_ = nullptr, f_bw_ = nullptr, f_bf16_ = nullptr;
    hipFunction_t f_q8_ = nullptr, f_q4_ = nullptr, f_q5_0_ = nullptr, f_q4_k_ = nullptr, f_q5_k_ = nullptr, f_q6_k_ = nullptr;
    hipFunction_t f_f16_ = nullptr, f_dequant_f16_ = nullptr, f_fp8_ = nullptr, f_int8_ = nullptr;
    hipFunction_t f_q4_1_ = nullptr, f_q5_1_ = nullptr, f_q2_k_ = nullptr, f_q3_k_ = nullptr, f_iq4_nl_ = nullptr, f_iq4_xs_ = nullptr;
    hipFunction_t f_flash_gqa_ = nullptr;
    hipFunction_t f_res_rmsnorm_ = nullptr, f_res_fused_norm_ = nullptr, f_res_add_ = nullptr;
    hipFunction_t f_res_swiglu_ = nullptr, f_res_gather_ = nullptr, f_res_bf16_to_f32_ = nullptr;
    hipFunction_t f_res_rope_kv_ = nullptr, f_res_flash_gqa_ = nullptr;
    hipFunction_t f_res_argmax_s1_ = nullptr, f_res_argmax_s2_ = nullptr;
    void* scratch_x_ = nullptr; void* scratch_b_ = nullptr; void* scratch_y_ = nullptr; void* scratch_w_bf16_ = nullptr;
    std::size_t scratch_x_cap_ = 0, scratch_b_cap_ = 0, scratch_y_cap_ = 0, scratch_w_bf16_cap_ = 0;
    void* pinned_x_ = nullptr; void* pinned_y_ = nullptr;
    std::size_t pinned_x_cap_ = 0, pinned_y_cap_ = 0;
    std::vector<bf16> host_y_stage_;

    pfn_hipInit                hipInit_ = nullptr;
    pfn_hipGetDeviceCount      hipGetDeviceCount_ = nullptr;
    pfn_hipSetDevice           hipSetDevice_ = nullptr;
    pfn_hipDeviceGetName       hipDeviceGetName_ = nullptr;
    pfn_hipDeviceTotalMem      hipDeviceTotalMem_ = nullptr;
    pfn_hipDeviceCanAccessPeer hipDeviceCanAccessPeer_ = nullptr;
    pfn_hipMemGetInfo          hipMemGetInfo_ = nullptr;
    pfn_hipStreamCreate        hipStreamCreate_ = nullptr;
    pfn_hipStreamDestroy       hipStreamDestroy_ = nullptr;
    pfn_hipStreamSynchronize   hipStreamSynchronize_ = nullptr;
    pfn_hipMalloc              hipMalloc_ = nullptr;
    pfn_hipFree                hipFree_ = nullptr;
    pfn_hipHostMalloc          hipHostMalloc_ = nullptr;
    pfn_hipHostFree            hipHostFree_ = nullptr;
    pfn_hipMemcpyHtoDAsync     hipMemcpyHtoDAsync_ = nullptr;
    pfn_hipMemcpyDtoHAsync     hipMemcpyDtoHAsync_ = nullptr;
    pfn_hipMemcpyDtoDAsync     hipMemcpyDtoDAsync_ = nullptr;
    pfn_hipMemsetAsync         hipMemsetAsync_ = nullptr;
    pfn_hipModuleLoadData      hipModuleLoadData_ = nullptr;
    pfn_hipModuleUnload        hipModuleUnload_ = nullptr;
    pfn_hipModuleGetFunction   hipModuleGetFunction_ = nullptr;
    pfn_hipModuleLaunchKernel  hipModuleLaunchKernel_ = nullptr;

    pfn_hiprtcCreateProgram  hiprtcCreateProgram_ = nullptr;
    pfn_hiprtcCompileProgram hiprtcCompileProgram_ = nullptr;
    pfn_hiprtcGetCodeSize    hiprtcGetCodeSize_ = nullptr;
    pfn_hiprtcGetCode        hiprtcGetCode_ = nullptr;
    pfn_hiprtcDestroyProgram hiprtcDestroyProgram_ = nullptr;

    pfn_rocblas_create_handle  rocblas_create_ = nullptr;
    pfn_rocblas_destroy_handle rocblas_destroy_ = nullptr;
    pfn_rocblas_set_stream     rocblas_set_stream_ = nullptr;
    pfn_rocblas_gemm_ex        rocblas_gemm_ex_ = nullptr;
};

class RocmResidentTransformer final : public IResidentTransformer {
public:
    struct LayerDev {
        void* attn_norm = nullptr;
        void* ffn_norm  = nullptr;
        void* wq = nullptr; void* wk = nullptr; void* wv = nullptr; void* wo = nullptr;
        QuantLinearWeight q_meta, k_meta, v_meta, o_meta;
        void* bq = nullptr; void* bk = nullptr; void* bv = nullptr;
        void* qk_norm = nullptr;
        int has_qn = 0, has_kn = 0;
        void* w_gate = nullptr; void* w_up = nullptr; void* w_down = nullptr;
        QuantLinearWeight gate_meta, up_meta, down_meta;
        float eps = 1e-6f;
        int zero_centered = 0;
    };

    explicit RocmResidentTransformer(RocmBackend& backend) : backend_(backend) {}
    ~RocmResidentTransformer() override { destroy(); }

    Status init(const ResidentModelDesc& desc) {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!backend_.available_ || !backend_.f_res_rmsnorm_ || !backend_.f_res_rope_kv_ ||
            !backend_.f_res_flash_gqa_ || !backend_.f_res_argmax_s1_ || !backend_.f_res_argmax_s2_) {
            return fail(ErrorCode::BackendUnavailable, "ROCm resident kernels not initialized");
        }
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.num_heads == 0 ||
            desc.num_kv_heads == 0 || desc.head_dim == 0 || desc.head_dim > 256 ||
            (desc.rotary_dim % 2) != 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc geometry for ROCm");
        }
        (void)backend_.hipSetDevice_(backend_.dev_ordinal_);

        desc_H_ = desc.hidden_size; desc_I_ = desc.intermediate_size; desc_V_ = desc.vocab_size;
        desc_nh_ = desc.num_heads; desc_nkv_ = desc.num_kv_heads; desc_hd_ = desc.head_dim;
        desc_rd_ = desc.rotary_dim; desc_max_ = desc.max_seq_len;
        desc_B_max_ = std::max<std::size_t>(1, desc.max_batch_size);
        desc_layers_ = desc.layers.size();
        has_lm_head_ = desc.has_lm_head;
        final_eps_ = desc.final_norm_eps;
        final_zc_ = desc.final_norm_zero_centered ? 1 : 0;
        rope_interleaved_ = desc.rope_interleaved ? 1 : 0;

        auto up_raw = [&](const void* src, std::size_t bytes) -> void* {
            void* p = nullptr;
            std::size_t ab = std::max<std::size_t>(16, bytes);
            if (backend_.hipMalloc_(&p, ab) != hipSuccess || !p) return nullptr;
            if (src && bytes > 0) {
                backend_.hipMemcpyHtoDAsync_(p, src, bytes, backend_.stream_);
            }
            return p;
        };
        auto up_zero = [&](std::size_t bytes) -> void* {
            std::size_t ab = std::max<std::size_t>(16, bytes);
            void* p = nullptr;
            if (backend_.hipMalloc_(&p, ab) != hipSuccess || !p) return nullptr;
            if (backend_.hipMemsetAsync_) {
                backend_.hipMemsetAsync_(p, 0, ab, backend_.stream_);
            } else {
                std::vector<std::uint8_t> z(ab, 0);
                backend_.hipMemcpyHtoDAsync_(p, z.data(), ab, backend_.stream_);
                backend_.hipStreamSynchronize_(backend_.stream_);
            }
            return p;
        };
        auto up_w = [&](const QuantLinearWeight& w, void*& dp, QuantLinearWeight& meta) -> bool {
            if (!backend_.select_linear_fn(w, w.cols)) return false;
            std::size_t off = 0, len = 0;
            if (!RocmBackend::slice_bytes(w, 0, w.rows, off, len)) return false;
            dp = up_raw(w.ptr + off, len);
            if (!dp) return false;
            meta = w; meta.ptr = nullptr;
            return true;
        };

        d_dummy_ = up_zero(64);
        if (!d_dummy_) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm dummy alloc failed"); }

        const std::size_t half_rd = desc_rd_ / 2;
        std::vector<float> rope_host(2 * desc_max_ * half_rd, 0.0f);
        if (desc.cos_table) std::memcpy(rope_host.data(), desc.cos_table, desc_max_ * half_rd * sizeof(float));
        if (desc.sin_table) std::memcpy(rope_host.data() + desc_max_ * half_rd, desc.sin_table, desc_max_ * half_rd * sizeof(float));
        d_rope_tbl_ = up_raw(rope_host.data(), rope_host.size() * sizeof(float));
        if (!d_rope_tbl_) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm RoPE alloc failed"); }
        backend_.hipStreamSynchronize_(backend_.stream_);

        layers_.reserve(desc_layers_);
        for (const auto& ld : desc.layers) {
            LayerDev lb;
            lb.eps = ld.norm_eps; lb.zero_centered = ld.norm_zero_centered ? 1 : 0;
            lb.attn_norm = up_raw(ld.in_norm_w, desc_H_ * sizeof(bf16));
            lb.ffn_norm  = up_raw(ld.post_norm_w, desc_H_ * sizeof(bf16));
            if (!lb.attn_norm || !lb.ffn_norm ||
                !up_w(ld.wq, lb.wq, lb.q_meta) || !up_w(ld.wk, lb.wk, lb.k_meta) ||
                !up_w(ld.wv, lb.wv, lb.v_meta) || !up_w(ld.wo, lb.wo, lb.o_meta) ||
                !up_w(ld.w_gate, lb.w_gate, lb.gate_meta) || !up_w(ld.w_up, lb.w_up, lb.up_meta) ||
                !up_w(ld.w_down, lb.w_down, lb.down_meta)) {
                layers_.push_back(lb);
                destroy_locked();
                return fail(ErrorCode::UnsupportedDtype, "ROCm resident weight upload failed");
            }
            if (ld.bq) { lb.bq = up_raw(ld.bq, desc_nh_ * desc_hd_ * sizeof(float)); if (!lb.bq) { layers_.push_back(lb); destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm bq alloc failed"); } }
            if (ld.bk) { lb.bk = up_raw(ld.bk, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bk) { layers_.push_back(lb); destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm bk alloc failed"); } }
            if (ld.bv) { lb.bv = up_raw(ld.bv, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bv) { layers_.push_back(lb); destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm bv alloc failed"); } }
            lb.has_qn = ld.q_norm_w ? 1 : 0;
            lb.has_kn = ld.k_norm_w ? 1 : 0;
            if (lb.has_qn || lb.has_kn) {
                std::vector<bf16> qkn(2 * desc_hd_, bf16::from_float(1.0f));
                if (ld.q_norm_w) std::memcpy(qkn.data(), ld.q_norm_w, desc_hd_ * sizeof(bf16));
                if (ld.k_norm_w) std::memcpy(qkn.data() + desc_hd_, ld.k_norm_w, desc_hd_ * sizeof(bf16));
                lb.qk_norm = up_raw(qkn.data(), qkn.size() * sizeof(bf16));
                if (!lb.qk_norm) { layers_.push_back(lb); destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "ROCm qk_norm alloc failed"); }
                backend_.hipStreamSynchronize_(backend_.stream_);
            }
            layers_.push_back(lb);
        }

        if (has_lm_head_) {
            d_final_norm_ = up_raw(desc.final_norm_w, desc_H_ * sizeof(bf16));
            if (!d_final_norm_ || !up_w(desc.lm_head_w, d_lm_head_, lm_head_meta_)) {
                destroy_locked();
                return fail(ErrorCode::UnsupportedDtype, "ROCm lm_head upload failed");
            }
        }

        const std::size_t kv_bytes = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        d_k_cache_ = up_zero(kv_bytes);
        d_v_cache_ = up_zero(kv_bytes);
        if (!d_k_cache_ || !d_v_cache_) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm KV cache alloc failed");
        }
        if (!ensure_scratch_locked(std::max<std::size_t>(16, desc_B_max_ * 8), desc_B_max_)) {
            destroy_locked();
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm resident scratch alloc failed");
        }
        backend_.hipStreamSynchronize_(backend_.stream_);
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return desc_layers_; }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }

    void reset() noexcept override {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        (void)backend_.hipSetDevice_(backend_.dev_ordinal_);
        const std::size_t kv_bytes = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        if (backend_.hipMemsetAsync_) {
            if (d_k_cache_) backend_.hipMemsetAsync_(d_k_cache_, 0, kv_bytes, backend_.stream_);
            if (d_v_cache_) backend_.hipMemsetAsync_(d_v_cache_, 0, kv_bytes, backend_.stream_);
        } else {
            std::vector<std::uint8_t> z(kv_bytes, 0);
            if (d_k_cache_) backend_.hipMemcpyHtoDAsync_(d_k_cache_, z.data(), kv_bytes, backend_.stream_);
            if (d_v_cache_) backend_.hipMemcpyHtoDAsync_(d_v_cache_, z.data(), kv_bytes, backend_.stream_);
        }
        backend_.hipStreamSynchronize_(backend_.stream_);
    }

    void rewind(std::size_t /*new_seq_len*/, std::size_t /*batch_idx*/) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= desc_B_max_) return {};
        std::lock_guard<std::mutex> lk(backend_.mu_);
        (void)backend_.hipSetDevice_(backend_.dev_ordinal_);
        const std::size_t old_bytes = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        const std::size_t new_bytes = batch_size * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
        void* nk = nullptr; void* nv = nullptr;
        if (backend_.hipMalloc_(&nk, new_bytes) != hipSuccess ||
            backend_.hipMalloc_(&nv, new_bytes) != hipSuccess) {
            if (nk) backend_.hipFree_(nk);
            if (nv) backend_.hipFree_(nv);
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm KV resize failed");
        }
        if (backend_.hipMemsetAsync_ && backend_.hipMemcpyDtoDAsync_) {
            backend_.hipMemsetAsync_(nk, 0, new_bytes, backend_.stream_);
            backend_.hipMemsetAsync_(nv, 0, new_bytes, backend_.stream_);
            if (d_k_cache_) backend_.hipMemcpyDtoDAsync_(nk, d_k_cache_, old_bytes, backend_.stream_);
            if (d_v_cache_) backend_.hipMemcpyDtoDAsync_(nv, d_v_cache_, old_bytes, backend_.stream_);
        } else {
            std::vector<std::uint8_t> tmp(new_bytes, 0);
            if (d_k_cache_) backend_.hipMemcpyDtoHAsync_(tmp.data(), d_k_cache_, old_bytes, backend_.stream_);
            backend_.hipStreamSynchronize_(backend_.stream_);
            backend_.hipMemcpyHtoDAsync_(nk, tmp.data(), new_bytes, backend_.stream_);
            std::fill(tmp.begin(), tmp.end(), 0);
            if (d_v_cache_) backend_.hipMemcpyDtoHAsync_(tmp.data(), d_v_cache_, old_bytes, backend_.stream_);
            backend_.hipStreamSynchronize_(backend_.stream_);
            backend_.hipMemcpyHtoDAsync_(nv, tmp.data(), new_bytes, backend_.stream_);
        }
        backend_.hipStreamSynchronize_(backend_.stream_);
        if (d_k_cache_) backend_.hipFree_(d_k_cache_);
        if (d_v_cache_) backend_.hipFree_(d_v_cache_);
        d_k_cache_ = nk; d_v_cache_ = nv; desc_B_max_ = batch_size;
        if (!ensure_scratch_locked(std::max<std::size_t>(tok_cap_, batch_size), batch_size)) {
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm scratch resize failed");
        }
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on ROCm resident");
        std::size_t s = seq_len, p = past_len;
        auto r = forward_batch_greedy(hidden_in, {&s, 1}, {&p, 1}, out_linear_ops, out_linear_rows);
        if (!r) return fail(r.error().code, r.error().message);
        return (*r)[0];
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on ROCm resident");
        std::vector<std::size_t> out;
        auto st = run_impl(hidden_in, nullptr, seq_lens, past_lens, nullptr, &out, false,
                           out_linear_ops, out_linear_rows);
        if (!st) return fail(st.error().code, st.error().message);
        return out;
    }

    Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on ROCm resident");
        std::vector<std::size_t> out;
        auto st = run_impl(hidden_in, nullptr, {&seq_len, 1}, {&past_len, 1}, nullptr, &out, true,
                           out_linear_ops, out_linear_rows);
        if (!st) return fail(st.error().code, st.error().message);
        return out;
    }

    Status forward_logits(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on ROCm resident");
        if (!logits_out) return fail(ErrorCode::InvalidArgument, "Null logits_out");
        return run_impl(hidden_in, nullptr, seq_lens, past_lens, logits_out, nullptr, false,
                        out_linear_ops, out_linear_rows);
    }

    Status forward_layers(
        const bf16* hidden_in, bf16* hidden_out, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!hidden_out) return fail(ErrorCode::InvalidArgument, "Null hidden_out");
        return run_impl(hidden_in, hidden_out, seq_lens, past_lens, nullptr, nullptr, false,
                        out_linear_ops, out_linear_rows);
    }

private:
    static constexpr unsigned int kArgmaxChunks = 32u;

    bool ensure_scratch_locked(std::size_t max_tok, std::size_t max_b) {
        if (max_tok <= tok_cap_ && max_b <= b_cap_ && d_hidden_) return true;
        max_tok = std::max(max_tok, tok_cap_);
        max_b   = std::max(max_b, b_cap_);
        free_scratch_locked();
        auto mk = [&](void*& p, std::size_t bytes) -> bool {
            return backend_.hipMalloc_(&p, std::max<std::size_t>(16, bytes)) == hipSuccess && p;
        };
        bool ok = mk(d_hidden_, max_tok * desc_H_ * 2) &&
                  mk(d_normed_, max_tok * desc_H_ * 2) &&
                  mk(d_delta_, max_tok * desc_H_ * 2) &&
                  mk(d_q_, max_tok * desc_nh_ * desc_hd_ * 2) &&
                  mk(d_k_, max_tok * desc_nkv_ * desc_hd_ * 2) &&
                  mk(d_v_, max_tok * desc_nkv_ * desc_hd_ * 2) &&
                  mk(d_attn_, max_tok * desc_nh_ * desc_hd_ * 2) &&
                  mk(d_gate_, max_tok * desc_I_ * 2) &&
                  mk(d_up_, max_tok * desc_I_ * 2) &&
                  mk(d_gather_, max_b * desc_H_ * 2) &&
                  mk(d_meta_u32_, max_b * 3 * 4) &&
                  mk(d_last_idx_, max_b * 4);
        if (ok && has_lm_head_) {
            ok = mk(d_logits_, max_tok * desc_V_ * 2) &&
                 mk(d_logits_f32_, max_tok * desc_V_ * 4) &&
                 mk(d_part_val_, max_tok * kArgmaxChunks * 4) &&
                 mk(d_part_idx_, max_tok * kArgmaxChunks * 4) &&
                 mk(d_argmax_, max_tok * 4);
        }
        if (!ok) { free_scratch_locked(); return false; }
        tok_cap_ = max_tok; b_cap_ = max_b;
        return true;
    }

    void free_scratch_locked() noexcept {
        auto fr = [&](void*& p) { if (p) { backend_.hipFree_(p); p = nullptr; } };
        fr(d_hidden_); fr(d_normed_); fr(d_delta_); fr(d_q_); fr(d_k_); fr(d_v_); fr(d_attn_);
        fr(d_gate_); fr(d_up_); fr(d_gather_); fr(d_meta_u32_); fr(d_last_idx_);
        fr(d_logits_); fr(d_logits_f32_); fr(d_part_val_); fr(d_part_idx_); fr(d_argmax_);
        tok_cap_ = 0; b_cap_ = 0;
    }

    void destroy_locked() noexcept {
        (void)backend_.hipSetDevice_(backend_.dev_ordinal_);
        free_scratch_locked();
        auto fr = [&](void*& p) { if (p) { backend_.hipFree_(p); p = nullptr; } };
        for (auto& l : layers_) {
            fr(l.attn_norm); fr(l.ffn_norm);
            fr(l.wq); fr(l.wk); fr(l.wv); fr(l.wo);
            fr(l.bq); fr(l.bk); fr(l.bv); fr(l.qk_norm);
            fr(l.w_gate); fr(l.w_up); fr(l.w_down);
        }
        layers_.clear();
        fr(d_final_norm_); fr(d_lm_head_);
        fr(d_k_cache_); fr(d_v_cache_); fr(d_rope_tbl_); fr(d_dummy_);
    }

    void destroy() noexcept {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        destroy_locked();
    }

    Status run_impl(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::vector<std::size_t>* tokens_out, bool verify_all,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows)
    {
        if (!hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid ROCm resident args");
        }
        const std::size_t B = seq_lens.size();
        if (B > desc_B_max_) {
            auto st = ensure_batch_capacity(B);
            if (!st) return st;
        }
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) {
            if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len");
            total_tok += s;
        }

        std::lock_guard<std::mutex> lk(backend_.mu_);
        (void)backend_.hipSetDevice_(backend_.dev_ordinal_);
        if (!ensure_scratch_locked(total_tok, B)) {
            return fail(ErrorCode::OutOfDeviceMemory, "ROCm resident scratch expansion failed");
        }

        backend_.hipMemcpyHtoDAsync_(d_hidden_, hidden_in, total_tok * desc_H_ * sizeof(bf16), backend_.stream_);
        std::vector<std::uint32_t> meta(B * 3), lidx(B);
        std::uint32_t off = 0;
        for (std::size_t b = 0; b < B; ++b) {
            meta[b] = static_cast<std::uint32_t>(past_lens[b]);
            meta[B + b] = off;
            meta[2 * B + b] = static_cast<std::uint32_t>(seq_lens[b]);
            lidx[b] = off + static_cast<std::uint32_t>(seq_lens[b]) - 1u;
            off += static_cast<std::uint32_t>(seq_lens[b]);
        }
        backend_.hipMemcpyHtoDAsync_(d_meta_u32_, meta.data(), meta.size() * 4, backend_.stream_);
        backend_.hipMemcpyHtoDAsync_(d_last_idx_, lidx.data(), lidx.size() * 4, backend_.stream_);

        bool ok = true;
        auto launch = [&](hipFunction_t fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args) {
            if (!ok) return;
            if (backend_.hipModuleLaunchKernel_(fn, gx, gy, 1, bx, by, 1, 0, backend_.stream_, args, nullptr) != hipSuccess) {
                ok = false;
            }
        };

        std::uint64_t ops = 0, rows = 0;
        auto run_linear = [&](void* dX, void* dW, const QuantLinearWeight& wm, void* dB, void* dY, std::size_t M) {
            if (!ok) return;
            int hb = dB ? 1 : 0;
            void* bias_ptr = dB ? dB : d_dummy_;
            bool done = false;
            if (backend_.rocblas_for(wm.format, M) && wm.format == WeightFormat::BF16 && !hb) {
                done = backend_.run_rocblas_bf16(dX, dW, dY, M, wm.rows, wm.cols);
            } else if (backend_.rocblas_for(wm.format, M) && wm.format == WeightFormat::F16 && !hb && backend_.f_dequant_f16_) {
                const std::size_t wb = wm.rows * wm.cols * sizeof(bf16);
                if (backend_.ensure_w_bf16_scratch(wb)) {
                    unsigned long long tot = static_cast<unsigned long long>(wm.rows) * wm.cols;
                    void* dargs[] = {&dW, &backend_.scratch_w_bf16_, &tot};
                    if (backend_.hipModuleLaunchKernel_(backend_.f_dequant_f16_, static_cast<unsigned int>((tot + 255ull) / 256ull),
                                                        1, 1, 256, 1, 1, 0, backend_.stream_, dargs, nullptr) == hipSuccess) {
                        done = backend_.run_rocblas_bf16(dX, backend_.scratch_w_bf16_, dY, M, wm.rows, wm.cols);
                    }
                }
            }
            if (!done) {
                hipFunction_t fn = backend_.select_linear_fn(wm, wm.cols);
                if (!fn) { ok = false; return; }
                unsigned int uM = static_cast<unsigned int>(M), uN = static_cast<unsigned int>(wm.rows),
                             uK = static_cast<unsigned int>(wm.cols), uRb = 0u;
                float ts = wm.tensor_scale;
                void* args[] = {&dX, &dW, &bias_ptr, &dY, &uM, &uN, &uK, &uRb, &hb, &ts};
                unsigned int bx = 256u, by = 1u, gx = (uN + 3u) / 4u, gy = uM;
                if (wm.format == WeightFormat::BF16) {
                    bx = 16u; by = 16u; gx = (uN + 15u) / 16u; gy = (uM + 15u) / 16u;
                }
                launch(fn, gx, gy, bx, by, args);
            }
            ++ops; rows += wm.rows;
        };

        unsigned int uB = static_cast<unsigned int>(B);
        unsigned int uT = static_cast<unsigned int>(total_tok);
        unsigned int uH = static_cast<unsigned int>(desc_H_);
        unsigned int uI = static_cast<unsigned int>(desc_I_);
        unsigned int unH = static_cast<unsigned int>(desc_nh_);
        unsigned int unKV = static_cast<unsigned int>(desc_nkv_);
        unsigned int uHD = static_cast<unsigned int>(desc_hd_);
        unsigned int uRD = static_cast<unsigned int>(desc_rd_);
        unsigned int uMax = static_cast<unsigned int>(desc_max_);
        unsigned int uNL = static_cast<unsigned int>(desc_layers_);
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(desc_hd_));

        for (std::size_t li = 0; li < desc_layers_ && ok; ++li) {
            auto& l = layers_[li];
            unsigned int uLi = static_cast<unsigned int>(li);
            float eps = l.eps; int zc = l.zero_centered;
            { void* a[] = {&d_hidden_, &l.attn_norm, &d_normed_, &uT, &uH, &eps, &zc};
              launch(backend_.f_res_rmsnorm_, uT, 1, 256, 1, a); }
            run_linear(d_normed_, l.wq, l.q_meta, l.bq, d_q_, total_tok);
            run_linear(d_normed_, l.wk, l.k_meta, l.bk, d_k_, total_tok);
            run_linear(d_normed_, l.wv, l.v_meta, l.bv, d_v_, total_tok);
            {
                void* qkn = l.qk_norm ? l.qk_norm : d_dummy_;
                int hq = l.has_qn, hk = l.has_kn;
                void* a[] = {&d_q_, &d_k_, &d_v_, &d_k_cache_, &d_v_cache_, &qkn, &d_rope_tbl_, &d_meta_u32_,
                             &uB, &uT, &unH, &unKV, &uHD, &uRD, &uMax, &uLi, &uNL, &eps, &zc, &hq, &hk, &rope_interleaved_};
                launch(backend_.f_res_rope_kv_, unH, uT, 64, 1, a);
            }
            {
                void* a[] = {&d_q_, &d_k_cache_, &d_v_cache_, &d_attn_, &d_meta_u32_,
                             &uB, &uT, &unH, &unKV, &uHD, &uMax, &uLi, &uNL, &attn_scale};
                launch(backend_.f_res_flash_gqa_, unH, uT, 64, 1, a);
            }
            run_linear(d_attn_, l.wo, l.o_meta, nullptr, d_delta_, total_tok);
            { void* a[] = {&d_hidden_, &d_delta_, &l.ffn_norm, &d_normed_, &uT, &uH, &eps, &zc};
              launch(backend_.f_res_fused_norm_, uT, 1, 256, 1, a); }
            run_linear(d_normed_, l.w_gate, l.gate_meta, nullptr, d_gate_, total_tok);
            run_linear(d_normed_, l.w_up, l.up_meta, nullptr, d_up_, total_tok);
            {
                unsigned int n_i = uT * uI;
                void* a[] = {&d_gate_, &d_up_, &n_i};
                launch(backend_.f_res_swiglu_, (n_i + 255u) / 256u, 1, 256, 1, a);
            }
            run_linear(d_gate_, l.w_down, l.down_meta, nullptr, d_delta_, total_tok);
            {
                unsigned int n_h = uT * uH;
                void* a[] = {&d_hidden_, &d_delta_, &n_h};
                launch(backend_.f_res_add_, (n_h + 255u) / 256u, 1, 256, 1, a);
            }
        }

        const std::size_t n_out = verify_all ? total_tok : B;
        if (has_lm_head_ && ok) {
            void* norm_in = d_hidden_;
            if (!verify_all) {
                void* a[] = {&d_hidden_, &d_last_idx_, &d_gather_, &uB, &uH};
                launch(backend_.f_res_gather_, (uH + 255u) / 256u, uB, 256, 1, a);
                norm_in = d_gather_;
            }
            unsigned int uNO = static_cast<unsigned int>(n_out);
            { float fe = final_eps_; int fz = final_zc_;
              void* a[] = {&norm_in, &d_final_norm_, &d_normed_, &uNO, &uH, &fe, &fz};
              launch(backend_.f_res_rmsnorm_, uNO, 1, 256, 1, a); }
            run_linear(d_normed_, d_lm_head_, lm_head_meta_, nullptr, d_logits_, n_out);
            if (logits_out && ok) {
                unsigned int n_lv = uNO * static_cast<unsigned int>(desc_V_);
                void* a[] = {&d_logits_, &d_logits_f32_, &n_lv};
                launch(backend_.f_res_bf16_to_f32_, (n_lv + 255u) / 256u, 1, 256, 1, a);
            } else if (tokens_out && ok) {
                unsigned int uV = static_cast<unsigned int>(desc_V_), nc = kArgmaxChunks;
                void* a1[] = {&d_logits_, &d_part_val_, &d_part_idx_, &uV, &nc};
                launch(backend_.f_res_argmax_s1_, nc, uNO, 256, 1, a1);
                void* a2[] = {&d_part_val_, &d_part_idx_, &d_argmax_, &nc};
                launch(backend_.f_res_argmax_s2_, uNO, 1, 256, 1, a2);
            }
        }

        if (ok && hidden_out) {
            backend_.hipMemcpyDtoHAsync_(hidden_out, d_hidden_, total_tok * desc_H_ * sizeof(bf16), backend_.stream_);
        }
        if (ok && logits_out) {
            backend_.hipMemcpyDtoHAsync_(logits_out, d_logits_f32_, n_out * desc_V_ * sizeof(float), backend_.stream_);
        }
        std::vector<std::uint32_t> h_ids;
        if (ok && tokens_out) {
            h_ids.resize(n_out);
            backend_.hipMemcpyDtoHAsync_(h_ids.data(), d_argmax_, n_out * 4, backend_.stream_);
        }
        if (!ok || backend_.hipStreamSynchronize_(backend_.stream_) != hipSuccess) {
            return fail(ErrorCode::DeviceLost, "ROCm resident execution failed");
        }
        if (tokens_out) {
            tokens_out->resize(n_out);
            for (std::size_t i = 0; i < n_out; ++i) (*tokens_out)[i] = static_cast<std::size_t>(h_ids[i]);
        }
        out_linear_ops += ops; out_linear_rows += rows;
        return {};
    }

    RocmBackend& backend_;
    std::size_t desc_H_ = 0, desc_I_ = 0, desc_V_ = 0;
    std::size_t desc_nh_ = 0, desc_nkv_ = 0, desc_hd_ = 0, desc_rd_ = 0;
    std::size_t desc_max_ = 0, desc_B_max_ = 1, desc_layers_ = 0;
    bool has_lm_head_ = false;
    float final_eps_ = 1e-6f;
    int final_zc_ = 0;
    int rope_interleaved_ = 0;

    std::vector<LayerDev> layers_;
    void* d_final_norm_ = nullptr; void* d_lm_head_ = nullptr;
    QuantLinearWeight lm_head_meta_{};
    void* d_k_cache_ = nullptr; void* d_v_cache_ = nullptr; void* d_rope_tbl_ = nullptr; void* d_dummy_ = nullptr;

    void* d_hidden_ = nullptr; void* d_normed_ = nullptr; void* d_delta_ = nullptr;
    void* d_q_ = nullptr; void* d_k_ = nullptr; void* d_v_ = nullptr; void* d_attn_ = nullptr;
    void* d_gate_ = nullptr; void* d_up_ = nullptr; void* d_gather_ = nullptr;
    void* d_meta_u32_ = nullptr; void* d_last_idx_ = nullptr;
    void* d_logits_ = nullptr; void* d_logits_f32_ = nullptr;
    void* d_part_val_ = nullptr; void* d_part_idx_ = nullptr; void* d_argmax_ = nullptr;
    std::size_t tok_cap_ = 0, b_cap_ = 0;
};

inline Result<std::unique_ptr<IResidentTransformer>> RocmBackend::create_resident_transformer(
    const ResidentModelDesc& desc)
{
    if (!available_) return fail(ErrorCode::BackendUnavailable, "ROCm not initialized");
    if (desc.final_logit_softcap > 0.0f) {
        return fail(ErrorCode::UnsupportedDtype, "Backend resident engine supports standard dense SwiGLU/GQA layers");
    }
    for (const auto& l : desc.layers) {
        if (l.has_output_gate || l.use_geglu || l.sliding_window > 0 ||
            l.attn_logit_softcap > 0.0f || l.attn_scale_override > 0.0f ||
            l.pre_ffn_norm_w != nullptr || l.post_ffn_norm_w != nullptr) {
            return fail(ErrorCode::UnsupportedDtype, "Backend resident engine supports standard dense SwiGLU/GQA layers");
        }
    }
    auto eng = std::make_unique<RocmResidentTransformer>(*this);
    auto st = eng->init(desc);
    if (!st) return fail(st.error().code, st.error().message);
    return eng;
}

} // namespace

std::vector<std::unique_ptr<IComputeBackend>> create_all_rocm_backends() {
    std::vector<std::unique_ptr<IComputeBackend>> list;
    int count = 0;
#if defined(_WIN32)
    void* h = load_rocm_lib({"amdhip64.dll", "amdhip64_6.dll", "amdhip64_7.dll"});
    auto get_sym = [](void* lib, const char* n) -> void* {
        return lib ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), n)) : nullptr;
    };
#else
    void* h = load_rocm_lib({"libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"});
    auto get_sym = [](void* lib, const char* n) -> void* {
        return lib ? dlsym(lib, n) : nullptr;
    };
#endif
    if (h) {
        auto fn_cnt = reinterpret_cast<pfn_hipGetDeviceCount>(get_sym(h, "hipGetDeviceCount"));
        if (fn_cnt) (void)fn_cnt(&count);
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(h));
#else
        dlclose(h);
#endif
    }
    const int n_devs = (count > 0) ? std::min(count, 16) : 1;
    list.reserve(static_cast<std::size_t>(n_devs));
    for (int i = 0; i < n_devs; ++i) {
        list.push_back(std::make_unique<RocmBackend>(i));
    }
    return list;
}

} // namespace drex::hal

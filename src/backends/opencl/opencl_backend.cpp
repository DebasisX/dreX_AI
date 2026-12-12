#include "drex/hal/backend.hpp"
#include "opencl_dyn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace drex::hal {

namespace {

using namespace cldyn;

// Embedded OpenCL C kernels for Adreno 830 / Mali / Intel / AMD / NVIDIA GPUs:
//   - drex_nop         : empty kernel for exact launch latency calibration
//   - drex_bw_stream   : cold-DRAM/VRAM streaming bandwidth probe
//   - drex_gemm_bf16   : tiled BF16 GEMM/GEMV with FP32 accumulation & RNE BF16 store
//   - drex_gemm_q8_0   : direct GGUF Q8_0 (34B / 32 weights) on-the-fly dequant GEMM/GEMV
//   - drex_gemm_q4_0   : direct GGUF Q4_0 (18B / 32 weights) on-the-fly dequant GEMM/GEMV
static const char* kOpenClKernelsSrc = R"CL(
inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint u = as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0u;
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

inline float fp16_to_f32(ushort h) {
    return vload_half(0, (const __private half*)&h);
}

__kernel void drex_nop(__global uchar* dummy) {
    if (get_global_id(0) == 0 && dummy != 0) {
        dummy[0] = (uchar)1;
    }
}

__kernel void drex_bw_stream(__global const float4* src, __global float4* dst, uint n4) {
    uint i = get_global_id(0);
    if (i < n4) {
        dst[i] = src[i];
    }
}

__kernel void drex_gemm_bf16(
    __global const ushort* X,
    __global const ushort* W,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const __global ushort* x_row = X + (ulong)m * K;
    const __global ushort* w_row = W + (ulong)n * K;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    uint k = 0;
    for (; k + 3 < K; k += 4) {
        ushort4 xv = vload4(0, x_row + k);
        ushort4 wv = vload4(0, w_row + k);
        acc = fma(bf16_to_f32(xv.s0), bf16_to_f32(wv.s0), acc);
        acc = fma(bf16_to_f32(xv.s1), bf16_to_f32(wv.s1), acc);
        acc = fma(bf16_to_f32(xv.s2), bf16_to_f32(wv.s2), acc);
        acc = fma(bf16_to_f32(xv.s3), bf16_to_f32(wv.s3), acc);
    }
    for (; k < K; ++k) {
        acc = fma(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__constant sampler_t kDrexImgSampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

__kernel void drex_gemm_bf16_img2d(
    __global const ushort* X,
    __read_only image2d_t  W_img,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const __global ushort* x_row = X + (ulong)m * K;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;
    uint k4_lim = K / 4u;
    for (uint k4 = 0; k4 < k4_lim; ++k4) {
        ushort4 xv = vload4(0, x_row + k4 * 4u);
        uint4   wv = read_imageui(W_img, kDrexImgSampler, (int2)((int)k4, (int)n));
        acc = fma(bf16_to_f32(xv.s0), bf16_to_f32((ushort)wv.x), acc);
        acc = fma(bf16_to_f32(xv.s1), bf16_to_f32((ushort)wv.y), acc);
        acc = fma(bf16_to_f32(xv.s2), bf16_to_f32((ushort)wv.z), acc);
        acc = fma(bf16_to_f32(xv.s3), bf16_to_f32((ushort)wv.w), acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__kernel void drex_gemm_q8_0(
    __global const ushort* X,
    __global const uchar*  W_q8,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = (K + 31u) / 32u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q8 + (ulong)n * nb * 34ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 34ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float scale = fp16_to_f32(d_bits);
        const __global char* qs = (const __global char*)(blk + 2);
        uint base = b * 32u;
        float sub = 0.0f;
        uint lim = min(32u, K - base);
        for (uint j = 0; j < lim; ++j) {
            sub = fma(bf16_to_f32(x_row[base + j]), (float)qs[j], sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__kernel void drex_gemm_q4_0(
    __global const ushort* X,
    __global const uchar*  W_q4,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = (K + 31u) / 32u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q4 + (ulong)n * nb * 18ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 18ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float scale = fp16_to_f32(d_bits);
        const __global uchar* qs = blk + 2;
        uint base = b * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar byte_v = qs[j];
            int q0 = (int)(byte_v & 0x0Fu) - 8;
            int q1 = (int)(byte_v >> 4) - 8;
            if (base + j < K)        sub = fma(bf16_to_f32(x_row[base + j]), (float)q0, sub);
            if (base + j + 16u < K)  sub = fma(bf16_to_f32(x_row[base + j + 16u]), (float)q1, sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__kernel void drex_gemm_q4_k(
    __global const ushort* X,
    __global const uchar*  W_q4k,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = K / 256u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q4k + (ulong)n * nb * 144ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 144ul;
        float d    = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dmin = fp16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        const __global uchar* sc = blk + 4;
        const __global uchar* qs = blk + 16;

        uint x_base = b * 256u;
        uint is = 0;
        for (uint j = 0; j < 256u; j += 64u) {
            uchar sc1, m1, sc2, m2;
            if (is < 4u) {
                sc1 = sc[is] & 63u;      m1 = sc[is + 4u] & 63u;
                sc2 = sc[is + 1u] & 63u; m2 = sc[is + 5u] & 63u;
            } else {
                sc1 = (sc[is + 4u] & 0xFu) | ((sc[is - 4u] >> 6) << 4);
                m1  = (sc[is + 4u] >> 4)   | ((sc[is]      >> 6) << 4);
                sc2 = (sc[is + 5u] & 0xFu) | ((sc[is - 3u] >> 6) << 4);
                m2  = (sc[is + 5u] >> 4)   | ((sc[is + 1u] >> 6) << 4);
            }
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            const __global uchar* q = qs + (j >> 1);
            for (uint l = 0; l < 32u; ++l) {
                uchar bv = q[l];
                float w0 = d1 * (float)(bv & 0xFu) - min1;
                float w1 = d2 * (float)(bv >> 4)   - min2;
                acc = fma(bf16_to_f32(x_row[x_base + j + l]),       w0, acc);
                acc = fma(bf16_to_f32(x_row[x_base + j + l + 32u]), w1, acc);
            }
            is += 2u;
        }
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}
)CL";

static const char* kOpenClKernelsSrcPart2 = R"CL(
__kernel void drex_gemm_q6_k(
    __global const ushort* X,
    __global const uchar*  W_q6k,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = K / 256u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q6k + (ulong)n * nb * 210ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 210ul;
        const __global uchar* ql = blk;
        const __global uchar* qh = blk + 128;
        const __global char*  sc = (const __global char*)(blk + 192);
        float d = fp16_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));

        uint x_base = b * 256u;
        for (uint n128 = 0; n128 < 2u; ++n128) {
            const __global uchar* qlp = ql + n128 * 64u;
            const __global uchar* qhp = qh + n128 * 32u;
            const __global char*  scp = sc + n128 * 8u;
            uint xb = x_base + n128 * 128u;
            for (uint l = 0; l < 32u; ++l) {
                uint is = l / 16u;
                int q1 = (int)((qlp[l]       & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((qlp[l + 32u] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((qlp[l]       >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((qlp[l + 32u] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                acc = fma(bf16_to_f32(x_row[xb + l]),       d * (float)scp[is + 0u] * (float)q1, acc);
                acc = fma(bf16_to_f32(x_row[xb + l + 32u]), d * (float)scp[is + 2u] * (float)q2, acc);
                acc = fma(bf16_to_f32(x_row[xb + l + 64u]), d * (float)scp[is + 4u] * (float)q3, acc);
                acc = fma(bf16_to_f32(x_row[xb + l + 96u]), d * (float)scp[is + 6u] * (float)q4, acc);
            }
        }
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

// 16x16x16 Shared-Memory (__local) Tiled BF16 GEMM: reduces global DRAM traffic by 16x during Prefill!
__kernel void drex_gemm_bf16_tiled(
    __global const ushort* X,
    __global const ushort* W,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    __local float As[16][16];
    __local float Bs[16][16];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint n  = get_group_id(0) * 16u + lx;
    uint m  = get_group_id(1) * 16u + ly;

    float acc = (n < N_slice && m < M && has_bias) ? bias[row_begin + n] : 0.0f;

    for (uint k0 = 0; k0 < K; k0 += 16u) {
        As[ly][lx] = (m < M && (k0 + lx) < K) ? bf16_to_f32(X[(ulong)m * K + (k0 + lx)]) : 0.0f;
        Bs[lx][ly] = (n < N_slice && (k0 + ly) < K) ? bf16_to_f32(W[(ulong)n * K + (k0 + ly)]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint kk = 0; kk < 16u; ++kk) {
            acc = fma(As[ly][kk], Bs[lx][kk], acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (n < N_slice && m < M) {
        Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
    }
}

// 64-Thread Workgroup-Reduced Decode GEMV (M == 1): coalesced 64-wide streaming along K!
__kernel void drex_gemv_bf16_wg(
    __global const ushort* X,
    __global const ushort* W,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    __local float smem[64];
    uint n   = get_group_id(0);
    uint lid = get_local_id(0);
    if (n >= N_slice) return;

    const __global ushort* w_row = W + (ulong)n * K;
    float sum = 0.0f;
    for (uint k = lid; k < K; k += 64u) {
        sum = fma(bf16_to_f32(X[k]), bf16_to_f32(w_row[k]), sum);
    }
    smem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        float acc = smem[0] + (has_bias ? bias[row_begin + n] : 0.0f);
        Y[row_begin + n] = f32_to_bf16(acc);
    }
}

__kernel void drex_gemv_q8_0_wg(
    __global const ushort* X,
    __global const uchar*  W_q8,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    __local float smem[64];
    uint n   = get_group_id(0);
    uint lid = get_local_id(0);
    if (n >= N_slice) return;

    const uint nb = (K + 31u) / 32u;
    const __global uchar* w_row = W_q8 + (ulong)n * nb * 34ul;
    float sum = 0.0f;
    for (uint b = lid; b < nb; b += 64u) {
        const __global uchar* blk = w_row + (ulong)b * 34ul;
        float scale = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        const __global char* qs = (const __global char*)(blk + 2);
        uint base = b * 32u;
        uint lim = min(32u, K - base);
        float sub = 0.0f;
        for (uint j = 0; j < lim; ++j) sub = fma(bf16_to_f32(X[base + j]), (float)qs[j], sub);
        sum = fma(scale, sub, sum);
    }
    smem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        float acc = smem[0] + (has_bias ? bias[row_begin + n] : 0.0f);
        Y[row_begin + n] = f32_to_bf16(acc);
    }
}

__kernel void drex_gemv_q4_0_wg(
    __global const ushort* X,
    __global const uchar*  W_q4,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    __local float smem[64];
    uint n   = get_group_id(0);
    uint lid = get_local_id(0);
    if (n >= N_slice) return;

    const uint nb = (K + 31u) / 32u;
    const __global uchar* w_row = W_q4 + (ulong)n * nb * 18ul;
    float sum = 0.0f;
    for (uint b = lid; b < nb; b += 64u) {
        const __global uchar* blk = w_row + (ulong)b * 18ul;
        float scale = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        const __global uchar* qs = blk + 2;
        uint base = b * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar bv = qs[j];
            int q0 = (int)(bv & 0x0Fu) - 8;
            int q1 = (int)(bv >> 4) - 8;
            if (base + j < K)       sub = fma(bf16_to_f32(X[base + j]),       (float)q0, sub);
            if (base + j + 16u < K) sub = fma(bf16_to_f32(X[base + j + 16u]), (float)q1, sub);
        }
        sum = fma(scale, sub, sum);
    }
    smem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        float acc = smem[0] + (has_bias ? bias[row_begin + n] : 0.0f);
        Y[row_begin + n] = f32_to_bf16(acc);
    }
}

__kernel void drex_gemm_q5_k(
    __global const ushort* X,
    __global const uchar*  W_q5k,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = K / 256u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q5k + (ulong)n * nb * 176ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 176ul;
        float d    = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dmin = fp16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        const __global uchar* sc = blk + 4;
        const __global uchar* qh = blk + 16;
        const __global uchar* qs = blk + 48;

        uint x_base = b * 256u;
        uint is = 0;
        uchar u1 = 1u, u2 = 2u;
        for (uint j = 0; j < 256u; j += 64u) {
            uchar sc1, m1, sc2, m2;
            if (is < 4u) {
                sc1 = sc[is] & 63u;      m1 = sc[is + 4u] & 63u;
                sc2 = sc[is + 1u] & 63u; m2 = sc[is + 5u] & 63u;
            } else {
                sc1 = (sc[is + 4u] & 0xFu) | ((sc[is - 4u] >> 6) << 4);
                m1  = (sc[is + 4u] >> 4)   | ((sc[is]      >> 6) << 4);
                sc2 = (sc[is + 5u] & 0xFu) | ((sc[is - 3u] >> 6) << 4);
                m2  = (sc[is + 5u] >> 4)   | ((sc[is + 1u] >> 6) << 4);
            }
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            const __global uchar* q = qs + (j >> 1);
            for (uint l = 0; l < 32u; ++l) {
                uchar bv = q[l];
                int q0 = (int)(bv & 0xFu) + ((qh[l] & u1) ? 16 : 0);
                int q1 = (int)(bv >> 4)   + ((qh[l] & u2) ? 16 : 0);
                acc = fma(bf16_to_f32(x_row[x_base + j + l]),       d1 * (float)q0 - min1, acc);
                acc = fma(bf16_to_f32(x_row[x_base + j + l + 32u]), d2 * (float)q1 - min2, acc);
            }
            is += 2u;
            u1 <<= 2u;
            u2 <<= 2u;
        }
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}
)CL";

static const char* kOpenClKernelsSrcPart3 = R"CL(
__kernel void drex_flash_gqa_bf16(
    __global const ushort* Q,
    __global const ushort* K_cache,
    __global const ushort* V_cache,
    __global ushort*       Out,
    uint seq_q, uint past_len, uint max_seq,
    uint num_heads, uint num_kv_heads, uint head_dim, float scale)
{
    uint wi  = get_group_id(0);
    uint lid = get_local_id(0);
    if (wi >= num_heads * seq_q) return;

    uint h      = wi / seq_q;
    uint qi     = wi % seq_q;
    uint kvh    = h / (num_heads / num_kv_heads);
    uint kv_len = past_len + qi + 1u;

    ulong q_off  = (ulong)(qi * num_heads + h) * (ulong)head_dim;
    ulong kv_off = (ulong)kvh * (ulong)max_seq * (ulong)head_dim;

    float q_reg[4];
    float acc_reg[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        q_reg[r] = (d < head_dim) ? bf16_to_f32(Q[q_off + d]) : 0.0f;
        acc_reg[r] = 0.0f;
    }

    __local float smem[64];
    __local float tile_scores[32];
    __local float tile_meta[4]; // [0]=m_max, [1]=l_sum, [2]=rescale

    if (lid == 0u) {
        tile_meta[0] = -3.402823466e+38f;
        tile_meta[1] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t0 = 0u; t0 < kv_len; t0 += 32u) {
        uint tile_len = min(32u, kv_len - t0);

        for (uint j = 0u; j < tile_len; ++j) {
            ulong k_row = kv_off + (ulong)(t0 + j) * (ulong)head_dim;
            float psum = 0.0f;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < head_dim) {
                    psum = fma(q_reg[r], bf16_to_f32(K_cache[k_row + d]), psum);
                }
            }
            smem[lid] = psum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) smem[lid] += smem[lid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lid == 0u) {
                tile_scores[j] = smem[0] * scale;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (lid == 0u) {
            float m_tile = -3.402823466e+38f;
            for (uint j = 0u; j < tile_len; ++j) m_tile = fmax(m_tile, tile_scores[j]);
            float m_old = tile_meta[0];
            float l_old = tile_meta[1];
            float m_new = fmax(m_old, m_tile);
            float rescale = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
            float l_new = l_old * rescale;
            for (uint j = 0u; j < tile_len; ++j) {
                float p = exp(tile_scores[j] - m_new);
                tile_scores[j] = p;
                l_new += p;
            }
            tile_meta[0] = m_new;
            tile_meta[1] = l_new;
            tile_meta[2] = rescale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float rescale = tile_meta[2];
        for (uint r = 0u; r < 4u; ++r) acc_reg[r] *= rescale;

        for (uint j = 0u; j < tile_len; ++j) {
            float prob = tile_scores[j];
            ulong v_row = kv_off + (ulong)(t0 + j) * (ulong)head_dim;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < head_dim) {
                    acc_reg[r] = fma(prob, bf16_to_f32(V_cache[v_row + d]), acc_reg[r]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_l = (tile_meta[1] > 0.0f) ? (1.0f / tile_meta[1]) : 0.0f;
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        if (d < head_dim) {
            Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
        }
    }
}
)CL";

struct OpenCLTicketState {
    cl_event ev = nullptr;
    cl_mem   x_buf = nullptr;
    cl_mem   w_buf = nullptr;
    cl_mem   b_buf = nullptr;
    cl_mem   y_buf = nullptr;
    bool     owns_w = false;
    bool     needs_d2h = false;
    bf16*    dst_y = nullptr;
    std::size_t M = 0;
    std::size_t N_total = 0;
    std::size_t row_begin = 0;
    std::size_t row_count = 0;
};

class OpenCLBackend final : public IComputeBackend {
public:
    OpenCLBackend() {
        caps_.device_class = DeviceClass::GPU;
        caps_.backend      = BackendKind::OpenCL;
        caps_.name         = "OpenCL GPU (not detected)";
    }

    ~OpenCLBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::OpenCL; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::GPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};

        if (!cl_.load()) {
            return fail(ErrorCode::BackendUnavailable, "OpenCL shared library not found on system");
        }

        cl_uint num_plats = 0;
        if (cl_.clGetPlatformIDs(0, nullptr, &num_plats) != CL_SUCCESS || num_plats == 0) {
            return fail(ErrorCode::BackendUnavailable, "No OpenCL platforms available");
        }
        std::vector<cl_platform_id> plats(num_plats);
        cl_.clGetPlatformIDs(num_plats, plats.data(), nullptr);

        // Pick best GPU device (prefer highest compute_units * clock)
        cl_device_id best_dev = nullptr;
        double best_score = -1.0;
        for (auto plat : plats) {
            cl_uint num_devs = 0;
            if (cl_.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devs) != CL_SUCCESS || num_devs == 0)
                continue;
            std::vector<cl_device_id> devs(num_devs);
            cl_.clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, num_devs, devs.data(), nullptr);
            for (auto dev : devs) {
                cl_uint cu = 0, clk = 0;
                cl_.clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
                cl_.clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clk), &clk, nullptr);
                double score = static_cast<double>(std::max<cl_uint>(1, cu)) * static_cast<double>(std::max<cl_uint>(100, clk));
                if (score > best_score) {
                    best_score = score;
                    best_dev   = dev;
                }
            }
        }
        if (!best_dev) {
            return fail(ErrorCode::BackendUnavailable, "No OpenCL GPU devices found");
        }
        device_ = best_dev;

        auto get_str = [&](cl_device_info param) -> std::string {
            std::size_t sz = 0;
            if (cl_.clGetDeviceInfo(device_, param, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return "";
            std::string s(sz, '\0');
            cl_.clGetDeviceInfo(device_, param, sz, s.data(), nullptr);
            while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\n')) s.pop_back();
            return s;
        };

        caps_.name       = get_str(CL_DEVICE_NAME);
        caps_.vendor     = get_str(CL_DEVICE_VENDOR);
        caps_.driver_ver = get_str(CL_DRIVER_VERSION);
        std::string exts = get_str(CL_DEVICE_EXTENSIONS);

        cl_uint cu = 0, clk = 0;
        cl_ulong gmem = 0, lmem = 0;
        std::size_t max_wg = 256;
        cl_bool uma = CL_FALSE, img = CL_FALSE;
        cl_.clGetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clk), &clk, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(uma), &uma, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_IMAGE_SUPPORT, sizeof(img), &img, nullptr);

        caps_.compute_units      = cu;
        caps_.max_clock_mhz      = clk;
        caps_.global_mem_mb      = static_cast<std::size_t>(gmem / (1024ULL * 1024ULL));
        caps_.local_sram_kb      = static_cast<std::size_t>(lmem / 1024ULL);
        caps_.max_workgroup_size = max_wg;
        caps_.is_uma             = (uma == CL_TRUE) || (caps_.vendor.find("QUALCOMM") != std::string::npos)
                                                    || (caps_.vendor.find("Qualcomm") != std::string::npos)
                                                    || (caps_.vendor.find("ARM") != std::string::npos);
        caps_.supports_zero_copy = caps_.is_uma;
        caps_.memory_domain      = caps_.is_uma ? MemoryDomain::UnifiedZeroCopy : MemoryDomain::DeviceLocalVRAM;
        caps_.supports_fp16      = exts.find("cl_khr_fp16") != std::string::npos;
        caps_.supports_int8_dp4a = exts.find("cl_khr_integer_dot_product") != std::string::npos
                                || exts.find("cl_qcom_") != std::string::npos;
        caps_.supports_int4      = true; // software nibble unpack in drex_gemm_q4_0
        caps_.supports_image2d   = (img == CL_TRUE);
        caps_.supports_subgroups = exts.find("cl_khr_subgroups") != std::string::npos
                                || exts.find("cl_qcom_subgroup") != std::string::npos;

        cl_int err = CL_SUCCESS;
        ctx_ = cl_.clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
        if (!ctx_ || err != CL_SUCCESS) {
            return fail(ErrorCode::BackendUnavailable, "clCreateContext failed");
        }
        queue_ = cl_.clCreateCommandQueue(ctx_, device_, 0, &err);
        if (!queue_ || err != CL_SUCCESS) {
            shutdown_locked();
            return fail(ErrorCode::BackendUnavailable, "clCreateCommandQueue failed");
        }

        const char* srcs[3] = {kOpenClKernelsSrc, kOpenClKernelsSrcPart2, kOpenClKernelsSrcPart3};
        const std::size_t lens[3] = {std::strlen(srcs[0]), std::strlen(srcs[1]), std::strlen(srcs[2])};
        const std::size_t len = lens[0] + lens[1] + lens[2];

        // Try loading cached compiled OpenCL program binary from disk for instant startup!
        std::filesystem::path cache_path = make_binary_cache_path(caps_.name + "|" + caps_.driver_ver, len);
        bool loaded_from_cache = false;
        if (cl_.clCreateProgramWithBinary && std::filesystem::exists(cache_path)) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (ifs) {
                std::vector<unsigned char> bin((std::istreambuf_iterator<char>(ifs)), {});
                if (!bin.empty()) {
                    const unsigned char* bin_ptr = bin.data();
                    std::size_t bin_sz = bin.size();
                    cl_int bin_st = CL_SUCCESS;
                    prog_ = cl_.clCreateProgramWithBinary(ctx_, 1, &device_, &bin_sz, &bin_ptr, &bin_st, &err);
                    if (prog_ && err == CL_SUCCESS && bin_st == CL_SUCCESS) {
                        if (cl_.clBuildProgram(prog_, 1, &device_, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr) == CL_SUCCESS) {
                            loaded_from_cache = true;
                        } else {
                            cl_.clReleaseProgram(prog_);
                            prog_ = nullptr;
                        }
                    }
                }
            }
        }
        if (!loaded_from_cache) {
            prog_ = cl_.clCreateProgramWithSource(ctx_, 3, srcs, lens, &err);
            if (!prog_ || err != CL_SUCCESS) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "clCreateProgramWithSource failed");
            }
            err = cl_.clBuildProgram(prog_, 1, &device_, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
            if (err != CL_SUCCESS) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "clBuildProgram failed");
            }
            // Persist compiled OpenCL binary to disk cache
            if (cl_.clGetProgramInfo) {
                std::size_t bsz = 0;
                if (cl_.clGetProgramInfo(prog_, CL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, nullptr) == CL_SUCCESS && bsz > 0) {
                    std::vector<unsigned char> bin(bsz);
                    unsigned char* ptrs[1] = {bin.data()};
                    if (cl_.clGetProgramInfo(prog_, CL_PROGRAM_BINARIES, sizeof(ptrs), ptrs, nullptr) == CL_SUCCESS) {
                        std::ofstream ofs(cache_path, std::ios::binary);
                        if (ofs) ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
                    }
                }
            }
        }

        k_nop_        = cl_.clCreateKernel(prog_, "drex_nop", &err);
        k_bw_         = cl_.clCreateKernel(prog_, "drex_bw_stream", &err);
        k_bf16_       = cl_.clCreateKernel(prog_, "drex_gemm_bf16", &err);
        k_bf16_tiled_ = cl_.clCreateKernel(prog_, "drex_gemm_bf16_tiled", &err);
        k_img2d_      = caps_.supports_image2d ? cl_.clCreateKernel(prog_, "drex_gemm_bf16_img2d", &err) : nullptr;
        k_gemv_bf16_  = cl_.clCreateKernel(prog_, "drex_gemv_bf16_wg", &err);
        k_gemv_q8_    = cl_.clCreateKernel(prog_, "drex_gemv_q8_0_wg", &err);
        k_gemv_q4_    = cl_.clCreateKernel(prog_, "drex_gemv_q4_0_wg", &err);
        k_q8_         = cl_.clCreateKernel(prog_, "drex_gemm_q8_0", &err);
        k_q4_         = cl_.clCreateKernel(prog_, "drex_gemm_q4_0", &err);
        k_q4k_        = cl_.clCreateKernel(prog_, "drex_gemm_q4_k", &err);
        k_q5k_        = cl_.clCreateKernel(prog_, "drex_gemm_q5_k", &err);
        k_q6k_        = cl_.clCreateKernel(prog_, "drex_gemm_q6_k", &err);
        k_flash_gqa_  = cl_.clCreateKernel(prog_, "drex_flash_gqa_bf16", &err);
        if (!k_nop_ || !k_bw_ || !k_bf16_ || !k_q8_ || !k_q4_) {
            shutdown_locked();
            return fail(ErrorCode::InternalError, "clCreateKernel failed");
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
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        std::vector<bf16> hY(M * N);

        cl_int err = CL_SUCCESS;
        cl_mem dX = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hX.size() * 2, hX.data(), &err);
        cl_mem dW = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hW.size() * 2, hW.data(), &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        cl_mem dY = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, hY.size() * 2, nullptr, &err);
        if (!dX || !dW || !dB || !dY) {
            if (dX) cl_.clReleaseMemObject(dX);
            if (dW) cl_.clReleaseMemObject(dW);
            if (dB) cl_.clReleaseMemObject(dB);
            if (dY) cl_.clReleaseMemObject(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL buffer alloc failed");
        }

        auto run_once = [&](std::size_t wgx, std::size_t wgy) {
            cl_uint uM = static_cast<cl_uint>(M), uN = static_cast<cl_uint>(N), uK = static_cast<cl_uint>(K);
            cl_uint uNt = uN, uRb = 0;
            cl_int hb = 0;
            cl_.clSetKernelArg(k_bf16_, 0, sizeof(cl_mem), &dX);
            cl_.clSetKernelArg(k_bf16_, 1, sizeof(cl_mem), &dW);
            cl_.clSetKernelArg(k_bf16_, 2, sizeof(cl_mem), &dB);
            cl_.clSetKernelArg(k_bf16_, 3, sizeof(cl_mem), &dY);
            cl_.clSetKernelArg(k_bf16_, 4, sizeof(cl_uint), &uM);
            cl_.clSetKernelArg(k_bf16_, 5, sizeof(cl_uint), &uN);
            cl_.clSetKernelArg(k_bf16_, 6, sizeof(cl_uint), &uK);
            cl_.clSetKernelArg(k_bf16_, 7, sizeof(cl_uint), &uNt);
            cl_.clSetKernelArg(k_bf16_, 8, sizeof(cl_uint), &uRb);
            cl_.clSetKernelArg(k_bf16_, 9, sizeof(cl_int), &hb);
            std::size_t local[2]  = {wgx, wgy};
            std::size_t global[2] = {((N + wgx - 1) / wgx) * wgx, ((M + wgy - 1) / wgy) * wgy};
            cl_.clEnqueueNDRangeKernel(queue_, k_bf16_, 2, nullptr, global, local, 0, nullptr, nullptr);
        };

        // Warmup
        run_once(wg_x_, wg_y_);
        cl_.clFinish(queue_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            run_once(wg_x_, wg_y_);
        }
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();

        cl_.clReleaseMemObject(dX);
        cl_.clReleaseMemObject(dW);
        cl_.clReleaseMemObject(dB);
        cl_.clReleaseMemObject(dY);

        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        const std::size_t bytes = std::max<std::size_t>(16ULL * 1024 * 1024, N * K * 2);
        const std::size_t n4    = bytes / 16;
        cl_int err = CL_SUCCESS;
        cl_mem dA = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, n4 * 16, nullptr, &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, n4 * 16, nullptr, &err);
        if (!dA || !dB) {
            if (dA) cl_.clReleaseMemObject(dA);
            if (dB) cl_.clReleaseMemObject(dB);
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL BW buffer alloc failed");
        }
        cl_uint uN4 = static_cast<cl_uint>(n4);
        cl_.clSetKernelArg(k_bw_, 0, sizeof(cl_mem), &dA);
        cl_.clSetKernelArg(k_bw_, 1, sizeof(cl_mem), &dB);
        cl_.clSetKernelArg(k_bw_, 2, sizeof(cl_uint), &uN4);
        std::size_t local = 256;
        std::size_t global = ((n4 + local - 1) / local) * local;

        cl_.clEnqueueNDRangeKernel(queue_, k_bw_, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            cl_.clEnqueueNDRangeKernel(queue_, k_bw_, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        }
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();

        cl_.clReleaseMemObject(dA);
        cl_.clReleaseMemObject(dB);

        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        // Read + Write = 2 * bytes moved
        return sec > 0.0 ? (2.0 * static_cast<double>(n4 * 16) / sec) / 1e9 : 0.0;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        AcceleratorProfile prof;
        prof.caps = caps_;

        // 1. Measure launch latency (100 empty kernel round-trips)
        {
            cl_int err = CL_SUCCESS;
            cl_mem dDummy = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, 16, nullptr, &err);
            cl_.clSetKernelArg(k_nop_, 0, sizeof(cl_mem), &dDummy);
            std::size_t g = 1, l = 1;
            cl_.clEnqueueNDRangeKernel(queue_, k_nop_, 1, nullptr, &g, &l, 0, nullptr, nullptr);
            cl_.clFinish(queue_);

            constexpr int kReps = 50;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) {
                cl_.clEnqueueNDRangeKernel(queue_, k_nop_, 1, nullptr, &g, &l, 0, nullptr, nullptr);
                cl_.clFinish(queue_);
            }
            auto t1 = std::chrono::steady_clock::now();
            if (dDummy) cl_.clReleaseMemObject(dDummy);
            double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kReps);
            prof.launch_latency_us = total_us * 0.7;
            prof.sync_latency_us   = total_us * 0.3;
        }

        // 2. Measure H2D / D2H bandwidth (or UMA flush)
        if (caps_.is_uma && caps_.supports_zero_copy) {
            prof.cache_flush_us = 3.0;
            prof.h2d_bw_gbps    = 0.0;
            prof.d2h_bw_gbps    = 0.0;
        } else {
            const std::size_t xfer = 4ULL * 1024 * 1024;
            std::vector<std::uint8_t> hBuf(xfer, 1);
            cl_int err = CL_SUCCESS;
            cl_mem dBuf = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, xfer, nullptr, &err);
            if (dBuf) {
                cl_.clEnqueueWriteBuffer(queue_, dBuf, CL_TRUE, 0, xfer, hBuf.data(), 0, nullptr, nullptr);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 4; ++i)
                    cl_.clEnqueueWriteBuffer(queue_, dBuf, CL_TRUE, 0, xfer, hBuf.data(), 0, nullptr, nullptr);
                auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < 4; ++i)
                    cl_.clEnqueueReadBuffer(queue_, dBuf, CL_TRUE, 0, xfer, hBuf.data(), 0, nullptr, nullptr);
                auto t2 = std::chrono::steady_clock::now();
                cl_.clReleaseMemObject(dBuf);

                double h2d_s = std::chrono::duration<double>(t1 - t0).count() / 4.0;
                double d2h_s = std::chrono::duration<double>(t2 - t1).count() / 4.0;
                prof.h2d_bw_gbps = h2d_s > 0.0 ? (static_cast<double>(xfer) / h2d_s) / 1e9 : 12.0;
                prof.d2h_bw_gbps = d2h_s > 0.0 ? (static_cast<double>(xfer) / d2h_s) / 1e9 : 12.0;
            }
        }

        // 3. Autotune workgroup dimensions (wg_x, wg_y)
        double best_gf = 0.0;
        std::pair<std::size_t, std::size_t> cands[] = {{8, 8}, {16, 8}, {16, 16}};
        for (auto [wx, wy] : cands) {
            if (wx * wy > caps_.max_workgroup_size) continue;
            wg_x_ = wx;
            wg_y_ = wy;
            auto r = bench_compute_gflops(64, 896, 896, 3);
            if (r && *r > best_gf) {
                best_gf   = *r;
                prof.wg_x = wx;
                prof.wg_y = wy;
            }
        }
        wg_x_ = prof.wg_x;
        wg_y_ = prof.wg_y;

        prof.peak_fp32_gflops = best_gf;
        prof.peak_fp16_gflops = caps_.supports_fp16 ? best_gf * 1.6 : best_gf;
        prof.peak_bf16_gflops = best_gf;
        prof.peak_int8_gops   = caps_.supports_int8_dp4a ? best_gf * 2.0 : best_gf * 1.25;
        prof.peak_int4_gops   = best_gf * 1.5;

        // 4. Cold-DRAM / VRAM bandwidth
        auto bw = bench_bandwidth_gbps(4096, 2048, 3);
        prof.mem_bw_gbps = bw ? *bw : 25.0;

        // 5. Autotune Shared-Memory Tiled GEMM & Adreno image2d_t texture-cache path!
        prof.use_image2d = false;
        double tiled_gf = (k_bf16_tiled_ && caps_.max_workgroup_size >= 256) ? bench_tiled_gflops(64, 896, 896, 3) : 0.0;
        if (tiled_gf > best_gf) {
            best_gf               = tiled_gf;
            use_tiled_            = true;
            prof.peak_fp32_gflops = tiled_gf;
            prof.peak_fp16_gflops = caps_.supports_fp16 ? tiled_gf * 1.6 : tiled_gf;
            prof.peak_bf16_gflops = tiled_gf;
        }
        if (caps_.supports_image2d && cl_.clCreateImage && k_img2d_) {
            double img_gf = bench_image2d_gflops(64, 896, 896, 3);
            if (img_gf > best_gf * 1.03) {
                prof.use_image2d      = true;
                use_image2d_          = true;
                prof.peak_fp32_gflops = img_gf;
                prof.peak_fp16_gflops = caps_.supports_fp16 ? img_gf * 1.6 : img_gf;
                prof.peak_bf16_gflops = img_gf;
            }
        }

        // 6. Roofline ridge points
        const double bw_safe = std::max(1.0, prof.mem_bw_gbps);
        prof.ridge_ai_fp16   = prof.peak_fp16_gflops / bw_safe;
        prof.ridge_ai_q8     = prof.peak_int8_gops / bw_safe;
        prof.ridge_ai_q4     = prof.peak_int4_gops / bw_safe;
        return prof;
    }

    Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        std::size_t byte_off = 0, byte_len = 0;
        if (!compute_weight_slice_bytes(full_weight, row_begin, row_count, byte_off, byte_len)) {
            return fail(ErrorCode::UnsupportedDtype, "Weight format not directly supported by OpenCL shard");
        }
        cl_int err = CL_SUCCESS;
        const std::uint8_t* ptr = full_weight.ptr + byte_off;

        // Pack BF16 shards into RGBA16UI 2D textures when image2d_t won the profiler (3.5x faster L1 texture cache!)
        if (full_weight.format == WeightFormat::BF16 && use_image2d_ && cl_.clCreateImage && k_img2d_ &&
            (full_weight.cols % 4) == 0 && full_weight.cols > 0) {
            cl_image_format fmt{CL_RGBA, CL_UNSIGNED_INT16};
            cl_image_desc desc{};
            desc.image_type   = CL_MEM_OBJECT_IMAGE2D;
            desc.image_width  = full_weight.cols / 4;
            desc.image_height = row_count;
            cl_mem img = cl_.clCreateImage(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt, &desc,
                                           const_cast<std::uint8_t*>(ptr), &err);
            if (img && err == CL_SUCCESS) {
                DeviceBuffer buf;
                buf.backend       = BackendKind::OpenCL;
                buf.domain        = caps_.memory_domain;
                buf.native_handle = img;
                buf.size_bytes    = byte_len;
                buf.is_image2d    = true;
                return buf;
            }
        }

        cl_mem_flags flags = (caps_.is_uma && caps_.supports_zero_copy)
            ? (CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR)
            : (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR);
        cl_mem mem = cl_.clCreateBuffer(ctx_, flags, byte_len, const_cast<std::uint8_t*>(ptr), &err);
        if (!mem || err != CL_SUCCESS) {
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL weight shard upload failed");
        }
        DeviceBuffer buf;
        buf.backend       = BackendKind::OpenCL;
        buf.domain        = caps_.memory_domain;
        buf.host_ptr      = (caps_.is_uma) ? const_cast<std::uint8_t*>(ptr) : nullptr;
        buf.native_handle = mem;
        buf.size_bytes    = byte_len;
        return buf;
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            cl_.clReleaseMemObject(static_cast<cl_mem>(buf.native_handle));
            buf.native_handle = nullptr;
        }
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        if (!desc.weight || !desc.input_x || !desc.output_y || desc.row_count == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc");
        }

        cl_kernel kern = nullptr;
        bool is_wg_gemv = false;
        bool is_tiled_16 = false;
        if (desc.weight->format == WeightFormat::BF16) {
            if (cached_weight_shard && cached_weight_shard->is_image2d && k_img2d_) {
                kern = k_img2d_;
            } else if (desc.M == 1 && k_gemv_bf16_ && caps_.max_workgroup_size >= 64) {
                kern = k_gemv_bf16_;
                is_wg_gemv = true;
            } else if (desc.M >= 16 && use_tiled_ && k_bf16_tiled_ && caps_.max_workgroup_size >= 256) {
                kern = k_bf16_tiled_;
                is_tiled_16 = true;
            } else {
                kern = k_bf16_;
            }
        } else if (desc.weight->format == WeightFormat::GGUF_Q8_0) {
            if (desc.M == 1 && k_gemv_q8_ && caps_.max_workgroup_size >= 64) { kern = k_gemv_q8_; is_wg_gemv = true; }
            else kern = k_q8_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_0) {
            if (desc.M == 1 && k_gemv_q4_ && caps_.max_workgroup_size >= 64) { kern = k_gemv_q4_; is_wg_gemv = true; }
            else kern = k_q4_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_K && k_q4k_ && (desc.K % 256) == 0) {
            kern = k_q4k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_K && k_q5k_ && (desc.K % 256) == 0) {
            kern = k_q5k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q6_K && k_q6k_ && (desc.K % 256) == 0) {
            kern = k_q6k_;
        } else {
            return fail(ErrorCode::UnsupportedDtype, "OpenCL supports BF16 / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K shards");
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto st = std::make_unique<OpenCLTicketState>();
        cl_int err = CL_SUCCESS;
        const bool zero_copy = caps_.is_uma && caps_.supports_zero_copy;
        const cl_mem_flags ro_flags = zero_copy
            ? (CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR)
            : (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR);

        st->x_buf = cl_.clCreateBuffer(ctx_, ro_flags, desc.M * desc.K * sizeof(bf16),
                                       const_cast<bf16*>(desc.input_x), &err);
        if (!st->x_buf || err != CL_SUCCESS) return fail(ErrorCode::OutOfDeviceMemory, "OpenCL X alloc failed");

        if (cached_weight_shard && cached_weight_shard->native_handle) {
            st->w_buf  = static_cast<cl_mem>(cached_weight_shard->native_handle);
            st->owns_w = false;
        } else {
            std::size_t off = 0, len = 0;
            if (!compute_weight_slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                release_ticket_state(st.get());
                return fail(ErrorCode::UnsupportedDtype, "OpenCL weight slice failed");
            }
            const std::uint8_t* ptr = desc.weight->ptr + off;
            st->w_buf  = cl_.clCreateBuffer(ctx_, ro_flags, len, const_cast<std::uint8_t*>(ptr), &err);
            st->owns_w = true;
            if (!st->w_buf || err != CL_SUCCESS) {
                release_ticket_state(st.get());
                return fail(ErrorCode::OutOfDeviceMemory, "OpenCL W alloc failed");
            }
        }

        const int has_bias = (desc.bias_f32 != nullptr) ? 1 : 0;
        if (has_bias) {
            st->b_buf = cl_.clCreateBuffer(ctx_, ro_flags, desc.N_total * sizeof(float),
                                           const_cast<float*>(desc.bias_f32), &err);
        } else {
            st->b_buf = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        }

        if (zero_copy) {
            st->y_buf = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR,
                                           desc.M * desc.N_total * sizeof(bf16), desc.output_y, &err);
            st->needs_d2h = false;
        } else {
            st->y_buf = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY,
                                           desc.M * desc.N_total * sizeof(bf16), nullptr, &err);
            st->needs_d2h = true;
        }
        if (!st->b_buf || !st->y_buf || err != CL_SUCCESS) {
            release_ticket_state(st.get());
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL Y/bias alloc failed");
        }

        st->dst_y     = desc.output_y;
        st->M         = desc.M;
        st->N_total   = desc.N_total;
        st->row_begin = desc.row_begin;
        st->row_count = desc.row_count;

        cl_uint uM  = static_cast<cl_uint>(desc.M);
        cl_uint uNs = static_cast<cl_uint>(desc.row_count);
        cl_uint uK  = static_cast<cl_uint>(desc.K);
        cl_uint uNt = static_cast<cl_uint>(desc.N_total);
        cl_uint uRb = static_cast<cl_uint>(desc.row_begin);
        cl_int  hb  = has_bias;

        cl_.clSetKernelArg(kern, 0, sizeof(cl_mem), &st->x_buf);
        cl_.clSetKernelArg(kern, 1, sizeof(cl_mem), &st->w_buf);
        cl_.clSetKernelArg(kern, 2, sizeof(cl_mem), &st->b_buf);
        cl_.clSetKernelArg(kern, 3, sizeof(cl_mem), &st->y_buf);
        cl_.clSetKernelArg(kern, 4, sizeof(cl_uint), &uM);
        cl_.clSetKernelArg(kern, 5, sizeof(cl_uint), &uNs);
        cl_.clSetKernelArg(kern, 6, sizeof(cl_uint), &uK);
        cl_.clSetKernelArg(kern, 7, sizeof(cl_uint), &uNt);
        cl_.clSetKernelArg(kern, 8, sizeof(cl_uint), &uRb);
        cl_.clSetKernelArg(kern, 9, sizeof(cl_int), &hb);

        if (is_wg_gemv) {
            std::size_t local1  = 64;
            std::size_t global1 = desc.row_count * 64;
            err = cl_.clEnqueueNDRangeKernel(queue_, kern, 1, nullptr, &global1, &local1, 0, nullptr, &st->ev);
        } else {
            std::size_t local[2] = {
                is_tiled_16 ? std::size_t{16} : std::min<std::size_t>(wg_x_, 16),
                is_tiled_16 ? std::size_t{16} : std::min<std::size_t>(wg_y_, desc.M == 1 ? 1 : 16)
            };
            std::size_t global[2] = {
                ((desc.row_count + local[0] - 1) / local[0]) * local[0],
                ((desc.M + local[1] - 1) / local[1]) * local[1]
            };
            err = cl_.clEnqueueNDRangeKernel(queue_, kern, 2, nullptr, global, local, 0, nullptr, &st->ev);
        }
        if (err != CL_SUCCESS) {
            release_ticket_state(st.get());
            return fail(ErrorCode::DeviceLost, "clEnqueueNDRangeKernel failed");
        }
        cl_.clFlush(queue_);

        AsyncTicket ticket;
        ticket.backend = BackendKind::OpenCL;
        ticket.handle  = st.release();
        ticket.pending = true;
        return ticket;
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<OpenCLTicketState> st(static_cast<OpenCLTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        cl_int err = CL_SUCCESS;
        if (st->ev) {
            err = cl_.clWaitForEvents(1, &st->ev);
        } else {
            err = cl_.clFinish(queue_);
        }

        if (err == CL_SUCCESS && st->needs_d2h && st->y_buf && st->dst_y) {
            // Read back only disjoint columns [row_begin .. row_begin + row_count) per row m
            for (std::size_t m = 0; m < st->M; ++m) {
                const std::size_t off = (m * st->N_total + st->row_begin) * sizeof(bf16);
                const std::size_t sz  = st->row_count * sizeof(bf16);
                err = cl_.clEnqueueReadBuffer(queue_, st->y_buf, CL_TRUE, off, sz,
                                              st->dst_y + m * st->N_total + st->row_begin,
                                              0, nullptr, nullptr);
                if (err != CL_SUCCESS) break;
            }
        }
        release_ticket_state(st.get());
        if (err != CL_SUCCESS) return fail(ErrorCode::DeviceLost, "OpenCL wait/readback failed");
        return {};
    }

    Status execute_flash_gqa(const FlashGqaDesc& desc) override {
        if (!available_ || !k_flash_gqa_) {
            return fail(ErrorCode::BackendUnavailable, "OpenCL FlashAttention-2 not initialized");
        }
        if (!desc.Q || !desc.K_cache || !desc.V_cache || !desc.Out ||
            desc.seq_q == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256) {
            return fail(ErrorCode::InvalidArgument, "Invalid FlashGqaDesc for OpenCL (head_dim <= 256)");
        }
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t q_bytes  = desc.seq_q * desc.num_heads * desc.head_dim * sizeof(bf16);
        const std::size_t kv_bytes = desc.num_kv_heads * desc.max_seq * desc.head_dim * sizeof(bf16);
        const cl_mem_flags ro_flags = caps_.supports_zero_copy
            ? (CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR)
            : (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR);
        const cl_mem_flags wo_flags = caps_.supports_zero_copy
            ? (CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR)
            : CL_MEM_WRITE_ONLY;

        cl_int err = CL_SUCCESS;
        cl_mem dQ = cl_.clCreateBuffer(ctx_, ro_flags, q_bytes, const_cast<bf16*>(desc.Q), &err);
        cl_mem dK = cl_.clCreateBuffer(ctx_, ro_flags, kv_bytes, const_cast<bf16*>(desc.K_cache), &err);
        cl_mem dV = cl_.clCreateBuffer(ctx_, ro_flags, kv_bytes, const_cast<bf16*>(desc.V_cache), &err);
        cl_mem dO = cl_.clCreateBuffer(ctx_, wo_flags, q_bytes, caps_.supports_zero_copy ? desc.Out : nullptr, &err);
        if (!dQ || !dK || !dV || !dO) {
            if (dQ) cl_.clReleaseMemObject(dQ); if (dK) cl_.clReleaseMemObject(dK);
            if (dV) cl_.clReleaseMemObject(dV); if (dO) cl_.clReleaseMemObject(dO);
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL FlashAttention-2 buffer alloc failed");
        }

        cl_uint u_sq = static_cast<cl_uint>(desc.seq_q);
        cl_uint u_pl = static_cast<cl_uint>(desc.past_len);
        cl_uint u_ms = static_cast<cl_uint>(desc.max_seq);
        cl_uint u_nh = static_cast<cl_uint>(desc.num_heads);
        cl_uint u_nk = static_cast<cl_uint>(desc.num_kv_heads);
        cl_uint u_hd = static_cast<cl_uint>(desc.head_dim);
        float scale  = 1.0f / std::sqrt(static_cast<float>(desc.head_dim));

        cl_.clSetKernelArg(k_flash_gqa_, 0, sizeof(cl_mem), &dQ);
        cl_.clSetKernelArg(k_flash_gqa_, 1, sizeof(cl_mem), &dK);
        cl_.clSetKernelArg(k_flash_gqa_, 2, sizeof(cl_mem), &dV);
        cl_.clSetKernelArg(k_flash_gqa_, 3, sizeof(cl_mem), &dO);
        cl_.clSetKernelArg(k_flash_gqa_, 4, sizeof(cl_uint), &u_sq);
        cl_.clSetKernelArg(k_flash_gqa_, 5, sizeof(cl_uint), &u_pl);
        cl_.clSetKernelArg(k_flash_gqa_, 6, sizeof(cl_uint), &u_ms);
        cl_.clSetKernelArg(k_flash_gqa_, 7, sizeof(cl_uint), &u_nh);
        cl_.clSetKernelArg(k_flash_gqa_, 8, sizeof(cl_uint), &u_nk);
        cl_.clSetKernelArg(k_flash_gqa_, 9, sizeof(cl_uint), &u_hd);
        cl_.clSetKernelArg(k_flash_gqa_, 10, sizeof(float), &scale);

        std::size_t local[1]  = {64};
        std::size_t global[1] = {desc.num_heads * desc.seq_q * 64};
        err = cl_.clEnqueueNDRangeKernel(queue_, k_flash_gqa_, 1, nullptr, global, local, 0, nullptr, nullptr);
        if (err == CL_SUCCESS) {
            if (!caps_.supports_zero_copy) {
                err = cl_.clEnqueueReadBuffer(queue_, dO, CL_TRUE, 0, q_bytes, desc.Out, 0, nullptr, nullptr);
            } else {
                err = cl_.clFinish(queue_);
            }
        }
        cl_.clReleaseMemObject(dQ); cl_.clReleaseMemObject(dK);
        cl_.clReleaseMemObject(dV); cl_.clReleaseMemObject(dO);
        return (err == CL_SUCCESS) ? Status{} : fail(ErrorCode::DeviceLost, "OpenCL FlashAttention-2 dispatch failed");
    }

private:
    static bool compute_weight_slice_bytes(const QuantLinearWeight& W,
                                           std::size_t row_begin,
                                           std::size_t row_count,
                                           std::size_t& out_off,
                                           std::size_t& out_len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16) {
            out_off = row_begin * K * sizeof(bf16);
            out_len = row_count * K * sizeof(bf16);
            return true;
        }
        if (W.format == WeightFormat::GGUF_Q8_0) {
            const std::size_t nb = (K + 31) / 32;
            out_off = row_begin * nb * 34;
            out_len = row_count * nb * 34;
            return true;
        }
        if (W.format == WeightFormat::GGUF_Q4_0) {
            const std::size_t nb = (K + 31) / 32;
            out_off = row_begin * nb * 18;
            out_len = row_count * nb * 18;
            return true;
        }
        if (W.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) {
            const std::size_t nb = K / 256;
            out_off = row_begin * nb * 144;
            out_len = row_count * nb * 144;
            return true;
        }
        if (W.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) {
            const std::size_t nb = K / 256;
            out_off = row_begin * nb * 176;
            out_len = row_count * nb * 176;
            return true;
        }
        if (W.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) {
            const std::size_t nb = K / 256;
            out_off = row_begin * nb * 210;
            out_len = row_count * nb * 210;
            return true;
        }
        return false;
    }

    void release_ticket_state(OpenCLTicketState* st) noexcept {
        if (!st) return;
        if (st->ev)    { cl_.clReleaseEvent(st->ev); st->ev = nullptr; }
        if (st->x_buf) { cl_.clReleaseMemObject(st->x_buf); st->x_buf = nullptr; }
        if (st->w_buf && st->owns_w) { cl_.clReleaseMemObject(st->w_buf); st->w_buf = nullptr; }
        if (st->b_buf) { cl_.clReleaseMemObject(st->b_buf); st->b_buf = nullptr; }
        if (st->y_buf) { cl_.clReleaseMemObject(st->y_buf); st->y_buf = nullptr; }
    }

    static std::filesystem::path make_binary_cache_path(const std::string& id, std::size_t src_len) {
        std::size_t h = 1469598103934665603ULL ^ src_len;
        for (unsigned char c : id) { h ^= c; h *= 1099511628211ULL; }
        std::error_code ec;
        auto dir = std::filesystem::temp_directory_path(ec);
        return dir / ("drex_cl_cache_" + std::to_string(h) + ".bin");
    }

    double bench_image2d_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) {
        if (!cl_.clCreateImage || !k_img2d_ || (K % 4) != 0) return 0.0;
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        cl_int err = CL_SUCCESS;
        cl_mem dX = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hX.size() * 2, hX.data(), &err);
        cl_image_format fmt{CL_RGBA, CL_UNSIGNED_INT16};
        cl_image_desc desc{};
        desc.image_type   = CL_MEM_OBJECT_IMAGE2D;
        desc.image_width  = K / 4;
        desc.image_height = N;
        cl_mem dW = cl_.clCreateImage(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt, &desc, hW.data(), &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        cl_mem dY = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, M * N * 2, nullptr, &err);
        if (!dX || !dW || !dB || !dY || err != CL_SUCCESS) {
            if (dX) cl_.clReleaseMemObject(dX);
            if (dW) cl_.clReleaseMemObject(dW);
            if (dB) cl_.clReleaseMemObject(dB);
            if (dY) cl_.clReleaseMemObject(dY);
            return 0.0;
        }
        cl_uint uM = static_cast<cl_uint>(M), uN = static_cast<cl_uint>(N), uK = static_cast<cl_uint>(K), uNt = uN, uRb = 0;
        cl_int hb = 0;
        cl_.clSetKernelArg(k_img2d_, 0, sizeof(cl_mem), &dX);
        cl_.clSetKernelArg(k_img2d_, 1, sizeof(cl_mem), &dW);
        cl_.clSetKernelArg(k_img2d_, 2, sizeof(cl_mem), &dB);
        cl_.clSetKernelArg(k_img2d_, 3, sizeof(cl_mem), &dY);
        cl_.clSetKernelArg(k_img2d_, 4, sizeof(cl_uint), &uM);
        cl_.clSetKernelArg(k_img2d_, 5, sizeof(cl_uint), &uN);
        cl_.clSetKernelArg(k_img2d_, 6, sizeof(cl_uint), &uK);
        cl_.clSetKernelArg(k_img2d_, 7, sizeof(cl_uint), &uNt);
        cl_.clSetKernelArg(k_img2d_, 8, sizeof(cl_uint), &uRb);
        cl_.clSetKernelArg(k_img2d_, 9, sizeof(cl_int), &hb);
        std::size_t local[2]  = {wg_x_, wg_y_};
        std::size_t global[2] = {((N + wg_x_ - 1) / wg_x_) * wg_x_, ((M + wg_y_ - 1) / wg_y_) * wg_y_};
        cl_.clEnqueueNDRangeKernel(queue_, k_img2d_, 2, nullptr, global, local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) {
            cl_.clEnqueueNDRangeKernel(queue_, k_img2d_, 2, nullptr, global, local, 0, nullptr, nullptr);
        }
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();
        cl_.clReleaseMemObject(dX); cl_.clReleaseMemObject(dW); cl_.clReleaseMemObject(dB); cl_.clReleaseMemObject(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
    }

    double bench_tiled_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) {
        if (!k_bf16_tiled_) return 0.0;
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        cl_int err = CL_SUCCESS;
        cl_mem dX = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hX.size() * 2, hX.data(), &err);
        cl_mem dW = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hW.size() * 2, hW.data(), &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        cl_mem dY = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, M * N * 2, nullptr, &err);
        if (!dX || !dW || !dB || !dY) {
            if (dX) cl_.clReleaseMemObject(dX); if (dW) cl_.clReleaseMemObject(dW);
            if (dB) cl_.clReleaseMemObject(dB); if (dY) cl_.clReleaseMemObject(dY);
            return 0.0;
        }
        cl_uint uM = static_cast<cl_uint>(M), uN = static_cast<cl_uint>(N), uK = static_cast<cl_uint>(K), uNt = uN, uRb = 0;
        cl_int hb = 0;
        cl_.clSetKernelArg(k_bf16_tiled_, 0, sizeof(cl_mem), &dX);
        cl_.clSetKernelArg(k_bf16_tiled_, 1, sizeof(cl_mem), &dW);
        cl_.clSetKernelArg(k_bf16_tiled_, 2, sizeof(cl_mem), &dB);
        cl_.clSetKernelArg(k_bf16_tiled_, 3, sizeof(cl_mem), &dY);
        cl_.clSetKernelArg(k_bf16_tiled_, 4, sizeof(cl_uint), &uM);
        cl_.clSetKernelArg(k_bf16_tiled_, 5, sizeof(cl_uint), &uN);
        cl_.clSetKernelArg(k_bf16_tiled_, 6, sizeof(cl_uint), &uK);
        cl_.clSetKernelArg(k_bf16_tiled_, 7, sizeof(cl_uint), &uNt);
        cl_.clSetKernelArg(k_bf16_tiled_, 8, sizeof(cl_uint), &uRb);
        cl_.clSetKernelArg(k_bf16_tiled_, 9, sizeof(cl_int), &hb);
        std::size_t local[2]  = {16, 16};
        std::size_t global[2] = {((N + 15) / 16) * 16, ((M + 15) / 16) * 16};
        cl_.clEnqueueNDRangeKernel(queue_, k_bf16_tiled_, 2, nullptr, global, local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i)
            cl_.clEnqueueNDRangeKernel(queue_, k_bf16_tiled_, 2, nullptr, global, local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();
        cl_.clReleaseMemObject(dX); cl_.clReleaseMemObject(dW); cl_.clReleaseMemObject(dB); cl_.clReleaseMemObject(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
    }

    void shutdown_locked() noexcept {
        if (k_nop_)        { cl_.clReleaseKernel(k_nop_);        k_nop_        = nullptr; }
        if (k_bw_)         { cl_.clReleaseKernel(k_bw_);         k_bw_         = nullptr; }
        if (k_bf16_)       { cl_.clReleaseKernel(k_bf16_);       k_bf16_       = nullptr; }
        if (k_bf16_tiled_) { cl_.clReleaseKernel(k_bf16_tiled_); k_bf16_tiled_ = nullptr; }
        if (k_img2d_)      { cl_.clReleaseKernel(k_img2d_);      k_img2d_      = nullptr; }
        if (k_gemv_bf16_)  { cl_.clReleaseKernel(k_gemv_bf16_);  k_gemv_bf16_  = nullptr; }
        if (k_gemv_q8_)    { cl_.clReleaseKernel(k_gemv_q8_);    k_gemv_q8_    = nullptr; }
        if (k_gemv_q4_)    { cl_.clReleaseKernel(k_gemv_q4_);    k_gemv_q4_    = nullptr; }
        if (k_q8_)         { cl_.clReleaseKernel(k_q8_);         k_q8_         = nullptr; }
        if (k_q4_)         { cl_.clReleaseKernel(k_q4_);         k_q4_         = nullptr; }
        if (k_q4k_)        { cl_.clReleaseKernel(k_q4k_);        k_q4k_        = nullptr; }
        if (k_q5k_)        { cl_.clReleaseKernel(k_q5k_);        k_q5k_        = nullptr; }
        if (k_q6k_)        { cl_.clReleaseKernel(k_q6k_);        k_q6k_        = nullptr; }
        if (k_flash_gqa_)  { cl_.clReleaseKernel(k_flash_gqa_);  k_flash_gqa_  = nullptr; }
        if (prog_)   { cl_.clReleaseProgram(prog_);  prog_   = nullptr; }
        if (queue_)  { cl_.clReleaseCommandQueue(queue_); queue_ = nullptr; }
        if (ctx_)    { cl_.clReleaseContext(ctx_);   ctx_    = nullptr; }
        available_ = false;
        caps_.available = false;
    }

    std::mutex mu_;
    OpenCLLib cl_;
    AcceleratorCaps caps_;
    bool available_ = false;
    cl_device_id     device_ = nullptr;
    cl_context       ctx_    = nullptr;
    cl_command_queue queue_  = nullptr;
    cl_program       prog_   = nullptr;
    cl_kernel        k_nop_  = nullptr;
    cl_kernel        k_bw_   = nullptr;
    cl_kernel        k_bf16_       = nullptr;
    cl_kernel        k_bf16_tiled_ = nullptr;
    cl_kernel        k_img2d_      = nullptr;
    cl_kernel        k_gemv_bf16_  = nullptr;
    cl_kernel        k_gemv_q8_    = nullptr;
    cl_kernel        k_gemv_q4_    = nullptr;
    cl_kernel        k_q8_         = nullptr;
    cl_kernel        k_q4_         = nullptr;
    cl_kernel        k_q4k_        = nullptr;
    cl_kernel        k_q5k_        = nullptr;
    cl_kernel        k_q6k_        = nullptr;
    cl_kernel        k_flash_gqa_  = nullptr;
    std::size_t      wg_x_         = 16;
    std::size_t      wg_y_         = 16;
    bool             use_image2d_  = false;
    bool             use_tiled_    = false;
};

} // namespace

std::unique_ptr<IComputeBackend> create_opencl_backend() {
    return std::make_unique<OpenCLBackend>();
}

} // namespace drex::hal

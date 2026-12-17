#include <cstdlib>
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

// 16x16x32 Shared-Memory (__local) Tiled GGUF Q4_0 GEMM for Prefill!
__kernel void drex_gemm_q4_0_tiled(
    __global const ushort* X,
    __global const uchar*  W_q4,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    __local float As[16][32];
    __local float Bs[16][32];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint n  = get_group_id(0) * 16u + lx;
    uint m  = get_group_id(1) * 16u + ly;

    const uint nb = K / 32u;
    float acc = (n < N_slice && m < M && has_bias) ? bias[row_begin + n] : 0.0f;

    for (uint b = 0u; b < nb; ++b) {
        uint k_base = b * 32u;
        if (m < M) {
            As[ly][lx]       = bf16_to_f32(X[(ulong)m * K + k_base + lx]);
            As[ly][lx + 16u] = bf16_to_f32(X[(ulong)m * K + k_base + lx + 16u]);
        } else {
            As[ly][lx] = 0.0f;
            As[ly][lx + 16u] = 0.0f;
        }
        if (n < N_slice) {
            const __global uchar* blk = W_q4 + ((ulong)n * nb + b) * 18ul;
            float scale = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
            uchar bv = blk[2u + ly];
            Bs[lx][ly]       = scale * (float)((int)(bv & 0x0Fu) - 8);
            Bs[lx][ly + 16u] = scale * (float)((int)(bv >> 4) - 8);
        } else {
            Bs[lx][ly] = 0.0f;
            Bs[lx][ly + 16u] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; ++kk) {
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
    __local float smem[4][16];
    uint lid       = get_local_id(0);
    uint row_in_wg = lid >> 4;
    uint lane      = lid & 15u;
    uint n         = get_group_id(0) * 4u + row_in_wg;

    const uint nb = (K + 31u) / 32u;
    float sum = 0.0f;
    if (n < N_slice) {
        const __global uchar* w_row = W_q4 + (ulong)n * nb * 18ul;
        for (uint b = 0u; b < nb; ++b) {
            const __global uchar* blk = w_row + (ulong)b * 18ul;
            float scale = fp16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
            uchar bv = blk[2u + lane];
            int q0 = (int)(bv & 0x0Fu) - 8;
            int q1 = (int)(bv >> 4) - 8;
            uint base = b * 32u;
            float sub = 0.0f;
            if (base + lane < K)       sub = fma(bf16_to_f32(X[base + lane]),       (float)q0, sub);
            if (base + lane + 16u < K) sub = fma(bf16_to_f32(X[base + lane + 16u]), (float)q1, sub);
            sum = fma(scale, sub, sum);
        }
    }
    smem[row_in_wg][lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (lane < s) smem[row_in_wg][lane] += smem[row_in_wg][lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0u && n < N_slice) {
        float acc = smem[row_in_wg][0] + (has_bias ? bias[row_begin + n] : 0.0f);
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
    __local float smem[64];
    __local float tile_scores[32];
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


    // Online softmax state lives in every lane's registers (all lanes derive identical m/l from the shared tile
    // scores). No single-lane state region: PoCL 5 mis-executes `if (lid == 0)` blocks between barriers inside
    // this loop, and it saves two barriers per tile on real GPUs.
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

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
            tile_scores[j] = smem[0] * scale;  // every lane stores the same value
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float m_tile = -3.402823466e+38f;
        for (uint j = 0u; j < tile_len; ++j) m_tile = fmax(m_tile, tile_scores[j]);
        const float m_new = fmax(m_run, m_tile);
        const float rescale = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
        l_run *= rescale;
        for (uint r = 0u; r < 4u; ++r) acc_reg[r] *= rescale;

        for (uint j = 0u; j < tile_len; ++j) {
            const float prob = exp(tile_scores[j] - m_new);
            l_run += prob;
            ulong v_row = kv_off + (ulong)(t0 + j) * (ulong)head_dim;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < head_dim) {
                    acc_reg[r] = fma(prob, bf16_to_f32(V_cache[v_row + d]), acc_reg[r]);
                }
            }
        }
        m_run = m_new;
        barrier(CLK_LOCAL_MEM_FENCE);  // tile_scores / smem are rewritten by the next tile
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        if (d < head_dim) {
            Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
        }
    }
}
)CL";

static const char* kOpenClKernelsSrcPart4 = R"CL(
inline float cl_fp8_e4m3_to_f32(uchar b) {
    uint sign = (b & 0x80u) ? 1u : 0u;
    int exp  = (int)((b >> 3) & 0x0Fu);
    int mant = (int)(b & 0x07u);
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0)
        ? ldexp((float)mant * 0.125f, -6)
        : ldexp(1.0f + (float)mant * 0.125f, exp - 7);
    return sign ? -v : v;
}

__kernel void drex_gemm_q5_0(
    __global const ushort* X,
    __global const uchar*  W_q5,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const uint nb = (K + 31u) / 32u;
    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_q5 + (ulong)n * nb * 22ul;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        const __global uchar* blk = w_row + (ulong)b * 22ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float scale = fp16_to_f32(d_bits);
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        const __global uchar* qs = blk + 6;
        uint base = b * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar bv = qs[j];
            uint xh0 = ((qh >> j) & 1u) << 4;
            uint xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            int q0 = (int)((bv & 0x0Fu) | xh0) - 16;
            int q1 = (int)(((bv >> 4) & 0x0Fu) | xh1) - 16;
            if (base + j < K)        sub = fma(bf16_to_f32(x_row[base + j]), (float)q0, sub);
            if (base + j + 16u < K)  sub = fma(bf16_to_f32(x_row[base + j + 16u]), (float)q1, sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__kernel void drex_gemm_f16(
    __global const ushort* X,
    __global const ushort* W_f16,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const __global ushort* x_row = X + (ulong)m * K;
    const __global ushort* w_row = W_f16 + (ulong)n * K;
    float acc = has_bias ? bias[row_begin + n] : 0.0f;
    for (uint k = 0u; k < K; ++k) {
        acc = fma(bf16_to_f32(x_row[k]), fp16_to_f32(w_row[k]), acc);
    }
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(acc);
}

__kernel void drex_gemm_fp8_e4m3(
    __global const ushort* X,
    __global const uchar*  W_fp8,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias, float tensor_scale)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const __global ushort* x_row = X + (ulong)m * K;
    const __global uchar*  w_row = W_fp8 + (ulong)n * K;
    float acc = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        acc = fma(bf16_to_f32(x_row[k]), cl_fp8_e4m3_to_f32(w_row[k]), acc);
    }
    float res = acc * tensor_scale + (has_bias ? bias[row_begin + n] : 0.0f);
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(res);
}

__kernel void drex_gemm_int8_scaled(
    __global const ushort* X,
    __global const char*   W_i8,
    __global const float*  bias,
    __global ushort*       Y,
    uint M, uint N_slice, uint K, uint N_total, uint row_begin, int has_bias, float tensor_scale)
{
    uint n = get_global_id(0);
    uint m = get_global_id(1);
    if (n >= N_slice || m >= M) return;

    const __global ushort* x_row = X + (ulong)m * K;
    const __global char*   w_row = W_i8 + (ulong)n * K;
    float acc = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        acc = fma(bf16_to_f32(x_row[k]), (float)w_row[k], acc);
    }
    float res = acc * tensor_scale + (has_bias ? bias[row_begin + n] : 0.0f);
    Y[(ulong)m * N_total + (row_begin + n)] = f32_to_bf16(res);
}
)CL";

static const char* kOpenClKernelsSrcPart5 = R"CL(
__kernel void drex_rmsnorm_bf16(
    __global const ushort* X,
    __global const ushort* gamma,
    __global ushort*       Y,
    uint M, uint D, float eps, int zero_centered)
{
    uint m = get_group_id(0);
    if (m >= M) return;
    uint tid = get_local_id(0);
    const __global ushort* xr = X + (ulong)m * D;
    __global ushort*       yr = Y + (ulong)m * D;

    float ss = 0.0f;
    for (uint d = tid; d < D; d += 64u) {
        float v = bf16_to_f32(xr[d]);
        ss = fma(v, v, ss);
    }
    __local float smem[64];
    smem[tid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(smem[0] / (float)D + eps);
    for (uint d = tid; d < D; d += 64u) {
        float gv = bf16_to_f32(gamma[d]);
        float sc = zero_centered ? (1.0f + gv) : gv;
        yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv * sc);
    }
}

__kernel void drex_fused_res_rmsnorm_bf16(
    __global ushort*       residual,
    __global const ushort* delta,
    __global const ushort* gamma,
    __global ushort*       norm_out,
    uint M, uint D, float eps, int zero_centered)
{
    uint m = get_group_id(0);
    if (m >= M) return;
    uint tid = get_local_id(0);
    __global ushort*       rr = residual + (ulong)m * D;
    const __global ushort* dr = delta    + (ulong)m * D;
    __global ushort*       nr = norm_out + (ulong)m * D;

    float ss = 0.0f;
    for (uint d = tid; d < D; d += 64u) {
        ushort rv_b = f32_to_bf16(bf16_to_f32(rr[d]) + bf16_to_f32(dr[d]));
        rr[d] = rv_b;
        float rv_q = bf16_to_f32(rv_b);
        ss = fma(rv_q, rv_q, ss);
    }
    __local float smem[64];
    smem[tid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(smem[0] / (float)D + eps);
    for (uint d = tid; d < D; d += 64u) {
        float gv = bf16_to_f32(gamma[d]);
        float sc = zero_centered ? (1.0f + gv) : gv;
        nr[d] = f32_to_bf16(bf16_to_f32(rr[d]) * inv * sc);
    }
}

__kernel void drex_residual_add_bf16(
    __global ushort*       residual,
    __global const ushort* delta,
    uint total_elems)
{
    uint i = get_global_id(0);
    if (i < total_elems) {
        residual[i] = f32_to_bf16(bf16_to_f32(residual[i]) + bf16_to_f32(delta[i]));
    }
}

__kernel void drex_swiglu_inplace_bf16(
    __global ushort*       gate,
    __global const ushort* up,
    uint total_elems)
{
    uint i = get_global_id(0);
    if (i < total_elems) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        float s = g / (1.0f + exp(-g));
        gate[i] = f32_to_bf16(s * u);
    }
}

__kernel void drex_rope_kv_scatter_bf16(
    __global ushort*       Q,
    __global ushort*       K,
    __global const ushort* V,
    __global ushort*       K_cache,
    __global ushort*       V_cache,
    __global const ushort* q_norm_w,
    __global const ushort* k_norm_w,
    __global const float*  cos_tbl,
    __global const float*  sin_tbl,
    __global const uint*   d_pos_arr,
    __global const uint*   d_seq_offs,
    __global const uint*   d_seq_lens,
    uint B, uint total_tok, uint num_heads, uint num_kv_heads, uint head_dim,
    uint rotary_dim, uint max_seq, uint layer_idx, uint num_layers,
    float eps, int zero_centered, int has_qn, int has_kn, int rope_interleaved)
{
    uint h   = get_group_id(0);
    uint gt  = get_group_id(1);
    uint tid = get_local_id(0);
    if (h >= num_heads || gt >= total_tok) return;

    uint b = 0u, pos = 0u;
    if (B == 1u) {
        b = 0u; pos = d_pos_arr[0] + gt;
    } else {
        for (uint bi = 0u; bi < B; ++bi) {
            uint off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;

    uint half_rd = rotary_dim >> 1;
    uint q_dim   = num_heads * head_dim;
    uint kv_dim  = num_kv_heads * head_dim;
    __global ushort* qh     = Q + (ulong)gt * q_dim + (ulong)h * head_dim;
    const __global float* cs = cos_tbl + (ulong)pos * half_rd;
    const __global float* sn = sin_tbl + (ulong)pos * half_rd;
    __local float smem[64];

    if (has_qn) {
        float ss = 0.0f;
        for (uint d = tid; d < head_dim; d += 64u) { float v = bf16_to_f32(qh[d]); ss = fma(v, v, ss); }
        smem[tid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 32u; s > 0u; s >>= 1u) { if (tid < s) smem[tid] += smem[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        float inv = rsqrt(smem[0] / (float)head_dim + eps);
        for (uint d = tid; d < head_dim; d += 64u) {
            float gv = bf16_to_f32(q_norm_w[d]);
            float sc = zero_centered ? (1.0f + gv) : gv;
            qh[d] = f32_to_bf16(bf16_to_f32(qh[d]) * inv * sc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (rope_interleaved != 0) {
        for (uint d = tid; d < half_rd; d += 64u) {
            float x0 = bf16_to_f32(qh[2u * d]), x1 = bf16_to_f32(qh[2u * d + 1u]);
            float c = cs[d], s = sn[d];
            qh[2u * d]      = f32_to_bf16(x0 * c - x1 * s);
            qh[2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (uint d = tid; d < half_rd; d += 64u) {
            float x0 = bf16_to_f32(qh[d]), x1 = bf16_to_f32(qh[d + half_rd]);
            float c = cs[d], s = sn[d];
            qh[d] = f32_to_bf16(x0 * c - x1 * s);
            qh[d + half_rd] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < num_kv_heads) {
        __global ushort* kh       = K + (ulong)gt * kv_dim + (ulong)h * head_dim;
        const __global ushort* vh = V + (ulong)gt * kv_dim + (ulong)h * head_dim;
        if (has_kn) {
            float ss = 0.0f;
            for (uint d = tid; d < head_dim; d += 64u) { float v = bf16_to_f32(kh[d]); ss = fma(v, v, ss); }
            smem[tid] = ss;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 32u; s > 0u; s >>= 1u) { if (tid < s) smem[tid] += smem[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
            float inv = rsqrt(smem[0] / (float)head_dim + eps);
            for (uint d = tid; d < head_dim; d += 64u) {
                float gv = bf16_to_f32(k_norm_w[d]);
                float sc = zero_centered ? (1.0f + gv) : gv;
                kh[d] = f32_to_bf16(bf16_to_f32(kh[d]) * inv * sc);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        ulong l_stride = (ulong)num_kv_heads * max_seq * head_dim;
        ulong b_stride = (ulong)num_layers * l_stride;
        ulong dst_off  = (ulong)b * b_stride + (ulong)layer_idx * l_stride + ((ulong)h * max_seq + pos) * head_dim;
        if (rope_interleaved != 0) {
            for (uint d = tid; d < half_rd; d += 64u) {
                float x0 = bf16_to_f32(kh[2u * d]), x1 = bf16_to_f32(kh[2u * d + 1u]);
                float c = cs[d], s = sn[d];
                K_cache[dst_off + 2u * d]      = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + 2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (uint d = tid; d < half_rd; d += 64u) {
                float x0 = bf16_to_f32(kh[d]), x1 = bf16_to_f32(kh[d + half_rd]);
                float c = cs[d], s = sn[d];
                K_cache[dst_off + d]           = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + d + half_rd] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (uint d = tid + rotary_dim; d < head_dim; d += 64u) K_cache[dst_off + d] = kh[d];
        for (uint d = tid; d < head_dim; d += 64u)              V_cache[dst_off + d] = vh[d];
    }
}

__kernel void drex_flash_gqa_resident_bf16(
    __global const ushort* Q,
    __global const ushort* K_cache,
    __global const ushort* V_cache,
    __global ushort*       Out,
    __global const uint*   d_pos_arr,
    __global const uint*   d_seq_offs,
    __global const uint*   d_seq_lens,
    uint B, uint total_tok, uint num_heads, uint num_kv_heads, uint head_dim,
    uint max_seq, uint layer_idx, uint num_layers, float scale)
{
    uint h   = get_group_id(0);
    uint gt  = get_group_id(1);
    uint lid = get_local_id(0);
    if (h >= num_heads || gt >= total_tok) return;

    uint b = 0u, past = 0u, qi = gt;
    if (B == 1u) { b = 0u; past = d_pos_arr[0]; qi = gt; }
    else {
        for (uint bi = 0u; bi < B; ++bi) {
            uint off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; past = d_pos_arr[bi]; qi = gt - off; break; }
        }
    }
    uint kvh = h / (num_heads / num_kv_heads);
    uint kv_len = past + qi + 1u;
    if (kv_len > max_seq) kv_len = max_seq;

    ulong q_off    = ((ulong)gt * num_heads + h) * head_dim;
    ulong l_stride = (ulong)num_kv_heads * max_seq * head_dim;
    ulong b_stride = (ulong)num_layers * l_stride;
    ulong kv_off   = (ulong)b * b_stride + (ulong)layer_idx * l_stride + (ulong)kvh * max_seq * head_dim;

    float q_reg[4], acc_reg[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        q_reg[r] = (d < head_dim) ? bf16_to_f32(Q[q_off + d]) : 0.0f;
        acc_reg[r] = 0.0f;
    }
    __local float smem[64];
    __local float tile_scores[32];
    // Online softmax state is kept per lane (identical in every lane): see drex_flash_gqa_bf16 for why there is
    // no single-lane `if (lid == 0)` state block between the barriers of this loop.
    float m_run = -3.402823466e+38f, l_run = 0.0f;

    for (uint t0 = 0u; t0 < kv_len; t0 += 32u) {
        uint tile_len = min(32u, kv_len - t0);
        for (uint j = 0u; j < tile_len; ++j) {
            ulong k_row = kv_off + (ulong)(t0 + j) * head_dim;
            float psum = 0.0f;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < head_dim) psum = fma(q_reg[r], bf16_to_f32(K_cache[k_row + d]), psum);
            }
            smem[lid] = psum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 32u; s > 0u; s >>= 1u) { if (lid < s) smem[lid] += smem[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
            tile_scores[j] = smem[0] * scale;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float m_tile = -3.402823466e+38f;
        for (uint j = 0u; j < tile_len; ++j) m_tile = fmax(m_tile, tile_scores[j]);
        const float m_new = fmax(m_run, m_tile);
        const float rescale = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
        l_run *= rescale;
        for (uint r = 0u; r < 4u; ++r) acc_reg[r] *= rescale;
        for (uint j = 0u; j < tile_len; ++j) {
            const float prob = exp(tile_scores[j] - m_new);
            l_run += prob;
            ulong v_row = kv_off + (ulong)(t0 + j) * head_dim;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < head_dim) acc_reg[r] = fma(prob, bf16_to_f32(V_cache[v_row + d]), acc_reg[r]);
            }
        }
        m_run = m_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        if (d < head_dim) Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
    }
}

__kernel void drex_gather_last_rows_bf16(
    __global const ushort* hidden_in,
    __global ushort*       last_out,
    __global const uint*   d_last_idx,
    uint B, uint H)
{
    uint d = get_global_id(0);
    uint b = get_global_id(1);
    if (b < B && d < H) {
        uint row = d_last_idx[b];
        last_out[(ulong)b * H + d] = hidden_in[(ulong)row * H + d];
    }
}

__kernel void drex_argmax_stage1_bf16(
    __global const ushort* logits,
    __global float*        block_vals,
    __global uint*         block_ids,
    uint B, uint V)
{
    uint gid = get_group_id(0);
    uint b   = get_group_id(1);
    uint tid = get_local_id(0);
    uint n_g = get_num_groups(0);
    if (b >= B) return;
    const __global ushort* row = logits + (ulong)b * V;
    float bv = -3.402823466e+38f;
    uint  bi = 0u;
    uint stride = n_g * 64u;
    for (uint i = gid * 64u + tid; i < V; i += stride) {
        float v = bf16_to_f32(row[i]);
        if (v > bv) { bv = v; bi = i; }
    }
    __local float sv[64];
    __local uint  si[64];
    sv[tid] = bv; si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) { block_vals[b * n_g + gid] = sv[0]; block_ids[b * n_g + gid] = si[0]; }
}

__kernel void drex_argmax_stage2(
    __global const float* block_vals,
    __global const uint*  block_ids,
    __global uint*        out_ids,
    uint B, uint G)
{
    uint b   = get_group_id(0);
    uint tid = get_local_id(0);
    if (b >= B) return;
    float bv = -3.402823466e+38f;
    uint  bi = 0u;
    uint off = b * G;
    for (uint i = tid; i < G; i += 64u) {
        float v = block_vals[off + i]; uint idx = block_ids[off + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    __local float sv[64];
    __local uint  si[64];
    sv[tid] = bv; si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) out_ids[b] = si[0];
}

__kernel void drex_bf16_to_f32(
    __global const ushort* src,
    __global float*        dst,
    uint total_elems)
{
    uint i = get_global_id(0);
    if (i < total_elems) dst[i] = bf16_to_f32(src[i]);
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
        // Opt-in for CI / testing on software OpenCL (PoCL CPU device): DREX_OPENCL_ALLOW_CPU=1
        const char* allow_cpu_env = std::getenv("DREX_OPENCL_ALLOW_CPU");
        const cl_device_type want_type = (allow_cpu_env && allow_cpu_env[0] == '1')
                                             ? (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_CPU) : CL_DEVICE_TYPE_GPU;
        for (auto plat : plats) {
            cl_uint num_devs = 0;
            if (cl_.clGetDeviceIDs(plat, want_type, 0, nullptr, &num_devs) != CL_SUCCESS || num_devs == 0)
                continue;
            std::vector<cl_device_id> devs(num_devs);
            cl_.clGetDeviceIDs(plat, want_type, num_devs, devs.data(), nullptr);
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

        const char* srcs[5] = {kOpenClKernelsSrc, kOpenClKernelsSrcPart2, kOpenClKernelsSrcPart3, kOpenClKernelsSrcPart4, kOpenClKernelsSrcPart5};
        const std::size_t lens[5] = {std::strlen(srcs[0]), std::strlen(srcs[1]), std::strlen(srcs[2]), std::strlen(srcs[3]), std::strlen(srcs[4])};

        // Try loading cached compiled OpenCL program binary from disk for instant startup!
        std::filesystem::path cache_path = make_binary_cache_path(caps_.name + "|" + caps_.driver_ver, srcs, lens, 5);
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
                    } else if (prog_) {
                        cl_.clReleaseProgram(prog_);
                        prog_ = nullptr;
                    }
                }
            }
        }
        if (!loaded_from_cache) {
            prog_ = cl_.clCreateProgramWithSource(ctx_, 5, srcs, lens, &err);
            if (!prog_ || err != CL_SUCCESS) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "clCreateProgramWithSource failed");
            }
            err = cl_.clBuildProgram(prog_, 1, &device_, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
            if (err != CL_SUCCESS) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "clBuildProgram failed");
            }
            // Persist compiled OpenCL binary to disk cache atomically
            if (cl_.clGetProgramInfo) {
                std::size_t bsz = 0;
                if (cl_.clGetProgramInfo(prog_, CL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, nullptr) == CL_SUCCESS && bsz > 0) {
                    std::vector<unsigned char> bin(bsz);
                    unsigned char* ptrs[1] = {bin.data()};
                    if (cl_.clGetProgramInfo(prog_, CL_PROGRAM_BINARIES, sizeof(ptrs), ptrs, nullptr) == CL_SUCCESS) {
                        std::error_code ec;
                        auto tmp_path = cache_path;
                        tmp_path += ".tmp";
                        {
                            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                            if (ofs) {
                                ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
                                ofs.flush();
                            }
                        }
                        std::filesystem::rename(tmp_path, cache_path, ec);
                        if (ec) {
                            std::error_code ec2;
                            std::filesystem::remove(cache_path, ec2);
                            ec.clear();
                            std::filesystem::rename(tmp_path, cache_path, ec);
                            if (ec) std::filesystem::remove(tmp_path, ec2);
                        }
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
        k_q4_tiled_   = cl_.clCreateKernel(prog_, "drex_gemm_q4_0_tiled", &err);
        k_q5_0_       = cl_.clCreateKernel(prog_, "drex_gemm_q5_0", &err);
        k_q4k_        = cl_.clCreateKernel(prog_, "drex_gemm_q4_k", &err);
        k_q5k_        = cl_.clCreateKernel(prog_, "drex_gemm_q5_k", &err);
        k_q6k_        = cl_.clCreateKernel(prog_, "drex_gemm_q6_k", &err);
        k_f16_        = cl_.clCreateKernel(prog_, "drex_gemm_f16", &err);
        k_fp8_        = cl_.clCreateKernel(prog_, "drex_gemm_fp8_e4m3", &err);
        k_int8_       = cl_.clCreateKernel(prog_, "drex_gemm_int8_scaled", &err);
        k_flash_gqa_  = cl_.clCreateKernel(prog_, "drex_flash_gqa_bf16", &err);
        k_rmsnorm_        = cl_.clCreateKernel(prog_, "drex_rmsnorm_bf16", &err);
        k_fused_res_norm_ = cl_.clCreateKernel(prog_, "drex_fused_res_rmsnorm_bf16", &err);
        k_res_add_        = cl_.clCreateKernel(prog_, "drex_residual_add_bf16", &err);
        k_swiglu_         = cl_.clCreateKernel(prog_, "drex_swiglu_inplace_bf16", &err);
        k_rope_kv_        = cl_.clCreateKernel(prog_, "drex_rope_kv_scatter_bf16", &err);
        k_flash_gqa_res_  = cl_.clCreateKernel(prog_, "drex_flash_gqa_resident_bf16", &err);
        k_gather_last_    = cl_.clCreateKernel(prog_, "drex_gather_last_rows_bf16", &err);
        k_argmax_s1_      = cl_.clCreateKernel(prog_, "drex_argmax_stage1_bf16", &err);
        k_argmax_s2_      = cl_.clCreateKernel(prog_, "drex_argmax_stage2", &err);
        k_bf16_to_f32_    = cl_.clCreateKernel(prog_, "drex_bf16_to_f32", &err);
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
        std::lock_guard<std::mutex> lk(mu_);
        return bench_compute_gflops_locked(M, N, K, iters);
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        return bench_bandwidth_gbps_locked(N, K, iters);
    }

    // ---- Schema v6: persist drex_probe's workgroup / image2d / tiling winners across processes ----
    Status apply_tuned_profile(const TunedAccelConfig& cfg) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg.has_profile) {
            const std::size_t max_wg = std::max<std::size_t>(1, caps_.max_workgroup_size);
            std::size_t wx = std::clamp<std::size_t>(cfg.profile.wg_x, 1, 64);
            std::size_t wy = std::clamp<std::size_t>(cfg.profile.wg_y, 1, 64);
            while (wx * wy > max_wg && wy > 1) wy /= 2;
            while (wx * wy > max_wg && wx > 1) wx /= 2;
            wg_x_ = wx;
            wg_y_ = wy;
            use_image2d_ = cfg.profile.use_image2d && caps_.supports_image2d && cl_.clCreateImage && k_img2d_;
            use_tiled_   = cfg.profile.tile_m == 16 && cfg.profile.tile_n == 16 &&
                           k_bf16_tiled_ && caps_.max_workgroup_size >= 256;
        }
        tuned_cfg_ = cfg;
        has_tuned_cfg_ = true;
        return {};
    }

    std::vector<std::string> kernel_variants(WeightFormat fmt, bool decode) const override {
        std::vector<std::string> v;
        if (decode) {
            const bool has_gemv = (fmt == WeightFormat::BF16 && k_gemv_bf16_) ||
                                  (fmt == WeightFormat::GGUF_Q8_0 && k_gemv_q8_) ||
                                  (fmt == WeightFormat::GGUF_Q4_0 && k_gemv_q4_);
            if (has_gemv && caps_.max_workgroup_size >= 64) { v.push_back("gemv"); v.push_back("tile"); }
        } else if (caps_.max_workgroup_size >= 256 &&
                   ((fmt == WeightFormat::BF16 && k_bf16_tiled_) || (fmt == WeightFormat::GGUF_Q4_0 && k_q4_tiled_))) {
            v.push_back("tiled");
            v.push_back("naive");
        }
        return v;
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "OpenCL not initialized");
        std::lock_guard<std::mutex> lk(mu_);
        AcceleratorProfile prof;
        prof.caps = caps_;

        // 1. Measure launch latency (50 empty kernel round-trips)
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
            auto r = bench_compute_gflops_locked(64, 896, 896, 3);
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
        auto bw = bench_bandwidth_gbps_locked(4096, 2048, 3);
        prof.mem_bw_gbps = bw ? *bw : 25.0;

        // 5. Autotune Shared-Memory Tiled GEMM & Adreno image2d_t texture-cache path!
        prof.use_image2d = false;
        double tiled_gf = (k_bf16_tiled_ && caps_.max_workgroup_size >= 256) ? bench_tiled_gflops(64, 896, 896, 3) : 0.0;
        if (tiled_gf > best_gf) {
            best_gf               = tiled_gf;
            use_tiled_            = true;
            prof.tile_m = prof.tile_n = 16;   // persisted: 16x16 shared-memory tiles won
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
        if (!desc.weight || !desc.input_x || !desc.output_y ||
            desc.M == 0 || desc.row_count == 0 || desc.K == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid LinearOpDesc");
        }

        cl_kernel kern = nullptr;
        bool is_wg_gemv = false;
        bool is_wg_gemv_q4 = false;
        bool is_tiled_16 = false;
        // Profile-driven variants (drex_probe Stage 4): "tile" decode skips the work-group GEMV;
        // "tiled" / "naive" prefill overrides the global shared-memory tiling choice per dtype.
        const GpuDtypeKernelPolicy* pol = tuned_policy(desc.weight->format);
        const bool gemv_ok  = !(pol && pol->decode_variant == "tile");
        const bool tiled_ok = pol && !pol->prefill_variant.empty() ? (pol->prefill_variant == "tiled") : use_tiled_;
        if (desc.weight->format == WeightFormat::BF16) {
            if (cached_weight_shard && cached_weight_shard->is_image2d && k_img2d_) {
                kern = k_img2d_;
            } else if (desc.M == 1 && gemv_ok && k_gemv_bf16_ && caps_.max_workgroup_size >= 64) {
                kern = k_gemv_bf16_;
                is_wg_gemv = true;
            } else if (desc.M >= 16 && tiled_ok && k_bf16_tiled_ && caps_.max_workgroup_size >= 256) {
                kern = k_bf16_tiled_;
                is_tiled_16 = true;
            } else {
                kern = k_bf16_;
            }
        } else if (desc.weight->format == WeightFormat::GGUF_Q8_0) {
            if (desc.M == 1 && gemv_ok && k_gemv_q8_ && caps_.max_workgroup_size >= 64) { kern = k_gemv_q8_; is_wg_gemv = true; }
            else kern = k_q8_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_0) {
            if (desc.M == 1 && gemv_ok && k_gemv_q4_ && caps_.max_workgroup_size >= 64) { kern = k_gemv_q4_; is_wg_gemv = true; is_wg_gemv_q4 = true; }
            else if (desc.M >= 8 && tiled_ok && k_q4_tiled_ && caps_.max_workgroup_size >= 256 && (desc.K % 32) == 0) { kern = k_q4_tiled_; is_tiled_16 = true; }
            else kern = k_q4_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_0 && k_q5_0_) {
            kern = k_q5_0_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q4_K && k_q4k_ && (desc.K % 256) == 0) {
            kern = k_q4k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q5_K && k_q5k_ && (desc.K % 256) == 0) {
            kern = k_q5k_;
        } else if (desc.weight->format == WeightFormat::GGUF_Q6_K && k_q6k_ && (desc.K % 256) == 0) {
            kern = k_q6k_;
        } else if (desc.weight->format == WeightFormat::F16 && k_f16_) {
            kern = k_f16_;
        } else if (desc.weight->format == WeightFormat::FP8_E4M3 && k_fp8_ && !desc.weight->row_scales) {
            kern = k_fp8_;
        } else if (desc.weight->format == WeightFormat::INT8_SCALED && k_int8_ && !desc.weight->row_scales) {
            kern = k_int8_;
        } else {
            return fail(ErrorCode::UnsupportedDtype, "OpenCL supports BF16 / F16 / FP8 / INT8 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K shards");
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

        const bool has_f32_b = (desc.bias_f32 != nullptr);
        const bool has_bf16_b = (!has_f32_b && desc.bias_bf16 != nullptr);
        const int has_bias = (has_f32_b || has_bf16_b) ? 1 : 0;
        if (has_f32_b) {
            st->b_buf = cl_.clCreateBuffer(ctx_, ro_flags, desc.N_total * sizeof(float),
                                           const_cast<float*>(desc.bias_f32), &err);
        } else if (has_bf16_b) {
            std::vector<float> tmp_b(desc.N_total);
            for (std::size_t i = 0; i < desc.N_total; ++i) tmp_b[i] = desc.bias_bf16[i].to_float();
            st->b_buf = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                           desc.N_total * sizeof(float), tmp_b.data(), &err);
        } else {
            st->b_buf = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        }

        // Always allocate device-written Y without USE_HOST_PTR and read back explicitly
        // (host vectors are rarely 4KB page-aligned for true Intel OpenCL SVM zero-copy).
        st->y_buf = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY,
                                       desc.M * desc.N_total * sizeof(bf16), nullptr, &err);
        st->needs_d2h = true;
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
        if (kern == k_fp8_ || kern == k_int8_) {
            float tscale = desc.weight->tensor_scale;
            cl_.clSetKernelArg(kern, 10, sizeof(float), &tscale);
        }

        if (is_wg_gemv) {
            std::size_t local1  = 64;
            std::size_t global1 = is_wg_gemv_q4 ? (((desc.row_count + 3) / 4) * 64) : (desc.row_count * 64);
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
        std::lock_guard<std::mutex> lk(mu_);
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
        cl_int err = CL_SUCCESS;
        cl_mem dQ = cl_.clCreateBuffer(ctx_, ro_flags, q_bytes, const_cast<bf16*>(desc.Q), &err);
        cl_mem dK = cl_.clCreateBuffer(ctx_, ro_flags, kv_bytes, const_cast<bf16*>(desc.K_cache), &err);
        cl_mem dV = cl_.clCreateBuffer(ctx_, ro_flags, kv_bytes, const_cast<bf16*>(desc.V_cache), &err);
        cl_mem dO = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, q_bytes, nullptr, &err);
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
            err = cl_.clEnqueueReadBuffer(queue_, dO, CL_TRUE, 0, q_bytes, desc.Out, 0, nullptr, nullptr);
        }
        cl_.clReleaseMemObject(dQ); cl_.clReleaseMemObject(dK);
        cl_.clReleaseMemObject(dV); cl_.clReleaseMemObject(dO);
        return (err == CL_SUCCESS) ? Status{} : fail(ErrorCode::DeviceLost, "OpenCL FlashAttention-2 dispatch failed");
    }

private:
    Result<double> bench_compute_gflops_locked(std::size_t M, std::size_t N, std::size_t K, int iters) {
        std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
        std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
        std::vector<bf16> hY(M * N);
        cl_int err = CL_SUCCESS;
        cl_mem dX = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hX.size() * 2, hX.data(), &err);
        cl_mem dW = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hW.size() * 2, hW.data(), &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, 16, nullptr, &err);
        cl_mem dY = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, hY.size() * 2, nullptr, &err);
        if (!dX || !dW || !dB || !dY) {
            if (dX) cl_.clReleaseMemObject(dX); if (dW) cl_.clReleaseMemObject(dW);
            if (dB) cl_.clReleaseMemObject(dB); if (dY) cl_.clReleaseMemObject(dY);
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL buffer alloc failed");
        }
        auto run_once = [&](std::size_t wgx, std::size_t wgy) {
            cl_uint uM = static_cast<cl_uint>(M), uN = static_cast<cl_uint>(N), uK = static_cast<cl_uint>(K);
            cl_uint uNt = uN, uRb = 0; cl_int hb = 0;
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
            std::size_t local[2] = {wgx, wgy};
            std::size_t global[2] = {((N + wgx - 1) / wgx) * wgx, ((M + wgy - 1) / wgy) * wgy};
            cl_.clEnqueueNDRangeKernel(queue_, k_bf16_, 2, nullptr, global, local, 0, nullptr, nullptr);
        };
        run_once(wg_x_, wg_y_);
        cl_.clFinish(queue_);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i) run_once(wg_x_, wg_y_);
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();
        cl_.clReleaseMemObject(dX); cl_.clReleaseMemObject(dW); cl_.clReleaseMemObject(dB); cl_.clReleaseMemObject(dY);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? ((2.0 * M * N * K) / sec) / 1e9 : 0.0;
    }

    Result<double> bench_bandwidth_gbps_locked(std::size_t N, std::size_t K, int iters) {
        const std::size_t bytes = std::max<std::size_t>(16ULL * 1024 * 1024, N * K * 2);
        const std::size_t n4 = bytes / 16;
        cl_int err = CL_SUCCESS;
        cl_mem dA = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, n4 * 16, nullptr, &err);
        cl_mem dB = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, n4 * 16, nullptr, &err);
        if (!dA || !dB) {
            if (dA) cl_.clReleaseMemObject(dA); if (dB) cl_.clReleaseMemObject(dB);
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL BW buffer alloc failed");
        }
        cl_uint uN4 = static_cast<cl_uint>(n4);
        cl_.clSetKernelArg(k_bw_, 0, sizeof(cl_mem), &dA);
        cl_.clSetKernelArg(k_bw_, 1, sizeof(cl_mem), &dB);
        cl_.clSetKernelArg(k_bw_, 2, sizeof(cl_uint), &uN4);
        std::size_t local = 256, global = ((n4 + local - 1) / local) * local;
        cl_.clEnqueueNDRangeKernel(queue_, k_bw_, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < std::max(1, iters); ++i)
            cl_.clEnqueueNDRangeKernel(queue_, k_bw_, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        cl_.clFinish(queue_);
        auto t1 = std::chrono::steady_clock::now();
        cl_.clReleaseMemObject(dA); cl_.clReleaseMemObject(dB);
        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
        return sec > 0.0 ? (2.0 * static_cast<double>(n4 * 16) / sec) / 1e9 : 0.0;
    }

    static bool compute_weight_slice_bytes(const QuantLinearWeight& W,
                                           std::size_t row_begin,
                                           std::size_t row_count,
                                           std::size_t& out_off,
                                           std::size_t& out_len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::F16) {
            out_off = row_begin * K * 2;
            out_len = row_count * K * 2;
            return true;
        }
        if ((W.format == WeightFormat::FP8_E4M3 || W.format == WeightFormat::INT8_SCALED) && W.row_scales == nullptr) {
            out_off = row_begin * K;
            out_len = row_count * K;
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
        if (W.format == WeightFormat::GGUF_Q5_0) {
            const std::size_t nb = (K + 31) / 32;
            out_off = row_begin * nb * 22;
            out_len = row_count * nb * 22;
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

    static std::filesystem::path make_binary_cache_path(const std::string& id,
                                                       const char* const* srcs,
                                                       const std::size_t* lens,
                                                       std::size_t n_srcs) {
        std::uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const char* p, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i) {
                h ^= static_cast<unsigned char>(p[i]);
                h *= 1099511628211ULL;
            }
        };
        mix(id.data(), id.size());
        for (std::size_t s = 0; s < n_srcs; ++s) {
            if (srcs[s]) mix(srcs[s], lens[s]);
        }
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
        if (k_q4_tiled_)   { cl_.clReleaseKernel(k_q4_tiled_);   k_q4_tiled_   = nullptr; }
        if (k_q5_0_)       { cl_.clReleaseKernel(k_q5_0_);       k_q5_0_       = nullptr; }
        if (k_q4k_)        { cl_.clReleaseKernel(k_q4k_);        k_q4k_        = nullptr; }
        if (k_q5k_)        { cl_.clReleaseKernel(k_q5k_);        k_q5k_        = nullptr; }
        if (k_q6k_)        { cl_.clReleaseKernel(k_q6k_);        k_q6k_        = nullptr; }
        if (k_f16_)        { cl_.clReleaseKernel(k_f16_);        k_f16_        = nullptr; }
        if (k_fp8_)        { cl_.clReleaseKernel(k_fp8_);        k_fp8_        = nullptr; }
        if (k_int8_)       { cl_.clReleaseKernel(k_int8_);       k_int8_       = nullptr; }
        if (k_flash_gqa_)  { cl_.clReleaseKernel(k_flash_gqa_);  k_flash_gqa_  = nullptr; }
        if (k_rmsnorm_)        { cl_.clReleaseKernel(k_rmsnorm_);        k_rmsnorm_        = nullptr; }
        if (k_fused_res_norm_) { cl_.clReleaseKernel(k_fused_res_norm_); k_fused_res_norm_ = nullptr; }
        if (k_res_add_)        { cl_.clReleaseKernel(k_res_add_);        k_res_add_        = nullptr; }
        if (k_swiglu_)         { cl_.clReleaseKernel(k_swiglu_);         k_swiglu_         = nullptr; }
        if (k_rope_kv_)        { cl_.clReleaseKernel(k_rope_kv_);        k_rope_kv_        = nullptr; }
        if (k_flash_gqa_res_)  { cl_.clReleaseKernel(k_flash_gqa_res_);  k_flash_gqa_res_  = nullptr; }
        if (k_gather_last_)    { cl_.clReleaseKernel(k_gather_last_);    k_gather_last_    = nullptr; }
        if (k_argmax_s1_)      { cl_.clReleaseKernel(k_argmax_s1_);      k_argmax_s1_      = nullptr; }
        if (k_argmax_s2_)      { cl_.clReleaseKernel(k_argmax_s2_);      k_argmax_s2_      = nullptr; }
        if (k_bf16_to_f32_)    { cl_.clReleaseKernel(k_bf16_to_f32_);    k_bf16_to_f32_    = nullptr; }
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
    cl_kernel        k_q4_tiled_   = nullptr;
    cl_kernel        k_q5_0_       = nullptr;
    cl_kernel        k_q4k_        = nullptr;
    cl_kernel        k_q5k_        = nullptr;
    cl_kernel        k_q6k_        = nullptr;
    cl_kernel        k_f16_        = nullptr;
    cl_kernel        k_fp8_        = nullptr;
    cl_kernel        k_int8_       = nullptr;
    friend class OpenCLResidentTransformer;
    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(const ResidentModelDesc& desc) override;

    cl_kernel        k_flash_gqa_  = nullptr;
    cl_kernel        k_rmsnorm_ = nullptr, k_fused_res_norm_ = nullptr, k_res_add_ = nullptr;
    cl_kernel        k_swiglu_ = nullptr, k_rope_kv_ = nullptr, k_flash_gqa_res_ = nullptr;
    cl_kernel        k_gather_last_ = nullptr, k_argmax_s1_ = nullptr, k_argmax_s2_ = nullptr, k_bf16_to_f32_ = nullptr;
    std::size_t      wg_x_         = 16;
    std::size_t      wg_y_         = 16;
    bool             use_image2d_  = false;
    bool             use_tiled_    = false;
};

struct OpenCLDeviceWeight {
    cl_mem       dW = nullptr;
    cl_mem       dB = nullptr;
    WeightFormat fmt = WeightFormat::BF16;
    std::size_t  N = 0, K = 0;
    float        tensor_scale = 1.0f;
    bool         has_bias = false;
};

struct OpenCLResidentLayer {
    cl_mem d_in_norm = nullptr, d_post_norm = nullptr, d_q_norm = nullptr, d_k_norm = nullptr;
    float  norm_eps = 1e-6f;
    int    zero_centered = 0, has_qn = 0, has_kn = 0;
    OpenCLDeviceWeight wq, wk, wv, wo, w_gate, w_up, w_down;
};

class OpenCLResidentTransformer final : public IResidentTransformer {
public:
    explicit OpenCLResidentTransformer(OpenCLBackend& backend) : parent_(backend) {}
    ~OpenCLResidentTransformer() override { destroy_all(); }

    Status init(const ResidentModelDesc& desc) {
        if (!parent_.is_available() || !parent_.k_rmsnorm_ || !parent_.k_rope_kv_ ||
            !parent_.k_flash_gqa_res_ || !parent_.k_swiglu_ || !parent_.k_argmax_s1_) {
            return fail(ErrorCode::BackendUnavailable, "OpenCL resident kernels unavailable");
        }
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.intermediate_size == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256 || desc.num_heads == 0 || desc.num_kv_heads == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc for OpenCL");
        }
        std::lock_guard<std::mutex> lk(parent_.mu_);

        H_ = desc.hidden_size; I_ = desc.intermediate_size; V_ = desc.vocab_size;
        num_heads_ = desc.num_heads; num_kv_heads_ = desc.num_kv_heads;
        head_dim_ = desc.head_dim; rotary_dim_ = desc.rotary_dim > 0 ? desc.rotary_dim : desc.head_dim;
        max_seq_ = desc.max_seq_len; max_batch_ = std::max<std::size_t>(1, desc.max_batch_size);
        rope_interleaved_ = desc.rope_interleaved ? 1 : 0;
        q_dim_ = num_heads_ * head_dim_; kv_dim_ = num_kv_heads_ * head_dim_;

        cl_int err = CL_SUCCESS;
        d_dummy_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY, 64, nullptr, &err);
        if (!d_dummy_ || err != CL_SUCCESS) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL dummy alloc failed"); }

        auto alloc_and_copy = [&](const void* src, std::size_t bytes, cl_mem& dst) -> bool {
            if (!src || bytes == 0) { dst = nullptr; return true; }
            cl_int e = CL_SUCCESS;
            dst = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                             bytes, const_cast<void*>(src), &e);
            if (!dst || e != CL_SUCCESS) return false;
            allocated_.push_back(dst);
            return true;
        };
        auto upload_weight = [&](const QuantLinearWeight& W, const float* bias, OpenCLDeviceWeight& out) -> bool {
            if (W.row_scales != nullptr) return false;
            std::size_t off = 0, len = 0;
            if (!OpenCLBackend::compute_weight_slice_bytes(W, 0, W.rows, off, len)) return false;
            if (!alloc_and_copy(W.ptr + off, len, out.dW)) return false;
            out.fmt = W.format; out.N = W.rows; out.K = W.cols;
            out.tensor_scale = W.tensor_scale; out.has_bias = (bias != nullptr);
            if (bias) { if (!alloc_and_copy(bias, W.rows * sizeof(float), out.dB)) return false; }
            else out.dB = d_dummy_;
            return true;
        };

        const std::size_t tbl_bytes = max_seq_ * (rotary_dim_ / 2) * sizeof(float);
        if (!alloc_and_copy(desc.cos_table, tbl_bytes, d_cos_tbl_) ||
            !alloc_and_copy(desc.sin_table, tbl_bytes, d_sin_tbl_)) {
            destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL RoPE upload failed");
        }

        layers_.resize(desc.layers.size());
        for (std::size_t i = 0; i < desc.layers.size(); ++i) {
            const auto& src = desc.layers[i];
            auto& dst = layers_[i];
            dst.norm_eps = src.norm_eps; dst.zero_centered = src.norm_zero_centered ? 1 : 0;
            dst.has_qn = src.q_norm_w ? 1 : 0; dst.has_kn = src.k_norm_w ? 1 : 0;
            if (!alloc_and_copy(src.in_norm_w, H_ * sizeof(bf16), dst.d_in_norm) ||
                !alloc_and_copy(src.post_norm_w, H_ * sizeof(bf16), dst.d_post_norm)) {
                destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL norm upload failed");
            }
            if (src.q_norm_w) { if (!alloc_and_copy(src.q_norm_w, head_dim_ * sizeof(bf16), dst.d_q_norm)) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL q_norm failed"); } }
            else dst.d_q_norm = d_dummy_;
            if (src.k_norm_w) { if (!alloc_and_copy(src.k_norm_w, head_dim_ * sizeof(bf16), dst.d_k_norm)) { destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL k_norm failed"); } }
            else dst.d_k_norm = d_dummy_;

            if (!upload_weight(src.wq, src.bq, dst.wq) || !upload_weight(src.wk, src.bk, dst.wk) ||
                !upload_weight(src.wv, src.bv, dst.wv) || !upload_weight(src.wo, nullptr, dst.wo) ||
                !upload_weight(src.w_gate, nullptr, dst.w_gate) || !upload_weight(src.w_up, nullptr, dst.w_up) ||
                !upload_weight(src.w_down, nullptr, dst.w_down)) {
                destroy_locked(); return fail(ErrorCode::UnsupportedDtype, "OpenCL resident weight upload failed");
            }
        }
        has_lm_head_ = desc.has_lm_head;
        if (has_lm_head_) {
            final_norm_eps_ = desc.final_norm_eps;
            final_norm_zero_centered_ = desc.final_norm_zero_centered ? 1 : 0;
            if (!alloc_and_copy(desc.final_norm_w, H_ * sizeof(bf16), d_final_norm_) ||
                !upload_weight(desc.lm_head_w, nullptr, lm_head_)) {
                destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL lm_head upload failed");
            }
        }
        if (!alloc_kv_buffers(max_batch_) || !ensure_tok_capacity_locked(std::max<std::size_t>(128, max_batch_)) ||
            !ensure_batch_meta_locked(max_batch_)) {
            destroy_locked(); return fail(ErrorCode::OutOfDeviceMemory, "OpenCL KV/scratch alloc failed");
        }
        parent_.cl_.clFinish(parent_.queue_);
        return {};
    }

    std::size_t num_resident_layers() const noexcept override { return layers_.size(); }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }
    void reset() noexcept override {}
    void rewind(std::size_t, std::size_t) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= max_batch_) return {};
        std::lock_guard<std::mutex> lk(parent_.mu_);
        if (!alloc_kv_buffers(batch_size) || !ensure_batch_meta_locked(batch_size)) {
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL KV resize failed");
        }
        max_batch_ = batch_size;
        return {};
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || seq_len == 0) return fail(ErrorCode::InvalidArgument, "Invalid OpenCL forward_greedy");
        std::vector<std::size_t> sl{seq_len}, pl{past_len};
        auto res = forward_batch_greedy(hidden_in, sl, pl, out_linear_ops, out_linear_rows);
        if (!res) return std::unexpected(res.error());
        return (*res)[0];
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        return forward_greedy_impl(hidden_in, seq_lens, past_lens, false, out_linear_ops, out_linear_rows);
    }

    Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        std::vector<std::size_t> sl{seq_len}, pl{past_len};
        return forward_greedy_impl(hidden_in, sl, pl, true, out_linear_ops, out_linear_rows);
    }

    Status forward_logits(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_ || !logits_out || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid OpenCL forward_logits");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::lock_guard<std::mutex> lk(parent_.mu_);
        if (!ensure_tok_capacity_locked(total_tok)) return fail(ErrorCode::OutOfDeviceMemory, "OpenCL scratch resize failed");

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_and_final_norm(total_tok, B, false) ||
            !enqueue_linear(d_normed_, lm_head_, d_logits_, B)) {
            return fail(ErrorCode::DeviceLost, "OpenCL resident logits failed");
        }
        cl_uint total_l = static_cast<cl_uint>(B * V_);
        parent_.cl_.clSetKernelArg(parent_.k_bf16_to_f32_, 0, sizeof(cl_mem), &d_logits_);
        parent_.cl_.clSetKernelArg(parent_.k_bf16_to_f32_, 1, sizeof(cl_mem), &d_logits_f32_);
        parent_.cl_.clSetKernelArg(parent_.k_bf16_to_f32_, 2, sizeof(cl_uint), &total_l);
        std::size_t l1 = 64, g1 = ((total_l + 63u) / 64u) * 64u;
        if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_bf16_to_f32_, 1, nullptr, &g1, &l1, 0, nullptr, nullptr) != CL_SUCCESS ||
            parent_.cl_.clEnqueueReadBuffer(parent_.queue_, d_logits_f32_, CL_TRUE, 0, B * V_ * sizeof(float), logits_out, 0, nullptr, nullptr) != CL_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "OpenCL resident logits readback failed");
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
            return fail(ErrorCode::InvalidArgument, "Invalid OpenCL forward_layers");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) total_tok += s;
        if (total_tok == 0) return {};
        if (auto st = ensure_batch_capacity(B); !st) return st;

        std::lock_guard<std::mutex> lk(parent_.mu_);
        if (!ensure_tok_capacity_locked(total_tok)) return fail(ErrorCode::OutOfDeviceMemory, "OpenCL scratch resize failed");

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_only(total_tok, B, false) ||
            parent_.cl_.clEnqueueReadBuffer(parent_.queue_, d_hidden_, CL_TRUE, 0,
                                            total_tok * H_ * sizeof(bf16), hidden_out, 0, nullptr, nullptr) != CL_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "OpenCL forward_layers failed");
        }
        count_forward_ops(B, false, out_linear_ops, out_linear_rows);
        return {};
    }

private:
    Result<std::vector<std::size_t>> forward_greedy_impl(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        bool all_positions, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows)
    {
        if (!has_lm_head_ || !hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid OpenCL forward_greedy args");
        }
        const std::size_t B = seq_lens.size();
        std::size_t total_tok = 0;
        for (std::size_t s : seq_lens) {
            if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len in OpenCL forward_greedy");
            total_tok += s;
        }
        if (total_tok == 0) return std::vector<std::size_t>{};

        const std::size_t out_n = all_positions ? total_tok : B;
        if (auto st = ensure_batch_capacity(B); !st) return std::unexpected(st.error());

        std::lock_guard<std::mutex> lk(parent_.mu_);
        if (!ensure_batch_meta_locked(std::max(B, out_n)) || !ensure_tok_capacity_locked(total_tok)) {
            return fail(ErrorCode::OutOfDeviceMemory, "OpenCL scratch resize failed");
        }

        upload_batch_meta_and_hidden(hidden_in, seq_lens, past_lens, total_tok);
        if (!enqueue_layers_and_final_norm(total_tok, B, all_positions) ||
            !enqueue_linear(d_normed_, lm_head_, d_logits_, out_n)) {
            return fail(ErrorCode::DeviceLost, "OpenCL greedy forward failed");
        }
        cl_uint uB = static_cast<cl_uint>(out_n), uV = static_cast<cl_uint>(V_);
        cl_uint uG = static_cast<cl_uint>(std::min<std::size_t>(256, (V_ + 255) / 256));
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s1_, 0, sizeof(cl_mem), &d_logits_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s1_, 1, sizeof(cl_mem), &d_argmax_vals_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s1_, 2, sizeof(cl_mem), &d_argmax_ids_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s1_, 3, sizeof(cl_uint), &uB);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s1_, 4, sizeof(cl_uint), &uV);
        std::size_t l1[2] = {64, 1}, g1[2] = {static_cast<std::size_t>(uG) * 64, out_n};
        if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_argmax_s1_, 2, nullptr, g1, l1, 0, nullptr, nullptr) != CL_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "OpenCL argmax s1 failed");
        }
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s2_, 0, sizeof(cl_mem), &d_argmax_vals_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s2_, 1, sizeof(cl_mem), &d_argmax_ids_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s2_, 2, sizeof(cl_mem), &d_argmax_out_);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s2_, 3, sizeof(cl_uint), &uB);
        parent_.cl_.clSetKernelArg(parent_.k_argmax_s2_, 4, sizeof(cl_uint), &uG);
        std::size_t l2 = 64, g2 = out_n * 64;
        std::vector<cl_uint> h_toks(out_n, 0u);
        if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_argmax_s2_, 1, nullptr, &g2, &l2, 0, nullptr, nullptr) != CL_SUCCESS ||
            parent_.cl_.clEnqueueReadBuffer(parent_.queue_, d_argmax_out_, CL_TRUE, 0, out_n * sizeof(cl_uint), h_toks.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
            return fail(ErrorCode::DeviceLost, "OpenCL argmax readback failed");
        }
        count_forward_ops(out_n, true, out_linear_ops, out_linear_rows);
        std::vector<std::size_t> out(out_n);
        for (std::size_t i = 0; i < out_n; ++i) out[i] = static_cast<std::size_t>(h_toks[i]);
        return out;
    }

    bool alloc_kv_buffers(std::size_t batch_cap) noexcept {
        const std::size_t bytes = std::max<std::size_t>(64, batch_cap * layers_.size() * num_kv_heads_ * max_seq_ * head_dim_ * sizeof(bf16));
        cl_int err = CL_SUCCESS;
        cl_mem nk = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        if (!nk || err != CL_SUCCESS) return false;
        cl_mem nv = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        if (!nv || err != CL_SUCCESS) { parent_.cl_.clReleaseMemObject(nk); return false; }
        const std::size_t old_bytes = d_kv_k_
            ? (max_batch_ * layers_.size() * num_kv_heads_ * max_seq_ * head_dim_ * sizeof(bf16))
            : 0;
        if (old_bytes > 0 && parent_.cl_.clEnqueueCopyBuffer) {
            const std::size_t copy_sz = std::min(old_bytes, bytes);
            if (d_kv_k_) parent_.cl_.clEnqueueCopyBuffer(parent_.queue_, d_kv_k_, nk, 0, 0, copy_sz, 0, nullptr, nullptr);
            if (d_kv_v_) parent_.cl_.clEnqueueCopyBuffer(parent_.queue_, d_kv_v_, nv, 0, 0, copy_sz, 0, nullptr, nullptr);
            parent_.cl_.clFinish(parent_.queue_);
        }
        if (d_kv_k_) parent_.cl_.clReleaseMemObject(d_kv_k_);
        if (d_kv_v_) parent_.cl_.clReleaseMemObject(d_kv_v_);
        d_kv_k_ = nk;
        d_kv_v_ = nv;
        return true;
    }

    bool ensure_batch_meta_locked(std::size_t batch_cap) noexcept {
        if (batch_cap <= meta_batch_cap_) return true;
        auto rel = [&](cl_mem& m) { if (m) { parent_.cl_.clReleaseMemObject(m); m = nullptr; } };
        rel(d_pos_arr_); rel(d_seq_offs_); rel(d_seq_lens_); rel(d_last_idx_);
        rel(d_logits_); rel(d_logits_f32_); rel(d_argmax_vals_); rel(d_argmax_ids_); rel(d_argmax_out_);
        meta_batch_cap_ = 0;
        const std::size_t mb = std::max<std::size_t>(batch_cap, 4) * sizeof(cl_uint);
        cl_int e = CL_SUCCESS;
        d_pos_arr_  = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY, mb, nullptr, &e);
        d_seq_offs_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY, mb, nullptr, &e);
        d_seq_lens_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY, mb, nullptr, &e);
        d_last_idx_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_ONLY, mb, nullptr, &e);
        if (!d_pos_arr_ || !d_seq_offs_ || !d_seq_lens_ || !d_last_idx_) return false;
        if (has_lm_head_) {
            const std::size_t arg_g = std::max<std::size_t>(1, std::min<std::size_t>(256, (V_ + 255) / 256));
            d_logits_      = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, batch_cap * V_ * sizeof(bf16), nullptr, &e);
            d_logits_f32_  = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_WRITE_ONLY, batch_cap * V_ * sizeof(float), nullptr, &e);
            d_argmax_vals_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, batch_cap * arg_g * sizeof(float), nullptr, &e);
            d_argmax_ids_  = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, batch_cap * arg_g * sizeof(cl_uint), nullptr, &e);
            d_argmax_out_  = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_WRITE_ONLY, batch_cap * sizeof(cl_uint), nullptr, &e);
            if (!d_logits_ || !d_logits_f32_ || !d_argmax_vals_ || !d_argmax_ids_ || !d_argmax_out_) return false;
        }
        meta_batch_cap_ = batch_cap;
        return true;
    }

    bool ensure_tok_capacity_locked(std::size_t tok_need) noexcept {
        if (tok_need <= tok_cap_) return true;
        auto rel = [&](cl_mem& m) { if (m) { parent_.cl_.clReleaseMemObject(m); m = nullptr; } };
        rel(d_hidden_); rel(d_normed_); rel(d_delta_); rel(d_q_); rel(d_k_); rel(d_v_);
        rel(d_attn_out_); rel(d_gate_); rel(d_up_);
        cl_int e = CL_SUCCESS;
        d_hidden_   = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * H_ * sizeof(bf16), nullptr, &e);
        d_normed_   = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * H_ * sizeof(bf16), nullptr, &e);
        d_delta_    = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * H_ * sizeof(bf16), nullptr, &e);
        d_q_        = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * q_dim_ * sizeof(bf16), nullptr, &e);
        d_k_        = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * kv_dim_ * sizeof(bf16), nullptr, &e);
        d_v_        = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * kv_dim_ * sizeof(bf16), nullptr, &e);
        d_attn_out_ = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * q_dim_ * sizeof(bf16), nullptr, &e);
        d_gate_     = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * I_ * sizeof(bf16), nullptr, &e);
        d_up_       = parent_.cl_.clCreateBuffer(parent_.ctx_, CL_MEM_READ_WRITE, tok_need * I_ * sizeof(bf16), nullptr, &e);
        if (!d_hidden_ || !d_normed_ || !d_delta_ || !d_q_ || !d_k_ || !d_v_ ||
            !d_attn_out_ || !d_gate_ || !d_up_) { tok_cap_ = 0; return false; }
        tok_cap_ = tok_need;
        return true;
    }

    void upload_batch_meta_and_hidden(const bf16* hidden_in, std::span<const std::size_t> seq_lens,
                                      std::span<const std::size_t> past_lens, std::size_t total_tok) noexcept {
        const std::size_t B = seq_lens.size();
        h_pos_tmp_.resize(B); h_offs_tmp_.resize(B); h_lens_tmp_.resize(B); h_last_tmp_.resize(B);
        cl_uint off = 0u;
        for (std::size_t b = 0; b < B; ++b) {
            h_pos_tmp_[b] = static_cast<cl_uint>(past_lens[b]);
            h_offs_tmp_[b] = off;
            h_lens_tmp_[b] = static_cast<cl_uint>(seq_lens[b]);
            h_last_tmp_[b] = off + static_cast<cl_uint>(seq_lens[b]) - 1u;
            off += static_cast<cl_uint>(seq_lens[b]);
        }
        parent_.cl_.clEnqueueWriteBuffer(parent_.queue_, d_hidden_,   CL_FALSE, 0, total_tok * H_ * sizeof(bf16), hidden_in, 0, nullptr, nullptr);
        parent_.cl_.clEnqueueWriteBuffer(parent_.queue_, d_pos_arr_,  CL_FALSE, 0, B * sizeof(cl_uint), h_pos_tmp_.data(), 0, nullptr, nullptr);
        parent_.cl_.clEnqueueWriteBuffer(parent_.queue_, d_seq_offs_, CL_FALSE, 0, B * sizeof(cl_uint), h_offs_tmp_.data(), 0, nullptr, nullptr);
        parent_.cl_.clEnqueueWriteBuffer(parent_.queue_, d_seq_lens_, CL_FALSE, 0, B * sizeof(cl_uint), h_lens_tmp_.data(), 0, nullptr, nullptr);
        parent_.cl_.clEnqueueWriteBuffer(parent_.queue_, d_last_idx_, CL_FALSE, 0, B * sizeof(cl_uint), h_last_tmp_.data(), 0, nullptr, nullptr);
    }

    bool enqueue_linear(cl_mem dX, const OpenCLDeviceWeight& W, cl_mem dY, std::size_t M) noexcept {
        cl_kernel kern = nullptr;
        bool is_wg_gemv = false, is_wg_gemv_q4 = false, is_tiled_16 = false;
        if (W.fmt == WeightFormat::BF16) {
            if (M == 1 && parent_.k_gemv_bf16_ && parent_.caps_.max_workgroup_size >= 64) { kern = parent_.k_gemv_bf16_; is_wg_gemv = true; }
            else if (M >= 16 && parent_.use_tiled_ && parent_.k_bf16_tiled_ && parent_.caps_.max_workgroup_size >= 256) { kern = parent_.k_bf16_tiled_; is_tiled_16 = true; }
            else kern = parent_.k_bf16_;
        } else if (W.fmt == WeightFormat::GGUF_Q8_0) {
            if (M == 1 && parent_.k_gemv_q8_ && parent_.caps_.max_workgroup_size >= 64) { kern = parent_.k_gemv_q8_; is_wg_gemv = true; }
            else kern = parent_.k_q8_;
        } else if (W.fmt == WeightFormat::GGUF_Q4_0) {
            if (M == 1 && parent_.k_gemv_q4_ && parent_.caps_.max_workgroup_size >= 64) { kern = parent_.k_gemv_q4_; is_wg_gemv = true; is_wg_gemv_q4 = true; }
            else if (M >= 8 && parent_.use_tiled_ && parent_.k_q4_tiled_ && parent_.caps_.max_workgroup_size >= 256 && (W.K % 32) == 0) { kern = parent_.k_q4_tiled_; is_tiled_16 = true; }
            else kern = parent_.k_q4_;
        } else if (W.fmt == WeightFormat::GGUF_Q5_0) kern = parent_.k_q5_0_;
        else if (W.fmt == WeightFormat::GGUF_Q4_K && (W.K % 256) == 0) kern = parent_.k_q4k_;
        else if (W.fmt == WeightFormat::GGUF_Q5_K && (W.K % 256) == 0) kern = parent_.k_q5k_;
        else if (W.fmt == WeightFormat::GGUF_Q6_K && (W.K % 256) == 0) kern = parent_.k_q6k_;
        else if (W.fmt == WeightFormat::F16) kern = parent_.k_f16_;
        else if (W.fmt == WeightFormat::FP8_E4M3) kern = parent_.k_fp8_;
        else if (W.fmt == WeightFormat::INT8_SCALED) kern = parent_.k_int8_;
        if (!kern) return false;

        cl_uint uM = static_cast<cl_uint>(M), uN = static_cast<cl_uint>(W.N), uK = static_cast<cl_uint>(W.K), uRb = 0u;
        cl_int hb = W.has_bias ? 1 : 0;
        parent_.cl_.clSetKernelArg(kern, 0, sizeof(cl_mem), &dX);
        parent_.cl_.clSetKernelArg(kern, 1, sizeof(cl_mem), &W.dW);
        parent_.cl_.clSetKernelArg(kern, 2, sizeof(cl_mem), &W.dB);
        parent_.cl_.clSetKernelArg(kern, 3, sizeof(cl_mem), &dY);
        parent_.cl_.clSetKernelArg(kern, 4, sizeof(cl_uint), &uM);
        parent_.cl_.clSetKernelArg(kern, 5, sizeof(cl_uint), &uN);
        parent_.cl_.clSetKernelArg(kern, 6, sizeof(cl_uint), &uK);
        parent_.cl_.clSetKernelArg(kern, 7, sizeof(cl_uint), &uN);
        parent_.cl_.clSetKernelArg(kern, 8, sizeof(cl_uint), &uRb);
        parent_.cl_.clSetKernelArg(kern, 9, sizeof(cl_int), &hb);
        if (kern == parent_.k_fp8_ || kern == parent_.k_int8_) {
            float ts = W.tensor_scale;
            parent_.cl_.clSetKernelArg(kern, 10, sizeof(float), &ts);
        }
        if (is_wg_gemv) {
            std::size_t local1 = 64;
            std::size_t global1 = is_wg_gemv_q4 ? (((W.N + 3) / 4) * 64) : (W.N * 64);
            return parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, kern, 1, nullptr, &global1, &local1, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        std::size_t local[2] = {
            is_tiled_16 ? std::size_t{16} : std::min<std::size_t>(parent_.wg_x_, 16),
            is_tiled_16 ? std::size_t{16} : std::min<std::size_t>(parent_.wg_y_, M == 1 ? 1 : 16)
        };
        std::size_t global[2] = {((W.N + local[0] - 1) / local[0]) * local[0], ((M + local[1] - 1) / local[1]) * local[1]};
        return parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, kern, 2, nullptr, global, local, 0, nullptr, nullptr) == CL_SUCCESS;
    }

    bool enqueue_layers_only(std::size_t total_tok, std::size_t B, bool fuse_tail_final_norm) noexcept {
        const std::size_t L = layers_.size();
        cl_uint uM = static_cast<cl_uint>(total_tok), uD = static_cast<cl_uint>(H_), uB = static_cast<cl_uint>(B);
        cl_uint u_nh = static_cast<cl_uint>(num_heads_), u_nk = static_cast<cl_uint>(num_kv_heads_);
        cl_uint u_hd = static_cast<cl_uint>(head_dim_), u_rd = static_cast<cl_uint>(rotary_dim_);
        cl_uint u_ms = static_cast<cl_uint>(max_seq_), u_nl = static_cast<cl_uint>(L);
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        auto launch_rmsnorm = [&](cl_mem x, cl_mem g, cl_mem y, cl_uint rows, float eps, int zc) -> bool {
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 0, sizeof(cl_mem), &x);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 1, sizeof(cl_mem), &g);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 2, sizeof(cl_mem), &y);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 3, sizeof(cl_uint), &rows);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 4, sizeof(cl_uint), &uD);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 5, sizeof(float), &eps);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 6, sizeof(cl_int), &zc);
            std::size_t l = 64, gl = static_cast<std::size_t>(rows) * 64;
            return parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_rmsnorm_, 1, nullptr, &gl, &l, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        auto launch_fused_rn = [&](cl_mem r, cl_mem d, cl_mem g, cl_mem y, float eps, int zc) -> bool {
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 0, sizeof(cl_mem), &r);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 1, sizeof(cl_mem), &d);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 2, sizeof(cl_mem), &g);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 3, sizeof(cl_mem), &y);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 4, sizeof(cl_uint), &uM);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 5, sizeof(cl_uint), &uD);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 6, sizeof(float), &eps);
            parent_.cl_.clSetKernelArg(parent_.k_fused_res_norm_, 7, sizeof(cl_int), &zc);
            std::size_t l = 64, gl = total_tok * 64;
            return parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_fused_res_norm_, 1, nullptr, &gl, &l, 0, nullptr, nullptr) == CL_SUCCESS;
        };

        if (!launch_rmsnorm(d_hidden_, layers_[0].d_in_norm, d_normed_, uM, layers_[0].norm_eps, layers_[0].zero_centered)) return false;

        for (std::size_t l = 0; l < L; ++l) {
            const auto& lay = layers_[l];
            if (!enqueue_linear(d_normed_, lay.wq, d_q_, total_tok) ||
                !enqueue_linear(d_normed_, lay.wk, d_k_, total_tok) ||
                !enqueue_linear(d_normed_, lay.wv, d_v_, total_tok)) return false;

            cl_uint u_li = static_cast<cl_uint>(l);
            float eps = lay.norm_eps; int zc = lay.zero_centered, hqn = lay.has_qn, hkn = lay.has_kn;
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 0, sizeof(cl_mem), &d_q_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 1, sizeof(cl_mem), &d_k_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 2, sizeof(cl_mem), &d_v_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 3, sizeof(cl_mem), &d_kv_k_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 4, sizeof(cl_mem), &d_kv_v_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 5, sizeof(cl_mem), &lay.d_q_norm);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 6, sizeof(cl_mem), &lay.d_k_norm);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 7, sizeof(cl_mem), &d_cos_tbl_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 8, sizeof(cl_mem), &d_sin_tbl_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 9, sizeof(cl_mem), &d_pos_arr_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 10, sizeof(cl_mem), &d_seq_offs_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 11, sizeof(cl_mem), &d_seq_lens_);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 12, sizeof(cl_uint), &uB);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 13, sizeof(cl_uint), &uM);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 14, sizeof(cl_uint), &u_nh);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 15, sizeof(cl_uint), &u_nk);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 16, sizeof(cl_uint), &u_hd);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 17, sizeof(cl_uint), &u_rd);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 18, sizeof(cl_uint), &u_ms);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 19, sizeof(cl_uint), &u_li);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 20, sizeof(cl_uint), &u_nl);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 21, sizeof(float), &eps);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 22, sizeof(cl_int), &zc);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 23, sizeof(cl_int), &hqn);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 24, sizeof(cl_int), &hkn);
            parent_.cl_.clSetKernelArg(parent_.k_rope_kv_, 25, sizeof(cl_int), &rope_interleaved_);
            std::size_t rl[2] = {64, 1}, rg[2] = {num_heads_ * 64, total_tok};
            if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_rope_kv_, 2, nullptr, rg, rl, 0, nullptr, nullptr) != CL_SUCCESS) return false;

            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 0, sizeof(cl_mem), &d_q_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 1, sizeof(cl_mem), &d_kv_k_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 2, sizeof(cl_mem), &d_kv_v_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 3, sizeof(cl_mem), &d_attn_out_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 4, sizeof(cl_mem), &d_pos_arr_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 5, sizeof(cl_mem), &d_seq_offs_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 6, sizeof(cl_mem), &d_seq_lens_);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 7, sizeof(cl_uint), &uB);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 8, sizeof(cl_uint), &uM);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 9, sizeof(cl_uint), &u_nh);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 10, sizeof(cl_uint), &u_nk);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 11, sizeof(cl_uint), &u_hd);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 12, sizeof(cl_uint), &u_ms);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 13, sizeof(cl_uint), &u_li);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 14, sizeof(cl_uint), &u_nl);
            parent_.cl_.clSetKernelArg(parent_.k_flash_gqa_res_, 15, sizeof(float), &attn_scale);
            if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_flash_gqa_res_, 2, nullptr, rg, rl, 0, nullptr, nullptr) != CL_SUCCESS) return false;

            if (!enqueue_linear(d_attn_out_, lay.wo, d_delta_, total_tok)) return false;
            if (!launch_fused_rn(d_hidden_, d_delta_, lay.d_post_norm, d_normed_, eps, zc)) return false;
            if (!enqueue_linear(d_normed_, lay.w_gate, d_gate_, total_tok) ||
                !enqueue_linear(d_normed_, lay.w_up,   d_up_,   total_tok)) return false;

            cl_uint sw_n = static_cast<cl_uint>(total_tok * I_);
            parent_.cl_.clSetKernelArg(parent_.k_swiglu_, 0, sizeof(cl_mem), &d_gate_);
            parent_.cl_.clSetKernelArg(parent_.k_swiglu_, 1, sizeof(cl_mem), &d_up_);
            parent_.cl_.clSetKernelArg(parent_.k_swiglu_, 2, sizeof(cl_uint), &sw_n);
            std::size_t sl1 = 64, sg1 = ((sw_n + 63u) / 64u) * 64u;
            if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_swiglu_, 1, nullptr, &sg1, &sl1, 0, nullptr, nullptr) != CL_SUCCESS) return false;

            if (!enqueue_linear(d_gate_, lay.w_down, d_delta_, total_tok)) return false;
            if (l + 1 < L) {
                if (!launch_fused_rn(d_hidden_, d_delta_, layers_[l + 1].d_in_norm, d_normed_,
                                     layers_[l + 1].norm_eps, layers_[l + 1].zero_centered)) return false;
            } else if (fuse_tail_final_norm && total_tok == B) {
                if (!launch_fused_rn(d_hidden_, d_delta_, d_final_norm_, d_normed_,
                                     final_norm_eps_, final_norm_zero_centered_)) return false;
            } else {
                cl_uint res_n = static_cast<cl_uint>(total_tok * H_);
                parent_.cl_.clSetKernelArg(parent_.k_res_add_, 0, sizeof(cl_mem), &d_hidden_);
                parent_.cl_.clSetKernelArg(parent_.k_res_add_, 1, sizeof(cl_mem), &d_delta_);
                parent_.cl_.clSetKernelArg(parent_.k_res_add_, 2, sizeof(cl_uint), &res_n);
                std::size_t rl1 = 64, rg1 = ((res_n + 63u) / 64u) * 64u;
                if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_res_add_, 1, nullptr, &rg1, &rl1, 0, nullptr, nullptr) != CL_SUCCESS) return false;
            }
        }
        return true;
    }

    bool enqueue_layers_and_final_norm(std::size_t total_tok, std::size_t B, bool all_positions) noexcept {
        if (all_positions) {
            if (!enqueue_layers_only(total_tok, B, false)) return false;
            cl_uint uM = static_cast<cl_uint>(total_tok), uD = static_cast<cl_uint>(H_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 0, sizeof(cl_mem), &d_hidden_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 1, sizeof(cl_mem), &d_final_norm_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 2, sizeof(cl_mem), &d_normed_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 3, sizeof(cl_uint), &uM);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 4, sizeof(cl_uint), &uD);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 5, sizeof(float), &final_norm_eps_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 6, sizeof(cl_int), &final_norm_zero_centered_);
            std::size_t l = 64, gl = total_tok * 64;
            return parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_rmsnorm_, 1, nullptr, &gl, &l, 0, nullptr, nullptr) == CL_SUCCESS;
        }
        const bool fused_tail = (total_tok == B);
        if (!enqueue_layers_only(total_tok, B, fused_tail)) return false;
        if (!fused_tail) {
            cl_uint uB = static_cast<cl_uint>(B), uH = static_cast<cl_uint>(H_);
            parent_.cl_.clSetKernelArg(parent_.k_gather_last_, 0, sizeof(cl_mem), &d_hidden_);
            parent_.cl_.clSetKernelArg(parent_.k_gather_last_, 1, sizeof(cl_mem), &d_delta_);
            parent_.cl_.clSetKernelArg(parent_.k_gather_last_, 2, sizeof(cl_mem), &d_last_idx_);
            parent_.cl_.clSetKernelArg(parent_.k_gather_last_, 3, sizeof(cl_uint), &uB);
            parent_.cl_.clSetKernelArg(parent_.k_gather_last_, 4, sizeof(cl_uint), &uH);
            std::size_t gl_l[2] = {64, 1}, gl_g[2] = {((H_ + 63) / 64) * 64, B};
            if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_gather_last_, 2, nullptr, gl_g, gl_l, 0, nullptr, nullptr) != CL_SUCCESS) return false;
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 0, sizeof(cl_mem), &d_delta_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 1, sizeof(cl_mem), &d_final_norm_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 2, sizeof(cl_mem), &d_normed_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 3, sizeof(cl_uint), &uB);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 4, sizeof(cl_uint), &uH);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 5, sizeof(float), &final_norm_eps_);
            parent_.cl_.clSetKernelArg(parent_.k_rmsnorm_, 6, sizeof(cl_int), &final_norm_zero_centered_);
            std::size_t nl = 64, ng = B * 64;
            if (parent_.cl_.clEnqueueNDRangeKernel(parent_.queue_, parent_.k_rmsnorm_, 1, nullptr, &ng, &nl, 0, nullptr, nullptr) != CL_SUCCESS) return false;
        }
        return true;
    }

    void count_forward_ops(std::size_t n_tok, bool include_lm_head,
                           std::uint64_t& out_ops, std::uint64_t& out_rows) const noexcept {
        std::uint64_t L = static_cast<std::uint64_t>(layers_.size());
        out_ops  = L * 7ull * static_cast<std::uint64_t>(n_tok);
        out_rows = L * (q_dim_ + 2ull * kv_dim_ + H_ + 2ull * I_ + H_) * static_cast<std::uint64_t>(n_tok);
        if (include_lm_head && has_lm_head_) {
            out_ops  += static_cast<std::uint64_t>(n_tok);
            out_rows += static_cast<std::uint64_t>(V_) * static_cast<std::uint64_t>(n_tok);
        }
    }

    void destroy_locked() noexcept {
        for (cl_mem m : allocated_) if (m) parent_.cl_.clReleaseMemObject(m);
        allocated_.clear();
        auto rel = [&](cl_mem& m) { if (m) { parent_.cl_.clReleaseMemObject(m); m = nullptr; } };
        rel(d_dummy_); rel(d_kv_k_); rel(d_kv_v_);
        rel(d_pos_arr_); rel(d_seq_offs_); rel(d_seq_lens_); rel(d_last_idx_);
        rel(d_logits_); rel(d_logits_f32_); rel(d_argmax_vals_); rel(d_argmax_ids_); rel(d_argmax_out_);
        rel(d_hidden_); rel(d_normed_); rel(d_delta_);
        rel(d_q_); rel(d_k_); rel(d_v_); rel(d_attn_out_); rel(d_gate_); rel(d_up_);
        tok_cap_ = 0; meta_batch_cap_ = 0;
    }

    void destroy_all() noexcept {
        if (!parent_.is_available()) return;
        std::lock_guard<std::mutex> lk(parent_.mu_);
        destroy_locked();
    }

    OpenCLBackend& parent_;
    std::size_t H_ = 0, I_ = 0, V_ = 0, num_heads_ = 0, num_kv_heads_ = 0, head_dim_ = 0, rotary_dim_ = 0;
    std::size_t max_seq_ = 0, max_batch_ = 1, q_dim_ = 0, kv_dim_ = 0;
    bool has_lm_head_ = false;
    int  rope_interleaved_ = 0;
    float final_norm_eps_ = 1e-6f;
    int final_norm_zero_centered_ = 0;
    std::vector<OpenCLResidentLayer> layers_;
    OpenCLDeviceWeight lm_head_;
    cl_mem d_cos_tbl_ = nullptr, d_sin_tbl_ = nullptr, d_final_norm_ = nullptr, d_dummy_ = nullptr;
    std::vector<cl_mem> allocated_;
    cl_mem d_kv_k_ = nullptr, d_kv_v_ = nullptr;
    cl_mem d_pos_arr_ = nullptr, d_seq_offs_ = nullptr, d_seq_lens_ = nullptr, d_last_idx_ = nullptr;
    cl_mem d_logits_ = nullptr, d_logits_f32_ = nullptr, d_argmax_vals_ = nullptr, d_argmax_ids_ = nullptr, d_argmax_out_ = nullptr;
    cl_mem d_hidden_ = nullptr, d_normed_ = nullptr, d_delta_ = nullptr;
    cl_mem d_q_ = nullptr, d_k_ = nullptr, d_v_ = nullptr, d_attn_out_ = nullptr, d_gate_ = nullptr, d_up_ = nullptr;
    std::size_t tok_cap_ = 0, meta_batch_cap_ = 0;
    std::vector<cl_uint> h_pos_tmp_, h_offs_tmp_, h_lens_tmp_, h_last_tmp_;
};

inline Result<std::unique_ptr<IResidentTransformer>> OpenCLBackend::create_resident_transformer(const ResidentModelDesc& desc) {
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
    auto eng = std::make_unique<OpenCLResidentTransformer>(*this);
    auto st  = eng->init(desc);
    if (!st) return std::unexpected(st.error());
    return eng;
}

} // namespace

std::unique_ptr<IComputeBackend> create_opencl_backend() {
    return std::make_unique<OpenCLBackend>();
}

} // namespace drex::hal

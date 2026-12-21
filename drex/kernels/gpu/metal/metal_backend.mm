// ============================================================================
// DREX v4.0 Apple Silicon Metal Compute Backend (macOS / iOS)
// Full Zero-Copy UMA via MTLResourceStorageModeShared + embedded MSL kernels:
//   - drex_nop        : launch latency calibration
//   - drex_bw_stream  : unified memory bandwidth sweep
//   - drex_gemm_bf16  : BF16 GEMM/GEMV with FP32 accumulation + RNE BF16 store
//   - drex_gemm_q8_0  : direct GGUF Q8_0 (34B / 32 weights) on-the-fly dequant
//   - drex_gemm_q4_0  : direct GGUF Q4_0 (18B / 32 weights) on-the-fly dequant
// Compiled automatically on Apple targets (`if(APPLE)` in CMakeLists.txt).
// ============================================================================
#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"

#if defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace drex::hal {
namespace {

static NSString* const kMetalKernelsSrc = @R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float fp16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

struct LinearPC {
    uint M;
    uint N_slice;
    uint K;
    uint N_total;
    uint row_begin;
    int  has_bias;
    float tensor_scale;
};

kernel void drex_nop(device uchar* dummy [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0 && dummy) dummy[0] = 1;
}

kernel void drex_bw_stream(
    device const float4* src [[buffer(0)]],
    device float4*       dst [[buffer(1)]],
    constant uint&       n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) dst[gid] = src[gid];
}

kernel void drex_gemm_bf16(
    device const ushort* X [[buffer(0)]],
    device const ushort* W [[buffer(1)]],
    device const float*  B [[buffer(2)]],
    device ushort*       Y [[buffer(3)]],
    constant LinearPC&   pc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    device const ushort* xr = X + ulong(m) * pc.K;
    device const ushort* wr = W + ulong(n) * pc.K;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    uint k = 0;
    for (; k + 3 < pc.K; k += 4) {
        acc = fma(bf16_to_f32(xr[k + 0]), bf16_to_f32(wr[k + 0]), acc);
        acc = fma(bf16_to_f32(xr[k + 1]), bf16_to_f32(wr[k + 1]), acc);
        acc = fma(bf16_to_f32(xr[k + 2]), bf16_to_f32(wr[k + 2]), acc);
        acc = fma(bf16_to_f32(xr[k + 3]), bf16_to_f32(wr[k + 3]), acc);
    }
    for (; k < pc.K; ++k) {
        acc = fma(bf16_to_f32(xr[k]), bf16_to_f32(wr[k]), acc);
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_q8_0(
    device const ushort* X    [[buffer(0)]],
    device const uchar*  W_q8 [[buffer(1)]],
    device const float*  B    [[buffer(2)]],
    device ushort*       Y    [[buffer(3)]],
    constant LinearPC&   pc   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = (pc.K + 31u) / 32u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q8 + ulong(n) * nb * 34ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 34ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float scale = fp16_bits_to_f32(d_bits);
        device const char* qs = reinterpret_cast<device const char*>(blk + 2);
        uint base = b * 32u;
        uint lim = min(32u, pc.K - base);
        float sub = 0.0f;
        for (uint j = 0; j < lim; ++j) {
            sub = fma(bf16_to_f32(xr[base + j]), float(qs[j]), sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_q4_0(
    device const ushort* X    [[buffer(0)]],
    device const uchar*  W_q4 [[buffer(1)]],
    device const float*  B    [[buffer(2)]],
    device ushort*       Y    [[buffer(3)]],
    constant LinearPC&   pc   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = (pc.K + 31u) / 32u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q4 + ulong(n) * nb * 18ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 18ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float scale = fp16_bits_to_f32(d_bits);
        device const uchar* qs = blk + 2;
        uint base = b * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar bv = qs[j];
            int q0 = int(bv & 0x0Fu) - 8;
            int q1 = int(bv >> 4) - 8;
            if (base + j < pc.K)       sub = fma(bf16_to_f32(xr[base + j]), float(q0), sub);
            if (base + j + 16u < pc.K) sub = fma(bf16_to_f32(xr[base + j + 16u]), float(q1), sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

struct FlashPC {
    uint seq_q;
    uint past_len;
    uint max_seq;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
};

kernel void drex_flash_gqa_bf16(
    device const ushort* Q       [[buffer(0)]],
    device const ushort* K_cache [[buffer(1)]],
    device const ushort* V_cache [[buffer(2)]],
    device ushort*       Out     [[buffer(3)]],
    constant FlashPC&    pc      [[buffer(4)]],
    uint wi  [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
    if (wi >= pc.num_heads * pc.seq_q) return;
    uint h      = wi / pc.seq_q;
    uint qi     = wi % pc.seq_q;
    uint kvh    = h / (pc.num_heads / pc.num_kv_heads);
    uint kv_len = pc.past_len + qi + 1u;

    ulong q_off  = ulong(qi * pc.num_heads + h) * ulong(pc.head_dim);
    ulong kv_off = ulong(kvh) * ulong(pc.max_seq) * ulong(pc.head_dim);

    float q_reg[4], acc_reg[4];
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        q_reg[r] = (d < pc.head_dim) ? bf16_to_f32(Q[q_off + d]) : 0.0f;
        acc_reg[r] = 0.0f;
    }

    threadgroup float smem[64];
    threadgroup float tile_scores[32];
    threadgroup float tile_meta[4];
    if (lid == 0u) { tile_meta[0] = -3.402823466e+38f; tile_meta[1] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < kv_len; t0 += 32u) {
        uint tile_len = min(32u, kv_len - t0);
        for (uint j = 0u; j < tile_len; ++j) {
            ulong k_row = kv_off + ulong(t0 + j) * ulong(pc.head_dim);
            float psum = 0.0f;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < pc.head_dim) psum = fma(q_reg[r], bf16_to_f32(K_cache[k_row + d]), psum);
            }
            smem[lid] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) smem[lid] += smem[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) tile_scores[j] = smem[0] * pc.scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            float m_tile = -3.402823466e+38f;
            for (uint j = 0u; j < tile_len; ++j) m_tile = max(m_tile, tile_scores[j]);
            float m_old = tile_meta[0], l_old = tile_meta[1];
            float m_new = max(m_old, m_tile);
            float rescale = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
            float l_new = l_old * rescale;
            for (uint j = 0u; j < tile_len; ++j) {
                float p = exp(tile_scores[j] - m_new);
                tile_scores[j] = p;
                l_new += p;
            }
            tile_meta[0] = m_new; tile_meta[1] = l_new; tile_meta[2] = rescale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rescale = tile_meta[2];
        for (uint r = 0u; r < 4u; ++r) acc_reg[r] *= rescale;
        for (uint j = 0u; j < tile_len; ++j) {
            float prob = tile_scores[j];
            ulong v_row = kv_off + ulong(t0 + j) * ulong(pc.head_dim);
            for (uint r = 0u; r < 4u; ++r) {
                uint d = lid + r * 64u;
                if (d < pc.head_dim) acc_reg[r] = fma(prob, bf16_to_f32(V_cache[v_row + d]), acc_reg[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (tile_meta[1] > 0.0f) ? (1.0f / tile_meta[1]) : 0.0f;
    for (uint r = 0u; r < 4u; ++r) {
        uint d = lid + r * 64u;
        if (d < pc.head_dim) Out[q_off + d] = f32_to_bf16(acc_reg[r] * inv_l);
    }
}
)MSL";

static NSString* const kMetalKernelsSrcExtra = @R"MSL(
inline float metal_fp8_e4m3_to_f32(uchar b) {
    uint sign = (b & 0x80u) ? 1u : 0u;
    int exp  = int((b >> 3) & 0x0Fu);
    int mant = int(b & 0x07u);
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0)
        ? ldexp(float(mant) * 0.125f, -6)
        : ldexp(1.0f + float(mant) * 0.125f, exp - 7);
    return sign ? -v : v;
}

inline void metal_q4k_scale_min(int j, device const uchar* sc, thread float& d_out, thread float& m_out) {
    if (j < 4) {
        d_out = float(sc[j] & 63u);
        m_out = float(sc[j + 4] & 63u);
    } else {
        d_out = float((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m_out = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

kernel void drex_gemm_q5_0(
    device const ushort* X    [[buffer(0)]],
    device const uchar*  W_q5 [[buffer(1)]],
    device const float*  B    [[buffer(2)]],
    device ushort*       Y    [[buffer(3)]],
    constant LinearPC&   pc   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = (pc.K + 31u) / 32u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q5 + ulong(n) * nb * 22ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 22ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        float scale = fp16_bits_to_f32(d_bits);
        uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
        device const uchar* qs = blk + 6;
        uint base = b * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar bv = qs[j];
            uint xh0 = ((qh >> j) & 1u) << 4;
            uint xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            int q0 = int((bv & 0x0Fu) | xh0) - 16;
            int q1 = int(((bv >> 4) & 0x0Fu) | xh1) - 16;
            if (base + j < pc.K)       sub = fma(bf16_to_f32(xr[base + j]), float(q0), sub);
            if (base + j + 16u < pc.K) sub = fma(bf16_to_f32(xr[base + j + 16u]), float(q1), sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_q4_k(
    device const ushort* X     [[buffer(0)]],
    device const uchar*  W_q4k [[buffer(1)]],
    device const float*  B     [[buffer(2)]],
    device ushort*       Y     [[buffer(3)]],
    constant LinearPC&   pc    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = pc.K / 256u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q4k + ulong(n) * nb * 144ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 144ul;
        float d    = fp16_bits_to_f32(ushort(blk[0]) | (ushort(blk[1]) << 8));
        float dmin = fp16_bits_to_f32(ushort(blk[2]) | (ushort(blk[3]) << 8));
        device const uchar* sc = blk + 4;
        device const uchar* qs = blk + 16;
        uint base = b * 256u;
        for (int s = 0; s < 4; ++s) {
            float sc0, m0, sc1, m1;
            metal_q4k_scale_min(s * 2 + 0, sc, sc0, m0);
            metal_q4k_scale_min(s * 2 + 1, sc, sc1, m1);
            float d1 = d * sc0, dm1 = dmin * m0;
            float d2 = d * sc1, dm2 = dmin * m1;
            device const uchar* q = qs + s * 32;
            uint j0 = base + uint(s * 64);
            for (uint l = 0; l < 32u; ++l) {
                uchar bv = q[l];
                acc = fma(bf16_to_f32(xr[j0 + l]),        d1 * float(bv & 0x0Fu) - dm1, acc);
                acc = fma(bf16_to_f32(xr[j0 + 32u + l]),  d2 * float(bv >> 4)    - dm2, acc);
            }
        }
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_q5_k(
    device const ushort* X     [[buffer(0)]],
    device const uchar*  W_q5k [[buffer(1)]],
    device const float*  B     [[buffer(2)]],
    device ushort*       Y     [[buffer(3)]],
    constant LinearPC&   pc    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = pc.K / 256u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q5k + ulong(n) * nb * 176ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 176ul;
        float d    = fp16_bits_to_f32(ushort(blk[0]) | (ushort(blk[1]) << 8));
        float dmin = fp16_bits_to_f32(ushort(blk[2]) | (ushort(blk[3]) << 8));
        device const uchar* sc = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        uint base = b * 256u;
        uint u1 = 1u, u2 = 2u;
        for (int s = 0; s < 4; ++s) {
            float sc0, m0, sc1, m1;
            metal_q4k_scale_min(s * 2 + 0, sc, sc0, m0);
            metal_q4k_scale_min(s * 2 + 1, sc, sc1, m1);
            float d1 = d * sc0, dm1 = dmin * m0;
            float d2 = d * sc1, dm2 = dmin * m1;
            device const uchar* q = qs + s * 32;
            uint j0 = base + uint(s * 64);
            for (uint l = 0; l < 32u; ++l) {
                uchar bv = q[l];
                uchar hv = qh[l];
                uint q0 = uint(bv & 0x0Fu) | ((hv & u1) ? 16u : 0u);
                uint q1 = uint(bv >> 4)    | ((hv & u2) ? 16u : 0u);
                acc = fma(bf16_to_f32(xr[j0 + l]),       d1 * float(q0) - dm1, acc);
                acc = fma(bf16_to_f32(xr[j0 + 32u + l]), d2 * float(q1) - dm2, acc);
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_q6_k(
    device const ushort* X     [[buffer(0)]],
    device const uchar*  W_q6k [[buffer(1)]],
    device const float*  B     [[buffer(2)]],
    device ushort*       Y     [[buffer(3)]],
    constant LinearPC&   pc    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    uint nb = pc.K / 256u;
    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_q6k + ulong(n) * nb * 210ul;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;

    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = wr + ulong(b) * 210ul;
        device const uchar* ql  = blk;
        device const uchar* qh  = blk + 128;
        device const char*  sc  = reinterpret_cast<device const char*>(blk + 192);
        float d = fp16_bits_to_f32(ushort(blk[208]) | (ushort(blk[209]) << 8));
        uint base = b * 256u;
        for (int h = 0; h < 2; ++h) {
            device const uchar* ql_p = ql + h * 64;
            device const uchar* qh_p = qh + h * 32;
            device const char*  sc_p = sc + h * 8;
            uint yb = base + uint(h * 128);
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                uchar hv = qh_p[l];
                int q1 = int((ql_p[l]      & 0x0Fu) | ((hv & 0x03u) << 4)) - 32;
                int q2 = int((ql_p[l + 32] & 0x0Fu) | (((hv >> 2) & 0x03u) << 4)) - 32;
                int q3 = int((ql_p[l]      >> 4)    | (((hv >> 4) & 0x03u) << 4)) - 32;
                int q4 = int((ql_p[l + 32] >> 4)    | (((hv >> 6) & 0x03u) << 4)) - 32;
                acc = fma(bf16_to_f32(xr[yb + uint(l) + 0u]),  d * float(sc_p[is + 0]) * float(q1), acc);
                acc = fma(bf16_to_f32(xr[yb + uint(l) + 32u]), d * float(sc_p[is + 2]) * float(q2), acc);
                acc = fma(bf16_to_f32(xr[yb + uint(l) + 64u]), d * float(sc_p[is + 4]) * float(q3), acc);
                acc = fma(bf16_to_f32(xr[yb + uint(l) + 96u]), d * float(sc_p[is + 6]) * float(q4), acc);
            }
        }
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_f16(
    device const ushort* X     [[buffer(0)]],
    device const ushort* W_f16 [[buffer(1)]],
    device const float*  B     [[buffer(2)]],
    device ushort*       Y     [[buffer(3)]],
    constant LinearPC&   pc    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    device const ushort* xr = X + ulong(m) * pc.K;
    device const ushort* wr = W_f16 + ulong(n) * pc.K;
    float acc = pc.has_bias ? B[pc.row_begin + n] : 0.0f;
    for (uint k = 0; k < pc.K; ++k) {
        acc = fma(bf16_to_f32(xr[k]), fp16_bits_to_f32(wr[k]), acc);
    }
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(acc);
}

kernel void drex_gemm_fp8_e4m3(
    device const ushort* X     [[buffer(0)]],
    device const uchar*  W_fp8 [[buffer(1)]],
    device const float*  B     [[buffer(2)]],
    device ushort*       Y     [[buffer(3)]],
    constant LinearPC&   pc    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    device const ushort* xr = X + ulong(m) * pc.K;
    device const uchar*  wr = W_fp8 + ulong(n) * pc.K;
    float acc = 0.0f;
    for (uint k = 0; k < pc.K; ++k) {
        acc = fma(bf16_to_f32(xr[k]), metal_fp8_e4m3_to_f32(wr[k]), acc);
    }
    float res = acc * pc.tensor_scale + (pc.has_bias ? B[pc.row_begin + n] : 0.0f);
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(res);
}

kernel void drex_gemm_int8_scaled(
    device const ushort* X    [[buffer(0)]],
    device const char*   W_i8 [[buffer(1)]],
    device const float*  B    [[buffer(2)]],
    device ushort*       Y    [[buffer(3)]],
    constant LinearPC&   pc   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= pc.N_slice || m >= pc.M) return;

    device const ushort* xr = X + ulong(m) * pc.K;
    device const char*   wr = W_i8 + ulong(n) * pc.K;
    float acc = 0.0f;
    for (uint k = 0; k < pc.K; ++k) {
        acc = fma(bf16_to_f32(xr[k]), float(wr[k]), acc);
    }
    float res = acc * pc.tensor_scale + (pc.has_bias ? B[pc.row_begin + n] : 0.0f);
    Y[ulong(m) * pc.N_total + (pc.row_begin + n)] = f32_to_bf16(res);
}
)MSL";

struct MetalResNormPC {
    std::uint32_t M;
    std::uint32_t D;
    float         eps;
    std::int32_t  zero_centered;
};

struct MetalResRopePC {
    std::uint32_t B;
    std::uint32_t total_tok;
    std::uint32_t nh;
    std::uint32_t nkv;
    std::uint32_t hd;
    std::uint32_t rd;
    std::uint32_t max_seq;
    std::uint32_t layer_idx;
    std::uint32_t num_layers;
    float         eps;
    std::int32_t  zero_centered;
    std::int32_t  has_qn;
    std::int32_t  has_kn;
    std::int32_t  rope_interleaved;
};

struct MetalResFlashPC {
    std::uint32_t B;
    std::uint32_t total_tok;
    std::uint32_t nh;
    std::uint32_t nkv;
    std::uint32_t hd;
    std::uint32_t max_seq;
    std::uint32_t layer_idx;
    std::uint32_t num_layers;
    float         scale;
};

static NSString* const kMetalResidentKernelsSrc = @R"MSL(
struct ResNormPC { uint M; uint D; float eps; int zc; };
struct ResRopePC {
    uint B; uint total_tok; uint nh; uint nkv; uint hd; uint rd;
    uint max_seq; uint layer_idx; uint num_layers; float eps; int zc; int has_qn; int has_kn; int rope_interleaved;
};
struct ResFlashPC {
    uint B; uint total_tok; uint nh; uint nkv; uint hd;
    uint max_seq; uint layer_idx; uint num_layers; float scale;
};

kernel void drex_res_rmsnorm(
    device const ushort* X [[buffer(0)]], device const ushort* G [[buffer(1)]],
    device ushort* Out [[buffer(2)]], constant ResNormPC& pc [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[256];
    if (gid >= pc.M) return;
    ulong row = ulong(gid) * pc.D;
    float ss = 0.0f;
    for (uint d = tid; d < pc.D; d += 256u) {
        float v = bf16_to_f32(X[row + d]); ss = fma(v, v, ss);
    }
    sm[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sm[tid] += sm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sm[0] / float(pc.D) + pc.eps);
    for (uint d = tid; d < pc.D; d += 256u) {
        float g = bf16_to_f32(G[d]);
        float sc = (pc.zc != 0) ? (1.0f + g) : g;
        Out[row + d] = f32_to_bf16(bf16_to_f32(X[row + d]) * inv * sc);
    }
}

kernel void drex_res_fused_res_norm(
    device ushort* Res [[buffer(0)]], device const ushort* Delta [[buffer(1)]],
    device const ushort* G [[buffer(2)]], device ushort* Out [[buffer(3)]],
    constant ResNormPC& pc [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[256];
    if (gid >= pc.M) return;
    ulong row = ulong(gid) * pc.D;
    float ss = 0.0f;
    for (uint d = tid; d < pc.D; d += 256u) {
        ushort rb = f32_to_bf16(bf16_to_f32(Res[row + d]) + bf16_to_f32(Delta[row + d]));
        Res[row + d] = rb;
        float x = bf16_to_f32(rb); ss = fma(x, x, ss);
    }
    sm[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sm[tid] += sm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sm[0] / float(pc.D) + pc.eps);
    for (uint d = tid; d < pc.D; d += 256u) {
        float g = bf16_to_f32(G[d]);
        float sc = (pc.zc != 0) ? (1.0f + g) : g;
        Out[row + d] = f32_to_bf16(bf16_to_f32(Res[row + d]) * inv * sc);
    }
}

kernel void drex_res_add_bf16(
    device ushort* Dst [[buffer(0)]], device const ushort* Src [[buffer(1)]],
    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < n) Dst[i] = f32_to_bf16(bf16_to_f32(Dst[i]) + bf16_to_f32(Src[i]));
}

kernel void drex_res_swiglu_bf16(
    device ushort* Gate [[buffer(0)]], device const ushort* Up [[buffer(1)]],
    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < n) {
        float g = bf16_to_f32(Gate[i]);
        float u = bf16_to_f32(Up[i]);
        float sg = (g < -80.0f) ? 0.0f : (g / (1.0f + exp(-g)));
        Gate[i] = f32_to_bf16(sg * u);
    }
}

kernel void drex_res_gather_rows(
    device const ushort* Src [[buffer(0)]], device const uint* Idx [[buffer(1)]],
    device ushort* Dst [[buffer(2)]], constant uint2& bh [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.y < bh.x && gid.x < bh.y) {
        uint row = Idx[gid.y];
        Dst[ulong(gid.y) * bh.y + gid.x] = Src[ulong(row) * bh.y + gid.x];
    }
}

kernel void drex_res_bf16_to_f32(
    device const ushort* Src [[buffer(0)]], device float* Dst [[buffer(1)]],
    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < n) Dst[i] = bf16_to_f32(Src[i]);
}

kernel void drex_res_rope_kv(
    device ushort* Q [[buffer(0)]], device ushort* K [[buffer(1)]], device const ushort* V [[buffer(2)]],
    device ushort* K_cache [[buffer(3)]], device ushort* V_cache [[buffer(4)]],
    device const ushort* qk_norm [[buffer(5)]], device const float* rope_tbl [[buffer(6)]],
    device const uint* meta [[buffer(7)]], constant ResRopePC& pc [[buffer(8)]],
    uint2 wg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[64];
    uint h = wg.x, gt = wg.y;
    if (h >= pc.nh || gt >= pc.total_tok) return;

    uint b = 0u, pos = 0u;
    if (pc.B == 1u) { b = 0u; pos = meta[0] + gt; }
    else {
        for (uint bi = 0u; bi < pc.B; ++bi) {
            uint off = meta[pc.B + bi], sl = meta[2u * pc.B + bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = meta[bi] + (gt - off); break; }
        }
    }
    if (pos >= pc.max_seq) pos = pc.max_seq - 1u;

    uint half_rd = pc.rd >> 1u;
    ulong tbl_len = ulong(pc.max_seq) * half_rd;
    ulong q_off   = (ulong(gt) * pc.nh + h) * pc.hd;
    ulong cs_off  = ulong(pos) * half_rd;
    ulong sn_off  = tbl_len + cs_off;

    if (pc.has_qn != 0) {
        float ss = 0.0f;
        for (uint d = tid; d < pc.hd; d += 64u) { float v = bf16_to_f32(Q[q_off + d]); ss = fma(v, v, ss); }
        sm[tid] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 32u; s > 0u; s >>= 1u) { if (tid < s) sm[tid] += sm[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        float inv = rsqrt(sm[0] / float(pc.hd) + pc.eps);
        for (uint d = tid; d < pc.hd; d += 64u) {
            float g = bf16_to_f32(qk_norm[d]);
            float sc = (pc.zc != 0) ? (1.0f + g) : g;
            Q[q_off + d] = f32_to_bf16(bf16_to_f32(Q[q_off + d]) * inv * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (pc.rope_interleaved != 0) {
        for (uint i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + 2u * i]), x1 = bf16_to_f32(Q[q_off + 2u * i + 1u]);
            float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
            Q[q_off + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (uint i = tid; i < half_rd; i += 64u) {
            float x0 = bf16_to_f32(Q[q_off + i]), x1 = bf16_to_f32(Q[q_off + half_rd + i]);
            float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
            Q[q_off + i]           = f32_to_bf16(x0 * c - x1 * s);
            Q[q_off + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
        }
    }

    if (h < pc.nkv) {
        ulong kv_off = (ulong(gt) * pc.nkv + h) * pc.hd;
        if (pc.has_kn != 0) {
            float ss = 0.0f;
            for (uint d = tid; d < pc.hd; d += 64u) { float v = bf16_to_f32(K[kv_off + d]); ss = fma(v, v, ss); }
            sm[tid] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 32u; s > 0u; s >>= 1u) { if (tid < s) sm[tid] += sm[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            float inv = rsqrt(sm[0] / float(pc.hd) + pc.eps);
            for (uint d = tid; d < pc.hd; d += 64u) {
                float g = bf16_to_f32(qk_norm[pc.hd + d]);
                float sc = (pc.zc != 0) ? (1.0f + g) : g;
                K[kv_off + d] = f32_to_bf16(bf16_to_f32(K[kv_off + d]) * inv * sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        ulong l_str = ulong(pc.nkv) * pc.max_seq * pc.hd;
        ulong b_str = ulong(pc.num_layers) * l_str;
        ulong dst   = ulong(b) * b_str + ulong(pc.layer_idx) * l_str + (ulong(h) * pc.max_seq + pos) * pc.hd;
        if (pc.rope_interleaved != 0) {
            for (uint i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + 2u * i]), x1 = bf16_to_f32(K[kv_off + 2u * i + 1u]);
                float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
                K_cache[dst + 2u * i]      = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst + 2u * i + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (uint i = tid; i < half_rd; i += 64u) {
                float x0 = bf16_to_f32(K[kv_off + i]), x1 = bf16_to_f32(K[kv_off + half_rd + i]);
                float c = rope_tbl[cs_off + i], s = rope_tbl[sn_off + i];
                K_cache[dst + i]           = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst + half_rd + i] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (uint d = tid + pc.rd; d < pc.hd; d += 64u) K_cache[dst + d] = K[kv_off + d];
        for (uint d = tid; d < pc.hd; d += 64u)         V_cache[dst + d] = V[kv_off + d];
    }
}

kernel void drex_res_flash_gqa(
    device const ushort* Q [[buffer(0)]], device const ushort* K_cache [[buffer(1)]],
    device const ushort* V_cache [[buffer(2)]], device ushort* Out [[buffer(3)]],
    device const uint* meta [[buffer(4)]], constant ResFlashPC& pc [[buffer(5)]],
    uint2 wg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]])
{
    threadgroup float sm[64];
    threadgroup float ts[32];
    threadgroup float tm[2];
    uint h = wg.x, gt = wg.y;
    if (h >= pc.nh || gt >= pc.total_tok) return;

    uint b = 0u, past = 0u, qi = gt;
    if (pc.B == 1u) { b = 0u; past = meta[0]; qi = gt; }
    else {
        for (uint bi = 0u; bi < pc.B; ++bi) {
            uint off = meta[pc.B + bi], sl = meta[2u * pc.B + bi];
            if (gt >= off && gt < off + sl) { b = bi; past = meta[bi]; qi = gt - off; break; }
        }
    }
    uint kvh = h / (pc.nh / pc.nkv);
    uint kv_len = min(pc.max_seq, past + qi + 1u);

    ulong q_off = (ulong(gt) * pc.nh + h) * pc.hd;
    ulong l_str = ulong(pc.nkv) * pc.max_seq * pc.hd;
    ulong b_str = ulong(pc.num_layers) * l_str;
    ulong kv_p  = ulong(b) * b_str + ulong(pc.layer_idx) * l_str + ulong(kvh) * pc.max_seq * pc.hd;

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ar[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint r = 0u; r < 4u; ++r) { uint d = lid + r * 64u; if (d < pc.hd) qr[r] = bf16_to_f32(Q[q_off + d]); }
    if (lid == 0u) { tm[0] = -3.402823466e+38f; tm[1] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < kv_len; t0 += 32u) {
        uint tlen = min(32u, kv_len - t0);
        for (uint j = 0u; j < tlen; ++j) {
            ulong krow = kv_p + ulong(t0 + j) * pc.hd;
            float psum = 0.0f;
            for (uint r = 0u; r < 4u; ++r) { uint d = lid + r * 64u; if (d < pc.hd) psum = fma(qr[r], bf16_to_f32(K_cache[krow + d]), psum); }
            sm[lid] = psum; threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 32u; s > 0u; s >>= 1u) { if (lid < s) sm[lid] += sm[lid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
            if (lid == 0u) ts[j] = sm[0] * pc.scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            float mt = -3.402823466e+38f;
            for (uint j = 0u; j < tlen; ++j) mt = max(mt, ts[j]);
            float mo = tm[0], lo = tm[1], mn = max(mo, mt);
            float rsc = (lo > 0.0f) ? exp(mo - mn) : 0.0f;
            float lp = 0.0f;
            for (uint j = 0u; j < tlen; ++j) { float p = exp(ts[j] - mn); ts[j] = p; lp += p; }
            tm[0] = mn; tm[1] = rsc; sm[0] = lo * rsc + lp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rsc = tm[1];
        for (uint r = 0u; r < 4u; ++r) ar[r] *= rsc;
        for (uint j = 0u; j < tlen; ++j) {
            float p = ts[j]; ulong vrow = kv_p + ulong(t0 + j) * pc.hd;
            for (uint r = 0u; r < 4u; ++r) { uint d = lid + r * 64u; if (d < pc.hd) ar[r] = fma(p, bf16_to_f32(V_cache[vrow + d]), ar[r]); }
        }
        if (lid == 0u) tm[1] = sm[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (tm[1] > 0.0f) ? (1.0f / tm[1]) : 0.0f;
    for (uint r = 0u; r < 4u; ++r) { uint d = lid + r * 64u; if (d < pc.hd) Out[q_off + d] = f32_to_bf16(ar[r] * inv_l); }
}

kernel void drex_res_argmax_s1(
    device const ushort* Logits [[buffer(0)]], device float* PartVal [[buffer(1)]],
    device uint* PartIdx [[buffer(2)]], constant uint2& vn [[buffer(3)]],
    uint2 wg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sv[256]; threadgroup uint si[256];
    uint V = vn.x, nc = vn.y, cid = wg.x, b = wg.y;
    uint csz = (V + nc - 1u) / nc, st = cid * csz, en = min(V, st + csz);
    ulong base = ulong(b) * V;
    float bv = -3.402823466e+38f; uint bi = 0u;
    for (uint i = st + tid; i < en; i += 256u) {
        float v = bf16_to_f32(Logits[base + i]);
        if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { uint o = b * nc + cid; PartVal[o] = sv[0]; PartIdx[o] = si[0]; }
}

kernel void drex_res_argmax_s2(
    device const float* PartVal [[buffer(0)]], device const uint* PartIdx [[buffer(1)]],
    device uint* OutIdx [[buffer(2)]], constant uint& nc [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sv[256]; threadgroup uint si[256];
    uint base = b * nc;
    float bv = -3.402823466e+38f; uint bi = 0u;
    for (uint i = tid; i < nc; i += 256u) {
        float v = PartVal[base + i]; uint idx = PartIdx[base + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sv[tid] = bv; si[tid] = bi; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) OutIdx[b] = si[0];
}
)MSL";

struct MetalFlashPC {
    std::uint32_t seq_q;
    std::uint32_t past_len;
    std::uint32_t max_seq;
    std::uint32_t num_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    float         scale;
};

struct MetalLinearPC {
    std::uint32_t M;
    std::uint32_t N_slice;
    std::uint32_t K;
    std::uint32_t N_total;
    std::uint32_t row_begin;
    std::int32_t  has_bias;
    float         tensor_scale = 1.0f;
};

struct MetalTicketState {
    id<MTLCommandBuffer> cmd_buf = nil;
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> w_buf = nil;
    id<MTLBuffer> b_buf = nil;
    id<MTLBuffer> y_buf = nil;
    bool owns_w = false;
    bf16* dst_y = nullptr;
    std::size_t M = 0, N_total = 0, row_begin = 0, row_count = 0;
};

class MetalResidentTransformer;

class MetalBackend final : public IComputeBackend {
public:
    MetalBackend() {
        caps_.device_class       = DeviceClass::GPU;
        caps_.backend            = BackendKind::Metal;
        caps_.vendor             = "Apple";
        caps_.name               = "Apple Metal GPU (not detected)";
        caps_.is_uma             = true;
        caps_.supports_zero_copy = true;
        caps_.memory_domain      = MemoryDomain::UnifiedZeroCopy;
    }

    ~MetalBackend() override { shutdown(); }

    BackendKind            kind() const noexcept override { return BackendKind::Metal; }
    DeviceClass            device_class() const noexcept override { return DeviceClass::GPU; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return available_; }

    Status initialize() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (available_) return {};
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return fail(ErrorCode::BackendUnavailable, "No Metal GPU device found");
            queue_ = [device_ newCommandQueue];
            if (!queue_) return fail(ErrorCode::BackendUnavailable, "Metal command queue creation failed");

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = YES;
            NSString* full_src = [[kMetalKernelsSrc stringByAppendingString:kMetalKernelsSrcExtra]
                                  stringByAppendingString:kMetalResidentKernelsSrc];
            id<MTLLibrary> lib = [device_ newLibraryWithSource:full_src options:opts error:&err];
            if (!lib) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "Metal MSL compilation failed");
            }

            auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) return nil;
                NSError* pe = nil;
                return [device_ newComputePipelineStateWithFunction:fn error:&pe];
            };

            pso_nop_  = make_pso(@"drex_nop");
            pso_bw_   = make_pso(@"drex_bw_stream");
            pso_bf16_ = make_pso(@"drex_gemm_bf16");
            pso_q8_        = make_pso(@"drex_gemm_q8_0");
            pso_q4_        = make_pso(@"drex_gemm_q4_0");
            pso_q5_0_      = make_pso(@"drex_gemm_q5_0");
            pso_q4k_       = make_pso(@"drex_gemm_q4_k");
            pso_q5k_       = make_pso(@"drex_gemm_q5_k");
            pso_q6k_       = make_pso(@"drex_gemm_q6_k");
            pso_f16_       = make_pso(@"drex_gemm_f16");
            pso_fp8_       = make_pso(@"drex_gemm_fp8_e4m3");
            pso_int8_      = make_pso(@"drex_gemm_int8_scaled");
            pso_flash_gqa_ = make_pso(@"drex_flash_gqa_bf16");
            pso_res_rmsnorm_   = make_pso(@"drex_res_rmsnorm");
            pso_res_fused_norm_= make_pso(@"drex_res_fused_res_norm");
            pso_res_add_       = make_pso(@"drex_res_add_bf16");
            pso_res_swiglu_    = make_pso(@"drex_res_swiglu_bf16");
            pso_res_gather_    = make_pso(@"drex_res_gather_rows");
            pso_res_bf16_to_f32_ = make_pso(@"drex_res_bf16_to_f32");
            pso_res_rope_kv_   = make_pso(@"drex_res_rope_kv");
            pso_res_flash_gqa_ = make_pso(@"drex_res_flash_gqa");
            pso_res_argmax_s1_ = make_pso(@"drex_res_argmax_s1");
            pso_res_argmax_s2_ = make_pso(@"drex_res_argmax_s2");
            if (!pso_nop_ || !pso_bw_ || !pso_bf16_ || !pso_q8_ || !pso_q4_ ||
                !pso_q5_0_ || !pso_q4k_ || !pso_q5k_ || !pso_q6k_ ||
                !pso_f16_ || !pso_fp8_ || !pso_int8_ || !pso_flash_gqa_) {
                shutdown_locked();
                return fail(ErrorCode::InternalError, "Metal pipeline state creation failed");
            }

            caps_.name                 = [[device_ name] UTF8String];
            caps_.driver_ver           = "Metal3-UMA";
            caps_.global_mem_mb        = static_cast<std::size_t>([device_ recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL));
            caps_.local_sram_kb        = static_cast<std::size_t>([device_ maxThreadgroupMemoryLength] / 1024ULL);
            caps_.max_workgroup_size   = static_cast<std::size_t>([pso_bf16_ maxTotalThreadsPerThreadgroup]);
            caps_.warp_or_subgroup     = static_cast<std::uint32_t>([pso_bf16_ threadExecutionWidth]);
            caps_.supports_fp16        = true;
            caps_.supports_bf16        = true;
            caps_.supports_int8_dp4a   = true;
            caps_.supports_int4        = true;
            caps_.supports_subgroups   = true;
            caps_.available            = true;
            available_                 = true;
            return {};
        }
    }

    void shutdown() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        pso_nop_ = nil; pso_bw_ = nil; pso_bf16_ = nil; pso_q8_ = nil; pso_q4_ = nil;
        pso_q5_0_ = nil; pso_q4k_ = nil; pso_q5k_ = nil; pso_q6k_ = nil;
        pso_f16_ = nil; pso_fp8_ = nil; pso_int8_ = nil; pso_flash_gqa_ = nil;
        pso_res_rmsnorm_ = nil; pso_res_fused_norm_ = nil; pso_res_add_ = nil;
        pso_res_swiglu_ = nil; pso_res_gather_ = nil; pso_res_bf16_to_f32_ = nil;
        pso_res_rope_kv_ = nil; pso_res_flash_gqa_ = nil;
        pso_res_argmax_s1_ = nil; pso_res_argmax_s2_ = nil;
        queue_ = nil; device_ = nil;
        available_ = false;
        caps_.available = false;
    }

    Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
        @autoreleasepool {
            std::vector<bf16> hX(M * K, bf16::from_float(0.01f));
            std::vector<bf16> hW(N * K, bf16::from_float(0.02f));
            id<MTLBuffer> dX = [device_ newBufferWithBytes:hX.data() length:hX.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> dW = [device_ newBufferWithBytes:hW.data() length:hW.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> dB = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> dY = [device_ newBufferWithLength:M * N * 2 options:MTLResourceStorageModeShared];
            if (!dX || !dW || !dB || !dY) return fail(ErrorCode::OutOfDeviceMemory, "Metal buffer alloc failed");

            MetalLinearPC pc{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N),
                             static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(N), 0u, 0};
            auto run_once = [&]() {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bf16_];
                [enc setBuffer:dX offset:0 atIndex:0];
                [enc setBuffer:dW offset:0 atIndex:1];
                [enc setBuffer:dB offset:0 atIndex:2];
                [enc setBuffer:dY offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                MTLSize grid = MTLSizeMake(N, M, 1);
                MTLSize tg   = MTLSizeMake(std::min<std::size_t>(16, N), std::min<std::size_t>(16, M), 1);
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };

            run_once();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < std::max(1, iters); ++i) run_once();
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
            return sec > 0.0 ? (2.0 * static_cast<double>(M) * N * K / sec) / 1e9 : 0.0;
        }
    }

    Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
        @autoreleasepool {
            const std::size_t bytes = std::max<std::size_t>(32ULL * 1024 * 1024, N * K * 2);
            const std::uint32_t n4  = static_cast<std::uint32_t>(bytes / 16);
            id<MTLBuffer> dA = [device_ newBufferWithLength:static_cast<std::size_t>(n4) * 16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> dB = [device_ newBufferWithLength:static_cast<std::size_t>(n4) * 16 options:MTLResourceStorageModeShared];
            if (!dA || !dB) return fail(ErrorCode::OutOfDeviceMemory, "Metal BW buffer alloc failed");

            auto run_once = [&]() {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bw_];
                [enc setBuffer:dA offset:0 atIndex:0];
                [enc setBuffer:dB offset:0 atIndex:1];
                [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };

            run_once();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < std::max(1, iters); ++i) run_once();
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
            return sec > 0.0 ? (2.0 * static_cast<double>(n4) * 16.0 / sec) / 1e9 : 0.0;
        }
    }

    Result<AcceleratorProfile> profile_device() override {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
        AcceleratorProfile prof;
        prof.caps = caps_;
        @autoreleasepool {
            id<MTLBuffer> dum = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
            auto run_nop = [&]() {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_nop_];
                [enc setBuffer:dum offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            run_nop();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) run_nop();
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;
            prof.launch_latency_us = us * 0.7;
            prof.sync_latency_us   = us * 0.3;
        }
        auto gf = bench_compute_gflops(64, 1024, 1024, 4);
        auto bw = bench_bandwidth_gbps(4096, 4096, 4);
        prof.peak_fp32_gflops = gf ? *gf : 500.0;
        prof.peak_fp16_gflops = prof.peak_fp32_gflops * 1.8;
        prof.peak_bf16_gflops = prof.peak_fp16_gflops;
        prof.peak_int8_gops   = prof.peak_fp16_gflops * 1.5;
        prof.peak_int4_gops   = prof.peak_fp16_gflops * 1.5;
        prof.mem_bw_gbps      = bw ? *bw : 100.0;
        prof.cache_flush_us   = 1.0;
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
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
        std::size_t off = 0, len = 0;
        if (!slice_bytes(full_weight, row_begin, row_count, off, len)) {
            return fail(ErrorCode::UnsupportedDtype, "Metal shard dtype unsupported");
        }
        @autoreleasepool {
            id<MTLBuffer> buf = [device_ newBufferWithBytes:(full_weight.ptr + off)
                                                     length:len
                                                    options:MTLResourceStorageModeShared];
            if (!buf) return fail(ErrorCode::OutOfDeviceMemory, "Metal weight shard alloc failed");
            DeviceBuffer db;
            db.backend       = BackendKind::Metal;
            db.domain        = MemoryDomain::UnifiedZeroCopy;
            db.host_ptr      = [buf contents];
            db.native_handle = (__bridge_retained void*)buf;
            db.size_bytes    = len;
            return db;
        }
    }

    void free_buffer(DeviceBuffer& buf) noexcept override {
        if (buf.native_handle) {
            id<MTLBuffer> mb = (__bridge_transfer id<MTLBuffer>)buf.native_handle;
            (void)mb; // ARC releases buffer
            buf.native_handle = nullptr;
        }
        buf.host_ptr   = nullptr;
        buf.size_bytes = 0;
    }

    Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard) override
    {
        if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
        if (!desc.weight || !desc.input_x || !desc.output_y ||
            desc.M == 0 || desc.row_count == 0 || desc.K == 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid Metal LinearOpDesc");
        }
        id<MTLComputePipelineState> pso = select_linear_pso(*desc.weight, desc.K);
        if (!pso) {
            return fail(ErrorCode::UnsupportedDtype, "Metal supports BF16 / F16 / FP8 / INT8 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K shards");
        }

        @autoreleasepool {
            auto st = std::make_unique<MetalTicketState>();
            st->x_buf = [device_ newBufferWithBytes:desc.input_x
                                             length:desc.M * desc.K * sizeof(bf16)
                                            options:MTLResourceStorageModeShared];
            if (!st->x_buf) return fail(ErrorCode::OutOfDeviceMemory, "Metal X buffer alloc failed");

            if (cached_weight_shard && cached_weight_shard->native_handle) {
                st->w_buf  = (__bridge id<MTLBuffer>)cached_weight_shard->native_handle;
                st->owns_w = false;
            } else {
                std::size_t off = 0, len = 0;
                if (!slice_bytes(*desc.weight, desc.row_begin, desc.row_count, off, len)) {
                    return fail(ErrorCode::UnsupportedDtype, "Metal weight slice failed");
                }
                st->w_buf = [device_ newBufferWithBytes:(desc.weight->ptr + off)
                                                 length:len
                                                options:MTLResourceStorageModeShared];
                st->owns_w = true;
                if (!st->w_buf) return fail(ErrorCode::OutOfDeviceMemory, "Metal W buffer alloc failed");
            }

            const bool has_f32_b = (desc.bias_f32 != nullptr);
            const bool has_bf16_b = (!has_f32_b && desc.bias_bf16 != nullptr);
            const int has_bias = (has_f32_b || has_bf16_b) ? 1 : 0;
            if (has_f32_b) {
                st->b_buf = [device_ newBufferWithBytes:desc.bias_f32 length:desc.N_total * sizeof(float) options:MTLResourceStorageModeShared];
            } else if (has_bf16_b) {
                st->b_buf = [device_ newBufferWithLength:desc.N_total * sizeof(float) options:MTLResourceStorageModeShared];
                if (st->b_buf) {
                    auto* dst = static_cast<float*>([st->b_buf contents]);
                    for (std::size_t i = 0; i < desc.N_total; ++i) dst[i] = desc.bias_bf16[i].to_float();
                }
            } else {
                st->b_buf = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
            }

            st->y_buf = [device_ newBufferWithLength:desc.M * desc.N_total * sizeof(bf16)
                                             options:MTLResourceStorageModeShared];
            if (!st->b_buf || !st->y_buf) return fail(ErrorCode::OutOfDeviceMemory, "Metal Y/B buffer alloc failed");

            MetalLinearPC pc{static_cast<std::uint32_t>(desc.M),
                             static_cast<std::uint32_t>(desc.row_count),
                             static_cast<std::uint32_t>(desc.K),
                             static_cast<std::uint32_t>(desc.N_total),
                             static_cast<std::uint32_t>(desc.row_begin),
                             has_bias,
                             desc.weight->tensor_scale};

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:st->x_buf offset:0 atIndex:0];
            [enc setBuffer:st->w_buf offset:0 atIndex:1];
            [enc setBuffer:st->b_buf offset:0 atIndex:2];
            [enc setBuffer:st->y_buf offset:0 atIndex:3];
            [enc setBytes:&pc length:sizeof(pc) atIndex:4];
            MTLSize grid = MTLSizeMake(desc.row_count, desc.M, 1);
            MTLSize tg   = MTLSizeMake(std::min<std::size_t>(16, desc.row_count),
                                       std::min<std::size_t>(desc.M == 1 ? 1 : 16, desc.M), 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];

            st->cmd_buf   = cb;
            st->dst_y     = desc.output_y;
            st->M         = desc.M;
            st->N_total   = desc.N_total;
            st->row_begin = desc.row_begin;
            st->row_count = desc.row_count;

            AsyncTicket t;
            t.backend = BackendKind::Metal;
            t.handle  = st.release();
            t.pending = true;
            return t;
        }
    }

    Status wait(AsyncTicket& ticket) override {
        if (!ticket.pending || !ticket.handle) return {};
        std::unique_ptr<MetalTicketState> st(static_cast<MetalTicketState*>(ticket.handle));
        ticket.handle  = nullptr;
        ticket.pending = false;

        @autoreleasepool {
            if (st->cmd_buf) {
                [st->cmd_buf waitUntilCompleted];
                if ([st->cmd_buf status] != MTLCommandBufferStatusCompleted) {
                    return fail(ErrorCode::DeviceLost, "Metal command buffer failed");
                }
            }
            if (st->y_buf && st->dst_y) {
                const auto* src = static_cast<const bf16*>([st->y_buf contents]);
                for (std::size_t m = 0; m < st->M; ++m) {
                    std::memcpy(st->dst_y + m * st->N_total + st->row_begin,
                                src + m * st->N_total + st->row_begin,
                                st->row_count * sizeof(bf16));
                }
            }
            return {};
        }
    }

    Status execute_flash_gqa(const FlashGqaDesc& desc) override {
        if (!available_ || !pso_flash_gqa_) {
            return fail(ErrorCode::BackendUnavailable, "Metal FlashAttention-2 not initialized");
        }
        if (!desc.Q || !desc.K_cache || !desc.V_cache || !desc.Out ||
            desc.seq_q == 0 || desc.num_heads == 0 || desc.num_kv_heads == 0 ||
            desc.head_dim == 0 || desc.head_dim > 256) {
            return fail(ErrorCode::InvalidArgument, "Invalid FlashGqaDesc for Metal (head_dim <= 256)");
        }
        @autoreleasepool {
            const std::size_t q_bytes  = desc.seq_q * desc.num_heads * desc.head_dim * sizeof(bf16);
            const std::size_t kv_bytes = desc.num_kv_heads * desc.max_seq * desc.head_dim * sizeof(bf16);
            id<MTLBuffer> dQ = [device_ newBufferWithBytes:desc.Q length:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> dK = [device_ newBufferWithBytes:desc.K_cache length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> dV = [device_ newBufferWithBytes:desc.V_cache length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> dO = [device_ newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
            if (!dQ || !dK || !dV || !dO) return fail(ErrorCode::OutOfDeviceMemory, "Metal FlashAttention-2 alloc failed");

            MetalFlashPC pc{
                static_cast<std::uint32_t>(desc.seq_q),
                static_cast<std::uint32_t>(desc.past_len),
                static_cast<std::uint32_t>(desc.max_seq),
                static_cast<std::uint32_t>(desc.num_heads),
                static_cast<std::uint32_t>(desc.num_kv_heads),
                static_cast<std::uint32_t>(desc.head_dim),
                1.0f / std::sqrt(static_cast<float>(desc.head_dim))
            };
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_flash_gqa_];
            [enc setBuffer:dQ offset:0 atIndex:0];
            [enc setBuffer:dK offset:0 atIndex:1];
            [enc setBuffer:dV offset:0 atIndex:2];
            [enc setBuffer:dO offset:0 atIndex:3];
            [enc setBytes:&pc length:sizeof(pc) atIndex:4];
            MTLSize tg_count = MTLSizeMake(desc.num_heads * desc.seq_q, 1, 1);
            MTLSize tg_size  = MTLSizeMake(64, 1, 1);
            [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                return fail(ErrorCode::DeviceLost, "Metal FlashAttention-2 failed");
            }
            std::memcpy(desc.Out, [dO contents], q_bytes);
            return {};
        }
    }

    Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(
        const ResidentModelDesc& desc) override;

private:
    friend class MetalResidentTransformer;

    id<MTLComputePipelineState> select_linear_pso(const QuantLinearWeight& w, std::size_t K) const noexcept {
        if (w.format == WeightFormat::BF16) return pso_bf16_;
        if (w.format == WeightFormat::GGUF_Q8_0) return pso_q8_;
        if (w.format == WeightFormat::GGUF_Q4_0) return pso_q4_;
        if (w.format == WeightFormat::GGUF_Q5_0) return pso_q5_0_;
        if (w.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) return pso_q4k_;
        if (w.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) return pso_q5k_;
        if (w.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) return pso_q6k_;
        if (w.format == WeightFormat::F16) return pso_f16_;
        if (w.format == WeightFormat::FP8_E4M3 && !w.row_scales) return pso_fp8_;
        if (w.format == WeightFormat::INT8_SCALED && !w.row_scales) return pso_int8_;
        return nil;
    }

    static bool slice_bytes(const QuantLinearWeight& W, std::size_t rb, std::size_t rc,
                            std::size_t& off, std::size_t& len) noexcept {
        if (!W.ptr) return false;
        const std::size_t K = W.cols;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::F16) { off = rb * K * 2; len = rc * K * 2; return true; }
        if (W.format == WeightFormat::FP8_E4M3 || W.format == WeightFormat::INT8_SCALED) { off = rb * K; len = rc * K; return true; }
        if (W.format == WeightFormat::GGUF_Q8_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 34; len = rc * nb * 34; return true; }
        if (W.format == WeightFormat::GGUF_Q4_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 18; len = rc * nb * 18; return true; }
        if (W.format == WeightFormat::GGUF_Q5_0) { std::size_t nb = (K + 31) / 32; off = rb * nb * 22; len = rc * nb * 22; return true; }
        if (W.format == WeightFormat::GGUF_Q4_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 144; len = rc * nb * 144; return true; }
        if (W.format == WeightFormat::GGUF_Q5_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 176; len = rc * nb * 176; return true; }
        if (W.format == WeightFormat::GGUF_Q6_K && (K % 256) == 0) { std::size_t nb = K / 256; off = rb * nb * 210; len = rc * nb * 210; return true; }
        return false;
    }

    std::mutex mu_;
    id<MTLDevice>               device_   = nil;
    id<MTLCommandQueue>         queue_    = nil;
    id<MTLComputePipelineState> pso_nop_  = nil;
    id<MTLComputePipelineState> pso_bw_   = nil;
    id<MTLComputePipelineState> pso_bf16_ = nil;
    id<MTLComputePipelineState> pso_q8_        = nil;
    id<MTLComputePipelineState> pso_q4_        = nil;
    id<MTLComputePipelineState> pso_q5_0_      = nil;
    id<MTLComputePipelineState> pso_q4k_       = nil;
    id<MTLComputePipelineState> pso_q5k_       = nil;
    id<MTLComputePipelineState> pso_q6k_       = nil;
    id<MTLComputePipelineState> pso_f16_       = nil;
    id<MTLComputePipelineState> pso_fp8_       = nil;
    id<MTLComputePipelineState> pso_int8_      = nil;
    id<MTLComputePipelineState> pso_flash_gqa_ = nil;
    id<MTLComputePipelineState> pso_res_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_res_fused_norm_ = nil;
    id<MTLComputePipelineState> pso_res_add_ = nil;
    id<MTLComputePipelineState> pso_res_swiglu_ = nil;
    id<MTLComputePipelineState> pso_res_gather_ = nil;
    id<MTLComputePipelineState> pso_res_bf16_to_f32_ = nil;
    id<MTLComputePipelineState> pso_res_rope_kv_ = nil;
    id<MTLComputePipelineState> pso_res_flash_gqa_ = nil;
    id<MTLComputePipelineState> pso_res_argmax_s1_ = nil;
    id<MTLComputePipelineState> pso_res_argmax_s2_ = nil;
    AcceleratorCaps caps_;
    bool available_ = false;
};

class MetalResidentTransformer final : public IResidentTransformer {
public:
    struct LayerBufs {
        id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
        id<MTLBuffer> wq = nil, wk = nil, wv = nil, wo = nil;
        QuantLinearWeight q_meta, k_meta, v_meta, o_meta;
        id<MTLBuffer> bq = nil, bk = nil, bv = nil;
        id<MTLBuffer> qk_norm = nil;
        int has_qn = 0, has_kn = 0;
        id<MTLBuffer> w_gate = nil, w_up = nil, w_down = nil;
        QuantLinearWeight gate_meta, up_meta, down_meta;
        float eps = 1e-6f;
        int zero_centered = 0;
    };

    explicit MetalResidentTransformer(MetalBackend& backend) : backend_(backend) {}
    ~MetalResidentTransformer() override = default;

    Status init(const ResidentModelDesc& desc) {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (!backend_.available_ || !backend_.pso_res_rmsnorm_ || !backend_.pso_res_rope_kv_ ||
            !backend_.pso_res_flash_gqa_ || !backend_.pso_res_argmax_s1_ || !backend_.pso_res_argmax_s2_) {
            return fail(ErrorCode::BackendUnavailable, "Metal resident pipelines not initialized");
        }
        if (desc.layers.empty() || desc.hidden_size == 0 || desc.num_heads == 0 ||
            desc.num_kv_heads == 0 || desc.head_dim == 0 || desc.head_dim > 256 ||
            (desc.rotary_dim % 2) != 0) {
            return fail(ErrorCode::InvalidArgument, "Invalid ResidentModelDesc geometry for Metal");
        }
        desc_H_ = desc.hidden_size; desc_I_ = desc.intermediate_size; desc_V_ = desc.vocab_size;
        desc_nh_ = desc.num_heads; desc_nkv_ = desc.num_kv_heads; desc_hd_ = desc.head_dim;
        desc_rd_ = desc.rotary_dim; desc_max_ = desc.max_seq_len;
        desc_B_max_ = std::max<std::size_t>(1, desc.max_batch_size);
        desc_layers_ = desc.layers.size();
        has_lm_head_ = desc.has_lm_head;
        final_eps_ = desc.final_norm_eps;
        final_zc_ = desc.final_norm_zero_centered ? 1 : 0;
        rope_interleaved_ = desc.rope_interleaved ? 1 : 0;

        @autoreleasepool {
            auto mk_buf = [&](const void* src, std::size_t bytes) -> id<MTLBuffer> {
                std::size_t ab = std::max<std::size_t>(16, bytes);
                if (src && bytes > 0) {
                    id<MTLBuffer> b = [backend_.device_ newBufferWithLength:ab options:MTLResourceStorageModeShared];
                    if (b) std::memcpy([b contents], src, bytes);
                    return b;
                }
                id<MTLBuffer> b = [backend_.device_ newBufferWithLength:ab options:MTLResourceStorageModeShared];
                if (b) std::memset([b contents], 0, ab);
                return b;
            };
            auto up_w = [&](const QuantLinearWeight& w, id<MTLBuffer>& buf, QuantLinearWeight& meta) -> bool {
                if (!backend_.select_linear_pso(w, w.cols)) return false;
                std::size_t off = 0, len = 0;
                if (!MetalBackend::slice_bytes(w, 0, w.rows, off, len)) return false;
                buf = mk_buf(w.ptr + off, len);
                if (!buf) return false;
                meta = w; meta.ptr = nullptr;
                return true;
            };

            d_dummy_ = mk_buf(nullptr, 64);
            const std::size_t half_rd = desc_rd_ / 2;
            std::vector<float> rope_host(2 * desc_max_ * half_rd, 0.0f);
            if (desc.cos_table) std::memcpy(rope_host.data(), desc.cos_table, desc_max_ * half_rd * sizeof(float));
            if (desc.sin_table) std::memcpy(rope_host.data() + desc_max_ * half_rd, desc.sin_table, desc_max_ * half_rd * sizeof(float));
            d_rope_tbl_ = mk_buf(rope_host.data(), rope_host.size() * sizeof(float));
            if (!d_dummy_ || !d_rope_tbl_) return fail(ErrorCode::OutOfDeviceMemory, "Metal RoPE/dummy alloc failed");

            layers_.reserve(desc_layers_);
            for (const auto& ld : desc.layers) {
                LayerBufs lb;
                lb.eps = ld.norm_eps; lb.zero_centered = ld.norm_zero_centered ? 1 : 0;
                lb.attn_norm = mk_buf(ld.in_norm_w, desc_H_ * sizeof(bf16));
                lb.ffn_norm  = mk_buf(ld.post_norm_w, desc_H_ * sizeof(bf16));
                if (!lb.attn_norm || !lb.ffn_norm ||
                    !up_w(ld.wq, lb.wq, lb.q_meta) || !up_w(ld.wk, lb.wk, lb.k_meta) ||
                    !up_w(ld.wv, lb.wv, lb.v_meta) || !up_w(ld.wo, lb.wo, lb.o_meta) ||
                    !up_w(ld.w_gate, lb.w_gate, lb.gate_meta) || !up_w(ld.w_up, lb.w_up, lb.up_meta) ||
                    !up_w(ld.w_down, lb.w_down, lb.down_meta)) {
                    return fail(ErrorCode::UnsupportedDtype, "Metal resident weight upload failed");
                }
                if (ld.bq) { lb.bq = mk_buf(ld.bq, desc_nh_ * desc_hd_ * sizeof(float)); if (!lb.bq) return fail(ErrorCode::OutOfDeviceMemory, "Metal bq alloc failed"); }
                if (ld.bk) { lb.bk = mk_buf(ld.bk, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bk) return fail(ErrorCode::OutOfDeviceMemory, "Metal bk alloc failed"); }
                if (ld.bv) { lb.bv = mk_buf(ld.bv, desc_nkv_ * desc_hd_ * sizeof(float)); if (!lb.bv) return fail(ErrorCode::OutOfDeviceMemory, "Metal bv alloc failed"); }
                lb.has_qn = ld.q_norm_w ? 1 : 0;
                lb.has_kn = ld.k_norm_w ? 1 : 0;
                if (lb.has_qn || lb.has_kn) {
                    std::vector<bf16> qkn(2 * desc_hd_, bf16::from_float(1.0f));
                    if (ld.q_norm_w) std::memcpy(qkn.data(), ld.q_norm_w, desc_hd_ * sizeof(bf16));
                    if (ld.k_norm_w) std::memcpy(qkn.data() + desc_hd_, ld.k_norm_w, desc_hd_ * sizeof(bf16));
                    lb.qk_norm = mk_buf(qkn.data(), qkn.size() * sizeof(bf16));
                    if (!lb.qk_norm) return fail(ErrorCode::OutOfDeviceMemory, "Metal qk_norm alloc failed");
                }
                layers_.push_back(std::move(lb));
            }
            if (has_lm_head_) {
                d_final_norm_ = mk_buf(desc.final_norm_w, desc_H_ * sizeof(bf16));
                if (!d_final_norm_ || !up_w(desc.lm_head_w, d_lm_head_, lm_head_meta_)) {
                    return fail(ErrorCode::UnsupportedDtype, "Metal lm_head upload failed");
                }
            }
            const std::size_t kv_bytes = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
            d_k_cache_ = mk_buf(nullptr, kv_bytes);
            d_v_cache_ = mk_buf(nullptr, kv_bytes);
            if (!d_k_cache_ || !d_v_cache_) return fail(ErrorCode::OutOfDeviceMemory, "Metal KV cache alloc failed");
            if (!ensure_scratch_locked(std::max<std::size_t>(16, desc_B_max_ * 8), desc_B_max_)) {
                return fail(ErrorCode::OutOfDeviceMemory, "Metal resident scratch alloc failed");
            }
            return {};
        }
    }

    std::size_t num_resident_layers() const noexcept override { return desc_layers_; }
    bool has_lm_head() const noexcept override { return has_lm_head_; }
    bool graph_enabled() const noexcept override { return false; }

    void reset() noexcept override {
        std::lock_guard<std::mutex> lk(backend_.mu_);
        if (d_k_cache_) std::memset([d_k_cache_ contents], 0, [d_k_cache_ length]);
        if (d_v_cache_) std::memset([d_v_cache_ contents], 0, [d_v_cache_ length]);
    }
    void rewind(std::size_t /*new_seq_len*/, std::size_t /*batch_idx*/) noexcept override {}

    Status ensure_batch_capacity(std::size_t batch_size) override {
        if (batch_size <= desc_B_max_) return {};
        std::lock_guard<std::mutex> lk(backend_.mu_);
        @autoreleasepool {
            const std::size_t old_bytes = desc_B_max_ * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
            const std::size_t new_bytes = batch_size * desc_layers_ * desc_nkv_ * desc_max_ * desc_hd_ * sizeof(bf16);
            id<MTLBuffer> nk = [backend_.device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> nv = [backend_.device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
            if (!nk || !nv) return fail(ErrorCode::OutOfDeviceMemory, "Metal KV resize failed");
            std::memset([nk contents], 0, new_bytes);
            std::memset([nv contents], 0, new_bytes);
            if (d_k_cache_) std::memcpy([nk contents], [d_k_cache_ contents], old_bytes);
            if (d_v_cache_) std::memcpy([nv contents], [d_v_cache_ contents], old_bytes);
            d_k_cache_ = nk; d_v_cache_ = nv; desc_B_max_ = batch_size;
            if (!ensure_scratch_locked(std::max<std::size_t>(tok_cap_, batch_size), batch_size)) {
                return fail(ErrorCode::OutOfDeviceMemory, "Metal scratch resize failed");
            }
            return {};
        }
    }

    Result<std::size_t> forward_greedy(
        const bf16* hidden_in, std::size_t seq_len, std::size_t past_len,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on Metal resident");
        std::size_t s = seq_len, p = past_len;
        auto r = forward_batch_greedy(hidden_in, {&s, 1}, {&p, 1}, out_linear_ops, out_linear_rows);
        if (!r) return fail(r.error().code, r.error().message);
        return (*r)[0];
    }

    Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in, std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) override
    {
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on Metal resident");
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
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on Metal resident");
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
        if (!has_lm_head_) return fail(ErrorCode::InvalidArgument, "No lm_head on Metal resident");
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
    static constexpr std::uint32_t kArgmaxChunks = 32u;

    bool ensure_scratch_locked(std::size_t max_tok, std::size_t max_b) {
        if (max_tok <= tok_cap_ && max_b <= b_cap_ && d_hidden_) return true;
        max_tok = std::max(max_tok, tok_cap_);
        max_b   = std::max(max_b, b_cap_);
        auto mk = [&](std::size_t bytes) -> id<MTLBuffer> {
            return [backend_.device_ newBufferWithLength:std::max<std::size_t>(16, bytes) options:MTLResourceStorageModeShared];
        };
        d_hidden_   = mk(max_tok * desc_H_ * 2);
        d_normed_   = mk(max_tok * desc_H_ * 2);
        d_delta_    = mk(max_tok * desc_H_ * 2);
        d_q_        = mk(max_tok * desc_nh_ * desc_hd_ * 2);
        d_k_        = mk(max_tok * desc_nkv_ * desc_hd_ * 2);
        d_v_        = mk(max_tok * desc_nkv_ * desc_hd_ * 2);
        d_attn_     = mk(max_tok * desc_nh_ * desc_hd_ * 2);
        d_gate_     = mk(max_tok * desc_I_ * 2);
        d_up_       = mk(max_tok * desc_I_ * 2);
        d_gather_   = mk(max_b * desc_H_ * 2);
        d_meta_u32_ = mk(max_b * 3 * 4);
        d_last_idx_ = mk(max_b * 4);
        bool ok = d_hidden_ && d_normed_ && d_delta_ && d_q_ && d_k_ && d_v_ &&
                  d_attn_ && d_gate_ && d_up_ && d_gather_ && d_meta_u32_ && d_last_idx_;
        if (ok && has_lm_head_) {
            d_logits_     = mk(max_tok * desc_V_ * 2);
            d_logits_f32_ = mk(max_tok * desc_V_ * 4);
            d_part_val_   = mk(max_tok * kArgmaxChunks * 4);
            d_part_idx_   = mk(max_tok * kArgmaxChunks * 4);
            d_argmax_     = mk(max_tok * 4);
            ok = d_logits_ && d_logits_f32_ && d_part_val_ && d_part_idx_ && d_argmax_;
        }
        if (ok) { tok_cap_ = max_tok; b_cap_ = max_b; }
        return ok;
    }

    Status run_impl(
        const bf16* hidden_in, bf16* hidden_out,
        std::span<const std::size_t> seq_lens, std::span<const std::size_t> past_lens,
        float* logits_out, std::vector<std::size_t>* tokens_out, bool verify_all,
        std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows)
    {
        if (!hidden_in || seq_lens.empty() || seq_lens.size() != past_lens.size()) {
            return fail(ErrorCode::InvalidArgument, "Invalid Metal resident args");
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
        if (!ensure_scratch_locked(total_tok, B)) {
            return fail(ErrorCode::OutOfDeviceMemory, "Metal resident scratch expansion failed");
        }
        @autoreleasepool {
            std::memcpy([d_hidden_ contents], hidden_in, total_tok * desc_H_ * sizeof(bf16));
            auto* meta = static_cast<std::uint32_t*>([d_meta_u32_ contents]);
            auto* lidx = static_cast<std::uint32_t*>([d_last_idx_ contents]);
            std::uint32_t off = 0;
            for (std::size_t b = 0; b < B; ++b) {
                meta[b] = static_cast<std::uint32_t>(past_lens[b]);
                meta[B + b] = off;
                meta[2 * B + b] = static_cast<std::uint32_t>(seq_lens[b]);
                lidx[b] = off + static_cast<std::uint32_t>(seq_lens[b]) - 1u;
                off += static_cast<std::uint32_t>(seq_lens[b]);
            }

            id<MTLCommandBuffer> cb = [backend_.queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            std::uint64_t ops = 0, rows = 0;
            bool enc_ok = true;
            auto enc_linear = [&](id<MTLBuffer> dX, id<MTLBuffer> dW, const QuantLinearWeight& wm,
                                  id<MTLBuffer> dB, id<MTLBuffer> dY, std::size_t M) {
                if (!enc_ok) return;
                id<MTLComputePipelineState> pso = backend_.select_linear_pso(wm, wm.cols);
                if (!pso) { enc_ok = false; return; }
                const int hb = dB ? 1 : 0;
                MetalLinearPC pc{
                    static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(wm.rows),
                    static_cast<std::uint32_t>(wm.cols), static_cast<std::uint32_t>(wm.rows),
                    0u, hb, wm.tensor_scale
                };
                [enc setComputePipelineState:pso];
                [enc setBuffer:dX offset:0 atIndex:0];
                [enc setBuffer:dW offset:0 atIndex:1];
                [enc setBuffer:(dB ? dB : d_dummy_) offset:0 atIndex:2];
                [enc setBuffer:dY offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                MTLSize grid = MTLSizeMake(wm.rows, M, 1);
                MTLSize tg   = MTLSizeMake(std::min<std::size_t>(16, wm.rows),
                                           std::min<std::size_t>(M == 1 ? 1 : 16, M), 1);
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                ++ops; rows += wm.rows;
            };

            const std::uint32_t uB = static_cast<std::uint32_t>(B);
            const std::uint32_t uT = static_cast<std::uint32_t>(total_tok);
            const std::uint32_t uH = static_cast<std::uint32_t>(desc_H_);
            const std::uint32_t uI = static_cast<std::uint32_t>(desc_I_);
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(desc_hd_));

            for (std::size_t li = 0; li < desc_layers_ && enc_ok; ++li) {
                const auto& l = layers_[li];
                MetalResNormPC npc{uT, uH, l.eps, l.zero_centered};
                [enc setComputePipelineState:backend_.pso_res_rmsnorm_];
                [enc setBuffer:d_hidden_ offset:0 atIndex:0];
                [enc setBuffer:l.attn_norm offset:0 atIndex:1];
                [enc setBuffer:d_normed_ offset:0 atIndex:2];
                [enc setBytes:&npc length:sizeof(npc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_linear(d_normed_, l.wq, l.q_meta, l.bq, d_q_, total_tok);
                enc_linear(d_normed_, l.wk, l.k_meta, l.bk, d_k_, total_tok);
                enc_linear(d_normed_, l.wv, l.v_meta, l.bv, d_v_, total_tok);

                {
                    MetalResRopePC rpc{
                        uB, uT, static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                        static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_rd_),
                        static_cast<std::uint32_t>(desc_max_), static_cast<std::uint32_t>(li),
                        static_cast<std::uint32_t>(desc_layers_), l.eps, l.zero_centered, l.has_qn, l.has_kn,
                        rope_interleaved_
                    };
                    [enc setComputePipelineState:backend_.pso_res_rope_kv_];
                    [enc setBuffer:d_q_ offset:0 atIndex:0]; [enc setBuffer:d_k_ offset:0 atIndex:1];
                    [enc setBuffer:d_v_ offset:0 atIndex:2]; [enc setBuffer:d_k_cache_ offset:0 atIndex:3];
                    [enc setBuffer:d_v_cache_ offset:0 atIndex:4];
                    [enc setBuffer:(l.qk_norm ? l.qk_norm : d_dummy_) offset:0 atIndex:5];
                    [enc setBuffer:d_rope_tbl_ offset:0 atIndex:6]; [enc setBuffer:d_meta_u32_ offset:0 atIndex:7];
                    [enc setBytes:&rpc length:sizeof(rpc) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(desc_nh_, total_tok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                {
                    MetalResFlashPC fpc{
                        uB, uT, static_cast<std::uint32_t>(desc_nh_), static_cast<std::uint32_t>(desc_nkv_),
                        static_cast<std::uint32_t>(desc_hd_), static_cast<std::uint32_t>(desc_max_),
                        static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(desc_layers_), attn_scale
                    };
                    [enc setComputePipelineState:backend_.pso_res_flash_gqa_];
                    [enc setBuffer:d_q_ offset:0 atIndex:0]; [enc setBuffer:d_k_cache_ offset:0 atIndex:1];
                    [enc setBuffer:d_v_cache_ offset:0 atIndex:2]; [enc setBuffer:d_attn_ offset:0 atIndex:3];
                    [enc setBuffer:d_meta_u32_ offset:0 atIndex:4];
                    [enc setBytes:&fpc length:sizeof(fpc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(desc_nh_, total_tok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }

                enc_linear(d_attn_, l.wo, l.o_meta, nil, d_delta_, total_tok);

                [enc setComputePipelineState:backend_.pso_res_fused_norm_];
                [enc setBuffer:d_hidden_ offset:0 atIndex:0]; [enc setBuffer:d_delta_ offset:0 atIndex:1];
                [enc setBuffer:l.ffn_norm offset:0 atIndex:2]; [enc setBuffer:d_normed_ offset:0 atIndex:3];
                [enc setBytes:&npc length:sizeof(npc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_linear(d_normed_, l.w_gate, l.gate_meta, nil, d_gate_, total_tok);
                enc_linear(d_normed_, l.w_up, l.up_meta, nil, d_up_, total_tok);

                std::uint32_t n_i = uT * uI;
                [enc setComputePipelineState:backend_.pso_res_swiglu_];
                [enc setBuffer:d_gate_ offset:0 atIndex:0]; [enc setBuffer:d_up_ offset:0 atIndex:1];
                [enc setBytes:&n_i length:sizeof(n_i) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n_i, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(256, n_i), 1, 1)];

                enc_linear(d_gate_, l.w_down, l.down_meta, nil, d_delta_, total_tok);

                std::uint32_t n_h = uT * uH;
                [enc setComputePipelineState:backend_.pso_res_add_];
                [enc setBuffer:d_hidden_ offset:0 atIndex:0]; [enc setBuffer:d_delta_ offset:0 atIndex:1];
                [enc setBytes:&n_h length:sizeof(n_h) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(256, n_h), 1, 1)];
            }

            const std::size_t n_out = verify_all ? total_tok : B;
            if (has_lm_head_ && enc_ok) {
                id<MTLBuffer> norm_in = d_hidden_;
                if (!verify_all) {
                    std::uint32_t bh[2] = {uB, uH};
                    [enc setComputePipelineState:backend_.pso_res_gather_];
                    [enc setBuffer:d_hidden_ offset:0 atIndex:0]; [enc setBuffer:d_last_idx_ offset:0 atIndex:1];
                    [enc setBuffer:d_gather_ offset:0 atIndex:2]; [enc setBytes:bh length:sizeof(bh) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(desc_H_, B, 1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(256, desc_H_), 1, 1)];
                    norm_in = d_gather_;
                }
                MetalResNormPC fnpc{static_cast<std::uint32_t>(n_out), uH, final_eps_, final_zc_};
                [enc setComputePipelineState:backend_.pso_res_rmsnorm_];
                [enc setBuffer:norm_in offset:0 atIndex:0]; [enc setBuffer:d_final_norm_ offset:0 atIndex:1];
                [enc setBuffer:d_normed_ offset:0 atIndex:2]; [enc setBytes:&fnpc length:sizeof(fnpc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_linear(d_normed_, d_lm_head_, lm_head_meta_, nil, d_logits_, n_out);

                if (logits_out && enc_ok) {
                    std::uint32_t n_lv = static_cast<std::uint32_t>(n_out * desc_V_);
                    [enc setComputePipelineState:backend_.pso_res_bf16_to_f32_];
                    [enc setBuffer:d_logits_ offset:0 atIndex:0]; [enc setBuffer:d_logits_f32_ offset:0 atIndex:1];
                    [enc setBytes:&n_lv length:sizeof(n_lv) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n_lv, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(256, n_lv), 1, 1)];
                } else if (tokens_out && enc_ok) {
                    std::uint32_t vn[2] = {static_cast<std::uint32_t>(desc_V_), kArgmaxChunks};
                    [enc setComputePipelineState:backend_.pso_res_argmax_s1_];
                    [enc setBuffer:d_logits_ offset:0 atIndex:0]; [enc setBuffer:d_part_val_ offset:0 atIndex:1];
                    [enc setBuffer:d_part_idx_ offset:0 atIndex:2]; [enc setBytes:vn length:sizeof(vn) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kArgmaxChunks, n_out, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    std::uint32_t nc = kArgmaxChunks;
                    [enc setComputePipelineState:backend_.pso_res_argmax_s2_];
                    [enc setBuffer:d_part_val_ offset:0 atIndex:0]; [enc setBuffer:d_part_idx_ offset:0 atIndex:1];
                    [enc setBuffer:d_argmax_ offset:0 atIndex:2]; [enc setBytes:&nc length:sizeof(nc) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            if (!enc_ok) return fail(ErrorCode::InternalError, "Metal resident encode failed");
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                return fail(ErrorCode::DeviceLost, "Metal resident command buffer failed");
            }

            if (hidden_out) std::memcpy(hidden_out, [d_hidden_ contents], total_tok * desc_H_ * sizeof(bf16));
            if (logits_out) std::memcpy(logits_out, [d_logits_f32_ contents], n_out * desc_V_ * sizeof(float));
            if (tokens_out) {
                tokens_out->resize(n_out);
                const auto* ids = static_cast<const std::uint32_t*>([d_argmax_ contents]);
                for (std::size_t i = 0; i < n_out; ++i) (*tokens_out)[i] = static_cast<std::size_t>(ids[i]);
            }
            out_linear_ops += ops; out_linear_rows += rows;
            return {};
        }
    }

    MetalBackend& backend_;
    std::size_t desc_H_ = 0, desc_I_ = 0, desc_V_ = 0;
    std::size_t desc_nh_ = 0, desc_nkv_ = 0, desc_hd_ = 0, desc_rd_ = 0;
    std::size_t desc_max_ = 0, desc_B_max_ = 1, desc_layers_ = 0;
    bool has_lm_head_ = false;
    float final_eps_ = 1e-6f;
    int final_zc_ = 0;
    int rope_interleaved_ = 0;

    std::vector<LayerBufs> layers_;
    id<MTLBuffer> d_final_norm_ = nil, d_lm_head_ = nil;
    QuantLinearWeight lm_head_meta_{};
    id<MTLBuffer> d_k_cache_ = nil, d_v_cache_ = nil, d_rope_tbl_ = nil, d_dummy_ = nil;

    id<MTLBuffer> d_hidden_ = nil, d_normed_ = nil, d_delta_ = nil;
    id<MTLBuffer> d_q_ = nil, d_k_ = nil, d_v_ = nil, d_attn_ = nil;
    id<MTLBuffer> d_gate_ = nil, d_up_ = nil, d_gather_ = nil;
    id<MTLBuffer> d_meta_u32_ = nil, d_last_idx_ = nil;
    id<MTLBuffer> d_logits_ = nil, d_logits_f32_ = nil;
    id<MTLBuffer> d_part_val_ = nil, d_part_idx_ = nil, d_argmax_ = nil;
    std::size_t tok_cap_ = 0, b_cap_ = 0;
};

inline Result<std::unique_ptr<IResidentTransformer>> MetalBackend::create_resident_transformer(
    const ResidentModelDesc& desc)
{
    if (!available_) return fail(ErrorCode::BackendUnavailable, "Metal not initialized");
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
    auto eng = std::make_unique<MetalResidentTransformer>(*this);
    auto st = eng->init(desc);
    if (!st) return fail(st.error().code, st.error().message);
    return eng;
}

} // namespace

std::unique_ptr<IComputeBackend> create_metal_backend() {
    return std::make_unique<MetalBackend>();
}

} // namespace drex::hal
#endif

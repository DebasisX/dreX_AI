#pragma once

// High-bandwidth Ampere/Hopper vectorized CUDA kernels + Tensor Core FlashAttention-2
// + GQA Split-KV FlashDecoding + GPU-aligned weight repacking.
// Split into <= 14 KB raw string literals for portable MSVC / GCC / Clang builds.

namespace drex::hal {

static const char* kCudaFastGemvBf16Src = R"CU(
extern "C" {

__device__ __forceinline__ unsigned int f32x2_to_bf16x2_hw(float a, float b) {
#if __CUDA_ARCH__ >= 800
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return pack_bf162(f32_to_bf16(a), f32_to_bf16(b));
#endif
}

__device__ __forceinline__ void bf16x2_to_f32x2_fast(unsigned int u, float& a, float& b) {
    a = __uint_as_float(u << 16);
    b = __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float dot_uint4_bf16(uint4 xv, uint4 wv, float acc) {
    float x0, x1, w0, w1;
    bf16x2_to_f32x2_fast(xv.x, x0, x1); bf16x2_to_f32x2_fast(wv.x, w0, w1);
    acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.y, x0, x1); bf16x2_to_f32x2_fast(wv.y, w0, w1);
    acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.z, x0, x1); bf16x2_to_f32x2_fast(wv.z, w0, w1);
    acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.w, x0, x1); bf16x2_to_f32x2_fast(wv.w, w0, w1);
    acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    return acc;
}

// BF16 GEMV M=1: 1 row/warp, 4 warps/block, 128-bit uint4 loads (K % 8 == 0)
__global__ void drex_gemv_bf16_vec4_r1(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        acc = dot_uint4_bf16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) acc += bias[n];
        Y[n] = f32_to_bf16(acc);
    }
}

// BF16 GEMV M=1: 2 rows/warp, 4 warps/block, X reused in registers
__global__ void drex_gemv_bf16_vec4_r2(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* w40 = reinterpret_cast<const uint4*>(W + (unsigned long long)n0 * K);
    const uint4* w41 = has1 ? reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + 1u) * K) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        a0 = dot_uint4_bf16(xv, __ldg(&w40[i]), a0);
        if (has1) a1 = dot_uint4_bf16(xv, __ldg(&w41[i]), a1);
    }
    a0 = warp_reduce_sum(a0);
    if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) {
            if (has_bias) a1 += bias[n0 + 1u];
            Y[n0 + 1u] = f32_to_bf16(a1);
        }
    }
}

// BF16 GEMV M=1: 4 rows/warp, 4 warps/block
__global__ void drex_gemv_bf16_vec4_r4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = (blockIdx.x * 4u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + r) * K);
                acc[r] = dot_uint4_bf16(xv, __ldg(&w4[i]), acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                if (has_bias) s += bias[n0 + r];
                Y[n0 + r] = f32_to_bf16(s);
            }
        }
    }
}

// BF16 GEMV M=1 split-K in block: 2 warps (64 threads) per row
__global__ void drex_gemv_bf16_splitk_w2(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 64u) {
        acc = dot_uint4_bf16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float s = sm[0] + sm[1];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

// BF16 GEMV M=1 split-K in block: 4 warps (128 threads) per row
__global__ void drex_gemv_bf16_splitk_w4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 128u) {
        acc = dot_uint4_bf16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float s = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

// Simultaneous Gate+Up+SwiGLU M=1 BF16 (single X read, 128-bit uint4 loads, 4 warps/block)
__global__ void drex_fused_gu_swiglu_bf16_vec4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Wg,
    const unsigned short* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate,
    unsigned int I, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    if (n >= I) return;
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* wg4 = reinterpret_cast<const uint4*>(Wg + (unsigned long long)n * K);
    const uint4* wu4 = reinterpret_cast<const uint4*>(Wu + (unsigned long long)n * K);
    float ag = 0.0f, au = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        ag = dot_uint4_bf16(xv, __ldg(&wg4[i]), ag);
        au = dot_uint4_bf16(xv, __ldg(&wu4[i]), au);
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0u) {
        Y_gate[n] = f32_to_bf16((ag / (1.0f + __expf(-ag))) * au);
    }
}

} // extern "C"
)CU";

static const char* kCudaFastGemvQ8AlignedSrc = R"CU(
extern "C" {

// GPU repack of GGUF Q8_0 [N, K] (34-byte blocks) -> aligned W_qs (int8[N,K]) + W_sc (fp16[N,K/32])
__global__ void drex_repack_q8_0_aligned(
    const unsigned char* __restrict__ W_raw,
    signed char* __restrict__ W_qs,
    unsigned short* __restrict__ W_sc,
    unsigned int N, unsigned int K)
{
    unsigned long long sb = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_sb = (unsigned long long)N * (K >> 5);
    if (sb >= total_sb) return;
    const unsigned char* bp = W_raw + sb * 34ull;
    W_sc[sb] = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
    signed char* dst = W_qs + sb * 32ull;
    const unsigned char* src = bp + 2;
    #pragma unroll
    for (int i = 0; i < 32; ++i) dst[i] = (signed char)src[i];
}

__device__ __forceinline__ float dot_q8a_block(
    const int4* __restrict__ w_qs4, const unsigned short* __restrict__ w_sc,
    const unsigned char* __restrict__ X_q8, unsigned int b)
{
    int4 w0 = __ldg(&w_qs4[b * 2u + 0u]);
    int4 w1 = __ldg(&w_qs4[b * 2u + 1u]);
    float dw = fp16_to_f32(__ldg(&w_sc[b]));
    const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
    float dx = __ldg(reinterpret_cast<const float*>(xb));
    const int2* xp = reinterpret_cast<const int2*>(xb + 8);
    int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    int dp = 0;
    dp = drex_dp4a(w0.x, x0.x, dp);
    dp = drex_dp4a(w0.y, x0.y, dp);
    dp = drex_dp4a(w0.z, x1.x, dp);
    dp = drex_dp4a(w0.w, x1.y, dp);
    dp = drex_dp4a(w1.x, x2.x, dp);
    dp = drex_dp4a(w1.y, x2.y, dp);
    dp = drex_dp4a(w1.z, x3.x, dp);
    dp = drex_dp4a(w1.w, x3.y, dp);
    return (dw * dx) * (float)dp;
}

// Q8_0 aligned GEMV M=1: 1 row/warp, 4 warps/block, 128-bit int4 loads
__global__ void drex_gemv_q8a_dp4a_r1(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n    = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int nb = K >> 5;
    const int4* w_qs4 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n * K);
    const unsigned short* w_sc = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        acc += dot_q8a_block(w_qs4, w_sc, X_q8, b);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) acc += bias[n];
        Y[n] = f32_to_bf16(acc);
    }
}

// Q8_0 aligned GEMV M=1: 2 rows/warp, 4 warps/block (reuses X_q8 in registers)
__global__ void drex_gemv_q8a_dp4a_r2(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K >> 5;
    const int4* wq0 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n0 * K);
    const unsigned short* ws0 = W_sc + (unsigned long long)n0 * nb;
    const int4* wq1 = has1 ? reinterpret_cast<const int4*>(W_qs + (unsigned long long)(n0 + 1u) * K) : nullptr;
    const unsigned short* ws1 = has1 ? (W_sc + (unsigned long long)(n0 + 1u) * nb) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        {
            int4 w0 = __ldg(&wq0[b * 2u + 0u]), w1 = __ldg(&wq0[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            a0 = fmaf(fp16_to_f32(__ldg(&ws0[b])) * dx, (float)dp, a0);
        }
        if (has1) {
            int4 w0 = __ldg(&wq1[b * 2u + 0u]), w1 = __ldg(&wq1[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            a1 = fmaf(fp16_to_f32(__ldg(&ws1[b])) * dx, (float)dp, a1);
        }
    }
    a0 = warp_reduce_sum(a0);
    if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) {
            if (has_bias) a1 += bias[n0 + 1u];
            Y[n0 + 1u] = f32_to_bf16(a1);
        }
    }
}

// Q8_0 aligned GEMV M=1: 4 rows/warp
__global__ void drex_gemv_q8a_dp4a_r4(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n0   = (blockIdx.x * 4u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u;
    unsigned int nb  = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const int4* wq = reinterpret_cast<const int4*>(W_qs + (unsigned long long)(n0 + r) * K);
                int4 w0 = __ldg(&wq[b * 2u + 0u]), w1 = __ldg(&wq[b * 2u + 1u]);
                int dp = 0;
                dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
                dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
                dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
                dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
                acc[r] = fmaf(fp16_to_f32(__ldg(&W_sc[(unsigned long long)(n0 + r) * nb + b])) * dx, (float)dp, acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                if (has_bias) s += bias[n0 + r];
                Y[n0 + r] = f32_to_bf16(s);
            }
        }
    }
}

// Q8_0 aligned split-K: 2 warps (64 threads) per row
__global__ void drex_gemv_q8a_dp4a_splitk2(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K >> 5;
    const int4* w_qs4 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n * K);
    const unsigned short* w_sc = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = tid; b < nb; b += 64u) acc += dot_q8a_block(w_qs4, w_sc, X_q8, b);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float s = sm[0] + sm[1];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

// Q8_0 aligned split-K: 4 warps (128 threads) per row
__global__ void drex_gemv_q8a_dp4a_splitk4(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K >> 5;
    const int4* w_qs4 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n * K);
    const unsigned short* w_sc = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = tid; b < nb; b += 128u) acc += dot_q8a_block(w_qs4, w_sc, X_q8, b);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float s = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

// Simultaneous Gate+Up+SwiGLU M=1 Q8_0 aligned (single X_q8 read)
__global__ void drex_fused_gu_swiglu_q8a_dp4a(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ Wg_qs, const unsigned short* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_qs, const unsigned short* __restrict__ Wu_sc,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= I) return;
    unsigned int nb = K >> 5;
    const int4* wg4 = reinterpret_cast<const int4*>(Wg_qs + (unsigned long long)n * K);
    const int4* wu4 = reinterpret_cast<const int4*>(Wu_qs + (unsigned long long)n * K);
    const unsigned short* sg = Wg_sc + (unsigned long long)n * nb;
    const unsigned short* su = Wu_sc + (unsigned long long)n * nb;
    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        {
            int4 w0 = __ldg(&wg4[b * 2u + 0u]), w1 = __ldg(&wg4[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            ag = fmaf(fp16_to_f32(__ldg(&sg[b])) * dx, (float)dp, ag);
        }
        {
            int4 w0 = __ldg(&wu4[b * 2u + 0u]), w1 = __ldg(&wu4[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            au = fmaf(fp16_to_f32(__ldg(&su[b])) * dx, (float)dp, au);
        }
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((ag / (1.0f + __expf(-ag))) * au);
}

// Fast aligned Q8_0 -> BF16 dequantization (1 thread per 8 weights = 1 int2 read + 1 uint4 write!)
__global__ void drex_dequant_q8a_to_bf16(
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total8 = (unsigned long long)N_chunk * (K >> 3);
    if (idx >= total8) return;
    unsigned long long sb = idx >> 2; // 4 groups of 8 per 32-elem block
    float dw = fp16_to_f32(__ldg(&W_sc[sb]));
    int2 q8 = __ldg(&reinterpret_cast<const int2*>(W_qs)[idx]);
    signed char c0 = (signed char)(q8.x & 0xFF),        c1 = (signed char)((q8.x >> 8) & 0xFF);
    signed char c2 = (signed char)((q8.x >> 16) & 0xFF), c3 = (signed char)((q8.x >> 24) & 0xFF);
    signed char c4 = (signed char)(q8.y & 0xFF),        c5 = (signed char)((q8.y >> 8) & 0xFF);
    signed char c6 = (signed char)((q8.y >> 16) & 0xFF), c7 = (signed char)((q8.y >> 24) & 0xFF);
    uint4 out;
    out.x = f32x2_to_bf16x2_hw(dw * (float)c0, dw * (float)c1);
    out.y = f32x2_to_bf16x2_hw(dw * (float)c2, dw * (float)c3);
    out.z = f32x2_to_bf16x2_hw(dw * (float)c4, dw * (float)c5);
    out.w = f32x2_to_bf16x2_hw(dw * (float)c6, dw * (float)c7);
    reinterpret_cast<uint4*>(W_bf16)[idx] = out;
}

} // extern "C"
)CU";

static const char* kCudaFastGemvQ4KAndQ6KSrc = R"CU(
extern "C" {

// Q4_K 144-byte superblocks are 16-byte aligned! Load 32 bytes of qs via TWO 128-bit uint4 loads!
__device__ __forceinline__ float dot_q4k_sub_vec4(
    const unsigned char* __restrict__ bp, unsigned int sub,
    const unsigned char* __restrict__ xb)
{
    unsigned int chunk = sub >> 1, hi = sub & 1u;
    float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    unsigned char sc_s, m_s;
    unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
    const uint4* qs4 = reinterpret_cast<const uint4*>(bp + 16 + chunk * 32u);
    uint4 q0 = __ldg(&qs4[0]);
    uint4 q1 = __ldg(&qs4[1]);
    unsigned int sh = hi * 4u;
    float dx   = __ldg(reinterpret_cast<const float*>(xb));
    float dsum = __ldg(reinterpret_cast<const float*>(xb + 4));
    const int2* xp = reinterpret_cast<const int2*>(xb + 8);
    int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    int dp = 0;
    dp = drex_dp4a((int)((q0.x >> sh) & 0x0F0F0F0Fu), x0.x, dp);
    dp = drex_dp4a((int)((q0.y >> sh) & 0x0F0F0F0Fu), x0.y, dp);
    dp = drex_dp4a((int)((q0.z >> sh) & 0x0F0F0F0Fu), x1.x, dp);
    dp = drex_dp4a((int)((q0.w >> sh) & 0x0F0F0F0Fu), x1.y, dp);
    dp = drex_dp4a((int)((q1.x >> sh) & 0x0F0F0F0Fu), x2.x, dp);
    dp = drex_dp4a((int)((q1.y >> sh) & 0x0F0F0F0Fu), x2.y, dp);
    dp = drex_dp4a((int)((q1.z >> sh) & 0x0F0F0F0Fu), x3.x, dp);
    dp = drex_dp4a((int)((q1.w >> sh) & 0x0F0F0F0Fu), x3.y, dp);
    return (d * (float)sc_s * dx) * (float)dp - (dmin * (float)m_s) * dsum;
}

__global__ void drex_gemv_q4k_vec4_r1(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int nb = K / 256u, sub = lane & 7u;
    const unsigned char* w_row = W_q4k + (unsigned long long)n * nb * 144ull;
    float acc = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        acc += dot_q4k_sub_vec4(w_row + (unsigned long long)b * 144ull, sub,
                                X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

__global__ void drex_gemv_q4k_vec4_r2(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K / 256u, sub = lane & 7u;
    unsigned long long rb = (unsigned long long)nb * 144ull;
    const unsigned char* w0 = W_q4k + (unsigned long long)n0 * rb;
    const unsigned char* w1 = has1 ? (w0 + rb) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        a0 += dot_q4k_sub_vec4(w0 + (unsigned long long)b * 144ull, sub, xb);
        if (has1) a1 += dot_q4k_sub_vec4(w1 + (unsigned long long)b * 144ull, sub, xb);
    }
    a0 = warp_reduce_sum(a0);
    if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_q4k_vec4_splitk2(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K / 256u, sub = tid & 7u;
    const unsigned char* w_row = W_q4k + (unsigned long long)n * nb * 144ull;
    float acc = 0.0f;
    for (unsigned int b = (tid >> 3); b < nb; b += 8u) {
        acc += dot_q4k_sub_vec4(w_row + (unsigned long long)b * 144ull, sub,
                                X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = sm[0] + sm[1]; if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_q4k_vec4_splitk4(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_q4k,
    const float* __restrict__ bias,
    unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K / 256u, sub = tid & 7u;
    const unsigned char* w_row = W_q4k + (unsigned long long)n * nb * 144ull;
    float acc = 0.0f;
    for (unsigned int b = (tid >> 3); b < nb; b += 16u) {
        acc += dot_q4k_sub_vec4(w_row + (unsigned long long)b * 144ull, sub,
                                X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = (sm[0] + sm[1]) + (sm[2] + sm[3]); if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_fused_gu_swiglu_q4k_vec4(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    unsigned short* __restrict__ Y_gate,
    unsigned int I, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= I) return;
    unsigned int nb = K / 256u, sub = lane & 7u;
    unsigned long long rb = (unsigned long long)nb * 144ull;
    const unsigned char* wg_row = Wg + (unsigned long long)n * rb;
    const unsigned char* wu_row = Wu + (unsigned long long)n * rb;
    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        ag += dot_q4k_sub_vec4(wg_row + (unsigned long long)b * 144ull, sub, xb);
        au += dot_q4k_sub_vec4(wu_row + (unsigned long long)b * 144ull, sub, xb);
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0u) Y_gate[n] = f32_to_bf16((ag / (1.0f + __expf(-ag))) * au);
}

// Fast vectorized Q4_K -> BF16 dequant (1 thread per 8 elements -> uint2 read + uint4 write)
__global__ void drex_dequant_q4k_to_bf16_v2(
    const unsigned char* __restrict__ W_q4k, unsigned short* __restrict__ W_bf16,
    unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total8 = (unsigned long long)N_chunk * (K >> 3);
    if (idx >= total8) return;
    unsigned long long sb32 = idx >> 2;
    unsigned int elem0 = (unsigned int)((idx & 3ull) * 8ull);
    unsigned int nb32 = K >> 5;
    unsigned long long n = sb32 / nb32;
    unsigned int sub32 = (unsigned int)(sb32 % nb32);
    unsigned int b = sub32 >> 3, sub = sub32 & 7u, chunk = sub >> 1, hi_sh = (sub & 1u) * 4u;
    const unsigned char* bp = W_q4k + (n * (K / 256u) + b) * 144ull;
    float d    = fp16_to_f32((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    float dmin = fp16_to_f32((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
    unsigned char sc_s, m_s;
    unpack_q4k_sm(bp + 4, (int)sub, sc_s, m_s);
    float ds = d * (float)sc_s, ms = dmin * (float)m_s;
    uint2 qv = __ldg(reinterpret_cast<const uint2*>(bp + 16 + chunk * 32u + elem0));
    unsigned int q0 = (qv.x >> hi_sh) & 0x0F0F0F0Fu;
    unsigned int q1 = (qv.y >> hi_sh) & 0x0F0F0F0Fu;
    uint4 out;
    out.x = f32x2_to_bf16x2_hw(fmaf(ds, (float)(q0 & 0xFFu), -ms),         fmaf(ds, (float)((q0 >> 8) & 0xFFu), -ms));
    out.y = f32x2_to_bf16x2_hw(fmaf(ds, (float)((q0 >> 16) & 0xFFu), -ms), fmaf(ds, (float)((q0 >> 24) & 0xFFu), -ms));
    out.z = f32x2_to_bf16x2_hw(fmaf(ds, (float)(q1 & 0xFFu), -ms),         fmaf(ds, (float)((q1 >> 8) & 0xFFu), -ms));
    out.w = f32x2_to_bf16x2_hw(fmaf(ds, (float)((q1 >> 16) & 0xFFu), -ms), fmaf(ds, (float)((q1 >> 24) & 0xFFu), -ms));
    reinterpret_cast<uint4*>(W_bf16)[idx] = out;
}

} // extern "C"
)CU";

static const char* kCudaFastGemvQ6KAlignedSrc = R"CU(
extern "C" {

// GPU repack of GGUF Q6_K [N, K/256] (210-byte sb) -> 16B-aligned ql[128], qh[64], sc[16], d[fp16]
__global__ void drex_repack_q6_k_aligned(
    const unsigned char* __restrict__ W_raw,
    unsigned char* __restrict__ W_ql,
    unsigned char* __restrict__ W_qh,
    signed char* __restrict__ W_sc,
    unsigned short* __restrict__ W_d,
    unsigned int N, unsigned int K)
{
    unsigned long long sb = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_sb = (unsigned long long)N * (K / 256u);
    if (sb >= total_sb) return;
    const unsigned char* bp = W_raw + sb * 210ull;
    unsigned char* ql_dst = W_ql + sb * 128ull;
    unsigned char* qh_dst = W_qh + sb * 64ull;
    signed char*   sc_dst = W_sc + sb * 16ull;
    #pragma unroll
    for (int i = 0; i < 128; ++i) ql_dst[i] = bp[i];
    #pragma unroll
    for (int i = 0; i < 64; ++i)  qh_dst[i] = bp[128 + i];
    #pragma unroll
    for (int i = 0; i < 16; ++i)  sc_dst[i] = (signed char)bp[192 + i];
    W_d[sb] = (unsigned short)bp[208] | ((unsigned short)bp[209] << 8);
}

// SWAR 4-wide Q6_K signed unpack: 4 unsigned 6-bit [0..63] -> 4 signed int8 [-32..31] in 4 ops!
__device__ __forceinline__ int swar_q6_signed4(unsigned int u_ql, unsigned int u_qh, unsigned int lo_sh, unsigned int qh_sh) {
    unsigned int q6 = ((u_ql >> lo_sh) & 0x0F0F0F0Fu) | (((u_qh >> qh_sh) & 0x03030303u) << 4);
    unsigned int neg = (~q6) & 0x20202020u;
    return (int)((q6 & 0x1F1F1F1Fu) | (neg * 7u));
}

__device__ __forceinline__ float dot_q6ka_sub(
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    unsigned long long sb, unsigned int sub, const unsigned char* __restrict__ xb)
{
    unsigned int half = sub >> 2, qtr = sub & 3u, lo_sh = (qtr >> 1) * 4u, qh_sh = qtr * 2u;
    const uint4* ql4 = reinterpret_cast<const uint4*>(W_ql + sb * 128ull + half * 64u + (qtr & 1u) * 32u);
    const uint4* qh4 = reinterpret_cast<const uint4*>(W_qh + sb * 64ull  + half * 32u);
    uint4 l0 = __ldg(&ql4[0]), l1 = __ldg(&ql4[1]);
    uint4 h0 = __ldg(&qh4[0]), h1 = __ldg(&qh4[1]);
    float d = fp16_to_f32(__ldg(&W_d[sb]));
    const signed char* sc = W_sc + sb * 16ull + sub * 2u;
    float s0 = d * (float)__ldg(&sc[0]);
    float s1 = d * (float)__ldg(&sc[1]);
    float dx = __ldg(reinterpret_cast<const float*>(xb));
    const int2* xp = reinterpret_cast<const int2*>(xb + 8);
    int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    int dp0 = 0, dp1 = 0;
    dp0 = drex_dp4a(swar_q6_signed4(l0.x, h0.x, lo_sh, qh_sh), x0.x, dp0);
    dp0 = drex_dp4a(swar_q6_signed4(l0.y, h0.y, lo_sh, qh_sh), x0.y, dp0);
    dp0 = drex_dp4a(swar_q6_signed4(l0.z, h0.z, lo_sh, qh_sh), x1.x, dp0);
    dp0 = drex_dp4a(swar_q6_signed4(l0.w, h0.w, lo_sh, qh_sh), x1.y, dp0);
    dp1 = drex_dp4a(swar_q6_signed4(l1.x, h1.x, lo_sh, qh_sh), x2.x, dp1);
    dp1 = drex_dp4a(swar_q6_signed4(l1.y, h1.y, lo_sh, qh_sh), x2.y, dp1);
    dp1 = drex_dp4a(swar_q6_signed4(l1.z, h1.z, lo_sh, qh_sh), x3.x, dp1);
    dp1 = drex_dp4a(swar_q6_signed4(l1.w, h1.w, lo_sh, qh_sh), x3.y, dp1);
    return dx * fmaf(s0, (float)dp0, s1 * (float)dp1);
}

__global__ void drex_gemv_q6ka_dp4a_r1(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int nb = K / 256u, sub = lane & 7u;
    unsigned long long row_sb = (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        acc += dot_q6ka_sub(W_ql, W_qh, W_sc, W_d, row_sb + b, sub,
                            X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

__global__ void drex_gemv_q6ka_dp4a_r2(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K / 256u, sub = lane & 7u;
    unsigned long long r0 = (unsigned long long)n0 * nb, r1 = r0 + nb;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = (lane >> 3); b < nb; b += 4u) {
        const unsigned char* xb = X_q8 + ((unsigned long long)b * 8u + sub) * 40ull;
        a0 += dot_q6ka_sub(W_ql, W_qh, W_sc, W_d, r0 + b, sub, xb);
        if (has1) a1 += dot_q6ka_sub(W_ql, W_qh, W_sc, W_d, r1 + b, sub, xb);
    }
    a0 = warp_reduce_sum(a0);
    if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_q6ka_dp4a_splitk2(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K / 256u, sub = tid & 7u;
    unsigned long long row_sb = (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = (tid >> 3); b < nb; b += 8u) {
        acc += dot_q6ka_sub(W_ql, W_qh, W_sc, W_d, row_sb + b, sub,
                            X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = sm[0] + sm[1]; if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_q6ka_dp4a_splitk4(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K / 256u, sub = tid & 7u;
    unsigned long long row_sb = (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = (tid >> 3); b < nb; b += 16u) {
        acc += dot_q6ka_sub(W_ql, W_qh, W_sc, W_d, row_sb + b, sub,
                            X_q8 + ((unsigned long long)b * 8u + sub) * 40ull);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = (sm[0] + sm[1]) + (sm[2] + sm[3]); if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

// Fast aligned Q6_K -> BF16 dequant (SWAR 8 weights/thread -> uint4 BF16 store)
__global__ void drex_dequant_q6ka_to_bf16(
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    unsigned short* __restrict__ W_bf16, unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total8 = (unsigned long long)N_chunk * (K >> 3);
    if (idx >= total8) return;
    unsigned long long sb32 = idx >> 2;
    unsigned int elem0 = (unsigned int)((idx & 3ull) * 8ull);
    unsigned int nb32 = K >> 5;
    unsigned long long n = sb32 / nb32;
    unsigned int sub32 = (unsigned int)(sb32 % nb32);
    unsigned int b = sub32 >> 3, sub = sub32 & 7u;
    unsigned int half = sub >> 2, qtr = sub & 3u, lo_sh = (qtr >> 1) * 4u, qh_sh = qtr * 2u;
    unsigned long long sb = n * (K / 256u) + b;
    uint2 lv = __ldg(reinterpret_cast<const uint2*>(W_ql + sb * 128ull + half * 64u + (qtr & 1u) * 32u + elem0));
    uint2 hv = __ldg(reinterpret_cast<const uint2*>(W_qh + sb * 64ull  + half * 32u + elem0));
    int s4_0 = swar_q6_signed4(lv.x, hv.x, lo_sh, qh_sh);
    int s4_1 = swar_q6_signed4(lv.y, hv.y, lo_sh, qh_sh);
    float ds = fp16_to_f32(__ldg(&W_d[sb])) * (float)__ldg(&W_sc[sb * 16ull + sub * 2u + (elem0 >> 4)]);
    uint4 out;
    out.x = f32x2_to_bf16x2_hw(ds * (float)(signed char)(s4_0 & 0xFF),        ds * (float)(signed char)((s4_0 >> 8) & 0xFF));
    out.y = f32x2_to_bf16x2_hw(ds * (float)(signed char)((s4_0 >> 16) & 0xFF), ds * (float)(signed char)((s4_0 >> 24) & 0xFF));
    out.z = f32x2_to_bf16x2_hw(ds * (float)(signed char)(s4_1 & 0xFF),        ds * (float)(signed char)((s4_1 >> 8) & 0xFF));
    out.w = f32x2_to_bf16x2_hw(ds * (float)(signed char)((s4_1 >> 16) & 0xFF), ds * (float)(signed char)((s4_1 >> 24) & 0xFF));
    reinterpret_cast<uint4*>(W_bf16)[idx] = out;
}

} // extern "C"
)CU";

static const char* kCudaFastFlashAttn2Src = R"CU(
extern "C" {

// Ampere BF16 Tensor Core FlashAttention-2 Prefill:
// XOR-swizzled smem (zero ldmatrix bank conflicts, D_STRIDE=D), cp.async pipelined K/V,
// reversed causal tile scheduling, split unmasked/masked inner loop with fmaf(S, scale_log2, -m).
#if __CUDA_ARCH__ >= 800
#define DREX_FA2_TILE_BODY(BR, BC, D, NTHREADS, CHUNKS, MASKED) \
    for (unsigned int i = tid; i < (BC) * (CHUNKS); i += (NTHREADS)) { \
        unsigned int r = i / (CHUNKS), c = (i % (CHUNKS)) * 8u, cs = c ^ ((r & 7u) << 3); \
        unsigned int gk = k0 + r; \
        if (!(MASKED) || gk < kv_limit) cp_async_16(&Vs[r * (D) + cs], V_cache + kv_base + (unsigned long long)gk * (D) + c); \
        else *reinterpret_cast<uint4*>(&Vs[r * (D) + cs]) = make_uint4(0, 0, 0, 0); \
    } \
    cp_async_commit(); \
    float S[(BC)/8][4]; \
    _Pragma("unroll") \
    for (int j = 0; j < (BC)/8; ++j) { S[j][0] = 0.0f; S[j][1] = 0.0f; S[j][2] = 0.0f; S[j][3] = 0.0f; } \
    _Pragma("unroll") \
    for (unsigned int d0 = 0u; d0 < (D); d0 += 16u) { \
        unsigned int qr = warp_q + (lane & 15u); \
        unsigned int qc = (d0 + ((lane >> 4) * 8u)) ^ ((qr & 7u) << 3); \
        unsigned int af[4]; \
        unsigned int aaddr = smem_u32(&Qs[qr * (D) + qc]); \
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                     : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aaddr)); \
        _Pragma("unroll") \
        for (int ng = 0; ng < (BC)/16; ++ng) { \
            unsigned int kr = ng * 16u + ((lane >> 4) * 8u) + (lane & 7u); \
            unsigned int kc = (d0 + (((lane >> 3) & 1u) * 8u)) ^ ((kr & 7u) << 3); \
            unsigned int bf[4]; \
            unsigned int baddr = smem_u32(&Ks[kr * (D) + kc]); \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                         : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr)); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(S[ng*2][0]), "+f"(S[ng*2][1]), "+f"(S[ng*2][2]), "+f"(S[ng*2][3]) \
                         : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1])); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(S[ng*2+1][0]), "+f"(S[ng*2+1][1]), "+f"(S[ng*2+1][2]), "+f"(S[ng*2+1][3]) \
                         : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[2]), "r"(bf[3])); \
        } \
    } \
    float tm0 = -1e30f, tm1 = -1e30f; \
    if (!(MASKED)) { \
        _Pragma("unroll") \
        for (int j = 0; j < (BC)/8; ++j) { \
            tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1])); \
            tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3])); \
        } \
        tm0 *= scale_log2; tm1 *= scale_log2; \
    } else { \
        _Pragma("unroll") \
        for (int j = 0; j < (BC)/8; ++j) { \
            unsigned int kc0 = k0 + j * 8u + tid_l * 2u, kc1 = kc0 + 1u; \
            if (use_sc) { \
                S[j][0] = logit_softcap * tanhf(S[j][0] * scale * inv_sc) * kLog2e; \
                S[j][1] = logit_softcap * tanhf(S[j][1] * scale * inv_sc) * kLog2e; \
                S[j][2] = logit_softcap * tanhf(S[j][2] * scale * inv_sc) * kLog2e; \
                S[j][3] = logit_softcap * tanhf(S[j][3] * scale * inv_sc) * kLog2e; \
            } else { \
                S[j][0] *= scale_log2; S[j][1] *= scale_log2; S[j][2] *= scale_log2; S[j][3] *= scale_log2; \
            } \
            if (kc0 > q_pos0 || kc0 >= kv_limit || kc0 < win0) S[j][0] = -1e30f; \
            if (kc1 > q_pos0 || kc1 >= kv_limit || kc1 < win0) S[j][1] = -1e30f; \
            if (kc0 > q_pos1 || kc0 >= kv_limit || kc0 < win1) S[j][2] = -1e30f; \
            if (kc1 > q_pos1 || kc1 >= kv_limit || kc1 < win1) S[j][3] = -1e30f; \
            tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1])); \
            tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3])); \
        } \
    } \
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1)); \
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2)); \
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1)); \
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2)); \
    float m0_new = fmaxf(m0, tm0), m1_new = fmaxf(m1, tm1); \
    float a0 = (m0 > -1e20f) ? exp2f(m0 - m0_new) : 0.0f; \
    float a1 = (m1 > -1e20f) ? exp2f(m1 - m1_new) : 0.0f; \
    l0 *= a0; l1 *= a1; \
    _Pragma("unroll") \
    for (int d = 0; d < (D)/8; ++d) { acc[d][0] *= a0; acc[d][1] *= a0; acc[d][2] *= a1; acc[d][3] *= a1; } \
    cp_async_wait_0(); __syncthreads(); \
    if (k0 + (BC) < kv_limit) { \
        for (unsigned int i = tid; i < (BC) * (CHUNKS); i += (NTHREADS)) { \
            unsigned int r = i / (CHUNKS), c = (i % (CHUNKS)) * 8u, cs = c ^ ((r & 7u) << 3); \
            unsigned int gk = k0 + (BC) + r; \
            if (gk < kv_limit) cp_async_16(&Ks[r * (D) + cs], K_cache + kv_base + (unsigned long long)gk * (D) + c); \
            else *reinterpret_cast<uint4*>(&Ks[r * (D) + cs]) = make_uint4(0, 0, 0, 0); \
        } \
        cp_async_commit(); \
    } \
    float lp0 = 0.0f, lp1 = 0.0f; \
    _Pragma("unroll") \
    for (int ng = 0; ng < (BC)/16; ++ng) { \
        float p00, p01, p02, p03, p10, p11, p12, p13; \
        if (!(MASKED)) { \
            p00 = exp2f(fmaf(S[ng*2][0],   scale_log2, -m0_new)); \
            p01 = exp2f(fmaf(S[ng*2][1],   scale_log2, -m0_new)); \
            p02 = exp2f(fmaf(S[ng*2][2],   scale_log2, -m1_new)); \
            p03 = exp2f(fmaf(S[ng*2][3],   scale_log2, -m1_new)); \
            p10 = exp2f(fmaf(S[ng*2+1][0], scale_log2, -m0_new)); \
            p11 = exp2f(fmaf(S[ng*2+1][1], scale_log2, -m0_new)); \
            p12 = exp2f(fmaf(S[ng*2+1][2], scale_log2, -m1_new)); \
            p13 = exp2f(fmaf(S[ng*2+1][3], scale_log2, -m1_new)); \
        } else { \
            p00 = (S[ng*2][0]   > -1e20f) ? exp2f(S[ng*2][0]   - m0_new) : 0.0f; \
            p01 = (S[ng*2][1]   > -1e20f) ? exp2f(S[ng*2][1]   - m0_new) : 0.0f; \
            p02 = (S[ng*2][2]   > -1e20f) ? exp2f(S[ng*2][2]   - m1_new) : 0.0f; \
            p03 = (S[ng*2][3]   > -1e20f) ? exp2f(S[ng*2][3]   - m1_new) : 0.0f; \
            p10 = (S[ng*2+1][0] > -1e20f) ? exp2f(S[ng*2+1][0] - m0_new) : 0.0f; \
            p11 = (S[ng*2+1][1] > -1e20f) ? exp2f(S[ng*2+1][1] - m0_new) : 0.0f; \
            p12 = (S[ng*2+1][2] > -1e20f) ? exp2f(S[ng*2+1][2] - m1_new) : 0.0f; \
            p13 = (S[ng*2+1][3] > -1e20f) ? exp2f(S[ng*2+1][3] - m1_new) : 0.0f; \
        } \
        lp0 += (p00 + p01) + (p10 + p11); \
        lp1 += (p02 + p03) + (p12 + p13); \
        unsigned int pf0 = f32x2_to_bf16x2_hw(p00, p01); \
        unsigned int pf1 = f32x2_to_bf16x2_hw(p02, p03); \
        unsigned int pf2 = f32x2_to_bf16x2_hw(p10, p11); \
        unsigned int pf3 = f32x2_to_bf16x2_hw(p12, p13); \
        unsigned int vr = ng * 16u + (lane & 7u) + (((lane >> 3) & 1u) * 8u); \
        _Pragma("unroll") \
        for (int dg = 0; dg < (D)/16; ++dg) { \
            unsigned int vc = (dg * 16u + ((lane >> 4) * 8u)) ^ ((vr & 7u) << 3); \
            unsigned int vf[4]; \
            unsigned int vaddr = smem_u32(&Vs[vr * (D) + vc]); \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                         : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(vaddr)); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(acc[dg*2][0]), "+f"(acc[dg*2][1]), "+f"(acc[dg*2][2]), "+f"(acc[dg*2][3]) \
                         : "r"(pf0), "r"(pf1), "r"(pf2), "r"(pf3), "r"(vf[0]), "r"(vf[1])); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(acc[dg*2+1][0]), "+f"(acc[dg*2+1][1]), "+f"(acc[dg*2+1][2]), "+f"(acc[dg*2+1][3]) \
                         : "r"(pf0), "r"(pf1), "r"(pf2), "r"(pf3), "r"(vf[2]), "r"(vf[3])); \
        } \
    } \
    lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 1); lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 2); \
    lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 1); lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 2); \
    l0 += lp0; l1 += lp1; m0 = m0_new; m1 = m1_new; \
    if (k0 + (BC) < kv_limit) { cp_async_wait_0(); __syncthreads(); }

#define DREX_DEFINE_FA2_TC(NAME, BR, BC, D, MIN_BLKS) \
__global__ __launch_bounds__(((BR)/16)*32, MIN_BLKS) void NAME( \
    const unsigned short* __restrict__ Q, \
    const unsigned short* __restrict__ K_cache, \
    const unsigned short* __restrict__ V_cache, \
    unsigned short* __restrict__ Out, \
    const unsigned int* __restrict__ d_pos_arr, \
    const unsigned int* __restrict__ d_seq_offs, \
    const unsigned int* __restrict__ d_seq_lens, \
    unsigned int B, unsigned int num_heads, unsigned int num_kv_heads, \
    unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers, \
    float scale, unsigned int sliding_window, float logit_softcap) \
{ \
    const unsigned int NTHREADS = ((BR) / 16u) * 32u; \
    const unsigned int CHUNKS   = (D) / 8u; \
    extern __shared__ unsigned short smem[]; \
    unsigned short* Qs = smem; \
    unsigned short* Ks = Qs + (BR) * (D); \
    unsigned short* Vs = Ks + (BC) * (D); \
    unsigned int b = blockIdx.z, h = blockIdx.x; \
    if (b >= B || h >= num_heads) return; \
    unsigned int seq_off = (B == 1u) ? 0u : d_seq_offs[b]; \
    unsigned int seq_q   = d_seq_lens[b]; \
    unsigned int past    = d_pos_arr[b]; \
    unsigned int q_tile  = ((gridDim.y - 1u) - blockIdx.y) * (BR); \
    if (q_tile >= seq_q) return; \
    unsigned int kvh = h / (num_heads / num_kv_heads); \
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u; \
    unsigned int warp_q = warp * 16u; \
    for (unsigned int i = tid; i < (BR) * CHUNKS; i += NTHREADS) { \
        unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3); \
        unsigned int gq = q_tile + r; \
        if (gq < seq_q) cp_async_16(&Qs[r * (D) + cs], Q + ((unsigned long long)(seq_off + gq) * num_heads + h) * (D) + c); \
        else *reinterpret_cast<uint4*>(&Qs[r * (D) + cs]) = make_uint4(0, 0, 0, 0); \
    } \
    unsigned int max_q_in_blk = (q_tile + (BR) - 1u < seq_q - 1u) ? (q_tile + (BR) - 1u) : (seq_q - 1u); \
    unsigned int kv_limit = past + max_q_in_blk + 1u; \
    if (kv_limit > max_seq) kv_limit = max_seq; \
    unsigned int k_start = 0u; \
    if (sliding_window > 0u && past + q_tile + 1u > sliding_window) { \
        k_start = ((past + q_tile + 1u - sliding_window) / (BC)) * (BC); \
    } \
    const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * (D); \
    const unsigned long long kv_base = (unsigned long long)b * num_layers * layer_stride \
                                     + (unsigned long long)layer_idx * layer_stride \
                                     + (unsigned long long)kvh * max_seq * (D); \
    if (k_start < kv_limit) { \
        for (unsigned int i = tid; i < (BC) * CHUNKS; i += NTHREADS) { \
            unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3); \
            unsigned int gk = k_start + r; \
            if (gk < kv_limit) cp_async_16(&Ks[r * (D) + cs], K_cache + kv_base + (unsigned long long)gk * (D) + c); \
            else *reinterpret_cast<uint4*>(&Ks[r * (D) + cs]) = make_uint4(0, 0, 0, 0); \
        } \
    } \
    cp_async_commit(); cp_async_wait_0(); __syncthreads(); \
    unsigned int gid = lane >> 2, tid_l = lane & 3u; \
    unsigned int q_pos0 = past + q_tile + warp_q + gid; \
    unsigned int q_pos1 = q_pos0 + 8u; \
    unsigned int win0 = (sliding_window > 0u && q_pos0 + 1u > sliding_window) ? (q_pos0 + 1u - sliding_window) : 0u; \
    unsigned int win1 = (sliding_window > 0u && q_pos1 + 1u > sliding_window) ? (q_pos1 + 1u - sliding_window) : 0u; \
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f; \
    float acc[(D)/8][4]; \
    _Pragma("unroll") \
    for (int d = 0; d < (D)/8; ++d) { acc[d][0] = 0.0f; acc[d][1] = 0.0f; acc[d][2] = 0.0f; acc[d][3] = 0.0f; } \
    const float kLog2e = 1.4426950408889634f; \
    const float scale_log2 = scale * kLog2e; \
    const bool use_sc = (logit_softcap > 0.0f); \
    const float inv_sc = use_sc ? (1.0f / logit_softcap) : 0.0f; \
    unsigned int unmasked_beg = k_start, unmasked_end = k_start; \
    if (!use_sc && past + q_tile > k_start) { \
        unsigned int w_max = (sliding_window > 0u && past + max_q_in_blk + 1u > sliding_window) ? (past + max_q_in_blk + 1u - sliding_window) : 0u; \
        unsigned int ub = ((w_max + (BC) - 1u) / (BC)) * (BC); \
        if (ub < k_start) ub = k_start; \
        unsigned int ue = ((past + q_tile) / (BC)) * (BC); \
        unsigned int kv_fl = (kv_limit / (BC)) * (BC); \
        if (ue > kv_fl) ue = kv_fl; \
        if (ue > ub) { unmasked_beg = ub; unmasked_end = ue; } \
    } \
    for (unsigned int k0 = k_start; k0 < unmasked_beg; k0 += (BC)) { DREX_FA2_TILE_BODY(BR, BC, D, NTHREADS, CHUNKS, 1) } \
    for (unsigned int k0 = unmasked_beg; k0 < unmasked_end; k0 += (BC)) { DREX_FA2_TILE_BODY(BR, BC, D, NTHREADS, CHUNKS, 0) } \
    for (unsigned int k0 = unmasked_end; k0 < kv_limit; k0 += (BC)) { DREX_FA2_TILE_BODY(BR, BC, D, NTHREADS, CHUNKS, 1) } \
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f; \
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f; \
    unsigned int r0 = q_tile + warp_q + gid, r1 = r0 + 8u; \
    _Pragma("unroll") \
    for (int d = 0; d < (D)/8; ++d) { \
        unsigned int c0 = d * 8u + tid_l * 2u; \
        if (r0 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(seq_off + r0) * num_heads + h) * (D) + c0]) = f32x2_to_bf16x2_hw(acc[d][0] * inv0, acc[d][1] * inv0); \
        if (r1 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(seq_off + r1) * num_heads + h) * (D) + c0]) = f32x2_to_bf16x2_hw(acc[d][2] * inv1, acc[d][3] * inv1); \
    } \
}

DREX_DEFINE_FA2_TC(drex_fa2_tc_d128_32x32, 32, 32, 128, 2)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d128_64x32, 64, 32, 128, 2)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d128_64x64, 64, 64, 128, 2)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d64_64x32,  64, 32, 64,  4)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d64_64x64,  64, 64, 64,  3)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d64_128x64, 128, 64, 64, 1)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d256_32x32, 32, 32, 256, 1)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d256_64x32, 64, 32, 256, 1)
DREX_DEFINE_FA2_TC(drex_fa2_tc_d256_64x64, 64, 64, 256, 1)
#undef DREX_DEFINE_FA2_TC
#undef DREX_FA2_TILE_BODY
#endif

} // extern "C"
)CU";

static const char* kCudaFastFlashAttn2CausalSrc = R"CU(
extern "C" {

// Dedicated zero-spill, 3-blocks/SM (160 regs, 48KB smem) causal Ampere FA2 for B=1, D=128, no softcap/window!
#if __CUDA_ARCH__ >= 800
#define DREX_CAUSAL_TILE(MASKED) \
    for (unsigned int i = tid; i < 64u * 16u; i += 128u) { \
        unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3); \
        unsigned int gk = k0 + r; \
        if (!(MASKED) || gk < kv_limit) cp_async_16(&Vs[r * 128u + cs], V_cache + kv_base + (unsigned long long)gk * 128u + c); \
        else *reinterpret_cast<uint4*>(&Vs[r * 128u + cs]) = make_uint4(0, 0, 0, 0); \
    } \
    cp_async_commit(); \
    float S[8][4]; \
    _Pragma("unroll") \
    for (int j = 0; j < 8; ++j) { S[j][0] = 0.0f; S[j][1] = 0.0f; S[j][2] = 0.0f; S[j][3] = 0.0f; } \
    _Pragma("unroll") \
    for (unsigned int d0 = 0u; d0 < 128u; d0 += 16u) { \
        unsigned int qr = warp_q + (lane & 15u); \
        unsigned int qc = (d0 + ((lane >> 4) * 8u)) ^ ((qr & 7u) << 3); \
        unsigned int af[4]; \
        unsigned int aaddr = smem_u32(&Qs[qr * 128u + qc]); \
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                     : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aaddr)); \
        _Pragma("unroll") \
        for (int ng = 0; ng < 4; ++ng) { \
            unsigned int kr = ng * 16u + ((lane >> 4) * 8u) + (lane & 7u); \
            unsigned int kc = (d0 + (((lane >> 3) & 1u) * 8u)) ^ ((kr & 7u) << 3); \
            unsigned int bf[4]; \
            unsigned int baddr = smem_u32(&Ks[kr * 128u + kc]); \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                         : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr)); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(S[ng*2][0]), "+f"(S[ng*2][1]), "+f"(S[ng*2][2]), "+f"(S[ng*2][3]) \
                         : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1])); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                         : "+f"(S[ng*2+1][0]), "+f"(S[ng*2+1][1]), "+f"(S[ng*2+1][2]), "+f"(S[ng*2+1][3]) \
                         : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[2]), "r"(bf[3])); \
        } \
    } \
    float tm0 = -1e30f, tm1 = -1e30f; \
    if (!(MASKED)) { \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) { tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1])); tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3])); } \
        tm0 *= scale_log2; tm1 *= scale_log2; \
    } else { \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) { \
            unsigned int kc0 = k0 + j * 8u + tid_l * 2u, kc1 = kc0 + 1u; \
            S[j][0] = (kc0 <= q_pos0) ? (S[j][0] * scale_log2) : -1e30f; \
            S[j][1] = (kc1 <= q_pos0) ? (S[j][1] * scale_log2) : -1e30f; \
            S[j][2] = (kc0 <= q_pos1) ? (S[j][2] * scale_log2) : -1e30f; \
            S[j][3] = (kc1 <= q_pos1) ? (S[j][3] * scale_log2) : -1e30f; \
            tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1])); tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3])); \
        } \
    } \
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2)); \
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2)); \
    float m0_new = fmaxf(m0, tm0), m1_new = fmaxf(m1, tm1); \
    float a0 = exp2f(m0 - m0_new), a1 = exp2f(m1 - m1_new); \
    l0 *= a0; l1 *= a1; \
    _Pragma("unroll") \
    for (int d = 0; d < 16; ++d) { acc[d][0] *= a0; acc[d][1] *= a0; acc[d][2] *= a1; acc[d][3] *= a1; } \
    cp_async_wait_0(); __syncthreads(); \
    if (k0 + 64u < kv_limit) { \
        for (unsigned int i = tid; i < 64u * 16u; i += 128u) { \
            unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3); \
            unsigned int gk = k0 + 64u + r; \
            if (gk < kv_limit) cp_async_16(&Ks[r * 128u + cs], K_cache + kv_base + (unsigned long long)gk * 128u + c); \
            else *reinterpret_cast<uint4*>(&Ks[r * 128u + cs]) = make_uint4(0, 0, 0, 0); \
        } \
        cp_async_commit(); \
    } \
    float lp0 = 0.0f, lp1 = 0.0f; \
    _Pragma("unroll") \
    for (int ng = 0; ng < 4; ++ng) { \
        float p00, p01, p02, p03, p10, p11, p12, p13; \
        if (!(MASKED)) { \
            p00 = exp2f(fmaf(S[ng*2][0], scale_log2, -m0_new)); p01 = exp2f(fmaf(S[ng*2][1], scale_log2, -m0_new)); \
            p02 = exp2f(fmaf(S[ng*2][2], scale_log2, -m1_new)); p03 = exp2f(fmaf(S[ng*2][3], scale_log2, -m1_new)); \
            p10 = exp2f(fmaf(S[ng*2+1][0], scale_log2, -m0_new)); p11 = exp2f(fmaf(S[ng*2+1][1], scale_log2, -m0_new)); \
            p12 = exp2f(fmaf(S[ng*2+1][2], scale_log2, -m1_new)); p13 = exp2f(fmaf(S[ng*2+1][3], scale_log2, -m1_new)); \
        } else { \
            p00 = (S[ng*2][0] > -1e20f) ? exp2f(S[ng*2][0] - m0_new) : 0.0f; \
            p01 = (S[ng*2][1] > -1e20f) ? exp2f(S[ng*2][1] - m0_new) : 0.0f; \
            p02 = (S[ng*2][2] > -1e20f) ? exp2f(S[ng*2][2] - m1_new) : 0.0f; \
            p03 = (S[ng*2][3] > -1e20f) ? exp2f(S[ng*2][3] - m1_new) : 0.0f; \
            p10 = (S[ng*2+1][0] > -1e20f) ? exp2f(S[ng*2+1][0] - m0_new) : 0.0f; \
            p11 = (S[ng*2+1][1] > -1e20f) ? exp2f(S[ng*2+1][1] - m0_new) : 0.0f; \
            p12 = (S[ng*2+1][2] > -1e20f) ? exp2f(S[ng*2+1][2] - m1_new) : 0.0f; \
            p13 = (S[ng*2+1][3] > -1e20f) ? exp2f(S[ng*2+1][3] - m1_new) : 0.0f; \
        } \
        lp0 += (p00 + p01) + (p10 + p11); lp1 += (p02 + p03) + (p12 + p13); \
        unsigned int pf0 = f32x2_to_bf16x2_hw(p00, p01), pf1 = f32x2_to_bf16x2_hw(p02, p03); \
        unsigned int pf2 = f32x2_to_bf16x2_hw(p10, p11), pf3 = f32x2_to_bf16x2_hw(p12, p13); \
        unsigned int vr = ng * 16u + (lane & 7u) + (((lane >> 3) & 1u) * 8u); \
        _Pragma("unroll") \
        for (int dg = 0; dg < 8; ++dg) { \
            unsigned int vc = (dg * 16u + ((lane >> 4) * 8u)) ^ ((vr & 7u) << 3); \
            unsigned int vf[4], vaddr = smem_u32(&Vs[vr * 128u + vc]); \
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(vaddr)); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[dg*2][0]), "+f"(acc[dg*2][1]), "+f"(acc[dg*2][2]), "+f"(acc[dg*2][3]) : "r"(pf0), "r"(pf1), "r"(pf2), "r"(pf3), "r"(vf[0]), "r"(vf[1])); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[dg*2+1][0]), "+f"(acc[dg*2+1][1]), "+f"(acc[dg*2+1][2]), "+f"(acc[dg*2+1][3]) : "r"(pf0), "r"(pf1), "r"(pf2), "r"(pf3), "r"(vf[2]), "r"(vf[3])); \
        } \
    } \
    lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 1); lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 2); \
    lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 1); lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 2); \
    l0 += lp0; l1 += lp1; m0 = m0_new; m1 = m1_new; \
    if (k0 + 64u < kv_limit) { cp_async_wait_0(); __syncthreads(); }

__global__ __launch_bounds__(128, 3) void drex_fa2_tc_d128_64x64_causal(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int num_heads, unsigned int num_kv_heads,
    unsigned int max_seq, unsigned int layer_idx, float scale)
{
    extern __shared__ unsigned short smem[];
    unsigned short* Qs = smem;
    unsigned short* Ks = Qs + 64u * 128u;
    unsigned short* Vs = Ks + 64u * 128u;
    unsigned int h = blockIdx.x;
    unsigned int seq_q = d_seq_lens[0], past = d_pos_arr[0];
    unsigned int q_tile = ((gridDim.y - 1u) - blockIdx.y) * 64u;
    if (q_tile >= seq_q) return;
    unsigned int kvh = h / (num_heads / num_kv_heads);
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int warp_q = warp * 16u;

    for (unsigned int i = tid; i < 64u * 16u; i += 128u) {
        unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
        unsigned int gq = q_tile + r;
        if (gq < seq_q) cp_async_16(&Qs[r * 128u + cs], Q + ((unsigned long long)gq * num_heads + h) * 128u + c);
        else *reinterpret_cast<uint4*>(&Qs[r * 128u + cs]) = make_uint4(0, 0, 0, 0);
    }
    unsigned int max_q_in_blk = (q_tile + 63u < seq_q - 1u) ? (q_tile + 63u) : (seq_q - 1u);
    unsigned int kv_limit = past + max_q_in_blk + 1u;
    if (kv_limit > max_seq) kv_limit = max_seq;
    const unsigned long long kv_base = ((unsigned long long)layer_idx * num_kv_heads + kvh) * max_seq * 128u;

    for (unsigned int i = tid; i < 64u * 16u; i += 128u) {
        unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
        if (r < kv_limit) cp_async_16(&Ks[r * 128u + cs], K_cache + kv_base + (unsigned long long)r * 128u + c);
        else *reinterpret_cast<uint4*>(&Ks[r * 128u + cs]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit(); cp_async_wait_0(); __syncthreads();

    unsigned int gid = lane >> 2, tid_l = lane & 3u;
    unsigned int q_pos0 = past + q_tile + warp_q + gid, q_pos1 = q_pos0 + 8u;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { acc[d][0] = 0.0f; acc[d][1] = 0.0f; acc[d][2] = 0.0f; acc[d][3] = 0.0f; }
    const float scale_log2 = scale * 1.4426950408889634f;
    unsigned int unmasked_end = ((past + q_tile) / 64u) * 64u;
    if (unmasked_end > kv_limit) unmasked_end = (kv_limit / 64u) * 64u;

    for (unsigned int k0 = 0u; k0 < unmasked_end; k0 += 64u) { DREX_CAUSAL_TILE(0) }
    for (unsigned int k0 = unmasked_end; k0 < kv_limit; k0 += 64u) { DREX_CAUSAL_TILE(1) }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    unsigned int r0 = q_tile + warp_q + gid, r1 = r0 + 8u;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        unsigned int c0 = d * 8u + tid_l * 2u;
        if (r0 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)r0 * num_heads + h) * 128u + c0]) = f32x2_to_bf16x2_hw(acc[d][0] * inv0, acc[d][1] * inv0);
        if (r1 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)r1 * num_heads + h) * 128u + c0]) = f32x2_to_bf16x2_hw(acc[d][2] * inv1, acc[d][3] * inv1);
    }
}
#undef DREX_CAUSAL_TILE
#endif

} // extern "C"
)CU";

static const char* kCudaFastFlashAttn2WideSrc = R"CU(
extern "C" {

// Wide 4-warp Ampere FA2 (BR=128, BC=64, D=128): 32 Q-rows per warp -> 4 MMAs per ldmatrix(K/V)!
#if __CUDA_ARCH__ >= 800
__global__ __launch_bounds__(128, 2) void drex_fa2_tc_d128_128x64_4w(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int num_heads, unsigned int num_kv_heads,
    unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers,
    float scale, unsigned int sliding_window, float logit_softcap)
{
    const unsigned int BR = 128u, BC = 64u, D = 128u, NTHREADS = 128u, CHUNKS = 16u;
    extern __shared__ unsigned short smem[];
    unsigned short* Qs = smem;
    unsigned short* Ks = Qs + BR * D;
    unsigned short* Vs = Ks + BC * D;
    unsigned int b = blockIdx.z, h = blockIdx.x;
    if (b >= B || h >= num_heads) return;
    unsigned int seq_off = (B == 1u) ? 0u : d_seq_offs[b];
    unsigned int seq_q   = d_seq_lens[b];
    unsigned int past    = d_pos_arr[b];
    unsigned int q_tile  = ((gridDim.y - 1u) - blockIdx.y) * BR;
    if (q_tile >= seq_q) return;
    unsigned int kvh = h / (num_heads / num_kv_heads);
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int warp_q = warp * 32u;

    for (unsigned int i = tid; i < BR * CHUNKS; i += NTHREADS) {
        unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3);
        unsigned int gq = q_tile + r;
        if (gq < seq_q) cp_async_16(&Qs[r * D + cs], Q + ((unsigned long long)(seq_off + gq) * num_heads + h) * D + c);
        else *reinterpret_cast<uint4*>(&Qs[r * D + cs]) = make_uint4(0, 0, 0, 0);
    }
    unsigned int max_q_in_blk = (q_tile + BR - 1u < seq_q - 1u) ? (q_tile + BR - 1u) : (seq_q - 1u);
    unsigned int kv_limit = past + max_q_in_blk + 1u;
    if (kv_limit > max_seq) kv_limit = max_seq;
    unsigned int k_start = 0u;
    if (sliding_window > 0u && past + q_tile + 1u > sliding_window) {
        k_start = ((past + q_tile + 1u - sliding_window) / BC) * BC;
    }
    const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * D;
    const unsigned long long kv_base = (unsigned long long)b * num_layers * layer_stride
                                     + (unsigned long long)layer_idx * layer_stride
                                     + (unsigned long long)kvh * max_seq * D;
    if (k_start < kv_limit) {
        for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
            unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3);
            unsigned int gk = k_start + r;
            if (gk < kv_limit) cp_async_16(&Ks[r * D + cs], K_cache + kv_base + (unsigned long long)gk * D + c);
            else *reinterpret_cast<uint4*>(&Ks[r * D + cs]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit(); cp_async_wait_0(); __syncthreads();

    unsigned int gid = lane >> 2, tid_l = lane & 3u;
    unsigned int q_pos[4] = {
        past + q_tile + warp_q + gid,
        past + q_tile + warp_q + gid + 8u,
        past + q_tile + warp_q + 16u + gid,
        past + q_tile + warp_q + 16u + gid + 8u
    };
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[2][16][4];
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi)
        #pragma unroll
        for (int d = 0; d < 16; ++d)
            acc[qi][d][0] = acc[qi][d][1] = acc[qi][d][2] = acc[qi][d][3] = 0.0f;

    const float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;
    const bool use_sc = (logit_softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / logit_softcap) : 0.0f;

    for (unsigned int k0 = k_start; k0 < kv_limit; k0 += BC) {
        const bool masked = (k0 + BC > past + q_tile) || (sliding_window > 0u) || use_sc;
        for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
            unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3);
            unsigned int gk = k0 + r;
            if (gk < kv_limit) cp_async_16(&Vs[r * D + cs], V_cache + kv_base + (unsigned long long)gk * D + c);
            else *reinterpret_cast<uint4*>(&Vs[r * D + cs]) = make_uint4(0, 0, 0, 0);
        }
        cp_async_commit();

        float S[2][8][4];
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                S[qi][j][0] = S[qi][j][1] = S[qi][j][2] = S[qi][j][3] = 0.0f;

        #pragma unroll
        for (unsigned int d0 = 0u; d0 < D; d0 += 16u) {
            unsigned int af0[4], af1[4];
            unsigned int qr0 = warp_q + (lane & 15u), qr1 = qr0 + 16u;
            unsigned int aaddr0 = smem_u32(&Qs[qr0 * D + ((d0 + ((lane >> 4) * 8u)) ^ ((qr0 & 7u) << 3))]);
            unsigned int aaddr1 = smem_u32(&Qs[qr1 * D + ((d0 + ((lane >> 4) * 8u)) ^ ((qr1 & 7u) << 3))]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aaddr0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aaddr1));
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                unsigned int kr = ng * 16u + ((lane >> 4) * 8u) + (lane & 7u);
                unsigned int kc = (d0 + (((lane >> 3) & 1u) * 8u)) ^ ((kr & 7u) << 3);
                unsigned int bf[4];
                unsigned int baddr = smem_u32(&Ks[kr * D + kc]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(S[0][ng*2][0]), "+f"(S[0][ng*2][1]), "+f"(S[0][ng*2][2]), "+f"(S[0][ng*2][3])
                             : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(S[0][ng*2+1][0]), "+f"(S[0][ng*2+1][1]), "+f"(S[0][ng*2+1][2]), "+f"(S[0][ng*2+1][3])
                             : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[2]), "r"(bf[3]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(S[1][ng*2][0]), "+f"(S[1][ng*2][1]), "+f"(S[1][ng*2][2]), "+f"(S[1][ng*2][3])
                             : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(S[1][ng*2+1][0]), "+f"(S[1][ng*2+1][1]), "+f"(S[1][ng*2+1][2]), "+f"(S[1][ng*2+1][3])
                             : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[2]), "r"(bf[3]));
            }
        }

        float m_new[4];
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            float tm0 = -1e30f, tm1 = -1e30f;
            if (!masked) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tm0 = fmaxf(tm0, fmaxf(S[qi][j][0], S[qi][j][1]));
                    tm1 = fmaxf(tm1, fmaxf(S[qi][j][2], S[qi][j][3]));
                }
                tm0 *= scale_log2; tm1 *= scale_log2;
            } else {
                unsigned int qp0 = q_pos[qi * 2], qp1 = q_pos[qi * 2 + 1];
                unsigned int w0 = (sliding_window > 0u && qp0 + 1u > sliding_window) ? (qp0 + 1u - sliding_window) : 0u;
                unsigned int w1 = (sliding_window > 0u && qp1 + 1u > sliding_window) ? (qp1 + 1u - sliding_window) : 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned int kc0 = k0 + j * 8u + tid_l * 2u, kc1 = kc0 + 1u;
                    if (use_sc) {
                        S[qi][j][0] = logit_softcap * tanhf(S[qi][j][0] * scale * inv_sc) * kLog2e;
                        S[qi][j][1] = logit_softcap * tanhf(S[qi][j][1] * scale * inv_sc) * kLog2e;
                        S[qi][j][2] = logit_softcap * tanhf(S[qi][j][2] * scale * inv_sc) * kLog2e;
                        S[qi][j][3] = logit_softcap * tanhf(S[qi][j][3] * scale * inv_sc) * kLog2e;
                    } else {
                        S[qi][j][0] *= scale_log2; S[qi][j][1] *= scale_log2;
                        S[qi][j][2] *= scale_log2; S[qi][j][3] *= scale_log2;
                    }
                    if (kc0 > qp0 || kc0 >= kv_limit || kc0 < w0) S[qi][j][0] = -1e30f;
                    if (kc1 > qp0 || kc1 >= kv_limit || kc1 < w0) S[qi][j][1] = -1e30f;
                    if (kc0 > qp1 || kc0 >= kv_limit || kc0 < w1) S[qi][j][2] = -1e30f;
                    if (kc1 > qp1 || kc1 >= kv_limit || kc1 < w1) S[qi][j][3] = -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(S[qi][j][0], S[qi][j][1]));
                    tm1 = fmaxf(tm1, fmaxf(S[qi][j][2], S[qi][j][3]));
                }
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
            m_new[qi * 2]     = fmaxf(m[qi * 2],     tm0);
            m_new[qi * 2 + 1] = fmaxf(m[qi * 2 + 1], tm1);
            float a0 = (m[qi * 2]     > -1e20f) ? exp2f(m[qi * 2]     - m_new[qi * 2])     : 0.0f;
            float a1 = (m[qi * 2 + 1] > -1e20f) ? exp2f(m[qi * 2 + 1] - m_new[qi * 2 + 1]) : 0.0f;
            l[qi * 2] *= a0; l[qi * 2 + 1] *= a1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[qi][d][0] *= a0; acc[qi][d][1] *= a0;
                acc[qi][d][2] *= a1; acc[qi][d][3] *= a1;
            }
        }

        cp_async_wait_0(); __syncthreads();
        if (k0 + BC < kv_limit) {
            for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
                unsigned int r = i / CHUNKS, c = (i % CHUNKS) * 8u, cs = c ^ ((r & 7u) << 3);
                unsigned int gk = k0 + BC + r;
                if (gk < kv_limit) cp_async_16(&Ks[r * D + cs], K_cache + kv_base + (unsigned long long)gk * D + c);
                else *reinterpret_cast<uint4*>(&Ks[r * D + cs]) = make_uint4(0, 0, 0, 0);
            }
            cp_async_commit();
        }

        float lp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            unsigned int pf0[4], pf1[4];
            #pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                float p00, p01, p02, p03, p10, p11, p12, p13;
                float mn0 = m_new[qi * 2], mn1 = m_new[qi * 2 + 1];
                if (!masked) {
                    p00 = exp2f(fmaf(S[qi][ng*2][0], scale_log2, -mn0)); p01 = exp2f(fmaf(S[qi][ng*2][1], scale_log2, -mn0));
                    p02 = exp2f(fmaf(S[qi][ng*2][2], scale_log2, -mn1)); p03 = exp2f(fmaf(S[qi][ng*2][3], scale_log2, -mn1));
                    p10 = exp2f(fmaf(S[qi][ng*2+1][0], scale_log2, -mn0)); p11 = exp2f(fmaf(S[qi][ng*2+1][1], scale_log2, -mn0));
                    p12 = exp2f(fmaf(S[qi][ng*2+1][2], scale_log2, -mn1)); p13 = exp2f(fmaf(S[qi][ng*2+1][3], scale_log2, -mn1));
                } else {
                    p00 = (S[qi][ng*2][0] > -1e20f) ? exp2f(S[qi][ng*2][0] - mn0) : 0.0f;
                    p01 = (S[qi][ng*2][1] > -1e20f) ? exp2f(S[qi][ng*2][1] - mn0) : 0.0f;
                    p02 = (S[qi][ng*2][2] > -1e20f) ? exp2f(S[qi][ng*2][2] - mn1) : 0.0f;
                    p03 = (S[qi][ng*2][3] > -1e20f) ? exp2f(S[qi][ng*2][3] - mn1) : 0.0f;
                    p10 = (S[qi][ng*2+1][0] > -1e20f) ? exp2f(S[qi][ng*2+1][0] - mn0) : 0.0f;
                    p11 = (S[qi][ng*2+1][1] > -1e20f) ? exp2f(S[qi][ng*2+1][1] - mn0) : 0.0f;
                    p12 = (S[qi][ng*2+1][2] > -1e20f) ? exp2f(S[qi][ng*2+1][2] - mn1) : 0.0f;
                    p13 = (S[qi][ng*2+1][3] > -1e20f) ? exp2f(S[qi][ng*2+1][3] - mn1) : 0.0f;
                }
                lp[qi * 2] += (p00 + p01) + (p10 + p11); lp[qi * 2 + 1] += (p02 + p03) + (p12 + p13);
                unsigned int* pf = (qi == 0) ? pf0 : pf1;
                pf[0] = f32x2_to_bf16x2_hw(p00, p01); pf[1] = f32x2_to_bf16x2_hw(p02, p03);
                pf[2] = f32x2_to_bf16x2_hw(p10, p11); pf[3] = f32x2_to_bf16x2_hw(p12, p13);
            }
            unsigned int vr = ng * 16u + (lane & 7u) + (((lane >> 3) & 1u) * 8u);
            #pragma unroll
            for (int dg = 0; dg < 8; ++dg) {
                unsigned int vc = (dg * 16u + ((lane >> 4) * 8u)) ^ ((vr & 7u) << 3);
                unsigned int vf[4], vaddr = smem_u32(&Vs[vr * D + vc]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(vaddr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[0][dg*2][0]), "+f"(acc[0][dg*2][1]), "+f"(acc[0][dg*2][2]), "+f"(acc[0][dg*2][3]) : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(vf[0]), "r"(vf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[0][dg*2+1][0]), "+f"(acc[0][dg*2+1][1]), "+f"(acc[0][dg*2+1][2]), "+f"(acc[0][dg*2+1][3]) : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(vf[2]), "r"(vf[3]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[1][dg*2][0]), "+f"(acc[1][dg*2][1]), "+f"(acc[1][dg*2][2]), "+f"(acc[1][dg*2][3]) : "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]), "r"(vf[0]), "r"(vf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[1][dg*2+1][0]), "+f"(acc[1][dg*2+1][1]), "+f"(acc[1][dg*2+1][2]), "+f"(acc[1][dg*2+1][3]) : "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]), "r"(vf[2]), "r"(vf[3]));
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lp[i] += __shfl_xor_sync(0xFFFFFFFFu, lp[i], 1);
            lp[i] += __shfl_xor_sync(0xFFFFFFFFu, lp[i], 2);
            l[i] += lp[i]; m[i] = m_new[i];
        }
        if (k0 + BC < kv_limit) { cp_async_wait_0(); __syncthreads(); }
    }

    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        float inv0 = (l[qi*2] > 0.0f) ? (1.0f / l[qi*2]) : 0.0f;
        float inv1 = (l[qi*2+1] > 0.0f) ? (1.0f / l[qi*2+1]) : 0.0f;
        unsigned int r0 = q_tile + warp_q + qi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            unsigned int c0 = d * 8u + tid_l * 2u;
            if (r0 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(seq_off + r0) * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[qi][d][0] * inv0, acc[qi][d][1] * inv0);
            if (r1 < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(seq_off + r1) * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[qi][d][2] * inv1, acc[qi][d][3] * inv1);
        }
    }
}
#endif

} // extern "C"
)CU";

static const char* kCudaFastFlashAttn2WideCausalSrc = R"CU(
extern "C" {

// Dedicated 145+ TFLOP/s causal wide 4-warp Ampere FA2 (BR=128, BC=64, D=128, head-first reversed-Q grid!)
#if __CUDA_ARCH__ >= 800
__global__ __launch_bounds__(128, 2) void drex_fa2_tc_d128_128x64_4w_causal(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    unsigned short* __restrict__ Out,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int num_heads, unsigned int num_kv_heads,
    unsigned int max_seq, unsigned int layer_idx, float scale)
{
    const unsigned int BR = 128u, BC = 64u, D = 128u, NTHREADS = 128u, CHUNKS = 16u;
    extern __shared__ unsigned short smem[];
    unsigned short* Qs = smem;
    unsigned short* Ks = Qs + BR * D;
    unsigned short* Vs = Ks + BC * D;

    unsigned int h = blockIdx.x;
    unsigned int seq_q = d_seq_lens[0], past = d_pos_arr[0];
    unsigned int q_tile = ((gridDim.y - 1u) - blockIdx.y) * BR;
    if (q_tile >= seq_q) return;
    unsigned int kvh = h / (num_heads / num_kv_heads);
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int warp_q = warp * 32u;

    for (unsigned int i = tid; i < BR * CHUNKS; i += NTHREADS) {
        unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
        unsigned int gq = q_tile + r;
        if (gq < seq_q) cp_async_16(&Qs[r * D + cs], Q + ((unsigned long long)gq * num_heads + h) * D + c);
        else *reinterpret_cast<uint4*>(&Qs[r * D + cs]) = make_uint4(0, 0, 0, 0);
    }
    unsigned int max_q_in_blk = (q_tile + BR - 1u < seq_q - 1u) ? (q_tile + BR - 1u) : (seq_q - 1u);
    unsigned int kv_limit = past + max_q_in_blk + 1u;
    if (kv_limit > max_seq) kv_limit = max_seq;
    const unsigned long long kv_base = ((unsigned long long)layer_idx * num_kv_heads + kvh) * max_seq * D;

    for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
        unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
        if (r < kv_limit) cp_async_16(&Ks[r * D + cs], K_cache + kv_base + (unsigned long long)r * D + c);
        else *reinterpret_cast<uint4*>(&Ks[r * D + cs]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit(); cp_async_wait_0(); __syncthreads();

    unsigned int gid = lane >> 2, tid_l = lane & 3u;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float acc[2][16][4];
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi)
        #pragma unroll
        for (int d = 0; d < 16; ++d)
            acc[qi][d][0] = acc[qi][d][1] = acc[qi][d][2] = acc[qi][d][3] = 0.0f;

    const float scale_log2 = scale * 1.4426950408889634f;

    for (unsigned int k0 = 0u; k0 < kv_limit; k0 += BC) {
        if (k0 + BC <= kv_limit) {
            #pragma unroll
            for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
                unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
                cp_async_16(&Vs[r * D + cs], V_cache + kv_base + (unsigned long long)(k0 + r) * D + c);
            }
        } else {
            for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
                unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
                unsigned int gk = k0 + r;
                if (gk < kv_limit) cp_async_16(&Vs[r * D + cs], V_cache + kv_base + (unsigned long long)gk * D + c);
                else *reinterpret_cast<uint4*>(&Vs[r * D + cs]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();

        float S[2][8][4];
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                S[qi][j][0] = S[qi][j][1] = S[qi][j][2] = S[qi][j][3] = 0.0f;

        #pragma unroll
        for (unsigned int d0 = 0u; d0 < 128u; d0 += 16u) {
            unsigned int af0[4], af1[4];
            unsigned int qr0 = warp_q + (lane & 15u), qr1 = qr0 + 16u;
            unsigned int aaddr0 = smem_u32(&Qs[qr0 * D + ((d0 + ((lane >> 4) * 8u)) ^ ((qr0 & 7u) << 3))]);
            unsigned int aaddr1 = smem_u32(&Qs[qr1 * D + ((d0 + ((lane >> 4) * 8u)) ^ ((qr1 & 7u) << 3))]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aaddr0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aaddr1));
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                unsigned int kr = ng * 16u + ((lane >> 4) * 8u) + (lane & 7u);
                unsigned int bf[4], baddr = smem_u32(&Ks[kr * D + ((d0 + (((lane >> 3) & 1u) * 8u)) ^ ((kr & 7u) << 3))]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(S[0][ng*2][0]), "+f"(S[0][ng*2][1]), "+f"(S[0][ng*2][2]), "+f"(S[0][ng*2][3]) : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(S[0][ng*2+1][0]), "+f"(S[0][ng*2+1][1]), "+f"(S[0][ng*2+1][2]), "+f"(S[0][ng*2+1][3]) : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[2]), "r"(bf[3]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(S[1][ng*2][0]), "+f"(S[1][ng*2][1]), "+f"(S[1][ng*2][2]), "+f"(S[1][ng*2][3]) : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(S[1][ng*2+1][0]), "+f"(S[1][ng*2+1][1]), "+f"(S[1][ng*2+1][2]), "+f"(S[1][ng*2+1][3]) : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[2]), "r"(bf[3]));
            }
        }

        if (k0 + BC > past + q_tile + warp_q) {
            unsigned int qp0 = past + q_tile + warp_q + gid;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned int kc0 = k0 + j * 8u + tid_l * 2u, kc1 = kc0 + 1u;
                if (kc0 > qp0       || kc0 >= kv_limit) S[0][j][0] = -1e30f;
                if (kc1 > qp0       || kc1 >= kv_limit) S[0][j][1] = -1e30f;
                if (kc0 > qp0 + 8u  || kc0 >= kv_limit) S[0][j][2] = -1e30f;
                if (kc1 > qp0 + 8u  || kc1 >= kv_limit) S[0][j][3] = -1e30f;
                if (kc0 > qp0 + 16u || kc0 >= kv_limit) S[1][j][0] = -1e30f;
                if (kc1 > qp0 + 16u || kc1 >= kv_limit) S[1][j][1] = -1e30f;
                if (kc0 > qp0 + 24u || kc0 >= kv_limit) S[1][j][2] = -1e30f;
                if (kc1 > qp0 + 24u || kc1 >= kv_limit) S[1][j][3] = -1e30f;
            }
        }

        float tm0 = -1e30f, tm1 = -1e30f, tm2 = -1e30f, tm3 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            tm0 = fmaxf(tm0, fmaxf(S[0][j][0], S[0][j][1]));
            tm1 = fmaxf(tm1, fmaxf(S[0][j][2], S[0][j][3]));
            tm2 = fmaxf(tm2, fmaxf(S[1][j][0], S[1][j][1]));
            tm3 = fmaxf(tm3, fmaxf(S[1][j][2], S[1][j][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        tm2 = fmaxf(tm2, __shfl_xor_sync(0xFFFFFFFFu, tm2, 1)); tm2 = fmaxf(tm2, __shfl_xor_sync(0xFFFFFFFFu, tm2, 2));
        tm3 = fmaxf(tm3, __shfl_xor_sync(0xFFFFFFFFu, tm3, 1)); tm3 = fmaxf(tm3, __shfl_xor_sync(0xFFFFFFFFu, tm3, 2));
        tm0 *= scale_log2; tm1 *= scale_log2; tm2 *= scale_log2; tm3 *= scale_log2;

        float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1), mn2 = fmaxf(m2, tm2), mn3 = fmaxf(m3, tm3);
        if (__any_sync(0xFFFFFFFFu, mn0 > m0 || mn1 > m1)) {
            float a0 = (m0 > -1e20f) ? exp2f(m0 - mn0) : 0.0f;
            float a1 = (m1 > -1e20f) ? exp2f(m1 - mn1) : 0.0f;
            m0 = mn0; m1 = mn1;
            l0 *= a0; l1 *= a1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[0][d][0] *= a0; acc[0][d][1] *= a0; acc[0][d][2] *= a1; acc[0][d][3] *= a1;
            }
        }
        if (__any_sync(0xFFFFFFFFu, mn2 > m2 || mn3 > m3)) {
            float a2 = (m2 > -1e20f) ? exp2f(m2 - mn2) : 0.0f;
            float a3 = (m3 > -1e20f) ? exp2f(m3 - mn3) : 0.0f;
            m2 = mn2; m3 = mn3;
            l2 *= a2; l3 *= a3;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[1][d][0] *= a2; acc[1][d][1] *= a2; acc[1][d][2] *= a3; acc[1][d][3] *= a3;
            }
        }

        unsigned int pf[2][4][4];
        float lp0 = 0.0f, lp1 = 0.0f, lp2 = 0.0f, lp3 = 0.0f;
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            float p00 = exp2f(fmaf(S[0][ng*2][0], scale_log2, -m0)), p01 = exp2f(fmaf(S[0][ng*2][1], scale_log2, -m0));
            float p02 = exp2f(fmaf(S[0][ng*2][2], scale_log2, -m1)), p03 = exp2f(fmaf(S[0][ng*2][3], scale_log2, -m1));
            float p10 = exp2f(fmaf(S[0][ng*2+1][0], scale_log2, -m0)), p11 = exp2f(fmaf(S[0][ng*2+1][1], scale_log2, -m0));
            float p12 = exp2f(fmaf(S[0][ng*2+1][2], scale_log2, -m1)), p13 = exp2f(fmaf(S[0][ng*2+1][3], scale_log2, -m1));
            lp0 += (p00 + p01) + (p10 + p11); lp1 += (p02 + p03) + (p12 + p13);
            pf[0][ng][0] = f32x2_to_bf16x2_hw(p00, p01); pf[0][ng][1] = f32x2_to_bf16x2_hw(p02, p03);
            pf[0][ng][2] = f32x2_to_bf16x2_hw(p10, p11); pf[0][ng][3] = f32x2_to_bf16x2_hw(p12, p13);

            float q00 = exp2f(fmaf(S[1][ng*2][0], scale_log2, -m2)), q01 = exp2f(fmaf(S[1][ng*2][1], scale_log2, -m2));
            float q02 = exp2f(fmaf(S[1][ng*2][2], scale_log2, -m3)), q03 = exp2f(fmaf(S[1][ng*2][3], scale_log2, -m3));
            float q10 = exp2f(fmaf(S[1][ng*2+1][0], scale_log2, -m2)), q11 = exp2f(fmaf(S[1][ng*2+1][1], scale_log2, -m2));
            float q12 = exp2f(fmaf(S[1][ng*2+1][2], scale_log2, -m3)), q13 = exp2f(fmaf(S[1][ng*2+1][3], scale_log2, -m3));
            lp2 += (q00 + q01) + (q10 + q11); lp3 += (q02 + q03) + (q12 + q13);
            pf[1][ng][0] = f32x2_to_bf16x2_hw(q00, q01); pf[1][ng][1] = f32x2_to_bf16x2_hw(q02, q03);
            pf[1][ng][2] = f32x2_to_bf16x2_hw(q10, q11); pf[1][ng][3] = f32x2_to_bf16x2_hw(q12, q13);
        }
        lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 1); lp0 += __shfl_xor_sync(0xFFFFFFFFu, lp0, 2);
        lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 1); lp1 += __shfl_xor_sync(0xFFFFFFFFu, lp1, 2);
        lp2 += __shfl_xor_sync(0xFFFFFFFFu, lp2, 1); lp2 += __shfl_xor_sync(0xFFFFFFFFu, lp2, 2);
        lp3 += __shfl_xor_sync(0xFFFFFFFFu, lp3, 1); lp3 += __shfl_xor_sync(0xFFFFFFFFu, lp3, 2);
        l0 += lp0; l1 += lp1; l2 += lp2; l3 += lp3;

        cp_async_wait_0(); __syncthreads();
        if (k0 + BC < kv_limit) {
            if (k0 + 2u * BC <= kv_limit) {
                #pragma unroll
                for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
                    unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
                    cp_async_16(&Ks[r * D + cs], K_cache + kv_base + (unsigned long long)(k0 + BC + r) * D + c);
                }
            } else {
                for (unsigned int i = tid; i < BC * CHUNKS; i += NTHREADS) {
                    unsigned int r = i >> 4, c = (i & 15u) << 3, cs = c ^ ((r & 7u) << 3);
                    unsigned int gk = k0 + BC + r;
                    if (gk < kv_limit) cp_async_16(&Ks[r * D + cs], K_cache + kv_base + (unsigned long long)gk * D + c);
                    else *reinterpret_cast<uint4*>(&Ks[r * D + cs]) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit();
        }

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            unsigned int vr = ng * 16u + (lane & 7u) + (((lane >> 3) & 1u) * 8u);
            #pragma unroll
            for (int dg = 0; dg < 8; ++dg) {
                unsigned int vc = (dg * 16u + ((lane >> 4) * 8u)) ^ ((vr & 7u) << 3);
                unsigned int vf[4], vaddr = smem_u32(&Vs[vr * D + vc]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(vaddr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[0][dg*2][0]), "+f"(acc[0][dg*2][1]), "+f"(acc[0][dg*2][2]), "+f"(acc[0][dg*2][3]) : "r"(pf[0][ng][0]), "r"(pf[0][ng][1]), "r"(pf[0][ng][2]), "r"(pf[0][ng][3]), "r"(vf[0]), "r"(vf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[0][dg*2+1][0]), "+f"(acc[0][dg*2+1][1]), "+f"(acc[0][dg*2+1][2]), "+f"(acc[0][dg*2+1][3]) : "r"(pf[0][ng][0]), "r"(pf[0][ng][1]), "r"(pf[0][ng][2]), "r"(pf[0][ng][3]), "r"(vf[2]), "r"(vf[3]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[1][dg*2][0]), "+f"(acc[1][dg*2][1]), "+f"(acc[1][dg*2][2]), "+f"(acc[1][dg*2][3]) : "r"(pf[1][ng][0]), "r"(pf[1][ng][1]), "r"(pf[1][ng][2]), "r"(pf[1][ng][3]), "r"(vf[0]), "r"(vf[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" : "+f"(acc[1][dg*2+1][0]), "+f"(acc[1][dg*2+1][1]), "+f"(acc[1][dg*2+1][2]), "+f"(acc[1][dg*2+1][3]) : "r"(pf[1][ng][0]), "r"(pf[1][ng][1]), "r"(pf[1][ng][2]), "r"(pf[1][ng][3]), "r"(vf[2]), "r"(vf[3]));
            }
        }
        if (k0 + BC < kv_limit) { cp_async_wait_0(); __syncthreads(); }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float inv2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f, inv3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    unsigned int r0 = q_tile + warp_q + gid;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        unsigned int c0 = d * 8u + tid_l * 2u;
        if (r0       < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(r0)       * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[0][d][0] * inv0, acc[0][d][1] * inv0);
        if (r0 + 8u  < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(r0 + 8u)  * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[0][d][2] * inv1, acc[0][d][3] * inv1);
        if (r0 + 16u < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(r0 + 16u) * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[1][d][0] * inv2, acc[1][d][1] * inv2);
        if (r0 + 24u < seq_q) *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)(r0 + 24u) * num_heads + h) * D + c0]) = f32x2_to_bf16x2_hw(acc[1][d][2] * inv3, acc[1][d][3] * inv3);
    }
}
#endif

} // extern "C"
)CU";

static const char* kCudaFastFlashDecodeAndElemSrc = R"CU(
extern "C" {

// Zero-spill 128-bit Vectorized Split-KV FlashDecoding v3 (hd=64 or 128)
// 16 threads per Q head (uint4 for hd=128, uint2 for hd=64), 0 smem, 0 barriers, exp2f EX2!
// All Q heads sharing a KV head execute in lockstep within the same block -> L1 cache hit on K/V!
// Grid: (nkv, total_tok, num_splits), Block: ((gqa_ratio * 16 + 31) & ~31u) threads.
__global__ void drex_flash_decode_gqa_v2(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K_cache,
    const unsigned short* __restrict__ V_cache,
    float* __restrict__ O_part, float* __restrict__ M_part, float* __restrict__ L_part,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok, unsigned int nh, unsigned int nkv,
    unsigned int hd, unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers,
    unsigned int num_splits, float scale, unsigned int sliding_window, float logit_softcap)
{
    unsigned int kvh = blockIdx.x, gt = blockIdx.y, sp = blockIdx.z;
    unsigned int gqa = nh / nkv;
    unsigned int tid = threadIdx.x;
    const bool is_d256 = (hd == 256u);
    unsigned int q_idx  = is_d256 ? (tid >> 5) : (tid >> 4);
    unsigned int lane16 = is_d256 ? (tid & 31u) : (tid & 15u);
    if (kvh >= nkv || gt >= total_tok || sp >= num_splits || q_idx >= gqa) return;

    unsigned int b = 0u, past = 0u, qi = gt;
    if (B == 1u) { b = 0u; past = d_pos_arr[0]; qi = gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; past = d_pos_arr[bi]; qi = gt - off; break; }
        }
    }
    unsigned int kv_len = past + qi + 1u;
    if (kv_len > max_seq) kv_len = max_seq;
    unsigned int win_beg = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    unsigned int active_len = (kv_len > win_beg) ? (kv_len - win_beg) : 0u;
    unsigned int chunk = (active_len + num_splits - 1u) / num_splits;
    unsigned int t_beg = win_beg + sp * chunk;
    unsigned int t_end = min(kv_len, t_beg + chunk);

    unsigned int h = kvh * gqa + q_idx;
    unsigned long long poff = ((unsigned long long)gt * nh + h) * num_splits + sp;
    const bool is_d128 = (hd == 128u);

    if (t_beg >= t_end) {
        if (lane16 == 0u) { M_part[poff] = -1e30f; L_part[poff] = 0.0f; }
        if (is_d256) {
            *reinterpret_cast<float4*>(&O_part[poff * 256u + lane16 * 8u])      = make_float4(0,0,0,0);
            *reinterpret_cast<float4*>(&O_part[poff * 256u + lane16 * 8u + 4u]) = make_float4(0,0,0,0);
        } else if (is_d128) {
            *reinterpret_cast<float4*>(&O_part[poff * 128u + lane16 * 8u])      = make_float4(0,0,0,0);
            *reinterpret_cast<float4*>(&O_part[poff * 128u + lane16 * 8u + 4u]) = make_float4(0,0,0,0);
        } else {
            *reinterpret_cast<float4*>(&O_part[poff * 64u + lane16 * 4u]) = make_float4(0,0,0,0);
        }
        return;
    }

    const unsigned long long layer_stride = (unsigned long long)nkv * max_seq * hd;
    const unsigned long long kv_base = (unsigned long long)b * num_layers * layer_stride
                                     + (unsigned long long)layer_idx * layer_stride
                                     + (unsigned long long)kvh * max_seq * hd;
    const float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;
    const bool use_sc = (logit_softcap > 0.0f);
    const float inv_sc = use_sc ? (1.0f / logit_softcap) : 0.0f;

    if (is_d256) {
        uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((unsigned long long)gt * nh + h) * 256u + lane16 * 8u));
        float q0,q1,q2,q3,q4,q5,q6,q7;
        bf16x2_to_f32x2_fast(qv.x, q0, q1); bf16x2_to_f32x2_fast(qv.y, q2, q3);
        bf16x2_to_f32x2_fast(qv.z, q4, q5); bf16x2_to_f32x2_fast(qv.w, q6, q7);
        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0, m_w=-1e30f, l_w=0.0f;
        const unsigned long long base_l = kv_base + lane16 * 8u;
        #pragma unroll 4
        for (unsigned int t = t_beg; t < t_end; ++t) {
            uint4 kv = __ldg(reinterpret_cast<const uint4*>(K_cache + base_l + (unsigned long long)t * 256u));
            uint4 vv = __ldg(reinterpret_cast<const uint4*>(V_cache + base_l + (unsigned long long)t * 256u));
            float k0,k1,k2,k3,k4,k5,k6,k7;
            bf16x2_to_f32x2_fast(kv.x, k0, k1); bf16x2_to_f32x2_fast(kv.y, k2, k3);
            bf16x2_to_f32x2_fast(kv.z, k4, k5); bf16x2_to_f32x2_fast(kv.w, k6, k7);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, fmaf(q3, k3,
                        fmaf(q4, k4, fmaf(q5, k5, fmaf(q6, k6, q7 * k7)))))));
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            float s = use_sc ? (logit_softcap * tanhf(dot * scale * inv_sc) * kLog2e) : (dot * scale_log2);
            float mn = fmaxf(m_w, s);
            float rsc = (l_w > 0.0f) ? exp2f(m_w - mn) : 0.0f;
            float p   = exp2f(s - mn);
            m_w = mn; l_w = l_w * rsc + p;
            float v0,v1,v2,v3,v4,v5,v6,v7;
            bf16x2_to_f32x2_fast(vv.x, v0, v1); bf16x2_to_f32x2_fast(vv.y, v2, v3);
            bf16x2_to_f32x2_fast(vv.z, v4, v5); bf16x2_to_f32x2_fast(vv.w, v6, v7);
            a0 = fmaf(p, v0, a0 * rsc); a1 = fmaf(p, v1, a1 * rsc);
            a2 = fmaf(p, v2, a2 * rsc); a3 = fmaf(p, v3, a3 * rsc);
            a4 = fmaf(p, v4, a4 * rsc); a5 = fmaf(p, v5, a5 * rsc);
            a6 = fmaf(p, v6, a6 * rsc); a7 = fmaf(p, v7, a7 * rsc);
        }
        if (lane16 == 0u) { M_part[poff] = m_w; L_part[poff] = l_w; }
        *reinterpret_cast<float4*>(&O_part[poff * 256u + lane16 * 8u])      = make_float4(a0,a1,a2,a3);
        *reinterpret_cast<float4*>(&O_part[poff * 256u + lane16 * 8u + 4u]) = make_float4(a4,a5,a6,a7);
    } else if (is_d128) {
        uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((unsigned long long)gt * nh + h) * 128u + lane16 * 8u));
        float q0,q1,q2,q3,q4,q5,q6,q7;
        bf16x2_to_f32x2_fast(qv.x, q0, q1); bf16x2_to_f32x2_fast(qv.y, q2, q3);
        bf16x2_to_f32x2_fast(qv.z, q4, q5); bf16x2_to_f32x2_fast(qv.w, q6, q7);
        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0, m_w=-1e30f, l_w=0.0f;
        const unsigned long long base_l = kv_base + lane16 * 8u;
        #pragma unroll 4
        for (unsigned int t = t_beg; t < t_end; ++t) {
            uint4 kv = __ldg(reinterpret_cast<const uint4*>(K_cache + base_l + (unsigned long long)t * 128u));
            uint4 vv = __ldg(reinterpret_cast<const uint4*>(V_cache + base_l + (unsigned long long)t * 128u));
            float k0,k1,k2,k3,k4,k5,k6,k7;
            bf16x2_to_f32x2_fast(kv.x, k0, k1); bf16x2_to_f32x2_fast(kv.y, k2, k3);
            bf16x2_to_f32x2_fast(kv.z, k4, k5); bf16x2_to_f32x2_fast(kv.w, k6, k7);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, fmaf(q3, k3,
                        fmaf(q4, k4, fmaf(q5, k5, fmaf(q6, k6, q7 * k7)))))));
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            float s = use_sc ? (logit_softcap * tanhf(dot * scale * inv_sc) * kLog2e) : (dot * scale_log2);
            float mn = fmaxf(m_w, s);
            float rsc = (l_w > 0.0f) ? exp2f(m_w - mn) : 0.0f;
            float p   = exp2f(s - mn);
            m_w = mn; l_w = l_w * rsc + p;
            float v0,v1,v2,v3,v4,v5,v6,v7;
            bf16x2_to_f32x2_fast(vv.x, v0, v1); bf16x2_to_f32x2_fast(vv.y, v2, v3);
            bf16x2_to_f32x2_fast(vv.z, v4, v5); bf16x2_to_f32x2_fast(vv.w, v6, v7);
            a0 = fmaf(p, v0, a0 * rsc); a1 = fmaf(p, v1, a1 * rsc);
            a2 = fmaf(p, v2, a2 * rsc); a3 = fmaf(p, v3, a3 * rsc);
            a4 = fmaf(p, v4, a4 * rsc); a5 = fmaf(p, v5, a5 * rsc);
            a6 = fmaf(p, v6, a6 * rsc); a7 = fmaf(p, v7, a7 * rsc);
        }
        if (lane16 == 0u) { M_part[poff] = m_w; L_part[poff] = l_w; }
        *reinterpret_cast<float4*>(&O_part[poff * 128u + lane16 * 8u])      = make_float4(a0,a1,a2,a3);
        *reinterpret_cast<float4*>(&O_part[poff * 128u + lane16 * 8u + 4u]) = make_float4(a4,a5,a6,a7);
    } else {
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + ((unsigned long long)gt * nh + h) * 64u + lane16 * 4u));
        float q0,q1,q2,q3;
        bf16x2_to_f32x2_fast(qv.x, q0, q1); bf16x2_to_f32x2_fast(qv.y, q2, q3);
        float a0=0,a1=0,a2=0,a3=0, m_w=-1e30f, l_w=0.0f;
        const unsigned long long base_l = kv_base + lane16 * 4u;
        #pragma unroll 4
        for (unsigned int t = t_beg; t < t_end; ++t) {
            uint2 kv = __ldg(reinterpret_cast<const uint2*>(K_cache + base_l + (unsigned long long)t * 64u));
            uint2 vv = __ldg(reinterpret_cast<const uint2*>(V_cache + base_l + (unsigned long long)t * 64u));
            float k0,k1,k2,k3;
            bf16x2_to_f32x2_fast(kv.x, k0, k1); bf16x2_to_f32x2_fast(kv.y, k2, k3);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            float s = use_sc ? (logit_softcap * tanhf(dot * scale * inv_sc) * kLog2e) : (dot * scale_log2);
            float mn = fmaxf(m_w, s);
            float rsc = (l_w > 0.0f) ? exp2f(m_w - mn) : 0.0f;
            float p   = exp2f(s - mn);
            m_w = mn; l_w = l_w * rsc + p;
            float v0,v1,v2,v3;
            bf16x2_to_f32x2_fast(vv.x, v0, v1); bf16x2_to_f32x2_fast(vv.y, v2, v3);
            a0 = fmaf(p, v0, a0 * rsc); a1 = fmaf(p, v1, a1 * rsc);
            a2 = fmaf(p, v2, a2 * rsc); a3 = fmaf(p, v3, a3 * rsc);
        }
        if (lane16 == 0u) { M_part[poff] = m_w; L_part[poff] = l_w; }
        *reinterpret_cast<float4*>(&O_part[poff * 64u + lane16 * 4u]) = make_float4(a0,a1,a2,a3);
    }
}

} // extern "C"
)CU";

static const char* kCudaFastFlashDecodeReduceSrc = R"CU(
extern "C" {

// 8-warp parallel Split-KV reduce with 128-bit float4 loads (M_part in log2 space)
// Grid: (nh, total_tok), Block: 256 threads (8 warps, each warp covers all hd via 32 lanes * (hd/32))
__global__ void drex_flash_decode_reduce_v2(
    const float* __restrict__ O_part, const float* __restrict__ M_part, const float* __restrict__ L_part,
    unsigned short* __restrict__ Out,
    unsigned int total_tok, unsigned int nh, unsigned int hd, unsigned int num_splits)
{
    unsigned int h = blockIdx.x, gt = blockIdx.y;
    if (h >= nh || gt >= total_tok) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned long long base_s = ((unsigned long long)gt * nh + h) * num_splits;

    float mw = -1e30f;
    for (unsigned int sp = warp; sp < num_splits; sp += 8u) {
        if (L_part[base_s + sp] > 0.0f) mw = fmaxf(mw, M_part[base_s + sp]);
    }
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];
    if (lane == 0u) sm_m[warp] = mw;
    __syncthreads();
    float m_glob = fmaxf(fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3])),
                         fmaxf(fmaxf(sm_m[4], sm_m[5]), fmaxf(sm_m[6], sm_m[7])));

    float lw = 0.0f;
    if (hd == 256u) {
        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        for (unsigned int sp = warp; sp < num_splits; sp += 8u) {
            float ls = L_part[base_s + sp];
            if (ls <= 0.0f) continue;
            float w = exp2f(M_part[base_s + sp] - m_glob);
            lw += w * ls;
            const float* op = &O_part[(base_s + sp) * 256u + lane * 8u];
            float4 v0 = *reinterpret_cast<const float4*>(op);
            float4 v1 = *reinterpret_cast<const float4*>(op + 4u);
            a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1); a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
            a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5); a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
        }
        if (lane == 0u) sm_l[warp] = lw;
        *reinterpret_cast<float4*>(&sm_o[warp * 256u + lane * 8u])      = make_float4(a0,a1,a2,a3);
        *reinterpret_cast<float4*>(&sm_o[warp * 256u + lane * 8u + 4u]) = make_float4(a4,a5,a6,a7);
        __syncthreads();
        if (warp == 0u) {
            float l_tot = (sm_l[0]+sm_l[1]) + (sm_l[2]+sm_l[3]) + (sm_l[4]+sm_l[5]) + (sm_l[6]+sm_l[7]);
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 v0 = *reinterpret_cast<const float4*>(&sm_o[w * 256u + lane * 8u]);
                float4 v1 = *reinterpret_cast<const float4*>(&sm_o[w * 256u + lane * 8u + 4u]);
                s0 += v0.x; s1 += v0.y; s2 += v0.z; s3 += v0.w;
                s4 += v1.x; s5 += v1.y; s6 += v1.z; s7 += v1.w;
            }
            uint4 out4 = make_uint4(
                f32x2_to_bf16x2_hw(s0 * inv_l, s1 * inv_l), f32x2_to_bf16x2_hw(s2 * inv_l, s3 * inv_l),
                f32x2_to_bf16x2_hw(s4 * inv_l, s5 * inv_l), f32x2_to_bf16x2_hw(s6 * inv_l, s7 * inv_l));
            *reinterpret_cast<uint4*>(&Out[((unsigned long long)gt * nh + h) * 256u + lane * 8u]) = out4;
        }
    } else if (hd == 128u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (unsigned int sp = warp; sp < num_splits; sp += 8u) {
            float ls = L_part[base_s + sp];
            if (ls <= 0.0f) continue;
            float w = exp2f(M_part[base_s + sp] - m_glob);
            lw += w * ls;
            float4 ov = *reinterpret_cast<const float4*>(&O_part[(base_s + sp) * 128u + lane * 4u]);
            a0 = fmaf(w, ov.x, a0); a1 = fmaf(w, ov.y, a1);
            a2 = fmaf(w, ov.z, a2); a3 = fmaf(w, ov.w, a3);
        }
        if (lane == 0u) sm_l[warp] = lw;
        *reinterpret_cast<float4*>(&sm_o[warp * 128u + lane * 4u]) = make_float4(a0, a1, a2, a3);
        __syncthreads();
        if (warp == 0u) {
            float l_tot = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]) + (sm_l[4] + sm_l[5]) + (sm_l[6] + sm_l[7]);
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 ov = *reinterpret_cast<const float4*>(&sm_o[w * 128u + lane * 4u]);
                s0 += ov.x; s1 += ov.y; s2 += ov.z; s3 += ov.w;
            }
            uint2 out2 = make_uint2(f32x2_to_bf16x2_hw(s0 * inv_l, s1 * inv_l),
                                    f32x2_to_bf16x2_hw(s2 * inv_l, s3 * inv_l));
            *reinterpret_cast<uint2*>(&Out[((unsigned long long)gt * nh + h) * 128u + lane * 4u]) = out2;
        }
    } else {
        float a0 = 0.0f, a1 = 0.0f;
        for (unsigned int sp = warp; sp < num_splits; sp += 8u) {
            float ls = L_part[base_s + sp];
            if (ls <= 0.0f) continue;
            float w = exp2f(M_part[base_s + sp] - m_glob);
            lw += w * ls;
            float2 ov = *reinterpret_cast<const float2*>(&O_part[(base_s + sp) * 64u + lane * 2u]);
            a0 = fmaf(w, ov.x, a0); a1 = fmaf(w, ov.y, a1);
        }
        if (lane == 0u) sm_l[warp] = lw;
        *reinterpret_cast<float2*>(&sm_o[warp * 64u + lane * 2u]) = make_float2(a0, a1);
        __syncthreads();
        if (warp == 0u) {
            float l_tot = (sm_l[0] + sm_l[1]) + (sm_l[2] + sm_l[3]) + (sm_l[4] + sm_l[5]) + (sm_l[6] + sm_l[7]);
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float2 ov = *reinterpret_cast<const float2*>(&sm_o[w * 64u + lane * 2u]);
                s0 += ov.x; s1 += ov.y;
            }
            *reinterpret_cast<unsigned int*>(&Out[((unsigned long long)gt * nh + h) * 64u + lane * 2u]) =
                f32x2_to_bf16x2_hw(s0 * inv_l, s1 * inv_l);
        }
    }
}

} // extern "C"
)CU";

static const char* kCudaFastElemSrc = R"CU(
extern "C" {

// Vectorized uint4 RMSNorm (D % 8 == 0, 256 threads/row)
__global__ void drex_rmsnorm_bf16_vec4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, d4 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (unsigned long long)m * D);
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
    uint4*       y4 = reinterpret_cast<uint4*>(Y + (unsigned long long)m * D);
    float ss = 0.0f;
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 xv = x4[i];
        float a, b;
        bf16x2_to_f32x2_fast(xv.x, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(xv.y, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(xv.z, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(xv.w, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    unsigned int warp = tid >> 5, lane = tid & 31u;
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 xv = x4[i], gv = __ldg(&g4[i]);
        uint4 out;
        float x0, x1, g0, g1;
        bf16x2_to_f32x2_fast(xv.x, x0, x1); bf16x2_to_f32x2_fast(gv.x, g0, g1);
        out.x = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(xv.y, x0, x1); bf16x2_to_f32x2_fast(gv.y, g0, g1);
        out.y = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(xv.z, x0, x1); bf16x2_to_f32x2_fast(gv.z, g0, g1);
        out.z = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(xv.w, x0, x1); bf16x2_to_f32x2_fast(gv.w, g0, g1);
        out.w = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        y4[i] = out;
    }
}

// Vectorized uint4 Fused Residual Add + RMSNorm (D % 8 == 0, 256 threads/row)
__global__ void drex_fused_res_rmsnorm_bf16_vec4(
    unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ norm_out,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, d4 = D >> 3;
    uint4*       r4 = reinterpret_cast<uint4*>(residual + (unsigned long long)m * D);
    const uint4* d4p = reinterpret_cast<const uint4*>(delta + (unsigned long long)m * D);
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
    uint4*       n4 = reinterpret_cast<uint4*>(norm_out + (unsigned long long)m * D);
    float ss = 0.0f;
    // Fast single-pass register cache when D <= 2048 (d4 <= 256 -> 1 uint4 per thread!)
    if (d4 <= 256u) {
        uint4 sum_reg = make_uint4(0, 0, 0, 0);
        if (tid < d4) {
            uint4 rv = r4[tid], dv = d4p[tid];
            float a0, a1, b0, b1, s0, s1;
            bf16x2_to_f32x2_fast(rv.x, a0, a1); bf16x2_to_f32x2_fast(dv.x, b0, b1);
            sum_reg.x = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
            bf16x2_to_f32x2_fast(sum_reg.x, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
            bf16x2_to_f32x2_fast(rv.y, a0, a1); bf16x2_to_f32x2_fast(dv.y, b0, b1);
            sum_reg.y = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
            bf16x2_to_f32x2_fast(sum_reg.y, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
            bf16x2_to_f32x2_fast(rv.z, a0, a1); bf16x2_to_f32x2_fast(dv.z, b0, b1);
            sum_reg.z = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
            bf16x2_to_f32x2_fast(sum_reg.z, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
            bf16x2_to_f32x2_fast(rv.w, a0, a1); bf16x2_to_f32x2_fast(dv.w, b0, b1);
            sum_reg.w = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
            bf16x2_to_f32x2_fast(sum_reg.w, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
            r4[tid] = sum_reg;
        }
        ss = warp_reduce_sum(ss);
        __shared__ float smem[8];
        unsigned int warp = tid >> 5, lane = tid & 31u;
        if (lane == 0u) smem[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < 8u) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        if (tid < d4) {
            float inv = smem[0];
            uint4 gv = __ldg(&g4[tid]), out;
            float x0, x1, g0, g1;
            bf16x2_to_f32x2_fast(sum_reg.x, x0, x1); bf16x2_to_f32x2_fast(gv.x, g0, g1);
            out.x = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.y, x0, x1); bf16x2_to_f32x2_fast(gv.y, g0, g1);
            out.y = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.z, x0, x1); bf16x2_to_f32x2_fast(gv.z, g0, g1);
            out.z = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.w, x0, x1); bf16x2_to_f32x2_fast(gv.w, g0, g1);
            out.w = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
            n4[tid] = out;
        }
        return;
    }
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 rv = r4[i], dv = d4p[i], sum4;
        float a0, a1, b0, b1, s0, s1;
        bf16x2_to_f32x2_fast(rv.x, a0, a1); bf16x2_to_f32x2_fast(dv.x, b0, b1);
        sum4.x = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
        bf16x2_to_f32x2_fast(sum4.x, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
        bf16x2_to_f32x2_fast(rv.y, a0, a1); bf16x2_to_f32x2_fast(dv.y, b0, b1);
        sum4.y = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
        bf16x2_to_f32x2_fast(sum4.y, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
        bf16x2_to_f32x2_fast(rv.z, a0, a1); bf16x2_to_f32x2_fast(dv.z, b0, b1);
        sum4.z = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
        bf16x2_to_f32x2_fast(sum4.z, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
        bf16x2_to_f32x2_fast(rv.w, a0, a1); bf16x2_to_f32x2_fast(dv.w, b0, b1);
        sum4.w = f32x2_to_bf16x2_hw(a0 + b0, a1 + b1);
        bf16x2_to_f32x2_fast(sum4.w, s0, s1); ss = fmaf(s0, s0, fmaf(s1, s1, ss));
        r4[i] = sum4;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    unsigned int warp = tid >> 5, lane = tid & 31u;
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 rv = r4[i], gv = __ldg(&g4[i]), out;
        float x0, x1, g0, g1;
        bf16x2_to_f32x2_fast(rv.x, x0, x1); bf16x2_to_f32x2_fast(gv.x, g0, g1);
        out.x = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(rv.y, x0, x1); bf16x2_to_f32x2_fast(gv.y, g0, g1);
        out.y = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(rv.z, x0, x1); bf16x2_to_f32x2_fast(gv.z, g0, g1);
        out.z = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(rv.w, x0, x1); bf16x2_to_f32x2_fast(gv.w, g0, g1);
        out.w = f32x2_to_bf16x2_hw(x0 * inv * (zero_centered ? (1.0f + g0) : g0), x1 * inv * (zero_centered ? (1.0f + g1) : g1));
        n4[i] = out;
    }
}

__device__ __forceinline__ float drex_glu_act(float g, float u, int use_geglu) {
    if (!use_geglu) return (g / (1.0f + __expf(-g))) * u;
    float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
    return (0.5f * g * (1.0f + tanhf(inner))) * u;
}

__global__ void drex_swiglu_packed_bf16_vec4(
    const unsigned short* __restrict__ GU,
    unsigned short* __restrict__ Out,
    unsigned int M, unsigned int I, int use_geglu)
{
    unsigned int i4 = I >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= i4) return;
    const uint4* g4 = reinterpret_cast<const uint4*>(GU + (unsigned long long)m * (2u * I));
    const uint4* u4 = reinterpret_cast<const uint4*>(GU + (unsigned long long)m * (2u * I) + I);
    uint4 gv = g4[c], uv = u4[c], out;
    float g0, g1, u0, u1;
    bf16x2_to_f32x2_fast(gv.x, g0, g1); bf16x2_to_f32x2_fast(uv.x, u0, u1); out.x = f32x2_to_bf16x2_hw(drex_glu_act(g0, u0, use_geglu), drex_glu_act(g1, u1, use_geglu));
    bf16x2_to_f32x2_fast(gv.y, g0, g1); bf16x2_to_f32x2_fast(uv.y, u0, u1); out.y = f32x2_to_bf16x2_hw(drex_glu_act(g0, u0, use_geglu), drex_glu_act(g1, u1, use_geglu));
    bf16x2_to_f32x2_fast(gv.z, g0, g1); bf16x2_to_f32x2_fast(uv.z, u0, u1); out.z = f32x2_to_bf16x2_hw(drex_glu_act(g0, u0, use_geglu), drex_glu_act(g1, u1, use_geglu));
    bf16x2_to_f32x2_fast(gv.w, g0, g1); bf16x2_to_f32x2_fast(uv.w, u0, u1); out.w = f32x2_to_bf16x2_hw(drex_glu_act(g0, u0, use_geglu), drex_glu_act(g1, u1, use_geglu));
    reinterpret_cast<uint4*>(Out + (unsigned long long)m * I)[c] = out;
}

__global__ void drex_add_bias_bf16_vec4(
    unsigned short* __restrict__ Y,
    const float* __restrict__ bias,
    unsigned int M, unsigned int N_slice, unsigned int row_begin)
{
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    unsigned int n4 = N_slice >> 3;
    if (m >= M || c >= n4) return;
    uint4* y4 = reinterpret_cast<uint4*>(Y + (unsigned long long)m * N_slice);
    const float4* b4 = reinterpret_cast<const float4*>(bias + row_begin + c * 8u);
    uint4 yv = y4[c];
    float4 b0 = __ldg(&b4[0]), b1 = __ldg(&b4[1]);
    float a0, a1;
    uint4 out;
    bf16x2_to_f32x2_fast(yv.x, a0, a1); out.x = f32x2_to_bf16x2_hw(a0 + b0.x, a1 + b0.y);
    bf16x2_to_f32x2_fast(yv.y, a0, a1); out.y = f32x2_to_bf16x2_hw(a0 + b0.z, a1 + b0.w);
    bf16x2_to_f32x2_fast(yv.z, a0, a1); out.z = f32x2_to_bf16x2_hw(a0 + b1.x, a1 + b1.y);
    bf16x2_to_f32x2_fast(yv.w, a0, a1); out.w = f32x2_to_bf16x2_hw(a0 + b1.z, a1 + b1.w);
    y4[c] = out;
}

} // extern "C"
)CU";

static const char* kCudaFastRopeSrc = R"CU(
extern "C" {

// Fused Unpack + Optional QKV Bias + RoPE + QK-Norm + KV-Cache Scatter from packed QKV [M, q_dim + 2*kv_dim]
// Fast zero-smem/zero-barrier vectorized path when !has_qn && !has_kn && !rope_interleaved!
__global__ void drex_rope_kv_scatter_packed_qkv(
    const unsigned short* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    unsigned short* __restrict__ Q_out,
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
    float eps, int zero_centered, int has_qn, int has_kn, int rope_interleaved, int has_bias)
{
    unsigned int h  = blockIdx.x;
    unsigned int gt = blockIdx.y;
    if (h >= num_heads || gt >= total_tok) return;
    unsigned int tid = threadIdx.x;

    unsigned int b = 0u, pos = 0u;
    if (B == 1u) { b = 0u; pos = d_pos_arr[0] + gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;

    const unsigned int half     = rotary_dim >> 1;
    const unsigned int q_dim    = num_heads * head_dim;
    const unsigned int kv_dim   = num_kv_heads * head_dim;
    const unsigned int qkv_dim  = q_dim + 2u * kv_dim;
    const unsigned short* row   = QKV + (unsigned long long)gt * qkv_dim;
    const unsigned short* q_in  = row + (unsigned long long)h * head_dim;
    unsigned short*       q_dst = Q_out + (unsigned long long)gt * q_dim + (unsigned long long)h * head_dim;
    const float* cs             = cos_tbl + (unsigned long long)pos * half;
    const float* sn             = sin_tbl + (unsigned long long)pos * half;

    // Fast vectorized register path (zero smem, zero __syncthreads(), uint2/uint4 coalesced!)
    if (!has_qn && !has_kn && !rope_interleaved && (half & 1u) == 0u && (head_dim & 7u) == 0u) {
        const float* qb = has_bias ? (qkv_bias + (unsigned long long)h * head_dim) : nullptr;
        unsigned int half2 = half >> 1;
        for (unsigned int d2 = tid; d2 < half2; d2 += 64u) {
            unsigned int d = d2 << 1;
            unsigned int u0 = *reinterpret_cast<const unsigned int*>(&q_in[d]);
            unsigned int u1 = *reinterpret_cast<const unsigned int*>(&q_in[d + half]);
            float x0a, x0b, x1a, x1b;
            bf16x2_to_f32x2_fast(u0, x0a, x0b);
            bf16x2_to_f32x2_fast(u1, x1a, x1b);
            if (has_bias) {
                float2 b0 = __ldg(reinterpret_cast<const float2*>(&qb[d]));
                float2 b1 = __ldg(reinterpret_cast<const float2*>(&qb[d + half]));
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0a + b0.x, x0b + b0.y), x0a, x0b);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1a + b1.x, x1b + b1.y), x1a, x1b);
            }
            float2 c2 = __ldg(reinterpret_cast<const float2*>(&cs[d]));
            float2 s2 = __ldg(reinterpret_cast<const float2*>(&sn[d]));
            *reinterpret_cast<unsigned int*>(&q_dst[d])        = f32x2_to_bf16x2_hw(x0a * c2.x - x1a * s2.x, x0b * c2.y - x1b * s2.y);
            *reinterpret_cast<unsigned int*>(&q_dst[d + half]) = f32x2_to_bf16x2_hw(x1a * c2.x + x0a * s2.x, x1b * c2.y + x0b * s2.y);
        }
        for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) {
            if (has_bias) q_dst[d] = f32_to_bf16(bf16_to_f32(q_in[d]) + __ldg(&qb[d]));
            else q_dst[d] = q_in[d];
        }
        if (h < num_kv_heads) {
            const unsigned short* k_in = row + q_dim + (unsigned long long)h * head_dim;
            const unsigned short* v_in = row + q_dim + kv_dim + (unsigned long long)h * head_dim;
            const float* kb = has_bias ? (qkv_bias + q_dim + (unsigned long long)h * head_dim) : nullptr;
            const float* vb = has_bias ? (qkv_bias + q_dim + kv_dim + (unsigned long long)h * head_dim) : nullptr;
            const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
            const unsigned long long dst_off = (unsigned long long)b * num_layers * layer_stride
                                             + (unsigned long long)layer_idx * layer_stride
                                             + ((unsigned long long)h * max_seq + pos) * head_dim;
            for (unsigned int d2 = tid; d2 < half2; d2 += 64u) {
                unsigned int d = d2 << 1;
                unsigned int u0 = *reinterpret_cast<const unsigned int*>(&k_in[d]);
                unsigned int u1 = *reinterpret_cast<const unsigned int*>(&k_in[d + half]);
                float x0a, x0b, x1a, x1b;
                bf16x2_to_f32x2_fast(u0, x0a, x0b);
                bf16x2_to_f32x2_fast(u1, x1a, x1b);
                if (has_bias) {
                    float2 b0 = __ldg(reinterpret_cast<const float2*>(&kb[d]));
                    float2 b1 = __ldg(reinterpret_cast<const float2*>(&kb[d + half]));
                    bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0a + b0.x, x0b + b0.y), x0a, x0b);
                    bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1a + b1.x, x1b + b1.y), x1a, x1b);
                }
                float2 c2 = __ldg(reinterpret_cast<const float2*>(&cs[d]));
                float2 s2 = __ldg(reinterpret_cast<const float2*>(&sn[d]));
                *reinterpret_cast<unsigned int*>(&K_cache[dst_off + d])        = f32x2_to_bf16x2_hw(x0a * c2.x - x1a * s2.x, x0b * c2.y - x1b * s2.y);
                *reinterpret_cast<unsigned int*>(&K_cache[dst_off + d + half]) = f32x2_to_bf16x2_hw(x1a * c2.x + x0a * s2.x, x1b * c2.y + x0b * s2.y);
            }
            for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) {
                if (has_bias) K_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(k_in[d]) + __ldg(&kb[d]));
                else K_cache[dst_off + d] = k_in[d];
            }
            unsigned int hd8 = head_dim >> 3;
            for (unsigned int d8 = tid; d8 < hd8; d8 += 64u) {
                uint4 vv = reinterpret_cast<const uint4*>(v_in)[d8];
                if (has_bias) {
                    float4 b0 = __ldg(&reinterpret_cast<const float4*>(vb)[d8 * 2u]);
                    float4 b1 = __ldg(&reinterpret_cast<const float4*>(vb)[d8 * 2u + 1u]);
                    float a0, a1;
                    bf16x2_to_f32x2_fast(vv.x, a0, a1); vv.x = f32x2_to_bf16x2_hw(a0 + b0.x, a1 + b0.y);
                    bf16x2_to_f32x2_fast(vv.y, a0, a1); vv.y = f32x2_to_bf16x2_hw(a0 + b0.z, a1 + b0.w);
                    bf16x2_to_f32x2_fast(vv.z, a0, a1); vv.z = f32x2_to_bf16x2_hw(a0 + b1.x, a1 + b1.y);
                    bf16x2_to_f32x2_fast(vv.w, a0, a1); vv.w = f32x2_to_bf16x2_hw(a0 + b1.z, a1 + b1.w);
                }
                reinterpret_cast<uint4*>(V_cache + dst_off)[d8] = vv;
            }
        }
        return;
    }

    // General path supporting QK-norm & interleaved RoPE
    __shared__ float smem[2];
    __shared__ float tmp[256];
    const float* qb = has_bias ? (qkv_bias + (unsigned long long)h * head_dim) : nullptr;
    if (has_qn) {
        float ss = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            float v = bf16_to_f32(q_in[d]);
            if (has_bias) v = bf16_to_f32(f32_to_bf16(v + __ldg(&qb[d])));
            tmp[d] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if ((tid & 31u) == 0u) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) smem[0] = rsqrtf((smem[0] + smem[1]) / (float)head_dim + eps);
        __syncthreads();
        float inv_q = smem[0];
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            float gv = bf16_to_f32(q_norm_w[d]);
            tmp[d] = tmp[d] * inv_q * (zero_centered ? (1.0f + gv) : gv);
        }
        __syncthreads();
    } else {
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            float v = bf16_to_f32(q_in[d]);
            if (has_bias) v = bf16_to_f32(f32_to_bf16(v + __ldg(&qb[d])));
            tmp[d] = v;
        }
        __syncthreads();
    }
    if (rope_interleaved != 0) {
        for (unsigned int d = tid; d < half; d += 64u) {
            float x0 = tmp[2u * d], x1 = tmp[2u * d + 1u], c = cs[d], s = sn[d];
            q_dst[2u * d]      = f32_to_bf16(x0 * c - x1 * s);
            q_dst[2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
        }
    } else {
        for (unsigned int d = tid; d < half; d += 64u) {
            float x0 = tmp[d], x1 = tmp[d + half], c = cs[d], s = sn[d];
            q_dst[d]        = f32_to_bf16(x0 * c - x1 * s);
            q_dst[d + half] = f32_to_bf16(x1 * c + x0 * s);
        }
    }
    for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) q_dst[d] = f32_to_bf16(tmp[d]);

    if (h < num_kv_heads) {
        const unsigned short* k_in = row + q_dim + (unsigned long long)h * head_dim;
        const unsigned short* v_in = row + q_dim + kv_dim + (unsigned long long)h * head_dim;
        const float* kb = has_bias ? (qkv_bias + q_dim + (unsigned long long)h * head_dim) : nullptr;
        const float* vb = has_bias ? (qkv_bias + q_dim + kv_dim + (unsigned long long)h * head_dim) : nullptr;
        __syncthreads();
        if (has_kn) {
            float ss = 0.0f;
            for (unsigned int d = tid; d < head_dim; d += 64u) {
                float v = bf16_to_f32(k_in[d]);
                if (has_bias) v = bf16_to_f32(f32_to_bf16(v + __ldg(&kb[d])));
                tmp[d] = v; ss = fmaf(v, v, ss);
            }
            ss = warp_reduce_sum(ss);
            if ((tid & 31u) == 0u) smem[tid >> 5] = ss;
            __syncthreads();
            if (tid == 0u) smem[0] = rsqrtf((smem[0] + smem[1]) / (float)head_dim + eps);
            __syncthreads();
            float inv_k = smem[0];
            for (unsigned int d = tid; d < head_dim; d += 64u) {
                float gv = bf16_to_f32(k_norm_w[d]);
                tmp[d] = tmp[d] * inv_k * (zero_centered ? (1.0f + gv) : gv);
            }
            __syncthreads();
        } else {
            for (unsigned int d = tid; d < head_dim; d += 64u) {
                float v = bf16_to_f32(k_in[d]);
                if (has_bias) v = bf16_to_f32(f32_to_bf16(v + __ldg(&kb[d])));
                tmp[d] = v;
            }
            __syncthreads();
        }
        const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
        const unsigned long long dst_off = (unsigned long long)b * num_layers * layer_stride
                                         + (unsigned long long)layer_idx * layer_stride
                                         + ((unsigned long long)h * max_seq + pos) * head_dim;
        if (rope_interleaved != 0) {
            for (unsigned int d = tid; d < half; d += 64u) {
                float x0 = tmp[2u * d], x1 = tmp[2u * d + 1u], c = cs[d], s = sn[d];
                K_cache[dst_off + 2u * d]      = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + 2u * d + 1u] = f32_to_bf16(x1 * c + x0 * s);
            }
        } else {
            for (unsigned int d = tid; d < half; d += 64u) {
                float x0 = tmp[d], x1 = tmp[d + half], c = cs[d], s = sn[d];
                K_cache[dst_off + d]        = f32_to_bf16(x0 * c - x1 * s);
                K_cache[dst_off + d + half] = f32_to_bf16(x1 * c + x0 * s);
            }
        }
        for (unsigned int d = tid + rotary_dim; d < head_dim; d += 64u) K_cache[dst_off + d] = f32_to_bf16(tmp[d]);
        for (unsigned int d = tid; d < head_dim; d += 64u) {
            if (has_bias) V_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(v_in[d]) + __ldg(&vb[d]));
            else V_cache[dst_off + d] = v_in[d];
        }
    }
}

} // extern "C"
)CU";

static const char* kCudaFastEmbedSrc = R"CU(
extern "C" {

// GPU Token Embedding Lookup Kernels (tied with resident lm_head_ -> ZERO extra VRAM & ZERO H2D hidden copy!)
__global__ void drex_embed_lookup_bf16(
    const unsigned int* __restrict__ tok_ids,
    const unsigned short* __restrict__ table,
    unsigned short* __restrict__ out,
    unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    const uint4* src = reinterpret_cast<const uint4*>(table + (unsigned long long)tid * H);
    uint4* dst = reinterpret_cast<uint4*>(out + (unsigned long long)m * H);
    uint4 v = __ldg(&src[c]);
    if (scale != 1.0f) {
        float a, b;
        bf16x2_to_f32x2_fast(v.x, a, b); v.x = f32x2_to_bf16x2_hw(a * scale, b * scale);
        bf16x2_to_f32x2_fast(v.y, a, b); v.y = f32x2_to_bf16x2_hw(a * scale, b * scale);
        bf16x2_to_f32x2_fast(v.z, a, b); v.z = f32x2_to_bf16x2_hw(a * scale, b * scale);
        bf16x2_to_f32x2_fast(v.w, a, b); v.w = f32x2_to_bf16x2_hw(a * scale, b * scale);
    }
    dst[c] = v;
}

__global__ void drex_embed_lookup_q8a(
    const unsigned int* __restrict__ tok_ids,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    unsigned short* __restrict__ out,
    unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    unsigned long long elem_idx = (unsigned long long)tid * h4 + c;
    unsigned long long sb = elem_idx >> 2;
    float dw = fp16_to_f32(__ldg(&W_sc[sb])) * scale;
    int2 q8 = __ldg(&reinterpret_cast<const int2*>(W_qs)[elem_idx]);
    uint4 v;
    v.x = f32x2_to_bf16x2_hw(dw * (float)(signed char)(q8.x & 0xFF),        dw * (float)(signed char)((q8.x >> 8) & 0xFF));
    v.y = f32x2_to_bf16x2_hw(dw * (float)(signed char)((q8.x >> 16) & 0xFF), dw * (float)(signed char)((q8.x >> 24) & 0xFF));
    v.z = f32x2_to_bf16x2_hw(dw * (float)(signed char)(q8.y & 0xFF),        dw * (float)(signed char)((q8.y >> 8) & 0xFF));
    v.w = f32x2_to_bf16x2_hw(dw * (float)(signed char)((q8.y >> 16) & 0xFF), dw * (float)(signed char)((q8.y >> 24) & 0xFF));
    reinterpret_cast<uint4*>(out + (unsigned long long)m * H)[c] = v;
}

__global__ void drex_embed_lookup_q6ka(
    const unsigned int* __restrict__ tok_ids,
    const unsigned char* __restrict__ W_ql, const unsigned char* __restrict__ W_qh,
    const signed char* __restrict__ W_sc, const unsigned short* __restrict__ W_d,
    unsigned short* __restrict__ out,
    unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    unsigned int sub32 = c >> 2, elem0 = (c & 3u) * 8u;
    unsigned int b = sub32 >> 3, sub = sub32 & 7u;
    unsigned int half = sub >> 2, qtr = sub & 3u, lo_sh = (qtr >> 1) * 4u, qh_sh = qtr * 2u;
    unsigned long long sb = (unsigned long long)tid * (H / 256u) + b;
    uint2 lv = __ldg(reinterpret_cast<const uint2*>(W_ql + sb * 128ull + half * 64u + (qtr & 1u) * 32u + elem0));
    uint2 hv = __ldg(reinterpret_cast<const uint2*>(W_qh + sb * 64ull  + half * 32u + elem0));
    int s4_0 = swar_q6_signed4(lv.x, hv.x, lo_sh, qh_sh);
    int s4_1 = swar_q6_signed4(lv.y, hv.y, lo_sh, qh_sh);
    float ds = fp16_to_f32(__ldg(&W_d[sb])) * (float)__ldg(&W_sc[sb * 16ull + sub * 2u + (elem0 >> 4)]) * scale;
    uint4 v;
    v.x = f32x2_to_bf16x2_hw(ds * (float)(signed char)(s4_0 & 0xFF),        ds * (float)(signed char)((s4_0 >> 8) & 0xFF));
    v.y = f32x2_to_bf16x2_hw(ds * (float)(signed char)((s4_0 >> 16) & 0xFF), ds * (float)(signed char)((s4_0 >> 24) & 0xFF));
    v.z = f32x2_to_bf16x2_hw(ds * (float)(signed char)(s4_1 & 0xFF),        ds * (float)(signed char)((s4_1 >> 8) & 0xFF));
    v.w = f32x2_to_bf16x2_hw(ds * (float)(signed char)((s4_1 >> 16) & 0xFF), ds * (float)(signed char)((s4_1 >> 24) & 0xFF));
    reinterpret_cast<uint4*>(out + (unsigned long long)m * H)[c] = v;
}

// High-bandwidth 1-block-per-token 128-bit uint4 Fused Bias+Unpack+RoPE+KV-Scatter!
// Grid: (total_tok, 1, 1), Block: 128 threads. Requires !has_qn, !has_kn, !interleaved, rd==hd, hd%16==0, hd<=256.
__global__ void drex_rope_kv_scatter_packed_qkv_fast(
    const unsigned short* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    unsigned short* __restrict__ Q_out,
    unsigned short* __restrict__ K_cache,
    unsigned short* __restrict__ V_cache,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok,
    unsigned int num_heads, unsigned int num_kv_heads, unsigned int head_dim,
    unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers, int has_bias)
{
    unsigned int gt = blockIdx.x;
    if (gt >= total_tok) return;
    unsigned int tid = threadIdx.x;

    unsigned int b = 0u, pos = 0u;
    if (B == 1u) { b = 0u; pos = d_pos_arr[0] + gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) pos = max_seq - 1u;

    const unsigned int half = head_dim >> 1;
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    if (tid < half) {
        s_cos[tid] = __ldg(&cos_tbl[(unsigned long long)pos * half + tid]);
        s_sin[tid] = __ldg(&sin_tbl[(unsigned long long)pos * half + tid]);
    }
    __syncthreads();

    const unsigned int half8   = half >> 3;
    const unsigned int hd8     = head_dim >> 3;
    const unsigned int q_dim   = num_heads * head_dim;
    const unsigned int kv_dim  = num_kv_heads * head_dim;
    const unsigned int qkv_dim = q_dim + 2u * kv_dim;
    const unsigned short* row  = QKV + (unsigned long long)gt * qkv_dim;
    unsigned short* q_base_out = Q_out + (unsigned long long)gt * q_dim;
    const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
    const unsigned long long kv_layer_off = ((unsigned long long)b * num_layers + layer_idx) * layer_stride;

    const unsigned int q_chunks  = num_heads * half8;
    const unsigned int k_chunks  = num_kv_heads * half8;
    const unsigned int v_chunks  = num_kv_heads * hd8;
    const unsigned int tot_chunks = q_chunks + k_chunks + v_chunks;

    for (unsigned int ci = tid; ci < tot_chunks; ci += 128u) {
        if (ci < q_chunks + k_chunks) {
            const bool is_q = (ci < q_chunks);
            unsigned int idx = is_q ? ci : (ci - q_chunks);
            unsigned int h   = idx / half8;
            unsigned int d   = (idx - h * half8) << 3;
            const unsigned short* src = is_q ? (row + (unsigned long long)h * head_dim)
                                             : (row + q_dim + (unsigned long long)h * head_dim);
            unsigned short* dst = is_q ? (q_base_out + (unsigned long long)h * head_dim)
                                       : (K_cache + kv_layer_off + ((unsigned long long)h * max_seq + pos) * head_dim);
            uint4 u0 = *reinterpret_cast<const uint4*>(&src[d]);
            uint4 u1 = *reinterpret_cast<const uint4*>(&src[d + half]);
            float x0[8], x1[8];
            bf16x2_to_f32x2_fast(u0.x, x0[0], x0[1]); bf16x2_to_f32x2_fast(u0.y, x0[2], x0[3]);
            bf16x2_to_f32x2_fast(u0.z, x0[4], x0[5]); bf16x2_to_f32x2_fast(u0.w, x0[6], x0[7]);
            bf16x2_to_f32x2_fast(u1.x, x1[0], x1[1]); bf16x2_to_f32x2_fast(u1.y, x1[2], x1[3]);
            bf16x2_to_f32x2_fast(u1.z, x1[4], x1[5]); bf16x2_to_f32x2_fast(u1.w, x1[6], x1[7]);
            if (has_bias) {
                const float* bb = qkv_bias + (is_q ? 0u : q_dim) + (unsigned long long)h * head_dim;
                float4 b0a = __ldg(reinterpret_cast<const float4*>(&bb[d]));
                float4 b0b = __ldg(reinterpret_cast<const float4*>(&bb[d + 4u]));
                float4 b1a = __ldg(reinterpret_cast<const float4*>(&bb[d + half]));
                float4 b1b = __ldg(reinterpret_cast<const float4*>(&bb[d + half + 4u]));
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0[0] + b0a.x, x0[1] + b0a.y), x0[0], x0[1]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0[2] + b0a.z, x0[3] + b0a.w), x0[2], x0[3]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0[4] + b0b.x, x0[5] + b0b.y), x0[4], x0[5]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x0[6] + b0b.z, x0[7] + b0b.w), x0[6], x0[7]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1[0] + b1a.x, x1[1] + b1a.y), x1[0], x1[1]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1[2] + b1a.z, x1[3] + b1a.w), x1[2], x1[3]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1[4] + b1b.x, x1[5] + b1b.y), x1[4], x1[5]);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(x1[6] + b1b.z, x1[7] + b1b.w), x1[6], x1[7]);
            }
            uint4 o0, o1;
            o0.x = f32x2_to_bf16x2_hw(x0[0]*s_cos[d+0u]-x1[0]*s_sin[d+0u], x0[1]*s_cos[d+1u]-x1[1]*s_sin[d+1u]);
            o0.y = f32x2_to_bf16x2_hw(x0[2]*s_cos[d+2u]-x1[2]*s_sin[d+2u], x0[3]*s_cos[d+3u]-x1[3]*s_sin[d+3u]);
            o0.z = f32x2_to_bf16x2_hw(x0[4]*s_cos[d+4u]-x1[4]*s_sin[d+4u], x0[5]*s_cos[d+5u]-x1[5]*s_sin[d+5u]);
            o0.w = f32x2_to_bf16x2_hw(x0[6]*s_cos[d+6u]-x1[6]*s_sin[d+6u], x0[7]*s_cos[d+7u]-x1[7]*s_sin[d+7u]);
            o1.x = f32x2_to_bf16x2_hw(x1[0]*s_cos[d+0u]+x0[0]*s_sin[d+0u], x1[1]*s_cos[d+1u]+x0[1]*s_sin[d+1u]);
            o1.y = f32x2_to_bf16x2_hw(x1[2]*s_cos[d+2u]+x0[2]*s_sin[d+2u], x1[3]*s_cos[d+3u]+x0[3]*s_sin[d+3u]);
            o1.z = f32x2_to_bf16x2_hw(x1[4]*s_cos[d+4u]+x0[4]*s_sin[d+4u], x1[5]*s_cos[d+5u]+x0[5]*s_sin[d+5u]);
            o1.w = f32x2_to_bf16x2_hw(x1[6]*s_cos[d+6u]+x0[6]*s_sin[d+6u], x1[7]*s_cos[d+7u]+x0[7]*s_sin[d+7u]);
            *reinterpret_cast<uint4*>(&dst[d])        = o0;
            *reinterpret_cast<uint4*>(&dst[d + half]) = o1;
        } else {
            unsigned int idx = ci - (q_chunks + k_chunks);
            unsigned int h   = idx / hd8;
            unsigned int d   = (idx - h * hd8) << 3;
            const unsigned short* v_in = row + q_dim + kv_dim + (unsigned long long)h * head_dim;
            unsigned short* v_dst = V_cache + kv_layer_off + ((unsigned long long)h * max_seq + pos) * head_dim;
            uint4 vv = *reinterpret_cast<const uint4*>(&v_in[d]);
            if (has_bias) {
                const float* vb = qkv_bias + q_dim + kv_dim + (unsigned long long)h * head_dim;
                float4 b0 = __ldg(reinterpret_cast<const float4*>(&vb[d]));
                float4 b1 = __ldg(reinterpret_cast<const float4*>(&vb[d + 4u]));
                float a0, a1;
                bf16x2_to_f32x2_fast(vv.x, a0, a1); vv.x = f32x2_to_bf16x2_hw(a0 + b0.x, a1 + b0.y);
                bf16x2_to_f32x2_fast(vv.y, a0, a1); vv.y = f32x2_to_bf16x2_hw(a0 + b0.z, a1 + b0.w);
                bf16x2_to_f32x2_fast(vv.z, a0, a1); vv.z = f32x2_to_bf16x2_hw(a0 + b1.x, a1 + b1.y);
                bf16x2_to_f32x2_fast(vv.w, a0, a1); vv.w = f32x2_to_bf16x2_hw(a0 + b1.z, a1 + b1.w);
            }
            *reinterpret_cast<uint4*>(&v_dst[d]) = vv;
        }
    }
}

} // extern "C"
)CU";


static const char* kCudaFastGemvF16Src = R"CU(
extern "C" {

__device__ __forceinline__ void f16x2_to_f32x2_hw(unsigned int u, float& a, float& b) {
    a = fp16_to_f32((unsigned short)(u & 0xFFFFu));
    b = fp16_to_f32((unsigned short)(u >> 16));
}

__device__ __forceinline__ unsigned short f32_to_fp16_hw(float f) {
#if __CUDA_ARCH__ >= 530
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#else
    unsigned int x = __float_as_uint(f);
    unsigned short s = (unsigned short)((x >> 16) & 0x8000u);
    int e = (int)((x >> 23) & 0xFFu) - 112;
    unsigned int m = (x >> 13) & 0x03FFu;
    if (e <= 0) return s;
    if (e >= 31) return s | 0x7BFFu;
    return s | (unsigned short)((e << 10) | m);
#endif
}

__device__ __forceinline__ unsigned int f32x2_to_f16x2_hw(float a, float b) {
#if __CUDA_ARCH__ >= 800
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (unsigned int)f32_to_fp16_hw(a) | ((unsigned int)f32_to_fp16_hw(b) << 16);
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 700
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ int4 ld_cs_i4(const int4* p) {
#if __CUDA_ARCH__ >= 700
    int4 r;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float dot_uint4_bf16_f16(uint4 xv, uint4 wv, float acc) {
    float x0, x1, w0, w1;
    bf16x2_to_f32x2_fast(xv.x, x0, x1); f16x2_to_f32x2_hw(wv.x, w0, w1); acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.y, x0, x1); f16x2_to_f32x2_hw(wv.y, w0, w1); acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.z, x0, x1); f16x2_to_f32x2_hw(wv.z, w0, w1); acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    bf16x2_to_f32x2_fast(xv.w, x0, x1); f16x2_to_f32x2_hw(wv.w, w0, w1); acc = fmaf(x0, w0, fmaf(x1, w1, acc));
    return acc;
}

__global__ void drex_gemv_f16_vec4_r1(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) acc = dot_uint4_bf16_f16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

__global__ void drex_gemv_f16_vec4_r2(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* w40 = reinterpret_cast<const uint4*>(W + (unsigned long long)n0 * K);
    const uint4* w41 = has1 ? reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + 1u) * K) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        a0 = dot_uint4_bf16_f16(xv, __ldg(&w40[i]), a0);
        if (has1) a1 = dot_uint4_bf16_f16(xv, __ldg(&w41[i]), a1);
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_f16_vec4_r4(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + r) * K);
                acc[r] = dot_uint4_bf16_f16(xv, __ldg(&w4[i]), acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

__global__ void drex_gemv_f16_splitk_w2(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 64u) acc = dot_uint4_bf16_f16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = sm[0] + sm[1]; if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_f16_splitk_w4(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 128u) acc = dot_uint4_bf16_f16(__ldg(&x4[i]), __ldg(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = (sm[0] + sm[1]) + (sm[2] + sm[3]); if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_f16_cs_r2(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* w40 = reinterpret_cast<const uint4*>(W + (unsigned long long)n0 * K);
    const uint4* w41 = has1 ? reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + 1u) * K) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    if (has1) {
        for (unsigned int i = lane; i < k4; i += 32u) {
            uint4 xv = __ldg(&x4[i]);
            uint4 wv0 = ld_cs_u4(&w40[i]);
            uint4 wv1 = ld_cs_u4(&w41[i]);
            a0 = dot_uint4_bf16_f16(xv, wv0, a0);
            a1 = dot_uint4_bf16_f16(xv, wv1, a1);
        }
    } else {
        for (unsigned int i = lane; i < k4; i += 32u) {
            a0 = dot_uint4_bf16_f16(__ldg(&x4[i]), ld_cs_u4(&w40[i]), a0);
        }
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_f16_cs_k64(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int tid = threadIdx.x, n = blockIdx.x * 4u + (tid >> 6), lane64 = tid & 63u;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane64; i < k4; i += 64u) acc = dot_uint4_bf16_f16(__ldg(&x4[i]), ld_cs_u4(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (lane64 == 0u) {
        unsigned int w = tid >> 5;
        float s = sm[w] + sm[w + 1u];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

__global__ void drex_fused_gu_act_f16_vec4(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ Wg,
    const unsigned short* __restrict__ Wu, unsigned short* __restrict__ Y_gate,
    unsigned int I, unsigned int K, int use_geglu)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 8u + warp;
    if (n >= I) return;
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* wg4 = reinterpret_cast<const uint4*>(Wg + (unsigned long long)n * K);
    const uint4* wu4 = reinterpret_cast<const uint4*>(Wu + (unsigned long long)n * K);
    float ag = 0.0f, au = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        ag = dot_uint4_bf16_f16(xv, ld_cs_u4(&wg4[i]), ag);
        au = dot_uint4_bf16_f16(xv, ld_cs_u4(&wu4[i]), au);
    }
    ag = warp_reduce_sum(ag); au = warp_reduce_sum(au);
    if (lane == 0u) Y_gate[n] = f32_to_bf16(drex_glu_act(ag, au, use_geglu));
}

__global__ void drex_bf16_to_f16_vec4(
    const unsigned short* __restrict__ src, unsigned short* __restrict__ dst, unsigned long long n8, float scale)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v = reinterpret_cast<const uint4*>(src)[i], out;
    float a, b;
    bf16x2_to_f32x2_fast(v.x, a, b); out.x = f32x2_to_f16x2_hw(a * scale, b * scale);
    bf16x2_to_f32x2_fast(v.y, a, b); out.y = f32x2_to_f16x2_hw(a * scale, b * scale);
    bf16x2_to_f32x2_fast(v.z, a, b); out.z = f32x2_to_f16x2_hw(a * scale, b * scale);
    bf16x2_to_f32x2_fast(v.w, a, b); out.w = f32x2_to_f16x2_hw(a * scale, b * scale);
    reinterpret_cast<uint4*>(dst)[i] = out;
}

__global__ void drex_f16_to_bf16_inplace_vec4(
    unsigned short* __restrict__ XY, const float* __restrict__ bias,
    unsigned int M, unsigned int N, int has_bias, float scale)
{
    unsigned int n8 = N >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= n8) return;
    uint4* p = reinterpret_cast<uint4*>(XY + (unsigned long long)m * N);
    uint4 v = p[c], out;
    float a, b;
    if (has_bias) {
        const float4* b4 = reinterpret_cast<const float4*>(bias + c * 8u);
        float4 b0 = __ldg(&b4[0]), b1 = __ldg(&b4[1]);
        f16x2_to_f32x2_hw(v.x, a, b); out.x = f32x2_to_bf16x2_hw(a * scale + b0.x, b * scale + b0.y);
        f16x2_to_f32x2_hw(v.y, a, b); out.y = f32x2_to_bf16x2_hw(a * scale + b0.z, b * scale + b0.w);
        f16x2_to_f32x2_hw(v.z, a, b); out.z = f32x2_to_bf16x2_hw(a * scale + b1.x, b * scale + b1.y);
        f16x2_to_f32x2_hw(v.w, a, b); out.w = f32x2_to_bf16x2_hw(a * scale + b1.z, b * scale + b1.w);
    } else {
        f16x2_to_f32x2_hw(v.x, a, b); out.x = f32x2_to_bf16x2_hw(a * scale, b * scale);
        f16x2_to_f32x2_hw(v.y, a, b); out.y = f32x2_to_bf16x2_hw(a * scale, b * scale);
        f16x2_to_f32x2_hw(v.z, a, b); out.z = f32x2_to_bf16x2_hw(a * scale, b * scale);
        f16x2_to_f32x2_hw(v.w, a, b); out.w = f32x2_to_bf16x2_hw(a * scale, b * scale);
    }
    p[c] = out;
}

// Sets a flag in main memory when one of `n4` groups of 16 bytes holds an infinite value or one that is not a number (`wide`: F32, otherwise BF16)
__global__ void drex_all_finite(const uint4* __restrict__ x, unsigned int n4, int wide, unsigned int* __restrict__ found)
{
    const unsigned int inf = 0x7F800000u, low = wide ? 0u : 0x7F80u;
    bool bad = false;
    for (unsigned int i = blockIdx.x * 4096u + threadIdx.x, end = min(n4, (blockIdx.x + 1u) * 4096u); i < end; i += blockDim.x) {
        const uint4 v = x[i];
        bad = bad || (v.x & inf) == inf || (v.y & inf) == inf || (v.z & inf) == inf || (v.w & inf) == inf;
        if (low) bad = bad || (v.x & low) == low || (v.y & low) == low || (v.z & low) == low || (v.w & low) == low;
    }
    if (bad) *found = 1u;
}

__global__ void drex_embed_lookup_f16(
    const unsigned int* __restrict__ tok_ids, const unsigned short* __restrict__ table,
    unsigned short* __restrict__ out, unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    uint4 v = __ldg(&reinterpret_cast<const uint4*>(table + (unsigned long long)tid * H)[c]);
    uint4 o;
    float a, b;
    f16x2_to_f32x2_hw(v.x, a, b); o.x = f32x2_to_bf16x2_hw(a * scale, b * scale);
    f16x2_to_f32x2_hw(v.y, a, b); o.y = f32x2_to_bf16x2_hw(a * scale, b * scale);
    f16x2_to_f32x2_hw(v.z, a, b); o.z = f32x2_to_bf16x2_hw(a * scale, b * scale);
    f16x2_to_f32x2_hw(v.w, a, b); o.w = f32x2_to_bf16x2_hw(a * scale, b * scale);
    reinterpret_cast<uint4*>(out + (unsigned long long)m * H)[c] = o;
}

} // extern "C"
)CU";

static const char* kCudaFastGemvCsSrc = R"CU(
extern "C" {

__global__ void drex_gemv_bf16_cs_r2(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int k4 = K >> 3;
    const uint4* x4  = reinterpret_cast<const uint4*>(X);
    const uint4* w40 = reinterpret_cast<const uint4*>(W + (unsigned long long)n0 * K);
    const uint4* w41 = has1 ? reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + 1u) * K) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        a0 = dot_uint4_bf16(xv, ld_cs_u4(&w40[i]), a0);
        if (has1) a1 = dot_uint4_bf16(xv, ld_cs_u4(&w41[i]), a1);
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_bf16_cs_k64(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int tid = threadIdx.x, n = blockIdx.x * 4u + (tid >> 6), lane64 = tid & 63u;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane64; i < k4; i += 64u) acc = dot_uint4_bf16(__ldg(&x4[i]), ld_cs_u4(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (lane64 == 0u) {
        unsigned int w = tid >> 5;
        float s = sm[w] + sm[w + 1u];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

__device__ __forceinline__ float dot_q8a_block_cs(
    const int4* __restrict__ w_qs4, const unsigned short* __restrict__ w_sc,
    const unsigned char* __restrict__ X_q8, unsigned int b)
{
    int4 w0 = ld_cs_i4(&w_qs4[b * 2u + 0u]);
    int4 w1 = ld_cs_i4(&w_qs4[b * 2u + 1u]);
    float dw = fp16_to_f32(__ldg(&w_sc[b]));
    const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
    float dx = __ldg(reinterpret_cast<const float*>(xb));
    const int2* xp = reinterpret_cast<const int2*>(xb + 8);
    int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    int dp = 0;
    dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
    dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
    dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
    dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
    return (dw * dx) * (float)dp;
}

__global__ void drex_gemv_q8a_dp4a_cs_r2(
    const unsigned char* __restrict__ X_q8, const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K >> 5;
    const int4* wq0 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n0 * K);
    const unsigned short* ws0 = W_sc + (unsigned long long)n0 * nb;
    const int4* wq1 = has1 ? reinterpret_cast<const int4*>(W_qs + (unsigned long long)(n0 + 1u) * K) : nullptr;
    const unsigned short* ws1 = has1 ? (W_sc + (unsigned long long)(n0 + 1u) * nb) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        {
            int4 w0 = ld_cs_i4(&wq0[b * 2u + 0u]), w1 = ld_cs_i4(&wq0[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            a0 = fmaf(fp16_to_f32(__ldg(&ws0[b])) * dx, (float)dp, a0);
        }
        if (has1) {
            int4 w0 = ld_cs_i4(&wq1[b * 2u + 0u]), w1 = ld_cs_i4(&wq1[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            a1 = fmaf(fp16_to_f32(__ldg(&ws1[b])) * dx, (float)dp, a1);
        }
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_q8a_dp4a_cs_k64(
    const unsigned char* __restrict__ X_q8, const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int tid = threadIdx.x, n = blockIdx.x * 4u + (tid >> 6), lane64 = tid & 63u;
    if (n >= N) return;
    unsigned int nb = K >> 5;
    const int4* w_qs4 = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n * K);
    const unsigned short* w_sc = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = lane64; b < nb; b += 64u) acc += dot_q8a_block_cs(w_qs4, w_sc, X_q8, b);
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (lane64 == 0u) {
        unsigned int w = tid >> 5;
        float s = sm[w] + sm[w + 1u];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

__global__ void drex_fused_gu_act_q8a_dp4a(
    const unsigned char* __restrict__ X_q8,
    const signed char* __restrict__ Wg_qs, const unsigned short* __restrict__ Wg_sc,
    const signed char* __restrict__ Wu_qs, const unsigned short* __restrict__ Wu_sc,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K, int use_geglu)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 8u + warp;
    if (n >= I) return;
    unsigned int nb = K >> 5;
    const int4* wg4 = reinterpret_cast<const int4*>(Wg_qs + (unsigned long long)n * K);
    const int4* wu4 = reinterpret_cast<const int4*>(Wu_qs + (unsigned long long)n * K);
    const unsigned short* sg = Wg_sc + (unsigned long long)n * nb;
    const unsigned short* su = Wu_sc + (unsigned long long)n * nb;
    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        {
            int4 w0 = ld_cs_i4(&wg4[b * 2u + 0u]), w1 = ld_cs_i4(&wg4[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            ag = fmaf(fp16_to_f32(__ldg(&sg[b])) * dx, (float)dp, ag);
        }
        {
            int4 w0 = ld_cs_i4(&wu4[b * 2u + 0u]), w1 = ld_cs_i4(&wu4[b * 2u + 1u]);
            int dp = 0;
            dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
            dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
            dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
            dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
            au = fmaf(fp16_to_f32(__ldg(&su[b])) * dx, (float)dp, au);
        }
    }
    ag = warp_reduce_sum(ag); au = warp_reduce_sum(au);
    if (lane == 0u) Y_gate[n] = f32_to_bf16(drex_glu_act(ag, au, use_geglu));
}

__global__ void drex_dequant_q8a_to_f16(
    const signed char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc,
    unsigned short* __restrict__ W_f16, unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total8 = (unsigned long long)N_chunk * (K >> 3);
    if (idx >= total8) return;
    float dw = fp16_to_f32(__ldg(&W_sc[idx >> 2]));
    int2 q8 = __ldg(&reinterpret_cast<const int2*>(W_qs)[idx]);
    uint4 out;
    out.x = f32x2_to_f16x2_hw(dw * (float)(signed char)(q8.x & 0xFF),        dw * (float)(signed char)((q8.x >> 8) & 0xFF));
    out.y = f32x2_to_f16x2_hw(dw * (float)(signed char)((q8.x >> 16) & 0xFF), dw * (float)(signed char)((q8.x >> 24) & 0xFF));
    out.z = f32x2_to_f16x2_hw(dw * (float)(signed char)(q8.y & 0xFF),        dw * (float)(signed char)((q8.y >> 8) & 0xFF));
    out.w = f32x2_to_f16x2_hw(dw * (float)(signed char)((q8.y >> 16) & 0xFF), dw * (float)(signed char)((q8.y >> 24) & 0xFF));
    reinterpret_cast<uint4*>(W_f16)[idx] = out;
}

} // extern "C"
)CU";


static const char* kCudaFastGemvQ4AlignedSrc = R"CU(
extern "C" {

__global__ void drex_repack_q4_0_aligned(
    const unsigned char* __restrict__ W_raw, unsigned char* __restrict__ W_qs,
    unsigned short* __restrict__ W_sc, unsigned int N, unsigned int K)
{
    unsigned long long sb = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_sb = (unsigned long long)N * (K >> 5);
    if (sb >= total_sb) return;
    const unsigned char* bp = W_raw + sb * 18ull;
    W_sc[sb] = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
    unsigned char* dst = W_qs + sb * 16ull;
    const unsigned char* src = bp + 2;
    #pragma unroll
    for (int i = 0; i < 16; ++i) dst[i] = src[i];
}

__device__ __forceinline__ float dot_q4a_u4(
    uint4 wv, float dw, float dx, float dsum, int2 x0, int2 x1, int2 x2, int2 x3)
{
    int dp = 0;
    dp = drex_dp4a((int)(wv.x & 0x0F0F0F0Fu), x0.x, dp);
    dp = drex_dp4a((int)((wv.x >> 4) & 0x0F0F0F0Fu), x2.x, dp);
    dp = drex_dp4a((int)(wv.y & 0x0F0F0F0Fu), x0.y, dp);
    dp = drex_dp4a((int)((wv.y >> 4) & 0x0F0F0F0Fu), x2.y, dp);
    dp = drex_dp4a((int)(wv.z & 0x0F0F0F0Fu), x1.x, dp);
    dp = drex_dp4a((int)((wv.z >> 4) & 0x0F0F0F0Fu), x3.x, dp);
    dp = drex_dp4a((int)(wv.w & 0x0F0F0F0Fu), x1.y, dp);
    dp = drex_dp4a((int)((wv.w >> 4) & 0x0F0F0F0Fu), x3.y, dp);
    return dw * fmaf(dx, (float)dp, -8.0f * dsum);
}

__global__ void drex_gemv_q4a_dp4a_r1(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 4u + warp;
    if (n >= N) return;
    unsigned int nb = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n * (K >> 1));
    const unsigned short* ws = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        acc += dot_q4a_u4(__ldg(&wq[b]), fp16_to_f32(__ldg(&ws[b])), xs.x, xs.y,
                          __ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

__global__ void drex_gemv_q4a_dp4a_r2(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K >> 5;
    const uint4* wq0 = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n0 * (K >> 1));
    const unsigned short* ws0 = W_sc + (unsigned long long)n0 * nb;
    const uint4* wq1 = has1 ? reinterpret_cast<const uint4*>(W_qs + (unsigned long long)(n0 + 1u) * (K >> 1)) : nullptr;
    const unsigned short* ws1 = has1 ? (W_sc + (unsigned long long)(n0 + 1u) * nb) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        a0 += dot_q4a_u4(__ldg(&wq0[b]), fp16_to_f32(__ldg(&ws0[b])), xs.x, xs.y, x0, x1, x2, x3);
        if (has1) a1 += dot_q4a_u4(__ldg(&wq1[b]), fp16_to_f32(__ldg(&ws1[b])), xs.x, xs.y, x0, x1, x2, x3);
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_q4a_dp4a_r4(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 4u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, nb = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)(n0 + r) * (K >> 1));
                acc[r] += dot_q4a_u4(__ldg(&wq[b]), fp16_to_f32(__ldg(&W_sc[(unsigned long long)(n0 + r) * nb + b])),
                                     xs.x, xs.y, x0, x1, x2, x3);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

__global__ void drex_gemv_q4a_dp4a_splitk2(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nb = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n * (K >> 1));
    const unsigned short* ws = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = tid; b < nb; b += 64u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        acc += dot_q4a_u4(__ldg(&wq[b]), fp16_to_f32(__ldg(&ws[b])), xs.x, xs.y,
                          __ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[2];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = sm[0] + sm[1]; if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_q4a_dp4a_splitk4(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int n = blockIdx.x;
    if (n >= N) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nb = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n * (K >> 1));
    const unsigned short* ws = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = tid; b < nb; b += 128u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        acc += dot_q4a_u4(__ldg(&wq[b]), fp16_to_f32(__ldg(&ws[b])), xs.x, xs.y,
                          __ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[4];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) { float s = (sm[0] + sm[1]) + (sm[2] + sm[3]); if (has_bias) s += bias[n]; Y[n] = f32_to_bf16(s); }
}

__global__ void drex_gemv_f16_cs_r4(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + r) * K);
                acc[r] = dot_uint4_bf16_f16(xv, ld_cs_u4(&w4[i]), acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

__global__ void drex_gemv_bf16_cs_r4(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int i = lane; i < k4; i += 32u) {
        uint4 xv = __ldg(&x4[i]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)(n0 + r) * K);
                acc[r] = dot_uint4_bf16(xv, ld_cs_u4(&w4[i]), acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

__global__ void drex_gemv_q8a_dp4a_cs_r4(
    const unsigned char* __restrict__ X_q8, const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, nb = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float dx = __ldg(reinterpret_cast<const float*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const int4* wq = reinterpret_cast<const int4*>(W_qs + (unsigned long long)(n0 + r) * K);
                const unsigned short* ws = W_sc + (unsigned long long)(n0 + r) * nb;
                int4 w0 = ld_cs_i4(&wq[b * 2u + 0u]), w1 = ld_cs_i4(&wq[b * 2u + 1u]);
                int dp = 0;
                dp = drex_dp4a(w0.x, x0.x, dp); dp = drex_dp4a(w0.y, x0.y, dp);
                dp = drex_dp4a(w0.z, x1.x, dp); dp = drex_dp4a(w0.w, x1.y, dp);
                dp = drex_dp4a(w1.x, x2.x, dp); dp = drex_dp4a(w1.y, x2.y, dp);
                dp = drex_dp4a(w1.z, x3.x, dp); dp = drex_dp4a(w1.w, x3.y, dp);
                acc[r] = fmaf(fp16_to_f32(__ldg(&ws[b])) * dx, (float)dp, acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

__global__ void drex_gemv_f16_cs_r1(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 8u + warp;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) acc = dot_uint4_bf16_f16(__ldg(&x4[i]), ld_cs_u4(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

__global__ void drex_gemv_bf16_cs_r1(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W,
    const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 8u + warp;
    if (n >= N) return;
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (unsigned long long)n * K);
    float acc = 0.0f;
    for (unsigned int i = lane; i < k4; i += 32u) acc = dot_uint4_bf16(__ldg(&x4[i]), ld_cs_u4(&w4[i]), acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0u) { if (has_bias) acc += bias[n]; Y[n] = f32_to_bf16(acc); }
}

} // extern "C"
)CU";

static const char* kCudaFastGemvQ4AlignedSrc2 = R"CU(
extern "C" {

__global__ void drex_gemv_q4a_dp4a_cs_r2(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 2u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u < N);
    unsigned int nb = K >> 5;
    const uint4* wq0 = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n0 * (K >> 1));
    const unsigned short* ws0 = W_sc + (unsigned long long)n0 * nb;
    const uint4* wq1 = has1 ? reinterpret_cast<const uint4*>(W_qs + (unsigned long long)(n0 + 1u) * (K >> 1)) : nullptr;
    const unsigned short* ws1 = has1 ? (W_sc + (unsigned long long)(n0 + 1u) * nb) : nullptr;
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        a0 += dot_q4a_u4(ld_cs_u4(&wq0[b]), fp16_to_f32(__ldg(&ws0[b])), xs.x, xs.y, x0, x1, x2, x3);
        if (has1) a1 += dot_q4a_u4(ld_cs_u4(&wq1[b]), fp16_to_f32(__ldg(&ws1[b])), xs.x, xs.y, x0, x1, x2, x3);
    }
    a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
    if (lane == 0u) {
        if (has_bias) a0 += bias[n0];
        Y[n0] = f32_to_bf16(a0);
        if (has1) { if (has_bias) a1 += bias[n0 + 1u]; Y[n0 + 1u] = f32_to_bf16(a1); }
    }
}

__global__ void drex_gemv_q4a_dp4a_cs_k64(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int tid = threadIdx.x, n = blockIdx.x * 4u + (tid >> 6), lane64 = tid & 63u;
    if (n >= N) return;
    unsigned int nb = K >> 5;
    const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n * (K >> 1));
    const unsigned short* ws = W_sc + (unsigned long long)n * nb;
    float acc = 0.0f;
    for (unsigned int b = lane64; b < nb; b += 64u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        acc += dot_q4a_u4(ld_cs_u4(&wq[b]), fp16_to_f32(__ldg(&ws[b])), xs.x, xs.y,
                          __ldg(&xp[0]), __ldg(&xp[1]), __ldg(&xp[2]), __ldg(&xp[3]));
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (lane64 == 0u) {
        unsigned int w = tid >> 5;
        float s = sm[w] + sm[w + 1u];
        if (has_bias) s += bias[n];
        Y[n] = f32_to_bf16(s);
    }
}

__global__ void drex_fused_gu_act_q4a_dp4a(
    const unsigned char* __restrict__ X_q8,
    const unsigned char* __restrict__ Wg_qs, const unsigned short* __restrict__ Wg_sc,
    const unsigned char* __restrict__ Wu_qs, const unsigned short* __restrict__ Wu_sc,
    unsigned short* __restrict__ Y_gate, unsigned int I, unsigned int K, int use_geglu)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n = blockIdx.x * 8u + warp;
    if (n >= I) return;
    unsigned int nb = K >> 5;
    const uint4* wg4 = reinterpret_cast<const uint4*>(Wg_qs + (unsigned long long)n * (K >> 1));
    const uint4* wu4 = reinterpret_cast<const uint4*>(Wu_qs + (unsigned long long)n * (K >> 1));
    const unsigned short* sg = Wg_sc + (unsigned long long)n * nb;
    const unsigned short* su = Wu_sc + (unsigned long long)n * nb;
    float ag = 0.0f, au = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        ag += dot_q4a_u4(ld_cs_u4(&wg4[b]), fp16_to_f32(__ldg(&sg[b])), xs.x, xs.y, x0, x1, x2, x3);
        au += dot_q4a_u4(ld_cs_u4(&wu4[b]), fp16_to_f32(__ldg(&su[b])), xs.x, xs.y, x0, x1, x2, x3);
    }
    ag = warp_reduce_sum(ag); au = warp_reduce_sum(au);
    if (lane == 0u) Y_gate[n] = f32_to_bf16(drex_glu_act(ag, au, use_geglu));
}

__global__ void drex_dequant_q4a_to_bf16(
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc,
    unsigned short* __restrict__ W_bf16, unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_sb = (unsigned long long)N_chunk * (K >> 5);
    if (idx >= total_sb * 2ull) return;
    unsigned long long sb = idx >> 1;
    unsigned int hi = (unsigned int)(idx & 1ull);
    float dw = fp16_to_f32(__ldg(&W_sc[sb]));
    uint4 qv = __ldg(&reinterpret_cast<const uint4*>(W_qs)[sb]);
    unsigned int s = hi * 4u;
    auto pack2 = [&](unsigned int word, unsigned int shift) {
        int a = (int)((word >> (shift + s)) & 0xFu) - 8;
        int b = (int)((word >> (shift + 8u + s)) & 0xFu) - 8;
        return f32x2_to_bf16x2_hw(dw * (float)a, dw * (float)b);
    };
    uint4 o0, o1;
    o0.x = pack2(qv.x, 0u);  o0.y = pack2(qv.x, 16u);
    o0.z = pack2(qv.y, 0u);  o0.w = pack2(qv.y, 16u);
    o1.x = pack2(qv.z, 0u);  o1.y = pack2(qv.z, 16u);
    o1.z = pack2(qv.w, 0u);  o1.w = pack2(qv.w, 16u);
    uint4* dst = reinterpret_cast<uint4*>(W_bf16) + sb * 4ull + hi * 2u;
    dst[0] = o0; dst[1] = o1;
}

__global__ void drex_dequant_q4a_to_f16(
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc,
    unsigned short* __restrict__ W_f16, unsigned int N_chunk, unsigned int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_sb = (unsigned long long)N_chunk * (K >> 5);
    if (idx >= total_sb * 2ull) return;
    unsigned long long sb = idx >> 1;
    unsigned int hi = (unsigned int)(idx & 1ull);
    float dw = fp16_to_f32(__ldg(&W_sc[sb]));
    uint4 qv = __ldg(&reinterpret_cast<const uint4*>(W_qs)[sb]);
    unsigned int s = hi * 4u;
    auto pack2 = [&](unsigned int word, unsigned int shift) {
        int a = (int)((word >> (shift + s)) & 0xFu) - 8;
        int b = (int)((word >> (shift + 8u + s)) & 0xFu) - 8;
        return f32x2_to_f16x2_hw(dw * (float)a, dw * (float)b);
    };
    uint4 o0, o1;
    o0.x = pack2(qv.x, 0u);  o0.y = pack2(qv.x, 16u);
    o0.z = pack2(qv.y, 0u);  o0.w = pack2(qv.y, 16u);
    o1.x = pack2(qv.z, 0u);  o1.y = pack2(qv.z, 16u);
    o1.z = pack2(qv.w, 0u);  o1.w = pack2(qv.w, 16u);
    uint4* dst = reinterpret_cast<uint4*>(W_f16) + sb * 4ull + hi * 2u;
    dst[0] = o0; dst[1] = o1;
}

__global__ void drex_embed_lookup_q4a(
    const unsigned int* __restrict__ tok_ids, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, unsigned short* __restrict__ out,
    unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    unsigned int b = c >> 2, grp = c & 3u;
    unsigned long long sb = (unsigned long long)tid * (H >> 5) + b;
    float dw = fp16_to_f32(__ldg(&W_sc[sb])) * scale;
    unsigned int hi = grp >> 1;
    const unsigned char* qp = W_qs + sb * 16ull + (grp & 1u) * 8u;
    uint2 q2 = __ldg(reinterpret_cast<const uint2*>(qp));
    unsigned int sh = hi * 4u;
    auto p2 = [&](unsigned int w, unsigned int s0) {
        int a = (int)((w >> (s0 + sh)) & 0xFu) - 8;
        int b0 = (int)((w >> (s0 + 8u + sh)) & 0xFu) - 8;
        return f32x2_to_bf16x2_hw(dw * (float)a, dw * (float)b0);
    };
    uint4 o;
    o.x = p2(q2.x, 0u); o.y = p2(q2.x, 16u);
    o.z = p2(q2.y, 0u); o.w = p2(q2.y, 16u);
    reinterpret_cast<uint4*>(out + (unsigned long long)m * H)[c] = o;
}

__global__ void drex_gemv_q4a_dp4a_cs_r4(
    const unsigned char* __restrict__ X_q8, const unsigned char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int N, unsigned int K, int has_bias)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int n0 = (blockIdx.x * 8u + warp) * 4u;
    if (n0 >= N) return;
    unsigned int cnt = (N - n0 < 4u) ? (N - n0) : 4u, nb = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int b = lane; b < nb; b += 32u) {
        const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
        const int2* xp = reinterpret_cast<const int2*>(xb + 8);
        int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
        #pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
            if (r < cnt) {
                const uint4* wq = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)(n0 + r) * (K >> 1));
                const unsigned short* ws = W_sc + (unsigned long long)(n0 + r) * nb;
                acc[r] += dot_q4a_u4(ld_cs_u4(&wq[b]), fp16_to_f32(__ldg(&ws[b])), xs.x, xs.y, x0, x1, x2, x3);
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
        if (r < cnt) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0u) { if (has_bias) s += bias[n0 + r]; Y[n0 + r] = f32_to_bf16(s); }
        }
    }
}

} // extern "C"
)CU";


static const char* kCudaFastScreenedLmHeadSrc = R"CU(
extern "C" {

// Exact Mathematically Guaranteed GPU Screened LM Head (Q4_0 screen + exact Cauchy-Schwarz F16/BF16 verify)
__global__ void drex_build_screen_to_q4a(
    const unsigned short* __restrict__ W_raw, int is_f16,
    unsigned char* __restrict__ W_qs, unsigned short* __restrict__ W_sc,
    float2* __restrict__ W_en2, unsigned int V, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int v = blockIdx.x * 4u + warp;
    if (v >= V) return;
    unsigned int nb = K >> 5;
    const unsigned short* row = W_raw + (unsigned long long)v * K;
    unsigned char* dst_qs = W_qs + (unsigned long long)v * (K >> 1);
    unsigned short* dst_sc = W_sc + (unsigned long long)v * nb;
    float err_sq = 0.0f, wn_sq = 0.0f;
    for (unsigned int b = 0u; b < nb; ++b) {
        unsigned short raw_w = __ldg(&row[b * 32u + lane]);
        float w = is_f16 ? fp16_to_f32(raw_w) : bf16_to_f32(raw_w);
        float amax = fabsf(w);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        unsigned short d_h = f32_to_fp16_hw(amax * (1.0f / 7.5f));
        float d_ex = fp16_to_f32(d_h);
        float inv_d = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        int q = max(0, min(15, __float2int_rn(w * inv_d + 8.0f)));
        int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
        if (lane < 16u) dst_qs[b * 16u + lane] = (unsigned char)((q & 0xF) | ((q_hi & 0xF) << 4));
        if (lane == 0u) dst_sc[b] = d_h;
        float wh = d_ex * (float)(q - 8);
        float diff = w - wh;
        err_sq = fmaf(diff, diff, err_sq);
        wn_sq  = fmaf(wh, wh, wn_sq);
    }
    err_sq = warp_reduce_sum(err_sq);
    wn_sq  = warp_reduce_sum(wn_sq);
    if (lane == 0u) W_en2[v] = make_float2(sqrtf(err_sq) * 1.002f + 1e-5f, sqrtf(wn_sq) * 1.002f + 1e-5f);
}

__global__ void drex_quant_x_q8_with_norms(
    const unsigned short* __restrict__ X, unsigned char* __restrict__ X_q8,
    float* __restrict__ d_norms, unsigned int K)
{
    unsigned int nb = K >> 5;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    float x2_sum = 0.0f, dx2_sum = 0.0f;
    for (unsigned int b = warp; b < nb; b += 8u) {
        float x = bf16_to_f32(__ldg(&X[b * 32u + lane]));
        x2_sum = fmaf(x, x, x2_sum);
        float amax = fabsf(x);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(x * inv_d)));
        float xh = d * (float)q;
        float diff = x - xh;
        dx2_sum = fmaf(diff, diff, dx2_sum);
        float bsum = x;
        for (int off = 16; off > 0; off >>= 1) bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
        unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
        if (lane == 0u) {
            reinterpret_cast<float*>(xb)[0] = d;
            reinterpret_cast<float*>(xb)[1] = bsum;
        }
        reinterpret_cast<signed char*>(xb + 8)[lane] = (signed char)q;
    }
    x2_sum = warp_reduce_sum(x2_sum);
    dx2_sum = warp_reduce_sum(dx2_sum);
    __shared__ float s_x2[8], s_dx2[8];
    if (lane == 0u) { s_x2[warp] = x2_sum; s_dx2[warp] = dx2_sum; }
    __syncthreads();
    if (warp == 0u) {
        float a = (lane < 8u) ? s_x2[lane] : 0.0f;
        float b = (lane < 8u) ? s_dx2[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            b += __shfl_down_sync(0xFFFFFFFFu, b, off);
        }
        if (lane == 0u) { d_norms[0] = sqrtf(a); d_norms[1] = sqrtf(b); }
    }
}

__global__ void drex_screen_lm_head_q4a(
    const unsigned char* __restrict__ X_q8, const float* __restrict__ d_norms,
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc,
    const float2* __restrict__ W_en2, float* __restrict__ d_hi,
    float* __restrict__ blk_val, unsigned int* __restrict__ blk_id,
    unsigned int V, unsigned int K)
{
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K >> 5;
    float norm_x = d_norms[0], norm_dx = d_norms[1];
    unsigned int w_global = blockIdx.x * 8u + warp;
    unsigned int w_stride = gridDim.x * 8u;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0u;
    for (unsigned int v0 = w_global * 2u; v0 < V; v0 += w_stride * 2u) {
        bool has1 = (v0 + 1u < V);
        const uint4* wq0 = reinterpret_cast<const uint4*>(W_qs + (unsigned long long)v0 * (K >> 1));
        const unsigned short* ws0 = W_sc + (unsigned long long)v0 * nb;
        const uint4* wq1 = has1 ? reinterpret_cast<const uint4*>(W_qs + (unsigned long long)(v0 + 1u) * (K >> 1)) : nullptr;
        const unsigned short* ws1 = has1 ? (W_sc + (unsigned long long)(v0 + 1u) * nb) : nullptr;
        float a0 = 0.0f, a1 = 0.0f;
        for (unsigned int b = lane; b < nb; b += 32u) {
            const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
            float2 xs = __ldg(reinterpret_cast<const float2*>(xb));
            const int2* xp = reinterpret_cast<const int2*>(xb + 8);
            int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
            a0 += dot_q4a_u4(ld_cs_u4(&wq0[b]), fp16_to_f32(__ldg(&ws0[b])), xs.x, xs.y, x0, x1, x2, x3);
            if (has1) a1 += dot_q4a_u4(ld_cs_u4(&wq1[b]), fp16_to_f32(__ldg(&ws1[b])), xs.x, xs.y, x0, x1, x2, x3);
        }
        a0 = warp_reduce_sum(a0); if (has1) a1 = warp_reduce_sum(a1);
        if (lane == 0u) {
            float2 en0 = __ldg(&W_en2[v0]);
            float err0 = fmaf(en0.x, norm_x, fmaf(en0.y, norm_dx, 1e-4f * fabsf(a0) + 1e-4f));
            d_hi[v0] = a0 + err0;
            if (a0 > best_v) { best_v = a0; best_i = v0; }
            if (has1) {
                float2 en1 = __ldg(&W_en2[v0 + 1u]);
                float err1 = fmaf(en1.x, norm_x, fmaf(en1.y, norm_dx, 1e-4f * fabsf(a1) + 1e-4f));
                d_hi[v0 + 1u] = a1 + err1;
                if (a1 > best_v) { best_v = a1; best_i = v0 + 1u; }
            }
        }
    }
    __shared__ float sv[8];
    __shared__ unsigned int si[8];
    if (lane == 0u) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sv[0]; unsigned int bi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
        blk_val[blockIdx.x] = bv;
        blk_id[blockIdx.x]  = bi;
    }
}

__global__ void drex_screen_pick_lb(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W_raw, int is_f16,
    const float* __restrict__ blk_val, const unsigned int* __restrict__ blk_id,
    float* __restrict__ d_global_lo, unsigned int* __restrict__ d_best_id,
    unsigned int n_blks, unsigned int K)
{
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    float v = (tid < n_blks) ? blk_val[tid] : -3.402823466e+38f;
    unsigned int id = (tid < n_blks) ? blk_id[tid] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        unsigned int oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (ov > v) { v = ov; id = oi; }
    }
    __shared__ float sv[8];
    __shared__ unsigned int si[8];
    if (lane == 0u) { sv[warp] = v; si[warp] = id; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sv[0]; unsigned int bi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
        si[0] = bi;
    }
    __syncthreads();
    unsigned int top_v = si[0];
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(W_raw + (unsigned long long)top_v * K);
    float acc = 0.0f;
    for (unsigned int i = tid; i < k4; i += 256u) {
        uint4 xv = __ldg(&x4[i]), wv = __ldg(&w4[i]);
        acc = is_f16 ? dot_uint4_bf16_f16(xv, wv, acc) : dot_uint4_bf16(xv, wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) sv[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float exact = (sv[0] + sv[1]) + (sv[2] + sv[3]) + (sv[4] + sv[5]) + (sv[6] + sv[7]);
        d_global_lo[0] = exact;
        d_best_id[0]   = top_v;
    }
}

__global__ void drex_screen_verify(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W_raw, int is_f16,
    const float* __restrict__ d_hi, const float* __restrict__ d_global_lo,
    const unsigned int* __restrict__ d_best_id,
    float* __restrict__ out_vals, unsigned int* __restrict__ out_ids,
    unsigned int V, unsigned int K)
{
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int w_global = blockIdx.x * 8u + warp;
    unsigned int w_stride = gridDim.x * 8u;
    float lo = d_global_lo[0];
    unsigned int k4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    float best_val = (blockIdx.x == 0u && warp == 0u) ? lo : -3.402823466e+38f;
    unsigned int best_id = (blockIdx.x == 0u && warp == 0u) ? d_best_id[0] : 0u;

    for (unsigned int base_v = w_global * 32u; base_v < V; base_v += w_stride * 32u) {
        unsigned int rv = base_v + lane;
        bool pass = (rv < V) && (d_hi[rv] >= lo);
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            int bit = __ffs((int)mask) - 1;
            mask &= (mask - 1u);
            unsigned int row = base_v + (unsigned int)bit;
            const uint4* w4 = reinterpret_cast<const uint4*>(W_raw + (unsigned long long)row * K);
            float acc = 0.0f;
            for (unsigned int i = lane; i < k4; i += 32u) {
                uint4 xv = __ldg(&x4[i]), wv = __ldg(&w4[i]);
                acc = is_f16 ? dot_uint4_bf16_f16(xv, wv, acc) : dot_uint4_bf16(xv, wv, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u && acc > best_val) { best_val = acc; best_id = row; }
        }
    }
    __shared__ float sv[8];
    __shared__ unsigned int si[8];
    if (lane == 0u) { sv[warp] = best_val; si[warp] = best_id; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sv[0]; unsigned int bi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
        out_vals[blockIdx.x] = bv;
        out_ids[blockIdx.x]  = bi;
    }
}

} // extern "C"
)CU";

static const char* kCudaFastScreenedLmHeadQ8Src = R"CU(
extern "C" {

// Ultra-tight Exact GPU Screened LM Head using Q8_0 screen (~0.01% survivors, ~2x faster than F16/BF16)
__global__ void drex_build_screen_to_q8a(
    const unsigned short* __restrict__ W_raw, int is_f16,
    signed char* __restrict__ W_qs, unsigned short* __restrict__ W_sc,
    float2* __restrict__ W_en2, unsigned int V, unsigned int K)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned int v = blockIdx.x * 4u + warp;
    if (v >= V) return;
    unsigned int nb = K >> 5;
    const unsigned short* row = W_raw + (unsigned long long)v * K;
    signed char* dst_qs = W_qs + (unsigned long long)v * K;
    unsigned short* dst_sc = W_sc + (unsigned long long)v * nb;
    float err_sq = 0.0f, wn_sq = 0.0f;
    for (unsigned int b = 0u; b < nb; ++b) {
        unsigned short raw_w = __ldg(&row[b * 32u + lane]);
        float w = is_f16 ? fp16_to_f32(raw_w) : bf16_to_f32(raw_w);
        float amax = fabsf(w);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        unsigned short d_h = f32_to_fp16_hw(amax * (1.0f / 127.0f));
        float d_ex = fp16_to_f32(d_h);
        float inv_d = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(w * inv_d)));
        dst_qs[b * 32u + lane] = (signed char)q;
        if (lane == 0u) dst_sc[b] = d_h;
        float wh = d_ex * (float)q;
        float diff = w - wh;
        err_sq = fmaf(diff, diff, err_sq);
        wn_sq  = fmaf(wh, wh, wn_sq);
    }
    err_sq = warp_reduce_sum(err_sq);
    wn_sq  = warp_reduce_sum(wn_sq);
    if (lane == 0u) W_en2[v] = make_float2(sqrtf(err_sq) * 1.002f + 1e-5f, sqrtf(wn_sq) * 1.002f + 1e-5f);
}

__global__ void drex_screen_lm_head_q8a(
    const unsigned char* __restrict__ X_q8, const float* __restrict__ d_norms,
    const signed char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc,
    const float2* __restrict__ W_en2, float* __restrict__ d_hi,
    float* __restrict__ blk_val, unsigned int* __restrict__ blk_id,
    unsigned int V, unsigned int K)
{
    // 100% contiguous 128B-coalesced .cs loads: 1 warp processes 16B/lane (half-blocks!)
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int nb = K >> 5, n16 = K >> 4;
    float norm_x = d_norms[0], norm_dx = d_norms[1];
    unsigned int w_global = blockIdx.x * 8u + warp;
    unsigned int w_stride = gridDim.x * 8u;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0u;
    for (unsigned int v = w_global; v < V; v += w_stride) {
        const int4* wq = reinterpret_cast<const int4*>(W_qs + (unsigned long long)v * K);
        const unsigned short* ws = W_sc + (unsigned long long)v * nb;
        float acc = 0.0f;
        for (unsigned int h = lane; h < n16; h += 32u) {
            unsigned int b = h >> 1, hi = h & 1u;
            int4 wv = ld_cs_i4(&wq[h]);
            const unsigned char* xb = X_q8 + (unsigned long long)b * 40ull;
            float dx = __ldg(reinterpret_cast<const float*>(xb));
            const int2* xp = reinterpret_cast<const int2*>(xb + 8 + hi * 16u);
            int2 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int dp = 0;
            dp = drex_dp4a(wv.x, x0.x, dp); dp = drex_dp4a(wv.y, x0.y, dp);
            dp = drex_dp4a(wv.z, x1.x, dp); dp = drex_dp4a(wv.w, x1.y, dp);
            acc = fmaf(fp16_to_f32(__ldg(&ws[b])) * dx, (float)dp, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            float2 en = __ldg(&W_en2[v]);
            float err = fmaf(en.x, norm_x, fmaf(en.y, norm_dx, 1e-4f * fabsf(acc) + 1e-4f));
            d_hi[v] = acc + err;
            if (acc > best_v) { best_v = acc; best_i = v; }
        }
    }
    __shared__ float sv[8];
    __shared__ unsigned int si[8];
    if (lane == 0u) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sv[0]; unsigned int bi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
        blk_val[blockIdx.x] = bv;
        blk_id[blockIdx.x]  = bi;
    }
}

} // extern "C"
)CU";

static const char* kCudaFastImmaQ8Src = R"CU(
extern "C" {

// Ultra-fast 8-threads/block vectorized activation quantizer (uint2 load -> int32 coalesced store!)
// Grid: ((nb + 31)/32, M), Block: 256 threads (32 blocks of 32 elems per block!)
__global__ void drex_quantize_x_q8_aligned(
    const unsigned short* __restrict__ X_bf16,
    signed char* __restrict__ X_qs,
    float* __restrict__ X_sc,
    float* __restrict__ X_sum,
    unsigned int M, unsigned int K, int need_sum)
{
    unsigned int m = blockIdx.y;
    unsigned int nb = K >> 5;
    unsigned int tid = threadIdx.x;
    unsigned int b = blockIdx.x * 32u + (tid >> 3);
    unsigned int sub = tid & 7u;
    if (m >= M || b >= nb) return;
    unsigned long long base = (unsigned long long)m * K + (unsigned long long)b * 32ull;
    uint2 xv = __ldg(reinterpret_cast<const uint2*>(X_bf16 + base + sub * 4u));
    float x0, x1, x2, x3;
    bf16x2_to_f32x2_fast(xv.x, x0, x1);
    bf16x2_to_f32x2_fast(xv.y, x2, x3);
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(x0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(x1 * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(x2 * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(x3 * inv_d)));
    unsigned int packed = ((unsigned int)(q0 & 0xFF)) | (((unsigned int)(q1 & 0xFF)) << 8)
                        | (((unsigned int)(q2 & 0xFF)) << 16) | (((unsigned int)(q3 & 0xFF)) << 24);
    reinterpret_cast<unsigned int*>(X_qs + base)[sub] = packed;
    if (need_sum) {
        int qs = (q0 + q1) + (q2 + q3);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 4);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
        if (sub == 0u) {
            unsigned long long sb = (unsigned long long)m * nb + b;
            X_sc[sb]  = d;
            X_sum[sb] = d * (float)qs;
        }
    } else if (sub == 0u) {
        X_sc[(unsigned long long)m * nb + b] = d;
    }
}

// Fused SwiGLU/GeGLU(packed GU) -> Q8_0 aligned quantize! Eliminates d_gate_ write+read before IMMA w_down!
// Grid: ((nb + 31)/32, M), Block: 256 threads (I % 32 == 0)
__global__ void drex_glu_quant_q8_aligned(
    const unsigned short* __restrict__ GU,
    signed char* __restrict__ X_qs,
    float* __restrict__ X_sc,
    float* __restrict__ X_sum,
    unsigned int M, unsigned int I, int use_geglu, int need_sum)
{
    unsigned int m = blockIdx.y;
    unsigned int nb = I >> 5;
    unsigned int tid = threadIdx.x;
    unsigned int b = blockIdx.x * 32u + (tid >> 3);
    unsigned int sub = tid & 7u;
    if (m >= M || b >= nb) return;
    unsigned long long gu_row = (unsigned long long)m * (2ull * I);
    unsigned int col = b * 32u + sub * 4u;
    uint2 gv = __ldg(reinterpret_cast<const uint2*>(GU + gu_row + col));
    uint2 uv = __ldg(reinterpret_cast<const uint2*>(GU + gu_row + I + col));
    float g0, g1, g2, g3, u0, u1, u2, u3;
    bf16x2_to_f32x2_fast(gv.x, g0, g1); bf16x2_to_f32x2_fast(gv.y, g2, g3);
    bf16x2_to_f32x2_fast(uv.x, u0, u1); bf16x2_to_f32x2_fast(uv.y, u2, u3);
    float x0 = drex_glu_act(g0, u0, use_geglu);
    float x1 = drex_glu_act(g1, u1, use_geglu);
    float x2 = drex_glu_act(g2, u2, use_geglu);
    float x3 = drex_glu_act(g3, u3, use_geglu);
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(x0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(x1 * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(x2 * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(x3 * inv_d)));
    unsigned int packed = ((unsigned int)(q0 & 0xFF)) | (((unsigned int)(q1 & 0xFF)) << 8)
                        | (((unsigned int)(q2 & 0xFF)) << 16) | (((unsigned int)(q3 & 0xFF)) << 24);
    unsigned long long base = (unsigned long long)m * I + (unsigned long long)b * 32ull;
    reinterpret_cast<unsigned int*>(X_qs + base)[sub] = packed;
    if (need_sum) {
        int qs = (q0 + q1) + (q2 + q3);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 4);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
        if (sub == 0u) {
            unsigned long long sb = (unsigned long long)m * nb + b;
            X_sc[sb]  = d;
            X_sum[sb] = d * (float)qs;
        }
    } else if (sub == 0u) {
        X_sc[(unsigned long long)m * nb + b] = d;
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}

#define DREX_IMMA_Q8A_LOAD_STAGE(STG, KB_IDX, BM, BN) \
    do { \
        unsigned int _kb = (KB_IDX); \
        unsigned int _koff = _kb * 32u; \
        for (unsigned int _i = tid; _i < (BM) * 2u; _i += 128u) { \
            unsigned int _r = _i >> 1, _c16 = _i & 1u; \
            unsigned int _cs = _c16 ^ ((_r >> 2) & 1u); \
            unsigned int _gm = m0 + _r; \
            signed char* _dst = &sm_A[(STG)][_r * 32u + _cs * 16u]; \
            if (_gm < M) cp_async_16(_dst, X_qs + (unsigned long long)_gm * K + _koff + _c16 * 16u); \
            else *reinterpret_cast<uint4*>(_dst) = make_uint4(0, 0, 0, 0); \
        } \
        for (unsigned int _i = tid; _i < (BN) * 2u; _i += 128u) { \
            unsigned int _r = _i >> 1, _c16 = _i & 1u; \
            unsigned int _cs = _c16 ^ ((_r >> 2) & 1u); \
            unsigned int _gn = n0 + _r; \
            signed char* _dst = &sm_B[(STG)][_r * 32u + _cs * 16u]; \
            if (_gn < N) cp_async_16(_dst, W_qs + (unsigned long long)_gn * K + _koff + _c16 * 16u); \
            else *reinterpret_cast<uint4*>(_dst) = make_uint4(0, 0, 0, 0); \
        } \
        cp_async_commit(); \
        for (unsigned int _r = tid; _r < (BM); _r += 128u) { \
            unsigned int _gm = m0 + _r; \
            sm_sx[(STG)][_r] = (_gm < M) ? __ldg(&X_sc[(unsigned long long)_gm * nb + _kb]) : 0.0f; \
        } \
        for (unsigned int _r = tid; _r < (BN); _r += 128u) { \
            unsigned int _gn = n0 + _r; \
            sm_sw[(STG)][_r] = (_gn < N) ? __ldg(&W_sc[(unsigned long long)_gn * nb + _kb]) : (unsigned short)0u; \
        } \
    } while (0)

#define DREX_DEFINE_IMMA_Q8A(NAME, BM, BN, WM, WN) \
__global__ void __launch_bounds__(128) NAME( \
    const signed char* __restrict__ X_qs, const float* __restrict__ X_sc, \
    const signed char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, \
    const float* __restrict__ bias, unsigned short* __restrict__ Y, \
    unsigned int M, unsigned int N, unsigned int K, int has_bias) \
{ \
    constexpr unsigned int TM = (WM) / 16u; \
    constexpr unsigned int TN = (WN) / 8u; \
    unsigned int grid_m = (M + (BM) - 1u) / (BM); \
    unsigned int grid_n = (N + (BN) - 1u) / (BN); \
    unsigned int grp_sz = 8u * grid_n; \
    unsigned int grp_id = blockIdx.x / grp_sz; \
    unsigned int first_m = grp_id * 8u; \
    unsigned int grp_m = (grid_m - first_m < 8u) ? (grid_m - first_m) : 8u; \
    unsigned int in_grp = blockIdx.x % grp_sz; \
    unsigned int bm = first_m + (in_grp % grp_m); \
    unsigned int bn = in_grp / grp_m; \
    unsigned int m0 = bm * (BM), n0 = bn * (BN); \
    if (m0 >= M || n0 >= N) return; \
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u; \
    unsigned int wm = warp >> 1, wn = warp & 1u; \
    unsigned int g = lane >> 2, t = lane & 3u; \
    unsigned int nb = K >> 5; \
    __shared__ alignas(16) signed char sm_A[3][(BM) * 32]; \
    __shared__ alignas(16) signed char sm_B[3][(BN) * 32]; \
    __shared__ float sm_sx[3][(BM)]; \
    __shared__ unsigned short sm_sw[3][(BN)]; \
    float acc[TM][TN][4]; \
    _Pragma("unroll") \
    for (unsigned int i = 0u; i < TM; ++i) \
        _Pragma("unroll") \
        for (unsigned int j = 0u; j < TN; ++j) { \
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; \
        } \
    DREX_IMMA_Q8A_LOAD_STAGE(0, 0u, BM, BN); \
    if (nb > 1u) DREX_IMMA_Q8A_LOAD_STAGE(1, 1u, BM, BN); \
    if (nb > 1u) cp_async_wait_1(); else cp_async_wait_0(); \
    __syncthreads(); \
    for (unsigned int kb = 0u; kb < nb; ++kb) { \
        unsigned int cur = kb % 3u; \
        if (kb + 2u < nb) { \
            unsigned int spf = (kb + 2u) % 3u; \
            DREX_IMMA_Q8A_LOAD_STAGE(spf, kb + 2u, BM, BN); \
        } \
        unsigned int a0[TM], a1[TM], a2[TM], a3[TM]; \
        float sx0[TM], sx1[TM]; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int r0 = wm * (WM) + im * 16u + g; \
            unsigned int r1 = r0 + 8u; \
            unsigned int c0_0 = (0u ^ ((r0 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c1_0 = (1u ^ ((r0 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c0_1 = (0u ^ ((r1 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c1_1 = (1u ^ ((r1 >> 2) & 1u)) * 16u + t * 4u; \
            a0[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r0 * 32u + c0_0]); \
            a1[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r1 * 32u + c0_1]); \
            a2[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r0 * 32u + c1_0]); \
            a3[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r1 * 32u + c1_1]); \
            sx0[im] = sm_sx[cur][r0]; \
            sx1[im] = sm_sx[cur][r1]; \
        } \
        _Pragma("unroll") \
        for (unsigned int jn = 0u; jn < TN; ++jn) { \
            unsigned int nr = wn * (WN) + jn * 8u + g; \
            unsigned int bc0 = (0u ^ ((nr >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int bc1 = (1u ^ ((nr >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(&sm_B[cur][nr * 32u + bc0]); \
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(&sm_B[cur][nr * 32u + bc1]); \
            unsigned int nc = wn * (WN) + jn * 8u + t * 2u; \
            float sw0 = fp16_to_f32(sm_sw[cur][nc]); \
            float sw1 = fp16_to_f32(sm_sw[cur][nc + 1u]); \
            _Pragma("unroll") \
            for (unsigned int im = 0u; im < TM; ++im) { \
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a0[im]), "r"(a1[im]), "r"(a2[im]), "r"(a3[im]), "r"(b0), "r"(b1), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[im][jn][0] = fmaf(sx0[im] * sw0, (float)d0, acc[im][jn][0]); \
                acc[im][jn][1] = fmaf(sx0[im] * sw1, (float)d1, acc[im][jn][1]); \
                acc[im][jn][2] = fmaf(sx1[im] * sw0, (float)d2, acc[im][jn][2]); \
                acc[im][jn][3] = fmaf(sx1[im] * sw1, (float)d3, acc[im][jn][3]); \
            } \
        } \
        if (kb + 2u < nb) cp_async_wait_1(); \
        else if (kb + 1u < nb) cp_async_wait_0(); \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (unsigned int jn = 0u; jn < TN; ++jn) { \
        unsigned int col = n0 + wn * (WN) + jn * 8u + t * 2u; \
        if (col >= N) continue; \
        bool has1 = (col + 1u < N); \
        float bv0 = has_bias ? __ldg(&bias[col]) : 0.0f; \
        float bv1 = (has_bias && has1) ? __ldg(&bias[col + 1u]) : 0.0f; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int row0 = m0 + wm * (WM) + im * 16u + g; \
            unsigned int row1 = row0 + 8u; \
            if (row0 < M) { \
                float v0 = acc[im][jn][0] + bv0, v1 = acc[im][jn][1] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row0 * N + col]) = f32x2_to_bf16x2_hw(v0, v1); \
                else Y[(unsigned long long)row0 * N + col] = f32_to_bf16(v0); \
            } \
            if (row1 < M) { \
                float v2 = acc[im][jn][2] + bv0, v3 = acc[im][jn][3] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row1 * N + col]) = f32x2_to_bf16x2_hw(v2, v3); \
                else Y[(unsigned long long)row1 * N + col] = f32_to_bf16(v2); \
            } \
        } \
    } \
}

DREX_DEFINE_IMMA_Q8A(drex_imma_q8a_32x64_s3,  32,  64, 16, 32)
DREX_DEFINE_IMMA_Q8A(drex_imma_q8a_64x64_s3,  64,  64, 32, 32)
DREX_DEFINE_IMMA_Q8A(drex_imma_q8a_64x128_s3, 64, 128, 32, 64)
DREX_DEFINE_IMMA_Q8A(drex_imma_q8a_128x64_s3, 128, 64, 64, 32)
#endif

} // extern "C"
)CU";

static const char* kCudaFastImmaQ4Src = R"CU(
extern "C" {

#if __CUDA_ARCH__ >= 800
#define DREX_IMMA_Q4A_LOAD_STAGE(STG, KB_IDX, BM, BN) \
    do { \
        unsigned int _kb = (KB_IDX); \
        unsigned int _koff = _kb * 32u; \
        unsigned int _koff4 = _kb * 16u; \
        for (unsigned int _i = tid; _i < (BM) * 2u; _i += 128u) { \
            unsigned int _r = _i >> 1, _c16 = _i & 1u; \
            unsigned int _cs = _c16 ^ ((_r >> 2) & 1u); \
            unsigned int _gm = m0 + _r; \
            signed char* _dst = &sm_A[(STG)][_r * 32u + _cs * 16u]; \
            if (_gm < M) cp_async_16(_dst, X_qs + (unsigned long long)_gm * K + _koff + _c16 * 16u); \
            else *reinterpret_cast<uint4*>(_dst) = make_uint4(0, 0, 0, 0); \
        } \
        for (unsigned int _r = tid; _r < (BN); _r += 128u) { \
            unsigned int _gn = n0 + _r; \
            unsigned char* _dst = &sm_B[(STG)][_r * 16u]; \
            if (_gn < N) cp_async_16(_dst, W_qs + (unsigned long long)_gn * (K >> 1) + _koff4); \
            else *reinterpret_cast<uint4*>(_dst) = make_uint4(0, 0, 0, 0); \
        } \
        cp_async_commit(); \
        for (unsigned int _r = tid; _r < (BM); _r += 128u) { \
            unsigned int _gm = m0 + _r; \
            sm_sx[(STG)][_r] = (_gm < M) ? __ldg(&X_sc[(unsigned long long)_gm * nb + _kb]) : 0.0f; \
            sm_xs[(STG)][_r] = (_gm < M) ? (-8.0f * __ldg(&X_sum[(unsigned long long)_gm * nb + _kb])) : 0.0f; \
        } \
        for (unsigned int _r = tid; _r < (BN); _r += 128u) { \
            unsigned int _gn = n0 + _r; \
            sm_sw[(STG)][_r] = (_gn < N) ? __ldg(&W_sc[(unsigned long long)_gn * nb + _kb]) : (unsigned short)0u; \
        } \
    } while (0)

#define DREX_DEFINE_IMMA_Q4A(NAME, BM, BN, WM, WN) \
__global__ void __launch_bounds__(128) NAME( \
    const signed char* __restrict__ X_qs, const float* __restrict__ X_sc, const float* __restrict__ X_sum, \
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, \
    const float* __restrict__ bias, unsigned short* __restrict__ Y, \
    unsigned int M, unsigned int N, unsigned int K, int has_bias) \
{ \
    constexpr unsigned int TM = (WM) / 16u; \
    constexpr unsigned int TN = (WN) / 8u; \
    unsigned int grid_m = (M + (BM) - 1u) / (BM); \
    unsigned int grid_n = (N + (BN) - 1u) / (BN); \
    unsigned int grp_sz = 8u * grid_n; \
    unsigned int grp_id = blockIdx.x / grp_sz; \
    unsigned int first_m = grp_id * 8u; \
    unsigned int grp_m = (grid_m - first_m < 8u) ? (grid_m - first_m) : 8u; \
    unsigned int in_grp = blockIdx.x % grp_sz; \
    unsigned int bm = first_m + (in_grp % grp_m); \
    unsigned int bn = in_grp / grp_m; \
    unsigned int m0 = bm * (BM), n0 = bn * (BN); \
    if (m0 >= M || n0 >= N) return; \
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u; \
    unsigned int wm = warp >> 1, wn = warp & 1u; \
    unsigned int g = lane >> 2, t = lane & 3u; \
    unsigned int nb = K >> 5; \
    __shared__ alignas(16) signed char sm_A[3][(BM) * 32]; \
    __shared__ alignas(16) unsigned char sm_B[3][(BN) * 16]; \
    __shared__ float sm_sx[3][(BM)]; \
    __shared__ float sm_xs[3][(BM)]; \
    __shared__ unsigned short sm_sw[3][(BN)]; \
    float acc[TM][TN][4]; \
    _Pragma("unroll") \
    for (unsigned int i = 0u; i < TM; ++i) \
        _Pragma("unroll") \
        for (unsigned int j = 0u; j < TN; ++j) { \
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; \
        } \
    DREX_IMMA_Q4A_LOAD_STAGE(0, 0u, BM, BN); \
    if (nb > 1u) DREX_IMMA_Q4A_LOAD_STAGE(1, 1u, BM, BN); \
    if (nb > 1u) cp_async_wait_1(); else cp_async_wait_0(); \
    __syncthreads(); \
    for (unsigned int kb = 0u; kb < nb; ++kb) { \
        unsigned int cur = kb % 3u; \
        if (kb + 2u < nb) { \
            unsigned int spf = (kb + 2u) % 3u; \
            DREX_IMMA_Q4A_LOAD_STAGE(spf, kb + 2u, BM, BN); \
        } \
        unsigned int a0[TM], a1[TM], a2[TM], a3[TM]; \
        float sx0[TM], sx1[TM], xs0[TM], xs1[TM]; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int r0 = wm * (WM) + im * 16u + g; \
            unsigned int r1 = r0 + 8u; \
            unsigned int c0_0 = (0u ^ ((r0 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c1_0 = (1u ^ ((r0 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c0_1 = (0u ^ ((r1 >> 2) & 1u)) * 16u + t * 4u; \
            unsigned int c1_1 = (1u ^ ((r1 >> 2) & 1u)) * 16u + t * 4u; \
            a0[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r0 * 32u + c0_0]); \
            a1[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r1 * 32u + c0_1]); \
            a2[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r0 * 32u + c1_0]); \
            a3[im] = *reinterpret_cast<const unsigned int*>(&sm_A[cur][r1 * 32u + c1_1]); \
            sx0[im] = sm_sx[cur][r0]; sx1[im] = sm_sx[cur][r1]; \
            xs0[im] = sm_xs[cur][r0]; xs1[im] = sm_xs[cur][r1]; \
        } \
        _Pragma("unroll") \
        for (unsigned int jn = 0u; jn < TN; ++jn) { \
            unsigned int nr = wn * (WN) + jn * 8u + g; \
            unsigned int w32 = *reinterpret_cast<const unsigned int*>(&sm_B[cur][nr * 16u + t * 4u]); \
            unsigned int b0 = w32 & 0x0F0F0F0Fu; \
            unsigned int b1 = (w32 >> 4) & 0x0F0F0F0Fu; \
            unsigned int nc = wn * (WN) + jn * 8u + t * 2u; \
            float sw0 = fp16_to_f32(sm_sw[cur][nc]); \
            float sw1 = fp16_to_f32(sm_sw[cur][nc + 1u]); \
            _Pragma("unroll") \
            for (unsigned int im = 0u; im < TM; ++im) { \
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n" \
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) \
                    : "r"(a0[im]), "r"(a1[im]), "r"(a2[im]), "r"(a3[im]), "r"(b0), "r"(b1), \
                      "r"(0), "r"(0), "r"(0), "r"(0)); \
                acc[im][jn][0] = fmaf(sw0, fmaf(sx0[im], (float)d0, xs0[im]), acc[im][jn][0]); \
                acc[im][jn][1] = fmaf(sw1, fmaf(sx0[im], (float)d1, xs0[im]), acc[im][jn][1]); \
                acc[im][jn][2] = fmaf(sw0, fmaf(sx1[im], (float)d2, xs1[im]), acc[im][jn][2]); \
                acc[im][jn][3] = fmaf(sw1, fmaf(sx1[im], (float)d3, xs1[im]), acc[im][jn][3]); \
            } \
        } \
        if (kb + 2u < nb) cp_async_wait_1(); \
        else if (kb + 1u < nb) cp_async_wait_0(); \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (unsigned int jn = 0u; jn < TN; ++jn) { \
        unsigned int col = n0 + wn * (WN) + jn * 8u + t * 2u; \
        if (col >= N) continue; \
        bool has1 = (col + 1u < N); \
        float bv0 = has_bias ? __ldg(&bias[col]) : 0.0f; \
        float bv1 = (has_bias && has1) ? __ldg(&bias[col + 1u]) : 0.0f; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int row0 = m0 + wm * (WM) + im * 16u + g; \
            unsigned int row1 = row0 + 8u; \
            if (row0 < M) { \
                float v0 = acc[im][jn][0] + bv0, v1 = acc[im][jn][1] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row0 * N + col]) = f32x2_to_bf16x2_hw(v0, v1); \
                else Y[(unsigned long long)row0 * N + col] = f32_to_bf16(v0); \
            } \
            if (row1 < M) { \
                float v2 = acc[im][jn][2] + bv0, v3 = acc[im][jn][3] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row1 * N + col]) = f32x2_to_bf16x2_hw(v2, v3); \
                else Y[(unsigned long long)row1 * N + col] = f32_to_bf16(v2); \
            } \
        } \
    } \
}

DREX_DEFINE_IMMA_Q4A(drex_imma_q4a_32x64_s3,  32,  64, 16, 32)
DREX_DEFINE_IMMA_Q4A(drex_imma_q4a_64x64_s3,  64,  64, 32, 32)
DREX_DEFINE_IMMA_Q4A(drex_imma_q4a_64x128_s3, 64, 128, 32, 64)
DREX_DEFINE_IMMA_Q4A(drex_imma_q4a_128x64_s3, 128, 64, 64, 32)
#endif

} // extern "C"
)CU";

static const char* kCudaFastGemmaFusionsSrc = R"CU(
extern "C" {

// Fused 4-norm sandwich: residual += rmsnorm(delta, g_delta); norm_out = rmsnorm(residual, g_next)
__global__ void drex_fused_norm_res_norm_bf16_vec4(
    unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ g_delta,
    const unsigned short* __restrict__ g_next,
    unsigned short* __restrict__ norm_out,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, d4 = D >> 3;
    uint4*       r4  = reinterpret_cast<uint4*>(residual + (unsigned long long)m * D);
    const uint4* d4p = reinterpret_cast<const uint4*>(delta + (unsigned long long)m * D);
    const uint4* gd4 = reinterpret_cast<const uint4*>(g_delta);
    const uint4* gn4 = reinterpret_cast<const uint4*>(g_next);
    uint4*       n4  = reinterpret_cast<uint4*>(norm_out + (unsigned long long)m * D);
    __shared__ float smem[8];

    if (d4 <= 256u) {
        uint4 dv = (tid < d4) ? d4p[tid] : make_uint4(0,0,0,0);
        float d0=0,d1=0,d2=0,d3=0,d4v=0,d5=0,d6=0,d7=0, ss = 0.0f;
        if (tid < d4) {
            bf16x2_to_f32x2_fast(dv.x, d0, d1);  ss = fmaf(d0, d0, fmaf(d1, d1, ss));
            bf16x2_to_f32x2_fast(dv.y, d2, d3);  ss = fmaf(d2, d2, fmaf(d3, d3, ss));
            bf16x2_to_f32x2_fast(dv.z, d4v, d5); ss = fmaf(d4v, d4v, fmaf(d5, d5, ss));
            bf16x2_to_f32x2_fast(dv.w, d6, d7);  ss = fmaf(d6, d6, fmaf(d7, d7, ss));
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0u) smem[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < 8u) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        float inv_d = smem[0];

        uint4 sum_reg = make_uint4(0,0,0,0);
        float ss2 = 0.0f;
        if (tid < d4) {
            uint4 rv = r4[tid], gdv = __ldg(&gd4[tid]);
            auto step2 = [&](unsigned int ru, unsigned int gu, float da, float db, unsigned int& out_u) {
                float r0, r1, g0, g1, n0, n1, s0, s1;
                bf16x2_to_f32x2_fast(ru, r0, r1); bf16x2_to_f32x2_fast(gu, g0, g1);
                float nd0 = da * inv_d * (zero_centered ? (1.0f + g0) : g0);
                float nd1 = db * inv_d * (zero_centered ? (1.0f + g1) : g1);
                bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(nd0, nd1), n0, n1);
                out_u = f32x2_to_bf16x2_hw(r0 + n0, r1 + n1);
                bf16x2_to_f32x2_fast(out_u, s0, s1);
                ss2 = fmaf(s0, s0, fmaf(s1, s1, ss2));
            };
            step2(rv.x, gdv.x, d0,  d1, sum_reg.x);
            step2(rv.y, gdv.y, d2,  d3, sum_reg.y);
            step2(rv.z, gdv.z, d4v, d5, sum_reg.z);
            step2(rv.w, gdv.w, d6,  d7, sum_reg.w);
            r4[tid] = sum_reg;
        }
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0u) smem[warp] = ss2;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < 8u) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        if (tid < d4) {
            float inv_r = smem[0];
            uint4 gnv = __ldg(&gn4[tid]), out;
            float x0, x1, g0, g1;
            bf16x2_to_f32x2_fast(sum_reg.x, x0, x1); bf16x2_to_f32x2_fast(gnv.x, g0, g1);
            out.x = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.y, x0, x1); bf16x2_to_f32x2_fast(gnv.y, g0, g1);
            out.y = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.z, x0, x1); bf16x2_to_f32x2_fast(gnv.z, g0, g1);
            out.z = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
            bf16x2_to_f32x2_fast(sum_reg.w, x0, x1); bf16x2_to_f32x2_fast(gnv.w, g0, g1);
            out.w = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
            n4[tid] = out;
        }
        return;
    }

    float ss = 0.0f;
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 dv = d4p[i]; float a, b;
        bf16x2_to_f32x2_fast(dv.x, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.y, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.z, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.w, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_d = smem[0], ss2 = 0.0f;
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 dv = d4p[i], rv = r4[i], gdv = __ldg(&gd4[i]), sreg;
        auto st2 = [&](unsigned int du, unsigned int ru, unsigned int gu, unsigned int& ou) {
            float d0, d1, r0, r1, g0, g1, n0, n1, s0, s1;
            bf16x2_to_f32x2_fast(du, d0, d1); bf16x2_to_f32x2_fast(ru, r0, r1); bf16x2_to_f32x2_fast(gu, g0, g1);
            bf16x2_to_f32x2_fast(f32x2_to_bf16x2_hw(d0 * inv_d * (zero_centered ? (1.0f + g0) : g0),
                                                    d1 * inv_d * (zero_centered ? (1.0f + g1) : g1)), n0, n1);
            ou = f32x2_to_bf16x2_hw(r0 + n0, r1 + n1);
            bf16x2_to_f32x2_fast(ou, s0, s1); ss2 = fmaf(s0, s0, fmaf(s1, s1, ss2));
        };
        st2(dv.x, rv.x, gdv.x, sreg.x); st2(dv.y, rv.y, gdv.y, sreg.y);
        st2(dv.z, rv.z, gdv.z, sreg.z); st2(dv.w, rv.w, gdv.w, sreg.w);
        r4[i] = sreg;
    }
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0u) smem[warp] = ss2;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_r = smem[0];
    for (unsigned int i = tid; i < d4; i += 256u) {
        uint4 sreg = r4[i], gnv = __ldg(&gn4[i]), out;
        float x0, x1, g0, g1;
        bf16x2_to_f32x2_fast(sreg.x, x0, x1); bf16x2_to_f32x2_fast(gnv.x, g0, g1);
        out.x = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(sreg.y, x0, x1); bf16x2_to_f32x2_fast(gnv.y, g0, g1);
        out.y = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(sreg.z, x0, x1); bf16x2_to_f32x2_fast(gnv.z, g0, g1);
        out.z = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(sreg.w, x0, x1); bf16x2_to_f32x2_fast(gnv.w, g0, g1);
        out.w = f32x2_to_bf16x2_hw(x0 * inv_r * (zero_centered ? (1.0f + g0) : g0), x1 * inv_r * (zero_centered ? (1.0f + g1) : g1));
        n4[i] = out;
    }
}

// Fast 1-block-per-token vectorized QK-Norm + half-split RoPE + KV-Scatter (hd <= 256, hd % 16 == 0)
__global__ void drex_rope_kv_scatter_packed_qknorm_fast(
    const unsigned short* __restrict__ QKV,
    const unsigned short* __restrict__ q_norm_w,
    const unsigned short* __restrict__ k_norm_w,
    unsigned short* __restrict__ Q_out,
    unsigned short* __restrict__ K_cache,
    unsigned short* __restrict__ V_cache,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    const unsigned int* __restrict__ d_pos_arr,
    const unsigned int* __restrict__ d_seq_offs,
    const unsigned int* __restrict__ d_seq_lens,
    unsigned int B, unsigned int total_tok, unsigned int num_heads, unsigned int num_kv_heads,
    unsigned int head_dim, unsigned int max_seq, unsigned int layer_idx, unsigned int num_layers,
    float eps, int zero_centered, int has_qn, int has_kn)
{
    unsigned int gt = blockIdx.x;
    if (gt >= total_tok) return;
    unsigned int b = 0u, pos = 0u;
    if (B == 1u) { pos = d_pos_arr[0] + gt; }
    else {
        for (unsigned int bi = 0u; bi < B; ++bi) {
            unsigned int off = d_seq_offs[bi], sl = d_seq_lens[bi];
            if (gt >= off && gt < off + sl) { b = bi; pos = d_pos_arr[bi] + (gt - off); break; }
        }
    }
    if (pos >= max_seq) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned int q_dim = num_heads * head_dim, kv_dim = num_kv_heads * head_dim;
    unsigned int half = head_dim >> 1, half2 = half >> 1;
    const unsigned short* row = QKV + (unsigned long long)gt * (q_dim + 2u * kv_dim);
    const float* cs = cos_tbl + (unsigned long long)pos * half;
    const float* sn = sin_tbl + (unsigned long long)pos * half;
    const unsigned long long layer_stride = (unsigned long long)num_kv_heads * max_seq * head_dim;
    const unsigned long long kv_layer_base = (unsigned long long)b * num_layers * layer_stride
                                           + (unsigned long long)layer_idx * layer_stride;

    for (unsigned int h = warp; h < num_heads; h += 4u) {
        const unsigned short* q_in = row + (unsigned long long)h * head_dim;
        unsigned short* q_dst = Q_out + ((unsigned long long)gt * num_heads + h) * head_dim;
        float inv_q = 1.0f;
        if (has_qn) {
            float ss = 0.0f;
            for (unsigned int d2 = lane; d2 < half2; d2 += 32u) {
                unsigned int d = d2 << 1; float a0, a1, b0, b1;
                bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&q_in[d]), a0, a1);
                bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&q_in[d + half]), b0, b1);
                ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, fmaf(b1, b1, ss))));
            }
            ss = warp_reduce_sum(ss);
            inv_q = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss / (float)head_dim + eps), 0);
        }
        for (unsigned int d2 = lane; d2 < half2; d2 += 32u) {
            unsigned int d = d2 << 1; float x0a, x0b, x1a, x1b;
            bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&q_in[d]), x0a, x0b);
            bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&q_in[d + half]), x1a, x1b);
            if (has_qn) {
                float g0a, g0b, g1a, g1b;
                bf16x2_to_f32x2_fast(__ldg(reinterpret_cast<const unsigned int*>(&q_norm_w[d])), g0a, g0b);
                bf16x2_to_f32x2_fast(__ldg(reinterpret_cast<const unsigned int*>(&q_norm_w[d + half])), g1a, g1b);
                x0a *= inv_q * (zero_centered ? (1.0f + g0a) : g0a);
                x0b *= inv_q * (zero_centered ? (1.0f + g0b) : g0b);
                x1a *= inv_q * (zero_centered ? (1.0f + g1a) : g1a);
                x1b *= inv_q * (zero_centered ? (1.0f + g1b) : g1b);
            }
            float2 c2 = __ldg(reinterpret_cast<const float2*>(&cs[d]));
            float2 s2 = __ldg(reinterpret_cast<const float2*>(&sn[d]));
            *reinterpret_cast<unsigned int*>(&q_dst[d])        = f32x2_to_bf16x2_hw(x0a * c2.x - x1a * s2.x, x0b * c2.y - x1b * s2.y);
            *reinterpret_cast<unsigned int*>(&q_dst[d + half]) = f32x2_to_bf16x2_hw(x1a * c2.x + x0a * s2.x, x1b * c2.y + x0b * s2.y);
        }
    }
    for (unsigned int h = warp; h < num_kv_heads; h += 4u) {
        const unsigned short* k_in = row + q_dim + (unsigned long long)h * head_dim;
        const unsigned short* v_in = row + q_dim + kv_dim + (unsigned long long)h * head_dim;
        const unsigned long long dst_off = kv_layer_base + ((unsigned long long)h * max_seq + pos) * head_dim;
        float inv_k = 1.0f;
        if (has_kn) {
            float ss = 0.0f;
            for (unsigned int d2 = lane; d2 < half2; d2 += 32u) {
                unsigned int d = d2 << 1; float a0, a1, b0, b1;
                bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&k_in[d]), a0, a1);
                bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&k_in[d + half]), b0, b1);
                ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, fmaf(b1, b1, ss))));
            }
            ss = warp_reduce_sum(ss);
            inv_k = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss / (float)head_dim + eps), 0);
        }
        for (unsigned int d2 = lane; d2 < half2; d2 += 32u) {
            unsigned int d = d2 << 1; float x0a, x0b, x1a, x1b;
            bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&k_in[d]), x0a, x0b);
            bf16x2_to_f32x2_fast(*reinterpret_cast<const unsigned int*>(&k_in[d + half]), x1a, x1b);
            if (has_kn) {
                float g0a, g0b, g1a, g1b;
                bf16x2_to_f32x2_fast(__ldg(reinterpret_cast<const unsigned int*>(&k_norm_w[d])), g0a, g0b);
                bf16x2_to_f32x2_fast(__ldg(reinterpret_cast<const unsigned int*>(&k_norm_w[d + half])), g1a, g1b);
                x0a *= inv_k * (zero_centered ? (1.0f + g0a) : g0a);
                x0b *= inv_k * (zero_centered ? (1.0f + g0b) : g0b);
                x1a *= inv_k * (zero_centered ? (1.0f + g1a) : g1a);
                x1b *= inv_k * (zero_centered ? (1.0f + g1b) : g1b);
            }
            float2 c2 = __ldg(reinterpret_cast<const float2*>(&cs[d]));
            float2 s2 = __ldg(reinterpret_cast<const float2*>(&sn[d]));
            *reinterpret_cast<unsigned int*>(&K_cache[dst_off + d])        = f32x2_to_bf16x2_hw(x0a * c2.x - x1a * s2.x, x0b * c2.y - x1b * s2.y);
            *reinterpret_cast<unsigned int*>(&K_cache[dst_off + d + half]) = f32x2_to_bf16x2_hw(x1a * c2.x + x0a * s2.x, x1b * c2.y + x0b * s2.y);
        }
        unsigned int hd8 = head_dim >> 3;
        for (unsigned int d8 = lane; d8 < hd8; d8 += 32u) {
            reinterpret_cast<uint4*>(V_cache + dst_off)[d8] = reinterpret_cast<const uint4*>(v_in)[d8];
        }
    }
}

} // extern "C"
)CU";

static const char* kCudaFastImmaWideQ8Src = R"CU(
extern "C" {

#if __CUDA_ARCH__ >= 800
// 8-warp (256 threads) ldmatrix.x4 BK=64 2-stage cp.async Q8_0 IMMA (~41 TOPS, full FP32 acc, K % 64 == 0!)
#define DREX_DEFINE_IMMA_Q8A_8W(NAME, BM, BN, WM, WN, W_N_SHIFT, W_N_MASK) \
__global__ void __launch_bounds__(256, 2) NAME( \
    const signed char* __restrict__ X_qs, const float* __restrict__ X_sc, \
    const signed char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, \
    const float* __restrict__ bias, unsigned short* __restrict__ Y, \
    unsigned int M, unsigned int N, unsigned int K, int has_bias) \
{ \
    constexpr unsigned int TM = (WM) / 16u; \
    constexpr unsigned int TN = (WN) / 8u; \
    constexpr unsigned int NG = (TN) / 2u; \
    unsigned int grid_m = (M + (BM) - 1u) / (BM); \
    unsigned int grid_n = (N + (BN) - 1u) / (BN); \
    unsigned int grp_sz = 8u * grid_n; \
    unsigned int grp_id = blockIdx.x / grp_sz; \
    unsigned int first_m = grp_id * 8u; \
    unsigned int grp_m = (grid_m - first_m < 8u) ? (grid_m - first_m) : 8u; \
    unsigned int in_grp = blockIdx.x % grp_sz; \
    unsigned int bm = first_m + (in_grp % grp_m); \
    unsigned int bn = in_grp / grp_m; \
    unsigned int m0 = bm * (BM), n0 = bn * (BN); \
    if (m0 >= M || n0 >= N) return; \
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u; \
    unsigned int wm = warp >> (W_N_SHIFT), wn = warp & (W_N_MASK); \
    unsigned int g = lane >> 2, t = lane & 3u; \
    unsigned int nb = K >> 5, nb2 = nb >> 1; \
    extern __shared__ unsigned char smem_imma[]; \
    signed char* sm_A = reinterpret_cast<signed char*>(smem_imma); \
    signed char* sm_B = sm_A + 2 * (BM) * 64; \
    float* sm_sx = reinterpret_cast<float*>(sm_B + 2 * (BN) * 64); \
    float* sm_sw = sm_sx + 2 * (BM) * 2; \
    float acc[TM][TN][4]; \
    _Pragma("unroll") \
    for (unsigned int i = 0u; i < TM; ++i) \
        _Pragma("unroll") \
        for (unsigned int j = 0u; j < TN; ++j) { acc[i][j][0]=0.0f; acc[i][j][1]=0.0f; acc[i][j][2]=0.0f; acc[i][j][3]=0.0f; } \
    auto load_stage = [&](unsigned int stg, unsigned int kb2) { \
        unsigned int kb0 = kb2 * 2u, koff = kb0 * 32u; \
        signed char* pA = sm_A + stg * ((BM) * 64u); \
        signed char* pB = sm_B + stg * ((BN) * 64u); \
        float* pSx = sm_sx + stg * ((BM) * 2u); \
        float* pSw = sm_sw + stg * ((BN) * 2u); \
        for (unsigned int idx = tid; idx < (BM) * 4u; idx += 256u) { \
            unsigned int r = idx >> 2, c16 = idx & 3u, cs = c16 ^ (r & 3u); \
            unsigned int gm = m0 + r; \
            if (gm < M) cp_async_16(&pA[r * 64u + cs * 16u], X_qs + (unsigned long long)gm * K + koff + c16 * 16u); \
            else *reinterpret_cast<uint4*>(&pA[r * 64u + cs * 16u]) = make_uint4(0,0,0,0); \
        } \
        for (unsigned int idx = tid; idx < (BN) * 4u; idx += 256u) { \
            unsigned int r = idx >> 2, c16 = idx & 3u, cs = c16 ^ (r & 3u); \
            unsigned int gn = n0 + r; \
            if (gn < N) cp_async_16(&pB[r * 64u + cs * 16u], W_qs + (unsigned long long)gn * K + koff + c16 * 16u); \
            else *reinterpret_cast<uint4*>(&pB[r * 64u + cs * 16u]) = make_uint4(0,0,0,0); \
        } \
        cp_async_commit(); \
        for (unsigned int idx = tid; idx < (BM) * 2u; idx += 256u) { \
            unsigned int r = idx >> 1, sub = idx & 1u, gm = m0 + r; \
            pSx[sub * (BM) + r] = (gm < M) ? __ldg(&X_sc[(unsigned long long)gm * nb + kb0 + sub]) : 0.0f; \
        } \
        for (unsigned int idx = tid; idx < (BN) * 2u; idx += 256u) { \
            unsigned int r = idx >> 1, sub = idx & 1u, gn = n0 + r; \
            pSw[sub * (BN) + r] = (gn < N) ? fp16_to_f32(__ldg(&W_sc[(unsigned long long)gn * nb + kb0 + sub])) : 0.0f; \
        } \
    }; \
    load_stage(0u, 0u); \
    cp_async_wait_0(); \
    __syncthreads(); \
    for (unsigned int kb2 = 0u; kb2 < nb2; ++kb2) { \
        unsigned int cur = kb2 & 1u; \
        if (kb2 + 1u < nb2) load_stage(cur ^ 1u, kb2 + 1u); \
        const signed char* pA = sm_A + cur * ((BM) * 64u); \
        const signed char* pB = sm_B + cur * ((BN) * 64u); \
        const float* pSx = sm_sx + cur * ((BM) * 2u); \
        const float* pSw = sm_sw + cur * ((BN) * 2u); \
        _Pragma("unroll") \
        for (unsigned int sub = 0u; sub < 2u; ++sub) { \
            unsigned int a0[TM], a1[TM], a2[TM], a3[TM]; \
            float sx0[TM], sx1[TM]; \
            _Pragma("unroll") \
            for (unsigned int im = 0u; im < TM; ++im) { \
                unsigned int ar = wm * (WM) + im * 16u + (lane & 15u); \
                unsigned int ac16 = (sub * 2u + (lane >> 4)) ^ (ar & 3u); \
                unsigned int aaddr = smem_u32(&pA[ar * 64u + ac16 * 16u]); \
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                             : "=r"(a0[im]), "=r"(a1[im]), "=r"(a2[im]), "=r"(a3[im]) : "r"(aaddr)); \
                unsigned int r0 = wm * (WM) + im * 16u + g; \
                sx0[im] = pSx[sub * (BM) + r0]; \
                sx1[im] = pSx[sub * (BM) + r0 + 8u]; \
            } \
            _Pragma("unroll") \
            for (unsigned int ng = 0u; ng < NG; ++ng) { \
                unsigned int br = wn * (WN) + ng * 16u + ((lane >> 4) * 8u) + (lane & 7u); \
                unsigned int bc16 = (sub * 2u + ((lane >> 3) & 1u)) ^ (br & 3u); \
                unsigned int bf[4]; \
                unsigned int baddr = smem_u32(&pB[br * 64u + bc16 * 16u]); \
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                             : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr)); \
                unsigned int nc0 = wn * (WN) + (ng * 2u) * 8u + t * 2u; \
                float sw00 = pSw[sub * (BN) + nc0],     sw01 = pSw[sub * (BN) + nc0 + 1u]; \
                float sw10 = pSw[sub * (BN) + nc0 + 8u], sw11 = pSw[sub * (BN) + nc0 + 9u]; \
                _Pragma("unroll") \
                for (unsigned int im = 0u; im < TM; ++im) { \
                    int d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0; \
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n" \
                        : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) : "r"(a0[im]),"r"(a1[im]),"r"(a2[im]),"r"(a3[im]),"r"(bf[0]),"r"(bf[1]),"r"(0),"r"(0),"r"(0),"r"(0)); \
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n" \
                        : "=r"(e0),"=r"(e1),"=r"(e2),"=r"(e3) : "r"(a0[im]),"r"(a1[im]),"r"(a2[im]),"r"(a3[im]),"r"(bf[2]),"r"(bf[3]),"r"(0),"r"(0),"r"(0),"r"(0)); \
                    acc[im][ng*2][0]   = fmaf(sx0[im] * sw00, (float)d0, acc[im][ng*2][0]); \
                    acc[im][ng*2][1]   = fmaf(sx0[im] * sw01, (float)d1, acc[im][ng*2][1]); \
                    acc[im][ng*2][2]   = fmaf(sx1[im] * sw00, (float)d2, acc[im][ng*2][2]); \
                    acc[im][ng*2][3]   = fmaf(sx1[im] * sw01, (float)d3, acc[im][ng*2][3]); \
                    acc[im][ng*2+1][0] = fmaf(sx0[im] * sw10, (float)e0, acc[im][ng*2+1][0]); \
                    acc[im][ng*2+1][1] = fmaf(sx0[im] * sw11, (float)e1, acc[im][ng*2+1][1]); \
                    acc[im][ng*2+1][2] = fmaf(sx1[im] * sw10, (float)e2, acc[im][ng*2+1][2]); \
                    acc[im][ng*2+1][3] = fmaf(sx1[im] * sw11, (float)e3, acc[im][ng*2+1][3]); \
                } \
            } \
        } \
        if (kb2 + 1u < nb2) cp_async_wait_0(); \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (unsigned int jn = 0u; jn < TN; ++jn) { \
        unsigned int col = n0 + wn * (WN) + jn * 8u + t * 2u; \
        if (col >= N) continue; \
        bool has1 = (col + 1u < N); \
        float bv0 = has_bias ? __ldg(&bias[col]) : 0.0f; \
        float bv1 = (has_bias && has1) ? __ldg(&bias[col + 1u]) : 0.0f; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int row0 = m0 + wm * (WM) + im * 16u + g, row1 = row0 + 8u; \
            if (row0 < M) { \
                float v0 = acc[im][jn][0] + bv0, v1 = acc[im][jn][1] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row0 * N + col]) = f32x2_to_bf16x2_hw(v0, v1); \
                else Y[(unsigned long long)row0 * N + col] = f32_to_bf16(v0); \
            } \
            if (row1 < M) { \
                float v2 = acc[im][jn][2] + bv0, v3 = acc[im][jn][3] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row1 * N + col]) = f32x2_to_bf16x2_hw(v2, v3); \
                else Y[(unsigned long long)row1 * N + col] = f32_to_bf16(v2); \
            } \
        } \
    } \
}

DREX_DEFINE_IMMA_Q8A_8W(drex_imma_q8a_64x128_8w,  64,  128, 32, 32, 2u, 3u)
DREX_DEFINE_IMMA_Q8A_8W(drex_imma_q8a_128x128_8w, 128, 128, 32, 64, 1u, 1u)
#undef DREX_DEFINE_IMMA_Q8A_8W
#endif

} // extern "C"
)CU";

static const char* kCudaFastImmaWideQ4Src = R"CU(
extern "C" {

#if __CUDA_ARCH__ >= 800
// 8-warp (256 threads) ldmatrix.x4(A) + packed 4-bit B, BK=64 2-stage cp.async Q4_0 IMMA!
#define DREX_DEFINE_IMMA_Q4A_8W(NAME, BM, BN, WM, WN, W_N_SHIFT, W_N_MASK) \
__global__ void __launch_bounds__(256, 2) NAME( \
    const signed char* __restrict__ X_qs, const float* __restrict__ X_sc, const float* __restrict__ X_sum, \
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, \
    const float* __restrict__ bias, unsigned short* __restrict__ Y, \
    unsigned int M, unsigned int N, unsigned int K, int has_bias) \
{ \
    constexpr unsigned int TM = (WM) / 16u; \
    constexpr unsigned int TN = (WN) / 8u; \
    unsigned int grid_m = (M + (BM) - 1u) / (BM); \
    unsigned int grid_n = (N + (BN) - 1u) / (BN); \
    unsigned int grp_sz = 8u * grid_n; \
    unsigned int grp_id = blockIdx.x / grp_sz; \
    unsigned int first_m = grp_id * 8u; \
    unsigned int grp_m = (grid_m - first_m < 8u) ? (grid_m - first_m) : 8u; \
    unsigned int in_grp = blockIdx.x % grp_sz; \
    unsigned int bm = first_m + (in_grp % grp_m); \
    unsigned int bn = in_grp / grp_m; \
    unsigned int m0 = bm * (BM), n0 = bn * (BN); \
    if (m0 >= M || n0 >= N) return; \
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u; \
    unsigned int wm = warp >> (W_N_SHIFT), wn = warp & (W_N_MASK); \
    unsigned int g = lane >> 2, t = lane & 3u; \
    unsigned int nb = K >> 5, nb2 = nb >> 1; \
    extern __shared__ unsigned char smem_imma[]; \
    signed char* sm_A = reinterpret_cast<signed char*>(smem_imma); \
    unsigned char* sm_B = reinterpret_cast<unsigned char*>(sm_A + 2 * (BM) * 64); \
    float* sm_sx = reinterpret_cast<float*>(sm_B + 2 * (BN) * 32); \
    float* sm_xs = sm_sx + 2 * (BM) * 2; \
    float* sm_sw = sm_xs + 2 * (BM) * 2; \
    float acc[TM][TN][4]; \
    _Pragma("unroll") \
    for (unsigned int i = 0u; i < TM; ++i) \
        _Pragma("unroll") \
        for (unsigned int j = 0u; j < TN; ++j) { acc[i][j][0]=0.0f; acc[i][j][1]=0.0f; acc[i][j][2]=0.0f; acc[i][j][3]=0.0f; } \
    auto load_stage = [&](unsigned int stg, unsigned int kb2) { \
        unsigned int kb0 = kb2 * 2u, koff = kb0 * 32u, koff4 = kb0 * 16u; \
        signed char* pA = sm_A + stg * ((BM) * 64u); \
        unsigned char* pB = sm_B + stg * ((BN) * 32u); \
        float* pSx = sm_sx + stg * ((BM) * 2u); \
        float* pXs = sm_xs + stg * ((BM) * 2u); \
        float* pSw = sm_sw + stg * ((BN) * 2u); \
        for (unsigned int idx = tid; idx < (BM) * 4u; idx += 256u) { \
            unsigned int r = idx >> 2, c16 = idx & 3u, cs = c16 ^ (r & 3u); \
            unsigned int gm = m0 + r; \
            if (gm < M) cp_async_16(&pA[r * 64u + cs * 16u], X_qs + (unsigned long long)gm * K + koff + c16 * 16u); \
            else *reinterpret_cast<uint4*>(&pA[r * 64u + cs * 16u]) = make_uint4(0,0,0,0); \
        } \
        for (unsigned int idx = tid; idx < (BN) * 2u; idx += 256u) { \
            unsigned int r = idx >> 1, sub = idx & 1u, gn = n0 + r; \
            unsigned char* dst = &pB[r * 32u + (sub ^ ((r >> 2) & 1u)) * 16u]; \
            if (gn < N) cp_async_16(dst, W_qs + (unsigned long long)gn * (K >> 1) + koff4 + sub * 16u); \
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0,0,0,0); \
        } \
        cp_async_commit(); \
        for (unsigned int idx = tid; idx < (BM) * 2u; idx += 256u) { \
            unsigned int r = idx >> 1, sub = idx & 1u, gm = m0 + r; \
            pSx[sub * (BM) + r] = (gm < M) ? __ldg(&X_sc[(unsigned long long)gm * nb + kb0 + sub]) : 0.0f; \
            pXs[sub * (BM) + r] = (gm < M) ? (-8.0f * __ldg(&X_sum[(unsigned long long)gm * nb + kb0 + sub])) : 0.0f; \
        } \
        for (unsigned int idx = tid; idx < (BN) * 2u; idx += 256u) { \
            unsigned int r = idx >> 1, sub = idx & 1u, gn = n0 + r; \
            pSw[sub * (BN) + r] = (gn < N) ? fp16_to_f32(__ldg(&W_sc[(unsigned long long)gn * nb + kb0 + sub])) : 0.0f; \
        } \
    }; \
    load_stage(0u, 0u); \
    cp_async_wait_0(); \
    __syncthreads(); \
    for (unsigned int kb2 = 0u; kb2 < nb2; ++kb2) { \
        unsigned int cur = kb2 & 1u; \
        if (kb2 + 1u < nb2) load_stage(cur ^ 1u, kb2 + 1u); \
        const signed char* pA = sm_A + cur * ((BM) * 64u); \
        const unsigned char* pB = sm_B + cur * ((BN) * 32u); \
        const float* pSx = sm_sx + cur * ((BM) * 2u); \
        const float* pXs = sm_xs + cur * ((BM) * 2u); \
        const float* pSw = sm_sw + cur * ((BN) * 2u); \
        _Pragma("unroll") \
        for (unsigned int sub = 0u; sub < 2u; ++sub) { \
            unsigned int a0[TM], a1[TM], a2[TM], a3[TM]; \
            float sx0[TM], sx1[TM], xs0[TM], xs1[TM]; \
            _Pragma("unroll") \
            for (unsigned int im = 0u; im < TM; ++im) { \
                unsigned int ar = wm * (WM) + im * 16u + (lane & 15u); \
                unsigned int ac16 = (sub * 2u + (lane >> 4)) ^ (ar & 3u); \
                unsigned int aaddr = smem_u32(&pA[ar * 64u + ac16 * 16u]); \
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
                             : "=r"(a0[im]), "=r"(a1[im]), "=r"(a2[im]), "=r"(a3[im]) : "r"(aaddr)); \
                unsigned int r0 = wm * (WM) + im * 16u + g; \
                sx0[im] = pSx[sub * (BM) + r0]; sx1[im] = pSx[sub * (BM) + r0 + 8u]; \
                xs0[im] = pXs[sub * (BM) + r0]; xs1[im] = pXs[sub * (BM) + r0 + 8u]; \
            } \
            _Pragma("unroll") \
            for (unsigned int jn = 0u; jn < TN; ++jn) { \
                unsigned int nr = wn * (WN) + jn * 8u + g; \
                unsigned int w32 = *reinterpret_cast<const unsigned int*>(&pB[nr * 32u + (sub ^ ((nr >> 2) & 1u)) * 16u + t * 4u]); \
                unsigned int b0 = w32 & 0x0F0F0F0Fu, b1 = (w32 >> 4) & 0x0F0F0F0Fu; \
                unsigned int nc = wn * (WN) + jn * 8u + t * 2u; \
                float sw0 = pSw[sub * (BN) + nc], sw1 = pSw[sub * (BN) + nc + 1u]; \
                _Pragma("unroll") \
                for (unsigned int im = 0u; im < TM; ++im) { \
                    int d0=0,d1=0,d2=0,d3=0; \
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n" \
                        : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3) : "r"(a0[im]),"r"(a1[im]),"r"(a2[im]),"r"(a3[im]),"r"(b0),"r"(b1),"r"(0),"r"(0),"r"(0),"r"(0)); \
                    acc[im][jn][0] = fmaf(sw0, fmaf(sx0[im], (float)d0, xs0[im]), acc[im][jn][0]); \
                    acc[im][jn][1] = fmaf(sw1, fmaf(sx0[im], (float)d1, xs0[im]), acc[im][jn][1]); \
                    acc[im][jn][2] = fmaf(sw0, fmaf(sx1[im], (float)d2, xs1[im]), acc[im][jn][2]); \
                    acc[im][jn][3] = fmaf(sw1, fmaf(sx1[im], (float)d3, xs1[im]), acc[im][jn][3]); \
                } \
            } \
        } \
        if (kb2 + 1u < nb2) cp_async_wait_0(); \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (unsigned int jn = 0u; jn < TN; ++jn) { \
        unsigned int col = n0 + wn * (WN) + jn * 8u + t * 2u; \
        if (col >= N) continue; \
        bool has1 = (col + 1u < N); \
        float bv0 = has_bias ? __ldg(&bias[col]) : 0.0f; \
        float bv1 = (has_bias && has1) ? __ldg(&bias[col + 1u]) : 0.0f; \
        _Pragma("unroll") \
        for (unsigned int im = 0u; im < TM; ++im) { \
            unsigned int row0 = m0 + wm * (WM) + im * 16u + g, row1 = row0 + 8u; \
            if (row0 < M) { \
                float v0 = acc[im][jn][0] + bv0, v1 = acc[im][jn][1] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row0 * N + col]) = f32x2_to_bf16x2_hw(v0, v1); \
                else Y[(unsigned long long)row0 * N + col] = f32_to_bf16(v0); \
            } \
            if (row1 < M) { \
                float v2 = acc[im][jn][2] + bv0, v3 = acc[im][jn][3] + bv1; \
                if (has1) *reinterpret_cast<unsigned int*>(&Y[(unsigned long long)row1 * N + col]) = f32x2_to_bf16x2_hw(v2, v3); \
                else Y[(unsigned long long)row1 * N + col] = f32_to_bf16(v2); \
            } \
        } \
    } \
}

DREX_DEFINE_IMMA_Q4A_8W(drex_imma_q4a_64x128_8w,  64,  128, 32, 32, 2u, 3u)
DREX_DEFINE_IMMA_Q4A_8W(drex_imma_q4a_128x128_8w, 128, 128, 32, 64, 1u, 1u)
#undef DREX_DEFINE_IMMA_Q4A_8W
#endif

} // extern "C"
)CU";

} // namespace drex::hal


static const char* kCudaFastFp32ResSrc = R"CU(
extern "C" {

__global__ void drex_bf16_to_f32_vec4(
    const unsigned short* __restrict__ src, float* __restrict__ dst, unsigned int N)
{
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (i >= N) return;
    if (i + 8u <= N) {
        uint4 v = *reinterpret_cast<const uint4*>(src + i);
        float4 a, b;
        bf16x2_to_f32x2_fast(v.x, a.x, a.y); bf16x2_to_f32x2_fast(v.y, a.z, a.w);
        bf16x2_to_f32x2_fast(v.z, b.x, b.y); bf16x2_to_f32x2_fast(v.w, b.z, b.w);
        *reinterpret_cast<float4*>(dst + i)      = a;
        *reinterpret_cast<float4*>(dst + i + 4u) = b;
    } else {
        for (unsigned int k = i; k < N; ++k) dst[k] = bf16_to_f32(src[k]);
    }
}

__global__ void drex_f32_to_bf16_vec4(
    const float* __restrict__ src, unsigned short* __restrict__ dst, unsigned int N)
{
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (i >= N) return;
    if (i + 8u <= N) {
        float4 a = *reinterpret_cast<const float4*>(src + i);
        float4 b = *reinterpret_cast<const float4*>(src + i + 4u);
        uint4 v;
        v.x = f32x2_to_bf16x2_hw(a.x, a.y); v.y = f32x2_to_bf16x2_hw(a.z, a.w);
        v.z = f32x2_to_bf16x2_hw(b.x, b.y); v.w = f32x2_to_bf16x2_hw(b.z, b.w);
        *reinterpret_cast<uint4*>(dst + i) = v;
    } else {
        for (unsigned int k = i; k < N; ++k) dst[k] = f32_to_bf16(src[k]);
    }
}

__global__ void drex_embed_lookup_q8a_f32(
    const unsigned int* __restrict__ tok_ids,
    const signed char* __restrict__ W_qs,
    const unsigned short* __restrict__ W_sc,
    float* __restrict__ out,
    unsigned int M, unsigned int H, unsigned int V, float scale)
{
    unsigned int h4 = H >> 3;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y;
    if (m >= M || c >= h4) return;
    unsigned int tid = tok_ids[m];
    if (tid >= V) tid = 0u;
    unsigned long long elem_idx = (unsigned long long)tid * h4 + c;
    unsigned long long sb = elem_idx >> 2;
    float dw = fp16_to_f32(__ldg(&W_sc[sb])) * scale;
    int2 q8 = __ldg(&reinterpret_cast<const int2*>(W_qs)[elem_idx]);
    float4 a = make_float4(dw * (float)(signed char)(q8.x & 0xFF),
                           dw * (float)(signed char)((q8.x >> 8) & 0xFF),
                           dw * (float)(signed char)((q8.x >> 16) & 0xFF),
                           dw * (float)(signed char)((q8.x >> 24) & 0xFF));
    float4 b = make_float4(dw * (float)(signed char)(q8.y & 0xFF),
                           dw * (float)(signed char)((q8.y >> 8) & 0xFF),
                           dw * (float)(signed char)((q8.y >> 16) & 0xFF),
                           dw * (float)(signed char)((q8.y >> 24) & 0xFF));
    float* dst = out + (unsigned long long)m * H + (c << 3);
    *reinterpret_cast<float4*>(dst)      = a;
    *reinterpret_cast<float4*>(dst + 4u) = b;
}

__global__ void drex_rmsnorm_f32_to_bf16_v4(
    const float* __restrict__ X,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ Y,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, d8 = D >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(X + (unsigned long long)m * D);
    const uint4*  g4 = reinterpret_cast<const uint4*>(gamma);
    uint4*        y4 = reinterpret_cast<uint4*>(Y + (unsigned long long)m * D);
    __shared__ float smem[8];

    float ss = 0.0f;
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 a = x4[2u * i], b = x4[2u * i + 1u];
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss))));
        ss = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss))));
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 a = x4[2u * i], b = x4[2u * i + 1u];
        uint4 gv = __ldg(&g4[i]), out;
        float g0, g1;
        bf16x2_to_f32x2_fast(gv.x, g0, g1); out.x = f32x2_to_bf16x2_hw(a.x * inv * (zero_centered ? (1.0f + g0) : g0), a.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.y, g0, g1); out.y = f32x2_to_bf16x2_hw(a.z * inv * (zero_centered ? (1.0f + g0) : g0), a.w * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.z, g0, g1); out.z = f32x2_to_bf16x2_hw(b.x * inv * (zero_centered ? (1.0f + g0) : g0), b.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.w, g0, g1); out.w = f32x2_to_bf16x2_hw(b.z * inv * (zero_centered ? (1.0f + g0) : g0), b.w * inv * (zero_centered ? (1.0f + g1) : g1));
        y4[i] = out;
    }
}

__global__ void drex_fused_res_rmsnorm_f32_v4(
    float* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ norm_out,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, d8 = D >> 3;
    float4*      r4 = reinterpret_cast<float4*>(residual + (unsigned long long)m * D);
    const uint4* d4 = reinterpret_cast<const uint4*>(delta + (unsigned long long)m * D);
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
    uint4*       n4 = reinterpret_cast<uint4*>(norm_out + (unsigned long long)m * D);
    __shared__ float smem[8];

    float ss = 0.0f;
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 ra = r4[2u * i], rb = r4[2u * i + 1u];
        uint4 dv = d4[i];
        float da0, da1, da2, da3, db0, db1, db2, db3;
        bf16x2_to_f32x2_fast(dv.x, da0, da1); bf16x2_to_f32x2_fast(dv.y, da2, da3);
        bf16x2_to_f32x2_fast(dv.z, db0, db1); bf16x2_to_f32x2_fast(dv.w, db2, db3);
        ra.x += da0; ra.y += da1; ra.z += da2; ra.w += da3;
        rb.x += db0; rb.y += db1; rb.z += db2; rb.w += db3;
        r4[2u * i] = ra; r4[2u * i + 1u] = rb;
        ss = fmaf(ra.x, ra.x, fmaf(ra.y, ra.y, fmaf(ra.z, ra.z, fmaf(ra.w, ra.w, ss))));
        ss = fmaf(rb.x, rb.x, fmaf(rb.y, rb.y, fmaf(rb.z, rb.z, fmaf(rb.w, rb.w, ss))));
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 ra = r4[2u * i], rb = r4[2u * i + 1u];
        uint4 gv = __ldg(&g4[i]), out;
        float g0, g1;
        bf16x2_to_f32x2_fast(gv.x, g0, g1); out.x = f32x2_to_bf16x2_hw(ra.x * inv * (zero_centered ? (1.0f + g0) : g0), ra.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.y, g0, g1); out.y = f32x2_to_bf16x2_hw(ra.z * inv * (zero_centered ? (1.0f + g0) : g0), ra.w * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.z, g0, g1); out.z = f32x2_to_bf16x2_hw(rb.x * inv * (zero_centered ? (1.0f + g0) : g0), rb.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.w, g0, g1); out.w = f32x2_to_bf16x2_hw(rb.z * inv * (zero_centered ? (1.0f + g0) : g0), rb.w * inv * (zero_centered ? (1.0f + g1) : g1));
        n4[i] = out;
    }
}

__global__ void drex_fused_norm_res_norm_f32_v4(
    float* __restrict__ residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ g_delta,
    const unsigned short* __restrict__ g_next,
    unsigned short* __restrict__ norm_out,
    unsigned int M, unsigned int D, float eps, int zero_centered)
{
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, d8 = D >> 3;
    float4*      r4  = reinterpret_cast<float4*>(residual + (unsigned long long)m * D);
    const uint4* d4p = reinterpret_cast<const uint4*>(delta + (unsigned long long)m * D);
    const uint4* gd4 = reinterpret_cast<const uint4*>(g_delta);
    const uint4* gn4 = reinterpret_cast<const uint4*>(g_next);
    uint4*       n4  = reinterpret_cast<uint4*>(norm_out + (unsigned long long)m * D);
    __shared__ float smem[8];

    float ss = 0.0f;
    for (unsigned int i = tid; i < d8; i += 256u) {
        uint4 dv = d4p[i]; float a, b;
        bf16x2_to_f32x2_fast(dv.x, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.y, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.z, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
        bf16x2_to_f32x2_fast(dv.w, a, b); ss = fmaf(a, a, fmaf(b, b, ss));
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_d = smem[0];

    float ss2 = 0.0f;
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 ra = r4[2u * i], rb = r4[2u * i + 1u];
        uint4 dv = d4p[i], gdv = __ldg(&gd4[i]);
        float da, db, g0, g1;
        bf16x2_to_f32x2_fast(dv.x, da, db); bf16x2_to_f32x2_fast(gdv.x, g0, g1);
        ra.x += da * inv_d * (zero_centered ? (1.0f + g0) : g0);
        ra.y += db * inv_d * (zero_centered ? (1.0f + g1) : g1);
        bf16x2_to_f32x2_fast(dv.y, da, db); bf16x2_to_f32x2_fast(gdv.y, g0, g1);
        ra.z += da * inv_d * (zero_centered ? (1.0f + g0) : g0);
        ra.w += db * inv_d * (zero_centered ? (1.0f + g1) : g1);
        bf16x2_to_f32x2_fast(dv.z, da, db); bf16x2_to_f32x2_fast(gdv.z, g0, g1);
        rb.x += da * inv_d * (zero_centered ? (1.0f + g0) : g0);
        rb.y += db * inv_d * (zero_centered ? (1.0f + g1) : g1);
        bf16x2_to_f32x2_fast(dv.w, da, db); bf16x2_to_f32x2_fast(gdv.w, g0, g1);
        rb.z += da * inv_d * (zero_centered ? (1.0f + g0) : g0);
        rb.w += db * inv_d * (zero_centered ? (1.0f + g1) : g1);
        r4[2u * i] = ra; r4[2u * i + 1u] = rb;
        ss2 = fmaf(ra.x, ra.x, fmaf(ra.y, ra.y, fmaf(ra.z, ra.z, fmaf(ra.w, ra.w, ss2))));
        ss2 = fmaf(rb.x, rb.x, fmaf(rb.y, rb.y, fmaf(rb.z, rb.z, fmaf(rb.w, rb.w, ss2))));
    }
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0u) smem[warp] = ss2;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_r = smem[0];
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 ra = r4[2u * i], rb = r4[2u * i + 1u];
        uint4 gnv = __ldg(&gn4[i]), out;
        float g0, g1;
        bf16x2_to_f32x2_fast(gnv.x, g0, g1); out.x = f32x2_to_bf16x2_hw(ra.x * inv_r * (zero_centered ? (1.0f + g0) : g0), ra.y * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gnv.y, g0, g1); out.y = f32x2_to_bf16x2_hw(ra.z * inv_r * (zero_centered ? (1.0f + g0) : g0), ra.w * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gnv.z, g0, g1); out.z = f32x2_to_bf16x2_hw(rb.x * inv_r * (zero_centered ? (1.0f + g0) : g0), rb.y * inv_r * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gnv.w, g0, g1); out.w = f32x2_to_bf16x2_hw(rb.z * inv_r * (zero_centered ? (1.0f + g0) : g0), rb.w * inv_r * (zero_centered ? (1.0f + g1) : g1));
        n4[i] = out;
    }
}

__global__ void drex_residual_add_f32_bf16(
    float* __restrict__ residual, const unsigned short* __restrict__ delta, unsigned int N)
{
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (i >= N) return;
    if (i + 8u <= N) {
        float4 ra = *reinterpret_cast<float4*>(residual + i);
        float4 rb = *reinterpret_cast<float4*>(residual + i + 4u);
        uint4 dv = *reinterpret_cast<const uint4*>(delta + i);
        float a0, a1, a2, a3, b0, b1, b2, b3;
        bf16x2_to_f32x2_fast(dv.x, a0, a1); bf16x2_to_f32x2_fast(dv.y, a2, a3);
        bf16x2_to_f32x2_fast(dv.z, b0, b1); bf16x2_to_f32x2_fast(dv.w, b2, b3);
        ra.x += a0; ra.y += a1; ra.z += a2; ra.w += a3;
        rb.x += b0; rb.y += b1; rb.z += b2; rb.w += b3;
        *reinterpret_cast<float4*>(residual + i)      = ra;
        *reinterpret_cast<float4*>(residual + i + 4u) = rb;
    } else {
        for (unsigned int k = i; k < N; ++k) residual[k] += bf16_to_f32(delta[k]);
    }
}

__global__ void drex_gather_last_f32_rmsnorm_bf16(
    const float* __restrict__ H_f32,
    const unsigned int* __restrict__ last_idx,
    const unsigned short* __restrict__ gamma,
    unsigned short* __restrict__ norm_out,
    unsigned int B, unsigned int D, float eps, int zero_centered)
{
    unsigned int b = blockIdx.x;
    if (b >= B) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, d8 = D >> 3;
    unsigned int row = last_idx[b];
    const float4* x4 = reinterpret_cast<const float4*>(H_f32 + (unsigned long long)row * D);
    const uint4*  g4 = reinterpret_cast<const uint4*>(gamma);
    uint4*        n4 = reinterpret_cast<uint4*>(norm_out + (unsigned long long)b * D);
    __shared__ float smem[8];

    float ss = 0.0f;
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 a = x4[2u * i], b2 = x4[2u * i + 1u];
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss))));
        ss = fmaf(b2.x, b2.x, fmaf(b2.y, b2.y, fmaf(b2.z, b2.z, fmaf(b2.w, b2.w, ss))));
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned int i = tid; i < d8; i += 256u) {
        float4 a = x4[2u * i], b2 = x4[2u * i + 1u];
        uint4 gv = __ldg(&g4[i]), out;
        float g0, g1;
        bf16x2_to_f32x2_fast(gv.x, g0, g1); out.x = f32x2_to_bf16x2_hw(a.x * inv * (zero_centered ? (1.0f + g0) : g0), a.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.y, g0, g1); out.y = f32x2_to_bf16x2_hw(a.z * inv * (zero_centered ? (1.0f + g0) : g0), a.w * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.z, g0, g1); out.z = f32x2_to_bf16x2_hw(b2.x * inv * (zero_centered ? (1.0f + g0) : g0), b2.y * inv * (zero_centered ? (1.0f + g1) : g1));
        bf16x2_to_f32x2_fast(gv.w, g0, g1); out.w = f32x2_to_bf16x2_hw(b2.z * inv * (zero_centered ? (1.0f + g0) : g0), b2.w * inv * (zero_centered ? (1.0f + g1) : g1));
        n4[i] = out;
    }
}

} // extern "C"
)CU";


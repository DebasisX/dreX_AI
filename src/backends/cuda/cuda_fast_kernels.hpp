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
    unsigned int unmasked_end = k_start; \
    if (!use_sc && sliding_window == 0u && past + q_tile > k_start) { \
        unsigned int lim = ((past + q_tile) / (BC)) * (BC); \
        if (lim > kv_limit) lim = (kv_limit / (BC)) * (BC); \
        if (lim > k_start) unmasked_end = lim; \
    } \
    for (unsigned int k0 = k_start; k0 < unmasked_end; k0 += (BC)) { DREX_FA2_TILE_BODY(BR, BC, D, NTHREADS, CHUNKS, 0) } \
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
DREX_DEFINE_FA2_TC(drex_fa2_tc_d64_64x64,  64, 64, 64,  2)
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
    unsigned int q_idx = tid >> 4;
    unsigned int lane16 = tid & 15u;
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
        if (is_d128) {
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

    if (is_d128) {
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
    __shared__ float sm_o[8 * 128];
    if (lane == 0u) sm_m[warp] = mw;
    __syncthreads();
    float m_glob = fmaxf(fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3])),
                         fmaxf(fmaxf(sm_m[4], sm_m[5]), fmaxf(sm_m[6], sm_m[7])));

    float lw = 0.0f;
    if (hd == 128u) {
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

} // namespace drex::hal

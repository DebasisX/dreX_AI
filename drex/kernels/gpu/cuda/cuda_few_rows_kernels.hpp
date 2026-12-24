#pragma once

namespace drex::hal {

// 2 to 16 input rows times a weight matrix: the decode step of a server with a few clients.
//
// The weights are read from memory once and are far larger than any cache; the input rows stay in the cache. So the time is the
// one of a single row as long as the arithmetic keeps up. A warp takes R weight rows, a lane every 32nd block of them, and
// multiplies each block with all MM input rows while it is in registers. General matrix kernels cut the inputs into tiles of 32 or
// more rows and are half empty here.
static const char* kCudaFewRowsSrc = R"CU(
// Sum of each of the N values over the warp. Value i ends up in the lanes with lane >> (5 - log2 N) == i, in a[0]: N - 1 shuffles
// and additions in place of 5 N.
template <unsigned int N>
__device__ __forceinline__ void few_rows_reduce(float* a, unsigned int lane)
{
    unsigned int d = 16u;
    #pragma unroll
    for (unsigned int n = N / 2u; n >= 1u; n /= 2u) {
        const bool hi = (lane & d) != 0u;
        #pragma unroll
        for (unsigned int i = 0u; i < n; ++i) {
            const float keep = hi ? a[i + n] : a[i], give = hi ? a[i] : a[i + n];
            a[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, d);
        }
        d >>= 1;
    }
    #pragma unroll
    for (unsigned int k = 0u; k < 5u; ++k) {
        if (d != 0u) a[0] += __shfl_xor_sync(0xFFFFFFFFu, a[0], d);
        d >>= 1;
    }
}

template <unsigned int MM, unsigned int R>
__device__ __forceinline__ void few_rows_store(
    float* acc, const float* __restrict__ bias, unsigned short* __restrict__ Y,
    unsigned int n0, unsigned int lane, unsigned int M, unsigned int N, int has_bias)
{
    constexpr unsigned int A = MM * R, G = A > 32u ? 32u : A; // values that one round of the reduction takes
    #pragma unroll
    for (unsigned int g = 0u; g < A; g += G) {
        few_rows_reduce<G>(acc + g, lane);
        const unsigned int span = 32u / G;
        if ((lane & (span - 1u)) == 0u) {
            const unsigned int i = g + lane / span, m = i % MM, n = n0 + i / MM;
            if (m < M && n < N) Y[(unsigned long long)m * N + n] = f32_to_bf16(has_bias ? acc[g] + bias[n] : acc[g]);
        }
    }
}

// One block of 32 weights in 8 words of 4 signed bytes, against the inputs in the same order
__device__ __forceinline__ int few_rows_dot(const int* w, const int4& x0, const int4& x1)
{
    int dp = drex_dp4a(w[0], x0.x, 0);
    dp = drex_dp4a(w[1], x0.y, dp); dp = drex_dp4a(w[2], x0.z, dp); dp = drex_dp4a(w[3], x0.w, dp);
    dp = drex_dp4a(w[4], x1.x, dp); dp = drex_dp4a(w[5], x1.y, dp); dp = drex_dp4a(w[6], x1.z, dp);
    return drex_dp4a(w[7], x1.w, dp);
}

template <unsigned int MM, unsigned int R, bool Q4>
__device__ __forceinline__ void few_rows_quant(
    const signed char* __restrict__ X_qs, const float* __restrict__ X_sc, const float* __restrict__ X_sum,
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int M, unsigned int N, unsigned int K, int has_bias)
{
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, nb = K >> 5;
    const unsigned int n0 = (blockIdx.x * 8u + warp) * R;
    if (n0 >= N) return;
    float acc[MM * R];
    #pragma unroll
    for (unsigned int i = 0u; i < MM * R; ++i) acc[i] = 0.0f;
    for (unsigned int b = lane; b < nb; b += 32u) {
        int w[R][8];
        float dw[R];
        #pragma unroll
        for (unsigned int r = 0u; r < R; ++r) {
            const unsigned int n = min(n0 + r, N - 1u);
            dw[r] = fp16_to_f32(__ldg(&W_sc[(unsigned long long)n * nb + b]));
            if (Q4) {
                const uint4 v = ld_cs_u4(reinterpret_cast<const uint4*>(W_qs + (unsigned long long)n * (K >> 1)) + b);
                w[r][0] = (int)(v.x & 0x0F0F0F0Fu); w[r][1] = (int)(v.y & 0x0F0F0F0Fu); w[r][2] = (int)(v.z & 0x0F0F0F0Fu); w[r][3] = (int)(v.w & 0x0F0F0F0Fu);
                w[r][4] = (int)((v.x >> 4) & 0x0F0F0F0Fu); w[r][5] = (int)((v.y >> 4) & 0x0F0F0F0Fu);
                w[r][6] = (int)((v.z >> 4) & 0x0F0F0F0Fu); w[r][7] = (int)((v.w >> 4) & 0x0F0F0F0Fu);
            } else {
                const int4* p = reinterpret_cast<const int4*>(W_qs + (unsigned long long)n * K) + b * 2u;
                const int4 a = ld_cs_i4(p), c = ld_cs_i4(p + 1);
                w[r][0] = a.x; w[r][1] = a.y; w[r][2] = a.z; w[r][3] = a.w;
                w[r][4] = c.x; w[r][5] = c.y; w[r][6] = c.z; w[r][7] = c.w;
            }
        }
        #pragma unroll
        for (unsigned int m = 0u; m < MM; ++m) {
            if (m < M) {
                const int4* xp = reinterpret_cast<const int4*>(X_qs + (unsigned long long)m * K) + b * 2u;
                const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const float dx = __ldg(&X_sc[m * nb + b]);
                const float off = Q4 ? -8.0f * __ldg(&X_sum[m * nb + b]) : 0.0f;
                #pragma unroll
                for (unsigned int r = 0u; r < R; ++r)
                    acc[r * MM + m] = fmaf(dw[r], fmaf(dx, (float)few_rows_dot(w[r], x0, x1), off), acc[r * MM + m]);
            }
        }
    }
    few_rows_store<MM, R>(acc, bias, Y, n0, lane, M, N, has_bias);
}

template <unsigned int MM, unsigned int R, bool F16>
__device__ __forceinline__ void few_rows_dense(
    const unsigned short* __restrict__ X, const unsigned short* __restrict__ W, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int M, unsigned int N, unsigned int K, int has_bias)
{
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, k8 = K >> 3;
    const unsigned int n0 = (blockIdx.x * 8u + warp) * R;
    if (n0 >= N) return;
    float acc[MM * R];
    #pragma unroll
    for (unsigned int i = 0u; i < MM * R; ++i) acc[i] = 0.0f;
    for (unsigned int k = lane; k < k8; k += 32u) {
        float w[R][8];
        #pragma unroll
        for (unsigned int r = 0u; r < R; ++r) {
            const uint4 v = ld_cs_u4(reinterpret_cast<const uint4*>(W + (unsigned long long)min(n0 + r, N - 1u) * K) + k);
            const unsigned int u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                if (F16) {
                    w[r][2u * j]      = fp16_to_f32((unsigned short)(u[j] & 0xFFFFu));
                    w[r][2u * j + 1u] = fp16_to_f32((unsigned short)(u[j] >> 16));
                } else {
                    bf16x2_to_f32x2_fast(u[j], w[r][2u * j], w[r][2u * j + 1u]);
                }
            }
        }
        #pragma unroll
        for (unsigned int m = 0u; m < MM; ++m) {
            if (m < M) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(X + (unsigned long long)m * K) + k);
                float x[8];
                bf16x2_to_f32x2_fast(v.x, x[0], x[1]); bf16x2_to_f32x2_fast(v.y, x[2], x[3]);
                bf16x2_to_f32x2_fast(v.z, x[4], x[5]); bf16x2_to_f32x2_fast(v.w, x[6], x[7]);
                #pragma unroll
                for (unsigned int r = 0u; r < R; ++r) {
                    float s = acc[r * MM + m];
                    #pragma unroll
                    for (unsigned int j = 0u; j < 8u; ++j) s = fmaf(x[j], w[r][j], s);
                    acc[r * MM + m] = s;
                }
            }
        }
    }
    few_rows_store<MM, R>(acc, bias, Y, n0, lane, M, N, has_bias);
}

extern "C" {
#define DREX_FEW_ROWS(MM, R)                                                                                                       \
__global__ void drex_few_rows_q4_##MM##_##R(const signed char* X, const float* X_sc, const float* X_sum, const unsigned char* W,   \
    const unsigned short* W_sc, const float* bias, unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)      \
{ few_rows_quant<MM, R, true>(X, X_sc, X_sum, W, W_sc, bias, Y, M, N, K, hb); }                                                    \
__global__ void drex_few_rows_q8_##MM##_##R(const signed char* X, const float* X_sc, const float* X_sum, const unsigned char* W,   \
    const unsigned short* W_sc, const float* bias, unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)      \
{ few_rows_quant<MM, R, false>(X, X_sc, X_sum, W, W_sc, bias, Y, M, N, K, hb); }                                                   \
__global__ void drex_few_rows_f16_##MM##_##R(const unsigned short* X, const unsigned short* W, const float* bias,                  \
    unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)                                                     \
{ few_rows_dense<MM, R, true>(X, W, bias, Y, M, N, K, hb); }                                                                       \
__global__ void drex_few_rows_bf16_##MM##_##R(const unsigned short* X, const unsigned short* W, const float* bias,                 \
    unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)                                                     \
{ few_rows_dense<MM, R, false>(X, W, bias, Y, M, N, K, hb); }
DREX_FEW_ROWS(2, 1)  DREX_FEW_ROWS(2, 2)  DREX_FEW_ROWS(2, 4)
DREX_FEW_ROWS(4, 1)  DREX_FEW_ROWS(4, 2)  DREX_FEW_ROWS(4, 4)
DREX_FEW_ROWS(8, 1)  DREX_FEW_ROWS(8, 2)  DREX_FEW_ROWS(8, 4)
DREX_FEW_ROWS(16, 1) DREX_FEW_ROWS(16, 2) DREX_FEW_ROWS(16, 4)
#undef DREX_FEW_ROWS
} // extern "C"
)CU";

// The same with int8 tensor cores, for 8 to 64 input rows of block-quantised weights: the arithmetic of the kernels above grows with
// the rows and falls behind memory at about 8. Here a warp takes 8 weight rows, and each block of 32 weights meets 16 input rows
// at a time in one instruction. The weights go from memory straight into registers.
static const char* kCudaTilesSrc = R"CU(
extern "C" {
// Inputs in blocks of 32 with a scale each, laid out as the instruction takes them: [16 rows][block][lane] four words.
// act 0: X is [M, K].  act 1 or 2: X is [M, 2 K], gate and up of a gated FFN, and what is written is their activated product.
__global__ void drex_quant_tiles(
    const unsigned short* __restrict__ X, unsigned int* __restrict__ X_qs, float* __restrict__ X_sc, float* __restrict__ X_sum,
    unsigned int M, unsigned int K, int act)
{
    const unsigned int m = blockIdx.y, nb = K >> 5, b = blockIdx.x * 32u + (threadIdx.x >> 3), sub = threadIdx.x & 7u;
    if (m >= M || b >= nb) return;
    const unsigned long long row = (unsigned long long)m * (act ? 2ull * K : K) + b * 32u + sub * 4u;
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(X + row));
    float x[4];
    bf16x2_to_f32x2_fast(v.x, x[0], x[1]); bf16x2_to_f32x2_fast(v.y, x[2], x[3]);
    if (act) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(X + row + K));
        float u[4];
        bf16x2_to_f32x2_fast(w.x, u[0], u[1]); bf16x2_to_f32x2_fast(w.y, u[2], u[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = drex_glu_act(x[i], u[i], act - 1);
    }
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
    unsigned int packed = 0u;
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(x[i] * inv)));
        packed |= (unsigned int)(q & 0xFF) << (8 * i);
        sum += q;
    }
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    const unsigned int r = m & 15u;
    const unsigned long long at = (unsigned long long)(m >> 4) * nb + b;
    X_qs[at * 128ull + ((r & 7u) * 4u + (sub & 3u)) * 4u + (r >> 3) + 2u * (sub >> 2)] = packed;
    if (sub == 0u) {
        X_sc[at * 16ull + r]  = d;
        X_sum[at * 16ull + r] = d * (float)sum;
    }
}
} // extern "C"

#if __CUDA_ARCH__ >= 800
template <unsigned int MT, unsigned int SK, bool Q4>
__device__ __forceinline__ void tiles_gemm(
    const uint4* __restrict__ X_qs, const float* __restrict__ X_sc, const float* __restrict__ X_sum,
    const unsigned char* __restrict__ W_qs, const unsigned short* __restrict__ W_sc, const float* __restrict__ bias,
    unsigned short* __restrict__ Y, unsigned int M, unsigned int N, unsigned int K, int has_bias)
{
    constexpr unsigned int U = MT > 2u ? 2u : 4u; // blocks on their way from memory at the same time
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, nb = K >> 5, part = warp % SK;
    const unsigned int n0 = (blockIdx.x * (8u / SK) + warp / SK) * 8u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int nr = min(n0 + g, N - 1u), nc0 = min(n0 + 2u * t, N - 1u), nc1 = min(n0 + 2u * t + 1u, N - 1u);
    float acc[MT][4];
    #pragma unroll
    for (unsigned int i = 0u; i < MT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    if (n0 < N) {
        const unsigned int* w = reinterpret_cast<const unsigned int*>(W_qs + (unsigned long long)nr * (Q4 ? K >> 1 : K)) + t;
        const unsigned short *s0 = W_sc + (unsigned long long)nc0 * nb, *s1 = W_sc + (unsigned long long)nc1 * nb;
        for (unsigned int b = part; b < nb; b += SK * U) {
            unsigned int b0[U], b1[U];
            float sw0[U], sw1[U];
            uint4 a[U][MT];
            #pragma unroll
            for (unsigned int u = 0u; u < U; ++u) {
                const unsigned int at = min(b + u * SK, nb - 1u);
                if (Q4) {
                    const unsigned int v = __ldg(w + at * 4u);
                    b0[u] = v & 0x0F0F0F0Fu;
                    b1[u] = (v >> 4) & 0x0F0F0F0Fu;
                } else {
                    b0[u] = __ldg(w + at * 8u);
                    b1[u] = __ldg(w + at * 8u + 4u);
                }
                sw0[u] = fp16_to_f32(__ldg(s0 + at));
                sw1[u] = fp16_to_f32(__ldg(s1 + at));
                #pragma unroll
                for (unsigned int i = 0u; i < MT; ++i)
                    if (i * 16u < M) a[u][i] = __ldg(X_qs + ((unsigned long long)i * nb + at) * 32ull + lane);
            }
            #pragma unroll
            for (unsigned int u = 0u; u < U; ++u) {
                const unsigned int at = b + u * SK;
                if (at >= nb) break;
                #pragma unroll
                for (unsigned int i = 0u; i < MT; ++i) {
                    if (i * 16u >= M) break;
                    int d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a[u][i].x), "r"(a[u][i].y), "r"(a[u][i].z), "r"(a[u][i].w), "r"(b0[u]), "r"(b1[u]), "r"(0), "r"(0), "r"(0), "r"(0));
                    const unsigned int x = (i * nb + at) * 16u + g;
                    const float sx0 = __ldg(X_sc + x), sx1 = __ldg(X_sc + x + 8u);
                    const float o0 = Q4 ? -8.0f * __ldg(X_sum + x) : 0.0f, o1 = Q4 ? -8.0f * __ldg(X_sum + x + 8u) : 0.0f;
                    acc[i][0] = fmaf(sw0[u], fmaf(sx0, (float)d0, o0), acc[i][0]);
                    acc[i][1] = fmaf(sw1[u], fmaf(sx0, (float)d1, o0), acc[i][1]);
                    acc[i][2] = fmaf(sw0[u], fmaf(sx1, (float)d2, o1), acc[i][2]);
                    acc[i][3] = fmaf(sw1[u], fmaf(sx1, (float)d3, o1), acc[i][3]);
                }
            }
        }
    }
    if (SK > 1u) {
        __shared__ float parts[8][MT][4][32];
        if (part != 0u) {
            #pragma unroll
            for (unsigned int i = 0u; i < MT; ++i)
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) parts[warp][i][j][lane] = acc[i][j];
        }
        __syncthreads();
        if (part != 0u) return;
        #pragma unroll
        for (unsigned int k = 1u; k < SK; ++k)
            #pragma unroll
            for (unsigned int i = 0u; i < MT; ++i)
                #pragma unroll
                for (unsigned int j = 0u; j < 4u; ++j) acc[i][j] += parts[warp + k][i][j][lane];
    }
    const unsigned int c0 = n0 + 2u * t, c1 = c0 + 1u;
    if (c0 >= N) return;
    const float bv0 = has_bias ? __ldg(bias + c0) : 0.0f, bv1 = has_bias && c1 < N ? __ldg(bias + c1) : 0.0f;
    #pragma unroll
    for (unsigned int i = 0u; i < MT; ++i)
        #pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
            const unsigned int m = i * 16u + h * 8u + g;
            if (m >= M) continue;
            unsigned short* y = Y + (unsigned long long)m * N;
            y[c0] = f32_to_bf16(acc[i][2u * h] + bv0);
            if (c1 < N) y[c1] = f32_to_bf16(acc[i][2u * h + 1u] + bv1);
        }
}

extern "C" {
#define DREX_TILES(MM, SK)                                                                                                         \
__global__ void drex_tiles_q4_##MM##_##SK(const uint4* X, const float* X_sc, const float* X_sum, const unsigned char* W,           \
    const unsigned short* W_sc, const float* bias, unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)      \
{ tiles_gemm<MM / 16, SK, true>(X, X_sc, X_sum, W, W_sc, bias, Y, M, N, K, hb); }                                                  \
__global__ void drex_tiles_q8_##MM##_##SK(const uint4* X, const float* X_sc, const float* X_sum, const unsigned char* W,           \
    const unsigned short* W_sc, const float* bias, unsigned short* Y, unsigned int M, unsigned int N, unsigned int K, int hb)      \
{ tiles_gemm<MM / 16, SK, false>(X, X_sc, X_sum, W, W_sc, bias, Y, M, N, K, hb); }
DREX_TILES(16, 1) DREX_TILES(16, 2) DREX_TILES(16, 4)
DREX_TILES(32, 1) DREX_TILES(32, 2) DREX_TILES(32, 4)
DREX_TILES(64, 1) DREX_TILES(64, 2) DREX_TILES(64, 4)
#undef DREX_TILES
} // extern "C"
#endif
)CU";

} // namespace drex::hal

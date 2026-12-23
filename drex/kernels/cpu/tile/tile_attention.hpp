#pragma once

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"
#include "drex/kernels/cpu/tile/tile_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace drex::tile {

// ============================================================================
// Attention of a prompt with the tile kernels: softmax(Q * K^T * scale) * V as two matrix products
//
//   keys, values   packed once per KV head into panels, then read by every query block of every head that shares them
//   queries        kQueryBlock rows at a time; scores and probabilities of a block stay in L2
//   probabilities  rounded to bf16 for the second product and divided by the sum of the rounded values
//
// The value product runs in passes of `kc` tokens at fixed positions, so a query's result does not depend on the
// number of queries, the number of threads, or how the KV cache is stored (contiguous or paged).
// ============================================================================

struct AttentionJob {
    const bf16* q = nullptr;             // [queries][heads * head_dim]
    bf16*       out = nullptr;           // same shape
    std::size_t queries = 0, past = 0;   // query i sees tokens [0, past + i]
    std::size_t heads = 0, kv_heads = 0, head_dim = 0;
    std::size_t sliding_window = 0;      // 0 = all tokens
    float       scale = 1.0f, softcap = 0.0f;
};

// Fewer queries than this keep the row kernels: a decode step must give the same bits in every batch.
inline constexpr std::size_t kMinQueries = 16;

// `rows(values, kv_head, t, n, stage)` returns n <= 16 consecutive tokens of K (or V) as [n][head_dim] bf16, either in
// place or written to `stage`; t is a multiple of 16. Returns false when the row kernels should run instead.
template <typename Rows>
inline bool attention(const AttentionJob& j, Rows&& rows, ThreadPool& pool, std::size_t threads) {
    const TileKernel* kp = active_kernel();
    if (kp == nullptr || kp->probabilities == nullptr || j.queries < kMinQueries || j.head_dim % 2 != 0) return false;
    const TileKernel& k = *kp;
    const std::size_t D = j.head_dim, dk = padded_k(D), dn = (D + k.nr - 1) / k.nr * k.nr, group = j.heads / j.kv_heads;
    const std::size_t end = j.past + j.queries;
    const std::size_t first = j.sliding_window > 0 && j.past + 1 > j.sliding_window ? j.past + 1 - j.sliding_window : 0;
    const std::size_t origin = first / k.kc * k.kc;
    const std::size_t T = end - origin, tk = padded_k(T);   // a multiple of 32: whole key panels and value passes
    const std::size_t key_panel = k.panel_bytes(dk), key_bytes = tk / kPanelLanes * key_panel;
    const std::size_t val_panel = k.panel_bytes(tk), val_bytes = dn / kPanelLanes * val_panel, head_bytes = key_bytes + val_bytes;

    // KV heads per round: enough for every thread, within a bounded copy of the cache
    constexpr std::size_t kMaxPacked = std::size_t{64} << 20, kPackTokens = 256;
    const std::size_t round = std::min(j.kv_heads, std::max(threads, kMaxPacked / head_bytes));
    auto* packed = static_cast<std::uint8_t*>(scratch<5>(round * head_bytes));

    const std::size_t block = k.mr * std::max<std::size_t>(1, 64 / k.mr), blocks = (j.queries + block - 1) / block;
    const std::size_t stride = j.heads * D;

    for (std::size_t g0 = 0; g0 < j.kv_heads; g0 += round) {
        const std::size_t gn = std::min(round, j.kv_heads - g0), chunks = (T + kPackTokens - 1) / kPackTokens;
        pool.parallel_for(gn * chunks, 1, threads, [&](std::size_t c0, std::size_t c1, std::size_t) {
            auto* stage = static_cast<bf16*>(scratch<6>(kPanelLanes * D * sizeof(bf16)));
            for (std::size_t c = c0; c < c1; ++c) {
                const std::size_t g = c / chunks, t0 = c % chunks * kPackTokens, t1 = std::min(tk, t0 + kPackTokens);
                std::uint8_t* keys = packed + g * head_bytes;
                std::uint8_t* vals = keys + key_bytes;
                for (std::size_t t = t0; t < t1; t += kPanelLanes) {
                    const std::size_t n = t < T ? std::min(kPanelLanes, T - t) : 0;
                    if (n == 0) { std::memset(keys + t / kPanelLanes * key_panel, 0, key_panel); }
                    else {
                        const PanelSource s{WeightFormat::BF16, reinterpret_cast<const std::uint8_t*>(rows(false, g0 + g, origin + t, n, stage)),
                                            D * sizeof(bf16), n, D};
                        k.decode_panel(s, dk, keys + t / kPanelLanes * key_panel);
                    }
                    const bf16* v = n == 0 ? nullptr : rows(true, g0 + g, origin + t, n, stage);
                    k.pack_columns(reinterpret_cast<const std::uint16_t*>(v), n, D, dn, val_panel, vals + k.panel_bytes(t));
                }
            }
        });

        pool.parallel_for(gn * group * blocks, 1, threads, [&](std::size_t w0, std::size_t w1, std::size_t) {
            const AmxRelease release_on_exit;
            const std::size_t q_strip = k.strip_bytes(dk), p_strip = k.strip_bytes(tk);
            auto* scores = static_cast<float*>(scratch<1>(block * tk * sizeof(float)));
            auto* probs  = static_cast<std::uint16_t*>(scratch<2>(k.mr * tk * sizeof(std::uint16_t)));
            auto* strips = static_cast<std::uint8_t*>(scratch<3>(block / k.mr * std::max(q_strip, p_strip)));
            auto* acc    = static_cast<float*>(scratch<6>(block * dn * sizeof(float)));
            float inv_sum[256];
            for (std::size_t w = w0; w < w1; ++w) {
                const std::size_t q0 = w % blocks * block, qn = std::min(block, j.queries - q0);
                const std::size_t g = w / blocks / group, h = (g0 + g) * group + w / blocks % group;
                const std::uint8_t* keys = packed + g * head_bytes;
                const std::uint8_t* vals = keys + key_bytes;
                const bf16* q = j.q + q0 * stride + h * D;
                const std::size_t tn = padded_k(j.past + q0 + qn - origin); // tokens the last query of the block sees

                for (std::size_t m = 0; m < qn; m += k.mr)
                    k.pack_strip(reinterpret_cast<const std::uint16_t*>(q + m * stride), stride, std::min(k.mr, qn - m), D, dk, strips + m / k.mr * q_strip);
                for (std::size_t n = 0; n < tn; n += k.nr) {
                    const std::uint8_t* b = keys + n / kPanelLanes * key_panel;
                    for (std::size_t m = 0; m < qn; m += k.mr)
                        for (std::size_t d = 0; d < dk; d += k.kc)
                            k.run(scores + m * tk + n, tk, strips + m / k.mr * q_strip + k.strip_bytes(d), std::min(k.mr, qn - m),
                                  b + k.panel_bytes(d), b + key_panel + k.panel_bytes(d), std::min(k.kc, dk - d), d > 0);
                }

                for (std::size_t m = 0; m < qn; m += k.mr) {
                    const std::size_t mb = std::min(k.mr, qn - m);
                    for (std::size_t i = 0; i < mb; ++i) {
                        const std::size_t seen = j.past + q0 + m + i + 1;
                        const std::size_t lo = j.sliding_window > 0 && seen > j.sliding_window ? seen - j.sliding_window - origin : 0;
                        const std::size_t hi = seen - origin;
                        float* s = scores + (m + i) * tk;
                        float scale = j.scale;
                        if (j.softcap > 0.0f) {
                            for (std::size_t t = lo; t < hi; ++t) s[t] = j.softcap * std::tanh(s[t] * scale / j.softcap);
                            scale = 1.0f;
                        }
                        std::uint16_t* p = probs + i * tk;
                        std::memset(p, 0, lo * sizeof(*p));
                        inv_sum[m + i] = 1.0f / k.probabilities(s + lo, hi - lo, scale, p + lo);
                        std::memset(p + hi, 0, (tn - hi) * sizeof(*p));
                    }
                    k.pack_strip(probs, tk, mb, tn, tn, strips + m / k.mr * p_strip);
                }

                for (std::size_t t = 0; t < tn; t += k.kc)
                    for (std::size_t n = 0; n < dn; n += k.nr) {
                        const std::uint8_t* b = vals + n / kPanelLanes * val_panel + k.panel_bytes(t);
                        for (std::size_t m = 0; m < qn; m += k.mr)
                            k.run(acc + m * dn + n, dn, strips + m / k.mr * p_strip + k.strip_bytes(t), std::min(k.mr, qn - m),
                                  b, b + val_panel, std::min(k.kc, tn - t), t > 0);
                    }
                for (std::size_t i = 0; i < qn; ++i) {
                    float* a = acc + i * dn;
                    for (std::size_t d = 0; d < D; ++d) a[d] *= inv_sum[i];
                    simd::f32_to_bf16_row(a, j.out + (q0 + i) * stride + h * D, D);
                }
            }
        });
    }
    return true;
}

} // namespace drex::tile

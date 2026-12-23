#pragma once

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Included by quant_weights.hpp once QuantLinearWeight and its row decoders are defined; include that header.

namespace drex::tile {

// ============================================================================
// Linear layers over many rows with the tile kernels
//
//   activations  packed once per operator into strips of `mr` rows, shared by every thread and weight
//   weights      used in place when stored in the kernel's panel layout; otherwise 32 rows at a time are
//                decoded into a small per-thread panel, used for a whole block of activation rows, and dropped
//   K            processed in passes of `kc` in ascending order, always at the same boundaries: a result does
//                not depend on the batch size or the number of threads
// ============================================================================

inline std::size_t padded_k(std::size_t k) noexcept { return (k + kKUnit - 1) / kKUnit * kKUnit; }

// 64-byte aligned per-thread scratch that only grows
template <int Slot>
inline void* scratch(std::size_t bytes) {
    static thread_local aligned_vector<std::uint8_t> buf;
    if (buf.size() < bytes) buf.resize(bytes + 4096);
    return buf.data();
}

inline bool readable_format(const QuantLinearWeight& W) noexcept {
    if (!W.valid()) return false;
    if (W.format == WeightFormat::Q8_VNNI4 || W.format == WeightFormat::Q4_VNNI4) return W.cols % 32 == 0;
    return true;
}

inline bool is_dense_format(WeightFormat f) noexcept {
    return f == WeightFormat::BF16 || f == WeightFormat::BF16_VNNI2 || f == WeightFormat::BF16_PACKED ||
           f == WeightFormat::F16 || f == WeightFormat::F32 || f == WeightFormat::F32_PACKED;
}

// Fewest activation rows from which `k` runs this storage format; kNever = the row kernels stay faster.
//
// Tiles win from 4-16 rows for most formats (drex_kbench), but tile and row kernels round differently, and a
// decode batch must give each sequence the bits it gets alone. So tiles start at 32 rows, which only prompts and
// very large batches reach. The exception is BF16_VNNI2 in 16-wide panels on AMX: its row kernel runs even one row
// through a tile with the same order of additions, so the bits are equal and it can switch earlier (kernel_for).
inline constexpr std::size_t kNever = static_cast<std::size_t>(-1);
inline std::size_t min_rows(const TileKernel& k, WeightFormat f) noexcept {
    const bool amx = k.panel == PanelType::Bf16Pairs;
    switch (f) {
        case WeightFormat::Q8_VNNI4:
        case WeightFormat::Q4_VNNI4:   return amx ? 48 : kNever;   // integer row kernels that are already blocked
        case WeightFormat::BF16_VNNI2: return amx ? 32 : 48;
        case WeightFormat::F16:        return amx ? 32 : 48;
        default:                       return 32;
    }
}

// Kernel to run M rows of this weight with, or nullptr when the row kernels are the better choice
inline const TileKernel* kernel_for(const QuantLinearWeight& W, std::size_t M) {
    const TileKernel* k = active_kernel();
    if (k == nullptr || !readable_format(W)) return nullptr;
    // The row kernels are compiled for one instruction set, which can lack the AMX this CPU has
    const bool same_bits = k->panel == PanelType::Bf16Pairs && W.format == WeightFormat::BF16_VNNI2 &&
                           pack::vnni2_amx_rows_ok(W.pack_nr, W.cols, reinterpret_cast<const bf16*>(W.ptr));
    return M >= (same_bits ? 8 : min_rows(*k, W.format)) ? k : nullptr;
}

// Activations as strips. With few rows every thread packs its own copy: strips written by one core would have
// to travel to all the others, which costs more than packing them again.
class PackedRows {
public:
    PackedRows(const TileKernel& kern, const bf16* a, std::size_t lda, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads)
        : kernel(&kern), rows(M), k(padded_k(K)), strip_bytes_((kern.strip_bytes(k) + 63) / 64 * 64), src_(a), lda_(lda), cols_(K),
          strips_((M + kern.mr - 1) / kern.mr) {
        static std::atomic<std::uint64_t> next{1};
        id_ = next.fetch_add(1, std::memory_order_relaxed);
        if (strips_ <= kPrivateStrips) return;
        auto* dst = static_cast<std::uint8_t*>(scratch<0>(strips_ * strip_bytes_));
        pool.parallel_for_static(strips_, 1, threads, [&](std::size_t s0, std::size_t s1, std::size_t) { pack(dst, s0, s1); });
        shared_ = dst;
    }
    // The strips as seen by the calling thread
    const std::uint8_t* local() const {
        if (shared_ != nullptr) return shared_;
        static thread_local std::uint64_t packed_id = 0;
        auto* dst = static_cast<std::uint8_t*>(scratch<4>(strips_ * strip_bytes_));
        if (packed_id != id_) { pack(dst, 0, strips_); packed_id = id_; }
        return dst;
    }
    std::size_t strip_bytes() const noexcept { return strip_bytes_; }

    const TileKernel* kernel;
    std::size_t rows, k;

private:
    static constexpr std::size_t kPrivateStrips = 4;
    void pack(std::uint8_t* dst, std::size_t s0, std::size_t s1) const {
        const auto* a = reinterpret_cast<const std::uint16_t*>(src_);
        for (std::size_t s = s0; s < s1; ++s)
            kernel->pack_strip(a + s * kernel->mr * lda_, lda_, std::min(kernel->mr, rows - s * kernel->mr), cols_, k, dst + s * strip_bytes_);
    }
    std::size_t strip_bytes_;
    const bf16* src_;
    std::size_t lda_, cols_, strips_;
    std::uint64_t id_ = 0;
    const std::uint8_t* shared_ = nullptr;
};

// The panels holding weight rows [n, n + nr); n is a multiple of nr
template <int Slot>
class PanelPair {
public:
    PanelPair(const TileKernel& k, const QuantLinearWeight& W, std::size_t n) {
        const std::size_t pk = padded_k(W.cols), bytes = k.panel_bytes(pk);
        if (k.panel == PanelType::Bf16Pairs && W.format == WeightFormat::BF16_VNNI2 && W.pack_nr == kPanelLanes && W.cols == pk) {
            b_[0] = W.ptr + n / kPanelLanes * bytes;
            b_[1] = n + kPanelLanes < W.rows ? b_[0] + bytes : b_[0];
            return;
        }
        auto* buf = static_cast<std::uint8_t*>(scratch<Slot>(2 * bytes));
        load(k, W, n, pk, buf);
        b_[0] = b_[1] = buf;
        if (n + kPanelLanes < W.rows) {
            load(k, W, n + kPanelLanes, pk, buf + bytes);
            b_[1] = buf + bytes;
        }
    }
    const std::uint8_t* operator[](std::size_t i) const noexcept { return b_[i]; }

private:
    static void load(const TileKernel& k, const QuantLinearWeight& W, std::size_t n, std::size_t pk, void* dst) {
        PanelSource s{W.format, nullptr, 0, std::min(kPanelLanes, W.rows - n), W.cols};
        bool direct = false;
        if (W.format == WeightFormat::Q8_VNNI4 || W.format == WeightFormat::Q4_VNNI4 || W.format == WeightFormat::BF16_VNNI2) {
            if (W.pack_nr == kPanelLanes) {
                const std::size_t bytes = W.format == WeightFormat::BF16_VNNI2 ? (W.cols + 1) / 2 * 64
                                        : W.cols / 32 * (W.format == WeightFormat::Q8_VNNI4 ? 576 : 384);
                s.data = W.ptr + n / kPanelLanes * bytes;
                direct = true;
            }
        } else if (W.pack_nr == 0 && W.row_scales == nullptr && W.tensor_scale == 1.0f) {
            s.row_bytes = W.row_bytes();
            s.data = W.ptr + n * s.row_bytes;
            direct = true;
        }
        if (direct && k.decode_panel(s, pk, dst)) return;
        // Any other storage format
        auto* rows = static_cast<float*>(scratch<9>(kPanelLanes * pk * sizeof(float)));
        std::memset(rows, 0, kPanelLanes * pk * sizeof(float));
        for (std::size_t r = 0; r < s.rows; ++r) ops::dequantize_row_to_f32(W, n + r, rows + r * pk);
        k.pack_panel(rows, pk, dst);
    }
    const std::uint8_t* b_[2]{};
};

inline void prefetch_write(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 1, 3);
#else
    (void)p;
#endif
}

struct NoStrip { void operator()(std::size_t, std::size_t) const noexcept {} };

// c[mb x nr] = A[m0 .. m0+mb) * W[n .. n+nr)^T; m0 is a multiple of mr. In the last K pass, `before(m, rows)`
// runs ahead of a strip (prefetch its destination) and `after(m, rows)` once it is final (store it while hot).
template <typename Panels, typename Before = NoStrip, typename After = NoStrip>
inline void multiply(const PackedRows& A, std::size_t m0, std::size_t mb, const Panels& b, float* c, Before&& before = {}, After&& after = {}) {
    const TileKernel& k = *A.kernel;
    const std::uint8_t* strips = A.local() + m0 / k.mr * A.strip_bytes();
    for (std::size_t k0 = 0; k0 < A.k; k0 += k.kc) {
        const std::size_t kb = std::min(k.kc, A.k - k0), a_off = k.strip_bytes(k0), b_off = k.panel_bytes(k0);
        const bool last = k0 + kb == A.k;
        for (std::size_t m = 0; m < mb; m += k.mr) {
            const std::size_t rows = std::min(k.mr, mb - m);
            if (last) before(m, rows);
            k.run(c + m * k.nr, k.nr, strips + m / k.mr * A.strip_bytes() + a_off, rows, b[0] + b_off, b[1] + b_off, kb, k0 > 0);
            if (last) after(m, rows);
        }
    }
}

// Activation rows per pass over the weights, bounded by L2. A decoded panel has to be decoded again in the next
// pass, so those formats take larger blocks than weights that are read in place.
inline std::size_t rows_per_block(const TileKernel& k, WeightFormat f, std::size_t kp, std::size_t l2_bytes) noexcept {
    const std::size_t strip = k.strip_bytes(kp), budget = f == WeightFormat::BF16_VNNI2 ? l2_bytes / 4 : l2_bytes * 5 / 8;
    const std::size_t n = std::max<std::size_t>(1, budget / std::max<std::size_t>(1, strip));
    return std::max<std::size_t>(n, 128 / k.mr + 1) * k.mr;
}

// Computes A * W[n0 .. n1)^T in cache-sized blocks. `begin(m0, mb, n)` runs before each block of nr columns;
// sink(m0, rows, n, nv, c, m) gets each finished strip: rows [m0 + m, m0 + m + rows), columns [n, n + nv),
// c[rows x nr] with row stride nr. `out(m, n)` is the address the sink will write for row m, column n.
template <typename Out, typename Begin, typename Sink>
inline void for_blocks(const PackedRows& A, const QuantLinearWeight& W, std::size_t n0, std::size_t n1, std::size_t l2_bytes,
                       Out&& out, Begin&& begin, Sink&& sink) {
    const AmxRelease release_on_exit;
    const TileKernel& k = *A.kernel;
    const std::size_t mc = std::min(A.rows, rows_per_block(k, W.format, A.k, l2_bytes));
    auto* c = static_cast<float*>(scratch<1>(mc * k.nr * sizeof(float)));
    for (std::size_t m0 = 0; m0 < A.rows; m0 += mc) {
        const std::size_t mb = std::min(mc, A.rows - m0);
        for (std::size_t n = n0; n < n1; n += k.nr) {
            begin(m0, mb, n);
            const PanelPair<2> b(k, W, n);
            multiply(A, m0, mb, b, c,
                     [&](std::size_t m, std::size_t rows) { for (std::size_t i = 0; i < rows; ++i) prefetch_write(out(m0 + m + i, n)); },
                     [&](std::size_t m, std::size_t rows) { sink(m0, rows, n, std::min(k.nr, n1 - n), c + m * k.nr, m); });
        }
    }
}

inline void add_bias(float* c, const float* bias, std::size_t n) noexcept {
    if (bias != nullptr) for (std::size_t i = 0; i < n; ++i) c[i] += bias[i];
}

// Ranges handed to threads: whole panels, and enough of them that claiming one costs nothing
inline std::size_t row_grain(const TileKernel& k, std::size_t N, std::size_t threads) noexcept {
    return std::max<std::size_t>(1, N / k.nr / std::max<std::size_t>(1, threads * 4)) * k.nr;
}

template <typename Out>
inline void store_block(const TileKernel& k, float* c, std::size_t mb, std::size_t nv, const float* bias, Out* out, std::size_t ld_out) {
    for (std::size_t i = 0; i < mb; ++i) {
        float* row = c + i * k.nr;
        add_bias(row, bias, nv);
        if constexpr (std::is_same_v<Out, float>) std::memcpy(out + i * ld_out, row, nv * sizeof(float));
        else simd::f32_to_bf16_row(row, out + i * ld_out, nv);
    }
}

// C[M x N] = A[M x K] * W^T + bias with a given kernel
template <typename Out>
inline void linear_with(const TileKernel* k, Out* C, const bf16* A, std::size_t M, std::size_t K, const QuantLinearWeight& W,
                        const float* bias, std::size_t l2_bytes, ThreadPool& pool, std::size_t threads) {
    const std::size_t N = W.rows;
    const PackedRows a(*k, A, K, M, K, pool, threads);
    pool.parallel_for(N, row_grain(*k, N, threads), threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
        for_blocks(a, W, n0, n1, l2_bytes, [&](std::size_t m, std::size_t n) { return C + m * N + n; }, [](auto...) {},
                   [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* c, std::size_t m) {
            store_block(*k, c, rows, nv, bias ? bias + n : nullptr, C + (m0 + m) * N + n, N);
        });
    });
}

// The same with the best kernel for M rows. Returns false when the row kernels should run instead.
template <typename Out>
inline bool linear(Out* C, const bf16* A, std::size_t M, std::size_t K, const QuantLinearWeight& W, const float* bias,
                   std::size_t l2_bytes, ThreadPool& pool, std::size_t threads) {
    const TileKernel* k = kernel_for(W, M);
    if (k != nullptr) linear_with(k, C, A, M, K, W, bias, l2_bytes, pool, threads);
    return k != nullptr;
}

// Three projections of the same activations, which are packed once
inline bool qkv(std::array<bf16*, 3> out, const bf16* A, std::size_t M, std::size_t K, std::array<const QuantLinearWeight*, 3> W,
                std::array<const float*, 3> bias, std::size_t l2_bytes, ThreadPool& pool, std::size_t threads) {
    const TileKernel* k = kernel_for(*W[0], M);
    if (k == nullptr || kernel_for(*W[1], M) != k || kernel_for(*W[2], M) != k) return false;
    const PackedRows a(*k, A, K, M, K, pool, threads);
    // One index space over whole panels of the three weights
    std::array<std::size_t, 4> first{};
    for (std::size_t i = 0; i < 3; ++i) first[i + 1] = first[i] + (W[i]->rows + k->nr - 1) / k->nr;
    pool.parallel_for(first[3], row_grain(*k, first[3] * k->nr, threads) / k->nr, threads, [&](std::size_t g0, std::size_t g1, std::size_t) {
        for (std::size_t i = 0; i < 3; ++i) {
            const std::size_t s = std::max(g0, first[i]), e = std::min(g1, first[i + 1]);
            if (s >= e) continue;
            const std::size_t N = W[i]->rows;
            for_blocks(a, *W[i], (s - first[i]) * k->nr, std::min(N, (e - first[i]) * k->nr), l2_bytes,
                       [&](std::size_t m, std::size_t n) { return out[i] + m * N + n; }, [](auto...) {},
                       [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* c, std::size_t m) {
                store_block(*k, c, rows, nv, bias[i] ? bias[i] + n : nullptr, out[i] + (m0 + m) * N + n, N);
            });
        }
    });
    return true;
}

// out[M x N] = act(A * W_gate^T, A * W_up^T); `act(gate, up, out, n)` works on one row of a block
template <typename Act>
inline bool gate_up(bf16* out, const bf16* A, std::size_t M, std::size_t K, const QuantLinearWeight& Wg, const QuantLinearWeight& Wu,
                    std::size_t l2_bytes, ThreadPool& pool, std::size_t threads, Act&& act) {
    const TileKernel* k = kernel_for(Wg, M);
    if (k == nullptr || kernel_for(Wu, M) != k) return false;
    const std::size_t N = Wg.rows;
    const PackedRows a(*k, A, K, M, K, pool, threads);
    pool.parallel_for(N, row_grain(*k, N, threads), threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
        const std::size_t mc = std::min(M, rows_per_block(*k, Wg.format, a.k, l2_bytes));
        auto* u = static_cast<float*>(scratch<3>(mc * k->nr * sizeof(float)));
        for_blocks(a, Wg, n0, n1, l2_bytes, [&](std::size_t m, std::size_t n) { return out + m * N + n; },
                   [&](std::size_t m0, std::size_t mb, std::size_t n) { multiply(a, m0, mb, PanelPair<2>(*k, Wu, n), u); },
                   [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* g, std::size_t m) {
            for (std::size_t i = 0; i < rows; ++i) act(g + i * k->nr, u + (m + i) * k->nr, out + (m0 + m + i) * N + n, nv);
        });
    });
    return true;
}

} // namespace drex::tile

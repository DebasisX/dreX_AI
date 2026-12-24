#pragma once

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"
#include "drex/kernels/cpu/tile/tile_scratch.hpp"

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
// very large batches reach, unless the caller says that all rows belong to prompts (PromptScope). The exception is BF16_VNNI2 in 16-wide panels on AMX: its row kernel runs even one row
// through a tile with the same order of additions, so the bits are equal and it can switch earlier (kernel_for).
inline constexpr std::size_t kNever = static_cast<std::size_t>(-1);
inline std::size_t min_rows(const TileKernel& k, WeightFormat f) noexcept {
    const bool amx = k.panel == PanelType::Bf16Pairs;
    switch (f) {
        case WeightFormat::Q8_VNNI4:
        case WeightFormat::Q4_VNNI4:   return amx ? 48 : kNever;   // integer row kernels that are already blocked
        case WeightFormat::BF16_VNNI2:
        case WeightFormat::F16:        return k.min_rows_dense;
        default:                       return 32;
    }
}

// Set by the model while it computes nothing but prompts, or pieces of prompts, of at least `rows` tokens in all. Tiles then start as
// soon as they win. The length of the shortest prompt decides, not the number of rows at hand: a prompt gets the same bits alone,
// next to others, and in pieces.
inline thread_local std::size_t tls_prompt_rows = 0;
class PromptScope {
public:
    explicit PromptScope(std::size_t rows) noexcept : before_(tls_prompt_rows) { tls_prompt_rows = rows; }
    ~PromptScope() { tls_prompt_rows = before_; }
    PromptScope(const PromptScope&) = delete;
    PromptScope& operator=(const PromptScope&) = delete;
private:
    std::size_t before_;
};
inline std::size_t min_prompt_rows(const TileKernel& k, WeightFormat f) noexcept {
    const std::size_t any = min_rows(k, f);
    if (is_compact(f)) return any;                                                   // the panel kernels are already fast here
    if (f == WeightFormat::F16) return k.panel == PanelType::Bf16Pairs ? 12 : any;
    return any == 32 ? (is_dense_format(f) ? 8 : 6) : any;
}

// Kernel to run M rows of this weight with, or nullptr when the row kernels are the better choice
inline const TileKernel* kernel_for(const QuantLinearWeight& W, std::size_t M) {
    const TileKernel* k = active_kernel();
    if (k == nullptr || !readable_format(W)) return nullptr;
    // The row kernels are compiled for one instruction set, which can lack the AMX this CPU has
    const bool same_bits = k->panel == PanelType::Bf16Pairs && W.format == WeightFormat::BF16_VNNI2 &&
                           pack::vnni2_amx_rows_ok(W.pack_nr, W.cols, reinterpret_cast<const bf16*>(W.ptr));
    if (same_bits && M >= 8) return k;
    return (tls_prompt_rows > 0 ? tls_prompt_rows >= min_prompt_rows(*k, W.format) : M >= min_rows(*k, W.format)) ? k : nullptr;
}

struct NoStrip { void operator()(std::size_t, std::size_t) const noexcept {} };

// Activations as strips. With few rows every thread packs its own copy: strips written by one core would have
// to travel to all the others, which costs more than packing them again.
class PackedRows {
public:
    PackedRows(const TileKernel& kern, const bf16* a, std::size_t lda, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads)
        : kernel(&kern), rows(M), nr(kern.nr), k(padded_k(K)), strip_bytes_((kern.strip_bytes(k) + 63) / 64 * 64), src_(a), lda_(lda), cols_(K),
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

    // Rows per pass over the weights, bounded by L2. A decoded panel has to be decoded again in the next pass, so those
    // formats take larger blocks than weights that are read in place.
    std::size_t block_rows(WeightFormat f, std::size_t l2_bytes) const noexcept {
        const std::size_t strip = kernel->strip_bytes(k), budget = f == WeightFormat::BF16_VNNI2 ? l2_bytes / 4 : l2_bytes * 5 / 8;
        const std::size_t n = std::max<std::size_t>(1, budget / std::max<std::size_t>(1, strip));
        return std::min(rows, std::max<std::size_t>(n, 128 / kernel->mr + 1) * kernel->mr);
    }
    // c[mb x nr] = rows [m0, m0 + mb) * W[n .. n + nr)^T; m0 is a multiple of mr. In the last K pass, `before(m, rows)`
    // runs ahead of a strip (prefetch its destination) and `after(m, rows)` once it is final (store it while hot).
    template <int Slot, typename Before = NoStrip, typename After = NoStrip>
    void multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, float* c, Before&& before = {}, After&& after = {}) const;

    const TileKernel* kernel;
    std::size_t rows, nr, k;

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
        if (is_compact(W.format)) {
            s.data = W.ptr + n * W.row_bytes();
            direct = W.pack_nr == kPanelLanes;
        } else if (W.format == WeightFormat::Q8_VNNI4 || W.format == WeightFormat::Q4_VNNI4 || W.format == WeightFormat::BF16_VNNI2) {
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


template <int Slot, typename Before, typename After>
inline void PackedRows::multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, float* c, Before&& before, After&& after) const {
    const TileKernel& k = *kernel;
    const PackedRows& A = *this;
    const PanelPair<Slot> b(k, W, n);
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

// Activations quantized to signed bytes, for the integer kernels
class Int8Rows {
public:
    static bool handles(const TileKernel& k, const QuantLinearWeight& W) noexcept {
        if (is_compact(W.format)) return k.panel == PanelType::F32; // AMX decodes them, everything else multiplies them in place
        return k.int8 != nullptr && W.pack_nr == 0 && W.row_scales == nullptr && W.tensor_scale == 1.0f && k.int8->decoded_bytes(W.format, W.cols) != 0;
    }
    Int8Rows(const TileKernel& kern, const bf16* a, std::size_t lda, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads)
        : kernel(kern.int8), rows(M), nb_(K / 32) {
        auto* dst = static_cast<ActBlockQ8*>(scratch<0>(M * nb_ * sizeof(ActBlockQ8)));
        pool.parallel_for_static(M, 1, threads, [&](std::size_t m0, std::size_t m1, std::size_t) {
            for (std::size_t m = m0; m < m1; ++m) {
                ActBlockQ8* row = dst + m * nb_;
                ops::vnni::quantize_bf16_row_act_q8(a + m * lda, row, K);
            }
        });
        a_ = dst;
    }
    std::size_t block_rows(WeightFormat, std::size_t l2_bytes) const noexcept {
        const std::size_t n = l2_bytes / 2 / std::max<std::size_t>(1, nb_ * sizeof(ActBlockQ8));
        return std::min(rows, std::clamp<std::size_t>(n / 12 * 12, 48, 240));
    }
    template <int Slot, typename Before = NoStrip, typename After = NoStrip>
    void multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, float* c, Before&& before = {}, After&& after = {}) const {
        if (is_compact(W.format)) {
            before(0, mb);
            compact_kernel()->run(W.format)(a_ + m0 * nb_, mb, W.ptr + n * W.row_bytes(), (std::min(nr, W.rows - n) + W.pack_nr - 1) / W.pack_nr, nb_, c, nr);
            after(0, mb);
            return;
        }
        const std::size_t bytes = kernel->decoded_bytes(W.format, W.cols), n_rows = std::min(nr, W.rows - n);
        auto* panels = static_cast<std::uint8_t*>(scratch<Slot>(2 * bytes));
        kernel->decode_pair({W.format, W.ptr + n * W.row_bytes(), W.row_bytes(), n_rows, W.cols}, panels);
        before(0, mb);
        kernel->run_decoded(W.format, a_ + m0 * nb_, mb, panels, n_rows > 8 ? panels + bytes : nullptr, nb_, c, nr);
        after(0, mb);
    }

    const Int8PanelKernel* kernel;
    std::size_t rows;
    static constexpr std::size_t nr = 16;

private:
    std::size_t nb_;
    const ActBlockQ8* a_ = nullptr;
};

// Computes A * W[n0 .. n1)^T in cache-sized blocks. `begin(m0, mb, n)` runs before each block of nr columns;
// sink(m0, rows, n, nv, c, m) gets each finished strip: rows [m0 + m, m0 + m + rows), columns [n, n + nv),
// c[rows x nr] with row stride nr. `out(m, n)` is the address the sink will write for row m, column n.
template <typename Rows, typename Out, typename Begin, typename Sink>
inline void for_blocks(const Rows& A, const QuantLinearWeight& W, std::size_t n0, std::size_t n1, std::size_t l2_bytes,
                       Out&& out, Begin&& begin, Sink&& sink) {
    const AmxRelease release_on_exit;
    const std::size_t mc = A.block_rows(W.format, l2_bytes), nr = A.nr;
    auto* c = static_cast<float*>(scratch<1>(mc * nr * sizeof(float)));
    for (std::size_t m0 = 0; m0 < A.rows; m0 += mc) {
        const std::size_t mb = std::min(mc, A.rows - m0);
        for (std::size_t n = n0; n < n1; n += nr) {
            begin(m0, mb, n);
            A.template multiply<2>(W, n, m0, mb, c,
                     [&](std::size_t m, std::size_t rows) { for (std::size_t i = 0; i < rows; ++i) prefetch_write(out(m0 + m + i, n)); },
                     [&](std::size_t m, std::size_t rows) { sink(m0, rows, n, std::min(nr, n1 - n), c + m * nr, m); });
        }
    }
}

inline void add_bias(float* c, const float* bias, std::size_t n) noexcept {
    if (bias != nullptr) for (std::size_t i = 0; i < n; ++i) c[i] += bias[i];
}

// Ranges handed to threads: whole panels, and enough of them that a slow core (or one shared by two threads) does not
// keep the others waiting at the end
inline std::size_t row_grain(std::size_t nr, std::size_t N, std::size_t threads) noexcept {
    return std::max<std::size_t>(1, N / nr / std::max<std::size_t>(1, threads * 16)) * nr;
}

template <typename Out>
inline void store_block(std::size_t nr, float* c, std::size_t mb, std::size_t nv, const float* bias, Out* out, std::size_t ld_out) {
    for (std::size_t i = 0; i < mb; ++i) {
        float* row = c + i * nr;
        add_bias(row, bias, nv);
        if constexpr (std::is_same_v<Out, float>) std::memcpy(out + i * ld_out, row, nv * sizeof(float));
        else simd::f32_to_bf16_row(row, out + i * ld_out, nv);
    }
}

// body(rows) with the activations in the form the kernel needs
template <typename Body>
inline void with_rows(const TileKernel* k, bool int8, const bf16* A, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads, Body&& body) {
    if (int8) body(Int8Rows(*k, A, K, M, K, pool, threads));
    else      body(PackedRows(*k, A, K, M, K, pool, threads));
}

// C[M x N] = A[M x K] * W^T + bias with a given kernel
template <typename Out>
inline void linear_with(const TileKernel* k, Out* C, const bf16* A, std::size_t M, std::size_t K, const QuantLinearWeight& W,
                        const float* bias, std::size_t l2_bytes, ThreadPool& pool, std::size_t threads) {
    const std::size_t N = W.rows;
    with_rows(k, Int8Rows::handles(*k, W), A, M, K, pool, threads, [&](const auto& a) {
        pool.parallel_for(N, row_grain(a.nr, N, threads), threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            for_blocks(a, W, n0, n1, l2_bytes, [&](std::size_t m, std::size_t n) { return C + m * N + n; }, [](auto...) {},
                       [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* c, std::size_t m) {
                store_block(a.nr, c, rows, nv, bias ? bias + n : nullptr, C + (m0 + m) * N + n, N);
            });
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
    const bool int8 = Int8Rows::handles(*k, *W[0]) && Int8Rows::handles(*k, *W[1]) && Int8Rows::handles(*k, *W[2]);
    with_rows(k, int8, A, M, K, pool, threads, [&](const auto& a) {
        // One index space over whole panels of the three weights
        std::array<std::size_t, 4> first{};
        for (std::size_t i = 0; i < 3; ++i) first[i + 1] = first[i] + (W[i]->rows + a.nr - 1) / a.nr;
        pool.parallel_for(first[3], row_grain(a.nr, first[3] * a.nr, threads) / a.nr, threads, [&](std::size_t g0, std::size_t g1, std::size_t) {
            for (std::size_t i = 0; i < 3; ++i) {
                const std::size_t s = std::max(g0, first[i]), e = std::min(g1, first[i + 1]);
                if (s >= e) continue;
                const std::size_t N = W[i]->rows;
                for_blocks(a, *W[i], (s - first[i]) * a.nr, std::min(N, (e - first[i]) * a.nr), l2_bytes,
                           [&](std::size_t m, std::size_t n) { return out[i] + m * N + n; }, [](auto...) {},
                           [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* c, std::size_t m) {
                    store_block(a.nr, c, rows, nv, bias[i] ? bias[i] + n : nullptr, out[i] + (m0 + m) * N + n, N);
                });
            }
        });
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
    with_rows(k, Int8Rows::handles(*k, Wg) && Int8Rows::handles(*k, Wu), A, M, K, pool, threads, [&](const auto& a) {
        pool.parallel_for(N, row_grain(a.nr, N, threads), threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            auto* u = static_cast<float*>(scratch<3>(a.block_rows(Wg.format, l2_bytes) * a.nr * sizeof(float)));
            for_blocks(a, Wg, n0, n1, l2_bytes, [&](std::size_t m, std::size_t n) { return out + m * N + n; },
                       [&](std::size_t m0, std::size_t mb, std::size_t n) { a.template multiply<2>(Wu, n, m0, mb, u); },
                       [&](std::size_t m0, std::size_t rows, std::size_t n, std::size_t nv, float* g, std::size_t m) {
                for (std::size_t i = 0; i < rows; ++i) act(g + i * a.nr, u + (m + i) * a.nr, out + (m0 + m + i) * N + n, nv);
            });
        });
    });
    return true;
}

} // namespace drex::tile

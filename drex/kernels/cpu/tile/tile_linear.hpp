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
#include <initializer_list>
#include <numeric>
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

// The pieces in which a prompt meets the weights. One block of activations, `rows` by `cols`, stays in the second-level cache of every
// thread while the threads share out all the weights. Wide layers are cut along their columns as well: the sums of a block of
// rows then wait in memory between the pieces.
struct Pieces {
    std::size_t rows = 0, cols = 0;
};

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

    Pieces pieces(WeightFormat, std::size_t l2_bytes) const noexcept {
        const std::size_t elem = kernel->strip_bytes(k) / (kernel->mr * k), budget = l2_bytes / 2, want = std::min<std::size_t>(rows, 256);
        Pieces p{rows, k};
        if (want * k * elem > budget) p.cols = std::max<std::size_t>(1, budget / (want * elem) / kUnit()) * kUnit();
        if (p.cols >= k) p.cols = k;
        p.rows = std::max<std::size_t>(1, budget / (p.cols * elem) / kernel->mr) * kernel->mr;
        const std::size_t blocks = (rows + p.rows - 1) / p.rows, strips = (rows + kernel->mr - 1) / kernel->mr; // equal blocks, no small rest
        p.rows = (strips + blocks - 1) / blocks * kernel->mr;
        return p;
    }
    std::size_t row_unit() const noexcept { return (23 / kernel->mr + 1) * kernel->mr; } // whole strips, at least 24 rows
    std::size_t kUnit() const noexcept { return std::lcm(kernel->kc, std::size_t{256}); } // whole K passes and whole blocks of the K-quants
    // c[mb x nr] = rows [m0, m0 + mb) * W[n .. n + nr)^T for columns [k0, k1), added to c when k0 > 0; m0 is a multiple of mr. In the last K pass, `before(m, rows)`
    // runs ahead of a strip (prefetch its destination) and `after(m, rows)` once it is final (store it while hot).
    template <int Slot, typename Before = NoStrip, typename After = NoStrip>
    void multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, std::size_t k0, std::size_t k1, float* c, Before&& before = {}, After&& after = {}) const;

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

// The panels holding columns [k0, k0 + cols) of weight rows [n, n + nr); n is a multiple of nr, k0 of 256
template <int Slot>
class PanelPair {
public:
    PanelPair(const TileKernel& k, const QuantLinearWeight& W, std::size_t n, std::size_t k0, std::size_t cols) {
        const std::size_t pk = padded_k(cols), bytes = k.panel_bytes(pk);
        if (k.panel == PanelType::Bf16Pairs && W.format == WeightFormat::BF16_VNNI2 && W.pack_nr == kPanelLanes && W.cols == padded_k(W.cols)) {
            const std::size_t panel = k.panel_bytes(W.cols);
            b_[0] = W.ptr + n / kPanelLanes * panel + k.panel_bytes(k0);
            b_[1] = n + kPanelLanes < W.rows ? b_[0] + panel : b_[0];
            return;
        }
        auto* buf = static_cast<std::uint8_t*>(scratch<Slot>(2 * bytes));
        load(k, W, n, k0, cols, pk, buf);
        b_[0] = b_[1] = buf;
        if (n + kPanelLanes < W.rows) {
            load(k, W, n + kPanelLanes, k0, cols, pk, buf + bytes);
            b_[1] = buf + bytes;
        }
    }
    const std::uint8_t* operator[](std::size_t i) const noexcept { return b_[i]; }

private:
    static void load(const TileKernel& k, const QuantLinearWeight& W, std::size_t n, std::size_t k0, std::size_t cols, std::size_t pk, void* dst) {
        PanelSource s{W.format, nullptr, 0, std::min(kPanelLanes, W.rows - n), cols};
        bool direct = false;
        if (is_compact(W.format)) {
            s.data = W.ptr + n * W.row_bytes() + k0 / compact_cols(W.format) * compact_block(W.format, W.pack_nr).bytes;
            direct = W.pack_nr == kPanelLanes;
        } else if (W.format == WeightFormat::Q8_VNNI4 || W.format == WeightFormat::Q4_VNNI4 || W.format == WeightFormat::BF16_VNNI2) {
            if (W.pack_nr == kPanelLanes) {
                const auto bytes = [&](std::size_t c) { return W.format == WeightFormat::BF16_VNNI2 ? (c + 1) / 2 * 64 : c / 32 * (W.format == WeightFormat::Q8_VNNI4 ? 576 : 384); };
                s.data = W.ptr + n / kPanelLanes * bytes(W.cols) + bytes(k0);
                direct = true;
            }
        } else if (W.pack_nr == 0 && W.row_scales == nullptr && W.tensor_scale == 1.0f) {
            s.row_bytes = W.row_bytes();
            s.bytes = s.row_bytes * cols / W.cols;
            s.data = W.ptr + n * s.row_bytes + s.row_bytes * k0 / W.cols; // whole blocks: k0 is a multiple of every block length
            direct = true;
        }
        if (direct && k.decode_panel(s, pk, dst)) return;
        // Any other storage format
        auto* rows = static_cast<float*>(scratch<9>((kPanelLanes * pk + W.cols) * sizeof(float)));
        float* whole = rows + kPanelLanes * pk;
        std::memset(rows, 0, kPanelLanes * pk * sizeof(float));
        for (std::size_t r = 0; r < s.rows; ++r) {
            ops::dequantize_row_to_f32(W, n + r, whole);
            std::memcpy(rows + r * pk, whole + k0, cols * sizeof(float));
        }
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
inline void PackedRows::multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, std::size_t from, std::size_t to, float* c, Before&& before, After&& after) const {
    const TileKernel& k = *kernel;
    const PackedRows& A = *this;
    const PanelPair<Slot> b(k, W, n, from, std::min(to, W.cols) - from);
    const std::uint8_t* strips = A.local() + m0 / k.mr * A.strip_bytes();
    for (std::size_t k0 = from; k0 < to; k0 += k.kc) {
        const std::size_t kb = std::min(k.kc, to - k0), a_off = k.strip_bytes(k0), b_off = k.panel_bytes(k0 - from);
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
    // `strip_rows`: interleave so many rows for the kernels of compact weights; 0 = keep rows apart
    Int8Rows(const TileKernel& kern, const bf16* a, std::size_t lda, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads, std::size_t strip_rows)
        : kernel(kern.int8), rows(M), k(K), nb_(K / 32) {
        if (strip_rows > 0) {
            strip_rows_ = strip_rows;
            const std::size_t bytes = strip_bytes(), n = (M + strip_rows_ - 1) / strip_rows_;
            auto* out = static_cast<std::uint8_t*>(scratch<0>(n * bytes));
            pool.parallel_for_static(n, 1, threads, [&](std::size_t s0, std::size_t s1, std::size_t) {
                auto* q = static_cast<ActBlockQ8*>(scratch<4>(strip_rows_ * nb_ * sizeof(ActBlockQ8)));
                for (std::size_t i = s0; i < s1; ++i) {
                    const std::size_t m0 = i * strip_rows_, count = std::min(strip_rows_, M - m0);
                    for (std::size_t m = 0; m < count; ++m) ops::vnni::quantize_bf16_row_act_q8(a + (m0 + m) * lda, q + m * nb_, K);
                    pack_act_strip(q, nb_, count, strip_rows_, nb_, out + i * bytes);
                }
            });
            strips_ = out;
            return;
        }
        auto* dst = static_cast<ActBlockQ8*>(scratch<0>(M * nb_ * sizeof(ActBlockQ8)));
        pool.parallel_for_static(M, 1, threads, [&](std::size_t m0, std::size_t m1, std::size_t) {
            for (std::size_t m = m0; m < m1; ++m) {
                ActBlockQ8* row = dst + m * nb_;
                ops::vnni::quantize_bf16_row_act_q8(a + m * lda, row, K);
            }
        });
        a_ = dst;
    }
    static constexpr std::size_t kStrips = 24; // whole strips of 6, 8 and 12
    std::size_t row_unit() const noexcept { return kStrips; }
    Pieces pieces(WeightFormat, std::size_t l2_bytes) const noexcept {
        const std::size_t n = l2_bytes / 2 / std::max<std::size_t>(1, nb_ * sizeof(ActBlockQ8)), most = std::clamp<std::size_t>(n / kStrips * kStrips, 48, 264);
        const std::size_t blocks = (rows + most - 1) / most, units = (rows + kStrips - 1) / kStrips; // equal pieces, no small rest: each one reads all the weights
        return {std::min(rows, (units + blocks - 1) / blocks * kStrips), k};
    }
    template <int Slot, typename Before = NoStrip, typename After = NoStrip>
    void multiply(const QuantLinearWeight& W, std::size_t n, std::size_t m0, std::size_t mb, std::size_t, std::size_t, float* c, Before&& before = {}, After&& after = {}) const {
        if (is_compact(W.format)) {
            before(0, mb);
            const std::uint8_t* p = W.ptr + n * W.row_bytes();
            const std::size_t panels = (std::min(nr, W.rows - n) + W.pack_nr - 1) / W.pack_nr;
            if (strips_ != nullptr) compact_kernel()->run_strips(W.format)(strips_ + m0 / strip_rows_ * strip_bytes(), mb, p, panels, nb_, c, nr);
            else compact_kernel()->run(W.format)(a_ + m0 * nb_, mb, W.ptr + n * W.row_bytes(), (std::min(nr, W.rows - n) + W.pack_nr - 1) / W.pack_nr, nb_, c, nr);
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
    std::size_t k = 0;   // columns

private:
    std::size_t nb_;
    std::size_t strip_bytes() const noexcept { return nb_ * ActStrip::block_bytes(strip_rows_); }
    const ActBlockQ8* a_ = nullptr;
    const std::uint8_t* strips_ = nullptr;
    std::size_t strip_rows_ = 0;
};

// Runs work(m0, rows, k0, k1, begin, end) for every piece of the activations and, inside a piece, for all of `groups` (panel groups
// of the weights) in ranges of `grain`, shared by the threads. A thread keeps the piece in its cache while it works through its
// share of the weights; before, it loaded the piece again for every range.
//
// Layers with few outputs have few groups, and a slow core that takes the last one keeps everybody waiting for up to half of the
// step. There the rows of a group are cut too. A thread still gets whole groups one after the other as far as its range goes.
template <typename Rows, typename Work>
inline void for_pieces(const Rows& a, Pieces p, std::size_t groups, std::size_t grain, ThreadPool& pool, std::size_t threads, Work&& work) {
    constexpr std::size_t kUnitsPerThread = 32;
    for (std::size_t m0 = 0; m0 < a.rows; m0 += p.rows) {
        const std::size_t mb = std::min(p.rows, a.rows - m0), want = threads > 1 ? kUnitsPerThread * threads : 0;
        const std::size_t most = (mb + a.row_unit() - 1) / a.row_unit(), cuts = std::clamp<std::size_t>((want + groups - 1) / groups, 1, most);
        const std::size_t step = (most + cuts - 1) / cuts * a.row_unit(), parts = (mb + step - 1) / step;
        for (std::size_t k0 = 0; k0 < a.k; k0 += p.cols) {
            const std::size_t k1 = std::min(a.k, k0 + p.cols);
            pool.parallel_for(groups * parts, parts > 1 ? 1 : grain, threads, [&](std::size_t u0, std::size_t u1, std::size_t) {
                const AmxRelease release_on_exit;
                while (u0 < u1) {
                    const std::size_t g = u0 / parts, r0 = u0 % parts;
                    if (r0 == 0 && u1 - u0 >= parts) {
                        const std::size_t end = u1 / parts;
                        work(m0, mb, k0, k1, g, end);
                        u0 = end * parts;
                    } else {
                        const std::size_t r1 = std::min(parts, r0 + (u1 - u0));
                        work(m0 + r0 * step, std::min(mb, r1 * step) - r0 * step, k0, k1, g, g + 1);
                        u0 += r1 - r0;
                    }
                }
            });
        }
    }
}

// Sums of one tile of outputs from row m0 on: in a thread's scratch memory when the piece has all columns, else in `sums` until the
// last one. Pieces start at multiples of p.rows.
template <typename Rows>
inline float* tile_sums(const Rows& a, Pieces p, float* sums, std::size_t group, std::size_t m0) {
    return sums != nullptr ? sums + (group * p.rows + m0 % p.rows) * a.nr : static_cast<float*>(scratch<1>(p.rows * a.nr * sizeof(float)));
}
template <typename Rows>
inline float* shared_sums(const Rows& a, Pieces p, std::size_t groups) {
    return p.cols < a.k ? static_cast<float*>(scratch<10>(groups * p.rows * a.nr * sizeof(float))) : nullptr;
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

// How the activations are stored for these weights
struct RowsAs { bool integers = true; std::size_t strip_rows = 0; };
inline RowsAs rows_for(const TileKernel& k, std::initializer_list<const QuantLinearWeight*> weights) noexcept {
    RowsAs as;
    for (const QuantLinearWeight* w : weights) {
        as.integers &= Int8Rows::handles(k, *w);
        const std::size_t rows = is_compact(w->format) ? compact_kernel()->strip_rows(w->format) : 0;
        if (w == *weights.begin()) as.strip_rows = rows;
        else if (rows != as.strip_rows) as.strip_rows = 0; // different kernels: rows they can all read
    }
    return as;
}
// body(rows) with the activations in the form the kernel needs
template <typename Body>
inline void with_rows(const TileKernel* k, RowsAs as, const bf16* A, std::size_t M, std::size_t K, ThreadPool& pool, std::size_t threads, Body&& body) {
    if (as.integers) body(Int8Rows(*k, A, K, M, K, pool, threads, as.strip_rows));
    else             body(PackedRows(*k, A, K, M, K, pool, threads));
}

// One piece of A times one tile of outputs of W, stored to out[M x N] once all columns are done
template <typename Rows, typename Out>
inline void linear_tile(const Rows& a, const QuantLinearWeight& W, std::size_t group, std::size_t m0, std::size_t mb, std::size_t k0, std::size_t k1,
                        float* c, const float* bias, Out* out) {
    const std::size_t N = W.rows, n = group * a.nr, nv = std::min(a.nr, N - n);
    if (k1 < a.k) return a.template multiply<2>(W, n, m0, mb, k0, k1, c);
    a.template multiply<2>(W, n, m0, mb, k0, k1, c,
        [&](std::size_t m, std::size_t rows) { for (std::size_t i = 0; i < rows; ++i) prefetch_write(out + (m0 + m + i) * N + n); },
        [&](std::size_t m, std::size_t rows) { store_block(a.nr, c + m * a.nr, rows, nv, bias ? bias + n : nullptr, out + (m0 + m) * N + n, N); });
}

// C[M x N] = A[M x K] * W^T + bias with a given kernel
template <typename Out>
inline void linear_with(const TileKernel* k, Out* C, const bf16* A, std::size_t M, std::size_t K, const QuantLinearWeight& W,
                        const float* bias, std::size_t l2_bytes, ThreadPool& pool, std::size_t threads) {
    with_rows(k, rows_for(*k, {&W}), A, M, K, pool, threads, [&](const auto& a) {
        const std::size_t groups = (W.rows + a.nr - 1) / a.nr;
        const Pieces p = a.pieces(W.format, l2_bytes);
        float* sums = shared_sums(a, p, groups);
        for_pieces(a, p, groups, row_grain(a.nr, W.rows, threads) / a.nr, pool, threads,
                   [&](std::size_t m0, std::size_t mb, std::size_t k0, std::size_t k1, std::size_t g0, std::size_t g1) {
            for (std::size_t g = g0; g < g1; ++g) linear_tile(a, W, g, m0, mb, k0, k1, tile_sums(a, p, sums, g, m0), bias, C);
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
    with_rows(k, rows_for(*k, {W[0], W[1], W[2]}), A, M, K, pool, threads, [&](const auto& a) {
        // One index space over whole panels of the three weights
        std::array<std::size_t, 4> first{};
        for (std::size_t i = 0; i < 3; ++i) first[i + 1] = first[i] + (W[i]->rows + a.nr - 1) / a.nr;
        const Pieces p = a.pieces(W[0]->format, l2_bytes);
        float* sums = shared_sums(a, p, first[3]);
        for_pieces(a, p, first[3], row_grain(a.nr, first[3] * a.nr, threads) / a.nr, pool, threads,
                   [&](std::size_t m0, std::size_t mb, std::size_t k0, std::size_t k1, std::size_t g0, std::size_t g1) {
            for (std::size_t g = g0; g < g1; ++g) {
                const std::size_t i = g < first[1] ? 0 : g < first[2] ? 1 : 2;
                linear_tile(a, *W[i], g - first[i], m0, mb, k0, k1, tile_sums(a, p, sums, g, m0), bias[i], out[i]);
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
    with_rows(k, rows_for(*k, {&Wg, &Wu}), A, M, K, pool, threads, [&](const auto& a) {
        const std::size_t groups = (N + a.nr - 1) / a.nr;
        const Pieces p = a.pieces(Wg.format, l2_bytes);
        float* sums = shared_sums(a, p, 2 * groups);
        for_pieces(a, p, groups, row_grain(a.nr, N, threads) / a.nr, pool, threads,
                   [&](std::size_t m0, std::size_t mb, std::size_t k0, std::size_t k1, std::size_t g0, std::size_t g1) {
            auto* tmp = static_cast<float*>(scratch<3>(p.rows * a.nr * sizeof(float)));
            for (std::size_t g = g0; g < g1; ++g) {
                const std::size_t n = g * a.nr, nv = std::min(a.nr, N - n);
                float* gate = tile_sums(a, p, sums, 2 * g, m0);
                float* up   = sums != nullptr ? tile_sums(a, p, sums, 2 * g + 1, m0) : tmp;
                a.template multiply<2>(Wu, n, m0, mb, k0, k1, up);
                if (k1 < a.k) { a.template multiply<2>(Wg, n, m0, mb, k0, k1, gate); continue; }
                a.template multiply<2>(Wg, n, m0, mb, k0, k1, gate,
                    [&](std::size_t m, std::size_t rows) { for (std::size_t i = 0; i < rows; ++i) prefetch_write(out + (m0 + m + i) * N + n); },
                    [&](std::size_t m, std::size_t rows) {
                        for (std::size_t i = m; i < m + rows; ++i) act(gate + i * a.nr, up + i * a.nr, out + (m0 + i) * N + n, nv);
                    });
            }
        });
    });
    return true;
}

} // namespace drex::tile

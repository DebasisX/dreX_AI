#pragma once

#include "drex/common/weight_format.hpp"

#include <cstddef>
#include <cstdint>

namespace drex::tile {

// ============================================================================
// Compact panels: the bits of Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K rows, rearranged so that L rows are read as one stream
//
// A panel holds L = 16 rows (AVX-512) or 8 rows (AVX2) and is a sequence of blocks. K-quants, blocks of 256 columns:
//   d       fp16[L]            scale of the block
//   dmin    fp16[L]            Q4_K, Q5_K: scale of the offsets
//   scales  u8[8][L]           Q4_K, Q5_K: one per 32 columns      Q6_K: i8[16][L], one per 16 columns
//   mins    u8[8][L]           Q4_K, Q5_K
//   then for each group of 32 columns (8 steps of 4 columns; step s of lane l is 4 bytes):
//   high    [L][4]             Q5_K: bit s of a byte is bit 4 of step s
//           [2][L][4]          Q6_K: bits 2(s%4)..+1 of byte [s/4] are bits 4-5 of step s
//   low     [4][L][4]          low nibbles: steps 0-3, high nibbles: steps 4-7
// Q8_0 and Q4_0, blocks of 32 columns:
//   d       fp16[L]
//   steps   Q8_0: [8][L][4], values + 128      Q4_0: [4][L][4], low nibbles: steps 0-3, high nibbles: steps 4-7
// One token reads all of it front to back. The size is that of the file, plus 4 bytes per block of Q4_K and Q5_K because
// the 6-bit scales become whole bytes.
// ============================================================================

// Columns per block
inline constexpr std::size_t compact_cols(WeightFormat panels) noexcept {
    return panels == WeightFormat::Q8_0_PANELS || panels == WeightFormat::Q4_0_PANELS ? 32 : 256;
}

inline constexpr bool is_compact(WeightFormat f) noexcept {
    return f == WeightFormat::Q4_K_PANELS || f == WeightFormat::Q5_K_PANELS || f == WeightFormat::Q6_K_PANELS ||
           f == WeightFormat::Q8_0_PANELS || f == WeightFormat::Q4_0_PANELS;
}
// The panel format that holds rows of `f`, or Empty
inline constexpr WeightFormat compact_format(WeightFormat f) noexcept {
    return f == WeightFormat::GGUF_Q4_K ? WeightFormat::Q4_K_PANELS : f == WeightFormat::GGUF_Q5_K ? WeightFormat::Q5_K_PANELS
         : f == WeightFormat::GGUF_Q6_K ? WeightFormat::Q6_K_PANELS : f == WeightFormat::GGUF_Q8_0 ? WeightFormat::Q8_0_PANELS
         : f == WeightFormat::GGUF_Q4_0 ? WeightFormat::Q4_0_PANELS : WeightFormat::Empty;
}

// Byte offsets inside one block of an L-lane panel
struct CompactBlock {
    std::size_t lanes, scales, mins, groups, group_bytes, low, bytes;
};
inline constexpr CompactBlock compact_block(WeightFormat panels, std::size_t lanes) noexcept {
    if (compact_cols(panels) == 32) {
        const std::size_t steps = (panels == WeightFormat::Q8_0_PANELS ? 32 : 16) * lanes;
        return {lanes, 0, 0, 2 * lanes, steps, 0, 2 * lanes + steps};
    }
    const bool six = panels == WeightFormat::Q6_K_PANELS;
    const std::size_t high = six ? 8 * lanes : panels == WeightFormat::Q5_K_PANELS ? 4 * lanes : 0;
    CompactBlock b{};
    b.lanes       = lanes;
    b.scales      = six ? 2 * lanes : 4 * lanes;
    b.mins        = b.scales + 8 * lanes;             // Q6_K: the second half of its 16 scales
    b.groups      = b.scales + 16 * lanes;
    b.low         = high;
    b.group_bytes = high + 16 * lanes;
    b.bytes       = b.groups + 8 * b.group_bytes;
    return b;
}

struct ActBlockQ8;

// Activation rows interleaved for many rows. A strip holds `rows` rows; per 32 columns: 6 numbers per row (see fields), then the
// 8 steps [rows][4 bytes]. Read next to each other as separate rows, 12 rows of 4 KB would all fall into one set of the
// first-level cache.
struct ActStrip {
    enum Field : std::size_t { kScale, kStart4, kStart8, kScaledSum, kHalf0, kHalf1, kFields }; // d, -8 and -128 * sum (int), d * sum, d * sums of 16
    static constexpr std::size_t block_bytes(std::size_t rows) noexcept { return rows * (kFields * 4 + 32); }
};
// Rows [0, n) of `a` (nb blocks each, `stride` blocks apart) -> one strip of `rows` rows; missing rows become zeros
void pack_act_strip(const ActBlockQ8* a, std::size_t stride, std::size_t n, std::size_t rows, std::size_t nb, std::uint8_t* dst);

// Kernels for compact panels. The bits of a row do not depend on how many rows are computed together.
struct CompactKernel {
    const char* name;
    std::size_t lanes;
    // c[M x lanes * panels] = activations * consecutive panels; `a` holds nb = cols / 32 blocks per row
    using Run = void (*)(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc);
    Run q4, q5, q6, q8_0, q4_0;   // nullptr = format not handled
    Run run(WeightFormat panels) const noexcept { return pick(panels, q4, q5, q6, q8_0, q4_0); }

    // The same from strips of `strip_rows(panels)` rows, with the same bits
    using RunStrips = void (*)(const std::uint8_t* strips, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc);
    std::size_t k_strip_rows, plain_strip_rows;
    std::size_t strip_rows(WeightFormat panels) const noexcept { return compact_cols(panels) == 32 ? plain_strip_rows : k_strip_rows; }
    RunStrips s4, s5, s6, s8_0, s4_0;
    RunStrips run_strips(WeightFormat panels) const noexcept { return pick(panels, s4, s5, s6, s8_0, s4_0); }

    template <typename F>
    static F pick(WeightFormat f, F a, F b, F c, F d, F e) noexcept {
        return f == WeightFormat::Q4_K_PANELS ? a : f == WeightFormat::Q5_K_PANELS ? b : f == WeightFormat::Q6_K_PANELS ? c
             : f == WeightFormat::Q8_0_PANELS ? d : f == WeightFormat::Q4_0_PANELS ? e : nullptr;
    }
};

// The kernel for this CPU, or nullptr
const CompactKernel* compact_kernel();
const CompactKernel* avx512_vnni_compact_kernel();
const CompactKernel* avx_vnni_compact_kernel();
const CompactKernel* avx2_compact_kernel();

// Up to `lanes` rows of a GGUF format with a compact_format() -> one panel; missing rows become zeros
void pack_compact_panel(WeightFormat gguf, const std::uint8_t* rows, std::size_t row_bytes, std::size_t n, std::size_t cols, std::size_t lanes, std::uint8_t* dst);
// Row `lane` of a panel -> GGUF block bytes again (embedding lookup, devices and tests)
void unpack_compact_row(WeightFormat gguf, const std::uint8_t* panel, std::size_t lane, std::size_t lanes, std::size_t cols, std::uint8_t* row);

} // namespace drex::tile

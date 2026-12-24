#pragma once

#include "drex/common/weight_format.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace drex::tile {

// ============================================================================
// Tile kernels: C[m x nr] += A[m x K] * B[nr x K]^T, one entry per instruction set
//
// Each kernel lives in its own source file, compiled for its instruction set and picked at run time from
// the CPU's features, so one binary carries all of them. Only plain types cross this interface: no inline
// function may be compiled under two instruction sets (the linker would keep one of them).
//
// B panels always have 16 lanes (output columns); a kernel works on `nr / 16` of them side by side:
//   Bf16Pairs  [ceil(K/2)][16][2] bf16   (the BF16_VNNI2 weight layout with NR = 16)
//   F32        [K][16] float
// ============================================================================

enum class PanelType : std::uint8_t { Bf16Pairs, F32 };

inline constexpr std::size_t kPanelLanes = 16;
inline constexpr std::size_t kMaxNr      = 32;
inline constexpr std::size_t kMaxMr      = 32;
inline constexpr std::size_t kKUnit      = 32;   // K is zero-padded to a multiple of this

// Up to 16 consecutive rows of a weight matrix, any storage format
struct PanelSource {
    WeightFormat        format = WeightFormat::Empty;
    const std::uint8_t* data   = nullptr;   // first row, or first byte of the panel for packed formats
    std::size_t         row_bytes = 0;
    std::size_t         rows   = 0;
    std::size_t         cols   = 0;
    std::size_t         bytes  = 0;         // of these columns in a row, which can hold more of them; 0 = row_bytes

    // What to prefetch while columns [k, k + n) of a row are read, relative to its start: the following ones, or after the last ones
    // the first of the next `lanes` rows
    struct Ahead { std::size_t at, bytes; };
    Ahead ahead(std::size_t k, std::size_t n, std::size_t lanes) const noexcept {
        const std::size_t all = bytes != 0 ? bytes : row_bytes;
        return {k + n < cols ? all * (k + n) / cols : lanes * row_bytes, all * n / cols};
    }
};

// Attention for a few queries, tokens as rows. `padded` row lengths are multiples of 32; float rows are 64-byte aligned.
struct RowAttention {
    // bf16 rows -> float rows in a private order (even and odd values apart) that q, k, v and acc share
    void (*split)(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded, float* dst);
    void (*scores)(const float* q, const float* k, std::size_t n, std::size_t padded, float* s);               // s[t] = q * k[t]; n % 8 == 0
    // acc[h] += sum over t of p[h][t] * v[t]
    void (*add)(const float* p, std::size_t ldp, std::size_t heads, const float* v, std::size_t n, std::size_t padded, float* acc);
    // The same for one head from bf16 rows, `cols` a multiple of 32
    void (*scores_bf16)(const float* q, const std::uint16_t* k, std::size_t n, std::size_t cols, float* s);
    void (*add_bf16)(const float* p, const std::uint16_t* v, std::size_t n, std::size_t cols, float* acc);
    void (*widen)(const std::uint16_t* src, std::size_t n, float* dst);                    // plain bf16 -> float
    void (*join)(const float* acc, float factor, std::size_t cols, std::uint16_t* out);    // acc * factor -> bf16 in normal order
};

struct TileKernel {
    const char* name;
    PanelType   panel;
    std::size_t mr, nr;
    std::size_t kc;                         // K values per pass: A strip + B panels of one pass fit in L1

    std::size_t min_rows_dense;             // fewest rows that beat the row kernels on F16 and BF16_VNNI2

    std::size_t (*strip_bytes)(std::size_t padded_k);
    // One strip: m <= mr rows of bf16 activations, zero-padded to `padded_k` columns
    void (*pack_strip)(const std::uint16_t* a, std::size_t lda, std::size_t m, std::size_t k, std::size_t padded_k, void* dst);
    // `strip` and the panels start at the same K offset (a multiple of kKUnit). ldc in floats.
    void (*run)(float* c, std::size_t ldc, const void* strip, std::size_t m, const void* b0, const void* b1,
                std::size_t k, bool accumulate);
    // Weight rows -> one 16-lane panel with `padded_k` columns; false = format not handled here
    bool (*decode_panel)(const PanelSource& src, std::size_t padded_k, void* dst);
    // Same from plain floats [16][padded_k]: the path for formats without a vector decoder
    void (*pack_panel)(const float* rows16, std::size_t padded_k, void* dst);

    // Attention. Rows t..t+16 of a [T][cols] bf16 matrix become columns t.. of the panels holding its transpose, one
    // panel per 16 of `cols` (zero-padded to `padded_cols`) at `panel_stride` bytes; missing rows are zero.
    void (*pack_columns)(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded_cols, std::size_t panel_stride, void* dst);
    // p[i] = bf16(exp(s[i] * scale - max)); returns the sum of the rounded values
    float (*probabilities)(const float* s, std::size_t n, float scale, std::uint16_t* p);
    const RowAttention* few_queries;

    // For quantized weights, when integer arithmetic is faster than decoding them to this kernel's type
    const struct Int8PanelKernel* int8 = nullptr;

    std::size_t panel_bytes(std::size_t k) const noexcept { return k * kPanelLanes * (panel == PanelType::F32 ? 4 : 2); }
};

// 32 activations quantized to signed bytes in [-127, 127]
struct alignas(64) ActBlockQ8 {
    float d        = 0.0f;
    float d_sum8   = 0.0f; // d * 8   * sum(qs) -> exact Q4_0 zero-point correction
    float d_sum128 = 0.0f; // d * 128 * sum(qs) -> exact Q8_0 / Q8_VNNI4 (qs+128) correction
    std::int8_t  qs[32]{};
    std::int32_t sum8   = 0; // 8   * sum(qs) -> integer cancellation for symmetric Q4_VNNI4
    std::int32_t sum128 = 0; // 128 * sum(qs) -> integer cancellation for Q8_VNNI4
    float d_half[2]{};       // d * sum of the first and last 16 qs; only Int8Rows (tile_linear.hpp) fills it
};

// c[M x 16] = activations * the 8-wide packed panels b0 and b1, or c[M x 8] when b1 is null. `a` holds nb blocks per row.
// The bits of a row do not depend on M. nullptr = weights this kernel does not handle.
struct Int8PanelKernel {
    using Run = void (*)(const ActBlockQ8* a, std::size_t M, const std::uint8_t* b0, const std::uint8_t* b1, std::size_t nb, float* c, std::size_t ldc);
    const char* name;
    Run q8, q4;   // Q8_VNNI4, Q4_VNNI4

    // Other formats: up to 16 weight rows decoded into two panels, back to back, for run_decoded(). decoded_bytes is
    // the size of one panel, 0 = format not handled. c has 16 columns even when fewer rows were decoded.
    std::size_t (*decoded_bytes)(WeightFormat f, std::size_t cols);
    void (*decode_pair)(const PanelSource& src, std::uint8_t* dst);
    void (*run_decoded)(WeightFormat f, const ActBlockQ8* a, std::size_t M, const std::uint8_t* b0, const std::uint8_t* b1, std::size_t nb, float* c, std::size_t ldc);
};

// Kernels this CPU can run, fastest first
std::span<const TileKernel* const> available_kernels();

// The kernel to use (nullptr = none for this CPU). DREX_TILE_KERNEL=<name> forces one, "off" disables them.
const TileKernel* active_kernel();
// Tests and tuning: select by name; "" returns to the default choice. False = not available.
bool select_kernel(std::string_view name);

// The kernel for 8-wide packed integer panels, or nullptr (none for this CPU, or tile kernels switched off)
const Int8PanelKernel* int8_panel_kernel();

// Per-ISA providers (nullptr when the CPU, the OS or the compiler does not support them)
const TileKernel* amx_bf16_kernel();
const TileKernel* avx512_kernel();
const TileKernel* avx2_kernel();
const Int8PanelKernel* avx512_vnni_int8_kernel();
const Int8PanelKernel* avx_vnni_int8_kernel();
const Int8PanelKernel* avx2_int8_kernel();

// CPUID and OS support, whatever this binary was compiled for
bool cpu_has_avx2();      // with FMA and F16C
bool cpu_has_avx_vnni();
bool cpu_has_avx512_vnni();

// Value in the thread's tile configuration register (0 = released). Every user of AMX tiles must go through it.
extern thread_local std::uint64_t tls_amx_config_key;

// Gives the tile registers back. A worker that waits for its next task with live tiles slows AMX on every
// thread that shares the hardware (measured: 2.7x), so each range of work ends with this.
void release_amx_tiles() noexcept;

struct AmxRelease {
    AmxRelease() = default;
    AmxRelease(const AmxRelease&) = delete;
    AmxRelease& operator=(const AmxRelease&) = delete;
    ~AmxRelease() { if (tls_amx_config_key != 0) release_amx_tiles(); }
};

} // namespace drex::tile

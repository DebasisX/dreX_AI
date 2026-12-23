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
};

struct TileKernel {
    const char* name;
    PanelType   panel;
    std::size_t mr, nr;
    std::size_t kc;                         // K values per pass: A strip + B panels of one pass fit in L1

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

    std::size_t panel_bytes(std::size_t k) const noexcept { return k * kPanelLanes * (panel == PanelType::F32 ? 4 : 2); }
};

// Kernels this CPU can run, fastest first
std::span<const TileKernel* const> available_kernels();

// The kernel to use (nullptr = none for this CPU). DREX_TILE_KERNEL=<name> forces one, "off" disables them.
const TileKernel* active_kernel();
// Tests and tuning: select by name; "" returns to the default choice. False = not available.
bool select_kernel(std::string_view name);

// Per-ISA providers (nullptr when the CPU, the OS or the compiler does not support them)
const TileKernel* amx_bf16_kernel();
const TileKernel* avx512_kernel();
const TileKernel* avx2_kernel();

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

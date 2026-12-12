#pragma once

#include "drex/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#  include <intrin.h>
#elif defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
#  include <immintrin.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

namespace drex::amx {

// ============================================================================
// Intel AMX (Advanced Matrix Extensions) Support: TMUL BF16 & INT8
//
// Each AMX tile is up to 16 rows x 64 bytes (16x32 BF16 elements, or 16x64 INT8).
// Computing C[16x16 FP32] += A[16x32 BF16] * B_vnni[16x32 BF16]^T takes ONE
// `_tile_dpbf16ps` instruction (512 FMAs / cycle on Sapphire/Emerald/Granite Rapids!).
//
// Runtime OS permission: Linux requires `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)`;
// Windows checks `GetEnabledXStateFeatures()` mask bit 18 (`XSTATE_MASK_AMX_TILEDATA`).
// ============================================================================

struct alignas(64) TileConfig {
    std::uint8_t  palette_id = 1;
    std::uint8_t  start_row  = 0;
    std::uint8_t  reserved[14]{};
    std::uint16_t colsb[16]{};
    std::uint8_t  rows[16]{};
};

inline bool os_amx_available() noexcept {
#if defined(__AMX_TILE__) && (defined(__AMX_BF16__) || defined(__AMX_INT8__))
    static const bool enabled = []() -> bool {
#  if defined(__linux__) && defined(__x86_64__)
        constexpr int kArchReqXcompPerm = 0x1023;
        constexpr unsigned long kXfeatureXtileData = 18;
        if (syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtileData) == 0) {
            return true;
        }
        return false;
#  elif defined(_WIN32) && defined(_M_X64)
        // Check Windows XState mask bits 17 (XTILECFG) and 18 (XTILEDATA)
        std::uint64_t mask = GetEnabledXStateFeatures();
        return (mask & (1ULL << 18)) != 0;
#  else
        return false;
#  endif
    }();
    return enabled;
#else
    return false;
#endif
}

inline void ensure_thread_amx_tile_cfg(std::uint8_t rows_a, std::uint16_t colsb_a,
                                       std::uint16_t colsb_c) noexcept {
#if defined(__AMX_TILE__)
    static thread_local bool configured = false;
    static thread_local std::uint8_t  last_ra = 0;
    static thread_local std::uint16_t last_ca = 0;
    if (configured && last_ra == rows_a && last_ca == colsb_a) return;
    TileConfig cfg{};
    cfg.palette_id = 1;
    // Tile 0: C accumulator (FP32)
    cfg.rows[0] = rows_a;
    cfg.colsb[0] = colsb_c;
    // Tile 1: A panel (BF16 or INT8)
    cfg.rows[1] = rows_a;
    cfg.colsb[1] = colsb_a;
    // Tile 2: B panel (VNNI packed pairs)
    cfg.rows[2] = static_cast<std::uint8_t>(colsb_a / 4);
    cfg.colsb[2] = colsb_c;
    _tile_loadconfig(&cfg);
    configured = true;
    last_ra = rows_a;
    last_ca = colsb_a;
#else
    (void)rows_a; (void)colsb_a; (void)colsb_c;
#endif
}

// Compute C[M x N] FP32 += A[M x K] BF16 * B_vnni[K/2 x 2*N]^T for M<=16, N<=16, K multiple of 32.
// B_vnni packs adjacent k pairs [w(n, 2k), w(n, 2k+1)] for n=0..15 contiguously (64B per 2-K row).
inline bool gemm_bf16_16x16_tile(
    float* __restrict C, std::size_t ldc,
    const bf16* __restrict A, std::size_t lda,
    const bf16* __restrict B_vnni,
    std::size_t M, std::size_t N, std::size_t K,
    bool accumulate) noexcept
{
#if defined(__AMX_TILE__) && defined(__AMX_BF16__)
    if (!os_amx_available() || M == 0 || N == 0 || M > 16 || N > 16 || (K % 32) != 0) {
        return false;
    }
    ensure_thread_amx_tile_cfg(static_cast<std::uint8_t>(M), 64, static_cast<std::uint16_t>(N * 4));
    if (accumulate) {
        _tile_loadd(0, C, static_cast<int>(ldc * sizeof(float)));
    } else {
        _tile_zero(0);
    }
    for (std::size_t k = 0; k < K; k += 32) {
        _tile_loadd(1, A + k, static_cast<int>(lda * sizeof(bf16)));
        _tile_loadd(2, B_vnni + (k / 2) * (N * 2), static_cast<int>(N * 4));
        _tile_dpbf16ps(0, 1, 2);
    }
    _tile_stored(0, C, static_cast<int>(ldc * sizeof(float)));
    return true;
#else
    (void)C; (void)ldc; (void)A; (void)lda; (void)B_vnni; (void)M; (void)N; (void)K; (void)accumulate;
    return false;
#endif
}

// Compute C[M x N] INT32 += A_s8[M x K] * B_vnni4_u8[K/4 x 4*N] for M<=16, N<=16, K multiple of 64.
// Uses signed*unsigned TMUL (`_tile_dpbsud(dst, A_s8, B_u8)`): 1024 INT8 MACs per cycle!
inline bool gemm_s8u8_16x16_tile(
    std::int32_t* __restrict C, std::size_t ldc,
    const std::int8_t* __restrict A_s8, std::size_t lda,
    const std::uint8_t* __restrict B_vnni4_u8,
    std::size_t M, std::size_t N, std::size_t K,
    bool accumulate) noexcept
{
#if defined(__AMX_TILE__) && defined(__AMX_INT8__)
    if (!os_amx_available() || M == 0 || N == 0 || M > 16 || N > 16 || (K % 64) != 0) {
        return false;
    }
    ensure_thread_amx_tile_cfg(static_cast<std::uint8_t>(M), 64, static_cast<std::uint16_t>(N * 4));
    if (accumulate) {
        _tile_loadd(0, C, static_cast<int>(ldc * sizeof(std::int32_t)));
    } else {
        _tile_zero(0);
    }
    for (std::size_t k = 0; k < K; k += 64) {
        _tile_loadd(1, A_s8 + k, static_cast<int>(lda));
        _tile_loadd(2, B_vnni4_u8 + (k / 4) * (N * 4), static_cast<int>(N * 4));
        _tile_dpbsud(0, 1, 2);
    }
    _tile_stored(0, C, static_cast<int>(ldc * sizeof(std::int32_t)));
    return true;
#else
    (void)C; (void)ldc; (void)A_s8; (void)lda; (void)B_vnni4_u8; (void)M; (void)N; (void)K; (void)accumulate;
    return false;
#endif
}

} // namespace drex::amx

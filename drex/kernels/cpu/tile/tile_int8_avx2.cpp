// AVX2 kernel for 4-bit weights on CPUs without VNNI: 6 rows x 16 outputs
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>

#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("avx2,fma,f16c")
#endif

namespace drex::tile {
namespace {

// 16-bit totals: a pair of products is at most 2 * 15 * 127, and one block adds 8 of them (30480). Larger weights
// would overflow, so they have no kernel here.
struct Dot {
    static constexpr unsigned kMaxWeight = 15;
    static __m256i add(__m256i acc, __m256i w, __m256i a) { return _mm256_add_epi16(acc, _mm256_maddubs_epi16(w, a)); }
    static __m256i sum(__m256i acc) { return _mm256_madd_epi16(acc, _mm256_set1_epi16(1)); }
};
#include "drex/kernels/cpu/tile/int8_panels.inc"
#include "drex/kernels/cpu/tile/compact_avx2.inc"

constexpr Int8PanelKernel kKernel{"avx2_int4_6x16", nullptr, run_panels<Kind::Q4>, decoded_bytes, decode_pair, run_decoded};
constexpr CompactKernel kCompact{"avx2", 8, run_compact<WeightFormat::Q4_K_PANELS>, nullptr, nullptr, nullptr, run_plain<false>,
    kRows, kRows, run_compact_strips<WeightFormat::Q4_K_PANELS>, nullptr, nullptr, nullptr, run_plain_strips<false>};

} // namespace
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif

namespace drex::tile {
const Int8PanelKernel* avx2_int8_kernel() { return cpu_has_avx2() ? &kKernel : nullptr; }
const CompactKernel* avx2_compact_kernel() { return cpu_has_avx2() ? &kCompact : nullptr; }
} // namespace drex::tile
#else
namespace drex::tile { const Int8PanelKernel* avx2_int8_kernel() { return nullptr; } const CompactKernel* avx2_compact_kernel() { return nullptr; } }
#endif

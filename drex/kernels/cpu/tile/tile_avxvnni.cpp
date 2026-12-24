// AVX-VNNI kernel for 8-bit to 4-bit weights: 6 rows x 16 outputs
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>

#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("avx2,fma,f16c,avxvnni")
#endif

namespace drex::tile {
namespace {

struct Dot {
    static constexpr unsigned kMaxWeight = 255;
    static __m256i add(__m256i acc, __m256i w, __m256i a) { return _mm256_dpbusd_avx_epi32(acc, w, a); }
    static __m256i sum(__m256i acc) { return acc; }
};
#include "drex/kernels/cpu/tile/int8_panels.inc"

constexpr Int8PanelKernel kKernel{"avxvnni_int8_6x16", run_panels<Kind::Q8>, run_panels<Kind::Q4>, decoded_bytes, decode_pair, run_decoded};

} // namespace
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif

namespace drex::tile {
const Int8PanelKernel* avx_vnni_int8_kernel() { return cpu_has_avx_vnni() ? &kKernel : nullptr; }
} // namespace drex::tile
#else
namespace drex::tile { const Int8PanelKernel* avx_vnni_int8_kernel() { return nullptr; } }
#endif

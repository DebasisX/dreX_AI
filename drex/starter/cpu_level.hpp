#pragma once

// Which build of the engine this CPU can run. Only the starters use this: they are compiled for any x86-64 CPU, so nothing here
// may need more than that. The engine itself describes the CPU in much more detail (drex/profiler/hw_profile.hpp).

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <cpuid.h>
#endif
#if defined(__linux__)
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

namespace drex::starter {

struct CpuBits {
    std::uint32_t c1 = 0, b7 = 0, c7 = 0, d7 = 0, a71 = 0, cx = 0; // CPUID 1.ecx, 7.0.ebx/ecx/edx, 7.1.eax, 80000001h.ecx
    std::uint64_t xcr0 = 0;                                        // registers the operating system saves
    bool amx_allowed = false;                                      // the operating system lets this process use tiles
};

inline void cpuid(std::uint32_t leaf, std::uint32_t sub, std::uint32_t r[4]) noexcept {
#if defined(_MSC_VER)
    int v[4];
    __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) r[i] = static_cast<std::uint32_t>(v[i]);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

inline CpuBits read_cpu() noexcept {
    CpuBits b;
    std::uint32_t r[4];
    cpuid(0, 0, r);
    const std::uint32_t highest = r[0];
    cpuid(1, 0, r);
    b.c1 = r[2];
    if (highest >= 7) {
        cpuid(7, 0, r);
        const std::uint32_t subleaves = r[0];
        b.b7 = r[1]; b.c7 = r[2]; b.d7 = r[3];
        if (subleaves >= 1) { cpuid(7, 1, r); b.a71 = r[0]; }
    }
    cpuid(0x80000000u, 0, r);
    if (r[0] >= 0x80000001u) { cpuid(0x80000001u, 0, r); b.cx = r[2]; }
    if (b.c1 & (1u << 27)) { // OSXSAVE
#if defined(_MSC_VER)
        b.xcr0 = _xgetbv(0);
#else
        std::uint32_t lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        b.xcr0 = (std::uint64_t{hi} << 32) | lo;
#endif
    }
#if defined(__linux__)
    // Linux gives out the tile registers on request (ARCH_REQ_XCOMP_PERM, XTILEDATA)
    b.amx_allowed = (b.d7 & (1u << 24)) != 0 && syscall(SYS_arch_prctl, 0x1023, 18) == 0;
#else
    b.amx_allowed = true; // Windows enables them on first use
#endif
    return b;
}

// Best first. The names are those of the engine files (drex_engine-<name>) and of cmake/DrexLevels.cmake.
inline constexpr const char* kLevels[] = {"amx", "avx512_bf16", "avx512_vnni", "avx512", "avx2_vnni", "avx2"};
inline constexpr std::size_t kLevelCount = sizeof(kLevels) / sizeof(kLevels[0]);

inline bool runs(const CpuBits& b, const char* level) noexcept {
    const auto all = [](std::uint64_t have, std::uint64_t need) { return (have & need) == need; };
    const auto bit = [](unsigned n) { return std::uint64_t{1} << n; };
    const auto is = [level](const char* name) { return std::strcmp(level, name) == 0; };
    // x86-64-v3: SSE4.2, FMA, MOVBE, POPCNT, OSXSAVE, AVX, F16C; BMI1, AVX2, BMI2; LZCNT
    const bool avx2 = all(b.c1, bit(20) | bit(12) | bit(22) | bit(23) | bit(27) | bit(28) | bit(29)) &&
                      all(b.b7, bit(3) | bit(5) | bit(8)) && all(b.cx, bit(5)) && all(b.xcr0, 0x6);
    // x86-64-v4: AVX-512 F, DQ, CD, BW, VL
    const bool avx512 = avx2 && all(b.b7, bit(16) | bit(17) | bit(28) | bit(30) | bit(31)) && all(b.xcr0, 0xE6);
    const bool vnni = avx512 && all(b.c7, bit(11)), bf16 = vnni && all(b.a71, bit(5));
    if (is("avx2"))        return avx2;
    if (is("avx2_vnni"))   return avx2 && all(b.a71, bit(4));
    if (is("avx512"))      return avx512;
    if (is("avx512_vnni")) return vnni;
    if (is("avx512_bf16")) return bf16;
    if (is("amx"))         return bf16 && all(b.d7, bit(22) | bit(24) | bit(25)) && all(b.xcr0, bit(17) | bit(18)) && b.amx_allowed;
    return false;
}

} // namespace drex::starter

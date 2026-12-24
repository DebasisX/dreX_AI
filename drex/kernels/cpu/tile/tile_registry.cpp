#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#  if defined(__GNUC__)
#    include <cpuid.h>
#  else
#    include <intrin.h>
#  endif
#endif

namespace drex::tile {

thread_local std::uint64_t tls_amx_config_key = 0;

namespace {

struct Registry {
    std::array<TileKernel, 3> mixed{};
    std::array<const TileKernel*, 6> kernels{};
    std::size_t count = 0;
    std::atomic<const TileKernel*> active{nullptr};
    const TileKernel* preferred = nullptr;

    Registry() {
        const auto add = [this](const TileKernel* k) { if (k != nullptr) kernels[count++] = k; };
        const auto add_mixed = [&](std::size_t i, const char* name, const TileKernel* base, const Int8PanelKernel* int8) { // integers for quantized weights
            if (base == nullptr || int8 == nullptr) return;
            mixed[i] = *base;
            mixed[i].name = name;
            mixed[i].int8 = int8;
            add(&mixed[i]);
        };
        add(amx_bf16_kernel());
        add_mixed(0, "avx512_vnni", avx512_kernel(), avx512_vnni_int8_kernel());
        add(avx512_kernel());
        add_mixed(1, "avx2_avx_vnni", avx2_kernel(), avx_vnni_int8_kernel());
        add_mixed(2, "avx2_int4", avx2_kernel(), avx2_int8_kernel());
        add(avx2_kernel());
        preferred = count > 0 ? kernels[0] : nullptr;
        if (const char* e = std::getenv("DREX_TILE_KERNEL"); e != nullptr && *e != '\0') {
            if (std::strcmp(e, "off") == 0) preferred = nullptr;
            else for (std::size_t i = 0; i < count; ++i) if (std::strcmp(kernels[i]->name, e) == 0) preferred = kernels[i];
        }
        active = preferred;
    }
};
Registry& registry() {
    static Registry r;
    return r;
}

#if defined(__x86_64__) || defined(_M_X64)
std::array<unsigned, 4> cpuid(unsigned leaf, unsigned sub) {
    std::array<unsigned, 4> r{};
#  if defined(__GNUC__)
    if (__get_cpuid_count(leaf, sub, &r[0], &r[1], &r[2], &r[3]) == 0) r = {};
#  else
    int v[4] = {};
    __cpuid(v, 0);
    if (static_cast<unsigned>(v[0]) >= leaf) __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
    else v[0] = v[1] = v[2] = v[3] = 0;
    for (int i = 0; i < 4; ++i) r[static_cast<std::size_t>(i)] = static_cast<unsigned>(v[i]);
#  endif
    return r;
}
bool os_saves_ymm() {
#  if defined(__GNUC__)
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
#  else
    const unsigned long long lo = _xgetbv(0);
#  endif
    return (lo & 6) == 6;
}
#endif

} // namespace

bool cpu_has_avx2() {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool ok = [] {
        const unsigned c = cpuid(1, 0)[2], need = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29); // FMA, OSXSAVE, AVX, F16C
        return (c & need) == need && os_saves_ymm() && (cpuid(7, 0)[1] & (1u << 5)) != 0;
    }();
    return ok;
#else
    return false;
#endif
}
bool cpu_has_avx_vnni() {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool ok = cpu_has_avx2() && (cpuid(7, 1)[0] & (1u << 4)) != 0;
    return ok;
#else
    return false;
#endif
}

bool cpu_has_avx512_vnni() { // the operating system's support for the registers is part of avx512_kernel()
#if defined(__x86_64__) || defined(_M_X64)
    static const bool ok = avx512_kernel() != nullptr && (cpuid(7, 0)[2] & (1u << 11)) != 0;
    return ok;
#else
    return false;
#endif
}

std::span<const TileKernel* const> available_kernels() { return {registry().kernels.data(), registry().count}; }
const Int8PanelKernel* int8_panel_kernel() {
    // CPUs with AVX-512 but no AVX-VNNI have better 512-bit VNNI kernels in pack_b.hpp than the plain AVX2 one
    static const Int8PanelKernel* const best = avx_vnni_int8_kernel() != nullptr ? avx_vnni_int8_kernel()
                                             : avx512_kernel() == nullptr ? avx2_int8_kernel() : nullptr;
    const TileKernel* k = active_kernel();
    return k == nullptr ? nullptr : k->int8 != nullptr && k->int8->q4 != nullptr ? k->int8 : best;
}
const TileKernel* active_kernel() { return registry().active.load(std::memory_order_relaxed); }

bool select_kernel(std::string_view name) {
    Registry& r = registry();
    if (name.empty()) { r.active = r.preferred; return true; }
    if (name == "off") { r.active = nullptr; return true; }
    for (std::size_t i = 0; i < r.count; ++i)
        if (name == r.kernels[i]->name) { r.active = r.kernels[i]; return true; }
    return false;
}

} // namespace drex::tile

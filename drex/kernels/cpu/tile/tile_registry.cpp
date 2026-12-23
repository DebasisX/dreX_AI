#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace drex::tile {

thread_local std::uint64_t tls_amx_config_key = 0;

namespace {

struct Registry {
    std::array<const TileKernel*, 3> kernels{};
    std::size_t count = 0;
    std::atomic<const TileKernel*> active{nullptr};
    const TileKernel* preferred = nullptr;

    Registry() {
        for (const TileKernel* k : {amx_bf16_kernel(), avx512_kernel(), avx2_kernel()})
            if (k != nullptr) kernels[count++] = k;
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

} // namespace

std::span<const TileKernel* const> available_kernels() { return {registry().kernels.data(), registry().count}; }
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

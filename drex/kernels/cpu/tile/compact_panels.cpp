#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstdlib>
#include <cstring>
#include <string_view>

namespace drex::tile {
namespace {

struct Gguf { std::size_t bytes, low, high; }; // one block of 256 values: size, offset of the nibbles and of the high bits
constexpr Gguf gguf_block(WeightFormat f) {
    return f == WeightFormat::GGUF_Q4_K ? Gguf{144, 16, 0} : f == WeightFormat::GGUF_Q5_K ? Gguf{176, 48, 16} : Gguf{210, 0, 128};
}

// The 32 values of group g as plain bytes
void read_group(WeightFormat f, const std::uint8_t* b, std::size_t g, std::uint8_t q[32]) {
    const Gguf k = gguf_block(f);
    if (f == WeightFormat::GGUF_Q6_K) { // 128 values: 64 bytes of nibbles (values 0-63 low, 64-127 high) and 32 bytes with 4 x 2 bits
        const std::size_t half = g / 4, part = g % 4;
        const std::uint8_t* lo = b + 64 * half + 32 * (part % 2);
        const std::uint8_t* hi = b + k.high + 32 * half;
        for (std::size_t i = 0; i < 32; ++i)
            q[i] = static_cast<std::uint8_t>(((part < 2 ? lo[i] : lo[i] >> 4) & 15) | (((hi[i] >> (2 * part)) & 3) << 4));
        return;
    }
    const std::uint8_t* lo = b + k.low + 32 * (g / 2);
    for (std::size_t i = 0; i < 32; ++i) {
        q[i] = (g % 2 == 0 ? lo[i] : lo[i] >> 4) & 15;
        if (f == WeightFormat::GGUF_Q5_K) q[i] = static_cast<std::uint8_t>(q[i] | (((b[k.high + i] >> g) & 1) << 4));
    }
}
void write_group(WeightFormat f, std::uint8_t* b, std::size_t g, const std::uint8_t q[32]) { // into zeroed bytes
    const Gguf k = gguf_block(f);
    if (f == WeightFormat::GGUF_Q6_K) {
        const std::size_t half = g / 4, part = g % 4;
        std::uint8_t* lo = b + 64 * half + 32 * (part % 2);
        std::uint8_t* hi = b + k.high + 32 * half;
        for (std::size_t i = 0; i < 32; ++i) {
            lo[i] = static_cast<std::uint8_t>(lo[i] | ((q[i] & 15) << (part < 2 ? 0 : 4)));
            hi[i] = static_cast<std::uint8_t>(hi[i] | ((q[i] >> 4) << (2 * part)));
        }
        return;
    }
    std::uint8_t* lo = b + k.low + 32 * (g / 2);
    for (std::size_t i = 0; i < 32; ++i) {
        lo[i] = static_cast<std::uint8_t>(lo[i] | ((q[i] & 15) << (g % 2 == 0 ? 0 : 4)));
        if (f == WeightFormat::GGUF_Q5_K) b[k.high + i] = static_cast<std::uint8_t>(b[k.high + i] | ((q[i] >> 4) << g));
    }
}

// Q8_0 and Q4_0. A GGUF block is d and then the 32 values in order, or 16 bytes with values 0-15 low and 16-31 high.
constexpr bool plain(WeightFormat f) { return f == WeightFormat::GGUF_Q8_0 || f == WeightFormat::GGUF_Q4_0; }

void pack_plain(WeightFormat f, const std::uint8_t* rows, std::size_t row_bytes, std::size_t n, std::size_t cols, std::size_t lanes, std::uint8_t* dst) {
    const std::size_t steps = f == WeightFormat::GGUF_Q8_0 ? 8 : 4, block = 2 + 4 * steps;
    const std::uint32_t flip = f == WeightFormat::GGUF_Q8_0 ? 0x80808080u : 0u;
    for (std::size_t b = 0; b < cols / 32; ++b, dst += 2 * lanes + 4 * steps * lanes)
        for (std::size_t l = 0; l < lanes; ++l) {
            if (l >= n) {
                std::memset(dst + 2 * l, 0, 2);
                for (std::size_t s = 0; s < steps; ++s) std::memset(dst + 2 * lanes + 4 * (s * lanes + l), 0, 4);
                continue;
            }
            const std::uint8_t* src = rows + l * row_bytes + b * block;
            std::memcpy(dst + 2 * l, src, 2);
            for (std::size_t s = 0; s < steps; ++s) {
                std::uint32_t v;
                std::memcpy(&v, src + 2 + 4 * s, 4);
                v ^= flip;
                std::memcpy(dst + 2 * lanes + 4 * (s * lanes + l), &v, 4);
            }
        }
}
void unpack_plain(WeightFormat f, const std::uint8_t* panel, std::size_t l, std::size_t lanes, std::size_t cols, std::uint8_t* row) {
    const std::size_t steps = f == WeightFormat::GGUF_Q8_0 ? 8 : 4;
    const std::uint32_t flip = f == WeightFormat::GGUF_Q8_0 ? 0x80808080u : 0u;
    for (std::size_t b = 0; b < cols / 32; ++b, panel += 2 * lanes + 4 * steps * lanes, row += 2 + 4 * steps) {
        std::memcpy(row, panel + 2 * l, 2);
        for (std::size_t s = 0; s < steps; ++s) {
            std::uint32_t v;
            std::memcpy(&v, panel + 2 * lanes + 4 * (s * lanes + l), 4);
            v ^= flip;
            std::memcpy(row + 2 + 4 * s, &v, 4);
        }
    }
}

} // namespace

void pack_compact_panel(WeightFormat gguf, const std::uint8_t* rows, std::size_t row_bytes, std::size_t n, std::size_t cols, std::size_t lanes, std::uint8_t* dst) {
    if (plain(gguf)) return pack_plain(gguf, rows, row_bytes, n, cols, lanes, dst);
    const CompactBlock c = compact_block(compact_format(gguf), lanes);
    const Gguf k = gguf_block(gguf);
    const bool six = gguf == WeightFormat::GGUF_Q6_K;
    std::memset(dst, 0, cols / 256 * c.bytes);
    for (std::size_t b = 0; b < cols / 256; ++b, dst += c.bytes)
        for (std::size_t l = 0; l < n; ++l) {
            const std::uint8_t* src = rows + l * row_bytes + b * k.bytes;
            if (six) {
                std::memcpy(dst + 2 * l, src + 208, 2);
                for (std::size_t s = 0; s < 16; ++s) dst[c.scales + s * lanes + l] = src[192 + s];
            } else {
                std::memcpy(dst + 2 * l, src, 2);
                std::memcpy(dst + 2 * lanes + 2 * l, src + 2, 2);
                const std::uint8_t* s = src + 4;
                for (std::size_t i = 0; i < 4; ++i) {
                    dst[c.scales + i * lanes + l]       = s[i] & 63;
                    dst[c.mins + i * lanes + l]         = s[i + 4] & 63;
                    dst[c.scales + (i + 4) * lanes + l] = static_cast<std::uint8_t>((s[i + 8] & 15) | ((s[i] >> 6) << 4));
                    dst[c.mins + (i + 4) * lanes + l]   = static_cast<std::uint8_t>((s[i + 8] >> 4) | ((s[i + 4] >> 6) << 4));
                }
            }
            for (std::size_t g = 0; g < 8; ++g) {
                std::uint8_t q[32];
                read_group(gguf, src, g, q);
                std::uint8_t* high = dst + c.groups + g * c.group_bytes;
                std::uint8_t* low  = high + c.low;
                for (std::size_t s = 0; s < 8; ++s)
                    for (std::size_t j = 0; j < 4; ++j) {
                        const std::uint8_t v = q[4 * s + j];
                        std::uint8_t& lo = low[(s % 4) * 4 * lanes + 4 * l + j];
                        lo = static_cast<std::uint8_t>(lo | ((v & 15) << (s < 4 ? 0 : 4)));
                        if (six) {
                            std::uint8_t& hi = high[(s / 4) * 4 * lanes + 4 * l + j];
                            hi = static_cast<std::uint8_t>(hi | ((v >> 4) << (2 * (s % 4))));
                        } else if (gguf == WeightFormat::GGUF_Q5_K) {
                            high[4 * l + j] = static_cast<std::uint8_t>(high[4 * l + j] | ((v >> 4) << s));
                        }
                    }
            }
        }
}

void unpack_compact_row(WeightFormat gguf, const std::uint8_t* panel, std::size_t l, std::size_t lanes, std::size_t cols, std::uint8_t* row) {
    if (plain(gguf)) return unpack_plain(gguf, panel, l, lanes, cols, row);
    const CompactBlock c = compact_block(compact_format(gguf), lanes);
    const Gguf k = gguf_block(gguf);
    const bool six = gguf == WeightFormat::GGUF_Q6_K;
    std::memset(row, 0, cols / 256 * k.bytes);
    for (std::size_t b = 0; b < cols / 256; ++b, panel += c.bytes, row += k.bytes) {
        if (six) {
            std::memcpy(row + 208, panel + 2 * l, 2);
            for (std::size_t s = 0; s < 16; ++s) row[192 + s] = panel[c.scales + s * lanes + l];
        } else {
            std::memcpy(row, panel + 2 * l, 2);
            std::memcpy(row + 2, panel + 2 * lanes + 2 * l, 2);
            for (std::size_t i = 0; i < 4; ++i) {
                const std::uint8_t s0 = panel[c.scales + i * lanes + l], s1 = panel[c.scales + (i + 4) * lanes + l];
                const std::uint8_t m0 = panel[c.mins + i * lanes + l], m1 = panel[c.mins + (i + 4) * lanes + l];
                row[4 + i]  = static_cast<std::uint8_t>(s0 | ((s1 >> 4) << 6));
                row[8 + i]  = static_cast<std::uint8_t>(m0 | ((m1 >> 4) << 6));
                row[12 + i] = static_cast<std::uint8_t>((s1 & 15) | ((m1 & 15) << 4));
            }
        }
        for (std::size_t g = 0; g < 8; ++g) {
            const std::uint8_t* high = panel + c.groups + g * c.group_bytes;
            const std::uint8_t* low  = high + c.low;
            std::uint8_t q[32];
            for (std::size_t s = 0; s < 8; ++s)
                for (std::size_t j = 0; j < 4; ++j) {
                    unsigned v = (low[(s % 4) * 4 * lanes + 4 * l + j] >> (s < 4 ? 0 : 4)) & 15;
                    if (six) v |= ((high[(s / 4) * 4 * lanes + 4 * l + j] >> (2 * (s % 4))) & 3u) << 4;
                    else if (gguf == WeightFormat::GGUF_Q5_K) v |= ((high[4 * l + j] >> s) & 1u) << 4;
                    q[4 * s + j] = static_cast<std::uint8_t>(v);
                }
            write_group(gguf, row, g, q);
        }
    }
}

void pack_act_strip(const ActBlockQ8* a, std::size_t stride, std::size_t n, std::size_t rows, std::size_t nb, std::uint8_t* dst) {
    const std::size_t bytes = ActStrip::block_bytes(rows);
    if (n < rows) std::memset(dst, 0, nb * bytes);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t b = 0; b < nb; ++b) {
            const ActBlockQ8& q = a[r * stride + b];
            std::uint8_t* d = dst + b * bytes;
            const float sum = q.d_sum8 * 0.125f;
            const std::int32_t start4 = -q.sum8, start8 = -q.sum128;
            std::memcpy(d + (ActStrip::kScale * rows + r) * 4, &q.d, 4);
            std::memcpy(d + (ActStrip::kStart4 * rows + r) * 4, &start4, 4);
            std::memcpy(d + (ActStrip::kStart8 * rows + r) * 4, &start8, 4);
            std::memcpy(d + (ActStrip::kScaledSum * rows + r) * 4, &sum, 4);
            std::memcpy(d + (ActStrip::kHalf0 * rows + r) * 4, &q.d_half[0], 4);
            std::memcpy(d + (ActStrip::kHalf1 * rows + r) * 4, &q.d_half[1], 4);
            d += ActStrip::kFields * rows * 4;
            for (std::size_t s = 0; s < 8; ++s) std::memcpy(d + (s * rows + r) * 4, q.qs + 4 * s, 4);
        }
}

const CompactKernel* compact_kernel() {
    // Fixed for the whole run, because packed weights have its lane count. DREX_TILE_KERNEL=avx2_... also limits this choice, so
    // that a measurement for a smaller CPU does not use anything newer.
    static const CompactKernel* const best = [] {
        const char* e = std::getenv("DREX_TILE_KERNEL");
        const std::string_view limit = e != nullptr ? e : "";
        const bool avx2 = limit.starts_with("avx2"), vnni = !avx2 || limit == "avx2_avx_vnni";
        if (!avx2 && avx512_vnni_compact_kernel() != nullptr) return avx512_vnni_compact_kernel();
        return vnni && avx_vnni_compact_kernel() != nullptr ? avx_vnni_compact_kernel() : avx2_compact_kernel();
    }();
    return best;
}

} // namespace drex::tile

#pragma once

#include "drex/common/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace drex::hal::npu {

enum class NpuActMode : std::uint8_t {
    FP16     = 0,
    UFIXED16 = 1,
    FP32     = 2,
};

inline NpuActMode parse_npu_act_mode_env() noexcept {
    const char* env = std::getenv("DREX_QNN_ACT");
    if (!env || env[0] == '\0') return NpuActMode::FP16;
    std::string s(env);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "u16" || s == "ufixed16" || s == "uint16") return NpuActMode::UFIXED16;
    if (s == "fp32" || s == "f32" || s == "float32")     return NpuActMode::FP32;
    return NpuActMode::FP16;
}

inline std::uint16_t f32_to_fp16_bits(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::int32_t  exp  = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    const std::uint32_t rounded = (static_cast<std::uint32_t>(exp) << 10) + ((mant + 0x00001000u) >> 13);
    if (rounded >= 0x7C00u) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    return static_cast<std::uint16_t>(sign | rounded);
}

inline void bf16_to_fp16_row(const bf16* src, std::uint16_t* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = f32_to_fp16_bits(src[i].to_float());
    }
}

inline void fp16_to_bf16_row(const std::uint16_t* src, bf16* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = bf16::from_float(fp16_to_f32(src[i]));
    }
}

inline void bf16_to_ufixed16_row(const bf16* src, std::uint16_t* dst, std::size_t n,
                                 float& out_scale, std::int32_t& out_offset) noexcept {
    if (n == 0) {
        out_scale  = 1.0f;
        out_offset = 0;
        return;
    }
    float min_v = src[0].to_float();
    float max_v = min_v;
    for (std::size_t i = 1; i < n; ++i) {
        const float v = src[i].to_float();
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    if (min_v > 0.0f) min_v = 0.0f;
    if (max_v < 0.0f) max_v = 0.0f;
    const float range = std::max(1e-6f, max_v - min_v);
    out_scale         = range / 65535.0f;
    const double qmin = std::llround(-static_cast<double>(min_v) / static_cast<double>(out_scale));
    out_offset        = static_cast<std::int32_t>(std::clamp<long long>(qmin, 0, 65535));
    const float inv_s = 1.0f / out_scale;
    const float foff  = static_cast<float>(out_offset);
    for (std::size_t i = 0; i < n; ++i) {
        const long long q = std::llround(src[i].to_float() * inv_s + foff);
        dst[i]            = static_cast<std::uint16_t>(std::clamp<long long>(q, 0, 65535));
    }
}

inline void ufixed16_to_bf16_row(const std::uint16_t* src, bf16* dst, std::size_t n,
                                 float scale, std::int32_t offset) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const float val = (static_cast<float>(src[i]) - static_cast<float>(offset)) * scale;
        dst[i]          = bf16::from_float(val);
    }
}

inline void pack_int4_symmetric_weights(const bf16* src, std::size_t rows, std::size_t cols,
                                        std::vector<std::uint8_t>& packed_out, float& out_scale) noexcept {
    const std::size_t total = rows * cols;
    float max_abs = 1e-6f;
    for (std::size_t i = 0; i < total; ++i) {
        max_abs = std::max(max_abs, std::abs(src[i].to_float()));
    }
    out_scale = max_abs / 7.0f;
    const float inv_s = 7.0f / max_abs;
    packed_out.assign((total + 1) / 2, 0u);
    for (std::size_t i = 0; i < total; ++i) {
        int q = static_cast<int>(std::lround(src[i].to_float() * inv_s));
        q = std::clamp(q, -7, 7);
        const std::uint8_t nib = static_cast<std::uint8_t>(q & 0x0F);
        if ((i & 1u) == 0u) packed_out[i >> 1] |= nib;
        else                 packed_out[i >> 1] |= static_cast<std::uint8_t>(nib << 4);
    }
}

inline void unpack_int4_symmetric_weights(const std::uint8_t* packed, std::size_t rows, std::size_t cols,
                                          float scale, bf16* dst) noexcept {
    const std::size_t total = rows * cols;
    for (std::size_t i = 0; i < total; ++i) {
        const std::uint8_t byte = packed[i >> 1];
        const std::uint8_t raw  = (i & 1u) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
        const int signed_v      = (raw & 0x08u) ? (static_cast<int>(raw) - 16) : static_cast<int>(raw);
        dst[i] = bf16::from_float(static_cast<float>(signed_v) * scale);
    }
}

inline std::uint64_t fnv1a_64(const void* data, std::size_t bytes,
                              std::uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct CachedContextMeta {
    std::uint32_t magic   = 0x51585244u; // "DRXQ"
    std::uint32_t version = 1;
    std::uint32_t num_ids = 0;
    std::uint32_t ids[16] = {};
};

class NpuBinaryCache {
public:
    static std::filesystem::path cache_dir() {
        if (const char* env = std::getenv("DREX_NPU_CACHE_DIR"); env && env[0] != '\0') {
            return std::filesystem::path(env);
        }
        std::error_code ec;
        auto base = std::filesystem::temp_directory_path(ec);
        if (ec || base.empty()) base = std::filesystem::current_path(ec);
        return base / "drex_npu_cache";
    }

    static std::string sanitize_tag(std::string_view sv) {
        std::string out;
        out.reserve(sv.size());
        for (char c : sv) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') out.push_back(c);
            else out.push_back('_');
        }
        return out.empty() ? std::string("default") : out;
    }

    static std::string make_key(std::string_view backend_tag, std::string_view arch_tag,
                                std::string_view graph_name, std::uint64_t content_hash) {
        std::ostringstream oss;
        oss << sanitize_tag(backend_tag) << '_'
            << sanitize_tag(arch_tag) << '_'
            << sanitize_tag(graph_name) << '_'
            << std::hex << std::setw(16) << std::setfill('0') << content_hash
            << ".qnnbin";
        return oss.str();
    }

    static bool save(const std::string& key, const CachedContextMeta& meta,
                     const void* bin_data, std::size_t bin_bytes) {
        if (key.empty() || !bin_data || bin_bytes == 0 || meta.magic != 0x51585244u) return false;
        std::error_code ec;
        const auto dir = cache_dir();
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;

        static std::atomic<std::uint64_t> tmp_seq{0};
        const auto final_path = dir / key;
        const auto tmp_path   = dir / (key + ".tmp." + std::to_string(
            tmp_seq.fetch_add(1, std::memory_order_relaxed)));
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&meta), sizeof(CachedContextMeta));
            ofs.write(static_cast<const char*>(bin_data), static_cast<std::streamsize>(bin_bytes));
            ofs.flush();
            if (!ofs.good()) {
                ofs.close();
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(final_path, ec2);
            ec.clear();
            std::filesystem::rename(tmp_path, final_path, ec);
            if (ec) {
                std::filesystem::remove(tmp_path, ec2);
                return false;
            }
        }
        return true;
    }

    static bool load(const std::string& key, CachedContextMeta& out_meta,
                     std::vector<std::uint8_t>& out_bin) {
        if (key.empty()) return false;
        const auto path = cache_dir() / key;
        std::error_code ec;
        const auto file_sz = std::filesystem::file_size(path, ec);
        if (ec || file_sz <= sizeof(CachedContextMeta)) return false;

        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        CachedContextMeta meta{};
        ifs.read(reinterpret_cast<char*>(&meta), sizeof(CachedContextMeta));
        if (!ifs || meta.magic != 0x51585244u || meta.version != 1 || meta.num_ids > 16) return false;

        const std::size_t payload_sz = static_cast<std::size_t>(file_sz - sizeof(CachedContextMeta));
        out_bin.resize(payload_sz);
        ifs.read(reinterpret_cast<char*>(out_bin.data()), static_cast<std::streamsize>(payload_sz));
        if (!ifs || out_bin.empty()) {
            out_bin.clear();
            return false;
        }
        out_meta = meta;
        return true;
    }
};

} // namespace drex::hal::npu

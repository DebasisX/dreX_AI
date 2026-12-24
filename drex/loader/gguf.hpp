#pragma once

#include "drex/common/status.hpp"
#include "drex/common/mmap_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace drex {

// Subset of GGML tensor quantization types used by GGUF checkpoints
// (e.g., chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized GGUF releases)
enum class GgmlType : std::uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    Unknown = 0xFFFFFFFFu,
};

inline std::size_t ggml_block_elements(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:    return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL:  return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ1_S:
        case GgmlType::IQ1_M:
        case GgmlType::IQ4_XS:  return 256;
        default:                return 0;
    }
}

inline std::size_t ggml_block_bytes(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:
        case GgmlType::BF16:    return 2;
        case GgmlType::Q4_0:    return 18;  // fp16 scale (2B) + 16B nibbles (32 weights)
        case GgmlType::Q4_1:    return 20;  // fp16 d (2B) + fp16 m (2B) + 16B nibbles
        case GgmlType::Q5_0:    return 22;  // fp16 d (2B) + 4B qh + 16B qs (32 weights)
        case GgmlType::Q5_1:    return 24;  // fp16 d (2B) + fp16 m (2B) + 4B qh + 16B qs
        case GgmlType::Q8_0:    return 34;  // fp16 scale (2B) + 32 int8 weights
        case GgmlType::Q2_K:    return 84;  // 16B scales + 64B qs + 2B d + 2B dmin
        case GgmlType::Q3_K:    return 110; // 32B hmask + 64B qs + 12B scales + 2B d
        case GgmlType::Q4_K:    return 144; // fp16 d (2B) + fp16 dmin (2B) + 12B scales + 128B qs
        case GgmlType::Q5_K:    return 176; // fp16 d (2B) + fp16 dmin (2B) + 12B scales + 32B qh + 128B qs
        case GgmlType::Q6_K:    return 210; // 128B ql + 64B qh + 16B scales + 2B d
        case GgmlType::IQ2_XS:  return 74;  // fp16 d + 32 x u16 qs + 8B scales
        case GgmlType::IQ2_S:   return 82;  // fp16 d + 32B qs + 32B signs + 8B qh + 8B scales
        case GgmlType::IQ3_S:   return 110; // fp16 d + 64B qs + 8B qh + 32B signs + 4B scales
        case GgmlType::IQ1_S:   return 50;  // fp16 d + 32B qs + 8 x u16 qh
        case GgmlType::IQ1_M:   return 56;  // 32B qs + 16B qh + 8B packed scales (fp16 d spread over 4 u16)
        case GgmlType::IQ2_XXS: return 66;  // 2B d + 64B qs
        case GgmlType::IQ3_XXS: return 98;  // 2B d + 96B qs
        case GgmlType::IQ4_NL:  return 18;  // 2B d + 16B qs (32 weights)
        case GgmlType::IQ4_XS:  return 136; // 2B d + 2B scales_h + 4B scales_l + 128B qs
        default:                return 0;
    }
}

struct GgufTensorView {
    const std::uint8_t* ptr = nullptr;
    std::size_t byte_size   = 0;
    GgmlType type           = GgmlType::Unknown;
    // Stored in row-major PyTorch/Safetensors order [outer .. inner] (reversed from GGUF ne[0..n-1])
    std::vector<std::size_t> shape;

    std::size_t numel() const noexcept {
        if (shape.empty()) return 0;
        std::size_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

// ============================================================================
// Zero-Copy GGUF v2/v3 Memory-Mapped Archive
// Maps quantized single-file models (.gguf) directly from disk with ZERO copies!
// ============================================================================
class GgufArchive {
public:
    GgufArchive() = default;
    GgufArchive(const GgufArchive&) = delete;
    GgufArchive& operator=(const GgufArchive&) = delete;
    GgufArchive(GgufArchive&&) noexcept = default;
    GgufArchive& operator=(GgufArchive&&) noexcept = default;

    static Result<GgufArchive> open(const std::filesystem::path& path, bool prefetch = true) {
        auto mf = MmapFile::open(path, prefetch);
        if (!mf) return std::unexpected(mf.error());

        GgufArchive arch;
        auto st = arch.parse_header(*mf);
        if (!st) return std::unexpected(st.error());
        arch.file_ = std::move(*mf);
        return arch;
    }

    bool contains(const std::string& name) const noexcept { return tensors_.contains(name); }

    Result<GgufTensorView> get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return fail(ErrorCode::InvalidArgument, "GGUF tensor not found: " + name);
        return it->second;
    }

    bool has_u64(const std::string& key) const noexcept { return kv_u64_.contains(key); }
    bool has_f32(const std::string& key) const noexcept { return kv_f32_.contains(key); }
    bool has_str(const std::string& key) const noexcept { return kv_str_.contains(key); }
    bool has_str_array(const std::string& key) const noexcept { return kv_str_arr_.contains(key); }
    bool has_i32_array(const std::string& key) const noexcept { return kv_i32_arr_.contains(key); }
    bool has_f32_array(const std::string& key) const noexcept { return kv_f32_arr_.contains(key); }

    std::size_t get_u64(const std::string& key, std::size_t def = 0) const noexcept {
        auto it = kv_u64_.find(key);
        return it == kv_u64_.end() ? def : static_cast<std::size_t>(it->second);
    }

    float get_f32(const std::string& key, float def = 0.0f) const noexcept {
        auto it = kv_f32_.find(key);
        return it == kv_f32_.end() ? def : it->second;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        auto it = kv_str_.find(key);
        return it == kv_str_.end() ? def : it->second;
    }

    const std::vector<std::string>& get_str_array(const std::string& key) const noexcept {
        static const std::vector<std::string> empty;
        auto it = kv_str_arr_.find(key);
        return it == kv_str_arr_.end() ? empty : it->second;
    }

    const std::vector<float>& get_f32_array(const std::string& key) const noexcept {
        static const std::vector<float> empty;
        auto it = kv_f32_arr_.find(key);
        return it == kv_f32_arr_.end() ? empty : it->second;
    }

    const std::vector<std::int32_t>& get_i32_array(const std::string& key) const noexcept {
        static const std::vector<std::int32_t> empty;
        auto it = kv_i32_arr_.find(key);
        return it == kv_i32_arr_.end() ? empty : it->second;
    }

    const std::unordered_map<std::string, GgufTensorView>& tensors() const noexcept { return tensors_; }
    bool valid() const noexcept { return file_.valid(); }
    bool maps(const std::uint8_t* p, std::size_t bytes) const noexcept { return file_.contains(p, bytes); }

private:
    struct Cursor {
        const std::uint8_t* base = nullptr;
        std::size_t size = 0;
        std::size_t pos  = 0;

        template <typename T>
        bool read(T& out) noexcept {
            if (sizeof(T) > size - pos) return false;
            std::memcpy(&out, base + pos, sizeof(T));
            pos += sizeof(T);
            return true;
        }

        bool read_str(std::string& out) {
            std::uint64_t len = 0;
            if (!read(len) || len > size - pos) return false;
            out.assign(reinterpret_cast<const char*>(base + pos), static_cast<std::size_t>(len));
            pos += static_cast<std::size_t>(len);
            return true;
        }
    };

    static bool skip_gguf_value(Cursor& c, std::uint32_t vtype,
                                std::string* str_out = nullptr,
                                std::uint64_t* u64_out = nullptr,
                                float* f32_out = nullptr,
                                int depth = 0) {
        if (depth > 32) return false;
        switch (vtype) {
            case 0: case 1: case 7: { std::uint8_t v{}; if (!c.read(v)) return false; if (u64_out) *u64_out = v; return true; }
            case 2: case 3:         { std::uint16_t v{}; if (!c.read(v)) return false; if (u64_out) *u64_out = v; return true; }
            case 4: case 5:         { std::uint32_t v{}; if (!c.read(v)) return false; if (u64_out) *u64_out = v; return true; }
            case 6:                 { float v{}; if (!c.read(v)) return false; if (f32_out) *f32_out = v; return true; }
            case 8:                 { std::string s; if (!c.read_str(s)) return false; if (str_out) *str_out = std::move(s); return true; }
            case 9: { // Array (capture first scalar element if numeric/string for per-layer metadata)
                std::uint32_t etype = 0;
                std::uint64_t count = 0;
                if (!c.read(etype) || !c.read(count)) return false;
                if (count > c.size - c.pos) return false;
                for (std::uint64_t i = 0; i < count; ++i) {
                    if (i == 0) {
                        if (!skip_gguf_value(c, etype, str_out, u64_out, f32_out, depth + 1)) return false;
                    } else {
                        if (!skip_gguf_value(c, etype, nullptr, nullptr, nullptr, depth + 1)) return false;
                    }
                }
                return true;
            }
            case 10: case 11: { std::uint64_t v{}; if (!c.read(v)) return false; if (u64_out) *u64_out = v; return true; }
            case 12:          { double v{}; if (!c.read(v)) return false; if (f32_out) *f32_out = static_cast<float>(v); return true; }
            default: return false;
        }
    }

    Status parse_header(const MmapFile& mf) {
        Cursor c{mf.data(), mf.size(), 0};
        char magic[4]{};
        if (!c.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
            return fail(ErrorCode::ParseError, "Invalid GGUF magic");
        }
        std::uint32_t version = 0;
        std::uint64_t n_tensors = 0, n_kv = 0;
        if (!c.read(version) || (version != 2 && version != 3) || !c.read(n_tensors) || !c.read(n_kv)) {
            return fail(ErrorCode::ParseError, "Unsupported or truncated GGUF header");
        }

        std::size_t alignment = 32;
        for (std::uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            std::uint32_t vtype = 0;
            if (!c.read_str(key) || !c.read(vtype)) {
                return fail(ErrorCode::ParseError, "Malformed GGUF KV entry");
            }
            if (vtype == 9 && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                               key == "tokenizer.ggml.token_type" || key == "tokenizer.ggml.scores")) {
                std::uint32_t etype = 0;
                std::uint64_t count = 0;
                if (!c.read(etype) || !c.read(count)) {
                    return fail(ErrorCode::ParseError, "Malformed GGUF array header for: " + key);
                }
                if (etype == 6 && key == "tokenizer.ggml.scores") {
                    if (count > (c.size - c.pos) / sizeof(float)) {
                        return fail(ErrorCode::ParseError, "GGUF f32 array exceeds file bounds: " + key);
                    }
                    auto& vec = kv_f32_arr_[key];
                    vec.resize(static_cast<std::size_t>(count));
                    for (std::uint64_t j = 0; j < count; ++j) {
                        if (!c.read(vec[static_cast<std::size_t>(j)])) {
                            return fail(ErrorCode::ParseError, "Malformed GGUF f32 array item for: " + key);
                        }
                    }
                } else if (etype == 8 && key != "tokenizer.ggml.token_type") {
                    if (count > c.size - c.pos) {
                        return fail(ErrorCode::ParseError, "GGUF string array exceeds file bounds: " + key);
                    }
                    auto& vec = kv_str_arr_[key];
                    vec.reserve(std::min<std::size_t>(static_cast<std::size_t>(count), 524288));
                    for (std::uint64_t j = 0; j < count; ++j) {
                        std::string item;
                        if (!c.read_str(item)) {
                            return fail(ErrorCode::ParseError, "Malformed GGUF string array item for: " + key);
                        }
                        vec.push_back(std::move(item));
                    }
                } else if ((etype == 4 || etype == 5) && key == "tokenizer.ggml.token_type") {
                    if (count > (c.size - c.pos) / sizeof(std::int32_t)) {
                        return fail(ErrorCode::ParseError, "GGUF i32 array exceeds file bounds: " + key);
                    }
                    auto& vec = kv_i32_arr_[key];
                    vec.reserve(std::min<std::size_t>(static_cast<std::size_t>(count), 524288));
                    for (std::uint64_t j = 0; j < count; ++j) {
                        std::int32_t item = 0;
                        if (!c.read(item)) {
                            return fail(ErrorCode::ParseError, "Malformed GGUF i32 array item for: " + key);
                        }
                        vec.push_back(item);
                    }
                } else {
                    for (std::uint64_t j = 0; j < count; ++j) {
                        if (!skip_gguf_value(c, etype)) {
                            return fail(ErrorCode::ParseError, "Malformed GGUF array item for: " + key);
                        }
                    }
                }
                continue;
            }
            std::string sv;
            std::uint64_t uv = 0;
            float fv = 0.0f;
            if (!skip_gguf_value(c, vtype, &sv, &uv, &fv)) {
                return fail(ErrorCode::ParseError, "Malformed GGUF KV value for: " + key);
            }
            if (vtype == 8) kv_str_[key] = std::move(sv);
            else if (vtype == 6 || vtype == 12) kv_f32_[key] = fv;
            else if (vtype == 9) {
                if (!sv.empty()) kv_str_[key] = std::move(sv);
                else if (uv != 0) kv_u64_[key] = uv;
                else if (fv != 0.0f) kv_f32_[key] = fv;
            } else {
                kv_u64_[key] = uv;
                if (key == "general.alignment" && uv > 0) alignment = static_cast<std::size_t>(uv);
            }
        }

        struct RawDesc {
            std::string name;
            std::vector<std::size_t> shape;
            GgmlType type;
            std::uint64_t rel_offset;
        };
        std::vector<RawDesc> descs;
        if (n_tensors > (c.size - c.pos)) {
            return fail(ErrorCode::ParseError, "GGUF tensor count exceeds file bounds");
        }
        descs.reserve(std::min<std::size_t>(static_cast<std::size_t>(n_tensors), 65536));

        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            RawDesc d;
            std::uint32_t n_dims = 0;
            if (!c.read_str(d.name) || !c.read(n_dims) || n_dims > 8) {
                return fail(ErrorCode::ParseError, "Malformed GGUF tensor info");
            }
            std::vector<std::uint64_t> ne(n_dims);
            for (std::uint32_t j = 0; j < n_dims; ++j) {
                if (!c.read(ne[j])) return fail(ErrorCode::ParseError, "Malformed GGUF dims");
            }
            // Reverse ne[] so shape matches row-major [out_features, in_features]
            d.shape.resize(n_dims);
            for (std::uint32_t j = 0; j < n_dims; ++j) {
                d.shape[j] = static_cast<std::size_t>(ne[n_dims - 1 - j]);
            }
            std::uint32_t raw_type = 0;
            if (!c.read(raw_type) || !c.read(d.rel_offset)) {
                return fail(ErrorCode::ParseError, "Malformed GGUF tensor offset");
            }
            d.type = static_cast<GgmlType>(raw_type);
            descs.push_back(std::move(d));
        }

        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > (1u << 20)) {
            return fail(ErrorCode::ParseError, "Invalid GGUF alignment (must be power of 2 <= 1 MiB)");
        }
        if (c.pos > mf.size() || (alignment - 1) > (std::numeric_limits<std::size_t>::max)() - c.pos) {
            return fail(ErrorCode::ParseError, "GGUF header alignment overflow");
        }
        const std::size_t data_start = (c.pos + alignment - 1) & ~(alignment - 1);
        // Vocab-only / metadata-only GGUFs (zero tensors) may end right after the KV section without padding.
        if (data_start > mf.size() && !descs.empty()) {
            return fail(ErrorCode::ParseError, "GGUF data offset exceeds file size");
        }
        for (auto& d : descs) {
            std::size_t numel = 1;
            for (auto s : d.shape) {
                if (s != 0 && numel > (std::numeric_limits<std::size_t>::max)() / s) {
                    return fail(ErrorCode::ParseError, "GGUF tensor element count overflow: " + d.name);
                }
                numel *= s;
            }
            std::size_t blk_elems = ggml_block_elements(d.type);
            std::size_t blk_bytes = ggml_block_bytes(d.type);
            if (blk_elems == 0 || (numel % blk_elems) != 0) {
                return fail(ErrorCode::UnsupportedDtype, "Unsupported GGUF tensor type in: " + d.name);
            }
            const std::size_t n_blocks = numel / blk_elems;
            if (n_blocks > (std::numeric_limits<std::size_t>::max)() / blk_bytes) {
                return fail(ErrorCode::ParseError, "GGUF tensor byte size overflow: " + d.name);
            }
            std::size_t bytes = n_blocks * blk_bytes;
            if (d.rel_offset > mf.size() - data_start) {
                return fail(ErrorCode::ParseError, "GGUF tensor offset out of bounds: " + d.name);
            }
            std::size_t abs_off = data_start + static_cast<std::size_t>(d.rel_offset);
            if (bytes > mf.size() - abs_off) {
                return fail(ErrorCode::ParseError, "GGUF tensor out of file bounds: " + d.name);
            }
            GgufTensorView tv;
            tv.ptr       = mf.data() + abs_off;
            tv.byte_size = bytes;
            tv.type      = d.type;
            tv.shape     = std::move(d.shape);
            tensors_.emplace(std::move(d.name), std::move(tv));
        }
        return {};
    }

    MmapFile file_;
    std::unordered_map<std::string, GgufTensorView> tensors_;
    std::unordered_map<std::string, std::uint64_t>             kv_u64_;
    std::unordered_map<std::string, float>                     kv_f32_;
    std::unordered_map<std::string, std::string>               kv_str_;
    std::unordered_map<std::string, std::vector<std::string>>  kv_str_arr_;
    std::unordered_map<std::string, std::vector<std::int32_t>> kv_i32_arr_;
    std::unordered_map<std::string, std::vector<float>>        kv_f32_arr_;
};

} // namespace drex

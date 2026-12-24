#pragma once

#include "drex/common/status.hpp"
#include "drex/common/types.hpp"
#include "drex/common/json_lite.hpp"
#include "drex/common/mmap_file.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace drex {

enum class DType : std::uint8_t {
    Unknown = 0,
    BF16,
    F32,
    F16,
    F8_E4M3,
    I8,
    U8,
    I32,
    U32,
};

inline float f16_to_f32_scalar(std::uint16_t h) noexcept {
    std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp  = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
        ++exp;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    std::uint32_t u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    return std::bit_cast<float>(u);
}

inline DType parse_dtype(std::string_view s) noexcept {
    if (s == "BF16")    return DType::BF16;
    if (s == "F32")     return DType::F32;
    if (s == "F16")     return DType::F16;
    if (s == "F8_E4M3" || s == "FLOAT8_E4M3FN") return DType::F8_E4M3;
    if (s == "I8")      return DType::I8;
    if (s == "U8")      return DType::U8;
    if (s == "I32")     return DType::I32;
    if (s == "U32")     return DType::U32;
    return DType::Unknown;
}

inline std::size_t dtype_bytes(DType d) noexcept {
    switch (d) {
        case DType::BF16:
        case DType::F16:     return 2;
        case DType::F32:
        case DType::I32:
        case DType::U32:     return 4;
        case DType::F8_E4M3:
        case DType::I8:
        case DType::U8:      return 1;
        default:             return 0;
    }
}

// ============================================================================
// Zero-copy descriptor pointing directly into mmap'd safetensors file memory!
// ============================================================================
struct TensorView {
    const std::uint8_t* ptr = nullptr;
    std::size_t byte_size = 0;
    DType dtype = DType::Unknown;
    std::vector<std::size_t> shape;

    std::size_t numel() const noexcept {
        if (shape.empty()) return 0;
        std::size_t n = 1;
        for (auto d : shape) {
            if (d != 0 && n > (std::numeric_limits<std::size_t>::max)() / d) return 0;
            n *= d;
        }
        return n;
    }

    template <typename T>
    Result<mdspan1d<const T>> as_1d() const {
        if (shape.size() != 1) {
            return fail(ErrorCode::InvalidDimension, "Expected 1D tensor");
        }
        if (shape[0] > (std::numeric_limits<std::size_t>::max)() / sizeof(T) ||
            byte_size != shape[0] * sizeof(T)) {
            return fail(ErrorCode::InvalidDimension, "1D tensor byte size mismatch");
        }
        return mdspan1d<const T>(reinterpret_cast<const T*>(ptr), shape[0]);
    }

    template <typename T>
    Result<mdspan2d<const T>> as_2d() const {
        if (shape.size() != 2) {
            return fail(ErrorCode::InvalidDimension, "Expected 2D tensor");
        }
        if (shape[0] != 0 && shape[1] > (std::numeric_limits<std::size_t>::max)() / shape[0]) {
            return fail(ErrorCode::InvalidDimension, "2D tensor dimension overflow");
        }
        const std::size_t elems = shape[0] * shape[1];
        if (elems > (std::numeric_limits<std::size_t>::max)() / sizeof(T) ||
            byte_size != elems * sizeof(T)) {
            return fail(ErrorCode::InvalidDimension, "2D tensor byte size mismatch");
        }
        return mdspan2d<const T>(reinterpret_cast<const T*>(ptr), shape[0], shape[1]);
    }
};

// ============================================================================
// Zero-Copy Safetensors Archive (single file or sharded directory)
// Keeps MmapFile objects alive; all TensorView pointers alias mmap pages directly.
// ZERO weight copies during load!
// ============================================================================
class SafetensorsArchive {
public:
    SafetensorsArchive() = default;
    SafetensorsArchive(const SafetensorsArchive&) = delete;
    SafetensorsArchive& operator=(const SafetensorsArchive&) = delete;
    SafetensorsArchive(SafetensorsArchive&&) noexcept = default;
    SafetensorsArchive& operator=(SafetensorsArchive&&) noexcept = default;

    static Result<SafetensorsArchive> open(const std::filesystem::path& path, bool prefetch = true) {
        namespace fs = std::filesystem;
        SafetensorsArchive archive;

        std::vector<fs::path> files;
        if (fs::is_regular_file(path)) {
            if (path.extension() != ".safetensors") {
                return fail(ErrorCode::InvalidArgument, "Not a .safetensors file: " + path.string());
            }
            files.push_back(path);
        } else if (fs::is_directory(path)) {
            for (const auto& entry : fs::directory_iterator(path)) {
                if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                    files.push_back(entry.path());
                }
            }
            std::sort(files.begin(), files.end());
            if (files.empty()) {
                return fail(ErrorCode::IoError, "No .safetensors files in directory: " + path.string());
            }
        } else {
            return fail(ErrorCode::IoError, "Path does not exist: " + path.string());
        }

        archive.files_.reserve(files.size());
        for (const auto& file_path : files) {
            auto mapped = MmapFile::open(file_path, prefetch);
            if (!mapped) return std::unexpected(mapped.error());

            auto st = archive.parse_shard(*mapped);
            if (!st) return std::unexpected(st.error());

            archive.files_.push_back(std::move(*mapped));
        }

        return archive;
    }

    bool contains(const std::string& name) const noexcept {
        return tensors_.contains(name);
    }

    Result<TensorView> get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            return fail(ErrorCode::InvalidArgument, "Tensor not found: " + name);
        }
        return it->second;
    }

    // Zero-copy BF16 2D view; falls back to one-time conversion ONLY if stored as F32/F16 on disk
    Result<mdspan2d<const bf16>> get_bf16_2d(const std::string& name) {
        auto tv = get(name);
        if (!tv) return std::unexpected(tv.error());
        if (tv->dtype == DType::BF16) {
            return tv->as_2d<bf16>(); // ZERO COPY!
        }
        if (tv->dtype == DType::F32 && tv->shape.size() == 2) {
            std::size_t n = tv->numel();
            aligned_vector<bf16> conv(n);
            const float* src = reinterpret_cast<const float*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(src[i]);
            const bf16* p = conv.data();
            converted_bf16_.push_back(std::move(conv));
            return mdspan2d<const bf16>(p, tv->shape[0], tv->shape[1]);
        }
        if (tv->dtype == DType::F16 && tv->shape.size() == 2) {
            std::size_t n = tv->numel();
            aligned_vector<bf16> conv(n);
            const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(f16_to_f32_scalar(src[i]));
            const bf16* p = conv.data();
            converted_bf16_.push_back(std::move(conv));
            return mdspan2d<const bf16>(p, tv->shape[0], tv->shape[1]);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported dtype for 2D bf16 tensor: " + name);
    }

    // Zero-copy BF16 2D view; also supports reshaping any rank tensor into [rows, cols] (e.g. 5D ViT conv -> 2D!)
    Result<mdspan2d<const bf16>> get_bf16_2d_reshaped(const std::string& name, std::size_t rows, std::size_t cols) {
        auto tv = get(name);
        if (!tv) return std::unexpected(tv.error());
        if (tv->numel() != rows * cols) {
            return fail(ErrorCode::InvalidDimension, "Reshape numel mismatch for: " + name);
        }
        if (tv->dtype == DType::BF16) {
            return mdspan2d<const bf16>(reinterpret_cast<const bf16*>(tv->ptr), rows, cols);
        }
        if (tv->dtype == DType::F32 || tv->dtype == DType::F16) {
            std::size_t n = tv->numel();
            aligned_vector<bf16> conv(n);
            if (tv->dtype == DType::F32) {
                const float* src = reinterpret_cast<const float*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(src[i]);
            } else {
                const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(f16_to_f32_scalar(src[i]));
            }
            const bf16* p = conv.data();
            converted_bf16_.push_back(std::move(conv));
            return mdspan2d<const bf16>(p, rows, cols);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported dtype for reshaped bf16 tensor: " + name);
    }

    // Zero-copy BF16 3D view (e.g. packed MoE experts [num_experts, out_dim, in_dim])
    Result<mdspan3d<const bf16>> get_bf16_3d(const std::string& name) {
        auto tv = get(name);
        if (!tv) return std::unexpected(tv.error());
        if (tv->shape.size() != 3) {
            return fail(ErrorCode::InvalidDimension, "Expected 3D tensor: " + name);
        }
        if (tv->dtype == DType::BF16) {
            return mdspan3d<const bf16>(reinterpret_cast<const bf16*>(tv->ptr),
                                        tv->shape[0], tv->shape[1], tv->shape[2]);
        }
        if (tv->dtype == DType::F32 || tv->dtype == DType::F16) {
            std::size_t n = tv->numel();
            aligned_vector<bf16> conv(n);
            if (tv->dtype == DType::F32) {
                const float* src = reinterpret_cast<const float*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(src[i]);
            } else {
                const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(f16_to_f32_scalar(src[i]));
            }
            const bf16* p = conv.data();
            converted_bf16_.push_back(std::move(conv));
            return mdspan3d<const bf16>(p, tv->shape[0], tv->shape[1], tv->shape[2]);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported dtype for 3D bf16 tensor: " + name);
    }

    // Zero-copy BF16 1D view
    Result<mdspan1d<const bf16>> get_bf16_1d(const std::string& name) {
        auto tv = get(name);
        if (!tv) return std::unexpected(tv.error());
        if (tv->dtype == DType::BF16) {
            return tv->as_1d<bf16>(); // ZERO COPY!
        }
        if ((tv->dtype == DType::F32 || tv->dtype == DType::F16) && tv->shape.size() == 1) {
            std::size_t n = tv->numel();
            aligned_vector<bf16> conv(n);
            if (tv->dtype == DType::F32) {
                const float* src = reinterpret_cast<const float*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(src[i]);
            } else {
                const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(f16_to_f32_scalar(src[i]));
            }
            const bf16* p = conv.data();
            converted_bf16_.push_back(std::move(conv));
            return mdspan1d<const bf16>(p, tv->shape[0]);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported dtype for 1D bf16 tensor: " + name);
    }

    // Optional FP32 1D view (e.g., biases converted once to fp32 for direct SIMD load, or zero-copy if already F32)
    Result<mdspan1d<const float>> get_f32_1d(const std::string& name) {
        auto tv = get(name);
        if (!tv) return std::unexpected(tv.error());
        if (tv->dtype == DType::F32) {
            return tv->as_1d<float>(); // ZERO COPY!
        }
        if ((tv->dtype == DType::BF16 || tv->dtype == DType::F16) && tv->shape.size() == 1) {
            std::size_t n = tv->numel();
            aligned_vector<float> conv(n);
            if (tv->dtype == DType::BF16) {
                const bf16* src = reinterpret_cast<const bf16*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = src[i].to_float();
            } else {
                const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(tv->ptr);
                for (std::size_t i = 0; i < n; ++i) conv[i] = f16_to_f32_scalar(src[i]);
            }
            const float* p = conv.data();
            converted_f32_.push_back(std::move(conv));
            return mdspan1d<const float>(p, tv->shape[0]);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported dtype for 1D f32 tensor: " + name);
    }

    std::size_t tensor_count() const noexcept { return tensors_.size(); }
    std::size_t total_mapped_bytes() const noexcept {
        std::size_t s = 0;
        for (const auto& f : files_) s += f.size();
        return s;
    }

    bool maps(const std::uint8_t* p, std::size_t bytes) const noexcept {
        for (const MmapFile& f : files_) if (f.contains(p, bytes)) return true;
        return false;
    }

private:
    Status parse_shard(const MmapFile& f) {
        if (f.size() < 8) {
            return fail(ErrorCode::ParseError, "Safetensors file too small");
        }
        std::uint64_t header_len = 0;
        std::memcpy(&header_len, f.data(), sizeof(std::uint64_t));
        if (header_len > f.size() - 8) {
            return fail(ErrorCode::ParseError, "Safetensors header_len exceeds file size");
        }

        const std::size_t hdr_bytes = static_cast<std::size_t>(header_len);
        std::string_view header_json(reinterpret_cast<const char*>(f.data() + 8), hdr_bytes);
        auto parsed = json::parse(header_json);
        if (!parsed) return std::unexpected(parsed.error());
        if (!parsed->is_object()) {
            return fail(ErrorCode::ParseError, "Safetensors header must be a JSON object");
        }

        const std::uint8_t* data_base = f.data() + 8 + hdr_bytes;
        const std::size_t data_size   = f.size() - 8 - hdr_bytes;

        for (const auto& [name, val] : parsed->as_object()) {
            if (name == "__metadata__") continue;
            if (!val.is_object()) continue;

            const auto* dtype_v   = val.get("dtype");
            const auto* shape_v   = val.get("shape");
            const auto* offsets_v = val.get("data_offsets");
            if (!dtype_v || !shape_v || !offsets_v ||
                !dtype_v->is_string() || !shape_v->is_array() || !offsets_v->is_array() ||
                offsets_v->as_array().size() != 2) {
                return fail(ErrorCode::ParseError, "Malformed tensor metadata for: " + name);
            }

            const auto& off_arr = offsets_v->as_array();
            if (!off_arr[0].is_int() || !off_arr[1].is_int() ||
                off_arr[0].as_int(-1) < 0 || off_arr[1].as_int(-1) < 0) {
                return fail(ErrorCode::ParseError, "Negative or non-integer tensor offsets for: " + name);
            }
            std::size_t off_begin = off_arr[0].as_size();
            std::size_t off_end   = off_arr[1].as_size();
            if (off_end < off_begin || off_end > data_size) {
                return fail(ErrorCode::ParseError, "Out-of-bounds tensor offsets for: " + name);
            }

            TensorView tv;
            tv.ptr       = data_base + off_begin;
            tv.byte_size = off_end - off_begin;
            tv.dtype     = parse_dtype(dtype_v->as_string());
            tv.shape.reserve(shape_v->as_array().size());
            std::size_t elems = 1;
            for (const auto& d : shape_v->as_array()) {
                if (!d.is_int() || d.as_int(-1) < 0) {
                    return fail(ErrorCode::ParseError, "Invalid tensor shape dim for: " + name);
                }
                const std::size_t dim = d.as_size();
                if (dim != 0 && elems > (std::numeric_limits<std::size_t>::max)() / dim) {
                    return fail(ErrorCode::InvalidDimension, "Tensor shape overflow for: " + name);
                }
                elems *= dim;
                tv.shape.push_back(dim);
            }
            if (tv.dtype != DType::Unknown) {
                const std::size_t eb = dtype_bytes(tv.dtype);
                if (elems > (std::numeric_limits<std::size_t>::max)() / eb || tv.byte_size != elems * eb) {
                    return fail(ErrorCode::ParseError, "Tensor byte_size/shape mismatch for: " + name);
                }
            }

            tensors_.emplace(name, std::move(tv));
        }

        return {};
    }

    std::vector<MmapFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;
    // Only populated if a tensor on disk had a mismatched dtype (e.g. tiny 1D bias)
    std::vector<aligned_vector<bf16>>  converted_bf16_;
    std::vector<aligned_vector<float>> converted_f32_;
};

} // namespace drex

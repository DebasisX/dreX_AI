#pragma once

#include "drex/core/compiled_config.hpp"
#include "drex/core/gemm.hpp"
#include "drex/core/pack_b.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace drex {

// ============================================================================
// Portable IEEE FP16 -> FP32 & FP8 (E4M3FN) -> FP32 fast bit-exact converters
// ============================================================================
inline float fp16_to_f32(std::uint16_t h) noexcept {
#if (defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__)) && (defined(__x86_64__) || defined(_M_X64))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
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
#endif
}

// Lookup table for all 256 FP8 E4M3FN values -> exact FP32 (fits in 4 cache lines = 1KB L1!)
inline const std::array<float, 256>& fp8_e4m3_lut() noexcept {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            std::uint32_t sign = (b & 0x80) ? 0x80000000u : 0u;
            int exp  = (b >> 3) & 0x0F;
            int mant = b & 0x07;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
            } else if (exp == 15 && mant == 7) {
                val = 0.0f; // E4M3FN NaN -> clamp to 0 for safe FMA
            } else {
                val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
            }
            if (sign) val = -val;
            t[b] = val;
        }
        return t;
    }();
    return lut;
}

enum class WeightFormat : std::uint8_t {
    Empty = 0,
    BF16,        // Zero-copy [N, K] bf16
    BF16_PACKED, // NR-interleaved [ceil(N/NR), K, NR] bf16 (Pack B)
    BF16_VNNI2,  // VNNI-2 interleaved [ceil(N/NR), (K+1)/2, NR, 2] bf16 (AMX / AVX-512 / AVX2)
    F16,         // Zero-copy [N, K] IEEE fp16
    F32,         // Zero-copy [N, K] fp32
    F32_PACKED,  // NR-interleaved [ceil(N/NR), K, NR] fp32 (Pack B)
    FP8_E4M3,    // Zero-copy [N, K] uint8 (E4M3FN) + scale
    INT8_SCALED, // Zero-copy [N, K] int8 + per-row or scalar scale
    GGUF_Q8_0,   // Zero-copy GGUF Q8_0 (34B / 32 elems)
    Q8_VNNI4,    // VNNI-4 packed [ceil(N/NR), K/32, (NR*4 + NR*32)B] Q8 (vpdpbusd broadcast-A)
    GGUF_Q4_0,   // Zero-copy GGUF Q4_0 (18B / 32 elems)
    GGUF_Q5_0,   // Zero-copy GGUF Q5_0 (22B / 32 elems)
    GGUF_Q4_K,   // Zero-copy GGUF Q4_K (144B / 256 elems)
    GGUF_Q5_K,   // Zero-copy GGUF Q5_K (176B / 256 elems)
    GGUF_Q6_K,   // Zero-copy GGUF Q6_K (210B / 256 elems)
};

inline WeightFormat parse_weight_format(const std::string& s) noexcept {
    if (s == "bf16")                   return WeightFormat::BF16;
    if (s == "bf16_vnni2" || s == "bf16_vnni") return WeightFormat::BF16_VNNI2;
    if (s == "f32" || s == "fp32")     return WeightFormat::F32;
    if (s == "f16" || s == "fp16")     return WeightFormat::F16;
    if (s == "q8_0" || s == "q8")      return WeightFormat::GGUF_Q8_0;
    if (s == "q8_vnni4" || s == "q8_vnni" || s == "int8_vnni4" || s == "q8_packed") return WeightFormat::Q8_VNNI4;
    if (s == "q4_0" || s == "q4")      return WeightFormat::GGUF_Q4_0;
    if (s == "bf16_packed")            return WeightFormat::BF16_PACKED;
    if (s == "f32_packed")             return WeightFormat::F32_PACKED;
    return WeightFormat::Empty; // auto
}

inline WeightFormat default_compiled_weight_format() noexcept {
    switch (cfg::kTargetDtype) {
        case cfg::CompiledDtype::BF16:       return WeightFormat::BF16;
        case cfg::CompiledDtype::BF16_VNNI2: return WeightFormat::BF16_VNNI2;
        case cfg::CompiledDtype::F32:        return WeightFormat::F32;
        case cfg::CompiledDtype::F16:        return WeightFormat::F16;
        case cfg::CompiledDtype::Q8_0:       return WeightFormat::GGUF_Q8_0;
        case cfg::CompiledDtype::Q8_VNNI4:   return WeightFormat::Q8_VNNI4;
        case cfg::CompiledDtype::Q4_0:       return WeightFormat::GGUF_Q4_0;
        default:                             return WeightFormat::Empty;
    }
}

// ============================================================================
// Unified Zero-Copy / Packed Weight Linear Reference
// Seamlessly drives BF16, BF16_PACKED, F16, F32, F32_PACKED, FP8, INT8,
// Q8_0, Q4_0, Q4_K, Q5_K, and Q6_K weights!
// ============================================================================
struct QuantLinearWeight {
    WeightFormat format     = WeightFormat::Empty;
    const std::uint8_t* ptr = nullptr;
    std::size_t rows        = 0; // out_features (N)
    std::size_t cols        = 0; // in_features  (K)
    float tensor_scale      = 1.0f;
    const float* row_scales = nullptr; // optional [rows] per-channel scale
    std::size_t pack_nr     = 0;       // NR panel width when format == *_PACKED

    QuantLinearWeight() = default;
    QuantLinearWeight(WeightFormat fmt, const std::uint8_t* p, std::size_t r, std::size_t c,
                      float scale = 1.0f, const float* rscales = nullptr, std::size_t pnr = 0) noexcept
        : format(fmt), ptr(p), rows(r), cols(c), tensor_scale(scale), row_scales(rscales), pack_nr(pnr) {}

    // Implicit zero-copy upgrade from mdspan2d<const bf16> for seamless backward compatibility!
    QuantLinearWeight(mdspan2d<const bf16> w) noexcept
        : format(w.data_handle() ? WeightFormat::BF16 : WeightFormat::Empty),
          ptr(reinterpret_cast<const std::uint8_t*>(w.data_handle())),
          rows(w.extent(0)),
          cols(w.extent(1)) {}

    bool valid() const noexcept { return format != WeightFormat::Empty && ptr != nullptr; }
    bool is_pure_bf16() const noexcept {
        return format == WeightFormat::BF16 && tensor_scale == 1.0f && row_scales == nullptr;
    }

    std::size_t extent(std::size_t dim) const noexcept { return dim == 0 ? rows : cols; }

    std::size_t row_bytes() const noexcept {
        switch (format) {
            case WeightFormat::BF16:
            case WeightFormat::BF16_PACKED:
            case WeightFormat::BF16_VNNI2:
            case WeightFormat::F16:         return cols * 2;
            case WeightFormat::F32:
            case WeightFormat::F32_PACKED:  return cols * 4;
            case WeightFormat::FP8_E4M3:
            case WeightFormat::INT8_SCALED: return cols;
            case WeightFormat::GGUF_Q8_0:   return (cols / 32) * 34;
            case WeightFormat::Q8_VNNI4:    return (cols / 32) * 36;
            case WeightFormat::GGUF_Q4_0:   return (cols / 32) * 18;
            case WeightFormat::GGUF_Q5_0:   return (cols / 32) * 22;
            case WeightFormat::GGUF_Q4_K:   return (cols / 256) * 144;
            case WeightFormat::GGUF_Q5_K:   return (cols / 256) * 176;
            case WeightFormat::GGUF_Q6_K:   return (cols / 256) * 210;
            default:                        return cols * 2;
        }
    }

    static QuantLinearWeight from_bf16(mdspan2d<const bf16> w) noexcept { return QuantLinearWeight(w); }

    static QuantLinearWeight from_bf16_packed(const bf16* p, std::size_t r, std::size_t c, std::size_t pnr) noexcept {
        return QuantLinearWeight(WeightFormat::BF16_PACKED, reinterpret_cast<const std::uint8_t*>(p), r, c, 1.0f, nullptr, pnr);
    }

    static QuantLinearWeight from_bf16_vnni2(const bf16* p, std::size_t r, std::size_t c, std::size_t pnr) noexcept {
        return QuantLinearWeight(WeightFormat::BF16_VNNI2, reinterpret_cast<const std::uint8_t*>(p), r, c, 1.0f, nullptr, pnr);
    }

    static QuantLinearWeight from_q8_vnni4(const std::uint8_t* p, std::size_t r, std::size_t c, std::size_t pnr) noexcept {
        return QuantLinearWeight(WeightFormat::Q8_VNNI4, p, r, c, 1.0f, nullptr, pnr);
    }

    static QuantLinearWeight from_f16(const std::uint16_t* p, std::size_t r, std::size_t c) noexcept {
        return QuantLinearWeight(WeightFormat::F16, reinterpret_cast<const std::uint8_t*>(p), r, c);
    }

    static QuantLinearWeight from_f32(const float* p, std::size_t r, std::size_t c) noexcept {
        return QuantLinearWeight(WeightFormat::F32, reinterpret_cast<const std::uint8_t*>(p), r, c);
    }

    static QuantLinearWeight from_f32_packed(const float* p, std::size_t r, std::size_t c, std::size_t pnr) noexcept {
        return QuantLinearWeight(WeightFormat::F32_PACKED, reinterpret_cast<const std::uint8_t*>(p), r, c, 1.0f, nullptr, pnr);
    }

    static QuantLinearWeight from_fp8(const std::uint8_t* p, std::size_t r, std::size_t c,
                                      float scale = 1.0f, const float* rscales = nullptr) noexcept {
        return QuantLinearWeight(WeightFormat::FP8_E4M3, p, r, c, scale, rscales);
    }

    static QuantLinearWeight from_int8(const std::int8_t* p, std::size_t r, std::size_t c,
                                       float scale = 1.0f, const float* rscales = nullptr) noexcept {
        return QuantLinearWeight(WeightFormat::INT8_SCALED, reinterpret_cast<const std::uint8_t*>(p), r, c, scale, rscales);
    }

    static Result<QuantLinearWeight> from_gguf(const GgufTensorView& tv) {
        if (tv.shape.size() < 2) return fail(ErrorCode::InvalidDimension, "Expected >=2D GGUF weight");
        QuantLinearWeight q;
        q.ptr  = tv.ptr;
        q.rows = tv.shape[0];
        q.cols = tv.numel() / q.rows;
        switch (tv.type) {
            case GgmlType::BF16: q.format = WeightFormat::BF16; break;
            case GgmlType::F16:  q.format = WeightFormat::F16;  break;
            case GgmlType::F32:  q.format = WeightFormat::F32;  break;
            case GgmlType::Q8_0: q.format = WeightFormat::GGUF_Q8_0; break;
            case GgmlType::Q4_0: q.format = WeightFormat::GGUF_Q4_0; break;
            case GgmlType::Q5_0: q.format = WeightFormat::GGUF_Q5_0; break;
            case GgmlType::Q4_K: q.format = WeightFormat::GGUF_Q4_K; break;
            case GgmlType::Q5_K: q.format = WeightFormat::GGUF_Q5_K; break;
            case GgmlType::Q6_K: q.format = WeightFormat::GGUF_Q6_K; break;
            default: return fail(ErrorCode::UnsupportedDtype, "Unsupported GGUF weight quant type");
        }
        return q;
    }

    // Auto-detect BF16, F16, F32, FP8_E4M3 (+ scale), or INT8 (+ scale) from SafetensorsArchive (ZERO COPY!)
    static Result<QuantLinearWeight> from_safetensors(SafetensorsArchive& arch, const std::string& weight_key) {
        auto tv = arch.get(weight_key);
        if (!tv) return std::unexpected(tv.error());
        if (tv->shape.size() < 2) return fail(ErrorCode::InvalidDimension, "Expected >=2D weight: " + weight_key);

        std::size_t rows = tv->shape[0];
        std::size_t cols = tv->numel() / rows;

        float scalar_scale = 1.0f;
        const float* row_scales = nullptr;
        std::string base = weight_key;
        if (base.ends_with(".weight")) base.resize(base.size() - 7);
        for (const std::string suf : {".weight_scale", ".scale_weight", ".scale"}) {
            if (arch.contains(base + suf)) {
                auto stv = arch.get(base + suf);
                if (stv && stv->numel() == 1) {
                    if (stv->dtype == DType::F32) std::memcpy(&scalar_scale, stv->ptr, 4);
                    else if (stv->dtype == DType::BF16) { bf16 b; std::memcpy(&b, stv->ptr, 2); scalar_scale = b.to_float(); }
                } else if (stv && stv->numel() == rows) {
                    auto rs = arch.get_f32_1d(base + suf);
                    if (rs) row_scales = rs->data_handle();
                }
                break;
            }
        }

        if (tv->dtype == DType::BF16 && scalar_scale == 1.0f && row_scales == nullptr) {
            return QuantLinearWeight(WeightFormat::BF16, tv->ptr, rows, cols);
        }
        if (tv->dtype == DType::F16 && scalar_scale == 1.0f && row_scales == nullptr) {
            return from_f16(reinterpret_cast<const std::uint16_t*>(tv->ptr), rows, cols);
        }
        if (tv->dtype == DType::F32 && scalar_scale == 1.0f && row_scales == nullptr) {
            return from_f32(reinterpret_cast<const float*>(tv->ptr), rows, cols);
        }
        if (tv->dtype == DType::BF16 || tv->dtype == DType::F32) {
            auto v = arch.get_bf16_2d_reshaped(weight_key, rows, cols);
            if (!v) return std::unexpected(v.error());
            QuantLinearWeight q = from_bf16(*v);
            q.tensor_scale = scalar_scale;
            q.row_scales   = row_scales;
            return q;
        }
        if (tv->dtype == DType::F8_E4M3) {
            return from_fp8(tv->ptr, rows, cols, scalar_scale, row_scales);
        }
        if (tv->dtype == DType::I8) {
            return from_int8(reinterpret_cast<const std::int8_t*>(tv->ptr), rows, cols, scalar_scale, row_scales);
        }
        return fail(ErrorCode::UnsupportedDtype, "Unsupported safetensors weight dtype: " + weight_key);
    }
};

inline std::uint16_t f32_to_fp16(float f) noexcept {
#if (defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__)) && (defined(__x86_64__) || defined(_M_X64))
    return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);
    std::uint32_t sign = (b >> 16) & 0x8000u;
    int exp = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = (b >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
#endif
}

// Universal on-load precision converter + B-packer!
// Enables running ANY model (BF16, FP32, or FP16 on disk) in ANY target format
// (BF16, F32, Q8_0, Q4_0) and optional NR-interleaved Pack-B layout!
namespace ops {
inline void dequantize_row_to_bf16(const QuantLinearWeight& W, std::size_t row_idx, bf16* __restrict out) noexcept;
}

template <typename ArenaVec>
inline QuantLinearWeight convert_and_pack_weight(
    const QuantLinearWeight& src,
    WeightFormat target_fmt,
    bool pack_b,
    ArenaVec& arena,
    ThreadPool* pool = nullptr,
    std::size_t requested_nr = 0)
{
    using BufT = typename ArenaVec::value_type;
    if (!src.valid()) return src;

    const std::size_t R = src.rows;
    const std::size_t K = src.cols;
    WeightFormat eff_fmt = (target_fmt == WeightFormat::Empty) ? src.format : target_fmt;
    bool force_linear_pack = (eff_fmt == WeightFormat::BF16_PACKED || eff_fmt == WeightFormat::F32_PACKED);
    bool want_vnni2 = (eff_fmt == WeightFormat::BF16_VNNI2);
    bool want_vnni4 = (eff_fmt == WeightFormat::Q8_VNNI4);
    if (eff_fmt == WeightFormat::BF16_PACKED || eff_fmt == WeightFormat::BF16_VNNI2) {
        eff_fmt = WeightFormat::BF16;
        pack_b = true;
    }
    if (eff_fmt == WeightFormat::F32_PACKED) {
        eff_fmt = WeightFormat::F32;
        pack_b = true;
    }
    if (eff_fmt == WeightFormat::Q8_VNNI4) {
        eff_fmt = WeightFormat::GGUF_Q8_0;
        pack_b = true;
        want_vnni4 = true;
    }

    auto pick_vnni_nr = [&]() -> std::size_t {
        if (requested_nr == 16 || requested_nr == 8) return requested_nr;
#if defined(__AVX512F__)
        return 16;
#elif defined(__ARM_FEATURE_SVE)
        return (svcntw() >= 8) ? 16 : 8;
#else
        return 8;
#endif
    };

    auto alloc_weight_buf = [&](std::size_t bytes) -> BufT {
        if constexpr (std::is_same_v<BufT, numa::NumaBuffer<std::uint8_t>>) {
            if (pool && pool->numa_aware() && pool->num_workers() > 1 && bytes >= 4096) {
                BufT b(bytes, /*reserve_only=*/true);
                b.commit_sharded(*pool);
                return b;
            }
            return BufT(bytes, false);
        } else {
            return BufT(bytes);
        }
    };

    auto shard_and_store = [&](BufT& b) -> const std::uint8_t* {
        if constexpr (!std::is_same_v<BufT, numa::NumaBuffer<std::uint8_t>>) {
            if (pool && pool->numa_aware() && pool->num_workers() > 1) {
                numa::shard_buffer_by_workers(b.data(), b.size(), *pool);
            }
        }
        const std::uint8_t* ptr = b.data();
        arena.push_back(std::move(b));
        return ptr;
    };

    // Support direct zero-dequant repack of GGUF Q8_0 -> Q8_VNNI4 when requested
    if (src.format == WeightFormat::GGUF_Q8_0 && eff_fmt == WeightFormat::GGUF_Q8_0 &&
        (want_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16))) &&
        (K % 32) == 0) {
        const std::size_t nr = pick_vnni_nr();
        BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q8_vnni4(R, K, nr));
        pack::pack_b_q8_vnni4_from_q8_0(src.ptr, R, K, nr, packed_buf.data(), fp16_to_f32, pool);
        return QuantLinearWeight::from_q8_vnni4(shard_and_store(packed_buf), R, K, nr);
    }

    // Can only quantize/convert uncompressed continuous dense weights (BF16 / F16 / F32) without external row scales
    const bool src_dense = (src.format == WeightFormat::BF16 || src.format == WeightFormat::F16 ||
                            src.format == WeightFormat::F32) &&
                           src.tensor_scale == 1.0f && src.row_scales == nullptr;
    if (!src_dense) {
        const bool need_reformat = (target_fmt != WeightFormat::Empty && target_fmt != src.format);
        const bool need_repack   = pack_b && (src.format == WeightFormat::BF16 || src.format == WeightFormat::F32);
        if (!need_reformat && !need_repack) {
            if (pool && pool->numa_aware() && pool->numa_nodes() > 1) {
                numa::bind_tensor_rows_by_workers(src.ptr, R, src.row_bytes(), *pool);
            }
            return src;
        }
        // Dequantize compressed/scaled source weight rows in parallel to BF16, then convert/pack to target_fmt!
        BufT bf16_buf = alloc_weight_buf(R * K * sizeof(bf16));
        bf16* bf16_dst = reinterpret_cast<bf16*>(bf16_buf.data());
        auto deq_rows = [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                ops::dequantize_row_to_bf16(src, r, bf16_dst + r * K);
            }
        };
        if (pool && pool->num_workers() > 1 && R >= 16) {
            pool->parallel_for(0, R, 8, deq_rows);
        } else {
            deq_rows(0, R, 0);
        }
        if (eff_fmt == WeightFormat::BF16 && !pack_b && !want_vnni2 && !force_linear_pack) {
            return QuantLinearWeight(mdspan2d<const bf16>(
                reinterpret_cast<const bf16*>(shard_and_store(bf16_buf)), R, K));
        }
        QuantLinearWeight tmp_bf16(mdspan2d<const bf16>(bf16_dst, R, K));
        return convert_and_pack_weight(tmp_bf16, target_fmt, pack_b, arena, pool, requested_nr);
    }

    auto read_elem_f32 = [&](std::size_t r, std::size_t k) noexcept -> float {
        const std::size_t idx = r * K + k;
        if (src.format == WeightFormat::BF16) {
            return reinterpret_cast<const bf16*>(src.ptr)[idx].to_float();
        } else if (src.format == WeightFormat::F32) {
            return reinterpret_cast<const float*>(src.ptr)[idx];
        } else {
            return fp16_to_f32(reinterpret_cast<const std::uint16_t*>(src.ptr)[idx]);
        }
    };

    QuantLinearWeight cur = src;

    // Step A: Quantize dense -> Q8_0 / Q4_0
    if (eff_fmt == WeightFormat::GGUF_Q8_0 || eff_fmt == WeightFormat::GGUF_Q4_0) {
        if ((K % 32) != 0) return src;
        const std::size_t nb = K / 32;
        const bool is_q4 = (eff_fmt == WeightFormat::GGUF_Q4_0);
        const std::size_t row_stride = nb * (is_q4 ? 18 : 34);
        BufT buf = alloc_weight_buf(R * row_stride);
        std::uint8_t* dst_base = buf.data();

        auto quant_rows = [&](std::size_t r0, std::size_t r1, std::size_t) {
            alignas(64) float fblk[32];
            for (std::size_t r = r0; r < r1; ++r) {
                std::uint8_t* dr = dst_base + r * row_stride;
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t k0 = b * 32;
                    if (src.format == WeightFormat::BF16) {
                        simd::bf16_to_f32_row(reinterpret_cast<const bf16*>(src.ptr) + r * K + k0, fblk, 32);
                    } else if (src.format == WeightFormat::F32) {
                        std::memcpy(fblk, reinterpret_cast<const float*>(src.ptr) + r * K + k0, 32 * sizeof(float));
                    } else {
                        for (int j = 0; j < 32; ++j) fblk[j] = read_elem_f32(r, k0 + j);
                    }
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(fblk[j]));
                    if (is_q4) {
                        std::uint16_t dh = f32_to_fp16(amax / 7.5f);
                        float d = fp16_to_f32(dh);
                        float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
                        std::uint8_t* bp = dr + b * 18;
                        std::memcpy(bp, &dh, 2);
                        for (int j = 0; j < 16; ++j) {
                            int q0 = std::clamp(static_cast<int>(std::round(fblk[j] * inv_d)) + 8, 0, 15);
                            int q1 = std::clamp(static_cast<int>(std::round(fblk[j + 16] * inv_d)) + 8, 0, 15);
                            bp[2 + j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                        }
                    } else {
                        std::uint16_t dh = f32_to_fp16(amax / 127.0f);
                        float d = fp16_to_f32(dh);
                        float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
                        std::uint8_t* bp = dr + b * 34;
                        std::memcpy(bp, &dh, 2);
                        std::int8_t* qs = reinterpret_cast<std::int8_t*>(bp + 2);
                        for (int j = 0; j < 32; ++j) {
                            qs[j] = static_cast<std::int8_t>(std::clamp(static_cast<int>(std::round(fblk[j] * inv_d)), -127, 127));
                        }
                    }
                }
            }
        };

        if (pool && R >= 64) pool->parallel_for_static(R, 16, pool->num_workers(), quant_rows);
        else                 quant_rows(0, R, 0);

        if (!is_q4 && (want_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16)))) {
            const std::size_t nr = pick_vnni_nr();
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q8_vnni4(R, K, nr));
            pack::pack_b_q8_vnni4_from_q8_0(buf.data(), R, K, nr, packed_buf.data(), fp16_to_f32, pool);
            return QuantLinearWeight::from_q8_vnni4(shard_and_store(packed_buf), R, K, nr);
        }

        return QuantLinearWeight(eff_fmt, shard_and_store(buf), R, K);
    }

    // Step B: Cross-precision dense conversion (e.g., F32/F16 -> BF16, or BF16/F16 -> F32)
    if (eff_fmt != src.format && (eff_fmt == WeightFormat::BF16 || eff_fmt == WeightFormat::F32)) {
        if (eff_fmt == WeightFormat::BF16) {
            BufT buf = alloc_weight_buf(R * K * sizeof(bf16));
            bf16* dst = reinterpret_cast<bf16*>(buf.data());
            auto conv_rows = [&](std::size_t r0, std::size_t r1, std::size_t) {
                for (std::size_t r = r0; r < r1; ++r) {
                    if (src.format == WeightFormat::F32) {
                        simd::f32_to_bf16_row(reinterpret_cast<const float*>(src.ptr) + r * K, dst + r * K, K);
                    } else {
                        for (std::size_t k = 0; k < K; ++k) dst[r * K + k] = bf16::from_float(read_elem_f32(r, k));
                    }
                }
            };
            if (pool && R * K >= 65536) pool->parallel_for_static(R, 16, pool->num_workers(), conv_rows);
            else                        conv_rows(0, R, 0);
            if (!pack_b) {
                return QuantLinearWeight(WeightFormat::BF16, shard_and_store(buf), R, K);
            }
            if (want_vnni2 || (!force_linear_pack && requested_nr == 0 && cfg::kPackVnni)) {
                const std::size_t nr = pick_vnni_nr();
                BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_bf16_vnni2(R, K, nr));
                pack::pack_b_bf16_vnni2(reinterpret_cast<const bf16*>(buf.data()), R, K, nr,
                                        reinterpret_cast<bf16*>(packed_buf.data()), pool);
                return QuantLinearWeight::from_bf16_vnni2(reinterpret_cast<const bf16*>(shard_and_store(packed_buf)), R, K, nr);
            }
            // Pack directly from converted `buf`, keeping only the packed buffer in `arena`!
            const std::size_t nr = (requested_nr == 8 || requested_nr == 4)
                ? requested_nr
                : ((cfg::kGemvNr >= 8) ? std::size_t{8} : std::size_t{4});
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_bf16(R, K, nr));
            pack::pack_b_bf16(reinterpret_cast<const bf16*>(buf.data()), R, K, nr,
                              reinterpret_cast<bf16*>(packed_buf.data()), pool);
            return QuantLinearWeight::from_bf16_packed(reinterpret_cast<const bf16*>(shard_and_store(packed_buf)), R, K, nr);
        } else {
            BufT buf = alloc_weight_buf(R * K * sizeof(float));
            float* dst = reinterpret_cast<float*>(buf.data());
            auto conv_rows = [&](std::size_t r0, std::size_t r1, std::size_t) {
                for (std::size_t r = r0; r < r1; ++r) {
                    if (src.format == WeightFormat::BF16) {
                        simd::bf16_to_f32_row(reinterpret_cast<const bf16*>(src.ptr) + r * K, dst + r * K, K);
                    } else {
                        for (std::size_t k = 0; k < K; ++k) dst[r * K + k] = read_elem_f32(r, k);
                    }
                }
            };
            if (pool && R * K >= 32768) pool->parallel_for_static(R, 16, pool->num_workers(), conv_rows);
            else                        conv_rows(0, R, 0);
            if (!pack_b) {
                return QuantLinearWeight::from_f32(reinterpret_cast<const float*>(shard_and_store(buf)), R, K);
            }
            const std::size_t nr = (requested_nr == 8 || requested_nr == 4)
                ? requested_nr
                : ((cfg::kGemvNr >= 8) ? std::size_t{8} : std::size_t{4});
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_f32(R, K, nr));
            pack::pack_b_f32(reinterpret_cast<const float*>(buf.data()), R, K, nr,
                             reinterpret_cast<float*>(packed_buf.data()), pool);
            return QuantLinearWeight::from_f32_packed(reinterpret_cast<const float*>(shard_and_store(packed_buf)), R, K, nr);
        }
    }

    // Step C: Optional Pack-B / VNNI-2 when format matches source (BF16 -> BF16_VNNI2 / BF16_PACKED, F32 -> F32_PACKED)
    if (pack_b) {
        if (cur.format == WeightFormat::BF16) {
            if (want_vnni2 || (!force_linear_pack && requested_nr == 0 && cfg::kPackVnni)) {
                const std::size_t nr = pick_vnni_nr();
                BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_bf16_vnni2(R, K, nr));
                pack::pack_b_bf16_vnni2(reinterpret_cast<const bf16*>(cur.ptr), R, K, nr,
                                        reinterpret_cast<bf16*>(packed_buf.data()), pool);
                return QuantLinearWeight::from_bf16_vnni2(reinterpret_cast<const bf16*>(shard_and_store(packed_buf)), R, K, nr);
            }
            const std::size_t nr = (requested_nr == 8 || requested_nr == 4)
                ? requested_nr
                : ((cfg::kGemvNr >= 8) ? std::size_t{8} : std::size_t{4});
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_bf16(R, K, nr));
            pack::pack_b_bf16(reinterpret_cast<const bf16*>(cur.ptr), R, K, nr,
                              reinterpret_cast<bf16*>(packed_buf.data()), pool);
            return QuantLinearWeight::from_bf16_packed(reinterpret_cast<const bf16*>(shard_and_store(packed_buf)), R, K, nr);
        }
        if (cur.format == WeightFormat::F32) {
            const std::size_t nr = (requested_nr == 8 || requested_nr == 4)
                ? requested_nr
                : ((cfg::kGemvNr >= 8) ? std::size_t{8} : std::size_t{4});
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_f32(R, K, nr));
            pack::pack_b_f32(reinterpret_cast<const float*>(cur.ptr), R, K, nr,
                             reinterpret_cast<float*>(packed_buf.data()), pool);
            return QuantLinearWeight::from_f32_packed(reinterpret_cast<const float*>(shard_and_store(packed_buf)), R, K, nr);
        }
    }

    if (pool && pool->numa_aware() && pool->numa_nodes() > 1) {
        numa::bind_tensor_rows_by_workers(cur.ptr, R, cur.row_bytes(), *pool);
    }
    return cur;
}

// Fast parallel in-RAM BF16 -> Q8_0 / Q4_0 quantizer (kept for backward compatibility)

template <typename ArenaVec>
inline QuantLinearWeight quantize_bf16_weight_in_ram(
    const QuantLinearWeight& src,
    WeightFormat target_fmt,
    ArenaVec& arena,
    ThreadPool* pool = nullptr)
{
    return convert_and_pack_weight(src, target_fmt, false, arena, pool);
}

namespace ops {

namespace detail {

inline void unpack_q4k_scale_min(const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
    if (idx < 4) {
        s_out = sc[idx] & 63u;
        m_out = sc[idx + 4] & 63u;
    } else {
        s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
        m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4));
    }
}

inline void apply_swiglu_f32_to_bf16(const float* __restrict g, const float* __restrict u,
                                     bf16* __restrict dst, std::size_t len) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    const __m512 one  = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= len; i += 16) {
        __m512 gx = _mm512_loadu_ps(g + i);
        __m512 ux = _mm512_loadu_ps(u + i);
        __m512 num = _mm512_mul_ps(gx, ux);
        __m512 den = _mm512_add_ps(one, simd::fast_exp_avx512(_mm512_sub_ps(zero, gx)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), simd::f32_to_bf16_16(_mm512_div_ps(num, den)));
    }
#elif defined(__AVX2__)
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= len; i += 8) {
        __m256 gx = _mm256_loadu_ps(g + i);
        __m256 ux = _mm256_loadu_ps(u + i);
        __m256 num = _mm256_mul_ps(gx, ux);
        __m256 den = _mm256_add_ps(one, simd::fast_exp_avx2(_mm256_sub_ps(zero, gx)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), simd::f32_to_bf16_8(_mm256_div_ps(num, den)));
    }
#endif
    for (; i < len; ++i) {
        float x = g[i];
        float y = u[i];
        dst[i] = bf16::from_float((x * y) / (1.0f + simd::fast_exp_scalar(-x)));
    }
}

} // namespace detail

// ============================================================================
// High-Throughput AVX-512 VNNI / AVX2 INT8 Activation Quantization & Dot Kernels
// Eliminates 512-bit Port-5 sign-extension bottlenecks on Q4_0 & Q8_0 by using
// hardware `vpdpbusd` (unsigned u8 * signed s8 -> i32, 32 weights / instruction!).
// ============================================================================
namespace vnni {

using ActBlockQ8 = pack::VnniActBlockQ8;

inline void quantize_row_act_q8(const float* __restrict src, ActBlockQ8* __restrict dst, std::size_t K) noexcept {
    const std::size_t nb = K / 32;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
#if defined(__AVX2__)
        __m256 m0 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x));
        __m256 m1 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 8));
        __m256 m2 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 16));
        __m256 m3 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 24));
        __m256 mm = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h  = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        amax = _mm_cvtss_f32(h);
#elif defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t mm = vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(x)),      vabsq_f32(vld1q_f32(x + 4))),
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 8)),  vabsq_f32(vld1q_f32(x + 12))));
        float32x4_t mm2 = vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 16)), vabsq_f32(vld1q_f32(x + 20))),
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 24)), vabsq_f32(vld1q_f32(x + 28))));
        mm = vmaxq_f32(mm, mm2);
#  if defined(__aarch64__)
        amax = vmaxvq_f32(mm);
#  else
        float32x2_t h = vpmax_f32(vget_low_f32(mm), vget_high_f32(mm));
        h = vpmax_f32(h, h);
        amax = vget_lane_f32(h, 0);
#  endif
#else
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(x[j]));
#endif
        if (amax < 1e-30f) {
            dst[b].d = 0.0f;
            dst[b].d_sum8 = 0.0f;
            dst[b].d_sum128 = 0.0f;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        std::int32_t isum = 0;
#if defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv_d);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x),      vinv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8),  vinv));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), vinv));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), vinv));
        __m256i s01 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        isum = _mm_cvtsi128_si32(s128);

        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), p8);
#elif defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv_d);
        int32x4_t vs = vdupq_n_s32(0);
        for (int c = 0; c < 32; c += 8) {
            int32x4_t qlo = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + c),     vinv));
            int32x4_t qhi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + c + 4), vinv));
            vs = vaddq_s32(vs, vaddq_s32(qlo, qhi));
            int16x8_t p16 = vcombine_s16(vqmovn_s32(qlo), vqmovn_s32(qhi));
            vst1_s8(dst[b].qs + c, vqmovn_s16(p16));
        }
        isum = vaddvq_s32(vs);
#else
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::round(x[j] * inv_d));
            q = std::clamp(q, -127, 127);
            dst[b].qs[j] = static_cast<std::int8_t>(q);
            isum += q;
        }
#endif
        dst[b].d        = d;
        dst[b].d_sum8   = d * 8.0f   * static_cast<float>(isum);
        dst[b].d_sum128 = d * 128.0f * static_cast<float>(isum);
    }
}

inline std::vector<ActBlockQ8>& tls_act_q8_scratch(std::size_t n_blocks) {
    static thread_local std::vector<ActBlockQ8> buf;
    if (buf.size() < n_blocks) buf.resize(n_blocks);
    return buf;
}

#if defined(__AVX2__)
// Computes 8x int32 partial dot products of u8[32] * s8[32] (exact sum across 8 lanes == dot32!)
inline __m256i dpbusd256_u8s8(__m256i u8, __m256i s8) noexcept {
#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u8, s8);
#elif defined(__AVX512VNNI__)
    return _mm512_castsi512_si256(_mm512_dpbusd_epi32(
        _mm512_setzero_si512(), _mm512_zextsi256_si512(u8), _mm512_zextsi256_si512(s8)));
#else
    // Note: Only safe without overflow when u8 <= 128 or s8 <= 127; for Q4_0 u8 <= 15 (100% exact!).
    // For Q8_0 without VNNI, caller uses signed i16 madd below.
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), _mm256_set1_epi16(1));
#endif
}

inline void dot4_q4_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    __m128 corr = _mm_setzero_ps();

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 18;
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);

#if defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__)
        __m128 dw4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0,
            static_cast<short>(dh3), static_cast<short>(dh2),
            static_cast<short>(dh1), static_cast<short>(dh0)));
#else
        __m128 dw4 = _mm_set_ps(fp16_to_f32(dh3), fp16_to_f32(dh2), fp16_to_f32(dh1), fp16_to_f32(dh0));
#endif
        corr = _mm_fnmadd_ps(dw4, _mm_set1_ps(ab[b].d_sum8), corr);
        __m128 scale4 = _mm_mul_ps(dw4, _mm_set1_ps(ab[b].d));
        alignas(16) float sc[4];
        _mm_store_ps(sc, scale4);

        __m256i as8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs));
        auto step = [&](const std::uint8_t* bp, float s, __m256& acc) {
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
            __m256i wu8 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            __m256i dp  = dpbusd256_u8s8(wu8, as8);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(dp), acc);
        };
        step(p0, sc[0], acc0);
        step(p1, sc[1], acc1);
        step(p2, sc[2], acc2);
        step(p3, sc[3], acc3);
    }

    alignas(16) float c4[4];
    _mm_store_ps(c4, corr);
    out[0] = simd::hsum_avx2(acc0) + c4[0] + (bias4 ? bias4[0] : 0.0f);
    out[1] = simd::hsum_avx2(acc1) + c4[1] + (bias4 ? bias4[1] : 0.0f);
    out[2] = simd::hsum_avx2(acc2) + c4[2] + (bias4 ? bias4[2] : 0.0f);
    out[3] = simd::hsum_avx2(acc3) + c4[3] + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q4_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    for (std::size_t b = 0; b < nb; ++b, bp += 18) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
        float dw = fp16_to_f32(dh);
        corr -= dw * ab[b].d_sum8;
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        __m256i wu8 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
        __m256i dp  = dpbusd256_u8s8(wu8, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab[b].d), _mm256_cvtepi32_ps(dp), acc);
    }
    return simd::hsum_avx2(acc) + corr;
}

inline void dot4_q5_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const __m128i m0f      = _mm_set1_epi8(0x0F);
    const __m128i sixteen  = _mm_set1_epi8(16);
    const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    __m128 corr = _mm_setzero_ps();

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 22;
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
        __m128 dw4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0,
            static_cast<short>(dh3), static_cast<short>(dh2),
            static_cast<short>(dh1), static_cast<short>(dh0)));

        corr = _mm_fnmadd_ps(dw4, _mm_set1_ps(2.0f * ab[b].d_sum8), corr);
        __m128 scale4 = _mm_mul_ps(dw4, _mm_set1_ps(ab[b].d));
        alignas(16) float sc[4];
        _mm_store_ps(sc, scale4);

        __m256i as8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs));
        auto step = [&](const std::uint8_t* bp, float s, __m256& acc) {
            std::uint32_t qh = 0;
            std::memcpy(&qh, bp + 2, 4);
            __m128i vqh = _mm_cvtsi32_si128(static_cast<int>(qh));
            __m128i h0  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_lo), bit_mask), bit_mask), sixteen);
            __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_hi), bit_mask), bit_mask), sixteen);
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
            __m256i wu8 = _mm256_set_m128i(
                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), h1),
                _mm_or_si128(_mm_and_si128(raw, m0f), h0));
            __m256i dp = dpbusd256_u8s8(wu8, as8);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(dp), acc);
        };
        step(p0, sc[0], acc0);
        step(p1, sc[1], acc1);
        step(p2, sc[2], acc2);
        step(p3, sc[3], acc3);
    }

    alignas(16) float c4[4];
    _mm_store_ps(c4, corr);
    out[0] = simd::hsum_avx2(acc0) + c4[0] + (bias4 ? bias4[0] : 0.0f);
    out[1] = simd::hsum_avx2(acc1) + c4[1] + (bias4 ? bias4[1] : 0.0f);
    out[2] = simd::hsum_avx2(acc2) + c4[2] + (bias4 ? bias4[2] : 0.0f);
    out[3] = simd::hsum_avx2(acc3) + c4[3] + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q5_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    const __m128i m0f      = _mm_set1_epi8(0x0F);
    const __m128i sixteen  = _mm_set1_epi8(16);
    const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    for (std::size_t b = 0; b < nb; ++b, bp += 22) {
        std::uint16_t dh = 0; std::uint32_t qh = 0;
        std::memcpy(&dh, bp, 2); std::memcpy(&qh, bp + 2, 4);
        float dw = fp16_to_f32(dh);
        corr -= 2.0f * dw * ab[b].d_sum8;
        __m128i vqh = _mm_cvtsi32_si128(static_cast<int>(qh));
        __m128i h0  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_lo), bit_mask), bit_mask), sixteen);
        __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_hi), bit_mask), bit_mask), sixteen);
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
        __m256i wu8 = _mm256_set_m128i(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), h1),
            _mm_or_si128(_mm_and_si128(raw, m0f), h0));
        __m256i dp = dpbusd256_u8s8(wu8, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab[b].d), _mm256_cvtepi32_ps(dp), acc);
    }
    return simd::hsum_avx2(acc) + corr;
}

inline void dot4_q4_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) {
            s_out = sc[idx] & 63u;
            m_out = sc[idx + 4] & 63u;
        } else {
            s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
            m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4));
        }
    };

    for (std::size_t b = 0; b < nb_super; ++b) {
        const std::size_t boff = b * 144;
        const std::uint8_t* p[4] = {
            r0 + 0 * stride + boff, r0 + 1 * stride + boff,
            r0 + 2 * stride + boff, r0 + 3 * stride + boff
        };
        float dw[4], dmin[4];
        for (int r = 0; r < 4; ++r) {
            std::uint16_t dh = 0, dmh = 0;
            std::memcpy(&dh, p[r], 2); std::memcpy(&dmh, p[r] + 2, 2);
            dw[r]   = fp16_to_f32(dh);
            dmin[r] = fp16_to_f32(dmh);
        }
        for (int is = 0; is < 8; is += 2) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            const __m256i as1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab1.qs));
            const __m256i as2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab2.qs));
            const float sumx1 = ab1.d_sum8 * 0.125f;
            const float sumx2 = ab2.d_sum8 * 0.125f;
            const std::size_t qs_off = 16 + static_cast<std::size_t>(is / 2) * 32;

            auto step = [&](int r, __m256& acc, float& cr) {
                std::uint8_t sc1, m1, sc2, m2;
                unpack_sm(p[r] + 4, is + 0, sc1, m1);
                unpack_sm(p[r] + 4, is + 1, sc2, m2);
                cr -= dmin[r] * (static_cast<float>(m1) * sumx1 + static_cast<float>(m2) * sumx2);
                __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r] + qs_off));
                __m256i qlo = _mm256_and_si256(raw, m0f);
                __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
                __m256i dp1 = dpbusd256_u8s8(qlo, as1);
                __m256i dp2 = dpbusd256_u8s8(qhi, as2);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * static_cast<float>(sc1) * ab1.d), _mm256_cvtepi32_ps(dp1), acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * static_cast<float>(sc2) * ab2.d), _mm256_cvtepi32_ps(dp2), acc);
            };
            step(0, acc0, corr0);
            step(1, acc1, corr1);
            step(2, acc2, corr2);
            step(3, acc3, corr3);
        }
    }
    out[0] = simd::hsum_avx2(acc0) + corr0 + (bias4 ? bias4[0] : 0.0f);
    out[1] = simd::hsum_avx2(acc1) + corr1 + (bias4 ? bias4[1] : 0.0f);
    out[2] = simd::hsum_avx2(acc2) + corr2 + (bias4 ? bias4[2] : 0.0f);
    out[3] = simd::hsum_avx2(acc3) + corr3 + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q4_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) { s_out = sc[idx] & 63u; m_out = sc[idx + 4] & 63u; }
        else { s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
               m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4)); }
    };
    for (std::size_t b = 0; b < nb_super; ++b, bp += 144) {
        std::uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
        float dw = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
        for (int is = 0; is < 8; is += 2) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            std::uint8_t sc1, m1, sc2, m2;
            unpack_sm(bp + 4, is + 0, sc1, m1);
            unpack_sm(bp + 4, is + 1, sc2, m2);
            corr -= dmin * (static_cast<float>(m1) * (ab1.d_sum8 * 0.125f) + static_cast<float>(m2) * (ab2.d_sum8 * 0.125f));
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + (is / 2) * 32));
            __m256i dp1 = dpbusd256_u8s8(_mm256_and_si256(raw, m0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab1.qs)));
            __m256i dp2 = dpbusd256_u8s8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab2.qs)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * static_cast<float>(sc1) * ab1.d), _mm256_cvtepi32_ps(dp1), acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * static_cast<float>(sc2) * ab2.d), _mm256_cvtepi32_ps(dp2), acc);
        }
    }
    return simd::hsum_avx2(acc) + corr;
}

inline void dot4_q6_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m03  = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi8(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (std::size_t b = 0; b < nb_super; ++b) {
        const std::size_t boff = b * 210;
        const std::uint8_t* p[4] = {
            r0 + 0 * stride + boff, r0 + 1 * stride + boff,
            r0 + 2 * stride + boff, r0 + 3 * stride + boff
        };
        float dw[4];
        for (int r = 0; r < 4; ++r) {
            std::uint16_t dh = 0; std::memcpy(&dh, p[r] + 208, 2);
            dw[r] = fp16_to_f32(dh);
        }

        for (int half = 0; half < 2; ++half) {
            const ActBlockQ8& ab_g0 = ab[b * 8 + half * 4 + 0];
            const ActBlockQ8& ab_g1 = ab[b * 8 + half * 4 + 1];
            const ActBlockQ8& ab_g2 = ab[b * 8 + half * 4 + 2];
            const ActBlockQ8& ab_g3 = ab[b * 8 + half * 4 + 3];
            const __m256i as0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g0.qs));
            const __m256i as1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g1.qs));
            const __m256i as2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g2.qs));
            const __m256i as3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g3.qs));
            const __m256i c0  = _mm256_slli_epi32(dpbusd256_u8s8(ones, as0), 5);
            const __m256i c1  = _mm256_slli_epi32(dpbusd256_u8s8(ones, as1), 5);
            const __m256i c2  = _mm256_slli_epi32(dpbusd256_u8s8(ones, as2), 5);
            const __m256i c3  = _mm256_slli_epi32(dpbusd256_u8s8(ones, as3), 5);
            const std::size_t ql_off = static_cast<std::size_t>(half) * 64;
            const std::size_t qh_off = 128 + static_cast<std::size_t>(half) * 32;
            const std::size_t sc_off = 192 + static_cast<std::size_t>(half) * 8;

            auto step = [&](int r, __m256& acc) {
                const std::uint8_t* ql = p[r] + ql_off;
                const std::uint8_t* qh = p[r] + qh_off;
                const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(p[r] + sc_off);
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));

                __m256i dp0 = _mm256_sub_epi32(dpbusd256_u8s8(q0, as0), c0);
                __m256i dp1 = _mm256_sub_epi32(dpbusd256_u8s8(q1, as1), c1);
                __m256i dp2 = _mm256_sub_epi32(dpbusd256_u8s8(q2, as2), c2);
                __m256i dp3 = _mm256_sub_epi32(dpbusd256_u8s8(q3, as3), c3);

                auto sv = [&](float dbase, std::int8_t s_lo, std::int8_t s_hi) noexcept {
                    return _mm256_set_m128(_mm_set1_ps(dbase * static_cast<float>(s_hi)),
                                           _mm_set1_ps(dbase * static_cast<float>(s_lo)));
                };
                acc = _mm256_fmadd_ps(sv(dw[r] * ab_g0.d, sc[0], sc[1]), _mm256_cvtepi32_ps(dp0), acc);
                acc = _mm256_fmadd_ps(sv(dw[r] * ab_g1.d, sc[2], sc[3]), _mm256_cvtepi32_ps(dp1), acc);
                acc = _mm256_fmadd_ps(sv(dw[r] * ab_g2.d, sc[4], sc[5]), _mm256_cvtepi32_ps(dp2), acc);
                acc = _mm256_fmadd_ps(sv(dw[r] * ab_g3.d, sc[6], sc[7]), _mm256_cvtepi32_ps(dp3), acc);
            };
            step(0, acc0); step(1, acc1); step(2, acc2); step(3, acc3);
        }
    }
    out[0] = simd::hsum_avx2(acc0) + (bias4 ? bias4[0] : 0.0f);
    out[1] = simd::hsum_avx2(acc1) + (bias4 ? bias4[1] : 0.0f);
    out[2] = simd::hsum_avx2(acc2) + (bias4 ? bias4[2] : 0.0f);
    out[3] = simd::hsum_avx2(acc3) + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q6_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m03  = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    auto sv = [](float dbase, std::int8_t s_lo, std::int8_t s_hi) noexcept {
        return _mm256_set_m128(_mm_set1_ps(dbase * static_cast<float>(s_hi)),
                               _mm_set1_ps(dbase * static_cast<float>(s_lo)));
    };
    for (std::size_t b = 0; b < nb_super; ++b, bp += 210) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp + 208, 2);
        float dw = fp16_to_f32(dh);
        for (int half = 0; half < 2; ++half) {
            const auto& ab_g0 = ab[b * 8 + half * 4 + 0];
            const auto& ab_g1 = ab[b * 8 + half * 4 + 1];
            const auto& ab_g2 = ab[b * 8 + half * 4 + 2];
            const auto& ab_g3 = ab[b * 8 + half * 4 + 3];
            const __m256i as0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g0.qs));
            const __m256i as1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g1.qs));
            const __m256i as2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g2.qs));
            const __m256i as3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab_g3.qs));
            const std::uint8_t* ql = bp + half * 64;
            const std::uint8_t* qh = bp + 128 + half * 32;
            const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192 + half * 8);
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
            acc = _mm256_fmadd_ps(sv(dw * ab_g0.d, sc[0], sc[1]), _mm256_cvtepi32_ps(_mm256_sub_epi32(dpbusd256_u8s8(q0, as0), _mm256_slli_epi32(dpbusd256_u8s8(ones, as0), 5))), acc);
            acc = _mm256_fmadd_ps(sv(dw * ab_g1.d, sc[2], sc[3]), _mm256_cvtepi32_ps(_mm256_sub_epi32(dpbusd256_u8s8(q1, as1), _mm256_slli_epi32(dpbusd256_u8s8(ones, as1), 5))), acc);
            acc = _mm256_fmadd_ps(sv(dw * ab_g2.d, sc[4], sc[5]), _mm256_cvtepi32_ps(_mm256_sub_epi32(dpbusd256_u8s8(q2, as2), _mm256_slli_epi32(dpbusd256_u8s8(ones, as2), 5))), acc);
            acc = _mm256_fmadd_ps(sv(dw * ab_g3.d, sc[6], sc[7]), _mm256_cvtepi32_ps(_mm256_sub_epi32(dpbusd256_u8s8(q3, as3), _mm256_slli_epi32(dpbusd256_u8s8(ones, as3), 5))), acc);
        }
    }
    return simd::hsum_avx2(acc);
}

inline void dot4_q8_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    __m128 corr = _mm_setzero_ps();
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
    const __m256i sign80 = _mm256_set1_epi8(static_cast<char>(0x80));
#endif

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 34;
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
        __m128 dw4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0,
            static_cast<short>(dh3), static_cast<short>(dh2),
            static_cast<short>(dh1), static_cast<short>(dh0)));

#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
        corr = _mm_fnmadd_ps(dw4, _mm_set1_ps(ab[b].d_sum128), corr);
        __m128 scale4 = _mm_mul_ps(dw4, _mm_set1_ps(ab[b].d));
        alignas(16) float sc[4];
        _mm_store_ps(sc, scale4);
        __m256i as8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs));
        auto step = [&](const std::uint8_t* bp, float s, __m256& acc) {
            __m256i wu8 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2)), sign80);
            __m256i dp  = dpbusd256_u8s8(wu8, as8);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(dp), acc);
        };
        step(p0, sc[0], acc0);
        step(p1, sc[1], acc1);
        step(p2, sc[2], acc2);
        step(p3, sc[3], acc3);
#else
        __m128 scale4 = _mm_mul_ps(dw4, _mm_set1_ps(ab[b].d));
        alignas(16) float sc[4];
        _mm_store_ps(sc, scale4);
        __m256i a_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ab[b].qs)));
        __m256i a_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ab[b].qs + 16)));
        auto step = [&](const std::uint8_t* bp, float s, __m256& acc) {
            __m256i w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2)));
            __m256i w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18)));
            __m256i dp   = _mm256_add_epi32(_mm256_madd_epi16(w_lo, a_lo), _mm256_madd_epi16(w_hi, a_hi));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(dp), acc);
        };
        step(p0, sc[0], acc0);
        step(p1, sc[1], acc1);
        step(p2, sc[2], acc2);
        step(p3, sc[3], acc3);
#endif
    }

    alignas(16) float c4[4];
    _mm_store_ps(c4, corr);
    out[0] = simd::hsum_avx2(acc0) + c4[0] + (bias4 ? bias4[0] : 0.0f);
    out[1] = simd::hsum_avx2(acc1) + c4[1] + (bias4 ? bias4[1] : 0.0f);
    out[2] = simd::hsum_avx2(acc2) + c4[2] + (bias4 ? bias4[2] : 0.0f);
    out[3] = simd::hsum_avx2(acc3) + c4[3] + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q8_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
    const __m256i sign80 = _mm256_set1_epi8(static_cast<char>(0x80));
    for (std::size_t b = 0; b < nb; ++b, bp += 34) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
        float dw = fp16_to_f32(dh);
        corr -= dw * ab[b].d_sum128;
        __m256i wu8 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2)), sign80);
        __m256i dp  = dpbusd256_u8s8(wu8, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab[b].d), _mm256_cvtepi32_ps(dp), acc);
    }
#else
    for (std::size_t b = 0; b < nb; ++b, bp += 34) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
        float dw = fp16_to_f32(dh);
        __m256i a_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ab[b].qs)));
        __m256i a_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ab[b].qs + 16)));
        __m256i w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2)));
        __m256i w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18)));
        __m256i dp   = _mm256_add_epi32(_mm256_madd_epi16(w_lo, a_lo), _mm256_madd_epi16(w_hi, a_hi));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * ab[b].d), _mm256_cvtepi32_ps(dp), acc);
    }
#endif
    return simd::hsum_avx2(acc) + corr;
}
#elif defined(__ARM_NEON) || defined(__aarch64__)
inline void dot4_q4_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

    auto block_dot = [&](const std::uint8_t* bp, int8x16_t as0, int8x16_t as1) noexcept -> std::int32_t {
        uint8x16_t raw = vld1q_u8(bp + 2);
        uint8x16_t lo  = vandq_u8(raw, m0f);
        uint8x16_t hi  = vshrq_n_u8(raw, 4);
#  if defined(__ARM_FEATURE_MATMUL_INT8)
        int32x4_t iacc = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), lo, as0), hi, as1);
        return vaddvq_s32(iacc);
#  elif defined(__ARM_FEATURE_DOTPROD)
        int32x4_t iacc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(lo), as0),
                                   vreinterpretq_s8_u8(hi), as1);
        return vaddvq_s32(iacc);
#  else
        int8x16_t w0 = vreinterpretq_s8_u8(lo), w1 = vreinterpretq_s8_u8(hi);
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(as0));
        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(as0));
        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(as1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(as1));
        int32x4_t iacc = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#    if defined(__aarch64__)
        return vaddvq_s32(iacc);
#    else
        int64x2_t p64 = vpaddlq_s32(iacc);
        return static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
    };

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 18;
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;
        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
        float dw0 = fp16_to_f32(dh0), dw1 = fp16_to_f32(dh1), dw2 = fp16_to_f32(dh2), dw3 = fp16_to_f32(dh3);
        corr0 -= dw0 * ab[b].d_sum8; corr1 -= dw1 * ab[b].d_sum8;
        corr2 -= dw2 * ab[b].d_sum8; corr3 -= dw3 * ab[b].d_sum8;
        int8x16_t as0 = vld1q_s8(ab[b].qs);
        int8x16_t as1 = vld1q_s8(ab[b].qs + 16);
        acc0 += (dw0 * ab[b].d) * static_cast<float>(block_dot(p0, as0, as1));
        acc1 += (dw1 * ab[b].d) * static_cast<float>(block_dot(p1, as0, as1));
        acc2 += (dw2 * ab[b].d) * static_cast<float>(block_dot(p2, as0, as1));
        acc3 += (dw3 * ab[b].d) * static_cast<float>(block_dot(p3, as0, as1));
    }
    out[0] = acc0 + corr0 + (bias4 ? bias4[0] : 0.0f);
    out[1] = acc1 + corr1 + (bias4 ? bias4[1] : 0.0f);
    out[2] = acc2 + corr2 + (bias4 ? bias4[2] : 0.0f);
    out[3] = acc3 + corr3 + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q4_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f, corr = 0.0f;
    for (std::size_t b = 0; b < nb; ++b, bp += 18) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
        float dw = fp16_to_f32(dh);
        corr -= dw * ab[b].d_sum8;
        uint8x16_t raw = vld1q_u8(bp + 2);
        uint8x16_t lo  = vandq_u8(raw, m0f);
        uint8x16_t hi  = vshrq_n_u8(raw, 4);
        int8x16_t as0 = vld1q_s8(ab[b].qs), as1 = vld1q_s8(ab[b].qs + 16);
        std::int32_t id = 0;
#  if defined(__ARM_FEATURE_MATMUL_INT8)
        id = vaddvq_s32(vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), lo, as0), hi, as1));
#  elif defined(__ARM_FEATURE_DOTPROD)
        id = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(lo), as0),
                                  vreinterpretq_s8_u8(hi), as1));
#  else
        int16x8_t p0 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(lo)), vget_low_s8(as0));
        p0 = vmlal_s8(p0, vget_high_s8(vreinterpretq_s8_u8(lo)), vget_high_s8(as0));
        int16x8_t p1 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(hi)), vget_low_s8(as1));
        p1 = vmlal_s8(p1, vget_high_s8(vreinterpretq_s8_u8(hi)), vget_high_s8(as1));
        int32x4_t iacc = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#    if defined(__aarch64__)
        id = vaddvq_s32(iacc);
#    else
        int64x2_t p64 = vpaddlq_s32(iacc);
        id = static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
        acc += (dw * ab[b].d) * static_cast<float>(id);
    }
    return acc + corr;
}

inline void dot4_q8_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    auto block_dot = [](const std::uint8_t* bp, int8x16_t as0, int8x16_t as1) noexcept -> std::int32_t {
        int8x16_t w0 = vld1q_s8(reinterpret_cast<const std::int8_t*>(bp + 2));
        int8x16_t w1 = vld1q_s8(reinterpret_cast<const std::int8_t*>(bp + 18));
#  if defined(__ARM_FEATURE_DOTPROD)
        return vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, as0), w1, as1));
#  else
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(as0));
        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(as0));
        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(as1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(as1));
        int32x4_t iacc = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#    if defined(__aarch64__)
        return vaddvq_s32(iacc);
#    else
        int64x2_t p64 = vpaddlq_s32(iacc);
        return static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
    };
    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 34;
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;
        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
        int8x16_t as0 = vld1q_s8(ab[b].qs), as1 = vld1q_s8(ab[b].qs + 16);
        acc0 += (fp16_to_f32(dh0) * ab[b].d) * static_cast<float>(block_dot(p0, as0, as1));
        acc1 += (fp16_to_f32(dh1) * ab[b].d) * static_cast<float>(block_dot(p1, as0, as1));
        acc2 += (fp16_to_f32(dh2) * ab[b].d) * static_cast<float>(block_dot(p2, as0, as1));
        acc3 += (fp16_to_f32(dh3) * ab[b].d) * static_cast<float>(block_dot(p3, as0, as1));
    }
    out[0] = acc0 + (bias4 ? bias4[0] : 0.0f);
    out[1] = acc1 + (bias4 ? bias4[1] : 0.0f);
    out[2] = acc2 + (bias4 ? bias4[2] : 0.0f);
    out[3] = acc3 + (bias4 ? bias4[3] : 0.0f);
}

inline float dot1_q8_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b, bp += 34) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
        int8x16_t as0 = vld1q_s8(ab[b].qs), as1 = vld1q_s8(ab[b].qs + 16);
        int8x16_t w0  = vld1q_s8(reinterpret_cast<const std::int8_t*>(bp + 2));
        int8x16_t w1  = vld1q_s8(reinterpret_cast<const std::int8_t*>(bp + 18));
        std::int32_t id = 0;
#  if defined(__ARM_FEATURE_DOTPROD)
        id = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, as0), w1, as1));
#  else
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(as0));
        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(as0));
        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(as1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(as1));
        int32x4_t iacc = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#    if defined(__aarch64__)
        id = vaddvq_s32(iacc);
#    else
        int64x2_t p64 = vpaddlq_s32(iacc);
        id = static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
        acc += (fp16_to_f32(dh) * ab[b].d) * static_cast<float>(id);
    }
    return acc;
}
#endif

} // namespace vnni

// ============================================================================
// Zero-Copy Single-Row Dequantization to BF16 (used for quantized TokenEmbedding)
// ============================================================================
inline void dequantize_row_to_bf16(const QuantLinearWeight& W, std::size_t row_idx, bf16* __restrict out) noexcept {
    const std::size_t K = W.cols;
    (void)K;
    switch (W.format) {
        case WeightFormat::BF16: {
            const bf16* src = reinterpret_cast<const bf16*>(W.ptr) + row_idx * K;
            if (W.tensor_scale == 1.0f && W.row_scales == nullptr) {
                std::memcpy(out, src, K * sizeof(bf16));
            } else {
                float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
                for (std::size_t k = 0; k < K; ++k) out[k] = bf16::from_float(src[k].to_float() * sc);
            }
            return;
        }
        case WeightFormat::BF16_PACKED: {
            const std::size_t nr = (W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const bf16* panel = reinterpret_cast<const bf16*>(W.ptr) + p * K * nr;
            for (std::size_t k = 0; k < K; ++k) out[k] = panel[k * nr + off];
            return;
        }
        case WeightFormat::BF16_VNNI2: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 8;
            const std::size_t k_pairs = (K + 1) / 2;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const bf16* panel = reinterpret_cast<const bf16*>(W.ptr) + p * k_pairs * nr * 2;
            for (std::size_t kp = 0; kp < k_pairs; ++kp) {
                const std::size_t k0 = kp * 2;
                const bf16* bp = panel + kp * (nr * 2) + off * 2;
                out[k0] = bp[0];
                if (k0 + 1 < K) out[k0 + 1] = bp[1];
            }
            return;
        }
        case WeightFormat::F32_PACKED: {
            const std::size_t nr = (W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const float* panel = reinterpret_cast<const float*>(W.ptr) + p * K * nr;
            for (std::size_t k = 0; k < K; ++k) out[k] = bf16::from_float(panel[k * nr + off]);
            return;
        }
        case WeightFormat::F16: {
            const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(W.ptr) + row_idx * K;
            for (std::size_t k = 0; k < K; ++k) out[k] = bf16::from_float(fp16_to_f32(src[k]));
            return;
        }
        case WeightFormat::F32: {
            const float* src = reinterpret_cast<const float*>(W.ptr) + row_idx * K;
            simd::f32_to_bf16_row(src, out, K);
            return;
        }
        case WeightFormat::FP8_E4M3: {
            const auto& lut = fp8_e4m3_lut();
            const std::uint8_t* src = W.ptr + row_idx * K;
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            for (std::size_t k = 0; k < K; ++k) out[k] = bf16::from_float(lut[src[k]] * sc);
            return;
        }
        case WeightFormat::INT8_SCALED: {
            const std::int8_t* src = reinterpret_cast<const std::int8_t*>(W.ptr) + row_idx * K;
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            for (std::size_t k = 0; k < K; ++k) out[k] = bf16::from_float(static_cast<float>(src[k]) * sc);
            return;
        }
        case WeightFormat::GGUF_Q8_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 34;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 34) {
                std::uint16_t d_h = 0;
                std::memcpy(&d_h, bp, 2);
                float d = fp16_to_f32(d_h);
                const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = bf16::from_float(d * static_cast<float>(qs[j]));
            }
            return;
        }
        case WeightFormat::Q8_VNNI4: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 16;
            const std::size_t nb = K / 32;
            const std::size_t blk_bytes = pack::q8_vnni4_block_bytes(nr);
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const std::uint8_t* panel = W.ptr + p * nb * blk_bytes;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = panel + b * blk_bytes;
                float d = reinterpret_cast<const float*>(bp)[off];
                const std::uint8_t* qs = bp + nr * sizeof(float);
                for (std::size_t q = 0; q < 8; ++q) {
                    const std::uint8_t* qb = qs + q * (nr * 4) + off * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        out[b * 32 + q * 4 + j] = bf16::from_float(d * static_cast<float>(static_cast<int>(qb[j]) - 128));
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q4_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 18;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t d_h = 0;
                std::memcpy(&d_h, bp, 2);
                float d = fp16_to_f32(d_h);
                const std::uint8_t* qs = bp + 2;
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = bf16::from_float(d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8));
                    out[b * 32 + j + 16] = bf16::from_float(d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8));
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q4_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 144;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 144) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qs = bp + 16;
                bf16* ob = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        ob[j + l]      = bf16::from_float(d1 * static_cast<float>(qs[l] & 0x0Fu) - min1);
                        ob[j + 32 + l] = bf16::from_float(d2 * static_cast<float>(qs[l] >> 4)    - min2);
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q5_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 22;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 22) {
                std::uint16_t d_h = 0;
                std::uint32_t qh = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&qh, bp + 2, 4);
                const float d = fp16_to_f32(d_h);
                const std::uint8_t* qs = bp + 6;
                bf16* ob = out + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    const int q0  = (static_cast<int>(qs[j] & 0x0Fu) | xh0) - 16;
                    const int q1  = (static_cast<int>(qs[j] >> 4)    | xh1) - 16;
                    ob[j]      = bf16::from_float(d * static_cast<float>(q0));
                    ob[j + 16] = bf16::from_float(d * static_cast<float>(q1));
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q5_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 176;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 176) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qh = bp + 16;
                const std::uint8_t* qs = bp + 48;
                bf16* ob = out + b * 256;
                int is = 0;
                std::uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        int q1 = (qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        int q2 = (qs[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                        ob[j + l]      = bf16::from_float(d1 * static_cast<float>(q1) - min1);
                        ob[j + 32 + l] = bf16::from_float(d2 * static_cast<float>(q2) - min2);
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q6_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 210;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 210) {
                const std::uint8_t* ql = bp;
                const std::uint8_t* qh = bp + 128;
                const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192);
                std::uint16_t d_h = 0;
                std::memcpy(&d_h, bp + 208, 2);
                float d = fp16_to_f32(d_h);
                bf16* ob = out + b * 256;
                for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8, ob += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        ob[l + 0]  = bf16::from_float(d * sc[is + 0] * q1);
                        ob[l + 32] = bf16::from_float(d * sc[is + 2] * q2);
                        ob[l + 64] = bf16::from_float(d * sc[is + 4] * q3);
                        ob[l + 96] = bf16::from_float(d * sc[is + 6] * q4);
                    }
                }
            }
            return;
        }
        default:
            for (std::size_t k = 0; k < K; ++k) out[k] = bf16{};
    }
}

// ============================================================================
// AVX-512 / AVX2 Vectorized Single-Row Dot Product: dot(a[K], W[row_idx, K])
// ============================================================================
inline float dot_f32_quant_row(const float* __restrict a,
                               const QuantLinearWeight& W,
                               std::size_t row_idx) noexcept
{
    const std::size_t K = W.cols;
    (void)K;
    switch (W.format) {
        case WeightFormat::BF16: {
            const bf16* wr = reinterpret_cast<const bf16*>(W.ptr) + row_idx * K;
            float s = 0.0f;
            std::size_t k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), simd::widen_bf16_16(wr + k), acc);
            s = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), simd::widen_bf16_8(wr + k), acc);
            s = simd::hsum_avx2(acc);
#endif
            for (; k < K; ++k) s += a[k] * wr[k].to_float();
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            return s * sc;
        }

        case WeightFormat::BF16_PACKED: {
            const std::size_t nr = (W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const bf16* panel = reinterpret_cast<const bf16*>(W.ptr) + p * K * nr;
            float s = 0.0f;
            for (std::size_t k = 0; k < K; ++k) s += a[k] * panel[k * nr + off].to_float();
            return s;
        }
        case WeightFormat::BF16_VNNI2: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 8;
            const std::size_t k_pairs = (K + 1) / 2;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const bf16* panel = reinterpret_cast<const bf16*>(W.ptr) + p * k_pairs * nr * 2;
            float s = 0.0f;
            for (std::size_t kp = 0; kp < k_pairs; ++kp) {
                const std::size_t k0 = kp * 2;
                const bf16* bp = panel + kp * (nr * 2) + off * 2;
                s += a[k0] * bp[0].to_float();
                if (k0 + 1 < K) s += a[k0 + 1] * bp[1].to_float();
            }
            return s;
        }
        case WeightFormat::F32_PACKED: {
            const std::size_t nr = (W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const float* panel = reinterpret_cast<const float*>(W.ptr) + p * K * nr;
            float s = 0.0f;
            for (std::size_t k = 0; k < K; ++k) s += a[k] * panel[k * nr + off];
            return s;
        }
        case WeightFormat::F16: {
            const std::uint16_t* wr = reinterpret_cast<const std::uint16_t*>(W.ptr) + row_idx * K;
            float s = 0.0f;
            std::size_t k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k));
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(raw), acc);
            }
            s = simd::hsum_avx512(acc);
#elif defined(__AVX2__) && defined(__F16C__)
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_cvtph_ps(raw), acc);
            }
            s = simd::hsum_avx2(acc);
#endif
            for (; k < K; ++k) s += a[k] * fp16_to_f32(wr[k]);
            return s;
        }

        case WeightFormat::F32: {
            const float* wr = reinterpret_cast<const float*>(W.ptr) + row_idx * K;
            float s = 0.0f;
            std::size_t k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(wr + k), acc);
            s = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(wr + k), acc);
            s = simd::hsum_avx2(acc);
#endif
            for (; k < K; ++k) s += a[k] * wr[k];
            return s;
        }

        case WeightFormat::FP8_E4M3: {
            const auto& lut = fp8_e4m3_lut();
            const std::uint8_t* wr = W.ptr + row_idx * K;
            float s = 0.0f;
            std::size_t k = 0;
#if defined(__AVX2__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                alignas(32) float w0[8], w1[8];
                for (int j = 0; j < 8; ++j) w0[j] = lut[wr[k + j]];
                for (int j = 0; j < 8; ++j) w1[j] = lut[wr[k + 8 + j]];
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),     _mm256_load_ps(w0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_load_ps(w1), acc1);
            }
            s = simd::hsum_avx2(_mm256_add_ps(acc0, acc1));
#endif
            for (; k < K; ++k) s += a[k] * lut[wr[k]];
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            return s * sc;
        }

        case WeightFormat::INT8_SCALED: {
            const std::int8_t* wr = reinterpret_cast<const std::int8_t*>(W.ptr) + row_idx * K;
            float s = 0.0f;
            std::size_t k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k));
                __m512  wf  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw));
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), wf, acc);
            }
            s = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + k));
                __m256  wf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), wf, acc);
            }
            s = simd::hsum_avx2(acc);
#endif
            for (; k < K; ++k) s += a[k] * static_cast<float>(wr[k]);
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            return s * sc;
        }

        case WeightFormat::Q8_VNNI4: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 16;
            const std::size_t nb = K / 32;
            const std::size_t blk_bytes = pack::q8_vnni4_block_bytes(nr);
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const std::uint8_t* panel = W.ptr + p * nb * blk_bytes;
            float total = 0.0f;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = panel + b * blk_bytes;
                float d = reinterpret_cast<const float*>(bp)[off];
                const std::uint8_t* qs = bp + nr * sizeof(float);
                float bsum = 0.0f;
                for (std::size_t q = 0; q < 8; ++q) {
                    const std::uint8_t* qb = qs + q * (nr * 4) + off * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        bsum += a[b * 32 + q * 4 + j] * static_cast<float>(static_cast<int>(qb[j]) - 128);
                    }
                }
                total += d * bsum;
            }
            return total;
        }

        case WeightFormat::GGUF_Q8_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 34;
#if defined(__AVX512F__)
            __m512 total_v = _mm512_setzero_ps();
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 34) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                __m512 vd = _mm512_set1_ps(fp16_to_f32(d_h));
                const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
                const float* ab = a + b * 32;
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs))));
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16))));
                __m512 bsum = _mm512_fmadd_ps(_mm512_loadu_ps(ab), w0, _mm512_mul_ps(_mm512_loadu_ps(ab + 16), w1));
                total_v = _mm512_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx512(total_v);
#elif defined(__AVX2__)
            __m256 total_v = _mm256_setzero_ps();
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 34) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                __m256 vd = _mm256_set1_ps(fp16_to_f32(d_h));
                const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
                const float* ab = a + b * 32;
                __m256 bsum = _mm256_setzero_ps();
                for (int j = 0; j < 32; j += 8) {
                    __m128i r8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + j));
                    bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + j), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r8)), bsum);
                }
                total_v = _mm256_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx2(total_v);
#else
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 34) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                float d = fp16_to_f32(d_h);
                const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
                const float* ab = a + b * 32;
                float bs = 0.0f;
                for (int j = 0; j < 32; ++j) bs += ab[j] * static_cast<float>(qs[j]);
                total += d * bs;
            }
            return total;
#endif
        }

        case WeightFormat::GGUF_Q4_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 18;
#if defined(__AVX512F__)
            __m512 total_v = _mm512_setzero_ps();
            const __m128i m0f   = _mm_set1_epi8(0x0F);
            const __m128i eight = _mm_set1_epi8(8);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                __m512 vd = _mm512_set1_ps(fp16_to_f32(d_h));
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), eight);
                __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), eight);
                const float* ab = a + b * 32;
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
                __m512 bsum = _mm512_fmadd_ps(_mm512_loadu_ps(ab), w0, _mm512_mul_ps(_mm512_loadu_ps(ab + 16), w1));
                total_v = _mm512_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx512(total_v);
#elif defined(__AVX2__)
            __m256 total_v = _mm256_setzero_ps();
            const __m128i m0f   = _mm_set1_epi8(0x0F);
            const __m128i eight = _mm_set1_epi8(8);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                __m256 vd = _mm256_set1_ps(fp16_to_f32(d_h));
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), eight);
                __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), eight);
                const float* ab = a + b * 32;
                __m256 bsum = _mm256_mul_ps(_mm256_loadu_ps(ab),      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)));
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 8),  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), bsum);
                total_v = _mm256_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx2(total_v);
#else
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp, 2);
                float d = fp16_to_f32(d_h);
                const std::uint8_t* qs = bp + 2;
                const float* ab = a + b * 32;
                float bs = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    bs += ab[j] * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8)
                        + ab[j + 16] * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
                }
                total += d * bs;
            }
            return total;
#endif
        }

        case WeightFormat::GGUF_Q4_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 144;
#if defined(__AVX512F__)
            __m512 total_v = _mm512_setzero_ps();
            const __m128i m0f = _mm_set1_epi8(0x0F);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 144) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2); std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qs = bp + 16;
                const float* ab = a + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    __m512 a0 = _mm512_loadu_ps(ab + j),      a1 = _mm512_loadu_ps(ab + j + 16);
                    __m512 a2 = _mm512_loadu_ps(ab + j + 32), a3 = _mm512_loadu_ps(ab + j + 48);
                    __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
                    __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
                    __m512 q_lo0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw0, m0f)));
                    __m512 q_lo1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, m0f)));
                    __m512 q_hi0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)));
                    __m512 q_hi1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)));
                    __m512 dot1 = _mm512_fmadd_ps(a0, q_lo0, _mm512_mul_ps(a1, q_lo1));
                    __m512 dot2 = _mm512_fmadd_ps(a2, q_hi0, _mm512_mul_ps(a3, q_hi1));
                    total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc1), dot1, total_v);
                    total_v = _mm512_fnmadd_ps(_mm512_set1_ps(dmin * m1), _mm512_add_ps(a0, a1), total_v);
                    total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc2), dot2, total_v);
                    total_v = _mm512_fnmadd_ps(_mm512_set1_ps(dmin * m2), _mm512_add_ps(a2, a3), total_v);
                }
            }
            return simd::hsum_avx512(total_v);
#elif defined(__AVX2__)
            __m256 total_v = _mm256_setzero_ps();
            const __m128i m0f = _mm_set1_epi8(0x0F);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 144) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2); std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qs = bp + 16;
                const float* ab = a + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    __m256 dot1 = _mm256_setzero_ps(), asum1 = _mm256_setzero_ps();
                    __m256 dot2 = _mm256_setzero_ps(), asum2 = _mm256_setzero_ps();
                    for (int sub = 0; sub < 32; sub += 8) {
                        __m128i r8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + sub));
                        __m256 al1  = _mm256_loadu_ps(ab + j + sub);
                        __m256 al2  = _mm256_loadu_ps(ab + j + 32 + sub);
                        asum1 = _mm256_add_ps(asum1, al1);
                        asum2 = _mm256_add_ps(asum2, al2);
                        dot1 = _mm256_fmadd_ps(al1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(r8, m0f))), dot1);
                        dot2 = _mm256_fmadd_ps(al2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r8, 4), m0f))), dot2);
                    }
                    total_v = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1), dot1, total_v);
                    total_v = _mm256_fnmadd_ps(_mm256_set1_ps(dmin * m1), asum1, total_v);
                    total_v = _mm256_fmadd_ps(_mm256_set1_ps(d * sc2), dot2, total_v);
                    total_v = _mm256_fnmadd_ps(_mm256_set1_ps(dmin * m2), asum2, total_v);
                }
            }
            return simd::hsum_avx2(total_v);
#else
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 144) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2); std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qs = bp + 16;
                const float* ab = a + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1, d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>(qs[l] & 0x0Fu) - min1);
                        total += ab[j + 32 + l] * (d2 * static_cast<float>(qs[l] >> 4)    - min2);
                    }
                }
            }
            return total;
#endif
        }

        case WeightFormat::GGUF_Q5_0: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 22;
#if defined(__AVX512F__)
            __m512 total_v = _mm512_setzero_ps();
            const __m128i m0f      = _mm_set1_epi8(0x0F);
            const __m128i sixteen  = _mm_set1_epi8(16);
            const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
            const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
            const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 22) {
                std::uint16_t d_h = 0;
                std::uint32_t qh = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&qh, bp + 2, 4);
                __m512 vd   = _mm512_set1_ps(fp16_to_f32(d_h));
                __m128i vqh = _mm_cvtsi32_si128(static_cast<int>(qh));
                __m128i h0  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_lo), bit_mask), bit_mask), sixteen);
                __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_hi), bit_mask), bit_mask), sixteen);
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
                __m128i lo  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, m0f), h0), sixteen);
                __m128i hi  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), h1), sixteen);
                const float* ab = a + b * 32;
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
                __m512 bsum = _mm512_fmadd_ps(_mm512_loadu_ps(ab), w0, _mm512_mul_ps(_mm512_loadu_ps(ab + 16), w1));
                total_v = _mm512_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx512(total_v);
#elif defined(__AVX2__)
            __m256 total_v = _mm256_setzero_ps();
            const __m128i m0f      = _mm_set1_epi8(0x0F);
            const __m128i sixteen  = _mm_set1_epi8(16);
            const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
            const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
            const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 22) {
                std::uint16_t d_h = 0;
                std::uint32_t qh = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&qh, bp + 2, 4);
                __m256 vd   = _mm256_set1_ps(fp16_to_f32(d_h));
                __m128i vqh = _mm_cvtsi32_si128(static_cast<int>(qh));
                __m128i h0  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_lo), bit_mask), bit_mask), sixteen);
                __m128i h1  = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_hi), bit_mask), bit_mask), sixteen);
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
                __m128i lo  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, m0f), h0), sixteen);
                __m128i hi  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), h1), sixteen);
                const float* ab = a + b * 32;
                __m256 bsum = _mm256_mul_ps(_mm256_loadu_ps(ab),      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)));
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 8),  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), bsum);
                bsum = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), bsum);
                total_v = _mm256_fmadd_ps(vd, bsum, total_v);
            }
            return simd::hsum_avx2(total_v);
#else
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 22) {
                std::uint16_t d_h = 0;
                std::uint32_t qh = 0;
                std::memcpy(&d_h, bp, 2);
                std::memcpy(&qh, bp + 2, 4);
                const float d = fp16_to_f32(d_h);
                const std::uint8_t* qs = bp + 6;
                const float* ab = a + b * 32;
                float blk_sum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    const int q0  = (static_cast<int>(qs[j] & 0x0Fu) | xh0) - 16;
                    const int q1  = (static_cast<int>(qs[j] >> 4)    | xh1) - 16;
                    blk_sum += ab[j] * static_cast<float>(q0) + ab[j + 16] * static_cast<float>(q1);
                }
                total += d * blk_sum;
            }
            return total;
#endif
        }

        case WeightFormat::GGUF_Q5_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 176;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 176) {
                std::uint16_t d_h = 0, dmin_h = 0;
                std::memcpy(&d_h, bp, 2); std::memcpy(&dmin_h, bp + 2, 2);
                float d = fp16_to_f32(d_h), dmin = fp16_to_f32(dmin_h);
                const std::uint8_t* sc = bp + 4;
                const std::uint8_t* qh = bp + 16;
                const std::uint8_t* qs = bp + 48;
                const float* ab = a + b * 256;
                int is = 0;
                std::uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1, d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        int q1 = (qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        int q2 = (qs[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                        total += ab[j + l]      * (d1 * static_cast<float>(q1) - min1);
                        total += ab[j + 32 + l] * (d2 * static_cast<float>(q2) - min2);
                    }
                }
            }
            return total;
        }

        case WeightFormat::GGUF_Q6_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 210;
#if defined(__AVX512F__)
            __m512 total_v = _mm512_setzero_ps();
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i m03 = _mm_set1_epi8(0x03);
            const __m128i m30 = _mm_set1_epi8(0x30);
            const __m128i c32 = _mm_set1_epi8(32);
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 210) {
                const std::uint8_t* ql = bp;
                const std::uint8_t* qh = bp + 128;
                const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192);
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp + 208, 2);
                float d = fp16_to_f32(d_h);
                const float* ab = a + b * 256;
                for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8, ab += 128) {
                    for (int is = 0; is < 2; ++is) {
                        int l0 = is * 16;
                        __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l0));
                        __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l0 + 32));
                        __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l0));
                        __m128i q1  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, m0f), _mm_slli_epi16(_mm_and_si128(qh0, m03), 4)), c32);
                        __m128i q2  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, m0f), _mm_and_si128(_mm_slli_epi16(qh0, 2), m30)), c32);
                        __m128i q3  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f), _mm_and_si128(qh0, m30)), c32);
                        __m128i q4  = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f), _mm_and_si128(_mm_srli_epi16(qh0, 2), m30)), c32);
                        total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[is + 0]), _mm512_mul_ps(_mm512_loadu_ps(ab + l0),      _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1))), total_v);
                        total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[is + 2]), _mm512_mul_ps(_mm512_loadu_ps(ab + l0 + 32), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2))), total_v);
                        total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[is + 4]), _mm512_mul_ps(_mm512_loadu_ps(ab + l0 + 64), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3))), total_v);
                        total_v = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[is + 6]), _mm512_mul_ps(_mm512_loadu_ps(ab + l0 + 96), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q4))), total_v);
                    }
                }
            }
            return simd::hsum_avx512(total_v);
#else
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 210) {
                const std::uint8_t* ql = bp;
                const std::uint8_t* qh = bp + 128;
                const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192);
                std::uint16_t d_h = 0; std::memcpy(&d_h, bp + 208, 2);
                float d = fp16_to_f32(d_h);
                const float* ab = a + b * 256;
                for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8, ab += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        total += ab[l + 0]  * (d * sc[is + 0] * q1)
                               + ab[l + 32] * (d * sc[is + 2] * q2)
                               + ab[l + 64] * (d * sc[is + 4] * q3)
                               + ab[l + 96] * (d * sc[is + 6] * q4);
                    }
                }
            }
            return total;
#endif
        }

        default: return 0.0f;
    }
}

namespace detail {

#if defined(__AVX512F__)
// Register-blocked MRx4 quantized tile (MR=1 for GEMV, MR=2/4 for Prefill & Speculative Verify!):
// Unpacks each Q4_0 / Q8_0 block of 4 weight rows ONCE and FMA-accumulates across MR tokens!
template <std::size_t MR>
inline void gemm_q4_0_mr_nr4(
    float* __restrict c_out, std::size_t ldc,
    const float* __restrict a_wide, std::size_t K,
    const std::uint8_t* __restrict w_row0, std::size_t stride,
    const float* bias4) noexcept
{
    const std::size_t nb = K / 32;
    const __m128i m0f   = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m512 acc[MR][4];
    for (std::size_t m = 0; m < MR; ++m)
        for (std::size_t r = 0; r < 4; ++r)
            acc[m][r] = _mm512_setzero_ps();

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 18;
        __m512 w0[4], w1[4];
        for (std::size_t r = 0; r < 4; ++r) {
            const std::uint8_t* bp = w_row0 + r * stride + boff;
            std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
            __m512 vd = _mm512_set1_ps(fp16_to_f32(dh));
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
            w0[r] = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(raw, m0f), eight))));
            w1[r] = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), eight))));
        }
        for (std::size_t m = 0; m < MR; ++m) {
            const float* am = a_wide + m * K + b * 32;
            __m512 a0 = _mm512_loadu_ps(am);
            __m512 a1 = _mm512_loadu_ps(am + 16);
            for (std::size_t r = 0; r < 4; ++r) {
                acc[m][r] = _mm512_fmadd_ps(a0, w0[r], acc[m][r]);
                acc[m][r] = _mm512_fmadd_ps(a1, w1[r], acc[m][r]);
            }
        }
    }
    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t r = 0; r < 4; ++r) {
            c_out[m * ldc + r] = simd::hsum_avx512(acc[m][r]) + (bias4 ? bias4[r] : 0.0f);
        }
    }
}

template <std::size_t MR>
inline void gemm_q8_0_mr_nr4(
    float* __restrict c_out, std::size_t ldc,
    const float* __restrict a_wide, std::size_t K,
    const std::uint8_t* __restrict w_row0, std::size_t stride,
    const float* bias4) noexcept
{
    const std::size_t nb = K / 32;
    __m512 acc[MR][4];
    for (std::size_t m = 0; m < MR; ++m)
        for (std::size_t r = 0; r < 4; ++r)
            acc[m][r] = _mm512_setzero_ps();

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 34;
        __m512 w0[4], w1[4];
        for (std::size_t r = 0; r < 4; ++r) {
            const std::uint8_t* bp = w_row0 + r * stride + boff;
            std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
            __m512 vd = _mm512_set1_ps(fp16_to_f32(dh));
            const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(bp + 2);
            w0[r] = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)))));
            w1[r] = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16)))));
        }
        for (std::size_t m = 0; m < MR; ++m) {
            const float* am = a_wide + m * K + b * 32;
            __m512 a0 = _mm512_loadu_ps(am);
            __m512 a1 = _mm512_loadu_ps(am + 16);
            for (std::size_t r = 0; r < 4; ++r) {
                acc[m][r] = _mm512_fmadd_ps(a0, w0[r], acc[m][r]);
                acc[m][r] = _mm512_fmadd_ps(a1, w1[r], acc[m][r]);
            }
        }
    }
    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t r = 0; r < 4; ++r) {
            c_out[m * ldc + r] = simd::hsum_avx512(acc[m][r]) + (bias4 ? bias4[r] : 0.0f);
        }
    }
}
#endif

} // namespace detail

// ============================================================================
// 4-Row (NR=4) Register-Blocked Exact FP32 Quantized GEMV Microkernel:
// Loads activation vector `a[K]` ONCE into ZMM/YMM registers and computes
// 4 output rows `W[row0 .. row0+3, K]` simultaneously!
// ============================================================================
inline void dot4_f32_quant_rows(const float* __restrict a,
                                const QuantLinearWeight& W,
                                std::size_t row0,
                                const float* bias4,
                                float out[4]) noexcept
{
    const std::size_t K = W.cols;
    (void)K;
#if defined(__AVX512F__)
    if (W.is_pure_bf16()) {
        micro::gemv_nt_micro_f32_bf16<4>(out, a, reinterpret_cast<const bf16*>(W.ptr) + row0 * K, K, K, bias4, false, 0);
        return;
    }
    if (W.format == WeightFormat::GGUF_Q8_0) {
        const std::size_t stride = (K / 32) * 34;
        detail::gemm_q8_0_mr_nr4<1>(out, 4, a, K, W.ptr + row0 * stride, stride, bias4);
        return;
    }
    if (W.format == WeightFormat::GGUF_Q4_0) {
        const std::size_t stride = (K / 32) * 18;
        detail::gemm_q4_0_mr_nr4<1>(out, 4, a, K, W.ptr + row0 * stride, stride, bias4);
        return;
    }
    if (W.format == WeightFormat::GGUF_Q4_K) {
        const std::size_t nb = K / 256;
        const std::size_t stride = nb * 144;
        const std::uint8_t* r0 = W.ptr + row0 * stride;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
            const float* ab = a + b * 256;
            const std::size_t boff = b * 144;
            float d_arr[4], dm_arr[4];
            for (int r = 0; r < 4; ++r) {
                std::uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh,  r0 + r * stride + boff,     2);
                std::memcpy(&dmh, r0 + r * stride + boff + 2, 2);
                d_arr[r]  = fp16_to_f32(dh);
                dm_arr[r] = fp16_to_f32(dmh);
            }
            int is = 0;
            for (int j = 0; j < 256; j += 64, is += 2) {
                __m512 a0 = _mm512_loadu_ps(ab + j),      a1 = _mm512_loadu_ps(ab + j + 16);
                __m512 a2 = _mm512_loadu_ps(ab + j + 32), a3 = _mm512_loadu_ps(ab + j + 48);
                __m512 asum1 = _mm512_add_ps(a0, a1);
                __m512 asum2 = _mm512_add_ps(a2, a3);
                auto step_sub = [&](int r, __m512& acc) {
                    const std::uint8_t* bp = r0 + r * stride + boff;
                    const std::uint8_t* sc = bp + 4;
                    const std::uint8_t* qs = bp + 16 + (j / 2);
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
                    __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
                    __m512 q_lo0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw0, m0f)));
                    __m512 q_lo1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, m0f)));
                    __m512 q_hi0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)));
                    __m512 q_hi1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)));
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(d_arr[r] * sc1), _mm512_fmadd_ps(a0, q_lo0, _mm512_mul_ps(a1, q_lo1)), acc);
                    acc = _mm512_fnmadd_ps(_mm512_set1_ps(dm_arr[r] * m1), asum1, acc);
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(d_arr[r] * sc2), _mm512_fmadd_ps(a2, q_hi0, _mm512_mul_ps(a3, q_hi1)), acc);
                    acc = _mm512_fnmadd_ps(_mm512_set1_ps(dm_arr[r] * m2), asum2, acc);
                };
                step_sub(0, acc0); step_sub(1, acc1); step_sub(2, acc2); step_sub(3, acc3);
            }
        }
        out[0] = simd::hsum_avx512(acc0) + (bias4 ? bias4[0] : 0.0f);
        out[1] = simd::hsum_avx512(acc1) + (bias4 ? bias4[1] : 0.0f);
        out[2] = simd::hsum_avx512(acc2) + (bias4 ? bias4[2] : 0.0f);
        out[3] = simd::hsum_avx512(acc3) + (bias4 ? bias4[3] : 0.0f);
        return;
    }
#endif
    for (std::size_t j = 0; j < 4; ++j) {
        out[j] = dot_f32_quant_row(a, W, row0 + j) + (bias4 ? bias4[j] : 0.0f);
    }
}

namespace detail {

// Compute M x 4 output block for any QuantLinearWeight using MR=4 register blocking on AVX-512!
inline void compute_quant_m_by_4_f32(
    float* __restrict c_tmp, // [M, 4] contiguous
    const float* __restrict a_wide, std::size_t M, std::size_t K,
    const QuantLinearWeight& W, std::size_t row0, const float* bias4) noexcept
{
#if defined(__AVX512F__)
    if (W.format == WeightFormat::GGUF_Q4_0) {
        const std::size_t stride = (K / 32) * 18;
        const std::uint8_t* wr = W.ptr + row0 * stride;
        std::size_t m = 0;
        for (; m + 4 <= M; m += 4) gemm_q4_0_mr_nr4<4>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, stride, bias4);
        for (; m + 2 <= M; m += 2) gemm_q4_0_mr_nr4<2>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, stride, bias4);
        for (; m < M; ++m)         dot4_f32_quant_rows(a_wide + m * K, W, row0, bias4, c_tmp + m * 4);
        return;
    }
    if (W.format == WeightFormat::GGUF_Q8_0) {
        const std::size_t stride = (K / 32) * 34;
        const std::uint8_t* wr = W.ptr + row0 * stride;
        std::size_t m = 0;
        for (; m + 4 <= M; m += 4) gemm_q8_0_mr_nr4<4>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, stride, bias4);
        for (; m + 2 <= M; m += 2) gemm_q8_0_mr_nr4<2>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, stride, bias4);
        for (; m < M; ++m)         dot4_f32_quant_rows(a_wide + m * K, W, row0, bias4, c_tmp + m * 4);
        return;
    }
#endif
    for (std::size_t m = 0; m < M; ++m) {
        dot4_f32_quant_rows(a_wide + m * K, W, row0, bias4, c_tmp + m * 4);
    }
}
// Compute a sub-range [n0, n1) of rows for a single matrix W given pre-widened A[M, K] FP32
// and optional pre-quantized ActBlockQ8 `a_q8` (used on AVX2/VNNI for Q4_0 & Q8_0!)
inline void compute_quant_rows_bf16(
    bf16* __restrict c_base, std::size_t out_stride, std::size_t out_col_offset,
    const float* __restrict a_wide, const vnni::ActBlockQ8* __restrict a_q8,
    std::size_t M, std::size_t K,
    const QuantLinearWeight& W, const float* bias,
    std::size_t n0, std::size_t n1,
    const OpPlan& plan,
    const bf16* __restrict a_bf16 = nullptr,
    std::size_t lda_bf16 = 0) noexcept
{
    if (n0 >= n1) return;
    if (W.format == WeightFormat::BF16_PACKED || W.format == WeightFormat::BF16_VNNI2 ||
        W.format == WeightFormat::F32_PACKED  || W.format == WeightFormat::Q8_VNNI4) {
        const std::size_t nb = n1 - n0;
        auto& c_tile = ops::detail::tls_c_scratch(M * nb);
        if (W.format == WeightFormat::BF16_VNNI2) {
            pack::eval_bf16_vnni2_rows(c_tile.data(), nb, a_wide, M, K,
                reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1, a_bf16, lda_bf16);
        } else if (W.format == WeightFormat::BF16_PACKED) {
            pack::eval_packed_bf16_rows(c_tile.data(), nb, a_wide, M, K,
                reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1);
        } else if (W.format == WeightFormat::F32_PACKED) {
            pack::eval_packed_f32_rows(c_tile.data(), nb, a_wide, M, K,
                reinterpret_cast<const float*>(W.ptr), W.pack_nr, bias, n0, n1);
        } else if (a_q8 != nullptr) {
            pack::eval_q8_vnni4_rows(c_tile.data(), nb, a_q8, M, K,
                W.ptr, W.pack_nr, bias, n0, n1);
        } else {
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t j = 0; j < nb; ++j) {
                    c_tile[m * nb + j] = dot_f32_quant_row(a_wide + m * K, W, n0 + j) + (bias ? bias[n0 + j] : 0.0f);
                }
            }
        }
        for (std::size_t m = 0; m < M; ++m) {
            simd::f32_to_bf16_row(c_tile.data() + m * nb, c_base + m * out_stride + out_col_offset + n0, nb);
        }
        return;
    }
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
    const bool vnni_fast_fmt =
        (W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q8_0)
#if defined(__AVX2__)
        || ((K % 32) == 0 && W.format == WeightFormat::GGUF_Q5_0)
        || ((K % 256) == 0 && (W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K))
#endif
        ;
    if (a_q8 != nullptr && vnni_fast_fmt) {
        const std::size_t nb = K / 32;
        const std::size_t stride = W.row_bytes();
        alignas(16) float tmp4[4];
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            const float* b4 = bias ? (bias + n) : nullptr;
            const std::uint8_t* wr = W.ptr + n * stride;
            for (std::size_t m = 0; m < M; ++m) {
                const auto* aq = a_q8 + m * nb;
                if (W.format == WeightFormat::GGUF_Q4_0)      vnni::dot4_q4_0_act_q8(aq, nb, wr, stride, b4, tmp4);
                else if (W.format == WeightFormat::GGUF_Q8_0) vnni::dot4_q8_0_act_q8(aq, nb, wr, stride, b4, tmp4);
#if defined(__AVX2__)
                else if (W.format == WeightFormat::GGUF_Q5_0) vnni::dot4_q5_0_act_q8(aq, nb, wr, stride, b4, tmp4);
                else if (W.format == WeightFormat::GGUF_Q4_K) vnni::dot4_q4_k_act_q8(aq, nb, wr, stride, b4, tmp4);
                else if (W.format == WeightFormat::GGUF_Q6_K) vnni::dot4_q6_k_act_q8(aq, nb, wr, stride, b4, tmp4);
#endif
                bf16* cm = c_base + m * out_stride + out_col_offset + n;
                for (std::size_t j = 0; j < 4; ++j) cm[j] = bf16::from_float(tmp4[j]);
            }
        }
        for (; n < n1; ++n) {
            const float bn = bias ? bias[n] : 0.0f;
            const std::uint8_t* wr = W.ptr + n * stride;
            for (std::size_t m = 0; m < M; ++m) {
                const auto* aq = a_q8 + m * nb;
                float v = 0.0f;
                if (W.format == WeightFormat::GGUF_Q4_0)      v = vnni::dot1_q4_0_act_q8(aq, nb, wr);
                else if (W.format == WeightFormat::GGUF_Q8_0) v = vnni::dot1_q8_0_act_q8(aq, nb, wr);
#if defined(__AVX2__)
                else if (W.format == WeightFormat::GGUF_Q5_0) v = vnni::dot1_q5_0_act_q8(aq, nb, wr);
                else if (W.format == WeightFormat::GGUF_Q4_K) v = vnni::dot1_q4_k_act_q8(aq, nb, wr);
                else if (W.format == WeightFormat::GGUF_Q6_K) v = vnni::dot1_q6_k_act_q8(aq, nb, wr);
#endif
                c_base[m * out_stride + out_col_offset + n] = bf16::from_float(v + bn);
            }
        }
        return;
    }
#else
    (void)a_q8;
#endif
    if (M == 1) {
        if (W.is_pure_bf16()) {
            const bf16* wb = reinterpret_cast<const bf16*>(W.ptr);
            const std::size_t pf = plan.prefetch_bytes / sizeof(bf16);
            alignas(64) float tmp[8];
            std::size_t n = n0;
            if (plan.nr >= 8) {
                for (; n + 8 <= n1; n += 8) {
                    micro::gemv_nt_micro_f32_bf16<8>(tmp, a_wide, wb + n * K, K, K, bias ? bias + n : nullptr, false, pf);
                    simd::f32_to_bf16_row(tmp, c_base + out_col_offset + n, 8);
                }
            }
            for (; n + 4 <= n1; n += 4) {
                micro::gemv_nt_micro_f32_bf16<4>(tmp, a_wide, wb + n * K, K, K, bias ? bias + n : nullptr, false, pf);
                for (std::size_t j = 0; j < 4; ++j) c_base[out_col_offset + n + j] = bf16::from_float(tmp[j]);
            }
            for (; n < n1; ++n) {
                micro::gemv_nt_micro_f32_bf16<1>(tmp, a_wide, wb + n * K, K, K, bias ? bias + n : nullptr, false, pf);
                c_base[out_col_offset + n] = bf16::from_float(tmp[0]);
            }
            return;
        }
        alignas(16) float tmp4[4];
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            dot4_f32_quant_rows(a_wide, W, n, bias ? bias + n : nullptr, tmp4);
            for (std::size_t j = 0; j < 4; ++j) c_base[out_col_offset + n + j] = bf16::from_float(tmp4[j]);
        }
        for (; n < n1; ++n) {
            float v = dot_f32_quant_row(a_wide, W, n) + (bias ? bias[n] : 0.0f);
            c_base[out_col_offset + n] = bf16::from_float(v);
        }
        return;
    }

    if (W.is_pure_bf16()) {
        const bf16* wb = reinterpret_cast<const bf16*>(W.ptr);
        const std::size_t nb = n1 - n0;
        const std::size_t MC = plan.mc;
        const std::size_t KC = plan.kc;
        const std::size_t pf = plan.prefetch_bytes / sizeof(bf16);
        auto& c_tile = ops::detail::tls_c_scratch(MC * nb);
        for (std::size_t m0 = 0; m0 < M; m0 += MC) {
            const std::size_t mb = std::min(MC, M - m0);
            for (std::size_t k0 = 0; k0 < K; k0 += KC) {
                const std::size_t kb = std::min(KC, K - k0);
                micro::dispatch_gemm_nt_tile(
                    c_tile.data(), nb,
                    a_wide + m0 * K + k0, K,
                    wb + n0 * K + k0, K,
                    mb, nb, kb, plan.mr, plan.nr, (k0 > 0), pf);
            }
            for (std::size_t i = 0; i < mb; ++i) {
                float* crow = c_tile.data() + i * nb;
                if (bias) {
                    for (std::size_t j = 0; j < nb; ++j) crow[j] += bias[n0 + j];
                }
                simd::f32_to_bf16_row(crow, c_base + (m0 + i) * out_stride + out_col_offset + n0, nb);
            }
        }
        return;
    }

    auto& c_m4 = ops::detail::tls_c_scratch(M * 4);
    std::size_t n = n0;
    for (; n + 4 <= n1; n += 4) {
        compute_quant_m_by_4_f32(c_m4.data(), a_wide, M, K, W, n, bias ? (bias + n) : nullptr);
        for (std::size_t m = 0; m < M; ++m) {
            bf16* cm = c_base + m * out_stride + out_col_offset + n;
            const float* src = c_m4.data() + m * 4;
            for (std::size_t j = 0; j < 4; ++j) cm[j] = bf16::from_float(src[j]);
        }
    }
    for (; n < n1; ++n) {
        const float bn = bias ? bias[n] : 0.0f;
        for (std::size_t m = 0; m < M; ++m) {
            float val = dot_f32_quant_row(a_wide + m * K, W, n) + bn;
            c_base[m * out_stride + out_col_offset + n] = bf16::from_float(val);
        }
    }
}

} // namespace detail

// ============================================================================
// Parallel Unified Linear (dispatches directly to peak BF16 cache-blocked GEMM
// when format == BF16, or streams quantized FP8/INT8/Q8_0/Q4_0/Q4_K/Q6_K zero-copy!)
// ============================================================================
inline void linear_quant_bf16_out(
    mdspan2d<bf16> C,
    mdspan2d<const bf16> A,
    const QuantLinearWeight& W,
    const float* bias,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    if (auto fn = planner.hetero_fn()) {
        thread_local bool tls_in_hetero = false;
        if (!tls_in_hetero) {
            tls_in_hetero = true;
            fn(planner.hetero_ctx(), &C, &A, &W, bias, planner, &pool);
            tls_in_hetero = false;
            return;
        }
    }

    if (W.is_pure_bf16()) {
        linear_bf16_out(C, A, mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W.ptr), W.rows, W.cols),
                        bias, planner, pool);
        return;
    }

    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W.rows;
    const OpPlan plan = (M == 1) ? planner.plan_gemv_bytes(N, K, W.row_bytes()) : planner.plan_gemm(M, N, K);

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    const bool wants_q8 = (K % 32) == 0 && (
        W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q8_0 || W.format == WeightFormat::Q8_VNNI4
#if defined(__AVX2__)
        || W.format == WeightFormat::GGUF_Q5_0
        || ((K % 256) == 0 && (W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K))
#endif
    );
    if (wants_q8) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
        a_q8 = qbuf.data();
    }
    bf16* c_base = C.data_handle();
    const bf16* a_bf16 = A.data_handle();

    const std::size_t pack_g = W.pack_nr ? W.pack_nr : 4;
    if (M == 1) {
        pool.parallel_for_static(N, pack_g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            detail::compute_quant_rows_bf16(c_base, N, 0, a_ptr, a_q8, 1, K, W, bias, n0, n1, plan, a_bf16, K);
        });
    } else {
        std::size_t g = (W.pack_nr && plan.min_grain >= W.pack_nr)
            ? ((plan.min_grain / W.pack_nr) * W.pack_nr)
            : plan.min_grain;
        pool.parallel_for(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            detail::compute_quant_rows_bf16(c_base, N, 0, a_ptr, a_q8, M, K, W, bias, n0, n1, plan, a_bf16, K);
        });
    }
}

inline void linear_quant_f32_out(
    mdspan2d<float> C,
    mdspan2d<const bf16> A,
    const QuantLinearWeight& W,
    const float* bias,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    if (W.is_pure_bf16()) {
        linear_f32_out(C, A, mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W.ptr), W.rows, W.cols),
                       bias, planner, pool);
        return;
    }

    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W.rows;
    const OpPlan plan = (M == 1) ? planner.plan_gemv_bytes(N, K, W.row_bytes()) : planner.plan_gemm(M, N, K);

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const bf16* a_bf16 = A.data_handle();
    float* c_base = C.data_handle();

    if (W.format == WeightFormat::BF16_PACKED || W.format == WeightFormat::BF16_VNNI2 ||
        W.format == WeightFormat::F32_PACKED  || W.format == WeightFormat::Q8_VNNI4) {
        const vnni::ActBlockQ8* a_q8 = nullptr;
        if (W.format == WeightFormat::Q8_VNNI4 && (K % 32) == 0) {
            auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
            for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
            a_q8 = qbuf.data();
        }
        const std::size_t g = W.pack_nr ? W.pack_nr : 4;
        pool.parallel_for_static(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            if (W.format == WeightFormat::BF16_VNNI2) {
                pack::eval_bf16_vnni2_rows(c_base + n0, N, a_ptr, M, K,
                    reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1, a_bf16, K);
            } else if (W.format == WeightFormat::BF16_PACKED) {
                pack::eval_packed_bf16_rows(c_base + n0, N, a_ptr, M, K,
                    reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1);
            } else if (W.format == WeightFormat::F32_PACKED) {
                pack::eval_packed_f32_rows(c_base + n0, N, a_ptr, M, K,
                    reinterpret_cast<const float*>(W.ptr), W.pack_nr, bias, n0, n1);
            } else {
                pack::eval_q8_vnni4_rows(c_base + n0, N, a_q8, M, K,
                    W.ptr, W.pack_nr, bias, n0, n1);
            }
        });
        return;
    }

    auto run_slice = [&](std::size_t n0, std::size_t n1, std::size_t) {
        auto& c_m4 = detail::tls_c_scratch(M * 4);
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            detail::compute_quant_m_by_4_f32(c_m4.data(), a_ptr, M, K, W, n, bias ? (bias + n) : nullptr);
            for (std::size_t m = 0; m < M; ++m) {
                std::memcpy(c_base + m * N + n, c_m4.data() + m * 4, 4 * sizeof(float));
            }
        }
        for (; n < n1; ++n) {
            const float bn = bias ? bias[n] : 0.0f;
            for (std::size_t m = 0; m < M; ++m) {
                c_base[m * N + n] = dot_f32_quant_row(a_ptr + m * K, W, n) + bn;
            }
        }
    };

    if (M == 1) pool.parallel_for_static(N, 4, plan.num_threads, run_slice);
    else        pool.parallel_for(N, plan.min_grain, plan.num_threads, run_slice);
}

// ============================================================================
// Single-Barrier Fused Q + K + V Projection (BF16 & Quantized, Decode & Prefill!)
// Widens A[M, K] ONCE and partitions [0, Nq + Nk + Nv) across threads in ONE barrier,
// eliminating 2 thread-pool barriers and 2 redundant activation widenings per layer!
// ============================================================================
inline void fused_qkv_quant_bf16_out(
    mdspan2d<bf16> Q_out,
    mdspan2d<bf16> K_out,
    mdspan2d<bf16> V_out,
    mdspan2d<const bf16> A,
    const QuantLinearWeight& Wq, const float* bq,
    const QuantLinearWeight& Wk, const float* bk,
    const QuantLinearWeight& Wv, const float* bv,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    const std::size_t M  = A.extent(0);
    const std::size_t K  = A.extent(1);
    const std::size_t Nq = Wq.rows;
    const std::size_t Nk = Wk.rows;
    const std::size_t Nv = Wv.rows;
    const std::size_t N_tot = Nq + Nk + Nv;

    const std::size_t avg_row_bytes = (Wq.row_bytes() + Wk.row_bytes() + Wv.row_bytes()) / 3;
    const OpPlan plan = (M == 1)
        ? planner.plan_gemv_bytes(N_tot, K, avg_row_bytes)
        : planner.plan_gemm(M, N_tot, K);

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    auto needs_q8 = [&](const QuantLinearWeight& W) {
        return W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q8_0 || W.format == WeightFormat::Q8_VNNI4
#if defined(__AVX2__)
            || W.format == WeightFormat::GGUF_Q5_0
            || ((K % 256) == 0 && (W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K))
#endif
            ;
    };
    if ((K % 32) == 0 && (needs_q8(Wq) || needs_q8(Wk) || needs_q8(Wv))) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
        a_q8 = qbuf.data();
    }

    const bf16* a_bf16 = A.data_handle();
    bf16* qp = Q_out.data_handle();
    bf16* kp = K_out.data_handle();
    bf16* vp = V_out.data_handle();

    auto run_range = [&](std::size_t g0, std::size_t g1, std::size_t) {
        if (g0 < Nq) {
            std::size_t e = std::min(g1, Nq);
            detail::compute_quant_rows_bf16(qp, Nq, 0, a_ptr, a_q8, M, K, Wq, bq, g0, e, plan, a_bf16, K);
        }
        if (g1 > Nq && g0 < Nq + Nk) {
            std::size_t s = (g0 > Nq) ? (g0 - Nq) : 0;
            std::size_t e = std::min(g1, Nq + Nk) - Nq;
            detail::compute_quant_rows_bf16(kp, Nk, 0, a_ptr, a_q8, M, K, Wk, bk, s, e, plan, a_bf16, K);
        }
        if (g1 > Nq + Nk) {
            std::size_t s = (g0 > Nq + Nk) ? (g0 - (Nq + Nk)) : 0;
            std::size_t e = g1 - (Nq + Nk);
            detail::compute_quant_rows_bf16(vp, Nv, 0, a_ptr, a_q8, M, K, Wv, bv, s, e, plan, a_bf16, K);
        }
    };

    const std::size_t g_step = std::max<std::size_t>({std::size_t{4}, plan.nr, Wq.pack_nr, Wk.pack_nr, Wv.pack_nr});
    if (M == 1) pool.parallel_for_static(N_tot, g_step, plan.num_threads, run_range);
    else        pool.parallel_for(N_tot, std::max(plan.min_grain, g_step), plan.num_threads, run_range);
}

// ============================================================================
// Unified Fused Gate + Up + SwiGLU (BF16 & Quantized GGUF/Safetensors!)
// ============================================================================
inline void fused_gate_up_swiglu_quant_bf16(
    mdspan2d<bf16> out,
    mdspan2d<const bf16> A,
    const QuantLinearWeight& W_gate,
    const QuantLinearWeight& W_up,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    if (W_gate.is_pure_bf16() && W_up.is_pure_bf16()) {
        fused_gate_up_swiglu_bf16(
            out, A,
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_gate.ptr), W_gate.rows, W_gate.cols),
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_up.ptr),   W_up.rows,   W_up.cols),
            planner, pool);
        return;
    }

    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W_gate.rows;
    // Account for streaming BOTH gate and up rows per output element!
    const OpPlan plan = (M == 1)
        ? planner.plan_gemv_bytes(N, K, W_gate.row_bytes() + W_up.row_bytes())
        : planner.plan_gemm(M, N, K);

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    auto needs_q8 = [&](const QuantLinearWeight& W) {
        return W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q8_0 || W.format == WeightFormat::Q8_VNNI4
#if defined(__AVX2__)
            || W.format == WeightFormat::GGUF_Q5_0
            || ((K % 256) == 0 && (W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K))
#endif
            ;
    };
    const bool use_vnni = (K % 32) == 0 && (needs_q8(W_gate) || needs_q8(W_up));
    if (use_vnni) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
        a_q8 = qbuf.data();
    }
    const bf16* a_bf16 = A.data_handle();
    bf16* o_base = out.data_handle();

    auto is_packed_any = [](WeightFormat f) {
        return f == WeightFormat::BF16_PACKED || f == WeightFormat::BF16_VNNI2 ||
               f == WeightFormat::F32_PACKED  || f == WeightFormat::Q8_VNNI4;
    };
    if (is_packed_any(W_gate.format) || is_packed_any(W_up.format)) {
        const std::size_t g = std::max<std::size_t>({std::size_t{4}, W_gate.pack_nr, W_up.pack_nr});
        pool.parallel_for_static(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            const std::size_t nb = n1 - n0;
            auto& gu_buf = detail::tls_c_scratch(M * nb * 2);
            float* gp = gu_buf.data();
            float* up = gu_buf.data() + M * nb;
            auto eval_one = [&](const QuantLinearWeight& Wx, float* dst) {
                if (Wx.format == WeightFormat::BF16_VNNI2)
                    pack::eval_bf16_vnni2_rows(dst, nb, a_ptr, M, K, reinterpret_cast<const bf16*>(Wx.ptr), Wx.pack_nr, nullptr, n0, n1, a_bf16, K);
                else if (Wx.format == WeightFormat::BF16_PACKED)
                    pack::eval_packed_bf16_rows(dst, nb, a_ptr, M, K, reinterpret_cast<const bf16*>(Wx.ptr), Wx.pack_nr, nullptr, n0, n1);
                else if (Wx.format == WeightFormat::F32_PACKED)
                    pack::eval_packed_f32_rows(dst, nb, a_ptr, M, K, reinterpret_cast<const float*>(Wx.ptr), Wx.pack_nr, nullptr, n0, n1);
                else if (Wx.format == WeightFormat::Q8_VNNI4 && a_q8 != nullptr)
                    pack::eval_q8_vnni4_rows(dst, nb, a_q8, M, K, Wx.ptr, Wx.pack_nr, nullptr, n0, n1);
                else {
                    for (std::size_t m = 0; m < M; ++m)
                        for (std::size_t j = 0; j < nb; ++j) dst[m * nb + j] = dot_f32_quant_row(a_ptr + m * K, Wx, n0 + j);
                }
            };
            eval_one(W_gate, gp);
            eval_one(W_up, up);
            for (std::size_t m = 0; m < M; ++m) {
                detail::apply_swiglu_f32_to_bf16(gp + m * nb, up + m * nb, o_base + m * N + n0, nb);
            }
        });
        return;
    }

    auto run_slice = [&](std::size_t n0, std::size_t n1, std::size_t) {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
        auto is_act_q8_fmt = [&](WeightFormat f) {
            return f == WeightFormat::GGUF_Q4_0 || f == WeightFormat::GGUF_Q8_0
#if defined(__AVX2__)
                || ((K % 32) == 0 && f == WeightFormat::GGUF_Q5_0)
                || ((K % 256) == 0 && (f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q6_K))
#endif
                ;
        };
        if (a_q8 != nullptr && is_act_q8_fmt(W_gate.format) && is_act_q8_fmt(W_up.format)) {
            const std::size_t nb = K / 32;
            const std::size_t g_str = W_gate.row_bytes();
            const std::size_t u_str = W_up.row_bytes();
            alignas(16) float g4[4], u4[4];
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                for (std::size_t m = 0; m < M; ++m) {
                    const auto* aq = a_q8 + m * nb;
                    if (W_gate.format == WeightFormat::GGUF_Q4_0)      vnni::dot4_q4_0_act_q8(aq, nb, W_gate.ptr + n * g_str, g_str, nullptr, g4);
                    else if (W_gate.format == WeightFormat::GGUF_Q8_0) vnni::dot4_q8_0_act_q8(aq, nb, W_gate.ptr + n * g_str, g_str, nullptr, g4);
#if defined(__AVX2__)
                    else if (W_gate.format == WeightFormat::GGUF_Q5_0) vnni::dot4_q5_0_act_q8(aq, nb, W_gate.ptr + n * g_str, g_str, nullptr, g4);
                    else if (W_gate.format == WeightFormat::GGUF_Q4_K) vnni::dot4_q4_k_act_q8(aq, nb, W_gate.ptr + n * g_str, g_str, nullptr, g4);
                    else                                               vnni::dot4_q6_k_act_q8(aq, nb, W_gate.ptr + n * g_str, g_str, nullptr, g4);
#endif
                    if (W_up.format == WeightFormat::GGUF_Q4_0)        vnni::dot4_q4_0_act_q8(aq, nb, W_up.ptr   + n * u_str, u_str, nullptr, u4);
                    else if (W_up.format == WeightFormat::GGUF_Q8_0)   vnni::dot4_q8_0_act_q8(aq, nb, W_up.ptr   + n * u_str, u_str, nullptr, u4);
#if defined(__AVX2__)
                    else if (W_up.format == WeightFormat::GGUF_Q5_0)   vnni::dot4_q5_0_act_q8(aq, nb, W_up.ptr   + n * u_str, u_str, nullptr, u4);
                    else if (W_up.format == WeightFormat::GGUF_Q4_K)   vnni::dot4_q4_k_act_q8(aq, nb, W_up.ptr   + n * u_str, u_str, nullptr, u4);
                    else                                               vnni::dot4_q6_k_act_q8(aq, nb, W_up.ptr   + n * u_str, u_str, nullptr, u4);
#endif
                    detail::apply_swiglu_f32_to_bf16(g4, u4, o_base + m * N + n, 4);
                }
            }
            for (; n < n1; ++n) {
                for (std::size_t m = 0; m < M; ++m) {
                    const auto* aq = a_q8 + m * nb;
                    float g = 0.0f, u = 0.0f;
                    if (W_gate.format == WeightFormat::GGUF_Q4_0)      g = vnni::dot1_q4_0_act_q8(aq, nb, W_gate.ptr + n * g_str);
                    else if (W_gate.format == WeightFormat::GGUF_Q8_0) g = vnni::dot1_q8_0_act_q8(aq, nb, W_gate.ptr + n * g_str);
#if defined(__AVX2__)
                    else if (W_gate.format == WeightFormat::GGUF_Q5_0) g = vnni::dot1_q5_0_act_q8(aq, nb, W_gate.ptr + n * g_str);
                    else if (W_gate.format == WeightFormat::GGUF_Q4_K) g = vnni::dot1_q4_k_act_q8(aq, nb, W_gate.ptr + n * g_str);
                    else                                               g = vnni::dot1_q6_k_act_q8(aq, nb, W_gate.ptr + n * g_str);
#endif
                    if (W_up.format == WeightFormat::GGUF_Q4_0)        u = vnni::dot1_q4_0_act_q8(aq, nb, W_up.ptr   + n * u_str);
                    else if (W_up.format == WeightFormat::GGUF_Q8_0)   u = vnni::dot1_q8_0_act_q8(aq, nb, W_up.ptr   + n * u_str);
#if defined(__AVX2__)
                    else if (W_up.format == WeightFormat::GGUF_Q5_0)   u = vnni::dot1_q5_0_act_q8(aq, nb, W_up.ptr   + n * u_str);
                    else if (W_up.format == WeightFormat::GGUF_Q4_K)   u = vnni::dot1_q4_k_act_q8(aq, nb, W_up.ptr   + n * u_str);
                    else                                               u = vnni::dot1_q6_k_act_q8(aq, nb, W_up.ptr   + n * u_str);
#endif
                    o_base[m * N + n] = bf16::from_float((g * u) / (1.0f + simd::fast_exp_scalar(-g)));
                }
            }
            return;
        }
#endif
        auto& g_m4 = detail::tls_c_scratch(M * 8);
        float* g_ptr = g_m4.data();
        float* u_ptr = g_m4.data() + M * 4;
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            detail::compute_quant_m_by_4_f32(g_ptr, a_ptr, M, K, W_gate, n, nullptr);
            detail::compute_quant_m_by_4_f32(u_ptr, a_ptr, M, K, W_up,   n, nullptr);
            for (std::size_t m = 0; m < M; ++m) {
                detail::apply_swiglu_f32_to_bf16(g_ptr + m * 4, u_ptr + m * 4, o_base + m * N + n, 4);
            }
        }
        for (; n < n1; ++n) {
            for (std::size_t m = 0; m < M; ++m) {
                const float* am = a_ptr + m * K;
                float g = dot_f32_quant_row(am, W_gate, n);
                float u = dot_f32_quant_row(am, W_up,   n);
                o_base[m * N + n] = bf16::from_float((g * u) / (1.0f + simd::fast_exp_scalar(-g)));
            }
        }
    };

    if (M == 1) pool.parallel_for_static(N, 4, plan.num_threads, run_slice);
    else        pool.parallel_for(N, plan.min_grain, plan.num_threads, run_slice);
}

// ============================================================================
// Fused Single-Token & Multi-Token (Speculative Batch) LM-Head Argmax
// Zero [M, vocab_size] logits buffer allocation; streams W_vocab ONCE per batch!
// ============================================================================
inline std::size_t linear_argmax_quant(
    std::span<const bf16> hidden_row,
    const QuantLinearWeight& W_vocab,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    if (W_vocab.is_pure_bf16()) {
        return linear_argmax_bf16(
            hidden_row,
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.rows, W_vocab.cols),
            planner, pool);
    }

    const std::size_t V = W_vocab.rows;
    const std::size_t K = W_vocab.cols;
    const OpPlan plan = planner.plan_gemv_bytes(V, K, W_vocab.row_bytes());

    auto& a_f32 = detail::tls_a_scratch(K);
    simd::bf16_to_f32_row(hidden_row.data(), a_f32.data(), K);
    const float* a_ptr = a_f32.data();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    const bool wants_q8 = (K % 32) == 0 && (
        W_vocab.format == WeightFormat::GGUF_Q4_0 || W_vocab.format == WeightFormat::GGUF_Q8_0 || W_vocab.format == WeightFormat::Q8_VNNI4
#if defined(__AVX2__)
        || W_vocab.format == WeightFormat::GGUF_Q5_0
        || ((K % 256) == 0 && (W_vocab.format == WeightFormat::GGUF_Q4_K || W_vocab.format == WeightFormat::GGUF_Q6_K))
#endif
    );
    if (wants_q8) {
        auto& qbuf = vnni::tls_act_q8_scratch(K / 32);
        vnni::quantize_row_act_q8(a_ptr, qbuf.data(), K);
        a_q8 = qbuf.data();
    }

    struct alignas(64) LocalBest {
        float val = -std::numeric_limits<float>::max();
        std::size_t idx = 0;
    };
    std::vector<LocalBest> bests(pool.num_workers());

    pool.parallel_for_static(V, W_vocab.pack_nr ? W_vocab.pack_nr : 4, plan.num_threads,
        [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            auto& lb = bests[wid];
            if (W_vocab.format == WeightFormat::BF16_PACKED || W_vocab.format == WeightFormat::BF16_VNNI2 ||
                W_vocab.format == WeightFormat::F32_PACKED  || W_vocab.format == WeightFormat::Q8_VNNI4) {
                const std::size_t nb = n1 - n0;
                auto& vbuf = detail::tls_c_scratch(nb);
                if (W_vocab.format == WeightFormat::BF16_VNNI2)
                    pack::eval_bf16_vnni2_rows(vbuf.data(), nb, a_ptr, 1, K, reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1, hidden_row.data(), K);
                else if (W_vocab.format == WeightFormat::BF16_PACKED)
                    pack::eval_packed_bf16_rows(vbuf.data(), nb, a_ptr, 1, K, reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1);
                else if (W_vocab.format == WeightFormat::F32_PACKED)
                    pack::eval_packed_f32_rows(vbuf.data(), nb, a_ptr, 1, K, reinterpret_cast<const float*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1);
                else
                    pack::eval_q8_vnni4_rows(vbuf.data(), nb, a_q8, 1, K, W_vocab.ptr, W_vocab.pack_nr, nullptr, n0, n1);
                for (std::size_t j = 0; j < nb; ++j) {
                    if (vbuf[j] > lb.val) { lb.val = vbuf[j]; lb.idx = n0 + j; }
                }
                return;
            }
            alignas(16) float tmp[4];
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
            if (a_q8 != nullptr && (W_vocab.format == WeightFormat::GGUF_Q4_0 || W_vocab.format == WeightFormat::GGUF_Q8_0
#if defined(__AVX2__)
                || W_vocab.format == WeightFormat::GGUF_Q5_0 || W_vocab.format == WeightFormat::GGUF_Q4_K || W_vocab.format == WeightFormat::GGUF_Q6_K
#endif
            )) {
                const std::size_t nb = K / 32;
                const std::size_t stride = W_vocab.row_bytes();
                std::size_t n = n0;
                for (; n + 4 <= n1; n += 4) {
                    if (W_vocab.format == WeightFormat::GGUF_Q4_0)      vnni::dot4_q4_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
                    else if (W_vocab.format == WeightFormat::GGUF_Q8_0) vnni::dot4_q8_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
#if defined(__AVX2__)
                    else if (W_vocab.format == WeightFormat::GGUF_Q5_0) vnni::dot4_q5_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
                    else if (W_vocab.format == WeightFormat::GGUF_Q4_K) vnni::dot4_q4_k_act_q8(a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
                    else                                                vnni::dot4_q6_k_act_q8(a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
#endif
                    for (std::size_t j = 0; j < 4; ++j) {
                        if (tmp[j] > lb.val) { lb.val = tmp[j]; lb.idx = n + j; }
                    }
                }
                for (; n < n1; ++n) {
                    float v = 0.0f;
                    if (W_vocab.format == WeightFormat::GGUF_Q4_0)      v = vnni::dot1_q4_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride);
                    else if (W_vocab.format == WeightFormat::GGUF_Q8_0) v = vnni::dot1_q8_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride);
#if defined(__AVX2__)
                    else if (W_vocab.format == WeightFormat::GGUF_Q5_0) v = vnni::dot1_q5_0_act_q8(a_q8, nb, W_vocab.ptr + n * stride);
                    else if (W_vocab.format == WeightFormat::GGUF_Q4_K) v = vnni::dot1_q4_k_act_q8(a_q8, nb, W_vocab.ptr + n * stride);
                    else                                                v = vnni::dot1_q6_k_act_q8(a_q8, nb, W_vocab.ptr + n * stride);
#endif
                    if (v > lb.val) { lb.val = v; lb.idx = n; }
                }
                return;
            }
#endif
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                dot4_f32_quant_rows(a_ptr, W_vocab, n, nullptr, tmp);
                for (std::size_t j = 0; j < 4; ++j) {
                    if (tmp[j] > lb.val) { lb.val = tmp[j]; lb.idx = n + j; }
                }
            }
            for (; n < n1; ++n) {
                float v = dot_f32_quant_row(a_ptr, W_vocab, n);
                if (v > lb.val) { lb.val = v; lb.idx = n; }
            }
        });

    LocalBest global_best;
    for (const auto& lb : bests) {
        if (lb.val > global_best.val || (lb.val == global_best.val && lb.idx < global_best.idx)) {
            global_best = lb;
        }
    }
    return global_best.idx;
}

inline void linear_batch_argmax_quant(
    mdspan2d<const bf16> hidden_rows,
    std::span<std::size_t> out_ids,
    const QuantLinearWeight& W_vocab,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    const std::size_t M = hidden_rows.extent(0);
    if (M == 0) return;
    if (M == 1) {
        out_ids[0] = linear_argmax_quant(
            std::span<const bf16>(hidden_rows.data_handle(), hidden_rows.extent(1)),
            W_vocab, planner, pool);
        return;
    }

    const std::size_t V = W_vocab.rows;
    const std::size_t K = W_vocab.cols;
    const OpPlan plan = planner.plan_gemm(M, V, K);

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(hidden_rows.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const bf16* a_bf16 = hidden_rows.data_handle();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    if (W_vocab.format == WeightFormat::Q8_VNNI4 && (K % 32) == 0) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
        a_q8 = qbuf.data();
    }

    const std::size_t nw = pool.num_workers();
    std::vector<float> best_vals(nw * M, -std::numeric_limits<float>::max());
    std::vector<std::size_t> best_idxs(nw * M, 0);

    const std::size_t arg_g = W_vocab.pack_nr ? W_vocab.pack_nr : std::max<std::size_t>(4, plan.nr);
    pool.parallel_for_static(V, arg_g, plan.num_threads,
        [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            float* bval = best_vals.data() + wid * M;
            std::size_t* bidx = best_idxs.data() + wid * M;

            if (W_vocab.format == WeightFormat::BF16_PACKED || W_vocab.format == WeightFormat::BF16_VNNI2 ||
                W_vocab.format == WeightFormat::F32_PACKED  || W_vocab.format == WeightFormat::Q8_VNNI4) {
                const std::size_t nb = n1 - n0;
                auto& c_tile = detail::tls_c_scratch(M * nb);
                if (W_vocab.format == WeightFormat::BF16_VNNI2)
                    pack::eval_bf16_vnni2_rows(c_tile.data(), nb, a_ptr, M, K, reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1, a_bf16, K);
                else if (W_vocab.format == WeightFormat::BF16_PACKED)
                    pack::eval_packed_bf16_rows(c_tile.data(), nb, a_ptr, M, K, reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1);
                else if (W_vocab.format == WeightFormat::F32_PACKED)
                    pack::eval_packed_f32_rows(c_tile.data(), nb, a_ptr, M, K, reinterpret_cast<const float*>(W_vocab.ptr), W_vocab.pack_nr, nullptr, n0, n1);
                else
                    pack::eval_q8_vnni4_rows(c_tile.data(), nb, a_q8, M, K, W_vocab.ptr, W_vocab.pack_nr, nullptr, n0, n1);
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t j = 0; j < nb; ++j) {
                        float v = c_tile[m * nb + j];
                        if (v > bval[m]) { bval[m] = v; bidx[m] = n0 + j; }
                    }
                }
                return;
            }

            if (W_vocab.is_pure_bf16()) {
                const bf16* wb = reinterpret_cast<const bf16*>(W_vocab.ptr);
                const std::size_t pf = plan.prefetch_bytes / sizeof(bf16);
                auto& c_tile = detail::tls_c_scratch(M * 6);
                std::size_t n = n0;
                for (; n + 4 <= n1; n += 4) {
                    micro::dispatch_gemm_nt_tile(
                        c_tile.data(), 4, a_ptr, K, wb + n * K, K,
                        M, 4, K, plan.mr, 4, false, pf);
                    for (std::size_t m = 0; m < M; ++m) {
                        for (std::size_t j = 0; j < 4; ++j) {
                            float v = c_tile[m * 4 + j];
                            if (v > bval[m]) { bval[m] = v; bidx[m] = n + j; }
                        }
                    }
                }
                for (; n < n1; ++n) {
                    for (std::size_t m = 0; m < M; ++m) {
                        float v = dot_f32_quant_row(a_ptr + m * K, W_vocab, n);
                        if (v > bval[m]) { bval[m] = v; bidx[m] = n; }
                    }
                }
                return;
            }

            auto& c_m4 = detail::tls_c_scratch(M * 4);
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                detail::compute_quant_m_by_4_f32(c_m4.data(), a_ptr, M, K, W_vocab, n, nullptr);
                for (std::size_t m = 0; m < M; ++m) {
                    const float* row4 = c_m4.data() + m * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        if (row4[j] > bval[m]) { bval[m] = row4[j]; bidx[m] = n + j; }
                    }
                }
            }
            for (; n < n1; ++n) {
                for (std::size_t m = 0; m < M; ++m) {
                    float v = dot_f32_quant_row(a_ptr + m * K, W_vocab, n);
                    if (v > bval[m]) { bval[m] = v; bidx[m] = n; }
                }
            }
        });

    for (std::size_t m = 0; m < M; ++m) {
        float gv = -std::numeric_limits<float>::max();
        std::size_t gi = 0;
        for (std::size_t w = 0; w < nw; ++w) {
            float v = best_vals[w * M + m];
            std::size_t idx = best_idxs[w * M + m];
            if (v > gv || (v == gv && idx < gi)) {
                gv = v;
                gi = idx;
            }
        }
        out_ids[m] = gi;
    }
}

} // namespace ops
} // namespace drex

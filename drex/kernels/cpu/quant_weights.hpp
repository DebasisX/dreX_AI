#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/pack_b.hpp"
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"
#include "drex/common/weight_format.hpp"
#include "drex/kernels/cpu/iq_grids_ext.hpp"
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
#include <type_traits>
#include <vector>

namespace drex {

// ============================================================================
// Portable IEEE FP16 -> FP32 & FP8 (E4M3FN) -> FP32 fast bit-exact converters
// ============================================================================
inline float fp16_to_f32(std::uint16_t h) noexcept {
#if (defined(__F16C__) || defined(_MSC_VER)) && (defined(__AVX2__) || defined(__AVX512F__)) && (defined(__x86_64__) || defined(_M_X64))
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

inline const std::array<float, 256>& fp8_e4m3_lut() noexcept {
    return simd::fp8_e4m3_lut();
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
        case cfg::CompiledDtype::Q4_VNNI4:   return WeightFormat::Q4_VNNI4;
        default:                             return WeightFormat::Empty;
    }
}

// ============================================================================
// Unified Zero-Copy / Packed Weight Linear Reference
// Seamlessly drives BF16, BF16_PACKED, F16, F32, F32_PACKED, FP8, INT8,
// Q8_0, Q4_0..Q6_K, IQ2_XXS..IQ4_XS, AWQ, GPTQ, and MXFP4 weights!
// ============================================================================
struct QuantLinearWeight {
    WeightFormat format     = WeightFormat::Empty;
    const std::uint8_t* ptr = nullptr;
    std::size_t rows        = 0; // out_features (N)
    std::size_t cols        = 0; // in_features  (K)
    float tensor_scale      = 1.0f;
    const float* row_scales = nullptr; // optional [rows] per-channel scale
    std::size_t pack_nr     = 0;       // NR panel width when format == *_PACKED
    const std::uint8_t* aux_scales = nullptr; // [N, K/group_size] F16/BF16 (AWQ/GPTQ) or [N, K/32] E8M0 (MXFP4)
    const std::uint8_t* aux_zeros  = nullptr; // packed uint32 qzeros (AWQ/GPTQ)
    std::uint16_t group_size = 0;             // e.g. 128 for AWQ/GPTQ, 32 for MXFP4
    std::uint8_t  aux_dtype  = 0;             // 0 = F16, 1 = BF16, 2 = E8M0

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

    QuantLinearWeight slice_rows(std::size_t row_begin, std::size_t row_count) const noexcept {
        if (!ptr || pack_nr > 0 || row_begin > rows || row_count > rows - row_begin) return QuantLinearWeight{};
        QuantLinearWeight sub = *this;
        sub.ptr  = ptr + row_begin * row_bytes();
        sub.rows = row_count;
        if (row_scales) sub.row_scales = row_scales + row_begin;
        if (aux_scales && group_size > 0) {
            const std::size_t n_groups = (cols + group_size - 1) / group_size;
            if (aux_dtype == 2) {
                sub.aux_scales = aux_scales + row_begin * n_groups;
            } else {
                sub.aux_scales = aux_scales + row_begin * n_groups * ((aux_dtype == 1) ? 4 : 2);
                if (aux_zeros) {
                    const std::size_t z_kw = (n_groups + 7) / 8;
                    sub.aux_zeros = aux_zeros + row_begin * z_kw * 4;
                }
            }
        }
        return sub;
    }

    std::size_t row_bytes() const noexcept {
        switch (format) {
            case WeightFormat::BF16:
            case WeightFormat::BF16_PACKED:
            case WeightFormat::BF16_VNNI2:
            case WeightFormat::F16:          return cols * 2;
            case WeightFormat::F32:
            case WeightFormat::F32_PACKED:   return cols * 4;
            case WeightFormat::FP8_E4M3:
            case WeightFormat::INT8_SCALED:  return cols;
            case WeightFormat::GGUF_Q8_0:    return (cols / 32) * 34;
            case WeightFormat::Q8_VNNI4:     return (cols / 32) * 36;
            case WeightFormat::GGUF_Q4_0:    return (cols / 32) * 18;
            case WeightFormat::Q4_VNNI4:     return (cols / 32) * 24;
            case WeightFormat::GGUF_Q4_1:    return (cols / 32) * 20;
            case WeightFormat::GGUF_Q5_0:    return (cols / 32) * 22;
            case WeightFormat::GGUF_Q5_1:    return (cols / 32) * 24;
            case WeightFormat::GGUF_Q2_K:    return (cols / 256) * 84;
            case WeightFormat::GGUF_Q3_K:    return (cols / 256) * 110;
            case WeightFormat::GGUF_Q4_K:    return (cols / 256) * 144;
            case WeightFormat::GGUF_Q5_K:    return (cols / 256) * 176;
            case WeightFormat::GGUF_Q6_K:    return (cols / 256) * 210;
            case WeightFormat::Q4_K_PANELS:
            case WeightFormat::Q5_K_PANELS:
            case WeightFormat::Q6_K_PANELS:  return (cols / 256) * tile::compact_block(format, 16).bytes / 16;
            case WeightFormat::GGUF_IQ4_NL:  return (cols / 32) * 18;
            case WeightFormat::GGUF_IQ4_XS:  return (cols / 256) * 136;
            case WeightFormat::GGUF_IQ3_XXS: return (cols / 256) * 98;
            case WeightFormat::GGUF_IQ2_XXS: return (cols / 256) * 66;
            case WeightFormat::GGUF_IQ2_XS:  return (cols / 256) * 74;
            case WeightFormat::GGUF_IQ2_S:   return (cols / 256) * 82;
            case WeightFormat::GGUF_IQ3_S:   return (cols / 256) * 110;
            case WeightFormat::GGUF_IQ1_S:   return (cols / 256) * 50;
            case WeightFormat::GGUF_IQ1_M:   return (cols / 256) * 56;
            case WeightFormat::ST_AWQ_INT4:
            case WeightFormat::ST_GPTQ_INT4: return (cols / 8) * 4;
            case WeightFormat::ST_MXFP4:     return cols / 2;
            default:                         return cols * 2;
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

    static QuantLinearWeight from_q4_vnni4(const std::uint8_t* p, std::size_t r, std::size_t c, std::size_t pnr,
                                           bool sym_q4_0 = false) noexcept {
        QuantLinearWeight q(WeightFormat::Q4_VNNI4, p, r, c, 1.0f, nullptr, pnr);
        q.aux_dtype = sym_q4_0 ? 1u : 0u;
        return q;
    }

    static QuantLinearWeight from_awq_int4(const std::uint32_t* qweight, const std::uint8_t* scales,
                                           const std::uint32_t* qzeros, std::size_t r, std::size_t c,
                                           std::uint16_t grp_size = 128, std::uint8_t scale_dtype = 0) noexcept {
        QuantLinearWeight q(WeightFormat::ST_AWQ_INT4, reinterpret_cast<const std::uint8_t*>(qweight), r, c);
        q.aux_scales = scales;
        q.aux_zeros  = reinterpret_cast<const std::uint8_t*>(qzeros);
        q.group_size = grp_size;
        q.aux_dtype  = scale_dtype;
        return q;
    }

    static QuantLinearWeight from_gptq_int4(const std::uint32_t* qweight, const std::uint8_t* scales,
                                            const std::uint32_t* qzeros, std::size_t r, std::size_t c,
                                            std::uint16_t grp_size = 128, std::uint8_t scale_dtype = 0) noexcept {
        QuantLinearWeight q(WeightFormat::ST_GPTQ_INT4, reinterpret_cast<const std::uint8_t*>(qweight), r, c);
        q.aux_scales = scales;
        q.aux_zeros  = reinterpret_cast<const std::uint8_t*>(qzeros);
        q.group_size = grp_size;
        q.aux_dtype  = scale_dtype;
        return q;
    }

    static QuantLinearWeight from_mxfp4(const std::uint8_t* blocks, const std::uint8_t* scales_e8m0,
                                        std::size_t r, std::size_t c, std::uint16_t grp_size = 32) noexcept {
        QuantLinearWeight q(WeightFormat::ST_MXFP4, blocks, r, c);
        q.aux_scales = scales_e8m0;
        q.group_size = grp_size;
        q.aux_dtype  = 2; // E8M0
        return q;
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
        if (q.rows == 0) return fail(ErrorCode::InvalidDimension, "Zero rows in GGUF weight");
        q.cols = tv.numel() / q.rows;
        switch (tv.type) {
            case GgmlType::BF16:    q.format = WeightFormat::BF16; break;
            case GgmlType::F16:     q.format = WeightFormat::F16;  break;
            case GgmlType::F32:     q.format = WeightFormat::F32;  break;
            case GgmlType::Q8_0:    q.format = WeightFormat::GGUF_Q8_0; break;
            case GgmlType::Q4_0:    q.format = WeightFormat::GGUF_Q4_0; break;
            case GgmlType::Q4_1:    q.format = WeightFormat::GGUF_Q4_1; break;
            case GgmlType::Q5_0:    q.format = WeightFormat::GGUF_Q5_0; break;
            case GgmlType::Q5_1:    q.format = WeightFormat::GGUF_Q5_1; break;
            case GgmlType::Q2_K:    q.format = WeightFormat::GGUF_Q2_K; break;
            case GgmlType::Q3_K:    q.format = WeightFormat::GGUF_Q3_K; break;
            case GgmlType::Q4_K:    q.format = WeightFormat::GGUF_Q4_K; break;
            case GgmlType::Q5_K:    q.format = WeightFormat::GGUF_Q5_K; break;
            case GgmlType::Q6_K:    q.format = WeightFormat::GGUF_Q6_K; break;
            case GgmlType::IQ4_NL:  q.format = WeightFormat::GGUF_IQ4_NL; break;
            case GgmlType::IQ4_XS:  q.format = WeightFormat::GGUF_IQ4_XS; break;
            case GgmlType::IQ3_XXS: q.format = WeightFormat::GGUF_IQ3_XXS; break;
            case GgmlType::IQ2_XXS: q.format = WeightFormat::GGUF_IQ2_XXS; break;
            case GgmlType::IQ2_XS:  q.format = WeightFormat::GGUF_IQ2_XS; break;
            case GgmlType::IQ2_S:   q.format = WeightFormat::GGUF_IQ2_S; break;
            case GgmlType::IQ3_S:   q.format = WeightFormat::GGUF_IQ3_S; break;
            case GgmlType::IQ1_S:   q.format = WeightFormat::GGUF_IQ1_S; break;
            case GgmlType::IQ1_M:   q.format = WeightFormat::GGUF_IQ1_M; break;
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
        if (rows == 0) return fail(ErrorCode::InvalidDimension, "Zero rows in weight: " + weight_key);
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
                    else if (stv->dtype == DType::F16) { std::uint16_t h; std::memcpy(&h, stv->ptr, 2); scalar_scale = fp16_to_f32(h); }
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
        if (tv->dtype == DType::BF16 || tv->dtype == DType::F32 || tv->dtype == DType::F16) {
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
#if (defined(__F16C__) || defined(_MSC_VER)) && (defined(__AVX2__) || defined(__AVX512F__)) && (defined(__x86_64__) || defined(_M_X64))
    return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);
    std::uint32_t sign = (b >> 16) & 0x8000u;
    std::uint32_t abs_b = b & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u) return static_cast<std::uint16_t>(sign | 0x7E00u); // NaN -> qNaN
    if (abs_b == 0x7F800000u) return static_cast<std::uint16_t>(sign | 0x7C00u); // Inf
    int exp = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = b & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        std::uint32_t round_bit = 1u << (shift - 1);
        return static_cast<std::uint16_t>(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    std::uint32_t lsb = (mant >> 13) & 1u;
    std::uint32_t rounded = (static_cast<std::uint32_t>(exp) << 10) + ((mant + 0x00000FFFu + lsb) >> 13);
    if (rounded >= 0x7C00u) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | rounded);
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
    if (tile::is_compact(target_fmt)) { // needs a kernel on this CPU; otherwise the weight stays as it is
        const tile::CompactKernel* k = tile::compact_kernel();
        if (tile::compact_format(src.format) != target_fmt || src.cols % tile::kCompactCols != 0 || k == nullptr || k->run(target_fmt) == nullptr) return src;
        const std::size_t L = k->lanes, panels = (src.rows + L - 1) / L;
        QuantLinearWeight w(target_fmt, nullptr, src.rows, src.cols, 1.0f, nullptr, L);
        const std::size_t bytes = w.row_bytes() * L, stride = src.row_bytes();
        BufT buf(panels * bytes);
        const auto pack = [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p)
                tile::pack_compact_panel(src.format, src.ptr + p * L * stride, stride, std::min(L, src.rows - p * L), src.cols, L, buf.data() + p * bytes);
        };
        if (pool) pool->parallel_for(panels, 1, 0, pack);
        else      pack(0, panels, 0);
        w.ptr = buf.data();
        arena.push_back(std::move(buf));
        return w;
    }

    const std::size_t R = src.rows;
    const std::size_t K = src.cols;
    WeightFormat eff_fmt = (target_fmt == WeightFormat::Empty) ? src.format : target_fmt;
    bool force_linear_pack = (eff_fmt == WeightFormat::BF16_PACKED || eff_fmt == WeightFormat::F32_PACKED);
    bool want_vnni2 = (eff_fmt == WeightFormat::BF16_VNNI2);
    bool want_vnni4 = (eff_fmt == WeightFormat::Q8_VNNI4);
    bool want_q4_vnni4 = (eff_fmt == WeightFormat::Q4_VNNI4);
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
    if (eff_fmt == WeightFormat::Q4_VNNI4) {
        eff_fmt = (src.format == WeightFormat::GGUF_Q4_K) ? WeightFormat::GGUF_Q4_K : WeightFormat::GGUF_Q4_0;
        pack_b = true;
        want_q4_vnni4 = true;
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

    // Support direct zero-dequant repack of GGUF Q8_0 -> Q8_VNNI4 and Q4_0 / Q4_K -> Q4_VNNI4 when requested
    if (src.format == WeightFormat::GGUF_Q8_0 && eff_fmt == WeightFormat::GGUF_Q8_0 &&
        (want_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16))) &&
        (K % 32) == 0) {
        const std::size_t nr = pick_vnni_nr();
        BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q8_vnni4(R, K, nr));
        pack::pack_b_q8_vnni4_from_q8_0(src.ptr, R, K, nr, packed_buf.data(), fp16_to_f32, pool);
        return QuantLinearWeight::from_q8_vnni4(shard_and_store(packed_buf), R, K, nr);
    }
    if (src.format == WeightFormat::GGUF_Q4_0 && eff_fmt == WeightFormat::GGUF_Q4_0 &&
        (want_q4_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16))) &&
        (K % 32) == 0) {
        const std::size_t nr = pick_vnni_nr();
        BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q4_vnni4(R, K, nr));
        pack::pack_b_q4_vnni4_from_q4_0(src.ptr, R, K, nr, packed_buf.data(), fp16_to_f32, pool);
        return QuantLinearWeight::from_q4_vnni4(shard_and_store(packed_buf), R, K, nr, true);
    }
    if (src.format == WeightFormat::GGUF_Q4_K && eff_fmt == WeightFormat::GGUF_Q4_K &&
        (want_q4_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16))) &&
        (K % 256) == 0) {
        const std::size_t nr = pick_vnni_nr();
        BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q4_vnni4(R, K, nr));
        pack::pack_b_q4_vnni4_from_q4_k(src.ptr, R, K, nr, packed_buf.data(), fp16_to_f32, pool);
        return QuantLinearWeight::from_q4_vnni4(shard_and_store(packed_buf), R, K, nr);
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
            pool->parallel_for(R, 8, pool->num_workers(), deq_rows);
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
                    float smax = 0.0f; // signed value with the largest magnitude
                    for (int j = 0; j < 32; ++j) {
                        if (std::abs(fblk[j]) > amax) { amax = std::abs(fblk[j]); smax = fblk[j]; }
                    }
                    if (is_q4) {
                        // llama.cpp quantize_row_q4_0_ref: d = max / -8 maps the extreme value exactly onto code 0
                        // and uses the full asymmetric [-8, 7] range (~40% lower error than a symmetric amax/7.5).
                        const float d_f = smax / -8.0f;
                        const float inv_d = d_f != 0.0f ? (1.0f / d_f) : 0.0f;
                        std::uint16_t dh = f32_to_fp16(d_f);
                        std::uint8_t* bp = dr + b * 18;
                        std::memcpy(bp, &dh, 2);
                        for (int j = 0; j < 16; ++j) {
                            int q0 = std::min(15, static_cast<int>(static_cast<std::int8_t>(fblk[j] * inv_d + 8.5f)));
                            int q1 = std::min(15, static_cast<int>(static_cast<std::int8_t>(fblk[j + 16] * inv_d + 8.5f)));
                            bp[2 + j] = static_cast<std::uint8_t>(std::max(0, q0) | (std::max(0, q1) << 4));
                        }
                    } else {
                        // llama.cpp quantize_row_q8_0_ref: id = 1 / (amax / 127) from the unrounded scale
                        const float d_f = amax / 127.0f;
                        std::uint16_t dh = f32_to_fp16(d_f);
                        float inv_d = d_f > 0.0f ? (1.0f / d_f) : 0.0f;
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
        if (is_q4 && (want_q4_vnni4 || (pack_b && (requested_nr == 0 || requested_nr == 8 || requested_nr == 16)))) {
            const std::size_t nr = pick_vnni_nr();
            BufT packed_buf = alloc_weight_buf(pack::packed_b_bytes_q4_vnni4(R, K, nr));
            pack::pack_b_q4_vnni4_from_q4_0(buf.data(), R, K, nr, packed_buf.data(), fp16_to_f32, pool);
            return QuantLinearWeight::from_q4_vnni4(shard_and_store(packed_buf), R, K, nr, true);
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

inline void unpack_q3k_scales(const std::uint8_t* sc12, std::int8_t out16[16]) noexcept {
    std::uint32_t aux[4]{};
    std::memcpy(aux, sc12, 12);
    constexpr std::uint32_t kmask1 = 0x03030303u;
    constexpr std::uint32_t kmask2 = 0x0f0f0f0fu;
    const std::uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::memcpy(out16, aux, 16);
}

inline constexpr std::int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline constexpr float k_mxfp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_f32(std::uint8_t e) noexcept {
    if (e == 255u) return 0.0f;
    std::uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
    return std::bit_cast<float>(bits);
}

inline float read_aux_group_scale(const QuantLinearWeight& W, std::size_t idx) noexcept {
    if (!W.aux_scales) return 1.0f;
    if (W.aux_dtype == 1u) {
        bf16 v;
        std::memcpy(&v, W.aux_scales + idx * 2, 2);
        return v.to_float();
    }
    if (W.aux_dtype == 2u) {
        return e8m0_to_f32(W.aux_scales[idx]);
    }
    std::uint16_t h = 0;
    std::memcpy(&h, W.aux_scales + idx * 2, 2);
    return fp16_to_f32(h);
}

inline constexpr std::uint8_t k_awq_nibble_order[8] = {0, 2, 4, 6, 1, 3, 5, 7};

inline int read_packed_int4_word(const std::uint32_t* row_words, std::size_t k, bool is_awq) noexcept {
    const std::uint32_t w = row_words[k >> 3];
    const std::size_t lane = is_awq ? k_awq_nibble_order[k & 7u] : (k & 7u);
    return static_cast<int>((w >> (lane * 4u)) & 0x0Fu);
}

inline int read_group_zero(const QuantLinearWeight& W, std::size_t row_idx, std::size_t g, std::size_t n_groups, bool is_awq) noexcept {
    if (!W.aux_zeros) return 8;
    const std::size_t zwords_per_row = (n_groups + 7) / 8;
    const std::uint32_t* zrow = reinterpret_cast<const std::uint32_t*>(W.aux_zeros) + row_idx * zwords_per_row;
    const std::size_t lane = is_awq ? k_awq_nibble_order[g & 7u] : (g & 7u);
    const int qz = static_cast<int>((zrow[g >> 3] >> (lane * 4u)) & 0x0Fu);
    return is_awq ? qz : (qz + 1);
}

inline constexpr std::uint8_t k_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

inline constexpr std::uint8_t k_kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

inline constexpr std::uint64_t k_iq2xxs_grid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL
};

inline constexpr std::uint32_t k_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
};

inline void apply_swiglu_f32_to_bf16(const float* __restrict g, const float* __restrict u,
                                     bf16* __restrict dst, std::size_t len) noexcept {
    drex::ops::apply_swiglu_f32_to_bf16(g, u, dst, len);
}

inline void apply_geglu_f32_to_bf16(const float* __restrict g, const float* __restrict u,
                                    bf16* __restrict dst, std::size_t len) noexcept {
    drex::ops::apply_geglu_f32_to_bf16(g, u, dst, len);
}

} // namespace detail

// ============================================================================
// High-Throughput AVX-512 VNNI / AVX2 INT8 Activation Quantization & Dot Kernels
// Eliminates 512-bit Port-5 sign-extension bottlenecks on Q4_0 & Q8_0 by using
// hardware `vpdpbusd` (unsigned u8 * signed s8 -> i32, 32 weights / instruction!).
// ============================================================================
namespace vnni {

using ActBlockQ8 = pack::VnniActBlockQ8;

// Sums over 16 values, for weights with one scale per 16 columns (Q6_K)
inline void add_half_sums(ActBlockQ8* dst, std::size_t nb) noexcept {
    for (std::size_t b = 0; b < nb; ++b)
        for (std::size_t h = 0; h < 2; ++h) {
            std::int32_t sum = 0;
            for (std::size_t i = 0; i < 16; ++i) sum += dst[b].qs[16 * h + i];
            dst[b].d_half[h] = dst[b].d * static_cast<float>(sum);
        }
}

inline void quantize_row_act_q8(const float* __restrict src, ActBlockQ8* __restrict dst, std::size_t K) noexcept {
    const std::size_t nb = K / 32;
#if defined(__AVX512F__)
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        __m512 x0 = _mm512_loadu_ps(x);
        __m512 x1 = _mm512_loadu_ps(x + 16);
        __m512 m0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), abs_mask));
        __m512 m1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), abs_mask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if (amax < 1e-30f) {
            dst[b].d = 0.0f;
            dst[b].d_sum8 = 0.0f;
            dst[b].d_sum128 = 0.0f;
            dst[b].sum8 = 0;
            dst[b].sum128 = 0;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        __m512 vinv = _mm512_set1_ps(inv_d);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, vinv));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, vinv));
        std::int32_t isum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs),      _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm512_cvtsepi32_epi8(q1));
        dst[b].d        = d;
        dst[b].d_sum8   = d * 8.0f   * static_cast<float>(isum);
        dst[b].d_sum128 = d * 128.0f * static_cast<float>(isum);
        dst[b].sum8     = isum * 8;
        dst[b].sum128   = isum * 128;
    }
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
#  if defined(__AVX2__)
        __m256 m0 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x));
        __m256 m1 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 8));
        __m256 m2 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 16));
        __m256 m3 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + 24));
        __m256 mm = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h  = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        amax = _mm_cvtss_f32(h);
#  elif defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t mm = vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(x)),      vabsq_f32(vld1q_f32(x + 4))),
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 8)),  vabsq_f32(vld1q_f32(x + 12))));
        float32x4_t mm2 = vmaxq_f32(
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 16)), vabsq_f32(vld1q_f32(x + 20))),
            vmaxq_f32(vabsq_f32(vld1q_f32(x + 24)), vabsq_f32(vld1q_f32(x + 28))));
        mm = vmaxq_f32(mm, mm2);
#    if defined(__aarch64__)
        amax = vmaxvq_f32(mm);
#    else
        float32x2_t h = vpmax_f32(vget_low_f32(mm), vget_high_f32(mm));
        h = vpmax_f32(h, h);
        amax = vget_lane_f32(h, 0);
#    endif
#  else
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(x[j]));
#  endif
        if (amax < 1e-30f) {
            dst[b].d = 0.0f;
            dst[b].d_sum8 = 0.0f;
            dst[b].d_sum128 = 0.0f;
            dst[b].sum8 = 0;
            dst[b].sum128 = 0;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        std::int32_t isum = 0;
#  if defined(__AVX2__)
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
#  elif defined(__aarch64__)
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
#  else
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::round(x[j] * inv_d));
            q = std::clamp(q, -127, 127);
            dst[b].qs[j] = static_cast<std::int8_t>(q);
            isum += q;
        }
#  endif
        dst[b].d        = d;
        dst[b].d_sum8   = d * 8.0f   * static_cast<float>(isum);
        dst[b].d_sum128 = d * 128.0f * static_cast<float>(isum);
        dst[b].sum8     = isum * 8;
        dst[b].sum128   = isum * 128;
    }
#endif
    add_half_sums(dst, nb);
}

// Direct BF16 -> ActBlockQ8 quantization (eliminates intermediate M*K FP32 buffer & L2 flush!)
inline void quantize_bf16_row_act_q8(const bf16* __restrict src, ActBlockQ8* __restrict dst, std::size_t K) noexcept {
    const std::size_t nb = K / 32;
#if defined(__AVX512F__)
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint16_t* bp = reinterpret_cast<const std::uint16_t*>(src + b * 32);
        __m512 x0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp))),      16));
        __m512 x1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16))), 16));
        __m512 m0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), abs_mask));
        __m512 m1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), abs_mask));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if (amax < 1e-30f) {
            dst[b].d = 0.0f;
            dst[b].d_sum8 = 0.0f;
            dst[b].d_sum128 = 0.0f;
            dst[b].sum8 = 0;
            dst[b].sum128 = 0;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        __m512 vinv = _mm512_set1_ps(inv_d);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, vinv));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, vinv));
        std::int32_t isum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs),      _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm512_cvtsepi32_epi8(q1));
        dst[b].d        = d;
        dst[b].d_sum8   = d * 8.0f   * static_cast<float>(isum);
        dst[b].d_sum128 = d * 128.0f * static_cast<float>(isum);
        dst[b].sum8     = isum * 8;
        dst[b].sum128   = isum * 128;
    }
#elif defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint16_t* bp = reinterpret_cast<const std::uint16_t*>(src + b * 32);
        __m256 x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp))),      16));
        __m256 x1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 8))),  16));
        __m256 x2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16))), 16));
        __m256 x3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 24))), 16));
        __m256 mm = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3)));
        __m128 h  = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (amax < 1e-30f) {
            dst[b].d = 0.0f;
            dst[b].d_sum8 = 0.0f;
            dst[b].d_sum128 = 0.0f;
            dst[b].sum8 = 0;
            dst[b].sum128 = 0;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        __m256 vinv = _mm256_set1_ps(inv_d);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vinv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vinv));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vinv));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vinv));
        __m256i s01 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        std::int32_t isum = _mm_cvtsi128_si32(s128);

        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), p8);
        dst[b].d        = d;
        dst[b].d_sum8   = d * 8.0f   * static_cast<float>(isum);
        dst[b].d_sum128 = d * 128.0f * static_cast<float>(isum);
        dst[b].sum8     = isum * 8;
        dst[b].sum128   = isum * 128;
    }
#else
    alignas(64) float tmp[32];
    for (std::size_t b = 0; b < nb; ++b) {
        simd::bf16_to_f32_row(src + b * 32, tmp, 32);
        quantize_row_act_q8(tmp, dst + b, 32);
    }
#endif
    add_half_sums(dst, nb);
}

inline void quantize_bf16_act_q8_parallel(
    const bf16* __restrict src, ActBlockQ8* __restrict dst,
    std::size_t M, std::size_t K, ThreadPool& pool, std::size_t num_threads)
{
    const std::size_t nb = K / 32;
    if (M >= 2 && num_threads > 1 && M * K >= 16384) {
        pool.parallel_for_static(M, 1, num_threads, [&](std::size_t m0, std::size_t m1, std::size_t) {
            for (std::size_t m = m0; m < m1; ++m) {
                quantize_bf16_row_act_q8(src + m * K, dst + m * nb, K);
            }
        });
    } else {
        for (std::size_t m = 0; m < M; ++m) {
            quantize_bf16_row_act_q8(src + m * K, dst + m * nb, K);
        }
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

// The 4-row kernels read four streams that jump every row group, which hardware prefetchers follow poorly. Each block
// therefore requests the same bytes of the next group: every line is asked for once, a whole group ahead of its use.
// Measured on x86 (+45-80% on weights in DRAM); not used on ARM until measured there.
inline void prefetch_next_rows([[maybe_unused]] const std::uint8_t* at, [[maybe_unused]] std::size_t stride,
                               [[maybe_unused]] std::size_t block_bytes) noexcept {
#if defined(__AVX2__)
    for (std::size_t r = 4; r < 8; ++r)
        for (std::size_t off = 0; off < block_bytes; off += 64) simd::prefetch_t0(at + r * stride + off);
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
        prefetch_next_rows(r0 + boff, stride, 18);
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);

#if defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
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
        prefetch_next_rows(r0 + boff, stride, 22);
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
#if defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
        __m128 dw4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0,
            static_cast<short>(dh3), static_cast<short>(dh2),
            static_cast<short>(dh1), static_cast<short>(dh0)));
#else
        __m128 dw4 = _mm_set_ps(fp16_to_f32(dh3), fp16_to_f32(dh2), fp16_to_f32(dh1), fp16_to_f32(dh0));
#endif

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
        prefetch_next_rows(r0 + boff, stride, 144);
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

inline void dot4_q5_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i c16 = _mm256_set1_epi8(16);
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
        const std::size_t boff = b * 176;
        prefetch_next_rows(r0 + boff, stride, 176);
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
        std::uint8_t u1 = 1u, u2 = 2u;
        for (int is = 0; is < 8; is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            const __m256i as1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab1.qs));
            const __m256i as2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab2.qs));
            const __m256i vu1 = _mm256_set1_epi8(static_cast<char>(u1));
            const __m256i vu2 = _mm256_set1_epi8(static_cast<char>(u2));
            const float sumx1 = ab1.d_sum8 * 0.125f;
            const float sumx2 = ab2.d_sum8 * 0.125f;
            const std::size_t qs_off = 48 + static_cast<std::size_t>(is / 2) * 32;

            auto step = [&](int r, __m256& acc, float& cr) {
                std::uint8_t sc1, m1, sc2, m2;
                unpack_sm(p[r] + 4, is + 0, sc1, m1);
                unpack_sm(p[r] + 4, is + 1, sc2, m2);
                cr -= dmin[r] * (static_cast<float>(m1) * sumx1 + static_cast<float>(m2) * sumx2);
                __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r] + qs_off));
                __m256i vqh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[r] + 16));
                __m256i h1  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, vu1), vu1), c16);
                __m256i h2  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, vu2), vu2), c16);
                __m256i q1  = _mm256_or_si256(_mm256_and_si256(raw, m0f), h1);
                __m256i q2  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), h2);
                __m256i dp1 = dpbusd256_u8s8(q1, as1);
                __m256i dp2 = dpbusd256_u8s8(q2, as2);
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

inline float dot1_q5_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i c16 = _mm256_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) { s_out = sc[idx] & 63u; m_out = sc[idx + 4] & 63u; }
        else { s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
               m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4)); }
    };
    for (std::size_t b = 0; b < nb_super; ++b, bp += 176) {
        std::uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
        float dw = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
        const __m256i vqh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
        std::uint8_t u1 = 1u, u2 = 2u;
        for (int is = 0; is < 8; is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            std::uint8_t sc1, m1, sc2, m2;
            unpack_sm(bp + 4, is + 0, sc1, m1);
            unpack_sm(bp + 4, is + 1, sc2, m2);
            corr -= dmin * (static_cast<float>(m1) * (ab1.d_sum8 * 0.125f) + static_cast<float>(m2) * (ab2.d_sum8 * 0.125f));
            const __m256i vu1 = _mm256_set1_epi8(static_cast<char>(u1));
            const __m256i vu2 = _mm256_set1_epi8(static_cast<char>(u2));
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 48 + (is / 2) * 32));
            __m256i q1  = _mm256_or_si256(_mm256_and_si256(raw, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, vu1), vu1), c16));
            __m256i q2  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, vu2), vu2), c16));
            __m256i dp1 = dpbusd256_u8s8(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab1.qs)));
            __m256i dp2 = dpbusd256_u8s8(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab2.qs)));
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
        prefetch_next_rows(r0 + boff, stride, 210);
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
        prefetch_next_rows(r0 + boff, stride, 34);
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;

        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
#if defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
        __m128 dw4 = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0,
            static_cast<short>(dh3), static_cast<short>(dh2),
            static_cast<short>(dh1), static_cast<short>(dh0)));
#else
        __m128 dw4 = _mm_set_ps(fp16_to_f32(dh3), fp16_to_f32(dh2), fp16_to_f32(dh1), fp16_to_f32(dh0));
#endif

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
        prefetch_next_rows(r0 + boff, stride, 18);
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
        prefetch_next_rows(r0 + boff, stride, 34);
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

inline std::int32_t neon_dot16_u8s8(uint8x16_t wu8, int8x16_t as8) noexcept {
#  if defined(__ARM_FEATURE_MATMUL_INT8)
    return vaddvq_s32(vusdotq_s32(vdupq_n_s32(0), wu8, as8));
#  elif defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(wu8), as8));
#  else
    int8x16_t ws = vreinterpretq_s8_u8(wu8);
    int16x8_t p  = vmull_s8(vget_low_s8(ws), vget_low_s8(as8));
    p = vmlal_s8(p, vget_high_s8(ws), vget_high_s8(as8));
    int32x4_t iacc = vpaddlq_s16(p);
#    if defined(__aarch64__)
    return vaddvq_s32(iacc);
#    else
    int64x2_t p64 = vpaddlq_s32(iacc);
    return static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
}

inline std::int32_t neon_dot16_s8s8(int8x16_t ws8, int8x16_t as8) noexcept {
#  if defined(__ARM_FEATURE_DOTPROD)
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), ws8, as8));
#  else
    int16x8_t p = vmull_s8(vget_low_s8(ws8), vget_low_s8(as8));
    p = vmlal_s8(p, vget_high_s8(ws8), vget_high_s8(as8));
    int32x4_t iacc = vpaddlq_s16(p);
#    if defined(__aarch64__)
    return vaddvq_s32(iacc);
#    else
    int64x2_t p64 = vpaddlq_s32(iacc);
    return static_cast<std::int32_t>(vgetq_lane_s64(p64, 0) + vgetq_lane_s64(p64, 1));
#    endif
#  endif
}

inline void dot4_q5_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float corr0 = 0.0f, corr1 = 0.0f, corr2 = 0.0f, corr3 = 0.0f;

    auto block_dot = [&](const std::uint8_t* bp, int8x16_t as0, int8x16_t as1) noexcept -> std::int32_t {
        std::uint32_t qh = 0; std::memcpy(&qh, bp + 2, 4);
        std::uint8_t hb0[16], hb1[16];
        for (int j = 0; j < 16; ++j) {
            hb0[j] = ((qh >> j) & 1u) ? 16u : 0u;
            hb1[j] = ((qh >> (j + 16)) & 1u) ? 16u : 0u;
        }
        uint8x16_t raw = vld1q_u8(bp + 6);
        uint8x16_t w0  = vorrq_u8(vandq_u8(raw, m0f), vld1q_u8(hb0));
        uint8x16_t w1  = vorrq_u8(vshrq_n_u8(raw, 4), vld1q_u8(hb1));
        return neon_dot16_u8s8(w0, as0) + neon_dot16_u8s8(w1, as1);
    };

    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t boff = b * 22;
        prefetch_next_rows(r0 + boff, stride, 22);
        const std::uint8_t* p0 = r0 + 0 * stride + boff;
        const std::uint8_t* p1 = r0 + 1 * stride + boff;
        const std::uint8_t* p2 = r0 + 2 * stride + boff;
        const std::uint8_t* p3 = r0 + 3 * stride + boff;
        std::uint16_t dh0, dh1, dh2, dh3;
        std::memcpy(&dh0, p0, 2); std::memcpy(&dh1, p1, 2);
        std::memcpy(&dh2, p2, 2); std::memcpy(&dh3, p3, 2);
        float dw0 = fp16_to_f32(dh0), dw1 = fp16_to_f32(dh1), dw2 = fp16_to_f32(dh2), dw3 = fp16_to_f32(dh3);
        const float c16_sum = ab[b].d_sum8 * 2.0f; // 16 * d * sum(qs)
        corr0 -= dw0 * c16_sum; corr1 -= dw1 * c16_sum;
        corr2 -= dw2 * c16_sum; corr3 -= dw3 * c16_sum;
        int8x16_t as0 = vld1q_s8(ab[b].qs), as1 = vld1q_s8(ab[b].qs + 16);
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

inline float dot1_q5_0_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb,
                              const std::uint8_t* __restrict bp) noexcept
{
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f, corr = 0.0f;
    for (std::size_t b = 0; b < nb; ++b, bp += 22) {
        std::uint16_t dh = 0; std::uint32_t qh = 0;
        std::memcpy(&dh, bp, 2); std::memcpy(&qh, bp + 2, 4);
        float dw = fp16_to_f32(dh);
        corr -= dw * (ab[b].d_sum8 * 2.0f);
        std::uint8_t hb0[16], hb1[16];
        for (int j = 0; j < 16; ++j) {
            hb0[j] = ((qh >> j) & 1u) ? 16u : 0u;
            hb1[j] = ((qh >> (j + 16)) & 1u) ? 16u : 0u;
        }
        uint8x16_t raw = vld1q_u8(bp + 6);
        uint8x16_t w0  = vorrq_u8(vandq_u8(raw, m0f), vld1q_u8(hb0));
        uint8x16_t w1  = vorrq_u8(vshrq_n_u8(raw, 4), vld1q_u8(hb1));
        int8x16_t as0  = vld1q_s8(ab[b].qs), as1 = vld1q_s8(ab[b].qs + 16);
        std::int32_t id = neon_dot16_u8s8(w0, as0) + neon_dot16_u8s8(w1, as1);
        acc += (dw * ab[b].d) * static_cast<float>(id);
    }
    return acc + corr;
}

inline void dot4_q4_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc[4]{}, corr[4]{};
    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) { s_out = sc[idx] & 63u; m_out = sc[idx + 4] & 63u; }
        else { s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
               m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4)); }
    };
    for (std::size_t b = 0; b < nb_super; ++b) {
        const std::size_t boff = b * 144;
        prefetch_next_rows(r0 + boff, stride, 144);
        const std::uint8_t* p[4] = { r0 + boff, r0 + stride + boff, r0 + 2 * stride + boff, r0 + 3 * stride + boff };
        float dw[4], dmin[4];
        for (int r = 0; r < 4; ++r) {
            std::uint16_t dh = 0, dmh = 0;
            std::memcpy(&dh, p[r], 2); std::memcpy(&dmh, p[r] + 2, 2);
            dw[r] = fp16_to_f32(dh); dmin[r] = fp16_to_f32(dmh);
        }
        for (int is = 0; is < 8; is += 2) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            int8x16_t a10 = vld1q_s8(ab1.qs), a11 = vld1q_s8(ab1.qs + 16);
            int8x16_t a20 = vld1q_s8(ab2.qs), a21 = vld1q_s8(ab2.qs + 16);
            const float sumx1 = ab1.d_sum8 * 0.125f, sumx2 = ab2.d_sum8 * 0.125f;
            const std::size_t qoff = 16 + static_cast<std::size_t>(is / 2) * 32;
            for (int r = 0; r < 4; ++r) {
                std::uint8_t sc1, m1, sc2, m2;
                unpack_sm(p[r] + 4, is + 0, sc1, m1);
                unpack_sm(p[r] + 4, is + 1, sc2, m2);
                corr[r] -= dmin[r] * (static_cast<float>(m1) * sumx1 + static_cast<float>(m2) * sumx2);
                uint8x16_t r0v = vld1q_u8(p[r] + qoff);
                uint8x16_t r1v = vld1q_u8(p[r] + qoff + 16);
                std::int32_t dp1 = neon_dot16_u8s8(vandq_u8(r0v, m0f), a10) + neon_dot16_u8s8(vandq_u8(r1v, m0f), a11);
                std::int32_t dp2 = neon_dot16_u8s8(vshrq_n_u8(r0v, 4), a20) + neon_dot16_u8s8(vshrq_n_u8(r1v, 4), a21);
                acc[r] += (dw[r] * static_cast<float>(sc1) * ab1.d) * static_cast<float>(dp1);
                acc[r] += (dw[r] * static_cast<float>(sc2) * ab2.d) * static_cast<float>(dp2);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = acc[r] + corr[r] + (bias4 ? bias4[r] : 0.0f);
}

inline float dot1_q4_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float acc = 0.0f, corr = 0.0f;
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
            uint8x16_t r0v = vld1q_u8(bp + 16 + (is / 2) * 32);
            uint8x16_t r1v = vld1q_u8(bp + 16 + (is / 2) * 32 + 16);
            std::int32_t dp1 = neon_dot16_u8s8(vandq_u8(r0v, m0f), vld1q_s8(ab1.qs))
                             + neon_dot16_u8s8(vandq_u8(r1v, m0f), vld1q_s8(ab1.qs + 16));
            std::int32_t dp2 = neon_dot16_u8s8(vshrq_n_u8(r0v, 4), vld1q_s8(ab2.qs))
                             + neon_dot16_u8s8(vshrq_n_u8(r1v, 4), vld1q_s8(ab2.qs + 16));
            acc += (dw * static_cast<float>(sc1) * ab1.d) * static_cast<float>(dp1);
            acc += (dw * static_cast<float>(sc2) * ab2.d) * static_cast<float>(dp2);
        }
    }
    return acc + corr;
}

inline void dot4_q5_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
    float acc[4]{}, corr[4]{};
    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) { s_out = sc[idx] & 63u; m_out = sc[idx + 4] & 63u; }
        else { s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
               m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4)); }
    };
    for (std::size_t b = 0; b < nb_super; ++b) {
        const std::size_t boff = b * 176;
        prefetch_next_rows(r0 + boff, stride, 176);
        const std::uint8_t* p[4] = { r0 + boff, r0 + stride + boff, r0 + 2 * stride + boff, r0 + 3 * stride + boff };
        float dw[4], dmin[4];
        for (int r = 0; r < 4; ++r) {
            std::uint16_t dh = 0, dmh = 0;
            std::memcpy(&dh, p[r], 2); std::memcpy(&dmh, p[r] + 2, 2);
            dw[r] = fp16_to_f32(dh); dmin[r] = fp16_to_f32(dmh);
        }
        std::uint8_t u1 = 1u, u2 = 2u;
        for (int is = 0; is < 8; is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            int8x16_t a10 = vld1q_s8(ab1.qs), a11 = vld1q_s8(ab1.qs + 16);
            int8x16_t a20 = vld1q_s8(ab2.qs), a21 = vld1q_s8(ab2.qs + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            const float sumx1 = ab1.d_sum8 * 0.125f, sumx2 = ab2.d_sum8 * 0.125f;
            const std::size_t qoff = 48 + static_cast<std::size_t>(is / 2) * 32;
            for (int r = 0; r < 4; ++r) {
                std::uint8_t sc1, m1, sc2, m2;
                unpack_sm(p[r] + 4, is + 0, sc1, m1);
                unpack_sm(p[r] + 4, is + 1, sc2, m2);
                corr[r] -= dmin[r] * (static_cast<float>(m1) * sumx1 + static_cast<float>(m2) * sumx2);
                uint8x16_t r0v = vld1q_u8(p[r] + qoff);
                uint8x16_t r1v = vld1q_u8(p[r] + qoff + 16);
                uint8x16_t qh0 = vld1q_u8(p[r] + 16);
                uint8x16_t qh1 = vld1q_u8(p[r] + 32);
                uint8x16_t q10 = vorrq_u8(vandq_u8(r0v, m0f), vandq_u8(vceqq_u8(vandq_u8(qh0, vu1), vu1), c16));
                uint8x16_t q11 = vorrq_u8(vandq_u8(r1v, m0f), vandq_u8(vceqq_u8(vandq_u8(qh1, vu1), vu1), c16));
                uint8x16_t q20 = vorrq_u8(vshrq_n_u8(r0v, 4), vandq_u8(vceqq_u8(vandq_u8(qh0, vu2), vu2), c16));
                uint8x16_t q21 = vorrq_u8(vshrq_n_u8(r1v, 4), vandq_u8(vceqq_u8(vandq_u8(qh1, vu2), vu2), c16));
                std::int32_t dp1 = neon_dot16_u8s8(q10, a10) + neon_dot16_u8s8(q11, a11);
                std::int32_t dp2 = neon_dot16_u8s8(q20, a20) + neon_dot16_u8s8(q21, a21);
                acc[r] += (dw[r] * static_cast<float>(sc1) * ab1.d) * static_cast<float>(dp1);
                acc[r] += (dw[r] * static_cast<float>(sc2) * ab2.d) * static_cast<float>(dp2);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = acc[r] + corr[r] + (bias4 ? bias4[r] : 0.0f);
}

inline float dot1_q5_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
    float acc = 0.0f, corr = 0.0f;
    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) { s_out = sc[idx] & 63u; m_out = sc[idx + 4] & 63u; }
        else { s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
               m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4)); }
    };
    for (std::size_t b = 0; b < nb_super; ++b, bp += 176) {
        std::uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
        float dw = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
        uint8x16_t qh0 = vld1q_u8(bp + 16), qh1 = vld1q_u8(bp + 32);
        std::uint8_t u1 = 1u, u2 = 2u;
        for (int is = 0; is < 8; is += 2, u1 = static_cast<std::uint8_t>(u1 << 2), u2 = static_cast<std::uint8_t>(u2 << 2)) {
            const auto& ab1 = ab[b * 8 + is + 0];
            const auto& ab2 = ab[b * 8 + is + 1];
            std::uint8_t sc1, m1, sc2, m2;
            unpack_sm(bp + 4, is + 0, sc1, m1);
            unpack_sm(bp + 4, is + 1, sc2, m2);
            corr -= dmin * (static_cast<float>(m1) * (ab1.d_sum8 * 0.125f) + static_cast<float>(m2) * (ab2.d_sum8 * 0.125f));
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            uint8x16_t r0v = vld1q_u8(bp + 48 + (is / 2) * 32);
            uint8x16_t r1v = vld1q_u8(bp + 48 + (is / 2) * 32 + 16);
            uint8x16_t q10 = vorrq_u8(vandq_u8(r0v, m0f), vandq_u8(vceqq_u8(vandq_u8(qh0, vu1), vu1), c16));
            uint8x16_t q11 = vorrq_u8(vandq_u8(r1v, m0f), vandq_u8(vceqq_u8(vandq_u8(qh1, vu1), vu1), c16));
            uint8x16_t q20 = vorrq_u8(vshrq_n_u8(r0v, 4), vandq_u8(vceqq_u8(vandq_u8(qh0, vu2), vu2), c16));
            uint8x16_t q21 = vorrq_u8(vshrq_n_u8(r1v, 4), vandq_u8(vceqq_u8(vandq_u8(qh1, vu2), vu2), c16));
            std::int32_t dp1 = neon_dot16_u8s8(q10, vld1q_s8(ab1.qs)) + neon_dot16_u8s8(q11, vld1q_s8(ab1.qs + 16));
            std::int32_t dp2 = neon_dot16_u8s8(q20, vld1q_s8(ab2.qs)) + neon_dot16_u8s8(q21, vld1q_s8(ab2.qs + 16));
            acc += (dw * static_cast<float>(sc1) * ab1.d) * static_cast<float>(dp1);
            acc += (dw * static_cast<float>(sc2) * ab2.d) * static_cast<float>(dp2);
        }
    }
    return acc + corr;
}

inline void dot4_q6_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                             const std::uint8_t* __restrict r0, std::size_t stride,
                             const float* bias4, float out[4]) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  c32 = vdupq_n_s8(32);
    float acc[4]{};
    for (std::size_t b = 0; b < nb_super; ++b) {
        const std::size_t boff = b * 210;
        prefetch_next_rows(r0 + boff, stride, 210);
        const std::uint8_t* p[4] = { r0 + boff, r0 + stride + boff, r0 + 2 * stride + boff, r0 + 3 * stride + boff };
        float dw[4];
        for (int r = 0; r < 4; ++r) {
            std::uint16_t dh = 0; std::memcpy(&dh, p[r] + 208, 2);
            dw[r] = fp16_to_f32(dh);
        }
        for (int half = 0; half < 2; ++half) {
            const auto& ab0 = ab[b * 8 + half * 4 + 0];
            const auto& ab1 = ab[b * 8 + half * 4 + 1];
            const auto& ab2 = ab[b * 8 + half * 4 + 2];
            const auto& ab3 = ab[b * 8 + half * 4 + 3];
            for (int is = 0; is < 2; ++is) {
                const int l0 = is * 16;
                int8x16_t a0 = vld1q_s8(ab0.qs + l0), a1 = vld1q_s8(ab1.qs + l0);
                int8x16_t a2 = vld1q_s8(ab2.qs + l0), a3 = vld1q_s8(ab3.qs + l0);
                for (int r = 0; r < 4; ++r) {
                    const std::uint8_t* ql = p[r] + half * 64 + l0;
                    const std::uint8_t* qh = p[r] + 128 + half * 32 + l0;
                    const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(p[r] + 192 + half * 8);
                    uint8x16_t ql0 = vld1q_u8(ql), ql1 = vld1q_u8(ql + 32), qhv = vld1q_u8(qh);
                    int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), c32);
                    int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), c32);
                    int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), c32);
                    int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), c32);
                    acc[r] += dw[r] * static_cast<float>(sc[is + 0]) * ab0.d * static_cast<float>(neon_dot16_s8s8(q0, a0));
                    acc[r] += dw[r] * static_cast<float>(sc[is + 2]) * ab1.d * static_cast<float>(neon_dot16_s8s8(q1, a1));
                    acc[r] += dw[r] * static_cast<float>(sc[is + 4]) * ab2.d * static_cast<float>(neon_dot16_s8s8(q2, a2));
                    acc[r] += dw[r] * static_cast<float>(sc[is + 6]) * ab3.d * static_cast<float>(neon_dot16_s8s8(q3, a3));
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = acc[r] + (bias4 ? bias4[r] : 0.0f);
}

inline float dot1_q6_k_act_q8(const ActBlockQ8* __restrict ab, std::size_t nb32,
                              const std::uint8_t* __restrict bp) noexcept
{
    const std::size_t nb_super = nb32 / 8;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  c32 = vdupq_n_s8(32);
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb_super; ++b, bp += 210) {
        std::uint16_t dh = 0; std::memcpy(&dh, bp + 208, 2);
        float dw = fp16_to_f32(dh);
        for (int half = 0; half < 2; ++half) {
            const auto& ab0 = ab[b * 8 + half * 4 + 0];
            const auto& ab1 = ab[b * 8 + half * 4 + 1];
            const auto& ab2 = ab[b * 8 + half * 4 + 2];
            const auto& ab3 = ab[b * 8 + half * 4 + 3];
            for (int is = 0; is < 2; ++is) {
                const int l0 = is * 16;
                const std::uint8_t* ql = bp + half * 64 + l0;
                const std::uint8_t* qh = bp + 128 + half * 32 + l0;
                const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192 + half * 8);
                uint8x16_t ql0 = vld1q_u8(ql), ql1 = vld1q_u8(ql + 32), qhv = vld1q_u8(qh);
                int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), c32);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), c32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), c32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), c32);
                acc += dw * static_cast<float>(sc[is + 0]) * ab0.d * static_cast<float>(neon_dot16_s8s8(q0, vld1q_s8(ab0.qs + l0)));
                acc += dw * static_cast<float>(sc[is + 2]) * ab1.d * static_cast<float>(neon_dot16_s8s8(q1, vld1q_s8(ab1.qs + l0)));
                acc += dw * static_cast<float>(sc[is + 4]) * ab2.d * static_cast<float>(neon_dot16_s8s8(q2, vld1q_s8(ab2.qs + l0)));
                acc += dw * static_cast<float>(sc[is + 6]) * ab3.d * static_cast<float>(neon_dot16_s8s8(q3, vld1q_s8(ab3.qs + l0)));
            }
        }
    }
    return acc;
}
#endif

} // namespace vnni

// ============================================================================
// Zero-Copy Single-Row Dequantization to BF16 / F32
// ============================================================================
namespace detail {

template <typename OutT>
inline OutT convert_dequant_out(float v) noexcept {
    if constexpr (std::is_same_v<OutT, bf16>) {
        return bf16::from_float(v);
    } else {
        return v;
    }
}

// Dequantise one 256-element super-block of the extended i-quants (IQ2_XS, IQ2_S, IQ3_S, IQ1_S, IQ1_M).
// Semantics follow llama.cpp ggml-quants.c dequantize_row_iq*.
inline bool is_iq_ext_format(WeightFormat f) noexcept {
    return f == WeightFormat::GGUF_IQ2_XS || f == WeightFormat::GGUF_IQ2_S || f == WeightFormat::GGUF_IQ3_S ||
           f == WeightFormat::GGUF_IQ1_S || f == WeightFormat::GGUF_IQ1_M;
}
inline std::size_t iq_ext_block_bytes(WeightFormat f) noexcept {
    switch (f) {
        case WeightFormat::GGUF_IQ2_XS: return 74;
        case WeightFormat::GGUF_IQ2_S:  return 82;
        case WeightFormat::GGUF_IQ3_S:  return 110;
        case WeightFormat::GGUF_IQ1_S:  return 50;
        case WeightFormat::GGUF_IQ1_M:  return 56;
        default:                        return 0;
    }
}
inline void dequant_iq_ext_block(WeightFormat f, const std::uint8_t* bp, float* y) noexcept {
    using namespace ops::detail;
    auto rd16 = [](const std::uint8_t* p) { std::uint16_t v = 0; std::memcpy(&v, p, 2); return v; };
    switch (f) {
        case WeightFormat::GGUF_IQ2_XS: {
            const float d = fp16_to_f32(rd16(bp));
            const std::uint8_t* qs8 = bp + 2;
            const std::uint8_t* scales = bp + 66;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                for (int l = 0; l < 4; ++l, y += 8) {
                    const std::uint16_t q = rd16(qs8 + 2 * (4 * ib32 + l));
                    const float db = d * (0.5f + static_cast<float>((scales[ib32] >> (4 * (l / 2))) & 0x0F)) * 0.25f;
                    const std::uint8_t* g = k_iq2xs_grid_ext[q & 511u];
                    const std::uint8_t signs = k_ksigns_iq2xs[q >> 9];
                    for (int j = 0; j < 8; ++j) y[j] = db * g[j] * ((signs & k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ2_S: {
            const float d = fp16_to_f32(rd16(bp));
            const std::uint8_t* qs = bp + 2;
            const std::uint8_t* signs = bp + 34;
            const std::uint8_t* qh = bp + 66;
            const std::uint8_t* scales = bp + 74;
            for (int i = 0; i < 32; ++i, y += 8) {
                const unsigned idx = qs[i] | (((qh[i / 4] >> (2 * (i % 4))) & 3u) << 8);
                const float db = d * (0.5f + static_cast<float>((scales[i / 4] >> (4 * ((i / 2) % 2))) & 0x0F)) * 0.25f;
                const std::uint8_t* g = k_iq2s_grid_ext[idx];
                for (int j = 0; j < 8; ++j) y[j] = db * g[j] * ((signs[i] & k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            return;
        }
        case WeightFormat::GGUF_IQ3_S: {
            const float d = fp16_to_f32(rd16(bp));
            const std::uint8_t* qs = bp + 2;
            const std::uint8_t* qh = bp + 66;
            const std::uint8_t* signs = bp + 74;
            const std::uint8_t* scales = bp + 106;
            for (int i = 0; i < 64; ++i) {
                const unsigned idx = qs[i] | (((qh[i / 8] >> (i % 8)) & 1u) << 8);
                const int sb = (4 * i) / 32;
                const float db = d * static_cast<float>(1 + 2 * ((scales[sb / 2] >> (4 * (sb % 2))) & 0x0F));
                const std::uint8_t* g = k_iq3s_grid_ext[idx];
                for (int j = 0; j < 4; ++j) {
                    const int e = 4 * i + j;
                    y[e] = db * g[j] * (((signs[e / 8] >> (e % 8)) & 1u) ? -1.0f : 1.0f);
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ1_S: {
            const float d = fp16_to_f32(rd16(bp));
            const std::uint8_t* qs = bp + 2;
            const std::uint8_t* qh8 = bp + 34;
            for (int k = 0; k < 8; ++k) {
                const std::uint16_t h = rd16(qh8 + 2 * k);
                const float dl = d * static_cast<float>(2 * ((h >> 12) & 7) + 1);
                const float delta = (h & 0x8000u) ? -k_iq1_delta : k_iq1_delta;
                for (int l = 0; l < 4; ++l, y += 8) {
                    const unsigned idx = qs[4 * k + l] | (((h >> (3 * l)) & 7u) << 8);
                    const std::int8_t* g = k_iq1s_grid_ext[idx];
                    for (int j = 0; j < 8; ++j) y[j] = dl * (static_cast<float>(g[j]) + delta);
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ1_M: {
            const std::uint8_t* qs = bp;
            const std::uint8_t* qh = bp + 32;
            std::uint16_t sc[4];
            for (int w = 0; w < 4; ++w) sc[w] = rd16(bp + 48 + 2 * w);
            const std::uint16_t dbits = static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                                    ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = fp16_to_f32(dbits);
            for (int i = 0; i < 32; ++i, y += 8) {
                const int s = i / 2; // one 3-bit scale per 16 elements
                const float dl = d * static_cast<float>(2 * ((sc[s / 4] >> (3 * (s % 4))) & 7) + 1);
                const unsigned nib = (qh[i / 2] >> (4 * (i % 2))) & 0x0Fu;
                const unsigned idx = qs[i] | ((nib & 7u) << 8);
                const float delta = (nib & 8u) ? -k_iq1_delta : k_iq1_delta;
                const std::int8_t* g = k_iq1s_grid_ext[idx];
                for (int j = 0; j < 8; ++j) y[j] = dl * (static_cast<float>(g[j]) + delta);
            }
            return;
        }
        default:
            for (int j = 0; j < 256; ++j) y[j] = 0.0f;
    }
}

template <typename OutT>
inline void dequantize_row_impl(const QuantLinearWeight& W, std::size_t row_idx, OutT* __restrict out) noexcept {
    if (is_iq_ext_format(W.format)) {
        const std::size_t nb = W.cols / 256, bb = iq_ext_block_bytes(W.format);
        const std::uint8_t* bp = W.ptr + row_idx * nb * bb;
        alignas(64) float tmp[256];
        for (std::size_t b = 0; b < nb; ++b, bp += bb) {
            dequant_iq_ext_block(W.format, bp, tmp);
            for (int j = 0; j < 256; ++j) out[b * 256 + j] = convert_dequant_out<OutT>(tmp[j]);
        }
        return;
    }
    const std::size_t K = W.cols;
    (void)K;
    switch (W.format) {
        case WeightFormat::BF16: {
            const bf16* src = reinterpret_cast<const bf16*>(W.ptr) + row_idx * K;
            if (W.tensor_scale == 1.0f && W.row_scales == nullptr) {
                if constexpr (std::is_same_v<OutT, bf16>) {
                    std::memcpy(out, src, K * sizeof(bf16));
                } else {
                    simd::bf16_to_f32_row(src, out, K);
                }
            } else {
                float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
                for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(src[k].to_float() * sc);
            }
            return;
        }
        case WeightFormat::BF16_PACKED: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const bf16* panel = reinterpret_cast<const bf16*>(W.ptr) + p * K * nr;
            for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(panel[k * nr + off].to_float());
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
                out[k0] = convert_dequant_out<OutT>(bp[0].to_float());
                if (k0 + 1 < K) out[k0 + 1] = convert_dequant_out<OutT>(bp[1].to_float());
            }
            return;
        }
        case WeightFormat::F32_PACKED: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const float* panel = reinterpret_cast<const float*>(W.ptr) + p * K * nr;
            for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(panel[k * nr + off]);
            return;
        }
        case WeightFormat::F16: {
            const std::uint16_t* src = reinterpret_cast<const std::uint16_t*>(W.ptr) + row_idx * K;
            for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(fp16_to_f32(src[k]));
            return;
        }
        case WeightFormat::F32: {
            const float* src = reinterpret_cast<const float*>(W.ptr) + row_idx * K;
            if constexpr (std::is_same_v<OutT, bf16>) {
                simd::f32_to_bf16_row(src, out, K);
            } else {
                std::memcpy(out, src, K * sizeof(float));
            }
            return;
        }
        case WeightFormat::FP8_E4M3: {
            const auto& lut = fp8_e4m3_lut();
            const std::uint8_t* src = W.ptr + row_idx * K;
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(lut[src[k]] * sc);
            return;
        }
        case WeightFormat::INT8_SCALED: {
            const std::int8_t* src = reinterpret_cast<const std::int8_t*>(W.ptr) + row_idx * K;
            float sc = W.row_scales ? W.row_scales[row_idx] : W.tensor_scale;
            for (std::size_t k = 0; k < K; ++k) out[k] = convert_dequant_out<OutT>(static_cast<float>(src[k]) * sc);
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
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = convert_dequant_out<OutT>(d * static_cast<float>(qs[j]));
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
                        out[b * 32 + q * 4 + j] = convert_dequant_out<OutT>(d * static_cast<float>(static_cast<int>(qb[j]) - 128));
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
                    out[b * 32 + j]      = convert_dequant_out<OutT>(d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8));
                    out[b * 32 + j + 16] = convert_dequant_out<OutT>(d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8));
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
                OutT* ob = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                    std::uint8_t sc1, m1, sc2, m2;
                    detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                    detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        ob[j + l]      = convert_dequant_out<OutT>(d1 * static_cast<float>(qs[l] & 0x0Fu) - min1);
                        ob[j + 32 + l] = convert_dequant_out<OutT>(d2 * static_cast<float>(qs[l] >> 4)    - min2);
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
                OutT* ob = out + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    const int q0  = (static_cast<int>(qs[j] & 0x0Fu) | xh0) - 16;
                    const int q1  = (static_cast<int>(qs[j] >> 4)    | xh1) - 16;
                    ob[j]      = convert_dequant_out<OutT>(d * static_cast<float>(q0));
                    ob[j + 16] = convert_dequant_out<OutT>(d * static_cast<float>(q1));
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
                OutT* ob = out + b * 256;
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
                        ob[j + l]      = convert_dequant_out<OutT>(d1 * static_cast<float>(q1) - min1);
                        ob[j + 32 + l] = convert_dequant_out<OutT>(d2 * static_cast<float>(q2) - min2);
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
                OutT* ob = out + b * 256;
                for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8, ob += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        ob[l + 0]  = convert_dequant_out<OutT>(d * sc[is + 0] * q1);
                        ob[l + 32] = convert_dequant_out<OutT>(d * sc[is + 2] * q2);
                        ob[l + 64] = convert_dequant_out<OutT>(d * sc[is + 4] * q3);
                        ob[l + 96] = convert_dequant_out<OutT>(d * sc[is + 6] * q4);
                    }
                }
            }
            return;
        }
        case WeightFormat::Q4_VNNI4: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 16;
            const std::size_t nb = K / 32;
            const std::size_t blk_bytes = pack::q4_vnni4_block_bytes(nr);
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const std::uint8_t* panel = W.ptr + p * nb * blk_bytes;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = panel + b * blk_bytes;
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + nr;
                const float d = scales[off], m = mins[off];
                const std::uint8_t* qs = bp + nr * sizeof(float) * 2;
                for (std::size_t q = 0; q < 4; ++q) {
                    const std::uint8_t* qb = qs + q * (nr * 4) + off * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        out[b * 32 + q * 4 + j]      = convert_dequant_out<OutT>(d * static_cast<float>(qb[j] & 0x0Fu) + m);
                        out[b * 32 + 16 + q * 4 + j] = convert_dequant_out<OutT>(d * static_cast<float>(qb[j] >> 4)    + m);
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q4_1: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 20;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 20) {
                std::uint16_t dh = 0, mh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2);
                const float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const std::uint8_t* qs = bp + 4;
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = convert_dequant_out<OutT>(d * static_cast<float>(qs[j] & 0x0Fu) + m);
                    out[b * 32 + j + 16] = convert_dequant_out<OutT>(d * static_cast<float>(qs[j] >> 4)    + m);
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q5_1: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 24;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 24) {
                std::uint16_t dh = 0, mh = 0; std::uint32_t qh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2); std::memcpy(&qh, bp + 4, 4);
                const float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const std::uint8_t* qs = bp + 8;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    out[b * 32 + j]      = convert_dequant_out<OutT>(d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) | xh0) + m);
                    out[b * 32 + j + 16] = convert_dequant_out<OutT>(d * static_cast<float>(static_cast<int>(qs[j] >> 4)    | xh1) + m);
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q2_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 84;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 84) {
                const std::uint8_t* sc = bp;
                const std::uint8_t* q  = bp + 16;
                std::uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, bp + 80, 2); std::memcpy(&dmh, bp + 82, 2);
                const float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
                OutT* ob = out + b * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j, shift += 2) {
                        std::uint8_t s0 = sc[is++];
                        float dl = d * (s0 & 0x0Fu), ml = dmin * (s0 >> 4);
                        for (int l = 0; l < 16; ++l) ob[n + j * 32 + l] = convert_dequant_out<OutT>(dl * static_cast<float>((q[l] >> shift) & 3u) - ml);
                        s0 = sc[is++];
                        dl = d * (s0 & 0x0Fu); ml = dmin * (s0 >> 4);
                        for (int l = 0; l < 16; ++l) ob[n + j * 32 + 16 + l] = convert_dequant_out<OutT>(dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml);
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_Q3_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 110;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 110) {
                const std::uint8_t* hm = bp;
                const std::uint8_t* q  = bp + 32;
                std::int8_t scales[16];
                ops::detail::unpack_q3k_scales(bp + 96, scales);
                std::uint16_t dh = 0; std::memcpy(&dh, bp + 108, 2);
                const float d_all = fp16_to_f32(dh);
                OutT* ob = out + b * 256;
                int is = 0; std::uint8_t m = 1u;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j, shift += 2, m = static_cast<std::uint8_t>(m << 1)) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            int w = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            ob[n + j * 32 + l] = convert_dequant_out<OutT>(dl * static_cast<float>(w));
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            int w = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            ob[n + j * 32 + 16 + l] = convert_dequant_out<OutT>(dl * static_cast<float>(w));
                        }
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ4_NL: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 18;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = convert_dequant_out<OutT>(d * static_cast<float>(ops::detail::kvalues_iq4nl[qs[j] & 0x0Fu]));
                    out[b * 32 + j + 16] = convert_dequant_out<OutT>(d * static_cast<float>(ops::detail::kvalues_iq4nl[qs[j] >> 4]));
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ4_XS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 136;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 136) {
                std::uint16_t dh = 0, sh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&sh, bp + 2, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* sl = bp + 4;
                const std::uint8_t* qs = bp + 8;
                OutT* ob = out + b * 256;
                for (int ib = 0; ib < 8; ++ib, qs += 16, ob += 32) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        ob[j]      = convert_dequant_out<OutT>(dl * static_cast<float>(ops::detail::kvalues_iq4nl[qs[j] & 0x0Fu]));
                        ob[j + 16] = convert_dequant_out<OutT>(dl * static_cast<float>(ops::detail::kvalues_iq4nl[qs[j] >> 4]));
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ3_XXS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 98;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 98) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                const std::uint8_t* sas = qs + 64;
                OutT* ob = out + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32, qs += 8) {
                    std::uint32_t aux32 = 0; std::memcpy(&aux32, sas + 4 * ib32, 4);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l, ob += 8) {
                        const std::uint8_t signs = ops::detail::k_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                        const std::uint32_t g1w = ops::detail::k_iq3xxs_grid[qs[2 * l + 0]];
                        const std::uint32_t g2w = ops::detail::k_iq3xxs_grid[qs[2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            float v1 = static_cast<float>((g1w >> (j * 8)) & 0xFFu);
                            float v2 = static_cast<float>((g2w >> (j * 8)) & 0xFFu);
                            ob[j + 0] = convert_dequant_out<OutT>(db * v1 * ((signs & ops::detail::k_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f));
                            ob[j + 4] = convert_dequant_out<OutT>(db * v2 * ((signs & ops::detail::k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
                        }
                    }
                }
            }
            return;
        }
        case WeightFormat::GGUF_IQ2_XXS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 66;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 66) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                OutT* ob = out + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    std::uint32_t aux32[2]{};
                    std::memcpy(aux32, qs + 8 * ib32, 8);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l, ob += 8) {
                        const std::uint8_t idx = static_cast<std::uint8_t>((aux32[0] >> (l * 8)) & 0xFFu);
                        const std::uint64_t gw = ops::detail::k_iq2xxs_grid[idx];
                        const std::uint8_t signs = ops::detail::k_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                        for (int j = 0; j < 8; ++j) {
                            float v = static_cast<float>((gw >> (j * 8)) & 0xFFu);
                            ob[j] = convert_dequant_out<OutT>(db * v * ((signs & ops::detail::k_kmask_iq2xs[j]) ? -1.0f : 1.0f));
                        }
                    }
                }
            }
            return;
        }
        case WeightFormat::ST_AWQ_INT4:
        case WeightFormat::ST_GPTQ_INT4: {
            const bool is_awq = (W.format == WeightFormat::ST_AWQ_INT4);
            const std::size_t gs = W.group_size ? W.group_size : 128;
            const std::size_t n_groups = (K + gs - 1) / gs;
            const std::uint32_t* wrow = reinterpret_cast<const std::uint32_t*>(W.ptr) + row_idx * (K / 8);
            for (std::size_t k = 0; k < K; ++k) {
                const std::size_t g = k / gs;
                const float sc = ops::detail::read_aux_group_scale(W, row_idx * n_groups + g);
                const int zp = ops::detail::read_group_zero(W, row_idx, g, n_groups, is_awq);
                const int q  = ops::detail::read_packed_int4_word(wrow, k, is_awq);
                out[k] = convert_dequant_out<OutT>(static_cast<float>(q - zp) * sc);
            }
            return;
        }
        case WeightFormat::ST_MXFP4: {
            const std::size_t gs = W.group_size ? W.group_size : 32;
            const std::size_t n_groups = (K + gs - 1) / gs;
            const std::uint8_t* wrow = W.ptr + row_idx * (K / 2);
            for (std::size_t g = 0; g < n_groups; ++g) {
                const float sc = ops::detail::read_aux_group_scale(W, row_idx * n_groups + g);
                const std::size_t k0 = g * gs;
                const std::size_t kend = std::min(K, k0 + gs);
                for (std::size_t k = k0; k < kend; ++k) {
                    const std::uint8_t byte = wrow[k >> 1];
                    const std::uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
                    out[k] = convert_dequant_out<OutT>(ops::detail::k_mxfp4_e2m1_lut[nib] * sc);
                }
            }
            return;
        }
        default:
            for (std::size_t k = 0; k < K; ++k) out[k] = OutT{};
    }
}

} // namespace detail

inline void dequantize_row_to_bf16(const QuantLinearWeight& W, std::size_t row_idx, bf16* __restrict out) noexcept {
    detail::dequantize_row_impl<bf16>(W, row_idx, out);
}

inline void dequantize_row_to_f32(const QuantLinearWeight& W, std::size_t row_idx, float* __restrict out) noexcept {
    if (tile::is_compact(W.format)) {
        const WeightFormat gguf = W.format == WeightFormat::Q4_K_PANELS ? WeightFormat::GGUF_Q4_K
                                : W.format == WeightFormat::Q5_K_PANELS ? WeightFormat::GGUF_Q5_K : WeightFormat::GGUF_Q6_K;
        static thread_local std::vector<std::uint8_t> row;
        QuantLinearWeight one(gguf, nullptr, 1, W.cols);
        row.resize(one.row_bytes());
        tile::unpack_compact_row(gguf, W.ptr + row_idx / W.pack_nr * W.pack_nr * W.row_bytes(), row_idx % W.pack_nr, W.pack_nr, W.cols, row.data());
        one.ptr = row.data();
        detail::dequantize_row_impl<float>(one, 0, out);
        return;
    }
    detail::dequantize_row_impl<float>(W, row_idx, out);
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
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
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
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8 || W.pack_nr == 4) ? W.pack_nr : 4;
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
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            for (; k + 64 <= K; k += 64) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  0), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k +  0))), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k + 16))), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 32), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k + 32))), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 48), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k + 48))), acc3);
            }
            for (; k + 16 <= K; k += 16) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k))), acc0);
            }
            s = simd::hsum_avx512(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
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

        case WeightFormat::Q4_VNNI4: {
            const std::size_t nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 16;
            const std::size_t nb = K / 32;
            const std::size_t blk_bytes = pack::q4_vnni4_block_bytes(nr);
            const std::size_t p = row_idx / nr, off = row_idx % nr;
            const std::uint8_t* panel = W.ptr + p * nb * blk_bytes;
            float total = 0.0f;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = panel + b * blk_bytes;
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + nr;
                const float d = scales[off], m = mins[off];
                const std::uint8_t* qs = bp + nr * sizeof(float) * 2;
                float bsum = 0.0f, asum = 0.0f;
                for (std::size_t q = 0; q < 4; ++q) {
                    const std::uint8_t* qb = qs + q * (nr * 4) + off * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        const float a0 = a[b * 32 + q * 4 + j];
                        const float a1 = a[b * 32 + 16 + q * 4 + j];
                        bsum += a0 * static_cast<float>(qb[j] & 0x0Fu) + a1 * static_cast<float>(qb[j] >> 4);
                        asum += a0 + a1;
                    }
                }
                total += d * bsum + m * asum;
            }
            return total;
        }

        case WeightFormat::GGUF_Q4_1: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 20;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 20) {
                std::uint16_t dh = 0, mh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2);
                const float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const std::uint8_t* qs = bp + 4;
                const float* ab = a + b * 32;
                float bsum = 0.0f, asum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    bsum += ab[j] * static_cast<float>(qs[j] & 0x0Fu) + ab[j + 16] * static_cast<float>(qs[j] >> 4);
                    asum += ab[j] + ab[j + 16];
                }
                total += d * bsum + m * asum;
            }
            return total;
        }

        case WeightFormat::GGUF_Q5_1: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 24;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 24) {
                std::uint16_t dh = 0, mh = 0; std::uint32_t qh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&mh, bp + 2, 2); std::memcpy(&qh, bp + 4, 4);
                const float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
                const std::uint8_t* qs = bp + 8;
                const float* ab = a + b * 32;
                float bsum = 0.0f, asum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    bsum += ab[j] * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) | xh0)
                          + ab[j + 16] * static_cast<float>(static_cast<int>(qs[j] >> 4) | xh1);
                    asum += ab[j] + ab[j + 16];
                }
                total += d * bsum + m * asum;
            }
            return total;
        }

        case WeightFormat::GGUF_Q2_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 84;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 84) {
                const std::uint8_t* sc = bp;
                const std::uint8_t* q  = bp + 16;
                std::uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, bp + 80, 2); std::memcpy(&dmh, bp + 82, 2);
                const float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
                const float* ab = a + b * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j, shift += 2) {
                        std::uint8_t s0 = sc[is++];
                        float dl = d * (s0 & 0x0Fu), ml = dmin * (s0 >> 4);
                        float dp = 0.0f, as = 0.0f;
                        for (int l = 0; l < 16; ++l) { float xv = ab[n + j * 32 + l]; dp += xv * static_cast<float>((q[l] >> shift) & 3u); as += xv; }
                        total += dl * dp - ml * as;
                        s0 = sc[is++];
                        dl = d * (s0 & 0x0Fu); ml = dmin * (s0 >> 4);
                        dp = 0.0f; as = 0.0f;
                        for (int l = 0; l < 16; ++l) { float xv = ab[n + j * 32 + 16 + l]; dp += xv * static_cast<float>((q[l + 16] >> shift) & 3u); as += xv; }
                        total += dl * dp - ml * as;
                    }
                }
            }
            return total;
        }

        case WeightFormat::GGUF_Q3_K: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 110;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 110) {
                const std::uint8_t* hm = bp;
                const std::uint8_t* q  = bp + 32;
                std::int8_t scales[16];
                detail::unpack_q3k_scales(bp + 96, scales);
                std::uint16_t dh = 0; std::memcpy(&dh, bp + 108, 2);
                const float d_all = fp16_to_f32(dh);
                const float* ab = a + b * 256;
                int is = 0; std::uint8_t m = 1u;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j, shift += 2, m = static_cast<std::uint8_t>(m << 1)) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        float dp = 0.0f;
                        for (int l = 0; l < 16; ++l) {
                            int w = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            dp += ab[n + j * 32 + l] * static_cast<float>(w);
                        }
                        total += dl * dp;
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        dp = 0.0f;
                        for (int l = 0; l < 16; ++l) {
                            int w = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            dp += ab[n + j * 32 + 16 + l] * static_cast<float>(w);
                        }
                        total += dl * dp;
                    }
                }
            }
            return total;
        }

        case WeightFormat::GGUF_IQ4_NL: {
            const std::size_t n_blocks = K / 32;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 18;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 18) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                const float* ab = a + b * 32;
                float bs = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    bs += ab[j] * static_cast<float>(detail::kvalues_iq4nl[qs[j] & 0x0Fu])
                        + ab[j + 16] * static_cast<float>(detail::kvalues_iq4nl[qs[j] >> 4]);
                }
                total += d * bs;
            }
            return total;
        }

        case WeightFormat::GGUF_IQ4_XS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 136;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 136) {
                std::uint16_t dh = 0, sh = 0;
                std::memcpy(&dh, bp, 2); std::memcpy(&sh, bp + 2, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* sl = bp + 4;
                const std::uint8_t* qs = bp + 8;
                const float* ab = a + b * 256;
                for (int ib = 0; ib < 8; ++ib, qs += 16, ab += 32) {
                    int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * static_cast<float>(ls - 32);
                    float bs = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        bs += ab[j] * static_cast<float>(detail::kvalues_iq4nl[qs[j] & 0x0Fu])
                            + ab[j + 16] * static_cast<float>(detail::kvalues_iq4nl[qs[j] >> 4]);
                    }
                    total += dl * bs;
                }
            }
            return total;
        }

        case WeightFormat::GGUF_IQ3_XXS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 98;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 98) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                const std::uint8_t* sas = qs + 64;
                const float* ab = a + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32, qs += 8) {
                    std::uint32_t aux32 = 0; std::memcpy(&aux32, sas + 4 * ib32, 4);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l, ab += 8) {
                        const std::uint8_t signs = detail::k_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                        const std::uint32_t g1w = detail::k_iq3xxs_grid[qs[2 * l + 0]];
                        const std::uint32_t g2w = detail::k_iq3xxs_grid[qs[2 * l + 1]];
                        float bs = 0.0f;
                        for (int j = 0; j < 4; ++j) {
                            float v1 = static_cast<float>((g1w >> (j * 8)) & 0xFFu);
                            float v2 = static_cast<float>((g2w >> (j * 8)) & 0xFFu);
                            bs += ab[j + 0] * v1 * ((signs & detail::k_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            bs += ab[j + 4] * v2 * ((signs & detail::k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        total += db * bs;
                    }
                }
            }
            return total;
        }

        case WeightFormat::GGUF_IQ2_XXS: {
            const std::size_t n_blocks = K / 256;
            const std::uint8_t* bp = W.ptr + row_idx * n_blocks * 66;
            float total = 0.0f;
            for (std::size_t b = 0; b < n_blocks; ++b, bp += 66) {
                std::uint16_t dh = 0; std::memcpy(&dh, bp, 2);
                const float d = fp16_to_f32(dh);
                const std::uint8_t* qs = bp + 2;
                const float* ab = a + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    std::uint32_t aux32[2]{};
                    std::memcpy(aux32, qs + 8 * ib32, 8);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l, ab += 8) {
                        const std::uint8_t idx = static_cast<std::uint8_t>((aux32[0] >> (l * 8)) & 0xFFu);
                        const std::uint64_t gw = detail::k_iq2xxs_grid[idx];
                        const std::uint8_t signs = detail::k_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                        float bs = 0.0f;
                        for (int j = 0; j < 8; ++j) {
                            float v = static_cast<float>((gw >> (j * 8)) & 0xFFu);
                            bs += ab[j] * v * ((signs & detail::k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        total += db * bs;
                    }
                }
            }
            return total;
        }

        case WeightFormat::ST_AWQ_INT4:
        case WeightFormat::ST_GPTQ_INT4: {
            const bool is_awq = (W.format == WeightFormat::ST_AWQ_INT4);
            const std::size_t gs = W.group_size ? W.group_size : 128;
            const std::size_t n_groups = (K + gs - 1) / gs;
            const std::uint32_t* wrow = reinterpret_cast<const std::uint32_t*>(W.ptr) + row_idx * (K / 8);
            float total = 0.0f;
            for (std::size_t g = 0; g < n_groups; ++g) {
                const float sc = detail::read_aux_group_scale(W, row_idx * n_groups + g);
                const int zp = detail::read_group_zero(W, row_idx, g, n_groups, is_awq);
                const std::size_t k0 = g * gs;
                const std::size_t kend = std::min(K, k0 + gs);
                float gsum = 0.0f;
                for (std::size_t k = k0; k < kend; ++k) {
                    const int q = detail::read_packed_int4_word(wrow, k, is_awq);
                    gsum += a[k] * static_cast<float>(q - zp);
                }
                total += gsum * sc;
            }
            return total;
        }

        case WeightFormat::ST_MXFP4: {
            const std::size_t gs = W.group_size ? W.group_size : 32;
            const std::size_t n_groups = (K + gs - 1) / gs;
            const std::uint8_t* wrow = W.ptr + row_idx * (K / 2);
            float total = 0.0f;
            for (std::size_t g = 0; g < n_groups; ++g) {
                const float sc = detail::read_aux_group_scale(W, row_idx * n_groups + g);
                const std::size_t k0 = g * gs;
                const std::size_t kend = std::min(K, k0 + gs);
                float gsum = 0.0f;
                for (std::size_t k = k0; k < kend; ++k) {
                    const std::uint8_t byte = wrow[k >> 1];
                    const std::uint8_t nib  = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
                    gsum += a[k] * detail::k_mxfp4_e2m1_lut[nib];
                }
                total += gsum * sc;
            }
            return total;
        }

        default: {
            // Formats without a hand-written dot product (extended i-quants, ...): dequantise the row and dot.
            if (!W.valid() || W.cols == 0) return 0.0f;
            static thread_local std::vector<float> row_buf;
            if (row_buf.size() < W.cols) row_buf.resize(W.cols);
            dequantize_row_to_f32(W, row_idx, row_buf.data());
            float acc = 0.0f;
            for (std::size_t k = 0; k < W.cols; ++k) acc += a[k] * row_buf[k];
            return acc;
        }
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

template <std::size_t MR>
inline void gemm_f16_mr_nr4(
    float* __restrict c_out, std::size_t ldc,
    const float* __restrict a_wide, std::size_t lda,
    const std::uint16_t* __restrict w_row0, std::size_t ldw,
    std::size_t K,
    const float* bias4) noexcept
{
    __m512 acc[MR][4];
    for (std::size_t m = 0; m < MR; ++m)
        for (std::size_t r = 0; r < 4; ++r)
            acc[m][r] = _mm512_setzero_ps();

    std::size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 w[4];
        for (std::size_t r = 0; r < 4; ++r) {
            w[r] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row0 + r * ldw + k)));
        }
        for (std::size_t m = 0; m < MR; ++m) {
            __m512 a = _mm512_loadu_ps(a_wide + m * lda + k);
            for (std::size_t r = 0; r < 4; ++r) {
                acc[m][r] = _mm512_fmadd_ps(a, w[r], acc[m][r]);
            }
        }
    }
    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t r = 0; r < 4; ++r) {
            float sum = simd::hsum_avx512(acc[m][r]);
            for (std::size_t kt = k; kt < K; ++kt) {
                sum += a_wide[m * lda + kt] * fp16_to_f32(w_row0[r * ldw + kt]);
            }
            c_out[m * ldc + r] = sum + (bias4 ? bias4[r] : 0.0f);
        }
    }
}

inline float gemv_f16_nr1(
    const float* __restrict a,
    const std::uint16_t* __restrict w,
    std::size_t K) noexcept
{
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
    __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
    std::size_t k = 0;
    for (; k + 128 <= K; k += 128) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +   0), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +   0))), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  16), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  16))), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  32), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  32))), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  48), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  48))), acc3);
        acc4 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  64), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  64))), acc4);
        acc5 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  80), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  80))), acc5);
        acc6 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k +  96), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k +  96))), acc6);
        acc7 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 112), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k + 112))), acc7);
    }
    for (; k + 16 <= K; k += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k))), acc0);
    }
    __m512 sum0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    __m512 sum1 = _mm512_add_ps(_mm512_add_ps(acc4, acc5), _mm512_add_ps(acc6, acc7));
    float s = simd::hsum_avx512(_mm512_add_ps(sum0, sum1));
    for (; k < K; ++k) {
        s += a[k] * fp16_to_f32(w[k]);
    }
    return s;
}

inline void gemv_f16_nr2(
    float out[2],
    const float* __restrict a,
    const std::uint16_t* __restrict w_row0,
    std::size_t ldw,
    std::size_t K,
    const float* bias2) noexcept
{
    const std::uint16_t* w0 = w_row0;
    const std::uint16_t* w1 = w_row0 + ldw;
    __m512 acc0_0 = _mm512_setzero_ps(), acc0_1 = _mm512_setzero_ps();
    __m512 acc0_2 = _mm512_setzero_ps(), acc0_3 = _mm512_setzero_ps();
    __m512 acc1_0 = _mm512_setzero_ps(), acc1_1 = _mm512_setzero_ps();
    __m512 acc1_2 = _mm512_setzero_ps(), acc1_3 = _mm512_setzero_ps();

    std::size_t k = 0;
    for (; k + 64 <= K; k += 64) {
        __m512 a0 = _mm512_loadu_ps(a + k +  0);
        __m512 a1 = _mm512_loadu_ps(a + k + 16);
        __m512 a2 = _mm512_loadu_ps(a + k + 32);
        __m512 a3 = _mm512_loadu_ps(a + k + 48);
        acc0_0 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k +  0))), acc0_0);
        acc1_0 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k +  0))), acc1_0);
        acc0_1 = _mm512_fmadd_ps(a1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k + 16))), acc0_1);
        acc1_1 = _mm512_fmadd_ps(a1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k + 16))), acc1_1);
        acc0_2 = _mm512_fmadd_ps(a2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k + 32))), acc0_2);
        acc1_2 = _mm512_fmadd_ps(a2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k + 32))), acc1_2);
        acc0_3 = _mm512_fmadd_ps(a3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k + 48))), acc0_3);
        acc1_3 = _mm512_fmadd_ps(a3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k + 48))), acc1_3);
    }
    for (; k + 16 <= K; k += 16) {
        __m512 a0 = _mm512_loadu_ps(a + k);
        acc0_0 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), acc0_0);
        acc1_0 = _mm512_fmadd_ps(a0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), acc1_0);
    }
    float s0 = simd::hsum_avx512(_mm512_add_ps(_mm512_add_ps(acc0_0, acc0_1), _mm512_add_ps(acc0_2, acc0_3)));
    float s1 = simd::hsum_avx512(_mm512_add_ps(_mm512_add_ps(acc1_0, acc1_1), _mm512_add_ps(acc1_2, acc1_3)));
    for (std::size_t kt = k; kt < K; ++kt) {
        const float av = a[kt];
        s0 += av * fp16_to_f32(w0[kt]);
        s1 += av * fp16_to_f32(w1[kt]);
    }
    out[0] = s0 + (bias2 ? bias2[0] : 0.0f);
    out[1] = s1 + (bias2 ? bias2[1] : 0.0f);
}
#endif

} // namespace detail

// ============================================================================
// DREX v5: Profile-Parameterized F16 GEMV (`plan.nr`, `plan.k_unroll`, `plan.prefetch_*`,
// `plan.direct_bf16_act`) on AVX-512, AVX2+F16C and ARM64 NEON.
//
// One orthogonal template replaces the old hardcoded `gemv_f16_nr1` (NR=1, k+=128, no
// prefetch). drex_probe sweeps NR x UNROLL x HINT on both L1d-way-aliased and unaliased
// strides; the planner picks the measured winner per row stride at O(1) cost.
// ============================================================================
#if defined(__AVX512F__) || (defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))) || defined(__aarch64__)
#define DREX_HAS_F16_GEMV_VARIANTS 1
namespace detail {

struct F16Vec {
#if defined(__AVX512F__)
    using reg = __m512;
    static constexpr std::size_t W = 16;
    static constexpr std::size_t kMaxAcc = 16;   // 32 ZMM: up to 16 accumulators + loads
    static reg zero() noexcept { return _mm512_setzero_ps(); }
    static reg load_w(const std::uint16_t* p) noexcept { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }
    static reg load_a(const float* p) noexcept { return _mm512_loadu_ps(p); }
    static reg load_a(const bf16* p) noexcept {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
    }
    static reg fma(reg a, reg b, reg c) noexcept { return _mm512_fmadd_ps(a, b, c); }
    static reg add(reg a, reg b) noexcept { return _mm512_add_ps(a, b); }
    static float hsum(reg a) noexcept { return simd::hsum_avx512(a); }
#elif defined(__AVX2__)
    using reg = __m256;
    static constexpr std::size_t W = 8;
    static constexpr std::size_t kMaxAcc = 8;    // 16 YMM
    static reg zero() noexcept { return _mm256_setzero_ps(); }
    static reg load_w(const std::uint16_t* p) noexcept { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
    static reg load_a(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static reg load_a(const bf16* p) noexcept {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
    }
    static reg fma(reg a, reg b, reg c) noexcept { return _mm256_fmadd_ps(a, b, c); }
    static reg add(reg a, reg b) noexcept { return _mm256_add_ps(a, b); }
    static float hsum(reg a) noexcept {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
        return _mm_cvtss_f32(lo);
    }
#else // __aarch64__ NEON: one "vector" = 8 lanes held in two float32x4_t
    struct reg { float32x4_t lo, hi; };
    static constexpr std::size_t W = 8;
    static constexpr std::size_t kMaxAcc = 12;   // 32 V regs
    static reg zero() noexcept { return {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)}; }
    static reg load_w(const std::uint16_t* p) noexcept {
        uint16x8_t h = vld1q_u16(p);
        return {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)))};
    }
    static reg load_a(const float* p) noexcept { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
    static reg load_a(const bf16* p) noexcept {
        uint16x8_t h = vld1q_u16(reinterpret_cast<const std::uint16_t*>(p));
        return {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16))};
    }
    static reg fma(reg a, reg b, reg c) noexcept { return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)}; }
    static reg add(reg a, reg b) noexcept { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
    static float hsum(reg a) noexcept { return vaddvq_f32(vaddq_f32(a.lo, a.hi)); }
#endif
};

inline float act_scalar(const float* a, std::size_t k) noexcept { return a[k]; }
inline float act_scalar(const bf16* a, std::size_t k) noexcept { return a[k].to_float(); }

// NR rows of W[N, K] (fp16, row stride ldw) dotted with one activation row `a` (fp32 or bf16).
// UNROLL vectors per K step; independent accumulators per row = min(UNROLL, kMaxAcc / NR).
template <std::size_t NR, std::size_t UNROLL, int HINT, typename ActT>
inline void gemv_f16_rows(float* __restrict out,
                          const ActT* __restrict a,
                          const std::uint16_t* __restrict w0, std::size_t ldw,
                          std::size_t K, std::size_t pf_elems,
                          const float* __restrict bias) noexcept {
    using V = F16Vec;
    constexpr std::size_t W = V::W;
    constexpr std::size_t ACC_RAW = V::kMaxAcc / NR;
    constexpr std::size_t ACC = ACC_RAW == 0 ? 1 : (ACC_RAW < UNROLL ? ACC_RAW : UNROLL);
    constexpr std::size_t STEP = W * UNROLL;
    typename V::reg acc[NR][ACC];
    for (std::size_t r = 0; r < NR; ++r)
        for (std::size_t u = 0; u < ACC; ++u) acc[r][u] = V::zero();

    std::size_t k = 0;
    for (; k + STEP <= K; k += STEP) {
        if constexpr (HINT != 0) {
            if (pf_elems > 0) {
                // one prefetch per 64-byte line (32 fp16 elements) of every streamed row
                for (std::size_t r = 0; r < NR; ++r)
                    for (std::size_t off = 0; off < STEP; off += 32)
                        simd::prefetch_hint<HINT>(w0 + r * ldw + k + pf_elems + off);
            }
        }
        for (std::size_t u = 0; u < UNROLL; ++u) {
            const typename V::reg av = V::load_a(a + k + u * W);
            for (std::size_t r = 0; r < NR; ++r) {
                acc[r][u % ACC] = V::fma(av, V::load_w(w0 + r * ldw + k + u * W), acc[r][u % ACC]);
            }
        }
    }
    for (; k + W <= K; k += W) {
        const typename V::reg av = V::load_a(a + k);
        for (std::size_t r = 0; r < NR; ++r) acc[r][0] = V::fma(av, V::load_w(w0 + r * ldw + k), acc[r][0]);
    }
    for (std::size_t r = 0; r < NR; ++r) {
        typename V::reg t = acc[r][0];
        for (std::size_t u = 1; u < ACC; ++u) t = V::add(t, acc[r][u]);
        float sum = V::hsum(t);
        for (std::size_t kt = k; kt < K; ++kt) sum += act_scalar(a, kt) * fp16_to_f32(w0[r * ldw + kt]);
        out[r] = sum + (bias ? bias[r] : 0.0f);
    }
}

template <std::size_t NR, std::size_t UNROLL, int HINT, typename ActT>
inline void gemv_f16_slice(float* __restrict out, const ActT* __restrict a,
                           const std::uint16_t* __restrict w, std::size_t K, std::size_t count,
                           std::size_t pf_elems, const float* __restrict bias) noexcept {
    std::size_t n = 0;
    for (; n + NR <= count; n += NR)
        gemv_f16_rows<NR, UNROLL, HINT>(out + n, a, w + n * K, K, K, pf_elems, bias ? bias + n : nullptr);
    for (; n < count; ++n)
        gemv_f16_rows<1, UNROLL, HINT>(out + n, a, w + n * K, K, K, pf_elems, bias ? bias + n : nullptr);
}

template <typename ActT>
using GemvF16Fn = void (*)(float*, const ActT*, const std::uint16_t*, std::size_t, std::size_t, std::size_t, const float*);

template <std::size_t NR, typename ActT>
inline GemvF16Fn<ActT> pick_gemv_f16_fn(std::size_t unroll, int hint) noexcept {
    if (unroll <= 4) {
        if (hint == 1) return &gemv_f16_slice<NR, 4, 1, ActT>;
        if (hint == 2) return &gemv_f16_slice<NR, 4, 2, ActT>;
        return &gemv_f16_slice<NR, 4, 0, ActT>;
    }
    if (hint == 1) return &gemv_f16_slice<NR, 8, 1, ActT>;
    if (hint == 2) return &gemv_f16_slice<NR, 8, 2, ActT>;
    return &gemv_f16_slice<NR, 8, 0, ActT>;
}

// Rows [n0, n1) of W -> out_f32[0 .. n1-n0). NR in {1,2,4,8}, UNROLL in {4,8}, hint in {None,T0,NTA}.
template <typename ActT>
inline void gemv_f16_dispatch(float* __restrict out_f32,
                              const ActT* __restrict a,
                              const std::uint16_t* __restrict w, std::size_t K,
                              std::size_t n0, std::size_t n1,
                              std::size_t nr, std::size_t unroll,
                              PrefetchHint hint, std::size_t prefetch_bytes,
                              const float* __restrict bias) noexcept {
    const int h = static_cast<int>(hint);
    const std::size_t pf_elems = (hint == PrefetchHint::None) ? 0 : prefetch_bytes / sizeof(std::uint16_t);
    const std::size_t nr_eff = nr >= 8 ? 8 : (nr >= 4 ? 4 : (nr >= 2 ? 2 : 1));
    GemvF16Fn<ActT> fn_nr = nr_eff == 8 ? pick_gemv_f16_fn<8, ActT>(unroll, h)
                          : nr_eff == 4 ? pick_gemv_f16_fn<4, ActT>(unroll, h)
                          : nr_eff == 2 ? pick_gemv_f16_fn<2, ActT>(unroll, h)
                                        : pick_gemv_f16_fn<1, ActT>(unroll, h);
    fn_nr(out_f32, a, w + n0 * K, K, n1 - n0, pf_elems, bias ? bias + n0 : nullptr);
}

} // namespace detail
#endif

namespace detail {
// True when an F16 decode GEMV can consume BF16 activations directly (skipping the FP32 widen pass):
// requires the variant kernels, M == 1, and the profiled `direct_bf16_act` winner for F16.
inline bool f16_direct_bf16_ok(WeightFormat fmt, std::size_t M, const OpPlan& plan) noexcept {
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
    return fmt == WeightFormat::F16 && M == 1 && plan.direct_bf16_act;
#else
    (void)fmt; (void)M; (void)plan;
    return false;
#endif
}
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
    if (W.format == WeightFormat::F16) {
        detail::gemm_f16_mr_nr4<1>(out, 4, a, K, reinterpret_cast<const std::uint16_t*>(W.ptr) + row0 * K, K, K, bias4);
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

inline bool is_packed_format(WeightFormat f) noexcept {
    return f == WeightFormat::BF16_PACKED || f == WeightFormat::BF16_VNNI2 ||
           f == WeightFormat::F32_PACKED  || f == WeightFormat::Q8_VNNI4 ||
           f == WeightFormat::Q4_VNNI4    || tile::is_compact(f);
}

inline bool is_act_q8_unpacked_fmt(WeightFormat f, std::size_t K) noexcept {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
    if ((K % 32) == 0 && (f == WeightFormat::GGUF_Q4_0 || f == WeightFormat::GGUF_Q8_0 || f == WeightFormat::GGUF_Q5_0))
        return true;
    if ((K % 256) == 0 && (f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q5_K || f == WeightFormat::GGUF_Q6_K))
        return true;
#else
    (void)f; (void)K;
#endif
    return false;
}

inline bool format_needs_act_q8(WeightFormat f, std::size_t K) noexcept {
    if (f == WeightFormat::Q8_VNNI4 || f == WeightFormat::Q4_VNNI4) return (K % 32) == 0;
    if (tile::is_compact(f)) return true;
    return is_act_q8_unpacked_fmt(f, K);
}

inline bool format_only_needs_act_q8(WeightFormat f, std::size_t K) noexcept {
    if ((f == WeightFormat::Q8_VNNI4 || f == WeightFormat::Q4_VNNI4) && (K % 32) == 0) return true;
    if (tile::is_compact(f)) return true;
    return is_act_q8_unpacked_fmt(f, K);
}

static_assert(sizeof(vnni::ActBlockQ8) == 64, "RuntimePlanner::vnni_mc_tile assumes 64-byte ActBlockQ8");

// VNNI-4 M tile & N panel step: taken from the profile-driven OpPlan (plan_linear_for_format)
// and only derived analytically when a caller built its plan without a weight format.
inline std::size_t vnni_tile_mc(const OpPlan& plan, std::size_t M, std::size_t K, std::size_t l2_bytes) noexcept;
inline std::size_t vnni_panel_step(const OpPlan& plan, std::size_t M, std::size_t K, std::size_t base_nr) noexcept {
    if (base_nr == 8 && tile::int8_panel_kernel() != nullptr) return std::max<std::size_t>(16, plan.panel_step / 16 * 16); // works on pairs of panels
    if (plan.panel_step > 0) return std::max<std::size_t>(base_nr, (plan.panel_step / base_nr) * base_nr);
    const std::size_t nbk = K / 32;
    return (M >= 4 && nbk <= 80) ? std::max<std::size_t>(base_nr, 32) : base_nr;
}

// Profile-guided M-tile size keeping the active ActBlockQ8 slice strictly L2-resident
// across all weight panels (prevents L2 thrashing at long context M = 512, 1024, 2048+).
inline std::size_t pick_vnni_mc_tile(std::size_t M, std::size_t K, std::size_t l2_bytes) noexcept {
    if (M <= 32) return M;
    const std::size_t row_q8_bytes = std::max<std::size_t>(64, (K / 32) * sizeof(vnni::ActBlockQ8));
    const std::size_t l2_budget = std::max<std::size_t>(128 * 1024, (l2_bytes * 4) / 10);
    std::size_t mc = l2_budget / row_q8_bytes;
#if defined(__AVX512F__)
    mc = (mc / 12) * 12;
    mc = std::clamp<std::size_t>(mc, 36, 120);
#else
    mc = (mc / 8) * 8;
    mc = std::clamp<std::size_t>(mc, 32, 128);
#endif
    return std::min(M, mc);
}

inline std::size_t vnni_tile_mc(const OpPlan& plan, std::size_t M, std::size_t K, std::size_t l2_bytes) noexcept {
    const bool vnni_plan = plan.fmt == WeightFormat::Q8_VNNI4 || plan.fmt == WeightFormat::Q4_VNNI4;
    if (vnni_plan && plan.mc > 0) return std::min(M, plan.mc);
    return ((K / 32) > 80) ? std::min<std::size_t>(M, 192) : pick_vnni_mc_tile(M, K, l2_bytes);
}

// Rows [n0, n1) of compact panels; the range may start and end inside a panel
inline void eval_compact_rows(float* dst, std::size_t ldc, const vnni::ActBlockQ8* a_q8, std::size_t M, const QuantLinearWeight& W,
                              const float* bias, std::size_t n0, std::size_t n1) noexcept {
    const std::size_t L = W.pack_nr, nb = W.cols / 32, bytes = W.row_bytes() * L;
    const auto run = tile::compact_kernel()->run(W.format);
    for (std::size_t n = n0; n < n1;) {
        const std::size_t off = n % L, whole = off == 0 ? (n1 - n) / L : 0, count = whole > 0 ? whole * L : std::min(L - off, n1 - n);
        const std::uint8_t* p = W.ptr + n / L * bytes;
        float* out = dst + (n - n0);
        if (whole > 0) {
            run(a_q8, M, p, whole, nb, out, ldc);
            if (bias) for (std::size_t m = 0; m < M; ++m) for (std::size_t j = 0; j < count; ++j) out[m * ldc + j] += bias[n + j];
        } else {
            auto& part = pack::detail_packed_scratch(M * L);
            run(a_q8, M, p, 1, nb, part.data(), L);
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t j = 0; j < count; ++j) out[m * ldc + j] = part[m * L + off + j] + (bias ? bias[n + j] : 0.0f);
        }
        n += count;
    }
}

inline void eval_packed_rows(
    float* __restrict dst, std::size_t ldc,
    const float* __restrict a_wide, const vnni::ActBlockQ8* __restrict a_q8,
    std::size_t M, std::size_t K,
    const QuantLinearWeight& W, const float* bias,
    std::size_t n0, std::size_t n1,
    const bf16* __restrict a_bf16 = nullptr, std::size_t lda_bf16 = 0,
    std::size_t kb_blocks = 0) noexcept
{
    const std::size_t nb = n1 - n0;
    if (W.format == WeightFormat::BF16_VNNI2) {
        pack::eval_bf16_vnni2_rows(dst, ldc, a_wide, M, K,
            reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1, a_bf16, lda_bf16);
    } else if (W.format == WeightFormat::BF16_PACKED) {
        pack::eval_packed_bf16_rows(dst, ldc, a_wide, M, K,
            reinterpret_cast<const bf16*>(W.ptr), W.pack_nr, bias, n0, n1);
    } else if (W.format == WeightFormat::F32_PACKED) {
        pack::eval_packed_f32_rows(dst, ldc, a_wide, M, K,
            reinterpret_cast<const float*>(W.ptr), W.pack_nr, bias, n0, n1);
    } else if (W.format == WeightFormat::Q8_VNNI4 && a_q8 != nullptr) {
        pack::eval_q8_vnni4_rows(dst, ldc, a_q8, M, K, W.ptr, W.pack_nr, bias, n0, n1, kb_blocks);
    } else if (tile::is_compact(W.format)) {
        eval_compact_rows(dst, ldc, a_q8, M, W, bias, n0, n1);
    } else if (W.format == WeightFormat::Q4_VNNI4 && a_q8 != nullptr) {
        pack::eval_q4_vnni4_rows(dst, ldc, a_q8, M, K, W.ptr, W.pack_nr, bias, n0, n1, W.aux_dtype == 1u, kb_blocks);
    } else {
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t j = 0; j < nb; ++j) {
                dst[m * ldc + j] = dot_f32_quant_row(a_wide + m * K, W, n0 + j) + (bias ? bias[n0 + j] : 0.0f);
            }
        }
    }
}

#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
inline void eval_dot4_act_q8(WeightFormat fmt, const vnni::ActBlockQ8* aq, std::size_t nb,
                             const std::uint8_t* wr, std::size_t stride, const float* b4, float out4[4]) noexcept
{
    if (fmt == WeightFormat::GGUF_Q4_0)      vnni::dot4_q4_0_act_q8(aq, nb, wr, stride, b4, out4);
    else if (fmt == WeightFormat::GGUF_Q8_0) vnni::dot4_q8_0_act_q8(aq, nb, wr, stride, b4, out4);
    else if (fmt == WeightFormat::GGUF_Q5_0) vnni::dot4_q5_0_act_q8(aq, nb, wr, stride, b4, out4);
    else if (fmt == WeightFormat::GGUF_Q4_K) vnni::dot4_q4_k_act_q8(aq, nb, wr, stride, b4, out4);
    else if (fmt == WeightFormat::GGUF_Q5_K) vnni::dot4_q5_k_act_q8(aq, nb, wr, stride, b4, out4);
    else                                     vnni::dot4_q6_k_act_q8(aq, nb, wr, stride, b4, out4);
}

inline float eval_dot1_act_q8(WeightFormat fmt, const vnni::ActBlockQ8* aq, std::size_t nb,
                              const std::uint8_t* wr) noexcept
{
    if (fmt == WeightFormat::GGUF_Q4_0)      return vnni::dot1_q4_0_act_q8(aq, nb, wr);
    if (fmt == WeightFormat::GGUF_Q8_0)      return vnni::dot1_q8_0_act_q8(aq, nb, wr);
    if (fmt == WeightFormat::GGUF_Q5_0)      return vnni::dot1_q5_0_act_q8(aq, nb, wr);
    if (fmt == WeightFormat::GGUF_Q4_K)      return vnni::dot1_q4_k_act_q8(aq, nb, wr);
    if (fmt == WeightFormat::GGUF_Q5_K)      return vnni::dot1_q5_k_act_q8(aq, nb, wr);
    return vnni::dot1_q6_k_act_q8(aq, nb, wr);
}
#endif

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
    if (W.format == WeightFormat::F16) {
        const std::uint16_t* wr = reinterpret_cast<const std::uint16_t*>(W.ptr) + row0 * K;
        std::size_t m = 0;
        for (; m + 6 <= M; m += 6) gemm_f16_mr_nr4<6>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, K, K, bias4);
        for (; m + 4 <= M; m += 4) gemm_f16_mr_nr4<4>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, K, K, bias4);
        for (; m + 2 <= M; m += 2) gemm_f16_mr_nr4<2>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, K, K, bias4);
        for (; m < M; ++m)         gemm_f16_mr_nr4<1>(c_tmp + m * 4, 4, a_wide + m * K, K, wr, K, K, bias4);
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
    std::size_t lda_bf16 = 0,
    std::size_t l2_bytes = 1024 * 1024)
{
    if (n0 >= n1) return;
    if (is_packed_format(W.format)) {
        if ((W.format == WeightFormat::Q4_VNNI4 || W.format == WeightFormat::Q8_VNNI4) && a_q8 != nullptr) {
            const std::size_t nbk = K / 32;
            const std::size_t base_nr = (W.pack_nr == 16 || W.pack_nr == 8) ? W.pack_nr : 16;
            const std::size_t panel_step = vnni_panel_step(plan, M, K, base_nr);
            // Outer-N / Inner-M: streams every cold weight panel from DRAM/L3 ONCE while keeping
            // panel weights L1d-resident (profiled kb_blocks K-tile) and c_tile in L1d/L2 (profiled mc)!
            const std::size_t mc = vnni_tile_mc(plan, M, K, l2_bytes);
            auto& c_tile = ops::detail::tls_c_scratch(mc * panel_step);
            for (std::size_t n = n0; n < n1; ) {
                const std::size_t step = std::min(panel_step - (n % panel_step), n1 - n);
                for (std::size_t m0 = 0; m0 < M; m0 += mc) {
                    const std::size_t mb = std::min(mc, M - m0);
                    const vnni::ActBlockQ8* aq_tile = a_q8 + m0 * nbk;
                    eval_packed_rows(c_tile.data(), step, nullptr, aq_tile, mb, K, W, bias, n, n + step, nullptr, 0, plan.kb_blocks);
                    for (std::size_t i = 0; i < mb; ++i) {
                        simd::f32_to_bf16_row(c_tile.data() + i * step, c_base + (m0 + i) * out_stride + out_col_offset + n, step);
                    }
                }
                n += step;
            }
            return;
        }
        const std::size_t nb = n1 - n0;
        auto& c_tile = ops::detail::tls_c_scratch(M * nb);
        eval_packed_rows(c_tile.data(), nb, a_wide, a_q8, M, K, W, bias, n0, n1, a_bf16, lda_bf16, plan.kb_blocks);
        for (std::size_t m = 0; m < M; ++m) {
            simd::f32_to_bf16_row(c_tile.data() + m * nb, c_base + m * out_stride + out_col_offset + n0, nb);
        }
        return;
    }
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
    if (a_q8 != nullptr && is_act_q8_unpacked_fmt(W.format, K)) {
        const std::size_t nb = K / 32;
        const std::size_t stride = W.row_bytes();
        alignas(16) float tmp4[4];
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            const float* b4 = bias ? (bias + n) : nullptr;
            const std::uint8_t* wr = W.ptr + n * stride;
            for (std::size_t m = 0; m < M; ++m) {
                eval_dot4_act_q8(W.format, a_q8 + m * nb, nb, wr, stride, b4, tmp4);
                bf16* cm = c_base + m * out_stride + out_col_offset + n;
                for (std::size_t j = 0; j < 4; ++j) cm[j] = bf16::from_float(tmp4[j]);
            }
        }
        for (; n < n1; ++n) {
            const float bn = bias ? bias[n] : 0.0f;
            const std::uint8_t* wr = W.ptr + n * stride;
            for (std::size_t m = 0; m < M; ++m) {
                float v = eval_dot1_act_q8(W.format, a_q8 + m * nb, nb, wr);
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
        if (W.format == WeightFormat::F16) {
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
            // Profile-driven F16 GEMV: NR / K-unroll / prefetch distance & hint / BF16-direct activations
            const std::uint16_t* wf = reinterpret_cast<const std::uint16_t*>(W.ptr);
            const std::size_t nb = n1 - n0;
            auto& out_f32 = ops::detail::tls_c_scratch(nb);
            float* op = out_f32.data();
            if (a_wide != nullptr) {
                gemv_f16_dispatch<float>(op, a_wide, wf, K, n0, n1, plan.nr, plan.k_unroll,
                                         plan.prefetch_hint, plan.prefetch_bytes, bias);
            } else {
                gemv_f16_dispatch<bf16>(op, a_bf16, wf, K, n0, n1, plan.nr, plan.k_unroll,
                                        plan.prefetch_hint, plan.prefetch_bytes, bias);
            }
            simd::f32_to_bf16_row(op, c_base + out_col_offset + n0, nb);
            return;
#endif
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
        const std::size_t KC = K;  // never split K: same reduction order as the M = 1 GEMV (microkernels.hpp)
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

#if defined(__AVX512F__)
    if (W.format == WeightFormat::F16) {
        // Profile-driven L2 M-tile (plan.mc) & register-tile rows (plan.mr) for F16 prefill
        const bool f16_plan = (plan.fmt == WeightFormat::F16);
        const std::size_t mc = std::min<std::size_t>(M, (f16_plan && plan.mc > 0) ? plan.mc : 48);
        const std::size_t mr_top = f16_plan ? plan.mr : 6;
        auto& c_m4 = ops::detail::tls_c_scratch(mc * 4);
        const std::uint16_t* wf = reinterpret_cast<const std::uint16_t*>(W.ptr);
        for (std::size_t m0 = 0; m0 < M; m0 += mc) {
            const std::size_t mb = std::min(mc, M - m0);
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                const float* b4 = bias ? (bias + n) : nullptr;
                const std::uint16_t* wr = wf + n * K;
                std::size_t m = 0;
                if (mr_top >= 8) {
                    for (; m + 8 <= mb; m += 8) gemm_f16_mr_nr4<8>(c_m4.data() + m * 4, 4, a_wide + (m0 + m) * K, K, wr, K, K, b4);
                }
                if (mr_top >= 6) {
                    for (; m + 6 <= mb; m += 6) gemm_f16_mr_nr4<6>(c_m4.data() + m * 4, 4, a_wide + (m0 + m) * K, K, wr, K, K, b4);
                }
                for (; m + 4 <= mb; m += 4) gemm_f16_mr_nr4<4>(c_m4.data() + m * 4, 4, a_wide + (m0 + m) * K, K, wr, K, K, b4);
                for (; m + 2 <= mb; m += 2) gemm_f16_mr_nr4<2>(c_m4.data() + m * 4, 4, a_wide + (m0 + m) * K, K, wr, K, K, b4);
                for (; m < mb; ++m)         gemm_f16_mr_nr4<1>(c_m4.data() + m * 4, 4, a_wide + (m0 + m) * K, K, wr, K, K, b4);
                for (std::size_t i = 0; i < mb; ++i) {
                    bf16* cm = c_base + (m0 + i) * out_stride + out_col_offset + n;
                    const float* src = c_m4.data() + i * 4;
                    for (std::size_t j = 0; j < 4; ++j) cm[j] = bf16::from_float(src[j]);
                }
            }
            for (; n < n1; ++n) {
                const float bn = bias ? bias[n] : 0.0f;
                for (std::size_t i = 0; i < mb; ++i) {
                    float val = dot_f32_quant_row(a_wide + (m0 + i) * K, W, n) + bn;
                    c_base[(m0 + i) * out_stride + out_col_offset + n] = bf16::from_float(val);
                }
            }
        }
        return;
    }
#endif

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

} // namespace ops
} // namespace drex

#include "drex/kernels/cpu/tile/tile_linear.hpp"

namespace drex::ops {

// The weight to run M rows with. AMX tiles read any storage format directly; otherwise a VNNI-packed copy, when the
// profile asks for one, is the faster source.
inline const QuantLinearWeight& cpu_weight_for(const RuntimePlanner& planner, const QuantLinearWeight& W, std::size_t M, ThreadPool& pool) {
    if (planner.cpu_weights_prepared()) return *static_cast<const QuantLinearWeight*>(planner.resolve_cpu_vnni(&W, M, &pool));
    if (const tile::TileKernel* k = tile::kernel_for(W, M); k != nullptr && (k->panel == tile::PanelType::Bf16Pairs || tile::Int8Rows::handles(*k, W))) return W;
    return *static_cast<const QuantLinearWeight*>(planner.resolve_cpu_vnni(&W, M, &pool));
}

inline std::size_t tile_threads(const RuntimePlanner& planner, const QuantLinearWeight& W, std::size_t M) {
    return planner.plan_linear_for_format(M, W.rows, W.cols, W.format, W.row_bytes()).num_threads;
}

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
    ThreadPool& pool)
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

    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const QuantLinearWeight& W_eff = cpu_weight_for(planner, W, M, pool);
    if (tile::linear(C.data_handle(), A.data_handle(), M, K, W_eff, bias, planner.hw().l2_bytes, pool, tile_threads(planner, W_eff, M))) return;
    if (W_eff.is_pure_bf16()) {
        linear_bf16_out(C, A, mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_eff.ptr), W_eff.rows, W_eff.cols),
                        bias, planner, pool);
        return;
    }

    const std::size_t N = W_eff.rows;
    const OpPlan plan = planner.plan_linear_for_format(M, N, K, W_eff.format, W_eff.row_bytes());

    const float* a_ptr = nullptr;
    const vnni::ActBlockQ8* a_q8 = nullptr;
    const bool only_q8 = detail::format_only_needs_act_q8(W_eff.format, K);
    if (!only_q8 && !detail::f16_direct_bf16_ok(W_eff.format, M, plan)) {
        auto& a_wide = detail::tls_a_scratch(M * K);
        simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
        a_ptr = a_wide.data();
    }
    if (only_q8 || detail::format_needs_act_q8(W_eff.format, K)) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        vnni::quantize_bf16_act_q8_parallel(A.data_handle(), qbuf.data(), M, K, pool, plan.num_threads);
        a_q8 = qbuf.data();
    }
    bf16* c_base = C.data_handle();
    const bf16* a_bf16 = A.data_handle();
    const std::size_t l2_bytes = planner.hw().l2_bytes;

    const std::size_t pack_g = W_eff.pack_nr ? W_eff.pack_nr : 4;
    if (M == 1) {
        pool.parallel_for_static(N, pack_g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            detail::compute_quant_rows_bf16(c_base, N, 0, a_ptr, a_q8, 1, K, W_eff, bias, n0, n1, plan, a_bf16, K, l2_bytes);
        });
    } else {
        // grain is a whole number of packed panels, so thread ranges never start inside a panel
        std::size_t g = W_eff.pack_nr
            ? ((std::max(plan.min_grain, W_eff.pack_nr) + W_eff.pack_nr - 1) / W_eff.pack_nr) * W_eff.pack_nr
            : plan.min_grain;
        pool.parallel_for(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            detail::compute_quant_rows_bf16(c_base, N, 0, a_ptr, a_q8, M, K, W_eff, bias, n0, n1, plan, a_bf16, K, l2_bytes);
        });
    }
}

inline void linear_quant_f32_out(
    mdspan2d<float> C,
    mdspan2d<const bf16> A,
    const QuantLinearWeight& W,
    const float* bias,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const QuantLinearWeight& W_eff = cpu_weight_for(planner, W, M, pool);
    if (tile::linear(C.data_handle(), A.data_handle(), M, K, W_eff, bias, planner.hw().l2_bytes, pool, tile_threads(planner, W_eff, M))) return;
    if (W_eff.is_pure_bf16()) {
        linear_f32_out(C, A, mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_eff.ptr), W_eff.rows, W_eff.cols),
                       bias, planner, pool);
        return;
    }

    const std::size_t N = W_eff.rows;
    const OpPlan plan = planner.plan_linear_for_format(M, N, K, W_eff.format, W_eff.row_bytes());

    const bool only_q8 = detail::format_only_needs_act_q8(W_eff.format, K);
    const float* a_ptr = nullptr;
    if (!only_q8 && !detail::f16_direct_bf16_ok(W_eff.format, M, plan)) {
        auto& a_wide = detail::tls_a_scratch(M * K);
        simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
        a_ptr = a_wide.data();
    }
    const bf16* a_bf16 = A.data_handle();
    float* c_base = C.data_handle();

    if (detail::is_packed_format(W_eff.format)) {
        const vnni::ActBlockQ8* a_q8 = nullptr;
        if (detail::format_needs_act_q8(W_eff.format, K)) {
            auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
            vnni::quantize_bf16_act_q8_parallel(a_bf16, qbuf.data(), M, K, pool, plan.num_threads);
            a_q8 = qbuf.data();
        }
        const std::size_t g = W_eff.pack_nr ? W_eff.pack_nr : 4;
        const std::size_t l2_bytes = planner.hw().l2_bytes;
        pool.parallel_for_static(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            if ((W_eff.format == WeightFormat::Q4_VNNI4 || W_eff.format == WeightFormat::Q8_VNNI4) && a_q8 != nullptr && M > 32) {
                const std::size_t nbk = K / 32;
                const std::size_t mc = detail::vnni_tile_mc(plan, M, K, l2_bytes);
                for (std::size_t m0 = 0; m0 < M; m0 += mc) {
                    const std::size_t mb = std::min(mc, M - m0);
                    detail::eval_packed_rows(c_base + m0 * N + n0, N, nullptr, a_q8 + m0 * nbk, mb, K, W_eff, bias, n0, n1, nullptr, 0, plan.kb_blocks);
                }
            } else {
                detail::eval_packed_rows(c_base + n0, N, a_ptr, a_q8, M, K, W_eff, bias, n0, n1, a_bf16, K, plan.kb_blocks);
            }
        });
        return;
    }

#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
    // Same integer act-Q8 kernels as linear_quant_bf16_out / linear_argmax_quant: logits used for sampling,
    // forward_logits and batched greedy decode must equal the ones the B=1 greedy path ranks.
    if (detail::format_needs_act_q8(W_eff.format, K) && detail::is_act_q8_unpacked_fmt(W_eff.format, K)) {
        const std::size_t nbk = K / 32;
        auto& qbuf = vnni::tls_act_q8_scratch(M * nbk);
        vnni::quantize_bf16_act_q8_parallel(a_bf16, qbuf.data(), M, K, pool, plan.num_threads);
        const vnni::ActBlockQ8* a_q8 = qbuf.data();
        const std::size_t stride = W_eff.row_bytes();
        auto run_q8 = [&](std::size_t n0, std::size_t n1, std::size_t) {
            alignas(16) float tmp4[4];
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                const float* b4 = bias ? (bias + n) : nullptr;
                for (std::size_t m = 0; m < M; ++m) {
                    detail::eval_dot4_act_q8(W_eff.format, a_q8 + m * nbk, nbk, W_eff.ptr + n * stride, stride, b4, tmp4);
                    std::memcpy(c_base + m * N + n, tmp4, 4 * sizeof(float));
                }
            }
            for (; n < n1; ++n) {
                const float bn = bias ? bias[n] : 0.0f;
                for (std::size_t m = 0; m < M; ++m) {
                    c_base[m * N + n] = detail::eval_dot1_act_q8(W_eff.format, a_q8 + m * nbk, nbk, W_eff.ptr + n * stride) + bn;
                }
            }
        };
        if (M == 1) pool.parallel_for_static(N, 4, plan.num_threads, run_q8);
        else        pool.parallel_for(N, plan.min_grain, plan.num_threads, run_q8);
        return;
    }
#endif

#if defined(DREX_HAS_F16_GEMV_VARIANTS)
    if (M == 1 && W_eff.format == WeightFormat::F16) {
        const std::uint16_t* wf = reinterpret_cast<const std::uint16_t*>(W_eff.ptr);
        pool.parallel_for_static(N, plan.min_grain ? plan.min_grain : 16, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            if (a_ptr != nullptr) {
                detail::gemv_f16_dispatch<float>(c_base + n0, a_ptr, wf, K, n0, n1, plan.nr, plan.k_unroll,
                                                 plan.prefetch_hint, plan.prefetch_bytes, bias);
            } else {
                detail::gemv_f16_dispatch<bf16>(c_base + n0, a_bf16, wf, K, n0, n1, plan.nr, plan.k_unroll,
                                                plan.prefetch_hint, plan.prefetch_bytes, bias);
            }
        });
        return;
    }
#endif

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
    ThreadPool& pool)
{
    const std::size_t M  = A.extent(0);
    const std::size_t K  = A.extent(1);
    const QuantLinearWeight& Wq_eff = cpu_weight_for(planner, Wq, M, pool);
    const QuantLinearWeight& Wk_eff = cpu_weight_for(planner, Wk, M, pool);
    const QuantLinearWeight& Wv_eff = cpu_weight_for(planner, Wv, M, pool);
    if (tile::qkv({Q_out.data_handle(), K_out.data_handle(), V_out.data_handle()}, A.data_handle(), M, K, {&Wq_eff, &Wk_eff, &Wv_eff},
                  {bq, bk, bv}, planner.hw().l2_bytes, pool, tile_threads(planner, Wq_eff, M))) return;
    const std::size_t Nq = Wq_eff.rows;
    const std::size_t Nk = Wk_eff.rows;
    const std::size_t Nv = Wv_eff.rows;
    const std::size_t N_tot = Nq + Nk + Nv;

    const std::size_t avg_row_bytes = (Wq_eff.row_bytes() + Wk_eff.row_bytes() + Wv_eff.row_bytes()) / 3;
    const OpPlan plan = planner.plan_linear_for_format(M, N_tot, K, Wq_eff.format, avg_row_bytes);

    const bool all_only_q8 =
        detail::format_only_needs_act_q8(Wq_eff.format, K) &&
        detail::format_only_needs_act_q8(Wk_eff.format, K) &&
        detail::format_only_needs_act_q8(Wv_eff.format, K);
    const bool all_f16_direct =
        detail::f16_direct_bf16_ok(Wq_eff.format, M, plan) &&
        detail::f16_direct_bf16_ok(Wk_eff.format, M, plan) &&
        detail::f16_direct_bf16_ok(Wv_eff.format, M, plan);
    const float* a_ptr = nullptr;
    if (!all_only_q8 && !all_f16_direct) {
        auto& a_wide = detail::tls_a_scratch(M * K);
        simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
        a_ptr = a_wide.data();
    }
    const vnni::ActBlockQ8* a_q8 = nullptr;
    if (all_only_q8 ||
        detail::format_needs_act_q8(Wq_eff.format, K) ||
        detail::format_needs_act_q8(Wk_eff.format, K) ||
        detail::format_needs_act_q8(Wv_eff.format, K)) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        vnni::quantize_bf16_act_q8_parallel(A.data_handle(), qbuf.data(), M, K, pool, plan.num_threads);
        a_q8 = qbuf.data();
    }

    const bf16* a_bf16 = A.data_handle();
    const std::size_t l2_bytes = planner.hw().l2_bytes;
    bf16* qp = Q_out.data_handle();
    bf16* kp = K_out.data_handle();
    bf16* vp = V_out.data_handle();

    auto run_range = [&](std::size_t g0, std::size_t g1, std::size_t) {
        if (g0 < Nq) {
            std::size_t e = std::min(g1, Nq);
            detail::compute_quant_rows_bf16(qp, Nq, 0, a_ptr, a_q8, M, K, Wq_eff, bq, g0, e, plan, a_bf16, K, l2_bytes);
        }
        if (g1 > Nq && g0 < Nq + Nk) {
            std::size_t s = (g0 > Nq) ? (g0 - Nq) : 0;
            std::size_t e = std::min(g1, Nq + Nk) - Nq;
            detail::compute_quant_rows_bf16(kp, Nk, 0, a_ptr, a_q8, M, K, Wk_eff, bk, s, e, plan, a_bf16, K, l2_bytes);
        }
        if (g1 > Nq + Nk) {
            std::size_t s = (g0 > Nq + Nk) ? (g0 - (Nq + Nk)) : 0;
            std::size_t e = g1 - (Nq + Nk);
            detail::compute_quant_rows_bf16(vp, Nv, 0, a_ptr, a_q8, M, K, Wv_eff, bv, s, e, plan, a_bf16, K, l2_bytes);
        }
    };

    const std::size_t g_step = std::max<std::size_t>({std::size_t{4}, plan.nr, Wq_eff.pack_nr, Wk_eff.pack_nr, Wv_eff.pack_nr});
    if (M == 1) pool.parallel_for_static(N_tot, g_step, plan.num_threads, run_range);
    else        pool.parallel_for(N_tot, ((std::max(plan.min_grain, g_step) + g_step - 1) / g_step) * g_step,
                                  plan.num_threads, run_range);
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
    ThreadPool& pool,
    bool use_geglu = false)
{
    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const QuantLinearWeight& Wg_eff = cpu_weight_for(planner, W_gate, M, pool);
    const QuantLinearWeight& Wu_eff = cpu_weight_for(planner, W_up,   M, pool);
    if (tile::gate_up(out.data_handle(), A.data_handle(), M, K, Wg_eff, Wu_eff, planner.hw().l2_bytes, pool, tile_threads(planner, Wg_eff, M),
                      use_geglu ? detail::apply_geglu_f32_to_bf16 : detail::apply_swiglu_f32_to_bf16)) return;

    if (Wg_eff.is_pure_bf16() && Wu_eff.is_pure_bf16()) {
        fused_gate_up_swiglu_bf16(
            out, A,
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(Wg_eff.ptr), Wg_eff.rows, Wg_eff.cols),
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(Wu_eff.ptr), Wu_eff.rows, Wu_eff.cols),
            planner, pool, use_geglu);
        return;
    }

    auto apply_act = use_geglu ? detail::apply_geglu_f32_to_bf16 : detail::apply_swiglu_f32_to_bf16;

    const std::size_t N = Wg_eff.rows;
    // Account for streaming BOTH gate and up rows per output element!
    const OpPlan plan = planner.plan_linear_for_format(M, N, K, Wg_eff.format, Wg_eff.row_bytes(),
                                                       Wg_eff.row_bytes() + Wu_eff.row_bytes());

    const bool both_only_q8 =
        detail::format_only_needs_act_q8(Wg_eff.format, K) &&
        detail::format_only_needs_act_q8(Wu_eff.format, K);
    const bool both_f16_direct =
        detail::f16_direct_bf16_ok(Wg_eff.format, M, plan) && detail::f16_direct_bf16_ok(Wu_eff.format, M, plan);
    const float* a_ptr = nullptr;
    if (!both_only_q8 && !both_f16_direct) {
        auto& a_wide = detail::tls_a_scratch(M * K);
        simd::bf16_to_f32_row(A.data_handle(), a_wide.data(), M * K);
        a_ptr = a_wide.data();
    }
    const vnni::ActBlockQ8* a_q8 = nullptr;
    if (both_only_q8 || detail::format_needs_act_q8(Wg_eff.format, K) || detail::format_needs_act_q8(Wu_eff.format, K)) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        vnni::quantize_bf16_act_q8_parallel(A.data_handle(), qbuf.data(), M, K, pool, plan.num_threads);
        a_q8 = qbuf.data();
    }
    const bf16* a_bf16 = A.data_handle();
    bf16* o_base = out.data_handle();

    if (detail::is_packed_format(Wg_eff.format) || detail::is_packed_format(Wu_eff.format)) {
        const std::size_t g = std::max<std::size_t>({std::size_t{4}, Wg_eff.pack_nr, Wu_eff.pack_nr});
        const bool both_vnni4 =
            a_q8 != nullptr &&
            (Wg_eff.format == WeightFormat::Q4_VNNI4 || Wg_eff.format == WeightFormat::Q8_VNNI4) &&
            (Wu_eff.format == WeightFormat::Q4_VNNI4 || Wu_eff.format == WeightFormat::Q8_VNNI4);
        if (both_vnni4) {
            const std::size_t nbk = K / 32;
            const std::size_t panel_step = plan.panel_step > 0
                ? std::max<std::size_t>(g, (plan.panel_step / g) * g)
                : ((M >= 4 && nbk <= 80) ? std::max<std::size_t>(std::size_t{32}, g) : std::max<std::size_t>(std::size_t{16}, g));
            const std::size_t mc = detail::vnni_tile_mc(plan, M, K, planner.hw().l2_bytes);
            pool.parallel_for_static(N, panel_step, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
                auto& gu_buf = detail::tls_c_scratch(mc * panel_step * 2);
                for (std::size_t n = n0; n < n1; ) {
                    const std::size_t step = std::min(panel_step - (n % panel_step), n1 - n);
                    for (std::size_t m0 = 0; m0 < M; m0 += mc) {
                        const std::size_t mb = std::min(mc, M - m0);
                        const vnni::ActBlockQ8* aq_tile = a_q8 + m0 * nbk;
                        float* gp = gu_buf.data();
                        float* up = gu_buf.data() + mb * step;
                        detail::eval_packed_rows(gp, step, nullptr, aq_tile, mb, K, Wg_eff, nullptr, n, n + step, nullptr, 0, plan.kb_blocks);
                        detail::eval_packed_rows(up, step, nullptr, aq_tile, mb, K, Wu_eff, nullptr, n, n + step, nullptr, 0, plan.kb_blocks);
                        for (std::size_t i = 0; i < mb; ++i) {
                            apply_act(gp + i * step, up + i * step, o_base + (m0 + i) * N + n, step);
                        }
                    }
                    n += step;
                }
            });
            return;
        }
        pool.parallel_for_static(N, g, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t) {
            const std::size_t nb = n1 - n0;
            auto& gu_buf = detail::tls_c_scratch(M * nb * 2);
            float* gp = gu_buf.data();
            float* up = gu_buf.data() + M * nb;
            detail::eval_packed_rows(gp, nb, a_ptr, a_q8, M, K, Wg_eff, nullptr, n0, n1, a_bf16, K, plan.kb_blocks);
            detail::eval_packed_rows(up, nb, a_ptr, a_q8, M, K, Wu_eff, nullptr, n0, n1, a_bf16, K, plan.kb_blocks);
            for (std::size_t m = 0; m < M; ++m) {
                apply_act(gp + m * nb, up + m * nb, o_base + m * N + n0, nb);
            }
        });
        return;
    }

    auto run_slice = [&](std::size_t n0, std::size_t n1, std::size_t) {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
        if (a_q8 != nullptr &&
            detail::is_act_q8_unpacked_fmt(Wg_eff.format, K) &&
            detail::is_act_q8_unpacked_fmt(Wu_eff.format, K)) {
            const std::size_t nb = K / 32;
            const std::size_t g_str = Wg_eff.row_bytes();
            const std::size_t u_str = Wu_eff.row_bytes();
            alignas(16) float g4[4], u4[4];
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                for (std::size_t m = 0; m < M; ++m) {
                    const auto* aq = a_q8 + m * nb;
                    detail::eval_dot4_act_q8(Wg_eff.format, aq, nb, Wg_eff.ptr + n * g_str, g_str, nullptr, g4);
                    detail::eval_dot4_act_q8(Wu_eff.format, aq, nb, Wu_eff.ptr + n * u_str, u_str, nullptr, u4);
                    apply_act(g4, u4, o_base + m * N + n, 4);
                }
            }
            for (; n < n1; ++n) {
                for (std::size_t m = 0; m < M; ++m) {
                    const auto* aq = a_q8 + m * nb;
                    float g = detail::eval_dot1_act_q8(Wg_eff.format, aq, nb, Wg_eff.ptr + n * g_str);
                    float u = detail::eval_dot1_act_q8(Wu_eff.format, aq, nb, Wu_eff.ptr + n * u_str);
                    apply_act(&g, &u, o_base + m * N + n, 1);
                }
            }
            return;
        }
#endif
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
        if (M == 1 && Wg_eff.format == WeightFormat::F16 && Wu_eff.format == WeightFormat::F16) {
            const std::size_t nb = n1 - n0;
            auto& gu_buf = detail::tls_c_scratch(nb * 2);
            float* gp = gu_buf.data();
            float* up = gu_buf.data() + nb;
            const std::uint16_t* wg_ptr = reinterpret_cast<const std::uint16_t*>(Wg_eff.ptr);
            const std::uint16_t* wu_ptr = reinterpret_cast<const std::uint16_t*>(Wu_eff.ptr);
            auto gemv = [&](float* dst, const std::uint16_t* w, std::size_t r0, std::size_t r1) {
                if (a_ptr != nullptr) {
                    detail::gemv_f16_dispatch<float>(dst, a_ptr, w, K, r0, r1, plan.nr, plan.k_unroll,
                                                     plan.prefetch_hint, plan.prefetch_bytes, nullptr);
                } else {
                    detail::gemv_f16_dispatch<bf16>(dst, a_bf16, w, K, r0, r1, plan.nr, plan.k_unroll,
                                                    plan.prefetch_hint, plan.prefetch_bytes, nullptr);
                }
            };
            if (plan.swiglu_contiguous) {
                // Profiled winner: stream all gate rows, then all up rows (one sequential DRAM stream each)
                gemv(gp, wg_ptr, n0, n1);
                gemv(up, wu_ptr, n0, n1);
            } else {
                // Profiled winner: interleave gate/up in small row chunks (both streams warm in L2)
                constexpr std::size_t kChunk = 8;
                for (std::size_t r = n0; r < n1; r += kChunk) {
                    const std::size_t e = std::min(n1, r + kChunk);
                    gemv(gp + (r - n0), wg_ptr, r, e);
                    gemv(up + (r - n0), wu_ptr, r, e);
                }
            }
            apply_act(gp, up, o_base + n0, nb);
            return;
        }
#endif
        auto& g_m4 = detail::tls_c_scratch(M * 8);
        float* g_ptr = g_m4.data();
        float* u_ptr = g_m4.data() + M * 4;
        std::size_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            detail::compute_quant_m_by_4_f32(g_ptr, a_ptr, M, K, Wg_eff, n, nullptr);
            detail::compute_quant_m_by_4_f32(u_ptr, a_ptr, M, K, Wu_eff, n, nullptr);
            for (std::size_t m = 0; m < M; ++m) {
                apply_act(g_ptr + m * 4, u_ptr + m * 4, o_base + m * N + n, 4);
            }
        }
        for (; n < n1; ++n) {
            for (std::size_t m = 0; m < M; ++m) {
                const float* am = a_ptr + m * K;
                float g = dot_f32_quant_row(am, Wg_eff, n);
                float u = dot_f32_quant_row(am, Wu_eff, n);
                apply_act(&g, &u, o_base + m * N + n, 1);
            }
        }
    };

    const std::size_t g1 = (Wg_eff.format == WeightFormat::F16 || planner.hw().threadpool.gemv_grain_rows > 0)
        ? std::max<std::size_t>(4, plan.min_grain) : 4;
    if (M == 1) pool.parallel_for_static(N, g1, plan.num_threads, run_slice);
    else        pool.parallel_for(N, plan.min_grain, plan.num_threads, run_slice);
}

// ============================================================================
// Fused Single-Token & Multi-Token (Speculative Batch) LM-Head Argmax
// Zero [M, vocab_size] logits buffer allocation; streams W_vocab ONCE per batch!
// ============================================================================
inline std::size_t linear_argmax_quant(
    std::span<const bf16> hidden_row,
    const QuantLinearWeight& W,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const QuantLinearWeight& W_vocab = planner.cpu_weights_prepared() ? cpu_weight_for(planner, W, 1, pool) : W;
    if (W_vocab.is_pure_bf16()) {
        return linear_argmax_bf16(
            hidden_row,
            mdspan2d<const bf16>(reinterpret_cast<const bf16*>(W_vocab.ptr), W_vocab.rows, W_vocab.cols),
            planner, pool);
    }

    const std::size_t V = W_vocab.rows;
    const std::size_t K = W_vocab.cols;
    if (V == 0) return 0;
    const OpPlan plan = planner.plan_linear_for_format(1, V, K, W_vocab.format, W_vocab.row_bytes());

    const bool only_q8 = detail::format_only_needs_act_q8(W_vocab.format, K);
    const float* a_ptr = nullptr;
    if (!only_q8) {
        auto& a_f32 = detail::tls_a_scratch(K);
        simd::bf16_to_f32_row(hidden_row.data(), a_f32.data(), K);
        a_ptr = a_f32.data();
    }
    const vnni::ActBlockQ8* a_q8 = nullptr;
    if (only_q8 || detail::format_needs_act_q8(W_vocab.format, K)) {
        auto& qbuf = vnni::tls_act_q8_scratch(K / 32);
        vnni::quantize_bf16_row_act_q8(hidden_row.data(), qbuf.data(), K);
        a_q8 = qbuf.data();
    }

    const std::size_t nw = std::max<std::size_t>(1, pool.num_workers());
    ArgmaxBest stack_bests[64];
    static thread_local std::vector<ArgmaxBest> heap_bests;
    ArgmaxBest* bests = stack_bests;
    if (nw > 64) {
        heap_bests.assign(nw, ArgmaxBest{});
        bests = heap_bests.data();
    }

    pool.parallel_for_static(V, W_vocab.pack_nr ? W_vocab.pack_nr : 4, plan.num_threads,
        [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            ArgmaxRange lb(bests[wid]);
            if (detail::is_packed_format(W_vocab.format)) {
                const std::size_t nb = n1 - n0;
                auto& vbuf = detail::tls_c_scratch(nb);
                detail::eval_packed_rows(vbuf.data(), nb, a_ptr, a_q8, 1, K, W_vocab, nullptr, n0, n1, hidden_row.data(), K, plan.kb_blocks);
                for (std::size_t j = 0; j < nb; ++j) {
                    if (vbuf[j] > lb.val) { lb.val = vbuf[j]; lb.idx = n0 + j; }
                }
                return;
            }
            alignas(16) float tmp[4];
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
            if (a_q8 != nullptr && detail::is_act_q8_unpacked_fmt(W_vocab.format, K)) {
                const std::size_t nb = K / 32;
                const std::size_t stride = W_vocab.row_bytes();
                std::size_t n = n0;
                for (; n + 4 <= n1; n += 4) {
                    detail::eval_dot4_act_q8(W_vocab.format, a_q8, nb, W_vocab.ptr + n * stride, stride, nullptr, tmp);
                    for (std::size_t j = 0; j < 4; ++j) {
                        if (tmp[j] > lb.val) { lb.val = tmp[j]; lb.idx = n + j; }
                    }
                }
                for (; n < n1; ++n) {
                    float v = detail::eval_dot1_act_q8(W_vocab.format, a_q8, nb, W_vocab.ptr + n * stride);
                    if (v > lb.val) { lb.val = v; lb.idx = n; }
                }
                return;
            }
#endif
            std::size_t n = n0;
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
            if (W_vocab.format == WeightFormat::F16) {
                const std::uint16_t* wv_ptr = reinterpret_cast<const std::uint16_t*>(W_vocab.ptr);
                constexpr std::size_t kChunk = 256;
                alignas(64) float vals[kChunk];
                for (; n < n1; n += kChunk) {
                    const std::size_t e = std::min(n1, n + kChunk);
                    detail::gemv_f16_dispatch<float>(vals, a_ptr, wv_ptr, K, n, e, plan.nr, plan.k_unroll,
                                                     plan.prefetch_hint, plan.prefetch_bytes, nullptr);
                    for (std::size_t j = 0; j < e - n; ++j) {
                        if (vals[j] > lb.val) { lb.val = vals[j]; lb.idx = n + j; }
                    }
                }
                return;
            }
#endif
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

    ArgmaxBest global_best;
    for (std::size_t w = 0; w < nw; ++w) global_best.merge(bests[w].val, bests[w].idx);
    return global_best.idx;
}

inline void linear_batch_argmax_quant(
    mdspan2d<const bf16> hidden_rows,
    std::span<std::size_t> out_ids,
    const QuantLinearWeight& W,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const QuantLinearWeight& W_vocab = planner.cpu_weights_prepared() ? cpu_weight_for(planner, W, 1, pool) : W;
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
    const OpPlan plan = planner.plan_linear_for_format(M, V, K, W_vocab.format, W_vocab.row_bytes());

    auto& a_wide = detail::tls_a_scratch(M * K);
    simd::bf16_to_f32_row(hidden_rows.data_handle(), a_wide.data(), M * K);
    const float* a_ptr = a_wide.data();
    const bf16* a_bf16 = hidden_rows.data_handle();
    const vnni::ActBlockQ8* a_q8 = nullptr;
    if (((W_vocab.format == WeightFormat::Q8_VNNI4 || W_vocab.format == WeightFormat::Q4_VNNI4) && (K % 32) == 0) ||
        detail::format_needs_act_q8(W_vocab.format, K)) {
        auto& qbuf = vnni::tls_act_q8_scratch(M * (K / 32));
        for (std::size_t m = 0; m < M; ++m) vnni::quantize_row_act_q8(a_ptr + m * K, qbuf.data() + m * (K / 32), K);
        a_q8 = qbuf.data();
    }

    const std::size_t nw = pool.num_workers();
    std::vector<ArgmaxBest> bests(nw * M);

    const std::size_t arg_g = W_vocab.pack_nr ? W_vocab.pack_nr : std::max<std::size_t>(4, plan.nr);
    pool.parallel_for_static(V, arg_g, plan.num_threads,
        [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            ArgmaxBest* best = bests.data() + wid * M;

            if (detail::is_packed_format(W_vocab.format)) {
                const std::size_t nb = n1 - n0;
                auto& c_tile = detail::tls_c_scratch(M * nb);
                detail::eval_packed_rows(c_tile.data(), nb, a_ptr, a_q8, M, K, W_vocab, nullptr, n0, n1, a_bf16, K, plan.kb_blocks);
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t j = 0; j < nb; ++j) {
                        float v = c_tile[m * nb + j];
                        best[m].merge(v, n0 + j);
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
                            best[m].merge(v, n + j);
                        }
                    }
                }
                if (n < n1) {  // same microkernel family as the B=1 GEMV, so logits match bit for bit
                    const std::size_t nt = n1 - n;
                    micro::dispatch_gemm_nt_tile(
                        c_tile.data(), nt, a_ptr, K, wb + n * K, K,
                        M, nt, K, plan.mr, 4, false, pf);
                    for (std::size_t m = 0; m < M; ++m) {
                        for (std::size_t j = 0; j < nt; ++j) {
                            float v = c_tile[m * nt + j];
                            best[m].merge(v, n + j);
                        }
                    }
                }
                return;
            }

#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
            if (a_q8 != nullptr && detail::is_act_q8_unpacked_fmt(W_vocab.format, K)) {
                // identical kernels to linear_argmax_quant (B=1) so greedy decode is batch-size independent
                const std::size_t nbk = K / 32;
                const std::size_t stride = W_vocab.row_bytes();
                alignas(16) float tmp4[4];
                std::size_t n = n0;
                for (; n + 4 <= n1; n += 4) {
                    for (std::size_t m = 0; m < M; ++m) {
                        detail::eval_dot4_act_q8(W_vocab.format, a_q8 + m * nbk, nbk, W_vocab.ptr + n * stride, stride, nullptr, tmp4);
                        for (std::size_t j = 0; j < 4; ++j) {
                            best[m].merge(tmp4[j], n + j);
                        }
                    }
                }
                for (; n < n1; ++n) {
                    for (std::size_t m = 0; m < M; ++m) {
                        const float v = detail::eval_dot1_act_q8(W_vocab.format, a_q8 + m * nbk, nbk, W_vocab.ptr + n * stride);
                        best[m].merge(v, n);
                    }
                }
                return;
            }
#endif
            auto& c_m4 = detail::tls_c_scratch(M * 4);
            std::size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                detail::compute_quant_m_by_4_f32(c_m4.data(), a_ptr, M, K, W_vocab, n, nullptr);
                for (std::size_t m = 0; m < M; ++m) {
                    const float* row4 = c_m4.data() + m * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        best[m].merge(row4[j], n + j);
                    }
                }
            }
            for (; n < n1; ++n) {
                for (std::size_t m = 0; m < M; ++m) {
                    float v = dot_f32_quant_row(a_ptr + m * K, W_vocab, n);
                    best[m].merge(v, n);
                }
            }
        });

    for (std::size_t m = 0; m < M; ++m) {
        ArgmaxBest top;
        for (std::size_t w = 0; w < nw; ++w) top.merge(bests[w * M + m].val, bests[w * M + m].idx);
        out_ids[m] = top.idx;
    }
}

} // namespace drex::ops

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace drex {

// ============================================================================
// WeightFormat — on-disk / in-memory layout of a linear weight matrix.
//
// Lives in its own header so the hardware profile, the O(1) runtime planner and
// the heterogeneous solver can index per-dtype kernel policies by format
// without pulling in the (very large) quantized kernel header.
// ============================================================================
enum class WeightFormat : std::uint8_t {
    Empty = 0,
    BF16,         // Zero-copy [N, K] bf16
    BF16_PACKED,  // NR-interleaved [ceil(N/NR), K, NR] bf16 (Pack B)
    BF16_VNNI2,   // VNNI-2 interleaved [ceil(N/NR), (K+1)/2, NR, 2] bf16 (AMX / AVX-512 / AVX2)
    F16,          // Zero-copy [N, K] IEEE fp16
    F32,          // Zero-copy [N, K] fp32
    F32_PACKED,   // NR-interleaved [ceil(N/NR), K, NR] fp32 (Pack B)
    FP8_E4M3,     // Zero-copy [N, K] uint8 (E4M3FN) + scale
    INT8_SCALED,  // Zero-copy [N, K] int8 + per-row or scalar scale
    GGUF_Q8_0,    // Zero-copy GGUF Q8_0 (34B / 32 elems)
    Q8_VNNI4,     // VNNI-4 packed [ceil(N/NR), K/32, (NR*4 + NR*32)B] Q8 (vpdpbusd broadcast-A)
    GGUF_Q4_0,    // Zero-copy GGUF Q4_0 (18B / 32 elems)
    Q4_VNNI4,     // VNNI-4 packed [ceil(N/NR), K/32, NR*24B] 4-bit (d, m, quad nibbles)
    GGUF_Q4_1,    // Zero-copy GGUF Q4_1 (20B / 32 elems)
    GGUF_Q5_0,    // Zero-copy GGUF Q5_0 (22B / 32 elems)
    GGUF_Q5_1,    // Zero-copy GGUF Q5_1 (24B / 32 elems)
    GGUF_Q2_K,    // Zero-copy GGUF Q2_K (84B / 256 elems)
    GGUF_Q3_K,    // Zero-copy GGUF Q3_K (110B / 256 elems)
    GGUF_Q4_K,    // Zero-copy GGUF Q4_K (144B / 256 elems)
    GGUF_Q5_K,    // Zero-copy GGUF Q5_K (176B / 256 elems)
    GGUF_Q6_K,    // Zero-copy GGUF Q6_K (210B / 256 elems)
    GGUF_IQ4_NL,  // Zero-copy GGUF IQ4_NL (18B / 32 elems)
    GGUF_IQ4_XS,  // Zero-copy GGUF IQ4_XS (136B / 256 elems)
    GGUF_IQ3_XXS, // Zero-copy GGUF IQ3_XXS (98B / 256 elems)
    GGUF_IQ2_XXS, // Zero-copy GGUF IQ2_XXS (66B / 256 elems)
    ST_AWQ_INT4,  // Safetensors AWQ INT4 [N, K/8] uint32 + group scales + packed qzeros
    ST_GPTQ_INT4, // Safetensors GPTQ INT4 [N, K/8] uint32 + group scales + packed qzeros
    ST_MXFP4,     // Safetensors OCP MXFP4 [N, K/2] E2M1 nibbles + [N, K/32] E8M0 uint8 scales
    GGUF_IQ2_XS,  // Zero-copy GGUF IQ2_XS (74B / 256 elems)  -- llama.cpp IQ2_XXS / IQ1 mixes
    GGUF_IQ2_S,   // Zero-copy GGUF IQ2_S  (82B / 256 elems)  -- llama.cpp IQ3_XXS mixes (attn q/k)
    GGUF_IQ3_S,   // Zero-copy GGUF IQ3_S  (110B / 256 elems) -- llama.cpp IQ3_XXS / IQ2_S / IQ2_M mixes
    GGUF_IQ1_S,   // Zero-copy GGUF IQ1_S  (50B / 256 elems)
    GGUF_IQ1_M,   // Zero-copy GGUF IQ1_M  (56B / 256 elems)
    Q4_K_PANELS,  // Q4_K / Q5_K / Q6_K rows rearranged as panels of 16 or 8 (drex/kernels/cpu/tile/compact_panels.hpp)
    Q5_K_PANELS,
    Q6_K_PANELS,
    Q8_0_PANELS,  // the same for GGUF Q8_0 and Q4_0, exactly the size of the file
    Q4_0_PANELS,
};

// Number of WeightFormat enumerators (size of O(1) per-format policy tables)
inline constexpr std::size_t kNumWeightFormats = static_cast<std::size_t>(WeightFormat::Q4_0_PANELS) + 1;

inline WeightFormat parse_weight_format(const std::string& s) noexcept {
    if (s == "bf16")                   return WeightFormat::BF16;
    if (s == "bf16_vnni2" || s == "bf16_vnni") return WeightFormat::BF16_VNNI2;
    if (s == "f32" || s == "fp32")     return WeightFormat::F32;
    if (s == "f16" || s == "fp16")     return WeightFormat::F16;
    if (s == "fp8" || s == "fp8_e4m3") return WeightFormat::FP8_E4M3;
    if (s == "int8")                   return WeightFormat::INT8_SCALED;
    if (s == "q8_0" || s == "q8")      return WeightFormat::GGUF_Q8_0;
    if (s == "q8_vnni4" || s == "q8_vnni" || s == "int8_vnni4" || s == "q8_packed") return WeightFormat::Q8_VNNI4;
    if (s == "q4_0" || s == "q4")      return WeightFormat::GGUF_Q4_0;
    if (s == "q4_vnni4" || s == "q4_vnni" || s == "q4_packed") return WeightFormat::Q4_VNNI4;
    if (s == "q4_1")                   return WeightFormat::GGUF_Q4_1;
    if (s == "q5_0")                   return WeightFormat::GGUF_Q5_0;
    if (s == "q5_1")                   return WeightFormat::GGUF_Q5_1;
    if (s == "q2_k")                   return WeightFormat::GGUF_Q2_K;
    if (s == "q3_k")                   return WeightFormat::GGUF_Q3_K;
    if (s == "q4_k")                   return WeightFormat::GGUF_Q4_K;
    if (s == "q5_k")                   return WeightFormat::GGUF_Q5_K;
    if (s == "q6_k")                   return WeightFormat::GGUF_Q6_K;
    if (s == "iq4_nl")                 return WeightFormat::GGUF_IQ4_NL;
    if (s == "iq4_xs")                 return WeightFormat::GGUF_IQ4_XS;
    if (s == "iq3_xxs")                return WeightFormat::GGUF_IQ3_XXS;
    if (s == "iq2_xxs")                return WeightFormat::GGUF_IQ2_XXS;
    if (s == "iq2_xs")                 return WeightFormat::GGUF_IQ2_XS;
    if (s == "iq2_s")                  return WeightFormat::GGUF_IQ2_S;
    if (s == "iq3_s")                  return WeightFormat::GGUF_IQ3_S;
    if (s == "iq1_s")                  return WeightFormat::GGUF_IQ1_S;
    if (s == "iq1_m")                  return WeightFormat::GGUF_IQ1_M;
    if (s == "awq" || s == "awq_int4") return WeightFormat::ST_AWQ_INT4;
    if (s == "gptq" || s == "gptq_int4") return WeightFormat::ST_GPTQ_INT4;
    if (s == "mxfp4")                  return WeightFormat::ST_MXFP4;
    if (s == "q8_0_panels")            return WeightFormat::Q8_0_PANELS;
    if (s == "q4_0_panels")            return WeightFormat::Q4_0_PANELS;
    if (s == "q4_k_panels")            return WeightFormat::Q4_K_PANELS;
    if (s == "q5_k_panels")            return WeightFormat::Q5_K_PANELS;
    if (s == "q6_k_panels")            return WeightFormat::Q6_K_PANELS;
    if (s == "bf16_packed")            return WeightFormat::BF16_PACKED;
    if (s == "f32_packed")             return WeightFormat::F32_PACKED;
    return WeightFormat::Empty; // auto
}

// ============================================================================
// Canonical drex_hw_profile.json `dtype_rooflines[].dtype` key for a format.
//
// Every format maps to the profiled dtype whose kernels actually execute it:
//   - F16 has its own native kernels & entry ("f16"), never aliased to bf16.
//   - Q4_VNNI4 / Q8_VNNI4 / BF16_VNNI2 map to their packed entries.
//   - Formats without a dedicated probe entry inherit the nearest measured kernel
//     family (e.g. Q4_1 / IQ4_NL / AWQ -> q4_0, Q2_K..IQ2 -> q4_k).
// Returns "" for formats with no profiled kernel family.
// ============================================================================
inline const char* weight_format_profile_key(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::F32:
        case WeightFormat::F32_PACKED:   return "f32";
        case WeightFormat::BF16:
        case WeightFormat::BF16_PACKED:  return "bf16";
        case WeightFormat::F16:          return "f16";
        case WeightFormat::BF16_VNNI2:   return "bf16_vnni2";
        case WeightFormat::GGUF_Q8_0:
        case WeightFormat::Q8_0_PANELS:
        case WeightFormat::INT8_SCALED:
        case WeightFormat::FP8_E4M3:     return "q8_0";
        case WeightFormat::Q8_VNNI4:     return "q8_vnni4";
        case WeightFormat::Q4_VNNI4:     return "q4_vnni4";
        case WeightFormat::GGUF_Q5_0:
        case WeightFormat::GGUF_Q5_1:    return "q5_0";
        case WeightFormat::GGUF_Q4_0:
        case WeightFormat::Q4_0_PANELS:
        case WeightFormat::GGUF_Q4_1:
        case WeightFormat::GGUF_IQ4_NL:
        case WeightFormat::ST_AWQ_INT4:
        case WeightFormat::ST_GPTQ_INT4:
        case WeightFormat::ST_MXFP4:     return "q4_0";
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::Q4_K_PANELS:
        case WeightFormat::GGUF_IQ4_XS:
        case WeightFormat::GGUF_Q2_K:
        case WeightFormat::GGUF_Q3_K:
        case WeightFormat::GGUF_IQ3_XXS:
        case WeightFormat::GGUF_IQ3_S:
        case WeightFormat::GGUF_IQ2_XXS:
        case WeightFormat::GGUF_IQ2_XS:
        case WeightFormat::GGUF_IQ2_S:
        case WeightFormat::GGUF_IQ1_S:
        case WeightFormat::GGUF_IQ1_M:   return "q4_k";
        case WeightFormat::Q5_K_PANELS:
        case WeightFormat::GGUF_Q5_K:    return "q5_k";
        case WeightFormat::Q6_K_PANELS:
        case WeightFormat::GGUF_Q6_K:    return "q6_k";
        default:                         return "";
    }
}

// The file format behind a packed copy: tuned settings are stored for the file format and apply to its copies as well
inline constexpr WeightFormat file_format(WeightFormat f) noexcept {
    switch (f) {
        case WeightFormat::Q4_K_PANELS: return WeightFormat::GGUF_Q4_K;
        case WeightFormat::Q5_K_PANELS: return WeightFormat::GGUF_Q5_K;
        case WeightFormat::Q6_K_PANELS: return WeightFormat::GGUF_Q6_K;
        case WeightFormat::Q8_0_PANELS:
        case WeightFormat::Q8_VNNI4:    return WeightFormat::GGUF_Q8_0;
        case WeightFormat::Q4_0_PANELS:
        case WeightFormat::Q4_VNNI4:    return WeightFormat::GGUF_Q4_0;
        default:                        return f;
    }
}

// Packed CPU format that a raw GGUF / dense format is VNNI-converted into (Empty = none)
inline WeightFormat vnni_packed_format_for(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::GGUF_Q8_0: return WeightFormat::Q8_VNNI4;
        case WeightFormat::GGUF_Q4_0:
        case WeightFormat::GGUF_Q4_K: return WeightFormat::Q4_VNNI4;
        case WeightFormat::BF16:      return WeightFormat::BF16_VNNI2;
        default:                      return WeightFormat::Empty;
    }
}

} // namespace drex

#pragma once

#include "drex/core/status.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/json_lite.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace drex {

enum class LayerAttnType : std::uint8_t {
    FullAttention   = 0, // Standard GQA (or Gated GQA)
    LinearAttention = 1, // Gated DeltaNet (Qwen3.5 / Qwen3.6 / Qwen3.8)
};

struct VisionConfig {
    bool        enabled             = false;
    std::size_t depth               = 32;
    std::size_t hidden_size         = 1280;
    std::size_t intermediate_size   = 3420;
    std::size_t num_heads           = 16;
    std::size_t out_hidden_size     = 3584;
    std::size_t in_channels         = 3;
    std::size_t patch_size          = 14;
    std::size_t temporal_patch_size = 2;
    std::size_t spatial_merge_size  = 2;
    bool        use_swiglu          = true; // Qwen2.5-VL/3-VL: SwiGLU; Qwen2-VL: QuickGELU/GELU
    float       rms_norm_eps        = 1e-6f;

    std::size_t head_dim() const noexcept {
        return num_heads > 0 ? hidden_size / num_heads : 0;
    }
    std::size_t patch_volume() const noexcept {
        return in_channels * temporal_patch_size * patch_size * patch_size;
    }
};

// ============================================================================
// Generic Transformer ModelConfig (parsed directly from HuggingFace config.json)
// Supports ALL Qwen2, Qwen2.5, Qwen2-VL, Qwen2.5-VL, Qwen3, Qwen3-MoE,
// Qwen3-VL, Qwen3.5, Qwen3.5-MoE, Qwen3.6, Qwen3.8 (any parameter size!)
// ============================================================================
struct ModelConfig {
    std::string model_type              = "qwen2";
    std::size_t vocab_size              = 151936;
    std::size_t hidden_size             = 1536;
    std::size_t intermediate_size       = 8960;
    std::size_t num_hidden_layers       = 28;
    std::size_t num_attention_heads     = 12;
    std::size_t num_key_value_heads     = 2;
    std::size_t head_dim                = 128;
    std::size_t max_position_embeddings = 32768;
    float       rms_norm_eps            = 1e-6f;
    float       rope_theta              = 1000000.0f;
    float       partial_rotary_factor   = 1.0f;
    bool        tie_word_embeddings     = true;
    bool        attention_bias          = true;   // Qwen2/2.5/2-VL: true; Qwen3/3.5/3.6: false
    bool        qk_norm                 = false;  // Qwen3 / 3.5 / 3.6 / 3.8
    bool        rms_norm_zero_centered  = false;  // Qwen3.5 / 3.6: (1 + weight) RMSNorm
    bool        attn_output_gate        = false;  // Qwen3.5 / 3.6: gated full attention

    // M-RoPE (Multimodal 3D RoPE: temporal, height, width sections)
    bool has_mrope = false;
    std::array<std::size_t, 3> mrope_section = {16, 24, 24};

    // Hybrid Linear + Full Attention (Qwen3.5 / 3.6 / 3.8 Gated DeltaNet)
    std::size_t full_attention_interval = 1; // 1 = all full; 4 = 3 linear + 1 full
    std::vector<LayerAttnType> layer_types;
    std::size_t linear_num_key_heads    = 16;
    std::size_t linear_num_value_heads  = 32;
    std::size_t linear_key_head_dim     = 128;
    std::size_t linear_value_head_dim   = 128;
    std::size_t linear_conv_kernel_dim  = 4;

    // Sparse Mixture-of-Experts (Qwen3-MoE, Qwen3.5-MoE, Qwen3.6-MoE, Qwen3.8-MoE)
    std::size_t num_experts                     = 0; // 0 = dense MLP
    std::size_t num_experts_per_tok             = 0;
    std::size_t moe_intermediate_size           = 0;
    std::size_t shared_expert_intermediate_size = 0;
    bool        norm_topk_prob                  = true;

    // Vision Encoder (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6)
    VisionConfig vision;
    std::size_t image_token_id = 151655;
    std::size_t video_token_id = 151656;

    std::unordered_set<std::size_t> eos_token_ids = {151645, 151643};

    std::size_t rotary_dim() const noexcept {
        std::size_t rd = static_cast<std::size_t>(static_cast<float>(head_dim) * partial_rotary_factor);
        return (rd / 2) * 2;
    }

    LayerAttnType layer_type(std::size_t idx) const noexcept {
        if (idx < layer_types.size()) return layer_types[idx];
        if (full_attention_interval > 1) {
            return ((idx + 1) % full_attention_interval == 0)
                       ? LayerAttnType::FullAttention
                       : LayerAttnType::LinearAttention;
        }
        return LayerAttnType::FullAttention;
    }

    bool is_moe() const noexcept { return num_experts > 0 && num_experts_per_tok > 0; }

    static ModelConfig qwen2_5_1_5b_defaults() { return ModelConfig{}; }

    static Result<ModelConfig> from_json_file(const std::filesystem::path& path) {
        std::ifstream f(path);
        if (!f) return fail(ErrorCode::IoError, "Cannot open config.json: " + path.string());
        std::ostringstream oss;
        oss << f.rdbuf();
        auto parsed = json::parse(oss.str());
        if (!parsed) return std::unexpected(parsed.error());
        if (!parsed->is_object()) return fail(ErrorCode::ParseError, "config.json must be a JSON object");

        ModelConfig cfg;
        const auto& root = *parsed;
        if (auto* v = root.get("model_type")) cfg.model_type = v->as_string_or(cfg.model_type);

        // Multimodal / Qwen3.5+ checkpoints nest text params inside "text_config"
        const json::Value& tc = (root.get("text_config") && root.get("text_config")->is_object())
                                    ? *root.get("text_config")
                                    : root;

        auto get_val = [&](std::string_view key) -> const json::Value* {
            if (auto* v = tc.get(key)) return v;
            return root.get(key);
        };

        if (auto* v = get_val("vocab_size"))              cfg.vocab_size = v->as_size(cfg.vocab_size);
        if (auto* v = get_val("hidden_size"))             cfg.hidden_size = v->as_size(cfg.hidden_size);
        if (auto* v = get_val("intermediate_size"))       cfg.intermediate_size = v->as_size(cfg.intermediate_size);
        if (auto* v = get_val("num_hidden_layers"))       cfg.num_hidden_layers = v->as_size(cfg.num_hidden_layers);
        if (auto* v = get_val("num_attention_heads"))     cfg.num_attention_heads = v->as_size(cfg.num_attention_heads);
        if (auto* v = get_val("num_key_value_heads"))     cfg.num_key_value_heads = v->as_size(cfg.num_key_value_heads);
        if (auto* v = get_val("head_dim")) {
            cfg.head_dim = v->as_size(cfg.hidden_size / std::max<std::size_t>(1, cfg.num_attention_heads));
        } else {
            cfg.head_dim = cfg.hidden_size / std::max<std::size_t>(1, cfg.num_attention_heads);
        }
        if (auto* v = get_val("max_position_embeddings")) cfg.max_position_embeddings = v->as_size(cfg.max_position_embeddings);
        if (auto* v = get_val("rms_norm_eps"))            cfg.rms_norm_eps = static_cast<float>(v->as_double(cfg.rms_norm_eps));
        if (auto* v = get_val("rope_theta"))              cfg.rope_theta = static_cast<float>(v->as_double(cfg.rope_theta));
        if (auto* v = get_val("partial_rotary_factor"))   cfg.partial_rotary_factor = static_cast<float>(v->as_double(1.0));
        if (auto* v = get_val("tie_word_embeddings"))     cfg.tie_word_embeddings = v->as_bool(cfg.tie_word_embeddings);

        // Model-family defaults
        const bool is_qwen2_fam = (cfg.model_type.starts_with("qwen2"));
        const bool is_qwen3_fam = (cfg.model_type.starts_with("qwen3"));
        const bool is_qwen35_fam = (cfg.model_type.starts_with("qwen3_5") ||
                                    cfg.model_type.starts_with("qwen3.5") ||
                                    cfg.model_type.starts_with("qwen3_6") ||
                                    cfg.model_type.starts_with("qwen3.6") ||
                                    cfg.model_type.starts_with("qwen3_8") ||
                                    cfg.model_type.starts_with("qwen3.8"));

        cfg.attention_bias         = is_qwen2_fam;
        cfg.qk_norm                = is_qwen3_fam;
        cfg.rms_norm_zero_centered = is_qwen35_fam;
        cfg.attn_output_gate       = is_qwen35_fam;

        if (auto* v = get_val("attention_bias"))         cfg.attention_bias = v->as_bool(cfg.attention_bias);
        if (auto* v = get_val("attn_output_gate"))       cfg.attn_output_gate = v->as_bool(cfg.attn_output_gate);
        if (auto* v = get_val("full_attention_interval")) cfg.full_attention_interval = v->as_size(1);

        // Rope scaling / M-RoPE
        if (auto* rs = get_val("rope_scaling"); rs && rs->is_object()) {
            if (auto* ms = rs->get("mrope_section"); ms && ms->is_array() && ms->as_array().size() == 3) {
                cfg.has_mrope = true;
                for (std::size_t i = 0; i < 3; ++i) cfg.mrope_section[i] = ms->as_array()[i].as_size();
            }
            if (auto* pr = rs->get("partial_rotary_factor")) {
                cfg.partial_rotary_factor = static_cast<float>(pr->as_double(cfg.partial_rotary_factor));
            }
        }
        if (auto* rp = get_val("rope_parameters"); rp && rp->is_object()) {
            if (auto* rt = rp->get("rope_theta")) cfg.rope_theta = static_cast<float>(rt->as_double(cfg.rope_theta));
            if (auto* pr = rp->get("partial_rotary_factor")) cfg.partial_rotary_factor = static_cast<float>(pr->as_double(cfg.partial_rotary_factor));
            if (auto* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->as_array().size() == 3) {
                cfg.has_mrope = true;
                for (std::size_t i = 0; i < 3; ++i) cfg.mrope_section[i] = ms->as_array()[i].as_size();
            }
        }

        // Layer types (Qwen3.5 / 3.6 / 3.8 hybrid Gated DeltaNet + Full Attention)
        if (auto* lt = get_val("layer_types"); lt && lt->is_array()) {
            cfg.layer_types.clear();
            for (const auto& item : lt->as_array()) {
                auto s = item.as_string_or("full_attention");
                cfg.layer_types.push_back(s == "linear_attention" ? LayerAttnType::LinearAttention
                                                                  : LayerAttnType::FullAttention);
            }
        }
        if (auto* v = get_val("linear_num_key_heads"))   cfg.linear_num_key_heads = v->as_size(cfg.linear_num_key_heads);
        if (auto* v = get_val("linear_num_value_heads")) cfg.linear_num_value_heads = v->as_size(cfg.linear_num_value_heads);
        if (auto* v = get_val("linear_key_head_dim"))    cfg.linear_key_head_dim = v->as_size(cfg.linear_key_head_dim);
        if (auto* v = get_val("linear_value_head_dim"))  cfg.linear_value_head_dim = v->as_size(cfg.linear_value_head_dim);
        if (auto* v = get_val("linear_conv_kernel_dim")) cfg.linear_conv_kernel_dim = v->as_size(cfg.linear_conv_kernel_dim);

        // MoE config
        if (auto* v = get_val("num_experts"))                     cfg.num_experts = v->as_size(0);
        if (auto* v = get_val("num_experts_per_tok"))             cfg.num_experts_per_tok = v->as_size(0);
        if (auto* v = get_val("moe_intermediate_size"))           cfg.moe_intermediate_size = v->as_size(cfg.intermediate_size);
        if (auto* v = get_val("shared_expert_intermediate_size")) cfg.shared_expert_intermediate_size = v->as_size(0);
        if (auto* v = get_val("norm_topk_prob"))                  cfg.norm_topk_prob = v->as_bool(true);

        // Vision config (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6)
        if (auto* vc = root.get("vision_config"); vc && vc->is_object()) {
            cfg.vision.enabled = true;
            if (auto* v = vc->get("depth"))               cfg.vision.depth = v->as_size(cfg.vision.depth);
            if (auto* v = vc->get("hidden_size"))         cfg.vision.hidden_size = v->as_size(cfg.vision.hidden_size);
            else if (auto* v = vc->get("embed_dim"))      cfg.vision.hidden_size = v->as_size(cfg.vision.hidden_size);
            if (auto* v = vc->get("intermediate_size"))   cfg.vision.intermediate_size = v->as_size(cfg.vision.intermediate_size);
            if (auto* v = vc->get("num_heads"))           cfg.vision.num_heads = v->as_size(cfg.vision.num_heads);
            if (auto* v = vc->get("out_hidden_size"))     cfg.vision.out_hidden_size = v->as_size(cfg.hidden_size);
            else                                          cfg.vision.out_hidden_size = cfg.hidden_size;
            if (auto* v = vc->get("in_chans"))            cfg.vision.in_channels = v->as_size(3);
            if (auto* v = vc->get("in_channels"))         cfg.vision.in_channels = v->as_size(3);
            if (auto* v = vc->get("patch_size"))          cfg.vision.patch_size = v->as_size(14);
            if (auto* v = vc->get("temporal_patch_size")) cfg.vision.temporal_patch_size = v->as_size(2);
            if (auto* v = vc->get("spatial_merge_size"))  cfg.vision.spatial_merge_size = v->as_size(2);
            cfg.vision.use_swiglu = (cfg.model_type != "qwen2_vl");
        }
        if (auto* v = root.get("image_token_id")) cfg.image_token_id = v->as_size(cfg.image_token_id);
        if (auto* v = root.get("video_token_id")) cfg.video_token_id = v->as_size(cfg.video_token_id);

        if (auto* v = get_val("eos_token_id")) {
            cfg.eos_token_ids.clear();
            if (v->is_array()) {
                for (const auto& e : v->as_array()) cfg.eos_token_ids.insert(e.as_size());
            } else if (v->is_number()) {
                cfg.eos_token_ids.insert(v->as_size());
            }
        }
        return cfg;
    }

    // Auto-extract ModelConfig directly from a single-file GGUF v2/v3 header (ZERO config.json needed!)
    static Result<ModelConfig> from_gguf(const GgufArchive& g) {
        ModelConfig cfg;
        std::string arch = g.get_str("general.architecture", "qwen2");
        if      (arch == "qwen2")    cfg.model_type = "qwen2";
        else if (arch == "qwen2moe") cfg.model_type = "qwen2_moe";
        else if (arch == "qwen2vl")  cfg.model_type = "qwen2_vl";
        else if (arch == "qwen3")    cfg.model_type = "qwen3";
        else if (arch == "qwen3moe") cfg.model_type = "qwen3_moe";
        else if (arch == "qwen3vl")  cfg.model_type = "qwen3_vl";
        else if (arch == "qwen35" || arch == "qwen3_5") cfg.model_type = "qwen3_5";
        else                         cfg.model_type = arch;

        const std::string p = arch + ".";
        cfg.hidden_size             = g.get_u64(p + "embedding_length", cfg.hidden_size);
        cfg.intermediate_size       = g.get_u64(p + "feed_forward_length", cfg.intermediate_size);
        cfg.num_hidden_layers       = g.get_u64(p + "block_count", cfg.num_hidden_layers);
        cfg.num_attention_heads     = g.get_u64(p + "attention.head_count", cfg.num_attention_heads);
        cfg.num_key_value_heads     = g.get_u64(p + "attention.head_count_kv", cfg.num_attention_heads);
        std::size_t def_hd          = cfg.hidden_size / std::max<std::size_t>(1, cfg.num_attention_heads);
        cfg.head_dim                = g.get_u64(p + "attention.key_length", def_hd);
        cfg.max_position_embeddings = g.get_u64(p + "context_length", cfg.max_position_embeddings);
        cfg.rms_norm_eps            = g.get_f32(p + "attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
        cfg.rope_theta              = g.get_f32(p + "rope.freq_base", cfg.rope_theta);

        cfg.num_experts                     = g.get_u64(p + "expert_count", 0);
        cfg.num_experts_per_tok             = g.get_u64(p + "expert_used_count", 0);
        cfg.moe_intermediate_size           = g.get_u64(p + "expert_feed_forward_length", cfg.intermediate_size);
        cfg.shared_expert_intermediate_size = g.get_u64(p + "expert_shared_feed_forward_length", 0);

        // Infer vocab_size & tied embeddings directly from GGUF tensor descriptors
        if (g.contains("token_embd.weight")) {
            auto tv = g.get("token_embd.weight");
            if (tv && tv->shape.size() == 2) {
                cfg.vocab_size = tv->shape[0];
                if (!g.has_u64(p + "embedding_length")) cfg.hidden_size = tv->shape[1];
            }
            cfg.tie_word_embeddings = !g.contains("output.weight");
        } else if (g.contains("model.embed_tokens.weight")) {
            auto tv = g.get("model.embed_tokens.weight");
            if (tv && tv->shape.size() == 2) {
                cfg.vocab_size = tv->shape[0];
                if (!g.has_u64(p + "embedding_length")) cfg.hidden_size = tv->shape[1];
            }
            cfg.tie_word_embeddings = !g.contains("lm_head.weight");
        } else {
            cfg.vocab_size = g.get_u64(p + "vocab_size", cfg.vocab_size);
        }

        cfg.attention_bias = g.contains("blk.0.attn_q.bias") || g.contains("model.layers.0.self_attn.q_proj.bias");
        cfg.qk_norm        = g.contains("blk.0.attn_q_norm.weight") || g.contains("model.layers.0.self_attn.q_norm.weight");

        if (g.has_u64("tokenizer.ggml.eos_token_id")) {
            cfg.eos_token_ids.insert(g.get_u64("tokenizer.ggml.eos_token_id"));
        }
        return cfg;
    }
};

} // namespace drex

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
    MlaAttention    = 2, // Multi-Head Latent Attention (DeepSeek-V2 / V3 / R1)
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

    // RoPE Scaling (Llama 3 / 3.1 / 3.2 / 3.3, Linear, YaRN, LongRoPE, Gemma 3 local)
    std::string        rope_scaling_type;
    float              rope_scaling_factor    = 1.0f;
    float              rope_low_freq_factor   = 1.0f;
    float              rope_high_freq_factor  = 4.0f;
    std::size_t        rope_orig_max_pos      = 8192;
    float              rope_local_base_freq   = 0.0f;
    std::size_t        rope_dim_override      = 0;      // Explicit GGUF rope.dimension_count (e.g. Phi-4 Mini 96 vs head_dim 128)
    bool               rope_interleaved       = false;  // GGUF LLAMA_ROPE_TYPE_NORM (llama, mistral, mixtral, deepseek2)
    std::vector<float> rope_short_factors;              // HF rope_scaling.short_factor / GGUF rope_factors_short.weight
    std::vector<float> rope_long_factors;               // HF rope_scaling.long_factor / GGUF rope_factors_long.weight

    // Gemma 2/3 & Mistral (Sliding Window Attention, Soft-Capping, GeGLU)
    std::size_t sliding_window         = 0;
    std::size_t sliding_window_pattern = 0; // Gemma 2 = 2, Gemma 3 = 6; 0 = all layers
    float       attn_logit_softcapping = 0.0f;
    float       final_logit_softcapping = 0.0f;
    float       query_pre_attn_scalar  = 0.0f;
    bool        scale_embeddings_sqrt_d = false;
    bool        use_geglu              = false;

    // DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA)
    std::size_t kv_lora_rank           = 0;
    std::size_t q_lora_rank            = 0;
    std::size_t qk_nope_head_dim       = 0;
    std::size_t qk_rope_head_dim       = 0;
    std::size_t v_head_dim             = 0;

    // Sparse Mixture-of-Experts (Qwen3-MoE, Mixtral, DeepSeek-V2/V3, Llama-4)
    std::size_t num_experts                     = 0; // 0 = dense MLP
    std::size_t num_experts_per_tok             = 0;
    std::size_t moe_intermediate_size           = 0;
    std::size_t shared_expert_intermediate_size = 0;
    std::size_t first_k_dense_replace           = 0;
    std::size_t n_shared_experts                = 0;
    float       routed_scaling_factor           = 1.0f;
    bool        moe_use_sigmoid_router          = false;
    std::size_t moe_layer_step                  = 1;
    bool        norm_topk_prob                  = true;

    // Vision Encoder (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6)
    VisionConfig vision;
    std::size_t image_token_id = 151655;
    std::size_t video_token_id = 151656;

    // Optional HuggingFace quantization_config (awq / gptq / mxfp4 / fp8)
    std::string quant_method;
    std::size_t quant_group_size = 128;

    std::unordered_set<std::size_t> eos_token_ids = {151645, 151643};

    std::size_t rotary_dim() const noexcept {
        if (rope_dim_override > 0 && rope_dim_override <= head_dim) {
            return (rope_dim_override / 2) * 2;
        }
        std::size_t rd = static_cast<std::size_t>(static_cast<float>(head_dim) * partial_rotary_factor);
        return (rd / 2) * 2;
    }

    LayerAttnType layer_type(std::size_t idx) const noexcept {
        if (is_mla()) return LayerAttnType::MlaAttention;
        if (idx < layer_types.size()) return layer_types[idx];
        if (full_attention_interval > 1) {
            return ((idx + 1) % full_attention_interval == 0)
                       ? LayerAttnType::FullAttention
                       : LayerAttnType::LinearAttention;
        }
        return LayerAttnType::FullAttention;
    }

    bool is_moe() const noexcept { return num_experts > 0 && num_experts_per_tok > 0; }
    bool is_mla() const noexcept { return kv_lora_rank > 0 && qk_nope_head_dim > 0; }

    bool is_layer_moe(std::size_t idx) const noexcept {
        if (!is_moe() || idx < first_k_dense_replace) return false;
        if (moe_layer_step > 1) return ((idx + 1) % moe_layer_step == 0);
        return true;
    }

    std::size_t layer_sliding_window(std::size_t idx) const noexcept {
        if (sliding_window == 0) return 0;
        if (sliding_window_pattern == 2) {
            return (idx % 2 == 0) ? sliding_window : 0;
        }
        if (sliding_window_pattern > 2) {
            return ((idx + 1) % sliding_window_pattern != 0) ? sliding_window : 0;
        }
        return sliding_window;
    }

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

        // Model-family defaults
        const bool is_qwen2_fam = (cfg.model_type.starts_with("qwen2"));
        const bool is_qwen3_fam = (cfg.model_type.starts_with("qwen3"));
        const bool is_qwen35_fam = (cfg.model_type.starts_with("qwen3_5") ||
                                    cfg.model_type.starts_with("qwen3.5") ||
                                    cfg.model_type.starts_with("qwen3_6") ||
                                    cfg.model_type.starts_with("qwen3.6") ||
                                    cfg.model_type.starts_with("qwen3_8") ||
                                    cfg.model_type.starts_with("qwen3.8"));
        const bool is_gemma_fam = (cfg.model_type == "gemma" ||
                                   cfg.model_type == "gemma2" ||
                                   cfg.model_type == "gemma3" ||
                                   cfg.model_type == "gemma3_text");
        const bool is_gemma3    = (cfg.model_type == "gemma3" || cfg.model_type == "gemma3_text");
        const bool is_llama4    = (cfg.model_type == "llama4" || cfg.model_type == "llama4_text");

        cfg.attention_bias         = is_qwen2_fam;
        cfg.qk_norm                = is_qwen3_fam || is_gemma3 || is_llama4;
        cfg.rms_norm_zero_centered = is_qwen35_fam || is_gemma_fam;
        cfg.attn_output_gate       = is_qwen35_fam;
        cfg.scale_embeddings_sqrt_d = is_gemma_fam;
        cfg.use_geglu              = is_gemma_fam;
        if (cfg.model_type == "gemma2") cfg.sliding_window_pattern = 2;
        else if (is_gemma3)             cfg.sliding_window_pattern = 6;
        if (is_gemma_fam || cfg.model_type == "llama" || cfg.model_type == "llama3" ||
            is_llama4 || cfg.model_type == "mistral" || cfg.model_type == "mixtral" ||
            cfg.model_type == "phi3" || cfg.model_type == "phi4" ||
            cfg.model_type == "deepseek_v2" || cfg.model_type == "deepseek_v3") {
            cfg.tie_word_embeddings = is_gemma_fam ? true : false;
        }
        if (auto* v = get_val("tie_word_embeddings")) cfg.tie_word_embeddings = v->as_bool(cfg.tie_word_embeddings);

        if (auto* v = get_val("attention_bias"))          cfg.attention_bias = v->as_bool(cfg.attention_bias);
        if (auto* v = get_val("attn_output_gate"))        cfg.attn_output_gate = v->as_bool(cfg.attn_output_gate);
        if (auto* v = get_val("full_attention_interval")) cfg.full_attention_interval = v->as_size(1);
        if (auto* v = get_val("sliding_window"))          cfg.sliding_window = v->as_size(0);
        if (auto* v = get_val("sliding_window_pattern"))  cfg.sliding_window_pattern = v->as_size(cfg.sliding_window_pattern);
        if (auto* v = get_val("attn_logit_softcapping"))  cfg.attn_logit_softcapping = static_cast<float>(v->as_double(0.0));
        if (auto* v = get_val("final_logit_softcapping")) cfg.final_logit_softcapping = static_cast<float>(v->as_double(0.0));
        if (auto* v = get_val("query_pre_attn_scalar"))   cfg.query_pre_attn_scalar = static_cast<float>(v->as_double(0.0));
        if (auto* v = get_val("rope_local_base_freq"))    cfg.rope_local_base_freq = static_cast<float>(v->as_double(0.0));

        auto check_act = [&](const json::Value* av) {
            if (av && av->is_string()) {
                const auto& s = av->as_string();
                if (s == "gelu_pytorch_tanh" || s == "gelu" || s == "gelu_new") cfg.use_geglu = true;
            }
        };
        check_act(get_val("hidden_act"));
        check_act(get_val("hidden_activation"));

        // Rope scaling / M-RoPE / Llama-3 / YaRN / Linear
        if (auto* rs = get_val("rope_scaling"); rs && rs->is_object()) {
            if (auto* rt = rs->get("rope_type"); rt && rt->is_string()) cfg.rope_scaling_type = rt->as_string();
            else if (auto* tp = rs->get("type"); tp && tp->is_string())  cfg.rope_scaling_type = tp->as_string();
            if (auto* rf = rs->get("factor"))           cfg.rope_scaling_factor = static_cast<float>(rf->as_double(1.0));
            if (auto* lf = rs->get("low_freq_factor"))  cfg.rope_low_freq_factor = static_cast<float>(lf->as_double(1.0));
            if (auto* hf = rs->get("high_freq_factor")) cfg.rope_high_freq_factor = static_cast<float>(hf->as_double(4.0));
            if (auto* om = rs->get("original_max_position_embeddings")) cfg.rope_orig_max_pos = om->as_size(8192);
            if (auto* ms = rs->get("mrope_section"); ms && ms->is_array() && ms->as_array().size() == 3) {
                cfg.has_mrope = true;
                for (std::size_t i = 0; i < 3; ++i) cfg.mrope_section[i] = ms->as_array()[i].as_size();
            }
            if (auto* pr = rs->get("partial_rotary_factor")) {
                cfg.partial_rotary_factor = static_cast<float>(pr->as_double(cfg.partial_rotary_factor));
            }
            auto read_factor_arr = [](const json::Value* v, std::vector<float>& out) {
                if (!v || !v->is_array()) return;
                out.clear();
                for (const auto& item : v->as_array()) {
                    out.push_back(static_cast<float>(item.as_double(1.0)));
                }
            };
            read_factor_arr(rs->get("short_factor"), cfg.rope_short_factors);
            read_factor_arr(rs->get("long_factor"), cfg.rope_long_factors);
        }
        if (auto* rp = get_val("rope_parameters"); rp && rp->is_object()) {
            if (auto* rt = rp->get("rope_theta")) cfg.rope_theta = static_cast<float>(rt->as_double(cfg.rope_theta));
            if (auto* rty = rp->get("rope_type"); rty && rty->is_string()) cfg.rope_scaling_type = rty->as_string();
            if (auto* rf = rp->get("factor"))           cfg.rope_scaling_factor = static_cast<float>(rf->as_double(cfg.rope_scaling_factor));
            if (auto* lf = rp->get("low_freq_factor"))  cfg.rope_low_freq_factor = static_cast<float>(lf->as_double(cfg.rope_low_freq_factor));
            if (auto* hf = rp->get("high_freq_factor")) cfg.rope_high_freq_factor = static_cast<float>(hf->as_double(cfg.rope_high_freq_factor));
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

        // DeepSeek-V2 / V3 / R1 MLA config
        if (auto* v = get_val("kv_lora_rank"))     cfg.kv_lora_rank = v->as_size(0);
        if (auto* v = get_val("q_lora_rank"))      cfg.q_lora_rank = v->as_size(0);
        if (auto* v = get_val("qk_nope_head_dim")) cfg.qk_nope_head_dim = v->as_size(0);
        if (auto* v = get_val("qk_rope_head_dim")) cfg.qk_rope_head_dim = v->as_size(0);
        if (auto* v = get_val("v_head_dim"))       cfg.v_head_dim = v->as_size(0);

        // MoE config (Qwen, Mixtral, DeepSeek, Llama-4)
        if (auto* v = get_val("num_experts"))           cfg.num_experts = v->as_size(0);
        else if (auto* v2 = get_val("num_local_experts")) cfg.num_experts = v2->as_size(0);
        else if (auto* v3 = get_val("n_routed_experts"))  cfg.num_experts = v3->as_size(0);
        if (auto* v = get_val("num_experts_per_tok"))             cfg.num_experts_per_tok = v->as_size(0);
        if (auto* v = get_val("moe_intermediate_size"))           cfg.moe_intermediate_size = v->as_size(cfg.intermediate_size);
        if (auto* v = get_val("shared_expert_intermediate_size")) cfg.shared_expert_intermediate_size = v->as_size(0);
        if (auto* v = get_val("first_k_dense_replace"))           cfg.first_k_dense_replace = v->as_size(0);
        if (auto* v = get_val("n_shared_experts"))                cfg.n_shared_experts = v->as_size(0);
        if (auto* v = get_val("routed_scaling_factor"))           cfg.routed_scaling_factor = static_cast<float>(v->as_double(1.0));
        if (auto* v = get_val("scoring_func"); v && v->is_string()) {
            cfg.moe_use_sigmoid_router = (v->as_string() == "sigmoid");
        }
        if (auto* v = get_val("interleave_moe_layer_step"))       cfg.moe_layer_step = std::max<std::size_t>(1, v->as_size(1));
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

        if (auto* qc = root.get("quantization_config"); qc && qc->is_object()) {
            if (auto* m = qc->get("quant_method"); m && m->is_string()) {
                cfg.quant_method = m->as_string();
                for (char& ch : cfg.quant_method) {
                    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                }
            }
            if (auto* gs = qc->get("group_size")) {
                cfg.quant_group_size = gs->as_size(128);
            } else if (auto* bs = qc->get("block_size")) {
                cfg.quant_group_size = bs->as_size(32);
            }
        }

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
        else if (arch == "deepseek2") cfg.model_type = "deepseek_v2";
        else                         cfg.model_type = arch;

        const bool is_gemma_arch = (cfg.model_type == "gemma" || cfg.model_type == "gemma2" || cfg.model_type == "gemma3");
        if (is_gemma_arch) {
            cfg.rms_norm_zero_centered  = true;
            cfg.scale_embeddings_sqrt_d = true;
            cfg.use_geglu               = true;
            if (cfg.model_type == "gemma2") cfg.sliding_window_pattern = 2;
            if (cfg.model_type == "gemma3") {
                cfg.sliding_window_pattern = 6;
                cfg.qk_norm = true;
            }
        }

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
        cfg.rope_local_base_freq    = g.get_f32(p + "rope.freq_base_swa", 0.0f);
        cfg.rope_dim_override       = g.get_u64(p + "rope.dimension_count", 0);
        if (g.has_str(p + "rope.scaling.type")) {
            cfg.rope_scaling_type = g.get_str(p + "rope.scaling.type");
        }
        if (g.has_f32(p + "rope.scaling.factor")) {
            cfg.rope_scaling_factor = g.get_f32(p + "rope.scaling.factor", 1.0f);
        }
        if (g.has_u64(p + "rope.scaling.original_context_length")) {
            cfg.rope_orig_max_pos = g.get_u64(p + "rope.scaling.original_context_length", cfg.rope_orig_max_pos);
        }
        // llama.cpp permutes Q/K weights to interleaved (2i, 2i+1) for LLAMA_ROPE_TYPE_NORM architectures;
        // qwen*, gemma*, phi3/phi4 keep NeoX half-split (i, i + half).
        cfg.rope_interleaved = (arch == "llama" || arch == "mistral" || arch == "mixtral" || arch == "deepseek2");

        cfg.sliding_window          = g.get_u64(p + "attention.sliding_window", cfg.sliding_window);
        cfg.attn_logit_softcapping  = g.get_f32(p + "attn_logit_softcapping", 0.0f);
        cfg.final_logit_softcapping = g.get_f32(p + "final_logit_softcapping", 0.0f);

        cfg.kv_lora_rank            = g.get_u64(p + "attention.kv_lora_rank", 0);
        cfg.q_lora_rank             = g.get_u64(p + "attention.q_lora_rank", 0);
        if (cfg.kv_lora_rank > 0) {
            std::size_t kl = g.get_u64(p + "attention.key_length", 192);
            std::size_t vl = g.get_u64(p + "attention.value_length", 128);
            cfg.qk_rope_head_dim = g.get_u64(p + "rope.dimension_count", 64);
            cfg.qk_nope_head_dim = (kl > cfg.qk_rope_head_dim) ? (kl - cfg.qk_rope_head_dim) : 128;
            cfg.v_head_dim       = vl;
            cfg.head_dim         = kl;
        }

        cfg.num_experts                     = g.get_u64(p + "expert_count", 0);
        cfg.num_experts_per_tok             = g.get_u64(p + "expert_used_count", 0);
        cfg.moe_intermediate_size           = g.get_u64(p + "expert_feed_forward_length", cfg.intermediate_size);
        cfg.shared_expert_intermediate_size = g.get_u64(p + "expert_shared_feed_forward_length", 0);
        cfg.first_k_dense_replace           = g.get_u64(p + "leading_dense_block_count", 0);
        cfg.n_shared_experts                = g.get_u64(p + "expert_shared_count", 0);
        cfg.routed_scaling_factor           = g.get_f32(p + "expert_weights_scale", 1.0f);
        if (g.has_u64(p + "expert_gating_func")) {
            cfg.moe_use_sigmoid_router = (g.get_u64(p + "expert_gating_func", 1) == 2);
        }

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
            cfg.eos_token_ids.clear();
            cfg.eos_token_ids.insert(g.get_u64("tokenizer.ggml.eos_token_id"));
        }
        if (g.has_str_array("tokenizer.ggml.tokens") && g.has_i32_array("tokenizer.ggml.token_type")) {
            const auto& toks  = g.get_str_array("tokenizer.ggml.tokens");
            const auto& types = g.get_i32_array("tokenizer.ggml.token_type");
            if (toks.size() == types.size()) {
                for (std::size_t tid = 0; tid < toks.size(); ++tid) {
                    if (types[tid] != 3) continue; // GGUF CONTROL token
                    const auto& s = toks[tid];
                    if (s == "<|eot_id|>" || s == "<|end|>" || s == "<|im_end|>" ||
                        s == "<|end_of_text|>" || s == "<|endoftext|>" || s == "<end_of_turn>" ||
                        s == "</s>") {
                        cfg.eos_token_ids.insert(tid);
                    }
                }
            }
        }
        return cfg;
    }
};

} // namespace drex

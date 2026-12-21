// Synthetic end-to-end checks of every model family: prefill/decode KV consistency, MoE, DeltaNet, VL, Qwen-Image, offload parity.
// Each case is self-contained and deterministic (fixed seeds); see tests/README.md.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"

#include "drex/common/parallel.hpp"
#include "drex/execution/c_api.h"
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/dispatcher.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/models/decoder.hpp"
#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/mla_attention.hpp"
#include "drex/models/layers/moe_ffn.hpp"
#include "drex/models/layers/vae_qwen_image.hpp"
#include "drex/models/model_base.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/planner/planner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace drex;
using namespace drex::hal;
using namespace drex_test;

DREX_TEST(qwen25_safetensors_mmap_prefill_decode_consistency, "models") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_qwen2";
    std::filesystem::create_directories(tmp_dir);

    // Mini Qwen2.5 architecture (same exact layer structure, GQA 4/2, QKV bias, tied embeddings!)
    ModelConfig cfg;
    cfg.model_type = "qwen2";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = true;

    auto rand_vec = [&](std::size_t n, float scale = 0.05f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    tensors.emplace_back("model.embed_tokens.weight", "BF16",
                         std::vector<std::size_t>{cfg.vocab_size, cfg.hidden_size},
                         to_bf16_bytes(rand_vec(cfg.vocab_size * cfg.hidden_size)));
    tensors.emplace_back("model.norm.weight", "BF16",
                         std::vector<std::size_t>{cfg.hidden_size},
                         to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));

    const std::size_t qd = cfg.num_attention_heads * cfg.head_dim;
    const std::size_t kvd = cfg.num_key_value_heads * cfg.head_dim;
    for (std::size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        tensors.emplace_back(p + "input_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
        tensors.emplace_back(p + "post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
        tensors.emplace_back(p + "self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{qd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(qd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, qd},
                             to_bf16_bytes(rand_vec(cfg.hidden_size * qd)));
        tensors.emplace_back(p + "self_attn.q_proj.bias", "BF16", std::vector<std::size_t>{qd},
                             to_bf16_bytes(rand_vec(qd, 0.01f)));
        tensors.emplace_back(p + "self_attn.k_proj.bias", "BF16", std::vector<std::size_t>{kvd},
                             to_bf16_bytes(rand_vec(kvd, 0.01f)));
        tensors.emplace_back(p + "self_attn.v_proj.bias", "BF16", std::vector<std::size_t>{kvd},
                             to_bf16_bytes(rand_vec(kvd, 0.01f)));
        tensors.emplace_back(p + "mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.up_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.down_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, cfg.intermediate_size},
                             to_bf16_bytes(rand_vec(cfg.hidden_size * cfg.intermediate_size)));
    }

    auto st_path = tmp_dir / "model.safetensors";
    write_safetensors(st_path, tensors);

    // Verify zero-copy pointer identity in SafetensorsArchive
    {
        auto arch = SafetensorsArchive::open(st_path);
        CHECK(arch.has_value(), "SafetensorsArchive::open failed");
        auto raw_tv = arch->get("model.embed_tokens.weight");
        auto view2d = arch->get_bf16_2d("model.embed_tokens.weight");
        CHECK(raw_tv.has_value() && view2d.has_value(), "get_bf16_2d failed");
        CHECK(reinterpret_cast<const void*>(view2d->data_handle()) == reinterpret_cast<const void*>(raw_tv->ptr),
              "ZERO-COPY VIOLATION: bf16 2D view does not alias mmap memory directly!");
    }

    // Write config.json & HardwareProfile JSON round-trip
    auto prof_path = tmp_dir / "drex_hw_profile.json";
    CHECK(hw.save_json(prof_path).has_value(), "save_json failed");

    RuntimeOptions opts;
    opts.hw_profile_path = prof_path;
    opts.max_seq_len = 64;
    double max_diff = 0.0;
    {
        DrexRuntime rt(opts);
        CHECK(rt.load_model(cfg, st_path).has_value(), "DrexRuntime::load_model failed");

        // Consistency test: prefill([t0, t1, t2]) logits == prefill([t0, t1]) then decode_next(t2) logits!
        std::vector<std::size_t> seq3 = {3, 11, 27};
        auto logits_full = rt.forward_logits(seq3);
        CHECK(logits_full.has_value(), "forward_logits full failed");

        rt.reset();
        std::vector<std::size_t> seq2 = {3, 11};
        CHECK(rt.prefill(seq2).has_value(), "prefill seq2 failed");
        std::vector<std::size_t> seq1 = {27};
        auto logits_inc = rt.forward_logits(seq1);
        CHECK(logits_inc.has_value(), "forward_logits incremental failed");

        for (std::size_t i = 0; i < cfg.vocab_size; ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::abs((*logits_full)[i] - (*logits_inc)[i])));
        }
        CHECK(max_diff < 5e-3, "KV-cache incremental decode diverged from full prefill: " + std::to_string(max_diff));

        // Full generate loop
        GenerationStats stats;
        auto gen = rt.generate(seq3, 5, SamplingParams{}, nullptr, &stats);
        CHECK(gen.has_value() && gen->size() == 5, "generate() failed");
    }
    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 6. Zero-copy Mmap + Qwen2.5 E2E Prefill/Decode KV-Cache Consistency (max_diff=" << max_diff << ")\n";
}

DREX_TEST(qwen3_moe_qk_norm_packed_experts, "models,moe") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_qwen3_moe";
    std::filesystem::create_directories(tmp_dir);

    ModelConfig cfg;
    cfg.model_type = "qwen3_moe";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 64;
    cfg.moe_intermediate_size = 32;
    cfg.shared_expert_intermediate_size = 32;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 128;
    cfg.qk_norm = true;
    cfg.attention_bias = false;

    auto rand_vec = [&](std::size_t n, float scale = 0.05f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    tensors.emplace_back("model.embed_tokens.weight", "BF16",
                         std::vector<std::size_t>{cfg.vocab_size, cfg.hidden_size},
                         to_bf16_bytes(rand_vec(cfg.vocab_size * cfg.hidden_size)));
    tensors.emplace_back("model.norm.weight", "BF16",
                         std::vector<std::size_t>{cfg.hidden_size},
                         to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));

    const std::size_t qd = cfg.num_attention_heads * cfg.head_dim;
    const std::size_t kvd = cfg.num_key_value_heads * cfg.head_dim;
    for (std::size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        tensors.emplace_back(p + "input_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
        tensors.emplace_back(p + "post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
        tensors.emplace_back(p + "self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{qd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(qd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
        tensors.emplace_back(p + "self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, qd},
                             to_bf16_bytes(rand_vec(cfg.hidden_size * qd)));
        tensors.emplace_back(p + "self_attn.q_norm.weight", "BF16", std::vector<std::size_t>{cfg.head_dim},
                             to_bf16_bytes(std::vector<float>(cfg.head_dim, 1.0f)));
        tensors.emplace_back(p + "self_attn.k_norm.weight", "BF16", std::vector<std::size_t>{cfg.head_dim},
                             to_bf16_bytes(std::vector<float>(cfg.head_dim, 1.0f)));
        tensors.emplace_back(p + "mlp.gate.weight", "BF16", std::vector<std::size_t>{cfg.num_experts, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.num_experts * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.experts.gate_up_proj", "BF16",
                             std::vector<std::size_t>{cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.num_experts * 2 * cfg.moe_intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.experts.down_proj", "BF16",
                             std::vector<std::size_t>{cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size},
                             to_bf16_bytes(rand_vec(cfg.num_experts * cfg.hidden_size * cfg.moe_intermediate_size)));
        tensors.emplace_back(p + "mlp.shared_expert.gate_proj.weight", "BF16",
                             std::vector<std::size_t>{cfg.shared_expert_intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.shared_expert_intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.shared_expert.up_proj.weight", "BF16",
                             std::vector<std::size_t>{cfg.shared_expert_intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.shared_expert_intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.shared_expert.down_proj.weight", "BF16",
                             std::vector<std::size_t>{cfg.hidden_size, cfg.shared_expert_intermediate_size},
                             to_bf16_bytes(rand_vec(cfg.hidden_size * cfg.shared_expert_intermediate_size)));
    }

    auto st_path = tmp_dir / "model.safetensors";
    write_safetensors(st_path, tensors);

    double max_diff = 0.0;
    {
        DrexRuntime rt(RuntimeOptions{"", 64, true});
        CHECK(rt.load_model(cfg, st_path).has_value(), "Qwen3-MoE load_model failed");

        std::vector<std::size_t> seq3 = {1, 5, 19};
        auto lf = rt.forward_logits(seq3);
        CHECK(lf.has_value(), "Qwen3-MoE forward_logits failed");
        rt.reset();
        CHECK(rt.prefill(std::vector<std::size_t>{1, 5}).has_value(), "Qwen3-MoE prefill failed");
        auto li = rt.forward_logits(std::vector<std::size_t>{19});
        CHECK(li.has_value(), "Qwen3-MoE incremental failed");

        for (std::size_t i = 0; i < cfg.vocab_size; ++i)
            max_diff = std::max(max_diff, static_cast<double>(std::abs((*lf)[i] - (*li)[i])));
        CHECK(max_diff < 5e-3, "Qwen3-MoE prefill/decode mismatch: " + std::to_string(max_diff));
    }
    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 7. Qwen3-MoE (QK-Norm + Packed 3D Experts + Shared Expert, max_diff=" << max_diff << ")\n";
}

DREX_TEST(qwen35_hybrid_gated_deltanet, "models,deltanet") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_qwen3_5";
    std::filesystem::create_directories(tmp_dir);

    ModelConfig cfg;
    cfg.model_type = "qwen3_5";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 96;
    cfg.num_hidden_layers = 4; // 3 linear_attention + 1 full_attention (exact 3:1 ratio!)
    cfg.full_attention_interval = 4;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.partial_rotary_factor = 0.5f;
    cfg.rms_norm_zero_centered = true;
    cfg.attn_output_gate = true;
    cfg.qk_norm = true;
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = 4;
    cfg.linear_key_head_dim = 16;
    cfg.linear_value_head_dim = 16;
    cfg.linear_conv_kernel_dim = 4;

    auto rand_vec = [&](std::size_t n, float scale = 0.05f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    tensors.emplace_back("model.embed_tokens.weight", "BF16",
                         std::vector<std::size_t>{cfg.vocab_size, cfg.hidden_size},
                         to_bf16_bytes(rand_vec(cfg.vocab_size * cfg.hidden_size)));
    tensors.emplace_back("model.norm.weight", "BF16",
                         std::vector<std::size_t>{cfg.hidden_size},
                         to_bf16_bytes(std::vector<float>(cfg.hidden_size, 0.0f))); // zero-centered!

    const std::size_t qd = cfg.num_attention_heads * cfg.head_dim;
    const std::size_t kvd = cfg.num_key_value_heads * cfg.head_dim;
    const std::size_t lkd = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    const std::size_t lvd = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const std::size_t lcd = 2 * lkd + lvd;

    for (std::size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        tensors.emplace_back(p + "input_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 0.0f)));
        tensors.emplace_back(p + "post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                             to_bf16_bytes(std::vector<float>(cfg.hidden_size, 0.0f)));

        if (cfg.layer_type(l) == LayerAttnType::LinearAttention) {
            std::string ap = p + "linear_attn.";
            tensors.emplace_back(ap + "in_proj_qkv.weight", "BF16", std::vector<std::size_t>{lcd, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(lcd * cfg.hidden_size)));
            tensors.emplace_back(ap + "in_proj_z.weight", "BF16", std::vector<std::size_t>{lvd, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(lvd * cfg.hidden_size)));
            tensors.emplace_back(ap + "in_proj_a.weight", "BF16", std::vector<std::size_t>{cfg.linear_num_value_heads, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(cfg.linear_num_value_heads * cfg.hidden_size)));
            tensors.emplace_back(ap + "in_proj_b.weight", "BF16", std::vector<std::size_t>{cfg.linear_num_value_heads, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(cfg.linear_num_value_heads * cfg.hidden_size)));
            tensors.emplace_back(ap + "conv1d.weight", "BF16", std::vector<std::size_t>{lcd, 1, cfg.linear_conv_kernel_dim},
                                 to_bf16_bytes(rand_vec(lcd * cfg.linear_conv_kernel_dim)));
            tensors.emplace_back(ap + "A_log", "BF16", std::vector<std::size_t>{cfg.linear_num_value_heads},
                                 to_bf16_bytes(std::vector<float>(cfg.linear_num_value_heads, -1.0f)));
            tensors.emplace_back(ap + "dt_bias", "BF16", std::vector<std::size_t>{cfg.linear_num_value_heads},
                                 to_bf16_bytes(std::vector<float>(cfg.linear_num_value_heads, 0.1f)));
            tensors.emplace_back(ap + "norm.weight", "BF16", std::vector<std::size_t>{cfg.linear_value_head_dim},
                                 to_bf16_bytes(std::vector<float>(cfg.linear_value_head_dim, 1.0f)));
            tensors.emplace_back(ap + "out_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, lvd},
                                 to_bf16_bytes(rand_vec(cfg.hidden_size * lvd)));
        } else {
            // Gated Full Attention: q_proj has 2 * qd rows!
            tensors.emplace_back(p + "self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{2 * qd, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(2 * qd * cfg.hidden_size)));
            tensors.emplace_back(p + "self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
            tensors.emplace_back(p + "self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size},
                                 to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
            tensors.emplace_back(p + "self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, qd},
                                 to_bf16_bytes(rand_vec(cfg.hidden_size * qd)));
            tensors.emplace_back(p + "self_attn.q_norm.weight", "BF16", std::vector<std::size_t>{cfg.head_dim},
                                 to_bf16_bytes(std::vector<float>(cfg.head_dim, 0.0f)));
            tensors.emplace_back(p + "self_attn.k_norm.weight", "BF16", std::vector<std::size_t>{cfg.head_dim},
                                 to_bf16_bytes(std::vector<float>(cfg.head_dim, 0.0f)));
        }

        tensors.emplace_back(p + "mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.up_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size},
                             to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
        tensors.emplace_back(p + "mlp.down_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, cfg.intermediate_size},
                             to_bf16_bytes(rand_vec(cfg.hidden_size * cfg.intermediate_size)));
    }

    auto st_path = tmp_dir / "model.safetensors";
    write_safetensors(st_path, tensors);

    double max_diff = 0.0;
    {
        DrexRuntime rt(RuntimeOptions{"", 64, true});
        CHECK(rt.load_model(cfg, st_path).has_value(), "Qwen3.5 load_model failed");

        std::vector<std::size_t> seq3 = {2, 9, 31};
        auto lf = rt.forward_logits(seq3);
        CHECK(lf.has_value(), "Qwen3.5 forward_logits failed");
        rt.reset();
        CHECK(rt.prefill(std::vector<std::size_t>{2, 9}).has_value(), "Qwen3.5 prefill failed");
        auto li = rt.forward_logits(std::vector<std::size_t>{31});
        CHECK(li.has_value(), "Qwen3.5 incremental failed");

        for (std::size_t i = 0; i < cfg.vocab_size; ++i)
            max_diff = std::max(max_diff, static_cast<double>(std::abs((*lf)[i] - (*li)[i])));
        CHECK(max_diff < 5e-3, "Qwen3.5/3.6 DeltaNet+FullAttn recurrent consistency failed: " + std::to_string(max_diff));
    }
    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 8. Qwen3.5 / 3.6 / 3.8 Hybrid (3:1 Gated DeltaNet + Gated Full Attn, max_diff=" << max_diff << ")\n";
}

DREX_TEST(qwen2_vl_vision_mrope, "models,vision") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_qwen2_5_vl";
    std::filesystem::create_directories(tmp_dir);

    ModelConfig cfg;
    cfg.model_type = "qwen2_5_vl";
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 96;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.has_mrope = true;
    cfg.mrope_section = {2, 3, 3};
    cfg.image_token_id = 60;
    cfg.vision.enabled = true;
    cfg.vision.depth = 1;
    cfg.vision.hidden_size = 32;
    cfg.vision.intermediate_size = 64;
    cfg.vision.num_heads = 4;
    cfg.vision.out_hidden_size = cfg.hidden_size;
    cfg.vision.in_channels = 3;
    cfg.vision.patch_size = 2;
    cfg.vision.temporal_patch_size = 2;
    cfg.vision.spatial_merge_size = 2;
    cfg.vision.use_swiglu = true;

    auto rand_vec = [&](std::size_t n, float scale = 0.05f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    // Vision tensors
    const std::size_t VD = cfg.vision.hidden_size;
    const std::size_t VI = cfg.vision.intermediate_size;
    const std::size_t PV = cfg.vision.patch_volume();
    const std::size_t MD = VD * cfg.vision.spatial_merge_size * cfg.vision.spatial_merge_size;
    tensors.emplace_back("visual.patch_embed.proj.weight", "BF16",
                         std::vector<std::size_t>{VD, 3, 2, 2, 2}, to_bf16_bytes(rand_vec(VD * PV)));
    tensors.emplace_back("visual.blocks.0.norm1.weight", "BF16", std::vector<std::size_t>{VD}, to_bf16_bytes(std::vector<float>(VD, 1.0f)));
    tensors.emplace_back("visual.blocks.0.norm2.weight", "BF16", std::vector<std::size_t>{VD}, to_bf16_bytes(std::vector<float>(VD, 1.0f)));
    tensors.emplace_back("visual.blocks.0.attn.qkv.weight", "BF16", std::vector<std::size_t>{3 * VD, VD}, to_bf16_bytes(rand_vec(3 * VD * VD)));
    tensors.emplace_back("visual.blocks.0.attn.proj.weight", "BF16", std::vector<std::size_t>{VD, VD}, to_bf16_bytes(rand_vec(VD * VD)));
    tensors.emplace_back("visual.blocks.0.mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{VI, VD}, to_bf16_bytes(rand_vec(VI * VD)));
    tensors.emplace_back("visual.blocks.0.mlp.up_proj.weight", "BF16", std::vector<std::size_t>{VI, VD}, to_bf16_bytes(rand_vec(VI * VD)));
    tensors.emplace_back("visual.blocks.0.mlp.down_proj.weight", "BF16", std::vector<std::size_t>{VD, VI}, to_bf16_bytes(rand_vec(VD * VI)));
    tensors.emplace_back("visual.merger.ln_q.weight", "BF16", std::vector<std::size_t>{VD}, to_bf16_bytes(std::vector<float>(VD, 1.0f)));
    tensors.emplace_back("visual.merger.mlp.0.weight", "BF16", std::vector<std::size_t>{MD, MD}, to_bf16_bytes(rand_vec(MD * MD)));
    tensors.emplace_back("visual.merger.mlp.2.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, MD}, to_bf16_bytes(rand_vec(cfg.hidden_size * MD)));

    // Text tensors
    tensors.emplace_back("model.embed_tokens.weight", "BF16", std::vector<std::size_t>{cfg.vocab_size, cfg.hidden_size},
                         to_bf16_bytes(rand_vec(cfg.vocab_size * cfg.hidden_size)));
    tensors.emplace_back("model.norm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size},
                         to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
    const std::size_t qd = cfg.num_attention_heads * cfg.head_dim;
    const std::size_t kvd = cfg.num_key_value_heads * cfg.head_dim;
    tensors.emplace_back("model.layers.0.input_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size}, to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
    tensors.emplace_back("model.layers.0.post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size}, to_bf16_bytes(std::vector<float>(cfg.hidden_size, 1.0f)));
    tensors.emplace_back("model.layers.0.self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{qd, cfg.hidden_size}, to_bf16_bytes(rand_vec(qd * cfg.hidden_size)));
    tensors.emplace_back("model.layers.0.self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size}, to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
    tensors.emplace_back("model.layers.0.self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size}, to_bf16_bytes(rand_vec(kvd * cfg.hidden_size)));
    tensors.emplace_back("model.layers.0.self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, qd}, to_bf16_bytes(rand_vec(cfg.hidden_size * qd)));
    tensors.emplace_back("model.layers.0.mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size}, to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
    tensors.emplace_back("model.layers.0.mlp.up_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size}, to_bf16_bytes(rand_vec(cfg.intermediate_size * cfg.hidden_size)));
    tensors.emplace_back("model.layers.0.mlp.down_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, cfg.intermediate_size}, to_bf16_bytes(rand_vec(cfg.hidden_size * cfg.intermediate_size)));

    auto st_path = tmp_dir / "model.safetensors";
    write_safetensors(st_path, tensors);

    {
        DrexRuntime rt(RuntimeOptions{"", 64, true});
        CHECK(rt.load_model(cfg, st_path).has_value(), "Qwen2.5-VL load_model failed");

        // 1 image frame of grid (T=1, H=4, W=4) = 16 patches -> merged 2x2 into 4 visual tokens!
        aligned_vector<bf16> patches(16 * PV);
        for (auto& x : patches) x = bf16::from_float(dist(rng) * 0.2f);
        std::vector<std::size_t> prompt = {1, 60, 60, 60, 60, 7};
        auto tok0 = rt.prefill_multimodal(prompt, mdspan2d<const bf16>(patches.data(), 16, PV), {1, 4, 4});
        CHECK(tok0.has_value() && *tok0 < cfg.vocab_size, "Qwen2.5-VL prefill_multimodal failed");
        auto tok1 = rt.decode_next(*tok0);
        CHECK(tok1.has_value() && *tok1 < cfg.vocab_size, "Qwen2.5-VL decode_next failed");
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 9. Qwen2-VL / Qwen2.5-VL Multimodal (ViT + 2D RoPE + Patch Merger + 3D M-RoPE)\n";
}

DREX_TEST(qwen_image_t2i_i2i_omniedit_pipeline, "models,image") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_qwen_image_21";
    std::filesystem::create_directories(tmp_dir / "transformer");
    std::filesystem::create_directories(tmp_dir / "vae");
    std::filesystem::create_directories(tmp_dir / "text_encoder");

    auto rand_vec = [&](std::size_t n, float scale = 0.05f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    // A) Mini QwenImage21Transformer2DModel (2 layers, in_ch=16 = 4 z_dim * 2 * 2, inner_dim=64, 4 heads x 16d)
    {
        std::ofstream cf(tmp_dir / "transformer" / "config.json");
        cf << "{\n"
           << "  \"_class_name\": \"QwenImage21Transformer2DModel\",\n"
           << "  \"patch_size\": 1,\n"
           << "  \"in_channels\": 16,\n"
           << "  \"out_channels\": 16,\n"
           << "  \"num_layers\": 2,\n"
           << "  \"attention_head_dim\": 16,\n"
           << "  \"num_attention_heads\": 4,\n"
           << "  \"context_in_dim\": 32,\n"
           << "  \"mlp_ratio\": 2.0,\n"
           << "  \"axes_dims_rope\": [4, 6, 6]\n"
           << "}\n";

        const std::size_t D = 64, C_IN = 16, CTX = 32, MLP = 128, FREQ = 32;
        std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> dt;
        dt.emplace_back("img_in.weight", "BF16", std::vector<std::size_t>{D, C_IN}, to_bf16_bytes(rand_vec(D * C_IN)));
        dt.emplace_back("txt_in.weight", "BF16", std::vector<std::size_t>{D, CTX},  to_bf16_bytes(rand_vec(D * CTX)));
        dt.emplace_back("time_text_embed.timestep_embedder.linear_1.weight", "BF16", std::vector<std::size_t>{D, FREQ}, to_bf16_bytes(rand_vec(D * FREQ)));
        dt.emplace_back("time_text_embed.timestep_embedder.linear_2.weight", "BF16", std::vector<std::size_t>{D, D},    to_bf16_bytes(rand_vec(D * D)));
        for (int l = 0; l < 2; ++l) {
            std::string bp = "transformer_blocks." + std::to_string(l) + ".";
            dt.emplace_back(bp + "img_mod.1.weight", "BF16", std::vector<std::size_t>{6 * D, D}, to_bf16_bytes(rand_vec(6 * D * D)));
            dt.emplace_back(bp + "attn.to_q.weight", "BF16", std::vector<std::size_t>{D, D}, to_bf16_bytes(rand_vec(D * D)));
            dt.emplace_back(bp + "attn.to_k.weight", "BF16", std::vector<std::size_t>{D, D}, to_bf16_bytes(rand_vec(D * D)));
            dt.emplace_back(bp + "attn.to_v.weight", "BF16", std::vector<std::size_t>{D, D}, to_bf16_bytes(rand_vec(D * D)));
            dt.emplace_back(bp + "attn.to_out.0.weight", "BF16", std::vector<std::size_t>{D, D}, to_bf16_bytes(rand_vec(D * D)));
            dt.emplace_back(bp + "attn.norm_q.weight", "BF16", std::vector<std::size_t>{16}, to_bf16_bytes(std::vector<float>(16, 1.0f)));
            dt.emplace_back(bp + "attn.norm_k.weight", "BF16", std::vector<std::size_t>{16}, to_bf16_bytes(std::vector<float>(16, 1.0f)));
            dt.emplace_back(bp + "img_mlp.gate_layer.weight", "BF16", std::vector<std::size_t>{MLP, D}, to_bf16_bytes(rand_vec(MLP * D)));
            dt.emplace_back(bp + "img_mlp.proj.weight",       "BF16", std::vector<std::size_t>{MLP, D}, to_bf16_bytes(rand_vec(MLP * D)));
            dt.emplace_back(bp + "img_mlp.out.weight",        "BF16", std::vector<std::size_t>{D, MLP}, to_bf16_bytes(rand_vec(D * MLP)));
        }
        dt.emplace_back("norm_out.linear.weight", "BF16", std::vector<std::size_t>{2 * D, D}, to_bf16_bytes(rand_vec(2 * D * D)));
        dt.emplace_back("proj_out.weight",        "BF16", std::vector<std::size_t>{C_IN, D},  to_bf16_bytes(rand_vec(C_IN * D)));
        write_safetensors(tmp_dir / "transformer" / "diffusion_pytorch_model.safetensors", dt);
    }

    // B) Mini AutoencoderKLQwenImage (4-ch RGBA <-> z_dim=4, 1 downsample/upsample stage -> 2x VAE * 2x pack = 4x total)
    {
        std::ofstream vf(tmp_dir / "vae" / "config.json");
        vf << "{\n"
           << "  \"_class_name\": \"AutoencoderKLQwenImage\",\n"
           << "  \"in_channels\": 4,\n"
           << "  \"out_channels\": 4,\n"
           << "  \"z_dim\": 4,\n"
           << "  \"base_dim\": 8,\n"
           << "  \"dim_mult\": [1, 1],\n"
           << "  \"num_res_blocks\": 1\n"
           << "}\n";

        const std::size_t B = 8, Z = 4;
        std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> vt;
        // CausalConv3d 5D weights [out, in, kt=1, 3, 3] to verify CausalConv3d zero-copy path too!
        vt.emplace_back("encoder.conv_in.weight", "BF16", std::vector<std::size_t>{B, 4, 1, 3, 3}, to_bf16_bytes(rand_vec(B * 4 * 9)));
        vt.emplace_back("encoder.down_blocks.0.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("encoder.down_blocks.0.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("encoder.down_blocks.0.downsample.conv.weight", "BF16", std::vector<std::size_t>{B, B, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("encoder.down_blocks.1.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("encoder.down_blocks.1.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("encoder.conv_out.weight", "BF16", std::vector<std::size_t>{2 * Z, B, 1, 3, 3}, to_bf16_bytes(rand_vec(2 * Z * B * 9)));

        vt.emplace_back("decoder.conv_in.weight", "BF16", std::vector<std::size_t>{B, Z, 1, 3, 3}, to_bf16_bytes(rand_vec(B * Z * 9)));
        vt.emplace_back("decoder.up_blocks.0.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.0.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.0.upsample.conv.weight", "BF16", std::vector<std::size_t>{B, B, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.1.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.1.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.conv_out.weight", "BF16", std::vector<std::size_t>{4, B, 1, 3, 3}, to_bf16_bytes(rand_vec(4 * B * 9)));
        write_safetensors(tmp_dir / "vae" / "diffusion_pytorch_model.safetensors", vt);
    }

    // C) Mini Qwen3 text_encoder (hidden_size=32 matching context_in_dim=32)
    {
        std::ofstream tf(tmp_dir / "text_encoder" / "config.json");
        tf << "{\n"
           << "  \"model_type\": \"qwen3\",\n"
           << "  \"vocab_size\": 32,\n"
           << "  \"hidden_size\": 32,\n"
           << "  \"intermediate_size\": 64,\n"
           << "  \"num_hidden_layers\": 1,\n"
           << "  \"num_attention_heads\": 2,\n"
           << "  \"num_key_value_heads\": 2,\n"
           << "  \"head_dim\": 16\n"
           << "}\n";
        std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tt;
        tt.emplace_back("model.embed_tokens.weight", "BF16", std::vector<std::size_t>{32, 32}, to_bf16_bytes(rand_vec(32 * 32)));
        tt.emplace_back("model.norm.weight", "BF16", std::vector<std::size_t>{32}, to_bf16_bytes(std::vector<float>(32, 1.0f)));
        tt.emplace_back("model.layers.0.input_layernorm.weight", "BF16", std::vector<std::size_t>{32}, to_bf16_bytes(std::vector<float>(32, 1.0f)));
        tt.emplace_back("model.layers.0.post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{32}, to_bf16_bytes(std::vector<float>(32, 1.0f)));
        tt.emplace_back("model.layers.0.self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{32, 32}, to_bf16_bytes(rand_vec(32 * 32)));
        tt.emplace_back("model.layers.0.self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{32, 32}, to_bf16_bytes(rand_vec(32 * 32)));
        tt.emplace_back("model.layers.0.self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{32, 32}, to_bf16_bytes(rand_vec(32 * 32)));
        tt.emplace_back("model.layers.0.self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{32, 32}, to_bf16_bytes(rand_vec(32 * 32)));
        tt.emplace_back("model.layers.0.self_attn.q_norm.weight", "BF16", std::vector<std::size_t>{16}, to_bf16_bytes(std::vector<float>(16, 1.0f)));
        tt.emplace_back("model.layers.0.self_attn.k_norm.weight", "BF16", std::vector<std::size_t>{16}, to_bf16_bytes(std::vector<float>(16, 1.0f)));
        tt.emplace_back("model.layers.0.mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{64, 32}, to_bf16_bytes(rand_vec(64 * 32)));
        tt.emplace_back("model.layers.0.mlp.up_proj.weight",   "BF16", std::vector<std::size_t>{64, 32}, to_bf16_bytes(rand_vec(64 * 32)));
        tt.emplace_back("model.layers.0.mlp.down_proj.weight", "BF16", std::vector<std::size_t>{32, 64}, to_bf16_bytes(rand_vec(32 * 64)));
        write_safetensors(tmp_dir / "text_encoder" / "model.safetensors", tt);
    }

    {
        QwenImagePipeline pipe(RuntimeOptions{"", 128, true});
        CHECK(pipe.load_pipeline(tmp_dir).has_value(), "QwenImagePipeline::load_pipeline failed");

        // 1) Text-to-Image (T2I) with True CFG
        ImageGenRequest req_t2i;
        req_t2i.mode = ImageMode::TextToImage;
        req_t2i.prompt_tokens = {1, 4, 7, 9};
        req_t2i.negative_prompt_tokens = {2};
        req_t2i.width = 16; req_t2i.height = 16;
        req_t2i.num_inference_steps = 3;
        req_t2i.true_cfg_scale = 3.5f;
        ImageGenStats st_t2i;
        auto img_t2i = pipe.generate(req_t2i, &st_t2i);
        CHECK(img_t2i.has_value() && img_t2i->valid() && img_t2i->channels == 4, "T2I generate failed");

        // Save & reload RGBA .pam lossless round-trip
        auto pam_path = tmp_dir / "t2i_out.pam";
        CHECK(img_t2i->save_ppm_or_pam(pam_path).has_value(), "PAM save failed");
        auto reloaded = ImageBuffer::load_ppm_or_pam(pam_path, 4);
        CHECK(reloaded.has_value() && reloaded->valid(), "PAM reload failed");

        // 2) Image-to-Image (I2I)
        ImageGenRequest req_i2i = req_t2i;
        req_i2i.mode = ImageMode::ImageToImage;
        req_i2i.images = {*reloaded};
        req_i2i.strength = 0.67f;
        auto img_i2i = pipe.generate(req_i2i);
        CHECK(img_i2i.has_value() && img_i2i->valid(), "I2I generate failed");

        // 3) Image + Text to Image (Multi-Image OmniEdit with Prefix KV-Cache!)
        ImageGenRequest req_edit = req_t2i;
        req_edit.mode = ImageMode::OmniEdit;
        req_edit.images = {*reloaded, *img_i2i};
        req_edit.true_cfg_scale = 1.0f; // Turbo no-CFG mode
        auto img_edit = pipe.generate(req_edit);
        CHECK(img_edit.has_value() && img_edit->valid(), "OmniEdit generate failed");
        for (float px : img_edit->data) {
            CHECK(std::isfinite(px) && px >= -1.0f && px <= 1.0f, "Invalid pixel in OmniEdit output");
        }
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 12. Qwen-Image-2.1 Pipeline (T2I + I2I + Multi-Image OmniEdit + Prefix KV-Cache + RGBA I/O)\n";
}

DREX_TEST(qwen_image_batched_b2_t2i, "models,image,batching") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_image_batch";
    std::filesystem::create_directories(tmp_dir / "transformer");
    std::filesystem::create_directories(tmp_dir / "vae");

    auto rand_vec = [&](std::size_t n, float scale = 0.04f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    {
        std::ofstream cf(tmp_dir / "transformer" / "config.json");
        cf << "{\n"
           << "  \"_class_name\": \"QwenImage21Transformer2DModel\",\n"
           << "  \"patch_size\": 1,\n  \"in_channels\": 16,\n  \"out_channels\": 16,\n"
           << "  \"num_layers\": 1,\n  \"attention_head_dim\": 16,\n  \"num_attention_heads\": 2,\n"
           << "  \"context_in_dim\": 16,\n  \"mlp_ratio\": 2.0,\n  \"axes_dims_rope\": [4, 6, 6]\n"
           << "}\n";
        const std::size_t D = 32, C_IN = 16, CTX = 16, MLP = 64, FREQ = 32;
        std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> dt;
        dt.emplace_back("img_in.weight", "BF16", std::vector<std::size_t>{D, C_IN}, to_bf16_bytes(rand_vec(D * C_IN)));
        dt.emplace_back("txt_in.weight", "BF16", std::vector<std::size_t>{D, CTX},  to_bf16_bytes(rand_vec(D * CTX)));
        dt.emplace_back("time_text_embed.timestep_embedder.linear_1.weight", "BF16", std::vector<std::size_t>{D, FREQ}, to_bf16_bytes(rand_vec(D * FREQ)));
        dt.emplace_back("time_text_embed.timestep_embedder.linear_2.weight", "BF16", std::vector<std::size_t>{D, D},    to_bf16_bytes(rand_vec(D * D)));
        dt.emplace_back("transformer_blocks.0.img_mod.1.weight",     "BF16", std::vector<std::size_t>{6 * D, D}, to_bf16_bytes(rand_vec(6 * D * D)));
        dt.emplace_back("transformer_blocks.0.attn.to_q.weight",     "BF16", std::vector<std::size_t>{D, D},     to_bf16_bytes(rand_vec(D * D)));
        dt.emplace_back("transformer_blocks.0.attn.to_k.weight",     "BF16", std::vector<std::size_t>{D, D},     to_bf16_bytes(rand_vec(D * D)));
        dt.emplace_back("transformer_blocks.0.attn.to_v.weight",     "BF16", std::vector<std::size_t>{D, D},     to_bf16_bytes(rand_vec(D * D)));
        dt.emplace_back("transformer_blocks.0.attn.to_out.0.weight", "BF16", std::vector<std::size_t>{D, D},     to_bf16_bytes(rand_vec(D * D)));
        dt.emplace_back("transformer_blocks.0.img_mlp.gate_layer.weight", "BF16", std::vector<std::size_t>{MLP, D}, to_bf16_bytes(rand_vec(MLP * D)));
        dt.emplace_back("transformer_blocks.0.img_mlp.proj.weight",       "BF16", std::vector<std::size_t>{MLP, D}, to_bf16_bytes(rand_vec(MLP * D)));
        dt.emplace_back("transformer_blocks.0.img_mlp.out.weight",        "BF16", std::vector<std::size_t>{D, MLP}, to_bf16_bytes(rand_vec(D * MLP)));
        dt.emplace_back("norm_out.linear.weight", "BF16", std::vector<std::size_t>{2 * D, D}, to_bf16_bytes(rand_vec(2 * D * D)));
        dt.emplace_back("proj_out.weight",        "BF16", std::vector<std::size_t>{C_IN, D},  to_bf16_bytes(rand_vec(C_IN * D)));
        write_safetensors(tmp_dir / "transformer" / "model.safetensors", dt);
    }
    {
        std::ofstream vf(tmp_dir / "vae" / "config.json");
        vf << "{\n  \"in_channels\": 4, \"out_channels\": 4, \"z_dim\": 4, \"base_dim\": 8, \"dim_mult\": [1, 1], \"num_res_blocks\": 1\n}\n";
        const std::size_t B = 8, Z = 4;
        std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> vt;
        vt.emplace_back("decoder.conv_in.weight", "BF16", std::vector<std::size_t>{B, Z, 1, 3, 3}, to_bf16_bytes(rand_vec(B * Z * 9)));
        vt.emplace_back("decoder.up_blocks.0.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.0.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.0.upsample.conv.weight",   "BF16", std::vector<std::size_t>{B, B, 3, 3},    to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.1.resnets.0.conv1.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.up_blocks.1.resnets.0.conv2.weight", "BF16", std::vector<std::size_t>{B, B, 1, 3, 3}, to_bf16_bytes(rand_vec(B * B * 9)));
        vt.emplace_back("decoder.conv_out.weight", "BF16", std::vector<std::size_t>{4, B, 1, 3, 3}, to_bf16_bytes(rand_vec(4 * B * 9)));
        write_safetensors(tmp_dir / "vae" / "model.safetensors", vt);
    }

    {
        RuntimeOptions io;
        io.max_seq_len = 64;
        io.pack_b = true;
        QwenImagePipeline pipe(io);
        CHECK(pipe.load_pipeline(tmp_dir).has_value(), "Batched QwenImagePipeline load failed");

        ImageGenRequest req;
        req.mode = ImageMode::TextToImage;
        req.width = 16; req.height = 16;
        req.num_inference_steps = 2;
        req.true_cfg_scale = 1.0f;
        req.batch_size = 2;
        req.seed = 100;
        req.prompt_embeds_override.assign(3 * 16, bf16::from_float(0.05f));

        auto imgs = pipe.generate_batch(req);
        CHECK(imgs.has_value() && imgs->size() == 2, "Qwen-Image-2.1 generate_batch B=2 failed");
        CHECK((*imgs)[0].valid() && (*imgs)[1].valid(), "Batched image buffer invalid");
        CHECK((*imgs)[0].data != (*imgs)[1].data, "Batched images with distinct seeds should differ");
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] 20. Batched (B=2) Qwen-Image-2.1 T2I Pipeline + Pack-B\n";
}

DREX_TEST(architecture_coverage_and_offload_parity, "models,offload") {
    const HardwareProfile hw = HardwareProfile::probe_live();
    RuntimePlanner cp(hw);
    ThreadPool pool(hw);

    // 11a. Grouped-GEMM MoeFfn (M=8 vs M=1 reference, sigmoid + routing_bias + shared expert)
    {
        constexpr std::size_t M = 8, H = 32, inter = 64, E = 4, K_tok = 2;
        aligned_vector<bf16> router_w(E * H), sg_w(H);
        std::vector<aligned_vector<bf16>> eg(E + 1), eu(E + 1), ed(E + 1);
        for (std::size_t i = 0; i < router_w.size(); ++i) router_w[i] = bf16::from_float(0.15f * std::sin(0.11f * static_cast<float>(i)));
        for (std::size_t i = 0; i < sg_w.size(); ++i) sg_w[i] = bf16::from_float(0.1f * std::cos(0.13f * static_cast<float>(i)));
        for (std::size_t e = 0; e <= E; ++e) {
            eg[e].resize(inter * H); eu[e].resize(inter * H); ed[e].resize(H * inter);
            for (std::size_t i = 0; i < inter * H; ++i) {
                eg[e][i] = bf16::from_float(0.07f * std::sin(0.09f * static_cast<float>(i + e * 17)));
                eu[e][i] = bf16::from_float(0.07f * std::cos(0.12f * static_cast<float>(i + e * 23)));
                ed[e][i] = bf16::from_float(0.07f * std::sin(0.14f * static_cast<float>(i + e * 31)));
            }
        }
        aligned_vector<float> r_bias(E);
        for (std::size_t e = 0; e < E; ++e) r_bias[e] = 0.05f * static_cast<float>(e);

        MoeWeights mw;
        mw.router_gate = QuantLinearWeight(mdspan2d<const bf16>(router_w.data(), E, H));
        mw.routing_bias = r_bias.data();
        mw.use_sigmoid_router = true;
        mw.routed_scaling_factor = 1.5f;
        for (std::size_t e = 0; e < E; ++e) {
            mw.experts.push_back(SwigluWeights{
                QuantLinearWeight(mdspan2d<const bf16>(eg[e].data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(eu[e].data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(ed[e].data(), H, inter))
            });
        }
        mw.has_shared_expert = true;
        mw.shared_expert = SwigluWeights{
            QuantLinearWeight(mdspan2d<const bf16>(eg[E].data(), inter, H)),
            QuantLinearWeight(mdspan2d<const bf16>(eu[E].data(), inter, H)),
            QuantLinearWeight(mdspan2d<const bf16>(ed[E].data(), H, inter))
        };
        mw.shared_expert_gate = QuantLinearWeight(mdspan2d<const bf16>(sg_w.data(), 1, H));

        MoeFfn moe(K_tok, true, mw);
        FfnScratch fscr;
        std::vector<bf16> x(M * H), y_batch(M * H), y_ref(M * H);
        for (std::size_t i = 0; i < M * H; ++i) x[i] = bf16::from_float(0.25f * std::sin(0.17f * static_cast<float>(i)));
        moe.forward(mdspan2d<const bf16>(x.data(), M, H), mdspan2d<bf16>(y_batch.data(), M, H), fscr, cp, pool);
        for (std::size_t m = 0; m < M; ++m) {
            moe.forward(mdspan2d<const bf16>(x.data() + m * H, 1, H), mdspan2d<bf16>(y_ref.data() + m * H, 1, H), fscr, cp, pool);
        }
        double merr = 0.0;
        for (std::size_t i = 0; i < M * H; ++i) merr = std::max(merr, static_cast<double>(std::abs(y_batch[i].to_float() - y_ref[i].to_float())));
        std::cout << "[Grouped MoE M=8 sigmoid+bias+shared] max_err=" << merr << "\n";
        EXPECT(merr < 2e-2, "Grouped-GEMM MoeFfn M=8 matches single-token routing exactly");
    }

    // 11b. Gemma 2/3 GeGLU + Sliding-Window + Logit Soft-Capping + Llama-3 RoPE scaling
    {
        constexpr std::size_t M = 4, H = 32, inter = 64;
        aligned_vector<bf16> wg(inter * H), wu(inter * H), wd(H * inter), x(M * H), y(M * H);
        for (std::size_t i = 0; i < inter * H; ++i) {
            wg[i] = bf16::from_float(0.1f * std::sin(0.13f * static_cast<float>(i)));
            wu[i] = bf16::from_float(0.1f * std::cos(0.17f * static_cast<float>(i)));
            wd[i] = bf16::from_float(0.1f * std::sin(0.19f * static_cast<float>(i)));
        }
        for (std::size_t i = 0; i < M * H; ++i) x[i] = bf16::from_float(0.3f * std::cos(0.21f * static_cast<float>(i)));
        SwigluWeights sw{
            QuantLinearWeight(mdspan2d<const bf16>(wg.data(), inter, H)),
            QuantLinearWeight(mdspan2d<const bf16>(wu.data(), inter, H)),
            QuantLinearWeight(mdspan2d<const bf16>(wd.data(), H, inter)),
            true
        };
        FfnScratch scr;
        SwigluFfn(sw).forward(mdspan2d<const bf16>(x.data(), M, H), mdspan2d<bf16>(y.data(), M, H), scr, cp, pool);
        bool all_finite = true;
        for (auto v : y) if (!std::isfinite(v.to_float())) all_finite = false;
        EXPECT(all_finite, "GeGLU SwigluFfn produces finite outputs");

        constexpr std::size_t nh = 4, nkv = 2, hd = 16, max_s = 16, win = 4;
        aligned_vector<bf16> q(nh * hd), kc(nkv * max_s * hd), vc(nkv * max_s * hd), out_swa(nh * hd);
        for (std::size_t i = 0; i < nh * hd; ++i) q[i] = bf16::from_float(0.2f * std::sin(0.23f * static_cast<float>(i)));
        for (std::size_t t = 0; t < max_s; ++t) {
            for (std::size_t k = 0; k < nkv; ++k) {
                for (std::size_t d = 0; d < hd; ++d) {
                    kc[(k * max_s + t) * hd + d] = bf16::from_float(0.25f * std::cos(0.11f * static_cast<float>(t * 7 + d + k)));
                    vc[(k * max_s + t) * hd + d] = bf16::from_float(0.25f * std::sin(0.15f * static_cast<float>(t * 11 + d + k)));
                }
            }
        }
        const std::size_t past = 9; // active KV window = [6..9] of length 4
        const float softcap = 30.0f, sc_ov = 0.25f;
        ops::flash_gqa_bf16(
            mdspan2d<bf16>(out_swa.data(), 1, nh * hd),
            mdspan2d<const bf16>(q.data(), 1, nh * hd),
            mdspan3d<const bf16>(kc.data(), nkv, max_s, hd),
            mdspan3d<const bf16>(vc.data(), nkv, max_s, hd),
            past, nh, nkv, hd, cp, pool, win, softcap, sc_ov);

        double swa_err = 0.0;
        for (std::size_t h = 0; h < nh; ++h) {
            const std::size_t kvh = h / (nh / nkv);
            float scores[4]{}, mx = -1e30f;
            for (std::size_t j = 0; j < 4; ++j) {
                std::size_t t = 6 + j;
                float s = 0.0f;
                for (std::size_t d = 0; d < hd; ++d) s += q[h * hd + d].to_float() * kc[(kvh * max_s + t) * hd + d].to_float();
                s = softcap * std::tanh((s * sc_ov) / softcap);
                scores[j] = s; mx = std::max(mx, s);
            }
            float ls = 0.0f;
            for (std::size_t j = 0; j < 4; ++j) { scores[j] = std::exp(scores[j] - mx); ls += scores[j]; }
            for (std::size_t d = 0; d < hd; ++d) {
                float ref = 0.0f;
                for (std::size_t j = 0; j < 4; ++j) ref += (scores[j] / ls) * vc[(kvh * max_s + (6 + j)) * hd + d].to_float();
                swa_err = std::max(swa_err, static_cast<double>(std::abs(ref - out_swa[h * hd + d].to_float())));
            }
        }
        EXPECT(swa_err < 2e-3, "Sliding-window + logit soft-capped FlashGQA matches exact scalar window");

        RopeScalingConfig l3_rsc{"llama3", 8.0f, 1.0f, 4.0f, 128};
        RotaryEmbedding l3_rope(128, 64, 10000.0f, false, {16, 24, 24}, l3_rsc);
        RotaryEmbedding base_rope(128, 64, 10000.0f);
        bool rope_diff = std::abs(l3_rope.cos_ptr()[100 * 32 + 24] - base_rope.cos_ptr()[100 * 32 + 24]) > 1e-3f;
        EXPECT(rope_diff, "RotaryEmbedding Llama-3 low-freq scaling alters long-wavelength frequencies");
    }

    // 11c. DeepSeek-V2/V3 MlaAttention prefill + decode + slice_rows + ModelRegistry
    {
        constexpr std::size_t H = 32, nh = 2, qlora = 16, kvlora = 12, nope = 8, rope_d = 8, vd = 8, max_s = 16;
        aligned_vector<bf16> qa(qlora * H), qb((nh * (nope + rope_d)) * qlora);
        aligned_vector<bf16> qan(qlora), kva((kvlora + rope_d) * H), kvan(kvlora);
        aligned_vector<bf16> kvb((nh * (nope + vd)) * kvlora), op(H * (nh * vd));
        auto fill = [](aligned_vector<bf16>& v, float freq, float bias = 0.0f) {
            for (std::size_t i = 0; i < v.size(); ++i)
                v[i] = bf16::from_float(bias + 0.1f * std::sin(freq * static_cast<float>(i + 1)));
        };
        fill(qa, 0.09f); fill(qb, 0.13f); fill(kva, 0.17f); fill(kvb, 0.19f); fill(op, 0.23f);
        fill(qan, 0.05f, 1.0f); fill(kvan, 0.07f, 1.0f);

        MlaWeights mw;
        mw.q_a_proj      = QuantLinearWeight(mdspan2d<const bf16>(qa.data(), qlora, H));
        mw.q_a_norm      = RMSNorm(mdspan1d<const bf16>(qan.data(), qlora), 1e-6f);
        mw.q_b_proj      = QuantLinearWeight(mdspan2d<const bf16>(qb.data(), nh * (nope + rope_d), qlora));
        mw.kv_a_proj_mqa = QuantLinearWeight(mdspan2d<const bf16>(kva.data(), kvlora + rope_d, H));
        mw.kv_a_norm     = RMSNorm(mdspan1d<const bf16>(kvan.data(), kvlora), 1e-6f);
        mw.kv_b_proj     = QuantLinearWeight(mdspan2d<const bf16>(kvb.data(), nh * (nope + vd), kvlora));
        mw.o_proj        = QuantLinearWeight(mdspan2d<const bf16>(op.data(), H, nh * vd));

        MlaAttention mla(nh, qlora, kvlora, nope, rope_d, vd, mw);
        MlaCache mcache(1, max_s, kvlora + rope_d, 1);
        RotaryEmbedding mrope(max_s, rope_d, 10000.0f);

        std::vector<bf16> x4(4 * H), y4(4 * H), x1(H), y1(H);
        for (std::size_t i = 0; i < x4.size(); ++i) x4[i] = bf16::from_float(0.2f * std::cos(0.21f * static_cast<float>(i)));
        for (std::size_t i = 0; i < x1.size(); ++i) x1[i] = bf16::from_float(0.2f * std::sin(0.27f * static_cast<float>(i)));

        mla.forward(mdspan2d<const bf16>(x4.data(), 4, H), mdspan2d<bf16>(y4.data(), 4, H), 0, mcache, mrope, cp, pool);
        mcache.advance(4);
        mla.forward(mdspan2d<const bf16>(x1.data(), 1, H), mdspan2d<bf16>(y1.data(), 1, H), 0, mcache, mrope, cp, pool);

        // Causal prefix check: run 3-token prefill in fresh MlaCache and compare pos 0..2
        MlaCache mcache3(1, max_s, kvlora + rope_d, 1);
        std::vector<bf16> y3(3 * H);
        mla.forward(mdspan2d<const bf16>(x4.data(), 3, H), mdspan2d<bf16>(y3.data(), 3, H), 0, mcache3, mrope, cp, pool);
        double mla_err = 0.0;
        for (std::size_t i = 0; i < 3 * H; ++i) {
            mla_err = std::max(mla_err, static_cast<double>(std::abs(y4[i].to_float() - y3[i].to_float())));
        }
        bool mla_finite = true;
        for (auto v : y1) if (!std::isfinite(v.to_float())) mla_finite = false;
        EXPECT(mla_err < 1e-4 && mla_finite, "DeepSeek MLA causal prefill + decode match compressed cache");

        // slice_rows parity on BF16 and Q4_0
        auto sub_bf16 = mw.q_a_proj.slice_rows(4, 8);
        bool slice_ok = (sub_bf16.rows == 8 && sub_bf16.cols == H &&
                         sub_bf16.ptr == mw.q_a_proj.ptr + 4 * mw.q_a_proj.row_bytes());
        std::vector<std::uint8_t> q4_buf(6 * 18, 0); // 6 rows, K=32 (18 bytes/row)
        QuantLinearWeight q4_full(WeightFormat::GGUF_Q4_0, q4_buf.data(), 6, 32);
        auto q4_sub = q4_full.slice_rows(2, 3);
        slice_ok = slice_ok && (q4_sub.rows == 3 && q4_sub.ptr == q4_buf.data() + 2 * 18);
        EXPECT(slice_ok, "QuantLinearWeight::slice_rows zero-copy BF16 & Q4_0 pointers match");

        register_qwen2_model();
        auto& reg = ModelRegistry::instance();
        bool reg_ok = true;
        for (const char* fam : {"llama", "llama4", "mistral", "mixtral", "gemma2", "gemma3",
                                "phi3", "phi4", "deepseek_v2", "deepseek_v3"}) {
            if (!reg.supports(fam)) reg_ok = false;
        }
        EXPECT(reg_ok, "ModelRegistry supports Llama/Mistral/Mixtral/Gemma/Phi/DeepSeek families");

        const auto tmp_cfg = std::filesystem::temp_directory_path() / "drex_test_step4_cfg.json";
        {
            std::ofstream jf(tmp_cfg);
            jf << R"({"model_type":"gemma3_text","hidden_size":256,"intermediate_size":1024,"num_hidden_layers":12,)"
               << R"("num_attention_heads":4,"num_key_value_heads":2,"sliding_window":512,"attn_logit_softcapping":30.0,)"
               << R"("final_logit_softcapping":30.0,"query_pre_attn_scalar":64.0,"rope_local_base_freq":10000.0})";
        }
        auto gc = ModelConfig::from_json_file(tmp_cfg);
        std::filesystem::remove(tmp_cfg);
        EXPECT(gc && gc->scale_embeddings_sqrt_d && gc->use_geglu && gc->sliding_window_pattern == 6 &&
              gc->layer_sliding_window(0) == 512 && gc->layer_sliding_window(5) == 0 && gc->final_logit_softcapping == 30.0f,
              "ModelConfig::from_json_file parses Gemma 3 sliding window pattern, GeGLU, softcap & scaling");
    }

    // 11d. detail::conv2d_bf16_f32 parity with hetero_fn hook active vs CPU
    {
        Conv2dWeights cw;
        cw.out_c = 4; cw.in_c = 2; cw.kh = 3; cw.kw = 3; cw.stride = 1; cw.pad = 1;
        const std::size_t K = cw.in_c * cw.kh * cw.kw;
        aligned_vector<bf16> wbuf(cw.out_c * K);
        aligned_vector<float> bbuf(cw.out_c);
        for (std::size_t i = 0; i < wbuf.size(); ++i) wbuf[i] = bf16::from_float(0.15f * std::sin(0.17f * static_cast<float>(i)));
        for (std::size_t i = 0; i < cw.out_c; ++i) bbuf[i] = 0.05f * static_cast<float>(i);
        cw.weight_gemm = mdspan2d<const bf16>(wbuf.data(), cw.out_c, K);
        cw.bias = bbuf.data();

        aligned_vector<float> vin(2 * 6 * 6), out_cpu, out_het;
        for (std::size_t i = 0; i < vin.size(); ++i) vin[i] = 0.5f * std::cos(0.19f * static_cast<float>(i));
        std::size_t oh1 = 0, ow1 = 0, oh2 = 0, ow2 = 0;
        detail::conv2d_bf16_f32(out_cpu, oh1, ow1, vin, 2, 6, 6, cw, cp, pool);

        RuntimePlanner hp_p(hw);
        int hook_calls = 0;
        hp_p.set_hetero_hook(&hook_calls, [](void* vctx, void* vc, void* va, const void* vw,
                                             const float* bias, const RuntimePlanner& pl, void* vpool) {
            ++(*static_cast<int*>(vctx));
            auto* C = static_cast<mdspan2d<bf16>*>(vc);
            auto* A = static_cast<mdspan2d<const bf16>*>(va);
            auto* W = static_cast<const QuantLinearWeight*>(vw);
            auto* p = static_cast<ThreadPool*>(vpool);
            RuntimePlanner cpu_only(pl.hw());
            ops::linear_quant_bf16_out(*C, *A, *W, bias, cpu_only, *p);
        });
        detail::conv2d_bf16_f32(out_het, oh2, ow2, vin, 2, 6, 6, cw, hp_p, pool);
        double cerr = 0.0;
        for (std::size_t i = 0; i < out_cpu.size(); ++i) cerr = std::max(cerr, static_cast<double>(std::abs(out_cpu[i] - out_het[i])));
        EXPECT(hook_calls == 1 && oh1 == oh2 && ow1 == ow2 && cerr < 5e-3,
              "VAE Conv2D routes through hetero_fn hook and matches CPU reference");
    }
}

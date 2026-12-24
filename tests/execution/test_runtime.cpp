// DrexRuntime and C ABI: speculative decoding, batched (B=3) == sequential (B=1), shared-library entry points.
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

DREX_TEST(gguf_q4_0_model_e2e_and_speculative_decoding, "execution,speculative") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_gguf_spec";
    std::filesystem::create_directories(tmp_dir);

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
    cfg.eos_token_ids = {999999}; // disable early EOS during deterministic length check

    auto rand_vec = [&](std::size_t n, float scale = 0.08f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * scale;
        return v;
    };

    // Quantize FP32 matrix [rows, cols] -> GGUF Q4_0 bytes (cols % 32 == 0)
    auto to_q4_0_bytes = [](const std::vector<float>& vals, std::size_t rows, std::size_t cols) {
        const std::size_t nb = cols / 32;
        std::vector<std::uint8_t> out(rows * nb * 18);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t b = 0; b < nb; ++b) {
                const float* blk = vals.data() + r * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(blk[i]));
                float d = amax / 7.0f;
                // Convert float d -> IEEE FP16
                std::uint32_t fb = std::bit_cast<std::uint32_t>(d);
                std::uint16_t dh = 0;
                if (d > 1e-7f) {
                    int exp = static_cast<int>((fb >> 23) & 0xFF) - 127 + 15;
                    exp = std::clamp(exp, 1, 30);
                    dh = static_cast<std::uint16_t>((exp << 10) | ((fb >> 13) & 0x3FF));
                }
                float d_rec = fp16_to_f32(dh);
                float inv_d = d_rec > 0.0f ? (1.0f / d_rec) : 0.0f;
                std::uint8_t* dst = out.data() + (r * nb + b) * 18;
                std::memcpy(dst, &dh, 2);
                for (int j = 0; j < 16; ++j) {
                    int q0 = std::clamp(static_cast<int>(std::round(blk[j] * inv_d)) + 8, 0, 15);
                    int q1 = std::clamp(static_cast<int>(std::round(blk[j + 16] * inv_d)) + 8, 0, 15);
                    dst[2 + j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                }
            }
        }
        return out;
    };

    auto to_f32_bytes = [](const std::vector<float>& vals) {
        std::vector<std::uint8_t> out(vals.size() * 4);
        std::memcpy(out.data(), vals.data(), out.size());
        return out;
    };

    // Shared underlying weights -> saved BOTH as BF16 Safetensors (target) and Q4_0 GGUF (draft & standalone!)
    auto w_emb = rand_vec(cfg.vocab_size * cfg.hidden_size);
    std::vector<float> ones_h(cfg.hidden_size, 1.0f);
    const std::size_t qd = cfg.num_attention_heads * cfg.head_dim;
    const std::size_t kvd = cfg.num_key_value_heads * cfg.head_dim;

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> st_tensors;
    struct GgufTDesc { std::string name; std::vector<std::uint64_t> ne; GgmlType type; std::vector<std::uint8_t> data; };
    std::vector<GgufTDesc> gg_tensors;

    st_tensors.emplace_back("model.embed_tokens.weight", "BF16", std::vector<std::size_t>{cfg.vocab_size, cfg.hidden_size}, to_bf16_bytes(w_emb));
    st_tensors.emplace_back("model.norm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size}, to_bf16_bytes(ones_h));
    gg_tensors.push_back({"token_embd.weight", {cfg.hidden_size, cfg.vocab_size}, GgmlType::Q4_0, to_q4_0_bytes(w_emb, cfg.vocab_size, cfg.hidden_size)});
    gg_tensors.push_back({"output_norm.weight", {cfg.hidden_size}, GgmlType::F32, to_f32_bytes(ones_h)});

    for (std::size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        auto wq = rand_vec(qd * cfg.hidden_size), wk = rand_vec(kvd * cfg.hidden_size);
        auto wv = rand_vec(kvd * cfg.hidden_size), wo = rand_vec(cfg.hidden_size * qd);
        auto wg = rand_vec(cfg.intermediate_size * cfg.hidden_size);
        auto wu = rand_vec(cfg.intermediate_size * cfg.hidden_size);
        auto wd = rand_vec(cfg.hidden_size * cfg.intermediate_size);

        std::string sp = "model.layers." + std::to_string(l) + ".";
        st_tensors.emplace_back(sp + "input_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size}, to_bf16_bytes(ones_h));
        st_tensors.emplace_back(sp + "post_attention_layernorm.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size}, to_bf16_bytes(ones_h));
        st_tensors.emplace_back(sp + "self_attn.q_proj.weight", "BF16", std::vector<std::size_t>{qd, cfg.hidden_size}, to_bf16_bytes(wq));
        st_tensors.emplace_back(sp + "self_attn.k_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size}, to_bf16_bytes(wk));
        st_tensors.emplace_back(sp + "self_attn.v_proj.weight", "BF16", std::vector<std::size_t>{kvd, cfg.hidden_size}, to_bf16_bytes(wv));
        st_tensors.emplace_back(sp + "self_attn.o_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, qd}, to_bf16_bytes(wo));
        st_tensors.emplace_back(sp + "mlp.gate_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size}, to_bf16_bytes(wg));
        st_tensors.emplace_back(sp + "mlp.up_proj.weight", "BF16", std::vector<std::size_t>{cfg.intermediate_size, cfg.hidden_size}, to_bf16_bytes(wu));
        st_tensors.emplace_back(sp + "mlp.down_proj.weight", "BF16", std::vector<std::size_t>{cfg.hidden_size, cfg.intermediate_size}, to_bf16_bytes(wd));

        std::string gp = "blk." + std::to_string(l) + ".";
        gg_tensors.push_back({gp + "attn_norm.weight", {cfg.hidden_size}, GgmlType::F32, to_f32_bytes(ones_h)});
        gg_tensors.push_back({gp + "ffn_norm.weight",  {cfg.hidden_size}, GgmlType::F32, to_f32_bytes(ones_h)});
        gg_tensors.push_back({gp + "attn_q.weight",      {cfg.hidden_size, qd},  GgmlType::Q4_0, to_q4_0_bytes(wq, qd, cfg.hidden_size)});
        gg_tensors.push_back({gp + "attn_k.weight",      {cfg.hidden_size, kvd}, GgmlType::Q4_0, to_q4_0_bytes(wk, kvd, cfg.hidden_size)});
        gg_tensors.push_back({gp + "attn_v.weight",      {cfg.hidden_size, kvd}, GgmlType::Q4_0, to_q4_0_bytes(wv, kvd, cfg.hidden_size)});
        gg_tensors.push_back({gp + "attn_output.weight", {qd, cfg.hidden_size},  GgmlType::Q4_0, to_q4_0_bytes(wo, cfg.hidden_size, qd)});
        gg_tensors.push_back({gp + "ffn_gate.weight",    {cfg.hidden_size, cfg.intermediate_size}, GgmlType::Q4_0, to_q4_0_bytes(wg, cfg.intermediate_size, cfg.hidden_size)});
        gg_tensors.push_back({gp + "ffn_up.weight",      {cfg.hidden_size, cfg.intermediate_size}, GgmlType::Q4_0, to_q4_0_bytes(wu, cfg.intermediate_size, cfg.hidden_size)});
        gg_tensors.push_back({gp + "ffn_down.weight",    {cfg.intermediate_size, cfg.hidden_size}, GgmlType::Q4_0, to_q4_0_bytes(wd, cfg.hidden_size, cfg.intermediate_size)});
    }

    auto st_path = tmp_dir / "model.safetensors";
    write_safetensors(st_path, st_tensors);

    auto gguf_path = tmp_dir / "qwen2_q4_0.gguf";
    {
        std::ofstream gf(gguf_path, std::ios::binary);
        auto put_str = [&](const std::string& s) {
            std::uint64_t l = s.size();
            gf.write(reinterpret_cast<const char*>(&l), 8);
            gf.write(s.data(), static_cast<std::streamsize>(l));
        };
        auto put_kv_str = [&](const std::string& k, const std::string& v) {
            put_str(k); std::uint32_t t = 8; gf.write(reinterpret_cast<const char*>(&t), 4); put_str(v);
        };
        auto put_kv_u32 = [&](const std::string& k, std::uint32_t v) {
            put_str(k); std::uint32_t t = 4; gf.write(reinterpret_cast<const char*>(&t), 4);
            gf.write(reinterpret_cast<const char*>(&v), 4);
        };
        auto put_kv_f32 = [&](const std::string& k, float v) {
            put_str(k); std::uint32_t t = 6; gf.write(reinterpret_cast<const char*>(&t), 4);
            gf.write(reinterpret_cast<const char*>(&v), 4);
        };

        gf.write("GGUF", 4);
        std::uint32_t ver = 3; gf.write(reinterpret_cast<const char*>(&ver), 4);
        std::uint64_t n_t = gg_tensors.size(), n_kv = 9;
        gf.write(reinterpret_cast<const char*>(&n_t), 8);
        gf.write(reinterpret_cast<const char*>(&n_kv), 8);

        put_kv_str("general.architecture", "qwen2");
        put_kv_u32("qwen2.embedding_length", static_cast<std::uint32_t>(cfg.hidden_size));
        put_kv_u32("qwen2.feed_forward_length", static_cast<std::uint32_t>(cfg.intermediate_size));
        put_kv_u32("qwen2.block_count", static_cast<std::uint32_t>(cfg.num_hidden_layers));
        put_kv_u32("qwen2.attention.head_count", static_cast<std::uint32_t>(cfg.num_attention_heads));
        put_kv_u32("qwen2.attention.head_count_kv", static_cast<std::uint32_t>(cfg.num_key_value_heads));
        put_kv_u32("qwen2.context_length", static_cast<std::uint32_t>(cfg.max_position_embeddings));
        put_kv_f32("qwen2.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
        put_kv_f32("qwen2.rope.freq_base", cfg.rope_theta);

        std::uint64_t rel_off = 0;
        for (auto& td : gg_tensors) {
            put_str(td.name);
            std::uint32_t nd = static_cast<std::uint32_t>(td.ne.size());
            gf.write(reinterpret_cast<const char*>(&nd), 4);
            for (auto d : td.ne) gf.write(reinterpret_cast<const char*>(&d), 8);
            std::uint32_t gt = static_cast<std::uint32_t>(td.type);
            gf.write(reinterpret_cast<const char*>(&gt), 4);
            gf.write(reinterpret_cast<const char*>(&rel_off), 8);
            rel_off = (rel_off + td.data.size() + 31) & ~std::uint64_t(31);
        }
        std::size_t pos = static_cast<std::size_t>(gf.tellp());
        std::size_t pad = ((pos + 31) & ~std::size_t(31)) - pos;
        for (std::size_t p = 0; p < pad; ++p) gf.put('\0');

        for (auto& td : gg_tensors) {
            gf.write(reinterpret_cast<const char*>(td.data.data()), static_cast<std::streamsize>(td.data.size()));
            std::size_t tp = ((td.data.size() + 31) & ~std::size_t(31)) - td.data.size();
            for (std::size_t p = 0; p < tp; ++p) gf.put('\0');
        }
    }

    // Test 14: Standalone GGUF load (no config.json!) + prefill/decode KV consistency
    // The CPU computes a row the same way whatever else is computed with it. A GPU has another kernel for another
    // number of rows, so there the last bits differ.
    for (const bool cpu : {true, false}) {
        RuntimeOptions options{"", 64, true};
        if (cpu) options.hw_mask = hal::kMaskCPU;
        DrexRuntime rt_gguf(options);
        CHECK(rt_gguf.load_model(gguf_path).has_value(), "Standalone GGUF load_model failed");
        std::vector<std::size_t> seq3 = {4, 12, 29};
        auto lf = rt_gguf.forward_logits(seq3);
        CHECK(lf.has_value(), "GGUF forward_logits failed");
        rt_gguf.reset();
        CHECK(rt_gguf.prefill(std::vector<std::size_t>{4, 12}).has_value(), "GGUF prefill failed");
        auto li = rt_gguf.forward_logits(std::vector<std::size_t>{29});
        CHECK(li.has_value(), "GGUF incremental failed");
        double max_diff = 0.0, largest = 0.0;
        for (std::size_t i = 0; i < cfg.vocab_size; ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::abs((*lf)[i] - (*li)[i])));
            largest  = std::max(largest, static_cast<double>(std::abs((*lf)[i])));
        }
        const double limit = cpu ? 5e-3 : 0.03 * largest;
        CHECK(max_diff < limit, std::string("GGUF Q4_0 prefill/decode KV mismatch on ") + (cpu ? "the CPU: " : "all devices: ") +
              std::to_string(max_diff) + ", limit " + std::to_string(limit));
        std::cout << "[PASS] 14. Standalone Zero-Copy GGUF Q4_0 Qwen2Model E2E (" << (cpu ? "CPU" : "all devices")
                  << ", max_diff=" << max_diff << " of " << largest << ")\n";
    }

    // Test 15: Lossless Speculative Decoding (Draft-Model Q4_0 -> BF16 AND Prompt-Lookup N-Gram)
    {
        DrexRuntime rt_base(RuntimeOptions{"", 96, true});
        CHECK(rt_base.load_model(cfg, st_path).has_value(), "Target load failed");

        // Prompt containing repeating patterns so N-gram lookup also triggers proposals!
        std::vector<std::size_t> prompt = {5, 8, 13, 21, 5, 8, 13, 21, 5, 8};
        auto base_gen = rt_base.generate(prompt, 14, SamplingParams{});
        CHECK(base_gen.has_value() && base_gen->size() == 14, "Baseline generate failed");

        // 15a) N-gram Prompt-Lookup Speculative Decoding (no draft model)
        // Augment prompt with baseline's first tokens so n-gram matches are guaranteed!
        std::vector<std::size_t> rich_prompt = {
            (*base_gen)[0], (*base_gen)[1], (*base_gen)[2], (*base_gen)[3], 5, 8, (*base_gen)[0], (*base_gen)[1]
        };
        auto rich_base = rt_base.generate(rich_prompt, 12, SamplingParams{});
        GenerationStats ngram_stats;
        auto ngram_gen = rt_base.generate_speculative(
            rich_prompt, 12, SamplingParams{}, SpeculativeParams{true, 4}, nullptr, &ngram_stats);
        CHECK(ngram_gen.has_value() && *ngram_gen == *rich_base,
              "N-gram speculative output diverged from greedy baseline!");

        // 15b) Draft-Model Speculative Decoding (Q4_0 GGUF drafting for BF16 Safetensors!)
        CHECK(rt_base.load_draft_model(gguf_path).has_value(), "load_draft_model failed");
        GenerationStats spec_stats;
        auto spec_gen = rt_base.generate_speculative(
            prompt, 14, SamplingParams{}, SpeculativeParams{true, 4}, nullptr, &spec_stats);
        CHECK(spec_gen.has_value() && spec_gen->size() == 14, "Draft speculative generate failed");
        CHECK(*spec_gen == *base_gen, "Draft-model speculative output diverged from greedy baseline!");
        // How often it guessed depends on measured times: with a model this small, a draft model hardly pays off

        std::cout << "[PASS] 15. Lossless Speculative Decoding (Q4_0->BF16 accepted="
                  << spec_stats.draft_accepted << "/" << spec_stats.draft_proposed
                  << ", bit-exact match with greedy baseline!)\n";
    }

    std::filesystem::remove_all(tmp_dir);
}

DREX_TEST(batched_b3_matches_b1_and_c_api, "execution,batching,c_api") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_batch";
    std::filesystem::create_directories(tmp_dir);

    // Save mini Qwen3.5 Hybrid model in FP32 to verify FP32->BF16 + Pack-B + B=3 batching together!
    ModelConfig cfg;
    cfg.model_type              = "qwen3_5_text";
    cfg.vocab_size              = 64;
    cfg.hidden_size             = 32;
    cfg.intermediate_size       = 64;
    cfg.num_hidden_layers       = 2;
    cfg.num_attention_heads     = 2;
    cfg.num_key_value_heads     = 1;
    cfg.head_dim                = 16;
    cfg.max_position_embeddings = 128;
    cfg.eos_token_ids           = {999999}; // disable early EOS so exact step length matches
    cfg.rms_norm_zero_centered  = true;
    cfg.full_attention_interval = 2; // layer 0 = DeltaNet, layer 1 = Full GQA!
    cfg.linear_num_key_heads    = 2;
    cfg.linear_num_value_heads  = 2;
    cfg.linear_key_head_dim     = 16;
    cfg.linear_value_head_dim   = 16;
    cfg.linear_conv_kernel_dim  = 3;

    {
        std::ofstream cf(tmp_dir / "config.json");
        cf << "{\n"
           << "  \"model_type\": \"qwen3_5_text\",\n"
           << "  \"vocab_size\": 64,\n  \"hidden_size\": 32,\n  \"intermediate_size\": 64,\n"
           << "  \"num_hidden_layers\": 2,\n  \"num_attention_heads\": 2,\n  \"num_key_value_heads\": 1,\n"
           << "  \"head_dim\": 16,\n  \"max_position_embeddings\": 128,\n"
           << "  \"full_attention_interval\": 2,\n"
           << "  \"linear_num_key_heads\": 2,\n  \"linear_num_value_heads\": 2,\n"
           << "  \"linear_key_head_dim\": 16,\n  \"linear_value_head_dim\": 16,\n"
           << "  \"linear_conv_kernel_dim\": 3\n"
           << "}\n";
    }

    auto rand_f32 = [&](std::size_t n, float sc = 0.08f) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng) * sc;
        std::vector<std::uint8_t> out(n * 4);
        std::memcpy(out.data(), v.data(), n * 4);
        return out;
    };
    auto ones_f32 = [&](std::size_t n) {
        std::vector<float> v(n, 1.0f);
        std::vector<std::uint8_t> out(n * 4);
        std::memcpy(out.data(), v.data(), n * 4);
        return out;
    };

    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    tensors.emplace_back("model.embed_tokens.weight", "F32", std::vector<std::size_t>{64, 32}, rand_f32(64 * 32));
    tensors.emplace_back("model.norm.weight", "F32", std::vector<std::size_t>{32}, ones_f32(32));
    for (int l = 0; l < 2; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        tensors.emplace_back(lp + "input_layernorm.weight", "F32", std::vector<std::size_t>{32}, ones_f32(32));
        tensors.emplace_back(lp + "post_attention_layernorm.weight", "F32", std::vector<std::size_t>{32}, ones_f32(32));
        tensors.emplace_back(lp + "mlp.gate_proj.weight", "F32", std::vector<std::size_t>{64, 32}, rand_f32(64 * 32));
        tensors.emplace_back(lp + "mlp.up_proj.weight",   "F32", std::vector<std::size_t>{64, 32}, rand_f32(64 * 32));
        tensors.emplace_back(lp + "mlp.down_proj.weight", "F32", std::vector<std::size_t>{32, 64}, rand_f32(32 * 64));
        if (l == 0) {
            tensors.emplace_back(lp + "linear_attn.in_proj_qkv.weight", "F32", std::vector<std::size_t>{96, 32}, rand_f32(96 * 32));
            tensors.emplace_back(lp + "linear_attn.in_proj_z.weight",   "F32", std::vector<std::size_t>{32, 32}, rand_f32(32 * 32));
            tensors.emplace_back(lp + "linear_attn.in_proj_a.weight",   "F32", std::vector<std::size_t>{2, 32},  rand_f32(2 * 32));
            tensors.emplace_back(lp + "linear_attn.in_proj_b.weight",   "F32", std::vector<std::size_t>{2, 32},  rand_f32(2 * 32));
            tensors.emplace_back(lp + "linear_attn.conv1d.weight",      "F32", std::vector<std::size_t>{96, 1, 3}, rand_f32(96 * 3));
            tensors.emplace_back(lp + "linear_attn.A_log",              "F32", std::vector<std::size_t>{2}, ones_f32(2));
            tensors.emplace_back(lp + "linear_attn.dt_bias",            "F32", std::vector<std::size_t>{2}, rand_f32(2, 0.01f));
            tensors.emplace_back(lp + "linear_attn.norm.weight",        "F32", std::vector<std::size_t>{16}, ones_f32(16));
            tensors.emplace_back(lp + "linear_attn.out_proj.weight",    "F32", std::vector<std::size_t>{32, 32}, rand_f32(32 * 32));
        } else {
            tensors.emplace_back(lp + "self_attn.q_proj.weight", "F32", std::vector<std::size_t>{32, 32}, rand_f32(32 * 32));
            tensors.emplace_back(lp + "self_attn.k_proj.weight", "F32", std::vector<std::size_t>{16, 32}, rand_f32(16 * 32));
            tensors.emplace_back(lp + "self_attn.v_proj.weight", "F32", std::vector<std::size_t>{16, 32}, rand_f32(16 * 32));
            tensors.emplace_back(lp + "self_attn.o_proj.weight", "F32", std::vector<std::size_t>{32, 32}, rand_f32(32 * 32));
        }
    }
    write_safetensors(tmp_dir / "model.safetensors", tensors);

    // Test 18: Runtime loaded with dtype=BF16 + pack_b=true, B=3 vs independent B=1 runs!
    {
        RuntimeOptions bo;
        bo.max_seq_len    = 64;
        bo.runtime_quant  = WeightFormat::BF16;
        bo.max_batch_size = 3;
        bo.pack_b         = true;
        DrexRuntime rt(bo);
        CHECK(rt.load_model(tmp_dir).has_value(), "Failed to load FP32 model with BF16+PackB");

        std::vector<std::size_t> p0 = {1, 5, 9};
        std::vector<std::size_t> p1 = {2, 11, 17, 23};
        std::vector<std::size_t> p2 = {7, 14};

        auto r0 = rt.generate(p0, 5, SamplingParams{});
        auto r1 = rt.generate(p1, 5, SamplingParams{});
        auto r2 = rt.generate(p2, 5, SamplingParams{});
        CHECK(r0 && r1 && r2, "B=1 baseline generate failed");

        std::vector<std::span<const std::size_t>> batch_prompts = {p0, p1, p2};
        auto br = rt.generate_batch(batch_prompts, 5, SamplingParams{});
        CHECK(br.has_value() && br->size() == 3, "B=3 generate_batch failed");
        CHECK((*br)[0] == *r0 && (*br)[1] == *r1 && (*br)[2] == *r2,
              "Batched (B=3) Hybrid DeltaNet+GQA+PackB tokens diverged from B=1 baselines!");
        std::cout << "[PASS] 18. Full Batching (B=3) Bit-Exact Match vs B=1 (FP32->BF16 + Pack-B + Hybrid DeltaNet)\n";
    }

    // Test 19: Expanded C ABI (`drex_create_ex`, `drex_generate_batch`, `drex_get_stats`, `drex_get_compiled_config`)
    {
        char cfg_json[1024]{};
        int jlen = drex_get_compiled_config(cfg_json, sizeof(cfg_json));
        CHECK(jlen > 10 && std::string(cfg_json).find("compiled_profile") != std::string::npos,
              "drex_get_compiled_config returned invalid JSON");

        drex_runtime_t* ch = drex_create_ex("", 64, 2, "q8_0", 0);
        CHECK(ch != nullptr, "drex_create_ex returned null");
        CHECK(drex_load_model(ch, tmp_dir.string().c_str()) == 0, drex_last_error(ch));

        uint64_t flat[5] = {1, 5, 9, 2, 11};
        size_t   lens[2] = {3, 2};
        uint64_t out_toks[8]{};
        size_t   out_lens[2]{};
        CHECK(drex_generate_batch(ch, flat, lens, 2, 4, 0.0f, out_toks, out_lens) == 0, drex_last_error(ch));
        CHECK(out_lens[0] == 4 && out_lens[1] == 4, "drex_generate_batch output length mismatch");

        drex_stats_t cst{};
        CHECK(drex_get_stats(ch, &cst) == 0 && cst.prompt_tokens == 5 && cst.generated_tokens == 8,
              "drex_get_stats mismatch");
        drex_destroy(ch);
        std::cout << "[PASS] 19. Expanded C ABI Shared-Lib Interface (drex_create_ex / generate_batch / compiled_config)\n";
    }

    std::filesystem::remove_all(tmp_dir);
}

// Requests that share a batch keep their own sampling settings and seed, and get the tokens they get alone
DREX_TEST(paged_batch_uses_each_requests_sampling, "execution,batching,sampling") {
    const auto dir = std::filesystem::temp_directory_path() / "drex_test_paged_sampling";
    std::filesystem::create_directories(dir);
    {
        std::ofstream cf(dir / "config.json");
        cf << R"({"model_type": "qwen2", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                 "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "max_position_embeddings": 128, "eos_token_id": 999999})";
    }
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> tensors;
    const auto add = [&](const std::string& name, std::vector<std::size_t> shape, bool ones = false) {
        std::size_t n = 1;
        for (const std::size_t d : shape) n *= d;
        std::vector<float> v(n, 1.0f);
        if (!ones) for (auto& x : v) x = dist(rng);
        std::vector<std::uint8_t> raw(n * 4);
        std::memcpy(raw.data(), v.data(), raw.size());
        tensors.emplace_back(name, "F32", std::move(shape), std::move(raw));
    };
    add("model.embed_tokens.weight", {64, 32});
    add("lm_head.weight", {64, 32});
    add("model.norm.weight", {32}, true);
    const std::string l = "model.layers.0.";
    add(l + "input_layernorm.weight", {32}, true);
    add(l + "post_attention_layernorm.weight", {32}, true);
    for (const char* w : {"q_proj", "o_proj"}) add(l + "self_attn." + w + ".weight", {32, 32});
    for (const char* w : {"k_proj", "v_proj"}) add(l + "self_attn." + w + ".weight", {16, 32});
    for (const char* w : {"gate_proj", "up_proj"}) add(l + "mlp." + w + ".weight", {64, 32});
    add(l + "mlp.down_proj.weight", {32, 64});
    write_safetensors(dir / "model.safetensors", tensors);

    RuntimeOptions o;
    o.max_seq_len = 64;
    auto owner = std::make_unique<DrexRuntime>(o);
    DrexRuntime& rt = *owner;
    CHECK(rt.load_model(dir).has_value(), "load mini model");

    std::vector<SamplingParams> sampling(4);
    sampling[1].temperature = 5.0f; sampling[1].top_k = 64; sampling[1].top_p = 1.0f; sampling[1].seed = 7;
    sampling[2] = sampling[1]; sampling[2].seed = 8;
    sampling[3].repeat_penalty = 5.0f;
    const std::vector<std::vector<std::size_t>> prompts{{1, 5, 9}, {2, 11, 17, 23}, {2, 11, 17, 23}, {7, 14}};
    const std::size_t steps = 12;
    const auto run = [&](const std::vector<std::size_t>& who) {
        PagedKVCache kv(1, 1, 16, 32, 8);
        std::vector<std::uint64_t> ids;
        std::vector<std::size_t> tokens, lens, past(who.size(), 0);
        std::vector<SamplingParams> sp;
        for (const std::size_t i : who) {
            ids.push_back(i + 1);
            t.expect(kv.allocate_sequence(i + 1) && kv.reserve_tokens(i + 1, prompts[i].size()), "KV blocks");
            tokens.insert(tokens.end(), prompts[i].begin(), prompts[i].end());
            lens.push_back(prompts[i].size());
            sp.push_back(sampling[i]);
        }
        std::vector<std::vector<std::size_t>> out(who.size());
        for (std::size_t s = 0; s < steps; ++s) {
            PagedKVCache::PagedBatchView view;
            t.expect(kv.build_batch_view(ids, lens, past, view), "batch view");
            auto next = rt.forward_paged_batch(tokens, view.seq_lens, view.past_lens, view.block_tables, view.max_blocks_per_seq, kv, sp);
            t.expect(next.has_value() && next->size() == who.size(), "paged step");
            if (!next || next->size() != who.size()) return out;
            tokens = *next;
            for (std::size_t b = 0; b < who.size(); ++b) {
                out[b].push_back(tokens[b]);
                past[b] += lens[b];
                lens[b] = 1;
                t.expect(kv.append_token_slot(ids[b]), "KV slot");
            }
        }
        return out;
    };
    const auto together = run({0, 1, 2, 3});
    for (std::size_t i = 0; i < 4; ++i) t.expect(run({i})[0] == together[i], "request " + std::to_string(i) + " gets the same tokens alone and in the batch");
    t.expect(together[1] != together[2], "different seeds give different samples");
    auto unique = together[3];
    std::sort(unique.begin(), unique.end());
    t.expect(std::unique(unique.begin(), unique.end()) == unique.end(), "the repeat penalty of one request is applied");

    std::vector<SamplingParams> wrong(3);
    PagedKVCache kv(1, 1, 16, 32, 8);
    const std::vector<std::size_t> tok{1, 2}, len{1, 1}, past{0, 0};
    t.expect(!rt.forward_paged_batch(tok, len, past, {}, 0, kv, wrong).has_value(), "a sampling list of the wrong length is refused");
    owner.reset(); // Windows does not delete files that are still mapped
    std::filesystem::remove_all(dir);
}

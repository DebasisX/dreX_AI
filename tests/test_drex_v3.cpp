#include "drex/kernels/cpu/gemm.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/models/decoder.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/execution/c_api.h"
#include "drex/execution/runtime.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace drex;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";              \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

namespace {

// Helper to write a valid binary .safetensors file for zero-copy mmap testing
void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>>& tensors) {
    std::string header = "{";
    std::size_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dtype, shape, bytes] = tensors[i];
        if (i > 0) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (std::size_t s = 0; s < shape.size(); ++s) {
            if (s > 0) header += ",";
            header += std::to_string(shape[s]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes.size()) + "]}";
        offset += bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header.push_back(' ');

    std::ofstream out(path, std::ios::binary);
    std::uint64_t hlen = header.size();
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

std::vector<std::uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * sizeof(bf16));
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bf16 b = bf16::from_float(vals[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    HardwareProfile hw = HardwareProfile::probe_live();
    RuntimePlanner planner(hw);
    ThreadPool pool(hw);

    // ------------------------------------------------------------------
    // 1. Test GEMM (M=37, N=131, K=97 non-multiples) + GEMV (M=1) vs FP64
    // ------------------------------------------------------------------
    {
        for (std::size_t M : {std::size_t{1}, std::size_t{37}}) {
            const std::size_t N = 131, K = 97;
            aligned_vector<bf16> A(M * K), W(N * K);
            aligned_vector<float> bias(N), C(M * N);
            for (auto& x : A) x = bf16::from_float(dist(rng));
            for (auto& x : W) x = bf16::from_float(dist(rng));
            for (auto& x : bias) x = dist(rng);

            ops::linear_f32_out(mdspan2d<float>(C.data(), M, N),
                                mdspan2d<const bf16>(A.data(), M, K),
                                mdspan2d<const bf16>(W.data(), N, K),
                                bias.data(), planner, pool);

            double max_err = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t n = 0; n < N; ++n) {
                    double ref = bias[n];
                    for (std::size_t k = 0; k < K; ++k) {
                        ref += static_cast<double>(A[m * K + k].to_float()) *
                               static_cast<double>(W[n * K + k].to_float());
                    }
                    max_err = std::max(max_err, std::abs(ref - static_cast<double>(C[m * N + n])));
                }
            }
            CHECK(max_err < 1e-4, "GEMM/GEMV max_err too high: " + std::to_string(max_err));
        }
        std::cout << "[PASS] 1. Zero-copy A*W^T GEMM & GEMV microkernels (incl. non-multiple tails)\n";
    }

    // ------------------------------------------------------------------
    // 2. Test Fused Gate+Up+SwiGLU vs FP64 reference
    // ------------------------------------------------------------------
    {
        const std::size_t M = 9, N = 73, K = 64;
        aligned_vector<bf16> A(M * K), Wg(N * K), Wu(N * K), Out(M * N);
        for (auto& x : A)  x = bf16::from_float(dist(rng) * 0.5f);
        for (auto& x : Wg) x = bf16::from_float(dist(rng) * 0.5f);
        for (auto& x : Wu) x = bf16::from_float(dist(rng) * 0.5f);

        ops::fused_gate_up_swiglu_bf16(mdspan2d<bf16>(Out.data(), M, N),
                                       mdspan2d<const bf16>(A.data(), M, K),
                                       mdspan2d<const bf16>(Wg.data(), N, K),
                                       mdspan2d<const bf16>(Wu.data(), N, K),
                                       planner, pool);

        double max_err = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t n = 0; n < N; ++n) {
                double g = 0.0, u = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    double av = A[m * K + k].to_float();
                    g += av * Wg[n * K + k].to_float();
                    u += av * Wu[n * K + k].to_float();
                }
                double ref = (g / (1.0 + std::exp(-g))) * u;
                max_err = std::max(max_err, std::abs(ref - Out[m * N + n].to_float()));
            }
        }
        CHECK(max_err < 2e-2, "Fused SwiGLU max_err too high: " + std::to_string(max_err));
        std::cout << "[PASS] 2. Fused Gate+Up+SwiGLU (max_err=" << max_err << ")\n";
    }

    // ------------------------------------------------------------------
    // 3. Test RMSNorm & Fused Residual+RMSNorm
    // ------------------------------------------------------------------
    {
        const std::size_t D = 128;
        aligned_vector<bf16> x(D), d(D), g(D), out(D);
        for (std::size_t i = 0; i < D; ++i) {
            x[i] = bf16::from_float(dist(rng));
            d[i] = bf16::from_float(dist(rng));
            g[i] = bf16::from_float(0.5f + 0.5f * dist(rng));
        }
        aligned_vector<bf16> res_copy = x;
        ops::fused_residual_rms_norm_row_bf16(
            std::span<bf16>(res_copy.data(), D),
            std::span<const bf16>(d.data(), D),
            std::span<const bf16>(g.data(), D),
            std::span<bf16>(out.data(), D), 1e-6f);

        double sq = 0.0;
        std::vector<double> r(D);
        for (std::size_t i = 0; i < D; ++i) {
            r[i] = bf16::from_float(x[i].to_float() + d[i].to_float()).to_float();
            sq += r[i] * r[i];
        }
        double inv = 1.0 / std::sqrt(sq / D + 1e-6);
        double max_err = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
            double ref = r[i] * inv * g[i].to_float();
            max_err = std::max(max_err, std::abs(ref - out[i].to_float()));
        }
        CHECK(max_err < 2e-2, "Fused Residual+RMSNorm max_err too high: " + std::to_string(max_err));
        std::cout << "[PASS] 3. Fused Residual+RMSNorm (max_err=" << max_err << ")\n";
    }

    // ------------------------------------------------------------------
    // 4. Test Online-Softmax Flash-GQA vs Naive FP64 Causal Attention
    // ------------------------------------------------------------------
    {
        const std::size_t seq_q = 6, past = 4, max_seq = 16;
        const std::size_t nh = 4, nkvh = 2, hd = 32;
        aligned_vector<bf16> Q(seq_q * nh * hd), Out(seq_q * nh * hd);
        aligned_vector<bf16> K(nkvh * max_seq * hd), V(nkvh * max_seq * hd);
        for (auto& x : Q) x = bf16::from_float(dist(rng) * 0.5f);
        for (auto& x : K) x = bf16::from_float(dist(rng) * 0.5f);
        for (auto& x : V) x = bf16::from_float(dist(rng) * 0.5f);

        ops::flash_gqa_bf16(
            mdspan2d<bf16>(Out.data(), seq_q, nh * hd),
            mdspan2d<const bf16>(Q.data(), seq_q, nh * hd),
            mdspan3d<const bf16>(K.data(), nkvh, max_seq, hd),
            mdspan3d<const bf16>(V.data(), nkvh, max_seq, hd),
            past, nh, nkvh, hd, planner, pool);

        double scale = 1.0 / std::sqrt(static_cast<double>(hd));
        double max_err = 0.0;
        for (std::size_t h = 0; h < nh; ++h) {
            std::size_t kvh = h / (nh / nkvh);
            for (std::size_t qi = 0; qi < seq_q; ++qi) {
                std::size_t kv_len = past + qi + 1;
                std::vector<double> scores(kv_len);
                double smax = -1e30;
                for (std::size_t t = 0; t < kv_len; ++t) {
                    double dot = 0.0;
                    for (std::size_t d = 0; d < hd; ++d) {
                        dot += Q[qi * nh * hd + h * hd + d].to_float() *
                               K[(kvh * max_seq + t) * hd + d].to_float();
                    }
                    scores[t] = dot * scale;
                    smax = std::max(smax, scores[t]);
                }
                double ssum = 0.0;
                for (auto& s : scores) { s = std::exp(s - smax); ssum += s; }
                for (std::size_t d = 0; d < hd; ++d) {
                    double ref = 0.0;
                    for (std::size_t t = 0; t < kv_len; ++t) {
                        ref += (scores[t] / ssum) * V[(kvh * max_seq + t) * hd + d].to_float();
                    }
                    max_err = std::max(max_err, std::abs(ref - Out[qi * nh * hd + h * hd + d].to_float()));
                }
            }
        }
        CHECK(max_err < 2e-2, "Flash-GQA max_err too high: " + std::to_string(max_err));
        std::cout << "[PASS] 4. Online-Softmax Flash-GQA (max_err=" << max_err << ")\n";
    }

    // ------------------------------------------------------------------
    // 5. Test Heterogeneous P/E-Core Dynamic Work Partitioning
    // ------------------------------------------------------------------
    {
        HardwareProfile hybrid = hw;
        hybrid.cores.clear();
        for (std::uint32_t i = 0; i < 4; ++i) {
            hybrid.cores.push_back(CoreInfo{i % static_cast<std::uint32_t>(hw.logical_cores),
                                            0, (i < 2 ? CoreKind::Performance : CoreKind::Efficiency),
                                            (i < 2 ? 1.0 : 0.5)});
        }
        ThreadPool hybrid_pool(hybrid);
        constexpr std::size_t ITEMS = 4096;
        std::vector<std::atomic<int>> hits(ITEMS);
        for (auto& h : hits) h.store(0);

        hybrid_pool.parallel_for(ITEMS, 16, 4, [&](std::size_t b, std::size_t e, std::size_t) {
            for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
        });
        for (std::size_t i = 0; i < ITEMS; ++i) {
            CHECK(hits[i].load() == 1, "Hybrid P/E scheduler missed or duplicated item " + std::to_string(i));
        }
        std::cout << "[PASS] 5. Heterogeneous P/E-Core Dynamic Weighted Scheduler\n";
    }

    // ------------------------------------------------------------------
    // 6. Test Zero-Copy Mmap Safetensors + Full End-to-End Qwen2.5 Model
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 7. Test Qwen3-MoE (QK-Norm + Packed 3D MoE Experts + Shared Expert)
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 8. Test Qwen3.5 / 3.6 / 3.8 Hybrid (Gated DeltaNet + Gated Full Attn + Zero-Centered RMSNorm)
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 9. Test Qwen2.5-VL Multimodal (ViT + 2D RoPE + Patch Merger + 3D M-RoPE)
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 10. Test SIMD GELU Kernel & GeluFfn Component (Qwen3.6 / Qwen2-VL Vision)
    // ------------------------------------------------------------------
    {
        const std::size_t M = 5, D = 32, I = 64;
        aligned_vector<bf16> X(M * D), W1(I * D), W2(D * I), Out(M * D);
        aligned_vector<float> B1(I), B2(D);
        for (auto& x : X)  x = bf16::from_float(dist(rng));
        for (auto& x : W1) x = bf16::from_float(dist(rng) * 0.3f);
        for (auto& x : W2) x = bf16::from_float(dist(rng) * 0.3f);
        for (auto& x : B1) x = dist(rng) * 0.1f;
        for (auto& x : B2) x = dist(rng) * 0.1f;

        GeluFfn gelu_ffn(GeluWeights{
            mdspan2d<const bf16>(W1.data(), I, D), B1.data(),
            mdspan2d<const bf16>(W2.data(), D, I), B2.data()
        });
        FfnScratch scratch;
        gelu_ffn.forward(mdspan2d<const bf16>(X.data(), M, D),
                         mdspan2d<bf16>(Out.data(), M, D), scratch, planner, pool);

        double max_err = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            std::vector<double> mid(I);
            for (std::size_t i = 0; i < I; ++i) {
                double s = B1[i];
                for (std::size_t k = 0; k < D; ++k) s += X[m * D + k].to_float() * W1[i * D + k].to_float();
                mid[i] = 0.5 * s * (1.0 + std::tanh(0.7978845608028654 * (s + 0.044715 * s * s * s)));
            }
            for (std::size_t d = 0; d < D; ++d) {
                double s = B2[d];
                for (std::size_t i = 0; i < I; ++i) s += mid[i] * W2[d * I + i].to_float();
                max_err = std::max(max_err, std::abs(s - Out[m * D + d].to_float()));
            }
        }
        CHECK(max_err < 2e-2, "GeluFfn max_err too high: " + std::to_string(max_err));
        std::cout << "[PASS] 10. SIMD GELU Kernel & GeluFfn Component (max_err=" << max_err << ")\n";
    }

    // ------------------------------------------------------------------
    // 11. Test Zero-Copy Quantized Formats (INT8 Scaled, FP8 E4M3, GGUF Q8_0)
    // ------------------------------------------------------------------
    {
        const std::size_t M = 3, N = 16, K = 32;
        aligned_vector<bf16> A(M * K);
        for (auto& x : A) x = bf16::from_float(dist(rng));

        // INT8 per-tensor scaled
        std::vector<std::int8_t> w_i8(N * K);
        for (std::size_t i = 0; i < N * K; ++i) w_i8[i] = static_cast<std::int8_t>((i % 15) - 7);
        const float sc = 0.05f;
        QuantLinearWeight qw_i8 = QuantLinearWeight::from_int8(w_i8.data(), N, K, sc);
        aligned_vector<float> C_i8(M * N);
        ops::linear_quant_f32_out(mdspan2d<float>(C_i8.data(), M, N),
                                  mdspan2d<const bf16>(A.data(), M, K), qw_i8, nullptr, planner, pool);
        double err_i8 = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * (w_i8[n * K + k] * sc);
                err_i8 = std::max(err_i8, std::abs(ref - C_i8[m * N + n]));
            }
        }
        CHECK(err_i8 < 1e-4, "INT8 scaled linear error: " + std::to_string(err_i8));

        // GGUF v3 binary mmap + Q8_0 zero-copy test
        auto tmp_gguf = std::filesystem::temp_directory_path() / "drex_v3_test_q8.gguf";
        {
            std::ofstream gf(tmp_gguf, std::ios::binary);
            gf.write("GGUF", 4);
            std::uint32_t ver = 3; gf.write(reinterpret_cast<const char*>(&ver), 4);
            std::uint64_t n_t = 1, n_kv = 0;
            gf.write(reinterpret_cast<const char*>(&n_t), 8);
            gf.write(reinterpret_cast<const char*>(&n_kv), 8);
            std::string tname = "test.weight";
            std::uint64_t nlen = tname.size();
            gf.write(reinterpret_cast<const char*>(&nlen), 8);
            gf.write(tname.data(), static_cast<std::streamsize>(nlen));
            std::uint32_t ndims = 2; gf.write(reinterpret_cast<const char*>(&ndims), 4);
            std::uint64_t ne0 = K, ne1 = N; // GGUF stores inner dim first!
            gf.write(reinterpret_cast<const char*>(&ne0), 8);
            gf.write(reinterpret_cast<const char*>(&ne1), 8);
            std::uint32_t gtype = static_cast<std::uint32_t>(GgmlType::Q8_0);
            std::uint64_t roff = 0;
            gf.write(reinterpret_cast<const char*>(&gtype), 4);
            gf.write(reinterpret_cast<const char*>(&roff), 8);
            std::size_t pos = static_cast<std::size_t>(gf.tellp());
            std::size_t pad = ((pos + 31) & ~std::size_t(31)) - pos;
            for (std::size_t p = 0; p < pad; ++p) gf.put('\0');

            // Write N blocks of Q8_0 (34B each: fp16 scale = 0x3C00 (1.0f) + 32 int8)
            std::uint16_t one_fp16 = 0x3C00u;
            for (std::size_t n = 0; n < N; ++n) {
                gf.write(reinterpret_cast<const char*>(&one_fp16), 2);
                gf.write(reinterpret_cast<const char*>(w_i8.data() + n * K), 32);
            }
        }
        {
            auto garch = GgufArchive::open(tmp_gguf);
            CHECK(garch.has_value(), "GgufArchive::open failed");
            auto gtv = garch->get("test.weight");
            CHECK(gtv.has_value() && gtv->shape[0] == N && gtv->shape[1] == K, "GGUF shape mismatch");
            auto qw_q8 = QuantLinearWeight::from_gguf(*gtv);
            CHECK(qw_q8.has_value(), "QuantLinearWeight::from_gguf failed");
            aligned_vector<float> C_q8(M * N);
            ops::linear_quant_f32_out(mdspan2d<float>(C_q8.data(), M, N),
                                      mdspan2d<const bf16>(A.data(), M, K), *qw_q8, nullptr, planner, pool);
            double err_q8 = 0.0, max_ref = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * static_cast<double>(w_i8[n * K + k]);
                    err_q8 = std::max(err_q8, std::abs(ref - C_q8[m * N + n]));
                    max_ref = std::max(max_ref, std::abs(ref));
                }
            }
            // linear_quant_f32_out uses the same integer act-Q8 kernels as linear_quant_bf16_out and the greedy LM
            // head (llama.cpp semantics), so activations are rounded to 8 bits per 32-block: relative tolerance.
            CHECK(err_q8 < 1e-2 * std::max(1.0, max_ref), "GGUF Q8_0 linear error: " + std::to_string(err_q8) +
                                                              " (max |ref| " + std::to_string(max_ref) + ")");
        }
        std::filesystem::remove(tmp_gguf);
        std::cout << "[PASS] 11. Zero-copy Quantized Kernels (INT8 Scaled & GGUF Q8_0 mmap)\n";
    }

    // ------------------------------------------------------------------
    // 12. Test Qwen-Image-2.1 Unified Pipeline: T2I, I2I, and OmniEdit + Prefix KV-Cache + RGBA PAM/PPM
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 13. Test Vectorized Q4_0 / Q4_K / Q6_K + Fused QKV + Batch Argmax vs FP64
    // ------------------------------------------------------------------
    {
        const std::size_t M = 5, N = 20, K = 256;
        aligned_vector<bf16> A(M * K);
        for (auto& x : A) x = bf16::from_float(dist(rng));

        // 13a) Q4_0 (18B / 32 elems)
        std::vector<std::uint8_t> q4_buf(N * (K / 32) * 18);
        const std::uint16_t half_fp16 = 0x3800u; // 0.5f in IEEE FP16
        for (std::size_t n = 0; n < N; ++n) {
            for (std::size_t b = 0; b < K / 32; ++b) {
                std::uint8_t* bp = q4_buf.data() + (n * (K / 32) + b) * 18;
                std::memcpy(bp, &half_fp16, 2);
                for (int j = 0; j < 16; ++j) {
                    std::uint8_t lo = static_cast<std::uint8_t>((n + b + j) & 0x0Fu);
                    std::uint8_t hi = static_cast<std::uint8_t>((n * 3 + b + j) & 0x0Fu);
                    bp[2 + j] = static_cast<std::uint8_t>(lo | (hi << 4));
                }
            }
        }
        QuantLinearWeight qw_q4(WeightFormat::GGUF_Q4_0, q4_buf.data(), N, K);
        aligned_vector<float> C_q4(M * N);
        ops::linear_quant_f32_out(mdspan2d<float>(C_q4.data(), M, N),
                                  mdspan2d<const bf16>(A.data(), M, K), qw_q4, nullptr, planner, pool);
        double err_q4 = 0.0, err_q4_ref = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (std::size_t b = 0; b < K / 32; ++b) {
                    const std::uint8_t* bp = q4_buf.data() + (n * (K / 32) + b) * 18;
                    for (int j = 0; j < 16; ++j) {
                        int v0 = static_cast<int>(bp[2 + j] & 0x0Fu) - 8;
                        int v1 = static_cast<int>(bp[2 + j] >> 4) - 8;
                        ref += A[m * K + b * 32 + j].to_float() * (0.5 * v0);
                        ref += A[m * K + b * 32 + 16 + j].to_float() * (0.5 * v1);
                    }
                }
                err_q4 = std::max(err_q4, std::abs(ref - C_q4[m * N + n]));
                err_q4_ref = std::max(err_q4_ref, std::abs(ref));
            }
        }
        // act-Q8 formats: linear_quant_f32_out rounds activations to 8 bits per 32-block (same kernels as the
        // hidden-layer and greedy LM-head paths, llama.cpp semantics) -> relative tolerance against FP64.
        CHECK(err_q4 < 1e-2 * std::max(1.0, err_q4_ref), "Q4_0 vectorized linear error: " + std::to_string(err_q4));

        // 13b) Q4_K (144B / 256 elems) vs exact FP64 scalar reference
        std::vector<std::uint8_t> q4k_buf(N * 144, 0);
        const std::uint16_t scale_fp16 = 0x2C00u; // 0.0625f
        const std::uint16_t min_fp16   = 0x2800u; // 0.03125f
        for (std::size_t n = 0; n < N; ++n) {
            std::uint8_t* bp = q4k_buf.data() + n * 144;
            std::memcpy(bp, &scale_fp16, 2);
            std::memcpy(bp + 2, &min_fp16, 2);
            for (int i = 0; i < 12; ++i) bp[4 + i] = static_cast<std::uint8_t>((n + i + 1) & 0x3Fu);
            for (int i = 0; i < 128; ++i) bp[16 + i] = static_cast<std::uint8_t>((n * 7 + i * 5) & 0xFFu);
        }
        QuantLinearWeight qw_q4k(WeightFormat::GGUF_Q4_K, q4k_buf.data(), N, K);
        aligned_vector<float> C_q4k(M * N);
        ops::linear_quant_f32_out(mdspan2d<float>(C_q4k.data(), M, N),
                                  mdspan2d<const bf16>(A.data(), M, K), qw_q4k, nullptr, planner, pool);
        double err_q4k = 0.0, err_q4k_ref = 0.0;
        for (std::size_t n = 0; n < N; ++n) {
            const std::uint8_t* bp = q4k_buf.data() + n * 144;
            const std::uint8_t* sc = bp + 4;
            const std::uint8_t* qs = bp + 16;
            std::vector<double> w_exact(K);
            int is = 0;
            for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                std::uint8_t sc1, m1, sc2, m2;
                ops::detail::unpack_q4k_scale_min(sc, is + 0, sc1, m1);
                ops::detail::unpack_q4k_scale_min(sc, is + 1, sc2, m2);
                double d1 = 0.0625 * sc1, min1 = 0.03125 * m1;
                double d2 = 0.0625 * sc2, min2 = 0.03125 * m2;
                for (int l = 0; l < 32; ++l) {
                    w_exact[j + l]      = d1 * (qs[l] & 0x0Fu) - min1;
                    w_exact[j + 32 + l] = d2 * (qs[l] >> 4)    - min2;
                }
            }
            for (std::size_t m = 0; m < M; ++m) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * w_exact[k];
                err_q4k = std::max(err_q4k, std::abs(ref - C_q4k[m * N + n]));
                err_q4k_ref = std::max(err_q4k_ref, std::abs(ref));
            }
        }
        // act-Q8 formats: linear_quant_f32_out rounds activations to 8 bits per 32-block (same kernels as the
        // hidden-layer and greedy LM-head paths, llama.cpp semantics) -> relative tolerance against FP64.
        CHECK(err_q4k < 1e-2 * std::max(1.0, err_q4k_ref), "Q4_K vectorized linear error: " + std::to_string(err_q4k));

        // 13c) Q6_K (210B / 256 elems) vs exact FP64 scalar reference
        std::vector<std::uint8_t> q6k_buf(N * 210, 0);
        for (std::size_t n = 0; n < N; ++n) {
            std::uint8_t* bp = q6k_buf.data() + n * 210;
            for (int i = 0; i < 128; ++i) bp[i] = static_cast<std::uint8_t>((n * 3 + i) & 0xFFu);
            for (int i = 0; i < 64; ++i)  bp[128 + i] = static_cast<std::uint8_t>((n + i * 5) & 0xFFu);
            for (int i = 0; i < 16; ++i)  bp[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>((i % 7) - 3));
            std::memcpy(bp + 208, &scale_fp16, 2);
        }
        QuantLinearWeight qw_q6k(WeightFormat::GGUF_Q6_K, q6k_buf.data(), N, K);
        aligned_vector<float> C_q6k(M * N);
        ops::linear_quant_f32_out(mdspan2d<float>(C_q6k.data(), M, N),
                                  mdspan2d<const bf16>(A.data(), M, K), qw_q6k, nullptr, planner, pool);
        double err_q6k = 0.0, err_q6k_ref = 0.0;
        for (std::size_t n = 0; n < N; ++n) {
            const std::uint8_t* bp = q6k_buf.data() + n * 210;
            const std::uint8_t* ql = bp;
            const std::uint8_t* qh = bp + 128;
            const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(bp + 192);
            std::vector<double> w_exact(K);
            for (int h = 0; h < 256; h += 128, ql += 64, qh += 32, sc += 8) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    w_exact[h + l + 0]  = 0.0625 * sc[is + 0] * q1;
                    w_exact[h + l + 32] = 0.0625 * sc[is + 2] * q2;
                    w_exact[h + l + 64] = 0.0625 * sc[is + 4] * q3;
                    w_exact[h + l + 96] = 0.0625 * sc[is + 6] * q4;
                }
            }
            for (std::size_t m = 0; m < M; ++m) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * w_exact[k];
                err_q6k = std::max(err_q6k, std::abs(ref - C_q6k[m * N + n]));
                err_q6k_ref = std::max(err_q6k_ref, std::abs(ref));
            }
        }
        // act-Q8 formats: linear_quant_f32_out rounds activations to 8 bits per 32-block (same kernels as the
        // hidden-layer and greedy LM-head paths, llama.cpp semantics) -> relative tolerance against FP64.
        CHECK(err_q6k < 1e-2 * std::max(1.0, err_q6k_ref), "Q6_K vectorized linear error: " + std::to_string(err_q6k));

        // 13d) Batch Argmax consistency vs C_q4
        std::vector<std::size_t> batch_ids(M);
        ops::linear_batch_argmax_quant(mdspan2d<const bf16>(A.data(), M, K), batch_ids, qw_q4, planner, pool);
        for (std::size_t m = 0; m < M; ++m) {
            std::size_t ref_best = 0;
            for (std::size_t n = 1; n < N; ++n) {
                if (C_q4[m * N + n] > C_q4[m * N + ref_best]) ref_best = n;
            }
            CHECK(batch_ids[m] == ref_best, "Batch argmax mismatch at row " + std::to_string(m));
        }
        std::cout << "[PASS] 13. Vectorized Q4_0 / Q4_K / Q6_K Microkernels & Batch Argmax (err_q4=" << err_q4 << ")\n";
    }

    // ------------------------------------------------------------------
    // 14 & 15. Test Standalone GGUF Q4_0 Qwen2Model + Speculative Decoding (Draft-Model & N-Gram!)
    // ------------------------------------------------------------------
    {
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
        {
            DrexRuntime rt_gguf(RuntimeOptions{"", 64, true});
            CHECK(rt_gguf.load_model(gguf_path).has_value(), "Standalone GGUF load_model failed");
            std::vector<std::size_t> seq3 = {4, 12, 29};
            auto lf = rt_gguf.forward_logits(seq3);
            CHECK(lf.has_value(), "GGUF forward_logits failed");
            rt_gguf.reset();
            CHECK(rt_gguf.prefill(std::vector<std::size_t>{4, 12}).has_value(), "GGUF prefill failed");
            auto li = rt_gguf.forward_logits(std::vector<std::size_t>{29});
            CHECK(li.has_value(), "GGUF incremental failed");
            double max_diff = 0.0;
            for (std::size_t i = 0; i < cfg.vocab_size; ++i)
                max_diff = std::max(max_diff, static_cast<double>(std::abs((*lf)[i] - (*li)[i])));
            CHECK(max_diff < 5e-3, "GGUF Q4_0 prefill/decode KV mismatch: " + std::to_string(max_diff));
            std::cout << "[PASS] 14. Standalone Zero-Copy GGUF Q4_0 Qwen2Model E2E (max_diff=" << max_diff << ")\n";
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
            CHECK(spec_stats.draft_proposed > 0 && spec_stats.verify_steps > 0, "Speculative drafter was never invoked!");

            std::cout << "[PASS] 15. Lossless Speculative Decoding (Q4_0->BF16 accepted="
                      << spec_stats.draft_accepted << "/" << spec_stats.draft_proposed
                      << ", bit-exact match with greedy baseline!)\n";
        }

        std::filesystem::remove_all(tmp_dir);
    }

    // ------------------------------------------------------------------
    // 16. Pack-B (BF16_PACKED / F32_PACKED) & Universal FP32 -> BF16 / Q8_0 / Q4_0
    // ------------------------------------------------------------------
    {
        const std::size_t M = 6, N = 76, K = 64; // non-multiple N=76 tests packed tail panel
        aligned_vector<bf16> A(M * K);
        std::vector<float> W_f32(N * K);
        for (auto& x : A) x = bf16::from_float(dist(rng) * 0.4f);
        for (auto& x : W_f32) x = dist(rng) * 0.4f;

        QuantLinearWeight raw_f32 = QuantLinearWeight::from_f32(W_f32.data(), N, K);
        std::vector<aligned_vector<std::uint8_t>> arena;

        QuantLinearWeight w_bf16_p4 = convert_and_pack_weight(raw_f32, WeightFormat::BF16, true, arena, &pool, 4);
        QuantLinearWeight w_bf16_p8 = convert_and_pack_weight(raw_f32, WeightFormat::BF16, true, arena, &pool, 8);
        QuantLinearWeight w_f32_p8  = convert_and_pack_weight(raw_f32, WeightFormat::F32,  true, arena, &pool, 8);
        QuantLinearWeight w_q8      = convert_and_pack_weight(raw_f32, WeightFormat::GGUF_Q8_0, false, arena, &pool);
        QuantLinearWeight w_q4      = convert_and_pack_weight(raw_f32, WeightFormat::GGUF_Q4_0, false, arena, &pool);

        CHECK(w_bf16_p4.format == WeightFormat::BF16_PACKED && w_bf16_p8.format == WeightFormat::BF16_PACKED, "Pack-B BF16 format mismatch");
        CHECK(w_f32_p8.format == WeightFormat::F32_PACKED, "Pack-B F32 format mismatch");
        CHECK(w_q8.format == WeightFormat::GGUF_Q8_0 && w_q4.format == WeightFormat::GGUF_Q4_0, "FP32->Q8_0/Q4_0 mismatch");

        aligned_vector<float> C_f32p(M * N), C_b16p4(M * N), C_q8(M * N), C_q4(M * N);
        aligned_vector<bf16>  C_b16p8(M * N);
        ops::linear_quant_f32_out(mdspan2d<float>(C_f32p.data(), M, N),  mdspan2d<const bf16>(A.data(), M, K), w_f32_p8,  nullptr, planner, pool);
        ops::linear_quant_f32_out(mdspan2d<float>(C_b16p4.data(), M, N), mdspan2d<const bf16>(A.data(), M, K), w_bf16_p4, nullptr, planner, pool);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(C_b16p8.data(), M, N),  mdspan2d<const bf16>(A.data(), M, K), w_bf16_p8, nullptr, planner, pool);
        ops::linear_quant_f32_out(mdspan2d<float>(C_q8.data(), M, N),    mdspan2d<const bf16>(A.data(), M, K), w_q8,      nullptr, planner, pool);
        ops::linear_quant_f32_out(mdspan2d<float>(C_q4.data(), M, N),    mdspan2d<const bf16>(A.data(), M, K), w_q4,      nullptr, planner, pool);

        double err_f32 = 0.0, err_b16 = 0.0, err_b16_p8 = 0.0, err_q8 = 0.0, err_q4 = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            for (std::size_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * static_cast<double>(W_f32[n * K + k]);
                err_f32    = std::max(err_f32,    std::abs(ref - C_f32p[m * N + n]));
                err_b16    = std::max(err_b16,    std::abs(ref - C_b16p4[m * N + n]));
                err_b16_p8 = std::max(err_b16_p8, std::abs(ref - C_b16p8[m * N + n].to_float()));
                err_q8     = std::max(err_q8,     std::abs(ref - C_q8[m * N + n]));
                err_q4     = std::max(err_q4,     std::abs(ref - C_q4[m * N + n]));
            }
        }
        CHECK(err_f32 < 1e-4, "F32_PACKED accuracy error");
        CHECK(err_b16 < 0.05 && err_b16_p8 < 0.08, "BF16_PACKED accuracy error");
        CHECK(err_q8 < 0.08 && err_q4 < 0.65, "FP32->Q8_0/Q4_0 conversion error");
        std::cout << "[PASS] 16. Pack-B (BF16/F32 NR=4,8) & FP32->BF16/Q8_0/Q4_0 (err_f32=" << err_f32 << ", err_q8=" << err_q8 << ")\n";
    }

    // ------------------------------------------------------------------
    // 17. Zero-Idle Always-Active P:E Work-Stealing ThreadPool Stress Test
    // ------------------------------------------------------------------
    {
        HardwareProfile steal_hw = hw;
        steal_hw.no_sleep = true;
        if (steal_hw.cores.size() >= 2) {
            steal_hw.cores[1].kind = CoreKind::Efficiency;
            steal_hw.cores[1].speed_weight = 0.4;
        }
        ThreadPool active_pool(steal_hw);
        CHECK(active_pool.no_sleep(), "no_sleep mode should stay active");

        constexpr std::size_t kItems = 256;
        std::vector<std::atomic<int>> counts(kItems);
        for (auto& c : counts) c.store(0, std::memory_order_relaxed);
        std::atomic<std::size_t> max_wid{0};

        active_pool.parallel_for_static(kItems, 4, active_pool.num_workers(),
            [&](std::size_t b, std::size_t e, std::size_t wid) {
                std::size_t prev = max_wid.load(std::memory_order_relaxed);
                while (wid > prev && !max_wid.compare_exchange_weak(prev, wid)) {}
                // Heavy intentional skew on first half to trigger work-stealing from peers
                if (b < kItems / 4) {
                    volatile double acc = 0.0;
                    for (int s = 0; s < 500; ++s) acc += s * 0.001;
                }
                for (std::size_t i = b; i < e; ++i) counts[i].fetch_add(1, std::memory_order_relaxed);
            });

        for (std::size_t i = 0; i < kItems; ++i) {
            CHECK(counts[i].load() == 1, "Work-stealing skipped or duplicated index " + std::to_string(i));
        }
        std::cout << "[PASS] 17. Zero-Idle Always-Active P:E Work-Stealing ThreadPool (256/256 exact)\n";
    }

    // ------------------------------------------------------------------
    // 18 & 20. Full Batched (B=3) Inference + Pack-B/FP32 Conversion + C API
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 20. Batched (B=2) Qwen-Image-2.1 T2I Pipeline Verification
    // ------------------------------------------------------------------
    {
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

    // ------------------------------------------------------------------
    // 21. VNNI-2 (BF16_VNNI2) & VNNI-4 (Q8_VNNI4) Kernels + E2E Runtime
    // ------------------------------------------------------------------
    {
        for (std::size_t K_dim : {std::size_t{63}, std::size_t{128}}) {
            const std::size_t M = 7, N = 77;
            aligned_vector<bf16> A(M * K_dim);
            aligned_vector<bf16> W_bf16(N * K_dim);
            for (auto& x : A)      x = bf16::from_float(dist(rng) * 0.4f);
            for (auto& x : W_bf16) x = bf16::from_float(dist(rng) * 0.4f);

            QuantLinearWeight raw_b16(mdspan2d<const bf16>(W_bf16.data(), N, K_dim));
            std::vector<aligned_vector<std::uint8_t>> arena;
            QuantLinearWeight v2_8  = convert_and_pack_weight(raw_b16, WeightFormat::BF16_VNNI2, true, arena, &pool, 8);
            QuantLinearWeight v2_16 = convert_and_pack_weight(raw_b16, WeightFormat::BF16_VNNI2, true, arena, &pool, 16);
            CHECK(v2_8.format == WeightFormat::BF16_VNNI2 && v2_16.format == WeightFormat::BF16_VNNI2, "BF16_VNNI2 format mismatch");

            aligned_vector<float> C8(M * N), C16(M * N), C1_8(N), C1_16(N);
            ops::linear_quant_f32_out(mdspan2d<float>(C8.data(), M, N),    mdspan2d<const bf16>(A.data(), M, K_dim), v2_8,  nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C16.data(), M, N),   mdspan2d<const bf16>(A.data(), M, K_dim), v2_16, nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C1_8.data(), 1, N),  mdspan2d<const bf16>(A.data(), 1, K_dim), v2_8,  nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C1_16.data(), 1, N), mdspan2d<const bf16>(A.data(), 1, K_dim), v2_16, nullptr, planner, pool);

            double err_v2 = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (std::size_t k = 0; k < K_dim; ++k) ref += A[m * K_dim + k].to_float() * W_bf16[n * K_dim + k].to_float();
                    err_v2 = std::max(err_v2, std::abs(ref - C8[m * N + n]));
                    err_v2 = std::max(err_v2, std::abs(ref - C16[m * N + n]));
                    if (m == 0) {
                        err_v2 = std::max(err_v2, std::abs(ref - C1_8[n]));
                        err_v2 = std::max(err_v2, std::abs(ref - C1_16[n]));
                    }
                }
            }
            CHECK(err_v2 < 1e-4, "BF16_VNNI2 numerical error too high");
        }

        // Q8_VNNI4 (NR=8 & NR=16) vs GGUF_Q8_0 & FP64 reference
        {
            const std::size_t M = 7, N = 77, K_q = 128;
            aligned_vector<bf16> A(M * K_q);
            std::vector<float> W_f32(N * K_q);
            for (auto& x : A)     x = bf16::from_float(dist(rng) * 0.4f);
            for (auto& x : W_f32) x = dist(rng) * 0.4f;

            QuantLinearWeight raw_f32 = QuantLinearWeight::from_f32(W_f32.data(), N, K_q);
            std::vector<aligned_vector<std::uint8_t>> arena;
            QuantLinearWeight q8_rm = convert_and_pack_weight(raw_f32, WeightFormat::GGUF_Q8_0, false, arena, &pool);
            QuantLinearWeight v4_8  = convert_and_pack_weight(q8_rm,   WeightFormat::Q8_VNNI4,  true,  arena, &pool, 8);
            QuantLinearWeight v4_16 = convert_and_pack_weight(raw_f32, WeightFormat::Q8_VNNI4,  true,  arena, &pool, 16);
            CHECK(v4_8.format == WeightFormat::Q8_VNNI4 && v4_16.format == WeightFormat::Q8_VNNI4, "Q8_VNNI4 format mismatch");

            aligned_vector<float> C_rm(M * N), C_v4_8(M * N), C_v4_16(M * N), C1_16(N);
            ops::linear_quant_f32_out(mdspan2d<float>(C_rm.data(), M, N),    mdspan2d<const bf16>(A.data(), M, K_q), q8_rm, nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C_v4_8.data(), M, N),  mdspan2d<const bf16>(A.data(), M, K_q), v4_8,  nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C_v4_16.data(), M, N), mdspan2d<const bf16>(A.data(), M, K_q), v4_16, nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(C1_16.data(), 1, N),   mdspan2d<const bf16>(A.data(), 1, K_q), v4_16, nullptr, planner, pool);

            double max_diff_q8 = 0.0, max_err_fp64 = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t n = 0; n < N; ++n) {
                    max_diff_q8 = std::max(max_diff_q8, std::abs(static_cast<double>(C_rm[m * N + n]) - C_v4_8[m * N + n]));
                    max_diff_q8 = std::max(max_diff_q8, std::abs(static_cast<double>(C_rm[m * N + n]) - C_v4_16[m * N + n]));
                    if (m == 0) max_diff_q8 = std::max(max_diff_q8, std::abs(static_cast<double>(C_rm[n]) - C1_16[n]));
                    double ref = 0.0;
                    for (std::size_t k = 0; k < K_q; ++k) ref += A[m * K_q + k].to_float() * static_cast<double>(W_f32[n * K_q + k]);
                    max_err_fp64 = std::max(max_err_fp64, std::abs(ref - C_v4_16[m * N + n]));
                }
            }
            CHECK(max_diff_q8 < 5e-2 && max_err_fp64 < 0.08, "Q8_VNNI4 numerical discrepancy vs Q8_0 / FP64");

            // E2E Runtime B=1 vs B=3 on FP32 dense model loaded as bf16_vnni2 & q8_vnni4
            auto tmp_dir = std::filesystem::temp_directory_path() / "drex_v3_test_vnni_pack";
            std::filesystem::create_directories(tmp_dir);
            {
                ModelConfig mc;
                mc.model_type = "qwen2"; mc.vocab_size = 64; mc.hidden_size = 32;
                mc.intermediate_size = 64; mc.num_hidden_layers = 2;
                mc.num_attention_heads = 2; mc.num_key_value_heads = 1; mc.head_dim = 16;
                mc.max_position_embeddings = 128; mc.eos_token_ids = {999999};
                {
                    std::ofstream cf(tmp_dir / "config.json");
                    cf << "{\"model_type\":\"qwen2\",\"vocab_size\":64,\"hidden_size\":32,"
                       << "\"intermediate_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
                       << "\"num_key_value_heads\":1,\"head_dim\":16,\"max_position_embeddings\":128}\n";
                }

                auto rf32 = [&](std::size_t cnt) {
                    std::vector<float> v(cnt);
                    for (auto& x : v) x = dist(rng) * 0.04f;
                    std::vector<std::uint8_t> b(cnt * 4);
                    std::memcpy(b.data(), v.data(), cnt * 4);
                    return b;
                };
                auto of32 = [&](std::size_t cnt) {
                    std::vector<float> v(cnt, 1.0f);
                    std::vector<std::uint8_t> b(cnt * 4);
                    std::memcpy(b.data(), v.data(), cnt * 4);
                    return b;
                };
                std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>> ts;
                ts.emplace_back("model.embed_tokens.weight", "F32", std::vector<std::size_t>{64, 32}, rf32(64 * 32));
                ts.emplace_back("model.norm.weight", "F32", std::vector<std::size_t>{32}, of32(32));
                for (int l = 0; l < 2; ++l) {
                    std::string lp = "model.layers." + std::to_string(l) + ".";
                    ts.emplace_back(lp + "input_layernorm.weight", "F32", std::vector<std::size_t>{32}, of32(32));
                    ts.emplace_back(lp + "post_attention_layernorm.weight", "F32", std::vector<std::size_t>{32}, of32(32));
                    ts.emplace_back(lp + "self_attn.q_proj.weight", "F32", std::vector<std::size_t>{32, 32}, rf32(32 * 32));
                    ts.emplace_back(lp + "self_attn.k_proj.weight", "F32", std::vector<std::size_t>{16, 32}, rf32(16 * 32));
                    ts.emplace_back(lp + "self_attn.v_proj.weight", "F32", std::vector<std::size_t>{16, 32}, rf32(16 * 32));
                    ts.emplace_back(lp + "self_attn.o_proj.weight", "F32", std::vector<std::size_t>{32, 32}, rf32(32 * 32));
                    ts.emplace_back(lp + "mlp.gate_proj.weight", "F32", std::vector<std::size_t>{64, 32}, rf32(64 * 32));
                    ts.emplace_back(lp + "mlp.up_proj.weight",   "F32", std::vector<std::size_t>{64, 32}, rf32(64 * 32));
                    ts.emplace_back(lp + "mlp.down_proj.weight", "F32", std::vector<std::size_t>{32, 64}, rf32(32 * 64));
                }
                write_safetensors(tmp_dir / "model.safetensors", ts);

                for (WeightFormat wf : {WeightFormat::BF16_VNNI2, WeightFormat::Q8_VNNI4}) {
                    RuntimeOptions vo;
                    vo.max_seq_len = 64;
                    vo.runtime_quant = wf;
                    vo.max_batch_size = 3;
                    vo.pack_b = true;
                    DrexRuntime vrt(vo);
                    auto lres = vrt.load_model(tmp_dir);
                    CHECK(lres.has_value(), lres.error().message);
                    std::vector<std::size_t> p0 = {1, 4, 8}, p1 = {2, 5, 9, 13}, p2 = {3, 7};
                    auto g0 = vrt.generate(p0, 4, SamplingParams{});
                    auto g1 = vrt.generate(p1, 4, SamplingParams{});
                    auto g2 = vrt.generate(p2, 4, SamplingParams{});
                    std::vector<std::span<const std::size_t>> bp = {p0, p1, p2};
                    auto gb = vrt.generate_batch(bp, 4, SamplingParams{});
                    CHECK(g0 && g1 && g2 && gb, "VNNI runtime generation failed");
                    CHECK((*gb)[0] == *g0 && (*gb)[1] == *g1 && (*gb)[2] == *g2, "VNNI batched B=3 vs B=1 diverged");
                }
            }
            std::filesystem::remove_all(tmp_dir);
            std::cout << "[PASS] 21. VNNI-2 (BF16_VNNI2) & VNNI-4 (Q8_VNNI4) Kernels + E2E Batching (q8_diff="
                      << max_diff_q8 << ")\n";
        }
    }

    // ------------------------------------------------------------------
    // 22. Multi-Socket NUMA Support (`DREX_NUMA`, Local-First Stealing,
    //     VirtualAllocExNuma/libnuma Allocator & Sharded Weight/KV Pages)
    // ------------------------------------------------------------------
    {
        // A) Simulated 2-socket HardwareProfile -> NUMA-local-first work-stealing
        HardwareProfile numa_hw = hw;
        numa_hw.numa_nodes = 2;
        numa_hw.numa_aware = true;
        for (std::size_t i = 0; i < numa_hw.cores.size(); ++i) {
            numa_hw.cores[i].numa_node = static_cast<std::uint32_t>(i >= numa_hw.cores.size() / 2 ? 1 : 0);
        }
        ThreadPool numa_pool(numa_hw);
        CHECK(numa_pool.numa_aware() && numa_pool.numa_nodes() == 2, "ThreadPool NUMA mode not enabled");

        constexpr std::size_t kItems = 512;
        std::vector<std::atomic<int>> hits(kItems);
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);
        numa_pool.parallel_for_static(kItems, 4, numa_pool.num_workers(),
            [&](std::size_t b, std::size_t e, std::size_t) {
                if (b < kItems / 4) {
                    volatile double s = 0.0;
                    for (int k = 0; k < 400; ++k) s += k * 0.001;
                }
                for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
            });
        for (std::size_t i = 0; i < kItems; ++i) {
            CHECK(hits[i].load() == 1, "NUMA local-first work-stealing missed or duplicated index " + std::to_string(i));
        }

        // B) Explicit node-bound allocation (VirtualAllocExNuma / numa_alloc_onnode)
        std::vector<float, AlignedAllocator<float>> node0_vec(2048, 3.25f, AlignedAllocator<float>(0));
        CHECK((reinterpret_cast<std::uintptr_t>(node0_vec.data()) % 64) == 0, "NUMA node allocation not 64B aligned");
        CHECK(std::abs(node0_vec[0] - 3.25f) < 1e-6f && std::abs(node0_vec[2047] - 3.25f) < 1e-6f,
              "NUMA node allocation read/write check failed");

        // C) Sharded weight conversion + NUMA-first-touched KVCache + NumaBuffer deferred commit
        std::vector<float> wf32(128 * 64, 0.05f);
        QuantLinearWeight qsrc = QuantLinearWeight::from_f32(wf32.data(), 128, 64);
        std::vector<numa::NumaBuffer<std::uint8_t>> numa_arena;
        QuantLinearWeight w_sharded = convert_and_pack_weight(qsrc, WeightFormat::BF16_VNNI2, true, numa_arena, &numa_pool);
        CHECK(w_sharded.format == WeightFormat::BF16_VNNI2 && !numa_arena.empty() && numa_arena[0].size() >= 4096,
              "NUMA-sharded NumaBuffer weight packing failed");

        KVCache kv_numa(2, 2, 128, 32, 2, true);
        kv_numa.numa_first_touch(numa_pool);
        CHECK(kv_numa.batch_size() == 2 && kv_numa.num_layers() == 2, "NUMA KVCache invalid");
        kv_numa.k_layer(1, 1).data_handle()[5 * 32] = bf16::from_float(1.5f);
        CHECK(std::abs(kv_numa.k_layer_const(1, 1).data_handle()[5 * 32].to_float() - 1.5f) < 1e-2f,
              "Deferred NUMA KVCache read/write failed");

        // D) Roofline Ridge-Point & MachineTier classification across LowEnd / MidRange / HighEndServer
        HardwareProfile low_hw = hw;
        low_hw.numa_nodes = 1; low_hw.physical_cores = 2; low_hw.p_core_count = 2; low_hw.e_core_count = 0;
        low_hw.peak_gflops = 60.0; low_hw.vnni_peak_gflops = 90.0; low_hw.mem_bw_gbps = 20.0; low_hw.local_mem_bw_gbps = 20.0;
        low_hw.compute_roofline_metrics();
        CHECK(low_hw.machine_tier == cfg::MachineTier::LowEnd, "Expected LowEnd machine tier");
        CHECK(low_hw.ridge_batch_bf16 == 3, "Expected LowEnd BF16 ridge batch = 3");

        HardwareProfile srv_hw = hw;
        srv_hw.numa_nodes = 2; srv_hw.physical_cores = 64; srv_hw.p_core_count = 64; srv_hw.e_core_count = 0;
        srv_hw.peak_gflops = 8000.0; srv_hw.vnni_peak_gflops = 16000.0; srv_hw.mem_bw_gbps = 400.0; srv_hw.local_mem_bw_gbps = 200.0;
        srv_hw.compute_roofline_metrics();
        CHECK(srv_hw.machine_tier == cfg::MachineTier::HighEndServer, "Expected HighEndServer tier");
        RuntimePlanner srv_plan(srv_hw);
        CHECK(!srv_plan.is_compute_bound(1, 4096, 4096, false), "M=1 GEMV should be memory-bound");
        CHECK(srv_plan.is_compute_bound(64, 4096, 4096, false), "M=64 BF16 GEMM should be compute-bound above ridge");

        std::cout << "[PASS] 22. NUMA NumaBuffer Deferred Commit, KV-Head Sharding, Row-mbind & Roofline Ridge Tiers\n";
    }

    // ------------------------------------------------------------------
    // 23. ARM64 NEON / DotProd / I8MM / SVE / SVE2 ISA, Packing & Roofline
    // ------------------------------------------------------------------
    {
        CHECK(parse_isa_name("sve2") == IsaLevel::SVE2, "Expected SVE2 parse");
        CHECK(parse_isa_name("sve") == IsaLevel::SVE, "Expected SVE parse");
        CHECK(parse_isa_name("neon_i8mm") == IsaLevel::NEON_I8MM, "Expected NEON_I8MM parse");
        CHECK(parse_isa_name("neon_dotprod") == IsaLevel::NEON_DotProd, "Expected NEON_DotProd parse");
        CHECK(std::string(isa_name(IsaLevel::SVE2)) == "sve2", "Expected sve2 isa_name");
        CHECK(IsaLevel::SVE2 < IsaLevel::AVX2_FMA, "ARM ISAs must sort strictly below x86 AVX2_FMA");

        // Verify XOR-0x80 identity used by ARM dotprod/SVE Q8_VNNI4 kernels against (u8 - 128)
        for (int u = 0; u < 256; ++u) {
            const int ref = u - 128;
            const auto xor_s8 = static_cast<std::int8_t>(static_cast<std::uint8_t>(u) ^ 0x80u);
            CHECK(static_cast<int>(xor_s8) == ref, "Q8_VNNI4 XOR-0x80 signed identity mismatch");
        }

        // Verify ARM mobile (NEON DotProd) vs ARMv9 SVE2 (256-bit VL) Roofline scaling
        HardwareProfile mob_arm;
        mob_arm.has_neon = true;
        mob_arm.has_neon_dotprod = true;
        mob_arm.best_isa = IsaLevel::NEON_DotProd;
        mob_arm.physical_cores = 8; mob_arm.p_core_count = 4; mob_arm.e_core_count = 4;
        mob_arm.e_to_p_ratio = 0.45;
        mob_arm.mem_bw_gbps = 51.2;
        mob_arm.compute_roofline_metrics();
        CHECK(mob_arm.peak_gflops > 0.0 && mob_arm.vnni_peak_gflops > mob_arm.peak_gflops,
              "ARM NEON DotProd should boost VNNI/int8 peak over FP");

        HardwareProfile sve2_arm = mob_arm;
        sve2_arm.has_sve = true; sve2_arm.has_sve2 = true; sve2_arm.has_sve_i8mm = true;
        sve2_arm.sve_vl_bits = 256;
        sve2_arm.best_isa = IsaLevel::SVE2;
        sve2_arm.peak_gflops = 0.0; sve2_arm.vnni_peak_gflops = 0.0;
        sve2_arm.compute_roofline_metrics();
        CHECK(sve2_arm.peak_gflops > mob_arm.peak_gflops,
              "256-bit SVE2 should scale peak GFLOP/s above 128-bit NEON");

        std::cout << "[PASS] 23. ARM64 NEON / DotProd / I8MM / SVE / SVE2 ISA, VNNI XOR-0x80 & Roofline\n";
    }

    // ------------------------------------------------------------------
    // 24. Section 1 Kernel Squeeze: Q4_VNNI4 Pack-B, Q5_K VNNI, Extended GGUF & Safetensors 4-bit
    // ------------------------------------------------------------------
    {
        // A) Q4_VNNI4 Pack-B from GGUF_Q4_0 and GGUF_Q4_K (NR=8 & NR=16, M=1 & M=7)
        {
            const std::size_t M = 7, N = 77, K = 256;
            aligned_vector<bf16> A(M * K);
            std::vector<float> W_f32(N * K);
            for (auto& x : A)     x = bf16::from_float(dist(rng) * 0.35f);
            for (auto& x : W_f32) x = dist(rng) * 0.35f;

            QuantLinearWeight raw_f32 = QuantLinearWeight::from_f32(W_f32.data(), N, K);
            std::vector<aligned_vector<std::uint8_t>> arena;
            std::vector<std::uint8_t> raw_q4k(N * (K / 256) * 144);
            for (std::size_t r = 0; r < N; ++r) {
                std::uint8_t* blk = raw_q4k.data() + r * 144;
                for (std::size_t j = 0; j < 144; ++j) blk[j] = static_cast<std::uint8_t>((r * 37 + j * 13 + 5) & 0xFFu);
                blk[0] = 0x1Fu; blk[1] = 0x15u; // d ~= 0.001 (normalized weights ~0.1..0.9, matching Q4_0 scale)
                blk[2] = 0x1Fu; blk[3] = 0x11u; // dmin ~= 0.00025
            }

            QuantLinearWeight rm_q40 = convert_and_pack_weight(raw_f32, WeightFormat::GGUF_Q4_0, false, arena, &pool);
            CHECK(rm_q40.format == WeightFormat::GGUF_Q4_0, "GGUF_Q4_0 conversion mismatch");
            QuantLinearWeight rm_q4k(WeightFormat::GGUF_Q4_K, raw_q4k.data(), N, K);

            for (const QuantLinearWeight* rm_ptr : {&rm_q40, &rm_q4k}) {
                const QuantLinearWeight& rm = *rm_ptr;
                QuantLinearWeight p8  = convert_and_pack_weight(rm, WeightFormat::Q4_VNNI4, true, arena, &pool, 8);
                QuantLinearWeight p16 = convert_and_pack_weight(rm, WeightFormat::Q4_VNNI4, true, arena, &pool, 16);
                CHECK(p8.format == WeightFormat::Q4_VNNI4 && p16.format == WeightFormat::Q4_VNNI4,
                      "Q4_VNNI4 packing format mismatch");

                aligned_vector<float> C_rm(M * N), C_8(M * N), C_16(M * N), C1_8(N), C1_16(N);
                ops::linear_quant_f32_out(mdspan2d<float>(C_rm.data(), M, N),  mdspan2d<const bf16>(A.data(), M, K), rm,  nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C_8.data(), M, N),   mdspan2d<const bf16>(A.data(), M, K), p8,  nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C_16.data(), M, N),  mdspan2d<const bf16>(A.data(), M, K), p16, nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C1_8.data(), 1, N),  mdspan2d<const bf16>(A.data(), 1, K), p8,  nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C1_16.data(), 1, N), mdspan2d<const bf16>(A.data(), 1, K), p16, nullptr, planner, pool);

                double e8 = 0.0, e16 = 0.0, e1_8 = 0.0, e1_16 = 0.0, simd_vs_scalar = 0.0;
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t n = 0; n < N; ++n) {
                        double ref = C_rm[m * N + n];
                        e8  = std::max(e8,  std::abs(ref - static_cast<double>(C_8[m * N + n])));
                        e16 = std::max(e16, std::abs(ref - static_cast<double>(C_16[m * N + n])));
                        simd_vs_scalar = std::max(simd_vs_scalar, static_cast<double>(std::abs(C_8[m * N + n] - C_16[m * N + n])));
                        if (m == 0) {
                            e1_8  = std::max(e1_8,  std::abs(ref - static_cast<double>(C1_8[n])));
                            e1_16 = std::max(e1_16, std::abs(ref - static_cast<double>(C1_16[n])));
                            simd_vs_scalar = std::max(simd_vs_scalar, static_cast<double>(std::abs(C1_8[n] - C1_16[n])));
                        }
                    }
                }
                double max_diff = std::max({e8, e16, e1_8, e1_16});
                CHECK(simd_vs_scalar < 1e-4 && max_diff < 8e-2,
                      "Q4_VNNI4 parity error exceeded tolerance: fmt=" +
                      std::to_string(static_cast<int>(rm.format)) + " s_diff=" + std::to_string(simd_vs_scalar) +
                      " e8=" + std::to_string(e8) + " e16=" + std::to_string(e16) +
                      " e1_8=" + std::to_string(e1_8) + " e1_16=" + std::to_string(e1_16));
            }
        }

        // B) GGUF_Q5_K CPU VNNI/DotProd fast path & Extended GGUF formats
        {
            struct GgufExtCase { GgmlType gtype; WeightFormat fmt; std::size_t d_off; const char* name; };
            const GgufExtCase gcases[] = {
                {GgmlType::Q4_1,    WeightFormat::GGUF_Q4_1,    0,   "Q4_1"},
                {GgmlType::Q5_1,    WeightFormat::GGUF_Q5_1,    0,   "Q5_1"},
                {GgmlType::Q5_K,    WeightFormat::GGUF_Q5_K,    0,   "Q5_K"},
                {GgmlType::Q2_K,    WeightFormat::GGUF_Q2_K,    80,  "Q2_K"},
                {GgmlType::Q3_K,    WeightFormat::GGUF_Q3_K,    108, "Q3_K"},
                {GgmlType::IQ4_NL,  WeightFormat::GGUF_IQ4_NL,  0,   "IQ4_NL"},
                {GgmlType::IQ4_XS,  WeightFormat::GGUF_IQ4_XS,  0,   "IQ4_XS"},
                {GgmlType::IQ3_XXS, WeightFormat::GGUF_IQ3_XXS, 0,   "IQ3_XXS"},
                {GgmlType::IQ2_XXS, WeightFormat::GGUF_IQ2_XXS, 0,   "IQ2_XXS"},
            };
            const std::size_t M = 5, N = 35, K = 256;
            aligned_vector<bf16> A(M * K);
            for (auto& x : A) x = bf16::from_float(dist(rng) * 0.5f);

            for (const auto& gc : gcases) {
                std::size_t be = ggml_block_elements(gc.gtype);
                std::size_t bb = ggml_block_bytes(gc.gtype);
                CHECK(be > 0 && bb > 0 && (K % be) == 0, std::string("Invalid GGUF geometry for ") + gc.name);
                std::size_t nb = K / be;
                std::vector<std::uint8_t> raw(N * nb * bb);
                for (std::size_t r = 0; r < N; ++r) {
                    for (std::size_t bi = 0; bi < nb; ++bi) {
                        std::uint8_t* blk = raw.data() + (r * nb + bi) * bb;
                        for (std::size_t j = 0; j < bb; ++j) {
                            blk[j] = static_cast<std::uint8_t>((r * 41 + bi * 17 + j * 13 + 3) & 0xFFu);
                        }
                        blk[gc.d_off] = 0x1Fu; blk[gc.d_off + 1] = 0x21u; // d ~= 0.01
                        if (gc.fmt == WeightFormat::GGUF_Q4_1 || gc.fmt == WeightFormat::GGUF_Q5_1 ||
                            gc.fmt == WeightFormat::GGUF_Q5_K || gc.fmt == WeightFormat::GGUF_Q2_K) {
                            blk[gc.d_off + 2] = 0x1Fu; blk[gc.d_off + 3] = 0x19u; // dmin/m ~= 0.0025
                        }
                    }
                }
                GgufTensorView gtv{};
                gtv.type      = gc.gtype;
                gtv.shape     = {N, K};
                gtv.ptr       = raw.data();
                gtv.byte_size = raw.size();
                auto qw_res = QuantLinearWeight::from_gguf(gtv);
                CHECK(qw_res.has_value() && qw_res->format == gc.fmt, std::string("from_gguf failed for ") + gc.name);
                QuantLinearWeight qw = *qw_res;

                aligned_vector<float> C_gemm(M * N), C_gemv(N);
                aligned_vector<bf16> B_gemm(M * N), B_gemv(N);
                ops::linear_quant_f32_out(mdspan2d<float>(C_gemm.data(), M, N), mdspan2d<const bf16>(A.data(), M, K), qw, nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C_gemv.data(), 1, N), mdspan2d<const bf16>(A.data(), 1, K), qw, nullptr, planner, pool);
                ops::linear_quant_bf16_out(mdspan2d<bf16>(B_gemm.data(), M, N), mdspan2d<const bf16>(A.data(), M, K), qw, nullptr, planner, pool);
                ops::linear_quant_bf16_out(mdspan2d<bf16>(B_gemv.data(), 1, N), mdspan2d<const bf16>(A.data(), 1, K), qw, nullptr, planner, pool);

                aligned_vector<bf16> row_deq(K);
                std::vector<float> a_f32(K);
                double max_rel = 0.0;
                for (std::size_t r = 0; r < N; ++r) {
                    ops::dequantize_row_to_bf16(qw, r, row_deq.data());
                    double w_sq = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        double w = row_deq[k].to_float();
                        w_sq += w * w;
                    }
                    double w_norm = std::sqrt(w_sq);
                    for (std::size_t m = 0; m < M; ++m) {
                        double x_sq = 0.0, deq_ref = 0.0;
                        for (std::size_t k = 0; k < K; ++k) {
                            a_f32[k] = A[m * K + k].to_float();
                            x_sq += static_cast<double>(a_f32[k]) * static_cast<double>(a_f32[k]);
                            deq_ref += static_cast<double>(a_f32[k]) * row_deq[k].to_float();
                        }
                        double ref = static_cast<double>(ops::dot_f32_quant_row(a_f32.data(), qw, r));
                        double rms_scale = (std::sqrt(x_sq) * w_norm) / std::sqrt(static_cast<double>(K));
                        double denom = std::max({1.0, std::abs(ref), rms_scale});
                        max_rel = std::max(max_rel, std::abs(ref - deq_ref) / denom);
                        max_rel = std::max(max_rel, std::abs(ref - static_cast<double>(C_gemm[m * N + r])) / denom);
                        max_rel = std::max(max_rel, std::abs(ref - static_cast<double>(B_gemm[m * N + r].to_float())) / denom);
                        if (m == 0) {
                            max_rel = std::max(max_rel, std::abs(ref - static_cast<double>(C_gemv[r])) / denom);
                            max_rel = std::max(max_rel, std::abs(ref - static_cast<double>(B_gemv[r].to_float())) / denom);
                        }
                    }
                }
                CHECK(max_rel < 2e-2, std::string("Parity mismatch for ") + gc.name + " max_rel=" + std::to_string(max_rel));
            }
        }

        // C) Safetensors 4-bit formats: ST_AWQ_INT4, ST_GPTQ_INT4, ST_MXFP4
        {
            const std::size_t M = 4, N = 32, K = 128, G = 64;
            aligned_vector<bf16> A(M * K);
            for (auto& x : A) x = bf16::from_float(dist(rng) * 0.4f);

            std::vector<std::uint32_t> qweight(N * (K / 8));
            std::vector<std::uint32_t> qzeros(N * (K / G / 8));
            std::vector<bf16> scales_bf16(N * (K / G));
            for (std::size_t i = 0; i < qweight.size(); ++i) qweight[i] = 0x76543210u ^ static_cast<std::uint32_t>(i * 0x11111111u);
            for (std::size_t i = 0; i < qzeros.size(); ++i)  qzeros[i]  = 0x88888888u;
            for (std::size_t i = 0; i < scales_bf16.size(); ++i) scales_bf16[i] = bf16::from_float(0.02f + 0.005f * (i % 5));

            // 1: BF16 scales
            QuantLinearWeight awq  = QuantLinearWeight::from_awq_int4(qweight.data(), reinterpret_cast<const std::uint8_t*>(scales_bf16.data()), qzeros.data(), N, K, G, 1);
            QuantLinearWeight gptq = QuantLinearWeight::from_gptq_int4(qweight.data(), reinterpret_cast<const std::uint8_t*>(scales_bf16.data()), qzeros.data(), N, K, G, 1);

            for (const QuantLinearWeight* qw : {&awq, &gptq}) {
                aligned_vector<float> C_gemm(M * N), C_gemv(N);
                ops::linear_quant_f32_out(mdspan2d<float>(C_gemm.data(), M, N), mdspan2d<const bf16>(A.data(), M, K), *qw, nullptr, planner, pool);
                ops::linear_quant_f32_out(mdspan2d<float>(C_gemv.data(), 1, N), mdspan2d<const bf16>(A.data(), 1, K), *qw, nullptr, planner, pool);
                aligned_vector<bf16> row_deq(K);
                double max_err = 0.0;
                for (std::size_t r = 0; r < N; ++r) {
                    ops::dequantize_row_to_bf16(*qw, r, row_deq.data());
                    for (std::size_t m = 0; m < M; ++m) {
                        double ref = 0.0;
                        for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * row_deq[k].to_float();
                        max_err = std::max(max_err, std::abs(ref - C_gemm[m * N + r]));
                        if (m == 0) max_err = std::max(max_err, std::abs(ref - C_gemv[r]));
                    }
                }
                CHECK(max_err < 1e-2, "AWQ/GPTQ linear_quant_f32_out parity failed");
            }

            // MXFP4 (group size 32, E8M0 scale = 124 -> 2^-3 = 0.125)
            std::vector<std::uint8_t> mx_blocks(N * (K / 2), 0x24u); // lo=4 (2.0), hi=2 (1.0)
            std::vector<std::uint8_t> mx_scales(N * (K / 32), 124u);
            QuantLinearWeight mxfp4 = QuantLinearWeight::from_mxfp4(mx_blocks.data(), mx_scales.data(), N, K, 32);
            aligned_vector<bf16> mx_row(K);
            ops::dequantize_row_to_bf16(mxfp4, 0, mx_row.data());
            CHECK(std::abs(mx_row[0].to_float() - 0.25f) < 1e-3f && std::abs(mx_row[1].to_float() - 0.125f) < 1e-3f,
                  "MXFP4 E2M1*E8M0 dequant value mismatch");
            aligned_vector<float> C_mx(M * N);
            ops::linear_quant_f32_out(mdspan2d<float>(C_mx.data(), M, N), mdspan2d<const bf16>(A.data(), M, K), mxfp4, nullptr, planner, pool);
            for (std::size_t m = 0; m < M; ++m) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A[m * K + k].to_float() * mx_row[k].to_float();
                CHECK(std::abs(ref - C_mx[m * N]) < 1e-2, "MXFP4 linear output mismatch");
            }
        }

        std::cout << "[PASS] 24. Q4_VNNI4 Pack-B, Q5_K VNNI, Q4_1/Q5_1/Q2_K/Q3_K/IQ*, & AWQ/GPTQ/MXFP4\n";

        // SentencePiece (▁ + <0xXX>) native tokenizer test
        {
            const auto sp_path = std::filesystem::temp_directory_path() / "drex_sp_tokenizer_test.json";
            {
                std::ofstream jf(sp_path, std::ios::binary);
                jf << R"({"model":{"vocab":{"<eos>":0,"\u2581Hello":1,"\u2581world":2,"<0x0A>":3}},"added_tokens":[{"id":4,"content":"<end_of_turn>"}]})";
            }
            BpeTokenizer sp_tok;
            CHECK(sp_tok.load_from_tokenizer_json(sp_path), "SentencePiece tokenizer.json load failed");
            CHECK(sp_tok.is_sentencepiece(), "SentencePiece vocab detection failed");
            auto ids = sp_tok.encode("Hello world\n<end_of_turn>");
            std::filesystem::remove(sp_path);
            CHECK(ids.size() == 4 && ids[0] == 1 && ids[1] == 2 && ids[2] == 3 && ids[3] == 4,
                  "SentencePiece encode IDs mismatch");
            CHECK(sp_tok.is_stop_token(0) && sp_tok.is_stop_token(4), "SentencePiece stop token mismatch");
            std::string dec = sp_tok.decode_token_raw(ids[0]) + sp_tok.decode_token_raw(ids[1]) + sp_tok.decode_token_raw(ids[2]);
            CHECK(dec == " Hello world\n", "SentencePiece decode round-trip mismatch");
            std::cout << "[PASS] 25. Native SentencePiece Tokenizer (SP + <0xXX> + EOT stop)\n";
        }
    }

    std::cout << "\nALL 25 DREX CORE TESTS PASSED!\n";
    return 0;
}

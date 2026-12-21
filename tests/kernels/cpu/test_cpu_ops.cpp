// CPU operators (GEMM/GEMV, fused SwiGLU, RMSNorm, Flash-GQA, GELU, quant formats, Pack-B, VNNI, ARM ISA paths) vs FP64 references.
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

DREX_TEST(gemm_gemv_vs_fp64_with_tails, "kernels,cpu,gemm") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(fused_gate_up_swiglu_vs_fp64, "kernels,cpu") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(fused_residual_rmsnorm_vs_fp64, "kernels,cpu") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(flash_gqa_online_softmax_vs_fp64, "kernels,cpu,attention") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(simd_gelu_and_gelu_ffn, "kernels,cpu") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(int8_fp8_q8_0_zero_copy_formats, "kernels,cpu,quant") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(q4_0_q4_k_q6_k_fused_qkv_batch_argmax, "kernels,cpu,quant") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(pack_b_and_fp32_to_bf16_q8_0_q4_0_conversion, "kernels,cpu,packing") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(vnni2_vnni4_kernels_and_runtime_batching, "kernels,cpu,vnni") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(arm64_isa_packing_and_roofline, "kernels,cpu,arm") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(q4_vnni4_q5_k_extended_gguf_and_safetensors_4bit, "kernels,cpu,quant") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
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

DREX_TEST(cpu_vnni4_q5_0_q4_k_q6_k_vs_scalar, "kernels,cpu,vnni") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
    struct VnniCase { WeightFormat fmt; std::size_t blk_bytes; const char* name; };
    const VnniCase vcases[] = {
        {WeightFormat::GGUF_Q5_0, 22,  "Q5_0"},
        {WeightFormat::GGUF_Q4_K, 144, "Q4_K"},
        {WeightFormat::GGUF_Q6_K, 210, "Q6_K"},
    };
    constexpr std::size_t VM = 4, VN = 32, VK = 256;
    aligned_vector<bf16> vX(VM * VK);
    for (std::size_t i = 0; i < VM * VK; ++i) {
        vX[i] = bf16::from_float(0.8f * std::sin(static_cast<float>(i) * 0.17f));
    }
    RuntimePlanner cp(s25);
    ThreadPool vp(s25);
    for (const auto& vc : vcases) {
        const std::size_t blocks_per_row = (vc.fmt == WeightFormat::GGUF_Q5_0) ? (VK / 32) : (VK / 256);
        std::vector<std::uint8_t> raw(VN * blocks_per_row * vc.blk_bytes, 0);
        for (std::size_t r = 0; r < VN; ++r) {
            for (std::size_t b = 0; b < blocks_per_row; ++b) {
                std::uint8_t* blk = raw.data() + (r * blocks_per_row + b) * vc.blk_bytes;
                for (std::size_t j = 0; j < vc.blk_bytes; ++j) {
                    blk[j] = static_cast<std::uint8_t>((r * 31 + b * 17 + j * 13 + 5) & 0xFFu);
                }
                if (vc.fmt == WeightFormat::GGUF_Q6_K) {
                    blk[208] = 0x1Fu; blk[209] = 0x19u; // d ~= 0.0025
                } else if (vc.fmt == WeightFormat::GGUF_Q4_K) {
                    blk[0] = 0x1Fu; blk[1] = 0x1Du; // d ~= 0.005
                    blk[2] = 0x1Fu; blk[3] = 0x19u; // dmin ~= 0.0025
                } else {
                    blk[0] = 0x1Fu; blk[1] = 0x21u; // d ~= 0.01
                }
            }
        }
        QuantLinearWeight vqw(vc.fmt, raw.data(), VN, VK);
        aligned_vector<bf16> out_vnni(VM * VN);
        drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(out_vnni.data(), VM, VN),
                                         mdspan2d<const bf16>(vX.data(), VM, VK),
                                         vqw, nullptr, cp, vp);
        double max_rel = 0.0;
        aligned_vector<bf16> row_deq(VK);
        std::vector<double> w_norm(VN, 1.0);
        for (std::size_t n = 0; n < VN; ++n) {
            drex::ops::dequantize_row_to_bf16(vqw, n, row_deq.data());
            double sq = 0.0;
            for (std::size_t k = 0; k < VK; ++k) {
                const double w = static_cast<double>(row_deq[k].to_float());
                sq += w * w;
            }
            w_norm[n] = std::sqrt(sq);
        }
        for (std::size_t m = 0; m < VM; ++m) {
            std::vector<float> af32(VK);
            double x_sq = 0.0;
            for (std::size_t k = 0; k < VK; ++k) {
                af32[k] = vX[m * VK + k].to_float();
                x_sq += static_cast<double>(af32[k]) * static_cast<double>(af32[k]);
            }
            const double x_norm = std::sqrt(x_sq);
            for (std::size_t n = 0; n < VN; ++n) {
                float ref = drex::ops::dot_f32_quant_row(af32.data(), vqw, n);
                float got = out_vnni[m * VN + n].to_float();
                const double rms_scale = (x_norm * w_norm[n]) / std::sqrt(static_cast<double>(VK));
                const double denom = std::max({1.0, std::abs(static_cast<double>(ref)), rms_scale});
                max_rel = std::max(max_rel, std::abs(static_cast<double>(ref - got)) / denom);
            }
        }
        std::cout << "  -> CPU AVX2-VNNI " << vc.name << " parity: max_rel=" << max_rel << "\n";
        std::string msg = std::string("CPU AVX2-VNNI ") + vc.name + " matches exact FP32 reference";
        EXPECT(max_rel < 2e-2, msg.c_str());
    }
}

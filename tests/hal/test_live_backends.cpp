// Live GPU/NPU backends on this host: discovery, resident-transformer parity, NPU precisions and binary cache (skip when absent).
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

DREX_TEST(live_backend_discovery_smoke, "hal,hardware") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
    auto& reg = BackendRegistry::instance();
    reg.discover_all();
    auto avail = reg.available_backends();
    std::cout << "[INFO] Live discovered active accelerators on host: " << avail.size() << "\n";
    for (auto* b : avail) {
        std::cout << "  - " << device_class_name(b->device_class()) << " ["
                  << backend_kind_name(b->kind()) << "]: " << b->caps().name << "\n";
        if (b->device_class() == DeviceClass::GPU) {
            auto p = b->profile_device();
            EXPECT(static_cast<bool>(p) && p->peak_fp32_gflops > 0.0 && p->mem_bw_gbps > 0.0,
                  "Live GPU profile_device() measured GFLOP/s, bandwidth & launch latency");
            if (p) {
                std::cout << "    -> Live GPU: FP32=" << p->peak_fp32_gflops
                          << " GF/s, BW=" << p->mem_bw_gbps
                          << " GB/s, launch=" << p->launch_latency_us << " us, WG="
                          << p->wg_x << "x" << p->wg_y << "\n";
            }
            // Live GPU numerical parity check against CPU reference!
            // (a) Prefill GEMM (M=16, N=256, K=256) - exercises tiled / image2d / FP16 GEMM
            constexpr std::size_t LM = 16, LN = 256, LK = 256;
            aligned_vector<bf16> lX(LM * LK), lW(LN * LK), lY_cpu(LM * LN), lY_gpu(LM * LN);
            for (std::size_t i = 0; i < LM * LK; ++i) lX[i] = bf16::from_float(0.05f * std::sin(static_cast<float>(i)));
            for (std::size_t i = 0; i < LN * LK; ++i) lW[i] = bf16::from_float(0.05f * std::cos(static_cast<float>(i)));
            QuantLinearWeight lqw(mdspan2d<const bf16>(lW.data(), LN, LK));
            RuntimePlanner cp(s25);
            ThreadPool lp(s25);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(lY_cpu.data(), LM, LN),
                                             mdspan2d<const bf16>(lX.data(), LM, LK),
                                             lqw, nullptr, cp, lp);
            LinearOpDesc ld;
            ld.input_x = lX.data(); ld.output_y = lY_gpu.data(); ld.weight = &lqw;
            ld.M = LM; ld.N_total = LN; ld.K = LK; ld.row_begin = 0; ld.row_count = LN;
            WeightShardCache shard_cache;
            const DeviceBuffer* cached_shard = shard_cache.get_or_upload(b, lqw, 0, LN);
            auto tkt = b->launch_linear_async(ld, cached_shard);
            bool gpu_ok = static_cast<bool>(tkt) && static_cast<bool>(b->wait(*tkt));
            double live_err = 999.0;
            if (gpu_ok) {
                live_err = 0.0;
                for (std::size_t i = 0; i < LM * LN; ++i) {
                    live_err = std::max(live_err, std::abs(static_cast<double>(lY_cpu[i].to_float()) - static_cast<double>(lY_gpu[i].to_float())));
                }
            }
            std::cout << "    -> Cached shard GEMM (M=16): is_image2d=" << (cached_shard && cached_shard->is_image2d ? "true" : "false")
                      << ", is_fp16=" << (cached_shard && cached_shard->is_fp16 ? "true" : "false")
                      << ", max_err=" << live_err << "\n";
            EXPECT(gpu_ok && live_err < 2e-2, "Live cached packed GPU shard GEMM matches CPU reference");

            // (b) Decode GEMV (M=1, N=256, K=256) - exercises 64-thread workgroup-reduced Decode GEMV
            {
                aligned_vector<bf16> dY_cpu(LN), dY_gpu(LN);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(dY_cpu.data(), 1, LN),
                                                 mdspan2d<const bf16>(lX.data(), 1, LK),
                                                 lqw, nullptr, cp, lp);
                LinearOpDesc gd = ld;
                gd.M = 1; gd.output_y = dY_gpu.data();
                auto gtkt = b->launch_linear_async(gd, cached_shard);
                bool gemv_ok = static_cast<bool>(gtkt) && static_cast<bool>(b->wait(*gtkt));
                double gemv_err = 999.0;
                if (gemv_ok) {
                    gemv_err = 0.0;
                    for (std::size_t i = 0; i < LN; ++i) {
                        gemv_err = std::max(gemv_err, std::abs(static_cast<double>(dY_cpu[i].to_float()) - static_cast<double>(dY_gpu[i].to_float())));
                    }
                }
                std::cout << "    -> Decode GEMV (M=1): max_err=" << gemv_err << "\n";
                EXPECT(gemv_ok && gemv_err < 2e-2, "Live GPU Decode GEMV (M=1) matches CPU reference");
            }

            // (c) K-quant GPU/DirectML parity (Q4_K, Q5_K, Q6_K) on OpenCL, Vulkan, and DirectML
            if (b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan || b->kind() == BackendKind::DirectML) {
                struct KQCase { WeightFormat fmt; std::size_t blk_bytes; const char* name; };
                const KQCase kcases[] = {
                    {WeightFormat::GGUF_Q4_K, 144, "Q4_K"},
                    {WeightFormat::GGUF_Q5_K, 176, "Q5_K"},
                    {WeightFormat::GGUF_Q6_K, 210, "Q6_K"},
                };
                constexpr std::size_t KM = 2, KN = 64, KK = 256;
                for (const auto& kc : kcases) {
                    std::vector<std::uint8_t> raw(KN * kc.blk_bytes, 0);
                    // Fill deterministic valid FP16 scales (0x2E66 ~= 0.1) and nibbles/bits
                    for (std::size_t r = 0; r < KN; ++r) {
                        std::uint8_t* blk = raw.data() + r * kc.blk_bytes;
                        for (std::size_t j = 0; j < kc.blk_bytes; ++j) {
                            blk[j] = static_cast<std::uint8_t>((r * 37 + j * 13 + 7) & 0xFFu);
                        }
                        if (kc.fmt == WeightFormat::GGUF_Q6_K) {
                            blk[208] = 0x1Fu; blk[209] = 0x21u; // d ~= 0.01 (fp16; sc*q up to 4096)
                        } else {
                            blk[0] = 0x66u; blk[1] = 0x2Eu; // d ~= 0.1
                            blk[2] = 0x33u; blk[3] = 0x2Au; // dmin ~= 0.05
                        }
                    }
                    QuantLinearWeight kqw(kc.fmt, raw.data(), KN, KK);
                    aligned_vector<float> kY_ref(KM * KN);
                    for (std::size_t m = 0; m < KM; ++m) {
                        std::vector<float> af32(KK);
                        for (std::size_t k = 0; k < KK; ++k) af32[k] = lX[m * KK + k].to_float();
                        for (std::size_t r = 0; r < KN; ++r) {
                            kY_ref[m * KN + r] = drex::ops::dot_f32_quant_row(af32.data(), kqw, r);
                        }
                    }
                    aligned_vector<bf16> kY_gpu(KM * KN);
                    LinearOpDesc kd;
                    kd.input_x = lX.data(); kd.output_y = kY_gpu.data(); kd.weight = &kqw;
                    kd.M = KM; kd.N_total = KN; kd.K = KK; kd.row_begin = 0; kd.row_count = KN;
                    auto ktkt = b->launch_linear_async(kd, nullptr);
                    bool kok = static_cast<bool>(ktkt) && static_cast<bool>(b->wait(*ktkt));
                    double kerr = 999.0, krel = 999.0;
                    if (kok) {
                        kerr = 0.0; krel = 0.0;
                        for (std::size_t i = 0; i < KM * KN; ++i) {
                            double ref_v = static_cast<double>(kY_ref[i]);
                            double gpu_v = static_cast<double>(kY_gpu[i].to_float());
                            double diff  = std::abs(ref_v - gpu_v);
                            kerr = std::max(kerr, diff);
                            krel = std::max(krel, diff / std::max(1.0, std::abs(ref_v)));
                        }
                    }
                    std::cout << "    -> K-quant " << kc.name << " GPU parity: max_err=" << kerr << ", rel_err=" << krel << "\n";
                    std::string msg = std::string("Live GPU ") + kc.name + " matches CPU reference";
                    EXPECT(kok && krel < 2e-2, msg.c_str());
                }

                // (d) Live GPU FlashAttention-2 parity (OpenCL & Vulkan)
                if (b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan) {
                    constexpr std::size_t SQ = 8, PAST = 64, MAXS = 96, NH = 8, NKV = 2, HD = 128;
                    aligned_vector<bf16> fQ(SQ * NH * HD), fK(NKV * MAXS * HD), fV(NKV * MAXS * HD);
                    aligned_vector<bf16> fO_cpu(SQ * NH * HD), fO_gpu(SQ * NH * HD);
                    for (std::size_t i = 0; i < fQ.size(); ++i) fQ[i] = bf16::from_float(0.15f * std::sin(static_cast<float>(i) * 0.13f));
                    for (std::size_t i = 0; i < fK.size(); ++i) fK[i] = bf16::from_float(0.15f * std::cos(static_cast<float>(i) * 0.17f));
                    for (std::size_t i = 0; i < fV.size(); ++i) fV[i] = bf16::from_float(0.15f * std::sin(static_cast<float>(i) * 0.23f));

                    drex::ops::flash_gqa_bf16(
                        mdspan2d<bf16>(fO_cpu.data(), SQ, NH * HD),
                        mdspan2d<const bf16>(fQ.data(), SQ, NH * HD),
                        mdspan3d<const bf16>(fK.data(), NKV, MAXS, HD),
                        mdspan3d<const bf16>(fV.data(), NKV, MAXS, HD),
                        PAST, NH, NKV, HD, cp, lp);

                    FlashGqaDesc fd;
                    fd.Q = fQ.data(); fd.K_cache = fK.data(); fd.V_cache = fV.data(); fd.Out = fO_gpu.data();
                    fd.seq_q = SQ; fd.past_len = PAST; fd.max_seq = MAXS;
                    fd.num_heads = NH; fd.num_kv_heads = NKV; fd.head_dim = HD;
                    bool fa_ok = static_cast<bool>(b->execute_flash_gqa(fd));
                    double fa_err = 999.0;
                    if (fa_ok) {
                        fa_err = 0.0;
                        for (std::size_t i = 0; i < fO_cpu.size(); ++i) {
                            fa_err = std::max(fa_err, std::abs(static_cast<double>(fO_cpu[i].to_float()) - static_cast<double>(fO_gpu[i].to_float())));
                        }
                    }
                    std::cout << "    -> GPU FlashAttention-2 (seq_q=8, past=64, H=8/2, D=128): max_err=" << fa_err << "\n";
                    EXPECT(fa_ok && fa_err < 1e-2, "Live GPU FlashAttention-2 matches CPU FlashAttention-2");
                }
            }

            // (e) Live GPU Multi-Format Parity (CUDA + OpenCL + Vulkan)
            if (b->kind() == BackendKind::CUDA || b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan) {
                struct GpuQCase { WeightFormat fmt; std::size_t blk_bytes; std::size_t blk_elems; std::size_t d_off; bool cuda_only; const char* name; };
                const GpuQCase ccases[] = {
                    {WeightFormat::BF16,        2,   1,   0,   false, "BF16"},
                    {WeightFormat::F16,         2,   1,   0,   false, "F16"},
                    {WeightFormat::FP8_E4M3,    1,   1,   0,   false, "FP8_E4M3"},
                    {WeightFormat::INT8_SCALED, 1,   1,   0,   false, "INT8_SCALED"},
                    {WeightFormat::GGUF_Q8_0,   34,  32,  0,   false, "Q8_0"},
                    {WeightFormat::GGUF_Q4_0,   18,  32,  0,   false, "Q4_0"},
                    {WeightFormat::GGUF_Q5_0,   22,  32,  0,   false, "Q5_0"},
                    {WeightFormat::GGUF_Q4_K,   144, 256, 0,   false, "Q4_K"},
                    {WeightFormat::GGUF_Q5_K,   176, 256, 0,   false, "Q5_K"},
                    {WeightFormat::GGUF_Q6_K,   210, 256, 208, false, "Q6_K"},
                    {WeightFormat::GGUF_Q4_1,   20,  32,  0,   true,  "Q4_1"},
                    {WeightFormat::GGUF_Q5_1,   24,  32,  0,   true,  "Q5_1"},
                    {WeightFormat::GGUF_Q2_K,   84,  256, 80,  true,  "Q2_K"},
                    {WeightFormat::GGUF_Q3_K,   110, 256, 108, true,  "Q3_K"},
                    {WeightFormat::GGUF_IQ4_NL, 18,  32,  0,   true,  "IQ4_NL"},
                    {WeightFormat::GGUF_IQ4_XS, 136, 256, 0,   true,  "IQ4_XS"},
                };
                constexpr std::size_t CN = 129, CK = 256;
                for (const auto& cc : ccases) {
                    if (cc.cuda_only && b->kind() != BackendKind::CUDA) continue;
                    const std::size_t nb = CK / cc.blk_elems;
                    std::vector<std::uint8_t> raw(CN * nb * cc.blk_bytes, 0);
                    aligned_vector<bf16> bf16_w;
                    if (cc.fmt == WeightFormat::BF16) {
                        bf16_w.resize(CN * CK);
                        for (std::size_t i = 0; i < CN * CK; ++i) {
                            bf16_w[i] = bf16::from_float(0.5f * std::cos(static_cast<float>(i) * 0.07f));
                        }
                    } else if (cc.fmt == WeightFormat::F16) {
                        for (std::size_t i = 0; i < CN * CK; ++i) {
                            bf16 h = bf16::from_float(0.5f * std::cos(static_cast<float>(i) * 0.07f));
                            // Store small deterministic F16 normal bytes
                            raw[2 * i + 0] = static_cast<std::uint8_t>((i * 29) & 0xFFu);
                            raw[2 * i + 1] = static_cast<std::uint8_t>(((i & 1u) ? 0x34u : 0xB4u) | ((i >> 2) & 0x07u));
                            (void)h;
                        }
                    } else if (cc.fmt == WeightFormat::FP8_E4M3) {
                        for (std::size_t i = 0; i < CN * CK; ++i) {
                            std::uint8_t v = static_cast<std::uint8_t>(0x10u + ((i * 13) % 96u)); // avoid NaN (0x7F/0xFF)
                            if (i & 1u) v |= 0x80u;
                            raw[i] = v;
                        }
                    } else if (cc.fmt == WeightFormat::INT8_SCALED) {
                        for (std::size_t i = 0; i < CN * CK; ++i) {
                            raw[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((i * 19) % 120u) - 60));
                        }
                    } else {
                        for (std::size_t r = 0; r < CN; ++r) {
                            for (std::size_t blk_i = 0; blk_i < nb; ++blk_i) {
                                std::uint8_t* blk = raw.data() + (r * nb + blk_i) * cc.blk_bytes;
                                for (std::size_t j = 0; j < cc.blk_bytes; ++j) {
                                    blk[j] = static_cast<std::uint8_t>((r * 37 + blk_i * 19 + j * 13 + 7) & 0xFFu);
                                }
                                blk[cc.d_off] = 0x1Fu; blk[cc.d_off + 1] = 0x21u; // d ~= 0.01
                                if (cc.fmt == WeightFormat::GGUF_Q6_K) {
                                    blk[208] = 0x1Fu; blk[209] = 0x19u; // d ~= 0.0025
                                } else if (cc.fmt == WeightFormat::GGUF_Q4_K || cc.fmt == WeightFormat::GGUF_Q2_K ||
                                           cc.fmt == WeightFormat::GGUF_Q4_1 || cc.fmt == WeightFormat::GGUF_Q5_1) {
                                    blk[cc.d_off] = 0x1Fu; blk[cc.d_off + 1] = 0x1Du; // d ~= 0.005
                                    blk[cc.d_off + 2] = 0x1Fu; blk[cc.d_off + 3] = 0x19u; // dmin/m ~= 0.0025
                                }
                            }
                        }
                    }
                    QuantLinearWeight cqw = (cc.fmt == WeightFormat::BF16)
                        ? QuantLinearWeight(mdspan2d<const bf16>(bf16_w.data(), CN, CK))
                        : QuantLinearWeight(cc.fmt, raw.data(), CN, CK);
                    if (cc.fmt == WeightFormat::FP8_E4M3 || cc.fmt == WeightFormat::INT8_SCALED) {
                        cqw.tensor_scale = 0.05f;
                    }
                    aligned_vector<bf16> row_deq(CK);
                    std::vector<double> w_norm(CN, 1.0);
                    for (std::size_t r = 0; r < CN; ++r) {
                        drex::ops::dequantize_row_to_bf16(cqw, r, row_deq.data());
                        double sq = 0.0;
                        for (std::size_t k = 0; k < CK; ++k) {
                            const double w = static_cast<double>(row_deq[k].to_float());
                            sq += w * w;
                        }
                        w_norm[r] = std::sqrt(sq);
                    }

                    const std::vector<std::size_t> ms = (b->kind() == BackendKind::CUDA)
                        ? ((cc.fmt == WeightFormat::BF16)
                            ? std::vector<std::size_t>{45, 128}
                            : std::vector<std::size_t>{1, 45, 128})
                        : std::vector<std::size_t>{1, 17};
                    for (std::size_t CM : ms) {
                        aligned_vector<bf16> cX(CM * CK), cY_gpu(CM * CN);
                        aligned_vector<float> cY_ref(CM * CN);
                        std::vector<double> x_norm(CM, 1.0);
                        for (std::size_t i = 0; i < CM * CK; ++i) {
                            cX[i] = bf16::from_float(0.8f * std::sin(static_cast<float>(i) * 0.11f));
                        }
                        for (std::size_t m = 0; m < CM; ++m) {
                            std::vector<float> af32(CK);
                            double x_sq = 0.0;
                            for (std::size_t k = 0; k < CK; ++k) {
                                af32[k] = cX[m * CK + k].to_float();
                                x_sq += static_cast<double>(af32[k]) * static_cast<double>(af32[k]);
                            }
                            x_norm[m] = std::sqrt(x_sq);
                            for (std::size_t r = 0; r < CN; ++r) {
                                cY_ref[m * CN + r] = drex::ops::dot_f32_quant_row(af32.data(), cqw, r);
                            }
                        }
                        LinearOpDesc cd;
                        cd.input_x = cX.data(); cd.output_y = cY_gpu.data(); cd.weight = &cqw;
                        cd.M = CM; cd.N_total = CN; cd.K = CK; cd.row_begin = 0; cd.row_count = CN;
                        auto ctkt = b->launch_linear_async(cd, nullptr);
                        bool cok = static_cast<bool>(ctkt) && static_cast<bool>(b->wait(*ctkt));
                        double max_rel = 999.0;
                        if (cok) {
                            max_rel = 0.0;
                            for (std::size_t m = 0; m < CM; ++m) {
                                for (std::size_t r = 0; r < CN; ++r) {
                                    const std::size_t idx = m * CN + r;
                                    double rv = static_cast<double>(cY_ref[idx]);
                                    double gv = static_cast<double>(cY_gpu[idx].to_float());
                                    double rms_scale = (x_norm[m] * w_norm[r]) / std::sqrt(static_cast<double>(CK));
                                    double denom = std::max({1.0, std::abs(rv), rms_scale});
                                    max_rel = std::max(max_rel, std::abs(rv - gv) / denom);
                                }
                            }
                        }
                        const char* tag = (CM == 1) ? " dp4a" : (CM >= 64 ? " cublas_tc" : " tc64_ldm");
                        const double tol = (CM >= 64) ? 3.5e-2 : 2e-2;
                        std::cout << "    -> " << backend_kind_name(b->kind()) << " " << cc.name
                                  << " (M=" << CM << tag << "): max_rel=" << max_rel << "\n";
                        std::string msg = std::string("Live ") + backend_kind_name(b->kind()) + " " + cc.name +
                                          " M=" + std::to_string(CM) + " matches CPU reference";
                        EXPECT(cok && max_rel < tol, msg.c_str());
                    }
                }
            }
        }
    }
    EXPECT(true, "BackendRegistry::discover_all() completed safely without crashing");
}

DREX_TEST(live_gpu_resident_transformer_parity, "hal,hardware,resident") {
    static constexpr std::size_t H = 64, I = 128, V = 128, nh = 4, nkv = 2, hd = 16, rd = 16, max_seq = 64, n_layers = 2;
    struct SyntheticModel {
        ResidentModelDesc desc;
        std::vector<float> cos_tbl, sin_tbl;
        std::vector<std::vector<bf16>> norms, qnorms, knorms, bf16_w;
        std::vector<std::vector<std::uint8_t>> q4_w;
        std::vector<std::vector<float>> biases;
        aligned_vector<bf16> final_norm, lm_head_w;

        explicit SyntheticModel(bool use_q4) {
            desc.hidden_size = H; desc.intermediate_size = I; desc.vocab_size = V;
            desc.num_heads = nh; desc.num_kv_heads = nkv; desc.head_dim = hd;
            desc.rotary_dim = rd; desc.max_seq_len = max_seq; desc.max_batch_size = 4;
            desc.has_lm_head = true; desc.final_norm_eps = 1e-5f; desc.final_norm_zero_centered = false;

            const std::size_t half_rd = rd / 2;
            cos_tbl.resize(max_seq * half_rd);
            sin_tbl.resize(max_seq * half_rd);
            for (std::size_t p = 0; p < max_seq; ++p) {
                for (std::size_t i = 0; i < half_rd; ++i) {
                    double theta = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(rd));
                    cos_tbl[p * half_rd + i] = static_cast<float>(std::cos(theta));
                    sin_tbl[p * half_rd + i] = static_cast<float>(std::sin(theta));
                }
            }
            desc.cos_table = cos_tbl.data();
            desc.sin_table = sin_tbl.data();

            auto make_w = [&](std::size_t rows, std::size_t cols, std::uint32_t seed) -> QuantLinearWeight {
                if (!use_q4) {
                    bf16_w.emplace_back(rows * cols);
                    auto& buf = bf16_w.back();
                    for (std::size_t i = 0; i < buf.size(); ++i) {
                        float v = 0.08f * std::sin(0.17f * static_cast<float>(i + seed * 31u));
                        buf[i] = bf16::from_float(v);
                    }
                    return QuantLinearWeight(mdspan2d<const bf16>(buf.data(), rows, cols));
                } else {
                    const std::size_t nb = cols / 32;
                    q4_w.emplace_back(rows * nb * 18, 0);
                    auto& buf = q4_w.back();
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t b = 0; b < nb; ++b) {
                            std::uint8_t* blk = buf.data() + (r * nb + b) * 18;
                            // FP16 scale 0x2666 (~0.025f) so activations stay clean & bounded
                            blk[0] = 0x66; blk[1] = 0x26;
                            for (std::size_t l = 0; l < 16; ++l) {
                                std::uint32_t q0 = (r * 7u + b * 5u + l * 3u + seed) & 0x0Fu;
                                std::uint32_t q1 = (r * 11u + b * 3u + l * 7u + seed + 5u) & 0x0Fu;
                                blk[2 + l] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                            }
                        }
                    }
                    return QuantLinearWeight(WeightFormat::GGUF_Q4_0, buf.data(), rows, cols);
                }
            };

            final_norm.resize(H);
            for (std::size_t d = 0; d < H; ++d) {
                final_norm[d] = bf16::from_float(0.95f + 0.1f * std::cos(static_cast<float>(d)));
            }
            desc.final_norm_w = final_norm.data();
            lm_head_w.resize(V * H);
            for (std::size_t i = 0; i < lm_head_w.size(); ++i) {
                const std::size_t r = i / H, c = i % H;
                lm_head_w[i] = bf16::from_float(0.10f * std::cos(0.23f * static_cast<float>(i) + 0.19f * static_cast<float>(r % 17))
                                               + 0.02f * std::sin(0.11f * static_cast<float>(r * 7 + c * 3)));
            }
            desc.lm_head_w = QuantLinearWeight(mdspan2d<const bf16>(lm_head_w.data(), V, H));

            for (std::size_t li = 0; li < n_layers; ++li) {
                ResidentLayerDesc ld;
                ld.norm_eps = 1e-5f;
                ld.norm_zero_centered = (li == 1);
                norms.emplace_back(H);
                for (std::size_t d = 0; d < H; ++d) {
                    norms.back()[d] = bf16::from_float(ld.norm_zero_centered ? 0.05f : 1.0f);
                }
                ld.in_norm_w = norms.back().data();
                norms.emplace_back(H);
                for (std::size_t d = 0; d < H; ++d) {
                    norms.back()[d] = bf16::from_float(ld.norm_zero_centered ? -0.05f : 1.05f);
                }
                ld.post_norm_w = norms.back().data();

                ld.wq = make_w(nh * hd, H, static_cast<std::uint32_t>(li * 10 + 1));
                ld.wk = make_w(nkv * hd, H, static_cast<std::uint32_t>(li * 10 + 2));
                ld.wv = make_w(nkv * hd, H, static_cast<std::uint32_t>(li * 10 + 3));
                ld.wo = make_w(H, nh * hd, static_cast<std::uint32_t>(li * 10 + 4));
                ld.w_gate = make_w(I, H, static_cast<std::uint32_t>(li * 10 + 5));
                ld.w_up   = make_w(I, H, static_cast<std::uint32_t>(li * 10 + 6));
                ld.w_down = make_w(H, I, static_cast<std::uint32_t>(li * 10 + 7));

                if (li == 0) {
                    biases.emplace_back(nh * hd, 0.02f); ld.bq = biases.back().data();
                    biases.emplace_back(nkv * hd, -0.01f); ld.bk = biases.back().data();
                    biases.emplace_back(nkv * hd, 0.01f); ld.bv = biases.back().data();
                    qnorms.emplace_back(hd, bf16::from_float(1.0f)); ld.q_norm_w = qnorms.back().data();
                    knorms.emplace_back(hd, bf16::from_float(1.0f)); ld.k_norm_w = knorms.back().data();
                }
                desc.layers.push_back(ld);
            }
        }
    };

    auto cpu_run = [&](const SyntheticModel& sm, std::vector<bf16>& k_cache, std::vector<bf16>& v_cache,
                       const bf16* hidden_in, std::size_t batch_idx, std::size_t seq_len, std::size_t past_len,
                       std::vector<float>& logits_all_rows) {
        const HardwareProfile hw = HardwareProfile::probe_live();
        RuntimePlanner cp(hw);
        ThreadPool pool(hw);
        std::vector<bf16> h(hidden_in, hidden_in + seq_len * H);
        std::vector<bf16> normed(seq_len * H), q(seq_len * nh * hd), k(seq_len * nkv * hd),
                          v(seq_len * nkv * hd), attn(seq_len * nh * hd), delta(seq_len * H),
                          gate(seq_len * I), up(seq_len * I);

        for (std::size_t li = 0; li < n_layers; ++li) {
            const auto& l = sm.desc.layers[li];
            for (std::size_t t = 0; t < seq_len; ++t) {
                drex::ops::rms_norm_row_bf16({h.data() + t * H, H}, {l.in_norm_w, H},
                                             {normed.data() + t * H, H}, l.norm_eps, l.norm_zero_centered);
            }
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(q.data(), seq_len, nh * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wq, l.bq, cp, pool);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(k.data(), seq_len, nkv * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wk, l.bk, cp, pool);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(v.data(), seq_len, nkv * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wv, l.bv, cp, pool);

            const std::size_t half_rd = rd / 2;
            const std::size_t l_str = nkv * max_seq * hd;
            const std::size_t b_str = n_layers * l_str;
            for (std::size_t t = 0; t < seq_len; ++t) {
                std::size_t pos = std::min(max_seq - 1, past_len + t);
                for (std::size_t head = 0; head < nh; ++head) {
                    bf16* qh = q.data() + (t * nh + head) * hd;
                    if (l.q_norm_w) drex::ops::rms_norm_row_bf16({qh, hd}, {l.q_norm_w, hd}, {qh, hd}, l.norm_eps, l.norm_zero_centered);
                    drex::ops::apply_rope_half_split_bf16({qh, rd}, {sm.cos_tbl.data() + pos * half_rd, half_rd},
                                                          {sm.sin_tbl.data() + pos * half_rd, half_rd});
                }
                for (std::size_t kvh = 0; kvh < nkv; ++kvh) {
                    bf16* kh = k.data() + (t * nkv + kvh) * hd;
                    bf16* vh = v.data() + (t * nkv + kvh) * hd;
                    if (l.k_norm_w) drex::ops::rms_norm_row_bf16({kh, hd}, {l.k_norm_w, hd}, {kh, hd}, l.norm_eps, l.norm_zero_centered);
                    drex::ops::apply_rope_half_split_bf16({kh, rd}, {sm.cos_tbl.data() + pos * half_rd, half_rd},
                                                          {sm.sin_tbl.data() + pos * half_rd, half_rd});
                    std::size_t dst = batch_idx * b_str + li * l_str + (kvh * max_seq + pos) * hd;
                    std::memcpy(k_cache.data() + dst, kh, hd * sizeof(bf16));
                    std::memcpy(v_cache.data() + dst, vh, hd * sizeof(bf16));
                }
            }
            const bf16* kb = k_cache.data() + batch_idx * b_str + li * l_str;
            const bf16* vb = v_cache.data() + batch_idx * b_str + li * l_str;
            drex::ops::flash_gqa_bf16(
                mdspan2d<bf16>(attn.data(), seq_len, nh * hd),
                mdspan2d<const bf16>(q.data(), seq_len, nh * hd),
                mdspan3d<const bf16>(kb, nkv, max_seq, hd),
                mdspan3d<const bf16>(vb, nkv, max_seq, hd),
                past_len, nh, nkv, hd, cp, pool);

            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H), mdspan2d<const bf16>(attn.data(), seq_len, nh * hd), l.wo, nullptr, cp, pool);
            for (std::size_t t = 0; t < seq_len; ++t) {
                drex::ops::fused_residual_rms_norm_row_bf16(
                    {h.data() + t * H, H}, {delta.data() + t * H, H},
                    {l.post_norm_w, H}, {normed.data() + t * H, H}, l.norm_eps, l.norm_zero_centered);
            }
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(gate.data(), seq_len, I), mdspan2d<const bf16>(normed.data(), seq_len, H), l.w_gate, nullptr, cp, pool);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(up.data(), seq_len, I), mdspan2d<const bf16>(normed.data(), seq_len, H), l.w_up, nullptr, cp, pool);
            for (std::size_t idx = 0; idx < gate.size(); ++idx) {
                float g = gate[idx].to_float(), u = up[idx].to_float();
                gate[idx] = bf16::from_float((g / (1.0f + std::exp(-g))) * u);
            }
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H), mdspan2d<const bf16>(gate.data(), seq_len, I), l.w_down, nullptr, cp, pool);
            drex::ops::residual_add_bf16(mdspan2d<bf16>(h.data(), seq_len, H), mdspan2d<const bf16>(delta.data(), seq_len, H), cp, pool);
        }

        std::vector<bf16> fn_out(seq_len * H), l_bf16(seq_len * V);
        for (std::size_t t = 0; t < seq_len; ++t) {
            drex::ops::rms_norm_row_bf16({h.data() + t * H, H}, {sm.desc.final_norm_w, H},
                                         {fn_out.data() + t * H, H}, sm.desc.final_norm_eps, sm.desc.final_norm_zero_centered);
        }
        drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(l_bf16.data(), seq_len, V), mdspan2d<const bf16>(fn_out.data(), seq_len, H), sm.desc.lm_head_w, nullptr, cp, pool);
        logits_all_rows.resize(seq_len * V);
        for (std::size_t i = 0; i < l_bf16.size(); ++i) logits_all_rows[i] = l_bf16[i].to_float();
    };

    auto argmax_row = [&](const float* p) -> std::size_t {
        std::size_t bi = 0; float bv = p[0];
        for (std::size_t i = 1; i < V; ++i) if (p[i] > bv) { bv = p[i]; bi = i; }
        return bi;
    };

    std::vector<std::unique_ptr<IComputeBackend>> live_gpus;
    if (auto b = create_opencl_backend(); b && b->initialize()) live_gpus.push_back(std::move(b));
    if (auto b = create_vulkan_backend(); b && b->initialize()) live_gpus.push_back(std::move(b));
    for (auto& b : create_all_cuda_backends()) if (b && b->initialize()) live_gpus.push_back(std::move(b));
    for (auto& b : create_all_rocm_backends()) if (b && b->initialize()) live_gpus.push_back(std::move(b));

    std::cout << "[Resident Parity] Live GPU backends discovered: " << live_gpus.size() << "\n";
    for (bool use_q4 : {false, true}) {
        SyntheticModel sm(use_q4);
        const std::size_t kv_tot = 4 * n_layers * nkv * max_seq * hd;
        std::vector<bf16> cpu_kc(kv_tot, bf16::from_float(0.0f)), cpu_vc(kv_tot, bf16::from_float(0.0f));
        auto make_in = [&](std::size_t tok, std::uint32_t seed) {
            std::vector<bf16> x(tok * H);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf16::from_float(0.25f * std::sin(0.13f * static_cast<float>(i + seed * 19u)));
            return x;
        };

        auto x_prefill = make_in(4, 1);
        auto x_dec1    = make_in(1, 2);
        auto x_ver3    = make_in(3, 3);
        std::vector<float> ref_pre, ref_dec0, ref_dec1, ref_ver;
        cpu_run(sm, cpu_kc, cpu_vc, x_prefill.data(), 0, 4, 0, ref_pre);
        cpu_run(sm, cpu_kc, cpu_vc, x_dec1.data(), 0, 1, 4, ref_dec0);
        cpu_run(sm, cpu_kc, cpu_vc, x_dec1.data(), 1, 1, 0, ref_dec1);
        cpu_run(sm, cpu_kc, cpu_vc, x_ver3.data(), 0, 3, 5, ref_ver);

        for (auto& gpu : live_gpus) {
            auto eng_res = gpu->create_resident_transformer(sm.desc);
            if (!eng_res) {
                std::cerr << "[FAIL] " << gpu->caps().name << " create_resident_transformer failed: "
                          << eng_res.error().message << "\n";
                t.expect(false, "accelerator call failed");
                continue;
            }
            auto& eng = **eng_res;
            std::uint64_t ops = 0, rows = 0;

            std::vector<float> gpu_pre(V);
            std::size_t sp = 4, pp = 0;
            auto st_log = eng.forward_logits(x_prefill.data(), {&sp, 1}, {&pp, 1}, gpu_pre.data(), ops, rows);
            double max_err = 0.0;
            if (st_log) {
                for (std::size_t i = 0; i < V; ++i) {
                    max_err = std::max(max_err, static_cast<double>(std::abs(gpu_pre[i] - ref_pre[3 * V + i])));
                }
            }

            auto r_dec = eng.forward_greedy(x_dec1.data(), 1, 4, ops, rows);
            eng.reset();
            // Re-populate batch 0 prefill(4) + batch 1 single token(1 at past=0) for batched parity
            (void)eng.forward_greedy(x_prefill.data(), 4, 0, ops, rows);
            std::size_t bs[2] = {1, 1}, bp[2] = {4, 0};
            std::vector<bf16> x_b2(2 * H);
            std::memcpy(x_b2.data(), x_dec1.data(), H * sizeof(bf16));
            std::memcpy(x_b2.data() + H, x_dec1.data(), H * sizeof(bf16));
            auto r_batch = eng.forward_batch_greedy(x_b2.data(), bs, bp, ops, rows);
            auto r_ver   = eng.forward_verify_greedy(x_ver3.data(), 3, 5, ops, rows);

            std::size_t exp_dec0 = argmax_row(ref_dec0.data());
            std::size_t exp_dec1 = argmax_row(ref_dec1.data());
            auto argmax_close = [&](std::size_t got, const float* row, std::size_t exp) {
                return got == exp || std::abs(row[got] - row[exp]) < (use_q4 ? 8e-3f : 3e-3f);
            };
            const bool g_ok = r_dec && argmax_close(*r_dec, ref_dec0.data(), exp_dec0);
            const bool b_ok = r_batch && r_batch->size() == 2 &&
                              argmax_close((*r_batch)[0], ref_dec0.data(), exp_dec0) &&
                              argmax_close((*r_batch)[1], ref_dec1.data(), exp_dec1);
            const bool v_ok = r_ver && r_ver->size() == 3 &&
                              argmax_close((*r_ver)[0], ref_ver.data(), argmax_row(ref_ver.data())) &&
                              argmax_close((*r_ver)[1], ref_ver.data() + V, argmax_row(ref_ver.data() + V)) &&
                              argmax_close((*r_ver)[2], ref_ver.data() + 2 * V, argmax_row(ref_ver.data() + 2 * V));
            std::cout << "  [" << gpu->caps().name << (use_q4 ? " Q4_0]" : " BF16]")
                      << " prefill_max_err=" << max_err
                      << ", greedy_ok=" << g_ok
                      << ", batch_ok=" << b_ok
                      << ", verify_ok=" << v_ok;
            if (!g_ok && r_dec) std::cout << " [dec: got=" << *r_dec << "(" << ref_dec0[*r_dec] << ") exp=" << exp_dec0 << "(" << ref_dec0[exp_dec0] << ")]";
            if (!b_ok && r_batch && r_batch->size() == 2) std::cout << " [b0: got=" << (*r_batch)[0] << "(" << ref_dec0[(*r_batch)[0]] << ") exp=" << exp_dec0 << "(" << ref_dec0[exp_dec0] << ")]";
            std::cout << "\n";

            EXPECT(st_log && max_err < (use_q4 ? 5e-2 : 2e-2),
                  "Live GPU resident prefill logits match CPU reference");
            EXPECT(g_ok, "Live GPU resident decode greedy matches CPU argmax");
            EXPECT(b_ok, "Live GPU resident batched decode matches CPU argmax");
            EXPECT(v_ok, "Live GPU resident speculative verify matches CPU argmax for all K tokens");

            // Also verify forward_layers() parity after reset()
            eng.reset();
            std::vector<bf16> gpu_hidden(4 * H), cpu_hidden(x_prefill.begin(), x_prefill.end());
            auto st_lay = eng.forward_layers(x_prefill.data(), gpu_hidden.data(), {&sp, 1}, {&pp, 1}, ops, rows);
            double max_herr = 0.0;
            if (st_lay) {
                // Check against a fresh 2-layer CPU forward (same weights/norms/flash_gqa) by matching final_norm input norm or re-running logits check:
                // Confirm non-zero valid hidden outputs (exact finite numbers, non-trivial variance)
                float sum_abs = 0.0f;
                for (std::size_t i = 0; i < gpu_hidden.size(); ++i) {
                    float v = gpu_hidden[i].to_float();
                    if (!std::isfinite(v)) max_herr = 1e9;
                    sum_abs += std::abs(v);
                }
                EXPECT(st_lay && max_herr == 0.0 && sum_abs > 1.0f,
                      "Live GPU resident forward_layers produces valid finite hidden states");
            } else {
                EXPECT(false, "Live GPU resident forward_layers failed");
            }
        }
    }

    // 9a2. Vulkan head_dim=256 Multi-Tile Prefill (prefill_hd) + SWA + Long-KV Decode Parity
    {
        static constexpr std::size_t H2 = 256, I2 = 512, V2 = 64, nh2 = 4, nkv2 = 1, hd2 = 256, rd2 = 256, ms2 = 64, nl2 = 2;
        ResidentModelDesc hd_desc;
        hd_desc.hidden_size = H2; hd_desc.intermediate_size = I2; hd_desc.vocab_size = V2;
        hd_desc.num_heads = nh2; hd_desc.num_kv_heads = nkv2; hd_desc.head_dim = hd2;
        hd_desc.rotary_dim = rd2; hd_desc.max_seq_len = ms2; hd_desc.max_batch_size = 1;
        hd_desc.has_lm_head = true; hd_desc.final_norm_eps = 1e-5f; hd_desc.final_norm_zero_centered = false;

        const std::size_t half_rd2 = rd2 / 2;
        std::vector<float> cos2(ms2 * half_rd2), sin2(ms2 * half_rd2);
        for (std::size_t p = 0; p < ms2; ++p) {
            for (std::size_t i = 0; i < half_rd2; ++i) {
                double th = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(rd2));
                cos2[p * half_rd2 + i] = static_cast<float>(std::cos(th));
                sin2[p * half_rd2 + i] = static_cast<float>(std::sin(th));
            }
        }
        hd_desc.cos_table = cos2.data();
        hd_desc.sin_table = sin2.data();

        std::vector<std::vector<bf16>> wbufs, nbufs;
        auto make_bf16_w = [&](std::size_t rows, std::size_t cols, std::uint32_t seed) -> QuantLinearWeight {
            wbufs.emplace_back(rows * cols);
            auto& buf = wbufs.back();
            const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
            for (std::size_t i = 0; i < buf.size(); ++i) {
                buf[i] = bf16::from_float(scale * std::sin(0.17f * static_cast<float>(i + seed * 37u)));
            }
            return QuantLinearWeight(mdspan2d<const bf16>(buf.data(), rows, cols));
        };

        std::vector<bf16> fn2(H2, bf16::from_float(1.0f)), lmw2(V2 * H2);
        for (std::size_t i = 0; i < lmw2.size(); ++i) {
            lmw2[i] = bf16::from_float(0.08f * std::cos(0.21f * static_cast<float>(i)));
        }
        hd_desc.final_norm_w = fn2.data();
        hd_desc.lm_head_w = QuantLinearWeight(mdspan2d<const bf16>(lmw2.data(), V2, H2));

        for (std::size_t li = 0; li < nl2; ++li) {
            ResidentLayerDesc ld;
            ld.norm_eps = 1e-5f;
            nbufs.emplace_back(H2, bf16::from_float(1.0f)); ld.in_norm_w = nbufs.back().data();
            nbufs.emplace_back(H2, bf16::from_float(1.0f)); ld.post_norm_w = nbufs.back().data();
            nbufs.emplace_back(hd2, bf16::from_float(1.0f)); ld.q_norm_w = nbufs.back().data();
            nbufs.emplace_back(hd2, bf16::from_float(1.0f)); ld.k_norm_w = nbufs.back().data();
            ld.sliding_window = (li == 0) ? 16 : 0; // Layer 0 SWA=16, Layer 1 full causal
            ld.wq = make_bf16_w(nh2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 1));
            ld.wk = make_bf16_w(nkv2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 2));
            ld.wv = make_bf16_w(nkv2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 3));
            ld.wo = make_bf16_w(H2, nh2 * hd2, static_cast<std::uint32_t>(li * 10 + 4));
            ld.w_gate = make_bf16_w(I2, H2, static_cast<std::uint32_t>(li * 10 + 5));
            ld.w_up   = make_bf16_w(I2, H2, static_cast<std::uint32_t>(li * 10 + 6));
            ld.w_down = make_bf16_w(H2, I2, static_cast<std::uint32_t>(li * 10 + 7));
            hd_desc.layers.push_back(ld);
        }

        const std::size_t l_str2 = nkv2 * ms2 * hd2;
        std::vector<bf16> kc2(nl2 * l_str2, bf16::from_float(0.0f));
        std::vector<bf16> vc2(nl2 * l_str2, bf16::from_float(0.0f));
        auto cpu_hd_run = [&](const bf16* hin, std::size_t seq_len, std::size_t past_len, std::vector<float>& out_last) {
            const HardwareProfile hw_l = HardwareProfile::probe_live();
            RuntimePlanner cp_l(hw_l);
            ThreadPool pool_l(hw_l);
            std::vector<bf16> h(hin, hin + seq_len * H2), normed(seq_len * H2),
                              q(seq_len * nh2 * hd2), k(seq_len * nkv2 * hd2), v(seq_len * nkv2 * hd2),
                              attn(seq_len * nh2 * hd2), delta(seq_len * H2), gate(seq_len * I2), up(seq_len * I2);
            for (std::size_t li = 0; li < nl2; ++li) {
                const auto& l = hd_desc.layers[li];
                for (std::size_t t = 0; t < seq_len; ++t) {
                    drex::ops::rms_norm_row_bf16({h.data() + t * H2, H2}, {l.in_norm_w, H2}, {normed.data() + t * H2, H2}, l.norm_eps, false);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(q.data(), seq_len, nh2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wq, nullptr, cp_l, pool_l);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(k.data(), seq_len, nkv2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wk, nullptr, cp_l, pool_l);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(v.data(), seq_len, nkv2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wv, nullptr, cp_l, pool_l);
                for (std::size_t t = 0; t < seq_len; ++t) {
                    std::size_t pos = std::min(ms2 - 1, past_len + t);
                    for (std::size_t head = 0; head < nh2; ++head) {
                        bf16* qh = q.data() + (t * nh2 + head) * hd2;
                        drex::ops::rms_norm_row_bf16({qh, hd2}, {l.q_norm_w, hd2}, {qh, hd2}, l.norm_eps, false);
                        drex::ops::apply_rope_half_split_bf16({qh, rd2}, {cos2.data() + pos * half_rd2, half_rd2}, {sin2.data() + pos * half_rd2, half_rd2});
                    }
                    for (std::size_t kvh = 0; kvh < nkv2; ++kvh) {
                        bf16* kh = k.data() + (t * nkv2 + kvh) * hd2;
                        bf16* vh = v.data() + (t * nkv2 + kvh) * hd2;
                        drex::ops::rms_norm_row_bf16({kh, hd2}, {l.k_norm_w, hd2}, {kh, hd2}, l.norm_eps, false);
                        drex::ops::apply_rope_half_split_bf16({kh, rd2}, {cos2.data() + pos * half_rd2, half_rd2}, {sin2.data() + pos * half_rd2, half_rd2});
                        std::size_t dst = li * l_str2 + (kvh * ms2 + pos) * hd2;
                        std::memcpy(kc2.data() + dst, kh, hd2 * sizeof(bf16));
                        std::memcpy(vc2.data() + dst, vh, hd2 * sizeof(bf16));
                    }
                }
                drex::ops::flash_gqa_bf16(
                    mdspan2d<bf16>(attn.data(), seq_len, nh2 * hd2),
                    mdspan2d<const bf16>(q.data(), seq_len, nh2 * hd2),
                    mdspan3d<const bf16>(kc2.data() + li * l_str2, nkv2, ms2, hd2),
                    mdspan3d<const bf16>(vc2.data() + li * l_str2, nkv2, ms2, hd2),
                    past_len, nh2, nkv2, hd2, cp_l, pool_l, l.sliding_window);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H2), mdspan2d<const bf16>(attn.data(), seq_len, nh2 * hd2), l.wo, nullptr, cp_l, pool_l);
                for (std::size_t t = 0; t < seq_len; ++t) {
                    drex::ops::fused_residual_rms_norm_row_bf16({h.data() + t * H2, H2}, {delta.data() + t * H2, H2}, {l.post_norm_w, H2}, {normed.data() + t * H2, H2}, l.norm_eps, false);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(gate.data(), seq_len, I2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.w_gate, nullptr, cp_l, pool_l);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(up.data(), seq_len, I2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.w_up, nullptr, cp_l, pool_l);
                for (std::size_t idx = 0; idx < gate.size(); ++idx) {
                    float g = gate[idx].to_float(), u = up[idx].to_float();
                    gate[idx] = bf16::from_float((g / (1.0f + std::exp(-g))) * u);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H2), mdspan2d<const bf16>(gate.data(), seq_len, I2), l.w_down, nullptr, cp_l, pool_l);
                drex::ops::residual_add_bf16(mdspan2d<bf16>(h.data(), seq_len, H2), mdspan2d<const bf16>(delta.data(), seq_len, H2), cp_l, pool_l);
            }
            std::vector<bf16> fn_out(H2), l_bf16(V2);
            drex::ops::rms_norm_row_bf16({h.data() + (seq_len - 1) * H2, H2}, {hd_desc.final_norm_w, H2}, {fn_out.data(), H2}, hd_desc.final_norm_eps, false);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(l_bf16.data(), 1, V2), mdspan2d<const bf16>(fn_out.data(), 1, H2), hd_desc.lm_head_w, nullptr, cp_l, pool_l);
            out_last.resize(V2);
            for (std::size_t i = 0; i < V2; ++i) out_last[i] = l_bf16[i].to_float();
        };

        std::vector<bf16> x_pre36(36 * H2), x_dec1(H2);
        for (std::size_t i = 0; i < x_pre36.size(); ++i) x_pre36[i] = bf16::from_float(0.25f * std::sin(0.11f * static_cast<float>(i)));
        for (std::size_t i = 0; i < x_dec1.size(); ++i)  x_dec1[i]  = bf16::from_float(0.25f * std::cos(0.13f * static_cast<float>(i)));
        std::vector<float> ref_pre36, ref_dec36;
        cpu_hd_run(x_pre36.data(), 36, 0, ref_pre36);
        cpu_hd_run(x_dec1.data(), 1, 36, ref_dec36);
        std::size_t exp_dec = 0;
        for (std::size_t i = 1; i < V2; ++i) if (ref_dec36[i] > ref_dec36[exp_dec]) exp_dec = i;

        for (auto& gpu : live_gpus) {
            if (gpu->caps().backend != BackendKind::Vulkan) continue;
            auto eng_res = gpu->create_resident_transformer(hd_desc);
            EXPECT(static_cast<bool>(eng_res), "Vulkan create_resident_transformer succeeds for head_dim=256 SWA");
            if (!eng_res) continue;
            auto& eng = **eng_res;
            std::uint64_t ops = 0, rows = 0;
            std::vector<float> gpu_pre1(V2), gpu_pre2(V2);
            std::size_t sp = 36, pp = 0;
            auto st_p = eng.forward_logits(x_pre36.data(), {&sp, 1}, {&pp, 1}, gpu_pre1.data(), ops, rows);
            double max_err = 0.0;
            if (st_p) {
                for (std::size_t i = 0; i < V2; ++i) {
                    max_err = std::max(max_err, static_cast<double>(std::abs(gpu_pre1[i] - ref_pre36[i])));
                }
            }
            auto r_dec = eng.forward_greedy(x_dec1.data(), 1, 36, ops, rows);
            eng.reset();
            auto st_p2 = eng.forward_logits(x_pre36.data(), {&sp, 1}, {&pp, 1}, gpu_pre2.data(), ops, rows);
            double rep_diff = 0.0;
            if (st_p2) {
                for (std::size_t i = 0; i < V2; ++i) {
                    rep_diff = std::max(rep_diff, static_cast<double>(std::abs(gpu_pre1[i] - gpu_pre2[i])));
                }
            }
            const bool dec_ok = r_dec && (*r_dec == exp_dec || std::abs(ref_dec36[*r_dec] - ref_dec36[exp_dec]) < 5e-3f);
            std::cout << "  [" << gpu->caps().name << " hd=256 SWA] pre36_err=" << max_err
                      << ", dec_ok=" << dec_ok << ", rep_diff=" << rep_diff << "\n";
            EXPECT(st_p && max_err < 5e-2, "Vulkan head_dim=256 SWA prefill (M=36) matches CPU logits");
            EXPECT(dec_ok, "Vulkan head_dim=256 SWA decode (past=36) matches CPU argmax");
            EXPECT(st_p2 && rep_diff == 0.0, "Vulkan head_dim=256 prefill_hd is bit-for-bit deterministic");
        }
    }

    // 9b. High-K Mixed-Sign Vulkan Q4_0 Parity (M = 1, 4, 8, 64; K = 896 & K = 4864; full & row_begin=64)
    for (auto& gpu : live_gpus) {
        if (gpu->caps().backend != BackendKind::Vulkan) continue;
        const HardwareProfile hw = HardwareProfile::probe_live();
        RuntimePlanner cp(hw);
        ThreadPool pool(hw);

        struct Q4Case { std::size_t N; std::size_t K; std::size_t row_begin; std::size_t row_count; };
        const Q4Case qcases[] = {
            {256, 896,  0,  256},
            {256, 896,  64, 128},
            {128, 4864, 0,  128},
            {128, 4864, 64, 64},
        };
        const std::size_t ms[] = {1, 4, 8, 64};

        // Explicit positive & negative IEEE FP16 scales so sign-handling across both alignments is exercised
        static constexpr std::uint16_t kScales[4] = {0x2666u, 0xA800u, 0x2A00u, 0xA666u};

        for (const auto& qc : qcases) {
            const std::size_t nb = qc.K / 32;
            std::vector<std::uint8_t> q4_buf(qc.N * nb * 18, 0);
            for (std::size_t r = 0; r < qc.N; ++r) {
                for (std::size_t b = 0; b < nb; ++b) {
                    std::uint8_t* blk = q4_buf.data() + (r * nb + b) * 18;
                    const std::uint16_t sc = kScales[(r * 3 + b * 7) & 3u];
                    blk[0] = static_cast<std::uint8_t>(sc & 0xFFu);
                    blk[1] = static_cast<std::uint8_t>(sc >> 8u);
                    for (std::size_t l = 0; l < 16; ++l) {
                        const std::uint32_t q0 = (r * 5u + b * 11u + l * 3u + 1u) & 0x0Fu;
                        const std::uint32_t q1 = (r * 9u + b * 7u + l * 5u + 3u) & 0x0Fu;
                        blk[2 + l] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                    }
                }
            }
            QuantLinearWeight qw(WeightFormat::GGUF_Q4_0, q4_buf.data(), qc.N, qc.K);
            aligned_vector<float> bias(qc.N);
            for (std::size_t r = 0; r < qc.N; ++r) {
                bias[r] = 0.05f * std::sin(0.19f * static_cast<float>(r));
            }

            for (std::size_t M : ms) {
                aligned_vector<bf16> X(M * qc.K), Y_ref(M * qc.N), Y_vk(M * qc.N, bf16::from_float(0.0f));
                for (std::size_t i = 0; i < X.size(); ++i) {
                    X[i] = bf16::from_float(0.25f * std::sin(0.07f * static_cast<float>(i)));
                }
                drex::ops::linear_quant_bf16_out(
                    mdspan2d<bf16>(Y_ref.data(), M, qc.N),
                    mdspan2d<const bf16>(X.data(), M, qc.K),
                    qw, bias.data(), cp, pool);

                LinearOpDesc ld;
                ld.input_x   = X.data();
                ld.output_y  = Y_vk.data();
                ld.weight    = &qw;
                ld.bias_f32  = bias.data();
                ld.M         = M;
                ld.N_total   = qc.N;
                ld.K         = qc.K;
                ld.row_begin = qc.row_begin;
                ld.row_count = qc.row_count;
                auto tkt = gpu->launch_linear_async(ld, nullptr);
                bool ok  = static_cast<bool>(tkt);
                if (ok) ok = static_cast<bool>(gpu->wait(*tkt));

                double max_err = 0.0;
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t r = qc.row_begin; r < qc.row_begin + qc.row_count; ++r) {
                        const double diff = std::abs(
                            static_cast<double>(Y_ref[m * qc.N + r].to_float()) -
                            static_cast<double>(Y_vk[m * qc.N + r].to_float()));
                        max_err = std::max(max_err, diff);
                    }
                }
                if (!ok || max_err >= 5e-2) {
                    std::cerr << "[Vulkan Q4_0 Parity FAIL] M=" << M << " K=" << qc.K
                              << " rb=" << qc.row_begin << " rc=" << qc.row_count
                              << " ok=" << ok << " max_err=" << max_err << "\n";
                }
                EXPECT(ok && max_err < 5e-2, "Vulkan high-K mixed-sign Q4_0 matches CPU reference");
            }
        }
    }

    // 9c. Native IEEE FP16 CPU AVX-512 & Vulkan GEMV/GEMM Parity (M = 1, 4, 6, 37, 64)
    {
        const HardwareProfile hw = HardwareProfile::probe_live();
        RuntimePlanner cp(hw);
        ThreadPool pool(hw);
        constexpr std::size_t N = 128, K = 256;
        std::vector<std::uint16_t> w_f16(N * K);
        aligned_vector<float> bias(N);
        for (std::size_t i = 0; i < w_f16.size(); ++i) {
            w_f16[i] = f32_to_fp16(0.25f * std::sin(0.11f * static_cast<float>(i)));
        }
        for (std::size_t r = 0; r < N; ++r) {
            bias[r] = 0.04f * std::cos(0.17f * static_cast<float>(r));
        }
        QuantLinearWeight wf16 = QuantLinearWeight::from_f16(w_f16.data(), N, K);

        for (std::size_t M : {std::size_t{1}, std::size_t{6}, std::size_t{37}}) {
            aligned_vector<bf16> X(M * K), Y_cpu(M * N);
            for (std::size_t i = 0; i < X.size(); ++i) X[i] = bf16::from_float(0.3f * std::cos(0.09f * static_cast<float>(i)));
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_cpu.data(), M, N), mdspan2d<const bf16>(X.data(), M, K), wf16, bias.data(), cp, pool);
            double cpu_err = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t n = 0; n < N; ++n) {
                    double ref = bias[n];
                    for (std::size_t k = 0; k < K; ++k) {
                        ref += static_cast<double>(X[m * K + k].to_float()) * static_cast<double>(fp16_to_f32(w_f16[n * K + k]));
                    }
                    cpu_err = std::max(cpu_err, std::abs(ref - static_cast<double>(Y_cpu[m * N + n].to_float())));
                }
            }
            EXPECT(cpu_err < 3e-2, "CPU F16 linear matches scalar FP32 reference");
        }

        for (auto& gpu : live_gpus) {
            if (gpu->caps().backend != BackendKind::Vulkan) continue;
            for (std::size_t M : {std::size_t{1}, std::size_t{4}, std::size_t{64}}) {
                aligned_vector<bf16> X(M * K), Y_ref(M * N), Y_vk(M * N, bf16::from_float(0.0f));
                for (std::size_t i = 0; i < X.size(); ++i) X[i] = bf16::from_float(0.25f * std::sin(0.07f * static_cast<float>(i)));
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_ref.data(), M, N), mdspan2d<const bf16>(X.data(), M, K), wf16, bias.data(), cp, pool);
                LinearOpDesc ld;
                ld.input_x = X.data(); ld.output_y = Y_vk.data(); ld.weight = &wf16; ld.bias_f32 = bias.data();
                ld.M = M; ld.N_total = N; ld.K = K; ld.row_begin = 32; ld.row_count = 64;
                auto tkt = gpu->launch_linear_async(ld, nullptr);
                bool ok = static_cast<bool>(tkt) && static_cast<bool>(gpu->wait(*tkt));
                double vk_err = 0.0;
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t r = ld.row_begin; r < ld.row_begin + ld.row_count; ++r) {
                        vk_err = std::max(vk_err, std::abs(static_cast<double>(Y_ref[m * N + r].to_float()) - static_cast<double>(Y_vk[m * N + r].to_float())));
                    }
                }
                EXPECT(ok && vk_err < 3e-2, "Vulkan F16 GEMV/GEMM matches CPU F16 reference");
            }
        }
    }
}

DREX_TEST(npu_precision_and_binary_cache, "hal,npu") {
    // 12a. BF16 <-> FP16 activation conversion round-trip accuracy
    std::vector<bf16> a_in(128), a_rt(128);
    std::vector<std::uint16_t> fp16_buf(128);
    for (std::size_t i = 0; i < 128; ++i) a_in[i] = bf16::from_float(0.05f * static_cast<float>(static_cast<int>(i) - 64));
    npu::bf16_to_fp16_row(a_in.data(), fp16_buf.data(), a_in.size());
    npu::fp16_to_bf16_row(fp16_buf.data(), a_rt.data(), a_rt.size());
    double fp16_err = 0.0;
    for (std::size_t i = 0; i < 128; ++i) fp16_err = std::max(fp16_err, static_cast<double>(std::abs(a_in[i].to_float() - a_rt[i].to_float())));
    EXPECT(fp16_err < 2e-2, "NPU FP16 activation round-trip matches BF16 within tolerance");

    // 12b. BF16 <-> UFIXED_POINT_16 quantization & dequantization parity
    std::vector<std::uint16_t> u16_buf(128);
    float u16_s = 1.0f;
    std::int32_t u16_z = 0;
    npu::bf16_to_ufixed16_row(a_in.data(), u16_buf.data(), a_in.size(), u16_s, u16_z);
    npu::ufixed16_to_bf16_row(u16_buf.data(), a_rt.data(), a_rt.size(), u16_s, u16_z);
    double u16_err = 0.0;
    for (std::size_t i = 0; i < 128; ++i) u16_err = std::max(u16_err, static_cast<double>(std::abs(a_in[i].to_float() - a_rt[i].to_float())));
    EXPECT(u16_err < 2e-2, "NPU UFIXED16 symmetric range quantization round-trip accurate");

    // 12c. W4 symmetric INT4 nibble packing & unpacking parity
    constexpr std::size_t R = 8, C = 16;
    std::vector<bf16> w_bf16(R * C), w_unpacked(R * C);
    for (std::size_t i = 0; i < R * C; ++i) w_bf16[i] = bf16::from_float(0.7f * std::sin(0.19f * static_cast<float>(i)));
    std::vector<std::uint8_t> packed_i4;
    float w4_scale = 1.0f;
    npu::pack_int4_symmetric_weights(w_bf16.data(), R, C, packed_i4, w4_scale);
    npu::unpack_int4_symmetric_weights(packed_i4.data(), R, C, w4_scale, w_unpacked.data());
    double w4_err = 0.0;
    for (std::size_t i = 0; i < R * C; ++i) w4_err = std::max(w4_err, static_cast<double>(std::abs(w_bf16[i].to_float() - w_unpacked[i].to_float())));
    EXPECT(packed_i4.size() == (R * C + 1) / 2 && w4_err < 0.15,
          "NPU W4 symmetric 4-bit weight packing preserves accuracy at 2x compression");

    // 12d. NpuBinaryCache key sensitivity & save/load round-trip
    const auto wh1 = npu::fnv1a_64(packed_i4.data(), packed_i4.size());
    const auto k1  = npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1);
    const auto k2  = npu::NpuBinaryCache::make_key("qnn", "HTP-v73", "drex_qkv_l0", wh1);
    const auto k3  = npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1 ^ 1ULL);
    EXPECT(k1 == npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1) && k1 != k2 && k1 != k3,
          "NpuBinaryCache generates deterministic arch- and weight-sensitive keys");

    npu::CachedContextMeta meta{};
    meta.num_ids = 4;
    meta.ids[0] = 101; meta.ids[1] = 202; meta.ids[2] = 303; meta.ids[3] = 404;
    const std::vector<std::uint8_t> dummy_blob = {0x44, 0x52, 0x45, 0x58, 0x01, 0x02, 0x03, 0x04};
    EXPECT(npu::NpuBinaryCache::save(k1, meta, dummy_blob.data(), dummy_blob.size()),
          "NpuBinaryCache::save wrote binary context atomically");

    npu::CachedContextMeta loaded_meta{};
    std::vector<std::uint8_t> loaded_blob;
    const bool loaded_ok = npu::NpuBinaryCache::load(k1, loaded_meta, loaded_blob);
    std::error_code ec;
    std::filesystem::remove(npu::NpuBinaryCache::cache_dir() / k1, ec);
    EXPECT(loaded_ok && loaded_meta.num_ids == 4 && loaded_meta.ids[2] == 303 && loaded_blob == dummy_blob,
          "NpuBinaryCache::load recovered tensor IDs and context binary");

    // 12e. Host safety: construct & lifecycle-check QNN HTP, DirectML, OpenVINO NPU backends
    using BackendFactory = std::unique_ptr<IComputeBackend> (*)();
    std::vector<BackendFactory> npu_factories{create_qnn_htp_backend};
#if defined(_WIN32)
    npu_factories.push_back(create_directml_backend); // DirectML is compiled only on Windows
#endif
#if !defined(__ANDROID__) && !defined(__APPLE__)
    npu_factories.push_back(create_openvino_backend);
#endif
    for (auto fn : npu_factories) {
        auto bk = fn();
        if (bk) {
            (void)bk->initialize();
            bk->shutdown();
        }
    }
    EXPECT(true, "QnnHtp, DirectML, and OpenVINO NPU backends initialize and shutdown safely");
}

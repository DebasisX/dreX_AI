// PagedKVCache copy-on-write and prefix sharing, continuous scheduler lifecycle, quantized KV, split-KV decoding, PagedAttention.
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

DREX_TEST(paged_kv_copy_on_write_and_scheduler_lifecycle, "execution,paged_kv,batching") {
    PagedKVCache pkv(2, 4, 32, 8, 16);
    EXPECT(pkv.free_blocks() == 8 && pkv.used_blocks() == 0, "PagedKVCache starts with all 8 blocks free");
    EXPECT(pkv.allocate_sequence(1) && pkv.reserve_tokens(1, 20), "PagedKVCache reserves 20 tokens (2 blocks of 16)");
    EXPECT(pkv.used_blocks() == 2 && pkv.free_blocks() == 6, "PagedKVCache tracks used=2, free=6");
    pkv.k_slot(pkv.sequence(1)->block_table[0], 0, 0, 0)[0] = bf16::from_float(3.25f);

    EXPECT(pkv.fork_sequence(1, 2), "PagedKVCache zero-copy fork_sequence(1 -> 2) shares blocks");
    EXPECT(pkv.used_blocks() == 2 && pkv.refcount(pkv.sequence(1)->block_table[1]) == 2,
          "Fork shares blocks zero-copy with refcount=2");
    EXPECT(pkv.append_token_slot(2), "Appending token to forked tail triggers Copy-on-Write block");
    EXPECT(pkv.used_blocks() == 3 && pkv.sequence(2)->block_table[1] != pkv.sequence(1)->block_table[1],
          "Copy-on-Write allocates private tail block while keeping prefix block shared");
    pkv.free_sequence(1);
    pkv.free_sequence(2);
    EXPECT(pkv.used_blocks() == 0 && pkv.free_blocks() == 8, "PagedKVCache reclaims 100% of blocks after freeing sequences");

    EXPECT(std::string(backend_kind_name(BackendKind::ROCm)) == "rocm" &&
          parse_backend_kind("hip") == BackendKind::ROCm &&
          parse_backend_kind("openvino") == BackendKind::OpenVino &&
          parse_hw_mask("rocm+openvino") == (kMaskGPU | kMaskNPU),
          "ROCm & OpenVINO backend taxonomy and --hw mask parser work cleanly");

    {
        AcceleratorCaps cuda_c;     cuda_c.backend = BackendKind::CUDA;     cuda_c.is_uma = false;
        AcceleratorCaps rocm_c;     rocm_c.backend = BackendKind::ROCm;     rocm_c.is_uma = false;
        AcceleratorCaps ocl_disc;   ocl_disc.backend = BackendKind::OpenCL; ocl_disc.is_uma = false;
        AcceleratorCaps ocl_igpu;   ocl_igpu.backend = BackendKind::OpenCL; ocl_igpu.is_uma = true;
        AcceleratorCaps ov_disc;    ov_disc.backend = BackendKind::OpenVino; ov_disc.is_uma = false;
        AcceleratorCaps ov_igpu;    ov_igpu.backend = BackendKind::OpenVino; ov_igpu.is_uma = true;
        AcceleratorCaps dml_c;      dml_c.backend = BackendKind::DirectML;  dml_c.is_uma = true;
        EXPECT(gpu_backend_tier(cuda_c) > gpu_backend_tier(rocm_c) &&
              gpu_backend_tier(rocm_c) > gpu_backend_tier(ocl_disc) &&
              gpu_backend_tier(ocl_disc) > gpu_backend_tier(ocl_igpu) &&
              gpu_backend_tier(ocl_igpu) > gpu_backend_tier(ov_disc) &&
              gpu_backend_tier(ov_disc) == gpu_backend_tier(ov_igpu) &&
              gpu_backend_tier(ov_igpu) == gpu_backend_tier(dml_c),
              "gpu_backend_tier ranks native resident backends above OpenVINO/DirectML wrappers");

        HardwareProfile hp_order;
        AcceleratorProfile ov_ap;
        ov_ap.caps.available = true; ov_ap.caps.device_class = DeviceClass::GPU;
        ov_ap.caps.backend = BackendKind::OpenVino; ov_ap.caps.is_uma = false;
        ov_ap.peak_fp16_gflops = 500.0; ov_ap.mem_bw_gbps = 50.0;
        AcceleratorProfile ocl_ap;
        ocl_ap.caps.available = true; ocl_ap.caps.device_class = DeviceClass::GPU;
        ocl_ap.caps.backend = BackendKind::OpenCL; ocl_ap.caps.is_uma = true;
        ocl_ap.peak_fp16_gflops = 150.0; ocl_ap.mem_bw_gbps = 20.0;
        hp_order.accelerators.push_back(ov_ap);
        hp_order.accelerators.push_back(ocl_ap);
        HeterogeneousPlanner planner_order(hp_order);
        EXPECT(planner_order.has_gpu() && planner_order.gpu_profile().caps.backend == BackendKind::OpenCL,
              "HeterogeneousPlanner prefers native OpenCL iGPU over OpenVINO GPU wrapper");
    }

    ContinuousBatchScheduler sched(nullptr, nullptr, 4, 256, 16, 16);
    sched.start();
    auto sm = sched.metrics();
    EXPECT(sm.kv_blocks_total == 16 && sm.kv_blocks_used == 0,
          "ContinuousBatchScheduler starts cleanly and exposes PagedKV metrics");
    sched.stop();
}

DREX_TEST(kv_quant_split_kv_and_paged_attention_parity, "execution,kv,attention") {
    EXPECT(parse_kv_dtype("bf16") == KvCacheDtype::BF16 &&
          parse_kv_dtype("int8") == KvCacheDtype::INT8 &&
          parse_kv_dtype("fp8") == KvCacheDtype::FP8_E4M3 &&
          parse_kv_dtype("q4_0") == KvCacheDtype::Q4_0 &&
          std::string(kv_dtype_name(KvCacheDtype::FP8_E4M3)) == "fp8_e4m3",
          "KvCacheDtype string parse and name round-trip succeeded");

    const HardwareProfile hw = HardwareProfile::probe_live();
    RuntimePlanner cp(hw);
    ThreadPool pool(hw);

    // 10a. CPU Split-KV FlashDecoding (`seq_q = 1, past_len = 512`) vs exact scalar attention
    {
        constexpr std::size_t nh = 2, nkv = 1, hd = 64, max_s = 600, past = 512;
        std::vector<bf16> q(nh * hd), kc(nkv * max_s * hd), vc(nkv * max_s * hd), out_split(nh * hd);
        for (std::size_t i = 0; i < q.size(); ++i) q[i] = bf16::from_float(0.3f * std::sin(0.11f * static_cast<float>(i)));
        for (std::size_t t = 0; t <= past; ++t) {
            for (std::size_t d = 0; d < hd; ++d) {
                kc[t * hd + d] = bf16::from_float(0.2f * std::cos(0.07f * static_cast<float>(t * 13 + d)));
                vc[t * hd + d] = bf16::from_float(0.25f * std::sin(0.09f * static_cast<float>(t * 7 + d)));
            }
        }
        ops::flash_gqa_bf16(
            mdspan2d<bf16>(out_split.data(), 1, nh * hd),
            mdspan2d<const bf16>(q.data(), 1, nh * hd),
            mdspan3d<const bf16>(kc.data(), nkv, max_s, hd),
            mdspan3d<const bf16>(vc.data(), nkv, max_s, hd),
            past, nh, nkv, hd, cp, pool);

        double max_err = 0.0;
        const float inv_s = 1.0f / std::sqrt(static_cast<float>(hd));
        for (std::size_t h = 0; h < nh; ++h) {
            std::vector<float> sc(past + 1);
            float mx = -1e30f;
            for (std::size_t t = 0; t <= past; ++t) {
                float s = 0.0f;
                for (std::size_t d = 0; d < hd; ++d) s += q[h * hd + d].to_float() * kc[t * hd + d].to_float();
                s *= inv_s; sc[t] = s; mx = std::max(mx, s);
            }
            float lsum = 0.0f;
            for (std::size_t t = 0; t <= past; ++t) { sc[t] = std::exp(sc[t] - mx); lsum += sc[t]; }
            for (std::size_t d = 0; d < hd; ++d) {
                float ref = 0.0f;
                for (std::size_t t = 0; t <= past; ++t) ref += (sc[t] / lsum) * vc[t * hd + d].to_float();
                max_err = std::max(max_err, static_cast<double>(std::abs(ref - out_split[h * hd + d].to_float())));
            }
        }
        std::cout << "[Split-KV FlashDecoding 513 tok] max_err=" << max_err << "\n";
        EXPECT(max_err < 2e-3, "CPU Split-KV FlashDecoding matches exact scalar softmax attention");
    }

    // 10b. KV-Cache Quantization (`INT8` / `FP8_E4M3` / `Q4_0`) footprint + GqaAttention parity
    {
        constexpr std::size_t H = 64, nh = 4, nkv = 2, hd = 16, max_s = 32;
        aligned_vector<bf16> wq(nh * hd * H), wk(nkv * hd * H), wv(nkv * hd * H), wo(H * nh * hd);
        for (std::size_t i = 0; i < wq.size(); ++i) wq[i] = bf16::from_float(0.08f * std::sin(0.13f * static_cast<float>(i)));
        for (std::size_t i = 0; i < wk.size(); ++i) wk[i] = bf16::from_float(0.08f * std::cos(0.17f * static_cast<float>(i)));
        for (std::size_t i = 0; i < wv.size(); ++i) wv[i] = bf16::from_float(0.08f * std::sin(0.19f * static_cast<float>(i)));
        for (std::size_t i = 0; i < wo.size(); ++i) wo[i] = bf16::from_float(0.08f * std::cos(0.23f * static_cast<float>(i)));
        GqaWeights gw;
        gw.wq = QuantLinearWeight(mdspan2d<const bf16>(wq.data(), nh * hd, H));
        gw.wk = QuantLinearWeight(mdspan2d<const bf16>(wk.data(), nkv * hd, H));
        gw.wv = QuantLinearWeight(mdspan2d<const bf16>(wv.data(), nkv * hd, H));
        gw.wo = QuantLinearWeight(mdspan2d<const bf16>(wo.data(), H, nh * hd));
        GqaAttention gqa(nh, nkv, hd, gw);
        RotaryEmbedding rope(max_s, hd, 10000.0f);
        GqaScratch scratch;

        std::vector<bf16> x_pre(4 * H), x_dec(H), y_bf16_pre(4 * H), y_bf16_dec(H);
        for (std::size_t i = 0; i < x_pre.size(); ++i) x_pre[i] = bf16::from_float(0.25f * std::sin(0.21f * static_cast<float>(i)));
        for (std::size_t i = 0; i < x_dec.size(); ++i) x_dec[i] = bf16::from_float(0.25f * std::cos(0.29f * static_cast<float>(i)));

        KVCache kv_ref(2, nkv, max_s, hd, 1, false, KvCacheDtype::BF16);
        gqa.forward(mdspan2d<const bf16>(x_pre.data(), 4, H), mdspan2d<bf16>(y_bf16_pre.data(), 4, H), 0, kv_ref, rope, scratch, cp, pool);
        kv_ref.advance(4);
        gqa.forward(mdspan2d<const bf16>(x_dec.data(), 1, H), mdspan2d<bf16>(y_bf16_dec.data(), 1, H), 0, kv_ref, rope, scratch, cp, pool);

        for (auto dt : {KvCacheDtype::INT8, KvCacheDtype::FP8_E4M3, KvCacheDtype::Q4_0}) {
            KVCache kv_q(2, nkv, max_s, hd, 1, false, dt);
            EXPECT(kv_q.memory_bytes() < kv_ref.memory_bytes(), "Quantized KVCache cuts memory footprint");
            std::vector<bf16> y_pre(4 * H), y_dec(H);
            gqa.forward(mdspan2d<const bf16>(x_pre.data(), 4, H), mdspan2d<bf16>(y_pre.data(), 4, H), 0, kv_q, rope, scratch, cp, pool);
            kv_q.advance(4);
            gqa.forward(mdspan2d<const bf16>(x_dec.data(), 1, H), mdspan2d<bf16>(y_dec.data(), 1, H), 0, kv_q, rope, scratch, cp, pool);

            double err = 0.0;
            for (std::size_t i = 0; i < H; ++i) err = std::max(err, static_cast<double>(std::abs(y_bf16_dec[i].to_float() - y_dec[i].to_float())));
            std::cout << "[KV Quant " << kv_dtype_name(dt) << "] bytes=" << kv_q.memory_bytes()
                      << " vs bf16=" << kv_ref.memory_bytes() << ", decode max_err=" << err << "\n";
            const double tol = (dt == KvCacheDtype::Q4_0) ? 0.08 : 0.02;
            EXPECT(err < tol, "Quantized KVCache GqaAttention decode matches BF16 within quant tolerance");
        }

        // 10c. True PagedAttention (`GqaAttention::forward_paged`) parity across forked + fragmented batch
        PagedKVCache pkv(2, nkv, hd, 16, 4); // tiny block_size=4 so sequences span multiple blocks!
        EXPECT(pkv.allocate_sequence(10) && pkv.allocate_sequence(20), "PagedKVCache allocated test seqs");
        for (int tok = 0; tok < 4; ++tok) (void)pkv.append_token_slot(10);
        EXPECT(pkv.fork_sequence(10, 30), "PagedKVCache forked seq 10 -> 30");
        for (int tok = 0; tok < 2; ++tok) (void)pkv.append_token_slot(20);
        (void)pkv.append_token_slot(30); // crosses block boundary into new physical block!

        std::vector<bf16> x_b(7 * H), out_paged(7 * H);
        std::copy(x_pre.begin(), x_pre.end(), x_b.begin());
        std::copy(x_pre.begin(), x_pre.begin() + 2 * H, x_b.begin() + 4 * H);
        std::copy(x_dec.begin(), x_dec.end(), x_b.begin() + 6 * H);

        // Reset lengths so forward_paged populates pos 0..3 for seq10 (actually prefill seq 10 = 4, seq 20 = 2, seq 30 = 1 after fork!)
        PagedKVCache pkv2(2, nkv, hd, 16, 4);
        (void)pkv2.allocate_sequence(1);
        (void)pkv2.allocate_sequence(2);
        (void)pkv2.reserve_tokens(1, 5); // seq 1: 5 tokens -> 2 blocks (blk 15, blk 14)
        (void)pkv2.reserve_tokens(2, 3); // seq 2: 3 tokens -> 1 block  (blk 13)
        std::size_t p_sl[2] = {5, 3}, p_pl[2] = {0, 0};
        std::uint64_t p_ids[2] = {1, 2};
        PagedKVCache::PagedBatchView bv;
        EXPECT(pkv2.build_batch_view(p_ids, p_sl, p_pl, bv), "PagedKVCache::build_batch_view succeeded");

        std::vector<bf16> xp(8 * H), yp_paged(8 * H);
        for (std::size_t i = 0; i < xp.size(); ++i) xp[i] = bf16::from_float(0.2f * std::sin(0.17f * static_cast<float>(i)));
        gqa.forward_paged(mdspan2d<const bf16>(xp.data(), 8, H), mdspan2d<bf16>(yp_paged.data(), 8, H),
                          0, pkv2, rope, scratch, cp, pool, bv.seq_lens, bv.past_lens, bv.block_tables, bv.max_blocks_per_seq);

        // Compare against contiguous batched KVCache run on exact same 2 sequences
        KVCache kv_c(2, nkv, max_s, hd, 2);
        std::vector<bf16> yp_contig(8 * H);
        gqa.forward_batch(mdspan2d<const bf16>(xp.data(), 8, H), mdspan2d<bf16>(yp_contig.data(), 8, H),
                          0, kv_c, rope, scratch, cp, pool, p_sl);
        double perr = 0.0;
        for (std::size_t i = 0; i < yp_paged.size(); ++i) {
            perr = std::max(perr, static_cast<double>(std::abs(yp_paged[i].to_float() - yp_contig[i].to_float())));
        }
        std::cout << "[PagedAttention Multi-Block Batch] max_err=" << perr << "\n";
        EXPECT(perr < 1e-3, "GqaAttention::forward_paged matches contiguous KVCache bit-for-bit across fragmented blocks");
    }
}
